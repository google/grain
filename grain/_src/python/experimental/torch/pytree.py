# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Traverses elements into the types registered with PyTorch's pytree.

Grain's `tree_lib` traverses lists, tuples, dictionaries and named tuples, and
the types registered with JAX if JAX is loaded. The types that users register
with `torch.utils._pytree`, such as dataclasses registered with
`register_dataclass`, are leaves for it. The PyTorch facade traverses elements
with `map_structure` of this module instead: it traverses with `tree_lib`, and
also into the registered types that are leaves for `tree_lib`, with
`torch.utils._pytree`.

Only the types registered by other modules than PyTorch's are traversed this
way. PyTorch registers its built-in containers, which `tree_lib` traverses
itself or leaves to pickle, and some of its own types, such as
`torch.return_types` and the immutable collections of `torch.fx`, which are not
data containers. An element without registered types is therefore traversed by
`tree_lib` alone, as in plain Grain.

This module does not import `torch`: without it, no type can be registered.
"""

from __future__ import annotations

import collections
from collections.abc import Callable
import contextlib
import sys
from typing import Any

from absl import logging
import cloudpickle
from grain._src.core import tree_lib


def _torch_pytree() -> Any:
  """Returns `torch.utils._pytree`, or `None` if PyTorch is not loaded."""
  if "torch" not in sys.modules:
    return None
  import torch.utils._pytree as torch_pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  return torch_pytree


# The containers that `torch.utils._pytree` registers itself, which are not
# defined in PyTorch's modules.
_BUILTIN_NODE_TYPES = frozenset({
    tuple,
    list,
    dict,
    collections.OrderedDict,
    collections.defaultdict,
    collections.deque,
})


def _is_registered_by_torch(node_type: type[Any]) -> bool:
  if node_type in _BUILTIN_NODE_TYPES:
    return True
  module = getattr(node_type, "__module__", None) or ""
  return module == "torch" or module.startswith("torch.")


# `(size of the registry, registered types)` of the last
# `registered_node_types` call.
_registered_node_types_cache: tuple[int | None, frozenset[type[Any]]] = (
    None,
    frozenset(),
)


def all_node_types() -> list[Any]:
  """Returns the keys of the registry of `torch.utils._pytree`.

  They include PyTorch's own registrations, and `collections.namedtuple`, the
  key of named tuples. The list is empty if PyTorch is not loaded.
  """
  torch_pytree = _torch_pytree()
  if torch_pytree is None:
    return []
  # `torch.utils._pytree` registers types under this lock, which another thread
  # may do while this one reads the registry, e.g. in free-threaded Python.
  with getattr(torch_pytree, "_NODE_REGISTRY_LOCK", contextlib.nullcontext()):
    return list(torch_pytree.SUPPORTED_NODES)


def registered_node_types() -> frozenset[type[Any]]:
  """Returns the types registered with `torch.utils._pytree` by users.

  These are the types registered by other modules than PyTorch's, such as
  dataclasses registered with `register_dataclass`. Types can be registered at
  any time, so the result is recomputed when the registry grows. PyTorch's
  public API does not unregister types.
  """
  torch_pytree = _torch_pytree()
  if torch_pytree is None:
    return frozenset()
  global _registered_node_types_cache
  # Reading the size of a `dict` is atomic, so this check, made for every
  # element, does not take the lock of the registry.
  num_node_types = len(torch_pytree.SUPPORTED_NODES)
  cached_size, cached_types = _registered_node_types_cache
  if num_node_types == cached_size:
    return cached_types
  node_types = all_node_types()
  types = frozenset(
      node_type
      for node_type in node_types
      # The key of named tuples is the `collections.namedtuple` function.
      if isinstance(node_type, type) and not _is_registered_by_torch(node_type)
  )
  _registered_node_types_cache = (len(node_types), types)
  return types


def flatten_one_level(node: Any) -> tuple[list[Any], Any]:
  """Returns the children of `node` and the tree spec to rebuild it.

  The children are leaves of the tree spec, whatever their type, so that the
  caller decides how to traverse them.

  Args:
    node: An instance of a type that is registered with `torch.utils._pytree`.
  """
  import torch.utils._pytree as torch_pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  return torch_pytree.tree_flatten(
      node, is_leaf=lambda child: child is not node
  )


def unflatten(children: list[Any], treespec: Any) -> Any:
  """Rebuilds the node that `flatten_one_level` flattened, with `children`."""
  import torch.utils._pytree as torch_pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  return torch_pytree.tree_unflatten(children, treespec)


def map_structure(
    fn: Callable[[Any], Any],
    tree: Any,
    *,
    is_leaf: Callable[[Any], bool] | None = None,
    rebuild: Callable[[list[Any], Any], Any] = unflatten,
) -> Any:
  """Maps `fn` over the leaves of `tree`, like `tree_lib.map_structure`.

  Unlike `tree_lib.map_structure`, it also traverses the instances of the
  types in `registered_node_types` that are leaves for `tree_lib`: their
  children are mapped, and the node is rebuilt with `rebuild`. Without such
  types, it is `tree_lib.map_structure`.

  Args:
    fn: The function to apply to each leaf.
    tree: The tree to map.
    is_leaf: Returns whether a node is a leaf, which `fn` gets whole. It takes
      precedence over the registered types.
    rebuild: Returns the node from its mapped children and the tree spec from
      `flatten_one_level`. By default, `unflatten`, which rebuilds a node of the
      registered type.

  Returns:
    The mapped tree.
  """
  node_types = registered_node_types()
  if not node_types:
    return tree_lib.map_structure(fn, tree, is_leaf=is_leaf)

  def is_registered_node(x: Any) -> bool:
    # `torch.utils._pytree` requires the exact type: it treats an instance of a
    # subclass of a registered type as a leaf.
    return type(x) in node_types and (is_leaf is None or not is_leaf(x))

  def is_leaf_or_registered_node(x: Any) -> bool:
    return type(x) in node_types or (is_leaf is not None and is_leaf(x))

  def map_tree(subtree: Any) -> Any:
    return tree_lib.map_structure(
        map_leaf, subtree, is_leaf=is_leaf_or_registered_node
    )

  def map_leaf(x: Any) -> Any:
    if is_registered_node(x):
      children, treespec = flatten_one_level(x)
      return rebuild([map_tree(child) for child in children], treespec)
    return fn(x)

  return map_tree(tree)


def _is_pickled_by_value(node_type: type[Any]) -> bool:
  """Returns whether `cloudpickle` pickles `node_type` by value.

  It does so for the classes defined in `__main__`, the classes that cannot be
  imported by their module and name, such as local classes, and the classes of
  the modules registered with `cloudpickle.register_pickle_by_value`.

  Args:
    node_type: A class.
  """
  module_name = getattr(node_type, "__module__", None)
  if not module_name or module_name == "__main__":
    return True
  if any(
      module_name == name or module_name.startswith(name + ".")
      for name in cloudpickle.list_registry_pickle_by_value()
  ):
    return True
  obj = sys.modules.get(module_name)
  for name in node_type.__qualname__.split("."):
    obj = getattr(obj, name, None)
  return obj is not node_type


def node_defs_to_forward() -> tuple[Any, ...]:
  """Returns the registrations to pass to the worker processes.

  `mp_prefetch` pickles them with the pipeline to the worker processes, which
  register those that they do not have (`register_node_defs`). A worker gets
  the classes defined in `__main__`, and the other classes that `cloudpickle`
  pickles by value, from `cloudpickle`: they are other objects than the classes
  that the main process registered, so the worker would not traverse them
  otherwise. The other classes are pickled by reference: the worker imports
  their module, which registers them, and only if an element has them, so that
  the workers do not import the modules of all the registered types.

  Returns:
    The `NodeDef`s of `torch.utils._pytree` of the types of
    `registered_node_types` that `cloudpickle` pickles by value. Those that
    cannot be pickled, e.g. with a flatten function that refers to a lock, are
    left out: the workers treat their instances as leaves, unless they register
    them themselves.
  """
  node_types = registered_node_types()
  if not node_types:
    return ()
  torch_pytree = _torch_pytree()
  with getattr(torch_pytree, "_NODE_REGISTRY_LOCK", contextlib.nullcontext()):
    node_defs = [
        node_def
        for node_type, node_def in torch_pytree.SUPPORTED_NODES.items()
        if node_type in node_types
    ]
  node_defs = [
      node_def for node_def in node_defs if _is_pickled_by_value(node_def.type)
  ]
  picklable = []
  for node_def in node_defs:
    try:
      cloudpickle.dumps(node_def)
    except Exception as e:  # pylint: disable=broad-exception-caught
      logging.info(
          "The pytree registration of %s cannot be passed to the worker"
          " processes, which treat its instances as leaves unless they"
          " register it themselves: %r",
          node_def.type,
          e,
      )
      continue
    picklable.append(node_def)
  return tuple(picklable)


def register_node_defs(node_defs: tuple[Any, ...]) -> None:
  """Registers the types of `node_defs` that are not registered yet.

  Args:
    node_defs: `NodeDef`s from `node_defs_to_forward` in another process.
  """
  if not node_defs:
    return
  import torch.utils._pytree as torch_pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  for node_def in node_defs:
    # Registering a type again would replace its registration with a warning.
    if node_def.type in torch_pytree.SUPPORTED_NODES:
      continue
    kwargs = {}
    if node_def.flatten_with_keys_fn is not None:
      kwargs["flatten_with_keys_fn"] = node_def.flatten_with_keys_fn
    torch_pytree.register_pytree_node(
        node_def.type, node_def.flatten_fn, node_def.unflatten_fn, **kwargs
    )
