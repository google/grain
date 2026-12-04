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
"""Default PyTorch batch collation with Grain element-spec inference."""

from __future__ import annotations

import collections.abc
from collections.abc import Sequence
import contextlib
from typing import Any

from grain._src.core import tree_lib
from grain._src.python.dataset import base


def _is_plain_tuple(x: Any) -> bool:
  return isinstance(x, tuple) and not hasattr(x, "_fields")


def _batched_spec(spec: Any, dim0: int | None) -> Any:
  """Returns the spec of what `default_collate` returns for `spec` elements.

  Args:
    spec: The spec of the elements.
    dim0: The size of the batch dimension, or `None` if it is not known.
  """

  def batch_leaf(x: Any) -> Any:
    if _is_plain_tuple(x):
      # `default_collate` returns a list for a tuple that is not a named tuple.
      return [_batched_spec(item, dim0) for item in x]
    return base.ShapeDtypeStruct(shape=(dim0,) + x.shape, dtype=x.dtype)

  # TODO: Traverse the spec with a PyTorch backend of `tree_lib`
  # once it exists, so that types registered with `torch.utils._pytree` are
  # traversed the same way as in PyTorch.
  return tree_lib.map_structure(batch_leaf, spec, is_leaf=_is_plain_tuple)


# The containers that `torch.utils.data._utils.collate.collate` collates itself,
# after the types of its `collate_fn_map`: mappings, named tuples (which are
# tuples, and thus sequences) and sequences. Registered pytree types that are
# such containers keep that behavior, for example a tuple is collated into a
# list.
_CONTAINERS_COLLATED_BY_TORCH = (
    collections.abc.Mapping,
    collections.abc.Sequence,
)


def _is_collated_by_torch(
    node_type: type[Any], default_types: tuple[type[Any], ...]
) -> bool:
  """Returns whether ``collate`` collates ``node_type`` elements without us.

  Args:
    node_type: A type that is registered with ``torch.utils._pytree``.
    default_types: The types of ``default_collate_fn_map``.
  """
  return issubclass(node_type, default_types + _CONTAINERS_COLLATED_BY_TORCH)


def _flatten_one_level(element: Any) -> tuple[list[Any], Any]:
  """Returns the children of ``element`` and the tree spec to rebuild it.

  The children are leaves of the tree spec, whatever their type, so that they
  are collated by ``collate`` rather than by ``torch.utils._pytree``.

  Args:
    element: An element of a type that is registered with
      ``torch.utils._pytree``.
  """
  import torch.utils._pytree as pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  return pytree.tree_flatten(element, is_leaf=lambda node: node is not element)


def _collate_pytree_node(
    batch: Sequence[Any], *, collate_fn_map: dict[Any, Any]
) -> Any:
  """Collates elements of a type that is registered with PyTorch's pytree.

  The children of the elements are collated, as ``default_collate`` does for
  the values of a dictionary, and the batch is rebuilt from them with the tree
  spec of the elements, which must be the same for all of them.

  Args:
    batch: The elements to collate.
    collate_fn_map: The collate functions to collate the children with.

  Returns:
    The batch, of the type of the elements.

  Raises:
    TypeError: If the elements do not all have the same type, or if their type
      is a subclass of a registered type, which is not registered itself.
    RuntimeError: If the elements do not all have the same tree spec, such as
      the same fields set to `None`.
  """
  import torch.utils._pytree as pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  from torch.utils.data._utils import collate as torch_collate  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  # `collate` chooses the collate function from the first element only, and
  # `torch.utils._pytree` requires the exact registered type, so the elements
  # of another type, such as a subclass or `None`, are rejected rather than
  # flattened as the first one.
  elem_type = type(batch[0])
  other_types = {type(e) for e in batch if type(e) is not elem_type}  # pylint: disable=unidiomatic-typecheck
  if other_types:
    raise TypeError(
        "All the elements of a batch should have the same type to be"
        f" collated, got {elem_type.__name__} and"
        f" {', '.join(sorted(t.__name__ for t in other_types))}."
    )
  flattened = [_flatten_one_level(element) for element in batch]
  _, spec = flattened[0]
  if spec.is_leaf():
    # A subclass of a registered type, which `collate_fn_map` matches with
    # `isinstance`, but which `torch.utils._pytree` treats as a leaf.
    raise TypeError(
        torch_collate.default_collate_err_msg_format.format(type(batch[0]))
    )
  # The tree spec holds the type, the number of children and the context, such
  # as the names of the fields that are not `None` for `register_dataclass`, or
  # the value of the element for `register_constant`.
  if any(other_spec != spec for _, other_spec in flattened[1:]):
    raise RuntimeError(
        f"Each {type(batch[0]).__name__} in the batch should have the same"
        " pytree context, such as the same fields set to `None`. Pass a"
        " `batch_fn` to batch elements that differ."
    )
  collated_children = [
      torch_collate.collate(list(samples), collate_fn_map=collate_fn_map)
      for samples in zip(*(c for c, _ in flattened))
  ]
  return pytree.tree_unflatten(collated_children, spec)


# `(registry key, pytree types)` of the last `_custom_pytree_types` call.
_custom_pytree_types_cache: tuple[Any, tuple[type[Any], ...]] = (None, ())


def _custom_pytree_types(torch_collate: Any) -> tuple[type[Any], ...]:
  """Returns the registered pytree types that ``collate`` does not collate.

  Types can be registered at any time, so the result is recomputed when a type
  is registered with ``torch.utils._pytree`` or added to
  ``default_collate_fn_map``. PyTorch's public API does not unregister types.

  Args:
    torch_collate: The ``torch.utils.data._utils.collate`` module, which is
      imported lazily by the caller.
  """
  import torch.utils._pytree as pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  global _custom_pytree_types_cache
  fn_map = torch_collate.default_collate_fn_map
  # `torch.utils._pytree` registers types under this lock, which another thread
  # may do while this one reads the registry, e.g. in free-threaded Python.
  with getattr(pytree, "_NODE_REGISTRY_LOCK", contextlib.nullcontext()):
    node_types = list(pytree.SUPPORTED_NODES)
  cache_key = (len(node_types), tuple(fn_map))
  cached_key, cached_types = _custom_pytree_types_cache
  if cache_key == cached_key:
    return cached_types
  # A key of `default_collate_fn_map` is a type or a tuple of types.
  default_types = []
  for fn_key in fn_map:
    default_types.extend(fn_key if isinstance(fn_key, tuple) else (fn_key,))
  types = tuple(
      node_type
      for node_type in node_types
      # The key of named tuples is the `collections.namedtuple` function.
      if isinstance(node_type, type)
      and not _is_collated_by_torch(node_type, tuple(default_types))
  )
  _custom_pytree_types_cache = (cache_key, types)
  return types


def _collate_fn_map(torch_collate: Any) -> dict[Any, Any]:
  """Returns ``default_collate_fn_map`` with the registered pytree types.

  Args:
    torch_collate: The ``torch.utils.data._utils.collate`` module, which is
      imported lazily by the caller.
  """
  # `default_collate_fn_map` is read on every call, because users can change it
  # in place, as PyTorch documents.
  pytree_types = _custom_pytree_types(torch_collate)
  if not pytree_types:
    return torch_collate.default_collate_fn_map
  return {
      # The default collate functions come first, so that they take precedence
      # for the types that they handle.
      **torch_collate.default_collate_fn_map,
      **{node_type: _collate_pytree_node for node_type in pytree_types},
  }


class _TorchDefaultCollate:
  """Picklable lazy wrapper around ``torch.utils.data.default_collate``.

  Implements ``batch.BatchFn`` (``__call__`` + ``output_spec``) so
  ``grain.experimental.get_element_spec`` continues to work on batched
  ``grain.experimental.torch`` datasets without importing ``torch`` eagerly.

  Unlike ``default_collate``, it also collates the types that are registered
  with ``torch.utils._pytree``, such as dataclasses registered with
  ``register_dataclass``: their children are collated, and the batch has the
  type of the elements.
  """

  def __call__(self, elements: Sequence[Any]) -> Any:
    from torch.utils.data._utils import collate as torch_collate  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    return torch_collate.collate(
        elements, collate_fn_map=_collate_fn_map(torch_collate)
    )

  def output_spec(
      self, input_spec: Any, batch_size: int, drop_remainder: bool
  ) -> Any:
    dim0 = batch_size if drop_remainder else None
    return _batched_spec(input_spec, dim0)


default_collate = _TorchDefaultCollate()
