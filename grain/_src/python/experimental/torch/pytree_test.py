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

import dataclasses
import fractions
import json
import sys
import threading
from typing import Any, NamedTuple
from unittest import mock
import warnings

from absl.testing import absltest
import cloudpickle
from grain._src.core import tree_lib
from grain._src.python.experimental.torch import pytree as facade_pytree

torch_lib: Any = None
torch_pytree: Any = None
try:
  import torch as torch_lib  # pylint: disable=g-import-not-at-top
  import torch.utils._pytree as torch_pytree  # pylint: disable=g-import-not-at-top
except ImportError:
  pass


@dataclasses.dataclass
class _Sample:
  img: Any
  label: Any


@dataclasses.dataclass
class _SampleSubclass(_Sample):
  pass


@dataclasses.dataclass
class _Unregistered:
  value: Any


class _Pair(NamedTuple):
  first: Any
  second: Any


if torch_lib is not None:
  torch_pytree.register_dataclass(_Sample)


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class RegisteredNodeTypesTest(absltest.TestCase):

  def test_has_types_registered_by_users_only(self):
    node_types = facade_pytree.registered_node_types()

    self.assertIn(_Sample, node_types)
    # PyTorch's own registrations: its built-in containers, and the types of
    # `torch.return_types`, which it registers when it is imported.
    for node_type in (list, tuple, dict, torch_lib.return_types.max):
      self.assertIn(node_type, torch_pytree.SUPPORTED_NODES)
      self.assertNotIn(node_type, node_types)

  def test_has_types_registered_after_a_call(self):
    @dataclasses.dataclass
    class RegisteredLater:
      value: Any

    self.assertNotIn(RegisteredLater, facade_pytree.registered_node_types())
    torch_pytree.register_dataclass(RegisteredLater)

    self.assertIn(RegisteredLater, facade_pytree.registered_node_types())

  def test_is_empty_without_torch(self):
    with mock.patch.dict(sys.modules):
      del sys.modules["torch"]
      self.assertEmpty(facade_pytree.registered_node_types())


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class MapStructureTest(absltest.TestCase):

  def test_traverses_registered_types(self):
    tree = {
        "sample": _Sample(img=[1, 2], label=_Sample(img=3, label=None)),
        "pair": _Pair(4, (5,)),
    }

    mapped = facade_pytree.map_structure(lambda x: x * 10, tree)

    self.assertEqual(
        mapped,
        {
            "sample": _Sample(img=[10, 20], label=_Sample(img=30, label=None)),
            "pair": _Pair(40, (50,)),
        },
    )

  def test_is_tree_lib_without_registered_types(self):
    tree = {"a": [1, (2, 3)], "b": _Unregistered(4)}

    with (
        mock.patch.object(
            facade_pytree, "registered_node_types", return_value=frozenset()
        ),
        mock.patch.object(
            tree_lib, "map_structure", wraps=tree_lib.map_structure
        ) as map_structure,
    ):
      mapped = facade_pytree.map_structure(str, tree)

    # The pure Python `tree_lib` calls itself on the subtrees.
    self.assertEqual(
        map_structure.call_args_list[0], mock.call(str, tree, is_leaf=None)
    )
    for call in map_structure.call_args_list:
      self.assertEqual(call.args[0], str)
      self.assertEqual(call.kwargs, {"is_leaf": None})
    self.assertEqual(mapped, {"a": ["1", ("2", "3")], "b": str(tree["b"])})

  def test_keeps_unregistered_types_and_subclasses_as_leaves(self):
    # `torch.utils._pytree` treats a subclass of a registered type as a leaf.
    tree = [_Unregistered(1), _SampleSubclass(img=2, label=3)]

    mapped = facade_pytree.map_structure(type, tree)

    self.assertEqual(mapped, [_Unregistered, _SampleSubclass])

  def test_is_leaf_takes_precedence(self):
    tree = [_Sample(img=1, label=2), _Sample(img=(3, 4), label=5)]

    mapped = facade_pytree.map_structure(
        lambda x: "leaf" if isinstance(x, (_Sample, tuple)) else x,
        tree,
        is_leaf=lambda x: isinstance(x, tuple)
        or (isinstance(x, _Sample) and x.img == 1),
    )

    self.assertEqual(mapped, ["leaf", _Sample(img="leaf", label=5)])

  def test_rebuild(self):
    tree = {"sample": _Sample(img=1, label=[2])}

    mapped = facade_pytree.map_structure(
        lambda x: x + 1, tree, rebuild=lambda children, spec: children
    )

    self.assertEqual(mapped, {"sample": [2, [3]]})


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class ForwardNodeDefsTest(absltest.TestCase):

  def test_forwards_picklable_registrations(self):
    lock = threading.Lock()

    class Unpicklable:

      def __init__(self, value: Any):
        self.value = value

    def flatten(node: Unpicklable) -> tuple[list[Any], Any]:
      with lock:  # `cloudpickle` cannot pickle the lock.
        return [node.value], None

    torch_pytree.register_pytree_node(
        Unpicklable, flatten, lambda values, _: Unpicklable(*values)
    )

    node_defs = facade_pytree.node_defs_to_forward()
    node_types = [node_def.type for node_def in node_defs]

    self.assertIn(_Sample, node_types)
    self.assertNotIn(Unpicklable, node_types)
    self.assertNotIn(list, node_types)
    cloudpickle.dumps(node_defs)

  def test_forwards_types_pickled_by_value_only(self):
    @dataclasses.dataclass
    class Local:
      value: Any

    torch_pytree.register_dataclass(Local)
    # A worker gets `Fraction` by reference: it imports `fractions`, and would
    # register it if `fractions` did.
    torch_pytree.register_pytree_node(
        fractions.Fraction,
        lambda f: ([f.numerator, f.denominator], None),
        lambda values, _: fractions.Fraction(*values),
    )

    node_types = [
        node_def.type for node_def in facade_pytree.node_defs_to_forward()
    ]

    self.assertIn(fractions.Fraction, facade_pytree.registered_node_types())
    self.assertIn(Local, node_types)
    self.assertIn(_Sample, node_types)  # Defined in `__main__`.
    self.assertNotIn(fractions.Fraction, node_types)

  def test_classes_of_modules_registered_to_pickle_by_value(self):
    self.assertFalse(facade_pytree._is_pickled_by_value(fractions.Fraction))  # pylint: disable=protected-access
    self.assertFalse(facade_pytree._is_pickled_by_value(json.JSONDecoder))  # pylint: disable=protected-access

    cloudpickle.register_pickle_by_value(fractions)
    self.addCleanup(cloudpickle.unregister_pickle_by_value, fractions)
    # `JSONDecoder` is defined in `json.decoder`, a submodule of `json`.
    cloudpickle.register_pickle_by_value(json)
    self.addCleanup(cloudpickle.unregister_pickle_by_value, json)

    self.assertTrue(facade_pytree._is_pickled_by_value(fractions.Fraction))  # pylint: disable=protected-access
    self.assertTrue(facade_pytree._is_pickled_by_value(json.JSONDecoder))  # pylint: disable=protected-access

  def test_registers_missing_types_only(self):
    @dataclasses.dataclass
    class NotRegistered:
      value: Any

    node_def = torch_pytree.NodeDef(
        NotRegistered,
        lambda node: ([node.value], None),
        lambda values, _: NotRegistered(*values),
        None,
    )
    sample_def = torch_pytree.SUPPORTED_NODES[_Sample]

    with warnings.catch_warnings():
      # Registering `_Sample` again would warn.
      warnings.simplefilter("error")
      facade_pytree.register_node_defs((node_def, sample_def))

    self.assertIs(torch_pytree.SUPPORTED_NODES[_Sample], sample_def)
    self.assertEqual(
        torch_pytree.tree_leaves({"a": NotRegistered(7)}),
        [7],
    )


if __name__ == "__main__":
  absltest.main()
