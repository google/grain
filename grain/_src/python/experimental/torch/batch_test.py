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
from typing import Any, NamedTuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import cloudpickle
from grain._src.python.dataset import base
from grain._src.python.experimental.torch import batch as torch_batch
import numpy as np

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
  extra: Any = None


@dataclasses.dataclass
class _RegisteredSampleSubclass(_Sample):
  extra: Any = None


@dataclasses.dataclass(frozen=True)
class _Constant:
  value: int


@dataclasses.dataclass
class _Unregistered:
  label: Any


@dataclasses.dataclass
class _RegisteredLater:
  label: Any


class _Pair(NamedTuple):
  first: Any
  second: Any


if torch_lib is not None:
  torch_pytree.register_dataclass(_Sample)
  torch_pytree.register_dataclass(_RegisteredSampleSubclass)
  torch_pytree.register_constant(_Constant)


def _assert_same(test: absltest.TestCase, actual: Any, expected: Any) -> None:
  """Asserts that two collated batches have the same types and values."""
  test.assertIs(type(actual), type(expected))
  if isinstance(expected, torch_lib.Tensor):
    test.assertTrue(torch_lib.equal(actual, expected), (actual, expected))
  elif isinstance(expected, dict):
    test.assertEqual(actual.keys(), expected.keys())
    for key in expected:
      _assert_same(test, actual[key], expected[key])
  elif isinstance(expected, (list, tuple)):
    test.assertLen(actual, len(expected))
    for a, e in zip(actual, expected):
      _assert_same(test, a, e)
  elif dataclasses.is_dataclass(expected):
    for field in dataclasses.fields(expected):
      _assert_same(
          test, getattr(actual, field.name), getattr(expected, field.name)
      )
  else:
    test.assertEqual(actual, expected)


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class DefaultCollateTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("tensors", lambda i: torch_lib.full((2,), i)),
      ("numbers", lambda i: i),
      ("arrays", lambda i: np.full((2,), i)),
      ("tuple", lambda i: (torch_lib.full((2,), i), i)),
      ("dict", lambda i: {"a": torch_lib.full((2,), i), "b": [i, i]}),
      ("named_tuple", lambda i: _Pair(torch_lib.full((2,), i), i)),
      ("strings", str),
  )
  def test_matches_torch_default_collate_for_standard_types(self, make):
    from torch.utils.data import default_collate  # pylint: disable=g-import-not-at-top

    elements = [make(i) for i in range(3)]

    _assert_same(
        self, torch_batch.default_collate(elements), default_collate(elements)
    )

  def test_collates_registered_dataclass(self):
    elements = [_Sample(torch_lib.full((3,), i), i) for i in range(2)]

    batch = torch_batch.default_collate(elements)

    _assert_same(
        self,
        batch,
        _Sample(
            torch_lib.tensor([[0, 0, 0], [1, 1, 1]]), torch_lib.tensor([0, 1])
        ),
    )

  def test_collates_nested_registered_types(self):
    elements = [
        {"sample": _Sample(_Pair(i, [i]), {"x": i}), "id": i} for i in range(2)
    ]

    batch = torch_batch.default_collate(elements)

    _assert_same(
        self,
        batch,
        {
            "sample": _Sample(
                _Pair(torch_lib.tensor([0, 1]), [torch_lib.tensor([0, 1])]),
                {"x": torch_lib.tensor([0, 1])},
            ),
            "id": torch_lib.tensor([0, 1]),
        },
    )

  def test_keeps_fields_that_are_none_in_all_elements(self):
    elements = [_Sample(torch_lib.full((3,), i), None) for i in range(2)]

    batch = torch_batch.default_collate(elements)

    self.assertIsInstance(batch, _Sample)
    self.assertIsNone(batch.label)

  def test_rejects_fields_that_are_none_in_some_elements(self):
    elements = [_Sample(torch_lib.zeros(3), None), _Sample(None, 1)]

    with self.assertRaisesRegex(RuntimeError, "same pytree context"):
      torch_batch.default_collate(elements)

  def test_keeps_equal_constants(self):
    batch = torch_batch.default_collate(
        [{"constant": _Constant(7), "label": i} for i in range(2)]
    )

    self.assertEqual(batch["constant"], _Constant(7))
    self.assertEqual(batch["label"].tolist(), [0, 1])

  def test_rejects_different_constants(self):
    with self.assertRaisesRegex(RuntimeError, "same pytree context"):
      torch_batch.default_collate([_Constant(1), _Constant(2)])

  def test_rejects_unregistered_types(self):
    with self.assertRaisesRegex(TypeError, "default_collate"):
      torch_batch.default_collate([_Unregistered(0), _Unregistered(1)])

  def test_rejects_subclasses_of_registered_types(self):
    # `torch.utils._pytree` treats a subclass of a registered type as a leaf.
    with self.assertRaisesRegex(TypeError, "default_collate"):
      torch_batch.default_collate(
          [_SampleSubclass(0, 0), _SampleSubclass(1, 1)]
      )

  @parameterized.named_parameters(
      (
          "unregistered_subclass_second",
          lambda: [_Sample(1, 1), _SampleSubclass(2, 2, 2)],
      ),
      (
          "unregistered_subclass_first",
          lambda: [_SampleSubclass(2, 2, 2), _Sample(1, 1)],
      ),
      (
          "registered_subclass_second",
          lambda: [_Sample(1, 1), _RegisteredSampleSubclass(2, 2, 2)],
      ),
      (
          "registered_subclass_first",
          lambda: [_RegisteredSampleSubclass(2, 2, 2), _Sample(1, 1)],
      ),
      ("none_second", lambda: [_Sample(1, 1), None]),
  )
  def test_rejects_elements_of_different_types(self, make_elements):
    # Collating them as the first element would drop the fields of a subclass.
    with self.assertRaisesRegex(TypeError, "should have the same type"):
      torch_batch.default_collate(make_elements())

  def test_rejects_none_before_registered_type(self):
    # `collate` chooses the collate function from the first element, `None`.
    with self.assertRaisesRegex(TypeError, "default_collate"):
      torch_batch.default_collate([None, _Sample(1, 1)])

  def test_collates_registered_subclass(self):
    batch = torch_batch.default_collate(
        [_RegisteredSampleSubclass(i, i, i) for i in range(2)]
    )

    self.assertIsInstance(batch, _RegisteredSampleSubclass)
    self.assertEqual(batch.extra.tolist(), [0, 1])

  def test_collates_types_registered_after_a_call(self):
    elements = [_RegisteredLater(i) for i in range(2)]
    with self.assertRaisesRegex(TypeError, "default_collate"):
      torch_batch.default_collate(elements)

    torch_pytree.register_dataclass(_RegisteredLater)
    batch = torch_batch.default_collate(elements)

    self.assertIsInstance(batch, _RegisteredLater)
    self.assertEqual(batch.label.tolist(), [0, 1])

  def test_reuses_custom_types_while_registry_is_unchanged(self):
    from torch.utils.data._utils import collate as torch_collate  # pylint: disable=g-import-not-at-top

    first = torch_batch._custom_pytree_types(torch_collate)  # pylint: disable=protected-access
    with mock.patch.object(
        torch_batch, "_is_collated_by_torch", autospec=True
    ) as is_collated_by_torch:
      second = torch_batch._custom_pytree_types(torch_collate)  # pylint: disable=protected-access

    self.assertIs(second, first)
    is_collated_by_torch.assert_not_called()

  def test_reads_registry_under_its_lock(self):
    from torch.utils.data._utils import collate as torch_collate  # pylint: disable=g-import-not-at-top

    lock = mock.MagicMock(wraps=torch_pytree._NODE_REGISTRY_LOCK)  # pylint: disable=protected-access
    with mock.patch.object(torch_pytree, "_NODE_REGISTRY_LOCK", lock):
      torch_batch._custom_pytree_types(torch_collate)  # pylint: disable=protected-access

    lock.__enter__.assert_called_once()

  def test_output_spec_has_batch_dimension(self):
    spec = base.ShapeDtypeStruct(shape=(3,), dtype=np.float32)

    self.assertEqual(
        torch_batch.default_collate.output_spec(
            spec, batch_size=4, drop_remainder=True
        ),
        base.ShapeDtypeStruct(shape=(4, 3), dtype=np.float32),
    )
    self.assertEqual(
        torch_batch.default_collate.output_spec(
            spec, batch_size=4, drop_remainder=False
        ),
        base.ShapeDtypeStruct(shape=(None, 3), dtype=np.float32),
    )

  def test_output_spec_traverses_registered_types(self):
    def spec(*shape: int) -> base.ShapeDtypeStruct:
      return base.ShapeDtypeStruct(shape=shape, dtype=np.float32)

    element_spec = {
        "sample": _Sample(
            img=spec(3), label=_Sample(img=(spec(), spec(2)), label=spec())
        ),
        "constant": _Constant(7),
        "pair": _Pair(spec(1), spec()),
    }

    self.assertEqual(
        torch_batch.default_collate.output_spec(
            element_spec, batch_size=4, drop_remainder=True
        ),
        {
            # A tuple is collated into a list in a registered type too.
            "sample": _Sample(
                img=spec(4, 3),
                label=_Sample(img=[spec(4), spec(4, 2)], label=spec(4)),
            ),
            "constant": _Constant(7),
            "pair": _Pair(spec(4, 1), spec(4)),
        },
    )

  def test_is_picklable(self):
    collate = cloudpickle.loads(cloudpickle.dumps(torch_batch.default_collate))  # pylint: disable=g-unsafe-pickle-load

    batch = collate([_Sample(torch_lib.zeros(2), i) for i in range(2)])

    self.assertIsInstance(batch, _Sample)


if __name__ == "__main__":
  absltest.main()
