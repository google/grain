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
from grain._src.python import options
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset.transformations import prefetch
from grain._src.python.dataset.transformations import process_prefetch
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

  class _DispatchTensor(torch_lib.Tensor):
    """A tensor subclass that overrides `__torch_dispatch__`."""

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
      raise NotImplementedError(func)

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


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class PinnedMemoryCollateTest(parameterized.TestCase):
  """Tests collating into pinned memory with mocks, so that it runs on a CPU.

  Pinned memory needs CUDA. `torch.empty(..., pin_memory=True)` and
  `torch.Tensor.pin_memory` are replaced by functions that record the tensors
  that they return, in ordinary memory.
  """

  # pylint: disable=protected-access

  def setUp(self):
    super().setUp()
    self.device = torch_lib.device("cuda", 1)
    # The ids of the tensors that are allocated in "pinned memory".
    self.pinned_ids = set()
    self.empty_calls = []
    real_empty = torch_lib.empty

    def empty(*args, pin_memory=False, **kwargs):
      self.empty_calls.append((args, dict(kwargs, pin_memory=pin_memory)))
      out = real_empty(*args, **kwargs)
      if pin_memory:
        self.pinned_ids.add(id(out))
      return out

    def pin_memory(tensor):
      pinned = tensor.clone()
      self.pinned_ids.add(id(pinned))
      return pinned

    self.cuda_device = self.enter_context(
        mock.patch.object(torch_lib.cuda, "device")
    )
    self.enter_context(mock.patch.object(torch_lib, "empty", empty))
    # A plain function, so that it is bound to the tensor like a method.
    self.enter_context(
        mock.patch.object(torch_lib.Tensor, "pin_memory", pin_memory)
    )

  def assert_tensors_pinned(self, batch: Any) -> None:
    leaves = [
        x
        for x in torch_pytree.tree_leaves(batch)
        if isinstance(x, torch_lib.Tensor)
    ]
    self.assertNotEmpty(leaves)
    for leaf in leaves:
      self.assertIn(id(leaf), self.pinned_ids, leaf)

  @parameterized.named_parameters(
      ("tensors", lambda i: torch_lib.full((2,), i)),
      ("numbers", lambda i: i),
      ("floats", float),
      ("numpy_scalars", np.float32),
      ("arrays", lambda i: np.full((2,), i)),
      ("tuple", lambda i: (torch_lib.full((2,), i), i)),
      ("dict", lambda i: {"a": torch_lib.full((2,), i), "b": [i, i]}),
      ("named_tuple", lambda i: _Pair(torch_lib.full((2,), i), i)),
      ("registered_dataclass", lambda i: _Sample(np.full((3,), i), i)),
      (
          "nested_registered_types",
          lambda i: {"sample": _Sample(_Pair(i, [i]), {"x": i}), "id": i},
      ),
  )
  def test_collates_into_pinned_memory(self, make):
    elements = [make(i) for i in range(3)]
    collate = torch_batch._TorchDefaultCollate(pin_memory_device=self.device)

    batch = collate(elements)

    _assert_same(self, batch, torch_batch.default_collate(elements))
    self.assert_tensors_pinned(batch)
    # Pinned memory is allocated with `device` as the current CUDA device.
    self.cuda_device.assert_called_once_with(self.device)

  def test_stacks_tensors_into_pinned_output_without_copy(self):
    elements = [
        torch_lib.full((2, 3), i, dtype=torch_lib.int16) for i in range(4)
    ]
    with mock.patch.object(torch_lib, "stack", wraps=torch_lib.stack) as stack:
      batch = torch_batch._TorchDefaultCollate(pin_memory_device=self.device)(
          elements
      )

    self.assertEqual(
        self.empty_calls,
        [(
            ((4, 2, 3),),
            {"dtype": torch_lib.int16, "device": "cpu", "pin_memory": True},
        )],
    )
    stack.assert_called_once_with(elements, 0, out=batch)
    self.assertIn(id(batch), self.pinned_ids)
    self.assertTrue(torch_lib.equal(batch, torch_lib.stack(elements)))

  def test_stacks_tensors_into_promoted_dtype(self):
    elements = [
        torch_lib.ones(2, dtype=torch_lib.int32),
        torch_lib.ones(2, dtype=torch_lib.float32),
    ]

    batch = torch_batch._TorchDefaultCollate(pin_memory_device=self.device)(
        elements
    )

    self.assertEqual(batch.dtype, torch_lib.float32)
    self.assertIn(id(batch), self.pinned_ids)
    self.assertTrue(torch_lib.equal(batch, torch_lib.stack(elements)))

  def test_rejects_tensors_of_different_shapes(self):
    elements = [torch_lib.zeros(2), torch_lib.zeros(3)]

    with self.assertRaisesRegex(RuntimeError, "stack expects each tensor"):
      torch_batch._TorchDefaultCollate(pin_memory_device=self.device)(elements)

  @parameterized.named_parameters(
      (
          "quantized",
          lambda: torch_lib.quantize_per_tensor(
              torch_lib.ones(2), 0.1, 0, torch_lib.quint8
          ),
      ),
      ("meta", lambda: torch_lib.ones(2, device="meta")),
  )
  def test_does_not_pin_tensors_that_are_not_dense_cpu_tensors(self, make):
    elements = [make() for _ in range(2)]

    batch = torch_batch._TorchDefaultCollate(pin_memory_device=self.device)(
        elements
    )

    expected = torch_batch.default_collate(elements)
    self.assertIs(type(batch), type(expected))
    self.assertEqual(batch.device, expected.device)
    self.assertEqual(batch.shape, expected.shape)
    self.assertEqual(batch.dtype, expected.dtype)
    self.assertEmpty(self.pinned_ids)

  def test_does_not_pin_tensors_of_subclass_overriding_torch_dispatch(self):
    from torch.utils.data._utils import collate as torch_collate  # pylint: disable=g-import-not-at-top

    elements = [
        torch_lib.ones(2),
        torch_lib.Tensor._make_subclass(_DispatchTensor, torch_lib.ones(2)),
    ]
    # Such a tensor is not stacked here: `_DispatchTensor` does not implement
    # its operations.
    with mock.patch.object(
        torch_collate, "collate_tensor_fn", autospec=True
    ) as collate_tensor_fn:
      batch = torch_batch._collate_tensor_fn_pinned(elements)

    collate_tensor_fn.assert_called_once_with(elements, collate_fn_map=None)
    self.assertIs(batch, collate_tensor_fn.return_value)
    self.assertEmpty(self.empty_calls)

  @parameterized.named_parameters(
      ("sparse", lambda: torch_lib.ones(2).to_sparse(), "sparse"),
      (
          "nested",
          lambda: torch_lib.nested.nested_tensor([torch_lib.ones(2)]),
          "nested",
      ),
  )
  def test_rejects_tensors_as_default_collate_does(self, make, regex):
    elements = [make() for _ in range(2)]

    with self.assertRaisesRegex(RuntimeError, regex):
      torch_batch._TorchDefaultCollate(pin_memory_device=self.device)(elements)
    self.assertEmpty(self.pinned_ids)

  def test_pins_tensors_that_require_grad_without_grad_mode(self):
    elements = [torch_lib.ones(2, requires_grad=True) for _ in range(2)]

    with torch_lib.no_grad():
      batch = torch_batch._TorchDefaultCollate(pin_memory_device=self.device)(
          elements
      )

    self.assertFalse(batch.requires_grad)
    self.assertIn(id(batch), self.pinned_ids)
    self.assertEqual(batch.tolist(), [[1.0, 1.0], [1.0, 1.0]])

  def test_allocates_pinned_memory_on_cpu_with_another_default_device(self):
    elements = [{"a": torch_lib.full((2,), i), "b": i} for i in range(2)]
    collate = torch_batch._TorchDefaultCollate(pin_memory_device=self.device)

    with torch_lib.device("meta"):
      batch = collate(elements)
      expected = torch_batch.default_collate(elements)

    self.assertEqual(batch["a"].device.type, "cpu")
    self.assertIn(id(batch["a"]), self.pinned_ids)
    self.assertEqual(batch["a"].tolist(), [[0, 0], [1, 1]])
    # The default collate function creates the tensors of scalars on the
    # default device, which cannot be pinned.
    self.assertEqual(batch["b"].device, expected["b"].device)
    self.assertNotIn(id(batch["b"]), self.pinned_ids)

  def test_does_not_pin_tensors_that_require_grad(self):
    elements = [torch_lib.zeros(2, requires_grad=True) for _ in range(2)]

    batch = torch_batch._TorchDefaultCollate(pin_memory_device=self.device)(
        elements
    )

    self.assertTrue(batch.requires_grad)
    self.assertEmpty(self.pinned_ids)

  def test_keeps_collate_fns_of_users(self):
    from torch.utils.data._utils import collate as torch_collate  # pylint: disable=g-import-not-at-top

    def collate_unregistered(batch, *, collate_fn_map=None):
      del collate_fn_map
      return [e.label for e in batch]

    collate_fn_map = {
        **torch_collate.default_collate_fn_map,
        _Unregistered: collate_unregistered,
    }

    pinned_map = torch_batch._pinned_collate_fn_map(
        torch_collate, collate_fn_map
    )

    self.assertEqual(list(pinned_map), list(collate_fn_map))
    self.assertIs(pinned_map[_Unregistered], collate_unregistered)
    self.assertIs(
        pinned_map[torch_lib.Tensor], torch_batch._collate_tensor_fn_pinned
    )

  def test_default_collate_does_not_pin(self):
    batch = torch_batch.default_collate(
        [{"a": torch_lib.zeros(2), "b": i} for i in range(2)]
    )

    self.assertEqual(batch["b"].tolist(), [0, 1])
    self.assertEmpty(self.pinned_ids)
    self.assertEmpty(self.empty_calls)
    self.cuda_device.assert_not_called()

  def test_does_not_pin_in_worker_process(self):
    collate = torch_batch._TorchDefaultCollate(pin_memory_device=self.device)
    with mock.patch.object(
        process_prefetch, "is_in_worker_process", return_value=True
    ):
      batch = collate([{"a": torch_lib.zeros(2), "b": i} for i in range(2)])

    self.assertEqual(batch["b"].tolist(), [0, 1])
    self.assertEmpty(self.pinned_ids)
    self.cuda_device.assert_not_called()

  def test_pinned_collate_is_picklable(self):
    collate = cloudpickle.loads(  # pylint: disable=g-unsafe-pickle-load
        cloudpickle.dumps(
            torch_batch._TorchDefaultCollate(pin_memory_device=self.device)
        )
    )

    self.assertEqual(collate.pin_memory_device, self.device)


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class PinnedMemoryOutputTest(parameterized.TestCase):

  # pylint: disable=protected-access

  def setUp(self):
    super().setUp()
    self.device = torch_lib.device("cuda", 1)

  @parameterized.named_parameters(
      ("map", lambda: dataset.MapDataset.range(4), torch_batch.BatchMapDataset),
      (
          "iter",
          lambda: dataset.MapDataset.range(4).to_iter_dataset(),
          torch_batch.BatchIterDataset,
      ),
  )
  def test_enable_replaces_default_collate(self, make_parent, batch_cls):
    ds = batch_cls(make_parent(), 2, batch_fn=torch_batch.default_collate)

    ds.enable_pinned_memory_output(self.device, max_buffered_batches=0)

    batch_fn: Any = ds._batch_fn
    self.assertIs(type(batch_fn), torch_batch._TorchDefaultCollate)
    self.assertEqual(batch_fn.pin_memory_device, self.device)
    # The default collate function is shared by all the datasets.
    self.assertIsNone(torch_batch.default_collate.pin_memory_device)
    # The class has the name of the plain Grain class, e.g. in `__str__`.
    self.assertEqual(type(ds).__name__, batch_cls.__base__.__name__)
    self.assertIsInstance(ds, torch_batch.SupportsPinnedMemoryOutput)

  def test_enable_keeps_other_batch_fns(self):
    batch_fn = mock.Mock()
    ds = torch_batch.BatchMapDataset(
        dataset.MapDataset.range(4), 2, batch_fn=batch_fn
    )

    ds.enable_pinned_memory_output(self.device, max_buffered_batches=0)

    self.assertIs(ds._batch_fn, batch_fn)
    batch_fn.assert_not_called()

  @parameterized.named_parameters(
      ("batch", lambda ds: ds),
      ("to_iter_dataset", lambda ds: ds.to_iter_dataset()),
      ("shuffle", lambda ds: ds.shuffle(seed=0)),
      ("slice", lambda ds: ds[1:]),
      ("repeat", lambda ds: ds.repeat(2)),
      (
          "with_options_and_thread_prefetch",
          lambda ds: prefetch.ThreadPrefetchIterDataset(
              dataset.WithOptionsIterDataset(
                  ds.to_iter_dataset(), base.DatasetOptions()
              ),
              prefetch_buffer_size=2,
          ),
      ),
  )
  def test_enables_through_element_preserving_datasets(self, transform):
    batched = torch_batch.BatchMapDataset(
        dataset.MapDataset.range(8), 2, batch_fn=torch_batch.default_collate
    )

    torch_batch.maybe_enable_pinned_memory_output(
        transform(batched), self.device, max_buffered_batches=1000
    )

    batch_fn: Any = batched._batch_fn
    self.assertEqual(batch_fn.pin_memory_device, self.device)

  @parameterized.named_parameters(
      ("no_buffer", lambda ds: ds.shuffle(seed=0)[1:].repeat(2), 0, True),
      (
          "to_iter_dataset_without_threads",
          lambda ds: ds.to_iter_dataset(options.ReadOptions(num_threads=0)),
          0,
          True,
      ),
      (
          "to_iter_dataset_buffer_within_limit",
          lambda ds: ds.to_iter_dataset(
              options.ReadOptions(prefetch_buffer_size=4)
          ),
          4,
          True,
      ),
      (
          "to_iter_dataset_buffer_over_limit",
          lambda ds: ds.to_iter_dataset(
              options.ReadOptions(prefetch_buffer_size=5)
          ),
          4,
          False,
      ),
      (
          "to_iter_dataset_default_buffer",
          lambda ds: ds.to_iter_dataset(),
          4,
          False,
      ),
      (
          "buffers_add_up_within_limit",
          lambda ds: prefetch.ThreadPrefetchIterDataset(
              ds.to_iter_dataset(options.ReadOptions(prefetch_buffer_size=2)),
              prefetch_buffer_size=2,
          ),
          4,
          True,
      ),
      (
          "buffers_add_up_over_limit",
          lambda ds: prefetch.ThreadPrefetchIterDataset(
              ds.to_iter_dataset(options.ReadOptions(prefetch_buffer_size=3)),
              prefetch_buffer_size=2,
          ),
          4,
          False,
      ),
  )
  def test_limits_buffered_batches(
      self, transform, max_buffered_batches, enabled
  ):
    batched = torch_batch.BatchMapDataset(
        dataset.MapDataset.range(8), 2, batch_fn=torch_batch.default_collate
    )

    torch_batch.maybe_enable_pinned_memory_output(
        transform(batched),
        self.device,
        max_buffered_batches=max_buffered_batches,
    )

    batch_fn: Any = batched._batch_fn
    self.assertEqual(
        batch_fn.pin_memory_device, self.device if enabled else None
    )

  def test_autotuned_buffer_is_unbounded(self):
    batched = torch_batch.BatchMapDataset(
        dataset.MapDataset.range(8), 2, batch_fn=torch_batch.default_collate
    )
    # An autotuned size is not an `int`, and can grow.
    autotuned_size = mock.Mock()
    ds = prefetch.ThreadPrefetchIterDataset(
        batched.to_iter_dataset(options.ReadOptions(num_threads=0)),
        prefetch_buffer_size=2,
    )
    ds._prefetch_buffer_size = autotuned_size

    torch_batch.maybe_enable_pinned_memory_output(
        ds, self.device, max_buffered_batches=1000
    )

    self.assertIs(batched._batch_fn, torch_batch.default_collate)

  @parameterized.named_parameters(
      ("map", lambda ds: ds.map(lambda x: x)),
      ("filter", lambda ds: ds.filter(lambda x: True)),
      (
          "thread_prefetch_subclass",
          lambda ds: type(
              "_Subclass", (prefetch.ThreadPrefetchIterDataset,), {}
          )(ds.to_iter_dataset(), prefetch_buffer_size=2),
      ),
  )
  def test_stops_at_other_datasets(self, transform):
    batched = torch_batch.BatchMapDataset(
        dataset.MapDataset.range(8), 2, batch_fn=torch_batch.default_collate
    )

    torch_batch.maybe_enable_pinned_memory_output(
        transform(batched), self.device, max_buffered_batches=1000
    )

    self.assertIs(batched._batch_fn, torch_batch.default_collate)

  def test_ignores_datasets_without_batch(self):
    ds = dataset.MapDataset.range(8).to_iter_dataset()

    torch_batch.maybe_enable_pinned_memory_output(
        ds, self.device, max_buffered_batches=1000
    )


if __name__ == "__main__":
  absltest.main()
