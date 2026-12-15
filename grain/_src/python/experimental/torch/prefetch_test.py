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
from multiprocessing import shared_memory
import os
import pickle
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import cloudpickle
import grain
import multiprocessing as mp
from grain._src.python import options as grain_options
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.experimental.torch import batch as torch_batch
from grain._src.python.experimental.torch import options as torch_options
from grain._src.python.experimental.torch import prefetch as torch_prefetch
from grain._src.python.ipc import shared_memory_array
import numpy as np

torch_lib: Any = None
torch_pytree: Any = None
try:
  import torch as torch_lib  # pylint: disable=g-import-not-at-top
  import torch.utils._pytree as torch_pytree  # pylint: disable=g-import-not-at-top
except ImportError:
  pass

tv_tensors: Any = None
try:
  from torchvision import tv_tensors  # pylint: disable=g-import-not-at-top
except ImportError:
  pass


if torch_lib is not None:

  class _TaggedTensor(torch_lib.Tensor):

    @staticmethod
    def __new__(cls, data: Any, tag: str = "default"):
      obj = torch_lib.Tensor._make_subclass(cls, data, require_grad=False)
      obj.tag = tag
      return obj


def _local_holder(tensor: Any) -> Any:
  """Returns `tensor` in an instance of a class that `pickle` cannot pickle."""

  @dataclasses.dataclass
  class Holder:  # A local class, which is pickled by value.
    tensor: Any

  return Holder(tensor)


def _worker_num_threads(_: int) -> int:
  return torch_lib.get_num_threads()


@dataclasses.dataclass
class _MainSample:
  img: Any
  label: int


@dataclasses.dataclass
class _RegisteredSample:
  img: Any
  label: Any


@dataclasses.dataclass
class _RegisteredOuter:
  sample: Any
  extra: Any


if torch_lib is not None:
  # The test runs as `__main__`, like a training script, so the workers get
  # these classes from `cloudpickle`, and their registrations with the dataset.
  torch_pytree.register_dataclass(_RegisteredSample)
  torch_pytree.register_dataclass(_RegisteredOuter)


def _set_four_threads(worker_index: int, worker_count: int) -> None:
  del worker_index, worker_count
  torch_lib.set_num_threads(4)


def _make_dtype_tensor(dtype_name: str, index: int) -> Any:
  dtype = getattr(torch_lib, dtype_name)
  if dtype == torch_lib.bool:
    return torch_lib.tensor([index % 2 == 0, index % 2 == 1], dtype=dtype)
  if dtype.is_complex:
    return torch_lib.tensor(
        [complex(float(index), 1.5), complex(-2.0, float(index))], dtype=dtype
    )
  if dtype.is_floating_point:
    return torch_lib.tensor(
        [float(index) + 0.25, float(index) - 0.5], dtype=dtype
    )
  return torch_lib.tensor([index, index + 3], dtype=dtype)


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class TorchPrefetchThreadCapTest(parameterized.TestCase):

  def test_default_caps_workers_to_one_thread_without_mutating_parent(self):
    parent_before = torch_lib.get_num_threads()
    parent_omp = os.environ.get("OMP_NUM_THREADS")
    ds = (
        dataset.MapDataset.range(4)
        .map(_worker_num_threads)
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            grain_options.MultiprocessingOptions(num_workers=2),
        )
    )
    self.assertEqual(list(ds), [1, 1, 1, 1])
    self.assertEqual(torch_lib.get_num_threads(), parent_before)
    self.assertEqual(os.environ.get("OMP_NUM_THREADS"), parent_omp)

  def test_custom_intra_op_threads_and_mkl_override(self):
    with mock.patch.dict(os.environ, {"MKL_NUM_THREADS": "8"}, clear=False):
      ds = (
          dataset.MapDataset.range(4)
          .map(_worker_num_threads)
          .to_iter_dataset()
          .pipe(
              torch_prefetch.multiprocess_prefetch,
              torch_options.MultiprocessingOptions(
                  num_workers=2, worker_intra_op_threads=2
              ),
          )
      )
      self.assertEqual(list(ds), [2, 2, 2, 2])

  def test_worker_init_sets_torch_threads_before_user_init_fn(self):
    calls = []
    with (
        mock.patch.dict(os.environ, clear=False),
        mock.patch.object(
            torch_lib,
            "set_num_threads",
            side_effect=lambda n: calls.append(("set_num_threads", n)),
        ),
    ):
      torch_prefetch._torch_worker_init(  # pylint: disable=protected-access
          0,
          2,
          intra_op_threads=3,
          user_init_fn=lambda index, count: calls.append(("user", index)),
      )
      self.assertEqual(os.environ["OMP_NUM_THREADS"], "3")
      self.assertEqual(os.environ["MKL_NUM_THREADS"], "3")
    self.assertEqual(calls, [("set_num_threads", 3), ("user", 0)])

  def test_user_worker_init_fn_sets_threads_when_cap_is_disabled(self):
    ds = (
        dataset.MapDataset.range(4)
        .map(_worker_num_threads)
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(
                num_workers=2, worker_intra_op_threads=None
            ),
            worker_init_fn=_set_four_threads,
        )
    )
    self.assertEqual(list(ds), [4, 4, 4, 4])

  def test_none_intra_op_threads_leaves_env_uncapped(self):
    with mock.patch.dict(
        os.environ,
        {"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3"},
        clear=False,
    ):
      ds = (
          dataset.MapDataset.range(2)
          .map(_worker_num_threads)
          .to_iter_dataset()
          .pipe(
              torch_prefetch.multiprocess_prefetch,
              torch_options.MultiprocessingOptions(
                  num_workers=1, worker_intra_op_threads=None
              ),
          )
      )
      self.assertEqual(list(ds), [3, 3])

  def test_invalid_worker_intra_op_threads_raises(self):
    with self.assertRaisesRegex(ValueError, "worker_intra_op_threads"):
      torch_options.MultiprocessingOptions(
          num_workers=2, worker_intra_op_threads=0
      )


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class TorchPrefetchIpcTest(parameterized.TestCase):

  @parameterized.parameters(
      "float32",
      "float16",
      "bfloat16",
      "int8",
      "int32",
      "int64",
      "uint8",
      "bool",
      "complex64",
  )
  def test_round_trip_dtypes(self, dtype_name: str):
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: _make_dtype_tensor(dtype_name, i))
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )
    results = list(ds)
    self.assertLen(results, 4)
    for i, actual in enumerate(results):
      expected = _make_dtype_tensor(dtype_name, i)
      self.assertEqual(actual.dtype, expected.dtype)
      self.assertEqual(actual.shape, expected.shape)
      self.assertTrue(torch_lib.equal(actual, expected))

  def test_encode_leaf_shares_memory_and_keeps_dtype_except_for_bfloat16(self):
    tensor = torch_lib.zeros((2, 3), dtype=torch_lib.float32)
    encoded = torch_prefetch._encode_leaf(tensor)  # pylint: disable=protected-access
    self.assertEqual(encoded.data.dtype, np.float32)
    self.assertEqual(encoded.data.shape, (2, 3))
    self.assertEqual(encoded.data.ctypes.data, tensor.data_ptr())
    # NumPy has no `bfloat16`, so the bits are passed as `int16`.
    tensor = torch_lib.zeros((2, 3), dtype=torch_lib.bfloat16)
    encoded = torch_prefetch._encode_leaf(tensor)  # pylint: disable=protected-access
    self.assertEqual(encoded.data.dtype, np.int16)
    self.assertEqual(encoded.data.shape, (2, 3))
    self.assertEqual(encoded.data.ctypes.data, tensor.data_ptr())

  def test_encode_leaf_keeps_tensor_of_dtype_without_numpy_equivalent(self):
    tensor = torch_lib.empty((2,), dtype=torch_lib.complex32)
    self.assertIs(torch_prefetch._encode_leaf(tensor), tensor)  # pylint: disable=protected-access

  def test_plain_tensor_keeps_attributes(self):
    tensor = torch_lib.zeros(2)
    tensor.sample_id = 7
    buffer = torch_lib.nn.Buffer(torch_lib.zeros(2))
    encoded_tensor = torch_prefetch._encode_leaf(tensor)  # pylint: disable=protected-access
    encoded_buffer = torch_prefetch._encode_leaf(buffer)  # pylint: disable=protected-access
    self.assertIsInstance(encoded_tensor, torch_prefetch._IpcTensor)  # pylint: disable=protected-access
    self.assertIsInstance(encoded_buffer, torch_prefetch._IpcTensor)  # pylint: disable=protected-access

    decoded_tensor = torch_prefetch._decode_leaf(encoded_tensor)  # pylint: disable=protected-access
    decoded_buffer = torch_prefetch._decode_leaf(encoded_buffer)  # pylint: disable=protected-access

    self.assertEqual(decoded_tensor.sample_id, 7)
    self.assertIsInstance(decoded_buffer, torch_lib.nn.Buffer)

  def test_encode_leaf_keeps_subclass_with_state_outside_dict(self):
    class SlottedTensor(torch_lib.Tensor):
      __slots__ = ("tag",)

    class CustomPickleTensor(torch_lib.Tensor):

      def __getstate__(self) -> dict[str, Any]:
        return {"tag": "custom"}

    slotted = torch_lib.zeros(2).as_subclass(SlottedTensor)
    custom_pickle = torch_lib.zeros(2).as_subclass(CustomPickleTensor)

    # Such tensors are not encoded, so that pickle carries their state.
    self.assertIs(torch_prefetch._encode_leaf(slotted), slotted)  # pylint: disable=protected-access
    self.assertIs(torch_prefetch._encode_leaf(custom_pickle), custom_pickle)  # pylint: disable=protected-access

  def test_plain_tensor_keeps_attributes_through_mp_prefetch(self):
    def make_items(i: int) -> dict[str, Any]:
      tensor = torch_lib.tensor([float(i)])
      tensor.sample_id = i
      return {
          "tensor": tensor,
          "buffer": torch_lib.nn.Buffer(torch_lib.tensor([float(i)])),
      }

    ds = (
        dataset.MapDataset.range(4)
        .map(make_items)
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )
    results = list(ds)

    self.assertLen(results, 4)
    for i, item in enumerate(results):
      self.assertEqual(item["tensor"].sample_id, i)
      self.assertIsInstance(item["buffer"], torch_lib.nn.Buffer)

  def _round_trip(self, element: Any, min_shm_size: int = 0) -> Any:
    """Pickles `element` as a worker does and unpickles it as the main does."""
    pickled = torch_prefetch._pickle_element(element, min_shm_size)  # pylint: disable=protected-access
    # Grain's queue and `open_from_shm` do this between the two processes.
    pickled = shared_memory_array.open_from_shm(
        pickle.loads(pickle.dumps(pickled))  # pylint: disable=g-unsafe-pickle-load
    )
    return torch_prefetch._unpickle_element(pickled)  # pylint: disable=protected-access

  def test_pickle_element_round_trips_through_shared_memory(self):
    element = {"array": np.arange(3), "label": 1}

    pickled = torch_prefetch._pickle_element(element, min_shm_size=0)  # pylint: disable=protected-access
    self.assertLen(pickled.shm, 1)
    shared_memory_array.unlink_shm(pickled)
    unpickled = self._round_trip(element)

    self.assertIsInstance(
        unpickled["array"], shared_memory_array.SharedMemoryArray
    )
    np.testing.assert_array_equal(unpickled["array"], element["array"])
    self.assertEqual(unpickled["label"], 1)

  def test_pickle_element_keeps_arrays_below_min_shm_size_inline(self):
    element = {"array": np.arange(3)}

    pickled = torch_prefetch._pickle_element(element, min_shm_size=1 << 20)  # pylint: disable=protected-access
    unpickled = self._round_trip(element, min_shm_size=1 << 20)

    self.assertEmpty(pickled.shm)
    self.assertNotIsInstance(
        unpickled["array"], shared_memory_array.SharedMemoryArray
    )
    np.testing.assert_array_equal(unpickled["array"], element["array"])

  def test_pickle_element_pickles_local_classes_by_value(self):
    class Local:  # `pickle` cannot pickle the instances of a local class.

      def __init__(self, value: int):
        self.value = value

    unpickled = self._round_trip(Local(3))

    self.assertIsInstance(unpickled, Local)
    self.assertEqual(unpickled.value, 3)

  def test_pickle_element_raises_on_unpicklable_element(self):
    with self.assertRaisesRegex(pickle.PicklingError, "cannot be pickled"):
      torch_prefetch._pickle_element({"lock": threading.Lock()}, 0)  # pylint: disable=protected-access

  def test_pickle_element_raises_on_objects_in_object_arrays(self):
    # `copy_to_shm` does not move arrays of Python objects to shared memory, so
    # their objects are pickled.
    objects = np.empty(1, dtype=object)
    objects[0] = threading.Lock()

    with self.assertRaisesRegex(pickle.PicklingError, "cannot be pickled"):
      torch_prefetch._pickle_element(  # pylint: disable=protected-access
          {"objects": objects, "numbers": np.arange(3)}, 0
      )

  def test_pickle_element_unlinks_shared_memory_when_it_raises(self):
    copied = []
    original_copy_to_shm = shared_memory_array.copy_to_shm

    def copy_to_shm(*args, **kwargs):
      copied.append(original_copy_to_shm(*args, **kwargs))
      return copied[-1]

    with mock.patch.object(shared_memory_array, "copy_to_shm", copy_to_shm):
      with self.assertRaisesRegex(pickle.PicklingError, "cannot be pickled"):
        torch_prefetch._pickle_element(  # pylint: disable=protected-access
            {"array": np.zeros(1024), "lock": threading.Lock()}, 0
        )

    metadata = copied[0]["array"]
    self.assertIsInstance(
        metadata, shared_memory_array.SharedMemoryArrayMetadata
    )
    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(metadata.name)

  def test_pickle_element_unlinks_shared_memory_of_registered_types(self):
    copied = []
    original_copy_to_shm = shared_memory_array.copy_to_shm

    def copy_to_shm(*args, **kwargs):
      copied.append(original_copy_to_shm(*args, **kwargs))
      return copied[-1]

    element = torch_prefetch._encode_element(  # pylint: disable=protected-access
        _RegisteredSample(torch_lib.zeros(1024), threading.Lock())
    )
    with mock.patch.object(shared_memory_array, "copy_to_shm", copy_to_shm):
      with self.assertRaisesRegex(pickle.PicklingError, "cannot be pickled"):
        torch_prefetch._pickle_element(element, 0)  # pylint: disable=protected-access

    metadata = copied[0].children[0].data
    self.assertIsInstance(
        metadata, shared_memory_array.SharedMemoryArrayMetadata
    )
    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(metadata.name)

  @parameterized.named_parameters(
      ("in_dict", lambda t: {"tensor": t}),
      # An unregistered dataclass is a leaf, so `_encode_element` does not see
      # its tensors, and a local class is pickled by value.
      ("in_local_class", _local_holder),
      ("in_registered_dataclass", lambda t: _RegisteredSample(t, 0)),
  )
  def test_pickle_element_raises_for_non_leaf_tensor_that_requires_grad(
      self, make_element
  ):
    # Like `multiprocessing`, `_pickle_element` refuses to pass such a tensor,
    # instead of dropping its `grad_fn`.
    tensor = torch_lib.ones(2, requires_grad=True) * 2
    element = torch_prefetch._encode_element(make_element(tensor))  # pylint: disable=protected-access

    with self.assertRaisesRegex(pickle.PicklingError, "requires_grad"):
      torch_prefetch._pickle_element(element, 0)  # pylint: disable=protected-access

  def test_pickle_element_copies_tensors_that_are_not_encoded(self):
    # PyTorch's `multiprocessing` reducers would pass the tensor as a file
    # descriptor that the main process fetches from the worker, which may have
    # exited by then. The tensor is copied instead.
    tensor = torch_lib.arange(3)

    pickled = torch_prefetch._pickle_element(_local_holder(tensor), 0)  # pylint: disable=protected-access
    unpickled = torch_prefetch._unpickle_element(pickled)  # pylint: disable=protected-access

    self.assertEqual(pickled.shm, ())
    self.assertEqual(unpickled.tensor.tolist(), [0, 1, 2])
    self.assertNotEqual(
        unpickled.tensor.untyped_storage().data_ptr(),
        tensor.untyped_storage().data_ptr(),
    )

  def test_unpicklable_element_raises_through_mp_prefetch(self):
    # The queue between a worker and the main process used to drop such an
    # element without an error, so the iterator ended early.
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: {"lock": threading.Lock(), "index": i})
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )

    with self.assertRaisesRegex(pickle.PicklingError, "cannot be pickled"):
      list(ds)

  def test_class_defined_in_main_through_mp_prefetch(self):
    # The test runs as `__main__`, like a training script. The workers get
    # `_MainSample` from `cloudpickle` with the dataset, and `pickle` cannot
    # pickle its instances in the workers.
    self.assertEqual(_MainSample.__module__, "__main__")
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: _MainSample(torch_lib.full((2,), i), i))
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )
    results = list(ds)

    self.assertLen(results, 4)
    for i, sample in enumerate(results):
      self.assertIsInstance(sample, _MainSample)
      self.assertEqual(sample.img.tolist(), [i, i])
      self.assertEqual(sample.label, i)

  def _prefetch_and_record_shared_tensors(
      self, make_element: Any, num_elements: int = 4
  ) -> tuple[list[Any], list[Any]]:
    """Returns the elements of `mp_prefetch` and their shared memory tensors.

    Args:
      make_element: Returns the element of an index.
      num_elements: The number of elements.

    Returns:
      The elements, and the decoded tensors that share their memory with a
      `SharedMemoryArray` from a worker.
    """
    decode_leaf = torch_prefetch._decode_leaf  # pylint: disable=protected-access
    shared = []

    def record_and_decode(leaf: Any) -> Any:
      decoded = decode_leaf(leaf)
      if isinstance(leaf, torch_prefetch._IpcTensor) and isinstance(  # pylint: disable=protected-access
          leaf.data, shared_memory_array.SharedMemoryArray
      ):
        self.assertEqual(decoded.data_ptr(), leaf.data.ctypes.data)
        shared.append(decoded)
      return decoded

    ds = (
        dataset.MapDataset.range(num_elements)
        .map(make_element)
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )
    with mock.patch.object(torch_prefetch, "_decode_leaf", record_and_decode):
      results = list(ds)
    return results, shared

  def _assert_shared(self, tensor: Any, shared: list[Any]) -> None:
    self.assertTrue(
        any(tensor is t for t in shared),
        msg=f"{tensor} does not share memory with a SharedMemoryArray.",
    )

  def test_registered_dataclass_through_shared_memory(self):
    # The workers get `_RegisteredSample` from `cloudpickle`, as another class
    # than the one that the main process registered, and register it from the
    # registration of the main process.
    self.assertEqual(_RegisteredSample.__module__, "__main__")
    results, shared = self._prefetch_and_record_shared_tensors(
        lambda i: _RegisteredSample(
            torch_lib.full((4,), i, dtype=torch_lib.float32),
            torch_lib.tensor(i),
        )
    )

    self.assertLen(results, 4)
    for i, sample in enumerate(results):
      self.assertIs(type(sample), _RegisteredSample)
      self.assertEqual(sample.img.tolist(), [i] * 4)
      self.assertEqual(sample.label.item(), i)
      self._assert_shared(sample.img, shared)
      self._assert_shared(sample.label, shared)

  def test_local_registered_class_through_shared_memory(self):
    @dataclasses.dataclass
    class LocalSample:  # Pickled by value, as a class defined in `__main__`.
      img: Any
      label: Any = None

    torch_pytree.register_dataclass(LocalSample)
    results, shared = self._prefetch_and_record_shared_tensors(
        lambda i: LocalSample(torch_lib.full((2,), i))
    )

    self.assertLen(results, 4)
    for i, sample in enumerate(results):
      self.assertIs(type(sample), LocalSample)
      self.assertEqual(sample.img.tolist(), [i, i])
      self.assertIsNone(sample.label)
      self._assert_shared(sample.img, shared)

  def test_unpicklable_registration_does_not_break_mp_prefetch(self):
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
    results, shared = self._prefetch_and_record_shared_tensors(
        lambda i: _RegisteredSample(torch_lib.full((2,), i), i)
    )

    self.assertLen(results, 4)
    for i, sample in enumerate(results):
      self.assertEqual(sample.img.tolist(), [i, i])
      self._assert_shared(sample.img, shared)

  def test_nested_registered_types_through_shared_memory(self):
    results, shared = self._prefetch_and_record_shared_tensors(
        lambda i: _RegisteredOuter(
            sample=_RegisteredSample(torch_lib.full((2,), i), i),
            extra=[torch_lib.full((3,), -i), _RegisteredSample(None, i)],
        )
    )

    self.assertLen(results, 4)
    for i, outer in enumerate(results):
      self.assertIs(type(outer), _RegisteredOuter)
      self.assertIs(type(outer.sample), _RegisteredSample)
      self.assertEqual(outer.sample.img.tolist(), [i, i])
      self.assertEqual(outer.sample.label, i)
      self.assertEqual(outer.extra[0].tolist(), [-i] * 3)
      self.assertEqual(outer.extra[1], _RegisteredSample(None, i))
      self._assert_shared(outer.sample.img, shared)
      self._assert_shared(outer.extra[0], shared)

  def test_dict_with_registered_dataclass_through_shared_memory(self):
    def make_element(i: int) -> dict[str, Any]:
      return {
          "sample": _RegisteredSample(torch_lib.full((2,), i), f"item_{i}"),
          "pair": (
              torch_lib.tensor([i]),
              _RegisteredSample(i, np.arange(i + 1)),
          ),
          "array": np.full((3,), i),
          "label": i,
      }

    results, shared = self._prefetch_and_record_shared_tensors(make_element)

    self.assertLen(results, 4)
    for i, element in enumerate(results):
      self.assertEqual(set(element), {"sample", "pair", "array", "label"})
      self.assertEqual(element["sample"].img.tolist(), [i, i])
      self.assertEqual(element["sample"].label, f"item_{i}")
      self.assertEqual(element["pair"][0].tolist(), [i])
      self.assertEqual(element["pair"][1].img, i)
      # The NumPy arrays in a registered type go through shared memory too.
      self.assertIsInstance(
          element["pair"][1].label, shared_memory_array.SharedMemoryArray
      )
      np.testing.assert_array_equal(element["pair"][1].label, np.arange(i + 1))
      self.assertIsInstance(
          element["array"], shared_memory_array.SharedMemoryArray
      )
      self.assertEqual(element["label"], i)
      self._assert_shared(element["sample"].img, shared)
      self._assert_shared(element["pair"][0], shared)

  def test_workers_collate_registered_class_defined_in_main(self):
    # The workers register `_RegisteredSample` before they iterate, so that
    # `default_collate` collates it in the workers too.
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: _RegisteredSample(torch_lib.full((2,), i), i))
        .batch(2, batch_fn=torch_batch.default_collate)
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )
    results = list(ds)

    self.assertLen(results, 2)
    for i, batch in enumerate(results):
      self.assertIs(type(batch), _RegisteredSample)
      self.assertEqual(batch.img.tolist(), [[2 * i] * 2, [2 * i + 1] * 2])
      self.assertEqual(batch.label.tolist(), [2 * i, 2 * i + 1])

  def test_requires_grad_tensor_in_registered_dataclass_is_pickled(self):
    results, shared = self._prefetch_and_record_shared_tensors(
        lambda i: _RegisteredSample(
            torch_lib.tensor([float(i)], requires_grad=True),
            torch_lib.tensor([i]),
        )
    )

    self.assertLen(results, 4)
    for i, sample in enumerate(results):
      self.assertTrue(sample.img.requires_grad)
      self.assertEqual(sample.img.tolist(), [float(i)])
      self.assertFalse(any(sample.img is t for t in shared))
      self._assert_shared(sample.label, shared)

  def test_encode_element_keeps_elements_without_registered_types(self):
    tensor = torch_lib.arange(3)
    element = {"tensor": tensor, "pair": (1, [np.arange(2)]), "none": None}

    encoded = torch_prefetch._encode_element(element)  # pylint: disable=protected-access

    self.assertEqual(set(encoded), {"tensor", "pair", "none"})
    self.assertIs(type(encoded["tensor"]), torch_prefetch._IpcTensor)  # pylint: disable=protected-access
    self.assertEqual(encoded["pair"][0], 1)
    self.assertIs(encoded["pair"][1][0], element["pair"][1][0])
    self.assertIsNone(encoded["none"])

  def test_registered_dataclass_round_trips_with_min_shm_size(self):
    small = torch_lib.full((4,), 1, dtype=torch_lib.float32)  # 16 bytes
    large = torch_lib.full((1024,), 2, dtype=torch_lib.float32)  # 4096 bytes
    encoded = torch_prefetch._encode_element(_RegisteredSample(small, large))  # pylint: disable=protected-access
    self.assertIs(type(encoded), torch_prefetch._TorchNode)  # pylint: disable=protected-access

    unpickled = self._round_trip(encoded, min_shm_size=256)

    # The tree spec is pickled with the element, and `min_shm_size` applies to
    # the tensors of the registered type.
    self.assertIs(type(unpickled), torch_prefetch._TorchNode)  # pylint: disable=protected-access
    small_data, large_data = (leaf.data for leaf in unpickled.children)
    self.assertNotIsInstance(small_data, shared_memory_array.SharedMemoryArray)
    self.assertIsInstance(large_data, shared_memory_array.SharedMemoryArray)
    decoded = torch_prefetch._decode_element(unpickled)  # pylint: disable=protected-access
    self.assertIs(type(decoded), _RegisteredSample)
    self.assertTrue(torch_lib.equal(decoded.img, small))
    self.assertTrue(torch_lib.equal(decoded.label, large))
    self.assertEqual(decoded.label.data_ptr(), large_data.ctypes.data)

  def test_encode_dataset_pickles_pytree_registrations(self):
    ds = torch_prefetch._TorchIpcEncodeIterDataset(  # pylint: disable=protected-access
        dataset.MapDataset.range(2).to_iter_dataset()
    )

    state = ds.__getstate__()
    # The state, with the registrations, can be pickled to the workers.
    cloudpickle.dumps(state)
    # As the worker does after it unpickles the dataset. The workers unpickle
    # it for real in the tests that run `mp_prefetch`.
    restored = object.__new__(type(ds))
    restored.__setstate__(state)

    self.assertIn(
        _RegisteredSample,
        [node_def.type for node_def in state["_pytree_node_defs"]],
    )
    self.assertNotIn("_pytree_node_defs", vars(restored))
    self.assertEqual(
        [torch_prefetch._unpickle_element(element) for element in restored],  # pylint: disable=protected-access
        [0, 1],
    )

  def test_special_shapes_non_contiguous_neg_and_conj(self):
    def make_special(i: int) -> dict[str, Any]:
      mat = torch_lib.arange(6, dtype=torch_lib.float32).reshape(2, 3) + i
      comp = torch_lib.tensor(
          [complex(float(i), 2.0)], dtype=torch_lib.complex64
      )
      return {
          "scalar": torch_lib.tensor(i, dtype=torch_lib.int64),
          "scalar_bfloat16": torch_lib.tensor(i, dtype=torch_lib.bfloat16),
          "empty": torch_lib.zeros((0, 3), dtype=torch_lib.bfloat16),
          "transposed": mat.t(),
          "neg": -mat,
          "conj": comp.conj(),
      }

    ds = (
        dataset.MapDataset.range(4)
        .map(make_special)
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )
    results = list(ds)
    self.assertLen(results, 4)
    for i, got in enumerate(results):
      want = make_special(i)
      for key in want:
        self.assertTrue(torch_lib.equal(got[key], want[key]), msg=key)

  def test_min_shm_size_controls_inline_vs_shared_memory_backing(self):
    def make_pair(i: int) -> tuple[Any, Any]:
      small = torch_lib.full((4,), i, dtype=torch_lib.float32)  # 16 bytes
      large = torch_lib.full((1024,), i, dtype=torch_lib.float32)  # 4096 bytes
      return small, large

    decode_leaf = torch_prefetch._decode_leaf  # pylint: disable=protected-access

    # Returns the first element of the pipeline and, for each of its tensors,
    # its size and whether it arrived backed by a `SharedMemoryArray`.
    def first_element(
        options: base.DatasetOptions,
    ) -> tuple[Any, list[tuple[int, bool]]]:
      iter_ds = (
          dataset.MapDataset.range(4)
          .map(make_pair)
          .to_iter_dataset()
          .pipe(
              torch_prefetch.multiprocess_prefetch,
              torch_options.MultiprocessingOptions(num_workers=2),
          )
      )
      iter_ds = dataset.WithOptionsIterDataset(iter_ds, options)
      arrived: list[tuple[int, bool]] = []

      def record_and_decode(leaf: Any) -> Any:
        arrived.append((
            leaf.data.nbytes,
            isinstance(leaf.data, shared_memory_array.SharedMemoryArray),
        ))
        return decode_leaf(leaf)

      with mock.patch.object(torch_prefetch, "_decode_leaf", record_and_decode):
        element = next(iter(iter_ds))
      return element, arrived

    # By default, `min_shm_size` is 0 and all tensors go through shared memory.
    _, arrived = first_element(base.DatasetOptions())
    self.assertEqual(arrived, [(16, True), (4096, True)])

    # With `min_shm_size=256`, the small tensor (16 bytes) is pickled with the
    # element instead. The large tensor still goes through shared memory.
    (small_out, large_out), arrived = first_element(
        base.DatasetOptions(min_shm_size=256)
    )
    self.assertEqual(arrived, [(16, False), (4096, True)])
    self.assertTrue(
        torch_lib.equal(
            small_out, torch_lib.zeros((4,), dtype=torch_lib.float32)
        )
    )
    self.assertTrue(
        torch_lib.equal(
            large_out, torch_lib.zeros((1024,), dtype=torch_lib.float32)
        )
    )
    # Verify via _decode_leaf directly that SharedMemoryArray stays zero-copy:
    shm_arr = shared_memory_array.SharedMemoryArray((8,), dtype=np.uint8)
    shm_arr.unlink_on_del()
    shm_arr[:] = 1
    decoded = torch_prefetch._decode_leaf(  # pylint: disable=protected-access
        torch_prefetch._IpcTensor(  # pylint: disable=protected-access
            data=shm_arr,
            meta=torch_prefetch._TensorMeta(  # pylint: disable=protected-access
                dtype=torch_lib.uint8,
                tensor_cls=torch_lib.Tensor,
                attrs=None,
            ),
        )
    )
    self.assertEqual(decoded.data_ptr(), shm_arr.ctypes.data)

  def test_tensor_subclass_keeps_type_and_attributes(self):
    sub = _TaggedTensor(
        torch_lib.tensor([1.0, 2.0], dtype=torch_lib.bfloat16), tag="sample"
    )

    # A worker pickles the encoded tensor to send it to the main process. This
    # is done here rather than through `mp_prefetch`, because a worker cannot
    # pickle an instance of a class that is defined in `__main__`.
    encoded = pickle.loads(pickle.dumps(torch_prefetch._encode_leaf(sub)))  # pylint: disable=protected-access,g-unsafe-pickle-load
    decoded = torch_prefetch._decode_leaf(encoded)  # pylint: disable=protected-access

    self.assertIs(type(decoded), _TaggedTensor)
    self.assertEqual(decoded.tag, "sample")
    self.assertEqual(decoded.dtype, torch_lib.bfloat16)
    self.assertTrue(torch_lib.equal(decoded, sub))

  def test_requires_grad_tensor_falls_back_to_pickling(self):
    def make_items(i: int) -> dict[str, Any]:
      grad_t = torch_lib.tensor([float(i)], requires_grad=True)
      return {"grad": grad_t, "label": f"item_{i}"}

    ds = (
        dataset.MapDataset.range(4)
        .map(make_items)
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )
    results = list(ds)

    self.assertLen(results, 4)
    for i, item in enumerate(results):
      self.assertTrue(item["grad"].requires_grad)
      self.assertEqual(item["grad"].tolist(), [float(i)])
      self.assertEqual(item["label"], f"item_{i}")

  @absltest.skipIf(tv_tensors is None, "torchvision is not available.")
  def test_torchvision_tv_tensors_keep_type_and_metadata(self):
    def make_items(i: int) -> dict[str, Any]:
      return {
          "image": tv_tensors.Image(
              torch_lib.full((3, 4, 4), i, dtype=torch_lib.uint8)
          ),
          "boxes": tv_tensors.BoundingBoxes(
              torch_lib.tensor([[0, 0, i + 1, i + 1]]),
              format=tv_tensors.BoundingBoxFormat.XYXY,
              canvas_size=(4, 4),
          ),
          "mask": tv_tensors.Mask(
              torch_lib.zeros((4, 4), dtype=torch_lib.bool)
          ),
      }

    # `tv_tensors` take the shared-memory path rather than torch's own pickling.
    for leaf in make_items(0).values():
      self.assertIsInstance(
          torch_prefetch._encode_leaf(leaf),  # pylint: disable=protected-access
          torch_prefetch._IpcTensor,  # pylint: disable=protected-access
      )

    ds = (
        dataset.MapDataset.range(4)
        .map(make_items)
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )
    results = list(ds)
    self.assertLen(results, 4)
    for i, item in enumerate(results):
      self.assertIs(type(item["image"]), tv_tensors.Image)
      self.assertTrue(
          torch_lib.equal(
              item["image"], torch_lib.full((3, 4, 4), i, dtype=torch_lib.uint8)
          )
      )
      self.assertIs(type(item["boxes"]), tv_tensors.BoundingBoxes)
      self.assertEqual(item["boxes"].format, tv_tensors.BoundingBoxFormat.XYXY)
      self.assertEqual(item["boxes"].canvas_size, (4, 4))
      self.assertEqual(item["boxes"].tolist(), [[0, 0, i + 1, i + 1]])
      self.assertIs(type(item["mask"]), tv_tensors.Mask)

  def test_checkpoint_interoperability_with_plain_mp_prefetch(self):
    base_iter_ds = (
        dataset.MapDataset.range(12)
        .map(lambda i: torch_lib.tensor([i, i * 10]))
        .to_iter_dataset()
    )
    plain_ds = base_iter_ds.mp_prefetch(
        grain_options.MultiprocessingOptions(num_workers=2)
    )
    torch_ds = torch_prefetch.multiprocess_prefetch(
        base_iter_ds, torch_options.MultiprocessingOptions(num_workers=2)
    )

    plain_it = iter(plain_ds)
    for _ in range(5):
      next(plain_it)
    state = plain_it.get_state()
    expected_rest = [next(plain_it).tolist() for _ in range(7)]
    plain_it.close()

    torch_it = iter(torch_ds)
    torch_it.set_state(state)
    actual_rest = [t.tolist() for t in torch_it]
    torch_it.close()
    self.assertEqual(actual_rest, expected_rest)

  def test_numpy_shared_memory_batch_output_forwarded_and_early_close(self):
    ds = (
        dataset.MapDataset.range(32)
        .map(lambda i: np.full((16,), i, dtype=np.int64))
        .to_iter_dataset()
        .batch(4)
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(
                num_workers=2, per_worker_buffer_size=4
            ),
        )
    )
    it = iter(ds)
    first_batch = next(it)
    self.assertIsInstance(first_batch, shared_memory_array.SharedMemoryArray)
    it.close()

  def test_early_break_on_tensor_pipeline_closes_cleanly(self):
    ds = (
        dataset.MapDataset.range(100)
        .map(lambda i: torch_lib.full((64,), i, dtype=torch_lib.bfloat16))
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            grain.experimental.torch.MultiprocessingOptions(
                num_workers=2, per_worker_buffer_size=4
            ),
        )
    )
    it = iter(ds)
    for step, batch in enumerate(it):
      self.assertEqual(batch.dtype, torch_lib.bfloat16)
      if step == 5:
        break
    it.close()

  def test_execution_summary_reports_spec_of_decoded_tensors(self):
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: torch_lib.full((8,), i, dtype=torch_lib.float32))
        .to_iter_dataset()
    )
    ds = dataset.WithOptionsIterDataset(
        ds,
        base.DatasetOptions(
            execution_tracking_mode=base.ExecutionTrackingMode.STAGE_TIMING
        ),
    )
    ds = torch_prefetch.multiprocess_prefetch(
        ds, torch_options.MultiprocessingOptions(num_workers=2)
    )
    it = iter(ds)
    self.assertLen(list(it), 4)

    summary = dataset.get_execution_summary(it)
    it.close()

    self.assertEqual(summary.nodes[0].output_spec, "Tensor[8]")

  def test_execution_summary_reports_spec_of_decoded_registered_type(self):
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: _RegisteredSample(torch_lib.full((8,), i), i))
        .to_iter_dataset()
    )
    ds = dataset.WithOptionsIterDataset(
        ds,
        base.DatasetOptions(
            execution_tracking_mode=base.ExecutionTrackingMode.STAGE_TIMING
        ),
    )
    ds = torch_prefetch.multiprocess_prefetch(
        ds, torch_options.MultiprocessingOptions(num_workers=2)
    )
    it = iter(ds)
    self.assertLen(list(it), 4)

    summary = dataset.get_execution_summary(it)
    it.close()

    output_spec = summary.nodes[0].output_spec
    self.assertIn("_RegisteredSample", output_spec)
    self.assertIn("Tensor[8]", output_spec)
    self.assertNotIn("_TorchNode", output_spec)


if __name__ == "__main__":
  absltest.main()
