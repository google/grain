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

import collections
import dataclasses
import functools
import os
import pickle
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import grain
import multiprocessing as mp
from grain._src.python import options as grain_options
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.experimental.torch import options as torch_options
from grain._src.python.experimental.torch import prefetch as torch_prefetch
from grain._src.python.ipc import shared_memory_array
import numpy as np

torch_lib: Any = None
try:
  import torch as torch_lib  # pylint: disable=g-import-not-at-top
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
    tensor: object

  return Holder(tensor)


def _worker_num_threads(_: int) -> int:
  return torch_lib.get_num_threads()


@dataclasses.dataclass
class _MainSample:
  img: Any
  label: int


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

  @parameterized.named_parameters(
      ("in_dict", lambda t: {"tensor": t}),
      # A dataclass is a leaf for `tree_lib`, so `_encode_leaf` does not see its
      # tensors, and a local class is pickled by value.
      ("in_local_class", _local_holder),
      # `tree_lib` only maps the values of a dictionary.
      ("as_dict_key", lambda t: {t: 1}),
  )
  def test_non_leaf_tensor_that_requires_grad_raises_through_mp_prefetch(
      self, make_element
  ):
    # Like `multiprocessing`, `mp_prefetch` refuses to pass a non-leaf tensor
    # that requires grad, instead of silently dropping its `grad_fn`.
    ds = (
        dataset.MapDataset.range(2)
        .map(lambda _: make_element(torch_lib.ones(2, requires_grad=True) * 2))
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=1),
        )
    )

    with self.assertRaisesRegex(pickle.PicklingError, "requires_grad"):
      list(ds)

  def test_check_no_non_leaf_grad_tensor_raises_for_what_is_pickled(self):
    non_leaf = torch_lib.ones(2, requires_grad=True) * 2

    class WithPrivateSlot:
      __slots__ = ("__tensor",)

      def __init__(self, tensor):
        self.__tensor = tensor  # pylint: disable=unused-private-member

    class DictSubclass(dict):
      pass

    dict_subclass = DictSubclass()
    dict_subclass.tensor = non_leaf  # pyrefly: ignore[missing-attribute]

    object_array = np.empty(1, dtype=object)
    object_array[0] = non_leaf

    leaf_with_attribute = torch_lib.ones(2, requires_grad=True)
    leaf_with_attribute.tensor = non_leaf

    encoded_with_attribute = torch_lib.ones(2)
    encoded_with_attribute.tensor = non_leaf

    cyclic = _local_holder([non_leaf])
    cyclic.itself = cyclic

    class WithMethod:

      def __init__(self, tensor):
        self.tensor = tensor

      def method(self):
        pass

    class WithClassAttribute:
      tensor = non_leaf

    class WithGetstate:

      def __getstate__(self):
        return {"tensor": torch_lib.ones(2, requires_grad=True) * 2}

    class ArrayThatCannotBePickled(np.ndarray):

      def __reduce__(self):
        raise TypeError("This array cannot be pickled.")

    elements = {
        "tensor": non_leaf,
        "dict_key": {non_leaf: 1},
        "private_slot": WithPrivateSlot(non_leaf),
        "dict_subclass_attribute": dict_subclass,
        "object_array": object_array,
        "array_dtype_metadata": np.zeros(
            2, dtype=np.dtype(np.float32, metadata={"tensor": non_leaf})
        ),
        "tensor_attribute": leaf_with_attribute,
        "encoded_tensor_attribute": torch_prefetch._encode_leaf(  # pylint: disable=protected-access
            encoded_with_attribute
        ),
        "cyclic_object": cyclic,
        "deque": collections.deque([non_leaf]),
        "partial": functools.partial(print, non_leaf),
        "closure": lambda: non_leaf,
        "bound_method": WithMethod(non_leaf).method,
        "class_attribute": WithClassAttribute(),
        "getstate": WithGetstate(),
        # Grain's `mp_prefetch` can move the array to shared memory instead of
        # pickling it, and then it pickles the tensor that comes after it.
        "after_array_that_cannot_be_pickled": {
            "array": np.zeros(4).view(ArrayThatCannotBePickled),
            "tensor": non_leaf,
        },
    }
    for name, element in elements.items():
      with self.subTest(name):
        with self.assertRaisesRegex(pickle.PicklingError, "requires_grad"):
          torch_prefetch._check_no_non_leaf_grad_tensor(element)  # pylint: disable=protected-access

  def test_check_no_non_leaf_grad_tensor_passes_what_is_not_pickled(self):
    class DetachesTensor:

      def __init__(self, tensor):
        self.tensor = tensor

      def __getstate__(self):
        return {"tensor": self.tensor.detach()}

    non_leaf = torch_lib.ones(2, requires_grad=True) * 2
    elements = {
        "leaf_that_requires_grad": torch_lib.ones(2, requires_grad=True),
        "detached_non_leaf": non_leaf.detach(),
        "non_leaf_that_getstate_detaches": DetachesTensor(non_leaf),
        # Grain's `mp_prefetch` raises the error for it.
        "cannot_be_pickled": {"lock": threading.Lock()},
    }
    for name, element in elements.items():
      with self.subTest(name):
        torch_prefetch._check_no_non_leaf_grad_tensor(element)  # pylint: disable=protected-access

  def test_check_no_non_leaf_grad_tensor_does_not_copy_data(self):
    class ArraySubclass(np.ndarray):
      pass

    written = []
    element = {
        "array": np.zeros(1 << 20, dtype=np.uint8),
        # NumPy copies the data of these two arrays when it pickles them.
        "strided_array": np.zeros(1 << 21, dtype=np.uint8)[::2],
        "array_subclass": np.zeros(1 << 20, dtype=np.uint8).view(ArraySubclass),
        # A tensor that `_encode_leaf` leaves to pickle.
        "tensor": torch_lib.zeros(1 << 18, requires_grad=True),
    }

    with mock.patch.object(
        torch_prefetch._DiscardingFile,  # pylint: disable=protected-access
        "write",
        lambda _, data: written.append(len(data)),
    ):
      torch_prefetch._check_no_non_leaf_grad_tensor(element)  # pylint: disable=protected-access

    self.assertNotEmpty(written)
    self.assertLess(sum(written), 1 << 16)

  def test_unencoded_tensors_in_local_class_pass_through_mp_prefetch(self):
    # A local class is a leaf for `tree_lib`, so `_encode_leaf` does not move
    # its tensors to shared memory. They are copied inline instead of using
    # PyTorch's `file_descriptor` sharing, which races with worker exit.
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: _local_holder(torch_lib.arange(3) + i))
        .to_iter_dataset()
        .pipe(
            torch_prefetch.multiprocess_prefetch,
            torch_options.MultiprocessingOptions(num_workers=2),
        )
    )

    results = list(ds)

    self.assertLen(results, 4)
    for i, holder in enumerate(results):
      self.assertEqual(holder.tensor.tolist(), [i, i + 1, i + 2])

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


if __name__ == "__main__":
  absltest.main()
