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
import os
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import grain
import multiprocessing as mp
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset.transformations import prefetch
from grain._src.python.experimental.torch import batch as torch_batch
from grain._src.python.experimental.torch import device_put as device_put_lib
import grain.experimental.torch as grain_torch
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
  tensor: Any
  label: Any


if torch_lib is not None:
  torch_pytree.register_dataclass(_Sample)


def _make_element(i: int) -> dict[str, Any]:
  return {"tensor": torch_lib.full((2,), i), "label": i}


def _stage_timing_options() -> grain_torch.DatasetOptions:
  return grain_torch.DatasetOptions(
      execution_tracking_mode=base.ExecutionTrackingMode.STAGE_TIMING
  )


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class DevicePutTest(parameterized.TestCase):

  def test_moves_tensors_and_keeps_other_leaves(self):
    ds = grain_torch.MapDataset.range(5).map(_make_element).to_iter_dataset()

    ds = grain_torch.device_put(ds, "cpu")

    self.assertIsInstance(ds, grain_torch.IterDataset)
    elements = list(ds)
    self.assertLen(elements, 5)
    for i, element in enumerate(elements):
      self.assertEqual(element["tensor"].device.type, "cpu")
      self.assertEqual(element["tensor"].tolist(), [i, i])
      self.assertEqual(element["label"], i)

  def test_keeps_plain_grain_dataset(self):
    ds = grain.MapDataset.range(3).map(_make_element).to_iter_dataset()

    ds = grain_torch.device_put(ds, torch_lib.device("cpu"))

    self.assertNotIsInstance(ds, grain_torch.IterDataset)
    self.assertIsInstance(ds, grain.IterDataset)
    self.assertEqual([e["label"] for e in ds], [0, 1, 2])

  def test_after_mp_prefetch(self):
    ds = (
        grain_torch.MapDataset.range(8)
        .map(_make_element)
        .batch(4)
        .to_iter_dataset()
        .mp_prefetch(grain_torch.MultiprocessingOptions(num_workers=2))
    )

    ds = grain_torch.device_put(ds, "cpu")

    batches = list(ds)
    self.assertLen(batches, 2)
    self.assertEqual(batches[0]["tensor"].shape, (4, 2))
    self.assertEqual(batches[0]["label"].tolist(), [0, 1, 2, 3])

  def test_state_round_trip(self):
    ds = grain_torch.MapDataset.range(6).map(_make_element).to_iter_dataset()
    ds = grain_torch.device_put(ds, "cpu")
    it = iter(ds)
    next(it)
    state = it.get_state()
    expected = [e["label"] for e in it]

    it = iter(ds)
    it.set_state(state)

    self.assertEqual([e["label"] for e in it], expected)

  @parameterized.named_parameters(
      ("default_buffers", 4, 2),
      ("no_buffers", 0, 0),
  )
  def test_moves_tensors_to_another_device(
      self, cpu_buffer_size, device_buffer_size
  ):
    # Unlike "cpu", the "meta" device copies the tensors to another device
    # without a GPU.
    ds = grain_torch.MapDataset.range(3).map(_make_element).to_iter_dataset()

    ds = grain_torch.device_put(
        ds,
        "meta",
        cpu_buffer_size=cpu_buffer_size,
        device_buffer_size=device_buffer_size,
    )

    elements = list(ds)
    self.assertLen(elements, 3)
    for i, element in enumerate(elements):
      self.assertEqual(element["tensor"].device.type, "meta")
      self.assertEqual(element["tensor"].shape, (2,))
      self.assertEqual(element["label"], i)

  def test_moves_tensors_of_registered_dataclass(self):
    ds = (
        grain_torch.MapDataset.range(3)
        .map(lambda i: _Sample(tensor=torch_lib.full((2,), i), label=i))
        .to_iter_dataset()
    )

    ds = grain_torch.device_put(ds, "meta")

    elements = list(ds)
    self.assertEqual([type(e) for e in elements], [_Sample] * 3)
    self.assertEqual([e.tensor.device.type for e in elements], ["meta"] * 3)
    self.assertEqual([e.label for e in elements], [0, 1, 2])

  def test_stage_timing_with_tensors_not_convertible_to_numpy(self):
    # Tensors that are not on the CPU cannot be converted to NumPy arrays, which
    # the execution summary uses for the shapes of the elements.
    ds = (
        grain_torch.MapDataset.range(3)
        .map(_make_element)
        .to_iter_dataset()
        .with_options(_stage_timing_options())
    )
    ds = grain_torch.device_put(ds, "meta")
    it = iter(ds)

    self.assertLen(list(it), 3)

    summary = dataset.get_execution_summary(it)
    it.close()
    self.assertEqual(
        summary.nodes[0].output_spec,
        "{'tensor': 'Tensor[2]', 'label': 'int[]'}",
    )

  def test_rejects_map_dataset(self):
    with self.assertRaisesRegex(TypeError, "to_iter_dataset"):
      grain_torch.device_put(grain_torch.MapDataset.range(3), "cpu")  # pyrefly: ignore[no-matching-overload]


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class DevicePutCudaTest(parameterized.TestCase):
  """Tests the CUDA code paths with mocks, so that they run without a GPU."""

  # pylint: disable=protected-access

  def test_cuda_without_index_is_current_device(self):
    ds = grain_torch.MapDataset.range(3).to_iter_dataset()
    with (
        mock.patch.object(
            torch_lib.cuda, "current_device", return_value=3
        ) as current_device,
        mock.patch.object(
            device_put_lib, "_ToDevice", wraps=device_put_lib._ToDevice
        ) as to_device,
        mock.patch.object(
            device_put_lib,
            "_CudaPrefetchIterDataset",
            wraps=device_put_lib._CudaPrefetchIterDataset,
        ) as cuda_prefetch,
    ):
      grain_torch.device_put(ds, "cuda")

    current_device.assert_called_once()
    to_device.assert_called_once_with(torch_lib.device("cuda", 3))
    cuda_prefetch.assert_called_once_with(
        mock.ANY, prefetch_buffer_size=2, device=torch_lib.device("cuda", 3)
    )

  def test_cuda_with_index_is_kept(self):
    ds = grain_torch.MapDataset.range(3).to_iter_dataset()
    with (
        mock.patch.object(torch_lib.cuda, "current_device") as current_device,
        mock.patch.object(
            device_put_lib, "_ToDevice", wraps=device_put_lib._ToDevice
        ) as to_device,
    ):
      grain_torch.device_put(ds, "cuda:1")

    current_device.assert_not_called()
    to_device.assert_called_once_with(torch_lib.device("cuda", 1))

  def test_copy_from_pinned_memory_on_copy_stream(self):
    device = torch_lib.device("cuda", 3)
    tensor = mock.create_autospec(torch_lib.Tensor, instance=True)
    tensor.device = torch_lib.device("cpu")
    tensor.is_pinned.return_value = False
    pinned_tensor = tensor.pin_memory.return_value
    with (
        mock.patch.object(torch_lib.cuda, "device") as cuda_device,
        mock.patch.object(torch_lib.cuda, "stream") as cuda_stream,
        mock.patch.object(device_put_lib, "_copy_stream") as copy_stream,
    ):
      element = device_put_lib._ToDevice(device)({"tensor": tensor, "label": 1})

    self.assertEqual(
        element, {"tensor": pinned_tensor.to.return_value, "label": 1}
    )
    pinned_tensor.to.assert_called_once_with(device, non_blocking=True)
    # The current device of the thread is set, so that the pinned memory and
    # the stream are those of `device`.
    cuda_device.assert_called_once_with(device)
    copy_stream.assert_called_once_with(device)
    cuda_stream.assert_called_once_with(copy_stream.return_value)
    copy_stream.return_value.synchronize.assert_called_once()

  def test_copy_does_not_pin_tensors_that_are_pinned(self):
    device = torch_lib.device("cuda", 3)
    tensor = mock.create_autospec(torch_lib.Tensor, instance=True)
    tensor.device = torch_lib.device("cpu")
    tensor.is_pinned.return_value = True
    with (
        mock.patch.object(torch_lib.cuda, "device"),
        mock.patch.object(torch_lib.cuda, "stream"),
        mock.patch.object(device_put_lib, "_copy_stream"),
    ):
      element = device_put_lib._ToDevice(device)({"tensor": tensor})

    self.assertEqual(element, {"tensor": tensor.to.return_value})
    tensor.pin_memory.assert_not_called()
    tensor.to.assert_called_once_with(device, non_blocking=True)

  def test_copy_does_not_pin_tensors_on_a_gpu(self):
    device = torch_lib.device("cuda", 3)
    tensor = mock.create_autospec(torch_lib.Tensor, instance=True)
    tensor.device = torch_lib.device("cuda", 0)
    with (
        mock.patch.object(torch_lib.cuda, "device"),
        mock.patch.object(torch_lib.cuda, "stream"),
        mock.patch.object(device_put_lib, "_copy_stream"),
    ):
      element = device_put_lib._ToDevice(device)({"tensor": tensor})

    self.assertEqual(element, {"tensor": tensor.to.return_value})
    tensor.pin_memory.assert_not_called()
    tensor.to.assert_called_once_with(device, non_blocking=True)

  @parameterized.named_parameters(
      ("default", False, 2),
      ("thread_prefetch_injection", True, 2),
      ("stage_timing", False, 2, True),
      ("no_device_buffer", True, 0),
  )
  def test_records_stream_in_consumer_thread(
      self, inject_thread_prefetch, device_buffer_size, stage_timing=False
  ):
    ds = grain_torch.MapDataset.range(4).to_iter_dataset()
    if stage_timing:
      ds = ds.with_options(_stage_timing_options())
    record_stream_threads = []

    def record_stream(unused_self, element):
      record_stream_threads.append(threading.current_thread())
      return element

    with (
        mock.patch.object(torch_lib.cuda, "device"),
        mock.patch.object(torch_lib.cuda, "stream"),
        mock.patch.object(device_put_lib, "_copy_stream"),
        mock.patch.object(
            device_put_lib._RecordStream,
            "__call__",
            autospec=True,
            side_effect=record_stream,
        ),
        mock.patch.object(
            dataset,
            "is_thread_prefetch_injection_enrolled",
            return_value=inject_thread_prefetch,
        ),
    ):
      ds = grain_torch.device_put(
          ds, "cuda:0", device_buffer_size=device_buffer_size
      )
      it = iter(ds)
      elements = list(it)
      it.close()

    self.assertEqual(elements, [0, 1, 2, 3])
    # No prefetch thread is injected after the one that prefetches to the
    # device, so the stream is recorded in the thread that gets the elements,
    # whose current stream is the one of the computation.
    self.assertIsInstance(it, grain_torch.DatasetIterator)
    self.assertIs(type(it._parent), device_put_lib._CudaPrefetchDatasetIterator)
    self.assertEqual(record_stream_threads, [threading.main_thread()] * 4)

  def test_record_stream_on_tensors_of_device(self):
    device = torch_lib.device("cuda", 3)
    tensor = mock.create_autospec(torch_lib.Tensor, instance=True)
    tensor.device = device
    other_tensor = mock.create_autospec(torch_lib.Tensor, instance=True)
    other_tensor.device = torch_lib.device("cuda", 0)
    cpu_tensor = torch_lib.zeros((2,))
    with mock.patch.object(torch_lib.cuda, "current_stream") as current_stream:
      device_put_lib._RecordStream(device)(
          {"tensor": tensor, "other": other_tensor, "cpu": cpu_tensor}
      )

    current_stream.assert_called_once_with(device)
    tensor.record_stream.assert_called_once_with(current_stream.return_value)
    other_tensor.record_stream.assert_not_called()

  def test_copies_and_records_stream_on_tensors_in_one_pipeline(self):
    device = torch_lib.device("cuda", 0)
    copies = []

    def to(tensor, target, non_blocking=False):
      copy = mock.create_autospec(torch_lib.Tensor, instance=True)
      copy.device = target
      copies.append(
          (copy, tensor.tolist(), non_blocking, threading.current_thread())
      )
      return copy

    ds = grain_torch.MapDataset.range(3).map(_make_element).to_iter_dataset()
    with (
        mock.patch.object(torch_lib.cuda, "device"),
        mock.patch.object(torch_lib.cuda, "stream"),
        mock.patch.object(device_put_lib, "_copy_stream"),
        mock.patch.object(torch_lib.cuda, "current_stream") as current_stream,
        # Plain functions, so that they are bound to the tensor like methods.
        mock.patch.object(torch_lib.Tensor, "pin_memory", lambda t: t),
        mock.patch.object(torch_lib.Tensor, "to", to),
    ):
      elements = list(grain_torch.device_put(ds, device))

    self.assertEqual([e["label"] for e in elements], [0, 1, 2])
    self.assertEqual(
        [values for _, values, _, _ in copies], [[0, 0], [1, 1], [2, 2]]
    )
    for element, (copy, _, non_blocking, thread) in zip(elements, copies):
      # `_ToDevice` copies in the prefetch thread, and `_RecordStream` records
      # the current stream of the consumer on the copy.
      self.assertIs(element["tensor"], copy)
      self.assertTrue(non_blocking)
      self.assertIsNot(thread, threading.main_thread())
      copy.record_stream.assert_called_once_with(current_stream.return_value)
    current_stream.assert_called_with(device)

  def _batched(self) -> grain_torch.MapDataset:
    return grain_torch.MapDataset.range(8).map(_make_element).batch(4)

  def _pin_memory_device(self, batched: Any) -> Any:
    """Returns the device that the batches of `batched` are pinned for."""
    self.assertIsInstance(
        batched._inner,
        (torch_batch.BatchMapDataset, torch_batch.BatchIterDataset),
    )
    batch_fn: Any = batched._inner._batch_fn
    return batch_fn.pin_memory_device

  @parameterized.named_parameters(
      (
          "to_iter_dataset",
          lambda ds: ds.to_iter_dataset(
              grain.ReadOptions(prefetch_buffer_size=4)
          ),
      ),
      (
          "to_iter_dataset_without_threads",
          lambda ds: ds.to_iter_dataset(grain.ReadOptions(num_threads=0)),
      ),
      (
          "shuffle_and_with_options",
          lambda ds: ds.shuffle(seed=0)
          .to_iter_dataset(grain.ReadOptions(prefetch_buffer_size=2))
          .with_options(grain_torch.DatasetOptions()),
      ),
      (
          "plain_grain_dataset",
          lambda ds: prefetch.ThreadPrefetchIterDataset(
              ds.to_iter_dataset(grain.ReadOptions(prefetch_buffer_size=2)),
              prefetch_buffer_size=2,
          ),
      ),
      (
          "plain_grain_dataset_on_map_dataset",
          lambda ds: dataset.MapDataset.to_iter_dataset(
              ds, grain.ReadOptions(prefetch_buffer_size=4)
          ),
      ),
      ("iter_dataset_batch", None),
  )
  def test_enables_pinned_batches_for_cuda(self, transform):
    if transform is None:
      batched = grain_torch.MapDataset.range(8).to_iter_dataset().batch(4)
      ds = batched
    else:
      batched = self._batched()
      ds = transform(batched)
    with (
        mock.patch.object(torch_lib.cuda, "is_available", return_value=True),
        mock.patch.object(torch_lib.cuda, "current_device", return_value=3),
    ):
      grain_torch.device_put(ds, "cuda")

    self.assertEqual(
        self._pin_memory_device(batched), torch_lib.device("cuda", 3)
    )

  @parameterized.named_parameters(
      ("cpu", "cpu", True),
      ("meta", "meta", True),
      ("cuda_unavailable", "cuda:0", False),
  )
  def test_does_not_enable_pinned_batches(self, device, cuda_available):
    batched = self._batched()
    with mock.patch.object(
        torch_lib.cuda, "is_available", return_value=cuda_available
    ):
      grain_torch.device_put(batched.to_iter_dataset(), device)

    self.assertIsNone(self._pin_memory_device(batched))

  @parameterized.named_parameters(
      ("map", lambda ds: ds.map(lambda x: x).to_iter_dataset()),
      (
          "mp_prefetch",
          lambda ds: ds.to_iter_dataset().mp_prefetch(
              grain_torch.MultiprocessingOptions(num_workers=2)
          ),
      ),
      # The default `ReadOptions` buffer up to 500 elements.
      ("to_iter_dataset_with_default_buffer", lambda ds: ds.to_iter_dataset()),
      (
          "buffers_larger_than_cpu_buffer",
          lambda ds: prefetch.ThreadPrefetchIterDataset(
              ds.to_iter_dataset(grain.ReadOptions(prefetch_buffer_size=3)),
              prefetch_buffer_size=2,
          ),
      ),
  )
  def test_does_not_enable_pinned_batches_through(self, transform):
    batched = self._batched()
    with mock.patch.object(torch_lib.cuda, "is_available", return_value=True):
      grain_torch.device_put(transform(batched), "cuda:0")

    self.assertIsNone(self._pin_memory_device(batched))

  def test_cpu_buffer_size_bounds_buffered_batches(self):
    batched = self._batched()
    ds = batched.to_iter_dataset(grain.ReadOptions(prefetch_buffer_size=8))
    with mock.patch.object(torch_lib.cuda, "is_available", return_value=True):
      grain_torch.device_put(ds, "cuda:0", cpu_buffer_size=7)
      self.assertIsNone(self._pin_memory_device(batched))

      grain_torch.device_put(ds, "cuda:0", cpu_buffer_size=8)

    self.assertEqual(
        self._pin_memory_device(batched), torch_lib.device("cuda", 0)
    )

  def test_copy_stream_is_created_once_per_device(self):
    device_put_lib._copy_stream.cache_clear()
    self.addCleanup(device_put_lib._copy_stream.cache_clear)
    device = torch_lib.device("cuda", 0)
    other_device = torch_lib.device("cuda", 1)
    with mock.patch.object(
        torch_lib.cuda, "Stream", side_effect=lambda d: mock.Mock(device=d)
    ) as stream:
      first = device_put_lib._copy_stream(device)
      second = device_put_lib._copy_stream(device)
      other = device_put_lib._copy_stream(other_device)

    self.assertIs(first, second)
    self.assertIsNot(first, other)
    self.assertEqual(
        stream.call_args_list, [mock.call(device), mock.call(other_device)]
    )


_REQUIRES_CUDA = os.environ.get("GRAIN_TEST_REQUIRES_CUDA") == "1"


@absltest.skipUnless(
    _REQUIRES_CUDA or (torch_lib is not None and torch_lib.cuda.is_available()),
    "Needs a CUDA GPU: run `:device_put_gpu_test` with `--config=cuda`.",
)
class DevicePutGpuTest(absltest.TestCase):
  """Runs the CUDA code paths on a GPU, without mocks."""

  # pylint: disable=protected-access

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    # `:device_put_gpu_test` sets `GRAIN_TEST_REQUIRES_CUDA`, so that it fails
    # instead of passing without running these tests.
    if torch_lib is None or not torch_lib.cuda.is_available():
      raise AssertionError(
          "PyTorch has no CUDA device. Build with `--config=cuda` and run on a"
          " GPU."
      )

  def test_copies_tensors_to_gpu_on_copy_stream(self):
    device = torch_lib.device("cuda", torch_lib.cuda.current_device())
    ds = grain_torch.MapDataset.range(4).map(_make_element).to_iter_dataset()

    elements = list(grain_torch.device_put(ds, "cuda"))

    self.assertEqual([e["label"] for e in elements], [0, 1, 2, 3])
    for i, element in enumerate(elements):
      self.assertEqual(element["tensor"].device, device)
      self.assertEqual(element["tensor"].tolist(), [i, i])
    copy_stream = device_put_lib._copy_stream(device)
    self.assertIsInstance(copy_stream, torch_lib.cuda.Stream)
    self.assertNotEqual(copy_stream, torch_lib.cuda.current_stream(device))

  def _record_pinned_inputs(self) -> list[bool]:
    """Records whether the CPU tensors that `_ToDevice` gets are pinned."""
    pinned = []
    to_device = device_put_lib._ToDevice.__call__

    def record(to_device_self, element):
      pinned.extend(
          x.is_pinned()
          for x in torch_pytree.tree_leaves(element)
          if isinstance(x, torch_lib.Tensor) and x.device.type == "cpu"
      )
      return to_device(to_device_self, element)

    self.enter_context(
        mock.patch.object(
            device_put_lib._ToDevice,
            "__call__",
            autospec=True,
            side_effect=record,
        )
    )
    return pinned

  def test_batches_are_collated_into_pinned_memory(self):
    device = torch_lib.device("cuda", torch_lib.cuda.current_device())
    ds = (
        grain_torch.MapDataset.range(8)
        .map(
            lambda i: {
                "tensor": torch_lib.full((2,), i),
                "sample": _Sample(tensor=np.full((3,), i), label=float(i)),
                "label": i,
            }
        )
        .batch(4)
        .to_iter_dataset(grain.ReadOptions(prefetch_buffer_size=2))
    )
    pinned = self._record_pinned_inputs()

    batches = list(grain_torch.device_put(ds, "cuda"))

    # 4 tensors per batch.
    self.assertEqual(pinned, [True] * 8)
    self.assertLen(batches, 2)
    for i, batch in enumerate(batches):
      labels = list(range(4 * i, 4 * i + 4))
      self.assertEqual(batch["tensor"].device, device)
      self.assertEqual(batch["tensor"].tolist(), [[j, j] for j in labels])
      self.assertIsInstance(batch["sample"], _Sample)
      self.assertEqual(batch["sample"].tensor.device, device)
      self.assertEqual(
          batch["sample"].tensor.tolist(), [[j] * 3 for j in labels]
      )
      self.assertEqual(
          batch["sample"].label.tolist(), [float(j) for j in labels]
      )
      self.assertEqual(batch["label"].device, device)
      self.assertEqual(batch["label"].tolist(), labels)
    # `device_put` made the batches of `ds` pinned.
    for batch in ds:
      self.assertTrue(batch["tensor"].is_pinned())
      self.assertTrue(batch["sample"].tensor.is_pinned())
      self.assertTrue(batch["label"].is_pinned())

  def test_batches_from_worker_processes_are_copied_to_pinned_memory(self):
    device = torch_lib.device("cuda", torch_lib.cuda.current_device())
    ds = (
        grain_torch.MapDataset.range(8)
        .map(_make_element)
        .batch(4)
        .to_iter_dataset()
        .mp_prefetch(grain_torch.MultiprocessingOptions(num_workers=2))
    )
    pinned = self._record_pinned_inputs()

    batches = list(grain_torch.device_put(ds, "cuda"))

    # The batches come from the workers through shared memory, unpinned, and
    # `_ToDevice` copies them to pinned memory.
    self.assertEqual(pinned, [False] * 4)
    self.assertEqual(
        [b["label"].tolist() for b in batches], [[0, 1, 2, 3], [4, 5, 6, 7]]
    )
    self.assertEqual(batches[1]["tensor"].device, device)
    self.assertEqual(
        batches[1]["tensor"].tolist(), [[j, j] for j in range(4, 8)]
    )

  def test_copies_overlap_with_computation_on_current_stream(self):
    num_elements = 8
    size = 1 << 20
    ds = (
        grain_torch.MapDataset.range(num_elements)
        .map(lambda i: torch_lib.full((size,), float(i)))
        .to_iter_dataset()
    )
    it = iter(grain_torch.device_put(ds, "cuda", device_buffer_size=1))
    # Creates the CUDA context, the copy stream and pinned memory.
    elements = [next(it)]
    # Keeps the current stream busy for seconds.
    torch_lib.cuda._sleep(4_000_000_000)
    computation_done = torch_lib.cuda.Event()
    computation_done.record()

    # The buffers hold at most 3 elements that were copied before the
    # computation was queued, so the next ones are copied while it runs.
    for _ in range(5):
      elements.append(next(it))

    # The copies on the copy stream do not wait for the current stream.
    self.assertFalse(computation_done.query())
    torch_lib.cuda.synchronize()
    it.close()
    self.assertEqual(
        [float(e.sum()) for e in elements],
        [float(size * i) for i in range(6)],
    )

  def test_tensors_stay_valid_after_computation_on_current_stream(self):
    num_elements = 32
    size = 1 << 20
    ds = (
        grain_torch.MapDataset.range(num_elements)
        .map(lambda i: torch_lib.full((size,), float(i)))
        .to_iter_dataset()
    )

    # Each tensor is dropped while the work queued on the current stream with
    # it has not run yet: the GPU first spins, and nothing waits for it until
    # all the elements are read. `record_stream` keeps the caching allocator
    # from giving its memory to the next copy on the copy stream before then;
    # without it, the queued work could read the next element instead.
    sums = []
    for t in grain_torch.device_put(ds, "cuda", device_buffer_size=4):
      torch_lib.cuda._sleep(1_000_000)
      sums.append(t.mul(2).sum())
      del t
    torch_lib.cuda.synchronize()

    self.assertEqual(
        [float(s) for s in sums],
        [2.0 * size * i for i in range(num_elements)],
    )


if __name__ == "__main__":
  absltest.main()
