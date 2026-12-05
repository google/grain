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
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import grain
import multiprocessing as mp
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.experimental.torch import device_put as device_put_lib
import grain.experimental.torch as grain_torch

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


if __name__ == "__main__":
  absltest.main()
