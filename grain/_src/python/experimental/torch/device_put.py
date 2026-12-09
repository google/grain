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
"""Prefetches the elements of a dataset to a PyTorch device."""

from __future__ import annotations

import functools
from typing import Any, TypeVar, overload

from grain._src.python.dataset import dataset
from grain._src.python.dataset.transformations import prefetch
from grain._src.python.experimental.torch import batch as torch_batch
from grain._src.python.experimental.torch import dataset as torch_dataset

T = TypeVar("T")


@functools.cache
def _copy_stream(device: Any) -> Any:
  """Returns the CUDA stream that copies elements to ``device``.

  Args:
    device: A CUDA ``torch.device``.
  """
  import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  return torch.cuda.Stream(device)


class _ToDevice:
  """Copies the tensors of an element to a device.

  It runs in the thread that prefetches the elements. A copy to a CUDA device
  runs on a stream of its own, from pinned memory, so that it overlaps with the
  computation on the current stream of the main thread. CPU tensors that are not
  pinned yet, such as batches that are not collated into pinned memory, are
  copied to pinned memory first.
  """

  def __init__(self, device: Any):
    self._device = device

  def __call__(self, element: Any) -> Any:
    import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
    import torch.utils._pytree as pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    device = torch.device(self._device)
    if device.type != "cuda":
      return pytree.tree_map_only(torch.Tensor, lambda x: x.to(device), element)

    def to_cuda(x: Any) -> Any:
      if x.device.type == "cpu" and not x.is_pinned():
        x = x.pin_memory()
      return x.to(device, non_blocking=True)

    # The current CUDA device of a thread is device 0 until the thread sets it.
    # Sets it, so that the pinned memory and the stream are those of `device`,
    # and no CUDA context is created on device 0.
    with torch.cuda.device(device):
      stream = _copy_stream(device)
      with torch.cuda.stream(stream):
        element = pytree.tree_map_only(torch.Tensor, to_cuda, element)
      # Waits in the prefetch thread, so that the main thread gets tensors that
      # are ready to use.
      stream.synchronize()
    return element


class _RecordStream:
  """Records the current stream on the CUDA tensors of an element.

  It runs in the thread that consumes the elements. The CUDA caching allocator
  then does not reuse the memory of a tensor that was allocated on the copy
  stream before the work that is queued on the current stream with it is done.
  """

  def __init__(self, device: Any):
    self._device = device

  def __call__(self, element: Any) -> Any:
    import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
    import torch.utils._pytree as pytree  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    device = torch.device(self._device)
    stream = torch.cuda.current_stream(device)

    def record_stream(x: Any) -> Any:
      if x.device == device:
        x.record_stream(stream)
      return x

    return pytree.tree_map_only(torch.Tensor, record_stream, element)


class _CudaPrefetchDatasetIterator(prefetch.ThreadPrefetchDatasetIterator[T]):
  """Prefetches elements on a CUDA device and records the current stream.

  ``_RecordStream`` runs in ``__next__``, in the thread that consumes the
  elements, whose current stream is the one that the computation runs on.
  Grain does not inject a prefetch thread after a
  ``ThreadPrefetchDatasetIterator``, which would run ``_RecordStream`` in a
  thread of its own and record the wrong stream.
  """

  def __init__(
      self,
      parent: dataset.DatasetIterator[T],
      prefetch_buffer_size: int,
      device: Any,
  ):
    super().__init__(parent, prefetch_buffer_size)
    self._record_stream = _RecordStream(device)

  def __next__(self) -> T:
    return self._record_stream(super().__next__())


class _CudaPrefetchIterDataset(prefetch.ThreadPrefetchIterDataset[T]):
  """Prefetches elements on a CUDA device and records the current stream."""

  def __init__(
      self,
      parent: dataset.IterDataset[T],
      *,
      prefetch_buffer_size: int,
      device: Any,
  ):
    super().__init__(parent, prefetch_buffer_size=prefetch_buffer_size)
    self._device = device

  def __iter__(self) -> dataset.DatasetIterator[T]:
    return _CudaPrefetchDatasetIterator(
        self._parent.__iter__(), self._prefetch_buffer_size, self._device
    )


@overload
def device_put(
    ds: torch_dataset.IterDataset[T],
    device: Any,
    *,
    cpu_buffer_size: int = ...,
    device_buffer_size: int = ...,
) -> torch_dataset.IterDataset[T]:
  ...


@overload
def device_put(
    ds: dataset.IterDataset[T],
    device: Any,
    *,
    cpu_buffer_size: int = ...,
    device_buffer_size: int = ...,
) -> dataset.IterDataset[T]:
  ...


def device_put(
    ds: dataset.IterDataset[T],
    device: Any,
    *,
    cpu_buffer_size: int = 4,
    device_buffer_size: int = 2,
) -> dataset.IterDataset[T]:
  """Returns a dataset that prefetches the elements of ``ds`` to ``device``.

  The PyTorch counterpart of ``grain.experimental.device_put``, with the same
  arguments. The elements go through two buffers, each filled by a thread of
  its own:

  1. A buffer of ``cpu_buffer_size`` elements, as they come from ``ds``.
  2. A buffer of ``device_buffer_size`` elements, with their tensors copied to
     ``device`` with ``torch.Tensor.to``. The copies run in the thread that
     fills this buffer, which does nothing else.

  For a CUDA device, the tensors are copied from pinned memory on a CUDA
  stream of their own, so that the copy of the next elements overlaps with the
  computation on the current stream of the thread that gets the elements. The
  other leaves of the elements are left as they are. With a
  ``device_buffer_size`` of 0, there is no second buffer: the copies run in the
  thread that gets the elements, still on their own CUDA stream, and do not
  overlap with its computation.

  For a CUDA device, ``device_put`` also makes the batches of ``ds`` be
  collated into pinned memory, so that they are not copied to pinned memory
  before being copied to the device. It does so if ``ds`` is a ``batch`` with
  the default ``batch_fn`` of ``grain.experimental.torch``, possibly followed
  by ``to_iter_dataset``, ``shuffle``, ``slice``, ``repeat``, ``with_options``
  or a prefetch in threads, which output the batches unchanged. It changes that
  ``batch`` in place, so other pipelines that are built on it get pinned batches
  too. Since pinned memory cannot be swapped out, it does not do so if the
  prefetch buffers between the ``batch`` and ``ds`` can hold more than
  ``cpu_buffer_size`` batches, e.g. after ``to_iter_dataset`` with its default
  ``ReadOptions``, whose buffer holds up to 500 elements: lower their
  ``prefetch_buffer_size``, or call ``batch`` after ``to_iter_dataset``, to get
  pinned batches. Batches that are collated in ``mp_prefetch`` worker processes
  are not pinned, since pinned memory is pinned only in the process that
  allocates it: they are copied to pinned memory in the main process, as are
  the elements of other datasets.

  Example usage::

    ds = grain_torch.MapDataset.source(source).batch(256).to_iter_dataset()
    ds = ds.mp_prefetch(grain_torch.MultiprocessingOptions(num_workers=8))
    ds = grain_torch.device_put(ds, "cuda")
    for images, labels in ds:
      ...  # `images` and `labels` are on the GPU.

  Args:
    ds: The dataset to prefetch from: a ``grain.experimental.torch.IterDataset``
      or a ``grain.IterDataset``. Elements are traversed with
      ``torch.utils._pytree``.
    device: The device to copy the tensors to: a ``torch.device`` or a string
      such as ``"cuda"`` or ``"cuda:1"``. A CUDA device without an index, such
      as ``"cuda"``, is the current CUDA device of the thread that calls
      ``device_put``, as set by ``torch.cuda.set_device``. Set it before calling
      ``device_put``.
    cpu_buffer_size: The number of elements to prefetch before the copy.
    device_buffer_size: The number of elements to prefetch on the device. Use at
      least 1 for the copies to run in a thread of their own.

  Returns:
    A dataset of the elements with their tensors on ``device``: a
    ``grain.experimental.torch.IterDataset`` if ``ds`` is one, and a
    ``grain.IterDataset`` otherwise.
  """
  import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  if not isinstance(ds, dataset.IterDataset):
    raise TypeError(
        "`device_put` expects a `grain.IterDataset` instance, got"
        f" {type(ds).__name__}. Call `to_iter_dataset()` on a `MapDataset`"
        " first."
    )
  device = torch.device(device)
  if device.type == "cuda" and device.index is None:
    # The copies run in another thread, whose current CUDA device is device 0,
    # and the tensors that they return have a device with an index, which
    # `_RecordStream` compares to `device`.
    device = torch.device("cuda", torch.cuda.current_device())
  if device.type == "cuda" and torch.cuda.is_available():
    # Batches that are collated in this process are then allocated in pinned
    # memory, which `_ToDevice` copies from without pinning them first. The
    # batches in the buffers before the copy are all pinned, so they are
    # limited to about twice `cpu_buffer_size`, as `DataLoader` pins about
    # `prefetch_factor * num_workers` batches.
    torch_batch.maybe_enable_pinned_memory_output(
        ds, device, max_buffered_batches=cpu_buffer_size
    )
  inner = (
      ds._inner  # pylint: disable=protected-access
      if isinstance(ds, torch_dataset.IterDataset)
      else ds
  )
  inner = prefetch.ThreadPrefetchIterDataset(
      inner, prefetch_buffer_size=cpu_buffer_size
  )
  inner = inner.map(_ToDevice(device))
  if device.type == "cuda":
    inner = _CudaPrefetchIterDataset(
        inner, prefetch_buffer_size=device_buffer_size, device=device
    )
  else:
    inner = prefetch.ThreadPrefetchIterDataset(
        inner, prefetch_buffer_size=device_buffer_size
    )
  if isinstance(ds, torch_dataset.IterDataset):
    return torch_dataset.IterDataset(inner)
  return inner
