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
"""PyTorch-aware multiprocess prefetch with thread capping and tensor IPC.

Grain's `mp_prefetch` moves `np.ndarray` leaves from the workers through shared
memory (`shared_memory_array.copy_to_shm`) and pickles all other leaves. To pass
CPU `torch.Tensor`s through shared memory too, `multiprocess_prefetch` in this
module puts Grain's `mp_prefetch` between two datasets. They follow the pattern
of `copy_to_shm` and `open_from_shm`, a leaf function applied with
`tree_lib.map_structure`:

1. In the worker, `_encode_element` replaces each tensor with an `_IpcTensor`:
   the NumPy array that shares the tensor's memory (`torch.Tensor.numpy`) and
   the metadata to rebuild the tensor. It traverses the element with
   `pytree.map_structure`, which also goes into the types registered with
   `torch.utils._pytree`, such as dataclasses registered with
   `register_dataclass`, and replaces each of their instances with a
   `_TorchNode`: its children, which `tree_lib` traverses, and the tree spec to
   rebuild it.
2. Still in the worker, `_pickle_element` applies Grain's `copy_to_shm`, which
   moves the NumPy array to shared memory like any other array, and pickles the
   rest of the element with `cloudpickle`. An element that cannot be pickled
   raises an error there, instead of being dropped by the queue.
3. In the main process, `_unpickle_element` unpickles the element with the
   arrays that Grain opened from shared memory, and `_decode_element` turns
   each `_IpcTensor` back into a tensor that shares its memory with the array,
   and each `_TorchNode` back into an instance of its registered type.

The workers get the pytree registrations of the classes that `cloudpickle`
pickles by value, such as those defined in `__main__`, with the pipeline
(`_TorchIpcEncodeIterDataset.__getstate__`): they get such classes from
`cloudpickle` as other objects, which are not registered.

TODO: Support `torch.Tensor` leaves in `copy_to_shm` and
`open_from_shm`, and remove `_IpcTensor` and the encode/decode datasets below.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import functools
import io
import os
import pickle
import sys
from typing import Any, NamedTuple, TypeVar

import cloudpickle
from grain._src.core import tree_lib
from grain._src.python import options as grain_options
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats as dataset_stats
from grain._src.python.experimental.torch import options as torch_options
from grain._src.python.experimental.torch import pytree as torch_pytree
from grain._src.python.ipc import shared_memory_array
import numpy as np

T = TypeVar("T")


# TODO: b/584830326 - Support `torch.Tensor` leaves in
# `shared_memory_array.copy_to_shm` and `open_from_shm`, and remove `_IpcTensor`
# and the encode and decode datasets below.
@dataclasses.dataclass(frozen=True, slots=True)
class _TensorMeta:
  """Opaque PyTree leaf holding metadata to rebuild a tensor from an array.

  Attributes:
    dtype: The tensor's dtype. It differs from the array's dtype for `bfloat16`.
    tensor_cls: The tensor's class: `torch.Tensor` or a subclass of it.
    attrs: The instance attributes of the tensor, if it has any.
  """

  dtype: Any
  tensor_cls: type[Any]
  attrs: dict[str, Any] | None


class _IpcTensor(NamedTuple):
  """A CPU tensor in the form that Grain's `copy_to_shm` moves to shared memory.

  `copy_to_shm` only moves `np.ndarray` leaves, so the tensor is held as the
  NumPy array that shares its memory. `_IpcTensor` is a `NamedTuple` so that
  `copy_to_shm` traverses into it and finds `data`.

  Attributes:
    data: The tensor as a NumPy array of the same dtype and shape. NumPy has no
      `bfloat16`, so a `bfloat16` tensor is held as an `int16` array of its
      bits.
    meta: Metadata to rebuild the tensor from `data`.
  """

  data: np.ndarray
  meta: _TensorMeta


# Methods that customize how the instances of a class are pickled.
_PICKLE_METHODS = (
    "__getstate__",
    "__setstate__",
    "__reduce__",
    "__reduce_ex__",
)


def _keeps_state_in_dict(tensor_cls: type[Any], base_cls: type[Any]) -> bool:
  """Returns whether `__dict__` holds all Python state of `tensor_cls` tensors.

  It does not if `tensor_cls`, or a base of it that `base_cls` does not have,
  declares `__slots__` or customizes pickling.

  Args:
    tensor_cls: The class of a tensor, a subclass of `base_cls`.
    base_cls: `torch.Tensor`, which is imported lazily by the caller.
  """
  for cls in tensor_cls.__mro__:
    if cls in base_cls.__mro__:
      continue
    namespace = vars(cls)
    if namespace.get("__slots__") or any(
        method in namespace for method in _PICKLE_METHODS
    ):
      return False
  return True


def _is_encodable_cpu_tensor(x: Any) -> bool:
  """Returns whether `x` is a tensor that can cross IPC as a NumPy array."""
  import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  if not isinstance(x, torch.Tensor):
    return False
  if x.device.type != "cpu" or x.requires_grad:
    return False
  if (
      x.layout is not torch.strided
      or x.is_quantized
      or x.is_nested
      or getattr(x, "is_meta", False)
  ):
    return False
  tensor_cls = type(x)
  if tensor_cls is torch.Tensor:
    return True
  # A tensor of a subclass is rebuilt from the array, the class and the
  # `__dict__` of the tensor. A subclass that needs more is left to pickle.
  return (
      tensor_cls.__torch_dispatch__ is torch.Tensor.__torch_dispatch__
      and _keeps_state_in_dict(tensor_cls, torch.Tensor)
  )


def _encode_leaf(x: Any) -> Any:
  """Converts eligible CPU `torch.Tensor` leaves into `_IpcTensor` views."""
  try:
    import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  except ImportError:
    return x  # Without PyTorch, `x` cannot be a tensor.
  if not _is_encodable_cpu_tensor(x):
    return x
  tensor_cls = type(x)
  base_t = x if tensor_cls is torch.Tensor else x.as_subclass(torch.Tensor)
  base_t = base_t.resolve_conj().resolve_neg().contiguous()
  # `torch.Tensor.numpy` does not copy: the array shares the tensor's memory.
  if base_t.dtype == torch.bfloat16:
    # NumPy has no `bfloat16`, so the bits are passed as `int16`, which
    # `_decode_leaf` views as `bfloat16` again.
    data = base_t.view(torch.int16).numpy()
  else:
    try:
      data = base_t.numpy()
    except TypeError:
      return x  # NumPy has no equivalent of the dtype, so `x` is pickled.
  attrs = dict(x.__dict__) if hasattr(x, "__dict__") and x.__dict__ else None
  return _IpcTensor(
      data=data,
      meta=_TensorMeta(
          dtype=base_t.dtype,
          tensor_cls=tensor_cls,
          attrs=attrs,
      ),
  )


def _decode_leaf(x: Any) -> Any:
  """Rebuilds a CPU `torch.Tensor` zero-copy from an `_IpcTensor` node."""
  if type(x) is not _IpcTensor:  # pylint: disable=unidiomatic-typecheck
    return x
  import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  data = x.data
  if not data.flags.writeable:
    data = data.copy()
  meta = x.meta
  tensor = torch.from_numpy(data)
  if tensor.dtype != meta.dtype:
    tensor = tensor.view(meta.dtype)  # `bfloat16` bits passed as `int16`.
  if meta.tensor_cls is not torch.Tensor:
    tensor = tensor.as_subclass(meta.tensor_cls)
  if meta.attrs:
    tensor.__dict__.update(meta.attrs)
  return tensor


class _TorchNode(NamedTuple):
  """An instance of a type registered with `torch.utils._pytree`, flattened.

  `tree_lib`, and thus Grain's `copy_to_shm` and `open_from_shm`, treat such an
  instance as a leaf. `_TorchNode` is a `NamedTuple` that they traverse into,
  so that they find the arrays in `children`.

  Attributes:
    children: The children of the instance, encoded by `_encode_element`.
    treespec: The `torch.utils._pytree.TreeSpec` that rebuilds the instance from
      its children, with the type and the context, such as the names of the
      fields of a dataclass. `tree_lib` treats it as a leaf.
  """

  children: list[Any]
  treespec: Any


def _encode_element(element: Any) -> Any:
  """Encodes the CPU tensors of `element` and its registered pytree nodes."""
  return torch_pytree.map_structure(_encode_leaf, element, rebuild=_TorchNode)


def _is_encoded(x: Any) -> bool:
  return type(x) is _IpcTensor or type(x) is _TorchNode  # pylint: disable=unidiomatic-typecheck


def _decode(x: Any) -> Any:
  if type(x) is _TorchNode:  # pylint: disable=unidiomatic-typecheck
    return torch_pytree.unflatten(_decode_element(x.children), x.treespec)
  return _decode_leaf(x)


def _decode_element(element: Any) -> Any:
  """Reverts `_encode_element` on an element from `_unpickle_element`."""
  return tree_lib.map_structure(_decode, element, is_leaf=_is_encoded)


class _ElementPickler(cloudpickle.CloudPickler):
  """Pickles the elements that the workers pass to the main process.

  It is `cloudpickle`, so that it pickles the classes and functions that are
  defined in the `__main__` module of a training script: the workers get them
  from `cloudpickle` with the dataset, and `pickle` refers to a class by its
  module and name, under which the worker has another object. `cloudpickle`
  pickles such a class by value, and the main process gets back the class that
  the dataset was pickled with. It pickles the other classes and functions by
  reference, as `pickle` does.

  It does not use the reducers that PyTorch registers for `multiprocessing`:
  with the default `file_descriptor` sharing strategy, they pass a tensor as a
  file descriptor that the main process fetches from the worker when it
  unpickles the tensor, and Grain's workers may exit before that, e.g. when
  they are exhausted. The tensors that `_encode_leaf` does not move to shared
  memory, e.g. in a class that is not registered with `torch.utils._pytree`,
  are copied in `data` instead, as `pickle` does.
  As in `multiprocessing`, a non-leaf tensor that requires grad cannot be
  pickled, since the main process could not get its autograd graph.
  """

  def __init__(self, file: io.BytesIO):
    super().__init__(file, pickle.HIGHEST_PROTOCOL)
    # PyTorch is loaded if the element has tensors.
    self._tensor_type = getattr(sys.modules.get("torch"), "Tensor", None)

  def reducer_override(self, obj: Any) -> Any:
    if (
        self._tensor_type is not None
        and isinstance(obj, self._tensor_type)
        and obj.requires_grad
        and not obj.is_leaf
    ):
      raise pickle.PicklingError(
          "Cannot pickle a non-leaf tensor that requires_grad. Detach it, e.g."
          " with `tensor.detach()`."
      )
    return super().reducer_override(obj)


def _shm_metadata(element: Any) -> tuple[Any, ...]:
  """Returns the shared memory metadata in `element`, without duplicates."""
  metadata = {}
  for leaf in tree_lib.flatten(element):
    if isinstance(leaf, shared_memory_array.SharedMemoryArrayMetadata):
      metadata.setdefault(leaf.name, leaf)
  return tuple(metadata.values())


class _PickledElement(NamedTuple):
  """A worker's element, pickled in the worker.

  Grain's `mp_prefetch` passes the elements of the workers to the main process
  through a `multiprocessing.Queue`, which pickles them in a background thread
  and drops an element that it fails to pickle without raising an error. The
  worker therefore pickles each element itself (`_pickle_element`), after its
  arrays are moved to shared memory, so that an element that cannot be pickled
  raises an error, which Grain passes to the main process.

  The shared memory of the element is listed outside `data`, so that Grain
  opens it in the main process, and unlinks it if the element is dropped, as
  for the arrays of any other element.

  Attributes:
    data: The element, pickled with `_ElementPickler`, with its tensors encoded
      as `_IpcTensor`s and its arrays as `SharedMemoryArrayMetadata`.
    shm: The `SharedMemoryArrayMetadata` in `data`. Grain's `open_from_shm`
      replaces them with the `SharedMemoryArray`s in the main process.
  """

  data: bytes
  shm: tuple[Any, ...]


def _pickle_element(element: Any, min_shm_size: int) -> _PickledElement:
  """Moves the arrays of `element` to shared memory and pickles it.

  Grain's `copy_to_shm`, which the worker applies to the result, then has
  nothing left to do: the arrays that it would move are already moved, with the
  same `min_shm_size`, and the others are pickled in `data`.

  Args:
    element: The element, with its tensors encoded as `_IpcTensor`s.
    min_shm_size: The minimum size of an array to move to shared memory.

  Returns:
    The pickled element.

  Raises:
    pickle.PicklingError: If the element cannot be pickled. The shared memory
      that was allocated for it is unlinked.
  """
  element = shared_memory_array.copy_to_shm(element, min_size=min_shm_size)
  try:
    buffer = io.BytesIO()
    _ElementPickler(buffer).dump(element)
  except Exception as e:
    shared_memory_array.unlink_shm(element)
    raise pickle.PicklingError(
        "`mp_prefetch` cannot pass an element of type"
        f" `{type(element).__name__}` from a worker process to the main"
        f" process, because it cannot be pickled: {e!r}"
    ) from e
  return _PickledElement(data=buffer.getvalue(), shm=_shm_metadata(element))


def _unpickle_element(element: _PickledElement) -> Any:
  """Returns the element of `element` with the arrays that Grain opened."""
  arrays = {array.shm.name: array for array in element.shm}

  def open_array(leaf: Any) -> Any:
    if isinstance(leaf, shared_memory_array.SharedMemoryArrayMetadata):
      return arrays[leaf.name]
    return leaf

  # `data` comes from a worker process of the same pipeline, through the queue
  # that would unpickle it anyway.
  unpickled = pickle.loads(element.data)  # pylint: disable=g-unsafe-pickle-load
  return tree_lib.map_structure(open_array, unpickled)


class _TorchIpcEncodeDatasetIterator(dataset.DatasetIterator[Any]):
  """Worker-side iterator encoding CPU tensors into `_IpcTensor` nodes."""

  _MUTATES_ELEMENT_SPEC = False

  @dataset_stats.record_next_duration_if_output
  def __next__(self) -> Any:
    element = next(self._parent)
    with self._stats.record_self_time():
      if element is None:
        return None
      return _pickle_element(
          _encode_element(element),
          # `DatasetOptions` replaces the `_Default` values with their values.
          # pyrefly: ignore[bad-argument-type]
          min_shm_size=self._ctx.dataset_options.min_shm_size,
      )

  def get_state(self) -> dict[str, Any]:
    return self._parent.get_state()

  def set_state(self, state: dict[str, Any]) -> None:
    self._parent.set_state(state)

  def _get_next_index(self) -> int:
    return dataset.get_next_index(self._parent)

  def _set_next_index(self, next_index: int) -> None:
    dataset.set_next_index(self._parent, next_index)

  def __str__(self) -> str:
    return "_TorchIpcEncodeDatasetIterator()"


class _TorchIpcEncodeIterDataset(dataset.IterDataset[Any]):
  """Worker-side dataset forwarding slicing and shared-memory batching."""

  _MUTATES_ELEMENT_SPEC = False

  def __getstate__(self) -> dict[str, Any]:
    # `mp_prefetch` pickles the pipeline to the worker processes. The workers
    # register the pytree types of the main process that they do not have, in
    # `__setstate__`, before they iterate over the pipeline.
    state = self.__dict__.copy()
    state["_pytree_node_defs"] = torch_pytree.node_defs_to_forward()
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    state = dict(state)
    torch_pytree.register_node_defs(state.pop("_pytree_node_defs", ()))
    self.__dict__.update(state)

  def enable_shared_memory_output(self) -> None:
    if isinstance(self._parent, base.SupportsSharedMemoryOutput):
      self._parent.enable_shared_memory_output()

  def set_slice(self, sl: slice, sequential_slice: bool = False) -> None:
    dataset.set_slice(self._parent, sl, sequential_slice)

  def _validate_parents(self, request: dataset.ValidationRequest) -> None:
    # `multiprocess_prefetch` puts this dataset between the pipeline and Grain's
    # `mp_prefetch`, and adds the PyTorch thread limit. The parents need not
    # validate that `mp_prefetch`: it has the PyTorch behavior.
    if request.operation == "mp_prefetch":
      return
    super()._validate_parents(request)

  def __iter__(self) -> dataset.DatasetIterator[Any]:
    return _TorchIpcEncodeDatasetIterator(self._parent.__iter__())

  def __str__(self) -> str:
    return "_TorchIpcEncodeIterDataset()"

  @property
  def _element_spec(self) -> Any:
    return dataset.get_element_spec(self._parent)


class _TorchIpcDecodeDatasetIterator(dataset.DatasetIterator[T]):
  """Parent-side iterator reconstructing `torch.Tensor` leaves zero-copy."""

  # The elements of the parent hold `_IpcTensor`s, so this iterator records
  # the specification of its own output for the execution statistics.
  _MUTATES_ELEMENT_SPEC = True

  @dataset_stats.record_next_duration_if_output
  def __next__(self) -> T:
    element = next(self._parent)
    with self._stats.record_self_time():
      if element is None:
        return None  # pyrefly: ignore[bad-return]
      return self._stats.record_output_spec(
          _decode_element(_unpickle_element(element))
      )

  def get_state(self) -> dict[str, Any]:
    return self._parent.get_state()

  def set_state(self, state: dict[str, Any]) -> None:
    self._parent.set_state(state)

  def _get_next_index(self) -> int:
    return dataset.get_next_index(self._parent)

  def _set_next_index(self, next_index: int) -> None:
    dataset.set_next_index(self._parent, next_index)

  def __str__(self) -> str:
    return "_TorchIpcDecodeDatasetIterator()"


class _TorchIpcDecodeIterDataset(dataset.IterDataset[T]):
  """Parent-side dataset decoding `_IpcTensor` leaves back to tensors."""

  # Same as for `_TorchIpcDecodeDatasetIterator`.
  _MUTATES_ELEMENT_SPEC = True

  def __iter__(self) -> dataset.DatasetIterator[T]:
    return _TorchIpcDecodeDatasetIterator(self._parent.__iter__())

  def __str__(self) -> str:
    return "_TorchIpcDecodeIterDataset()"

  @property
  def _element_spec(self) -> Any:
    return dataset.get_element_spec(self._parent)


def _torch_worker_init(
    worker_index: int,
    worker_count: int,
    *,
    intra_op_threads: int | None,
    user_init_fn: Callable[[int, int], None] | None,
) -> None:
  """Caps the worker's PyTorch intra-op threads, then runs `user_init_fn`."""
  if intra_op_threads is not None:
    # The environment variables cover libraries that read them when they load;
    # PyTorch itself may already be imported, so it is also set explicitly.
    threads_str = str(intra_op_threads)
    os.environ["OMP_NUM_THREADS"] = threads_str
    os.environ["MKL_NUM_THREADS"] = threads_str
    try:
      import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
    except ImportError:
      pass  # Without PyTorch, only the environment variables apply.
    else:
      torch.set_num_threads(intra_op_threads)
  if user_init_fn is not None:
    user_init_fn(worker_index, worker_count)


def multiprocess_prefetch(
    ds: dataset.IterDataset[T],
    options: grain_options.MultiprocessingOptions | None = None,
    worker_init_fn: Callable[[int, int], None] | None = None,
    sequential_slice: bool = False,
) -> dataset.IterDataset[T]:
  """Prefetches elements in worker processes with PyTorch thread cap & IPC.

  1. Caps intra-op threads per worker by calling ``torch.set_num_threads``
     (and setting ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS``) with
     ``options.worker_intra_op_threads``, defaulting to ``1``, before invoking
     ``worker_init_fn``. This matches ``torch.utils.data.DataLoader`` workers.
  2. Routes plain CPU ``torch.Tensor`` leaves through Grain's
     ``SharedMemoryArray`` IPC as zero-copy NumPy views so
     ``DatasetOptions.min_shm_size`` applies uniformly to tensors and NumPy
     arrays while eliminating per-tensor file descriptors and shutdown errors.
     The tensors in the types registered with ``torch.utils._pytree``, such as
     dataclasses registered with ``register_dataclass``, are passed this way
     too.

  Args:
    ds: Parent ``IterDataset`` to prefetch from.
    options: Multiprocessing options (accepts either
      ``grain.experimental.torch.MultiprocessingOptions`` or
      ``grain.MultiprocessingOptions``; defaults to 10 workers with 1 intra-op
      thread per worker).
    worker_init_fn: Optional callback ``fn(worker_index, worker_count)`` invoked
      in each spawned worker after the thread cap is applied.
    sequential_slice: Whether each worker processes a contiguous slice.

  Returns:
    An ``IterDataset`` prefetching elements across worker processes.

  Raises:
    ValueError: If ``worker_intra_op_threads`` is non-positive.
  """
  if options is None:
    options = torch_options.MultiprocessingOptions(num_workers=10)
  intra_op_threads = getattr(options, "worker_intra_op_threads", 1)
  if intra_op_threads is not None and intra_op_threads <= 0:
    raise ValueError(
        "`worker_intra_op_threads` must be a positive integer or None, got"
        f" {intra_op_threads}."
    )
  if options.num_workers == 0 or dataset.is_in_free_threaded_python():
    return ds.mp_prefetch(
        options=options,
        worker_init_fn=worker_init_fn,
        sequential_slice=sequential_slice,
    )

  effective_worker_init_fn = worker_init_fn
  if intra_op_threads is not None:
    effective_worker_init_fn = functools.partial(
        _torch_worker_init,
        intra_op_threads=intra_op_threads,
        user_init_fn=worker_init_fn,
    )
  encoded_ds = _TorchIpcEncodeIterDataset(ds)
  prefetched_ds = encoded_ds.mp_prefetch(
      options=options,
      worker_init_fn=effective_worker_init_fn,
      sequential_slice=sequential_slice,
  )
  return _TorchIpcDecodeIterDataset(prefetched_ds)
