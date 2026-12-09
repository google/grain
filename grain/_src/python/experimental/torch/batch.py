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
from collections.abc import Callable, Sequence
import functools
import math
import typing
from typing import Any, Protocol, TypeVar

from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset.transformations import batch as batch_ds
from grain._src.python.dataset.transformations import prefetch
from grain._src.python.dataset.transformations import process_prefetch
from grain._src.python.dataset.transformations import repeat
from grain._src.python.dataset.transformations import shuffle
from grain._src.python.dataset.transformations import slice as slice_ds
from grain._src.python.experimental.torch import pytree as torch_pytree

T = TypeVar("T")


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

  # `default_collate` collates the children of the types registered with
  # `torch.utils._pytree` into a batch of the same type (`_collate_fn_map`), so
  # the spec is traversed into them too.
  return torch_pytree.map_structure(batch_leaf, spec, is_leaf=_is_plain_tuple)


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
  flattened = [torch_pytree.flatten_one_level(element) for element in batch]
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
  return torch_pytree.unflatten(collated_children, spec)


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
  global _custom_pytree_types_cache
  fn_map = torch_collate.default_collate_fn_map
  node_types = torch_pytree.all_node_types()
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


def _collate_tensor_fn_pinned(
    batch: Sequence[Any], *, collate_fn_map: dict[Any, Any] | None = None
) -> Any:
  """Stacks CPU tensors into a tensor that is allocated in pinned memory.

  Same as ``collate_tensor_fn``, except that the output is allocated in pinned
  memory, where ``collate_tensor_fn`` allocates it in shared memory in the
  worker processes of ``torch.utils.data.DataLoader``. The tensors are stacked
  straight into it, without another copy. Tensors that are not dense CPU
  tensors, such as sparse, nested or quantized tensors, tensors on another
  device, tensors that require a gradient and tensors of a subclass that
  overrides ``__torch_dispatch__``, are collated by ``collate_tensor_fn``.

  Args:
    batch: The tensors to collate.
    collate_fn_map: The collate functions, as ``collate`` passes them.

  Returns:
    The tensors stacked along a new first dimension.
  """
  import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]
  from torch.utils.data._utils import collate as torch_collate  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  elem = batch[0]
  if (
      elem.device.type != "cpu"
      or elem.layout != torch.strided
      or elem.is_nested
      or elem.is_quantized
      # `out=` does not support automatic differentiation.
      or (torch.is_grad_enabled() and any(x.requires_grad for x in batch))
      # Such a subclass, e.g. `DTensor`, may not support a plain tensor as
      # `out`.
      or any(
          type(x).__torch_dispatch__ is not torch.Tensor.__torch_dispatch__
          for x in batch
      )
  ):
    return torch_collate.collate_tensor_fn(batch, collate_fn_map=collate_fn_map)
  # `torch.stack` promotes the dtypes of the tensors, and writes into `out` only
  # if it has the promoted dtype.
  dtype = functools.reduce(torch.promote_types, (x.dtype for x in batch))
  # The device is set, since the default device, e.g. of `torch.device("cuda")`
  # as a context manager, may be another one.
  out = torch.empty(
      (len(batch), *elem.shape), dtype=dtype, device="cpu", pin_memory=True
  )
  return torch.stack(batch, 0, out=out)


def _collate_and_pin(
    batch: Sequence[Any],
    *,
    collate_fn_map: dict[Any, Any] | None = None,
    collate_fn: Callable[..., Any],
) -> Any:
  """Collates with ``collate_fn`` and copies the tensor to pinned memory.

  Used for Python and NumPy scalars, which ``collate_fn`` turns into a tensor
  of one value per element: the copy is small. A tensor that ``collate_fn``
  creates on another device than the CPU, which is the default device, is
  returned as it is.

  Args:
    batch: The scalars to collate.
    collate_fn_map: The collate functions, as ``collate`` passes them.
    collate_fn: The PyTorch collate function of the scalars.

  Returns:
    The tensor of the scalars, in pinned memory if it is on the CPU.
  """
  collated = collate_fn(batch, collate_fn_map=collate_fn_map)
  if collated.device.type != "cpu":
    return collated
  return collated.pin_memory()


def _pinned_collate_fn_map(
    torch_collate: Any, collate_fn_map: dict[Any, Any]
) -> dict[Any, Any]:
  """Returns ``collate_fn_map`` with collate functions that pin their output.

  PyTorch's collate functions that create tensors are replaced. The other
  collate functions, such as the ones that users add, are kept: their output is
  pinned by ``device_put``, as before.

  Args:
    torch_collate: The ``torch.utils.data._utils.collate`` module, which is
      imported lazily by the caller.
    collate_fn_map: The collate functions to replace.
  """
  scalar_fns = (
      torch_collate.collate_float_fn,
      torch_collate.collate_int_fn,
      torch_collate.collate_numpy_scalar_fn,
  )

  def pinned(fn: Any) -> Any:
    if fn is torch_collate.collate_tensor_fn:
      return _collate_tensor_fn_pinned
    # NumPy arrays are converted to tensors, which are collated with the
    # function of `torch.Tensor`.
    if any(fn is scalar_fn for scalar_fn in scalar_fns):
      return functools.partial(_collate_and_pin, collate_fn=fn)
    return fn

  return {key: pinned(fn) for key, fn in collate_fn_map.items()}


class _TorchDefaultCollate:
  """Picklable lazy wrapper around ``torch.utils.data.default_collate``.

  Implements ``batch.BatchFn`` (``__call__`` + ``output_spec``) so
  ``grain.experimental.get_element_spec`` continues to work on batched
  ``grain.experimental.torch`` datasets without importing ``torch`` eagerly.

  Unlike ``default_collate``, it also collates the types that are registered
  with ``torch.utils._pytree``, such as dataclasses registered with
  ``register_dataclass``: their children are collated, and the batch has the
  type of the elements.

  Attributes:
    pin_memory_device: The CUDA device to collate into pinned memory for, or
      ``None`` to collate into ordinary memory. Pinned memory is allocated with
      it as the current CUDA device, so that no CUDA context is created on
      another device. Grain's worker processes do not pin memory, which would
      not be pinned in the main process.
  """

  def __init__(self, pin_memory_device: Any = None):
    self.pin_memory_device = pin_memory_device

  def __call__(self, elements: Sequence[Any]) -> Any:
    from torch.utils.data._utils import collate as torch_collate  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    collate_fn_map = _collate_fn_map(torch_collate)
    if (
        self.pin_memory_device is None
        or process_prefetch.is_in_worker_process()
    ):
      return torch_collate.collate(elements, collate_fn_map=collate_fn_map)
    import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    with torch.cuda.device(self.pin_memory_device):
      return torch_collate.collate(
          elements,
          collate_fn_map=_pinned_collate_fn_map(torch_collate, collate_fn_map),
      )

  def output_spec(
      self, input_spec: Any, batch_size: int, drop_remainder: bool
  ) -> Any:
    dim0 = batch_size if drop_remainder else None
    return _batched_spec(input_spec, dim0)


default_collate = _TorchDefaultCollate()


@typing.runtime_checkable
class SupportsPinnedMemoryOutput(Protocol):
  """Protocol for datasets that can collate their output into pinned memory.

  The PyTorch counterpart of ``base.SupportsSharedMemoryOutput``: a batch that
  is collated into pinned memory is copied to a CUDA device without first being
  copied to pinned memory. ``device_put`` enables it for a CUDA device.
  """

  def enable_pinned_memory_output(
      self, device: Any, max_buffered_batches: int
  ) -> None:
    """Enables pinned memory output for the dataset.

    Args:
      device: The CUDA ``torch.device`` that the output is copied to.
      max_buffered_batches: The maximum number of batches that the prefetch
        buffers between the batches and the output of the dataset can hold, as
        ``maybe_enable_pinned_memory_output`` takes it.
    """
    ...


def _pinned_batch_fn(batch_fn: Any, device: Any) -> Any:
  """Returns ``batch_fn``, collating into pinned memory if it is the default.

  A new collate function is returned rather than ``batch_fn`` changed, since
  ``default_collate`` is shared by all the datasets. Other batch functions are
  returned as they are.

  Args:
    batch_fn: The batch function of a dataset.
    device: The CUDA ``torch.device`` that the output is copied to.
  """
  if type(batch_fn) is _TorchDefaultCollate:  # pylint: disable=unidiomatic-typecheck
    return _TorchDefaultCollate(pin_memory_device=device)
  return batch_fn


class BatchMapDataset(batch_ds.BatchMapDataset[T]):
  """``grain.MapDataset.batch`` that can collate into pinned memory."""

  def enable_pinned_memory_output(
      self, device: Any, max_buffered_batches: int
  ) -> None:
    # Its output is the batches, which no prefetch buffer holds yet.
    del max_buffered_batches
    self._batch_fn = _pinned_batch_fn(self._batch_fn, device)


class BatchIterDataset(batch_ds.BatchIterDataset[T]):
  """``grain.IterDataset.batch`` that can collate into pinned memory."""

  def enable_pinned_memory_output(
      self, device: Any, max_buffered_batches: int
  ) -> None:
    # Its output is the batches, which no prefetch buffer holds yet.
    del max_buffered_batches
    self._batch_fn = _pinned_batch_fn(self._batch_fn, device)


# The datasets that output the elements of their parent unchanged, in the same
# process. Pinned memory output is enabled through them. Subclasses are not
# included, since they may change the elements.
_ELEMENT_PRESERVING_DATASETS = (
    dataset.WithOptionsIterDataset,
    prefetch.PrefetchIterDataset,
    prefetch.ThreadPrefetchIterDataset,
    repeat.RepeatMapDataset,
    shuffle.ShuffleMapDataset,
    slice_ds.SliceMapDataset,
)


def _buffer_size(size: Any) -> float:
  """Returns the number of elements that a buffer of ``size`` can hold.

  Args:
    size: An ``int``, or an autotuned size, which can grow, so that the number
      of elements is unbounded.
  """
  return size if type(size) is int else math.inf  # pylint: disable=unidiomatic-typecheck


def _max_buffered_elements(ds: Any) -> float:
  """Returns how many elements of its parent ``ds`` can hold in a buffer.

  Args:
    ds: One of ``_ELEMENT_PRESERVING_DATASETS``.
  """
  # pylint: disable=protected-access
  if isinstance(ds, prefetch.PrefetchIterDataset):
    read_options = ds._read_options
    if type(read_options.num_threads) is int and read_options.num_threads == 0:  # pylint: disable=unidiomatic-typecheck
      return 0
    return _buffer_size(read_options.prefetch_buffer_size)
  if isinstance(ds, prefetch.ThreadPrefetchIterDataset):
    return _buffer_size(ds._prefetch_buffer_size)
  # pylint: enable=protected-access
  return 0


def maybe_enable_pinned_memory_output(
    ds: dataset.MapDataset[Any] | dataset.IterDataset[Any],
    device: Any,
    *,
    max_buffered_batches: int,
) -> None:
  """Enables pinned memory output for the batches that ``ds`` outputs, if any.

  The parents of ``ds`` are searched, through the datasets that output the
  elements of their parent unchanged in the same process, for a dataset that
  supports pinned memory output, as Grain enables shared memory output on the
  dataset that ``mp_prefetch`` prefetches from. The search stops at any other
  dataset, such as ``map``, whose elements might not be the batches, and
  ``mp_prefetch``, whose elements come from other processes: pinned memory is
  pinned only in the process that allocates it.

  Pinned memory cannot be swapped out, and all the batches that the prefetch
  buffers between the dataset and ``ds`` hold would be pinned. The search also
  stops when these buffers can hold more than ``max_buffered_batches`` batches,
  e.g. the 500 elements of the default ``ReadOptions`` of ``to_iter_dataset``.

  Args:
    ds: The dataset whose output is copied to ``device``.
    device: The CUDA ``torch.device`` that the output is copied to.
    max_buffered_batches: The maximum number of batches that the prefetch
      buffers between the dataset and ``ds`` can hold.
  """
  buffered_batches = 0
  while not isinstance(ds, SupportsPinnedMemoryOutput):
    if type(ds) not in _ELEMENT_PRESERVING_DATASETS:
      return
    buffered_batches += _max_buffered_elements(ds)
    if buffered_batches > max_buffered_batches:
      return
    ds = ds._parent  # pylint: disable=protected-access
  ds.enable_pinned_memory_output(
      device, max_buffered_batches - int(buffered_batches)
  )

