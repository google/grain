# Copyright 2023 Google LLC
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
"""Implements batch transformations."""

from __future__ import annotations

from collections.abc import Sequence
import concurrent.futures
import functools
import math
import pprint
import sys
from typing import Any, Callable, Generic, Protocol, TypeVar, cast, runtime_checkable

from grain._src.core import tree_lib
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats
from grain._src.python.ipc import shared_memory_array
import numpy as np


T = TypeVar("T")
S = TypeVar("S")

_BATCH_MAP_PUSHDOWN_EXPERIMENT = "EXP_batch_map_pushdown"
_PARALLEL_BATCH_EXPERIMENT = "EXP_parallel_batch"


def _is_experiment_enrolled(experiment_name: str) -> bool:
  return False


# The threshold (in bytes) for falling back to the serial `np.stack`  batching
# implementation. If the batch has a smaller size than this threshold, the
# serial `np.stack` implementation will be used instead even if the parallel
# batching experiment is enrolled.
_PARALLEL_BATCHING_MIN_TOTAL_BYTES = 4 * 1024 * 1024

# The threshold (in elements) for falling back to the serial `np.stack` batching
# implementation. If the number of elements to be batched is smaller than this
# threshold, the serial `np.stack` implementation will be used instead even if
# the parallel batching experiment is enrolled.
_PARALLEL_BATCHING_MIN_BATCH_SIZE = 4


class _MakeBatchParallel:
  """A callable class for batching sequences of structured data in parallel.

  This class provides a parallel implementation for batching. When an instance
  of this class is called with a sequence of elements (e.g., a list of
  NumPy arrays), it uses a `ThreadPoolExecutor` to parallelize the memory copy
  operations: for each leaf in the data structure, it pre-allocates a single
  large NumPy array to hold the batched results, and then submits tasks to the
  thread pool to copy each individual element into its corresponding slice of
  the final batch array.

  If the elements to be batched are not NumPy arrays, or if the thread pool is
  not available, it falls back to the standard serial `np.stack` operation.

  The class is designed to be a drop-in replacement for the standard batching
  `_make_batch` function and integrates with `tree_lib.map_structure` to handle
  arbitrarily nested data structures.

  Note: This is an experimental feature and is only active when the
   'EXP_parallel_batch' experiment is enrolled in the Grain configuration.
  """

  def __init__(self):
    self._parallel_batch_executor = concurrent.futures.ThreadPoolExecutor()
    self._output_to_shared_memory = False

  def enable_shared_memory_output(self):
    self._output_to_shared_memory = True

  def _stack(self, xs: Sequence[Any]) -> Any:
    """Stacks elements, optionally into shared memory."""
    if not self._output_to_shared_memory:
      return np.stack(xs)

    first_arg = np.asanyarray(xs[0])
    shape, dtype = (len(xs),) + first_arg.shape, first_arg.dtype
    if dtype.hasobject:
      return np.stack(xs)
    # For string dtypes, np.stack with a pre-allocated out= array would
    # silently truncate strings longer than the first element's width.
    # Fall back to safe np.stack (which infers max-width dtype) + copy.
    if dtype.kind in ("U", "S"):
      stacked = np.stack(xs)
      shm_arr = shared_memory_array.SharedMemoryArray(
          stacked.shape, dtype=stacked.dtype
      )
      np.copyto(shm_arr, stacked, casting="no")
      return shm_arr

    return np.stack(
        xs, out=shared_memory_array.SharedMemoryArray(shape, dtype=dtype)
    )

  def __call__(self, values: Sequence[T]) -> T:
    def _batch_fn(*xs: Sequence[T]) -> T:
      # If the thread pool is not available or the elements are not NumPy
      # arrays, fall back to the standard serial `np.stack` operation.
      all_ndarray = all(isinstance(x, np.ndarray) for x in xs)
      if (self._parallel_batch_executor is None) or not all_ndarray:
        return self._stack(xs)
      xs = cast(Sequence[np.ndarray], xs)  # pyrefly: ignore[bad-assignment]
      first_arg = xs[0]
      shape, dtype = (len(xs),) + first_arg.shape, first_arg.dtype  # pyrefly: ignore[missing-attribute]
      # For string dtypes, the parallel path would silently truncate strings
      # because the output array dtype is inferred from the first element only.
      # Fall back to the serial _stack path which handles strings correctly.
      if dtype.kind in ("U", "S"):
        return self._stack(xs)
      # Fall back to the standard serial `np.stack` operation if the size of
      # of the entire batch is smaller (measured in bytes) than the threshold.
      if sum(x.nbytes for x in xs) < _PARALLEL_BATCHING_MIN_TOTAL_BYTES:  # pyrefly: ignore[missing-attribute]
        return self._stack(xs)

      # Assignment broadcasts singleton axes, whereas np.stack requires
      # identical shapes. Check before allocating output or scheduling copies.
      if any(x.shape != first_arg.shape for x in xs):
        raise ValueError("all input arrays must have the same shape")

      if not self._output_to_shared_memory or dtype.hasobject:
        out = np.empty(shape, dtype=dtype)
      else:
        out = shared_memory_array.SharedMemoryArray(shape, dtype=dtype)

      # For each input array, submit a parallel task to the thread pool to copy
      # the data into the corresponding slice of the output array.
      fs = []
      for i, x in enumerate(xs):
        fs.append(self._parallel_batch_executor.submit(out.__setitem__, i, x))
      # Wait for all submitted futures to complete (blocking operation).
      for f in fs:
        f.result()

      return out  # pyrefly: ignore[bad-return]

    if not values:
      raise ValueError("Cannot batch 0 values. Please file a bug.")

    try:
      result = tree_lib.map_structure(_batch_fn, *values)
      return result
    except ValueError as e:
      # NumPy error message doesn't include actual shapes and dtypes. Provide a
      # more helpful error message.
      raise ValueError(
          "Expected all input elements to have the same structure but got:\n"
          f"{pprint.pformat(tree_lib.spec_like(values))}"
      ) from e

  def __reduce__(self):
    state = self.__dict__.copy()
    # ThreadPoolExecutor is not picklable.
    # We rely on __init__ to recreate it during unpickling.
    state.pop("_parallel_batch_executor", None)
    return (self.__class__, (), state)

  def __del__(self):
    if self._parallel_batch_executor:
      self._parallel_batch_executor.shutdown(wait=False, cancel_futures=True)
      self._parallel_batch_executor = None  # pyrefly: ignore[bad-assignment]


def make_batch(
    values: Sequence[T], *, output_to_shared_memory: bool = False
) -> T:
  """Returns a batch of values with a new batch dimension at the front."""
  if not values:
    raise ValueError("Cannot batch 0 values. Please file a bug.")

  if len(values) == 1:
    return tree_lib.map_structure(
        # x[np.newaxis, ...] is sightly faster but only works for np.ndarray.
        lambda x: np.expand_dims(x, axis=0),
        values[0],
    )
  stacking_function = lambda *xs: np.stack(xs)
  if output_to_shared_memory:

    def shm_stacking_function(*args):
      first_arg = np.asanyarray(args[0])
      shape, dtype = (len(args),) + first_arg.shape, first_arg.dtype
      if dtype.hasobject:
        return np.stack(args)
      # For string dtypes, np.stack with a pre-allocated out= array would
      # silently truncate strings longer than the first element's width.
      # Fall back to safe np.stack (which infers max-width dtype) + copy.
      if dtype.kind in ("U", "S"):
        stacked = np.stack(args)
        shm_arr = shared_memory_array.SharedMemoryArray(
            stacked.shape, dtype=stacked.dtype
        )
        np.copyto(shm_arr, stacked, casting="no")
        return shm_arr
      return np.stack(
          args, out=shared_memory_array.SharedMemoryArray(shape, dtype=dtype)
      )

    stacking_function = shm_stacking_function

  try:
    return tree_lib.map_structure(stacking_function, *values)

  except ValueError as e:
    # NumPy error message doesn't include actual shapes and dtypes. Provide a
    # more helpful error message.
    raise ValueError(
        "Expected all input elements to have the same structure but got:\n"
        f"{pprint.pformat(tree_lib.spec_like(values))}"
    ) from e


def batch_and_pad(
    values: Sequence[T], *, batch_size: int, pad_value: Any = 0
) -> T:
  """Batches the given values and, if needed, pads the batch to the given size.

  Can be passed to `ds.batch` as `batch_fn` to avoid the need to drop the
  remainder data and pad it instead.

  Example usage::

    ds = grain.MapDataset.range(1, 5)
    batch_size = 3
    batch_fn = functools.partial(
        grain.experimental.batch_and_pad, batch_size=batch_size)
    ds = ds.batch(batch_size, batch_fn=batch_fn)
    list(ds) == [np.ndarray([1, 2, 3]), np.ndarray([4, 0, 0])]

  Args:
    values: The values to batch.
    batch_size: Target batch size. If the number of values is smaller than this,
      the batch is padded with `pad_value` to the given size.
    pad_value: The value to use for padding.

  Returns:
    A batch of values with a new batch dimension at the front.
  """
  if not values:
    raise ValueError("Cannot batch 0 values.")
  elif len(values) > batch_size:
    raise ValueError(f"Cannot batch {len(values)} values to {batch_size}.")
  elif len(values) == batch_size:
    return make_batch(values)
  expanded_values = tree_lib.map_structure(
      lambda x: np.expand_dims(x, axis=0), values
  )
  padding_size = batch_size - len(values)
  padding = tree_lib.map_structure(
      lambda x: np.full(
          shape=(padding_size,) + x.shape[1:],
          fill_value=pad_value,
          dtype=x.dtype,
      ),
      expanded_values[0],
  )
  try:
    return tree_lib.map_structure(
        lambda *xs: np.concatenate(xs, axis=0), *expanded_values, padding
    )
  except ValueError as e:
    # NumPy error message doesn't include actual shapes and dtypes. Provide a
    # more helpful error message.
    raise ValueError(
        "Expected all input elements to have the same structure but got:\n"
        f"{pprint.pformat(tree_lib.spec_like(values))}"
    ) from e


class _BatchDatasetIterator(dataset.DatasetIterator[T]):
  """Iterator that batches elements."""

  def __init__(
      self,
      parent: dataset.DatasetIterator[S],
      batch_size: int,
      drop_remainder: bool,
      batch_fn: Callable[[Sequence[S]], T],
  ):
    super().__init__(parent)
    self._batch_size = batch_size
    self._drop_remainder = drop_remainder
    self._batch_fn = batch_fn  # pyrefly: ignore[invalid-type-var]

  @stats.record_next_duration_if_output
  @stats.trace_input_pipeline_next(stage_category=stats.IPL_CAT_PREPROCESSING)
  def __next__(self) -> T:
    values = []
    for _ in range(self._batch_size):
      try:
        values.append(next(self._parent))
      except StopIteration as e:
        if self._drop_remainder:
          raise e
        break
    if not values:
      raise StopIteration
    with self._stats.record_self_time():
      return self._stats.record_output_spec(self._batch_fn(values))

  def get_state(self):
    return self._parent.get_state()

  def set_state(self, state):
    self._parent.set_state(state)

  def _get_next_index(self) -> int:
    return (
        dataset.get_next_index(self._parent) + self._batch_size - 1
    ) // self._batch_size

  def _set_next_index(self, index: int) -> None:
    dataset.set_next_index(self._parent, index * self._batch_size)

  def __str__(self) -> str:
    return (
        f"BatchDatasetIterator(batch_size={self._batch_size},"
        f" drop_remainder={self._drop_remainder})"
    )


@runtime_checkable
class BatchFn(Protocol, Generic[S, T]):
  """Custom batch function that support element spec inference.

  If you need a custom batch function with `ds.batch(batch_fn=...)`, you can
  implement this protocol to allow `batch` to infer the element spec of the
  batched dataset. If not implemented, the output element spec will be unknown.
  """

  def __call__(self, elements: Sequence[S]) -> T:
    """Batches elements."""

  def output_spec(
      self, input_spec: Any, batch_size: int, drop_remainder: bool
  ) -> Any:
    """Returns the element spec for batches produced by this function."""


def _get_batch_element_spec(
    input_spec: Any,
    batch_size: int,
    drop_remainder: bool,
    batch_fn: Callable[[Sequence[Any]], Any],
) -> Any:
  """Returns the element spec of the batched dataset."""

  wrapped_batch_fn = batch_fn
  if isinstance(batch_fn, functools.partial):
    wrapped_batch_fn = batch_fn.func

  if isinstance(wrapped_batch_fn, BatchFn):
    return wrapped_batch_fn.output_spec(input_spec, batch_size, drop_remainder)

  if wrapped_batch_fn is not make_batch and not isinstance(
      wrapped_batch_fn, _MakeBatchParallel
  ):
    raise NotImplementedError(
        "Element spec inference is not supported with custom batching functions"
    )
  batch_size = batch_size if drop_remainder else None  # pyrefly: ignore[bad-assignment]
  return tree_lib.map_structure(
      lambda x: base.ShapeDtypeStruct(
          shape=(batch_size,) + x.shape, dtype=x.dtype
      ),
      input_spec,
  )


def _validate_batch(
    ds: dataset.MapDataset | dataset.IterDataset,
    parent: dataset.MapDataset | dataset.IterDataset,
    batch_size: int,
    drop_remainder: bool,
    batch_fn: Callable[..., Any] | None,
) -> None:
  """Has the parents of `ds`, recursively, validate its `batch` operation."""
  parent._validate_parents(  # pylint: disable=protected-access
      dataset.ValidationRequest(
          operation="batch",
          requester=ds,
          arguments={
              "batch_size": batch_size,
              "drop_remainder": drop_remainder,
              "batch_fn": batch_fn,
          },
      )
  )


class BatchMapDataset(dataset.MapDataset[T]):
  """Batch transformation for non-sparse MapDatasets."""

  def __init__(
      self,
      parent: dataset.MapDataset[S],
      batch_size: int,
      drop_remainder: bool = False,
      batch_fn: Callable[[Sequence[S]], T] | None = None,
  ):
    """A MapDataset that batches elements.

    Args:
      parent: The parent MapDataset whose elements are batched.
      batch_size: The number of elements to batch together.
      drop_remainder: Whether to drop the last batch if it is smaller than
        batch_size.
      batch_fn: A function that takes a list of elements and returns a batch.
        Defaults to stacking the elements along a new batch dimension.
    """
    super().__init__(parent)
    if batch_size <= 0:
      raise ValueError("batch_size must be positive.")
    # A sparse parent, such as `FilterMapDataset`, rejects it.
    _validate_batch(self, parent, batch_size, drop_remainder, batch_fn)
    self._batch_size = batch_size
    self._drop_remainder = drop_remainder
    self._batch_fn = make_batch if batch_fn is None else batch_fn  # pyrefly: ignore[invalid-type-var]
    self._update_length()

  def _update_length(self) -> None:
    self._parent_length = len(self._parent)
    if self._drop_remainder:
      self._length = self._parent_length // self._batch_size
    else:
      self._length = math.ceil(self._parent_length / self._batch_size)

  def set_slice(self, sl: slice, sequential_slice: bool = False) -> None:
    dataset.set_slice(self._parent, sl, sequential_slice)
    self._update_length()

  def _get_parent_items(self, items):
    # Leverage batch pushdown API to retrieve multiple items at once if the
    # experiment is enrolled.
    if _is_experiment_enrolled(_BATCH_MAP_PUSHDOWN_EXPERIMENT):
      return self._parent._getitems(list(items))  # pylint: disable=protected-access
    return [self._parent[i] for i in items]

  def __len__(self):
    return self._length

  def __getitem__(self, index):
    if isinstance(index, slice):
      return self.slice(index)
    # Each epoch gets batched separately. If users want to batch across epochs
    # they can repeat() before the batch().
    epoch, index_in_epoch = divmod(index, self._length)
    # Get range within the epoch without going outside the epoch.
    start = index_in_epoch * self._batch_size
    stop = min(self._parent_length, (index_in_epoch + 1) * self._batch_size)
    # Add offset for epoch.
    start += epoch * self._parent_length
    stop += epoch * self._parent_length
    values = self._get_parent_items(range(start, stop))
    with self._stats.record_self_time():
      try:
        return self._stats.record_output_spec(self._batch_fn(values))
      except ValueError as e:
        if sys.version_info >= (3, 11):
          e.add_note(
              "\nIf you are trying to batch elements after a sparse "
              "transformation, such as `filter`, you need to first convert the "
              "dataset to `IterDataset` with `to_iter_dataset()` and then "
              "apply `batch`."
          )
        raise e

  @property
  def _element_spec(self) -> Any:
    return _get_batch_element_spec(
        dataset.get_element_spec(self._parent),
        self._batch_size,
        self._drop_remainder,
        self._batch_fn,
    )

  def __str__(self) -> str:
    return (
        f"BatchMapDataset(batch_size={self._batch_size},"
        f" drop_remainder={self._drop_remainder})"
    )

  def enable_shared_memory_output(self) -> None:
    if self._batch_fn is make_batch:
      self._batch_fn = functools.partial(
          make_batch, output_to_shared_memory=True
      )
    elif hasattr(self._batch_fn, "enable_shared_memory_output"):
      self._batch_fn.enable_shared_memory_output()


class BatchIterDataset(dataset.IterDataset[T]):
  """Batch transformation for IterDatasets."""

  def __init__(
      self,
      parent: dataset.IterDataset[S],
      batch_size: int,
      drop_remainder: bool = False,
      batch_fn: Callable[[Sequence[S]], T] | None = None,
  ):
    """A IterDataset that batches elements.

    Args:
      parent: The parent IterDataset whose elements are batched.
      batch_size: The number of elements to batch together.
      drop_remainder: Whether to drop the last batch if it is smaller than
        batch_size.
      batch_fn: A function that takes a list of elements and returns a batch.
        Defaults to stacking the elements along a new batch dimension. If
        defined, the parallelized batch experiment will be disabled.
    """
    super().__init__(parent)
    if batch_size <= 0:
      raise ValueError("batch_size must be positive.")
    _validate_batch(self, parent, batch_size, drop_remainder, batch_fn)
    self._batch_size = batch_size
    self._drop_remainder = drop_remainder
    self._batch_fn = make_batch if batch_fn is None else batch_fn  # pyrefly: ignore[invalid-type-var]
    # `_is_experiment_enrolled()` also records the eligibility signal for
    # `EXP_parallel_batch`, so it must stay last in this short-circuited chain:
    # only pipelines that pass the eligibility checks (batch_fn is None,
    # batch_size >= _PARALLEL_BATCHING_MIN_BATCH_SIZE) can be affected by the
    # experiment and should be counted.
    if (
        batch_fn is None
        and batch_size >= _PARALLEL_BATCHING_MIN_BATCH_SIZE
        and _is_experiment_enrolled(_PARALLEL_BATCH_EXPERIMENT)
    ):
      self._batch_fn = _MakeBatchParallel()

  def __iter__(self) -> _BatchDatasetIterator[T]:
    parent_iter = self._parent.__iter__()
    return _BatchDatasetIterator(
        parent_iter,
        self._batch_size,
        drop_remainder=self._drop_remainder,
        batch_fn=self._batch_fn,
    )

  @property
  def _element_spec(self) -> Any:
    return _get_batch_element_spec(
        dataset.get_element_spec(self._parent),
        self._batch_size,
        self._drop_remainder,
        self._batch_fn,
    )

  def __str__(self) -> str:
    return (
        f"BatchIterDataset(batch_size={self._batch_size},"
        f" drop_remainder={self._drop_remainder})"
    )

  def enable_shared_memory_output(self) -> None:
    if isinstance(self._batch_fn, _MakeBatchParallel):
      self._batch_fn.enable_shared_memory_output()
    elif self._batch_fn is make_batch:
      self._batch_fn = functools.partial(
          make_batch, output_to_shared_memory=True
      )
    elif isinstance(self._batch_fn, base.SupportsSharedMemoryOutput):
      self._batch_fn.enable_shared_memory_output()
