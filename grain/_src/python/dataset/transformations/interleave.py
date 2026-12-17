# Copyright 2024 Google LLC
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
"""Implements dataset interleaving."""

import collections
from collections.abc import Sequence
import copy
import functools
import threading
from typing import Any, TypeVar, cast
import weakref

from absl import logging
from concurrent import futures
from grain._src.python import options as grain_options
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats
from grain._src.python.dataset.transformations import prefetch

T = TypeVar("T")


class InterleaveDatasetIterator(dataset.DatasetIterator[T]):
  """Iterates over the interleaved datasets."""

  def __init__(
      self,
      datasets: Sequence[dataset.IterDataset[T] | dataset.MapDataset[T]],
      cycle_length: int,
      num_make_iter_threads: int = 1,
      make_iter_buffer_size: int = 1,
      iter_buffer_size: int = 1,
  ):
    # `datasets` is allowed to be a lazily evaluated `MapDataset`. We avoid
    # passing it as `parents` to not trigger evaluation early.
    super().__init__()
    self._datasets = datasets
    self._num_make_iter_threads = num_make_iter_threads
    self._make_iter_buffer_size = make_iter_buffer_size
    self._iter_buffer_size = iter_buffer_size
    source_ds = dataset.MapDataset.source(datasets)
    map_ds = source_ds.map(
        functools.partial(
            _add_prefetch_and_make_iterator,
            # We use weakref to avoid a circular reference. The
            # InterleaveDatasetIterator holds a reference to the
            # prefetch iterator in `self._prefetch_ds_iter`.
            # The call to `_add_prefetch_and_make_iterator` (and the
            # partial object) would hold a reference to the
            # InterleaveDatasetIterator. This would prolong its lifetime
            # leading to increased resource usage.
            interleave_iterator=weakref.ref(self),
            start_prefetch=True,
        )
    )
    self._prefetch_ds_iter = map_ds.to_iter_dataset(  # pyrefly: ignore[invalid-type-var]
        grain_options.ReadOptions(
            num_threads=self._num_make_iter_threads,
            prefetch_buffer_size=self._make_iter_buffer_size,
        )
    ).__iter__()
    # `_prefetch_ds_iter` is an internal helper for asynchronously creating
    # child iterators; keep it and its map parents out of the stats registry.
    source_ds._stats = stats._NULL_STATS  # pylint: disable=protected-access
    map_ds._stats = stats._NULL_STATS  # pylint: disable=protected-access
    self._prefetch_ds_iter._stats = stats._NULL_STATS  # pylint: disable=protected-access
    self._cycle_length: int = min(cycle_length, len(datasets))
    self._next_index_in_cycle: int = 0
    self._next_index_in_datasets: int = 0
    self._iterators_in_use_indices: list[int] = list(range(self._cycle_length))
    self._iterators_in_use: list[dataset.DatasetIterator[T] | None] = [
        None
    ] * self._cycle_length
    self._exhausted_iterator_state: list[dict[str, Any] | None] = [
        None
    ] * self._cycle_length
    self._started = False
    self._stats_lock = threading.RLock()
    self._parent_stats: list[stats.Stats | None] = [None] * self._cycle_length
    self._keep_iterators_after_stop_iteration = False
    self._exhausted_iterators: list[
        tuple[int, dataset.DatasetIterator[T]] | None
    ] = [None] * self._cycle_length
    # Future states used for elastic iterators
    self._future_states: dict[int, Any] = {}
    self._cached_start_states: dict[int, Any] = {}

  @stats.record_next_duration_if_output
  @stats.trace_input_pipeline_next(stage_category=stats.IPL_CAT_PREPROCESSING)
  def __next__(self) -> T:
    self._assert_not_closed()
    if not self._started:
      # Sub-iterators in `_iterators_in_use` may be unstarted (created by
      # `get_state()`/`set_state()`, or stopped by `set_state()`). Start them
      # all in parallel now; otherwise each would start lazily on its first
      # read, causing `mp_prefetch` workers to spawn serially.
      self.start_prefetch()
    self._started = True
    timer = stats.Timer()
    _ = self._stats  # eagerly initialize stats
    while True:
      if iterator_to_use := self._iterators_in_use[self._next_index_in_cycle]:
        with timer:
          self._attach_child_stats(self._next_index_in_cycle, iterator_to_use)
        try:
          result = iterator_to_use.__next__()
          interleave_stats = self._stats
          with interleave_stats.record_self_time(offset_ns=timer.value()):
            self._next_index_in_cycle = (
                self._next_index_in_cycle + 1
            ) % self._cycle_length
            result = interleave_stats.record_bytes_produced(result)
            return interleave_stats.record_output_spec(result)
        except StopIteration:
          with timer:
            self._exhausted_iterator_state[self._next_index_in_cycle] = (
                iterator_to_use.get_state()
            )
            if self._keep_iterators_after_stop_iteration:
              self._exhausted_iterators[self._next_index_in_cycle] = (
                  self._iterators_in_use_indices[self._next_index_in_cycle],
                  iterator_to_use,
              )
            with self._stats_lock:
              self._iterators_in_use[self._next_index_in_cycle] = None
            self._next_index_in_cycle = (
                self._next_index_in_cycle + 1
            ) % self._cycle_length
            continue
      with timer:
        if self._next_index_in_datasets < len(self._datasets):
          new_iter = next(self._prefetch_ds_iter)
          # For elastic iterators, we might have a future state saved for this
          # dataset iterator from which to resume from.
          if self._next_index_in_datasets in self._future_states and new_iter:
            future_state = self._future_states.pop(self._next_index_in_datasets)
            new_iter.set_state(future_state)  # pyrefly: ignore[missing-attribute]
          with self._stats_lock:
            self._iterators_in_use[self._next_index_in_cycle] = new_iter
            self._exhausted_iterator_state[self._next_index_in_cycle] = None
            self._iterators_in_use_indices[self._next_index_in_cycle] = (
                self._next_index_in_datasets
            )
            if new_iter is not None:
              # Attach child stats immediately so the child iterator is removed
              # from the root pipeline registry before its first `__next__`.
              self._attach_child_stats(self._next_index_in_cycle, new_iter)
          self._next_index_in_datasets += 1
        elif not any(self._iterators_in_use):
          raise StopIteration
        else:
          self._next_index_in_cycle = (
              self._next_index_in_cycle + 1
          ) % self._cycle_length

  def get_state(self):
    iterators_in_use_states = [None] * self._cycle_length
    for i in range(self._cycle_length):
      it = self._iterators_in_use[i]
      if it is not None:
        iterators_in_use_states[i] = it.get_state()  # pyrefly: ignore[unsupported-operation]
      elif self._exhausted_iterator_state[i] is not None:
        iterators_in_use_states[i] = self._exhausted_iterator_state[i]  # pyrefly: ignore[unsupported-operation]
      elif self._next_index_in_datasets >= len(self._datasets):
        break
      else:
        if self._started:
          it = next(self._prefetch_ds_iter)
        else:
          it = _add_prefetch_and_make_iterator(
              self._datasets[self._next_index_in_datasets],
              interleave_iterator=weakref.ref(self),
              start_prefetch=self._started,
          )
        self._iterators_in_use[i] = it
        iterators_in_use_states[i] = it.get_state()  # pyrefly: ignore[unsupported-operation]
        self._iterators_in_use_indices[i] = self._next_index_in_datasets
        self._next_index_in_datasets += 1
    if not self._started:
      self._prefetch_ds_iter.set_state(
          {"next_index": self._next_index_in_datasets}
      )
    # Use int instead of bool as it is friendly for Pathways remote python.
    exhausted = [
        int(self._exhausted_iterator_state[i] is not None)
        for i in range(self._cycle_length)
    ]
    state = {
        "next_index_in_cycle": self._next_index_in_cycle,
        "next_index_in_datasets": self._next_index_in_datasets,
        "iterators_in_use_indices": self._iterators_in_use_indices.copy(),
        "iterators_in_use_states": iterators_in_use_states,
        "exhausted": exhausted,
        "future_states": self._future_states,
    }
    return state

  def get_shard_states(self) -> Sequence[Any]:
    """Retrieves individual shard states for elastic resizing."""
    state = self.get_state()
    indices = state["iterators_in_use_indices"]
    states = state["iterators_in_use_states"]
    exhausted = state["exhausted"]
    next_index_in_datasets = state["next_index_in_datasets"]

    shard_states = [None] * len(self._datasets)

    for i in range(len(self._datasets)):  # pylint: disable=protected-access
      # `next_index_in_datasets` marks the end of the cycle. If the current
      # shard index is greater than or equal to `next_index_in_datasets`, it
      # means the current shard has not yet started to be iterated on or have a
      # future state has been saved for it.
      if i >= next_index_in_datasets:
        if i in self._future_states:
          shard_states[i] = {  # pyrefly: ignore[unsupported-operation]
              "exhausted": 0,
              "state": self._future_states[i],
          }
        else:
          shard_states[i] = {  # pyrefly: ignore[unsupported-operation]
              "exhausted": 0,
              "state": self._get_iterator_start_state(i),  # pylint: disable=protected-access
          }
      elif i not in indices:
        # These shards are exhausted but should still create a state to maintain
        # static state spec shapes.
        shard_states[i] = {  # pyrefly: ignore[unsupported-operation]
            "exhausted": 1,
            "state": self._get_iterator_start_state(i),  # pylint: disable=protected-access
        }

    for index, ds_state, is_exhausted in zip(indices, states, exhausted):
      # These shards are currently being iterated on.
      shard_states[index] = {  # pyrefly: ignore[unsupported-operation]
          "exhausted": is_exhausted,
          "state": ds_state,
      }

    return shard_states

  def set_state(self, state):
    exhausted = state["exhausted"]
    for index_in_cycle, (index_in_datasets, it_state) in enumerate(
        zip(state["iterators_in_use_indices"], state["iterators_in_use_states"])
    ):
      if it_state is None:
        self._iterators_in_use[index_in_cycle] = None
      elif exhausted[index_in_cycle] == 0:
        iterator = self._iterators_in_use[index_in_cycle]
        if (
            index_in_datasets != self._iterators_in_use_indices[index_in_cycle]
            or iterator is None
        ):
          # The iterator currently in use is either exhausted or corresponds to
          # a different dataset. We need to create a new iterator or check the
          # exhausted iterators list.
          if (
              self._keep_iterators_after_stop_iteration
              and self._exhausted_iterators[index_in_cycle] is not None
              and self._exhausted_iterators[index_in_cycle][0]  # pyrefly: ignore[unsupported-operation]
              == index_in_datasets
          ):
            _, iterator = self._exhausted_iterators[index_in_cycle]  # pyrefly: ignore[not-iterable]
            self._exhausted_iterators[index_in_cycle] = None
          else:
            iterator = _add_prefetch_and_make_iterator(
                self._datasets[index_in_datasets],
                interleave_iterator=weakref.ref(self),
                start_prefetch=False,
            )
        # Only update the iterator state if it is given
        if it_state:
          iterator.set_state(it_state)
        self._iterators_in_use[index_in_cycle] = iterator
      else:
        self._exhausted_iterator_state[index_in_cycle] = it_state
        self._iterators_in_use[index_in_cycle] = None

    self._prefetch_ds_iter.set_state(
        {"next_index": state["next_index_in_datasets"]}
    )
    self._next_index_in_cycle = state["next_index_in_cycle"]
    self._next_index_in_datasets = state["next_index_in_datasets"]
    self._iterators_in_use_indices = state["iterators_in_use_indices"]
    self._future_states = cast(dict[int, Any], state.get("future_states", {}))
    self._started = False

  def set_shard_states(self, shard_states: Sequence[Any]) -> None:
    active_states = []
    for indx, shard_state in enumerate(shard_states):
      if not shard_state["exhausted"]:
        active_states.append((indx, shard_state["state"]))

    iterators_in_use_indices = []
    iterators_in_use_states = []
    exhausted = []
    count = 0
    future_states = {}
    for indx, s in active_states:
      if count < self._cycle_length:
        iterators_in_use_indices.append(indx)
        iterators_in_use_states.append(s)
        exhausted.append(0)
        count += 1
      elif s:
        future_states[indx] = s
    next_index_in_datasets = (
        max(iterators_in_use_indices) + 1 if iterators_in_use_indices else 0
    )

    # This is the case where the cycle length is greater than the number of
    # non-exhausted shards. We will just go back through the datasets to fill
    # the cycle length.
    fill_index = 0
    while count < self._cycle_length and fill_index < len(shard_states):
      if shard_states[fill_index]["exhausted"]:
        iterators_in_use_indices.append(fill_index)
        iterators_in_use_states.append(shard_states[fill_index]["state"])
        exhausted.append(1)
        count += 1
      fill_index += 1

    new_state = {
        "next_index_in_cycle": 0,
        "next_index_in_datasets": next_index_in_datasets,
        "iterators_in_use_indices": iterators_in_use_indices,
        "iterators_in_use_states": iterators_in_use_states,
        "exhausted": exhausted,
        "future_states": future_states,
    }
    self.set_state(new_state)

  def _get_next_index(self) -> int:
    if len(self._datasets) == 1:
      it = self._iterators_in_use[0]
      if it is None:
        return 0
      return dataset.get_next_index(it)
    raise NotImplementedError(
        "get_next_index is not supported for InterleaveDatasetIterator with"
        " more than one dataset."
    )

  def _set_next_index(self, index: int) -> None:
    if len(self._datasets) == 1:
      # Ensure iterator is created by calling get_state.
      _ = self.get_state()
      it = self._iterators_in_use[0]
      assert it is not None
      dataset.set_next_index(it, index)
    else:
      raise NotImplementedError(
          "set_next_index is not supported for InterleaveDatasetIterator with"
          " more than one dataset."
      )

  def set_keep_iterators_after_stop_iteration(
      self, keep_iterators: bool
  ) -> None:
    # Determines whether the iterators should be kept alive after
    # StopIteration is raised by `__next__`. This is used by
    # `RepeatDatasetIterator` to allow for resetting the iterator state and
    # continuing iteration without recreating the iterators.
    self._keep_iterators_after_stop_iteration = keep_iterators

  def close(self) -> None:
    """Closes the iterator and shuts down the iterator prefetching."""
    if self._closed:
      return
    self._closed = True
    self._prefetch_ds_iter.close()
    for iterator in self._iterators_in_use:
      if iterator is not None:
        iterator.close()

  def start_prefetch(self):
    self._started = True
    self._prefetch_ds_iter.start_prefetch()
    with stats._suppress_registry_registration():  # pylint: disable=protected-access
      for it in self._iterators_in_use:
        if it is not None:
          it.start_prefetch()

  def _sync_child_stats(
      self, child_iterator: dataset.DatasetIterator[T]
  ) -> stats.Stats:
    """Ensures `child_iterator`'s stats match this interleave iterator's mode."""
    # pylint: disable=protected-access
    with self._stats_lock:
      interleave_stats = self._stats
      with stats._suppress_registry_registration():
        child_stats = child_iterator._stats
        if isinstance(interleave_stats, stats._ExecutionStats):
          if not isinstance(child_stats, stats._ExecutionStats):
            return child_iterator._initialize_stats(
                base.ExecutionTrackingMode.STAGE_TIMING
            )
        elif (
            isinstance(interleave_stats, stats._DefaultStats)
            and not isinstance(interleave_stats, stats._NullStats)
            and isinstance(child_stats, stats._ExecutionStats)
        ):
          return child_iterator._initialize_stats(
              base.ExecutionTrackingMode.DISABLED
          )
        return child_stats
    # pylint: enable=protected-access

  def _attach_child_stats(
      self, slot_index: int, child_iterator: dataset.DatasetIterator[T]
  ) -> None:
    """Syncs and attaches `child_iterator`'s stats to `self._stats`."""
    # pylint: disable=protected-access
    with self._stats_lock:
      interleave_stats = self._stats
      if isinstance(interleave_stats, stats._NullStats):
        return
      child_stats = self._sync_child_stats(child_iterator)
      if self._parent_stats[slot_index] is not child_stats:
        self._parent_stats[slot_index] = child_stats
        interleave_stats._set_parents(
            [p for p in self._parent_stats if p is not None]
        )
    # pylint: enable=protected-access

  def _initialize_stats(
      self, execution_tracking_mode: base.ExecutionTrackingMode
  ) -> stats.Stats:
    with self._stats_lock:
      if stats.stats_are_permanently_disabled():
        self._stats = stats._NULL_STATS  # pylint: disable=protected-access
        return self._stats
      self._ctx.dataset_options = base.DatasetOptions(
          execution_tracking_mode=execution_tracking_mode
      ).merge(self._ctx.dataset_options)
      with stats._suppress_registry_registration():  # pylint: disable=protected-access
        for idx, it in enumerate(list(self._iterators_in_use)):
          if it is not None:
            self._parent_stats[idx] = it._initialize_stats(  # pylint: disable=protected-access
                execution_tracking_mode
            )
          else:
            self._parent_stats[idx] = None
      parent_stats = [p for p in self._parent_stats if p is not None]
      config = stats.StatsConfig(
          name=str(self),
          transform_mutates_spec=self._MUTATES_ELEMENT_SPEC,
          iter_weakref=stats.HashableWeakRef(self),
          node_type=stats.NodeType.INTERLEAVE,
      )
      # If the stats object has already been initialized, copy the queues from
      # the original stats object to the new stats object.
      output_spec = None
      if "_stats" in self.__dict__:
        config.stats_out_queue = self._stats._config.stats_out_queue  # pylint: disable=protected-access
        config.stats_in_queues = self._stats._config.stats_in_queues  # pylint: disable=protected-access
        # output spec is constructed while iterating through the dataset.
        output_spec = self._stats.output_spec
      self._stats = stats.make_stats(
          config,
          parent_stats,
          execution_tracking_mode=execution_tracking_mode,
      )
      self._stats._self_output_spec = output_spec  # pylint: disable=protected-access
      return self._stats

  def __str__(self) -> str:
    return (
        f"InterleaveDatasetIterator([{len(self._datasets)} datasets],"
        f" cycle_length={self._cycle_length})"
    )

  def _get_iterator_start_state(self, index: int) -> dict[str, Any]:
    if index not in self._cached_start_states:
      it = _add_prefetch_and_make_iterator(
          self._datasets[index],
          weakref.ref(self),
          start_prefetch=False,
      )
      self._cached_start_states[index] = it.get_state()
      it.close()
    return self._cached_start_states[index]


def _add_prefetch_and_make_iterator(
    ds: dataset.IterDataset[T] | dataset.MapDataset[T],
    interleave_iterator: weakref.ref[dataset.DatasetIterator[T]],
    start_prefetch: bool,
    starting_state: dict[str, Any] | None = None,
) -> dataset.DatasetIterator[T]:
  """Adds prefetching to an IterDataset and returns an iterator.

  If the input is a MapDataset, prefetching is handled by `MapDataset.__iter__`.
  If the input is an IterDataset, a `ThreadPrefetchIterDataset` is used to
  add prefetching.

  Args:
    ds: The dataset to create an iterator from.
    interleave_iterator: The `InterleaveDatasetIterator` instance.
    start_prefetch: Whether to start the prefetching on iterator creation.
    starting_state: The state of the iterator to set.

  Returns:
    A `dataset.DatasetIterator` for the given dataset, with prefetching
    enabled if applicable.

  Raises:
    RuntimeError: If the interleave_iterator has been garbage collected.
  """
  # pylint: disable=protected-access
  interleave_iterator_obj = interleave_iterator()
  assert isinstance(interleave_iterator_obj, InterleaveDatasetIterator)
  if interleave_iterator_obj is None:
    raise RuntimeError("InterleaveDatasetIterator has been garbage collected.")
  iter_buffer_size = interleave_iterator_obj._iter_buffer_size
  ctx = interleave_iterator_obj._ctx
  # Release the strong reference before potentially slow iterator creation.
  # This prevents the worker thread from triggering parent destruction.
  del interleave_iterator_obj

  if isinstance(ds, dataset.MapDataset):
    # Prefetch is automatically added in `MapDataset.__iter__`.
    iter_dataset = ds.to_iter_dataset()
  else:
    iter_dataset = prefetch.ThreadPrefetchIterDataset(
        ds, prefetch_buffer_size=iter_buffer_size
    )
  # Child iterators created for interleaving are owned by the parent
  # InterleaveDatasetIterator, not independent root pipelines. Suppress output
  # registry insertion while constructing and starting prefetch so queued
  # children never appear transiently in `_iter_weakref_registry`.
  with stats._suppress_registry_registration():
    iterator = iter_dataset.__iter__()

    # Propagate options applied after InterleaveIterDataset to the iterators
    # that are being interleaved.
    iterator._ctx.dataset_options = ctx.dataset_options.merge(  # pylint: disable=protected-access
        iterator._ctx.dataset_options  # pylint: disable=protected-access
    )

    if start_prefetch:
      iterator.start_prefetch()
    if starting_state is not None:
      iterator.set_state(starting_state)
  # pylint: enable=protected-access
  return iterator


class InterleaveIterDataset(dataset.IterDataset[T]):
  """Interleaves the given sequence of datasets.

  The sequence can be a `MapDataset`.

  Concurrently processes at most `cycle_length` iterators and interleaves their
  elements. If `cycle_length` is larger than the number of datasets, then the
  behavior is similar to mixing the datasets with equal proportions. If
  `cycle_length` is 1, the datasets are chained.

  This dataset can be combined with ``mp_prefetch`` to parallelize reads from
  sources that do not support random access.

  Element spec inference assumes that all input datasets have the same element
  spec.

  Example:
    Interleaving four datasets with two active iterators::

      import grain

      def make_source(start):
        return grain.MapDataset.range(start, start + 2).to_iter_dataset()

      sources = grain.MapDataset.source([0, 10, 20, 30]).map(make_source)

      print(list(sources[1]))
      # [10, 11]

      interleaved_ds = grain.experimental.InterleaveIterDataset(
          sources,
          cycle_length=2,
      )

      print(list(interleaved_ds))
      # [0, 10, 1, 11, 20, 30, 21, 31]
  """

  def __init__(
      self,
      datasets: Sequence[dataset.IterDataset[T] | dataset.MapDataset[T]],
      *,
      cycle_length: int | grain_options.AutotuneParameter,
      num_make_iter_threads: int = 1,
      make_iter_buffer_size: int = 1,
      iter_buffer_size: int = 1,
  ):
    """Initializes the InterleaveIterDataset.

    Args:
      datasets: A sequence of `IterDataset` or `MapDataset` objects, or a
        `MapDataset` of datasets to be interleaved.
      cycle_length: The maximum number of input datasets from which elements
        will be processed concurrently. If `cycle_length` is greater than the
        total number of datasets, all available datasets will be interleaved. If
        `cycle_length` is 1, the datasets will be processed sequentially.
      num_make_iter_threads: Optional. The number of threads to use for
        asynchronously creating new iterators and starting prefetching elements
        (for each iterator) from the underlying datasets. Default value is 1,
        with this we'll create one background thread to asynchronously create
        iterators.
      make_iter_buffer_size: Optional. The number of iterators to create and
        keep ready in advance in each preparation thread. This helps in reducing
        latency by ensuring iterators are available when needed. Default value
        is 1, with this we'll always keep the next iterator ready in advance.
      iter_buffer_size: Optional. The number of elements to prefetch from each
        iterator. Default value is 1.
    """
    super().__init__()
    self._datasets = datasets
    self._cycle_length = cycle_length
    self._num_make_iter_threads = num_make_iter_threads
    self._make_iter_buffer_size = make_iter_buffer_size
    self._iter_buffer_size = iter_buffer_size

  def _validate_parents(self, request: dataset.ValidationRequest) -> None:
    """Validates `request` on the interleaved datasets, where it can.

    The interleaved datasets are not in `_parents`, so this override forwards
    `request` to them. It does not read `datasets` to do so:

    * The datasets of a list or tuple validate `request`.
    * A `MapDataset` of datasets validates `request` itself. Its elements do
      not validate it: they are created when they are read.
    * The datasets of any other sequence do not validate `request`, because
      the sequence may create them when they are read.

    An `elastic_iterator` request is not forwarded.

    Args:
      request: The request to validate.
    """
    if request.operation == "elastic_iterator":
      # `ElasticIterator` restricts the datasets between itself and this
      # dataset, not the interleaved datasets.
      return
    if isinstance(self._datasets, (list, tuple)):
      datasets = self._datasets
    elif isinstance(self._datasets, (dataset.MapDataset, dataset.IterDataset)):
      datasets = (self._datasets,)
    else:
      datasets = ()
    for interleaved_ds in datasets:
      interleaved_ds._validate_parents(request)  # pylint: disable=protected-access

  def __iter__(self) -> dataset.DatasetIterator[T]:
    return InterleaveDatasetIterator(
        self._datasets,
        cycle_length=self._cycle_length,
        num_make_iter_threads=self._num_make_iter_threads,
        make_iter_buffer_size=self._make_iter_buffer_size,
        iter_buffer_size=self._iter_buffer_size,
    )

  def set_slice(self, sl: slice, sequential_slice: bool = False):
    del sequential_slice
    self._datasets = self._datasets[sl]

  def __str__(self) -> str:
    return (
        f"InterleaveIterDataset([{len(self._datasets)} datasets],"
        f" cycle_length={self._cycle_length})"
    )

  @property
  def _element_spec(self) -> Any:
    # Assumes that interleaved datasets have the same element spec.
    return dataset.get_element_spec(self._datasets[0])
