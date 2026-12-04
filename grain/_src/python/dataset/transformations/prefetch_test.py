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
from concurrent import futures
import dataclasses
import gc
import os
import platform
import queue
import sys
import threading
import time
import traceback
from typing import TypeVar, cast
from unittest import mock
import weakref

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
from grain._src.core import transforms
import multiprocessing as mp
from grain._src.python import options
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset.transformations import filter as filter_lazy_dataset
from grain._src.python.dataset.transformations import prefetch
import numpy as np


_T = TypeVar('_T')


@dataclasses.dataclass(frozen=True)
class FilterKeepingOddElementsOnly(transforms.Filter):

  def filter(self, element: int) -> bool:
    return bool(element % 2)


@dataclasses.dataclass(frozen=True)
class FilterAllElements(transforms.Filter):

  def filter(self, element: int):
    return False


class RepeatedIntSourceIterDataset(dataset.IterDataset[int]):

  def __iter__(self) -> dataset.DatasetIterator[int]:
    return RepeatedIntSourceDatasetIterator()


class RepeatedIntSourceDatasetIterator(dataset.DatasetIterator[int]):

  def __iter__(self) -> dataset.DatasetIterator[int]:
    return self

  def __next__(self) -> int:
    return 1

  def set_state(self, state):
    pass

  def get_state(self):
    return {}


# Timeouts for the subprocess-isolated ThreadPrefetch close lifecycle test.
# Related to google/grain#1196 (join-before-cancel shape), not the reporter's
# exact device_put script on CPython 3.12. The child must finish well under the
# join budget; if close deadlocks, the parent kills the child and fails the test.
_PREFETCH_CLOSE_JOIN_TIMEOUT_SEC = 10.0
_PREFETCH_CLOSE_MAX_SEC = 1.0


class _BlockingAfterIterDataset(dataset.IterDataset[int]):
  """Yields ``block_after`` elements, then blocks in ``__next__`` until close.

  Parks a thread-prefetch producer inside ``parent.__next__``. The parent only
  unblocks when its own ``close()`` sets ``_closed``. That models real parents
  that finish in-flight work only when cancelled, so ``ThreadPrefetch.close``
  must request stop, close the parent chain, then join (not join first).
  """

  def __init__(self, n: int = 100, block_after: int = 1):
    super().__init__()
    self._n = n
    self._block_after = block_after
    self.entered_block = threading.Event()

  def __iter__(self) -> dataset.DatasetIterator[int]:
    return _BlockingAfterIterator(
        self._n, self._block_after, self.entered_block
    )


class _BlockingAfterIterator(dataset.DatasetIterator[int]):

  def __init__(
      self, n: int, block_after: int, entered_block: threading.Event
  ):
    super().__init__()
    self._n = n
    self._block_after = block_after
    self._entered_block = entered_block
    self._i = 0

  def __next__(self) -> int:
    if self._i >= self._n:
      raise StopIteration
    if self._i >= self._block_after:
      self._entered_block.set()
      # Block until close() sets _closed. A stop event on the child prefetch
      # thread does not affect this wait.
      while not self._closed:
        time.sleep(0.01)
      raise StopIteration
    value = self._i
    self._i += 1
    return value

  def get_state(self):
    return {'i': self._i}

  def set_state(self, state):
    self._i = state['i']


def _close_when_producer_blocked_in_parent_worker(
    result_queue: mp.Queue, nested: bool
):
  """Child process: close() while a producer is blocked in parent.__next__.

  When ``nested`` is True, the pipeline matches the device_put shape
  (ThreadPrefetch -> map -> ThreadPrefetch). When False, a single
  ThreadPrefetch wraps the blocking source. The consumer raises after the
  first element and keeps the iterator, then calls close once a producer is
  known to be inside the blocking parent.
  """
  try:
    source_ds = _BlockingAfterIterDataset(n=100, block_after=1)
    ds: dataset.IterDataset[int] = prefetch.ThreadPrefetchIterDataset(
        source_ds, prefetch_buffer_size=1
    )
    if nested:
      ds = ds.map(lambda x: x)
      ds = prefetch.ThreadPrefetchIterDataset(ds, prefetch_buffer_size=1)

    data_iter = ds.__iter__()
    try:
      for _ in data_iter:
        raise RuntimeError('consumer error')
    except RuntimeError:
      pass

    # Ensure a prefetch producer is blocked in parent.__next__ before close.
    if not source_ds.entered_block.wait(timeout=2.0):
      result_queue.put({
          'error': 'producer did not enter blocking parent.__next__',
      })
      return

    close_start = time.time()
    data_iter.close()
    close_elapsed = time.time() - close_start

    live_after = [
        t.name
        for t in threading.enumerate()
        if t.name.startswith('grain-thread-prefetch') and t.is_alive()
    ]
    result_queue.put({
        'close_elapsed': close_elapsed,
        'live_prefetch_threads': live_after,
    })
  except Exception as e:  # pylint: disable=broad-exception-caught
    result_queue.put({'error': repr(e)})


class PrefetchIterDatasetTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.range_ds = dataset.MapDataset.range(20)
    self.filtered_range_ds = self.range_ds.filter(
        FilterKeepingOddElementsOnly()
    )
    self.prefetch_lazy_iter_ds = prefetch.PrefetchIterDataset(
        self.range_ds, read_options=options.ReadOptions()
    )
    filter_lazy_dataset._WARN_FILTERED_INTERVAL_SEC = 0.0  # pyrefly: ignore[bad-assignment]

  def test_dataset_and_iterator_types(self):
    self.assertIsInstance(
        self.prefetch_lazy_iter_ds, prefetch.PrefetchIterDataset
    )
    ds_iter = iter(self.prefetch_lazy_iter_ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)

  @parameterized.parameters(0, 1, 10)
  def test_prefetch_data_dense(self, prefetch_buffer_size: int):
    read_options = options.ReadOptions(
        prefetch_buffer_size=prefetch_buffer_size
    )
    prefetch_lazy_iter_ds = prefetch.PrefetchIterDataset(
        self.range_ds, read_options=read_options
    )
    self.assertEqual(prefetch_lazy_iter_ds._read_options, read_options)  # pylint: disable=protected-access
    ds_iter = iter(prefetch_lazy_iter_ds)
    actual = [next(ds_iter) for _ in range(20)]
    expected = list(range(20))
    self.assertSequenceEqual(actual, expected)

  @parameterized.parameters(0, 1, 10)
  def test_prefetch_data_sparse(self, prefetch_buffer_size: int):
    read_options = options.ReadOptions(
        prefetch_buffer_size=prefetch_buffer_size
    )
    prefetch_lazy_iter_ds = prefetch.PrefetchIterDataset(
        self.filtered_range_ds,
        read_options=read_options,
        allow_nones=True,
    )
    self.assertEqual(prefetch_lazy_iter_ds._read_options, read_options)  # pylint: disable=protected-access
    ds_iter = iter(prefetch_lazy_iter_ds)
    actual = [next(ds_iter) for _ in range(20)]
    expected = [i if i % 2 == 1 else None for i in range(20)]
    self.assertSequenceEqual(actual, expected)

  def test_prefetch_iterates_one_epoch(self):
    ds_iter = iter(self.prefetch_lazy_iter_ds)
    _ = [next(ds_iter) for _ in range(20)]
    with self.assertRaises(StopIteration):
      next(ds_iter)

  def test_prefetch_does_not_buffer_unnecessary_elements(self):
    prefetch_buffer_size = 15
    prefetch_lazy_iter_ds_large_buffer = prefetch.PrefetchIterDataset(
        self.range_ds,
        read_options=options.ReadOptions(
            prefetch_buffer_size=prefetch_buffer_size
        ),
    )
    ds_iter = iter(prefetch_lazy_iter_ds_large_buffer)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)
    self.assertEmpty(ds_iter._buffer)
    _ = next(ds_iter)
    self.assertLen(ds_iter._buffer, prefetch_buffer_size)
    _ = [next(ds_iter) for _ in range(14)]
    self.assertLen(
        ds_iter._buffer, len(self.range_ds) - prefetch_buffer_size
    )  # iterated through 15 elements so far
    _ = [next(ds_iter) for _ in range(5)]
    self.assertEmpty(ds_iter._buffer)  # iterated through all elements

  def test_set_prefetch_buffer_size_0_to_positive(self):
    prefetch_lazy_iter_ds = prefetch.PrefetchIterDataset(
        self.range_ds, read_options=options.ReadOptions(prefetch_buffer_size=0)
    )
    ds_iter = iter(prefetch_lazy_iter_ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)

    # With prefetch_buffer_size=0, executor is not created.
    self.assertFalse(hasattr(ds_iter, '_executor'))
    self.assertEqual(ds_iter._target_prefetch_buffer_size, 0)
    self.assertEqual(next(ds_iter), 0)

    # Setting prefetch_buffer_size to 2.
    ds_iter._set_prefetch_buffer_size(2)
    self.assertEqual(ds_iter._target_prefetch_buffer_size, 2)
    self.assertEqual(next(ds_iter), 1)
    self.assertTrue(hasattr(ds_iter, '_executor'))
    self.assertLen(ds_iter._buffer, 2)
    self.assertEqual(next(ds_iter), 2)
    self.assertLen(ds_iter._buffer, 2)

  def test_set_prefetch_buffer_size_positive_to_0(self):
    prefetch_lazy_iter_ds = prefetch.PrefetchIterDataset(
        self.range_ds, read_options=options.ReadOptions(prefetch_buffer_size=2)
    )
    ds_iter = iter(prefetch_lazy_iter_ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)

    self.assertEqual(ds_iter._target_prefetch_buffer_size, 2)
    self.assertEqual(next(ds_iter), 0)
    self.assertLen(ds_iter._buffer, 2)

    # Setting prefetch_buffer_size to 0.
    ds_iter._set_prefetch_buffer_size(0)
    self.assertEqual(ds_iter._target_prefetch_buffer_size, 0)
    # Should consume buffer first.
    self.assertEqual(next(ds_iter), 1)
    self.assertLen(ds_iter._buffer, 1)
    self.assertEqual(next(ds_iter), 2)
    self.assertEmpty(ds_iter._buffer)
    # Buffer empty, should read without prefetching.
    self.assertEqual(next(ds_iter), 3)
    self.assertEmpty(ds_iter._buffer)

  def test_set_prefetch_buffer_size_increase(self):
    prefetch_lazy_iter_ds = prefetch.PrefetchIterDataset(
        self.range_ds, read_options=options.ReadOptions(prefetch_buffer_size=1)
    )
    ds_iter = iter(prefetch_lazy_iter_ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)

    self.assertEqual(ds_iter._target_prefetch_buffer_size, 1)
    self.assertEqual(next(ds_iter), 0)
    self.assertLen(ds_iter._buffer, 1)

    # Setting prefetch_buffer_size to 2.
    ds_iter._set_prefetch_buffer_size(2)
    self.assertEqual(ds_iter._target_prefetch_buffer_size, 2)
    self.assertEqual(next(ds_iter), 1)
    self.assertLen(ds_iter._buffer, 2)
    self.assertEqual(next(ds_iter), 2)
    self.assertLen(ds_iter._buffer, 2)

  def test_set_prefetch_buffer_size_decrease(self):
    prefetch_lazy_iter_ds = prefetch.PrefetchIterDataset(
        self.range_ds, read_options=options.ReadOptions(prefetch_buffer_size=2)
    )
    ds_iter = iter(prefetch_lazy_iter_ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)

    self.assertEqual(ds_iter._target_prefetch_buffer_size, 2)
    self.assertEqual(next(ds_iter), 0)
    self.assertLen(ds_iter._buffer, 2)

    # Setting prefetch_buffer_size to 1.
    ds_iter._set_prefetch_buffer_size(1)
    self.assertEqual(ds_iter._target_prefetch_buffer_size, 1)
    self.assertEqual(next(ds_iter), 1)
    self.assertLen(ds_iter._buffer, 1)
    self.assertEqual(next(ds_iter), 2)
    self.assertLen(ds_iter._buffer, 1)

  def test_checkpoint(self):
    ds_iter = iter(self.prefetch_lazy_iter_ds)

    max_steps = 20
    values_without_interruption = []
    checkpoints = []
    for _ in range(max_steps):
      checkpoints.append(ds_iter.get_state())
      values_without_interruption.append(next(ds_iter))

    for starting_step in [0, 1, 5, 12, 18]:
      ds_iter.set_state(checkpoints[starting_step])
      for i in range(starting_step, max_steps):
        value = next(ds_iter)
        self.assertEqual(value, values_without_interruption[i])

  @parameterized.parameters(-1, 30)
  def test_invalid_checkpoint(self, next_index: int):
    ds_iter = iter(self.prefetch_lazy_iter_ds)
    with self.assertRaisesRegex(
        IndexError,
        f'Checkpoint `next_index` {next_index} is out of range for dataset of'
        ' length 20.',
    ):
      ds_iter.set_state({'next_index': next_index})

  def test_filter_all_elements_warns(self):
    ds = (
        dataset.MapDataset.range(0, 1000)
        .filter(FilterAllElements())
        .to_iter_dataset()
    )
    with self.assertLogs(level='WARNING') as logs:
      _ = list(ds)
    logs = logs[0][0].message
    self.assertRegex(
        logs,
        r'Transformation'
        r' PrefetchDatasetIterator\(read_options=ReadOptions\(num_threads=16,'
        r' prefetch_buffer_size=500\), allow_nones=False\)'
        r' skipped 100.00 \% of the last seen 1000 elements.',
    )

  def test_filter_all_elements_raises(self):
    ds = (
        dataset.MapDataset.range(0, 1000)
        .filter(FilterAllElements())
        .to_iter_dataset()
    )
    ds_options = base.DatasetOptions(filter_raise_threshold_ratio=0.9)
    ds = dataset.WithOptionsIterDataset(ds, ds_options)
    with self.assertRaisesRegex(
        ValueError,
        r'Transformation'
        r' PrefetchDatasetIterator\(read_options=ReadOptions\(num_threads=16,'
        r' prefetch_buffer_size=500\), allow_nones=False\)'
        r' skipped 100.00 \% of the last seen 1000 elements.',
    ):
      _ = list(ds)

  def test_filter_all_elements_doesnt_raise_with_allow_nones(self):
    ds = (
        dataset.MapDataset.range(0, 1000)
        .filter(FilterAllElements())
        .to_iter_dataset(allow_nones=True)
    )
    ds_options = base.DatasetOptions(filter_raise_threshold_ratio=0.9)
    ds = dataset.WithOptionsIterDataset(ds, ds_options)
    self.assertEqual(list(ds), [None] * 1000)

  def test_iterator_has_no_reference_cycle(self):
    ds = dataset.MapDataset.range(0, 1000).map(lambda x: x).to_iter_dataset()
    ds_iter = iter(ds)
    # Here, we check that iterating over the data does not create new references
    # to the iterator. One common scenario when this could happen is if the
    # iterator is passed to the prefetching threads. This is a problem because
    # it delays garbage collection of all objects referred to by the iterator,
    # including the buffered data.
    ref_count_before = sys.getrefcount(ds_iter)
    for _ in range(1000):
      next(ds_iter)
      self.assertEqual(sys.getrefcount(ds_iter), ref_count_before)

  def test_set_num_threads_decrease_threads(self):
    ds_iter = iter(self.prefetch_lazy_iter_ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)
    self.assertEqual(
        ds_iter._target_num_threads, options.ReadOptions().num_threads
    )
    self.assertEqual(
        ds_iter._executor._max_workers, options.ReadOptions().num_threads
    )
    self.assertEqual([next(ds_iter) for _ in range(5)], list(range(5)))

    # Decrease threads
    ds_iter._set_num_threads(5)
    self.assertEqual(ds_iter._target_num_threads, 5)
    self.assertEqual(ds_iter._executor._max_workers, 5)
    self.assertEqual([next(ds_iter) for _ in range(15)], list(range(5, 20)))

  def test_set_num_threads_increase_threads(self):
    ds = prefetch.PrefetchIterDataset(
        self.range_ds, read_options=options.ReadOptions(num_threads=5)
    )
    ds_iter = iter(ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)
    self.assertEqual(ds_iter._target_num_threads, 5)
    self.assertEqual(ds_iter._executor._max_workers, 5)
    self.assertEqual([next(ds_iter) for _ in range(5)], list(range(5)))

    # Increase threads
    ds_iter._set_num_threads(10)
    self.assertEqual(ds_iter._target_num_threads, 10)
    self.assertEqual(ds_iter._executor._max_workers, 10)
    self.assertEqual([next(ds_iter) for _ in range(15)], list(range(5, 20)))

  def test_set_num_threads_decrease_to_zero(self):
    ds_iter = iter(self.prefetch_lazy_iter_ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)
    self.assertEqual(
        ds_iter._target_num_threads, options.ReadOptions().num_threads
    )
    self.assertEqual(
        ds_iter._executor._max_workers, options.ReadOptions().num_threads
    )
    self.assertEqual([next(ds_iter) for _ in range(5)], list(range(5)))
    # Decrease threads to 0
    ds_iter._set_num_threads(0)
    self.assertEqual(ds_iter._target_num_threads, 0)
    self.assertFalse(hasattr(ds_iter, '_executor'))
    self.assertEqual([next(ds_iter) for _ in range(15)], list(range(5, 20)))

  def test_set_num_threads_increase_from_zero(self):
    ds_iter = iter(self.prefetch_lazy_iter_ds)
    self.assertIsInstance(ds_iter, prefetch.PrefetchDatasetIterator)
    ds_iter = cast(prefetch.PrefetchDatasetIterator, ds_iter)
    self.assertEqual([next(ds_iter) for _ in range(5)], list(range(5)))
    ds_iter._set_num_threads(0)
    self.assertEqual(ds_iter._target_num_threads, 0)
    self.assertFalse(hasattr(ds_iter, '_executor'))
    self.assertEqual([next(ds_iter) for _ in range(5)], list(range(5, 10)))

    # Increase threads from 0
    ds_iter._set_num_threads(5)
    self.assertEqual(ds_iter._target_num_threads, 5)
    self.assertEqual(ds_iter._executor._max_workers, 5)
    self.assertEqual([next(ds_iter) for _ in range(10)], list(range(10, 20)))

  @parameterized.product(
      start_prefetch_calls=[1, 10],
      num_threads=[0, 16],
  )
  def test_start_prefetch(
      self,
      start_prefetch_calls: int,
      num_threads: int,
  ):
    ds = dataset.MapDataset.range(10)
    ds = ds.map(lambda x: x)
    ds = prefetch.PrefetchIterDataset(
        ds, read_options=options.ReadOptions(num_threads)
    )

    it = ds.__iter__()
    for _ in range(start_prefetch_calls):
      it.start_prefetch()
    # Check that the buffer was filled before we start processing elements.
    if num_threads > 0:
      self.assertNotEmpty(it._buffer)  # pyrefly: ignore[missing-attribute]

    self.assertEqual(list(it), list(range(10)))

  @parameterized.parameters(True, False)
  def test_stats_are_initialized_in_a_single_thread(self, start_prefetch: bool):
    stats_init_threads = set()

    class FilterMapDataset(filter_lazy_dataset.FilterMapDataset):

      def _initialize_stats(self, *args, **kwargs):
        stats_init_threads.add(threading.get_ident())
        return super()._initialize_stats(*args, **kwargs)

    ds = FilterMapDataset(dataset.MapDataset.range(10), lambda x: x > 2)
    ds = prefetch.PrefetchIterDataset(ds, read_options=options.ReadOptions())
    it = ds.__iter__()
    if start_prefetch:
      it.start_prefetch()
    _ = list(it)
    self.assertEqual(stats_init_threads, {threading.get_ident()})

  def test_element_spec(self):
    ds = prefetch.PrefetchIterDataset(
        self.range_ds, read_options=options.ReadOptions()
    )
    spec = dataset.get_element_spec(ds)
    self.assertEqual(spec.shape, ())
    self.assertEqual(spec.dtype, np.int64)

  def test_get_next_index(self):
    ds_iter = self.prefetch_lazy_iter_ds.__iter__()
    for i in range(20):
      self.assertEqual(dataset.get_next_index(ds_iter), i)
      _ = next(ds_iter)

  def test_set_next_index(self):
    ds_iter = self.prefetch_lazy_iter_ds.__iter__()
    for i in reversed(range(20)):
      dataset.set_next_index(ds_iter, i)
      self.assertEqual(next(ds_iter), i)

  @parameterized.parameters([True, False])
  def test_early_break_continues_prefetching(self, close: bool):
    num_elements = 16
    count = 0
    count_lock = threading.Lock()
    release_workers = threading.Event()
    all_fetched = threading.Event()

    class CountingSource:

      def __len__(self):
        return num_elements

      def __getitem__(self, index):
        nonlocal count
        # Block workers on subsequent elements when testing `close=True` so
        # queued futures remain pending until `iterator.close()` cancels them.
        if close and index > 0:
          release_workers.wait(timeout=10.0)
        with count_lock:
          count += 1
          if count == num_elements:
            all_fetched.set()
        return index

    read_options = options.ReadOptions(num_threads=2)
    ds = dataset.MapDataset.source(CountingSource()).to_iter_dataset(
        read_options
    )
    iterator = cast(prefetch.PrefetchDatasetIterator, ds.__iter__())

    self.assertEqual(count, 0)
    if close:
      next(iterator)
      self.assertGreater(count, 0)
      iterator.close()
      release_workers.set()
      iterator._executor.shutdown(wait=True)  # pylint: disable=protected-access
      # Element 0 plus at most the 2 workers already running when `close()`
      # cancelled the remaining pending futures.
      self.assertLessEqual(count, 3)
    else:
      next(iterator)
      self.assertTrue(all_fetched.wait(timeout=10.0))
      self.assertEqual(count, num_elements)
      iterator.close()


@absltest.skipThisClass('Base class')
class _ThreadPrefetchIterDatasetTestBase(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.ds = (
        dataset.MapDataset.range(20)
        .to_iter_dataset()
        .filter(FilterKeepingOddElementsOnly())
    )

  def _make_prefetch_dataset(
      self,
      parent: dataset.IterDataset[_T],
      prefetch_buffer_size: int | options.AutotuneParameter,
  ) -> prefetch.ThreadPrefetchIterDataset[_T]:
    """Creates a ThreadPrefetchIterDataset. Hook for subclass overrides."""
    return prefetch.ThreadPrefetchIterDataset(
        parent, prefetch_buffer_size=prefetch_buffer_size
    )

  def _make_prefetch_iterator(
      self,
      parent: prefetch.CheckpointableIterator[_T],
      prefetch_buffer_size: int | options.AutotuneParameter,
  ) -> prefetch.ThreadPrefetchDatasetIterator[_T]:
    """Creates a ThreadPrefetchDatasetIterator. Hook for subclass overrides."""
    return prefetch.ThreadPrefetchDatasetIterator(
        parent, prefetch_buffer_size=prefetch_buffer_size
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='no_prefetch',
          prefetch_buffer_size=0,
          warm_start=False,
      ),
      dict(
          testcase_name='no_prefetch_with_warm_start',
          prefetch_buffer_size=0,
          warm_start=True,
      ),
      dict(
          testcase_name='thread',
          prefetch_buffer_size=1,
          warm_start=True,
      ),
      dict(
          testcase_name='thread_large_buffer',
          prefetch_buffer_size=20,
          warm_start=False,
      ),
      dict(
          testcase_name='thread_huge_buffer',
          prefetch_buffer_size=200,
          warm_start=True,
      ),
  )
  def test_prefetch_data(self, prefetch_buffer_size: int, warm_start: bool):
    prefetch_lazy_iter_ds = self._make_prefetch_dataset(
        self.ds, prefetch_buffer_size=prefetch_buffer_size
    )
    ds = prefetch_lazy_iter_ds.__iter__()
    if warm_start:
      ds.start_prefetch()
    actual = list(ds)
    expected = list(range(1, 20, 2))
    self.assertSequenceEqual(actual, expected)

  @parameterized.parameters([False, True])
  def test_checkpoint(self, warm_start: bool):
    ds = self._make_prefetch_dataset(
        self.ds,
        prefetch_buffer_size=500,
    )
    ds_iter = ds.__iter__()
    if warm_start:
      ds_iter.start_prefetch()

    max_steps = 10
    values_without_interruption = []
    checkpoints = []
    for _ in range(max_steps):
      checkpoints.append(ds_iter.get_state())
      values_without_interruption.append(next(ds_iter))

    for starting_step in range(9):
      ds_iter.set_state(checkpoints[starting_step])
      for i in range(starting_step, max_steps):
        value = next(ds_iter)
        self.assertEqual(value, values_without_interruption[i])

  def test_set_state_on_fresh_iterator(self):
    ds = self._make_prefetch_dataset(
        self.ds,
        prefetch_buffer_size=2,
    )
    ds_iter = ds.__iter__()

    max_steps = 10
    values_without_interruption = []
    checkpoints = []
    for _ in range(max_steps):
      checkpoints.append(ds_iter.get_state())
      values_without_interruption.append(next(ds_iter))

    for starting_step in range(9):
      ds_iter = ds.__iter__()
      ds_iter.set_state(checkpoints[starting_step])
      for i in range(starting_step, max_steps):
        value = next(ds_iter)
        self.assertEqual(value, values_without_interruption[i])

  def test_get_state_doesnt_start_prefetch(self):
    event = threading.Event()

    def f(x):
      event.set()
      return x

    ds = dataset.MapDataset.source([1, 2, 3]).map(f).to_iter_dataset()
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    it = ds.__iter__()
    it.get_state()
    time.sleep(1)
    self.assertFalse(event.is_set())

  def test_parent_dataset_modifies_state(self):
    class TestIterator(dataset.DatasetIterator):

      def __next__(self):
        return 1

      def get_state(self):
        return {'test': 1}

      def set_state(self, state):
        pass

    class TestDataset(dataset.IterDataset):

      def __iter__(self):
        return TestIterator()

    parent = TestDataset()
    ds = self._make_prefetch_dataset(parent, prefetch_buffer_size=1)
    ds_iter = ds.__iter__()
    ds_iter.set_state({'test': 2})
    self.assertEqual(ds_iter.get_state(), {'test': 1})

  def test_fails_with_negative_prefetch_buffer_size(self):
    with self.assertRaisesRegex(
        ValueError, '`prefetch_buffer_size` must be greater than or equal to 0'
    ):
      self._make_prefetch_dataset(self.ds, prefetch_buffer_size=-1)

  def test_start_prefetch_with_mp_prefetch_but_no_read(self):
    ds = dataset.MapDataset.source([1, 2, 3]).repeat().to_iter_dataset()
    ds = ds.mp_prefetch(options.MultiprocessingOptions(num_workers=2))
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    it = ds.__iter__()
    it.start_prefetch()
    del it

  def test_does_not_create_reference_to_itself(self):
    ds = dataset.MapDataset.source([1, 2, 3]).repeat(100).to_iter_dataset()
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    it = ds.__iter__()
    refcount_before_iteration = sys.getrefcount(it)
    _ = next(it)
    refcount_after_iteration = sys.getrefcount(it)
    self.assertEqual(refcount_before_iteration, refcount_after_iteration)

  def test_does_not_hang_after_stop_iteration(self):
    ds = dataset.MapDataset.source([1, 2, 3]).repeat(100).to_iter_dataset()
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    it = ds.__iter__()
    _ = list(it)
    self.assertEmpty(list(it))

  def test_exhausted_iterator_and_last_batch_freed_without_gc(self):
    gc.collect()
    gc.disable()
    self.addCleanup(gc.enable)

    def _exhaust() -> tuple[weakref.ref, weakref.ref]:
      parent_ds = (
          dataset.MapDataset.range(3)
          .map(lambda x: np.full(16, x, dtype=np.float32))
          .to_iter_dataset()
      )
      ds = self._make_prefetch_dataset(parent_ds, prefetch_buffer_size=2)
      it = ds.__iter__()
      it_ref = weakref.ref(it)
      *_, last_batch = it
      batch_ref = weakref.ref(last_batch)
      return it_ref, batch_ref

    it_ref, batch_ref = _exhaust()
    self.assertIsNone(it_ref())
    self.assertIsNone(batch_ref())

  # Traceback filtering drops the Grain-internal frames that form the cycle.
  @flagsaver.flagsaver(grain_py_traceback_filtering='off')
  def test_error_iterator_and_last_batch_freed_without_gc(self):
    gc.collect()
    gc.disable()
    self.addCleanup(gc.enable)

    def _failing_map(x: int) -> np.ndarray:
      if x == 1:
        raise ValueError('boom')
      return np.full(16, x, dtype=np.float32)

    def _trigger_error() -> tuple[weakref.ref, weakref.ref]:
      # The default read prefetch also keeps the iterator alive after an
      # error, so the assertions below would fail regardless of this fix.
      parent_ds = (
          dataset.MapDataset.range(3)
          .map(_failing_map)
          .to_iter_dataset(
              options.ReadOptions(num_threads=0, prefetch_buffer_size=0)
          )
      )
      ds = self._make_prefetch_dataset(parent_ds, prefetch_buffer_size=2)
      it = ds.__iter__()
      it_ref = weakref.ref(it)
      batch_ref = weakref.ref(next(it))
      # Not assertRaises: it clears traceback frames, which hides the cycle.
      try:
        next(it)
      except ValueError as e:
        self.assertIn(
            '_failing_map',
            [f.name for f in traceback.extract_tb(e.__traceback__)],
        )
      else:
        self.fail('Expected ValueError to be raised.')
      return it_ref, batch_ref

    it_ref, batch_ref = _trigger_error()
    self.assertIsNone(it_ref())
    self.assertIsNone(batch_ref())

  def test_nonnative_iterator(self):

    class TestIterator:

      def __init__(self):
        self._counter = 0

      def __iter__(self):
        return self

      def __next__(self) -> int:
        self._counter += 1
        if self._counter > 10:
          raise StopIteration
        return self._counter

      def get_state(self):
        return {'counter': self._counter}

      def set_state(self, state):
        self._counter = state['counter']

    test_iterator = TestIterator()
    it = self._make_prefetch_iterator(test_iterator, prefetch_buffer_size=10)
    elements = []
    checkpoint_step = 5
    for _ in range(checkpoint_step):
      elements.append(next(it))
    checkpoint = it.get_state()
    elements.extend(it)
    self.assertEqual(elements, list(range(1, 11)))
    it.set_state(checkpoint)
    self.assertEqual(list(it), elements[checkpoint_step:])

  def test_no_mem_leak(self):
    ds = (
        dataset.MapDataset.range(1000)
        .repeat()
        .map(lambda x: x * np.ones((1000, 1000), dtype=np.int64))
        .to_iter_dataset(options.ReadOptions(prefetch_buffer_size=0))
    )
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    # If buffered elements are not cleaned up when the iterator is gc'ed, this
    # test will OOM.
    for _ in range(1000):
      it = ds.__iter__()
      for _ in range(5):
        _ = next(it)

  @parameterized.parameters([True, False])
  def test_no_mem_leak_with_double_prefetch(self, close: bool):
    ds = (
        dataset.MapDataset.range(1000)
        .repeat()
        .map(lambda x: x * np.ones((1000, 1000), dtype=np.int64))
        .to_iter_dataset(options.ReadOptions(prefetch_buffer_size=0))
    )
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    ds = ds.map(lambda x: x + 1)
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    # If buffered elements are not cleaned up when the iterator is gc'ed, this
    # test will OOM.
    for _ in range(1000):
      it = ds.__iter__()
      for _ in range(5):
        _ = next(it)
      if close:
        it.close()

  def test_element_spec(self):
    ds = dataset.MapDataset.range(2).to_iter_dataset()
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=1)
    spec = dataset.get_element_spec(ds)
    self.assertEqual(spec.dtype, np.int64)
    self.assertEqual(spec.shape, ())

  def test_get_next_index(self):
    ds = dataset.MapDataset.range(20).to_iter_dataset()
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    ds_iter = ds.__iter__()
    for i in range(20):
      self.assertEqual(dataset.get_next_index(ds_iter), i)
      _ = next(ds_iter)

  def test_set_next_index(self):
    ds = dataset.MapDataset.range(20).to_iter_dataset()
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    ds_iter = ds.__iter__()
    for i in reversed(range(20)):
      dataset.set_next_index(ds_iter, i)
      self.assertEqual(next(ds_iter), i)

  def test_set_next_index_get_state(self):
    # If `get_state` is called after `set_next_index` and before the next
    # `__next__` call, the iterator should call `get_state` on the parent
    # iterator in its `get_state` implementation, not in the `set_next_index`
    # implementation.
    ds = dataset.MapDataset.range(20).to_iter_dataset()
    ds = self._make_prefetch_dataset(ds, prefetch_buffer_size=10)
    get_state_counter = mock.Mock()
    get_state = prefetch.PrefetchDatasetIterator.get_state

    main_thread_id = threading.get_ident()

    def new_get_state(self):
      if threading.get_ident() == main_thread_id:
        # Only count `get_state` calls from the main thread.
        get_state_counter()
      get_state(self)

    with mock.patch.object(
        prefetch.PrefetchDatasetIterator, 'get_state', new_get_state
    ):
      ds_iter = ds.__iter__()
      next(ds_iter)
      get_state_count = get_state_counter.call_count
      dataset.set_next_index(ds_iter, 5)
      self.assertEqual(get_state_counter.call_count - get_state_count, 0)
      ds_iter.get_state()
      self.assertEqual(get_state_counter.call_count - get_state_count, 1)


class ThreadPrefetchIterDatasetTest(_ThreadPrefetchIterDatasetTestBase):
  """Runs tests without provided executor."""

  def test_example_docstring(self):
    parent_ds = dataset.MapDataset.range(4).to_iter_dataset()
    self.assertEqual(list(parent_ds), [0, 1, 2, 3])

    prefetched_ds = prefetch.ThreadPrefetchIterDataset(
        parent_ds,
        prefetch_buffer_size=2,
    )
    self.assertEqual(list(prefetched_ds), [0, 1, 2, 3])

  def test_iterator_example_docstring(self):
    parent_ds = dataset.MapDataset.range(4).to_iter_dataset()
    parent_iter = iter(parent_ds)
    ds_iter = prefetch.ThreadPrefetchDatasetIterator(
        parent_iter,
        prefetch_buffer_size=2,
    )
    self.assertEqual(next(ds_iter), 0)
    state = ds_iter.get_state()
    self.assertEqual(next(ds_iter), 1)
    self.assertEqual(next(ds_iter), 2)
    ds_iter.set_state(state)
    self.assertEqual(next(ds_iter), 1)

  def test_start_prefetch_without_buffer_does_not_start_thread(self):
    ds_iter = prefetch.ThreadPrefetchDatasetIterator(
        self.ds.__iter__(), prefetch_buffer_size=0
    )

    ds_iter.start_prefetch()

    # Without a buffer, the elements are read from the parent in `__next__`. A
    # prefetch thread would read from the parent at the same time.
    self.assertIsNone(ds_iter._prefetch_thread)  # pylint: disable=protected-access
    self.assertEqual(list(ds_iter), list(range(1, 20, 2)))

  @parameterized.parameters(True, False)
  def test_close_after_finalizer_does_not_join(self, nested: bool):
    """close() must not join once a finalizer dropped the pipeline.

    When the consumer drops a nested pipeline without closing it, the inner
    iterators are finalized by the outer producer thread as it exits, and their
    close() runs there. Joining the inner producer from that thread can
    deadlock with thread teardown.
    """
    ds = dataset.MapDataset.range(20).to_iter_dataset()
    ds = prefetch.ThreadPrefetchIterDataset(ds, prefetch_buffer_size=2)
    if nested:
      ds = prefetch.ThreadPrefetchIterDataset(
          ds.map(lambda x: x), prefetch_buffer_size=2
      )
    ds_iter = ds.__iter__()
    self.assertEqual(next(ds_iter), 0)
    # pylint: disable=protected-access
    inner = ds_iter._parent._parent if nested else ds_iter
    self.assertIsInstance(inner, prefetch.ThreadPrefetchDatasetIterator)
    thread = inner._prefetch_thread
    # pylint: enable=protected-access
    self.assertIsNotNone(thread)

    with mock.patch.object(thread, "join") as join:
      ds_iter.request_stop(abandon=True)
      inner.close()
    join.assert_not_called()

  @parameterized.parameters(0, 1, 5)
  def test_next_after_close_raises_value_error(self, prefetch_buffer_size: int):
    """After close(), __next__ must raise ValueError for every buffer size.

    DatasetIterator.close documents that subsequent __next__ calls raise
    ValueError. A stop sentinel left in an unbounded (maxsize=0) queue must not
    turn that into StopIteration, which a training loop would treat as end of
    epoch.
    """
    ds = dataset.MapDataset.range(20).to_iter_dataset()
    ds = prefetch.ThreadPrefetchIterDataset(
        ds, prefetch_buffer_size=prefetch_buffer_size
    )
    it = ds.__iter__()
    _ = next(it)
    it.close()
    with self.assertRaisesRegex(
        ValueError, 'Attempting to use a closed iterator'
    ):
      next(it)

  @parameterized.parameters(False, True)
  def test_close_does_not_hang_when_producer_blocked_in_parent(
      self, nested: bool
  ):
    """close() must not hang when a producer is blocked in parent.__next__.

    ThreadPrefetchDatasetIterator.close joins its producer before closing the
    parent. A stop event does not interrupt a blocked parent.__next__, so close
    can wait forever. This is the join-before-cancel shape related to
    google/grain#1196. It is not the reporter's exact device_put script on
    CPython 3.12 (that script exits there). The source blocks after the first
    element to hold a producer in the parent. Parameterized over single-level
    and nested ThreadPrefetch (device_put-like nesting).

    A deadlock must fail this test, never hang the suite: the child runs in a
    subprocess; the parent joins with a hard timeout and asserts exit code,
    wall time, and absence of live ``grain-thread-prefetch`` threads.
    """
    ctx = mp.get_context('spawn')
    result_queue = ctx.Queue()
    process = ctx.Process(
        target=_close_when_producer_blocked_in_parent_worker,
        args=(result_queue, nested),
        daemon=True,
    )
    start = time.time()
    process.start()
    process.join(timeout=_PREFETCH_CLOSE_JOIN_TIMEOUT_SEC)
    wall = time.time() - start

    if process.is_alive():
      process.terminate()
      process.join(timeout=5.0)
      nesting = 'nested' if nested else 'single-level'
      self.fail(
          'Child process hung for'
          f' >{_PREFETCH_CLOSE_JOIN_TIMEOUT_SEC}s during {nesting}'
          ' ThreadPrefetch close while producer blocked in parent.__next__'
          f' (related to google/grain#1196). wall={wall:.2f}s'
          f' exitcode={process.exitcode}'
      )

    self.assertEqual(
        process.exitcode,
        0,
        f'Child exited with {process.exitcode}, wall={wall:.2f}s',
    )
    self.assertLess(
        wall,
        _PREFETCH_CLOSE_JOIN_TIMEOUT_SEC,
        f'Child wall time {wall:.2f}s exceeded join budget',
    )
    try:
      result = result_queue.get(timeout=1.0)
    except queue.Empty:
      self.fail('Child produced no result')
    self.assertNotIn('error', result, msg=result)
    self.assertLess(
        result['close_elapsed'],
        _PREFETCH_CLOSE_MAX_SEC,
        f"close() took {result['close_elapsed']:.2f}s",
    )
    self.assertEmpty(
        result['live_prefetch_threads'],
        f"live prefetch threads after close: {result['live_prefetch_threads']}",
    )


class _MpContextCheckIterDataset(dataset.IterDataset[_T]):

  def __iter__(self) -> dataset.DatasetIterator[_T]:
    return _MpContextCheckIterator(self._parent.__iter__())


class _MpContextCheckIterator(dataset.DatasetIterator[_T]):

  def __next__(self) -> tuple[_T, base.MultiprocessingContext]:  # pyrefly: ignore[bad-override]
    element = next(self._parent)
    return (element, self._ctx.mp_context)

  def get_state(self):
    return self._parent.get_state()

  def set_state(self, state):
    self._parent.set_state(state)


class MultithreadPrefetchTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    ds = dataset.MapDataset.range(20)
    self.iter_ds = ds.to_iter_dataset().filter(FilterKeepingOddElementsOnly())

  @parameterized.named_parameters(
      dict(
          testcase_name='0_workers',
          num_threads=0,
          per_worker_buffer_size=1,
      ),
      dict(
          testcase_name='1_worker',
          num_threads=1,
          per_worker_buffer_size=1,
      ),
      dict(
          testcase_name='1_worker_large_buffer',
          num_threads=1,
          per_worker_buffer_size=20,
      ),
      dict(
          testcase_name='10_workers',
          num_threads=10,
          per_worker_buffer_size=1,
      ),
      dict(
          testcase_name='10_workers_large_buffer',
          num_threads=10,
          per_worker_buffer_size=20,
      ),
  )
  def test_prefetch_data(self, num_threads: int, per_worker_buffer_size: int):
    prefetch_lazy_iter_ds = prefetch.multithread_prefetch(
        self.iter_ds,
        num_threads=num_threads,
        buffer_size=per_worker_buffer_size,
    )
    actual = list(prefetch_lazy_iter_ds)
    expected = list(range(1, 20, 2))
    self.assertSequenceEqual(actual, expected)

  def test_prefetch_size_zero_data(self):
    ds = dataset.MapDataset.source(
        [np.zeros(shape=(0,), dtype=np.int64)]
    ).repeat(3)
    iter_ds = ds.to_iter_dataset()
    prefetch_lazy_iter_ds = prefetch.multithread_prefetch(
        iter_ds,
        num_threads=1,
        buffer_size=1,
    )
    actual = list(prefetch_lazy_iter_ds)
    expected = [np.zeros(shape=(0,), dtype=np.int64)] * 3
    self.assertLen(actual, 3)
    self.assertLen(expected, 3)
    for i in range(3):
      np.testing.assert_array_equal(actual[i], expected[i])

  @parameterized.product(
      (
          dict(num_threads=0),
          dict(num_threads=1),
          dict(num_threads=10),
      ),
      step_index=[0, 3, 8],
  )
  def test_checkpoint(self, num_threads: int, step_index: int):
    ds = prefetch.multithread_prefetch(
        self.iter_ds,
        num_threads=num_threads,
        buffer_size=1,
    )
    ds_iter = ds.__iter__()

    max_steps = 10
    values_without_interruption = []
    checkpoints = []
    for _ in range(max_steps):
      checkpoints.append(ds_iter.get_state())
      values_without_interruption.append(next(ds_iter))

    ds_iter.set_state(checkpoints[step_index])
    for i in range(step_index, max_steps):
      value = next(ds_iter)
      self.assertEqual(value, values_without_interruption[i])

  def test_set_state_twice(self):
    ds = prefetch.multithread_prefetch(
        self.iter_ds,
        num_threads=2,
        buffer_size=1,
    )
    ds_iter = ds.__iter__()

    max_steps = 10
    values_without_interruption = []
    checkpoints = []
    for _ in range(max_steps):
      checkpoints.append(ds_iter.get_state())
      values_without_interruption.append(next(ds_iter))

    for starting_step in [0, 3, 8]:
      ds_iter.set_state(checkpoints[starting_step])
      for i in range(starting_step, max_steps):
        value = next(ds_iter)
        self.assertEqual(value, values_without_interruption[i])

  def test_works_with_iter_source_single_worker(self):
    # Even though a pure IterDataset cannot be sliced, we should still be able
    # to multiprocess-prefetch it with a single worker, since that doesn't
    # require any slicing.
    ds = prefetch.multithread_prefetch(
        RepeatedIntSourceIterDataset().map(lambda x: x + 1),
        num_threads=1,
        buffer_size=1,
    )
    ds_iter = iter(ds)
    self.assertEqual(next(ds_iter), 2)

  def test_fails_with_iter_source_multiple_workers(self):
    with self.assertRaisesRegex(
        ValueError,
        'Cannot slice `IterDataset` source.',
    ):
      prefetch.multithread_prefetch(
          RepeatedIntSourceIterDataset().map(lambda x: x + 1),
          num_threads=2,
          buffer_size=1,
      )

  def test_propagates_transform_error(self):
    error_msg = 'I shall fail!'

    def failing_transform(element):
      del element
      raise ValueError(error_msg)

    ds = prefetch.multithread_prefetch(
        self.iter_ds.map(failing_transform),
        num_threads=1,
        buffer_size=1,
    )
    with self.assertRaisesRegex(Exception, error_msg):
      list(ds)

  def test_start_prefetch_propagates(self):
    file_path = os.path.join(self.create_tempdir().full_path, 'written.txt')

    def _write_to_file(x):
      with open(file_path, 'w') as f:
        f.write('written')
      return x

    ds = dataset.MapDataset.range(10)
    ds = ds.map(_write_to_file)
    ds = ds.to_iter_dataset()
    ds = prefetch.multithread_prefetch(
        ds,
        num_threads=1,
        buffer_size=1,
    )

    it = ds.__iter__()

    # We call start_prefetch. This should spawn the background thread,
    # evaluating the map element and put it in the queue, writing to the file.
    it.start_prefetch()

    # Wait for the file to be written.
    while not os.path.exists(file_path):
      time.sleep(0.1)

  def test_prefetch_with_random_map(self):
    ds = dataset.MapDataset.source([0]).repeat(100).to_iter_dataset()
    ds = ds.random_map(lambda x, rng: x + rng.integers(sys.maxsize), seed=42)
    ds = prefetch.multithread_prefetch(
        ds,
        num_threads=5,
        buffer_size=1,
    )
    # Make sure that sliced datasets on workers are seeded differently and thus
    # produce different random elements.
    elements = list(ds)
    distinct_elements = set(elements)
    self.assertLen(distinct_elements, len(elements))

  def test_concurrent_start_prefetch(self):
    num_iters = 10  # Can't set this much higher without Forge OOMing.

    def make_iter(i):
      ds = dataset.MapDataset.source([i])
      ds = ds.to_iter_dataset()
      ds = prefetch.multithread_prefetch(
          ds,
          num_threads=1,
          buffer_size=1,
      )
      return ds.__iter__()

    iters = [make_iter(i) for i in range(num_iters)]
    with futures.ThreadPoolExecutor(max_workers=num_iters) as executor:
      for it in iters:
        executor.submit(it.start_prefetch)
    for it in iters:
      _ = next(it)

  def test_options_before_prefetch(self):
    ds = dataset.MapDataset.source([1, 2, 3]).repeat(1000)
    ds = ds.to_iter_dataset()
    ds_options = base.DatasetOptions(filter_raise_threshold_ratio=0.1)
    ds = dataset.WithOptionsIterDataset(ds, ds_options)
    ds = prefetch.multithread_prefetch(ds, num_threads=1, buffer_size=1)
    ds = ds.filter(lambda x: x > 2)
    with self.assertRaises(Exception):
      list(ds)

  def test_multiprocess_prefetch_with_sequential_slice(self):
    ds = dataset.MapDataset.source(range(10)).to_iter_dataset()
    ds = prefetch.multithread_prefetch(
        ds,
        num_threads=3,
        buffer_size=1,
        sequential_slice=True,
    )
    self.assertEqual(list(ds), [0, 4, 7, 1, 5, 8, 2, 6, 9, 3])

  def test_multiprocess_prefetch_with_default_slice_non_sequential(self):
    ds = dataset.MapDataset.source(range(10)).to_iter_dataset()
    ds_sequential_off = prefetch.multithread_prefetch(
        ds,
        num_threads=3,
        buffer_size=1,
        sequential_slice=False,
    )
    ds_sequential_default = prefetch.multithread_prefetch(
        ds,
        num_threads=3,
        buffer_size=1,
    )
    elements_sequential_off = list(ds_sequential_off)
    elements_sequential_default = list(ds_sequential_default)
    self.assertEqual(
        elements_sequential_off,
        elements_sequential_default,
    )
    self.assertEqual(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        elements_sequential_default,
    )

  def test_multiprocess_prefetch_sequential_slice_order_from_source(self):
    ds = dataset.MapDataset.source(range(10)).to_iter_dataset()
    ds_sequential_on = prefetch.multithread_prefetch(
        ds,
        num_threads=3,
        buffer_size=1,
        sequential_slice=True,
    )
    elements_sequential_on = list(ds_sequential_on)
    self.assertEqual([0, 4, 7, 1, 5, 8, 2, 6, 9, 3], elements_sequential_on)

  def test_multiprocess_prefetch_sequential_slice_order_from_range(self):
    ds_range = dataset.MapDataset.range(10).to_iter_dataset()
    ds_range_sequential_on = prefetch.multithread_prefetch(
        ds_range,
        num_threads=3,
        buffer_size=1,
        sequential_slice=True,
    )
    elements_range_sequential_on = list(ds_range_sequential_on)
    self.assertEqual(
        [0, 4, 7, 1, 5, 8, 2, 6, 9, 3],
        elements_range_sequential_on,
    )

  def test_multiprocess_prefetch_sequential_slice_order_from_range_slice(self):
    ds_range = dataset.MapDataset.range(
        start=2, stop=21, step=3
    ).to_iter_dataset()
    ds_range_sequential_on = prefetch.multithread_prefetch(
        ds_range,
        num_threads=3,
        buffer_size=1,
        sequential_slice=True,
    )
    elements_range_sequential_on = list(ds_range_sequential_on)
    self.assertEqual(
        [2, 11, 17, 5, 14, 20, 8],
        elements_range_sequential_on,
    )

  def test_multiprocess_prefetch_sequential_slice_order_same(self):
    ds_source = dataset.MapDataset.source(range(10)).to_iter_dataset()
    ds_range = dataset.MapDataset.range(10).to_iter_dataset()
    ds_source_mp = prefetch.multithread_prefetch(
        ds_source,
        num_threads=3,
        buffer_size=1,
        sequential_slice=True,
    )
    ds_range_mp = prefetch.multithread_prefetch(
        ds_range,
        num_threads=3,
        buffer_size=1,
        sequential_slice=True,
    )
    elements_source = list(ds_source_mp)
    elements_range = list(ds_range_mp)
    self.assertEqual(elements_source, elements_range)

  def test_options_after_prefetch(self):
    ds = dataset.MapDataset.source([1, 2, 3]).repeat(1000)
    ds = ds.filter(lambda x: x > 2)
    ds = ds.to_iter_dataset()
    ds = prefetch.multithread_prefetch(
        ds,
        num_threads=1,
        buffer_size=1,
    )
    ds_options = base.DatasetOptions(filter_raise_threshold_ratio=0.1)
    ds = dataset.WithOptionsIterDataset(ds, ds_options)
    with self.assertRaises(Exception):
      list(ds)

  def test_mp_context_is_set_correctly(self):
    num_threads = 4
    ds = dataset.MapDataset.range(20).to_iter_dataset()
    ds = _MpContextCheckIterDataset(ds)
    ds = ds.map(lambda x: x)
    ds = prefetch.multithread_prefetch(
        ds,
        num_threads=num_threads,
        buffer_size=1,
    )

    results = list(ds)
    self.assertLen(results, 20)

    # Check that elements are interleaved correctly.
    elements = [r[0] for r in results]
    self.assertEqual(elements, list(range(20)))

    # Check mp_context.
    for i, (_, context) in enumerate(results):
      self.assertEqual(context.process_index, i % num_threads)
      self.assertEqual(context.process_count, num_threads)

  def test_example_docstring(self):
    ds = dataset.MapDataset.range(6).to_iter_dataset()
    self.assertEqual(list(ds), [0, 1, 2, 3, 4, 5])

    prefetched_ds = prefetch.multithread_prefetch(
        ds,
        num_threads=2,
        buffer_size=2,
    )
    self.assertEqual(list(prefetched_ds), [0, 1, 2, 3, 4, 5])

    prefetched_ds2 = prefetch.multithread_prefetch(
        ds,
        num_threads=2,
        buffer_size=2,
        sequential_slice=True,
    )
    self.assertEqual(list(prefetched_ds2), [0, 3, 1, 4, 2, 5])


if __name__ == '__main__':
  absltest.main()
