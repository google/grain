# Copyright 2025 Google LLC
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
from collections.abc import Sequence
from concurrent import futures
import dataclasses
import gc
import logging as std_logging
from multiprocessing import queues
from multiprocessing import shared_memory
import os
import pickle
import queue
import sys
import threading
import time
import traceback
import types
from typing import Any, TypeVar
from unittest import mock
import weakref

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
from grain._src.core import config
from grain._src.core import transforms
import multiprocessing as mp
from grain._src.python import options
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset.transformations import process_prefetch
from grain._src.python.dataset.transformations import testing_util
from grain._src.python.ipc import shared_memory_array
import numpy as np


_T = TypeVar('_T')


def _process_prefetch_worker_init_fn():
  log_formatter = std_logging.Formatter('[Worker 0 out of 1] %(message)s')
  logging.get_absl_handler().setFormatter(log_formatter)


@dataclasses.dataclass(frozen=True)
class FilterKeepingOddElementsOnly(transforms.Filter):

  def filter(self, element: int) -> bool:
    return bool(element % 2)


class _SlowLargePickle:
  """Pickles slowly, into more bytes than fit in a pipe buffer."""

  def __reduce__(self):
    time.sleep(0.1)
    return bytes, (bytes(200_000),)


@dataclasses.dataclass
class _MainSample:
  array: np.ndarray
  label: int


class ClearQueueAndMaybeUnlinkShmTest(absltest.TestCase):

  def test_keeps_draining_after_unlink_failure(self):
    already_unlinked = shared_memory_array.copy_to_shm(np.arange(4))
    already_unlinked.close_and_unlink_shm()
    still_linked = shared_memory_array.copy_to_shm(np.arange(4))
    q = mock.create_autospec(queues.Queue, instance=True)
    q.get_nowait.side_effect = [already_unlinked, still_linked, queue.Empty()]

    with self.assertLogs(level='ERROR'):
      count = process_prefetch._clear_queue_and_maybe_unlink_shm(q)

    self.assertEqual(count, 2)
    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(name=still_linked.name, create=False)


class ElementPicklingTest(absltest.TestCase):

  def _round_trip(self, element: Any, min_shm_size: int = 0) -> Any:
    """Pickles `element` as a worker does and unpickles it as the main does."""
    pickled = process_prefetch._pickle_element(element, min_shm_size)  # pylint: disable=protected-access
    # Grain's queue pickles and unpickles `_PickledElement` between processes.
    pickled = pickle.loads(pickle.dumps(pickled))  # pylint: disable=g-unsafe-pickle-load
    return process_prefetch._unpickle_element(pickled)  # pylint: disable=protected-access

  def _assert_unlinked(self, name: str) -> None:
    """Asserts that the shared memory `name` is unlinked.

    A deleted array may unlink its shared memory in another thread, so this
    waits for it.

    Args:
      name: The name of the shared memory.
    """
    deadline = time.monotonic() + 10
    while True:
      try:
        shm = shared_memory.SharedMemory(name)
      except FileNotFoundError:
        return
      shm.close()
      if time.monotonic() > deadline:
        self.fail(f'The shared memory {name} is still linked.')
      time.sleep(0.01)

  def test_pickle_element_round_trips_through_shared_memory(self):
    element = {'array': np.arange(3), 'label': 1}

    pickled = process_prefetch._pickle_element(element, min_shm_size=0)  # pylint: disable=protected-access
    self.assertLen(pickled.shm, 1)
    shared_memory_array.unlink_shm(pickled)
    unpickled = self._round_trip(element)

    self.assertIsInstance(
        unpickled['array'], shared_memory_array.SharedMemoryArray
    )
    np.testing.assert_array_equal(unpickled['array'], element['array'])
    self.assertEqual(unpickled['label'], 1)

  def test_pickle_element_keeps_arrays_below_min_shm_size_inline(self):
    element = {'array': np.arange(3)}

    pickled = process_prefetch._pickle_element(element, min_shm_size=1 << 20)  # pylint: disable=protected-access
    unpickled = self._round_trip(element, min_shm_size=1 << 20)

    self.assertEmpty(pickled.shm)
    self.assertNotIsInstance(
        unpickled['array'], shared_memory_array.SharedMemoryArray
    )
    np.testing.assert_array_equal(unpickled['array'], element['array'])

  def test_pickle_element_pickles_local_classes_by_value(self):
    class Local:  # `pickle` cannot pickle instances of a local class.

      def __init__(self, value: int):
        self.value = value

    unpickled = self._round_trip(Local(3))

    self.assertIsInstance(unpickled, Local)
    self.assertEqual(unpickled.value, 3)

  def test_pickle_element_raises_on_unpicklable_element(self):
    with self.assertRaisesRegex(pickle.PicklingError, 'cannot be pickled'):
      process_prefetch._pickle_element({'lock': threading.Lock()}, 0)  # pylint: disable=protected-access

  def test_pickle_element_raises_on_objects_in_object_arrays(self):
    # `copy_to_shm` does not move arrays of Python objects to shared memory, so
    # their objects are pickled.
    objects = np.empty(1, dtype=object)
    objects[0] = threading.Lock()

    with self.assertRaisesRegex(pickle.PicklingError, 'cannot be pickled'):
      process_prefetch._pickle_element(  # pylint: disable=protected-access
          {'objects': objects, 'numbers': np.arange(3)}, 0
      )

  def test_pickle_element_unlinks_shared_memory_when_it_raises(self):
    copied = []
    original_copy_to_shm = shared_memory_array.copy_to_shm

    def copy_to_shm(*args, **kwargs):
      copied.append(original_copy_to_shm(*args, **kwargs))
      return copied[-1]

    with mock.patch.object(shared_memory_array, 'copy_to_shm', copy_to_shm):
      with self.assertRaisesRegex(pickle.PicklingError, 'cannot be pickled'):
        process_prefetch._pickle_element(  # pylint: disable=protected-access
            {'array': np.zeros(1024), 'lock': threading.Lock()}, 0
        )

    metadata = copied[0]['array']
    self.assertIsInstance(
        metadata, shared_memory_array.SharedMemoryArrayMetadata
    )
    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(metadata.name)

  def test_pickle_element_unlinks_duplicate_shared_memory_once_when_it_raises(
      self,
  ):
    shm_arr = shared_memory_array.SharedMemoryArray((16,), dtype=np.int64)
    shm_name = shm_arr.metadata.name

    with self.assertRaisesRegex(pickle.PicklingError, 'cannot be pickled'):
      process_prefetch._pickle_element(  # pylint: disable=protected-access
          {'a': shm_arr, 'b': shm_arr, 'lock': threading.Lock()}, 0
      )

    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(shm_name)

  def test_pickle_element_round_trips_aliased_shared_memory_views(self):
    shm_arr = shared_memory_array.SharedMemoryArray((2, 4), dtype=np.int64)
    shm_arr[:] = np.arange(8, dtype=np.int64).reshape(2, 4)
    shm_name = shm_arr.metadata.name
    reshaped = shm_arr.reshape(8)
    as_bytes = shm_arr.view(np.uint8)

    unpickled = self._round_trip({
        'orig': shm_arr,
        'same': shm_arr,
        'reshaped': reshaped,
        'as_bytes': as_bytes,
    })

    self.assertEqual(unpickled['orig'].shape, (2, 4))
    self.assertEqual(unpickled['orig'].dtype, np.int64)
    self.assertEqual(unpickled['same'].shape, (2, 4))
    self.assertEqual(unpickled['reshaped'].shape, (8,))
    self.assertEqual(unpickled['reshaped'].dtype, np.int64)
    self.assertEqual(unpickled['as_bytes'].shape, (2, 32))
    self.assertEqual(unpickled['as_bytes'].dtype, np.uint8)
    np.testing.assert_array_equal(unpickled['orig'], shm_arr)
    np.testing.assert_array_equal(unpickled['reshaped'], reshaped)
    np.testing.assert_array_equal(unpickled['as_bytes'], as_bytes)
    # Deleting the aliased views must unlink the segment cleanly once.
    del unpickled
    gc.collect()
    self._assert_unlinked(shm_name)

  def test_unpickle_element_unlinks_shared_memory_when_unpickling_raises(self):
    pickled = process_prefetch._pickle_element(  # pylint: disable=protected-access
        {'array': np.arange(3)}, min_shm_size=0
    )
    (metadata,) = pickled.shm

    with self.assertRaises(pickle.UnpicklingError):
      process_prefetch._unpickle_element(  # pylint: disable=protected-access
          pickled._replace(data=b'not a pickle')
      )

    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(metadata.name)

  def test_unpickle_element_unlinks_shared_memory_when_opening_raises(self):
    pickled = process_prefetch._pickle_element(  # pylint: disable=protected-access
        {'a': np.arange(3), 'b': np.arange(4), 'c': np.arange(5)},
        min_shm_size=0,
    )
    names = [metadata.name for metadata in pickled.shm]
    self.assertLen(names, 3)
    original_from_metadata = shared_memory_array.SharedMemoryArray.from_metadata
    opened = []

    def from_metadata(metadata):
      # Opens the first array, fails on the second and never gets to the third.
      if opened:
        raise OSError('Cannot open the shared memory.')
      opened.append(metadata.name)
      return original_from_metadata(metadata)

    with mock.patch.object(
        shared_memory_array.SharedMemoryArray, 'from_metadata', from_metadata
    ):
      with self.assertRaisesRegex(OSError, 'Cannot open the shared memory'):
        process_prefetch._unpickle_element(pickled)  # pylint: disable=protected-access

    self.assertLen(opened, 1)
    # The array that was opened unlinks its shared memory when it is deleted.
    gc.collect()
    for name in names:
      self._assert_unlinked(name)


class ProcessPrefetchIterDatasetTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.ds = (
        dataset.MapDataset.range(20)
        .to_iter_dataset()
        .filter(FilterKeepingOddElementsOnly())
    )

  @parameterized.parameters(
      (
          'off',
          [
              'map',
              'nested_function_a',
              'nested_function_b',
              'nested_function_c',
          ],
          [],
      ),
      ('quiet_remove_frames', ['nested_function_c'], []),
      (
          'remove_frames',
          ['nested_function_c'],
          [
              'map',
              'nested_function_a',
              'nested_function_b',
              'nested_function_c',
          ],
      ),
  )
  def test_prefetch_traceback_preserves_worker_frames(
      self,
      traceback_filtering_mode: str,
      expected_function_names_in_tb: Sequence[str],
      expected_function_names_in_cause_tb: Sequence[str],
  ):
    class ErrorTransform(transforms.Map):

      def nested_function_a(self, element: int) -> int:
        return self.nested_function_b(element)

      def nested_function_b(self, element: int) -> int:
        return self.nested_function_c(element)

      def nested_function_c(self, element: int) -> int:
        if element == 3:
          raise ValueError('Intentional error at element 3')
        return element

      def map(self, element: int) -> int:
        return self.nested_function_a(element)

    config.config.update('py_traceback_filtering', traceback_filtering_mode)
    error_ds = (
        dataset.MapDataset.range(10).to_iter_dataset().map(ErrorTransform())
    )
    prefetch_iter_ds = process_prefetch.ProcessPrefetchIterDataset(
        error_ds, buffer_size=2
    )

    ds_iter = prefetch_iter_ds.__iter__()

    # We cannot use self.assertRaises because it clears the traceback.
    try:
      for _ in range(5):
        next(ds_iter)
      self.fail('Expected ValueError to be raised.')
    except ValueError as e:
      tb = e.__traceback__
      cause_tb = None
      if e.__cause__ is not None:
        cause_tb = e.__cause__.__traceback__

    self.assertIsNotNone(tb)
    extracted_tb = traceback.extract_tb(tb)
    frame_names = [f.name for f in extracted_tb]
    self.assertContainsSubset(expected_function_names_in_tb, frame_names)
    cause_frame_names = []
    if cause_tb is not None:
      extracted_cause_tb = traceback.extract_tb(cause_tb)
      cause_frame_names = [f.name for f in extracted_cause_tb]
    self.assertContainsSubset(
        expected_function_names_in_cause_tb, cause_frame_names
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='process',
          buffer_size=1,
          warm_start=True,
      ),
      dict(
          testcase_name='process_large_buffer',
          buffer_size=20,
          warm_start=False,
      ),
      dict(
          testcase_name='process_huge_buffer',
          buffer_size=200,
          warm_start=True,
      ),
  )
  def test_prefetch_data(self, buffer_size: int, warm_start: bool):
    prefetch_iter_ds = process_prefetch.ProcessPrefetchIterDataset(
        self.ds, buffer_size=buffer_size
    )
    ds = prefetch_iter_ds.__iter__()
    if warm_start:
      ds.start_prefetch()
    actual = list(ds)
    expected = list(range(1, 20, 2))
    self.assertSequenceEqual(actual, expected)

  @parameterized.parameters([False, True])
  def test_checkpoint(self, warm_start: bool):
    ds = process_prefetch.ProcessPrefetchIterDataset(
        self.ds,
        buffer_size=5,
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

  def test_set_state_after_stop_iteration(self):
    ds = process_prefetch.ProcessPrefetchIterDataset(
        self.ds,
        buffer_size=5,
    )
    ds_iter = ds.__iter__()
    state = ds_iter.get_state()
    ds_iter.start_prefetch()
    lst1 = list(ds_iter)
    self.assertEmpty(list(ds_iter))
    ds_iter.set_state(state)
    lst2 = list(ds_iter)
    self.assertSequenceEqual(lst1, lst2)

  def test_set_state_does_not_restart_process(self):
    ds = process_prefetch.ProcessPrefetchIterDataset(
        self.ds.map(lambda i: (i, os.getpid())),
        buffer_size=2,
    )
    ds_iter = ds.__iter__()
    # Read 5 elements and check that the process ID is the same.
    pids1 = [next(ds_iter)[1] for _ in range(5)]
    self.assertLen(set(pids1), 1)
    self.assertNotEqual(pids1[0], os.getpid())
    # Checkpoint, advance, and restore.
    checkpoint = ds_iter.get_state()
    next(ds_iter)  # Advance iterator.
    ds_iter.set_state(checkpoint)
    # Read 5 more elements and check that the process ID is still the same.
    pids2 = [next(ds_iter)[1] for _ in range(5)]
    self.assertLen(set(pids2), 1)
    self.assertEqual(pids1[0], pids2[0])

  def test_set_state_on_fresh_iterator(self):
    ds = process_prefetch.ProcessPrefetchIterDataset(
        self.ds,
        buffer_size=2,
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
    event = mp.get_context('spawn').Event()

    def f(x):
      event.set()
      return x

    ds = dataset.MapDataset.source([1, 2, 3]).map(f).to_iter_dataset()
    ds = process_prefetch.ProcessPrefetchIterDataset(ds, buffer_size=10)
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
    ds = process_prefetch.ProcessPrefetchIterDataset(parent, buffer_size=1)
    ds_iter = ds.__iter__()
    ds_iter.set_state({'worker_state': {'test': 2}, 'iterations_to_skip': 0})
    self.assertEqual(
        ds_iter.get_state(),
        {'worker_state': {'test': 2}, 'iterations_to_skip': 0},
    )
    with self.assertRaisesRegex(
        ValueError, '`buffer_size` must be greater than 0'
    ):
      process_prefetch.ProcessPrefetchIterDataset(self.ds, buffer_size=0)
    with self.assertRaisesRegex(
        ValueError, '`buffer_size` must be greater than 0'
    ):
      process_prefetch.ProcessPrefetchIterDataset(self.ds, buffer_size=-1)

  def test_does_not_hang_after_stop_iteration(self):
    ds = dataset.MapDataset.source([1, 2, 3]).repeat(2).to_iter_dataset()
    ds = process_prefetch.ProcessPrefetchIterDataset(ds, buffer_size=10)
    it = ds.__iter__()
    self.assertLen(list(it), 6)
    self.assertEmpty(list(it))

  def test_exhausted_iterator_freed_without_gc(self):
    gc.collect()
    gc.disable()
    self.addCleanup(gc.enable)

    def _exhaust() -> weakref.ref:
      parent_ds = dataset.MapDataset.range(1).to_iter_dataset()
      ds = process_prefetch.ProcessPrefetchIterDataset(parent_ds, buffer_size=1)
      it = ds.__iter__()
      it_ref = weakref.ref(it)
      for _ in it:
        pass
      return it_ref

    it_ref = _exhaust()
    self.assertIsNone(it_ref())

  def test_error_iterator_freed_without_gc(self):
    gc.collect()
    gc.disable()
    self.addCleanup(gc.enable)

    def _failing_map(_: int) -> int:
      raise ValueError('boom')

    def _trigger_error() -> weakref.ref:
      parent_ds = (
          dataset.MapDataset.range(2).map(_failing_map).to_iter_dataset()
      )
      ds = process_prefetch.ProcessPrefetchIterDataset(parent_ds, buffer_size=1)
      it = ds.__iter__()
      it_ref = weakref.ref(it)
      # Not assertRaises: it clears traceback frames, which hides the cycle.
      try:
        next(it)
      except ValueError:
        pass
      else:
        self.fail('Expected ValueError to be raised.')
      return it_ref

    it_ref = _trigger_error()
    self.assertIsNone(it_ref())

  def test_worker_init_fn(self):
    def map_fn(x):
      # absl logging from workers is not propagated to the main process in unit
      # tests. Therefore, we manually pass the formatted log message.
      record = logging.get_absl_logger().makeRecord(
          'grain',
          logging.INFO,
          'grain_pool_test',
          123,
          f'processing element {x}',
          (),
          None,
      )
      return logging.get_absl_handler().format(record)

    ds = dataset.MapDataset.range(2).map(map_fn)
    ds = ds.to_iter_dataset()
    ds = process_prefetch.ProcessPrefetchIterDataset(
        ds,
        buffer_size=1,
        worker_init_fn=_process_prefetch_worker_init_fn,
    )
    self.assertEqual(
        list(ds),
        [
            '[Worker 0 out of 1] processing element 0',
            '[Worker 0 out of 1] processing element 1',
        ],
    )

  def test_propagates_transform_error(self):
    error_msg = 'I shall fail!'

    def failing_transform(element):
      del element
      raise ValueError(error_msg)

    ds = process_prefetch.ProcessPrefetchIterDataset(
        self.ds.map(failing_transform),
        buffer_size=1,
    )
    with self.assertRaisesRegex(Exception, error_msg):
      list(ds)

  def test_reports_unpicklable_transform(self):
    class UnpicklableObject:

      def __getstate__(self):
        raise ValueError('UnpicklableObject is not picklable')

    local_state = UnpicklableObject()

    ds = process_prefetch.ProcessPrefetchIterDataset(
        self.ds.map(lambda _: 1 if local_state is None else 2),
        buffer_size=1,
    )
    with self.assertRaisesRegex(
        ValueError, 'UnpicklableObject is not picklable'
    ):
      list(ds)

  def test_reports_worker_crash(self):
    def failing_transform(element):
      del element
      sys.exit(123)

    ds = process_prefetch.ProcessPrefetchIterDataset(
        self.ds.map(failing_transform),
        buffer_size=1,
    )
    with self.assertRaisesRegex(
        RuntimeError,
        r'Worker process was terminated unexpectedly with exit code 123.*',
    ):
      list(ds)

  def test_options_before_prefetch(self):
    ds = dataset.MapDataset.source([1, 2, 3]).repeat(1000)
    ds = ds.to_iter_dataset()
    ds_options = base.DatasetOptions(filter_raise_threshold_ratio=0.1)
    ds = dataset.WithOptionsIterDataset(ds, ds_options)
    ds = process_prefetch.ProcessPrefetchIterDataset(ds, buffer_size=1)
    ds = ds.filter(lambda x: x > 2)
    with self.assertRaises(Exception):
      list(ds)

  def test_options_after_prefetch(self):
    ds = dataset.MapDataset.source([1, 2, 3]).repeat(1000)
    ds = ds.filter(lambda x: x > 2)
    ds = ds.to_iter_dataset()
    ds = process_prefetch.ProcessPrefetchIterDataset(ds, buffer_size=1)
    ds_options = base.DatasetOptions(filter_raise_threshold_ratio=0.1)
    ds = dataset.WithOptionsIterDataset(ds, ds_options)
    with self.assertRaises(Exception):
      list(ds)

  def test_doesnt_hang_on_process_kill(self):
    def map_fn(x):
      if x == 3:
        while True:
          pass
      return x

    ds = dataset.MapDataset.source([1, 2, 3])
    ds = ds.map(map_fn)
    ds = ds.to_iter_dataset()
    ds = process_prefetch.ProcessPrefetchIterDataset(ds, buffer_size=1)
    ds_iter = ds.__iter__()
    self.assertEqual(next(ds_iter), 1)
    self.assertEqual(next(ds_iter), 2)
    ds_iter.close()

  def test_get_next_index(self):
    ds = process_prefetch.ProcessPrefetchIterDataset(
        dataset.MapDataset.range(10).to_iter_dataset(),
        buffer_size=1,
    )
    ds_iter = ds.__iter__()
    for i in range(10):
      self.assertEqual(dataset.get_next_index(ds_iter), i)
      next(ds_iter)

  def test_set_next_index(self):
    ds = process_prefetch.ProcessPrefetchIterDataset(
        dataset.MapDataset.range(10).to_iter_dataset(),
        buffer_size=1,
    )
    ds_iter = ds.__iter__()
    for i in reversed(range(10)):
      dataset.set_next_index(ds_iter, i)
      self.assertEqual(next(ds_iter), i)

  def test_alternate_set_state_and_get_next_index(self):
    ds = process_prefetch.ProcessPrefetchIterDataset(
        dataset.MapDataset.range(20).to_iter_dataset(),
        buffer_size=1,
    )
    ds_iter = ds.__iter__()
    next(ds_iter)
    state1 = ds_iter.get_state()
    index1 = dataset.get_next_index(ds_iter)
    next(ds_iter)
    next(ds_iter)
    index2 = dataset.get_next_index(ds_iter)
    next(ds_iter)

    self.assertEqual(index1, 1)
    self.assertEqual(index2, 3)

    ds_iter.set_state(state1)
    self.assertEqual(dataset.get_next_index(ds_iter), 1)
    next(ds_iter)
    ds_iter.set_state(state1)
    next(ds_iter)
    next(ds_iter)
    self.assertEqual(dataset.get_next_index(ds_iter), 3)

  def test_alternate_set_next_index_and_get_state(self):
    ds = process_prefetch.ProcessPrefetchIterDataset(
        dataset.MapDataset.range(20).to_iter_dataset(),
        buffer_size=1,
    )
    ds_iter = ds.__iter__()
    next(ds_iter)
    state1 = ds_iter.get_state()
    index1 = dataset.get_next_index(ds_iter)
    next(ds_iter)
    next(ds_iter)
    state2 = ds_iter.get_state()
    next(ds_iter)

    self.assertEqual(index1, 1)

    dataset.set_next_index(ds_iter, index1)
    self.assertEqual(ds_iter.get_state(), state1)
    next(ds_iter)
    dataset.set_next_index(ds_iter, index1)
    next(ds_iter)
    next(ds_iter)
    self.assertEqual(ds_iter.get_state(), state2)


@dataclasses.dataclass(frozen=True)
class FilterAllElements(transforms.Filter):

  def filter(self, element: int):
    return False


class RandomTripletSource:

  def __len__(self) -> int:
    return 100_000

  def __getitem__(self, record_key: int):
    return {
        'data': (
            np.random.uniform(size=(3, 224, 224, 3)).astype(dtype=np.float32)
        )
    }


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


class MultiprocessingPrefetchTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    ds = dataset.MapDataset.range(20)
    self.iter_ds = ds.to_iter_dataset().filter(FilterKeepingOddElementsOnly())

  @parameterized.named_parameters(
      dict(
          testcase_name='0_workers',
          num_workers=0,
          per_worker_buffer_size=1,
      ),
      dict(
          testcase_name='1_worker',
          num_workers=1,
          per_worker_buffer_size=1,
      ),
      dict(
          testcase_name='1_worker_large_buffer',
          num_workers=1,
          per_worker_buffer_size=20,
      ),
      dict(
          testcase_name='10_workers',
          num_workers=10,
          per_worker_buffer_size=1,
      ),
      dict(
          testcase_name='10_workers_large_buffer',
          num_workers=10,
          per_worker_buffer_size=20,
      ),
  )
  def test_prefetch_data(self, num_workers: int, per_worker_buffer_size: int):
    prefetch_lazy_iter_ds = process_prefetch.multiprocess_prefetch(
        self.iter_ds,
        num_workers=num_workers,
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
    prefetch_lazy_iter_ds = process_prefetch.multiprocess_prefetch(
        iter_ds,
        num_workers=1,
    )
    actual = list(prefetch_lazy_iter_ds)
    expected = [np.zeros(shape=(0,), dtype=np.int64)] * 3
    self.assertLen(actual, 3)
    self.assertLen(expected, 3)
    for i in range(3):
      np.testing.assert_array_equal(actual[i], expected[i])

  @parameterized.product(
      (
          dict(num_workers=0),
          dict(num_workers=1),
          dict(num_workers=10),
      ),
      step_index=[0, 3, 8],
  )
  def test_checkpoint(self, num_workers: int, step_index: int):
    ds = process_prefetch.multiprocess_prefetch(
        self.iter_ds,
        num_workers=num_workers,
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
    ds = process_prefetch.multiprocess_prefetch(
        self.iter_ds,
        num_workers=2,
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

  def test_set_state_does_not_restart_process(self):
    ds = dataset.MapDataset.range(20).to_iter_dataset()
    ds = ds.map(lambda _: os.getpid())
    ds = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=2,
    )
    ds_iter = ds.__iter__()
    # Read 4 elements and check that we have 2 PIDs.
    pids1 = [next(ds_iter) for _ in range(4)]
    self.assertLen(set(pids1), 2)
    self.assertNotIn(os.getpid(), set(pids1))
    # Checkpoint, advance, and restore.
    checkpoint = ds_iter.get_state()
    next(ds_iter)  # Advance iterator.
    ds_iter.set_state(checkpoint)
    # Read 4 more elements and check that the set of PIDs is still the same.
    pids2 = [next(ds_iter) for _ in range(4)]
    self.assertLen(set(pids2), 2)
    self.assertEqual(set(pids1), set(pids2))

  def test_get_next_index_with_1_worker(self):
    ds = process_prefetch.multiprocess_prefetch(
        dataset.MapDataset.range(10).to_iter_dataset(),
        num_workers=1,
    )
    ds_iter = ds.__iter__()
    for i in range(10):
      self.assertEqual(dataset.get_next_index(ds_iter), i)
      next(ds_iter)

  def test_set_next_index_with_1_worker(self):
    ds = process_prefetch.multiprocess_prefetch(
        dataset.MapDataset.range(10).to_iter_dataset(),
        num_workers=1,
    )
    ds_iter = ds.__iter__()
    for i in reversed(range(10)):
      dataset.set_next_index(ds_iter, i)
      self.assertEqual(next(ds_iter), i)

  def test_alternate_set_state_and_get_next_index_with_1_worker(self):
    ds = process_prefetch.multiprocess_prefetch(
        dataset.MapDataset.range(20).to_iter_dataset(),
        num_workers=1,
    )
    ds_iter = ds.__iter__()
    next(ds_iter)
    state1 = ds_iter.get_state()
    index1 = dataset.get_next_index(ds_iter)
    next(ds_iter)
    next(ds_iter)
    index2 = dataset.get_next_index(ds_iter)
    next(ds_iter)

    self.assertEqual(index1, 1)
    self.assertEqual(index2, 3)

    ds_iter.set_state(state1)
    self.assertEqual(dataset.get_next_index(ds_iter), 1)
    next(ds_iter)
    ds_iter.set_state(state1)
    next(ds_iter)
    next(ds_iter)
    self.assertEqual(dataset.get_next_index(ds_iter), 3)

  def test_set_next_index_fails_with_filter(self):
    ds = process_prefetch.multiprocess_prefetch(self.iter_ds, num_workers=1)
    ds_iter = ds.__iter__()
    next(ds_iter)
    with self.assertRaises(NotImplementedError):
      dataset.set_next_index(ds_iter, 3)
      next(ds_iter)

  def test_alternate_set_next_index_and_get_state(self):
    ds = process_prefetch.multiprocess_prefetch(
        dataset.MapDataset.range(20).to_iter_dataset(),
        num_workers=1,
    )
    ds_iter = ds.__iter__()
    next(ds_iter)
    state1 = ds_iter.get_state()
    index1 = dataset.get_next_index(ds_iter)
    next(ds_iter)
    next(ds_iter)
    state2 = ds_iter.get_state()
    next(ds_iter)

    self.assertEqual(index1, 1)

    dataset.set_next_index(ds_iter, index1)
    self.assertEqual(ds_iter.get_state(), state1)
    next(ds_iter)
    dataset.set_next_index(ds_iter, index1)
    next(ds_iter)
    next(ds_iter)
    self.assertEqual(ds_iter.get_state(), state2)

  def test_works_with_iter_source_single_worker(self):
    # Even though a pure IterDataset cannot be sliced, we should still be able
    # to multiprocess-prefetch it with a single worker, since that doesn't
    # require any slicing.
    ds = process_prefetch.multiprocess_prefetch(
        RepeatedIntSourceIterDataset().map(lambda x: x + 1),
        num_workers=1,
    )
    ds_iter = iter(ds)
    self.assertEqual(next(ds_iter), 2)

  def test_fails_with_iter_source_multiple_workers(self):
    with self.assertRaisesRegex(
        ValueError,
        'Cannot slice `IterDataset` source.',
    ):
      ds = process_prefetch.multiprocess_prefetch(
          RepeatedIntSourceIterDataset().map(lambda x: x + 1),
          num_workers=2,
      )
      list(ds)

  def test_propagates_transform_error(self):
    error_msg = 'I shall fail!'

    def failing_transform(element):
      del element
      raise ValueError(error_msg)

    ds = process_prefetch.multiprocess_prefetch(
        self.iter_ds.map(failing_transform),
        num_workers=1,
    )
    with self.assertRaisesRegex(Exception, error_msg):
      list(ds)

  def test_reports_worker_crash(self):
    def failing_transform(element):
      del element
      sys.exit(123)

    ds = process_prefetch.multiprocess_prefetch(
        self.iter_ds.map(failing_transform),
        num_workers=1,
    )
    with self.assertRaisesRegex(
        RuntimeError, 'was terminated unexpectedly with exit code 123'
    ):
      list(ds)

  def test_class_defined_in_main_through_mp_prefetch(self):
    # The test runs as `__main__`, like a training script. Workers receive
    # `_MainSample` via `cloudpickle` with the dataset, and plain `pickle`
    # cannot serialize its instances back from workers.
    self.assertEqual(_MainSample.__module__, '__main__')
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: _MainSample(np.full((2,), i), i))
        .to_iter_dataset()
    )
    ds = process_prefetch.multiprocess_prefetch(ds, num_workers=2)
    results = list(ds)

    self.assertLen(results, 4)
    for i, sample in enumerate(results):
      self.assertIsInstance(sample, _MainSample)
      np.testing.assert_array_equal(sample.array, [i, i])
      self.assertEqual(sample.label, i)

  def test_unpicklable_element_raises_through_mp_prefetch(self):
    # `multiprocessing.Queue`'s feeder thread used to drop unpicklable elements
    # without raising an error, causing the iterator to end early.
    ds = (
        dataset.MapDataset.range(4)
        .map(lambda i: {'lock': threading.Lock(), 'index': i})
        .to_iter_dataset()
    )
    ds = process_prefetch.multiprocess_prefetch(ds, num_workers=2)

    with self.assertRaisesRegex(pickle.PicklingError, 'cannot be pickled'):
      list(ds)

  def test_none_elements_through_mp_prefetch(self):
    ds = dataset.MapDataset.source([None, 1, None, 3]).to_iter_dataset(
        allow_nones=True
    )
    ds = process_prefetch.multiprocess_prefetch(ds, num_workers=2)
    self.assertEqual(list(ds), [None, 1, None, 3])

  def test_reports_unpicklable_transform(self):
    class UnpicklableObject:

      def __getstate__(self):
        raise ValueError('UnpicklableObject is not picklable')

    local_state = UnpicklableObject()

    ds = process_prefetch.multiprocess_prefetch(
        self.iter_ds.map(lambda _: 1 if local_state is None else 2),
        num_workers=1,
    )
    with self.assertRaisesRegex(
        ValueError, 'UnpicklableObject is not picklable'
    ) as context_manager:
      list(ds)

    if sys.version_info >= (3, 11):
      self.assertRegex(
          ''.join(context_manager.exception.__notes__),
          r'Dataset: MapIterDataset.* cannot be pickled!',
      )

  def test_reports_first_unpicklable_dataset_when_with_multiple_parents(self):
    class UnpicklableObject:

      def __getstate__(self):
        raise ValueError('UnpicklableObject is not picklable')

    local_unpicklable_obj = UnpicklableObject()

    class LeftTransform(transforms.Map):

      def map(self, x):
        return x if local_unpicklable_obj else x

    class RightTransform(transforms.Map):

      def map(self, x):
        return x if local_unpicklable_obj else x

    ds_left = dataset.MapDataset.range(0, 10)
    ds_left = ds_left.map(LeftTransform())
    ds_right = dataset.MapDataset.range(10, 20)
    ds_right = ds_right.map(RightTransform())

    ds = dataset.MapDataset.mix([ds_left, ds_right], [1.0, 1.0])

    iter_ds = ds.to_iter_dataset(
        read_options=options.ReadOptions(prefetch_buffer_size=0)
    )
    iter_ds = process_prefetch.multiprocess_prefetch(iter_ds, num_workers=1)

    with self.assertRaisesRegex(
        ValueError,
        r'UnpicklableObject is not picklable',
    ) as context_manager:
      list(iter_ds)

    if sys.version_info >= (3, 11):
      self.assertRegex(
          ''.join(context_manager.exception.__notes__),
          r'Dataset: MapMapDataset\(transform=LeftTransform\) cannot be'
          r' pickled!',
      )

  def test_reports_unpicklable_issue_when_only_one_parent_unpicklable(self):
    class UnpicklableObject:

      def __getstate__(self):
        raise ValueError('UnpicklableObject is not picklable')

    class PickleableTransform(transforms.Map):

      def map(self, x):
        return x

    local_unpicklable_obj = UnpicklableObject()

    class RightTransform(transforms.Map):

      def map(self, x):
        return x if local_unpicklable_obj else x

    ds_left = dataset.MapDataset.range(0, 10)
    ds_left = ds_left.map(PickleableTransform())
    ds_right = dataset.MapDataset.range(10, 20)
    ds_right = ds_right.map(RightTransform())

    ds = dataset.MapDataset.mix([ds_left, ds_right], [1.0, 1.0])

    iter_ds = ds.to_iter_dataset(
        read_options=options.ReadOptions(prefetch_buffer_size=0)
    )
    iter_ds = process_prefetch.multiprocess_prefetch(iter_ds, num_workers=1)

    with self.assertRaisesRegex(
        ValueError, 'UnpicklableObject is not picklable'
    ) as context_manager:
      list(iter_ds)

    if sys.version_info >= (3, 11):
      self.assertRegex(
          ''.join(context_manager.exception.__notes__),
          r'Dataset: MapMapDataset\(transform=RightTransform\) cannot be'
          r' pickled!',
      )

  def test_start_prefetch_propagates(self):
    file_path = os.path.join(self.create_tempdir().full_path, 'unpickled.txt')

    ds = dataset.MapDataset.range(10)
    ds = ds.map(lambda x: testing_util.FileWritingElement(file_path))
    ds = ds.to_iter_dataset()
    ds = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=1,
    )

    it = ds.__iter__()

    # We call start_prefetch. This should spawn the worker process, which will
    # evaluate the element and put it in the queue. The thread prefetch
    # will call __next__ and unpickle the element, writing to the file.
    it.start_prefetch()

    # Wait for the file to be written.
    while not os.path.exists(file_path):
      time.sleep(0.1)

  def test_prefetch_with_random_map(self):
    ds = dataset.MapDataset.source([0]).repeat(100).to_iter_dataset()
    ds = ds.random_map(lambda x, rng: x + rng.integers(sys.maxsize), seed=42)
    ds = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=5,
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
      ds = process_prefetch.multiprocess_prefetch(ds, num_workers=1)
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
    ds = process_prefetch.multiprocess_prefetch(ds, num_workers=1)
    ds = ds.filter(lambda x: x > 2)
    with self.assertRaises(Exception):
      list(ds)

  def test_multiprocess_prefetch_with_sequential_slice(self):
    ds = dataset.MapDataset.source(range(10)).to_iter_dataset()
    ds = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=3,
        buffer_size=1,
        sequential_slice=True,
    )
    self.assertEqual(list(ds), [0, 4, 7, 1, 5, 8, 2, 6, 9, 3])

  def test_multiprocess_prefetch_with_default_slice_non_sequential(self):
    ds = dataset.MapDataset.source(range(10)).to_iter_dataset()
    ds_sequential_off = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=3,
        buffer_size=1,
        sequential_slice=False,
    )
    ds_sequential_default = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=3,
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
    ds_sequential_on = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=3,
        buffer_size=1,
        sequential_slice=True,
    )
    elements_sequential_on = list(ds_sequential_on)
    self.assertEqual([0, 4, 7, 1, 5, 8, 2, 6, 9, 3], elements_sequential_on)

  def test_multiprocess_prefetch_sequential_slice_order_from_range(self):
    ds_range = dataset.MapDataset.range(10).to_iter_dataset()
    ds_range_sequential_on = process_prefetch.multiprocess_prefetch(
        ds_range,
        num_workers=3,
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
    ds_range_sequential_on = process_prefetch.multiprocess_prefetch(
        ds_range,
        num_workers=3,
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
    ds_source_mp = process_prefetch.multiprocess_prefetch(
        ds_source,
        num_workers=3,
        buffer_size=1,
        sequential_slice=True,
    )
    ds_range_mp = process_prefetch.multiprocess_prefetch(
        ds_range,
        num_workers=3,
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
    ds = process_prefetch.multiprocess_prefetch(ds, num_workers=1)
    ds_options = base.DatasetOptions(filter_raise_threshold_ratio=0.1)
    ds = dataset.WithOptionsIterDataset(ds, ds_options)
    with self.assertRaises(Exception):
      list(ds)

  def test_worker_init_fn(self):
    def set_worker_index_and_count(worker_index: int, worker_count: int):
      log_formatter = std_logging.Formatter(
          f'[Worker {worker_index} out of {worker_count}] %(message)s'
      )
      logging.get_absl_handler().setFormatter(log_formatter)

    def map_fn(x):
      # absl logging from workers is not propagated to the main process in unit
      # tests. Therefore, we manually pass the formatted log message.
      record = logging.get_absl_logger().makeRecord(
          'grain',
          logging.INFO,
          'grain_pool_test',
          123,
          f'processing element {x}',
          (),
          None,
      )
      return logging.get_absl_handler().format(record)

    ds = dataset.MapDataset.range(2).map(map_fn)
    ds = ds.to_iter_dataset()
    ds = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=2,
        worker_init_fn=set_worker_index_and_count,
    )
    self.assertEqual(
        list(ds),
        [
            '[Worker 0 out of 2] processing element 0',
            '[Worker 1 out of 2] processing element 1',
        ],
    )

  def test_element_spec(self):
    ds = dataset.MapDataset.range(2).to_iter_dataset()
    ds = process_prefetch.multiprocess_prefetch(
        ds,
        num_workers=2,
    )
    spec = dataset.get_element_spec(ds)
    self.assertEqual(spec.dtype, np.int64)
    self.assertEqual(spec.shape, ())

  def test_close_drains_buffer_until_worker_exits(self):
    ds = dataset.MapDataset.range(1000).repeat().to_iter_dataset()
    ds = ds.map(lambda _: _SlowLargePickle())
    ds = process_prefetch.multiprocess_prefetch(
        ds, num_workers=1, buffer_size=4
    )
    ds_iter = ds.__iter__()
    for _ in range(3):
      next(ds_iter)
    shard_it = getattr(ds_iter, '_iterators_in_use')[0]
    worker = shard_it._parent._prefetch_process
    # Wait for the worker to fill the queue buffer so close() exercises
    # draining a non-empty pipe backlog before the worker exits.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
      try:
        if shard_it._parent._buffer.full():
          break
      except NotImplementedError:
        time.sleep(1.0)
        break
      time.sleep(0.05)

    ds_iter.close()

    # The worker exits on its own. If it could not write out what it had queued,
    # it would be killed after the timeout and have a negative exit code.
    self.assertEqual(worker.exitcode, 0)


if __name__ == '__main__':
  absltest.main()
