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

import threading
from typing import cast
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import multiprocessing as mp
from grain._src.python import options
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats
from grain._src.python.dataset.transformations import interleave
from grain._src.python.dataset.transformations import prefetch
from grain._src.python.dataset.transformations import repeat
from grain._src.python.dataset.transformations import zip as zip_dataset
from grain._src.python.testing import experimental
import numpy as np

_INTERLEAVE_TEST_CASES = (
    dict(
        testcase_name="cycle_length_1",
        to_mix=[[1], [2, 2], [3, 3, 3], [4, 4, 4, 4], [5, 5, 5, 5, 5]],
        cycle_length=1,
        expected=[1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5],
    ),
    dict(
        testcase_name="cycle_length_2",
        to_mix=[[1], [2, 2], [3, 3, 3], [4, 4, 4, 4], [5, 5, 5, 5, 5]],
        cycle_length=2,
        expected=[1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 4, 5, 5, 5, 5],
    ),
    dict(
        testcase_name="cycle_length_3",
        to_mix=[[1], [2, 2], [3, 3, 3], [4, 4, 4, 4], [5, 5, 5, 5, 5]],
        cycle_length=3,
        expected=[1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 4, 5, 5, 5],
    ),
    dict(
        testcase_name="same_lengths",
        to_mix=[[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]],
        cycle_length=3,
        expected=[1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 4, 4],
    ),
    dict(
        testcase_name="unsorted_lengths",
        to_mix=[[1, 1, 1], [2], [3, 3, 3, 3], [4, 4]],
        cycle_length=3,
        expected=[1, 2, 3, 1, 3, 1, 4, 3, 4, 3],
    ),
    dict(
        testcase_name="large_cycle_length",
        to_mix=[[1, 1, 1], [2], [3, 3, 3, 3], [4, 4]],
        cycle_length=10,
        expected=[1, 2, 3, 4, 1, 3, 4, 1, 3, 3],
    ),
    dict(
        testcase_name="with_empty_datasets",
        to_mix=[[1, 1, 1], [], [3, 3, 3, 3], [4, 4], []],
        cycle_length=3,
        expected=[1, 3, 1, 4, 3, 1, 4, 3, 3],
    ),
    dict(
        testcase_name="five_datasets_cycle_3",
        to_mix=[[1, 2, 3], [4], [5, 6], [7], [8, 9]],
        cycle_length=3,
        expected=[1, 4, 5, 2, 6, 3, 7, 8, 9],
    ),
)


class _IteratorIdDatasetIterator(dataset.DatasetIterator):
  """Iterator that returns its object id."""

  def __next__(self):
    return id(self)

  def get_state(self):
    return self._parent.get_state()

  def set_state(self, state):
    self._parent.set_state(state)


class _IteratorIdIterDataset(dataset.IterDataset):
  """Dataset that returns its iterator's object id."""

  def __iter__(self) -> dataset.DatasetIterator:
    return _IteratorIdDatasetIterator(self._parent.__iter__())


@absltest.skipThisClass("Base class")
class _InterleaveIterDatasetTestBase(parameterized.TestCase):

  def _create_dataset(self, *args, **kwargs):
    return interleave.InterleaveIterDataset(*args, **kwargs)

  def _maybe_wrap_ds(self, ds):
    return ds

  @parameterized.named_parameters(*_INTERLEAVE_TEST_CASES)
  def test_interleaved_mix(self, to_mix, cycle_length, expected):
    datasets = [
        dataset.MapDataset.source(elements).to_iter_dataset()
        for elements in to_mix
    ]
    ds = self._create_dataset(datasets, cycle_length=cycle_length)
    ds = self._maybe_wrap_ds(ds)
    self.assertEqual(list(ds), expected)
    # Sanity check.
    flat_inputs = []
    for ds in datasets:
      flat_inputs.extend(list(ds))
    self.assertCountEqual(flat_inputs, expected)

  @parameterized.named_parameters(*_INTERLEAVE_TEST_CASES)
  def test_checkpoint(self, to_mix, cycle_length, expected):
    datasets = [
        dataset.MapDataset.source(elements).to_iter_dataset()
        for elements in to_mix
    ]
    ds = self._create_dataset(datasets, cycle_length=cycle_length)
    ds = self._maybe_wrap_ds(ds)
    ds_iter = ds.__iter__()
    checkpoints = {}
    for i in range(len(expected)):
      checkpoints[i] = ds_iter.get_state()
      _ = next(ds_iter)
    for i, state in checkpoints.items():
      ds_iter.set_state(state)
      self.assertEqual(
          list(ds_iter), expected[i:], msg=f"Failed at checkpoint {i}."
      )

  @parameterized.named_parameters(*_INTERLEAVE_TEST_CASES)
  def test_checkpoint_with_extra_threads_creating_iterators(
      self, to_mix, cycle_length, expected
  ):
    datasets = [
        dataset.MapDataset.source(elements).to_iter_dataset()
        for elements in to_mix
    ]
    ds = self._create_dataset(
        datasets,
        cycle_length=cycle_length,
        num_make_iter_threads=10,
        make_iter_buffer_size=10,
    )
    ds = self._maybe_wrap_ds(ds)
    ds_iter = ds.__iter__()
    checkpoints = {}
    for i in range(len(expected)):
      checkpoints[i] = ds_iter.get_state()
      _ = next(ds_iter)
    for i, state in checkpoints.items():
      ds_iter.set_state(state)
      self.assertEqual(
          list(ds_iter), expected[i:], msg=f"Failed at checkpoint {i}."
      )

  def test_with_map_dataset_of_datasets(self):

    def make_dummy_source(filename):
      chars = [c for c in filename]
      return dataset.MapDataset.source(chars)

    filenames = dataset.MapDataset.source(["11", "2345", "678", "9999"])
    sources = filenames.shuffle(seed=42).map(make_dummy_source)
    ds = self._create_dataset(sources, cycle_length=2)
    ds = self._maybe_wrap_ds(ds)
    self.assertEqual(
        list(ds),
        ["1", "2", "1", "3", "4", "6", "5", "7", "8", "9", "9", "9", "9"],
    )

  def test_with_mp_prefetch(self):
    ds = dataset.MapDataset.range(1, 6).map(
        lambda i: dataset.MapDataset.source([i]).repeat(i).to_iter_dataset()
    )
    ds = self._create_dataset(ds, cycle_length=5)
    ds = self._maybe_wrap_ds(ds)
    ds = ds.mp_prefetch(options.MultiprocessingOptions(num_workers=3))
    self.assertEqual(list(ds), [1, 2, 3, 4, 5, 3, 4, 2, 3, 4, 5, 4, 5, 5, 5])

  def test_options_propagated(self):
    ds1 = dataset.MapDataset.source([1]).repeat(1000).to_iter_dataset()
    ds1 = ds1.filter(lambda x: False)
    ds2 = dataset.MapDataset.source([2]).repeat(1000).to_iter_dataset()
    ds = self._create_dataset([ds1, ds2], cycle_length=1)
    ds = self._maybe_wrap_ds(ds)
    ds_options = base.DatasetOptions(filter_raise_threshold_ratio=0.1)
    ds = dataset.WithOptionsIterDataset(ds, ds_options)
    with self.assertRaisesRegex(ValueError, r"skipped 100\.00 %"):
      list(ds)

  def test_checkpointing_comprehensive(self):
    ds = [
        dataset.MapDataset.source([i]).repeat(i).to_iter_dataset()
        for i in range(1, 6)
    ]
    ds = self._create_dataset(ds, cycle_length=5)
    ds = self._maybe_wrap_ds(ds)
    experimental.assert_equal_output_after_checkpoint(ds)

  def test_set_state_does_not_recreate_iterators_if_not_needed(self):
    cycle_length = 5
    ds = dataset.MapDataset.range(100).to_iter_dataset()
    ds = _IteratorIdIterDataset(ds)
    ds = self._create_dataset([ds] * cycle_length, cycle_length=cycle_length)
    ds = self._maybe_wrap_ds(ds)
    ds_iter = ds.__iter__()
    iter_ids1 = []
    for _ in range(cycle_length):
      iter_ids1.append(next(ds_iter))
    checkpoint = ds_iter.get_state()
    next(ds_iter)
    ds_iter.set_state(checkpoint)
    iter_ids2 = []
    for _ in range(cycle_length):
      iter_ids2.append(next(ds_iter))
    self.assertEqual(iter_ids1, iter_ids2)

  def test_element_spec(self):
    ds = dataset.MapDataset.range(3).to_iter_dataset()
    ds = self._create_dataset([ds, ds], cycle_length=2)
    ds = self._maybe_wrap_ds(ds)
    spec = dataset.get_element_spec(ds)
    self.assertEqual(spec.dtype, np.int64)
    self.assertEqual(spec.shape, ())

  @flagsaver.flagsaver(grain_py_debug_mode=True)
  def test_interleave_stats(self):
    ds = dataset.MapDataset.range(10000).map(lambda x: x + 1)
    ds = ds.to_iter_dataset()
    ds = self._create_dataset([ds, ds], cycle_length=2)
    it = ds.__iter__()
    next(it)
    next(it)
    summary = dataset.get_execution_summary(it)
    node_names = {node.name for node in summary.nodes.values()}
    expected_nodes = [
        "RangeMapDataset",
        "MapMapDataset",
        "PrefetchDatasetIterator",
        "ThreadPrefetchDatasetIterator",
        "Interleave",
    ]
    for expected_node in expected_nodes:
      self.assertTrue(any(expected_node in name for name in node_names))
    self.assertLen(node_names, len(expected_nodes))

  @flagsaver.flagsaver(grain_py_debug_mode=True)
  def test_interleave_stats_with_mismatched_dataset_structures(self):
    ds1 = dataset.MapDataset.range(10000).map(lambda x: x + 1)
    ds1 = ds1.to_iter_dataset()
    ds2 = dataset.MapDataset.range(10000).map(lambda x: x + 1).map(lambda x: x)
    ds2 = ds2.to_iter_dataset()
    ds = self._create_dataset([ds1, ds2], cycle_length=2)
    it = ds.__iter__()
    next(it)
    next(it)
    summary = dataset.get_execution_summary(it)
    node_names = [node.name for node in summary.nodes.values()]
    self.assertLen(node_names, 1)
    self.assertIn("Interleave", node_names[0])

  def test_interleave_registry_excludes_internal_and_child_iterators(self):
    stats._iter_weakref_registry.clear()
    ds1 = dataset.MapDataset.range(100).map(lambda x: x + 1).to_iter_dataset()
    ds2 = dataset.MapDataset.range(100).map(lambda x: x + 2).to_iter_dataset()
    ds = self._create_dataset([ds1, ds2], cycle_length=2)
    it = ds.__iter__()
    try:
      next(it)
      next(it)
      registered = [
          ref()
          for ref in stats._iter_weakref_registry
          if ref is not None and ref() is not None
      ]
      self.assertEqual(registered, [it])
    finally:
      it.close()

  def test_interleave_propagates_stage_timing_to_children(self):
    stats._iter_weakref_registry.clear()
    read_opts = options.ReadOptions(num_threads=1, prefetch_buffer_size=2)
    ds1 = (
        dataset.MapDataset.range(100)
        .map(lambda x: x + 1)
        .to_iter_dataset(read_opts)
    )
    ds2 = (
        dataset.MapDataset.range(100)
        .map(lambda x: x + 2)
        .to_iter_dataset(read_opts)
    )
    ds3 = (
        dataset.MapDataset.range(100)
        .map(lambda x: x + 3)
        .to_iter_dataset(read_opts)
    )
    ds = self._create_dataset([ds1, ds2, ds3], cycle_length=2)
    it = ds.__iter__()
    try:
      # Pull one element while tracking is disabled so slot 0 is initialized
      # and slot 1 is still unpopulated.
      next(it)
      self.assertIsInstance(it._stats, stats._DefaultStats)

      it._initialize_stats(base.ExecutionTrackingMode.STAGE_TIMING)
      self.assertIsInstance(it._stats, stats._InterleaveExecutionStats)
      self.assertIsNotNone(it._iterators_in_use[0])
      self.assertIsInstance(
          it._iterators_in_use[0]._stats, stats._ExecutionStats
      )

      # Advance past the small prefetch buffers to exercise both already-active
      # and lazily attached children under STAGE_TIMING.
      for _ in range(10):
        next(it)

      summary = dataset.get_execution_summary(it)
      node_names = {node.name for node in summary.nodes.values()}
      for expected_node in (
          "RangeMapDataset",
          "MapMapDataset",
          "PrefetchDatasetIterator",
          "ThreadPrefetchDatasetIterator",
          "Interleave",
      ):
        self.assertTrue(
            any(expected_node in name for name in node_names),
            msg=f"Missing {expected_node} in {node_names}",
        )
      map_nodes = [
          node
          for node in summary.nodes.values()
          if "MapMapDataset" in node.name
      ]
      self.assertNotEmpty(map_nodes)
      self.assertGreater(map_nodes[0].num_produced_elements, 0)
      self.assertGreater(map_nodes[0].total_processing_time_ns, 0)

      registered = [
          ref()
          for ref in stats._iter_weakref_registry
          if ref is not None and ref() is not None
      ]
      self.assertEqual(registered, [it])

      it._initialize_stats(base.ExecutionTrackingMode.DISABLED)
      self.assertIsInstance(it._stats, stats._DefaultStats)
    finally:
      it.close()

  def test_interleave_execution_summary_before_first_element(self):
    read_opts = options.ReadOptions(num_threads=1, prefetch_buffer_size=2)
    ds1 = (
        dataset.MapDataset.range(10)
        .map(lambda x: x + 1)
        .to_iter_dataset(read_opts)
    )
    ds2 = (
        dataset.MapDataset.range(10)
        .map(lambda x: x + 2)
        .to_iter_dataset(read_opts)
    )
    ds = self._create_dataset([ds1, ds2], cycle_length=2)
    it = ds.__iter__()
    try:
      it._initialize_stats(base.ExecutionTrackingMode.STAGE_TIMING)
      summary = dataset.get_execution_summary(it)
      self.assertNotEmpty(summary.nodes)
      self.assertTrue(
          any("Interleave" in node.name for node in summary.nodes.values())
      )
    finally:
      it.close()

  def test_interleave_get_state_and_set_state_stats_and_registry(self):
    read_opts = options.ReadOptions(num_threads=1, prefetch_buffer_size=2)
    ds1 = (
        dataset.MapDataset.range(50)
        .map(lambda x: x + 1)
        .to_iter_dataset(read_opts)
    )
    ds2 = (
        dataset.MapDataset.range(50)
        .map(lambda x: x + 2)
        .to_iter_dataset(read_opts)
    )
    ds = self._create_dataset([ds1, ds2], cycle_length=2)

    stats._iter_weakref_registry.clear()
    it1 = ds.__iter__()
    try:
      # `get_state()` before the first `next()` populates `_iterators_in_use`
      # with `start_prefetch=False`.
      state = it1.get_state()
      it1._initialize_stats(base.ExecutionTrackingMode.STAGE_TIMING)
      for _ in range(8):
        next(it1)
      registered = [
          ref()
          for ref in stats._iter_weakref_registry
          if ref is not None and ref() is not None
      ]
      self.assertEqual(registered, [it1])
      summary1 = dataset.get_execution_summary(it1)
      map_nodes1 = [
          n for n in summary1.nodes.values() if "MapMapDataset" in n.name
      ]
      self.assertNotEmpty(map_nodes1)
      self.assertGreater(map_nodes1[0].num_produced_elements, 0)
    finally:
      it1.close()

    stats._iter_weakref_registry.clear()
    it2 = ds.__iter__()
    try:
      # `set_state()` also populates `_iterators_in_use` with
      # `start_prefetch=False`. First advance in default mode to verify
      # `start_prefetch()` and `__next__()` do not leak children and attach
      # them before `STAGE_TIMING` is toggled on.
      it2.set_state(state)
      next(it2)
      registered = [
          ref()
          for ref in stats._iter_weakref_registry
          if ref is not None and ref() is not None
      ]
      self.assertEqual(registered, [it2])
      it2._initialize_stats(base.ExecutionTrackingMode.STAGE_TIMING)
      for _ in range(8):
        next(it2)
      registered = [
          ref()
          for ref in stats._iter_weakref_registry
          if ref is not None and ref() is not None
      ]
      self.assertEqual(registered, [it2])
      summary2 = dataset.get_execution_summary(it2)
      map_nodes2 = [
          n for n in summary2.nodes.values() if "MapMapDataset" in n.name
      ]
      self.assertNotEmpty(map_nodes2)
      self.assertGreater(map_nodes2[0].num_produced_elements, 0)
    finally:
      it2.close()

  def test_interleave_attaches_child_stats_before_child_next_after_set_state(
      self,
  ):
    observed = []

    class RecordingIterator(dataset.DatasetIterator[int]):

      def __init__(self, start: int):
        super().__init__()
        self._start = start
        self._step = 0

      def __next__(self) -> int:
        # Evaluating `self._stats` inside `__next__` simulates a child iterator
        # (such as `ProcessPrefetchDatasetIterator`) whose `_stats` is only
        # accessed during `__next__`.
        child_stats = self._stats
        in_registry = any(
            ref is not None and ref() is self
            for ref in list(stats._iter_weakref_registry)
        )
        observed.append((
            child_stats._is_output,
            in_registry,
            isinstance(child_stats, stats._ExecutionStats),
        ))
        val = self._start + self._step
        self._step += 1
        return val

      def get_state(self):
        return {"step": self._step}

      def set_state(self, state):
        self._step = state["step"]

    class RecordingDataset(dataset.IterDataset[int]):

      def __init__(self, start: int):
        super().__init__()
        self._start = start

      def __iter__(self) -> dataset.DatasetIterator[int]:
        return RecordingIterator(self._start)

    ds = self._create_dataset(
        [RecordingDataset(0), RecordingDataset(100)],
        cycle_length=2,
        iter_buffer_size=0,
    )
    src_it = ds.__iter__()
    try:
      state = src_it.get_state()
    finally:
      src_it.close()

    stats._iter_weakref_registry.clear()
    observed.clear()
    it = ds.__iter__()
    try:
      # Initialize `it._stats` before `set_state()` populates
      # `_iterators_in_use` with fresh child iterators whose `_stats` have not
      # been evaluated yet.
      it._initialize_stats(base.ExecutionTrackingMode.STAGE_TIMING)
      it.set_state(state)
      self.assertEqual(next(it), 0)
      self.assertEqual(next(it), 100)
      self.assertLen(observed, 2)
      for is_output, in_registry, is_execution_stats in observed:
        self.assertFalse(is_output)
        self.assertFalse(in_registry)
        self.assertTrue(is_execution_stats)
      registered = [
          ref()
          for ref in stats._iter_weakref_registry
          if ref is not None and ref() is not None
      ]
      self.assertEqual(registered, [it])
    finally:
      it.close()

  def test_interleave_stats_toggle_atomic_with_next(self):
    stats._iter_weakref_registry.clear()
    read_opts = options.ReadOptions(num_threads=1, prefetch_buffer_size=2)
    ds1 = (
        dataset.MapDataset.range(100)
        .repeat()
        .map(lambda x: x + 1)
        .to_iter_dataset(read_opts)
    )
    ds2 = (
        dataset.MapDataset.range(100)
        .repeat()
        .map(lambda x: x + 2)
        .to_iter_dataset(read_opts)
    )
    ds = self._create_dataset([ds1, ds2], cycle_length=2)
    it = ds.__iter__()
    try:
      # Populate both slots and enable STAGE_TIMING.
      next(it)
      next(it)
      it._initialize_stats(base.ExecutionTrackingMode.STAGE_TIMING)
      child0 = it._iterators_in_use[0]
      child1 = it._iterators_in_use[1]
      self.assertIsNotNone(child0)
      self.assertIsNotNone(child1)
      self.assertIsInstance(child0._stats, stats._ExecutionStats)
      self.assertIsInstance(child1._stats, stats._ExecutionStats)

      # Pause `_initialize_stats(DISABLED)` after updating `child0` and before
      # replacing `it._stats`, verifying a concurrent consumer `next()` blocks
      # until the transition completes instead of reverting `child0`.
      child0_updated = threading.Event()
      release_toggle = threading.Event()
      consumer_started = threading.Event()
      consumer_done = threading.Event()
      orig_child0_init = child0._initialize_stats

      def slow_child0_init(mode):
        res = orig_child0_init(mode)
        if mode == base.ExecutionTrackingMode.DISABLED:
          child0_updated.set()
          release_toggle.wait(timeout=5.0)
        return res

      errors = []

      def run_toggle():
        try:
          it._initialize_stats(base.ExecutionTrackingMode.DISABLED)
        except Exception as e:  # pylint: disable=broad-except
          errors.append(e)

      def run_consumer():
        try:
          consumer_started.set()
          next(it)
        except Exception as e:  # pylint: disable=broad-except
          errors.append(e)
        finally:
          consumer_done.set()

      with mock.patch.object(
          child0, "_initialize_stats", side_effect=slow_child0_init
      ):
        toggle_thread = threading.Thread(target=run_toggle)
        toggle_thread.start()
        self.assertTrue(child0_updated.wait(timeout=5.0))

        consumer_thread = threading.Thread(target=run_consumer)
        consumer_thread.start()
        self.assertTrue(consumer_started.wait(timeout=5.0))
        self.assertFalse(consumer_done.wait(timeout=0.05))

        release_toggle.set()
        toggle_thread.join(timeout=5.0)
        consumer_thread.join(timeout=5.0)

      self.assertEmpty(errors)
      self.assertFalse(toggle_thread.is_alive())
      self.assertFalse(consumer_thread.is_alive())
      self.assertIsInstance(it._stats, stats._DefaultStats)
      self.assertIsInstance(child0._stats, stats._DefaultStats)
      self.assertIsInstance(child1._stats, stats._DefaultStats)
      for p in it._stats._parents:
        self.assertIsInstance(p, stats._DefaultStats)

      # Stress rapid concurrent mode toggles alongside `next()` and summary
      # collection.
      stop_toggling = threading.Event()

      def toggle_loop():
        try:
          for _ in range(20):
            it._initialize_stats(base.ExecutionTrackingMode.STAGE_TIMING)
            it._initialize_stats(base.ExecutionTrackingMode.DISABLED)
        except Exception as e:  # pylint: disable=broad-except
          errors.append(e)
        finally:
          stop_toggling.set()

      stress_thread = threading.Thread(target=toggle_loop)
      stress_thread.start()
      while not stop_toggling.is_set():
        next(it)
        cur_stats = it._stats
        if isinstance(cur_stats, stats._ExecutionStats):
          _ = cur_stats._get_execution_summary()
      stress_thread.join(timeout=5.0)

      self.assertEmpty(errors)
      self.assertIsInstance(it._stats, stats._DefaultStats)
      for child in it._iterators_in_use:
        if child is not None:
          self.assertIsInstance(child._stats, stats._DefaultStats)
      registered = [
          ref()
          for ref in stats._iter_weakref_registry
          if ref is not None and ref() is not None
      ]
      self.assertEqual(registered, [it])
    finally:
      it.close()

  def test_interleave_sync_child_stats_proxy_does_not_reinitialize_each_step(
      self,
  ):
    class ForwardingProxyIterator(dataset.DatasetIterator[int]):

      # pylint: disable=super-init-not-called
      def __init__(self, inner: dataset.DatasetIterator[int]):
        self._inner = inner
        self.init_calls = 0

      # pylint: enable=super-init-not-called

      def __getattr__(self, name: str):
        return getattr(self._inner, name)

      def _initialize_stats(self, execution_tracking_mode):
        self.init_calls += 1
        return self._inner._initialize_stats(execution_tracking_mode)

      @property
      def _stats(self):
        return self._inner._stats

      def __next__(self) -> int:
        return next(self._inner)

      def start_prefetch(self) -> None:
        self._inner.start_prefetch()

      def close(self) -> None:
        self._inner.close()

      def get_state(self):
        return self._inner.get_state()

      def set_state(self, state):
        self._inner.set_state(state)

    stats._iter_weakref_registry.clear()
    read_opts = options.ReadOptions(num_threads=1, prefetch_buffer_size=2)
    ds1 = (
        dataset.MapDataset.range(50)
        .map(lambda x: x + 1)
        .to_iter_dataset(read_opts)
    )
    ds2 = (
        dataset.MapDataset.range(50)
        .map(lambda x: x + 2)
        .to_iter_dataset(read_opts)
    )
    ds = self._create_dataset([ds1, ds2], cycle_length=2)
    it = ds.__iter__()
    try:
      next(it)
      next(it)
      proxies = [
          ForwardingProxyIterator(child)
          for child in it._iterators_in_use
          if child is not None
      ]
      self.assertLen(proxies, 2)
      for idx, proxy in enumerate(proxies):
        it._iterators_in_use[idx] = proxy

      # In DISABLED mode, repeated `next()` calls must not reinitialize proxy
      # child stats even though `_stats` is stored on `_inner`, not the proxy.
      for _ in range(4):
        next(it)
      for proxy in proxies:
        self.assertEqual(proxy.init_calls, 0)

      # After switching to STAGE_TIMING, each proxy should be initialized once
      # and retain its accumulated stats across subsequent `next()` calls.
      it._initialize_stats(base.ExecutionTrackingMode.STAGE_TIMING)
      for proxy in proxies:
        self.assertEqual(proxy.init_calls, 1)
      stats_after_toggle = [proxy._stats for proxy in proxies]
      for _ in range(6):
        next(it)
      for proxy, expected_stats in zip(proxies, stats_after_toggle):
        self.assertEqual(proxy.init_calls, 1)
        self.assertIs(proxy._stats, expected_stats)
    finally:
      it.close()

  def test_get_next_index(self):
    ds = dataset.MapDataset.range(10).to_iter_dataset()
    ds = interleave.InterleaveIterDataset([ds], cycle_length=1)
    ds = self._maybe_wrap_ds(ds)
    ds_iter = ds.__iter__()
    self.assertEqual(dataset.get_next_index(ds_iter), 0)
    for i in range(10):
      next(ds_iter)
      self.assertEqual(dataset.get_next_index(ds_iter), i + 1)

  def test_set_next_index(self):
    ds = dataset.MapDataset.range(10).to_iter_dataset()
    ds = interleave.InterleaveIterDataset([ds], cycle_length=1)
    ds = self._maybe_wrap_ds(ds)
    ds_iter = ds.__iter__()
    for i in reversed(range(10)):
      dataset.set_next_index(ds_iter, i)
      self.assertEqual(next(ds_iter), i)

  def test_get_next_index_with_multiple_datasets(self):
    ds = dataset.MapDataset.range(10).to_iter_dataset()
    ds = interleave.InterleaveIterDataset([ds, ds], cycle_length=2)
    ds = self._maybe_wrap_ds(ds)
    ds_iter = ds.__iter__()
    with self.assertRaisesRegex(
        NotImplementedError,
        "get_next_index is not supported for .*Interleave",
    ):
      dataset.get_next_index(ds_iter)

  def test_set_next_index_with_multiple_datasets(self):
    ds = dataset.MapDataset.range(10).to_iter_dataset()
    ds = interleave.InterleaveIterDataset([ds, ds], cycle_length=2)
    ds = self._maybe_wrap_ds(ds)
    ds_iter = ds.__iter__()
    with self.assertRaisesRegex(
        NotImplementedError,
        "set_next_index is not supported for .*Interleave",
    ):
      dataset.set_next_index(ds_iter, 0)

  def test_future_states(self):
    datasets = [
        dataset.MapDataset.source([1, 2]).to_iter_dataset(),
        dataset.MapDataset.source([3, 4]).to_iter_dataset(),
    ]
    ds = self._create_dataset(datasets, cycle_length=1)
    ds = self._maybe_wrap_ds(ds)
    ds_iter = ds.__iter__()

    # Initialize the first iterator and get state.
    state = ds_iter.get_state()

    # Get state for the second dataset iterator after advancing it.
    ds1_iter = datasets[1].__iter__()
    next(ds1_iter)  # Consumes 3
    ds1_state = ds1_iter.get_state()

    # Inject future state for the second dataset (index 1).
    state["future_states"] = {1: ds1_state}

    ds_iter.set_state(state)

    # Consume elements.
    # It should yield elements from the first dataset (1, 2) and then
    # yield elements from the second dataset starting from the future state (4).
    self.assertEqual(next(ds_iter), 1)
    self.assertEqual(next(ds_iter), 2)
    self.assertEqual(next(ds_iter), 4)

    with self.assertRaises(StopIteration):
      next(ds_iter)

  @parameterized.named_parameters(
      dict(
          testcase_name="cycle_length_equals_num_datasets",
          ds_elements=[[1, 2, 3], [4, 5, 6]],
          cycle_length=2,
          expected_shard_state=[
              {"exhausted": 0, "state": {"next_index": 1}},
              {"exhausted": 0, "state": {"next_index": 1}},
          ],
          expected_remaining=[2, 5, 3, 6],
      ),
      dict(
          testcase_name="cycle_length_less_than_num_datasets",
          ds_elements=[[1, 2, 3], [4, 5, 6], [7, 8, 9]],
          cycle_length=2,
          expected_shard_state=[
              {"exhausted": 0, "state": {"next_index": 1}},
              {"exhausted": 0, "state": {"next_index": 1}},
              {"exhausted": 0, "state": {"next_index": 0}},
          ],
          expected_remaining=[2, 5, 3, 6, 7, 8, 9],
      ),
  )
  def test_slice_state_management_checkpoints_correctly(
      self,
      ds_elements,
      cycle_length,
      expected_shard_state,
      expected_remaining,
  ):
    datasets = [
        dataset.MapDataset.source(elements).to_iter_dataset()
        for elements in ds_elements
    ]
    ds = self._create_dataset(datasets, cycle_length=cycle_length)
    ds = self._maybe_wrap_ds(ds)
    it = ds.__iter__()

    # Consume some elements to advance state.
    for _ in range(2):
      next(it)

    # Get the shard state.
    assert isinstance(it, dataset.SupportsSlicedStateManagement)
    shard_state = cast(
        dataset.SupportsSlicedStateManagement, it
    ).get_shard_states()
    self.assertEqual(shard_state, expected_shard_state)

    # Create a new iterator and restore state.
    it2 = ds.__iter__()
    assert isinstance(it2, dataset.SupportsSlicedStateManagement)
    cast(dataset.SupportsSlicedStateManagement, it2).set_shard_states(
        shard_state
    )

    # Verify it continues from the correct position.
    self.assertSequenceEqual(list(it2), expected_remaining)  # pyrefly: ignore[bad-argument-type]

  @parameterized.named_parameters(
      dict(
          testcase_name="cycle_length_equals_num_datasets",
          ds_elements=[[1, 2, 3], [4, 5, 6]],
          cycle_length=2,
          expected_shard_state=[
              {"exhausted": 0, "state": {"next_index": 1}},
              {"exhausted": 0, "state": {"next_index": 1}},
          ],
          expected_future_states={},
          expected_next_index_in_datasets=2,
          expected_iterators_in_use_indices=[0, 1],
          expected_iterators_in_use_states=[
              {"next_index": 1},
              {"next_index": 1},
          ],
      ),
      dict(
          testcase_name="cycle_length_less_than_num_datasets",
          ds_elements=[[1, 2, 3], [4, 5, 6], [7, 8, 9]],
          cycle_length=2,
          expected_shard_state=[
              {"exhausted": 0, "state": {"next_index": 1}},
              {"exhausted": 0, "state": {"next_index": 1}},
              {"exhausted": 0, "state": {"next_index": 0}},
          ],
          expected_future_states={2: {"next_index": 0}},
          expected_next_index_in_datasets=2,
          expected_iterators_in_use_indices=[0, 1],
          expected_iterators_in_use_states=[
              {"next_index": 1},
              {"next_index": 1},
          ],
      ),
  )
  def test_correct_interleave_state_after_setting_shards(
      self,
      ds_elements,
      cycle_length,
      expected_shard_state,
      expected_future_states,
      expected_next_index_in_datasets,
      expected_iterators_in_use_indices,
      expected_iterators_in_use_states,
  ):
    datasets = [
        dataset.MapDataset.source(elements).to_iter_dataset()
        for elements in ds_elements
    ]
    ds = self._create_dataset(datasets, cycle_length=cycle_length)
    ds = self._maybe_wrap_ds(ds)
    it = ds.__iter__()

    # Consume some elements to advance state.
    for _ in range(2):
      next(it)

    assert isinstance(it, dataset.SupportsSlicedStateManagement)
    shard_state = cast(
        dataset.SupportsSlicedStateManagement, it
    ).get_shard_states()
    self.assertEqual(shard_state, expected_shard_state)

    # Create a new iterator and restore state.
    it2 = ds.__iter__()
    assert isinstance(it2, dataset.SupportsSlicedStateManagement)
    cast(dataset.SupportsSlicedStateManagement, it2).set_shard_states(
        shard_state
    )

    # Check get_shard_states() returns the set shard states correctly.
    self.assertEqual(
        cast(dataset.SupportsSlicedStateManagement, it2).get_shard_states(),
        expected_shard_state,
    )

    # Check get_state() internal values.
    state = it2.get_state()  # pyrefly: ignore[missing-attribute]
    self.assertEqual(state["next_index_in_cycle"], 0)
    self.assertEqual(
        state["next_index_in_datasets"], expected_next_index_in_datasets
    )
    self.assertEqual(
        state["iterators_in_use_indices"], expected_iterators_in_use_indices
    )
    self.assertEqual(
        state["iterators_in_use_states"], expected_iterators_in_use_states
    )
    self.assertEqual(state["future_states"], expected_future_states)

  def test_setting_shard_state_with_exhausted_states(self):
    datasets_data = [[1], [2, 3], [4, 5]]
    datasets = [
        dataset.MapDataset.source(elements).to_iter_dataset()
        for elements in datasets_data
    ]
    ds = self._create_dataset(datasets, cycle_length=2)
    ds = self._maybe_wrap_ds(ds)
    it = ds.__iter__()

    shard_state = [
        {"exhausted": 1, "state": {"next_index": 1}},
        {"exhausted": 1, "state": {"next_index": 2}},
        {"exhausted": 0, "state": {"next_index": 0}},
    ]

    # Create a new iterator and restore state.
    assert isinstance(it, dataset.SupportsSlicedStateManagement)
    cast(dataset.SupportsSlicedStateManagement, it).set_shard_states(
        shard_state
    )

    # Check get_state() internal values.
    state = it.get_state()  # pyrefly: ignore[missing-attribute]
    self.assertEqual(state["next_index_in_cycle"], 0)
    self.assertEqual(state["next_index_in_datasets"], 3)
    self.assertEqual(state["iterators_in_use_indices"], [2, 0])
    self.assertEqual(
        state["iterators_in_use_states"],
        [{"next_index": 0}, {"next_index": 1}],
    )
    if isinstance(self, InterleaveIterDatasetTest):
      self.assertEqual(state["exhausted"], [0, 1])

  def test_options_propagated_with_interleaved_interleaves(self):
    ds = (
        dataset.MapDataset.range(0, 1500)
        .to_iter_dataset()
        .filter(lambda x: False)
    )
    interleave_ds = self._create_dataset([ds], cycle_length=1)
    interleave_ds_2 = self._create_dataset([interleave_ds], cycle_length=1)

    filter_options = base.DatasetOptions(filter_raise_threshold_ratio=0.1)
    ds_with_options = dataset.WithOptionsIterDataset(
        interleave_ds_2, filter_options
    )
    with self.assertRaisesRegex(ValueError, r"skipped 100\.00 %"):
      list(ds_with_options)

  def test_options_propagated_with_zipped_interleaves(self):
    no_filter_ds = dataset.MapDataset.range(
        1200, 1500
    ).to_iter_dataset()  # 300 elements

    filter_ds = (
        dataset.MapDataset.range(0, 1500)
        .to_iter_dataset()
        .filter(lambda x: x >= 1200)
    )
    interleave_ds1 = self._create_dataset([filter_ds], cycle_length=1)
    interleave_ds2 = self._create_dataset([no_filter_ds], cycle_length=1)
    zipped_ds = zip_dataset.ZipIterDataset([interleave_ds1, interleave_ds2])
    zipped_ds2 = zip_dataset.ZipIterDataset([interleave_ds2, interleave_ds1])

    filter_options = base.DatasetOptions(filter_raise_threshold_ratio=0.1)
    ds_with_options1 = dataset.WithOptionsIterDataset(zipped_ds, filter_options)
    ds_with_options2 = dataset.WithOptionsIterDataset(
        zipped_ds2, filter_options
    )

    with self.assertRaisesRegex(
        ValueError, r"FilterDatasetIterator.*skipped 100\.00 %"
    ):
      list(ds_with_options1)

    with self.assertRaisesRegex(
        ValueError, r"FilterDatasetIterator.*skipped 100\.00 %"
    ):
      list(ds_with_options2)

  @parameterized.named_parameters(
      dict(
          testcase_name="after_start_prefetch_then_next",
          trigger_before_set_state="start_prefetch",
          trigger_after_set_state="next",
      ),
      dict(
          testcase_name="after_next_then_next",
          trigger_before_set_state="next",
          trigger_after_set_state="next",
      ),
      dict(
          testcase_name="after_start_prefetch_then_start_prefetch",
          trigger_before_set_state="start_prefetch",
          trigger_after_set_state="start_prefetch",
      ),
  )
  def test_set_state_after_start_restarts_all_iterators(
      self, trigger_before_set_state, trigger_after_set_state
  ):
    num_iterators = 4
    restored_read = [threading.Event() for _ in range(num_iterators)]

    class StatefulReadRecordingIterator(dataset.DatasetIterator[int]):

      def __init__(self, index: int):
        super().__init__()
        self._index = index
        self._step = 0
        self._restored = False

      def __next__(self) -> int:
        if self._restored:
          restored_read[self._index].set()
        val = self._index + 10 * self._step
        self._step += 1
        return val

      def get_state(self):
        return {"step": self._step}

      def set_state(self, state):
        self._step = state["step"]
        self._restored = True

    class StatefulReadRecordingDataset(dataset.IterDataset[int]):

      def __init__(self, index: int):
        super().__init__()
        self._index = index

      def __iter__(self) -> dataset.DatasetIterator[int]:
        return StatefulReadRecordingIterator(self._index)

    ds = self._create_dataset(
        [StatefulReadRecordingDataset(i) for i in range(num_iterators)],
        cycle_length=num_iterators,
        num_make_iter_threads=num_iterators,
        make_iter_buffer_size=num_iterators,
    )
    ds = self._maybe_wrap_ds(ds)

    src_iter = ds.__iter__()
    self.addCleanup(src_iter.close)
    for _ in range(num_iterators):
      _ = next(src_iter)
    saved_state = src_iter.get_state()
    src_iter.close()

    ds_iter = ds.__iter__()
    self.addCleanup(ds_iter.close)
    if trigger_before_set_state == "start_prefetch":
      ds_iter.start_prefetch()
    else:
      for _ in range(num_iterators):
        _ = next(ds_iter)

    ds_iter.set_state(saved_state)

    if trigger_after_set_state == "next":
      self.assertEqual(next(ds_iter), 10)
    else:
      ds_iter.start_prefetch()

    for i, event in enumerate(restored_read):
      self.assertTrue(
          event.wait(timeout=10),
          msg=f"Iterator {i} did not start prefetching after set_state.",
      )


if __name__ == "__main__":
  absltest.main()
