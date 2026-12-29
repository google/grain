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
"""Tests for shared memory array."""

from multiprocessing import shared_memory
import os
import platform
import signal
import threading
import time
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import multiprocessing
from grain._src.python import operations
from grain._src.python import record
from grain._src.python.ipc import shared_memory_array
import jax
import numpy as np

SharedMemoryArray = shared_memory_array.SharedMemoryArray
SharedMemoryArrayMetadata = shared_memory_array.SharedMemoryArrayMetadata
copy_to_shm = shared_memory_array.copy_to_shm
open_from_shm = shared_memory_array.open_from_shm
unlink_shm = shared_memory_array.unlink_shm
BatchOperation = operations.BatchOperation


def _create_and_delete_shm() -> SharedMemoryArrayMetadata:
  data = np.array([[1, 2], [3, 4]], dtype=np.int32)
  shm_array = SharedMemoryArray(data.shape, data.dtype)
  shm_array.unlink_on_del()
  metadata = shm_array.metadata
  return metadata


def _wait_for_deletion(metadata: SharedMemoryArrayMetadata) -> None:
  while True:
    try:
      _ = shared_memory.SharedMemory(name=metadata.name, create=False)
      time.sleep(0.1)
    except FileNotFoundError:
      break


@absltest.skipIf(platform.system() == "Windows", "Timeouts on Windows.")
class SharedMemoryArrayTest(parameterized.TestCase):

  @parameterized.parameters([
      "numpy",
      "jax",
  ])
  def test_batch_dict_of_data_with_shared_memory(self, mode):
    data = [[1, 2], [3, 4]]
    if mode == "numpy":
      data = list(map(lambda x: np.array(x, dtype=np.int32), data))
    else:
      data = list(map(jax.numpy.array, data))

    input_data = iter([
        record.Record(
            record.RecordMetadata(index=idx, record_key=idx + 1),
            {"a": item},
        )
        for idx, item in enumerate(data)
    ])

    batch_operation = BatchOperation(batch_size=2)
    batch_operation._enable_shared_memory()
    expected_output_data = [
        record.Record(
            record.RecordMetadata(index=1, record_key=None),
            {"a": SharedMemoryArray((2, 2), np.int32)},
        )
    ]
    expected_record = expected_output_data[0]
    actual_output_data = list(batch_operation(input_data))
    self.assertLen(actual_output_data, len(expected_output_data))
    actual_record = actual_output_data[0]
    # SharedMemory name is determined by OS and not known in advance. Thus
    # checking for values of individual fields.
    self.assertEqual(actual_record.metadata, expected_record.metadata)
    self.assertIsInstance(actual_record.data, dict)
    self.assertEqual(actual_record.data.keys(), {"a"})
    shm_metadata = actual_record.data["a"]
    self.assertIsInstance(shm_metadata, SharedMemoryArrayMetadata)
    self.assertEqual(shm_metadata.shape, (2, 2))
    self.assertEqual(shm_metadata.dtype, np.int32)
    # Clean up the allocated shared memory block and make sure it no longer
    # exists.
    shm_metadata.close_and_unlink_shm()
    with self.assertRaises(FileNotFoundError):
      _ = shared_memory.SharedMemory(name=shm_metadata.name, create=False)

  def test_async_unlink_limit(self):
    SharedMemoryArray._disable_async_del()
    SharedMemoryArray.enable_async_del(max_outstanding_requests=1)
    event = threading.Event()
    original_close_shm_async = SharedMemoryArray.close_shm_async

    def _wait_for_event(shm, unlink_on_del):
      event.wait(timeout=60)
      original_close_shm_async(shm, unlink_on_del)

    with mock.patch.object(
        SharedMemoryArray, "close_shm_async", side_effect=_wait_for_event
    ):
      metadata = _create_and_delete_shm()
      time.sleep(1)
      # This should succeed, since the unlink request is async and we haven't
      # yet allowed it to progress past the event.
      _ = shared_memory.SharedMemory(name=metadata.name, create=False)

      # All outstanding requests in use, so this should delete the shared memory
      # right away.
      metadata_2 = _create_and_delete_shm()
      with self.assertRaises(FileNotFoundError):
        _ = shared_memory.SharedMemory(name=metadata_2.name, create=False)

      event.set()
      _wait_for_deletion(metadata)

  def test_del_no_pool(self):
    SharedMemoryArray._disable_async_del()
    # Tests deletion of SharedMemory resource when enable_async_del is not
    # called.
    data = np.array([[1, 2], [3, 4]], dtype=np.int32)
    shm_array = SharedMemoryArray(data.shape, data.dtype)
    shm_array.unlink_on_del()
    metadata = shm_array.metadata
    del shm_array
    with self.assertRaises(FileNotFoundError):
      _ = shared_memory.SharedMemory(name=metadata.name, create=False)

  def test_del_many_async(self):
    SharedMemoryArray._disable_async_del()
    SharedMemoryArray.enable_async_del(
        num_threads=4, max_outstanding_requests=20
    )
    shm_metadatas = [_create_and_delete_shm() for _ in range(50)]
    for metadata in shm_metadatas:
      _wait_for_deletion(metadata)

  def test_del_many_async_reuse_pool(self):
    max_outstanding_requests = 20
    SharedMemoryArray._disable_async_del()
    SharedMemoryArray.enable_async_del(
        num_threads=4, max_outstanding_requests=max_outstanding_requests
    )
    original_close_shm_async = SharedMemoryArray.close_shm_async

    def my_close_shm_async(shm, unlink_on_del):
      original_close_shm_async(shm, unlink_on_del)

    with mock.patch.object(
        SharedMemoryArray, "close_shm_async", side_effect=my_close_shm_async
    ) as mock_close_shm_async:
      with self.subTest("first_round_of_requests"):
        shm_metadatas = [
            _create_and_delete_shm() for _ in range(max_outstanding_requests)
        ]
        for metadata in shm_metadatas:
          _wait_for_deletion(metadata)
        self.assertEqual(
            max_outstanding_requests, mock_close_shm_async.call_count
        )
      with self.subTest("second_round_of_requests"):
        # Do it again to make sure the pool is reused.
        shm_metadatas = [
            _create_and_delete_shm() for _ in range(max_outstanding_requests)
        ]
        for metadata in shm_metadatas:
          _wait_for_deletion(metadata)
        self.assertEqual(
            2 * max_outstanding_requests, mock_close_shm_async.call_count
        )

  def test_failed_async_del_releases_its_slot(self):
    SharedMemoryArray._disable_async_del()
    SharedMemoryArray.enable_async_del(max_outstanding_requests=1)
    self.addCleanup(SharedMemoryArray._disable_async_del)
    outstanding_del_requests = SharedMemoryArray._outstanding_del_requests
    assert outstanding_del_requests is not None
    # `__del__` takes a slot before it schedules the deletion.
    self.assertTrue(outstanding_del_requests.acquire(blocking=False))
    shm = mock.create_autospec(shared_memory.SharedMemory, instance=True)

    with mock.patch.object(
        shared_memory_array, "_del_shm", side_effect=RuntimeError("del failed")
    ):
      with self.assertRaisesRegex(RuntimeError, "del failed"):
        SharedMemoryArray.close_shm_async(shm, unlink=True)

    self.assertTrue(outstanding_del_requests.acquire(blocking=False))

  def test_async_del_settings_none_until_enabled(self):
    SharedMemoryArray._disable_async_del()
    self.assertIsNone(SharedMemoryArray.async_del_settings())

  def test_async_del_settings_first_enable(self):
    SharedMemoryArray._disable_async_del()
    self.addCleanup(SharedMemoryArray._disable_async_del)
    SharedMemoryArray.enable_async_del(
        num_threads=2, max_outstanding_requests=8
    )
    self.assertEqual(
        SharedMemoryArray.async_del_settings(),
        shared_memory_array.AsyncDelSettings(
            num_threads=2, max_outstanding_requests=8
        ),
    )

  def test_async_del_settings_records_bound_raised_to_num_threads(self):
    SharedMemoryArray._disable_async_del()
    self.addCleanup(SharedMemoryArray._disable_async_del)
    # The bound in effect is raised to at least num_threads; the recorded
    # settings are the ones actually applied.
    SharedMemoryArray.enable_async_del(
        num_threads=4, max_outstanding_requests=2
    )
    self.assertEqual(
        SharedMemoryArray.async_del_settings(),
        shared_memory_array.AsyncDelSettings(
            num_threads=4, max_outstanding_requests=4
        ),
    )

  def test_async_del_reenable_same_settings_is_quiet_noop(self):
    SharedMemoryArray._disable_async_del()
    self.addCleanup(SharedMemoryArray._disable_async_del)
    SharedMemoryArray.enable_async_del(
        num_threads=2, max_outstanding_requests=8
    )
    with self.assertNoLogs(level="WARNING"):
      SharedMemoryArray.enable_async_del(
          num_threads=2, max_outstanding_requests=8
      )
    self.assertEqual(
        SharedMemoryArray.async_del_settings(),
        shared_memory_array.AsyncDelSettings(
            num_threads=2, max_outstanding_requests=8
        ),
    )

  def test_async_del_reenable_conflicting_settings_warns_and_keeps_first(self):
    SharedMemoryArray._disable_async_del()
    self.addCleanup(SharedMemoryArray._disable_async_del)
    SharedMemoryArray.enable_async_del(max_outstanding_requests=8)
    with self.assertLogs(level="WARNING") as logs:
      SharedMemoryArray.enable_async_del(max_outstanding_requests=200)
    self.assertTrue(
        any(
            "max_outstanding_requests=200" in line
            and "max_outstanding_requests=8" in line
            for line in logs.output
        ),
        logs.output,
    )
    # The first call still wins.
    self.assertEqual(
        SharedMemoryArray.async_del_settings(),
        shared_memory_array.AsyncDelSettings(
            num_threads=1, max_outstanding_requests=8
        ),
    )

  def test_async_del_settings_cleared_on_disable(self):
    SharedMemoryArray._disable_async_del()
    SharedMemoryArray.enable_async_del(max_outstanding_requests=8)
    self.assertIsNotNone(SharedMemoryArray.async_del_settings())
    SharedMemoryArray._disable_async_del()
    self.assertIsNone(SharedMemoryArray.async_del_settings())

  def test_copy_and_open_shm_single_array(self):
    arr = np.arange(10).astype(np.int32)
    shm_struct = copy_to_shm(arr)
    self.assertIsInstance(shm_struct, SharedMemoryArrayMetadata)
    opened_struct = open_from_shm(shm_struct)
    self.assertIsInstance(opened_struct, SharedMemoryArray)
    np.testing.assert_array_equal(opened_struct, arr)
    self.assertTrue(opened_struct._unlink_on_del)

  def test_copy_and_open_shm_nested_structure(self):
    arr = np.arange(10).astype(np.int32)
    arr2 = np.arange(5).astype(np.int32)
    struct = {"a": arr, "b": [arr2, arr], "c": 123}
    shm_struct = copy_to_shm(struct)
    self.assertIsInstance(shm_struct["a"], SharedMemoryArrayMetadata)
    self.assertIsInstance(shm_struct["b"][0], SharedMemoryArrayMetadata)
    self.assertIsInstance(shm_struct["b"][1], SharedMemoryArrayMetadata)
    self.assertEqual(shm_struct["c"], 123)

    opened_struct = open_from_shm(shm_struct)
    self.assertIsInstance(opened_struct["a"], SharedMemoryArray)
    np.testing.assert_array_equal(opened_struct["a"], arr)
    self.assertTrue(opened_struct["a"]._unlink_on_del)
    self.assertIsInstance(opened_struct["b"][0], SharedMemoryArray)
    np.testing.assert_array_equal(opened_struct["b"][0], arr2)
    self.assertTrue(opened_struct["b"][0]._unlink_on_del)
    self.assertIsInstance(opened_struct["b"][1], SharedMemoryArray)
    np.testing.assert_array_equal(opened_struct["b"][1], arr)
    self.assertTrue(opened_struct["b"][1]._unlink_on_del)
    self.assertEqual(opened_struct["c"], 123)

  def test_copy_and_open_shm_min_size(self):
    arr = np.arange(10).astype(np.int32)  # 40 bytes
    shm_struct = copy_to_shm(arr, min_size=100)
    self.assertIsInstance(shm_struct, np.ndarray)
    np.testing.assert_array_equal(shm_struct, arr)
    shm_struct = copy_to_shm(arr, min_size=10)
    self.assertIsInstance(shm_struct, SharedMemoryArrayMetadata)
    opened_struct = open_from_shm(shm_struct)
    self.assertIsInstance(opened_struct, SharedMemoryArray)
    np.testing.assert_array_equal(opened_struct, arr)
    self.assertTrue(opened_struct._unlink_on_del)

  def test_unlink_shm(self):
    arr = np.arange(10).astype(np.int32)
    arr2 = np.arange(5).astype(np.int32)
    struct = {"a": arr, "b": [arr2, arr], "c": 123}
    shm_struct = copy_to_shm(struct)
    names = [
        shm_struct["a"].name,
        shm_struct["b"][0].name,
        shm_struct["b"][1].name,
    ]
    # Check that SHMs exist.
    for name in names:
      self.assertIsNotNone(shared_memory.SharedMemory(name=name, create=False))

    unlink_shm(shm_struct)

    for name in names:
      with self.assertRaises(FileNotFoundError):
        shared_memory.SharedMemory(name=name, create=False)

  def test_unlink_blocks_at_exit_unlinks_blocks_of_live_arrays(self):
    SharedMemoryArray._disable_async_del()
    shm_arr = SharedMemoryArray((4,), np.int32)
    shm_arr[:] = 1
    shm_arr.unlink_on_del()
    name = shm_arr.metadata.name
    other_arr = SharedMemoryArray((4,), np.int32)
    other_arr.unlink_on_del()
    other_name = other_arr.metadata.name
    # The block of an array that is deleted before the exit is not unlinked a
    # second time.
    del other_arr

    with (
        mock.patch.object(shared_memory_array, "_exiting", False),
        mock.patch.object(
            shared_memory_array,
            "_del_shm",
            wraps=shared_memory_array._del_shm,
        ) as del_shm,
        mock.patch.object(
            shared_memory_array,
            "_unlink_if_exists",
            wraps=shared_memory_array._unlink_if_exists,
        ) as unlink_if_exists,
    ):
      shared_memory_array._unlink_blocks_at_exit()

      for unlinked_name in (name, other_name):
        with self.assertRaises(FileNotFoundError):
          shared_memory.SharedMemory(name=unlinked_name, create=False)
      # Only the block of the live array is unlinked at exit.
      self.assertEqual(
          [c.args[0].name for c in unlink_if_exists.call_args_list], [name]
      )
      # The array remains valid, and deleting it only closes the block.
      np.testing.assert_array_equal(shm_arr, [1, 1, 1, 1])
      del shm_arr
      del_shm.assert_called_once_with(mock.ANY, unlink=False)
      unlink_if_exists.assert_called_once()

  def test_unlink_on_del_after_exit_unlinks_block(self):
    SharedMemoryArray._disable_async_del()
    shm_arr = SharedMemoryArray((4,), np.int32)
    name = shm_arr.metadata.name

    with (
        mock.patch.object(shared_memory_array, "_exiting", True),
        mock.patch.object(
            shared_memory_array,
            "_del_shm",
            wraps=shared_memory_array._del_shm,
        ) as del_shm,
    ):
      shm_arr.unlink_on_del()

      with self.assertRaises(FileNotFoundError):
        shared_memory.SharedMemory(name=name, create=False)
      del shm_arr
      del_shm.assert_called_once_with(mock.ANY, unlink=False)

  def test_del_of_non_owning_array_keeps_block_registered(self):
    SharedMemoryArray._disable_async_del()
    owner = SharedMemoryArray((4,), np.int32)
    owner.unlink_on_del()
    name = owner.metadata.name
    # Another array of the same block, which does not unlink it.
    other = SharedMemoryArray.from_metadata(owner.metadata)

    del other

    with mock.patch.object(shared_memory_array, "_exiting", False):
      shared_memory_array._unlink_blocks_at_exit()
      with self.assertRaises(FileNotFoundError):
        shared_memory.SharedMemory(name=name, create=False)
      del owner

  def test_unlink_blocks_at_exit_waits_for_unlink_in_progress(self):
    # A block whose deletion is unlinking it in a thread of the deletion pool,
    # whose daemon threads are not joined at exit.
    shm = shared_memory.SharedMemory(create=True, size=16)
    name = shm.name
    unlink_started = threading.Event()
    release_unlink = threading.Event()
    self.addCleanup(release_unlink.set)
    unlink_if_exists = shared_memory_array._unlink_if_exists

    def slow_unlink(block):
      unlink_started.set()
      release_unlink.wait(timeout=60)
      unlink_if_exists(block)

    with (
        mock.patch.object(shared_memory_array, "_exiting", False),
        mock.patch.dict(shared_memory_array._blocks_to_unlink, {name: shm}),
        mock.patch.object(
            shared_memory_array, "_unlink_if_exists", side_effect=slow_unlink
        ),
    ):
      deleter = threading.Thread(
          target=shared_memory_array._del_shm, args=(shm, True)
      )
      deleter.start()
      self.assertTrue(unlink_started.wait(timeout=60))
      # As when the interpreter exits while the unlink is in progress.
      at_exit = threading.Thread(
          target=shared_memory_array._unlink_blocks_at_exit
      )
      at_exit.start()

      at_exit.join(timeout=0.5)
      self.assertTrue(at_exit.is_alive())  # Waits for the unlink.
      release_unlink.set()
      deleter.join(timeout=60)
      at_exit.join(timeout=60)

      self.assertFalse(at_exit.is_alive())
      self.assertEmpty(shared_memory_array._blocks_to_unlink)
    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(name=name, create=False)

  @absltest.skipUnless(
      hasattr(os, "register_at_fork"), "Needs `os.register_at_fork`."
  )
  def test_forked_child_does_not_unlink_blocks_of_parent_at_exit(self):
    SharedMemoryArray._disable_async_del()
    shm_arr = SharedMemoryArray((4,), np.int32)
    shm_arr.unlink_on_del()
    name = shm_arr.metadata.name
    self.assertIn(name, shared_memory_array._blocks_to_unlink)

    # This process has threads, so the child only does what cannot block on a
    # lock that another thread held at the fork: it checks that it has no
    # blocks to unlink at exit and that it can take `_unlink_lock`, which this
    # thread holds at the fork, and exits without running exit handlers.
    with (
        shared_memory_array._unlink_lock,
        warnings.catch_warnings(),
    ):
      warnings.simplefilter("ignore", DeprecationWarning)  # Fork with threads.
      pid = os.fork()
    if pid == 0:
      try:
        if shared_memory_array._blocks_to_unlink:
          exit_code = 1
        elif not shared_memory_array._unlink_lock.acquire(blocking=False):
          exit_code = 3
        else:
          exit_code = 0
      except BaseException:  # pylint: disable=broad-exception-caught
        exit_code = 2
      os._exit(exit_code)
    deadline = time.monotonic() + 60
    exited_pid, status = os.waitpid(pid, os.WNOHANG)
    while exited_pid == 0 and time.monotonic() < deadline:
      time.sleep(0.01)
      exited_pid, status = os.waitpid(pid, os.WNOHANG)
    if exited_pid == 0:
      os.kill(pid, signal.SIGKILL)
      os.waitpid(pid, 0)
      self.fail("The forked child did not exit.")

    self.assertEqual(os.waitstatus_to_exitcode(status), 0)
    shared_memory.SharedMemory(name=name, create=False).close()
    del shm_arr
    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(name=name, create=False)

  @parameterized.parameters(
      # The module sets its globals to `None` in two passes: those that start
      # with an underscore, then the others.
      "_del_shm",
      "_unlink_lock",
      "mmap",
      "SharedMemoryArray",
  )
  def test_del_does_nothing_when_module_is_torn_down(self, cleared_name):
    SharedMemoryArray._disable_async_del()
    shm_arr = SharedMemoryArray((4,), np.int32)
    shm_arr.unlink_on_del()
    name = shm_arr.metadata.name
    module_globals = dict(vars(shared_memory_array))
    module_globals[cleared_name] = None

    with mock.patch.object(shared_memory_array, "_del_shm") as del_shm:
      shm_arr.__del__(module_globals=module_globals)
      del_shm.assert_not_called()

    shared_memory.SharedMemory(name=name, create=False).close()
    del shm_arr
    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(name=name, create=False)

  def test_del_does_nothing_when_interpreter_is_finalizing(self):
    SharedMemoryArray._disable_async_del()
    shm_arr = SharedMemoryArray((4,), np.int32)
    shm_arr.unlink_on_del()
    name = shm_arr.metadata.name

    with mock.patch.object(shared_memory_array, "_del_shm") as del_shm:
      shm_arr.__del__(is_finalizing=lambda: True)
      del_shm.assert_not_called()

    self.assertIsNotNone(shared_memory.SharedMemory(name=name, create=False))
    del shm_arr
    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(name=name, create=False)

  def test_del_closes_block_when_async_pool_is_terminated(self):
    SharedMemoryArray._disable_async_del()
    SharedMemoryArray.enable_async_del(num_threads=1)
    self.addCleanup(SharedMemoryArray._disable_async_del)
    assert SharedMemoryArray._del_thread_pool is not None
    # The pool rejects the deletion, which then runs in `__del__`.
    SharedMemoryArray._del_thread_pool.terminate()
    shm_arr = SharedMemoryArray((4,), np.int32)
    shm_arr.unlink_on_del()
    name = shm_arr.metadata.name

    del shm_arr

    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(name=name, create=False)

  def test_del_closes_block_after_exit_finalizer_of_async_pool(self):
    SharedMemoryArray._disable_async_del()
    SharedMemoryArray.enable_async_del(num_threads=1)
    self.addCleanup(SharedMemoryArray._disable_async_del)
    del_pool = SharedMemoryArray._del_thread_pool
    assert del_pool is not None
    shm_arr = SharedMemoryArray((4,), np.int32)
    shm_arr.unlink_on_del()
    name = shm_arr.metadata.name

    with mock.patch.object(shared_memory_array, "_exiting", False):
      # As when the interpreter exits: `_unlink_blocks_at_exit` runs, then the
      # exit finalizer of the pool stops it without leaving the `RUN` state,
      # so the pool would accept the deletion and never run it.
      shared_memory_array._unlink_blocks_at_exit()
      del_pool._terminate()  # pylint: disable=protected-access  # pyrefly: ignore[missing-attribute]

      with mock.patch.object(
          shared_memory_array, "_del_shm", wraps=shared_memory_array._del_shm
      ) as del_shm:
        del shm_arr
        del_shm.assert_called_once_with(mock.ANY, unlink=False)

    with self.assertRaises(FileNotFoundError):
      shared_memory.SharedMemory(name=name, create=False)

  @parameterized.named_parameters(
      # The pool drops the queued deletion when it is terminated.
      ("pool_is_terminated", True),
      # The queued deletion still runs.
      ("pool_is_closed", False),
  )
  def test_exit_unlinks_block_of_queued_async_deletion(self, terminate_pool):
    SharedMemoryArray._disable_async_del()
    SharedMemoryArray.enable_async_del(num_threads=1)
    self.addCleanup(SharedMemoryArray._disable_async_del)
    del_pool = SharedMemoryArray._del_thread_pool
    assert del_pool is not None
    # Keeps the only thread of the pool busy, so that the deletion stays queued.
    thread_is_busy = threading.Event()
    release_thread = threading.Event()
    self.addCleanup(release_thread.set)

    def occupy_thread():
      thread_is_busy.set()
      release_thread.wait(timeout=60)

    del_pool.apply_async(occupy_thread)
    self.assertTrue(thread_is_busy.wait(timeout=60))
    errors: list[Exception] = []
    close_shm_async = SharedMemoryArray.close_shm_async

    def record_error(shm, unlink):
      try:
        close_shm_async(shm, unlink)
      except Exception as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    with (
        mock.patch.object(shared_memory_array, "_exiting", False),
        mock.patch.object(
            SharedMemoryArray, "close_shm_async", side_effect=record_error
        ),
        mock.patch.object(
            shared_memory_array,
            "_unlink_if_exists",
            wraps=shared_memory_array._unlink_if_exists,
        ) as unlink_if_exists,
    ):
      metadata = _create_and_delete_shm()

      # As when the interpreter exits.
      shared_memory_array._unlink_blocks_at_exit()
      if terminate_pool:
        del_pool.terminate()
      else:
        del_pool.close()
      release_thread.set()
      del_pool.join()

      with self.assertRaises(FileNotFoundError):
        shared_memory.SharedMemory(name=metadata.name, create=False)
      # A deletion that still runs does not unlink the block a second time.
      self.assertEmpty(errors)
      self.assertEqual(
          [c.args[0].name for c in unlink_if_exists.call_args_list],
          [metadata.name],
      )

  def test_advanced_indexing_returns_numpy_array(self):
    shm_arr = SharedMemoryArray((10, 2), np.int32)
    shm_arr.unlink_on_del()
    # Slicing returns a view backed by shared memory:
    sliced = shm_arr[0:2]
    self.assertIsInstance(sliced, SharedMemoryArray)
    self.assertIsNotNone(sliced.shm)

    # Advanced indexing returns a regular NumPy array:
    advanced = shm_arr[[0, 2]]
    self.assertNotIsInstance(advanced, SharedMemoryArray)
    self.assertIsInstance(advanced, np.ndarray)


if __name__ == "__main__":
  absltest.main()
