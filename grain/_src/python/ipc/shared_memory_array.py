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
"""Shared memory array."""

from __future__ import annotations

import atexit
import dataclasses
import functools
import math
import mmap
from multiprocessing import pool
from multiprocessing import shared_memory
import os
import sys
import threading
from typing import Any, Callable, Iterable

from absl import logging
from grain._src.core import tree_lib
import numpy as np
import numpy.typing as npt


@dataclasses.dataclass(slots=True, frozen=True)
class SharedMemoryArrayMetadata:
  name: str
  shape: Iterable[int]
  dtype: npt.DTypeLike

  def close_and_unlink_shm(self) -> None:
    """Closes and unlinks the shared memory referred to by this instance."""
    shm = shared_memory.SharedMemory(self.name)
    shm.close()
    shm.unlink()


@dataclasses.dataclass(slots=True, frozen=True)
class AsyncDelSettings:
  """The settings in effect for asynchronous deletion of shared memory."""

  num_threads: int
  max_outstanding_requests: int


def _del_shm(shm: shared_memory.SharedMemory, unlink: bool) -> None:
  """Closes `shm` and, if `unlink`, unlinks it unless that was done at exit."""
  shm.close()
  if not unlink:
    return
  # The block stays in `_blocks_to_unlink` until it is unlinked, here or by
  # `_unlink_blocks_at_exit`: the one that removes it unlinks it. This call may
  # never happen: the pool for asynchronous deletion drops the deletions that
  # are still queued when it is terminated, which happens when the interpreter
  # exits. The removal and the unlink happen under `_unlink_lock`, so that
  # `_unlink_blocks_at_exit` waits for an unlink that is in progress in a thread
  # of that pool, whose daemon threads are not joined at exit.
  with _unlink_lock:
    is_registered = _blocks_to_unlink.pop(shm.name, None) is not None
    if is_registered or not _exiting:
      # Another array of the same block in this process, deleted at the same
      # time, may have unlinked it already.
      _unlink_if_exists(shm)


# The shared memory blocks that this process still has to unlink, by name: those
# of the live arrays that `SharedMemoryArray.unlink_on_del` was called on, and
# of the deleted ones whose deletion is still queued. `_unlink_blocks_at_exit`
# unlinks the blocks that are left when the interpreter exits:
# `SharedMemoryArray.__del__` cannot unlink them once the interpreter is
# finalizing, and the queued deletions are dropped.
_blocks_to_unlink: dict[str, shared_memory.SharedMemory] = {}
# Whether `_unlink_blocks_at_exit` was called.
_exiting = False
# Held while a block is removed from `_blocks_to_unlink` and unlinked, and while
# `_unlink_blocks_at_exit` runs. Reentrant, because a `SharedMemoryArray` can be
# garbage collected, and its block unlinked, in a thread that holds it.
_unlink_lock = threading.RLock()


def _unlink_if_exists(shm: shared_memory.SharedMemory) -> None:
  try:
    shm.unlink()
  except FileNotFoundError:
    pass  # Another owner of the block has already unlinked it.


@atexit.register
def _unlink_blocks_at_exit() -> None:
  """Unlinks the shared memory blocks that are still in `_blocks_to_unlink`.

  The blocks stay mapped, so the arrays remain valid until the process exits.
  """
  global _exiting
  # Waits for the unlinks that are in progress in other threads.
  with _unlink_lock:
    _exiting = True
    while _blocks_to_unlink:
      _, shm = _blocks_to_unlink.popitem()
      _unlink_if_exists(shm)


def _reset_after_fork_in_child() -> None:
  global _unlink_lock
  # A forked process must not unlink the blocks of its parent when it exits.
  _blocks_to_unlink.clear()
  # Another thread of the parent may have held the lock at the fork.
  _unlink_lock = threading.RLock()


if hasattr(os, "register_at_fork"):
  os.register_at_fork(after_in_child=_reset_after_fork_in_child)


class SharedMemoryArray(np.ndarray):
  """A NumPy array subclass which is backed by shared memory.

  This should be used in combination with Python multiprocessing.
  Compared with the normal NumPy ndarray it avoids expensive serialization
  when sending the array to another Python process (on the same machine).
  It also doesn't require a copy on the receiving side.

  The last processes using the array must call unlink_on_del()! Otherwise
  the memory will not be freed.
  """

  _lock: threading.Lock = threading.Lock()
  _del_thread_pool: pool.ThreadPool | None = None
  _outstanding_del_requests: threading.Semaphore | None = None
  _async_del_settings: AsyncDelSettings | None = None

  def __new__(
      cls,
      shape: Iterable[int],
      dtype: npt.DTypeLike = float,
  ):
    # See https://numpy.org/doc/stable/user/basics.subclassing.html
    size = math.prod(shape) * np.dtype(dtype).itemsize
    shm = shared_memory.SharedMemory(create=True, size=size)
    return cls.from_shared_memory(shm, shape, dtype)

  def __array_finalize__(self, obj):
    # This follows the `numpy.memmap` implementation
    if hasattr(obj, "shm") and np.may_share_memory(self, obj):
      self.shm = obj.shm
    else:
      self.shm = None
    self._unlink_on_del = getattr(obj, "_unlink_on_del", False)

  def __getitem__(self, index: Any) -> Any:
    # This follows the `numpy.memmap` implementation
    res = super().__getitem__(index)
    if isinstance(res, SharedMemoryArray) and res.shm is None:
      return res.view(np.ndarray)
    return res

  def __array_wrap__(self, obj, context=None, return_scalar=False):  # pylint: disable=unused-argument
    # This follows the `numpy.memmap` implementation
    if self is obj or type(self) is not type(self):
      return obj
    if return_scalar:
      return obj[()]
    return obj.view(np.ndarray)

  @classmethod
  def from_metadata(
      cls, metadata: SharedMemoryArrayMetadata
  ) -> SharedMemoryArray:
    shm = shared_memory.SharedMemory(metadata.name)
    return cls.from_shared_memory(shm, metadata.shape, metadata.dtype)

  @property
  def metadata(self) -> SharedMemoryArrayMetadata:
    shm = self.shm
    assert isinstance(shm, shared_memory.SharedMemory)
    return SharedMemoryArrayMetadata(
        name=shm.name, shape=self.shape, dtype=self.dtype
    )

  @classmethod
  def from_shared_memory(
      cls,
      shm: shared_memory.SharedMemory,
      shape: Any,
      dtype: npt.DTypeLike,
  ) -> SharedMemoryArray:
    obj = super().__new__(cls, shape, dtype, buffer=shm.buf)
    obj.shm = shm
    obj._unlink_on_del = False
    return obj

  def __reduce_ex__(self, protocol):
    # For out-of-band pickling we don't need a PickleBuffer because the
    # `SharedMemory` class automatically pickles itself using only its name
    return self.from_shared_memory, (self.shm, self.shape, self.dtype)

  @classmethod
  def enable_async_del(
      cls, num_threads: int = 1, max_outstanding_requests: int = 50
  ) -> None:
    """Enables asynchronous deletion of shared memory arrays.

    Args:
      num_threads: The number of threads to use for deletion.
      max_outstanding_requests: The maximum number of outstanding requests to
        close/unlink shared memory. A larger value may make the __del__ method
        faster, but it may also lead to OOM errors or hitting file descriptor
        limits, since `max_outstanding_requests` shared memory objects and their
        associated file descriptors may be buffered before deletion.

    The settings are process-wide and only the first call in a process takes
    effect. A later call with the same settings is a no-op. A later call with
    different settings logs a warning and leaves the settings in effect
    unchanged; use `async_del_settings` to read them.
    """
    requested = AsyncDelSettings(
        num_threads=num_threads,
        max_outstanding_requests=max(max_outstanding_requests, num_threads),
    )
    with SharedMemoryArray._lock:
      if SharedMemoryArray._del_thread_pool:
        in_effect = SharedMemoryArray._async_del_settings
        if in_effect is not None and requested != in_effect:
          logging.warning(
              "enable_async_del(num_threads=%d, max_outstanding_requests=%d) "
              "has no effect: asynchronous deletion is already enabled with "
              "num_threads=%d, max_outstanding_requests=%d, and only the "
              "first call in a process takes effect.",
              requested.num_threads,
              requested.max_outstanding_requests,
              in_effect.num_threads,
              in_effect.max_outstanding_requests,
          )
        return
      SharedMemoryArray._del_thread_pool = pool.ThreadPool(num_threads)
      SharedMemoryArray._outstanding_del_requests = threading.Semaphore(
          requested.max_outstanding_requests
      )
      SharedMemoryArray._async_del_settings = requested

  @classmethod
  def async_del_settings(cls) -> AsyncDelSettings | None:
    """Returns the async deletion settings in effect.

    Returns:
      The settings applied by the first `enable_async_del` call in this
      process, or None while deletion is synchronous (async deletion has not
      been enabled).
    """
    return cls._async_del_settings

  # For use in tests.
  @classmethod
  def _disable_async_del(cls) -> None:
    cls._del_thread_pool = None
    cls._outstanding_del_requests = None
    cls._async_del_settings = None

  # Mocked in tests, so be careful refactoring.
  @classmethod
  def close_shm_async(
      cls,
      shm: shared_memory.SharedMemory,
      unlink: bool,
  ) -> None:
    try:
      _del_shm(shm, unlink)
    finally:
      assert cls._outstanding_del_requests is not None
      cls._outstanding_del_requests.release()

  def unlink_on_del(self) -> None:
    """Mark this object responsible for unlinking the shared memory."""
    self._unlink_on_del = True
    shm = self.shm
    # As in `__del__`, only the array that owns the shared memory unlinks it.
    if shm is None or not isinstance(self.base, mmap.mmap):
      return
    with _unlink_lock:
      _blocks_to_unlink[shm.name] = shm
      if _exiting and _blocks_to_unlink.pop(shm.name, None) is not None:
        # `_unlink_blocks_at_exit` has already run, and `__del__` may not be
        # able to unlink the block anymore.
        _unlink_if_exists(shm)

  def __del__(
      self,
      # Bound when the method is defined: the globals of this module may already
      # be cleared when this is called.
      is_finalizing: Callable[[], bool] = sys.is_finalizing,
      module_globals: dict[str, Any] = globals(),
  ) -> None:
    if is_finalizing() or any(
        module_globals.get(name) is None
        for name in (
            "mmap",
            "shared_memory",
            "SharedMemoryArray",
            "_blocks_to_unlink",
            "_unlink_lock",
            "_del_shm",
        )
    ):
      # The interpreter is finalizing, or this module is torn down, e.g. with
      # its subinterpreter, which sets its globals to `None` in two passes:
      # the globals and modules that are needed to close the shared memory may
      # already be cleared. At interpreter exit, `_unlink_blocks_at_exit` has
      # unlinked the shared memory, and it is unmapped when the process exits.
      return
    # Ensure that this array is not a view before closing shared memory
    if not isinstance(self.base, mmap.mmap):
      return
    thread_pool = SharedMemoryArray._del_thread_pool
    outstanding_del_requests = SharedMemoryArray._outstanding_del_requests
    shm = self.shm
    assert isinstance(shm, shared_memory.SharedMemory)
    # The block is not unlinked again if `_unlink_blocks_at_exit` did it.
    # `_del_shm` removes it from `_blocks_to_unlink` only if it unlinks it, so
    # another array of the same block in this process, which does not own it,
    # leaves it registered.
    is_registered = shm.name in _blocks_to_unlink
    unlink = self._unlink_on_del and (is_registered or not _exiting)
    # Once the interpreter exits, the deletion runs here: the pool may already
    # be stopped by its exit finalizer, which leaves it in the `RUN` state, so
    # it would accept the deletion and never run it.
    if thread_pool and not _exiting:
      assert outstanding_del_requests is not None
      # We use a semaphore to make sure that we don't accumulate too many
      # requests to close/unlink shared memory, which could lead to OOM errors.
      if outstanding_del_requests.acquire(blocking=False):
        try:
          thread_pool.apply_async(
              SharedMemoryArray.close_shm_async, args=(shm, unlink)
          )
          return
        except ValueError:
          # The pool does not run anymore: it is terminated when the interpreter
          # exits.
          outstanding_del_requests.release()
    _del_shm(shm, unlink=unlink)


def _copy_leaf_to_shm(leaf: Any, min_size: int = 0) -> Any:
  """Copies `leaf` to shared memory if it's a big enough numpy array."""
  if isinstance(leaf, SharedMemoryArray):
    return leaf.metadata
  if (
      not isinstance(leaf, np.ndarray)
      or leaf.dtype.hasobject
      or not leaf.flags.c_contiguous
      or math.prod(leaf.shape) == 0
      or leaf.nbytes < min_size
  ):
    return leaf

  shared_memory_arr = SharedMemoryArray(leaf.shape, leaf.dtype)
  np.copyto(shared_memory_arr, leaf, casting="no")
  return shared_memory_arr.metadata


def copy_to_shm(struct: Any, min_size: int = 0) -> Any:
  """Copies leaf ndarrays of the structure to shared memory."""
  return tree_lib.map_structure(
      functools.partial(_copy_leaf_to_shm, min_size=min_size), struct
  )


def _open_leaf_from_shm(leaf: Any) -> Any:
  """Recovers `leaf` from shared memory if it's a numpy array metadata."""
  if isinstance(leaf, SharedMemoryArrayMetadata):
    leaf = SharedMemoryArray.from_metadata(leaf)
    leaf.unlink_on_del()
  return leaf


def open_from_shm(struct: Any) -> Any:
  """Recovers leaf ndarrays of the structure from shared memory."""
  return tree_lib.map_structure(_open_leaf_from_shm, struct)


def _unlink_shm_if_metadata(obj: Any) -> None:
  if isinstance(obj, SharedMemoryArrayMetadata):
    obj.close_and_unlink_shm()


def unlink_shm(struct: Any) -> None:
  tree_lib.map_structure(_unlink_shm_if_metadata, struct)
