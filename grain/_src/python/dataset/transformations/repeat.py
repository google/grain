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
"""Implements repeat transformation."""
import sys
from typing import Any, Optional, Sequence, TypeVar

from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats
from grain._src.python.dataset.transformations import interleave
from grain._src.python.dataset.transformations import process_prefetch

T = TypeVar("T")


class RepeatMapDataset(dataset.MapDataset[T]):
  """Repeats the underlying dataset for `num_epochs`.

  This effectively just changes the length, which indicates the size of a single
  epoch, of the dataset. This makes it easier to iterate for a fixed number
  of steps.

  This will be invoked inside `MapDataset.repeat()` so that end-users will not
  need to use it directly.
  """

  _MUTATES_ELEMENT_SPEC = False

  def __init__(
      self,
      parent: dataset.MapDataset[T],
      num_epochs: Optional[int] = None,
      *,
      reseed_each_epoch: bool = True,
  ):
    super().__init__(parent)
    if num_epochs is not None and num_epochs <= 0:
      raise ValueError(f"num_epochs must be positive, but got {num_epochs}.")
    if len(parent) >= sys.maxsize:
      raise ValueError(
          f"Repeating already infinite dataset {parent} does nothing."
      )
    self._num_epochs = num_epochs
    self._update_length()
    self._reseed_each_epoch = reseed_each_epoch

  def _update_length(self) -> None:
    self._parent_length = len(self._parent)
    if self._num_epochs is None:
      if self._parent_length == 0:  # pylint: disable=g-explicit-length-test
        self._length: int = 0
      else:
        self._length: int = sys.maxsize
    else:
      self._length = self._num_epochs * self._parent_length

  def set_slice(self, sl: slice, sequential_slice: bool = False) -> None:
    dataset.set_slice(self._parent, sl, sequential_slice)
    self._update_length()

  def __len__(self) -> int:
    return self._length

  def __str__(self) -> str:
    return f"RepeatMapDataset(num_epochs={self._num_epochs})"

  def _getitems(self, indices: Sequence[int]):
    if not self._reseed_each_epoch:
      indices = [index % self._parent_length for index in indices]
    return self._stats.record_output_spec_for_batch(self._parent._getitems(indices))  # pylint: disable=protected-access

  def __getitem__(self, index):
    if isinstance(index, slice):
      return self.slice(index)
    if not self._reseed_each_epoch:
      # Use elements from the first epoch.
      index = index % self._parent_length
    return self._stats.record_output_spec(self._parent[index])

  @property
  def _element_spec(self) -> Any:
    return dataset.get_element_spec(self._parent)


class _RepeatDatasetIterator(dataset.DatasetIterator[T]):
  """Iterator that repeats elements from parent iterator."""

  _MUTATES_ELEMENT_SPEC = False

  def __init__(
      self,
      parent: dataset.DatasetIterator[T],
      num_epochs: int | None,
  ):
    super().__init__(parent)
    self._num_epochs = num_epochs
    self._epoch = 0
    self._parent_starting_state = None

  def _ensure_keep_alive_flags(self):
    # Check for ProcessPrefetchDatasetIterator and InterleaveDatasetIterator and
    # ensure processes/iterators are not reset on StopIteration. This is needed
    # to avoid recreating the worker processes on each epoch.
    to_visit = [self]
    while to_visit:
      node = to_visit.pop(0)
      if isinstance(node, process_prefetch.ProcessPrefetchDatasetIterator):
        node.set_keep_workers_after_stop_iteration(True)
      if isinstance(node, interleave.InterleaveDatasetIterator):
        node.set_keep_iterators_after_stop_iteration(True)
        to_visit.extend(n for n in node._iterators_in_use if n is not None)  # pylint: disable=protected-access  # pyrefly: ignore[bad-argument-type]
      to_visit.extend(n for n in node._parents)  # pylint: disable=protected-access  # pyrefly: ignore[bad-argument-type]

  @stats.record_next_duration_if_output
  def __next__(self):
    timer = stats.Timer()
    if self._epoch == self._num_epochs:
      raise StopIteration
    if self._parent_starting_state is None:
      self._parent_starting_state = self._parent.get_state()
      self._ensure_keep_alive_flags()
    restarted_from_beginning = False
    while True:
      try:
        elem = next(self._parent)
        with self._stats.record_self_time(offset_ns=timer.value()):
          return self._stats.record_output_spec(elem)
      except StopIteration as exc:
        with timer:
          if restarted_from_beginning:
            raise StopIteration from exc
          self._epoch += 1
          if self._num_epochs is not None and self._epoch == self._num_epochs:
            raise StopIteration from exc
          self._parent.set_state(self._parent_starting_state)
          restarted_from_beginning = True

  def get_state(self):
    return {"parent": self._parent.get_state(), "epoch": self._epoch}

  def set_state(self, state):
    if self._parent_starting_state is None:
      self._parent_starting_state = self._parent.get_state()
      self._ensure_keep_alive_flags()
    self._epoch = state["epoch"]
    self._parent.set_state(state["parent"])

  def __str__(self) -> str:
    return f"_RepeatDatasetIterator(num_epochs={self._num_epochs})"


class RepeatIterDataset(dataset.IterDataset[T]):
  """Repeats the underlying dataset for num_epochs.

  If num_epochs is None, repeats indefinitely.
  Note that unlike RepeatMapDataset, RepeatIterDataset does not support
  re-seeding for each epoch. Each epoch will be identical.

  Example:
    Repeat an iterable dataset for a fixed number of epochs::

      import grain

      # Build a small parent pipeline with 3 elements.
      parent_ds = grain.MapDataset.range(9).batch(3).to_iter_dataset()

      print(list(parent_ds))
      # [array([0, 1, 2]), array([3, 4, 5]), array([6, 7, 8])]

      # Repeat the dataset for exactly 2 epochs.
      repeated_ds = grain.experimental.RepeatIterDataset(
          parent_ds,
          num_epochs=2,
      )
      print(list(repeated_ds))
      # [array([0, 1, 2]), array([3, 4, 5]), array([6, 7, 8]),
      #  array([0, 1, 2]), array([3, 4, 5]), array([6, 7, 8])]
  """

  def __init__(
      self,
      parent: dataset.IterDataset[T],
      num_epochs: Optional[int] = None,
  ):
    """Initializes the RepeatIterDataset.

    Args:
      parent: The parent dataset.
      num_epochs: The number of times to repeat the dataset. If None, repeats
        indefinitely.

    Raises:
      ValueError: If num_epochs is not positive.
    """
    super().__init__(parent)
    if num_epochs is not None and num_epochs <= 0:
      raise ValueError(f"num_epochs must be positive, but got {num_epochs}.")
    self._num_epochs = num_epochs

  def __iter__(self) -> _RepeatDatasetIterator[T]:
    return _RepeatDatasetIterator(self._parent.__iter__(), self._num_epochs)

  def __str__(self) -> str:
    return f"RepeatIterDataset(num_epochs={self._num_epochs})"

  @property
  def _element_spec(self) -> Any:
    return dataset.get_element_spec(self._parent)
