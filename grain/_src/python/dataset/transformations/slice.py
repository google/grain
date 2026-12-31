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
"""Implements slice transformation."""
from typing import Any, Sequence, TypeVar

from grain._src.python.dataset import dataset

T = TypeVar("T")


class SliceMapDataset(dataset.MapDataset[T]):
  """Slices a MapDataset similar to the slicing syntax in Python.

  Attributes:
    wrap_around: If True, indices wrap modularly within the slice range
      (pre-cl/805818068 behavior). This is needed when transformations that do
      their own epoch math (like ``shuffle`` or ``mix``) sit between the slice
      and a ``repeat``, because those transformations encode epoch information
      by adding ``epoch * len(self)`` to the index, and the default
      epoch-propagating behavior would incorrectly re-interpret that as ``epoch
      * parent_length``, producing out-of-range parent indices. If False
      (default), epoch information is propagated through the parent length,
      which correctly tracks ``map_with_index`` indices across epochs.
  """

  _MUTATES_ELEMENT_SPEC = False

  def __init__(
      self,
      parent: dataset.MapDataset[T],
      sl: slice,
      wrap_around: bool = False,
  ):
    """Initializes the SliceMapDataset.

    Args:
      parent: The parent dataset to slice.
      sl: A Python slice object specifying start, stop, and step.
      wrap_around: See class docstring.
    """
    super().__init__(parent)
    if not isinstance(sl, slice):
      raise ValueError(f"sl is not a slice: {type(sl)}")
    self._parent_length = len(parent)
    self._start, self._stop, self._step = sl.indices(self._parent_length)
    self._length = len(range(self._start, self._stop, self._step))
    self._wrap_around = wrap_around

  def __len__(self) -> int:
    return self._length

  def _sliced_index(self, index: int) -> int:
    if not self._length:
      raise IndexError("Cannot index an empty slice.")
    if self._wrap_around:
      return self._start + (index % len(self)) * self._step
    parent_epoch, relative_offset = divmod(index, len(self))
    return (
        self._start
        + relative_offset * self._step
        + parent_epoch * self._parent_length
    )

  def __getitem__(self, index):
    if isinstance(index, slice):
      return SliceMapDataset(self, index)
    with self._stats.record_self_time():
      parent_index = self._sliced_index(index)
    return self._parent[parent_index]

  def _getitems(self, indices: Sequence[int]):
    with self._stats.record_self_time(num_elements=len(indices)):
      parent_indices = [self._sliced_index(index) for index in indices]
    return self._parent._getitems(parent_indices)  # pylint: disable=protected-access

  def __str__(self) -> str:
    return f"SliceMapDataset[{self._start}:{self._stop}:{self._step}]"

  @property
  def _element_spec(self) -> Any:
    return dataset.get_element_spec(self._parent)


class ReindexMapDataset(dataset.MapDataset[T]):
  """Reindexes a MapDataset using a sequence of integer indices.

  Similar to slicing, but instead of specifying a start/stop/step, you provide
  an arbitrary sequence of indices into the parent dataset. The sequence itself
  can be a ``MapDataset`` of integers.

  Example usage::

    parent = MapDataset.range(10)
    indices = [3, 1, 4, 1, 5]
    ds = ReindexMapDataset(parent, indices)
    list(ds) == [3, 1, 4, 1, 5]

  Multi-epoch access wraps around the index sequence and advances the parent
  epoch accordingly::

    ds[5] == parent[indices[0] + len(parent)]  # Second epoch of parent.
  """

  _MUTATES_ELEMENT_SPEC = False

  def __init__(
      self,
      parent: dataset.MapDataset[T],
      indices: Sequence[int],
  ):
    super().__init__(parent)
    self._indices = indices
    self._parent_length = len(parent)

  def __len__(self) -> int:
    return len(self._indices)

  def _reindexed_index(self, index: int) -> int:
    if not len(self):
      raise IndexError("Cannot index an empty reindexed dataset.")
    parent_epoch, relative_offset = divmod(index, len(self))
    parent_index = self._indices[relative_offset]
    return parent_index + parent_epoch * self._parent_length

  def __getitem__(self, index):
    if isinstance(index, slice):
      return SliceMapDataset(self, index)
    with self._stats.record_self_time():
      parent_index = self._reindexed_index(index)
    return self._parent[parent_index]

  def _getitems(self, indices: Sequence[int]):
    with self._stats.record_self_time(num_elements=len(indices)):
      parent_indices = [self._reindexed_index(index) for index in indices]
    return self._parent._getitems(parent_indices)  # pylint: disable=protected-access

  def __str__(self) -> str:
    length = len(self._indices)
    if length <= 5:
      indices_str = str(self._indices)
    else:
      indices_str = (
          f"[{self._indices[0]}, {self._indices[1]}, ...,"
          f" {self._indices[-2]}, {self._indices[-1]}]"
      )
    return f"ReindexMapDataset(indices={indices_str}, len={length})"

  @property
  def _element_spec(self) -> Any:
    return dataset.get_element_spec(self._parent)
