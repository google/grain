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
"""Implements rebatch transformation."""

from __future__ import annotations

from typing import Any

from grain._src.core import tree_lib
from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats
import numpy as np


class RebatchIterDataset(dataset.IterDataset):
  """Rebatches the input PyTree elements.

  This transformation takes PyTree elements with a leading batch dimension,
  combines data across consecutive input batches as needed, and slices them to
  produce output batches of the requested ``batch_size``.

  If ``drop_remainder`` is False (default), the final batch will contain any
  remaining elements (fewer than ``batch_size``). If ``drop_remainder`` is True,
  the last batch is dropped if it contains fewer than ``batch_size`` elements.

  Example:
    A common pattern for changing the batch size of an existing iterable
    dataset::

      import grain
      import numpy as np

      # Create a dataset where each element is already a batch of size 2.
      parent_ds = grain.MapDataset.range(1, 9).batch(2).to_iter_dataset()

      print(list(parent_ds))
      # [array([1, 2]), array([3, 4]), array([5, 6]), array([7, 8])]

      # Rebatch the input batches to a new batch size.
      rebatched_ds = grain.experimental.RebatchIterDataset(
          parent_ds,
          batch_size=3,
          drop_remainder=False,
      )

      iterator = iter(rebatched_ds)

      # The first output batch combines rows from multiple input batches to
      # produce the requested batch size.
      batch1 = next(iterator)

      print(batch1)
      # array([1, 2, 3])

      batch2 = next(iterator)

      print(batch2)
      # array([4, 5, 6])

      batch3 = next(iterator)

      print(batch3)
      # array([7, 8])
  """

  def __init__(
      self,
      parent: dataset.IterDataset,
      batch_size: int,
      drop_remainder: bool = False,
  ):
    """An IterDataset that rebatches elements.

    Args:
      parent: The parent IterDataset whose elements are to be rebatched.
      batch_size: The number of elements to batch together.
      drop_remainder: Whether to drop the last batch if it is smaller than
        ``batch_size``.
    """
    super().__init__(parent)
    if batch_size <= 0:
      raise ValueError("batch_size must be positive.")
    self._batch_size = batch_size
    self._drop_remainder = drop_remainder

  def __iter__(self) -> dataset.DatasetIterator:
    parent_iter = self._parent.__iter__()
    return _RebatchDatasetIterator(
        parent_iter,
        self._batch_size,
        drop_remainder=self._drop_remainder,
    )

  def __str__(self) -> str:
    return (
        f"RebatchIterDataset(batch_size={self._batch_size},"
        f" drop_remainder={self._drop_remainder})"
    )

  @property
  def _element_spec(self) -> Any:  # PyTree[ShapeDtypeStructProtocol]
    parent_spec = self._parent._element_spec  # pylint: disable=protected-access

    def _replace_batch_dim(x):
      if not hasattr(x, "shape") or not hasattr(x, "dtype"):
        return x
      new_shape = (self._batch_size,) + x.shape[1:]
      return type(x)(shape=new_shape, dtype=x.dtype)

    return tree_lib.map_structure(_replace_batch_dim, parent_spec)


class _RebatchDatasetIterator(dataset.DatasetIterator):
  """Iterator that rebatches elements to a new batch size."""

  def __init__(
      self,
      parent: dataset.DatasetIterator,
      batch_size: int,
      drop_remainder: bool = False,
  ):
    super().__init__(parent)
    self._batch_size = batch_size
    self._drop_remainder = drop_remainder
    self._current_batch: list[Any] | None = None
    self._batch_idx = 0
    self._treedef = None
    self._leaf_paths = []
    self._last_parent_state = self._parent.get_state()

  def get_state(self) -> dict[str, Any]:
    return {
        "parent": self._last_parent_state,
        "batch_idx": self._batch_idx,
    }

  def set_state(self, state: dict[str, Any]):
    self._parent.set_state(state["parent"])
    self._last_parent_state = self._parent.get_state()
    self._batch_idx = state["batch_idx"]
    self._current_batch = None

  def _flatten(self, pytree_element):
    """Flattens each batch in the first batch's leaf order."""
    paths_and_leaves = tree_lib.flatten_with_path(pytree_element)
    if self._treedef is None:
      self._treedef = pytree_element
      self._leaf_paths = [path for path, _ in paths_and_leaves]
      return [leaf for _, leaf in paths_and_leaves]
    # Align leaves with the first element's structure. The pure-Python tree
    # backend flattens mappings in insertion order, which may differ by batch.
    by_path = dict(paths_and_leaves)
    if len(by_path) != len(self._leaf_paths):
      raise ValueError("Rebatching requires batches with the same tree leaves.")
    try:
      return [by_path[path] for path in self._leaf_paths]
    except KeyError as exc:
      raise ValueError(
          "Rebatching requires batches with the same tree leaves."
      ) from exc

  @stats.record_next_duration_if_output
  @stats.trace_input_pipeline_next(stage_category=stats.IPL_CAT_PREPROCESSING)
  def __next__(self):
    timer = stats.Timer()

    batch_dim_needed = self._batch_size
    to_concatenate: list[list[Any]] = []

    while batch_dim_needed > 0:

      # Gets the next batch when there is no batch or the `_batch_idx` is
      # already past the current batch's batch dimension
      if self._current_batch is None or self._batch_idx >= len(
          self._current_batch[0]
      ):
        # if the iterator is just created or state was set, do not reset the
        # batch index.
        is_first_batch = self._current_batch is None

        # When out of elements, emit the last batch if `to_concatenate` contains
        # data and `drop_remainder` is False.
        try:
          self._last_parent_state = self._parent.get_state()
          element = next(self._parent)
          with timer:
            self._current_batch = self._flatten(element)
        except StopIteration as exc:
          if self._drop_remainder:
            raise StopIteration from exc
          break
        self._batch_idx = self._batch_idx if is_first_batch else 0

      with timer:
        if len(self._current_batch[0]) <= 0:
          raise ValueError(
              "Rebatching with starting batch size of 0 is not supported."
          )

        if not to_concatenate:
          for _ in range(len(self._current_batch)):
            to_concatenate.append(list())

        # Checks if the current batch contains enough data to slice
        if self._batch_idx + batch_dim_needed <= len(self._current_batch[0]):
          for i in range(len(self._current_batch)):
            to_concatenate[i].append(
                self._current_batch[i][
                    self._batch_idx : self._batch_idx + batch_dim_needed
                ]
            )

          self._batch_idx += batch_dim_needed
          batch_dim_needed -= batch_dim_needed
        else:
          # The current batch does not have enough data
          batch_dim = len(self._current_batch[0]) - self._batch_idx

          for i in range(len(self._current_batch)):
            to_concatenate[i].append(self._current_batch[i][self._batch_idx :])

          self._batch_idx += batch_dim
          batch_dim_needed -= batch_dim

    with self._stats.record_self_time(offset_ns=timer.value()):
      if not to_concatenate:
        raise StopIteration
      result_leaves: list[np.ndarray] = []
      for i in range(len(to_concatenate)):
        if len(to_concatenate[i]) == 1:
          # Only one element, nothing to concatenate
          result_leaves.append(to_concatenate[i][0])
        else:
          result_leaves.append(np.concatenate(to_concatenate[i], axis=0))

      return self._stats.record_output_spec(
          tree_lib.unflatten_as(self._treedef, result_leaves)
      )
