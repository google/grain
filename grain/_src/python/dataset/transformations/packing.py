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
"""Implements packing transformations."""

from collections.abc import Sequence
import copy
from typing import Any, Type
import warnings

from grain._src.core import tree_lib
from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats as dataset_stats
from grain._src.python.dataset.transformations import packing_packed_batch
import numpy as np


class PackingDatasetIterator(dataset.DatasetIterator):
  """A generic iterator for packing transformations.

  This iterator implements the core packing loop and state management but
  delegates the specific packing strategy (e.g., first-fit, best-fit) to a
  `packer_cls` provided at initialization. This allows for flexible packing
  algorithms while reusing the same iteration and batching logic.
  """

  def __init__(
      self,
      parent: dataset.DatasetIterator,
      *,
      packer_cls: Type[packing_packed_batch.PackedBatch],
      num_packing_bins: int,
      length_struct: Any,
      seed: int,
      shuffle_bins: bool,
      shuffle_bins_group_by_feature: str | None,
      meta_features: Sequence[str],
      pack_alignment_struct: Any = None,
      padding_struct: Any = None,
      max_sequences_per_bin: int | None = None,
      densification_tries: int = 0,
  ):
    """Initializes the generic packing iterator.

    Args:
      parent: The parent iterator.
      packer_cls: The class responsible for the packing logic. Must be a
        subclass of `packing_packed_batch.PackedBatch`.
      num_packing_bins: Number of bins to pack sequences into.
      length_struct: Target sequence length for each feature.
      seed: Random seed for shuffling.
      shuffle_bins: Whether to shuffle bins after packing.
      shuffle_bins_group_by_feature: Feature to group by for shuffling.
      meta_features: Meta features that do not require packing.
      pack_alignment_struct: Optional per-feature alignment values.
      padding_struct: Optional per-feature padding values.
      max_sequences_per_bin: Optional maximum number of input sequences that can
        be packed into a bin
      densification_tries: Number of tries to densify packed bins using
        first-fit decreasing re-sorting when an element does not fit.
    """
    super().__init__(parent)
    if densification_tries < 0:
      raise ValueError(
          "`densification_tries` must be non-negative, but got"
          f" {densification_tries}."
      )
    self._packer_cls = packer_cls
    self._num_packing_bins = num_packing_bins
    self._length_struct = length_struct
    self._seed = seed
    self._shuffle_bins = shuffle_bins
    self._shuffle_bins_group_by_feature = shuffle_bins_group_by_feature
    self._meta_features = meta_features
    self._pack_alignment_struct = pack_alignment_struct
    self._padding_struct = padding_struct
    self._max_sequences_per_bin = max_sequences_per_bin
    self._densification_tries = densification_tries
    self._combined_struct = copy.copy(length_struct)
    if isinstance(self._combined_struct, dict):
      for k in meta_features:
        if k not in self._combined_struct:
          self._combined_struct[k] = None
    self._reset()

  def _reset(self):
    self._current_batch = None  # Not yet fully packed.
    self._current_batch_elements: list[Any] = []
    self._current_batch_densifications = 0
    # The parent state to restore to get back to our current state.
    self._last_emitted_batch_parent_state = self._parent.get_state()
    # The parent state after constructing the current completed packed batch.
    self._current_batch_parent_state = None
    # If available, fully packed but rows [:self._next_row] were already
    # emitted.
    self._packed_batch = None
    # The last packed batch can be partial.
    self._packed_batch_num_bins = None
    # _next_row gets reset between batches.
    self._next_row = 0
    # _counter is a global counter for rows emitted.
    self._counter = 0  # Used for RNG seed.
    self._shuffled_rows = None
    self._packed_batch_size_bytes = None

  def get_state(self) -> dict[str, Any]:
    return {
        "parent": self._last_emitted_batch_parent_state,
        "next_row": self._next_row,
        "counter": self._counter,
    }

  def set_state(self, state: dict[str, Any]):
    self._parent.set_state(state["parent"])
    self._reset()
    self._next_row = state["next_row"]
    self._counter = state["counter"]

  def get_packed_batch_size_bytes(self) -> int:
    if self._packed_batch_size_bytes is None:
      raise ValueError(
          "No current batch. Size can only be computed after at least one"
          " element has been packed."
      )
    return self._packed_batch_size_bytes

  def _generate_and_set_shuffled_rows(self):
    assert self._packed_batch_num_bins is not None
    seed = self._seed + self._counter - self._next_row
    self._shuffled_rows = np.random.default_rng(seed).permuted(
        range(self._packed_batch_num_bins)
    )
    if self._shuffle_bins_group_by_feature is not None:
      unique_groups_in_row = [
          np.unique(row)
          for row in self._packed_batch[self._shuffle_bins_group_by_feature]  # pyrefly: ignore[unsupported-operation]
      ]
      average_group_per_row = [
          # nan_to_num is for the divide by zero case.
          np.nan_to_num(np.sum(s) / np.count_nonzero(s), nan=0.0)
          for s in unique_groups_in_row
      ]
      tuples_to_sort = [
          (average_group_per_row[i], self._shuffled_rows[i], i)
          for i in range(self._packed_batch_num_bins)
      ]
      # Sort by average group followed by original shuffle position.
      self._shuffled_rows = [t[2] for t in sorted(tuples_to_sort)]

  def _finalize_current_batch(self, element_for_shapes):
    assert self._current_batch is not None
    self._packed_batch = self._current_batch.get_packed_batch()
    # Detect number of bins. The last batch can be partial.
    self._packed_batch_num_bins = max(
        tree_lib.flatten(
            tree_lib.map_structure(lambda x: x.shape[0], self._packed_batch)
        )
    )
    assert self._packed_batch_num_bins <= self._num_packing_bins
    if self._shuffle_bins:
      self._generate_and_set_shuffled_rows()

    if element_for_shapes is None:
      self._current_batch = None
    else:
      # Use the provided packer class to create the new batch manager.
      self._current_batch = self._packer_cls(
          element_for_shapes,
          self._num_packing_bins,
          self._length_struct,
          meta_features=self._meta_features,
          pack_alignment_struct=self._pack_alignment_struct,
          padding_struct=self._padding_struct,
          max_sequences_per_bin=self._max_sequences_per_bin,
      )
    self._current_batch_elements = []
    self._current_batch_densifications = 0

  def _try_densify_current_batch(
      self, element: Any, failing_components: Sequence[Any]
  ) -> bool:
    """Attempts to repack the current batch plus `element` in descending order."""
    assert self._current_batch is not None
    current_batch = self._current_batch
    candidates = [*self._current_batch_elements, element]
    sort_indices = current_batch.get_sort_component_indices(failing_components)

    def _sort_key(elem: Any) -> tuple[int, ...]:
      lengths = current_batch.get_element_lengths(elem)
      return tuple(-int(lengths[idx]) for idx in sort_indices)

    candidates.sort(key=_sort_key)

    denser_batch = self._packer_cls(
        candidates[0],
        self._num_packing_bins,
        self._length_struct,
        meta_features=self._meta_features,
        pack_alignment_struct=self._pack_alignment_struct,
        padding_struct=self._padding_struct,
        max_sequences_per_bin=self._max_sequences_per_bin,
    )
    for candidate in candidates:
      if denser_batch.try_add_to_batch(candidate) is not None:
        return False

    self._current_batch = denser_batch
    self._current_batch_elements = candidates
    return True

  @dataset_stats.record_next_duration_if_output
  @dataset_stats.trace_input_pipeline_next(
      stage_category=dataset_stats.IPL_CAT_PREPROCESSING
  )
  def __next__(self):
    timer = dataset_stats.Timer()
    if self._packed_batch is not None:
      # We have a packed batch, we emit one row at a time until exhausted.
      with self._stats.record_self_time(offset_ns=timer.value()):
        if self._shuffle_bins:
          next_row = self._shuffled_rows[self._next_row]  # pyrefly: ignore[unsupported-operation]
        else:
          next_row = self._next_row
        element = tree_lib.map_structure(
            lambda x: x[next_row], self._packed_batch
        )
        self._next_row += 1
        self._counter += 1
        if self._next_row >= self._packed_batch_num_bins:  # pyrefly: ignore[unsupported-operation]
          # We've emitted all the rows in the packed batch, so we reset the
          # state and start from scratch.
          self._packed_batch = None
          self._last_emitted_batch_parent_state = (
              self._current_batch_parent_state
          )
          self._current_batch_parent_state = None
          self._next_row = 0
          self._shuffled_rows = None
        return self._stats.record_output_spec(element)

    # We don't have a packed batch, so we loop until we do.
    while True:
      prior_iterator_state = self._parent.get_state()
      assert prior_iterator_state is not None
      try:
        element = next(self._parent)
      except StopIteration as e:
        if self._current_batch:
          # Finalize and yield the last partial batch.
          with timer:
            self._finalize_current_batch(None)
            self._current_batch_parent_state = prior_iterator_state
          return next(self)
        else:
          # The inner iterator is exhausted and there is no current batch, so
          # the packed iterator is also exhausted.
          raise StopIteration() from e

      with timer:
        # Remove elements not in packing struct.
        element = tree_lib.map_structure_up_to(
            self._combined_struct, lambda x: x, element
        )

        if self._current_batch is None:
          # Use `element` to set dtypes + trailing dimensions.
          # We are not adding the element to the batch, just initializing it.
          self._current_batch = self._packer_cls(
              element,
              self._num_packing_bins,
              self._length_struct,
              meta_features=self._meta_features,
              pack_alignment_struct=self._pack_alignment_struct,
              padding_struct=self._padding_struct,
              max_sequences_per_bin=self._max_sequences_per_bin,
          )
          self._packed_batch_size_bytes = self._current_batch.get_size_bytes()

        # Try adding element to the current packed batch.
        failing_components = self._current_batch.try_add_to_batch(element)
        if failing_components is None:
          if self._densification_tries > 0:
            self._current_batch_elements.append(element)
          continue

        if self._current_batch_densifications < self._densification_tries:
          self._current_batch_densifications += 1
          if self._try_densify_current_batch(element, failing_components):
            continue

      # When we have a full batch, yield the current packed data,
      # and then start a new batch with this element.
      with timer:
        self._finalize_current_batch(element)
        self._current_batch_parent_state = prior_iterator_state
        assert self._current_batch is not None

        if self._current_batch.try_add_to_batch(element) is not None:
          # If we can't pack a single example into an empty batch then we
          # can't continue at all.
          element_shape = tree_lib.map_structure(lambda x: x.shape, element)
          raise ValueError(
              "Could not add element to empty packed batch! Packed batch has"
              f" packing sequence_lengths: {self._length_struct} while"
              f" element has shape: {element_shape}"
          )
        if self._densification_tries > 0:
          self._current_batch_elements.append(element)

      # We now have packed batch.
      return next(self)


class PackIterDataset(dataset.IterDataset):
  """A generic dataset for packing transformations."""

  def __init__(
      self,
      parent: dataset.IterDataset,
      *,
      packer_cls: Type[packing_packed_batch.PackedBatch],
      length_struct: Any,
      num_packing_bins: int,
      seed: int = 0,
      shuffle_bins: bool = True,
      shuffle_bins_group_by_feature: str | None = None,
      meta_features: Sequence[str] = (),
      pack_alignment_struct: Any = None,
      padding_struct: Any = None,
      max_sequences_per_bin: int | None = None,
      densification_tries: int = 0,
  ):
    """Initializes the generic packing dataset.

    Args:
      parent: Parent dataset with variable length sequences.
      packer_cls: The class implementing the packing algorithm.
      length_struct: Target sequence length for each feature.
      num_packing_bins: Number of bins to pack sequences into.
      seed: Random seed for shuffling bins.
      shuffle_bins: Whether to shuffle bins after packing.
      shuffle_bins_group_by_feature: Feature to group by for shuffling.
      meta_features: Meta features that do not need packing logic. They can be
        sequence meta-features (if present in `length_struct`, packed and padded
        to target length) or non-sequence meta-features (if not present in
        `length_struct`, returned as a list of meta-features from the packed
        examples in each bin).
      pack_alignment_struct: Optional per-feature alignment values.
      padding_struct: Optional per-feature padding values.
      max_sequences_per_bin: Optional maximum number of input sequences that can
        be packed into a bin
      densification_tries: Number of tries to densify packed bins using
        first-fit decreasing re-sorting when an element does not fit.
    """
    super().__init__(parent)
    self._packer_cls = packer_cls
    self._length_struct = length_struct
    self._num_packing_bins = num_packing_bins
    self._seed = seed
    self._shuffle_bins = shuffle_bins
    self._shuffle_bins_group_by_feature = shuffle_bins_group_by_feature
    self._meta_features = meta_features
    self._pack_alignment_struct = pack_alignment_struct
    self._padding_struct = padding_struct
    self._max_sequences_per_bin = max_sequences_per_bin
    self._densification_tries = densification_tries

    if max_sequences_per_bin is not None and max_sequences_per_bin <= 0:
      raise ValueError(
          "If specified, `max_sequences_per_bin` must be a positive integer,"
          f" but got {max_sequences_per_bin}."
      )
    if densification_tries < 0:
      raise ValueError(
          "`densification_tries` must be non-negative, but got"
          f" {densification_tries}."
      )

  def __iter__(self) -> dataset.DatasetIterator:
    return PackingDatasetIterator(
        self._parent.__iter__(),
        packer_cls=self._packer_cls,
        num_packing_bins=self._num_packing_bins,
        length_struct=self._length_struct,
        seed=self._seed,
        shuffle_bins=self._shuffle_bins,
        shuffle_bins_group_by_feature=self._shuffle_bins_group_by_feature,
        meta_features=self._meta_features,
        pack_alignment_struct=self._pack_alignment_struct,
        padding_struct=self._padding_struct,
        max_sequences_per_bin=self._max_sequences_per_bin,
        densification_tries=self._densification_tries,
    )


class FirstFitPackIterDataset(PackIterDataset):
  """Implements first-fit packing of sequences.

  Packing, compared to concat-and-split, avoids splitting sequences by padding
  instead. Larger number of packing bins reduce the amount of padding. If the
  number of bins is large, this can cause epoch leakage (data points from
  multiple epochs getting packed together).

  This uses a simple first-fit packing algorithm that:
  1. Creates N bins.
  2. Adds elements (in the order coming from the parent) to the first bin that
  has enough space.
  3. Once an element doesn't fit, emits all N bins as elements.
  4. (optional) Shuffles bins.
  5. Loops back to 1 and starts with the element that didn't fit.

  Example:
    Pack variable-length sequences into fixed-length outputs::

      import grain
      import numpy as np

      # Parent dataset with variable length sequences.
      parent_ds = grain.MapDataset.source([
          {"x": np.array([1, 2])},
          {"x": np.array([3, 4, 5])},
          {"x": np.array([6])},
          {"x": np.array([7, 8])},
      ]).to_iter_dataset()

      # The first element of the parent dataset has "x" with shape (2,).
      parent_ds_iterator = iter(parent_ds)
      parent_ds_first_element = next(parent_ds_iterator)
      print(parent_ds_first_element["x"])
      # [1 2]

      # Pack sequences into 2 bins with target length 4 for feature "x".
      packed_ds = grain.experimental.FirstFitPackIterDataset(
        parent_ds,
        length_struct={"x": 4},
        num_packing_bins=2,
        shuffle_bins=False,
      )

      # Now the first and the third elements of parent dataset are packed into
      # one bin of shape (4,)
      packed_ds_iterator = iter(packed_ds)
      packed_ds_first_element = next(packed_ds_iterator)
      print(packed_ds_first_element["x"].shape)
      # (4,)
      print(packed_ds_first_element["x"])
      # [1 2 6 0]
  """

  def __init__(
      self,
      parent: dataset.IterDataset,
      *,
      length_struct: Any,
      num_packing_bins: int,
      seed: int = 0,
      shuffle_bins: bool = True,
      shuffle_bins_group_by_feature: str | None = None,
      meta_features: Sequence[str] = (),
      pack_alignment_struct: Any = None,
      padding_struct: Any = None,
      max_sequences_per_bin: int | None = None,
      densification_tries: int = 0,
  ):
    """Creates a dataset that packs sequences using the first-fit strategy.

    Args:
      parent: Parent dataset with variable length sequences.
      length_struct: Target sequence length for each feature.
      num_packing_bins: Number of bins to pack sequences into.
      seed: Random seed for shuffling bins.
      shuffle_bins: Whether to shuffle bins after packing.
      shuffle_bins_group_by_feature: Feature to group by for shuffling.
      meta_features: Meta features that do not need packing logic. They can be
        sequence meta-features (if present in `length_struct`, packed and padded
        to target length) or non-sequence meta-features (if not present in
        `length_struct`, returned as a list of meta-features from the packed
        examples in each bin).
      pack_alignment_struct: Optional per-feature alignment values.
      padding_struct: Optional per-feature padding values.
      max_sequences_per_bin: Optional maximum number of input sequences that can
        be packed into a bin
      densification_tries: Number of tries to densify packed bins using
        first-fit decreasing re-sorting when an element does not fit.
    """
    super().__init__(
        parent,
        packer_cls=packing_packed_batch.FirstFitPackedBatch,
        length_struct=length_struct,
        num_packing_bins=num_packing_bins,
        seed=seed,
        shuffle_bins=shuffle_bins,
        shuffle_bins_group_by_feature=shuffle_bins_group_by_feature,
        meta_features=meta_features,
        pack_alignment_struct=pack_alignment_struct,
        padding_struct=padding_struct,
        max_sequences_per_bin=max_sequences_per_bin,
        densification_tries=densification_tries,
    )

  def __str__(self) -> str:
    return "FirstFitPackIterDataset"


class BestFitPackIterDataset(PackIterDataset):
  """Implements best-fit packing of sequences.

  The best-fit algorithm attempts to pack elements more efficiently than
  first-fit by placing each new element into the bin that will leave the
  smallest remaining space (i.e., the "tightest" fit). This can lead to less
  overall padding compared to the simpler first-fit approach, especially when
  element sizes vary significantly.

  Example:
    Pack variable-length sequences into fixed-length outputs::

      import grain
      import numpy as np

      # Parent dataset with variable length sequences.
      parent_ds = grain.MapDataset.source([
          {"x": np.array([1, 2])},
          {"x": np.array([3, 4, 5])},
          {"x": np.array([6])},
          {"x": np.array([7, 8])},
      ]).to_iter_dataset()

      # The first element of the parent dataset has "x" with shape (2,).
      parent_ds_iterator = iter(parent_ds)
      parent_ds_first_element = next(parent_ds_iterator)
      print(parent_ds_first_element["x"])
      # [1, 2]

      # Best-fit packing with 2 bins and target length 4.
      packed_ds = grain.experimental.BestFitPackIterDataset(
          parent_ds,
          length_struct={"x": 4},
          num_packing_bins=2,
          shuffle_bins=False,
      )

      # Now the first and the fourth elements of parent dataset are packed into
      # one bin of shape (4,)
      packed_ds_iterator = iter(packed_ds)
      packed_ds_first_element = next(packed_ds_iterator)
      print(packed_ds_first_element["x"].shape)
      # (4,)
      print(packed_ds_first_element["x"])
      # [1 2 7 8]
  """

  def __init__(
      self,
      parent: dataset.IterDataset,
      *,
      length_struct: Any,
      num_packing_bins: int,
      seed: int = 0,
      shuffle_bins: bool = True,
      shuffle_bins_group_by_feature: str | None = None,
      meta_features: Sequence[str] = (),
      pack_alignment_struct: Any = None,
      padding_struct: Any = None,
      max_sequences_per_bin: int | None = None,
      densification_tries: int = 0,
  ):
    """Creates a dataset that packs sequences using the best-fit strategy.

    Args:
      parent: Parent dataset with variable length sequences.
      length_struct: Target sequence length for each feature.
      num_packing_bins: Number of bins to pack sequences into.
      seed: Random seed for shuffling bins.
      shuffle_bins: Whether to shuffle bins after packing.
      shuffle_bins_group_by_feature: Feature to group by for shuffling.
      meta_features: Meta features that do not need packing logic. They can be
        sequence meta-features (if present in `length_struct`, packed and padded
        to target length) or non-sequence meta-features (if not present in
        `length_struct`, returned as a list of meta-features from the packed
        examples in each bin).
      pack_alignment_struct: Optional per-feature alignment values.
      padding_struct: Optional per-feature padding values.
      max_sequences_per_bin: Optional maximum number of input sequences that can
        be packed into a bin
      densification_tries: Number of tries to densify packed bins using
        first-fit decreasing re-sorting when an element does not fit.
    """
    super().__init__(
        parent,
        packer_cls=packing_packed_batch.BestFitPackedBatch,
        length_struct=length_struct,
        num_packing_bins=num_packing_bins,
        seed=seed,
        shuffle_bins=shuffle_bins,
        shuffle_bins_group_by_feature=shuffle_bins_group_by_feature,
        meta_features=meta_features,
        pack_alignment_struct=pack_alignment_struct,
        padding_struct=padding_struct,
        max_sequences_per_bin=max_sequences_per_bin,
        densification_tries=densification_tries,
    )

  def __str__(self) -> str:
    return "BestFitPackIterDataset"
