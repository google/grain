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
"""Unit tests for ConcatThenSplitIterDataset."""

import json
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from grain._src.python.dataset import dataset
from grain._src.python.dataset.transformations import packing_concat_then_split
from grain._src.python.dataset.transformations import source
from grain._src.python.testing import experimental
import numpy as np


BOSHandling = packing_concat_then_split.BOSHandling


# Pretty print elements for debugging.
def _print_elements(elements: list[dict[str, np.ndarray]]):
  s = "\n"
  for element in elements:
    elements_str = "\n".join(
        [f'   "{k}": {v.tolist()}),' for k, v in element.items()]
    )
    s += f"{{\n{elements_str}\n}},\n"
  return s


class ConcatThenSplitIterDatasetTest(parameterized.TestCase):

  # observations will be [
  #   [1], [2, 2], [3, 3, 3], [4, 4, 4, 4], [5, 5, 5, 5, 5],
  #   [6, 6, 6, 6, 6, 6], [7, 7, 7, 7, 7, 7, 7], [1], [2, 2], [3, 3, 3], ...
  # ].
  def dummy_iter_dataset(self, *, num_observations: int) -> dataset.IterDataset:
    return (
        # On purpose, we have observations longer (length=7) than the packing
        # sequence length of most test cases (6), so we can test splitting long
        # features.
        source.RangeMapDataset(1, 8)
        .repeat()
        .map_with_index(
            lambda index, value: {
                "observation": np.repeat(value, value),
                "index": index + 1,
            }
        )[:num_observations]
        .to_iter_dataset()
    )

  def test_example_docstring(self):
    data = [
        {
            "inputs": np.array([1, 2, 3], dtype=np.int32),
            "targets": np.array([10, 20], dtype=np.int32),
        },
        {
            "inputs": np.array([4, 5, 6], dtype=np.int32),
            "targets": np.array([30, 40], dtype=np.int32),
        },
    ]
    parent_ds = dataset.MapDataset.source(data).to_iter_dataset()
    parent_ds_iterator = iter(parent_ds)
    parent_ds_first_batch = next(parent_ds_iterator)

    np.testing.assert_array_equal(
        parent_ds_first_batch["inputs"],
        np.array([1, 2, 3], dtype=np.int32),
    )

    packed_ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        parent=parent_ds,
        length_struct={
            "inputs": 4,
            "targets": 3,
        },
    )
    packed_ds_iterator = iter(packed_ds)
    packed_ds_first_batch = next(packed_ds_iterator)

    np.testing.assert_array_equal(
        packed_ds_first_batch["inputs"],
        np.array([1, 2, 3, 4], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        packed_ds_first_batch["inputs_segment_ids"],
        np.array([1, 1, 1, 2], dtype=np.int32),
    )
    np.testing.assert_array_equal(
        packed_ds_first_batch["inputs_positions"],
        np.array([0, 1, 2, 0], dtype=np.int32),
    )

  def test_meta_features_not_restricting_when_splitting_full_length_features(
      self,
  ):
    # Pack 9 elements.
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        self.dummy_iter_dataset(num_observations=9),
        length_struct={"observation": 6, "index": 6},
        meta_features={"index"},
        split_full_length_features=True,
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([1, 2, 2, 3, 3, 3]),
                "observation_segment_ids": np.asarray([1, 2, 2, 3, 3, 3]),
                "observation_positions": np.asarray([0, 0, 1, 0, 1, 2]),
                "index": np.asarray([1, 2, 3, 0, 0, 0]),
            },
            # 5 gets split between the two packed elements.
            {
                "observation": np.asarray([4, 4, 4, 4, 5, 5]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 3, 0, 1]),
                "index": np.asarray([4, 5, 0, 0, 0, 0]),
            },
            {
                "observation": np.asarray([5, 5, 5, 6, 6, 6]),
                "observation_segment_ids": np.asarray([1, 1, 1, 2, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 0, 1, 2]),
                "index": np.asarray([5, 6, 0, 0, 0, 0]),
            },
            {
                "observation": np.asarray([6, 6, 6, 7, 7, 7]),
                "observation_segment_ids": np.asarray([1, 1, 1, 2, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 0, 1, 2]),
                "index": np.asarray([6, 7, 0, 0, 0, 0]),
            },
            {
                "observation": np.asarray([7, 7, 7, 7, 1, 2]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 2, 3]),
                "observation_positions": np.asarray([0, 1, 2, 3, 0, 0]),
                "index": np.asarray([7, 8, 9, 0, 0, 0]),
            },
            # Reached end.
            {
                "observation": np.asarray([2, 0, 0, 0, 0, 0]),
                "observation_segment_ids": np.asarray([1, 0, 0, 0, 0, 0]),
                "observation_positions": np.asarray([0, 0, 0, 0, 0, 0]),
                "index": np.asarray([9, 0, 0, 0, 0, 0]),
            },
        ],
    )

  def test_meta_features_not_restricting(self):
    # Pack 9 elements.
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        self.dummy_iter_dataset(num_observations=9),
        length_struct={"observation": 6, "index": 6},
        meta_features={"index"},
        split_full_length_features=False,
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([1, 2, 2, 3, 3, 3]),
                "observation_segment_ids": np.asarray([1, 2, 2, 3, 3, 3]),
                "observation_positions": np.asarray([0, 0, 1, 0, 1, 2]),
                "index": np.asarray([1, 2, 3, 0, 0, 0]),
            },
            {
                "observation": np.asarray([4, 4, 4, 4, 5, 5]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 3, 0, 1]),
                "index": np.asarray([4, 5, 0, 0, 0, 0]),
            },
            {
                "observation": np.asarray([5, 5, 5, 7, 7, 7]),
                "observation_segment_ids": np.asarray([1, 1, 1, 2, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 0, 1, 2]),
                "index": np.asarray([5, 7, 0, 0, 0, 0]),
            },
            # Fully packed example comes without being split.
            {
                "observation": np.asarray([6, 6, 6, 6, 6, 6]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 1, 1]),
                "observation_positions": np.asarray([0, 1, 2, 3, 4, 5]),
                "index": np.asarray([6, 0, 0, 0, 0, 0]),
            },
            {
                "observation": np.asarray([7, 7, 7, 7, 1, 2]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 2, 3]),
                "observation_positions": np.asarray([0, 1, 2, 3, 0, 0]),
                "index": np.asarray([7, 8, 9, 0, 0, 0]),
            },
            # Reached end.
            {
                "observation": np.asarray([2, 0, 0, 0, 0, 0]),
                "observation_segment_ids": np.asarray([1, 0, 0, 0, 0, 0]),
                "observation_positions": np.asarray([0, 0, 0, 0, 0, 0]),
                "index": np.asarray([9, 0, 0, 0, 0, 0]),
            },
        ],
    )

  def test_meta_features_restricting(self):
    # Pack 9 elements.
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        self.dummy_iter_dataset(num_observations=9),
        length_struct={"observation": 6, "index": 2},
        meta_features={"index"},
        split_full_length_features=False,
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([1, 2, 2, 0, 0, 0]),
                "observation_segment_ids": np.asarray([1, 2, 2, 0, 0, 0]),
                "observation_positions": np.asarray([0, 0, 1, 0, 0, 0]),
                "index": np.asarray([1, 2]),
            },
            {
                "observation": np.asarray([3, 3, 3, 4, 4, 4]),
                "observation_segment_ids": np.asarray([1, 1, 1, 2, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 0, 1, 2]),
                "index": np.asarray([3, 4]),
            },
            {
                "observation": np.asarray([4, 5, 5, 5, 5, 5]),
                "observation_segment_ids": np.asarray([1, 2, 2, 2, 2, 2]),
                "observation_positions": np.asarray([0, 0, 1, 2, 3, 4]),
                "index": np.asarray([4, 5]),
            },
            {
                "observation": np.asarray([6, 6, 6, 6, 6, 6]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 1, 1]),
                "observation_positions": np.asarray([0, 1, 2, 3, 4, 5]),
                "index": np.asarray([6, 0]),
            },
            {
                "observation": np.asarray([7, 7, 7, 7, 7, 7]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 1, 1]),
                "observation_positions": np.asarray([0, 1, 2, 3, 4, 5]),
                "index": np.asarray([7, 0]),
            },
            {
                "observation": np.asarray([7, 1, 0, 0, 0, 0]),
                "observation_segment_ids": np.asarray([1, 2, 0, 0, 0, 0]),
                "observation_positions": np.asarray([0, 0, 0, 0, 0, 0]),
                "index": np.asarray([7, 8]),
            },
            {
                "observation": np.asarray([2, 2, 0, 0, 0, 0]),
                "observation_segment_ids": np.asarray([1, 1, 0, 0, 0, 0]),
                "observation_positions": np.asarray([0, 1, 0, 0, 0, 0]),
                "index": np.asarray([9, 0]),
            },
        ],
    )

  def test_replace_first_token_with_bos(self):
    # Pack 9 elements.
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        self.dummy_iter_dataset(num_observations=9),
        length_struct={"observation": 6, "index": 6},
        meta_features={"index"},
        split_full_length_features=False,
        bos_handling=BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS,
        bos_token_id=1000,
        bos_features={"observation"},
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([1000, 1000, 2, 1000, 3, 3]),
                "observation_segment_ids": np.asarray([1, 2, 2, 3, 3, 3]),
                "observation_positions": np.asarray([0, 0, 1, 0, 1, 2]),
                "index": np.asarray([1, 2, 3, 0, 0, 0]),
            },
            {
                "observation": np.asarray([1000, 4, 4, 4, 1000, 5]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 3, 0, 1]),
                "index": np.asarray([4, 5, 0, 0, 0, 0]),
            },
            {
                "observation": np.asarray([1000, 5, 5, 1000, 7, 7]),
                "observation_segment_ids": np.asarray([1, 1, 1, 2, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 0, 1, 2]),
                "index": np.asarray([5, 7, 0, 0, 0, 0]),
            },
            # Fully packed example comes without being split.
            {
                "observation": np.asarray([1000, 6, 6, 6, 6, 6]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 1, 1]),
                "observation_positions": np.asarray([0, 1, 2, 3, 4, 5]),
                "index": np.asarray([6, 0, 0, 0, 0, 0]),
            },
            {
                "observation": np.asarray([1000, 7, 7, 7, 1000, 1000]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 2, 3]),
                "observation_positions": np.asarray([0, 1, 2, 3, 0, 0]),
                "index": np.asarray([7, 8, 9, 0, 0, 0]),
            },
            # Reached end.
            {
                "observation": np.asarray([1000, 0, 0, 0, 0, 0]),
                "observation_segment_ids": np.asarray([1, 0, 0, 0, 0, 0]),
                "observation_positions": np.asarray([0, 0, 0, 0, 0, 0]),
                "index": np.asarray([9, 0, 0, 0, 0, 0]),
            },
        ],
    )

  def test_additional_sequence_length(self):
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        self.dummy_iter_dataset(num_observations=7),
        length_struct={
            "observation": 6,
            "index": 6,
            "does_not_exist": 6,
        },
        meta_features={"index"},
    )
    with self.assertRaisesRegex(ValueError, "Parent element has structure"):
      list(ds)

  def test_missingsequence_length(self):
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        self.dummy_iter_dataset(num_observations=7),
        length_struct={"index": 6},
        meta_features={"index"},
    )
    with self.assertRaisesRegex(ValueError, "Parent element has structure"):
      list(ds)

  @parameterized.product(
      checkpoint_steps=[{}, {2}, {0, 3}, {0, 1, 2, 3, 4, 5}],
      split_full_length_features=[True, False],
      serialize_as_json=[False, True],
  )
  def test_checkpointing(
      self,
      checkpoint_steps: set[int],
      split_full_length_features: bool,
      serialize_as_json: bool,
  ):
    def _create_iter(state: dict[str, Any] | None):
      ds = packing_concat_then_split.ConcatThenSplitIterDataset(
          self.dummy_iter_dataset(num_observations=12),
          length_struct={"observation": 8, "index": 6},
          meta_features={"index"},
          split_full_length_features=split_full_length_features,
      )
      ds_iter = ds.__iter__()
      if state is not None:
        ds_iter.set_state(state)
      return ds_iter

    ds_iter = _create_iter(None)
    actual_elements = []
    for step in range(6):
      if step in checkpoint_steps:
        state = ds_iter.get_state()
        if serialize_as_json:
          state = json.loads(json.dumps(state))
        ds_iter = _create_iter(state)
      actual_elements.append(next(ds_iter))

    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([1, 2, 2, 3, 3, 3, 4, 4]),
                "observation_segment_ids": np.asarray([1, 2, 2, 3, 3, 3, 4, 4]),
                "observation_positions": np.asarray([0, 0, 1, 0, 1, 2, 0, 1]),
                "index": np.asarray([1, 2, 3, 4, 0, 0]),
            },
            {
                "observation": np.asarray([4, 4, 5, 5, 5, 5, 5, 6]),
                "observation_segment_ids": np.asarray([1, 1, 2, 2, 2, 2, 2, 3]),
                "observation_positions": np.asarray([0, 1, 0, 1, 2, 3, 4, 0]),
                "index": np.asarray([4, 5, 6, 0, 0, 0]),
            },
            {
                "observation": np.asarray([6, 6, 6, 6, 6, 7, 7, 7]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 1, 2, 2, 2]),
                "observation_positions": np.asarray([0, 1, 2, 3, 4, 0, 1, 2]),
                "index": np.asarray([6, 7, 0, 0, 0, 0]),
            },
            {
                "observation": np.asarray([7, 7, 7, 7, 1, 2, 2, 3]),
                "observation_segment_ids": np.asarray([1, 1, 1, 1, 2, 3, 3, 4]),
                "observation_positions": np.asarray([0, 1, 2, 3, 0, 0, 1, 0]),
                "index": np.asarray([7, 8, 9, 10, 0, 0]),
            },
            {
                "observation": np.asarray([3, 3, 4, 4, 4, 4, 5, 5]),
                "observation_segment_ids": np.asarray([1, 1, 2, 2, 2, 2, 3, 3]),
                "observation_positions": np.asarray([0, 1, 0, 1, 2, 3, 0, 1]),
                "index": np.asarray([10, 11, 12, 0, 0, 0]),
            },
            {
                "observation": np.asarray([5, 5, 5, 0, 0, 0, 0, 0]),
                "observation_segment_ids": np.asarray([1, 1, 1, 0, 0, 0, 0, 0]),
                "observation_positions": np.asarray([0, 1, 2, 0, 0, 0, 0, 0]),
                "index": np.asarray([12, 0, 0, 0, 0, 0]),
            },
        ],
    )

  def test_split_element_multiple_times(self):
    ds = dataset.MapDataset.source([
        {"observation": np.arange(7)},
        {"observation": np.arange(25)},
    ]).to_iter_dataset()
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        ds,
        length_struct={"observation": 10},
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([0, 1, 2, 3, 4, 5, 6, 0, 1, 2]),
                "observation_segment_ids": np.asarray(
                    [1, 1, 1, 1, 1, 1, 1, 2, 2, 2]
                ),
                "observation_positions": np.asarray(
                    [0, 1, 2, 3, 4, 5, 6, 0, 1, 2]
                ),
            },
            {
                "observation": np.asarray([3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
                "observation_segment_ids": np.asarray(
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                ),
                "observation_positions": np.asarray(
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
                ),
            },
            {
                "observation": np.asarray(
                    [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
                ),
                "observation_segment_ids": np.asarray(
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                ),
                "observation_positions": np.asarray(
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
                ),
            },
            {
                "observation": np.asarray([23, 24, 0, 0, 0, 0, 0, 0, 0, 0]),
                "observation_segment_ids": np.asarray(
                    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
                ),
                "observation_positions": np.asarray(
                    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
                ),
            },
        ],
    )

  @parameterized.product(
      num_observations=list(range(12)),
      recreate_iter=[True, False],
      split_full_length_features=[True, False],
      serialize_as_json=[False, True],
  )
  def test_checkpointing_after_stop_iteration(
      self,
      num_observations: int,
      recreate_iter: bool,
      split_full_length_features: bool,
      serialize_as_json: bool,
  ):
    def _create_iter(state: dict[str, Any] | None):
      ds = packing_concat_then_split.ConcatThenSplitIterDataset(
          self.dummy_iter_dataset(num_observations=num_observations),
          length_struct={"observation": 8, "index": 6},
          meta_features={"index"},
          split_full_length_features=split_full_length_features,
      )
      ds_iter = ds.__iter__()
      if state is not None:
        ds_iter.set_state(state)
      return ds_iter

    ds_iter = _create_iter(None)
    while True:
      try:
        next(ds_iter)
      except StopIteration:
        break

    # Check that we can still restore the checkpoint.
    final_state = ds_iter.get_state()
    restored_state = (
        json.loads(json.dumps(final_state))
        if serialize_as_json
        else final_state
    )
    if recreate_iter:
      ds_iter = _create_iter(restored_state)
    else:
      ds_iter.set_state(restored_state)

    with self.assertRaises(StopIteration):
      next(ds_iter)
    # State is still the same.
    self.assertEqual(ds_iter.get_state(), final_state)

  @parameterized.product(
      num_observations=list(range(1, 12)),
      split_full_length_features=[True, False],
  )
  def test_checkpointing_using_grain_built_in_tools(
      self,
      num_observations: int,
      split_full_length_features: bool,
  ):
    experimental.assert_equal_output_after_checkpoint(
        packing_concat_then_split.ConcatThenSplitIterDataset(
            self.dummy_iter_dataset(num_observations=num_observations),
            length_struct={"observation": 8, "index": 6},
            meta_features={"index"},
            split_full_length_features=split_full_length_features,
        )
    )

  def test_large_element_with_exact_fit_followed_by_small_elements(self):
    ds = dataset.MapDataset.source([
        {"observation": np.arange(40)},
        {"observation": np.arange(5)},
        {"observation": np.arange(5)},
    ]).to_iter_dataset()
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        ds,
        length_struct={"observation": 10},
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.arange(10),
                "observation_segment_ids": np.ones(10, dtype=np.int32),
                "observation_positions": np.arange(10, dtype=np.int32),
            },
            {
                "observation": np.arange(10, 20),
                "observation_segment_ids": np.ones(10, dtype=np.int32),
                "observation_positions": np.arange(10, dtype=np.int32),
            },
            {
                "observation": np.arange(20, 30),
                "observation_segment_ids": np.ones(10, dtype=np.int32),
                "observation_positions": np.arange(10, dtype=np.int32),
            },
            {
                "observation": np.arange(30, 40),
                "observation_segment_ids": np.ones(10, dtype=np.int32),
                "observation_positions": np.arange(10, dtype=np.int32),
            },
            {
                "observation": np.asarray([0, 1, 2, 3, 4, 0, 1, 2, 3, 4]),
                "observation_segment_ids": np.asarray(
                    [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
                ),
                "observation_positions": np.asarray(
                    [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
                ),
            },
        ],
    )

  def test_full_length_sequence_not_passed_through_immediately(self):
    ds = dataset.MapDataset.source([
        {"observation": np.arange(1)},
        # When the buffer is not empty and we encounter a full-length sequence,
        # we wait until the buffer is full before passing it through.
        {"observation": np.arange(10)},
        {"observation": np.arange(5)},
        {"observation": np.arange(5)},
    ]).to_iter_dataset()
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        ds,
        length_struct={"observation": 10},
        split_full_length_features=False,
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([0, 0, 1, 2, 3, 4, 0, 1, 2, 3]),
                "observation_segment_ids": np.asarray(
                    [1, 2, 2, 2, 2, 2, 3, 3, 3, 3]
                ),
                "observation_positions": np.asarray(
                    [0, 0, 1, 2, 3, 4, 0, 1, 2, 3]
                ),
            },
            {
                "observation": np.arange(0, 10),
                "observation_segment_ids": np.ones(10, dtype=np.int32),
                "observation_positions": np.arange(10, dtype=np.int32),
            },
            {
                "observation": np.asarray([4, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
                "observation_segment_ids": np.asarray(
                    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                ),
                "observation_positions": np.asarray(
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                ),
            },
        ],
    )

  def test_non_first_full_length_sequence_passed_through_immediately(self):
    ds = dataset.MapDataset.source([
        {"observation": np.arange(5)},
        {"observation": np.arange(5)},
        # When the buffer is empty and we encounter a full-length sequence,
        # we should pass it through immediately.
        {"observation": np.arange(10)},
        {"observation": np.arange(5)},
        {"observation": np.arange(5)},
    ]).to_iter_dataset()
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        ds,
        length_struct={"observation": 10},
        split_full_length_features=False,
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([0, 1, 2, 3, 4, 0, 1, 2, 3, 4]),
                "observation_segment_ids": np.asarray(
                    [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
                ),
                "observation_positions": np.asarray(
                    [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
                ),
            },
            {
                "observation": np.arange(0, 10),
                "observation_segment_ids": np.ones(10, dtype=np.int32),
                "observation_positions": np.arange(10, dtype=np.int32),
            },
            {
                "observation": np.asarray([0, 1, 2, 3, 4, 0, 1, 2, 3, 4]),
                "observation_segment_ids": np.asarray(
                    [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
                ),
                "observation_positions": np.asarray(
                    [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
                ),
            },
        ],
    )

  def test_first_full_length_sequence_not_passed_through_immediately(self):
    ds = dataset.MapDataset.source([
        # When the *first* buffer is empty and we encounter a full-length
        # sequence, we should wait until the buffer is full before passing it
        # through. This is a weird and confusing behavior, but it's what we've
        # done historically so it's hard to change!
        {"observation": np.arange(10)},
        {"observation": np.arange(5)},
        {"observation": np.arange(5)},
    ]).to_iter_dataset()
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        ds,
        length_struct={"observation": 10},
        split_full_length_features=False,
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([0, 1, 2, 3, 4, 0, 1, 2, 3, 4]),
                "observation_segment_ids": np.asarray(
                    [1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
                ),
                "observation_positions": np.asarray(
                    [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
                ),
            },
            {
                "observation": np.arange(0, 10),
                "observation_segment_ids": np.ones(10, dtype=np.int32),
                "observation_positions": np.arange(10, dtype=np.int32),
            },
        ],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="oversized_feature_first",
          data=[{"observation": [2, 2], "index": 1}],
          length_struct={"observation": 1, "index": 1},
      ),
      dict(
          testcase_name="oversized_feature_second",
          data=[{"index": 1, "observation": [2, 2]}],
          length_struct={"index": 1, "observation": 1},
      ),
  )
  def test_oversized_feature_prevents_full_length_optimization(
      self, data, length_struct
  ):
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        dataset.MapDataset.source(data).to_iter_dataset(),
        length_struct=length_struct,
        split_full_length_features=False,
        meta_features={"index"},
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "observation": np.asarray([2]),
                "observation_segment_ids": np.asarray([1]),
                "observation_positions": np.asarray([0]),
                "index": np.asarray([1]),
            },
            {
                "observation": np.asarray([2]),
                "observation_segment_ids": np.asarray([1]),
                "observation_positions": np.asarray([0]),
                "index": np.asarray([1]),
            },
        ],
    )

  def test_multi_feature_split_multiple_times(self):
    data = [
        {
            "inputs": np.arange(0, 10, dtype=np.int32),
            "targets": np.arange(10, 15, dtype=np.int32),
        },
        {
            "inputs": np.array([20, 21], dtype=np.int32),
            "targets": np.array([200, 201], dtype=np.int32),
        },
    ]
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        dataset.MapDataset.source(data).to_iter_dataset(),
        length_struct={"inputs": 4, "targets": 4},
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "inputs": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "inputs_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "inputs_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "targets": np.asarray([10, 11, 12, 13], dtype=np.int32),
                "targets_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "targets_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
            },
            {
                "inputs": np.asarray([4, 5, 6, 7], dtype=np.int32),
                "inputs_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "inputs_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "targets": np.asarray([14, 0, 0, 0], dtype=np.int32),
                "targets_segment_ids": np.asarray([1, 0, 0, 0], dtype=np.int32),
                "targets_positions": np.asarray([0, 0, 0, 0], dtype=np.int32),
            },
            {
                "inputs": np.asarray([8, 9, 20, 21], dtype=np.int32),
                "inputs_segment_ids": np.asarray([1, 1, 2, 2], dtype=np.int32),
                "inputs_positions": np.asarray([0, 1, 0, 1], dtype=np.int32),
                "targets": np.asarray([200, 201, 0, 0], dtype=np.int32),
                "targets_segment_ids": np.asarray([2, 2, 0, 0], dtype=np.int32),
                "targets_positions": np.asarray([0, 1, 0, 0], dtype=np.int32),
            },
        ],
    )
    experimental.assert_equal_output_after_checkpoint(ds)

  def test_multi_feature_split_multiple_times_with_meta_and_scalar(self):
    data = [
        {
            "inputs": np.arange(0, 10, dtype=np.int32),
            "targets": np.arange(10, 15, dtype=np.int32),
            "label": np.int32(7),
            "index": np.int32(1),
        },
        {
            "inputs": np.array([20, 21], dtype=np.int32),
            "targets": np.array([200, 201], dtype=np.int32),
            "label": np.int32(8),
            "index": np.int32(2),
        },
    ]
    ds = packing_concat_then_split.ConcatThenSplitIterDataset(
        dataset.MapDataset.source(data).to_iter_dataset(),
        length_struct={"inputs": 4, "targets": 4, "label": 4, "index": 4},
        meta_features={"index"},
    )
    actual_elements = list(ds)
    self.assert_equal_elements(
        actual_elements,
        [
            {
                "inputs": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "inputs_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "inputs_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "targets": np.asarray([10, 11, 12, 13], dtype=np.int32),
                "targets_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "targets_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "label": np.asarray([7, 0, 0, 0], dtype=np.int32),
                "label_segment_ids": np.asarray([1, 0, 0, 0], dtype=np.int32),
                "label_positions": np.asarray([0, 0, 0, 0], dtype=np.int32),
                "index": np.asarray([1, 0, 0, 0], dtype=np.int32),
            },
            {
                "inputs": np.asarray([4, 5, 6, 7], dtype=np.int32),
                "inputs_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "inputs_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "targets": np.asarray([14, 0, 0, 0], dtype=np.int32),
                "targets_segment_ids": np.asarray([1, 0, 0, 0], dtype=np.int32),
                "targets_positions": np.asarray([0, 0, 0, 0], dtype=np.int32),
                "label": np.asarray([0, 0, 0, 0], dtype=np.int32),
                "label_segment_ids": np.asarray([0, 0, 0, 0], dtype=np.int32),
                "label_positions": np.asarray([0, 0, 0, 0], dtype=np.int32),
                "index": np.asarray([1, 0, 0, 0], dtype=np.int32),
            },
            {
                "inputs": np.asarray([8, 9, 20, 21], dtype=np.int32),
                "inputs_segment_ids": np.asarray([1, 1, 2, 2], dtype=np.int32),
                "inputs_positions": np.asarray([0, 1, 0, 1], dtype=np.int32),
                "targets": np.asarray([200, 201, 0, 0], dtype=np.int32),
                "targets_segment_ids": np.asarray([2, 2, 0, 0], dtype=np.int32),
                "targets_positions": np.asarray([0, 1, 0, 0], dtype=np.int32),
                "label": np.asarray([8, 0, 0, 0], dtype=np.int32),
                "label_segment_ids": np.asarray([2, 0, 0, 0], dtype=np.int32),
                "label_positions": np.asarray([0, 0, 0, 0], dtype=np.int32),
                "index": np.asarray([1, 2, 0, 0], dtype=np.int32),
            },
        ],
    )
    experimental.assert_equal_output_after_checkpoint(ds)

  def test_bos_handling_skips_empty_slices(self):
    # 1) Empty remainder slice must not write BOS into padding.
    ds_remainder = packing_concat_then_split.ConcatThenSplitIterDataset(
        dataset.MapDataset.source([
            {
                "inputs": np.arange(1, 9, dtype=np.int32),
                "targets": np.arange(10, 14, dtype=np.int32),
            }
        ]).to_iter_dataset(),
        length_struct={"inputs": 4, "targets": 4},
        bos_handling=BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS,
        bos_features={"inputs", "targets"},
        bos_token_id=999,
    )
    self.assert_equal_elements(
        list(ds_remainder),
        [
            {
                "inputs": np.asarray([999, 2, 3, 4], dtype=np.int32),
                "inputs_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "inputs_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "targets": np.asarray([999, 11, 12, 13], dtype=np.int32),
                "targets_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "targets_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
            },
            {
                "inputs": np.asarray([999, 6, 7, 8], dtype=np.int32),
                "inputs_segment_ids": np.asarray([1, 1, 1, 1], dtype=np.int32),
                "inputs_positions": np.asarray([0, 1, 2, 3], dtype=np.int32),
                "targets": np.asarray([0, 0, 0, 0], dtype=np.int32),
                "targets_segment_ids": np.asarray([0, 0, 0, 0], dtype=np.int32),
                "targets_positions": np.asarray([0, 0, 0, 0], dtype=np.int32),
            },
        ],
    )

    # 2) Zero-length feature after a full buffer must not raise IndexError.
    ds_full_buf = packing_concat_then_split.ConcatThenSplitIterDataset(
        dataset.MapDataset.source([
            {
                "inputs": np.array([1, 2], dtype=np.int32),
                "targets": np.array([10, 11, 12, 13], dtype=np.int32),
            },
            {
                "inputs": np.arange(3, 11, dtype=np.int32),
                "targets": np.array([], dtype=np.int32),
            },
        ]).to_iter_dataset(),
        length_struct={"inputs": 4, "targets": 4},
        bos_handling=BOSHandling.REPLACE_FIRST_TOKEN_WITH_BOS,
        bos_features={"inputs", "targets"},
        bos_token_id=999,
    )
    batches = list(ds_full_buf)
    np.testing.assert_array_equal(
        batches[0]["targets"], np.asarray([999, 11, 12, 13], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        batches[1]["targets"], np.asarray([0, 0, 0, 0], dtype=np.int32)
    )

  def test_cts_element_split_at_slice_start_returns_none_left(self):
    elem = packing_concat_then_split._CtsElement(
        parent_state={},
        features={
            "inputs": np.arange(10, dtype=np.int32),
            "targets": np.arange(10, 20, dtype=np.int32),
        },
        slices={"inputs": (4, 10), "targets": (4, 10)},
    )
    left, right = elem.split({"inputs": 4, "targets": 4})
    self.assertIsNone(left)
    self.assertIs(right, elem)

  def assert_equal_elements(
      self,
      actual_elements: list[dict[str, np.ndarray]],
      expected_elements: list[dict[str, np.ndarray]],
  ):
    try:
      np.testing.assert_equal(actual_elements, expected_elements)
    except AssertionError as e:
      raise AssertionError(
          f"Actual:\n{_print_elements(actual_elements)}\n\nExpected:\n{_print_elements(expected_elements)}"
      ) from e


if __name__ == "__main__":
  absltest.main()
