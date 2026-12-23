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
"""Tests for batch transformation."""
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from grain._src.python.dataset.transformations import packing
from grain._src.python.dataset.transformations import source
from grain._src.python.dataset.transformations import testing_util
import numpy as np


# A "mixin" class to provide the common memory size tests.
# It is not a TestCase itself but provides test methods to other classes.
# It assumes that any class using it will define `self.packer_cls`.
class _PackedBatchSizeBytesTestMixin:
  """A mixin providing common tests for get_packed_batch_size_bytes."""

  kwargs: dict[str, Any]

  def test_get_packed_batch_size_bytes(self):
    ds = source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
        {"x": np.zeros(5, dtype=np.int64)},
        {"x": np.ones(4, dtype=np.int64)},
        {"x": np.zeros(10, dtype=np.int64)},
    ]).to_iter_dataset()
    ds = packing.FirstFitPackIterDataset(
        ds,
        length_struct={"x": 10},
        num_packing_bins=2,
        **self.kwargs,
    )
    iterator = ds.__iter__()
    # Get one element to initialize packing.
    next(iterator)
    # Account for injected dataset iterators.
    while not isinstance(iterator, packing.PackingDatasetIterator):
      iterator = iterator._parent
    # 2*10*8 (values) + 2*10*4 (segment_ids) + 2*10*4 (positions) + 2*8
    # (first_free_cell) = 160 + 80 + 80 + 16 = 336
    self.assertEqual(iterator.get_packed_batch_size_bytes(), 336)  # pyrefly: ignore[missing-attribute]

  def test_get_packed_batch_size_bytes_before_next(self):
    ds = source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
        {"x": np.zeros(5, dtype=np.int64)},
    ]).to_iter_dataset()
    ds = packing.FirstFitPackIterDataset(
        ds,
        length_struct={"x": 10},
        num_packing_bins=2,
        **self.kwargs,
    )
    iterator = ds.__iter__()
    # Account for injected dataset iterators.
    while not isinstance(iterator, packing.PackingDatasetIterator):
      iterator = iterator._parent
    # Check size before calling next()
    self.assertRaises(ValueError, iterator.get_packed_batch_size_bytes)  # pyrefly: ignore[missing-attribute]


class _ArrayLike:
  """An array-like that is not a NumPy array, such as a `torch.Tensor`."""

  def __init__(self, values: Any):
    self._values = np.asarray(values)

  def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
    del copy  # Unused.
    return self._values if dtype is None else self._values.astype(dtype)

  def __len__(self) -> int:
    return len(self._values)


class FirstFitPackIterDatasetTest(
    _PackedBatchSizeBytesTestMixin, testing_util.BaseFirstFitPackIterDatasetTest
):

  def setUp(self):
    super().setUp()
    self.kwargs = {}

  def test_example_docstring(self):
    parent_ds = source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
        {"x": np.array([1, 2])},
        {"x": np.array([3, 4, 5])},
        {"x": np.array([6])},
        {"x": np.array([7, 8])},
    ]).to_iter_dataset()
    parent_ds_iterator = iter(parent_ds)
    parent_ds_first_element = next(parent_ds_iterator)
    np.testing.assert_array_equal(
        parent_ds_first_element["x"],
        np.array([1, 2]),
    )
    packed_ds = packing.FirstFitPackIterDataset(
        parent_ds,
        length_struct={"x": 4},
        num_packing_bins=2,
        shuffle_bins=False,
    )
    packed_ds_iterator = iter(packed_ds)
    packed_ds_first_element = next(packed_ds_iterator)
    self.assertEqual(packed_ds_first_element["x"].shape, (4,))
    np.testing.assert_array_equal(
        packed_ds_first_element["x"],
        np.array([1, 2, 6, 0]),
    )

  def test_packs_array_likes(self):
    ds = source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
        {"x": _ArrayLike([1, 2])},
        {"x": _ArrayLike([3, 4, 5])},
        {"x": _ArrayLike([6])},
    ]).to_iter_dataset()
    ds = packing.FirstFitPackIterDataset(
        ds,
        length_struct={"x": 4},
        num_packing_bins=2,
        shuffle_bins=False,
    )

    element = next(iter(ds))

    self.assertIsInstance(element["x"], np.ndarray)
    np.testing.assert_array_equal(element["x"], [1, 2, 6, 0])
    np.testing.assert_array_equal(element["x_segment_ids"], [1, 1, 2, 0])

  def test_pack_succeeds_with_densification(self):
    input_elements = [
        {"inputs": np.array([2, 2]), "targets": np.array([201, 201])},
        {"inputs": np.array([3, 3, 3]), "targets": np.array([301, 301, 301])},
        {
            "inputs": np.array([4, 4, 4, 4]),
            "targets": np.array([401, 401, 401, 401]),
        },
        {"inputs": np.array([3, 3, 3]), "targets": np.array([302, 302, 302])},
        {"inputs": np.array([2, 2]), "targets": np.array([202, 202])},
        {
            "inputs": np.array([4, 4, 4, 4]),
            "targets": np.array([402, 402, 402, 402]),
        },
    ]
    parent_ds = source.SourceMapDataset(input_elements).to_iter_dataset()  # pyrefly: ignore[bad-argument-type]
    # Without densification, 6 elements need 4 bins (2 batches).
    undensified = list(
        packing.FirstFitPackIterDataset(
            parent_ds,
            length_struct={"inputs": 6, "targets": 6},
            num_packing_bins=3,
            shuffle_bins=False,
            densification_tries=0,
        )
    )
    self.assertLen(undensified, 4)

    # With densification_tries=1, first-fit decreasing packs into 3 bins.
    densified = list(
        packing.FirstFitPackIterDataset(
            parent_ds,
            length_struct={"inputs": 6, "targets": 6},
            num_packing_bins=3,
            shuffle_bins=False,
            densification_tries=1,
        )
    )
    self.assertLen(densified, 3)
    np.testing.assert_array_equal(densified[0]["inputs"], [4, 4, 4, 4, 2, 2])
    np.testing.assert_array_equal(
        densified[0]["inputs_segment_ids"], [1, 1, 1, 1, 2, 2]
    )
    np.testing.assert_array_equal(
        densified[0]["inputs_positions"], [0, 1, 2, 3, 0, 1]
    )
    np.testing.assert_array_equal(
        densified[0]["targets"], [401, 401, 401, 401, 201, 201]
    )
    np.testing.assert_array_equal(densified[1]["inputs"], [4, 4, 4, 4, 2, 2])
    np.testing.assert_array_equal(
        densified[1]["targets"], [402, 402, 402, 402, 202, 202]
    )
    np.testing.assert_array_equal(densified[2]["inputs"], [3, 3, 3, 3, 3, 3])
    np.testing.assert_array_equal(
        densified[2]["targets"], [301, 301, 301, 302, 302, 302]
    )

  @parameterized.parameters(0, 1, 2, 4)
  def test_densification_falls_back_when_worse_than_regular(
      self, densification_tries: int
  ):
    input_elements = [
        {"inputs": np.full(6, 6), "targets": np.full(6, 601)},
        {"inputs": np.full(4, 4), "targets": np.full(4, 401)},
        {"inputs": np.full(3, 3), "targets": np.full(3, 301)},
        {"inputs": np.full(6, 6), "targets": np.full(6, 602)},
        {"inputs": np.full(4, 4), "targets": np.full(4, 402)},
        {"inputs": np.full(3, 3), "targets": np.full(3, 302)},
        {"inputs": np.full(1, 1), "targets": np.full(1, 101)},
    ]
    ds = packing.FirstFitPackIterDataset(
        source.SourceMapDataset(input_elements).to_iter_dataset(),  # pyrefly: ignore[bad-argument-type]
        length_struct={"inputs": 13, "targets": 13},
        num_packing_bins=2,
        shuffle_bins=False,
        densification_tries=densification_tries,
    )
    actual = list(ds)
    self.assertLen(actual, 3)
    expected_row = [6, 6, 6, 6, 6, 6, 4, 4, 4, 4, 3, 3, 3]
    np.testing.assert_array_equal(actual[0]["inputs"], expected_row)
    np.testing.assert_array_equal(actual[1]["inputs"], expected_row)
    np.testing.assert_array_equal(
        actual[2]["inputs"], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    )

  @parameterized.parameters(1, 2, 4)
  def test_densification_with_multiple_failing_components(
      self, densification_tries: int
  ):
    input_elements = [
        {"component1": np.full(3, 100), "component2": np.full(2, 100)},
        {"component1": np.full(2, 101), "component2": np.full(3, 101)},
        {"component1": np.full(2, 102), "component2": np.full(1, 102)},
        {"component1": np.full(1, 103), "component2": np.full(2, 103)},
        {"component1": np.full(1, 104), "component2": np.full(3, 104)},
    ]
    ds = packing.FirstFitPackIterDataset(
        source.SourceMapDataset(input_elements).to_iter_dataset(),  # pyrefly: ignore[bad-argument-type]
        length_struct={"component1": 5, "component2": 4},
        num_packing_bins=3,
        shuffle_bins=False,
        densification_tries=densification_tries,
    )
    actual = list(ds)
    self.assertLen(actual, 3)
    np.testing.assert_array_equal(
        actual[0]["component1"], [101, 101, 102, 102, 0]
    )
    np.testing.assert_array_equal(actual[0]["component2"], [101, 101, 101, 102])
    np.testing.assert_array_equal(actual[1]["component1"], [104, 0, 0, 0, 0])
    np.testing.assert_array_equal(actual[1]["component2"], [104, 104, 104, 0])
    np.testing.assert_array_equal(
        actual[2]["component1"], [100, 100, 100, 103, 0]
    )
    np.testing.assert_array_equal(actual[2]["component2"], [100, 100, 103, 103])

  @parameterized.parameters(False, True)
  def test_densification_checkpointing(self, shuffle_bins: bool):
    input_elements = [
        {"inputs": np.full(2, 2)},
        {"inputs": np.full(3, 3)},
        {"inputs": np.full(4, 4)},
        {"inputs": np.full(3, 30)},
        {"inputs": np.full(2, 20)},
        {"inputs": np.full(4, 40)},
        {"inputs": np.full(5, 5)},
        {"inputs": np.full(1, 1)},
    ]
    ds = packing.FirstFitPackIterDataset(
        source.SourceMapDataset(input_elements).to_iter_dataset(),  # pyrefly: ignore[bad-argument-type]
        length_struct={"inputs": 6},
        num_packing_bins=3,
        seed=42,
        shuffle_bins=shuffle_bins,
        densification_tries=2,
    )
    expected = list(ds)
    self.assertLen(expected, 4)

    it = iter(ds)
    for i, expected_elem in enumerate(expected):
      state = it.get_state()
      restored_it = iter(ds)
      restored_it.set_state(state)
      restored_tail = list(restored_it)
      self.assertLen(restored_tail, len(expected) - i)
      for actual_tail_elem, expected_tail_elem in zip(
          restored_tail, expected[i:], strict=True
      ):
        for k in expected_tail_elem:
          np.testing.assert_array_equal(
              actual_tail_elem[k], expected_tail_elem[k]
          )
      actual_elem = next(it)
      for k in expected_elem:
        np.testing.assert_array_equal(actual_elem[k], expected_elem[k])

  def test_negative_densification_tries_raises(self):
    parent_ds = source.SourceMapDataset([{"x": np.array([1])}]).to_iter_dataset()  # pyrefly: ignore[bad-argument-type]
    with self.assertRaisesRegex(
        ValueError, "`densification_tries` must be non-negative"
    ):
      packing.FirstFitPackIterDataset(
          parent_ds,
          length_struct={"x": 4},
          num_packing_bins=2,
          densification_tries=-1,
      )


class BestFitPackIterDatasetTest(
    _PackedBatchSizeBytesTestMixin, testing_util.BaseBestFitPackIterDatasetTest
):

  def setUp(self):
    super().setUp()
    self.kwargs = {}

  def test_example_docstring(self):
    parent_ds = source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
        {"x": np.array([1, 2])},
        {"x": np.array([3, 4, 5])},
        {"x": np.array([6])},
        {"x": np.array([7, 8])},
    ]).to_iter_dataset()
    parent_ds_iterator = iter(parent_ds)
    parent_ds_first_element = next(parent_ds_iterator)
    np.testing.assert_array_equal(
        parent_ds_first_element["x"],
        np.array([1, 2]),
    )
    packed_ds = packing.BestFitPackIterDataset(
        parent_ds,
        length_struct={"x": 4},
        num_packing_bins=2,
        shuffle_bins=False,
    )
    packed_ds_iterator = iter(packed_ds)
    packed_ds_first_element = next(packed_ds_iterator)
    self.assertEqual(packed_ds_first_element["x"].shape, (4,))
    np.testing.assert_array_equal(
        packed_ds_first_element["x"],
        np.array([1, 2, 7, 8]),
    )

  def test_densification_tries(self):
    input_elements = [
        {"inputs": np.array([2, 2])},
        {"inputs": np.array([3, 3, 3])},
        {"inputs": np.array([4, 4, 4, 4])},
        {"inputs": np.array([3, 3, 3])},
        {"inputs": np.array([2, 2])},
        {"inputs": np.array([4, 4, 4, 4])},
    ]
    ds = packing.BestFitPackIterDataset(
        source.SourceMapDataset(input_elements).to_iter_dataset(),  # pyrefly: ignore[bad-argument-type]
        length_struct={"inputs": 6},
        num_packing_bins=3,
        shuffle_bins=False,
        densification_tries=1,
    )
    actual = list(ds)
    self.assertLen(actual, 3)

if __name__ == "__main__":
  absltest.main()
