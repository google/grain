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

import dataclasses
import functools
import importlib
import sys
from typing import Any, Sequence
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import cloudpickle
import multiprocessing
from grain._src.core import sharding
from grain._src.core import transforms
from grain._src.core import tree_lib
from grain._src.python import data_loader
from grain._src.python import samplers
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset.transformations import batch
from grain._src.python.dataset.transformations import flatmap
from grain._src.python.dataset.transformations import prefetch
from grain._src.python.dataset.transformations import repeat
from grain._src.python.dataset.transformations import source
from grain._src.python.ipc import shared_memory_array
import numpy as np


class MapWithElementSpecInference(transforms.Map):

  def map(self, element: int):
    return {
        "parsed": np.full((10, 10), element),
        "nested": {"record": str(element)},
    }

  def output_spec(self, input_spec: Any) -> Any:
    assert input_spec == base.ShapeDtypeStruct(
        shape=(), dtype=np.int64
    ), input_spec
    return {
        "parsed": base.ShapeDtypeStruct(shape=(10, 10), dtype=np.int64),
        "nested": {"record": base.ShapeDtypeStruct(shape=(), dtype=str)},
    }


class CustomBatchFn(batch.BatchFn):

  def __call__(self, elements: Sequence[Any]) -> dict[str, Any]:
    return {"batch": batch.make_batch(elements)}

  def output_spec(
      self, input_spec: Any, batch_size: int, drop_remainder: bool
  ) -> Any:
    batch_dim = batch_size if drop_remainder else None
    return {
        "batch": tree_lib.map_structure(
            lambda s: base.ShapeDtypeStruct(
                shape=(batch_dim,) + s.shape, dtype=s.dtype
            ),
            input_spec,
        )
    }


class MakeBatchTest(absltest.TestCase):

  def test_batch_zero_values_error(self):
    values = []
    with self.assertRaises(ValueError):
      batch.make_batch(values)

  def test_batch_single_value_success(self):
    values = [np.asarray([1, 2, 3])]
    batched_values = batch.make_batch(values)
    self.assertEqual(batched_values.shape, (1, 3))

  def test_batch_single_value_parallel_batch_enabled_success(self):
    values = [np.asarray([1, 2, 3])]
    make_batch_parallel = batch._MakeBatchParallel()
    batched_values = make_batch_parallel(values)
    self.assertEqual(batched_values.shape, (1, 3))

  def test_batch_non_numpy_values(self):
    values = [np.asarray([1, 2, 3]), [4, 5, 6]]
    make_batch_parallel = batch._MakeBatchParallel()
    batched_values = make_batch_parallel(values)
    self.assertIsInstance(batched_values, np.ndarray)
    self.assertEqual(batched_values.shape, (2, 3))

  def test_batch_two_values_success(self):
    values = [np.asarray([1, 2, 3]), np.asarray([4, 5, 6])]
    batched_values = batch.make_batch(values)
    self.assertEqual(batched_values.shape, (2, 3))

  def test_batch_two_values_parallel_batch_enabled_success(self):
    values = [np.asarray([1, 2, 3]), np.asarray([4, 5, 6])]
    make_batch_parallel = batch._MakeBatchParallel()
    batched_values = make_batch_parallel(values)
    self.assertEqual(batched_values.shape, (2, 3))

  def test_batch_different_shapes_error(self):
    values = [{"a": np.asarray([1, 2, 3])}, {"a": np.asarray([4, 5])}]
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      batch.make_batch(values)

  def test_batch_different_shapes_parallel_batch_enabled_error(self):
    values = [{"a": np.asarray([1, 2, 3])}, {"a": np.asarray([4, 5])}]
    make_batch_parallel = batch._MakeBatchParallel()
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      make_batch_parallel(values)

  def test_batch_different_structures_error(self):
    values = [{"a": np.asarray([1, 2, 3])}, {"b": np.asarray(0.5)}]
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      batch.make_batch(values)
    values = [
        {"a": np.asarray([1, 2, 3])},
        {"b": np.asarray(0.5)},
        {"c": np.asarray(True)},
    ]
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      batch.make_batch(values)

  def test_batch_different_structures_parallel_batch_enabled_error(self):
    values = [{"a": np.asarray([1, 2, 3])}, {"b": np.asarray(0.5)}]
    make_batch_parallel = batch._MakeBatchParallel()
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      make_batch_parallel(values)
      values = [
          {"a": np.asarray([1, 2, 3])},
          {"b": np.asarray(0.5)},
          {"c": np.asarray(True)},
      ]
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      make_batch_parallel(values)


class BatchAndPadTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="scalar_values_no_padding",
          values=[1, 2, 3],
          batch_size=3,
          pad_value=0,
          expected=np.array([1, 2, 3]),
      ),
      dict(
          testcase_name="scalar_values_with_padding",
          values=[1, 2, 3],
          batch_size=5,
          pad_value=1,
          expected=np.array([1, 2, 3, 1, 1]),
      ),
      dict(
          testcase_name="dicts_with_padding",
          values=[
              {
                  "a": np.array([1, 2, 3]),
                  "b": np.array([[1.2], [0.2]], dtype=np.float32),
              },
              {
                  "a": np.array([4, 5, 6]),
                  "b": np.array([[323.1], [2222.3]], dtype=np.float32),
              },
          ],
          batch_size=4,
          pad_value=0,
          expected={
              "a": np.array([[1, 2, 3], [4, 5, 6], [0, 0, 0], [0, 0, 0]]),
              "b": np.array(
                  [
                      [[1.2], [0.2]],
                      [[323.1], [2222.3]],
                      [[0.0], [0.0]],
                      [[0.0], [0.0]],
                  ],
                  dtype=np.float32,
              ),
          },
      ),
      dict(
          testcase_name="nested_dicts_with_padding",
          values=[
              {
                  "aa": {"a": np.array([1, 2, 3])},
                  "b": np.array([[1.2], [0.2]], dtype=np.float32),
              },
              {
                  "aa": {"a": np.array([4, 5, 6])},
                  "b": np.array([[323.1], [2222.3]], dtype=np.float32),
              },
          ],
          batch_size=4,
          pad_value=0,
          expected={
              "aa": {
                  "a": np.array([[1, 2, 3], [4, 5, 6], [0, 0, 0], [0, 0, 0]])
              },
              "b": np.array(
                  [
                      [[1.2], [0.2]],
                      [[323.1], [2222.3]],
                      [[0.0], [0.0]],
                      [[0.0], [0.0]],
                  ],
                  dtype=np.float32,
              ),
          },
      ),
  )
  def test_correct_output(self, values, batch_size, pad_value, expected):
    np.testing.assert_equal(
        batch.batch_and_pad(values, batch_size=batch_size, pad_value=pad_value),
        expected,
    )

  def test_zero_values(self):
    values = []
    with self.assertRaises(ValueError):
      batch.batch_and_pad(values, batch_size=1)

  def test_different_shape(self):
    values = [{"a": np.asarray([1, 2, 3])}, {"a": np.asarray([4, 5])}]
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      batch.make_batch(values)

  def test_different_structure(self):
    values = [{"a": np.asarray([1, 2, 3])}, {"b": np.asarray(0.5)}]
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      batch.make_batch(values)
    values = [
        {"a": np.asarray([1, 2, 3])},
        {"b": np.asarray(0.5)},
        {"c": np.asarray(True)},
    ]
    with self.assertRaisesRegex(
        ValueError,
        "Expected all input elements to have the same structure but got:",
    ):
      batch.make_batch(values)


class BatchMapDatasetTest(parameterized.TestCase):

  def tearDown(self):
    super().tearDown()
    importlib.reload(batch.tree_lib)
    importlib.reload(batch)

  @parameterized.named_parameters(
      dict(
          testcase_name="range_ds_jax",
          use_jax=True,
          initial_ds=dataset.MapDataset.range(0, 10),
          expected=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
      ),
      dict(
          testcase_name="range_ds_no_jax",
          use_jax=False,
          initial_ds=dataset.MapDataset.range(0, 10),
          expected=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
      ),
      dict(
          testcase_name="source_ds_jax",
          use_jax=True,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([1, 2, 3]),
              np.asarray([4, 5, 6]),
              np.asarray([7, 8, 9]),
              np.asarray([10, 11, 12]),
          ]),
          expected=[
              [np.asarray([1, 2, 3]), np.asarray([4, 5, 6])],
              [np.asarray([7, 8, 9]), np.asarray([10, 11, 12])],
          ],
      ),
      dict(
          testcase_name="source_ds_no_jax",
          use_jax=False,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([1, 2, 3]),
              np.asarray([4, 5, 6]),
              np.asarray([7, 8, 9]),
              np.asarray([10, 11, 12]),
          ]),
          expected=[
              [np.asarray([1, 2, 3]), np.asarray([4, 5, 6])],
              [np.asarray([7, 8, 9]), np.asarray([10, 11, 12])],
          ],
      ),
  )
  def test_batch_size_2(self, use_jax: bool, initial_ds, expected):

    def test_batch_size_2_actual_equals_expected():
      ds = batch.BatchMapDataset(initial_ds, batch_size=2)
      self.assertLen(ds, len(expected))  # 10 // 2 = 5.
      actual = [ds[i] for i in range(len(ds))]
      np.testing.assert_allclose(actual, expected)

    with mock.patch.dict(
        sys.modules, {"jax": sys.modules["jax"] if use_jax else None}
    ):
      importlib.reload(batch.tree_lib)
      test_batch_size_2_actual_equals_expected()

  def test_custom_batch_fn(self):

    def custom_batch_fn_actual_equals_expected():
      ds = source.SourceMapDataset([{"a": f"element_{i}"} for i in range(10)])  # pyrefly: ignore[bad-argument-type]

      def _batch_fn(xs):
        return tree_lib.map_structure(lambda *x: tuple(x), *xs)

      ds = batch.BatchMapDataset(ds, batch_size=2, batch_fn=_batch_fn)
      self.assertLen(ds, 5)  # 10 // 2 = 5.
      actual = [ds[i] for i in range(5)]
      expected = [
          {"a": ("element_0", "element_1")},
          {"a": ("element_2", "element_3")},
          {"a": ("element_4", "element_5")},
          {"a": ("element_6", "element_7")},
          {"a": ("element_8", "element_9")},
      ]
      self.assertEqual(actual, expected)

    custom_batch_fn_actual_equals_expected()

  @parameterized.named_parameters(
      dict(
          testcase_name="range_ds_drop_remainder",
          drop_remainder=True,
          initial_ds=dataset.MapDataset.range(0, 10),
          expected=[[0, 1, 2], [3, 4, 5], [6, 7, 8]],
      ),
      dict(
          testcase_name="range_ds_no_drop_remainder",
          drop_remainder=False,
          initial_ds=dataset.MapDataset.range(0, 10),
          expected=[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]],
      ),
      dict(
          testcase_name="source_ds_drop_remainder",
          drop_remainder=True,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([0, 1, 2]),
              np.asarray([3, 4, 5]),
              np.asarray([6, 7, 8]),
              np.asarray([9, 10, 11]),
          ]),
          expected=[
              [
                  np.asarray([0, 1, 2]),
                  np.asarray([3, 4, 5]),
                  np.asarray([6, 7, 8]),
              ],
          ],
      ),
      dict(
          testcase_name="source_ds_no_drop_remainder",
          drop_remainder=False,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([0, 1, 2]),
              np.asarray([3, 4, 5]),
              np.asarray([6, 7, 8]),
              np.asarray([9, 10, 11]),
          ]),
          expected=[
              [
                  np.asarray([0, 1, 2]),
                  np.asarray([3, 4, 5]),
                  np.asarray([6, 7, 8]),
              ],
              [np.asarray([9, 10, 11])],
          ],
      ),
  )
  def test_batch_size_3(self, drop_remainder: bool, initial_ds, expected):

    def test_batch_size_3_actual_equals_expected():
      ds = batch.BatchMapDataset(
          initial_ds, batch_size=3, drop_remainder=drop_remainder
      )
      self.assertLen(ds, len(expected))
      actual = [ds[i] for i in range(len(ds))]
      for i in range(len(ds)):
        np.testing.assert_allclose(actual[i], expected[i])

    test_batch_size_3_actual_equals_expected()

  @parameterized.named_parameters(
      dict(testcase_name="drop_remainder", drop_remainder=True),
      dict(testcase_name="", drop_remainder=False),
  )
  def test_epoch_boundaries(self, drop_remainder: bool):

    def test_epoch_boundaries_actual_equals_expected():
      num_epochs = 4
      ds = dataset.MapDataset.range(0, 10)
      ds = batch.BatchMapDataset(
          ds, batch_size=3, drop_remainder=drop_remainder
      )
      if drop_remainder:
        self.assertLen(ds, 3)
        expected = num_epochs * [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
      else:
        self.assertLen(ds, 4)
        expected = num_epochs * [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
      actual = [ds[i] for i in range(num_epochs * len(ds))]
      for i in range(len(actual)):
        np.testing.assert_allclose(actual[i], expected[i])

    test_epoch_boundaries_actual_equals_expected()

  @parameterized.named_parameters(
      dict(testcase_name="drop_remainder", drop_remainder=True),
      dict(testcase_name="", drop_remainder=False),
  )
  def test_epoch_boundaries_repeat_after_batch(self, drop_remainder: bool):

    def test_epoch_boundaries_repeat_after_batch_actual_equals_expected():
      num_epochs = 2
      ds = dataset.MapDataset.range(0, 10)
      ds = batch.BatchMapDataset(
          ds, batch_size=3, drop_remainder=drop_remainder
      )
      ds = repeat.RepeatMapDataset(ds, num_epochs=num_epochs)
      if drop_remainder:
        self.assertLen(ds, 6)
        # Remainder gets dropped in both epochs.
        expected = num_epochs * [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
      else:
        self.assertLen(ds, 8)
        expected = num_epochs * [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
      actual = [ds[i] for i in range(len(ds))]
      for i in range(len(actual)):
        np.testing.assert_allclose(actual[i], expected[i])

    test_epoch_boundaries_repeat_after_batch_actual_equals_expected()

  @parameterized.named_parameters(
      dict(testcase_name="drop_remainder", drop_remainder=True),
      dict(testcase_name="", drop_remainder=False),
  )
  def test_epoch_boundaries_repeat_before_batch(self, drop_remainder: bool):

    def test_epoch_boundaries_repeat_before_batch_actual_equals_expected():
      num_epochs = 2
      ds = dataset.MapDataset.range(0, 10)
      ds = repeat.RepeatMapDataset(ds, num_epochs=num_epochs)
      ds = batch.BatchMapDataset(
          ds, batch_size=3, drop_remainder=drop_remainder
      )
      if drop_remainder:
        self.assertLen(ds, 6)
        # Remainder of last epoch gets dropped.
        expected = [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 0, 1],
            [2, 3, 4],
            [5, 6, 7],
        ]
      else:
        self.assertLen(ds, 7)
        expected = [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [9, 0, 1],
            [2, 3, 4],
            [5, 6, 7],
            [8, 9],
        ]
      actual = [ds[i] for i in range(len(ds))]
      for i in range(len(actual)):
        np.testing.assert_allclose(actual[i], expected[i])

    test_epoch_boundaries_repeat_before_batch_actual_equals_expected()

  def test_batch_after_filter_raises_error(self):
    ds = dataset.MapDataset.range(0, 10).filter(lambda x: x % 2 == 0)
    with self.assertRaisesRegex(
        ValueError,
        "`MapDataset.batch` can not follow `MapDataset.filter`",
    ):
      _ = batch.BatchMapDataset(ds, batch_size=3, drop_remainder=True)

  def test_iter_dataset_batch_after_map_dataset_filter(self):
    # `FilterMapDataset` only rejects the `batch` of a `MapDataset`. The
    # validation itself is tested in `dataset_test.ValidateParentsTest`.
    ds = dataset.MapDataset.range(0, 10).filter(lambda x: x % 2 == 0)
    ds = batch.BatchIterDataset(ds.to_iter_dataset(), batch_size=3)
    self.assertEqual([b.tolist() for b in ds], [[0, 2, 4], [6, 8]])

  def test_batch_after_flatmap_raises_error(self):
    @dataclasses.dataclass(frozen=True)
    class TestFlatMap(transforms.FlatMap):
      max_fan_out: int  # pyrefly: ignore[bad-override]

      def flat_map(self, element: int):
        for i in range(self.max_fan_out):
          yield i

    ds = dataset.MapDataset.range(0, 10)
    ds = flatmap.FlatMapMapDataset(ds, TestFlatMap(max_fan_out=5))
    with self.assertRaisesRegex(
        ValueError,
        "`MapDataset.batch` can not follow `FlatMapMapDataset`",
    ):
      _ = batch.BatchMapDataset(ds, batch_size=2)

  def test_batch_with_padding(self):
    ds = dataset.MapDataset.range(1, 10).map(lambda x: {"x": x})
    batch_size = 4
    batch_fn = functools.partial(batch.batch_and_pad, batch_size=batch_size)
    ds = batch.BatchMapDataset(ds, batch_size=batch_size, batch_fn=batch_fn)
    self.assertLen(ds, 3)
    np.testing.assert_equal(
        list(ds),
        [
            {"x": np.array([1, 2, 3, 4])},
            {"x": np.array([5, 6, 7, 8])},
            {"x": np.array([9, 0, 0, 0])},
        ],
    )

  @parameterized.parameters(
      dict(batch_size=3, drop_remainder=True, expected_shape=(3,)),
      dict(batch_size=5, drop_remainder=False, expected_shape=(None,)),
  )
  def test_element_spec(
      self,
      batch_size: int,
      drop_remainder: bool,
      expected_shape: tuple[int | None, ...],
  ):
    ds = dataset.MapDataset.range(0, 10)
    ds = batch.BatchMapDataset(ds, batch_size, drop_remainder)
    spec = dataset.get_element_spec(ds)
    self.assertEqual(spec.shape, expected_shape)
    self.assertEqual(spec.dtype, np.int64)

  def test_element_spec_custom_batch_fn(self):
    ds = dataset.MapDataset.range(0, 10)
    batch_size = 3
    ds = batch.BatchMapDataset(
        ds, batch_size, drop_remainder=True, batch_fn=CustomBatchFn()
    )
    spec = dataset.get_element_spec(ds)
    self.assertEqual(
        spec,
        {"batch": base.ShapeDtypeStruct(shape=(batch_size,), dtype=np.int64)},
    )

  def test_dynamic_length_and_drop_remainder_when_source_sliced(self):
    """BatchMapDataset must update length and enforce drop_remainder when its source is sliced."""
    ds = source.SourceMapDataset(list(range(31)))  # pyrefly: ignore[bad-argument-type]
    batched_ds = batch.BatchMapDataset(ds, batch_size=4, drop_remainder=True)
    self.assertLen(batched_ds, 7)

    # Simulate worker 1 receiving slice(16, 31) -> 15 elements when sliced
    # across 2 workers.
    batched_ds.set_slice(slice(1, None, 2), sequential_slice=True)
    self.assertLen(batched_ds, 3)

    batches = [batched_ds[i] for i in range(len(batched_ds))]
    self.assertLen(batches, 3)
    for b in batches:
      self.assertLen(b, 4)

  def test_end_to_end_multithread_prefetch_with_sequential_slice(self):
    """End-to-end multi-worker pipelines drop remainders cleanly."""
    ds = source.SourceMapDataset(list(range(31)))  # pyrefly: ignore[bad-argument-type]
    batched_ds = batch.BatchMapDataset(ds, batch_size=4, drop_remainder=True)
    repeated_ds = batched_ds.repeat(2)
    iter_ds = repeated_ds.to_iter_dataset()

    # Test batching when Grain slices workers automatically under the hood.
    prefetched_ds = prefetch.multithread_prefetch(
        iter_ds, num_threads=2, buffer_size=10, sequential_slice=True
    )

    batches = list(prefetched_ds)
    self.assertNotEmpty(batches)
    for i, b in enumerate(batches):
      self.assertLen(
          b,
          4,
          f"Batch {i} yielded length {len(b)} != 4 in multi-worker pipeline",
      )


class BatchIterDatasetTest(parameterized.TestCase):

  def tearDown(self):
    super().tearDown()
    importlib.reload(batch.tree_lib)
    importlib.reload(batch)

  @parameterized.named_parameters(
      dict(
          testcase_name="range_ds_jax",
          use_jax=True,
          initial_ds=dataset.MapDataset.range(0, 10),
          expected=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
      ),
      dict(
          testcase_name="range_ds_no_jax",
          use_jax=False,
          initial_ds=dataset.MapDataset.range(0, 10),
          expected=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
      ),
      dict(
          testcase_name="source_ds_jax",
          use_jax=True,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([1, 2, 3]),
              np.asarray([4, 5, 6]),
              np.asarray([7, 8, 9]),
              np.asarray([10, 11, 12]),
          ]),
          expected=[
              [np.asarray([1, 2, 3]), np.asarray([4, 5, 6])],
              [np.asarray([7, 8, 9]), np.asarray([10, 11, 12])],
          ],
      ),
      dict(
          testcase_name="source_ds_no_jax",
          use_jax=False,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([1, 2, 3]),
              np.asarray([4, 5, 6]),
              np.asarray([7, 8, 9]),
              np.asarray([10, 11, 12]),
          ]),
          expected=[
              [np.asarray([1, 2, 3]), np.asarray([4, 5, 6])],
              [np.asarray([7, 8, 9]), np.asarray([10, 11, 12])],
          ],
      ),
  )
  def test_batch_size_2(self, use_jax: bool, initial_ds, expected):

    def test_batch_size_2_actual_equals_expected():
      ds = initial_ds.to_iter_dataset()
      ds = batch.BatchIterDataset(ds, batch_size=2)
      # Check that default serial batch is used for small batch sizes.
      self.assertIs(ds._batch_fn, batch.make_batch)
      ds_iter = iter(ds)
      actual = [next(ds_iter) for _ in range(len(expected))]
      np.testing.assert_allclose(actual, expected)

    with mock.patch.dict(
        sys.modules, {"jax": sys.modules["jax"] if use_jax else None}
    ):
      importlib.reload(batch.tree_lib)
      test_batch_size_2_actual_equals_expected()

  def test_custom_batch_fn(self):

    def test_custom_batch_fn_actual_equals_expected():
      iter_ds = source.SourceMapDataset(
          [{"a": f"element_{i}"} for i in range(10)]  # pyrefly: ignore[bad-argument-type]
      ).to_iter_dataset()

      def _batch_fn(xs):
        return tree_lib.map_structure(lambda *x: tuple(x), *xs)

      iter_ds = batch.BatchIterDataset(
          iter_ds, batch_size=2, batch_fn=_batch_fn
      )
      is_iter = iter(iter_ds)
      actual = [next(is_iter) for _ in range(5)]
      expected = [
          {"a": ("element_0", "element_1")},
          {"a": ("element_2", "element_3")},
          {"a": ("element_4", "element_5")},
          {"a": ("element_6", "element_7")},
          {"a": ("element_8", "element_9")},
      ]
      self.assertEqual(actual, expected)

    test_custom_batch_fn_actual_equals_expected()

  @parameterized.named_parameters(
      dict(testcase_name="jax", use_jax=True),
      dict(testcase_name="no_jax", use_jax=False),
  )
  def test_batch_size_3(self, use_jax: bool):
    def test_batch_size_3_actual_equals_expected():
      ds = dataset.MapDataset.range(0, 10).to_iter_dataset()
      # drop_remainder defaults to False
      ds = batch.BatchIterDataset(ds, batch_size=3)
      # Check that default serial batch is used for small batch sizes.
      self.assertIs(ds._batch_fn, batch.make_batch)
      actual = list(ds)
      self.assertLen(actual, 4)
      expected = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
      for i in range(4):
        np.testing.assert_allclose(actual[i], expected[i])

    with mock.patch.dict(
        sys.modules, {"jax": sys.modules["jax"] if use_jax else None}
    ):
      importlib.reload(batch.tree_lib)
      test_batch_size_3_actual_equals_expected()

  @parameterized.named_parameters(
      dict(testcase_name="jax", use_jax=True),
      dict(testcase_name="no_jax", use_jax=False),
  )
  def test_batch_size_3_drop_remainder(self, use_jax: bool):
    def test_batch_size_3_drop_remainder_actual_equals_expected():
      ds = dataset.MapDataset.range(0, 10).to_iter_dataset()
      ds = batch.BatchIterDataset(ds, batch_size=3, drop_remainder=True)
      # Check that default serial batch is used for small batch sizes.
      self.assertIs(ds._batch_fn, batch.make_batch)
      actual = list(ds)
      self.assertLen(actual, 3)
      expected = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
      np.testing.assert_allclose(actual, expected)

    with mock.patch.dict(
        sys.modules, {"jax": sys.modules["jax"] if use_jax else None}
    ):
      importlib.reload(batch.tree_lib)
      test_batch_size_3_drop_remainder_actual_equals_expected()

  @parameterized.named_parameters(
      dict(
          testcase_name="range_ds_jax",
          use_jax=True,
          initial_ds=dataset.MapDataset.range(0, 12),
          expected=[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
      ),
      dict(
          testcase_name="range_ds_no_jax",
          use_jax=False,
          initial_ds=dataset.MapDataset.range(0, 12),
          expected=[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
      ),
      dict(
          testcase_name="source_ds_jax",
          use_jax=True,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([1, 2, 3]),
              np.asarray([4, 5, 6]),
              np.asarray([7, 8, 9]),
              np.asarray([10, 11, 12]),
          ]),
          expected=[
              [
                  np.asarray([1, 2, 3]),
                  np.asarray([4, 5, 6]),
                  np.asarray([7, 8, 9]),
                  np.asarray([10, 11, 12]),
              ],
          ],
      ),
      dict(
          testcase_name="source_ds_no_jax",
          use_jax=False,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([1, 2, 3]),
              np.asarray([4, 5, 6]),
              np.asarray([7, 8, 9]),
              np.asarray([10, 11, 12]),
          ]),
          expected=[
              [
                  np.asarray([1, 2, 3]),
                  np.asarray([4, 5, 6]),
                  np.asarray([7, 8, 9]),
                  np.asarray([10, 11, 12]),
              ],
          ],
      ),
  )
  def test_batch_size_4_parallel_batch(
      self, use_jax: bool, initial_ds, expected
  ):
    def test_batch_size_4_actual_equals_expected(
        expect_parallel_batch: bool = False,
    ):
      ds = initial_ds.to_iter_dataset()
      ds = batch.BatchIterDataset(ds, batch_size=4)
      if expect_parallel_batch:
        self.assertIsInstance(ds._batch_fn, batch._MakeBatchParallel)
      else:
        self.assertIs(ds._batch_fn, batch.make_batch)
      ds_iter = iter(ds)
      actual = [next(ds_iter) for _ in range(len(expected))]
      np.testing.assert_allclose(actual, expected)

    with mock.patch.dict(
        sys.modules, {"jax": sys.modules["jax"] if use_jax else None}
    ):
      importlib.reload(batch.tree_lib)
      test_batch_size_4_actual_equals_expected()

  def test_batch_with_padding(self):
    ds = (
        dataset.MapDataset.range(1, 10)
        .map(lambda x: {"x": x})
        .to_iter_dataset()
    )
    batch_size = 4
    batch_fn = functools.partial(batch.batch_and_pad, batch_size=batch_size)
    ds = batch.BatchIterDataset(ds, batch_size=batch_size, batch_fn=batch_fn)
    np.testing.assert_equal(
        list(ds),
        [
            {"x": np.array([1, 2, 3, 4])},
            {"x": np.array([5, 6, 7, 8])},
            {"x": np.array([9, 0, 0, 0])},
        ],
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="batch_3_drop_remainder",
          batch_size=3,
          drop_remainder=True,
          expected_shape=(3,),
          enable_shared_memory_output=False,
      ),
      dict(
          testcase_name="batch_5_keep_remainder",
          batch_size=5,
          drop_remainder=False,
          expected_shape=(None,),
          enable_shared_memory_output=False,
      ),
      dict(
          testcase_name="batch_3_shared_memory_output",
          batch_size=3,
          drop_remainder=True,
          expected_shape=(3,),
          enable_shared_memory_output=True,
      ),
  )
  def test_element_spec(
      self,
      batch_size: int,
      drop_remainder: bool,
      expected_shape: tuple[int | None, ...],
      enable_shared_memory_output: bool,
  ):
    ds = dataset.MapDataset.range(0, 10).to_iter_dataset()
    ds = batch.BatchIterDataset(ds, batch_size, drop_remainder)
    if enable_shared_memory_output:
      ds.enable_shared_memory_output()
    spec = dataset.get_element_spec(ds)
    self.assertEqual(spec.shape, expected_shape)
    self.assertEqual(spec.dtype, np.int64)

  def test_element_spec_nested(self):
    ds = dataset.MapDataset.range(0, 10).to_iter_dataset()
    ds = ds.map(MapWithElementSpecInference())
    ds = batch.BatchIterDataset(ds, batch_size=3, drop_remainder=True)
    spec = dataset.get_element_spec(ds)
    self.assertEqual(
        spec,
        {
            "nested": {"record": base.ShapeDtypeStruct(shape=(3,), dtype=str)},
            "parsed": base.ShapeDtypeStruct(shape=(3, 10, 10), dtype=np.int64),
        },
    )

  @parameterized.parameters(
      dict(
          batch_size=2,
          drop_remainder=False,
          expected=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
      ),
      dict(
          batch_size=3,
          drop_remainder=False,
          expected=[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]],
      ),
      dict(
          batch_size=3,
          drop_remainder=True,
          expected=[[0, 1, 2], [3, 4, 5], [6, 7, 8]],
      ),
  )
  def test_get_next_index(self, batch_size, drop_remainder, expected):
    del expected
    ds = dataset.MapDataset.range(0, 10).to_iter_dataset()
    ds = batch.BatchIterDataset(
        ds, batch_size=batch_size, drop_remainder=drop_remainder
    )
    ds_iter = ds.__iter__()
    self.assertEqual(dataset.get_next_index(ds_iter), 0)
    for i, _ in enumerate(ds_iter):
      self.assertEqual(dataset.get_next_index(ds_iter), i + 1)

  @parameterized.parameters(
      dict(
          batch_size=2,
          drop_remainder=False,
          expected=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
      ),
      dict(
          batch_size=3,
          drop_remainder=False,
          expected=[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]],
      ),
      dict(
          batch_size=3,
          drop_remainder=True,
          expected=[[0, 1, 2], [3, 4, 5], [6, 7, 8]],
      ),
  )
  def test_set_next_index(self, batch_size, drop_remainder, expected):
    ds = dataset.MapDataset.range(0, 10).to_iter_dataset()
    ds = batch.BatchIterDataset(
        ds, batch_size=batch_size, drop_remainder=drop_remainder
    )
    for i in reversed(range(len(expected))):
      ds_iter = ds.__iter__()
      dataset.set_next_index(ds_iter, i)
      actual = next(ds_iter)
      np.testing.assert_allclose(actual, expected[i])

  @parameterized.named_parameters(
      dict(
          testcase_name="source_ds_jax",
          use_jax=True,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([1, 2, 3]),
              np.asarray([4, 5, 6]),
              np.asarray([7, 8, 9]),
              np.asarray([10, 11, 12]),
          ]),
          expected=[
              [np.asarray([1, 2, 3]), np.asarray([4, 5, 6])],
              [np.asarray([7, 8, 9]), np.asarray([10, 11, 12])],
          ],
      ),
      dict(
          testcase_name="source_ds_no_jax",
          use_jax=False,
          initial_ds=source.SourceMapDataset([  # pyrefly: ignore[bad-argument-type]
              np.asarray([1, 2, 3]),
              np.asarray([4, 5, 6]),
              np.asarray([7, 8, 9]),
              np.asarray([10, 11, 12]),
          ]),
          expected=[
              [np.asarray([1, 2, 3]), np.asarray([4, 5, 6])],
              [np.asarray([7, 8, 9]), np.asarray([10, 11, 12])],
          ],
      ),
  )
  def test_batch_shared_memory(self, use_jax: bool, initial_ds, expected):
    def test_impl():
      ds = initial_ds.to_iter_dataset()
      ds = batch.BatchIterDataset(ds, batch_size=2)
      ds.enable_shared_memory_output()
      self.assertIsInstance(ds._batch_fn, functools.partial)
      self.assertIs(ds._batch_fn.func, batch.make_batch)
      self.assertTrue(ds._batch_fn.keywords.get("output_to_shared_memory"))

      ds_iter = iter(ds)
      for i in range(len(expected)):
        actual = next(ds_iter)
        self.assertIsInstance(
            actual, batch.shared_memory_array.SharedMemoryArray
        )
        shm_array = batch.shared_memory_array.SharedMemoryArray.from_metadata(
            actual.metadata
        )
        np.testing.assert_allclose(shm_array, expected[i])
        actual.metadata.close_and_unlink_shm()

    with mock.patch.dict(
        sys.modules, {"jax": sys.modules["jax"] if use_jax else None}
    ):
      importlib.reload(batch.tree_lib)
      test_impl()

  def test_dataloader_enables_shared_memory_on_batch_dataset(self):
    data_source = [1, 2, 3, 4]
    sampler = samplers.IndexSampler(
        num_records=4,
        num_epochs=1,
        shard_options=sharding.ShardOptions(
            shard_index=0, shard_count=1, drop_remainder=False
        ),
    )
    dl = data_loader.DataLoader(
        data_source=data_source,  # pyrefly: ignore[bad-argument-type]
        sampler=sampler,
        operations=[transforms.Batch(batch_size=2)],
        worker_count=2,
    )

    # Manually extract the batch_fn and check if shared memory output is enabled
    batch_ds = None
    to_visit = [dl._dataset]
    while to_visit:
      curr = to_visit.pop(0)
      if isinstance(curr, batch.BatchIterDataset):
        batch_ds = curr
        break
      if hasattr(curr, "parents") and curr.parents:
        to_visit.extend([p for p in curr.parents if p is not None])  # pyrefly: ignore[bad-argument-type]
      if hasattr(curr, "_datasets"):
        to_visit.extend(curr._datasets)

    self.assertIsNotNone(batch_ds)
    assert batch_ds is not None

    batch_fn = batch_ds._batch_fn
    if hasattr(batch_fn, "values_batch_fn"):
      batch_fn = batch_fn.values_batch_fn

    if isinstance(batch_fn, batch._MakeBatchParallel):
      self.assertTrue(batch_fn._output_to_shared_memory)
    else:
      self.assertIsInstance(batch_fn, functools.partial)
      self.assertIs(batch_fn.func, batch.make_batch)
      self.assertTrue(batch_fn.keywords.get("output_to_shared_memory"))


class MakeBatchParallelTest(absltest.TestCase):

  def test_pickle_parallel_batch_preserves_flag(self):
    make_batch_parallel = batch._MakeBatchParallel()
    make_batch_parallel.enable_shared_memory_output()
    self.assertTrue(make_batch_parallel._output_to_shared_memory)

    pickled = cloudpickle.dumps(make_batch_parallel)
    unpickled = cloudpickle.loads(pickled)

    self.assertTrue(unpickled._output_to_shared_memory)
    self.assertIsNotNone(unpickled._parallel_batch_executor)

  def test_batch_parallel_shared_memory_enabled(self):
    values = [np.asarray([1, 2, 3])]
    make_batch_parallel = batch._MakeBatchParallel()
    make_batch_parallel.enable_shared_memory_output()
    batched_values = make_batch_parallel(values)
    self.assertIsInstance(batched_values, shared_memory_array.SharedMemoryArray)
    batched_values.unlink_on_del()

  def test_batch_parallel_shared_memory_disabled(self):
    values = [np.asarray([1, 2, 3])]
    make_batch_parallel = batch._MakeBatchParallel()
    batched_values = make_batch_parallel(values)
    self.assertNotIsInstance(
        batched_values, shared_memory_array.SharedMemoryArray
    )
    self.assertIsInstance(batched_values, np.ndarray)

  def test_batch_parallel_shared_memory_object_dtype(self):
    values = [np.asarray(["a", "b"], dtype=object)]
    make_batch_parallel = batch._MakeBatchParallel()
    make_batch_parallel.enable_shared_memory_output()
    batched_values = make_batch_parallel(values)
    self.assertNotIsInstance(
        batched_values, shared_memory_array.SharedMemoryArray
    )
    self.assertIsInstance(batched_values, np.ndarray)


class StringTruncationTest(absltest.TestCase):
  """Tests exposing silent string truncation when batching variable-length strings via shared memory."""

  # Strings ordered short-to-long. The first element is shortest, which causes
  # the SharedMemoryArray to be allocated with a narrow fixed-width dtype,
  # silently truncating longer strings.
  SHORT_STR = "short"
  MEDIUM_STR = "this_is_a_medium_length_string"
  LONG_STR = (
      "<start_of_turn>user\n311 : A28 B33 C102 D0 A105 B223 C209 D0 A28 B33"
      " C184 D0 A247 B232 C224 D0 A36 B204 C97 D0 A28 B42 C187 D0 A176 B202"
      " C127 D1<end_of_turn>\n<start_of_turn>model\n"
  )

  def _assert_strings_not_truncated(self, result, expected_strings):
    """Asserts that all strings in the batched result match the originals."""
    for i, expected in enumerate(expected_strings):
      actual = str(result[i])
      self.assertEqual(
          len(actual),
          len(expected),
          f"String at index {i} was truncated: expected len={len(expected)},"
          f" got len={len(actual)}.\n  Expected: {expected!r}\n  Actual:  "
          f" {actual!r}",
      )
      self.assertEqual(actual, expected)

  def test_make_batch_shm_preserves_variable_length_strings(self):
    """make_batch with shared memory must not truncate variable-length strings."""
    values = [
        np.asarray(self.SHORT_STR),
        np.asarray(self.MEDIUM_STR),
        np.asarray(self.LONG_STR),
    ]
    result = batch.make_batch(values, output_to_shared_memory=True)
    self._assert_strings_not_truncated(
        result, [self.SHORT_STR, self.MEDIUM_STR, self.LONG_STR]
    )

  def test_make_batch_shm_string_order_independence(self):
    """Truncation must not depend on which string is first in the batch."""
    values_long_first = [
        np.asarray(self.LONG_STR),
        np.asarray(self.SHORT_STR),
    ]
    values_short_first = [
        np.asarray(self.SHORT_STR),
        np.asarray(self.LONG_STR),
    ]
    result_long_first = batch.make_batch(
        values_long_first, output_to_shared_memory=True
    )
    result_short_first = batch.make_batch(
        values_short_first, output_to_shared_memory=True
    )
    # Long-first should naturally work (allocated with wide dtype)
    self._assert_strings_not_truncated(
        result_long_first, [self.LONG_STR, self.SHORT_STR]
    )
    # Short-first is where the bug manifests
    self._assert_strings_not_truncated(
        result_short_first, [self.SHORT_STR, self.LONG_STR]
    )

  def test_make_batch_shm_equal_length_strings_ok(self):
    """Equal-length strings should not be affected regardless."""
    s1 = "aaaa"
    s2 = "bbbb"
    s3 = "cccc"
    values = [np.asarray(s1), np.asarray(s2), np.asarray(s3)]
    result = batch.make_batch(values, output_to_shared_memory=True)
    self._assert_strings_not_truncated(result, [s1, s2, s3])

  def test_make_batch_without_shm_preserves_strings(self):
    """Baseline: make_batch WITHOUT shared memory does not truncate strings."""
    values = [
        np.asarray(self.SHORT_STR),
        np.asarray(self.MEDIUM_STR),
        np.asarray(self.LONG_STR),
    ]
    result = batch.make_batch(values, output_to_shared_memory=False)
    self._assert_strings_not_truncated(
        result, [self.SHORT_STR, self.MEDIUM_STR, self.LONG_STR]
    )

  def test_parallel_batch_stack_shm_preserves_variable_length_strings(self):
    """_MakeBatchParallel serial fallback must not truncate strings."""
    make_batch_parallel = batch._MakeBatchParallel()
    make_batch_parallel.enable_shared_memory_output()
    # String values are not np.ndarray so _batch_fn falls back to _stack.
    values = [self.SHORT_STR, self.MEDIUM_STR, self.LONG_STR]
    result = make_batch_parallel(values)
    self._assert_strings_not_truncated(
        result, [self.SHORT_STR, self.MEDIUM_STR, self.LONG_STR]
    )

  def test_parallel_batch_stack_shm_numpy_strings(self):
    """_MakeBatchParallel serial fallback with numpy string arrays."""
    make_batch_parallel = batch._MakeBatchParallel()
    make_batch_parallel.enable_shared_memory_output()
    # Small numpy string arrays (< 4MB) fall back to _stack() via nbytes check.
    values = [
        np.asarray(self.SHORT_STR),
        np.asarray(self.MEDIUM_STR),
        np.asarray(self.LONG_STR),
    ]
    result = make_batch_parallel(values)
    self._assert_strings_not_truncated(
        result, [self.SHORT_STR, self.MEDIUM_STR, self.LONG_STR]
    )

  def test_parallel_batch_parallel_path_shm_preserves_strings(self):
    """_MakeBatchParallel parallel path must not truncate strings."""
    make_batch_parallel = batch._MakeBatchParallel()
    make_batch_parallel.enable_shared_memory_output()

    # Create large numpy string arrays that exceed the 4MB threshold.
    # Each array has many elements to push total nbytes above 4MB.
    # We use 1D string arrays where each element is a full string.
    num_strings = 6000  # enough to push past 4MB
    short_arr = np.full((num_strings,), self.SHORT_STR)
    long_arr = np.full((num_strings,), self.LONG_STR)
    values = [short_arr, long_arr]

    # Verify we exceed the threshold so the parallel path is taken.
    total_bytes = sum(v.nbytes for v in values)
    self.assertGreaterEqual(
        total_bytes,
        batch._PARALLEL_BATCHING_MIN_TOTAL_BYTES,
        f"Test setup error: total_bytes={total_bytes} must exceed"
        f" {batch._PARALLEL_BATCHING_MIN_TOTAL_BYTES} for parallel path.",
    )

    result = make_batch_parallel(values)

    # Check that the long strings in the second array are fully preserved.
    for j in range(min(10, num_strings)):
      actual = str(result[1, j])
      self.assertEqual(
          len(actual),
          len(self.LONG_STR),
          f"Parallel path truncated string at [1,{j}]: expected"
          f" len={len(self.LONG_STR)}, got len={len(actual)}.",
      )
      self.assertEqual(actual, self.LONG_STR)

  def test_parallel_batch_parallel_path_no_shm_preserves_strings(self):
    """_MakeBatchParallel parallel path without SHM must not truncate strings."""
    make_batch_parallel = batch._MakeBatchParallel()
    # SHM disabled → uses np.empty instead of SharedMemoryArray, but same
    # first-element dtype inference applies.

    num_strings = 6000
    short_arr = np.full((num_strings,), self.SHORT_STR)
    long_arr = np.full((num_strings,), self.LONG_STR)
    values = [short_arr, long_arr]

    total_bytes = sum(v.nbytes for v in values)
    self.assertGreaterEqual(
        total_bytes, batch._PARALLEL_BATCHING_MIN_TOTAL_BYTES
    )

    result = make_batch_parallel(values)

    for j in range(min(10, num_strings)):
      actual = str(result[1, j])
      self.assertEqual(
          len(actual),
          len(self.LONG_STR),
          f"Parallel path (no SHM) truncated string at [1,{j}]: expected"
          f" len={len(self.LONG_STR)}, got len={len(actual)}.",
      )

  def test_batch_iter_dataset_shm_preserves_variable_length_strings(self):
    """Full pipeline: BatchIterDataset with shared memory must not truncate."""
    ds = source.SourceMapDataset(
        [self.SHORT_STR, self.MEDIUM_STR, self.LONG_STR]  # pyrefly: ignore[bad-argument-type]
    )
    ds = ds.to_iter_dataset()
    ds = batch.BatchIterDataset(ds, batch_size=3)
    ds.enable_shared_memory_output()

    result = next(iter(ds))
    self._assert_strings_not_truncated(
        result, [self.SHORT_STR, self.MEDIUM_STR, self.LONG_STR]
    )


class BatchDtypePromotionTest(parameterized.TestCase):

  @parameterized.product(
      iter_dataset=[False, True],
      reverse=[False, True],
      dtype_pair=[
          (np.int8, np.int64, 1, 300),
          (np.uint8, np.uint64, 1, 1000),
          (np.bool_, np.int64, True, 300),
          (np.int8, np.float64, 1, 1.5),
          (np.float16, np.float64, 1, 1 + 2**-40),
          (np.complex64, np.complex128, 1j, 1 + (1 + 2**-40) * 1j),
      ],
  )
  def test_shared_memory_preserves_batch_dtype(
      self, iter_dataset, reverse, dtype_pair
  ):
    narrow_dtype, wide_dtype, first, second = dtype_pair
    values = [
        np.array([first], dtype=narrow_dtype),
        np.array([second], dtype=wide_dtype),
    ]
    if reverse:
      values.reverse()
    ds = dataset.MapDataset.source(values)
    if iter_dataset:
      ds = ds.to_iter_dataset()
    ds = ds.batch(2)
    expected = next(iter(ds))
    self.assertEqual(expected.dtype, np.dtype(wide_dtype))
    expected_values = [[second], [first]] if reverse else [[first], [second]]
    np.testing.assert_array_equal(expected, expected_values)
    ds.enable_shared_memory_output()
    actual = next(iter(ds))
    self.addCleanup(actual.shm.unlink)
    self.assertEqual(actual.dtype, expected.dtype)
    np.testing.assert_array_equal(actual, expected)

  @parameterized.product(shared_memory=[False, True], parallel=[False, True])
  def test_parallel_batch_preserves_batch_dtype(self, shared_memory, parallel):
    values = [
        np.array([1], dtype=np.int8),
        np.array([300], dtype=np.int64),
    ]
    make_batch = batch._MakeBatchParallel()
    self.addCleanup(make_batch._parallel_batch_executor.shutdown)
    if shared_memory:
      make_batch.enable_shared_memory_output()
    threshold = 0 if parallel else sys.maxsize
    with mock.patch.object(batch, "_PARALLEL_BATCHING_MIN_TOTAL_BYTES", threshold):
      actual = make_batch(values)
    if shared_memory:
      self.addCleanup(actual.shm.unlink)
    self.assertEqual(actual.dtype, np.dtype(np.int64))
    np.testing.assert_array_equal(actual, [[1], [300]])


if __name__ == "__main__":
  absltest.main()
