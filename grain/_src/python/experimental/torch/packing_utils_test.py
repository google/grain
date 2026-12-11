# Copyright 2026 Google LLC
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
"""Tests for the packing datasets in `grain.experimental.torch` pipelines."""

from typing import Any
import warnings

from absl.testing import absltest
from absl.testing import parameterized
import grain
import multiprocessing as mp
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.experimental.torch import packing_utils
import grain.experimental.torch as grain_torch
import ml_dtypes
import numpy as np
import torch

# The lengths of the sequences to pack.
_LENGTHS = (3, 5, 2, 4, 1, 6, 2, 3)
_SEQUENCE_LENGTH = 8


_LENGTH_STRUCT = {"x": _SEQUENCE_LENGTH, "y": _SEQUENCE_LENGTH}

# `(name, packing dataset class, its keyword arguments)`.
_PACKINGS = (
    (
        "first_fit",
        grain.experimental.FirstFitPackIterDataset,
        dict(
            length_struct=_LENGTH_STRUCT, num_packing_bins=2, shuffle_bins=False
        ),
    ),
    (
        "best_fit",
        grain.experimental.BestFitPackIterDataset,
        dict(
            length_struct=_LENGTH_STRUCT, num_packing_bins=2, shuffle_bins=False
        ),
    ),
    (
        "concat_then_split",
        grain.experimental.ConcatThenSplitIterDataset,
        dict(length_struct=_LENGTH_STRUCT),
    ),
)
_FIRST_FIT = _PACKINGS[0][1:]


def _sequences(dtype: Any) -> list[dict[str, Any]]:
  """Returns `_LENGTHS` sequences of `dtype` in `x`, and of floats in `y`."""
  return [
      {
          "x": np.arange(1, n + 1).astype(dtype),
          "y": np.full((n,), i + 0.5, dtype=np.float32),
      }
      for i, n in enumerate(_LENGTHS)
  ]


def _to_torch(element: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
  return {key: torch.from_numpy(value) for key, value in element.items()}


def _as_numpy(x: Any) -> np.ndarray:
  """Returns `x` as a NumPy array, with `bfloat16` values as `float32`."""
  if isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16:
    x = x.float()
  x = np.asarray(x)
  if x.dtype == ml_dtypes.bfloat16:
    x = x.astype(np.float32)
  return x


def _raw_numpy(tensor: torch.Tensor) -> np.ndarray:
  """Returns the NumPy array that shares the memory of `tensor`."""
  if tensor.dtype == torch.bfloat16:
    return tensor.view(torch.int16).numpy()
  return tensor.numpy()


def _to_numpy(element: dict[str, Any]) -> dict[str, np.ndarray]:
  return {key: _as_numpy(value) for key, value in element.items()}


def _assert_rows_equal(
    test: absltest.TestCase, actual: list[Any], expected: list[Any]
) -> None:
  test.assertLen(actual, len(expected))
  for actual_row, expected_row in zip(actual, expected):
    test.assertEqual(actual_row.keys(), expected_row.keys())
    for key, expected_value in expected_row.items():
      np.testing.assert_array_equal(
          _as_numpy(actual_row[key]), _as_numpy(expected_value), err_msg=key
      )


class ToTensorTest(parameterized.TestCase):

  @parameterized.parameters(
      np.bool_, np.int8, np.uint8, np.int32, np.int64, np.float16, np.float32,
      np.float64, np.complex64,
  )  # fmt: skip
  def test_shares_memory_of_array(self, dtype: Any):
    array = np.arange(6).astype(dtype).reshape(2, 3)

    tensor = packing_utils.to_tensor(array)

    self.assertIsInstance(tensor, torch.Tensor)
    self.assertEqual(tensor.numpy().dtype, array.dtype)
    np.testing.assert_array_equal(tensor.numpy(), array)
    self.assertTrue(np.shares_memory(tensor.numpy(), array))

  def test_shares_memory_of_bfloat16_array(self):
    array = np.array([1.0, 2.5, -3.0], dtype=ml_dtypes.bfloat16)

    tensor = packing_utils.to_tensor(array)

    self.assertIsInstance(tensor, torch.Tensor)
    self.assertEqual(tensor.dtype, torch.bfloat16)
    self.assertEqual(tensor.tolist(), [1.0, 2.5, -3.0])
    array[0] = 4.0
    self.assertEqual(tensor[0].item(), 4.0)

  @parameterized.parameters(np.int32, ml_dtypes.bfloat16)
  def test_shares_memory_of_strided_view(self, dtype: Any):
    array = np.arange(12).astype(dtype).reshape(3, 4)[1:, ::2]

    tensor = packing_utils.to_tensor(array)

    np.testing.assert_array_equal(_as_numpy(tensor), _as_numpy(array))
    self.assertTrue(np.shares_memory(_raw_numpy(tensor), array))

  @parameterized.product(
      make_array=[
          # Read-only.
          lambda a: np.lib.stride_tricks.as_strided(a, writeable=False),
          # Negative strides.
          lambda a: a[::-1],
      ],
      dtype=[np.int32, ml_dtypes.bfloat16],
  )
  def test_copies_array_that_torch_cannot_share(
      self, make_array: Any, dtype: Any
  ):
    array = make_array(np.arange(4).astype(dtype))

    with warnings.catch_warnings():
      # `torch.from_numpy` warns about read-only arrays.
      warnings.simplefilter("error")
      tensor = packing_utils.to_tensor(array)

    self.assertIsInstance(tensor, torch.Tensor)
    self.assertEqual(
        tensor.dtype, torch.int32 if dtype == np.int32 else torch.bfloat16
    )
    np.testing.assert_array_equal(_as_numpy(tensor), _as_numpy(array))
    self.assertFalse(np.shares_memory(_raw_numpy(tensor), array))

  def test_copies_array_in_non_native_byte_order(self):
    array = np.arange(4, dtype=np.int32)
    array = array.astype(array.dtype.newbyteorder("S"))

    tensor = packing_utils.to_tensor(array)

    self.assertEqual(tensor.dtype, torch.int32)
    np.testing.assert_array_equal(tensor.numpy(), array)
    self.assertFalse(np.shares_memory(tensor.numpy(), array))

  def test_returns_array_of_dtype_that_torch_does_not_convert_as_is(self):
    # `torch.from_numpy` raises `TypeError` for the floating-point numbers of
    # extended precision, which PyTorch does not have.
    array = np.arange(3, dtype=np.longdouble)
    read_only = np.lib.stride_tricks.as_strided(array, writeable=False)

    self.assertIs(packing_utils.to_tensor(array), array)
    self.assertIs(packing_utils.to_tensor(read_only), read_only)

  @parameterized.named_parameters(
      ("object", np.array([[1], "a"], dtype=object)),
      ("string", np.array(["a", "bc"])),
      ("bytes", np.array([b"a", b"bc"])),
      ("datetime", np.array(["2026-01-01"], dtype="datetime64[D]")),
      ("int", 3),
      ("str", "a"),
      ("list", [np.zeros(2)]),
      ("numpy_scalar", np.int32(3)),
      ("none", None),
  )
  def test_returns_other_leaves_as_is(self, leaf: Any):
    self.assertIs(packing_utils.to_tensor(leaf), leaf)

  def test_returns_tensors_as_is(self):
    tensor = torch.zeros(2)

    self.assertIs(packing_utils.to_tensor(tensor), tensor)


class NumpyToTensorIterDatasetTest(absltest.TestCase):

  def test_forwards_element_spec(self):
    parent = grain.MapDataset.range(4).batch(2).to_iter_dataset()

    ds = packing_utils.NumpyToTensorIterDataset(parent)

    self.assertEqual(
        dataset.get_element_spec(ds), dataset.get_element_spec(parent)
    )

  def test_converts_nested_arrays(self):
    ds = grain.MapDataset.source(
        [{"a": (np.zeros(2), [np.ones(3)]), "b": "label"}]
    ).to_iter_dataset()
    ds = packing_utils.NumpyToTensorIterDataset(ds)

    (element,) = list(ds)

    self.assertIsInstance(element["a"][0], torch.Tensor)
    self.assertIsInstance(element["a"][1][0], torch.Tensor)
    self.assertEqual(element["b"], "label")


class PackingInTorchPipelineTest(parameterized.TestCase):

  def _torch_ds(self, dtype: Any = np.int64) -> grain_torch.IterDataset:
    return (
        grain_torch.MapDataset.source(_sequences(dtype))
        .map(_to_torch)
        .to_iter_dataset()
    )

  def _expected(
      self, packing_cls: Any, kwargs: Any, dtype: Any = np.int64
  ) -> list[Any]:
    """Returns the rows of plain Grain, which packs NumPy arrays."""
    ds = grain.MapDataset.source(_sequences(dtype)).to_iter_dataset()
    return list(packing_cls(ds, **kwargs))

  @parameterized.named_parameters(*_PACKINGS)
  def test_pipe_returns_tensors(self, packing_cls: Any, kwargs: Any):
    ds = self._torch_ds().pipe(packing_cls, **kwargs)

    self.assertIsInstance(ds, grain_torch.IterDataset)
    rows = list(ds)

    _assert_rows_equal(self, rows, self._expected(packing_cls, kwargs))
    for row in rows:
      for key, value in row.items():
        self.assertIsInstance(value, torch.Tensor, key)
        self.assertEqual(value.shape, (_SEQUENCE_LENGTH,), key)
      self.assertEqual(row["x"].dtype, torch.int64)
      self.assertEqual(row["y"].dtype, torch.float32)
      self.assertEqual(row["x_segment_ids"].dtype, torch.int32)
      self.assertEqual(row["x_positions"].dtype, torch.int32)

  @parameterized.product(
      packing=[packing[1:] for packing in _PACKINGS],
      # `ConcatThenSplitIterDataset` does not support `float16`.
      dtype=[np.bool_, np.uint8, np.int32, np.float64],
  )
  def test_pipe_keeps_dtype(self, packing: Any, dtype: Any):
    packing_cls, kwargs = packing

    rows = list(self._torch_ds(dtype).pipe(packing_cls, **kwargs))

    _assert_rows_equal(self, rows, self._expected(packing_cls, kwargs, dtype))
    for row in rows:
      self.assertIsInstance(row["x"], torch.Tensor)
      self.assertEqual(row["x"].numpy().dtype, np.dtype(dtype))

  @parameterized.named_parameters(*_PACKINGS)
  def test_pipe_returns_bfloat16_tensors_for_bfloat16_arrays(
      self, packing_cls: Any, kwargs: Any
  ):
    # PyTorch tensors of `bfloat16` cannot be converted to NumPy arrays, so a
    # PyTorch pipeline packs `bfloat16` features from NumPy, e.g. from a data
    # source.
    ds = grain_torch.MapDataset.source(_sequences(ml_dtypes.bfloat16))
    ds = ds.to_iter_dataset().pipe(packing_cls, **kwargs)

    rows = list(ds)

    _assert_rows_equal(
        self, rows, self._expected(packing_cls, kwargs, ml_dtypes.bfloat16)
    )
    for row in rows:
      self.assertIsInstance(row["x"], torch.Tensor)
      self.assertEqual(row["x"].dtype, torch.bfloat16)

  def test_first_fit_rows_share_memory_of_packed_batch(self):
    it = iter(self._torch_ds().pipe(_FIRST_FIT[0], **_FIRST_FIT[1]))

    first, second = next(it), next(it)

    # The two rows of the first packed batch are consecutive in its buffer.
    self.assertEqual(
        second["x"].data_ptr() - first["x"].data_ptr(),
        _SEQUENCE_LENGTH * first["x"].element_size(),
    )

  def test_pipe_with_callable_returns_tensors(self):
    packing_cls, kwargs = _FIRST_FIT

    ds = self._torch_ds().pipe(lambda ds: packing_cls(ds, **kwargs))

    self.assertIsInstance(ds, grain_torch.IterDataset)
    _assert_rows_equal(self, list(ds), self._expected(packing_cls, kwargs))
    self.assertIsInstance(next(iter(ds))["x"], torch.Tensor)

  def test_from_dataset_returns_tensors(self):
    packing_cls, kwargs = _FIRST_FIT
    ds = grain.MapDataset.source(_sequences(np.int64)).to_iter_dataset()

    ds = grain_torch.IterDataset.from_dataset(packing_cls(ds, **kwargs))

    _assert_rows_equal(self, list(ds), self._expected(packing_cls, kwargs))
    self.assertIsInstance(next(iter(ds))["x"], torch.Tensor)

  def test_packing_without_pipe_returns_numpy_arrays(self):
    packing_cls, kwargs = _FIRST_FIT

    ds = packing_cls(self._torch_ds(), **kwargs)

    self.assertNotIsInstance(ds, grain_torch.IterDataset)
    self.assertIsInstance(next(iter(ds))["x"], np.ndarray)

  def test_subclass_returns_tensors(self):
    class MyPacking(grain.experimental.FirstFitPackIterDataset):
      pass

    ds = self._torch_ds().pipe(MyPacking, **_FIRST_FIT[1])

    self.assertIsInstance(next(iter(ds))["x"], torch.Tensor)

  def test_other_datasets_are_not_converted(self):
    ds = (
        grain_torch.MapDataset.range(4)
        .map(lambda i: np.full((2,), i))
        .to_iter_dataset()
        .pipe(
            grain.experimental.WindowShuffleIterDataset, window_size=2, seed=0
        )
    )

    self.assertIsInstance(next(iter(ds)), np.ndarray)

  def test_non_sequence_meta_features(self):
    sequences = [
        {"x": torch.arange(n), "image": np.full((2, 2), n)} for n in (1, 2, 3)
    ]
    ds = grain_torch.MapDataset.source(sequences).to_iter_dataset()
    ds = ds.pipe(
        grain.experimental.FirstFitPackIterDataset,
        length_struct={"x": 6},
        num_packing_bins=1,
        meta_features=["image"],
    )

    (row,) = list(ds)

    self.assertEqual(row["x"].tolist(), [0, 0, 1, 0, 1, 2])
    # The images of the packed sequences are in a list, which stays a list.
    self.assertIsInstance(row["image"], list)
    self.assertLen(row["image"], 3)
    for n, image in zip((1, 2, 3), row["image"]):
      self.assertIsInstance(image, torch.Tensor)
      self.assertTrue(torch.equal(image, torch.full((2, 2), n)))

  @parameterized.named_parameters(*_PACKINGS)
  def test_checkpoint_round_trip(self, packing_cls: Any, kwargs: Any):
    ds = self._torch_ds().pipe(packing_cls, **kwargs)
    it = iter(ds)
    next(it)
    next(it)
    state = it.get_state()
    expected = [_to_numpy(row) for row in it]

    restored_it = iter(ds)
    restored_it.set_state(state)
    actual = list(restored_it)

    self.assertNotEmpty(expected)
    _assert_rows_equal(self, actual, expected)
    self.assertIsInstance(actual[0]["x"], torch.Tensor)

  def test_batch_after_packing(self):
    ds = self._torch_ds().pipe(_FIRST_FIT[0], **_FIRST_FIT[1])
    ds = ds.batch(2, drop_remainder=True)

    batch = next(iter(ds))

    self.assertIsInstance(batch["x"], torch.Tensor)
    self.assertEqual(batch["x"].shape, (2, _SEQUENCE_LENGTH))

  @parameterized.parameters(1, 2)
  def test_mp_prefetch_after_packing(self, num_workers: int):
    packing_cls, kwargs = _FIRST_FIT
    ds = self._torch_ds().pipe(packing_cls, **kwargs)
    ds = ds.mp_prefetch(
        grain_torch.MultiprocessingOptions(num_workers=num_workers)
    )

    it = iter(ds)
    rows = list(it)
    it.close()

    for row in rows:
      for key, value in row.items():
        self.assertIsInstance(value, torch.Tensor, key)
    if num_workers == 1:
      _assert_rows_equal(self, rows, self._expected(packing_cls, kwargs))
    # With more workers, each one packs its slice of the sequences, and every
    # sequence is in one of the rows.
    packed_tokens = sorted(
        torch.cat([row["x"][row["x_segment_ids"] > 0] for row in rows]).tolist()
    )
    tokens = sorted(
        np.concatenate([e["x"] for e in _sequences(np.int64)]).tolist()
    )
    self.assertEqual(packed_tokens, tokens)

  def test_execution_summary_reports_tensors(self):
    ds = (
        self._torch_ds()
        .with_options(
            grain_torch.DatasetOptions(
                execution_tracking_mode=base.ExecutionTrackingMode.STAGE_TIMING
            )
        )
        .pipe(_FIRST_FIT[0], **_FIRST_FIT[1])
    )
    it = iter(ds)
    list(it)

    summary = dataset.get_execution_summary(it)

    nodes = [summary.nodes[i] for i in sorted(summary.nodes)]
    # The output of the pipeline converts the rows of the packing iterator.
    self.assertEqual(nodes[0].name, "NumpyToTensorDatasetIterator()")
    self.assertIn("PackingDatasetIterator", nodes[1].name)
    self.assertIn("'x': 'Tensor[8]'", nodes[0].output_spec)
    self.assertIn("'x_segment_ids': 'Tensor[8]'", nodes[0].output_spec)
    self.assertIn("'x': 'int64[8]'", nodes[1].output_spec)


if __name__ == "__main__":
  absltest.main()
