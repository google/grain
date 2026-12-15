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
"""Returns the packed rows of Grain's packing datasets as PyTorch tensors."""

from __future__ import annotations

from typing import Any

from grain._src.core import tree_lib
from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats as dataset_stats
from grain._src.python.dataset.transformations import packing
from grain._src.python.dataset.transformations import packing_concat_then_split
import numpy as np

# NumPy dtypes that `torch.from_numpy` does not convert, by name, with the
# PyTorch dtype of the same name and a NumPy dtype of the same size to view the
# array as. `ml_dtypes`, which defines them, is not a dependency of Grain, so
# they are recognized by name.
_DTYPES_CONVERTED_BY_VIEW = {
    "bfloat16": np.int16,
}

# The kinds of the NumPy dtypes that PyTorch has: booleans, signed and unsigned
# integers, floating-point and complex numbers.
_KINDS_CONVERTED_BY_TORCH = frozenset("biufc")


def is_packing_dataset(ds: dataset.IterDataset[Any]) -> bool:
  """Returns whether `ds` is one of Grain's packing datasets.

  These are `FirstFitPackIterDataset`, `BestFitPackIterDataset` (both
  subclasses of `PackIterDataset`) and `ConcatThenSplitIterDataset`, and their
  subclasses.

  Args:
    ds: A `grain.IterDataset`.
  """
  return isinstance(
      ds,
      (
          packing.PackIterDataset,
          packing_concat_then_split.ConcatThenSplitIterDataset,
      ),
  )


def to_tensor(x: Any) -> Any:
  """Returns NumPy array `x` as a `torch.Tensor`, and any other `x` as is.

  The tensor shares the memory of `x` when PyTorch can do so: `x` must be
  writable, in native byte order and without negative strides. Otherwise `x` is
  copied. An array whose dtype PyTorch does not have, such as an object or
  string array, is returned as is.

  Args:
    x: A leaf of an element.
  """
  if not isinstance(x, np.ndarray):
    return x
  view_dtype = _DTYPES_CONVERTED_BY_VIEW.get(x.dtype.name)
  if view_dtype is None and x.dtype.kind not in _KINDS_CONVERTED_BY_TORCH:
    return x
  import torch  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

  array = x
  if (
      not array.flags.writeable
      or not array.dtype.isnative
      or any(stride < 0 for stride in array.strides)
  ):
    # `torch.from_numpy` would write to a read-only array through the tensor,
    # and it rejects the other arrays.
    array = np.array(array, dtype=array.dtype.newbyteorder("="))
  try:
    if view_dtype is None:
      return torch.from_numpy(array)
    return torch.from_numpy(array.view(view_dtype)).view(
        getattr(torch, x.dtype.name)
    )
  except TypeError:
    # A dtype that this version of PyTorch does not convert, such as `uint32`
    # before PyTorch 2.3.
    return x


class _NumpyToTensorDatasetIterator(dataset.DatasetIterator[Any]):
  """Iterator returning the NumPy arrays of its parent as tensors."""

  # The elements of the parent hold NumPy arrays, so this iterator records the
  # specification of its own output for the execution statistics.
  _MUTATES_ELEMENT_SPEC = True

  @dataset_stats.record_next_duration_if_output
  def __next__(self) -> Any:
    element = next(self._parent)
    with self._stats.record_self_time():
      return self._stats.record_output_spec(
          tree_lib.map_structure(to_tensor, element)
      )

  def get_state(self) -> dict[str, Any]:
    return self._parent.get_state()

  def set_state(self, state: dict[str, Any]) -> None:
    self._parent.set_state(state)

  def _get_next_index(self) -> int:
    return dataset.get_next_index(self._parent)

  def _set_next_index(self, next_index: int) -> None:
    dataset.set_next_index(self._parent, next_index)

  def __str__(self) -> str:
    return "NumpyToTensorDatasetIterator()"


class NumpyToTensorIterDataset(dataset.IterDataset[Any]):
  """Dataset returning the NumPy arrays of its parent as tensors.

  `grain.experimental.torch.IterDataset` builds it on Grain's packing datasets,
  which pack the elements into NumPy arrays. See `to_tensor` for how the arrays
  are converted.
  """

  # Same as for `_NumpyToTensorDatasetIterator`.
  _MUTATES_ELEMENT_SPEC = True

  def __iter__(self) -> dataset.DatasetIterator[Any]:
    return _NumpyToTensorDatasetIterator(self._parent.__iter__())

  def __str__(self) -> str:
    return "NumpyToTensorIterDataset()"

  @property
  def _element_spec(self) -> Any:
    # The specs of the arrays have NumPy dtypes, as the specs of the batches of
    # `grain.experimental.torch.IterDataset.batch`.
    return dataset.get_element_spec(self._parent)
