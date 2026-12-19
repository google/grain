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
"""Dataset classes.

* ``MapDataset`` defines a dataset that supports efficient random access. It
  has 3 important methods:

  * ``__len__()`` returns the length of a single epoch over the dataset.

  * ``__getitem__()`` returns an element at the given positive index. The
    "true" length of a ``MapDataset`` is infinite.

  * Individual dataset elements are only evaluated when calling
    ``__getitem__()``. ``MapDataset`` s are stateless and will not hold
    elements.

* ``IterDataset`` defines a dataset that does not support efficient random
  access but can be iterated over. A ``MapDataset`` can be turned into
  a ``IterDataset`` but going from ``IterDataset`` to ``MapDataset`` is
  as expensive as materializing the whole dataset.

* ``DatasetIterator`` defines a stateful iterator of ``IterDataset``. The
  state of the iterator can be saved and restored.

Using the interfaces defined in ``collections.abc`` you can think of
``MapDataset`` as (infinite) ``Sequence``, ``IterDataset`` as ``Iterable`` and
``DatasetIterator`` as ``Iterator``.

``MapDataset`` is typically created by one of the factory methods in
``MapDatasetMeta`` (e.g. ``MapDataset.range(5)``). ``IterDataset`` is either
created by calling ``to_iter_dataset()`` on a ``MapDataset`` or by one of the
factory methods in ``IterDatasetMeta`` (e.g. ``IterDataset.mix([...])``).
"""

from __future__ import annotations

import abc
import builtins
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
import dataclasses
import functools
import json
import sys
from typing import Any, Generic, Protocol, TypeVar, Union, cast, overload, runtime_checkable
import warnings

from etils import epath
from grain._src.core import config as grain_config  # pylint: disable=g-importing-member.
from grain._src.core import monitoring
from grain._src.core import traceback_util
from grain._src.core import transforms
from grain._src.python import options as grain_options
from grain._src.python.checkpoint import base as checkpoint_base
from grain._src.python.dataset import base
from grain._src.python.dataset import stats as dataset_stats
from grain.proto import execution_summary_pb2
import numpy as np

_api_usage_counter = monitoring.Counter(
    "/grain/python/lazy_dataset/api",
    metadata=monitoring.Metadata(
        description="Lazy Dataset API initialization counter."
    ),
    fields=[("name", str)],
)

T = TypeVar("T")
S = TypeVar("S")


@dataclasses.dataclass(frozen=True, slots=True)
class ValidationRequest:
  """A request to validate an operation, as passed to `_validate_parents`.

  Attributes:
    operation: The name of the operation, such as `"batch"`. It is the name of
      the dataset method that applies the operation, if there is one.
    requester: The dataset or iterator that performs the operation and has its
      parents validate it. It passes itself while it is constructed, so only its
      type can be relied on: its attributes may not be set yet.
    arguments: The arguments of the operation by name, as they were passed to
      the requester. An argument that was not passed has its default value.
  """

  operation: str
  requester: MapDataset | IterDataset | DatasetIterator
  arguments: Mapping[str, Any] = dataclasses.field(default_factory=dict)


class _Dataset:
  """Node of a dataset tree structure that represents data transformation.

  Supports generating default seed for random transformations.
  """

  # Whether this transformation mutates parent elements. This does not affect
  # the transformation itself, only used for information purposes in statistics.
  _MUTATES_ELEMENT_SPEC = True

  def __init__(self, parents: Sequence[_Dataset]):
    super().__init__()
    # Seeds a `SeedSequence` used to generate default seeds for all
    # downstream transformations. Set by `_WithOptions{Map|Iter}Dataset`.
    self._seed_rng_seed = None
    self._parents = parents

  @functools.cached_property
  def _default_seed(self) -> int | None:
    """Should be used as a seed if no seed is provided."""
    aggregated_seed = []
    # Note that the traversal order must be determisitic.
    # pylint:  disable=protected-access
    to_visit = [(self, 0)]
    while to_visit:
      node, depth = to_visit.pop(0)
      if (node_seed := getattr(node, "_seed_rng_seed", None)) is not None:
        aggregated_seed.extend((node_seed, depth))
      else:
        to_visit.extend((n, depth + 1) for n in node._parents)  # pyrefly: ignore[bad-argument-type]
    # pylint:  enable=protected-access
    if not aggregated_seed:
      return None
    seed_sequence = np.random.SeedSequence(aggregated_seed)
    return seed_sequence.generate_state(1, dtype=np.uint32)[0]  # pyrefly: ignore[bad-return]

  def _validate_parents(self, request: ValidationRequest) -> None:
    """Validates `request` on this dataset and, recursively, on its parents.

    When a dataset or iterator is constructed, it can call
    `parent._validate_parents(request)` on its input dataset. The call reaches
    the parent, its parents, and so on, and it returns or raises before the
    constructor continues. Nothing is recorded on a dataset: a request is for
    one operation and is validated on its own.

    This implementation only forwards `request` to `_parents`. A dataset
    overrides this method to reject an operation that must not be performed
    on a dataset that is built on it: the override raises an error for it,
    and otherwise calls `super()._validate_parents(request)`, so that its
    parents validate `request` too. For example, `FilterMapDataset` rejects
    the `batch` of a `MapDataset`, because it can discard elements. An
    override that returns without calling `super()` accepts `request` for its
    parents.

    Limitations:

    * Only `_parents` is followed. A dataset that keeps its input datasets in
      another attribute does not forward `request` to them, unless it
      overrides this method to do so. A dataset that does not call `__init__`
      has no `_parents`. In both cases the validation stops there without an
      error.
    * A request goes from a dataset to its parents, never the other way: the
      datasets that are built on a dataset do not exist yet when it is
      constructed.
    * A request is validated when the requester is constructed, and not again
      when `_parents` changes afterwards, such as in `set_slice`.
    * A dataset validates one request at a time. It does not know which other
      operations are built on it, so it cannot reject a combination of them.

    To add a validation:

    1. In the constructor of the dataset or iterator that performs the
       operation, call `parent._validate_parents` with a `ValidationRequest`
       that has the name of the operation, `self` and the arguments as they
       were passed. `BatchMapDataset` does this for `batch`.
    2. In each dataset that does not support the operation, override this
       method: raise an error for a request with that `operation`, and call
       `super()._validate_parents(request)` otherwise. The rule is always
       written in the parent, as "this operation must not be built on me".
    3. If a dataset keeps its input datasets outside `_parents` and they must
       validate requests, override this method there to forward `request` to
       them.

    Args:
      request: The request to validate.
    """
    # Some datasets do not call `__init__` and thus do not have `_parents`.
    for parent in getattr(self, "_parents", ()):
      parent._validate_parents(request)  # pylint: disable=protected-access

  @property
  def _element_spec(self) -> Any:  # PyTree[ShapeDtypeStructProtocol]
    """Returns specification of the elements produced by this dataset.

    Does not instantiate iterator, perform any data reads or transformations.

    WARNING: This feature is experimental.
    """
    raise NotImplementedError(
        "`element_spec` inference is not implemented for"
        f" {self.__class__.__name__}"
    )

  # TODO: Define a more precise type signature for this method,
  # once pytype fully supports Concatenate and ParamSpec
  # (b/217789659, https://github.com/google/pytype/issues/786):
  # P = ParamSpec("P")
  # def pipe(
  #     self,
  #     func: Callable[Concatenate[Self, P], T],
  #     /,
  #     *args: P.args,
  #     **kwargs: P.kwargs,
  # ) -> T:
  def pipe(self, func: Callable[..., T], /, *args, **kwargs) -> T:
    """Syntactic sugar for applying a callable to this dataset.

    The ``pipe`` method, borrowed from ``pandas.DataFrame``, is convenient
    because it allows for using method chaining syntax in an extensible fashion,
    with transformations that are not built-in methods on ``Dataset``.

    For example, suppose you want to shuffle a dataset within a window.
    Functionality for this is available in ``WindowShuffleMapDataset``, but not
    as a method on ``MapDataset``, e.g.::

      dataset = (
          grain.experimental.WindowShuffleMapDataset(
              grain.MapDataset.range(1000),
              window_size=128,
              seed=0,
          )
          .batch(16)
      )

    This solution suffers from readability, because the shuffle transformation
    appears out of order from the data flow.

    In contrast, with ``pipe`` you can write::

      dataset = (
          grain.MapDataset.range(1000)
          .pipe(
              grain.experimental.WindowShuffleMapDataset,
              window_size=128,
              seed=0
          )
          .batch(16)
      )

    Args:
      func: The callable to apply to this dataset.
      *args: Additional positional arguments to pass to the callable.
      **kwargs: Keyword arguments to pass to the callable.

    Returns:
      The result of calling ``func(self, *args, **kwargs)``.
    """
    return func(self, *args, **kwargs)


class MapDatasetMeta(abc.ABCMeta):
  """Metaclass for ``MapDataset`` containing factory transformations."""

  def source(
      cls, source: Sequence[T] | base.RandomAccessDataSource[T]
  ) -> MapDataset[T]:
    """Returns a dataset that wraps a data source supporting random access.

    Example::

      ds = MapDataset.source(ArrayRecordDataSource(paths))

    Works with Sequence inputs as well::

      list(MapDataset.source([1, 2, 3, 4, 5])) == [1, 2, 3, 4, 5]

    Args:
      source: Data source supporting efficient random access.

    Returns:
      A MapDataset that wraps the data source and allows to chain other
      MapDataset transformations.
    """
    # Loaded lazily due to a circular dependency (dataset <-> source).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        source as source_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return source_dataset.SourceMapDataset(source)  # pyrefly: ignore[bad-argument-type]

  def range(
      cls, start: int, stop: int | None = None, step: int = 1
  ) -> MapDataset[int]:
    """Returns a dataset with a range of integers.

    Input arguments are interpreted the same way as in Python built-in
    ``range``:

    - ``range(n)`` => start=0, stop=n, step=1
    - ``range(m, n)`` => start=m, stop=n, step=1
    - ``range(m, n, p)`` => start=m, stop=n, step=p

    Example:
      Creating a dataset with a custom start, stop, and step::

        import grain

        # Create a dataset containing every second integer from 2 to 8.
        ds = grain.MapDataset.range(2, 8, 2)

        print(list(ds))
        # [2, 4, 6]

    Args:
      start: The start of the range.
      stop: The stop of the range.
      step: The step of the range.

    Returns:
      A MapDataset with a range of integers.
    """
    # Loaded lazily due to a circular dependency (dataset <-> source).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        source as source_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return source_dataset.RangeMapDataset(start, stop, step)

  def mix(
      cls,
      datasets: Sequence[MapDataset[T]],
      weights: Sequence[float] | None = None,
  ) -> MapDataset[T]:
    """Returns a dataset that mixes input datasets with the given weights.

    Length of the mixed dataset will be determined by the length of the shortest
    input dataset. If you need an infinite dateset consider repeating the
    input datasets before mixing.

    If you need to shuffle the mixed dataset while preserving the correct
    proportions, you should shuffle the input datasets before mixing.

    Example usage::

      ds1 = MapDataset.range(5)
      ds2 = MapDataset.range(7, 10)
      list(MapDataset.mix([ds1, ds2])) == [0, 7, 1, 8, 2, 9]

    Args:
      datasets: The datasets to mix.
      weights: The weights to use for mixing. Defaults to uniform weights if not
        specified.

    Returns:
      A MapDataset that represents a mixture of the input datasets according
      to the given weights.
    """
    # Loaded lazily due to a circular dependency (dataset <-> mix).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import mix
    # pylint: enable=g-import-not-at-top
    return mix.MixedMapDataset(parents=datasets, proportions=weights)

  def select_from_datasets(
      cls,
      datasets: Sequence[MapDataset[T]],
      selection_map: base.DatasetSelectionMap,
  ) -> MapDataset[T]:
    """Returns a dataset selected from the inputs accoridng to the given map.

    Allows more general types of dataset mixing than ``mix``.

    Example:
      Alternating elements from two datasets::

        import grain

        class AlternatingMap(grain.transforms.DatasetSelectionMap):

          def __len__(self):
            return 6

          def __getitem__(self, index):
            if index >= len(self):
              raise IndexError
            return index % 2, index // 2  # dataset index, index within dataset.

        # Create two input datasets.
        ds1 = grain.MapDataset.range(0, 3)
        ds2 = grain.MapDataset.range(10, 13)

        print(list(ds1))
        # [0, 1, 2]
        print(list(ds2))
        # [10, 11, 12]

        # Alternate elements from the two datasets.
        selected_ds = grain.MapDataset.select_from_datasets(
            [ds1, ds2],
            AlternatingMap()
        )

        print(list(selected_ds))
        # [0, 10, 1, 11, 2, 12]

    Args:
      datasets: The datasets to select from.
      selection_map: Mapping from index within the mixed dataset to a selected
        dataset index and index within that dataset. Length of the resulting
        dataset will be determined by the length of the ``selection_map``.

    Returns:
      A MapDataset that represents a mixture of the input datasets according
      to the given selection map.
    """
    # Loaded lazily due to a circular dependency (dataset <-> mix).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import mix
    # pylint: enable=g-import-not-at-top
    return mix.MixedMapDataset(parents=datasets, selection_map=selection_map)

  def concatenate(cls, datasets: Sequence[MapDataset[T]]) -> MapDataset[T]:
    """Returns a dataset of elements from all input datasets.

    Example usage::

      ds1 = MapDataset.range(3)
      ds2 = MapDataset.range(3, 8)
      list(MapDataset.concatenate([ds1, ds2])) == [0, 1, 2, 3, 4, 5, 6, 7]

    Args:
      datasets: The datasets to concatenate.

    Returns:
      A ``MapDataset`` that represents a concatenation of the input datasets.
      The n-th epoch of the returned dataset will be the n-th epoch of the
      component datasets.
    """
    # Loaded lazily due to a circular dependency (dataset <-> mix).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import mix
    # pylint: enable=g-import-not-at-top
    return mix.ConcatenateMapDataset(parents=datasets)


class MapDataset(_Dataset, Generic[T], metaclass=MapDatasetMeta):
  """Represents a dataset with transformations that support random access.

  Transformations do not mutate the dataset object. Instead, they return a new
  dataset. ``MapDataset`` is immutable.

  NOTE:
    ``MapDataset`` transformations such as ``.filter()`` use ``None`` to
    indicate absence of an element. Generally, the implementation of
    ``MapDataset`` transformations already handle `None` as a special case
    (e.g. by returning ``None`` as soon as ``__getitem__`` sees ``None``). This
    means the user-defined functions passed to the ``MapDataset``
    transformations do not need to explicitly handle ``None`` s.
  """

  # Whether this transformation mutates parent elements. This does not affect
  # the transformation itself, only used for information purposes in statistics.
  _MUTATES_ELEMENT_SPEC = True

  def __init__(self, parents: MapDataset | Sequence[MapDataset] = ()):
    if isinstance(parents, MapDataset):
      parents = (parents,)
    else:
      parents = tuple(parents)
    super().__init__(parents)
    self._parents = cast(Sequence[MapDataset], self._parents)
    _api_usage_counter.Increment("MapDataset")

  @property
  def parents(self) -> Sequence[MapDataset]:
    return self._parents  # pyrefly: ignore[bad-return]

  @property
  def _parent(self) -> MapDataset:
    assert len(self._parents) == 1
    return self._parents[0]  # pyrefly: ignore[bad-return]

  @abc.abstractmethod
  def __len__(self) -> int:
    """Returns length of a single epoch of this dataset."""

  @overload
  def __getitem__(self, index: builtins.slice) -> MapDataset[T]:
    ...

  @overload
  def __getitem__(self, index: int) -> T | None:
    ...

  @abc.abstractmethod
  def __getitem__(self, index):
    """Returns the element for the index or None if missing."""

  def _getitems(self, indices: Sequence[int]) -> Sequence[T | None]:
    """Returns a sequence of elements corresponding to the given indices.

    For each index in `indices`, this method retrieves the corresponding
    element. If an element is not present for a given index (e.g., it has
    been filtered out), `None` is returned in its place.

    Args:
      indices: A sequence of integer indices for which to retrieve elements.

    Returns:
      A sequence containing the retrieved elements and/or `None` for missing
      elements, maintaining the order of the input `indices`.
    """
    return [self.__getitem__(i) for i in indices]

  def apply(
      self,
      transformations: transforms.Transformation | transforms.Transformations,
  ) -> MapDataset:
    """Returns a dataset with the given transformation(s) applied.

    Syntactic sugar to avoid dispatch by transformation type.

    Example usage::

      ds = grain.MapDataset.range(5)
      ds = ds.apply([AddOne(), grain.transforms.Batch(2)])
      list(ds) == [np.ndarray([1, 2]), np.ndarray([3, 4]), np.ndarray([5])]

    Args:
      transformations: one or more transformations to apply.

    Returns:
      Dataset with the given transformations applied.
    """
    return apply_transformations(self, transformations)

  def batch(
      self,
      batch_size: int,
      *,
      drop_remainder: bool = False,
      batch_fn: Callable[[Sequence[T]], S] | None = None,
  ) -> MapDataset[S]:
    """Returns a dataset of elements batched along a new first dimension.

    Dataset elements are expected to be PyTrees.

    Example usage::

      ds = MapDataset.range(5)
      ds = ds.batch(batch_size=2)
      list(ds) == [np.ndarray([0, 1]), np.ndarray([2, 3]), np.ndarray([4])]

    Args:
      batch_size: The number of elements to batch together.
      drop_remainder: Whether to drop the last batch if it is smaller than
        batch_size.
      batch_fn: A function that takes a list of elements and returns a batch.
        Defaults to stacking the elements along a new first batch dimension.

    Returns:
      A dataset of elements with the same PyTree structure with leaves
      concatenated along the first dimension.
    """
    # Loaded lazily due to a circular dependency (dataset <-> batch).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import batch
    # pylint: enable=g-import-not-at-top
    return batch.BatchMapDataset(
        parent=self,
        batch_size=batch_size,
        drop_remainder=drop_remainder,
        batch_fn=batch_fn,
    )

  def filter(
      self, transform: transforms.Filter | Callable[[T], bool]
  ) -> MapDataset[T]:
    """Returns a dataset containing only the elements that match the filter.

    Accessing an element of the returned dataset using subscription (``ds[i]``)
    returns:

    * ``None`` if ``transform`` returned ``False``
    * the element if ``transform`` returned ``True``

    Iterating over a filtered dataset skips ``None`` elements by default.

    Example usage::

      ds = MapDataset.range(5)
      ds = ds.filter(lambda x: x % 2 == 0)
      ds[2] == 2
      ds[1] == None
      list(ds) == [0, 2, 4]

    NOTE: ``list(ds)`` converts the dataset to an ``IterDataset`` with
    ``to_iter_dataset()`` under the hood which by default skips ``None``
    elements.

    ``to_iter_dataset`` produces a warning when iterating through a filtered
    dataset if the filter removes more than 90% of the elements.
    You can adjust the threshold through
    ``grain.experimental.DatasetOptions.filter_warn_threshold_ratio`` used in
    ``WithOptionsIterDataset``. In order to produce an exception in such case
    use ``filter_raise_threshold_ratio``.

    Args:
      transform: Either a ``FilterTransform`` containing the ``filter`` method
        or a callable that takes an element and returns a boolean.

    Returns:
      A dataset of the same type containing only the elements for which the
      filter transform returns ``True``.
    """
    # Loaded lazily due to a circular dependency (dataset <-> filter).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        filter as filter_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return filter_dataset.FilterMapDataset(parent=self, transform=transform)

  def map(self, transform: transforms.Map | Callable[[T], S]) -> MapDataset[S]:
    """Returns a dataset containing the elements transformed by ``transform``.

    Example usage::

      ds = MapDataset.range(5)
      ds = ds.map(lambda x: x + 10)
      list(ds) == [10, 11, 12, 13, 14]

    Args:
      transform: Either a ``MapTransform`` containing the ``map`` method or a
        callable that takes an element and returns a new element.

    Returns:
      A dataset containing the elements of the original dataset transformed by
      ``transform``.
    """
    # Loaded lazily due to a circular dependency (dataset <-> map).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        map as map_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return map_dataset.MapMapDataset(parent=self, transform=transform)

  def map_with_index(
      self,
      transform: transforms.MapWithIndex | Callable[[int, T], S],
  ) -> MapDataset[S]:
    """Returns a dataset containing the elements transformed by ``transform``.

    The transform is called with the index of the element within the dataset
    and the element itself.

    Example usage::

      ds = MapDataset.source(["a", "b", "c", "d"])
      ds = ds.map_with_index(lambda i, x: x + str(i))
      list(ds) == ["a0", "b1", "c2", "d3"]

    Args:
      transform: Either a ``MapWithIndexTransform`` containing the
        ``map_with_index`` method or a callable that takes an index and an
        element and returns a new element.

    Returns:
      A dataset containing the elements of the original dataset transformed by
      ``transform``.
    """
    # Loaded lazily due to a circular dependency (dataset <-> map).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        map as map_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return map_dataset.MapWithIndexMapDataset(parent=self, transform=transform)

  def seed(self, seed: int) -> MapDataset[T]:
    """Returns a dataset that uses the seed for default seed generation.

    When default seed generation is enabled by calling ``ds.seed``, every
    downstream random transformation will be automatically seeded with a unique
    seed by default. This simplifies seed management, making it easier to avoid:

    - Having to provide a seed in multiple transformations.
    - Accidentally reusing the same seed across transformations.

    It is recommended to call this right after the source. ``ds.seed`` has to be
    called before any random transformations (such as ``shuffle`` or
    ``random_map`` that rely on default seed generation to control their
    seeding). Given the same seed, the pipeline is guaranteed to always use the
    same seeds for each transformation.

    WARNING: The seed for random downstream transformations is derived from the
    seed passed to ``ds.seed`` and the absolute position of the transformation
    in the pipeline. This means that if you add transformations before the
    random transformation, its seed will change. For instance, if this random
    transformation is ``shuffle``, adding a transformation before ``shuffle``
    will change its seed and data order, consequently. To avoid this, pass the
    seed to the transformation directly.

    Note about custom dataset implementations: the default seed generation is
    available through ``_default_seed``, but the private API is not guaranteed
    to be stable.

    Example 1::

      ds = ds.seed(seed).shuffle()

    ``shuffle`` will automatically derive its own seed (different from
    ``seed``).

    Example 2::

      ds = ds.seed(seed).shuffle().random_map(...)

    ``shuffle`` and ``random_map`` will each derive their own seed and the seeds
    are going to be different.

    Example 3::

      ds = ds.seed(seed).random_map(transform, seed=seed1)

    ``random_map`` will use ``seed1`` and will not be affected by ``seed``. This
    can be used to control individual transformation seeding independently from
    the rest of the pipeline.

    Example 4::

      ds = ds.seed(seed1).shuffle().seed(seed2).random_map(...)

    ``ds.seed`` only affects the downstream transformations and can be
    overridden by a subsequent ``seed`` call.
    ``shuffle`` will derive its seed from ``seed1``, ``random_map`` - from
    ``seed2`` and will not be affected by ``seed1``. This can be used to control
    your transformation seeding even if you don't own the first part of the
    pipeline.

    Example 5::

      ds1 = ds.source(...).seed(seed1).shuffle()
      ds2 = ds.source(...).seed(seed2).shuffle()
      ds = MapDataset.mix([ds1, ds2], ...).random_map(...)

    Each ``shuffle`` will derive its own seed from ``seed1`` or ``seed2``
    respectively. ``random_map`` will derive its seed from both ``seed1`` and
    ``seed2``.

    Args:
      seed: Seed to use.

    Returns:
      A dataset with elements unchanged.
    """
    return _WithSeedMapDataset(parent=self, seed=seed)

  def shuffle(self, seed: int | None = None) -> MapDataset[T]:
    """Returns a dataset with the same elements in a globally shuffled order.

    The shuffle is deterministic and will always produce the same result given
    the same seed. The seed can be either provided explicitly or set via
    ``ds.seed(seed)``. Prefer the latter if you don't need to control the
    shuffle seed individually. It allows to pass a single seed to derive seeds
    for all downstream random transformations in the pipeline.

    In multi-epoch training each epoch will be shuffled differently (i.e. the
    seed is combined with epoch number). In such case it is recommended to
    ``shuffle`` before ``repeat`` to avoid mixing elements from different
    epochs.

    Example usage::

      ds = MapDataset.range(5).shuffle()
      set(ds) == {0, 1, 2, 3, 4}
      list(ds) != [0, 1, 2, 3, 4]  # With probability (1 - 1/5!).


    Args:
      seed: An optional integer between 0 and 2**32-1 representing the seed used
        by the shuffling algorithm. If you don't need to control the shuffle
        seed individually, prefer setting the pipeline-level seed with
        ``ds.seed(seed)`` instead.

    Returns:
      A dataset containing the same elements but in a shuffled order.
    """
    # Loaded lazily due to a circular dependency (dataset <-> shuffle).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import shuffle
    # pylint: enable=g-import-not-at-top
    return shuffle.ShuffleMapDataset(parent=self, seed=seed)

  def slice(
      self,
      sl: builtins.slice | Sequence[int],
      wrap_around: bool = False,
  ) -> MapDataset[T]:
    """Returns a dataset containing only the elements with indices in ``sl``.

    For most implementations of ``MapDataset`` slicing is also available through
    subscript operator: ``list(ds.slice(slice(1, 10, 2))) == ds[1:10:2]``.

    Example usage with a slice::

      ds = MapDataset.range(5)
      list(ds.slice(slice(1, 3))) == [1, 2]
      list(ds.slice(slice(1, None, 2))) == [1, 3]

    Example usage with a sequence of indices::

      ds = MapDataset.range(10)
      list(ds.slice([3, 1, 4, 1, 5])) == [3, 1, 4, 1, 5]

    The indices sequence can also be a ``MapDataset`` of integers::

      ds = MapDataset.range(10)
      idx = MapDataset.range(3)
      list(ds.slice(idx)) == [0, 1, 2]

    Commonly used for sharding:
    ``ds = ds.slice(slice(shard_index, None, shard_count))``, or, equivalently,
    ``ds = ds[shard_index::shard_count]``.

    Args:
      sl: A ``slice`` object
        (https://docs.python.org/3/library/functions.html#slice) representing
        the slice of elements to that should constitute the returned dataset, or
        a ``Sequence[int]`` (including ``MapDataset[int]``) of indices into the
        parent dataset.
      wrap_around: If True, indices wrap modularly within the slice range. This
        is needed when transformations that do their own epoch math (like
        ``shuffle`` or ``mix``) sit between the slice and a ``repeat``.

    Returns:
      A dataset containing only the elements with indices in ``sl``.
    """
    # Loaded lazily due to a circular dependency (dataset <-> slice).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        slice as slice_dataset,
    )
    # pylint: enable=g-import-not-at-top
    if isinstance(sl, builtins.slice):
      return slice_dataset.SliceMapDataset(
          parent=self, sl=sl, wrap_around=wrap_around
      )
    return slice_dataset.ReindexMapDataset(parent=self, indices=sl)

  def random_map(
      self,
      transform: transforms.RandomMap | Callable[[T, np.random.Generator], S],
      *,
      seed: int | None = None,
  ) -> MapDataset[S]:
    """Returns a dataset containing the elements transformed by ``transform``.

    The ``transform`` is called with the element and a ``np.random.Generator``
    instance that should be used inside the ``transform`` to preserve
    determinism. The seed can be either provided explicitly or set via
    ``ds.seed(seed)``. Prefer the latter if you don't need to control the random
    map seed individually. It allows to pass a single seed to derive seeds for
    all downstream random transformations in the pipeline. The generator is
    seeded by a combination of the seed and the index of the element in the
    dataset.

    NOTE: Avoid using the provided RNG outside of the ``transform`` function
    (e.g. by passing it to the next transformation along with the data).
    The RNG is going to be reused.

    Example usage::

      ds = MapDataset.range(5)
      ds = ds.random_map(lambda x, rng: x + rng.integers(5, 10))
      set(ds).issubset(set(range(5, 15)))


    Args:
      transform: Either a ``RandomMapTransform`` containing the ``random_map``
        method or a callable that takes an element and a np.random.Generator and
        returns a new element.
      seed: An optional integer between 0 and 2**32-1 representing the seed used
        to initialize the random number generator used by ``transform``. If you
        don't need to control the shuffle seed individually, prefer setting the
        pipeline-level seed with``ds.seed(seed)`` instead.

    Returns:
      A dataset containing the elements of the original dataset transformed by
      ``transform``.
    """
    # Loaded lazily due to a circular dependency (dataset <-> random_map).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        random_map as random_map_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return random_map_dataset.RandomMapMapDataset(
        parent=self, transform=transform, seed=seed
    )

  def random_map_with_key(
      self,
      transform: transforms.RandomMapWithKey | Callable[[T, Any], S],
      *,
      seed: int | None = None,
  ) -> MapDataset[Any]:
    """Returns a dataset transformed by a random map that accepts a PRNG key.

    NOTE: This transformation is still experimental and the API may change.
    It's exposed to the public API just because there's no way to expose only to
    experimental users.

    Unlike ``random_map`` (which passes a ``np.random.Generator``),
    ``random_map_with_key`` derives a PRNG key for each element via
    ``transform.make_key_for_index(seed)`` and passes ``(element, key)`` to
    ``transform.random_map_with_key``. A key is typically a pair of integer
    seeds in a tensor, which the transform passes to the random functions of
    its backend. Plain callables ``fn(element, key)`` are wrapped in
    ``JaxRandomMapWithKey`` by default; transforms for other backends (such as
    ``TorchRandomMapWithKey``) can be passed directly.

    Example usage::

      import jax
      ds = MapDataset.range(5).seed(42)
      ds = ds.random_map_with_key(
          lambda x, key: x + int(jax.random.randint(key, (), 5, 10))
      )
      set(ds).issubset(set(range(5, 15)))

    Args:
      transform: Either a ``RandomMapWithKey`` implementation or a callable
        ``fn(element, key)`` (wrapped in ``JaxRandomMapWithKey`` by default).
      seed: An optional non-negative 64-bit integer seed. Defaults to the seed
        derived from ``ds.seed(...)``.

    Returns:
      A ``MapDataset`` containing the transformed elements.
    """
    # Loaded lazily due to a circular dependency (dataset <-> random_map).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        random_map as random_map_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return random_map_dataset.RandomMapWithKeyMapDataset(
        parent=self, transform=transform, seed=seed
    )

  def repeat(
      self, num_epochs: int | None = None, *, reseed_each_epoch: bool = True
  ) -> MapDataset[T]:
    """Returns a dataset repeating the elements of this dataset multiple times.

    Specifying ``None`` for ``num_epochs`` will repeat the dataset infinitely,
    and causes ``len(ds)`` to return ``sys.maxsize``.

    Can not be called on an infinite dataset.

    By default, random upstream transformations such as ``shuffle`` and
    ``random_map`` will be seeded differently (but deterministically) for each
    epoch. This means that each epoch will be shuffled differently. If you want
    to repeat the first epoch exactly as is, set ``reseed_each_epoch`` to
    ``False``.

    Implementation note: since ``MapDataset`` allows accessing elements past
    ``len(ds) - 1`` anyway (and uses the index modulo ``len(ds)``), this
    transformation effectively only changes the length of the dataset.

    Example usage::

      list(MapDataset.range(5).repeat(2)) == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
      ds = MapDataset.range(5).repeat()
      len(ds) == sys.maxsize
      ds[11111] == 1


    Args:
      num_epochs: Either a positive integer representing the number of times
        this dataset should be repeated or ``None`` to repeat infinitely.
      reseed_each_epoch: If True (default), all random upstream transformations
        use a seed folded with the epoch number, so that each epoch is shuffled
        and processed differently. If False, the first epoch is repeated exactly
        as is. In both cases, the random transformations are deterministic.

    Returns:
      A dataset repeating the elements of this dataset multiple times.
    """
    # Loaded lazily due to a circular dependency (dataset <-> repeat).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import repeat
    # pylint: enable=g-import-not-at-top
    return repeat.RepeatMapDataset(
        parent=self,
        num_epochs=num_epochs,
        reseed_each_epoch=reseed_each_epoch,
    )

  def to_iter_dataset(
      self,
      read_options: grain_options.ReadOptions | None = None,
      *,
      allow_nones: bool = False,
  ) -> IterDataset[T]:
    """Converts this dataset to an ``IterDataset``.

    Elements from this dataset may be processed in multiple threads.

    Note that some of the transformations are not available on ``IterDataset``.
    These are roughly transformations operating on element index such as
    ``shuffle``, ``map_with_index``, ``slice`` and ``repeat``.

    Args:
      read_options: Controls multithreading when reading the data and applying
        transformations in this dataset.
      allow_nones: Whether to allow ``None`` values in the dataset (e.g.
        produced by ``filter``). If ``False`` (the default), ``None`` values
        will be filtered out.

    Returns:
      An ``IterDataset`` with the same non- ``None`` elements as this dataset.
    """
    # Loaded lazily due to a circular dependency (dataset <-> prefetch).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import prefetch
    # pylint: enable=g-import-not-at-top
    return prefetch.PrefetchIterDataset(
        self,
        read_options=read_options or grain_options.ReadOptions(),
        allow_nones=allow_nones,
    )

  def __iter__(self) -> DatasetIterator[T]:
    return self.to_iter_dataset().__iter__()

  # pylint: disable=protected-access

  def _initialize_stats(
      self, execution_tracking_mode: base.ExecutionTrackingMode
  ) -> dataset_stats.Stats:
    """Eagerly initializes the stats object with given execution tracking mode.

    Sets the `_stats` attribute with specified execution tracking mode,
    bypassing the `_stats` cached property.
    This is beneficial when we want to initialize the stats object eagerly from
    PrefetchDatasetIterator, using the appropriate execution tracking mode from
    the grain options.

    Args:
      execution_tracking_mode: The execution tracking mode to use for the stats
        object.

    Returns:
      The initialized stats object.
    """
    if dataset_stats.stats_are_permanently_disabled():
      self._stats = dataset_stats._NULL_STATS
      return self._stats
    # There may be parent `MapDataset` nodes introduced by users that did not
    # call super init and thus don't have `_parents`.
    parents_stats = []
    if hasattr(self, "_parents"):
      for p in self._parents:
        parents_stats.append(p._initialize_stats(execution_tracking_mode))  # pyrefly: ignore[missing-attribute]
    config = dataset_stats.StatsConfig(
        name=str(self),
        transform_mutates_spec=self._MUTATES_ELEMENT_SPEC,
        iter_weakref=dataset_stats.HashableWeakRef(self),
    )
    # If the stats object has already been initialized, copy the queues from
    # the original stats object to the new stats object.
    output_spec = None
    if "_stats" in self.__dict__:
      config.stats_out_queue = self._stats._config.stats_out_queue
      config.stats_in_queues = self._stats._config.stats_in_queues
      # output spec is constructed while iterating through the dataset.
      output_spec = self._stats.output_spec
    self._stats = dataset_stats.make_stats(
        config,
        parents_stats,
        execution_tracking_mode=execution_tracking_mode,
    )
    self._stats._self_output_spec = output_spec
    return self._stats

  @functools.cached_property
  def _stats(self) -> dataset_stats.Stats:
    """Returns the Stats object for recording statistics about this dataset."""
    return self._initialize_stats(base.ExecutionTrackingMode.DISABLED)

  # pylint: enable=protected-access


def output_dataset_injector(create_iter_func: Callable[..., DatasetIterator]):
  """Injects an _OutputIterDataset to the end of the dataset pipeline.

  Args:
    create_iter_func: The function to wrap.

  Returns:
    The wrapped function.
  """

  @functools.wraps(create_iter_func)
  def wrapper(self, *args, **kwargs):
    if (
        isinstance(self, _OutputIterDataset)
        or not hasattr(self, "has_child")
        or self.has_child
    ):
      return create_iter_func(self, *args, **kwargs)
    return _OutputIterDataset(self).__iter__(*args, **kwargs)

  return wrapper


class IterDatasetMeta(abc.ABCMeta):
  """Metaclass for ``IterDataset`` containing factory transformations."""

  def mix(
      cls,
      datasets: Sequence[IterDataset[T]] | Mapping[str, IterDataset[T]],
      weights: Sequence[float] | Mapping[str, float] | None = None,
  ) -> IterDataset[T]:
    """Returns a dataset that mixes input datasets with the given weights.

    NOTE: Stops producing elements once *any* input dataset is exhausted. If
    you need an infinite mixed dateset consider repeating the input datasets
    before mixing.

    If `datasets` is a mapping, it is possible to recover from a checkpoint with
    different components and/or weights. Component states will be recoverd from
    the checkpoint by key. If a component state is not found, the component will
    start from the beginning.

    Example usage::

      ds1 = MapDataset.range(5).to_iter_dataset()
      ds2 = MapDataset.range(7, 10).to_iter_dataset()
      list(IterDataset.mix([ds1, ds2])) == [0, 7, 1, 8, 2, 9, 3]


    Args:
      datasets: The datasets to mix.
      weights: The weights to use for mixing. Defaults to uniform weights if not
        specified. If `datasets` is a mapping, `weights` must be a mapping with
        the same keys.

    Returns:
      A dataset that represents a mixture of the input datasets according to the
      given weights.
    """
    # Loaded lazily due to a circular dependency (dataset <-> mix).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import mix
    # pylint: enable=g-import-not-at-top
    return mix.MixedIterDataset(parents=datasets, proportions=weights)


class IterDataset(_Dataset, Iterable[T], metaclass=IterDatasetMeta):
  """Represents a dataset with transformations that support Iterable interface.

  Transformations do not mutate the dataset object. Instead, they return a new
  dataset. ``IterDataset`` is immutable.
  """

  def __init__(
      self,
      parents: (
          MapDataset | IterDataset | Sequence[MapDataset | IterDataset]
      ) = (),
  ):
    if isinstance(parents, (MapDataset, IterDataset)):
      parents = (parents,)
    else:
      parents = tuple(parents)
    super().__init__(parents)
    self._parents = cast(
        Sequence[Union[MapDataset, IterDataset]], self._parents
    )

    self.has_child = False
    for parent in self._parents:
      if isinstance(parent, IterDataset) and hasattr(parent, "has_child"):
        parent.has_child = True
    if not isinstance(self, _OutputIterDataset):
      _api_usage_counter.Increment("IterDataset")

  @property
  def parents(self) -> Sequence[MapDataset | IterDataset]:
    return self._parents  # pyrefly: ignore[bad-return]

  @property
  def _parent(self) -> MapDataset | IterDataset:
    assert len(self._parents) == 1, self._parents
    return self._parents[0]  # pyrefly: ignore[bad-return]

  def apply(
      self,
      transformations: transforms.Transformation | transforms.Transformations,
  ) -> IterDataset:
    """Returns a dataset with the given transformation(s) applied.

    Syntactic sugar to avoid dispatch by transformation type.

    Example usage::

      ds = grain.MapDataset.range(5).to_iter_dataset()
      ds = ds.apply([AddOne(), grain.transforms.Batch(2)])
      list(ds) == [np.ndarray([1, 2]), np.ndarray([3, 4]), np.ndarray([5])]

    Args:
      transformations: one or more transformations to apply.

    Returns:
      Dataset with the given transformations applied.
    """
    return apply_transformations(self, transformations)

  def batch(
      self,
      batch_size: int,
      *,
      drop_remainder: bool = False,
      batch_fn: Callable[[Sequence[T]], S] | None = None,
  ) -> IterDataset[S]:
    """Returns a dataset of elements batched along a new first dimension.

    Dataset elements are expected to be PyTrees.

    Example usage::

      ds = MapDataset.range(5).to_iter_dataset()
      ds = ds.batch(batch_size=2)
      list(ds) == [np.ndarray([0, 1]), np.ndarray([2, 3]), np.ndarray([4])]


    Args:
      batch_size: The number of elements to batch together.
      drop_remainder: Whether to drop the last batch if it is smaller than
        batch_size.
      batch_fn: A function that takes a list of elements and returns a batch.
        Defaults to stacking the elements along a new first batch dimension.

    Returns:
      A dataset of elements with the same PyTree structure with leaves
      concatenated along the first dimension.
    """
    # Loaded lazily due to a circular dependency (dataset <-> batch).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import batch
    # pylint: enable=g-import-not-at-top
    return batch.BatchIterDataset(
        parent=self,
        batch_size=batch_size,
        drop_remainder=drop_remainder,
        batch_fn=batch_fn,
    )

  def seed(self, seed: int) -> IterDataset[T]:
    """Returns a dataset that uses the seed for default seed generation.

    When default seed generation is enabled by calling ``ds.seed``, every
    downstream random transformation will be automatically seeded with a unique
    seed by default. This simplifies seed management, making it easier to avoid:

    - Having to provide a seed in multiple transformations.
    - Accidentally reusing the same seed across transformations.

    It is recommended to call this right after the source. ``ds.seed`` has to be
    called before any random transformations (such as ``random_map`` that rely
    on default seed generation to control their seeding). Given the same seed,
    the pipeline is guaranteed to always use the same seeds for each
    transformation.

    Note about custom dataset implementations: the default seed generation is
    available through ``_default_seed``, but the private API is not guaranteed
    to be stable.

    Example 1::

      ds = ds.seed(seed).random_map(...)

    ``random_map`` will automatically derive its own seed (different from
    ``seed``).

    Example 2::

      ds = ds.seed(seed).random_map().random_map(...)

    The first and second ``random_map`` s will each derive their own seed and
    the seeds are going to be different.

    Example 3::

      ds = ds.seed(seed).random_map(transform, seed=seed1)

    ``random_map`` will use ``seed1`` and will not be affected by ``seed``. This
    can be used to control individual transformation seeding independently from
    the rest of the pipeline.

    Example 4::

      ds = ds.seed(seed1).random_map(...).seed(seed2).random_map(...)

    ``ds.seed`` only affects the downstream transformations and can be
    overridden by a subsequent ``seed`` call.
    The first ``random_map`` will derive its seed from ``seed1``, the second
    - from ``seed2`` and will not be affected by ``seed1``. This can be used to
    control your transformation seeding even if you don't own the first part of
    the pipeline.

    Example 5::

      ds1 = ds.source(...).seed(seed2).shuffle().to_iter_dataset()
      ds2 = ds.source(...).seed(seed2).shuffle().to_iter_dataset()
      ds = IterDataset.mix([ds1, ds2], ...).random_map(...)

    Each ``shuffle`` will derive its own seed from ``seed1`` or ``seed2``
    respectively. ``random_map`` will derive its seed from both ``seed1`` and
    ``seed2``.

    Args:
      seed: Seed to use.

    Returns:
      A dataset with elements unchanged.
    """
    return _WithSeedIterDataset(parent=self, seed=seed)

  def filter(
      self, transform: transforms.Filter | Callable[[T], bool]
  ) -> IterDataset[T]:
    """Returns a dataset containing only the elements that match the filter.

    Example usage::

      ds = MapDataset.range(5).to_iter_dataset()
      ds = ds.filter(lambda x: x % 2 == 0)
      list(ds) == [0, 2, 4]


    Produces a warning if the filter removes more than 90% of the elements.
    You can adjust the threshold through
    ``grain.experimental.DatasetOptions.filter_warn_threshold_ratio`` used in
    ``WithOptionsIterDataset``. In order to produce an exception in such case
    use ``filter_raise_threshold_ratio``.

    Args:
      transform: Either a ``FilterTransform`` containing the ``filter`` method
        or a callable that takes an element and returns a boolean.

    Returns:
      A dataset of the same type containing only the elements for which the
      filter transform returns ``True`` .
    """
    # Loaded lazily due to a circular dependency (dataset <-> filter).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        filter as filter_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return filter_dataset.FilterIterDataset(parent=self, transform=transform)

  def map(self, transform: transforms.Map | Callable[[T], S]) -> IterDataset[S]:
    """Returns a dataset containing the elements transformed by ``transform``.

    Example usage::

      ds = MapDataset.range(5).to_iter_dataset()
      ds = ds.map(lambda x: x + 10)
      list(ds) == [10, 11, 12, 13, 14]

    Args:
      transform: Either a ``MapTransform`` containing the ``map`` method or a
        callable that takes an element and returns a new element.

    Returns:
      A dataset containing the elements of the original dataset transformed by
      ``transform``.
    """
    # Loaded lazily due to a circular dependency (dataset <-> map).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        map as map_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return map_dataset.MapIterDataset(parent=self, transform=transform)

  def random_map(
      self,
      transform: transforms.RandomMap | Callable[[T, np.random.Generator], S],
      *,
      seed: int | None = None,
  ) -> IterDataset[S]:
    """Returns a dataset containing the elements transformed by ``transform``.

    The ``transform`` is called with the element and a ``np.random.Generator``
    instance that should be used inside the ``transform`` to preserve
    determinism.
    The seed can be either provided explicitly or set via ``ds.seed(seed)``.
    Prefer the latter if you don't need to control the random map seed
    individually. It allows to pass a single seed to derive seeds for all
    downstream random transformations in the pipeline. The geenrator is seeded
    by a combination of the seed and a counter of elements produced by the
    dataset.

    NOTE: Avoid using the provided RNG outside of the ``transform`` function
    (e.g. by passing it to the next transformation along with the data).
    The RNG is going to be reused.

    Example usage::

      ds = MapDataset.range(5).to_iter_dataset()
      ds = ds.random_map(lambda x, rng: x + rng.integers(5, 10))
      set(ds).issubset(set(range(5, 15)))


    Args:
      transform: Either a ``RandomMapTransform`` containing the ``random_map``
        method or a callable that takes an element and a np.random.Generator and
        returns a new element.
      seed: An integer between 0 and 2**32-1 representing the seed used to
        initialize the random number generator used by ``transform``. If you
        don't need to control the transformation seed individually, prefer
        setting the pipeline-level seed with ``ds.seed(seed)`` instead.

    Returns:
      A dataset containing the elements of the original dataset transformed by
      ``transform``.
    """
    # Loaded lazily due to a circular dependency (dataset <-> random_map).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        random_map as random_map_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return random_map_dataset.RandomMapIterDataset(
        parent=self, transform=transform, seed=seed
    )

  def random_map_with_key(
      self,
      transform: transforms.RandomMapWithKey | Callable[[T, Any], S],
      *,
      seed: int | None = None,
  ) -> IterDataset[Any]:
    """Returns a dataset transformed by a random map that accepts a PRNG key.

    NOTE: This transformation is still experimental and the API may change.
    It's exposed to the public API just because there's no way to expose only to
    experimental users.

    Unlike ``random_map`` (which passes a ``np.random.Generator``),
    ``random_map_with_key`` derives a PRNG key for each element via
    ``transform.make_key_for_index(seed)`` and passes ``(element, key)`` to
    ``transform.random_map_with_key``. A key is typically a pair of integer
    seeds in a tensor, which the transform passes to the random functions of
    its backend. Plain callables ``fn(element, key)`` are wrapped in
    ``JaxRandomMapWithKey`` by default.

    Example usage::

      import jax
      ds = MapDataset.range(5).to_iter_dataset().seed(42)
      ds = ds.random_map_with_key(
          lambda x, key: x + int(jax.random.randint(key, (), 5, 10))
      )
      set(ds).issubset(set(range(5, 15)))

    Args:
      transform: Either a ``RandomMapWithKey`` implementation or a callable
        ``fn(element, key)`` (wrapped in ``JaxRandomMapWithKey`` by default).
      seed: An optional non-negative 64-bit integer seed. Defaults to the seed
        derived from ``ds.seed(...)``.

    Returns:
      An ``IterDataset`` containing the transformed elements.
    """
    # Loaded lazily due to a circular dependency (dataset <-> random_map).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        random_map as random_map_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return random_map_dataset.RandomMapWithKeyIterDataset(
        parent=self, transform=transform, seed=seed
    )

  def map_with_index(
      self, transform: transforms.MapWithIndex | Callable[[int, T], S]
  ) -> IterDataset[S]:
    """Returns a dataset of the elements transformed by the ``transform``.

    The ``transform`` is called with the index of the element in the dataset
    as the first argument and the element as the second argument.

    Example usage::

      ds = MapDataset.range(5).to_iter_dataset()
      ds = ds.map(lambda i, x: (i, 2**x))
      list(ds) == [(0, 1), (1, 2), (2, 4), (3, 8), (4, 16)]

    Args:
      transform: Either a ``MapWithIndexTransform`` containing the
        ``map_with_index`` method or a callable that takes an index and an
        element and returns a new element.

    Returns:
      A dataset containing the elements of the original dataset transformed by
      ``transform``.
    """
    # Loaded lazily due to a circular dependency (dataset <-> map).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import (
        map as map_dataset,
    )
    # pylint: enable=g-import-not-at-top
    return map_dataset.MapWithIndexIterDataset(parent=self, transform=transform)

  def prefetch(
      self, multiprocessing_options: grain_options.MultiprocessingOptions
  ) -> IterDataset[T]:
    """Deprecated, use ``mp_prefetch`` instead.

    Returns a dataset prefetching the elements in multiple processes.

    Each of the processes will process a slice of the dataset after all
    ``MapDataset`` transformations.

    WARNING: If the dataset contains many-to-one transformations (such as
    ``batch``), output of prefetch may change if you change the number of
    workers. However, it is still going to be determisitic.

    Args:
      multiprocessing_options: options for the prefetching processes.
        ``num_workers`` must be greater than 0.

    Returns:
      A dataset prefetching input elements concurrently.
    """
    warnings.warn("Please use `mp_prefetch` instead.", DeprecationWarning)
    return self.mp_prefetch(multiprocessing_options)

  def mp_prefetch(
      self,
      options: grain_options.MultiprocessingOptions | None = None,
      worker_init_fn: Callable[[int, int], None] | None = None,
      sequential_slice: bool = False,
  ) -> IterDataset[T]:
    """Returns a dataset prefetching elements in multiple processes.

    Each of the processes works on a slice of the dataset. The slicing happens
    after all ``MapDataset`` transformations (right before ``to_iter_dataset``).

    WARNING: If the dataset contains many-to-one transformations (such as
    ``filter``) or stateful transformations (such as packing), output of
    ``mp_prefetch`` may change if ``num_workers`` is changed. However, it is
    still going to be determisitic. If you need elasticity in the number of
    prefetch workers, consider moving many-to-one and stateful transformations
    to after ``mp_prefetch`` or outside of the Grain pipeline.

    NOTE: It is recommended to manually close an iterator for a pipeline that
    has ``mp_prefetch`` after use with ``it.close()`` to clean up
    multiprocessing resources. We will by default run the cleanup on garbage
    collection, but GC and its sequence is not guaranteed in CPython.

    NOTE: In free-threaded Python builds, this implementation switches to
    multithreading, ignoring ``worker_init_fn``.

    Args:
      options: options for the prefetching processes. ``options.num_workers``
        must be greater than or equal to 0. If ``options.num_workers`` is 0,
        ``mp_prefetch`` has no effect. Defaults to
        ``MultiprocessingOptions(num_workers=10)``.
      worker_init_fn: A function that is called in each worker process before
        the data is processed. The function takes two arguments: the current
        worker index and the total worker count.
      sequential_slice: a boolean indicating whether the slice for the worker
        should be sequential (consecutive at the source dataset). It is an
        experimental feature, introduced to improve performance. Note that if
        enabled, effectively shuffle is applied on the slice/worker level and
        not globally).

    Returns:
      A dataset prefetching input elements in separate processes.
    """

    options = options or grain_options.MultiprocessingOptions(num_workers=10)
    # Loaded lazily due to a circular dependency (dataset <-> process_prefetch)
    # and (dataset <-> prefetch).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import prefetch
    from grain._src.python.dataset.transformations import process_prefetch
    # pylint: enable=g-import-not-at-top
    if is_in_free_threaded_python():
      if worker_init_fn is not None:
        warnings.warn(
            "Free-threaded Python is used: `mp_prefetch` falls back to"
            " thread-based implementation and `worker_init_fn` is ignored."
        )
      return prefetch.multithread_prefetch(
          self,
          num_threads=options.num_workers,
          buffer_size=options.per_worker_buffer_size,
          sequential_slice=sequential_slice,
      )
    return process_prefetch.multiprocess_prefetch(
        self,
        num_workers=options.num_workers,
        buffer_size=options.per_worker_buffer_size,
        worker_init_fn=worker_init_fn,
        sequential_slice=sequential_slice,
    )

  def __init_subclass__(cls, **kwargs):
    super().__init_subclass__(**kwargs)
    cls.__iter__ = output_dataset_injector(cls.__iter__)

  @abc.abstractmethod
  def __iter__(self) -> DatasetIterator[T]:
    """Returns an iterator for this dataset."""


class DatasetIterator(Iterator[T], abc.ABC):
  """Stateful iterator over an ``IterDataset``.

  A ``DatasetIterator`` is typically obtained by calling ``iter()`` on an
  ``IterDataset``. Its state can be saved and restored to support
  checkpointing.

  NOTE: The methods are assumed to be thread-unsafe. Please ensure only a single
  thread can access a ``DatasetIterator`` instance.

  Example:
    Iterating through a pipeline, checkpointing mid-stream state, and cleaning
    up resources::

      import grain

      # 1. Build an IterDataset pipeline and create a DatasetIterator
      iter_ds = grain.MapDataset.range(10).batch(2).to_iter_dataset()
      ds_iter = iter(iter_ds)
      assert isinstance(ds_iter, grain.DatasetIterator)

      # 2. Consume the first batch and snapshot the iterator state
      print(f"Batch 0: {next(ds_iter)}")
      # Batch 0: [0 1]
      saved_state = ds_iter.get_state()

      # 3. Advance the iterator further
      print(f"Batch 1: {next(ds_iter)}")
      # Batch 1: [2 3]

      # 4. Advance the iterator further
      print(f"Batch 2: {next(ds_iter)})
      # Batch 2: [4 5]

      # 5. Restore the saved state to replay from Batch 1
      ds_iter.set_state(saved_state)
      print(f"Replayed Batch 1: {next(ds_iter)}")
      # Replayed Batch 1: [2 3]

      # 5. Explicitly close the iterator when done
      ds_iter.close()
  """

  # Whether this transformation mutates parent elements. This does not affect
  # the transformation itself, only used for information purposes in statistics.
  _MUTATES_ELEMENT_SPEC = True

  def __init__(
      self,
      parents: DatasetIterator | Sequence[DatasetIterator] = (),
  ):
    """Initializes a DatasetIterator.

    Args:
        parents: The parent iterator or sequence of parent iterators.
    """
    super().__init__()
    if isinstance(parents, DatasetIterator):
      self._parents = (parents,)
    else:
      self._parents = tuple(parents)
    if self._parents:
      self._ctx: base.IteratorContext = self._parents[0]._ctx
      # Merge the context from all parents.
      to_visit = list(self._parents[1:])
      for parent in to_visit:
        self._ctx.merge(parent._ctx)
      # Update the context in the parent iterator trees.
      while to_visit:
        current = to_visit.pop()
        current._ctx = self._ctx
        to_visit.extend(current._parents)
    else:
      self._ctx: base.IteratorContext = base.IteratorContext()
    self._closed = False

  @property
  def _parent(self) -> DatasetIterator:
    assert len(self._parents) == 1, self._parents
    return self._parents[0]

  def __iter__(self) -> DatasetIterator[T]:
    """Returns the iterator instance itself."""
    return self

  def __init_subclass__(cls, **kwargs):
    """Wraps each concrete ``__next__`` with the closed-iterator check.

    Enforces the post-``close()`` contract documented on :meth:`close` for
    every iterator implementation, including transformations defined in other
    modules, without requiring each subclass to call ``_assert_not_closed``.
    """
    super().__init_subclass__(**kwargs)
    next_impl = cls.__dict__.get("__next__")
    if next_impl is None:
      return

    @functools.wraps(next_impl)
    def next_with_closed_check(self):
      self._assert_not_closed()
      return next_impl(self)

    cls.__next__ = next_with_closed_check

  # __next__ abstract method since we inherit from Iterator[T].

  @abc.abstractmethod
  def get_state(self) -> dict[str, Any]:
    """Returns the current state of the iterator.

    We reserve the right to evolve the state format over time. The states
    returned from this method are only guaranteed to be restorable by the same
    version of the code that produced them.

    Implementation Note: It is recommended that iterator implementations always
    produce states with the same shapes and types throughout the lifetime of the
    iterator. Some frameworks rely on this property to perform checkpointing,
    and all standard library iterators are compliant. It is also recommended to
    produce state values that support shapes and types, e.g. using ``np.int64``
    instead of ``int``. The standard library iterators are not currently
    compliant with this recommendation.

    Users can also use :py:class:`grain.checkpoint.CheckpointSave` (which
    calls this function) to save the model and the iterator in a bundle when
    using Orbax.
    """

  @abc.abstractmethod
  def set_state(self, state: dict[str, Any]) -> None:
    """Sets the current state of the iterator.

    Restores the internal execution state of this iterator and its parent
    iterators in-place, allowing iteration to resume from the exact step where
    ``get_state()`` was called without re-creating the iterator.

    Users can also use :py:class:`grain.checkpoint.CheckpointRestore` (which
    calls this function) to restore the model and the iterator in a bundle when
    using Orbax.

    Args:
      state: A dictionary containing the serialized iterator state previously
        produced by ``get_state()``.
    """

  ### BEGIN Orbax checkpointing API.
  # See orbax.checkpoint.v1.handlers.StatefulCheckpointable for more details.
  # See https://orbax.readthedocs.io/en/latest/ for usage examples.

  async def save(
      self, directory: checkpoint_base.PathAwaitingCreation
  ) -> Awaitable[None]:
    """Saves the iterator state to a directory.

    The current state (`get_state`) is used for saving, so any updates to the
    state after returning from this method will not affect the saved checkpoint.

    Args:
      directory: A path in the process of being created. Must call
        await_creation before accessing the physical path.

    Returns:
      A coroutine that has not been awaited. This is called by Orbax in a
      background thread to perform I/O without blocking the main thread.
    """
    state = json.dumps(self.get_state(), indent=4)
    return checkpoint_base.background_save(directory, state)

  async def load(self, directory: epath.Path) -> Awaitable[None]:
    """Loads the iterator state from a directory.

    The state may be loaded and set in a background thread. The main thread
    should not alter the state content while the load is in progress.

    Args:
      directory: The directory to load the state from.

    Returns:
      A coroutine that has not been awaited. This is called by Orbax in a
      background thread to perform I/O without blocking the main thread.
    """

    def set_state_fn(state: str):
      self.set_state(json.loads(state))

    return checkpoint_base.background_load(directory, set_state_fn)

  ### END Orbax checkpointing API.

  def start_prefetch(self) -> None:
    """Starts processing elements in the first asynchronous parent iterator.

    Useful when the iterator can be created in advance but the elements are not
    needed immediately. For instance, when recovering iterator and model from a
    checkpoint, recover the iterator first, call ``start_prefech`` and then
    recover the model. This way the time to get the first batch from the
    iterator will be partially or fully hidden behind the time it takes to
    recover the model.

    This method is idempotent and safe to call multiple times.
    """
    for parent in self._parents:
      parent.start_prefetch()

  def close(self) -> None:
    """Closes the iterator and releases resources.

    This method is idempotent and safe to call multiple times.
    After calling ``close``, the iterator will raise ``ValueError`` on any
    subsequent calls to ``__next__``.

    Recursively closes all parent iterators in the pipeline to ensure complete
    resource cleanup.

    NOTE: Resource cleanup occurs via ``__del__`` when the iterator is garbage
    collected, but since garbage collection is not guaranteed in CPython, this
    method can be called explicitly to ensure explicit blocking cleanup.
    """
    if self._closed:
      return
    self._closed = True
    for parent in self._parents:
      parent.close()

  def _assert_not_closed(self) -> None:
    # `getattr` keeps this robust for lightweight iterator subclasses that do
    # not call `super().__init__` (and therefore never set `_closed`). Such
    # iterators are not considered closed.
    if getattr(self, "_closed", False):
      raise ValueError(f"Trying to advance a closed iterator: '{self}'.")

  # pylint: disable=protected-access

  def _initialize_stats(
      self, execution_tracking_mode: base.ExecutionTrackingMode
  ) -> dataset_stats.Stats:
    """Eagerly initializes the stats object with given execution tracking mode.

    Sets the `_stats` attribute with specified execution tracking mode,
    bypassing the `_stats` cached property.
    This is beneficial when we want to initialize the stats object eagerly from
    PrefetchDatasetIterator, using the appropriate execution tracking mode from
    the grain options.

    Args:
      execution_tracking_mode: The execution tracking mode to use for the stats
        object.

    Returns:
      The initialized stats object.
    """
    if dataset_stats.stats_are_permanently_disabled():
      self._stats = dataset_stats._NULL_STATS
      return self._stats
    parent_stats = [
        p._initialize_stats(execution_tracking_mode) for p in self._parents
    ]
    config = dataset_stats.StatsConfig(
        name=str(self),
        transform_mutates_spec=self._MUTATES_ELEMENT_SPEC,
        iter_weakref=dataset_stats.HashableWeakRef(self),
    )
    # If the stats object has already been initialized, copy the queues from
    # the original stats object to the new stats object.
    output_spec = None
    if "_stats" in self.__dict__:
      config.stats_out_queue = self._stats._config.stats_out_queue
      config.stats_in_queues = self._stats._config.stats_in_queues
      # output spec is constructed while iterating through the dataset.
      output_spec = self._stats.output_spec
    self._stats = dataset_stats.make_stats(
        config,
        parent_stats,
        execution_tracking_mode=execution_tracking_mode,
    )
    self._stats._self_output_spec = output_spec
    return self._stats

  @functools.cached_property
  def _stats(self) -> dataset_stats.Stats:
    """Returns the Stats object for recording statistics about this dataset."""
    return self._initialize_stats(
        self._ctx.dataset_options.execution_tracking_mode  # pyrefly: ignore[bad-argument-type]
    )

  def _set_next_index(self, index: int) -> None:
    """Sets the next index for the dataset iterator.

    Note: This index is the index of the element that will be produced next by
    the iterator. Implementations of this method should not process any data. If
    advancing to the index without processing is not possible (e.g. for filter
    and packing), then the implementation should raise a ValueError.

    Args:
      index: The index of the next element to be produced.
    """

    raise NotImplementedError

  def _get_next_index(self) -> int:
    """Returns the next index for the dataset iterator.

    Note: This index is the index of the element that will be produced next by
    the iterator.

    Returns:
      The index of the next element to be produced.
    """

    raise NotImplementedError

  # pylint: enable=protected-access

  def __del__(
      self,
      # Bound when the method is defined: the globals of this module may already
      # be cleared when the interpreter is finalizing.
      is_finalizing: Callable[[], bool] = sys.is_finalizing,
  ):
    if is_finalizing():
      # The modules that `close` needs may already be torn down. The worker
      # processes are closed before, when the interpreter exits, and the
      # threads are daemon threads.
      return
    self.close()


class _WithSeedMapDataset(MapDataset[T]):
  """Holds seed used by downstream transformations."""

  _MUTATES_ELEMENT_SPEC = False

  def __init__(self, parent: MapDataset[T], *, seed: int):
    super().__init__(parent)
    self._seed_rng_seed = seed

  def __len__(self) -> int:
    return self._parent.__len__()

  def _getitems(self, indices: Sequence[int]):
    return self._parent._getitems(indices)  # pylint: disable=protected-access

  def __getitem__(self, index):
    if isinstance(index, slice):
      return self.slice(index)
    return self._parent[index]

  def __str__(self):
    return "WithOptionsMapDataset"

  @property
  def _element_spec(self) -> Any:
    return get_element_spec(self._parent)


class _WithSeedIterDataset(IterDataset[T]):
  """Holds seed used by downstream transformations."""

  def __init__(self, parent: IterDataset[T], *, seed: int):
    super().__init__(parent)
    self._seed_rng_seed = seed

  def __iter__(self) -> DatasetIterator[T]:
    return self._parent.__iter__()

  def __str__(self):
    return "WithOptionsIterDataset"

  @property
  def _element_spec(self) -> Any:
    return get_element_spec(self._parent)


class WithOptionsIterDataset(IterDataset[T]):
  """Applies options to transformations in the pipeline.

  The options will apply to all transformations in the pipeline (before and
  after `WithOptionsIterDataset`). The options can be set multiple times in the
  pipeline, in which case they are merged. If the same option is set multiple
  times, the latest value takes precedence.

  Example::

    ds = MapDataset.range(5).to_iter_dataset()
    ds = WithOptionsIterDataset(
          ds,
          DatasetOptions(
              filter_warn_threshold_ratio=0.6,
              filter_raise_threshold_ratio=0.8,
          ),
        )
    ds = ds.filter(...)
    ds = WithOptionsIterDataset(
          ds,
          DatasetOptions(filter_warn_threshold_ratio=0.7),
        )
    ds = ds.filter(...)

  In this case, the options will be::

    filter_warn_threshold_ratio=0.7
    filter_raise_threshold_ratio=0.8
  """

  def __init__(self, parent: IterDataset[T], options: base.DatasetOptions):
    super().__init__(parent)
    self.options = options

  def __iter__(self) -> DatasetIterator[T]:
    """Returns an iterator for the dataset.

    Propagates the options through the pipeline ensuring there's a single merged
    options object. Depending on the options, may apply iterator
    transformations.
    """
    result = self._parent.__iter__()
    # The parent iterator options are merged from the entire subtree. Merge
    # them with the latest options and update the subtree options.
    options = self.options.merge(result._ctx.dataset_options)
    result._ctx.dataset_options = options
    return result

  def __str__(self):
    return f"WithOptionsIterDataset(options={self.options})"

  @property
  def _element_spec(self) -> Any:
    return get_element_spec(self._parent)


def traceback_filter_mode() -> str:
  """Returns the traceback filter mode."""
  return grain_config.config.get_or_default("py_traceback_filtering")


def is_thread_prefetch_injection_enrolled() -> bool:
  """Returns whether thread prefetch injection experiment is enrolled."""
  return False


class _OutputIterDataset(IterDataset[T]):
  """Dataset that is injected at the end of every pipeline."""

  def __iter__(self) -> DatasetIterator[T]:
    """Performs injections that need to happen at the end of the pipeline."""

    # Loaded lazily due to a circular dependency (dataset <-> prefetch and
    # dataset <-> process_prefetch).
    # pylint: disable=g-import-not-at-top
    from grain._src.python.dataset.transformations import prefetch
    from grain._src.python.dataset.transformations import process_prefetch
    # pylint: enable=g-import-not-at-top
    iterator = self._parent.__iter__()
    is_dataloader_pipeline = getattr(
        getattr(iterator, "_ctx", None), "is_dataloader_pipeline", False
    )  # pylint: disable=protected-access
    if (
        not is_dataloader_pipeline
        and not process_prefetch.is_in_worker_process()
    ):
      # `is_thread_prefetch_injection_enrolled()` also records the eligibility
      # signal for `EXP_thread_prefetch_injection`, so it must stay last in this
      # conditional chain: only pipelines that pass the eligibility checks can
      # be affected by the experiment and should be counted.
      if (
          not prefetch.is_prefetch_iterator(iterator)
          and is_thread_prefetch_injection_enrolled()
      ):
        try:
          iterator = prefetch.ThreadPrefetchDatasetIterator(iterator, 1)
        except AttributeError:
          # Some legacy iterators do not implement the `get_state` method.
          pass

    filter_mode = traceback_filter_mode()
    if filter_mode != "off":
      # pytype's ParameterizedClass (i.e. the type of
      # DatasetIterator[T]) currently doesn't properly support setting
      # attributes, so we cast to a non-parameterized type as a workaround.
      cast(DatasetIterator, iterator).__class__.__next__ = (
          traceback_util.run_with_traceback_filter(iterator.__class__.__next__)
      )

    return iterator


_ConsistentDatasetType = TypeVar(
    "_ConsistentDatasetType", MapDataset, IterDataset
)


def apply_transformations(
    ds: _ConsistentDatasetType,
    transformations: transforms.Transformation | transforms.Transformations,
) -> _ConsistentDatasetType:
  """Applies transformations to a dataset.

  DEPRECATED: Use `ds.apply(transformations)` instead.

  Args:
    ds: `MapDataset` or `IterDataset` to apply the transformations to.
    transformations: one or more transformations to apply.

  Returns:
    Dataset of the same type with transformations applied.
  """
  if not isinstance(transformations, Sequence):
    transformations = (transformations,)
  for transformation in transformations:
    match transformation:
      case transforms.Batch():
        ds = ds.batch(  # pyrefly: ignore[bad-assignment]
            transformation.batch_size,
            drop_remainder=transformation.drop_remainder,
            batch_fn=transformation.batch_fn,
        )
      case transforms.Map():
        ds = ds.map(transformation)  # pyrefly: ignore[bad-assignment]
      case transforms.RandomMap():
        ds = ds.random_map(transformation)  # pyrefly: ignore[bad-assignment]
      case transforms.RandomMapWithKey():
        ds = ds.random_map_with_key(transformation)  # pyrefly: ignore[bad-assignment]
      case transforms.MapWithIndex():
        ds = ds.map_with_index(transformation)  # pyrefly: ignore[bad-assignment]
      case transforms.FlatMap():
        # Loaded lazily due to a circular dependency (dataset <-> flatmap).
        # pylint: disable=g-import-not-at-top
        from grain._src.python.dataset.transformations import flatmap
        # pylint: enable=g-import-not-at-top
        if isinstance(ds, MapDataset):
          ds = flatmap.FlatMapMapDataset(ds, transformation)  # pyrefly: ignore[bad-assignment]
        else:
          ds = flatmap.FlatMapIterDataset(ds, transformation)  # pyrefly: ignore[bad-assignment]
      case transforms.Filter():
        ds = ds.filter(transformation)
      case _:
        raise NotImplementedError(
            f"Transformation type: {transformation} is not supported."
        )
  return ds


def get_execution_summary(
    ds: DatasetIterator,
) -> execution_summary_pb2.ExecutionSummary:
  """Returns the execution summary for the dataset."""
  # pylint: disable=protected-access
  execution_stats = ds._stats
  if not isinstance(execution_stats, dataset_stats._ExecutionStats):
    raise ValueError(
        "Set `grain_py_debug_mode` or set `execution_tracking_mode` in grain"
        " options to `STAGE_TIMING` to enable execution statistics collection."
    )
  return execution_stats._get_execution_summary()
  # pylint: enable=protected-access


def get_element_spec(
    ds: MapDataset | IterDataset,
) -> Any:  # PyTree[ShapeDtypeStructProtocol]
  """Returns specification of the elements produced by this dataset.

  Does not instantiate iterator, perform any data reads or transformations.

  Example:
    Inspecting the element spec of a dataset before and after batching::

      import grain

      ds = grain.MapDataset.range(6)
      spec = grain.experimental.get_element_spec(ds)
      print(spec.shape)
      # ()
      print(spec.dtype)
      # <class 'numpy.int64'>

      batched_ds = ds.batch(batch_size=2, drop_remainder=True)
      batched_spec = grain.experimental.get_element_spec(batched_ds)
      print(batched_spec.shape)
      # (2,)
      print(batched_spec.dtype)
      # <class 'numpy.int64'>

  Args:
    ds: `MapDataset` or `IterDataset` to get the element spec from.

  Returns:
    A PyTree of `ShapeDtypeStruct` describing the shape and dtype of elements
    produced by the dataset.
  """
  return ds._element_spec  # pylint: disable=protected-access


def set_next_index(ds_iter: DatasetIterator, index: int) -> None:
  """Sets the next index for the dataset iterator."""
  return ds_iter._set_next_index(index)  # pylint: disable=protected-access


def get_next_index(ds_iter: DatasetIterator) -> int:
  """Returns the next index for the dataset iterator."""
  return ds_iter._get_next_index()  # pylint: disable=protected-access


def is_in_free_threaded_python() -> bool:
  """Returns whether Python is running in free-threaded mode."""
  return hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()  # pylint: disable=protected-access


@runtime_checkable
class SupportsInPlaceSlicing(Protocol):
  """Datasets that support mutation by setting the processed data slice."""

  def set_slice(self, sl: slice, sequential_slice: bool = False) -> None:
    ...


@runtime_checkable
class SupportsSlicedStateManagement(Protocol):
  """Iterators that support setting a sliced state.

  This protocol is used to support elastic resizing of iterators.
  """

  def get_shard_states(self) -> Sequence[Any]:
    """Returns the states of all shards managed by this iterator.

    Used for elastic resizing to capture the current progress of each
    shard.
    """
    ...

  def set_shard_states(self, shard_states: Sequence[Any]) -> None:
    """Sets the states of all shards managed by this iterator.

    Used for elastic resizing to restore the progress of each shard.

    Args:
      shard_states: A sequence of dictionaries, one for each shard. Each dict
        must contain 'exhausted' key with value bool indicating if the shard is
        exhausted and 'state' key with value Any representing the state of the
        shard.
    """
    ...


def set_slice(
    ds: MapDataset | IterDataset,
    sl: slice,
    sequential_slice: bool = False,
) -> None:
  """Sets data slice for the given `MapDataset` or `IterDataset` in place.

  WARNING: mutates the dataset object. Must only be used on dataset object copy.

  Applies recursively for parents.

  Args:
   ds: `MapDataset` or `IterDataset` to apply slice to.
   sl: slice to apply.
   sequential_slice: whether to apply sequential slicing.
  """
  if isinstance(ds, SupportsInPlaceSlicing):
    ds.set_slice(sl, sequential_slice)
    return
  if not ds.parents:
    if isinstance(ds, MapDataset):
      raise ValueError(f"Cannot slice `MapDataset` source. {type(ds)}")
    else:
      raise ValueError(f"Cannot slice `IterDataset` source. {type(ds)}")
  for parent in ds.parents:
    set_slice(parent, sl, sequential_slice)


def find_shard_states(it: DatasetIterator) -> Sequence[Any]:
  """Returns the shard states for the given dataset iterator."""
  if isinstance(it, SupportsSlicedStateManagement):
    return it.get_shard_states()
  if not hasattr(it, "_parents"):
    return []
  parent_shard_states = []
  # Access the iterators parents to get the parents of the iterator.
  for parent in it._parents:  # pylint: disable=protected-access
    parent_shard_states.append(find_shard_states(parent))
  return list(zip(*parent_shard_states))


def set_shard_states(it: DatasetIterator, shard_states: Sequence[Any]) -> None:
  """Sets the shard states for the given dataset iterator."""
  if isinstance(it, SupportsSlicedStateManagement):
    it.set_shard_states(shard_states)
    return
  if not hasattr(it, "_parents"):
    raise ValueError(f"Iterator {it} does not support elastic resizing.")
  if not shard_states:
    return
  unzipped_states = list(zip(*shard_states))
  # Access the iterators parents to set the parents of the iterator.
  if len(it._parents) != len(unzipped_states):  # pylint: disable=protected-access
    raise ValueError(
        f"Iterator has {len(it._parents)} parents but shard states have"  # pylint: disable=protected-access
        f" {len(unzipped_states)} elements."
    )
  for parent, states in zip(it._parents, unzipped_states):  # pylint: disable=protected-access
    set_shard_states(parent, states)
