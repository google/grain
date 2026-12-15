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

import dataclasses
import time
from typing import Any, NamedTuple
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import cloudpickle
import grain
from grain._src.core import monitoring as grain_monitoring
from grain._src.core import transforms
from grain._src.core import tree_lib
import multiprocessing as mp
from grain._src.python.dataset import base
from grain._src.python.dataset import dataset
from grain._src.python.dataset import stats as dataset_stats
from grain._src.python.dataset.transformations import batch as batch_dataset
from grain._src.python.dataset.transformations import process_prefetch
from grain._src.python.dataset.transformations import random_map as random_map_dataset
from grain._src.python.ipc import shared_memory_array
import grain.experimental.torch as grain_torch
import numpy as np

torch_lib: Any = None
torch_random: Any = None
torch_pytree: Any = None
dcp: Any = None
try:
  import torch as torch_lib  # pylint: disable=g-import-not-at-top
  import torch.distributed.checkpoint as dcp  # pylint: disable=g-import-not-at-top
  from torch.func import _random as torch_random  # pylint: disable=g-import-not-at-top
  import torch.utils._pytree as torch_pytree  # pylint: disable=g-import-not-at-top
except ImportError:
  pass


class _AddOneMap(transforms.Map):

  def map(self, element: int) -> int:
    return element + 1


class _AddRandomInt(transforms.RandomMap):

  def random_map(self, element: int, rng: np.random.Generator) -> int:
    return element + int(rng.integers(0, 100))


class _Pair(NamedTuple):
  first: Any
  second: Any


@dataclasses.dataclass
class _Sample:
  img: Any
  label: Any


if torch_lib is not None:
  torch_pytree.register_dataclass(_Sample)


class _ToStructure(transforms.Map):
  """Maps an element, and its spec, to a structure of copies of it."""

  def __init__(self, make_structure: Any):
    self._make_structure = make_structure

  def map(self, element: Any) -> Any:
    return self._make_structure(element)

  def output_spec(self, input_spec: Any) -> Any:
    return self._make_structure(input_spec)


def _containers_and_shapes(tree: Any) -> Any:
  """Returns the containers of `tree`, with the shapes of its leaves."""
  if isinstance(tree, (list, tuple)):
    return type(tree).__name__, [_containers_and_shapes(x) for x in tree]
  if isinstance(tree, dict):
    return {key: _containers_and_shapes(value) for key, value in tree.items()}
  return tuple(tree.shape)


def _augment_bf16(sample: tuple[Any, int], key: Any) -> tuple[Any, int, int]:
  tensor, label = sample
  noise = torch_random.uniform(key, tensor.shape).to(torch_lib.bfloat16)
  return tensor + noise, label, torch_lib.get_num_threads()


@absltest.skipIf(
    torch_lib is None or torch_random is None,
    "PyTorch with key-based RNG is not available.",
)
class TorchDatasetEndToEndTest(parameterized.TestCase):

  def test_default_seed_depth_matches_plain_grain_exactly(self):
    add_random_int = grain_torch.TorchRandomMapWithKey(
        lambda x, key: x
        + torch_random.randint(
            key, (), low=0, high=100, dtype=torch_lib.int64
        ).item()
    )
    plain_ds = (
        grain.MapDataset.range(12)
        .seed(42)
        .shuffle()
        .slice(slice(0, 10))
        .random_map_with_key(add_random_int)
    )
    torch_ds = (
        grain_torch.MapDataset.range(12)
        .seed(42)
        .shuffle()
        .slice(slice(0, 10))
        .random_map_with_key(add_random_int)
    )
    self.assertIsInstance(torch_ds, grain.MapDataset)
    self.assertIsInstance(torch_ds, grain_torch.MapDataset)
    self.assertEqual(list(torch_ds), list(plain_ds))

  def test_random_map_matches_plain_grain_exactly(self):
    def add_random_int(x, rng):
      return x + int(rng.integers(0, 100))

    plain_ds = grain.MapDataset.range(8).seed(42)
    torch_ds = grain_torch.MapDataset.range(8).seed(42)

    map_ds = torch_ds.random_map(add_random_int)
    iter_ds = torch_ds.to_iter_dataset().random_map(add_random_int, seed=7)

    self.assertIsInstance(map_ds, grain_torch.MapDataset)
    self.assertEqual(list(map_ds), list(plain_ds.random_map(add_random_int)))
    self.assertIsInstance(iter_ds, grain_torch.IterDataset)
    self.assertEqual(
        list(iter_ds),
        list(plain_ds.to_iter_dataset().random_map(add_random_int, seed=7)),
    )

  def test_apply_random_map_matches_plain_grain_exactly(self):
    plain_ds = grain.MapDataset.range(8).seed(42)
    torch_ds = grain_torch.MapDataset.range(8).seed(42)

    map_ds = torch_ds.apply(_AddRandomInt())
    iter_ds = torch_ds.to_iter_dataset().apply(_AddRandomInt())

    self.assertIsInstance(map_ds, grain_torch.MapDataset)
    self.assertEqual(list(map_ds), list(plain_ds.apply(_AddRandomInt())))
    self.assertIsInstance(iter_ds, grain_torch.IterDataset)
    self.assertEqual(
        list(iter_ds), list(plain_ds.to_iter_dataset().apply(_AddRandomInt()))
    )

  def test_pipe_function_gets_pytorch_defaults(self):
    map_ds = grain_torch.MapDataset.range(4).pipe(lambda ds: ds.batch(2))
    iter_ds = (
        grain_torch.MapDataset.range(4)
        .to_iter_dataset()
        .pipe(lambda ds: ds.batch(2))
    )

    self.assertIsInstance(map_ds, grain_torch.MapDataset)
    self.assertIsInstance(map_ds[0], torch_lib.Tensor)
    self.assertIsInstance(iter_ds, grain_torch.IterDataset)
    self.assertIsInstance(next(iter(iter_ds)), torch_lib.Tensor)

  def test_pipe_dataset_class_matches_plain_grain_exactly(self):
    # The last `shuffle` derives its seed from `seed(42)` through the dataset
    # built by `pipe`, so it tells whether that dataset is built as in plain
    # Grain.
    plain_ds = (
        grain.MapDataset.range(12)
        .seed(42)
        .pipe(grain.experimental.WindowShuffleMapDataset, window_size=4, seed=0)
        .shuffle()
    )
    torch_ds = (
        grain_torch.MapDataset.range(12)
        .seed(42)
        .pipe(grain.experimental.WindowShuffleMapDataset, window_size=4, seed=0)
        .shuffle()
    )

    self.assertIsInstance(torch_ds, grain_torch.MapDataset)
    self.assertEqual(list(torch_ds), list(plain_ds))

  def test_pipe_mp_prefetch_function(self):
    ds = (
        grain_torch.MapDataset.source([torch_lib.zeros(8)] * 8)
        .batch(4)
        .to_iter_dataset()
        .pipe(
            grain_torch.mp_prefetch,
            grain_torch.MultiprocessingOptions(num_workers=2),
        )
    )

    self.assertIsInstance(ds, grain_torch.IterDataset)
    it = iter(ds)
    shapes = [batch.shape for batch in it]
    it.close()
    self.assertEqual(shapes, [torch_lib.Size([4, 8])] * 2)

  @parameterized.named_parameters(
      ("without_workers", 0),
      ("with_workers", 2),
  )
  def test_mp_prefetch_function_keeps_pytorch_dataset(self, num_workers):
    ds = grain_torch.MapDataset.range(4).to_iter_dataset()

    prefetched = grain_torch.mp_prefetch(
        ds, grain_torch.MultiprocessingOptions(num_workers=num_workers)
    )

    # As after the `mp_prefetch` method, `batch` collates into tensors and the
    # iterator can be checkpointed with `torch.distributed.checkpoint`.
    self.assertIsInstance(prefetched, grain_torch.IterDataset)
    it = iter(prefetched.batch(2))
    batches: list[Any] = list(it)
    it.close()
    self.assertIsInstance(it, grain_torch.DatasetIterator)
    self.assertTrue(all(isinstance(b, torch_lib.Tensor) for b in batches))
    self.assertEqual([b.tolist() for b in batches], [[0, 1], [2, 3]])

  def test_mp_prefetch_function_keeps_plain_dataset(self):
    ds = grain.MapDataset.range(4).to_iter_dataset()

    prefetched = grain_torch.mp_prefetch(
        ds, grain_torch.MultiprocessingOptions(num_workers=2)
    )

    self.assertNotIsInstance(prefetched, grain_torch.IterDataset)

  @parameterized.named_parameters(
      ("without_workers", 0),
      ("with_workers", 2),
  )
  def test_mp_prefetch_function_rejects_map_dataset(self, num_workers):
    ds: Any = grain_torch.MapDataset.range(4)

    with self.assertRaisesRegex(TypeError, "to_iter_dataset"):
      grain_torch.mp_prefetch(
          ds, grain_torch.MultiprocessingOptions(num_workers=num_workers)
      )

  @mock.patch.object(dataset_stats, "_REPORTING_PERIOD_SEC", 0.05)
  def test_execution_summary_keeps_stats_recorded_during_iteration(self):
    ds = (
        grain_torch.MapDataset.range(10)
        .map(_AddOneMap())
        .to_iter_dataset()
        .with_options(
            grain_torch.DatasetOptions(
                execution_tracking_mode=base.ExecutionTrackingMode.STAGE_TIMING
            )
        )
    )
    it = iter(ds)
    self.assertLen(list(it), 10)
    time.sleep(0.1)  # Wait for the statistics to be reported.

    summary = dataset.get_execution_summary(it)

    nodes = [summary.nodes[i] for i in sorted(summary.nodes)]
    self.assertEqual(
        [node.name.split("(")[0] for node in nodes],
        ["PrefetchDatasetIterator", "MapMapDataset", "RangeMapDataset"],
    )
    self.assertEqual(
        [node.num_produced_elements > 0 for node in nodes], [True, True, True]
    )

  @mock.patch.object(dataset_stats, "_REPORTING_PERIOD_SEC", 0.05)
  def test_execution_summary_has_no_stage_for_torch_map_dataset(self):
    torch_ds = grain_torch.MapDataset.range(10).map(_AddOneMap())
    ds = dataset.WithOptionsIterDataset(
        grain.MapDataset.concatenate([torch_ds]).to_iter_dataset(),
        base.DatasetOptions(
            execution_tracking_mode=base.ExecutionTrackingMode.STAGE_TIMING
        ),
    )
    it = iter(ds)
    self.assertLen(list(it), 10)
    time.sleep(0.1)  # Wait for the statistics to be reported.

    summary = dataset.get_execution_summary(it)

    nodes = [summary.nodes[i] for i in sorted(summary.nodes)]
    self.assertEqual(
        [node.name.split("(")[0] for node in nodes],
        [
            "PrefetchDatasetIterator",
            "MixedMapDataset[1 parents]",
            "MapMapDataset",
            "RangeMapDataset",
        ],
    )
    self.assertEqual(
        [node.num_produced_elements > 0 for node in nodes],
        [True, True, True, True],
    )

  @parameterized.named_parameters(
      ("method", lambda ds, options: ds.mp_prefetch(options)),
      (
          "function_through_pipe",
          lambda ds, options: ds.pipe(grain_torch.mp_prefetch, options),
      ),
  )
  def test_execution_summary_reports_tensor_spec_after_mp_prefetch(
      self, mp_prefetch
  ):
    ds = (
        grain_torch.MapDataset.range(4)
        .map(lambda i: torch_lib.full((8,), i, dtype=torch_lib.float32))
        .to_iter_dataset()
        .with_options(
            grain_torch.DatasetOptions(
                execution_tracking_mode=base.ExecutionTrackingMode.STAGE_TIMING
            )
        )
    )
    ds = mp_prefetch(ds, grain_torch.MultiprocessingOptions(num_workers=2))
    it = iter(ds)
    self.assertLen(list(it), 4)

    summary = dataset.get_execution_summary(it)
    it.close()

    # Tensors cross the process boundary in an internal form. The output of the
    # pipeline is reported as the tensors that it returns.
    self.assertEqual(summary.nodes[0].output_spec, "Tensor[8]")

  def test_plain_dataset_on_torch_dataset_injects_thread_prefetch_once(self):
    torch_ds = (
        grain_torch.MapDataset.range(4).to_iter_dataset().map(_AddOneMap())
    )
    ds = dataset.WithOptionsIterDataset(torch_ds, base.DatasetOptions())

    with mock.patch.object(
        dataset, "is_thread_prefetch_injection_enrolled", return_value=True
    ):
      it = iter(ds)

    # The thread prefetch is injected at the end of the pipeline only, not also
    # at the end of `torch_ds`.
    self.assertIsInstance(it, grain.experimental.ThreadPrefetchDatasetIterator)
    self.assertIsInstance(it._parent, grain_torch.DatasetIterator)  # pylint: disable=protected-access
    self.assertNotIsInstance(
        it._parent._parent,  # pylint: disable=protected-access
        grain.experimental.ThreadPrefetchDatasetIterator,
    )
    self.assertEqual(list(it), [1, 2, 3, 4])
    it.close()

  def test_batch_defaults_to_torch_collate_and_supports_element_spec(self):
    source = [
        (torch_lib.full((3,), float(i), dtype=torch_lib.bfloat16), i)
        for i in range(5)
    ]
    batched = grain_torch.MapDataset.source(source).batch(
        2, drop_remainder=True
    )
    self.assertLen(batched, 2)
    first_batch = batched[0]
    assert first_batch is not None
    imgs, labels = first_batch
    self.assertIsInstance(imgs, torch_lib.Tensor)
    self.assertEqual(imgs.dtype, torch_lib.bfloat16)
    self.assertEqual(imgs.shape, (2, 3))
    self.assertIsInstance(labels, torch_lib.Tensor)
    self.assertEqual(labels.tolist(), [0, 1])

    spec_ds = grain_torch.MapDataset.range(6).batch(2, drop_remainder=True)
    self.assertEqual(
        grain.experimental.get_element_spec(spec_ds),
        base.ShapeDtypeStruct(shape=(2,), dtype=np.int64),
    )

    unpickled = cloudpickle.loads(cloudpickle.dumps(batched))  # pylint: disable=g-unsafe-pickle-load
    imgs2, labels2 = unpickled[0]
    self.assertTrue(torch_lib.equal(imgs2, imgs))
    self.assertTrue(torch_lib.equal(labels2, labels))

  @parameterized.named_parameters(
      ("tuple", lambda x: (x, x)),
      ("list", lambda x: [x, x]),
      ("dict", lambda x: {"a": x, "b": x}),
      ("named_tuple", lambda x: _Pair(x, x)),
      ("nested", lambda x: {"a": (x, [x, (x,)]), "b": _Pair((x, x), x)}),
  )
  def test_batch_element_spec_has_structure_of_batch(self, make_structure):
    ds = (
        grain_torch.MapDataset.range(6)
        .map(_ToStructure(make_structure))
        .batch(2, drop_remainder=True)
    )

    spec = grain.experimental.get_element_spec(ds)

    self.assertEqual(
        _containers_and_shapes(spec), _containers_and_shapes(ds[0])
    )

  def test_batch_collates_types_registered_with_torch_pytree(self):
    ds = (
        grain_torch.MapDataset.range(6)
        .map(lambda i: {"sample": _Sample(torch_lib.full((3,), i), i)})
        .batch(2)
    )

    batch = ds[1]
    assert batch is not None

    self.assertIsInstance(batch["sample"], _Sample)
    self.assertTrue(
        torch_lib.equal(
            batch["sample"].img, torch_lib.tensor([[2, 2, 2], [3, 3, 3]])
        )
    )
    self.assertEqual(batch["sample"].label.tolist(), [2, 3])

  def test_end_to_end_pipeline_with_mp_prefetch_and_dcp_checkpoint(self):
    source = [
        (torch_lib.zeros((8,), dtype=torch_lib.bfloat16), i) for i in range(16)
    ]
    rank, world_size = grain_torch.get_process_index_and_count()
    ds = (
        grain_torch.MapDataset.source(source)
        .seed(42)
        .shuffle()
        .repeat(2)[rank::world_size]
        .random_map_with_key(_augment_bf16)
        .batch(4, drop_remainder=True)
        .to_iter_dataset()
        .with_options(grain_torch.DatasetOptions(min_shm_size=64))
        .mp_prefetch(grain_torch.MultiprocessingOptions(num_workers=2))
    )
    self.assertIsInstance(ds, grain_torch.IterDataset)

    it = iter(ds)
    self.assertIsInstance(it, grain_torch.DatasetIterator)
    first_imgs, first_labels, worker_threads = next(it)
    self.assertEqual(first_imgs.dtype, torch_lib.bfloat16)
    self.assertEqual(first_imgs.shape, (4, 8))
    self.assertEqual(first_labels.shape, (4,))
    # Default worker_intra_op_threads=1 caps every worker process to 1 thread.
    self.assertEqual(worker_threads.tolist(), [1, 1, 1, 1])

    next(it)
    if dcp is not None:
      ckpt_dir = self.create_tempdir().full_path
      dcp.save({"data": it}, checkpoint_id=ckpt_dir)
      expected_remaining = [
          (imgs.clone(), labels.clone()) for imgs, labels, _ in it
      ]
      it.close()

      restored_it = iter(ds)
      dcp.load({"data": restored_it}, checkpoint_id=ckpt_dir)
      actual_remaining = [
          (imgs.clone(), labels.clone()) for imgs, labels, _ in restored_it
      ]
      restored_it.close()
      self.assertLen(actual_remaining, len(expected_remaining))
      for (got_img, got_lbl), (want_img, want_lbl) in zip(
          actual_remaining, expected_remaining
      ):
        self.assertTrue(torch_lib.equal(got_img, want_img))
        self.assertTrue(torch_lib.equal(got_lbl, want_lbl))
    else:
      it.close()

  def test_apply_dispatches_random_map_with_key_and_torch_batch(self):
    class AddTorchNoise(grain_torch.TorchRandomMapWithKey):

      def random_map_with_key(self, element: int, key: Any) -> Any:
        return torch_lib.tensor(float(element)) + torch_random.uniform(key, ())

    map_ds = (
        grain_torch.MapDataset.range(4)
        .seed(7)
        .apply([_AddOneMap(), AddTorchNoise(), transforms.Batch(batch_size=2)])
    )
    self.assertIsInstance(map_ds, grain_torch.MapDataset)
    batch0 = map_ds[0]
    assert batch0 is not None
    self.assertIsInstance(batch0, torch_lib.Tensor)
    self.assertEqual(batch0.shape, (2,))

    iter_ds = (
        grain_torch.MapDataset.range(4)
        .to_iter_dataset()
        .seed(7)
        .apply([_AddOneMap(), AddTorchNoise(), transforms.Batch(batch_size=2)])
    )
    self.assertIsInstance(iter_ds, grain_torch.IterDataset)
    iter_batches = list(iter_ds)
    self.assertLen(iter_batches, 2)
    self.assertIsInstance(iter_batches[0], torch_lib.Tensor)

  def test_docstring_examples(self):
    # `MapDataset`.
    ds = (
        grain_torch.MapDataset.source([torch_lib.zeros(3)] * 8)
        .shuffle(seed=42)
        .batch(4)
    )
    first_batch = ds[0]
    assert first_batch is not None
    self.assertEqual(first_batch.shape, torch_lib.Size([4, 3]))

    # `batch`.
    for ds in (
        grain_torch.MapDataset.range(5),
        grain_torch.MapDataset.range(5).to_iter_dataset(),
    ):
      batches = list(ds.batch(batch_size=2))
      self.assertTrue(all(isinstance(b, torch_lib.Tensor) for b in batches))
      self.assertEqual([b.tolist() for b in batches], [[0, 1], [2, 3], [4]])

    # `from_dataset`.
    ds = grain_torch.MapDataset.from_dataset(grain.MapDataset.range(4))
    self.assertEqual([b.tolist() for b in ds.batch(2)], [[0, 1], [2, 3]])
    ds = grain_torch.IterDataset.from_dataset(
        grain.MapDataset.range(4).to_iter_dataset()
    )
    self.assertEqual([b.tolist() for b in ds.batch(2)], [[0, 1], [2, 3]])

    # `pipe`.
    ds = grain_torch.MapDataset.range(8).pipe(
        grain.experimental.WindowShuffleMapDataset, window_size=4, seed=0
    )
    self.assertIsInstance(ds, grain_torch.MapDataset)
    self.assertTrue(all(isinstance(b, torch_lib.Tensor) for b in ds.batch(2)))
    ds = (
        grain_torch.MapDataset.range(8)
        .to_iter_dataset()
        .pipe(
            grain.experimental.WindowShuffleIterDataset, window_size=4, seed=0
        )
    )
    self.assertIsInstance(ds, grain_torch.IterDataset)
    self.assertTrue(all(isinstance(b, torch_lib.Tensor) for b in ds.batch(2)))

    # `random_map_with_key`.
    def add_noise(x, key):
      return x + torch_random.normal(key, x.shape)

    ds = grain_torch.MapDataset.source([torch_lib.zeros(2)] * 4)
    map_ds = ds.seed(42).random_map_with_key(add_noise)
    iter_ds = ds.to_iter_dataset().seed(42).random_map_with_key(add_noise)
    for ds in (map_ds, iter_ds):
      first, second = list(ds), list(ds)
      self.assertLen(first, 4)
      for a, b in zip(first, second):
        self.assertTrue(torch_lib.equal(a, b))
      self.assertFalse(torch_lib.equal(first[0], first[1]))

    # `mp_prefetch`.
    ds = grain_torch.MapDataset.source([torch_lib.zeros(1024)] * 8).batch(4)
    ds = ds.to_iter_dataset().mp_prefetch(
        grain_torch.MultiprocessingOptions(num_workers=2)
    )
    it = iter(ds)
    self.assertEqual(next(it).shape, torch_lib.Size([4, 1024]))
    it.close()

  def test_mix_concatenate_from_dataset_and_slicing(self):
    d1 = grain_torch.MapDataset.from_dataset(dataset.MapDataset.range(0, 4))
    d2 = grain_torch.MapDataset.range(10, 14)
    mixed = grain_torch.MapDataset.mix([d1, d2])
    concat = grain_torch.MapDataset.concatenate([d1, d2])[1::2]
    self.assertIsInstance(mixed, grain_torch.MapDataset)
    self.assertIsInstance(concat, grain_torch.MapDataset)
    self.assertEqual(list(concat), [1, 3, 11, 13])

    iter_mixed = grain_torch.IterDataset.mix(
        {"a": d1.to_iter_dataset(), "b": d2.to_iter_dataset()}
    ).batch(2)
    batches = list(iter_mixed)
    self.assertTrue(all(isinstance(b, torch_lib.Tensor) for b in batches))

  def test_enable_shared_memory_output_reaches_wrapped_dataset(self):
    plain_ds = grain.MapDataset.range(4).to_iter_dataset().batch(2)
    ds = grain_torch.IterDataset.from_dataset(plain_ds)

    ds.enable_shared_memory_output()

    first_batch = next(iter(ds))
    self.assertIsInstance(first_batch, shared_memory_array.SharedMemoryArray)
    first_batch.unlink_on_del()

  def test_iter_dataset_random_map_with_key_and_state_dict_round_trip(self):
    iter_ds = (
        grain_torch.MapDataset.range(8)
        .to_iter_dataset()
        .random_map_with_key(
            lambda x, key: x
            + int(
                torch_random.randint(
                    key, (), low=0, high=10, dtype=torch_lib.int64
                ).item()
            ),
            seed=11,
        )
    )
    it = iter(iter_ds)
    head = [next(it) for _ in range(3)]
    self.assertLen(head, 3)

    state_dict = it.state_dict()
    restored = iter(iter_ds)
    restored.load_state_dict(state_dict)
    self.assertEqual(list(restored), list(it))

  def test_constructing_torch_pipeline_does_not_eagerly_import_torch(self):
    with mock.patch.dict(
        "sys.modules",
        {
            "torch": None,
            "torch.func": None,
            "torch.func._random": None,
            "torch.utils": None,
            "torch.utils.data": None,
        },
    ):
      ds = (
          grain_torch.MapDataset.range(4)
          .seed(1)
          .random_map_with_key(lambda x, key: x)
          .batch(2)
      )
      self.assertLen(ds, 2)
      with self.assertRaises(ImportError):
        _ = ds[0]


@absltest.skipIf(torch_lib is None, "PyTorch is not available.")
class TensorByteSizeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("float32", "float32", 4),
      ("bfloat16", "bfloat16", 2),
      ("uint8", "uint8", 1),
  )
  def test_estimate_byte_size_counts_tensor(self, dtype_name, itemsize):
    tensor = torch_lib.zeros((2, 3), dtype=getattr(torch_lib, dtype_name))
    self.assertEqual(tree_lib.estimate_byte_size(tensor), 2 * 3 * itemsize)

  def test_estimate_byte_size_counts_tensors_in_tree(self):
    structure = {
        "image": torch_lib.zeros((3, 4, 4), dtype=torch_lib.uint8),
        "label": torch_lib.tensor(1, dtype=torch_lib.int64),
        "text": b"abc",
        "mask": np.ones(5, dtype=np.bool_),
        "id": 7,
    }
    self.assertEqual(
        tree_lib.estimate_byte_size(structure), 3 * 4 * 4 + 8 + 3 + 5
    )

  def test_estimate_byte_size_counts_meta_tensor_by_shape_and_dtype(self):
    tensor = torch_lib.empty((4, 4), dtype=torch_lib.float16, device="meta")
    self.assertEqual(tree_lib.estimate_byte_size(tensor), 4 * 4 * 2)

  def test_estimate_byte_size_does_not_raise_for_sparse_tensor(self):
    tensor = torch_lib.zeros((4, 4)).to_sparse()
    self.assertGreaterEqual(tree_lib.estimate_byte_size([tensor, b"ab"]), 2)

  def test_source_records_bytes_read_of_tensors(self):
    ds = grain_torch.MapDataset.source(
        [torch_lib.zeros(8, dtype=torch_lib.float32)] * 4
    )
    with mock.patch.object(
        grain_monitoring, "record_bytes_read_and_latency", autospec=True
    ) as record:
      _ = ds[0]
    record.assert_called_once()
    self.assertEqual(record.call_args.kwargs["num_bytes"], 8 * 4)


def _torch_iter_dataset(start: int = 0) -> Any:
  return grain_torch.MapDataset.range(start, start + 4).to_iter_dataset()


def _interleave(ds: Any) -> Any:
  return grain.experimental.InterleaveIterDataset(
      [ds, _torch_iter_dataset(10)], cycle_length=2
  )


def _interleave_map_dataset_of_datasets(ds: Any) -> Any:
  del ds  # The interleaved datasets are made by the `map` below.
  datasets: Any = grain_torch.MapDataset.source([0, 10]).map(
      _torch_iter_dataset
  )
  return grain.experimental.InterleaveIterDataset(datasets, cycle_length=2)


def _thread_prefetch(ds: Any) -> Any:
  return grain.experimental.ThreadPrefetchIterDataset(
      ds, prefetch_buffer_size=2
  )


def _worker_num_threads(_: Any) -> int:
  return torch_lib.get_num_threads()


@absltest.skipIf(
    torch_lib is None or torch_random is None,
    "PyTorch with key-based RNG is not available.",
)
class PlainDatasetOnTorchDatasetTest(parameterized.TestCase):
  """Tests of `grain.MapDataset` and `grain.IterDataset` built on torch ones."""

  @parameterized.named_parameters(
      ("interleave", _interleave),
      ("interleave_map_dataset", _interleave_map_dataset_of_datasets),
      ("thread_prefetch", _thread_prefetch),
      (
          "nested",
          lambda ds: _thread_prefetch(_interleave(ds)).map(_AddOneMap()),
      ),
  )
  def test_batch_raises(self, make_plain_dataset):
    ds = make_plain_dataset(_torch_iter_dataset())
    self.assertNotIsInstance(ds, grain_torch.IterDataset)

    with self.assertRaisesRegex(TypeError, "`batch`.*from_dataset"):
      ds.batch(2)

  def test_batch_raises_for_map_dataset(self):
    torch_ds = grain_torch.MapDataset.range(4)
    ds = grain.MapDataset.mix([torch_ds, grain.MapDataset.range(4)])
    self.assertNotIsInstance(ds, grain_torch.MapDataset)

    with self.assertRaisesRegex(TypeError, "`batch`.*from_dataset"):
      ds.batch(2)
    with self.assertRaisesRegex(TypeError, "`batch`.*from_dataset"):
      ds.to_iter_dataset().batch(2)

  def test_apply_batch_raises(self):
    ds = _thread_prefetch(_torch_iter_dataset())

    with self.assertRaisesRegex(TypeError, "`batch`.*from_dataset"):
      ds.apply(transforms.Batch(batch_size=2))

  def test_batch_with_batch_fn_does_not_raise(self):
    ds = _thread_prefetch(_torch_iter_dataset())

    batches = list(ds.batch(2, batch_fn=np.stack))

    self.assertTrue(all(isinstance(b, np.ndarray) for b in batches))
    self.assertEqual([b.tolist() for b in batches], [[0, 1], [2, 3]])

  def test_random_map_with_key_raises_for_callable(self):
    ds = _thread_prefetch(_torch_iter_dataset())

    with self.assertRaisesRegex(
        TypeError, "`random_map_with_key`.*from_dataset"
    ):
      ds.random_map_with_key(lambda x, key: x, seed=1)

  def test_random_map_with_key_does_not_raise_for_transformation(self):
    ds = _thread_prefetch(_torch_iter_dataset())

    ds = ds.random_map_with_key(
        grain_torch.TorchRandomMapWithKey(
            lambda x, key: x
            + int(torch_random.randint(key, (), low=10, high=20))
        ),
        seed=1,
    )

    self.assertTrue(all(10 <= x < 23 for x in ds))

  @parameterized.named_parameters(
      (
          "torch_options",
          lambda: grain_torch.MultiprocessingOptions(num_workers=2),
      ),
      ("grain_options", lambda: grain.MultiprocessingOptions(num_workers=2)),
      ("default_options", lambda: None),
  )
  def test_mp_prefetch_raises(self, make_options):
    ds = _thread_prefetch(_torch_iter_dataset())

    with self.assertRaisesRegex(TypeError, "`mp_prefetch`.*from_dataset"):
      ds.mp_prefetch(make_options())

  def test_mp_prefetch_without_workers_does_not_raise(self):
    # No worker process is started, so no PyTorch behavior is lost.
    ds = _thread_prefetch(_torch_iter_dataset())

    ds = ds.mp_prefetch(grain.MultiprocessingOptions(num_workers=0))

    self.assertEqual(list(ds), [0, 1, 2, 3])

  def test_dataset_classes_raise(self):
    ds = _thread_prefetch(_torch_iter_dataset())

    with self.assertRaisesRegex(
        TypeError, "`batch`.*`BatchIterDataset`.*from_dataset"
    ):
      batch_dataset.BatchIterDataset(ds, batch_size=2)
    with self.assertRaisesRegex(
        TypeError, "`random_map_with_key`.*from_dataset"
    ):
      random_map_dataset.RandomMapWithKeyIterDataset(
          ds, lambda x, key: x, seed=1
      )
    with self.assertRaisesRegex(TypeError, "`mp_prefetch`.*from_dataset"):
      process_prefetch.ProcessPrefetchIterDataset(ds, buffer_size=1)

  def test_batch_dataset_class_with_batch_fn_does_not_raise(self):
    ds = _thread_prefetch(_torch_iter_dataset())

    ds = batch_dataset.BatchIterDataset(ds, batch_size=2, batch_fn=np.stack)

    self.assertEqual([b.tolist() for b in ds], [[0, 1], [2, 3]])

  def test_from_dataset_keeps_pytorch_defaults(self):
    ds = _thread_prefetch(_interleave(_torch_iter_dataset()))
    ds = grain_torch.IterDataset.from_dataset(ds)

    batches = list(ds.batch(2))

    self.assertTrue(all(isinstance(b, torch_lib.Tensor) for b in batches))
    self.assertEqual(
        [b.tolist() for b in batches], [[0, 10], [1, 11], [2, 12], [3, 13]]
    )

  @parameterized.named_parameters(
      (
          "from_dataset",
          lambda ds, options: grain_torch.IterDataset.from_dataset(
              ds
          ).mp_prefetch(options),
      ),
      ("function", grain_torch.mp_prefetch),
      (
          "function_through_pipe",
          lambda ds, options: ds.pipe(grain_torch.mp_prefetch, options),
      ),
  )
  def test_torch_mp_prefetch_limits_threads_of_workers(self, mp_prefetch):
    ds = _thread_prefetch(_torch_iter_dataset().map(_worker_num_threads))

    ds = mp_prefetch(ds, grain_torch.MultiprocessingOptions(num_workers=2))

    it = iter(ds)
    num_threads = list(it)
    it.close()
    self.assertEqual(num_threads, [1, 1, 1, 1])

  def test_pipe_returns_torch_dataset(self):
    ds = _torch_iter_dataset().pipe(
        grain.experimental.ThreadPrefetchIterDataset, prefetch_buffer_size=2
    )

    self.assertIsInstance(ds, grain_torch.IterDataset)
    self.assertEqual([b.tolist() for b in ds.batch(2)], [[0, 1], [2, 3]])

  def test_pipe_function_cannot_use_plain_defaults(self):
    with self.assertRaisesRegex(TypeError, "`batch`.*from_dataset"):
      _torch_iter_dataset().pipe(lambda ds: _thread_prefetch(ds).batch(2))


if __name__ == "__main__":
  absltest.main()
