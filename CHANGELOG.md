# Change log

The change log file hosting all releases with lists of new features and breaking
changes. Best viewed [here](https://google-grain.readthedocs.io/en/latest/changelog.html).

## Unreleased

* New features:
  * Added `MapDataset.random_map_with_key` and
    `IterDataset.random_map_with_key`, which pass a deterministic per-element
    PRNG key (typically a pair of integer seeds in a tensor) to the transform,
    along with the `grain.transforms.RandomMapWithKey` protocol and
    `grain.transforms.JaxRandomMapWithKey` (the default for plain callables).\
    NOTE: These APIs are experimental and the API and implementation may change.
  * `FirstFitPackIterDataset` and `BestFitPackIterDataset` accept
    array-likes, such as `torch.Tensor`s, and pack them into NumPy
    buffers, instead of failing with a bare `AssertionError`.
  * Added `densification_tries` to `FirstFitPackIterDataset`,
    `BestFitPackIterDataset`, and C++ `PackIterator` to support first-fit
    decreasing repacking when an element does not fit in the current batch.
  * Added the experimental `grain.experimental.torch` module for PyTorch
    pipelines:
    - `TorchRandomMapWithKey`, a `RandomMapWithKey` that passes a
      deterministic per-element PyTorch PRNG key (`torch.func._random`) to the
      transform.
    - `get_process_index_and_count`, which returns the process rank and count
      from `torch.distributed`, and `IteratorCheckpointWrapper`, which saves
      and restores iterator state per rank with `torch.distributed.checkpoint`.
    - `MultiprocessingOptions` and `mp_prefetch`. Each worker process is
      limited to one PyTorch intra-op thread by default
      (`worker_intra_op_threads`), and CPU tensors are passed between processes
      through Grain's shared memory, so `DatasetOptions.min_shm_size` applies
      to them.
    - `MapDataset`, `IterDataset` and `DatasetIterator`, which provide the
      Dataset API with PyTorch defaults: `random_map_with_key` passes PyTorch
      keys, `random_map` passes a NumPy generator as in plain Grain,
      `batch` uses `torch.utils.data.default_collate`, `mp_prefetch`
      applies the behavior above, and iterators implement `state_dict` and
      `load_state_dict` for `torch.distributed.checkpoint`.
    - `batch`, `random_map_with_key` and `mp_prefetch` raise an error on a
      `grain.MapDataset` or `grain.IterDataset` that is built on a
      `grain.experimental.torch` dataset, for example by
      `InterleaveIterDataset`, rather than silently use the defaults of plain
      Grain. Use `pipe` or `from_dataset` to keep the PyTorch defaults.
    - `batch` also collates the types registered with
      `torch.utils._pytree`, such as dataclasses registered with
      `register_dataclass`, into a batch of the same type.
    - `mp_prefetch` passes the instances of classes defined in `__main__`
      with `cloudpickle`, and raises a `pickle.PicklingError` for an
      element that cannot be pickled, instead of silently dropping it.
    - `mp_prefetch` and the element spec of `batch` traverse the types
      registered with `torch.utils._pytree`, such as dataclasses registered
      with `register_dataclass`, which Grain's own traversal treats as leaves:
      `mp_prefetch` passes their tensors and arrays through shared memory
      instead of copying them, also for classes defined in `__main__`.
    - `device_put`, the PyTorch counterpart of
      `grain.experimental.device_put`, which prefetches elements and copies
      their tensors to a PyTorch device, on a side CUDA stream for GPUs.
    - `FirstFitPackIterDataset`, `BestFitPackIterDataset` and
      `ConcatThenSplitIterDataset` that are applied with `pipe` return their
      packed rows as `torch.Tensor`s, which share the memory of the NumPy
      arrays that they pack into, instead of NumPy arrays.
    - For a CUDA device, `device_put` makes the `batch` that it prefetches
      from collate straight into pinned memory, so that the batches are not
      copied to pinned memory before the copy to the GPU. Batches collated in
      `mp_prefetch` worker processes are not pinned. Since pinned memory
      cannot be swapped out, batches are not pinned either if the prefetch
      buffers before `device_put` can hold more than `cpu_buffer_size` of
      them, e.g. after `to_iter_dataset` with its default `ReadOptions`.
  * The "Build and Publish Release" and "Build and Publish Nightly" GitHub
    workflows accept an optional `release_version` input that overrides the
    package version in `pyproject.toml` when they are run manually. Nightly
    builds still append `.devYYYYMMDD` to it.

* Breaking changes:

* Deprecations:

* Bug fixes:
  * `MapDataset.mix` now normalizes positive integer weights exactly before
    truncating them. For weights affected by the old rounding (such as
    `(97, 194)`), sample order and epoch length can change. Checkpoints from
    `MapDataset.mix(...).to_iter_dataset()` save an index, so restoring one
    mid-epoch across the upgrade can repeat or skip samples. Finish that epoch
    on the version that wrote the checkpoint or restart the epoch on the
    new version.
  * Fixed `ElasticIterator.close()` not closing the underlying iterator because
    it checked for `"_base_iterator"` instead of the cached property
    `"base_iterator"`.
  * Fixes exception and traceback reference cycles in
    `ThreadPrefetchDatasetIterator`, `ProcessPrefetchDatasetIterator`, and
    `reconstruct_traceback` so exhausted and errored iterators (and their
    buffered batches) are freed immediately by reference counting rather than
    waiting for cyclic GC.
  * Fixes `mp_prefetch` workers starting one after another instead of in
    parallel when the iterator state is read or set before `next()` (e.g.
    under a `ThreadPrefetchIterDataset` / `grain.experimental.device_put`,
    when restoring a checkpoint, or after `start_prefetch()` / `next()`).
    `InterleaveDatasetIterator` now starts all sub-iterators in parallel on
    the next `next()` call after `get_state()` / `set_state()`.
  * Fixes closing a `ProcessPrefetchDatasetIterator` taking 25 seconds per
    worker when the worker had more buffered output than fits in a pipe. The
    worker could not exit and was killed after a timeout.
  * Fixed `ThreadPrefetchDatasetIterator.start_prefetch` starting a prefetch
    thread when `prefetch_buffer_size` is 0. The thread and `__next__` then
    read from the parent iterator at the same time, which could, for example,
    return an element twice.
  * Fixed `ConcatThenSplitIterDataset` checkpoint restore skipping an element
    or raising `ValueError` after JSON deserialization (e.g. via Orbax
    `CheckpointHandler`), where `_EMPTY_SLICE` (`(-1, -1)`) was decoded as a
    list (`[-1, -1]`).
  * Datasets now reject the operations that cannot be built on them
    (`MapDataset.batch`, `ElasticIterator`) when those operations are
    constructed, so the operations no longer need to know every unsupported
    dataset class, including ones outside core Grain.
  * Fixed the execution statistics (`STAGE_TIMING`, `grain_py_debug_mode`)
    raising `TypeError` for elements with arrays that cannot be converted to
    NumPy arrays, such as PyTorch tensors on a GPU. Their shape is read from
    their `shape` attribute instead.
  * Fixed the bytes-read metric of data sources counting JAX arrays, PyTorch
    tensors and other non-NumPy arrays as 0 bytes. Leaves with an integer
    `nbytes` attribute are now counted by their `nbytes`.
  * A program that exits while an iterator of an `mp_prefetch` pipeline, or one
    of its elements, is still alive, for example after leaving the loop early
    without closing the iterator, no longer prints tracebacks from
    `SharedMemoryArray.__del__` and `DatasetIterator.__del__`, and no longer
    leaves the shared memory of the elements for the resource tracker to clean
    up.
  * A program that deletes elements of an `mp_prefetch` pipeline right before
    it exits no longer leaves their shared memory for the resource tracker to
    clean up. The deletions that were still queued at the exit were dropped.
  * Fixed restoring a `grain.experimental.ElasticIterator` over a mixture of
    named datasets (`IterDataset.mix` with a dict) with a different shard count
    after a dataset was added to or removed from the mixture. Datasets are now
    matched by name, as when the shard count is unchanged: an added dataset
    starts from its beginning and the state of a removed one is ignored.

## Grain 0.2.19 (November 13, 2026)

* New features:
  * Added the `py_permanently_disable_stats` config option
    (`--grain_py_permanently_disable_stats`) to permanently disable dataset
    stats collection and avoid stats tree initialization overhead.
  * Added `HFIterDataset` to wrap Hugging Face streaming datasets, supporting sharding, slicing (`set_slice`), and state checkpointing.
  * `MapDataset.slice` now accepts a `Sequence[int]` (including a
    `MapDataset[int]`) in addition to a `slice` object, enabling arbitrary index
    remapping similarly to NumPy's advanced indexing.
  * Added `ElasticIterDatasetIterator` (and Orbax `CheckpointHandler` support)
    for scaling the number of shards up and down between checkpoints, with
    support for interleaves, mixtures, and zip datasets in `ElasticIterator`.
  * Added the `/grain/python/dataset/source_read_time_us` telemetry metric,
    recording source read latency in microseconds. The existing
    `/grain/python/dataset/source_read_time_ns` histogram overflows at ~4s,
    which hid the tail of very slow reads.

* Bug fixes:
  * Added exponential bucketer for `/grain/python/data_loader/iterator_get_next`
    and `/grain/python/dataset/prefetch_buffer_ready_count` metrics so that
    histograms capture values properly instead of overflowing or using defaults.
  * Fixes an issue where interpreter shutdown stops responding in `ProcessPrefetchDatasetIterator` after `set_state()` is called.
  * Fixed bug in DataLoader where sharding remainder was dropped even when ShardOptions.drop_remainder=False.
  * Fixes reference cycle in BatchMapDataset.
  * Fixes start_prefetch not starting for sub-iterators of InterleaveDatasetIterator.
  * Logs missing optional profiler dependencies at DEBUG instead of WARNING to avoid unnecessary stderr warnings.
  * `WindowShuffleIterDataset` were generating different sequence than
    `WindowShuffleMapDataset`. Now a new option `reverse=False` allows to
    generate an equivalent sequence (backward compatibility is preserved).
  * Fixes Grain Prometheus telemetry metrics not being exported when
    `PROMETHEUS_MULTIPROC_DIR` is not set before import.

## Grain 0.2.18 (June 17, 2026)

* New features:
  * Added Grain telemetry metrics (bytes read, read latency, and prefetch
    depth) for OSS via Prometheus.
  * Added support for non-sequence meta-features in Grain packing
    transformations.

* Bug fixes:
  * `InterleaveDatasetIterator` now overrides `start_prefetch()` such that it
    indeed starts prefetching (it did not do anything before).

## Grain 0.2.17 (June 1, 2026)

* New features:
  * Adds automated batching into shared memory when multiprocess prefetch is
    used to save one data copy.
  * Adds experimental `ShapeDtypeStructProtocol` and `ShapeDtypeStruct` to
    represent dataset element specs.
  * Updates TfMixtureIndexSampler to accept dynamic 1D/2D Tensor/Variable
    proportions that could be updated during runtime.
  * Adds profiling of multiprocess workers when using XProf profiler. To enable,
    set flag `grain_enable_multiprocess_worker_profiling=true` and add
    `"profile_subprocesses" = True` in advanced profiler options.
  * Adds support for non-sequence meta-features in packing transformations.

* Breaking changes:
  * Force index shuffle rounds to not be bigger than 1024.

* Deprecations:

* Bug fixes:
  * Fixes bug causing tracebacks to be swallowed in worker processes.
  * Fixes performance regression in traceback filtering when workers are
    frequently exhausting small datasets.
  * Fixes silent string truncation in shared memory batching.
  * Preserve and reconstruct tracebacks for exceptions thrown in worker processes across multiprocessing boundaries

## Grain 0.2.16 (February 25, 2025)

* New features:
  * Adds support for filtering Grain-internal stack frames from user-thrown
    errors.
  * Adds experimental support for `get_next_index` and `set_next_index` to fetch
    and advance a `grain.DatasetIterator` to the given produced element index.
  * Switches to multithreading instead of multiprocessing in
    `IterDataset.mp_prefetch` when free-threaded Python is detected.
  * `grain.DataLoaderIterator` can now asynchronously start processing elements
    in background with `start_prefetch` call.
  * Immediately starts processing elements in the background after restoring
    from a checkpoint with Orbax.
  * Exposes `SharedMemoryArrayMetadata` in a public API as a metadata descriptor
    for `SharedMemoryArray`.
  * `ParquetIterDataset` can read from multiple string paths interleaving reads.

* Breaking changes:
  * Custom implementations of `RandomAccessDataSource` should accept `int`
    index in `__getitem__`. Legacy paths that handle `SupportsIndex` will still
    work at runtime, but depending on the type checker in use, if you're
    directly inheriting from `grain.RandomAccessDataSource` and call
    `super().__getitem__` with `Supportsindex` you may see a type checking
    error. Switch to `int` to fix it.

* Deprecations:
  * Deprecates `grain.python.experimental.MultiprocessPrefetchIterDataset`,
    use the graduated version instead: `grain.IterDataset.mp_prefetch`.
  * Deprecates `grain.python.experimental.ConcatenateMapDataset`, use the
    graduated version instead: `grain.MapDataset.concatenate`.

* Bug fixes:
  * Fixes bug in `WindowShuffleIterDataset` checkpointing.

## Grain 0.2.15 (November 25, 2025)

* New features:
  * Adds public `DatasetIterator.close` API as an explicit blocking alternative
    to a cleanup during GC.
  * `DatasetIterator.start_prefetch` now propagates to the first asynchronous
    parent iterator instead of raising `NotImplemented`. This API is useful for
    hiding first batch processing behind model checkpoint recovery.
  * Introduces `grain.experimental.multithread_prefetch` as an
    alternative to multiprocessing prefetch in free-threading Python.
  * Adds experimental support for static `{Map|Iter}Dataset` element
    specification inference.
  * Adds support for changing `IterDataset.mix` components and weights after a
    checkpoint.

## Grain 0.2.14 (October 30, 2025)

* New features
  * Adds Python 3.14 build.
  * Replaces `dm-tree` dependency with pure Python implementation for Pytree
    manipulation. Note that it's only used if `jax` is not installed. If `jax`
    can be imported -- uses `jax.tree_util` instead.

* Breaking changes:
  * Removes `grain[testing]` PyPi build. It is an implementation detail and
    should not be publicly visible.
  * Upgrades linux wheels to `manylinux_2_28`.

* Deprecations:
  * Deprecates Python 3.10 support.
  * Deprecates `grain.python.experimental.visualize_dataset`. Use visualization
    mode instead.

## Grain 0.2.13 (October 15, 2025)

* New features
  * Adds `reseed_each_epoch` option to `MapDataset.repeat` that allows to replay
    the first epoch exactly if set to False (True by default).
  * Introduces `grain.experimental.RebatchIterDataset` for efficient rebatch.
  * Migrates data loader to use dataset API under the hood.
  * Improves first-fit packing speed by up to 12x.
  * Adds best-fit packing implementation which reduces padding in benchmarks by
    over 27% compared to first-fit.
  * Adds `max_sequences_per_bin` to packing transformations to limit the number
    of sequences packed into a single bin.
  * Introduces `grain.experimental.RepeatIterDataset`.
  * Adds custom batching function support to `grain.DataLoader`.
  * Adds `grain.experimental.FlatMapTransform` support to `grain.DataLoader`.
  * Introduces `grain.experimental.CacheIterDataset` for caching parent dataset.

* Breaking changes:
  * SliceMapDataset updated to use the full index relative to the parent
    dataset, instead index%len(self).

* Deprecations:
  * Graduates `grain.experimental.apply_transformations` to
   `grain.{MapDataset|IterDataset}.apply`. The experimental API will soon be
    deprecated.

* Bug fixes
  * Fixes memory leak on `ThreadPrefetchDatasetIterator` deletion.

## Grain 0.2.12 (August 21, 2025)

* New features:
  * Adds Windows build.
  * Allow passing `read_kwargs` to `ParquetIterDataset` for configuring parquet
    file reading.
  * `ThreadPrefetchDatasetIterator` now supports non-Grain iterators that
    support checkpointing.
  * Introduces API for device prefetch - `grain.experimental.device_put()` for
    easy CPU and device prefetching.
  * Introduces API for autotuning -- given the user provided RAM restrictions
    and specific `IterDataset`, finds number of processes for `mp_prefetch`
    and buffer size for `PrefetchDatasetIterator`.
  * Allow passing `reader_options` to `ArrayRecordDataSource` for configuring
    array record file reading.
  * Introduces `grain.experimental.batch_and_pad` for padding a partial batch to
    avoid dropping batch remainder data.
  * Grain interleave optimization - allow creating more threads to parallelly
    keep starting iterators and prefetching elements.
  * Allow for alternative slicing of the data for
    `MultiprocessPrefetchIterDataset`. New slicing allows each worker process to
    read unique file shards and thus improving performance.

* Breaking changes:
  * Upgrades `array_record` and `protobuf`.

* Deprecations:

* Bug fixes

## Grain 0.2.11 (July 2, 2025)

* New features:
  * Automatic publishing releases to PyPI via GitHub actions.
  * Nightly builds.
  * Introduced changelog.
