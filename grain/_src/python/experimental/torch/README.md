# PyTorch support for Grain

This directory implements
[`grain.experimental.torch`](/grain/experimental/torch.py), which
provides Grain's Dataset API with PyTorch defaults.

The module is experimental and its API may change. It relies on PyTorch's
`torch.func._random` module, which is experimental as well.

## Usage

The modules in this directory are private. Import the public module instead,
under an alias so that it does not shadow `torch`:

```python
import torch
import torch.func._random as torch_random
from grain.experimental import torch as grain_torch


def add_noise(x, key):  # `key` is a PyTorch PRNG key.
  return x + torch_random.normal(key, x.shape)


ds = (
    grain_torch.MapDataset.source([torch.zeros(1024)] * 8)
    .seed(42)
    .shuffle()
    .random_map_with_key(add_noise)
    .batch(4)  # Collates with `torch.utils.data.default_collate`.
    .to_iter_dataset()
    .mp_prefetch(grain_torch.MultiprocessingOptions(num_workers=2))
)

it = iter(ds)
next(it).shape  # torch.Size([4, 1024])
it.close()
```

The docstring of the public module has a complete example of a training loop,
with sharding across `torch.distributed` ranks and checkpointing.

## Differences from plain Grain

`MapDataset`, `IterDataset` and `DatasetIterator` support the same methods as
`grain.MapDataset`, `grain.IterDataset` and `grain.DatasetIterator`, which this
document calls plain Grain. They behave the same except for the following:

*   `random_map_with_key` wraps a plain callable `fn(element, key)` in
    `TorchRandomMapWithKey` instead of `JaxRandomMapWithKey`, so `key` is a
    PyTorch PRNG key. `random_map` passes a NumPy random number generator, as
    in plain Grain.
*   `batch` collates with `torch.utils.data.default_collate` by default, so
    batches are `torch.Tensor`s. It also collates the types registered with
    `torch.utils._pytree`, such as dataclasses registered with
    `register_dataclass`.
*   `mp_prefetch` limits each worker process to
    `MultiprocessingOptions.worker_intra_op_threads` PyTorch intra-op threads (1
    by default). It also passes CPU tensors between processes through Grain's
    shared memory, so `DatasetOptions.min_shm_size` applies to them, including
    the tensors and arrays in the types registered with `torch.utils._pytree`,
    and it passes the instances of classes defined in `__main__` with
    `cloudpickle`.
*   `IterDataset` has a `with_options` method, the method form of
    `grain.experimental.WithOptionsIterDataset`.
*   Grain's packing datasets, `grain.experimental.FirstFitPackIterDataset`,
    `BestFitPackIterDataset` and `ConcatThenSplitIterDataset`, return their
    packed rows as `torch.Tensor`s instead of NumPy arrays when they are applied
    with `pipe` (or converted with `from_dataset`). The tensors share the memory
    of the arrays that the packing datasets pack the elements into. A packing
    dataset that is called on a `grain.experimental.torch` dataset without
    `pipe` returns NumPy arrays.
*   `MapDataset.from_dataset` and `IterDataset.from_dataset` give the PyTorch
    defaults to a pipeline that was built with plain Grain.
*   Iterators implement `state_dict` and `load_state_dict`, so they can be
    passed to `save` and `load` of `torch.distributed.checkpoint` next to the
    model and the optimizer. The state is stored per rank.

## Files

The public module re-exports the public names of these modules:

*   `dataset.py`: `MapDataset`, `IterDataset`, `DatasetIterator` and
    `mp_prefetch`. The classes are facades over the plain Grain classes that
    supply the PyTorch defaults.
*   `device_put.py`: `device_put`, the PyTorch counterpart of
    `grain.experimental.device_put`, which prefetches elements to a PyTorch
    device. For a CUDA device, it makes `batch` collate into pinned memory.
*   `random_map.py`: `TorchRandomMapWithKey`, a `RandomMapWithKey` that
    derives a PyTorch PRNG key for each element.
*   `options.py`: `MultiprocessingOptions`, which is
    `grain.MultiprocessingOptions` with `worker_intra_op_threads`.
*   `checkpoint.py`: `IteratorCheckpointWrapper`, which saves and restores the
    iterator state of each rank with `torch.distributed.checkpoint`.
*   `distributed.py`: `get_process_index_and_count`, which returns the rank of
    the current process and the number of ranks.

The public module also exports `DatasetOptions`, which is the same class as
`grain.experimental.DatasetOptions`.

These modules have no public names:

*   `batch.py`: the default `batch_fn`, which is
    `torch.utils.data.default_collate` with element spec inference and support
    for the types registered with `torch.utils._pytree`, and the batch datasets
    of `batch`, which can collate into pinned memory.
*   `packing_utils.py`: the dataset that `IterDataset` builds on Grain's packing
    datasets to return their rows as tensors.
*   `prefetch.py`: the implementation of `mp_prefetch`.
*   `pytree.py`: `map_structure`, which traverses elements like Grain's
    `tree_lib`, and also into the types registered with `torch.utils._pytree`
    that `tree_lib` treats as leaves. `batch.py` and `prefetch.py` traverse
    elements with it.

## Implementation notes

*   **Facades.** `MapDataset` and `IterDataset` hold a plain Grain dataset in
    `_inner`, build every transformation on it, and wrap the result. A pipeline
    is therefore made of plain Grain datasets only, with a single facade on the
    outside. To keep it that way, unwrap a dataset before handing it to plain
    Grain, so that a facade never ends up inside a pipeline or inside another
    facade.
*   **Packing.** Grain's packing datasets pack the elements into NumPy arrays,
    and core Grain stays free of PyTorch-specific code. When `IterDataset` wraps
    a packing dataset, it therefore builds `packing_utils.py`'s
    `NumpyToTensorIterDataset` on it, which converts the NumPy arrays of each
    row with `torch.from_numpy`, without copying them when PyTorch allows it.
    It is a stage of the pipeline like any other, so checkpointing,
    `mp_prefetch` and the execution statistics work as for the other datasets.
*   **Optional dependency.** Importing `grain` or `grain.experimental.torch`
    does not import `torch`. The modules import it inside the functions that
    need it, never at module level, and the libraries in `BUILD` do not depend
    on it.
*   **PyTorch's pytree.** Grain's `tree_lib` traverses lists, tuples,
    dictionaries and named tuples, and treats the types registered with
    `torch.utils._pytree`, such as dataclasses registered with
    `register_dataclass`, as leaves. Core Grain keeps that behavior, and the
    facade picks PyTorch's pytree where it traverses elements: `pytree.py`
    traverses with `tree_lib`, and into the registered types with
    `torch.utils._pytree`. It leaves out the types that PyTorch registers
    itself, such as `torch.return_types`, so that an element without
    registered types is traversed by `tree_lib` alone, as in plain Grain.
*   **Tensors in shared memory.** Grain's `mp_prefetch` moves NumPy arrays from
    the workers through shared memory and pickles everything else. In a worker,
    `prefetch.py` therefore replaces each CPU tensor with the NumPy array that
    shares its memory, and it rebuilds the tensor from the array in the main
    process. A tensor that cannot be passed this way, such as one that requires
    gradients, is pickled. Grain's `copy_to_shm` and `open_from_shm` traverse
    the element with `tree_lib`, so `prefetch.py` also replaces each instance
    of a registered pytree type with a `NamedTuple` of its children and its
    tree spec, which they traverse, and rebuilds the instance in the main
    process. The workers get the pytree registrations of the classes that
    `cloudpickle` pickles by value, such as those defined in `__main__`, with
    the pipeline: a worker gets such a class from `cloudpickle` as another
    class, which is not registered.
*   **Pickling elements.** The workers pass their elements to the main process
    through a `multiprocessing.Queue`, which drops an element that it fails to
    pickle without raising an error. The worker therefore pickles each element
    itself, after Grain's `copy_to_shm` moved its arrays to shared memory, so an
    element that cannot be pickled raises an error instead of being dropped. It
    uses `cloudpickle`, which pickles classes defined in `__main__` by value,
    without the reducers that PyTorch registers for `multiprocessing`: they pass
    tensors as file descriptors that the main process fetches from the worker,
    which may have exited by then. The tensors that are not moved to shared
    memory, e.g. in a class that is not registered with `torch.utils._pytree`,
    are copied.
*   **Pinned batches.** A copy to a CUDA device runs asynchronously only from
    pinned memory, so `device_put` copies a CPU tensor to pinned memory before
    copying it to the device. To save that copy, `device_put` makes a `batch`
    with the default `batch_fn` collate straight into pinned memory, as
    PyTorch's `default_collate` collates into shared memory in the workers of a
    `DataLoader`: the tensors are stacked into an output tensor that is
    allocated in pinned memory. It looks for the `batch` the way Grain's
    `mp_prefetch` looks for a dataset to write its output to shared memory
    (`SupportsPinnedMemoryOutput` is the counterpart of
    `SupportsSharedMemoryOutput`), through the datasets that output the
    elements of their parent unchanged in the same process, such as
    `to_iter_dataset` and `shuffle`. It stops at any other dataset, such as
    `map` or `mp_prefetch`: pinned memory is pinned only in the process that
    allocates it, so the batches of `mp_prefetch` workers arrive in the main
    process through shared memory, unpinned, and are copied to pinned memory
    there as before. Without CUDA, nothing is pinned. Since pinned memory
    cannot be swapped out, it also stops when the prefetch buffers before the
    `batch` can hold more than `cpu_buffer_size` batches, such as the buffer
    of up to 500 elements of `to_iter_dataset` with its default `ReadOptions`,
    so that `device_put` pins about as many batches as PyTorch's `DataLoader`
    (`prefetch_factor * num_workers`) rather than all the batches of these
    buffers.
*   **Checkpoints.** When it saves, `torch.distributed.checkpoint` keeps a
    single copy of each non-tensor value of a state dictionary across ranks.
    `IteratorCheckpointWrapper` therefore stores the state of each rank under a
    key of its own, and checks the number of ranks when it loads the state.
    Saving from more than one rank requires PyTorch 2.4 or later.

## Tests

Each `*_test.py` file tests the module of the same name. `prefetch_test.py` also
covers `options.py`.
