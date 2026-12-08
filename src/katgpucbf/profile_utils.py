################################################################################
# Copyright (c) 2026, National Research Foundation (SARAO)
#
# Licensed under the BSD 3-Clause License (the "License"); you may not use
# this file except in compliance with the License. You may obtain a copy
# of the License at
#
#   https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
################################################################################

"""A collection of utilities for benchmarking/profiling the kernels in katgpucbf."""

import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import overload

import cuda.core
import katsdpsigproc.cuda
import numpy as np
from katsdpsigproc.abc import AbstractCommandQueue, AbstractContext, AbstractDevice
from katsdpsigproc.accel import AliasIOSlot, DeviceAllocator, DeviceArray, IOSlot, IOSlotBase, Operation


def _duplicate(array: DeviceArray, command_queue: AbstractCommandQueue) -> DeviceArray:
    new_array = DeviceArray(array.context, array.shape, array.dtype, array.padded_shape)
    array.copy_region(command_queue, new_array, (), ())
    return new_array


def _get_cache_size(device: AbstractDevice) -> int:
    """Get the cache size of a device.

    This is a wrapper function to make mocking easier.
    """
    return device.cache_size


def _get_buffer(context: AbstractContext, name: str, slot: IOSlotBase) -> DeviceArray:
    """Get the buffer bound to a slot of an :cls:`~katsdpsigproc.accel.Operation`.

    This has special handling for alias slots: it will synthesize a 1D byte
    buffer backed by the raw buffer of the slot.
    """
    match slot:
        case IOSlot():
            if slot.buffer is None:
                raise ValueError(f"Slot {name!r} is not bound")
            return slot.buffer
        case AliasIOSlot():
            if slot.raw is None:
                raise ValueError(f"Slot {name!r} is not bound")
            return DeviceArray(context, (slot.required_bytes(),), np.uint8, raw=slot.raw)
        case _:  # pragma: nocover
            raise TypeError(f"Slot {name!r} has unexpected type {type(slot).__name__}")


@overload
def replicate_slots(
    operation: Operation, slots: Sequence[str] | None = None, *, count: int
) -> list[dict[str, DeviceArray]]: ...


@overload
def replicate_slots(
    operation: Operation, slots: Sequence[str] | None = None, *, size: int
) -> list[dict[str, DeviceArray]]: ...


@overload
def replicate_slots(
    operation: Operation, slots: Sequence[str] | None = None, *, cache_factor: float = ...
) -> list[dict[str, DeviceArray]]: ...


def replicate_slots(
    operation: Operation,
    slots: Sequence[str] | None = None,
    **kwargs,
) -> list[dict[str, DeviceArray]]:
    """Generate additional copies of bound slots.

    This is intended to be used to increase the memory footprint when
    benchmarking repeated application of a kernel. Doing this naïvely
    can lead to all the memory for the kernel being held in a cache.
    This function will return a list of groups of buffers to bind to the
    slots in round-robin fashion.

    The operation must already have buffers bound to the relevant slots.
    These buffers will be replicated some number of times. The original
    buffers will be included in the list returned.

    There are several mutually-exclusive ways to specify the number of repeats
    to make:

    1. Pass `count` as a keyword argument. This directly specifies the length
       of the return value.

    2. Pass `size` as a keyword argument. This specifies a minimum total size
       for the returned buffers (the actual size may be larger due to
       rounding). Note that the padding is not considered, on the assumption
       that it might not be touched and hence might not end up in the cache.

    3. Pass `cache_factor` as a keyword argument. The total size of the
       returned buffers will be at least `cache_factor` times the size of the
       cache. For CUDA this is specifically the L2 cache. For OpenCL it is
       whatever ``CL_DEVICE_GLOBAL_MEM_CACHE_SIZE`` returns, which might be
       the total size of L1 caches.

    4. Pass nothing, which is equivalent to passing ``cache_factor=2``.

    The copying of data is performed asynchronously using the command queue
    associated with `operation` and not flushed.
    """
    item_size = 0
    if slots is None:
        slots = list(operation.slots)
    for slot_name in slots:
        slot = operation.slots[slot_name]
        if isinstance(slot, IOSlot):
            item_size += int(np.prod(slot.shape)) * slot.dtype.itemsize
        else:
            # For alias slots we don't have a single shape, so it is not
            # practical to determine the unpadded memory footprint.
            item_size += slot.required_bytes()
    queue = operation.command_queue
    ctx = queue.context

    if len(kwargs) > 1:
        raise TypeError("too many kwargs (pass only one of count, size and cache_factor)")

    if "count" in kwargs:
        count = kwargs["count"]
        if count < 1:
            raise ValueError("count must be at least 1")
    else:
        if "size" in kwargs:
            target_size = kwargs["size"]
        else:
            target_size = int(_get_cache_size(ctx.device) * kwargs.get("cache_factor", 2))
        if item_size == 0:
            raise ValueError("slots consume zero bytes")
        count = max(1, (target_size + item_size - 1) // item_size)

    ret = [{slot: _get_buffer(ctx, slot, operation.slots[slot]) for slot in slots}]
    for _ in range(count - 1):
        ret.append({slot: _duplicate(ret[0][slot], queue) for slot in slots})
    return ret


def bind_slots(operation: Operation, slots: Mapping[str, DeviceArray]) -> None:
    """Bind buffers to slots of an operation.

    This extends the basic :meth:`katsdpsigproc.accel.Operation.bind` by
    allowing binding to an alias slot. Note that this can be somewhat
    inefficient because it will create new
    :class:`katsdpsigproc.accel.DeviceArray` objects every time (but backed
    by the existing device memory).
    """
    # Not actually used because we're always passing the raw data, but the
    # interface needs it.
    allocator = DeviceAllocator(operation.command_queue.context)
    for name, array in slots.items():
        slot = operation.slots[name]
        match slot:
            case IOSlot():
                slot.bind(array)
            case AliasIOSlot():
                slot.allocate(allocator, raw=array.raw, bind=True)
            case _:  # pragma: nocover
                raise TypeError(f"Slot {name!r} has unexpected type {type(slot).__name__}")


@dataclass
class BenchmarkResult:
    """Results from :func:`benchmark_operation`."""

    mean: float  #: Mean time per pass (s)
    sem: float | None = None  #: Standard error in the mean (s)


def benchmark_operation(
    operation: Operation,
    run: Callable[[], None],
    passes: int,
    slots: Sequence[str] | None = None,
    sem_passes: int | None = None,
) -> BenchmarkResult:
    """Benchmark an operation on the GPU.

    The benchmark methodology tries to measure only GPU time and eliminate
    the impact of CPU time, even if it would dominate the runtime in practice.
    This makes it useful to measure scalability when multiple processes are
    sharing the same GPU.

    To achieve this, the work is captured in a CUDA graph, which is then
    instantiated and submitted. The CPU time to prepare the graph is not
    measured. This means that the `run` function must be compatible with
    graph capture. In particular:

    - It must submit work only on the command queue associated with
      `operation` (unless it uses events to synchronise work in ways
      allowed by CUDA graph capture).
    - It must not block on completion of the command queue or any events in
      the command queue.
    - It only works with CUDA, not OpenCL.

    To avoid repeated execution of the same function caching the results in
    an L2 cache, slots are replicated and the copies are bound in round-robin
    fashion to load the memory subsystem.

    Parameters
    ----------
    operation
        This provides the command queue to capture and the slots to bind. All
        slots on the operations must already be bound.
    run
        Submit work to the GPU. In the simplest case this could be the same
        as `operation`, but it could also queue up the GPU work in other ways.
    slots
        The slots of the operation to replicate to stress the memory system.
        This should be restricted to the slots that will actually be used. If
        not given, all slots will be used.
    passes
        Number of passes to execute, excluding a warmup pass.
    sem_passes
        If given, the elapsed time will be measured every `sem_passes` passes,
        and these smaller results will be used to estimate a standard error in
        the mean. Note that `passes` must be a multiple of `sem_passes` and
        at least 5 times larger.
    """
    if sem_passes is not None:
        if sem_passes <= 0 or passes % sem_passes != 0:
            raise ValueError("passes must be a multiple of sem_passes")
        if passes < 5 * sem_passes:
            raise ValueError("passes must be at least 5*sem_passes")
    command_queue = operation.command_queue
    if not isinstance(command_queue, katsdpsigproc.cuda.CommandQueue):
        raise TypeError("Operation must use a CUDA command queue")

    buffers = replicate_slots(operation, slots)
    if len(buffers) > passes:
        warnings.warn(
            f"passes should be at least {len(buffers)} to use all allocated buffers",
            stacklevel=2,
        )

    run()  # Warmup pass
    command_queue.finish()

    # This is nasty: pycuda doesn't support CUDA graphs, so we have to
    # access the same stream from multiple APIs.
    with command_queue.context:
        cc_stream = cuda.core.Stream.from_handle(command_queue._pycuda_stream.handle)
        cc_gb = cc_stream.create_graph_builder()
        cc_gb.begin_building(mode="thread_local")
        timestamps: list[int] = []

        def capture_timestamp() -> None:
            # This code is covered by testing, but it is called from another
            # thread and coverage doesn't seem to handle that.
            timestamps.append(time.monotonic_ns())  # pragma: nocover

        if sem_passes is not None:
            cc_gb.callback(capture_timestamp)
        for i in range(1, passes + 1):
            # Cycle through the different buffers to prevent
            # unwanted caching.
            bind_slots(operation, buffers[i % len(buffers)])
            run()
            if sem_passes is not None and (i + 1) % sem_passes == 0:
                cc_gb.callback(capture_timestamp)

        cc_gb.end_building()
        cc_graph = cc_gb.complete()

        # We've finished building the graph. Now run it.
        start_marker = command_queue.enqueue_marker()
        cc_graph.launch(cc_stream)
        end_marker = command_queue.enqueue_marker()
        command_queue.finish()

    average = end_marker.time_since(start_marker) / passes
    if sem_passes is not None:
        times = np.diff(timestamps) * 1e-9  # timestamps are in nanoseconds
        # Standard error in the mean of elements of times
        measure_sem = np.std(times, ddof=1) / np.sqrt(len(times))
        # Standard error in `average`
        sem = measure_sem / sem_passes
        return BenchmarkResult(average, sem)
    else:
        return BenchmarkResult(average)
