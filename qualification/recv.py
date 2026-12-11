################################################################################
# Copyright (c) 2022-2026, National Research Foundation (SARAO)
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

"""Classes for receiving SPEAD data as part of the qualification tests."""

import ast
import asyncio
import bisect
import contextlib
import ctypes
import functools
import json
import logging
import math
import operator
import os
import socket
import struct
from collections.abc import AsyncGenerator, Buffer, Callable, Generator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, overload

import numba
import numpy as np
import scipy
import spead2
import spead2.recv
import spead2.recv.asyncio
from astropy.time import Time, TimeDelta
from katsdptelstate.endpoint import endpoint_list_parser
from numba import types
from numpy.typing import NDArray
from spead2.numba import intp_to_voidptr
from spead2.recv.numba import chunk_place_data

import katgpucbf.recv
from katgpucbf import COMPLEX, DEFAULT_DIG_SAMPLE_BITS, DEFAULT_RECV_BUFFER_SIZE, DEFAULT_VTP_PORT
from katgpucbf.recv import DiscardingChunkIterator
from katgpucbf.spead import BEAM_ANTS_ID, DEFAULT_PORT, FREQUENCY_ID, TIMESTAMP_ID
from katgpucbf.utils import TimeConverter

from .cbf import DEFAULT_MAX_DELAY, CBFRemoteControl

DEFAULT_TIMEOUT = 10.0
IP_MULTICAST_ALL = 49

logger = logging.getLogger(__name__)


class XBReceiver:
    """Base for :class:`BaselineCorrelationProductsReceiver` and :class:`TiedArrayChannelisedVoltageReceiver`."""

    # Attributes instantiated by the derived classes
    stream_group: spead2.recv.ChunkStreamRingGroup
    timestamp_step: int  # Step (in ADC samples) between chunk timestamps
    _chunk_iter: DiscardingChunkIterator

    def __init__(self, cbf: CBFRemoteControl, stream_names: Sequence[str]) -> None:
        # Some metadata we know already from the config.
        acv_name: str = cbf.config["outputs"][stream_names[0]]["src_streams"][0]
        acv_config: dict[str, Any] = cbf.config["outputs"][acv_name]
        self.stream_names = list(stream_names)
        self.n_inputs = len(acv_config["src_streams"])
        self.n_ants = self.n_inputs // 2
        self.n_chans: int = acv_config["n_chans"]
        self.input_labels: list[str] = acv_config["input_labels"]
        self.decimation_factor: int = 1
        if "narrowband" in acv_config:
            self.decimation_factor = acv_config["narrowband"]["decimation_factor"]
        self.adc_sample_rate: float = cbf.config["outputs"][acv_config["src_streams"][0]]["adc_sample_rate"]
        self.centre_frequency: float = cbf.init_sensors[f"{acv_name}.center-freq"].value

        # But some we don't. Note: these could be properties. But copying them up
        # front ensures we get an exception early if the sensor is missing.
        # We assume the streams all have the same information except for addresses.
        self.n_chans_per_substream: int = cbf.init_sensors[f"{stream_names[0]}.n-chans-per-substream"].value
        self.n_spectra_per_heap: int = cbf.init_sensors[f"{acv_name}.spectra-per-heap"].value
        self.n_samples_between_spectra: int = cbf.init_sensors[f"{acv_name}.n-samples-between-spectra"].value
        self.sync_time: float = cbf.init_sensors[f"{acv_name}.sync-time"].value
        self.scale_factor_timestamp: float = cbf.init_sensors[f"{acv_name}.scale-factor-timestamp"].value
        self.bandwidth: float = cbf.init_sensors[f"{acv_name}.bandwidth"].value
        self.center_freq: float = cbf.init_sensors[f"{acv_name}.center-freq"].value
        self.multicast_endpoints: list[list[tuple[str, int]]] = [
            [
                (endpoint.host, endpoint.port)
                for endpoint in endpoint_list_parser(DEFAULT_PORT)(
                    cbf.init_sensors[f"{stream_name}.destination"].value.decode()
                )
            ]
            for stream_name in stream_names
        ]

        self.time_converter = TimeConverter(self.sync_time, self.scale_factor_timestamp)
        self.cbf = cbf
        self._acv_name = acv_name
        self.incomplete_chunks = 0

    def is_complete_chunk(self, chunk: katgpucbf.recv.Chunk) -> bool:
        """Check whether this chunk is complete (no missing data)."""
        return bool(np.all(chunk.present))

    # The overloads ensure that when all_timestamps is known to be False, the
    # returned chunks are inferred to not be optional.
    @overload
    async def _next_complete_chunk(
        self, min_timestamp: int, *, all_timestamps: Literal[False] = False
    ) -> katgpucbf.recv.Chunk: ...

    @overload
    async def _next_complete_chunk(
        self, min_timestamp: int, *, all_timestamps: bool = False
    ) -> katgpucbf.recv.Chunk | int: ...

    async def _next_complete_chunk(self, min_timestamp, *, all_timestamps=False):
        """Return the data from the next complete chunk from the stream.

        This implements the functionality of :meth:`next_complete_chunk`, but
        the caller is responsible for computing `min_timestamp`, putting the
        iterator into capturing mode, and recycling the returned chunk.

        Raises
        ------
        StopAsyncIteration
            If the stream closed or was interrupted before we received a complete chunk.
        """
        while True:
            chunk = await anext(self._chunk_iter)
            timestamp = chunk.chunk_id * self.timestamp_step
            if min_timestamp is not None and timestamp < min_timestamp:
                logger.debug("Skipping chunk with timestamp %d (< %d)", timestamp, min_timestamp)
            elif not self.is_complete_chunk(chunk):
                logger.debug("Incomplete chunk %d", chunk.chunk_id)
                self.incomplete_chunks += 1
            else:
                chunk.timestamp = timestamp
                return chunk
            # If we get here, the chunk is ignored.
            chunk.recycle()
            if all_timestamps:
                return timestamp

    # The overloads ensure that when all_timestamps is known to be False, the
    # returned chunks are inferred to not be optional.
    @overload
    async def complete_chunks(
        self,
        min_timestamp: int | None = None,
        *,
        all_timestamps: Literal[False] = False,
        max_delay: int = DEFAULT_MAX_DELAY,
        time_limit: float | None = None,
    ) -> AsyncGenerator[katgpucbf.recv.Chunk, None]:
        yield ...  # type: ignore

    @overload
    async def complete_chunks(
        self,
        min_timestamp: int | None = None,
        *,
        all_timestamps: bool = False,
        max_delay: int = DEFAULT_MAX_DELAY,
        time_limit: float | None = None,
    ) -> AsyncGenerator[katgpucbf.recv.Chunk | int, None]:
        yield ...  # type: ignore

    async def complete_chunks(
        self,
        min_timestamp=None,
        *,
        all_timestamps=False,
        max_delay=DEFAULT_MAX_DELAY,
        time_limit=None,
    ) -> AsyncGenerator[katgpucbf.recv.Chunk | int, None]:
        """Iterate over the complete chunks of the stream.

        It is important that this asynchronous generator is closed as soon as
        it is no longer needed, for example, by using
        :func:`contextlib.aclosing`.

        Parameters
        ----------
        min_timestamp
            Chunks with a timestamp less than this value are discarded. If the
            default of ``None`` is used, a value is computed via
            :meth:`CBFRemoteControl.steady_state_timestamp`.
        all_timestamps
            If set to true (the default is false), incomplete chunks will still be
            yielded, but as a timestamp.
        max_delay
            An upper bound on the delay set on any F-engine. This is used in
            the calculation of `min_timestamp` when no value is provided.
        time_limit
            If a floating-point value is given, the iteration will end after
            this many seconds. Note that no :exc:`asyncio.TimeoutError` will be
            raised.

        Yields
        ------
        katgpucbf.recv.Chunk | int
            A complete chunk, or the timestamp of an incomplete chunk if
            `all_timestamps` is true.
        """
        if min_timestamp is None:
            min_timestamp = await self.cbf.steady_state_timestamp(max_delay=max_delay)

        try:
            async with asyncio.timeout(time_limit) as timer:
                with self._chunk_iter:
                    while True:
                        try:
                            yield await self._next_complete_chunk(min_timestamp, all_timestamps=all_timestamps)
                        except StopAsyncIteration:
                            break
        except TimeoutError:
            if not timer.expired():
                raise  # The TimeoutError came from something else

    async def next_complete_chunk(
        self,
        min_timestamp: int | None = None,
        *,
        max_delay: int = DEFAULT_MAX_DELAY,
        timeout: float | None = DEFAULT_TIMEOUT,
    ) -> katgpucbf.recv.Chunk:
        """Return the next complete chunk from the stream.

        Note that the caller is responsible for recycling the chunk
        when it is done with it.

        Parameters
        ----------
        min_timestamp, max_delay
            See :meth:`complete_chunks`
        timeout
            Maximum time to wait

        Raises
        ------
        TimeoutError
            If a complete chunk is not received in time
        RuntimeError
            If the stream is stopped before a complete chunk is received
        """
        if min_timestamp is None:
            min_timestamp = await self.cbf.steady_state_timestamp(max_delay=max_delay)
        async with asyncio.timeout(timeout):
            with self._chunk_iter:
                try:
                    return await self._next_complete_chunk(min_timestamp)
                except StopAsyncIteration:
                    raise RuntimeError("stream was shut down before we received a complete chunk") from None

    async def next_complete_chunk_data(
        self,
        min_timestamp: int | None = None,
        *,
        max_delay: int = DEFAULT_MAX_DELAY,
        timeout: float | None = DEFAULT_TIMEOUT,
    ) -> tuple[int, np.ndarray]:
        """Return the data from the next complete chunk from the stream.

        The return value includes the timestamp. The data is copied from the
        chunk, so the caller is free to hold on to it for as long as needed.

        Parameters
        ----------
        min_timestamp, max_delay
            See :meth:`complete_chunks`
        timeout
            Maximum time to wait

        Raises
        ------
        TimeoutError
            If a complete chunk is not received in time
        RuntimeError
            If the stream is stopped before a complete chunk is received
        """
        with await self.next_complete_chunk(min_timestamp, max_delay=max_delay, timeout=timeout) as chunk:
            return chunk.timestamp, np.array(chunk.data)  # Makes a copy before we return the chunk

    async def wait_complete_chunk(
        self,
        min_timestamp: int | None = None,
        *,
        max_delay: int = DEFAULT_MAX_DELAY,
        timeout: float | None = DEFAULT_TIMEOUT,
    ) -> int:
        """Wait for a complete chunk, but do not return it.

        Only the timestamp is returned. This is more efficient than
        :meth:`next_complete_chunk_data` because it does not need to copy the
        data from the chunk.

        Parameters
        ----------
        min_timestamp, max_delay
            See :meth:`complete_chunks`
        timeout
            Maximum time to wait

        Raises
        ------
        TimeoutError
            If a complete chunk is not received in time
        RuntimeError
            If the stream is stopped before a complete chunk is received
        """
        with await self.next_complete_chunk(min_timestamp, max_delay=max_delay, timeout=timeout) as chunk:
            return chunk.timestamp

    async def consecutive_chunks(
        self,
        n: int,
        min_timestamp: int | None = None,
        *,
        max_delay: int = DEFAULT_MAX_DELAY,
        timeout: float | None = DEFAULT_TIMEOUT,
    ) -> list[katgpucbf.recv.Chunk]:
        """Obtain `n` consecutive complete chunks from the stream.

        .. warning::

           This is not safe to use with large values of `n`, because the chunks
           are removed from the stream's pool. If you plan to use any value
           larger than 2 you should check that the free ring is initialised
           with enough chunks and update this comment.
        """
        chunks: list[katgpucbf.recv.Chunk] = []
        async with (
            asyncio.timeout(timeout),
            aclosing(self.complete_chunks(min_timestamp=min_timestamp, all_timestamps=True)) as it,
        ):
            async for chunk_or_timestamp in it:
                if isinstance(chunk_or_timestamp, int):
                    # Throw away failed attempt at getting an adjacent set
                    for old_chunk in chunks:
                        old_chunk.recycle()
                    chunks.clear()
                    continue
                chunks.append(chunk_or_timestamp)
                if len(chunks) == n:
                    return chunks
        raise RuntimeError(f"stream was shut down before we received {n} complete chunk(s)")

    @overload
    def channel_frequency(self, channel: float) -> float: ...

    @overload
    def channel_frequency(self, channel: np.ndarray) -> np.ndarray: ...

    def channel_frequency(self, channel):
        """Compute the frequency (in Hz) for a given channel.

        The channel number may be a real value to select a frequency that is
        not at the centre of a channel bin. Integral values correspond to bin
        centres. This is the frequency of the signal received from the
        digitiser rather than sky frequency.

        Either a scalar or a numpy array may be used.
        """
        return (channel - self.n_chans / 2) * self.bandwidth / self.n_chans + self.center_freq

    def compute_tone_gain(self, amplitude: float, target_voltage: float) -> float:
        """Compute F-Engine gain.

        Compute gain to be applied to the F-Engine to maximise output dynamic range
        when the input is a tone (for example, for use with
        :func:`.sample_tone_response`). The F-Engine output is 8-bit signed
        (max 127).

        Parameters
        ----------
        amplitude
            Amplitude of the tones, on a scale of 0 to 1.
        target_voltage
            Desired magnitude of F-engine output values. The calculation uses
            an approximation, so the actual value may be slightly higher than
            the target. The target may also be reduced if necessary to avoid
            saturating the X-engine output.
        """
        dig_max = 2 ** (DEFAULT_DIG_SAMPLE_BITS - 1) - 1
        # The PFB is scaled for fixed incoherent gain, but we need to be concerned
        # about coherent gain to avoid overflowing the F-engine output. Coherent gain
        # scales approximately with sqrt(bw / chan_bw / 2).
        return target_voltage / (amplitude * dig_max * np.sqrt(self.n_chans * self.decimation_factor / 2))


class BaselineCorrelationProductsReceiver(XBReceiver):
    """Wrap a baseline-correlation-products stream with helper functions."""

    def __init__(
        self,
        cbf: CBFRemoteControl,
        stream_name: str,
        cores: Sequence[int],
        interface_address: str,
        use_ibv: bool = False,
    ) -> None:
        super().__init__(cbf, [stream_name])

        # Fill in extra sensors specific to baseline-correlation-products
        self.n_bls: int = cbf.init_sensors[f"{stream_name}.n-bls"].value
        self.n_bits_per_sample: int = cbf.init_sensors[f"{stream_name}.xeng-out-bits-per-sample"].value
        self.n_spectra_per_acc: int = cbf.init_sensors[f"{stream_name}.n-accs"].value
        self.int_time: float = cbf.init_sensors[f"{stream_name}.int-time"].value
        self.bls_ordering: list[tuple[str, str]] = ast.literal_eval(
            cbf.init_sensors[f"{stream_name}.bls-ordering"].value.decode()
        )
        self.n_xengs: int = cbf.init_sensors[f"{stream_name}.n-xengs"].value

        self.timestamp_step = self.n_samples_between_spectra * self.n_spectra_per_acc
        self.stream_group = create_baseline_correlation_product_receive_stream_group(
            interface_address,
            multicast_endpoints=self.multicast_endpoints[0],
            cores=cores,
            n_bls=self.n_bls,
            n_chans=self.n_chans,
            n_chans_per_substream=self.n_chans_per_substream,
            n_bits_per_sample=self.n_bits_per_sample,
            n_spectra_per_acc=self.n_spectra_per_acc,
            int_time=self.int_time,
            n_samples_between_spectra=self.n_samples_between_spectra,
            use_ibv=use_ibv,
        )
        self._chunk_iter = DiscardingChunkIterator(
            self.stream_group.data_ringbuffer,  # type: ignore
            name="baseline-correlation-products iterator",
        )

    def is_complete_chunk(self, chunk: katgpucbf.recv.Chunk) -> bool:  # noqa: D102
        if not super().is_complete_chunk(chunk):
            return False
        # Elements affected by missing antennas are marked with a real part
        # equal to -2^31. It's expensive to check every element for this
        # marker, but we know it will apply to all channels in a heap, so we
        # only need to check the first channel.
        n_channels_per_substream = chunk.data.shape[0] // chunk.present.shape[0]
        return np.min(chunk.data[::n_channels_per_substream]) > -(2**31)

    def compute_tone_gain(self, amplitude: float, target_voltage: float) -> float:  # noqa: D102
        # We need to avoid saturating the signed 32-bit X-engine accumulation as
        # well (2e9 is comfortably less than 2^31).
        target_voltage = min(target_voltage, np.sqrt(2e9 / self.n_spectra_per_acc))
        return super().compute_tone_gain(amplitude, target_voltage)

    if TYPE_CHECKING:
        # Just refine the return type, without any run-time implementation
        async def next_complete_chunk_data(  # noqa: D102
            self,
            min_timestamp: int | None = None,
            *,
            max_delay: int = DEFAULT_MAX_DELAY,
            timeout: float | None = DEFAULT_TIMEOUT,
        ) -> tuple[int, NDArray[np.int32]]: ...


class TiedArrayChannelisedVoltageReceiver(XBReceiver):
    """Wrap a tied-array-channelised-voltage stream with helper functions."""

    def __init__(
        self,
        cbf: CBFRemoteControl,
        stream_names: Sequence[str],
        cores: Sequence[int],
        interface_address: str,
        use_ibv: bool = False,
    ) -> None:
        super().__init__(cbf, stream_names)

        self.n_bits_per_sample = cbf.init_sensors[f"{stream_names[0]}.beng-out-bits-per-sample"].value
        self.timestamp_step = self.n_samples_between_spectra * self.n_spectra_per_heap
        self.source_indices: list[list[int]] = [
            ast.literal_eval(cbf.init_sensors[f"{stream_name}.source-indices"].value.decode())
            for stream_name in stream_names
        ]
        self.n_bengs = cbf.init_sensors[f"{stream_names[0]}.n-bengs"].value

        self.stream_group = create_tied_array_channelised_voltage_receive_stream_group(
            interface_address,
            multicast_endpoints=self.multicast_endpoints,
            cores=cores,
            n_chans=self.n_chans,
            n_chans_per_substream=self.n_chans_per_substream,
            n_bits_per_sample=self.n_bits_per_sample,
            n_spectra_per_heap=self.n_spectra_per_heap,
            n_samples_between_spectra=self.n_samples_between_spectra,
            decimation_factor=self.decimation_factor,
            use_ibv=use_ibv,
        )
        self._chunk_iter = DiscardingChunkIterator(
            self.stream_group.data_ringbuffer,  # type: ignore
            name="tied-array-channelised-voltage iterator",
        )

    def is_complete_chunk(self, chunk: katgpucbf.recv.Chunk) -> bool:  # noqa: D102
        return super().is_complete_chunk(chunk) and (chunk.extra is None or np.min(chunk.extra) == self.n_ants)


def _create_receive_stream_group(
    interface_address: str,
    multicast_endpoints: Sequence[list[tuple[str, int]]],
    cores: Sequence[int],
    use_ibv: bool,
    stream_config: spead2.recv.StreamConfig,
    max_chunks: int,
    max_heap_extra: int,
    chunk_place: Callable,  # Actual type comes from ctypes.CFUNCTYPE, but it doesn't have a static name
    chunk_factory: Callable[[spead2.recv.ChunkRingPair], katgpucbf.recv.Chunk],
) -> spead2.recv.ChunkStreamRingGroup:
    """Create and start a stream group to receive data from an engine.

    Parameters
    ----------
    interface_address
        IP address of receiving interface
    multicast_endpoints
        List of list of (group, port) pairs. Each list corresponds to a single
        stream.
    cores
        CPU cores to bind to, of the same length as `multicast_endpoints`.
    use_ibv
        If true, use ibverbs.
    stream_config
        Configuration for individual streams. It *must* have `explicit_start` set
        to true.
    max_chunks
        Maximum number of chunks to have under construction at once. Some
        additional chunks are allocated to account for those in the data ringbuffer
        or being processed.
    max_heap_extra
        Maximum bytes to be written to the extra field per heap.
    chunk_place
        Chunk placement callback (compatible with
        :class:`scipy.LowLevelCallable`). It will receive the `frequency`,
        `timestamp`, `beam_ants` and heap length items. It must also accept a
        user data pointer, which will point to the stream index (indexing into
        `multicast_endpoints`) as an int64.
    chunk_factory
        Factory function to initialise the chunks.
    """
    n_extra_chunks = max(2, max_chunks)  # Chunks that are being processed
    free_ringbuffer = spead2.recv.ChunkRingbuffer(max_chunks + n_extra_chunks)
    data_ringbuffer = spead2.recv.asyncio.ChunkRingbuffer(n_extra_chunks)
    group_config = spead2.recv.ChunkStreamGroupConfig(
        eviction_mode=spead2.recv.ChunkStreamGroupConfig.EvictionMode.LOSSY,
        max_chunks=max_chunks,
    )
    group = spead2.recv.ChunkStreamRingGroup(group_config, data_ringbuffer, free_ringbuffer)
    for _ in range(free_ringbuffer.maxsize):
        chunk = chunk_factory(group)
        chunk.recycle()

    # Needed for placing the individual heaps within the chunk.
    items = [FREQUENCY_ID, TIMESTAMP_ID, BEAM_ANTS_ID, spead2.HEAP_LENGTH_ID]
    for i, (endpoints, core) in enumerate(zip(multicast_endpoints, cores, strict=True)):
        user_data = np.array([i], np.int64)
        chunk_stream_config = spead2.recv.ChunkStreamConfig(
            items=items,
            max_chunks=max_chunks,
            max_heap_extra=max_heap_extra,
            place=scipy.LowLevelCallable(
                chunk_place,
                signature="void (void *, size_t, void *)",
                user_data=user_data.ctypes.data_as(ctypes.c_void_p),
            ),
        )
        # Opt in to real-time scheduling just while creating the thread pool,
        # so that the thread inherits it.
        scheduling_set = False
        try:
            old_policy = os.sched_getscheduler(0)
            old_param = os.sched_getparam(0)
            os.sched_setscheduler(0, os.SCHED_RR, os.sched_param(1))
            scheduling_set = True
        except PermissionError:
            logger.warning("Real-time scheduling could not be enabled (permission denied)")
        stream = group.emplace_back(spead2.ThreadPool(1, [core]), stream_config, chunk_stream_config)
        if scheduling_set:
            os.sched_setscheduler(0, old_policy, old_param)

        if use_ibv:
            config = spead2.recv.UdpIbvConfig(
                endpoints=endpoints,
                interface_address=interface_address,
                buffer_size=DEFAULT_RECV_BUFFER_SIZE,
                comp_vector=core,
            )
            stream.add_udp_ibv_reader(config)
        else:
            for ep in endpoints:
                stream.add_udp_reader(*ep, interface_address=interface_address)
    for stream in group:
        stream.start()
    return group


def create_baseline_correlation_product_receive_stream_group(
    interface_address: str,
    multicast_endpoints: list[tuple[str, int]],
    cores: Sequence[int],
    n_bls: int,
    n_chans: int,
    n_chans_per_substream: int,
    n_bits_per_sample: int,
    n_spectra_per_acc: int,
    int_time: float,
    n_samples_between_spectra: int,
    use_ibv: bool = False,
) -> spead2.recv.ChunkStreamRingGroup:
    """Create a spead2 recv stream for ingesting baseline correlation product data."""
    # Lifted from :class:`katgpucbf.xbgpu.XSend`.
    HEAP_PAYLOAD_SIZE = n_chans_per_substream * n_bls * COMPLEX * n_bits_per_sample // 8  # noqa: N806
    HEAPS_PER_CHUNK = n_chans // n_chans_per_substream  # noqa: N806
    timestamp_step = n_samples_between_spectra * n_spectra_per_acc

    # Heap placement function. Gets compiled so that spead2's C code can call it.
    # A chunk consists of all channels and all baselines for a single point in time.
    @numba.cfunc(types.void(types.CPointer(chunk_place_data), types.size_t, types.CPointer(types.int64)), nopython=True)
    def chunk_place(data_ptr, data_size, user_data_ptr):
        data = numba.carray(data_ptr, 1)
        items = numba.carray(intp_to_voidptr(data[0].items), 4, dtype=np.int64)
        channel_offset = items[0]
        timestamp = items[1]
        payload_size = items[3]
        # If the payload size doesn't match, discard the heap (could be descriptors etc).
        if payload_size == HEAP_PAYLOAD_SIZE:
            data[0].chunk_id = timestamp // timestamp_step
            data[0].heap_index = channel_offset // n_chans_per_substream
            data[0].heap_offset = data[0].heap_index * HEAP_PAYLOAD_SIZE

    stream_config = spead2.recv.StreamConfig(substreams=HEAPS_PER_CHUNK, explicit_start=True)

    # Assuming X-engines are at most 500ms out of sync with each other, with
    # one extra chunk for luck. May need to revisit that assumption for much
    # larger array sizes.
    max_chunks = max(round(0.5 / int_time), 1) + 1

    # Use one stream per core, and partition the endpoints between them.
    multicast_sets: list[list[tuple[str, int]]] = [[] for _ in cores]
    for i, endpoint in enumerate(multicast_endpoints):
        multicast_sets[i % len(cores)].append(endpoint)

    return _create_receive_stream_group(
        interface_address,
        multicast_sets,
        cores,
        use_ibv,
        stream_config,
        max_chunks,
        0,
        chunk_place.ctypes,
        # np.ones is used to ensure that the memory is paged in
        lambda stream_group: katgpucbf.recv.Chunk(
            present=np.ones(HEAPS_PER_CHUNK, np.uint8),
            data=np.ones((n_chans, n_bls, COMPLEX), dtype=np.dtype(f"int{n_bits_per_sample}")),
            sink=stream_group,
        ),
    )


def create_tied_array_channelised_voltage_receive_stream_group(
    interface_address: str,
    multicast_endpoints: Sequence[list[tuple[str, int]]],
    cores: Sequence[int],
    n_chans: int,
    n_chans_per_substream: int,
    n_bits_per_sample: int,
    n_spectra_per_heap: int,
    n_samples_between_spectra: int,
    decimation_factor: int,
    use_ibv: bool = False,
) -> spead2.recv.ChunkStreamRingGroup:
    """Create a spead2 recv stream for ingesting tied array channelised voltage data."""
    n_substreams = n_chans // n_chans_per_substream
    n_beams = len(multicast_endpoints)
    expected_payload_size = n_chans_per_substream * n_spectra_per_heap * COMPLEX * n_bits_per_sample // 8
    timestamp_step = n_spectra_per_heap * n_samples_between_spectra
    beam_ants_dtype = np.dtype(np.uint16)
    beam_ants_itemsize = beam_ants_dtype.itemsize

    @numba.cfunc(types.void(types.CPointer(chunk_place_data), types.size_t, types.CPointer(types.int64)), nopython=True)
    def chunk_place(data_ptr, data_size, user_data_ptr):
        data = numba.carray(data_ptr, 1)
        user_data = numba.carray(user_data_ptr, 1)  # Contains the beam index
        items = numba.carray(intp_to_voidptr(data[0].items), 4, dtype=np.int64)
        extra = numba.carray(intp_to_voidptr(data[0].extra), 1, dtype=beam_ants_dtype)
        channel_offset = items[0]
        timestamp = items[1]
        payload_size = items[3]
        beam = user_data[0]
        # If the payload size doesn't match, discard the heap (could be descriptors etc).
        if payload_size == expected_payload_size and timestamp >= 0:
            data[0].chunk_id = timestamp // timestamp_step
            data[0].heap_index = channel_offset // n_chans_per_substream + beam * n_substreams
            data[0].heap_offset = data[0].heap_index * payload_size
            extra[0] = items[2]  # beam_ants
            data[0].extra_size = beam_ants_itemsize
            data[0].extra_offset = data[0].heap_index * beam_ants_itemsize

    stream_config = spead2.recv.StreamConfig(substreams=n_substreams, explicit_start=True)

    # Allow about 1 GiB for resynchronising the B-engines in wideband.
    # In narrowband, reduce it by the decimation factor to avoid creating
    # an excessively high latency which slows down the test.
    chunk_size = expected_payload_size * n_substreams * n_beams
    max_chunks = math.ceil(1024**3 / chunk_size / decimation_factor)

    return _create_receive_stream_group(
        interface_address,
        multicast_endpoints,
        cores,
        use_ibv,
        stream_config,
        max_chunks,
        beam_ants_dtype.itemsize,
        chunk_place.ctypes,
        # np.ones is used to ensure that the memory is paged in
        lambda stream_group: katgpucbf.recv.Chunk(
            present=np.ones((n_beams, n_substreams), np.uint8),
            extra=np.ones((n_beams, n_substreams), beam_ants_dtype),
            data=np.ones((n_beams, n_chans, n_spectra_per_heap, COMPLEX), dtype=np.dtype(f"int{n_bits_per_sample}")),
            sink=stream_group,
        ),
    )


@contextlib.contextmanager
def diff_spead2_stats(receiver: XBReceiver) -> Generator[dict[str, int], None, None]:
    """Collect stream group statistics on entry and exit and return differences.

    The context manager value is a dictionary of statistics. Only "counter"
    mode statistics are returned, as maximum-value statistics cannot be
    meaningfully differenced. Note that the dictionary is only populated on
    exit from the context manager.
    """
    stream_group = receiver.stream_group
    delta_stats: dict[str, int] = {}
    init_stats = functools.reduce(operator.add, [stream.stats for stream in stream_group])
    init_incomplete_chunks = receiver.incomplete_chunks
    yield delta_stats
    final_stats = functools.reduce(operator.add, [stream.stats for stream in stream_group])
    final_incomplete_chunks = receiver.incomplete_chunks
    for stat in final_stats.config:
        if stat.mode == spead2.recv.StreamStatConfig.Mode.COUNTER:
            delta_stats[stat.name] = final_stats[stat.name] - init_stats[stat.name]
    delta_stats["incomplete_chunks"] = final_incomplete_chunks - init_incomplete_chunks


@dataclass(frozen=True, order=True, slots=True)
class VDIFTimestamp:
    """Identifier of an VDIF frameset."""

    seconds: int
    frame_nr: int
    ref_epoch: int
    frame_rate: int

    @property
    def timestamp(self) -> Time:
        """Timestamp of the VDIF frameset."""
        # ref_epoch is the number of half-years since 2000-01-01.
        ref_time = Time(
            dict(year=2000 + self.ref_epoch // 2, month=self.ref_epoch % 2 * 6 + 1), format="ymdhms", scale="utc"
        )
        seconds = self.seconds + self.frame_nr / self.frame_rate
        return ref_time + TimeDelta(seconds, format="sec", scale="tai")

    @property
    def linear(self) -> int:
        """Linear frame number counting from the ref epoch."""
        return self.seconds * self.frame_rate + self.frame_nr


@dataclass(frozen=True, slots=True)
class VDIFFrame:
    """Holds low-level information about a single VDIF frame."""

    seq_id: int
    thread_id: int
    timestamp: VDIFTimestamp
    raw_frame: Buffer  #: VDIF frame (including VDIF header but without VTP sequence header)


@dataclass(slots=True)
class VDIFFrameset:
    """Data for a VDIF frameset."""

    frames: Sequence[VDIFFrame]

    @property
    def timestamp(self) -> VDIFTimestamp:
        """Get the common timestamp of the frames."""
        return self.frames[0].timestamp


class TiedArrayResampledVoltageReceiver:
    """Receive tied-array-resampled-voltage streams from the V-engines."""

    VTP_HEADER_SIZE = 8
    VDIF_HEADER_SIZE = 32

    def __init__(
        self,
        cbf: CBFRemoteControl,
        stream_name: str,
        interface_address: str,
        sock: socket.socket | None = None,
        reorder_window: int = 32,
    ) -> None:
        self.stream_name = stream_name
        self.multicast_groups = endpoint_list_parser(DEFAULT_VTP_PORT)(
            cbf.init_sensors[f"{stream_name}.destination"].value.decode()
        )
        self.n_chans: int = cbf.init_sensors[f"{stream_name}.n-chans"].value
        # format: ["x", "y"]
        self.pol_ordering: list[str] = json.loads(cbf.init_sensors[f"{stream_name}.pol-ordering"].value)
        self.n_threads = self.n_chans * len(self.pol_ordering)
        self.veng_out_bits_per_sample: int = cbf.init_sensors[f"{stream_name}.veng-out-bits-per-sample"].value

        # all multicast groups must use the same port
        port = self.multicast_groups[0].port
        for multicast_group in self.multicast_groups:
            if multicast_group.port != port:
                raise ValueError("All multicast groups must use the same port")

        self.scale_factor_timestamp: float = cbf.init_sensors[f"{stream_name}.scale-factor-timestamp"].value
        self.power_int_time: float = cbf.init_sensors[f"{stream_name}.power-int-time"].value
        self.bandwidth: float = cbf.init_sensors[f"{stream_name}.bandwidth"].value
        # usable bandwidth from the V-engine after window function
        self.pass_bandwidth: float = cbf.init_sensors[
            f"{stream_name}.pass-bandwidth"
        ].value  # TODO: not resampled bandwidth?
        self.n_samples_per_frame: int = cbf.init_sensors[f"{stream_name}.n-samples-per-frame"].value
        self.frame_rate = round(self.bandwidth / self.n_samples_per_frame)
        self.sync_time: float = cbf.init_sensors[f"{stream_name}.sync-time"].value
        self.sample_bytes_per_frame = self.n_samples_per_frame * self.veng_out_bits_per_sample // 8
        packet_size = self.sample_bytes_per_frame + self.VDIF_HEADER_SIZE + self.VTP_HEADER_SIZE
        self._packet = bytearray(packet_size)
        # Number of times we've received a packet without sleeping
        self._sync_packets = 0

        # The V-engine applies DSP filters, and unlike the F-engine, the
        # timestamp used for the output corresponds to the centre input sample.
        # That means that to ensure a frame contains only samples after a
        # certain input timestamp, we need to add half the filter length to
        # the target output timestamp.
        fir_taps: int = cbf.init_sensors[f"{stream_name}.fir-taps"].value
        sideband_taps: int = cbf.init_sensors[f"{stream_name}.sideband-taps"].value
        src_streams: list[str] = cbf.config["outputs"][stream_name]["src_streams"]
        src_bandwidth: float = cbf.init_sensors[f"{src_streams[0]}.bandwidth"].value
        src_channels: int = cbf.init_sensors[f"{src_streams[0]}.n-chans"].value
        bandwidth_ratio = Fraction(src_bandwidth) / Fraction(self.bandwidth)
        # The inverse FFT takes an input spectrum with timestamp t and
        # generates time-domain samples with timestamps t, t+1, t+2, ... so we
        # need to include the length of one spectrum, which is just the inverse
        # of the channel bandwidth (src_channels - 1 might be sufficient, but
        # it's safe to be conservative).
        filter_shift = src_channels / src_bandwidth
        # fir_taps is for scipy.signal.upfirdn, and the units are in samples of
        # the upsampled signal.
        filter_shift += fir_taps / 2 / bandwidth_ratio.denominator / src_bandwidth
        filter_shift += sideband_taps / 2 / self.bandwidth
        self.filter_shift = TimeDelta(filter_shift, format="sec", scale="tai")

        if sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, IP_MULTICAST_ALL, 0)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 * 1024 * 1024)
            sock.bind(("", port))
            for multicast_group in self.multicast_groups:
                mreq = socket.inet_aton(multicast_group.host) + socket.inet_aton(interface_address)
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            sock.setblocking(False)
        self.sock = sock
        self.buffer: list[VDIFFrame] = []  # Kept sorted by sequence ID
        self.min_seq_id = 0  # Minimum sequence ID we're still willing to accept for reordering
        self.reorder_window = reorder_window
        # Frames dropped due to incomplete frameset or too old for reorder window and already missed frameset
        self.frame_older_than_window = 0
        self.duplicate_frames = 0
        self.incomplete_frameset_frames = 0
        self.missed_framesets = 0
        self.total_framesets = 0
        self.last_frameset_timestamp: int | None = None

        self.cbf = cbf

    async def _next_packet(self) -> None:
        # sock_recv_into will work synchronously if it can, but that can
        # prevent the event loop from ever getting a chance to run.
        # sleep(0) allows this. Performance is better if we don't sleep(0)
        # every time, so we pick a tuning number to balance responsiveness
        # with performance.
        self._sync_packets += 1
        if self._sync_packets == 16:
            await asyncio.sleep(0)
            self._sync_packets = 0

        packet_size = await asyncio.get_event_loop().sock_recv_into(self.sock, self._packet)
        assert packet_size == len(self._packet)
        # Using baseband to parse the header is expensive. We extract
        # words from the header then slice out the fields we want.
        (seq_id, seconds, ref_epoch_frame_nr, length, sample_bits_thread_id) = struct.unpack_from(
            "<QIIIxxH", self._packet
        )
        seconds = seconds & 0x3FFF_FFFF
        ref_epoch = (ref_epoch_frame_nr >> 24) & 0x3F
        frame_nr = ref_epoch_frame_nr & 0xFF_FFFF
        thread_id = sample_bits_thread_id & 0x3F
        length = (length & 0xFF_FFFF) * 8 - self.VDIF_HEADER_SIZE  # Raw value includes the header
        if frame_nr == 0:
            is_complex = sample_bits_thread_id >> 15
            assert not is_complex

        timestamp = VDIFTimestamp(seconds=seconds, frame_nr=frame_nr, ref_epoch=ref_epoch, frame_rate=self.frame_rate)
        frame = VDIFFrame(seq_id=seq_id, thread_id=thread_id, timestamp=timestamp, raw_frame=self._packet[8:])
        assert length == self.sample_bytes_per_frame
        if seq_id >= self.min_seq_id:
            self.min_seq_id = max(self.min_seq_id, seq_id - self.reorder_window)
            # Insert the new frame into its sorted position
            pos = bisect.bisect_left(self.buffer, seq_id, key=lambda f: f.seq_id)
            if pos == len(self.buffer) or self.buffer[pos].seq_id != seq_id:
                self.buffer.insert(pos, frame)
            else:
                logger.warning("Duplicate sequence ID: %d", seq_id)
                self.duplicate_frames += 1
        else:
            logger.debug("Frame too old: %d < %d", seq_id, self.min_seq_id)
            self.frame_older_than_window += 1

    def _calc_min_frame(self, min_time: Time, ref_epoch: int) -> int:
        """Compute the minimum linearised frame number that is at least `min_time`."""
        ref_time = VDIFTimestamp(0, 0, ref_epoch, frame_rate=self.frame_rate).timestamp
        to_wait_sec = (min_time - ref_time).sec
        return math.ceil(to_wait_sec * self.frame_rate)

    async def complete_framesets(
        self,
        min_timestamp: int | None = None,
        *,
        max_delay: int = DEFAULT_MAX_DELAY,
        time_limit: float | None = None,
    ) -> AsyncGenerator[VDIFFrameset, None]:
        """Yield complete framesets.

        Note that this iterator is only suitable for a single capture session.
        If the stream is stopped then restarted, create a new iterator.

        Parameters
        ----------
        min_timestamp
            Framesets that incorporate ADC samples dated prior to this time
            (after F-engine delay is applied) will be discarded. If the default
            of ``None`` is used, a value is computed via
            :meth:`CBFRemoteControl.steady_state_timestamp`.
        max_delay
            An upper bound on the delay set on any F-engine. This is used in
            the calculation of `min_timestamp` when no value is provided.
        time_limit
            If a floating-point value is given, the iteration will end after
            this many seconds. Note that no :exc:`asyncio.TimeoutError` will be
            raised.
        """
        if min_timestamp is None:
            min_timestamp = await self.cbf.steady_state_timestamp(max_delay=max_delay)
        min_time = Time(self.sync_time, format="unix", scale="utc") + TimeDelta(
            min_timestamp / self.scale_factor_timestamp, format="sec", scale="tai"
        )

        vlbi_delay = await self.cbf.product_controller_client.sensor_value(f"{self.stream_name}.delay", float)
        min_time += TimeDelta(vlbi_delay, format="sec", scale="tai") + self.filter_shift

        # Computing timestamps is expensive. So once we know the frame rate and
        # ref epoch, we can convert it into a minimum linearised frame number.
        min_frame: int | None = None

        try:
            async with asyncio.timeout(time_limit) as timer:
                while True:
                    # Check if we have a complete frameset at the start of the buffer.
                    if self.buffer:
                        frame0 = self.buffer[0]
                        if min_frame is None:
                            min_frame = self._calc_min_frame(min_time, frame0.timestamp.ref_epoch)
                        if frame0.seq_id <= self.min_seq_id and len(self.buffer) >= self.n_threads:
                            prefix = self.buffer[: self.n_threads]
                            if all(
                                frame.timestamp == frame0.timestamp and frame.seq_id < frame0.seq_id + self.n_threads
                                for frame in prefix
                            ) and sorted(frame.thread_id for frame in prefix) == list(range(self.n_threads)):
                                # Make sure we don't re-accept these packets
                                del self.buffer[: self.n_threads]
                                self.min_seq_id = max(self.min_seq_id, prefix[0].seq_id + self.n_threads)
                                prefix.sort(key=lambda frame: frame.thread_id)
                                frame0_linear = frame0.timestamp.linear
                                if frame0_linear >= min_frame:
                                    logger.debug("Yielding frameset %d", frame0_linear)
                                    n_missed_framesets = 0
                                    if self.last_frameset_timestamp is not None:
                                        n_missed_framesets = frame0_linear - self.last_frameset_timestamp - 1
                                        if n_missed_framesets < 0:
                                            logger.warning(
                                                "Couldn't calculate number of missed framesets,"
                                                + " timestamp difference between last and new frameset: %d",
                                                frame0_linear - self.last_frameset_timestamp,
                                            )
                                            n_missed_framesets = 0

                                    self.missed_framesets += n_missed_framesets
                                    if n_missed_framesets > 0:
                                        logger.debug("Missed %d frame sets", n_missed_framesets)
                                    self.total_framesets += n_missed_framesets + 1
                                    self.last_frameset_timestamp = frame0_linear

                                    yield VDIFFrameset(prefix)
                                    # Note: at this point the buffer must be in the correct state, because
                                    # this generator might be closed after yielding and a new call to
                                    # complete_framesets started; any cleanup that you might put here
                                    # is not guaranteed to run.
                                else:
                                    logger.debug(
                                        "Skipping frameset because of min_timestamp: %d < %d", frame0_linear, min_frame
                                    )
                                    self.total_framesets += 1
                                continue

                        if frame0.seq_id <= self.min_seq_id - self.n_threads:
                            # If this frameset isn't complete now, it never will be. Drop the frame.
                            logger.debug("Dropping frame due to incomplete frameset: %d", frame0.timestamp.linear)
                            del self.buffer[0]
                            self.incomplete_frameset_frames += 1
                            continue

                    # If we didn't hit a continue above, we need more data from the network
                    await self._next_packet()
        except TimeoutError:
            if not timer.expired():
                raise  # The TimeoutError came from something else

    async def next_complete_frameset(self, min_timestamp: int | None = None) -> VDIFFrameset:
        """Listen until a single complete VDIF frameset is available, then return it."""
        async with aclosing(self.complete_framesets(min_timestamp=min_timestamp)) as frameset_it:
            async for frameset in frameset_it:
                return frameset
        async for frameset in self.complete_framesets(min_timestamp=min_timestamp):
            return frameset
        raise RuntimeError("stream was shut down before we received a complete frameset")

    async def wait_complete_frameset(
        self, min_timestamp: int | None = None, *, timeout: float | None = DEFAULT_TIMEOUT
    ) -> VDIFTimestamp:
        """Wait until a complete VDIF frameset is available and return the timestamp."""
        async with asyncio.timeout(timeout):
            return (await self.next_complete_frameset(min_timestamp=min_timestamp)).timestamp

    def close(self) -> None:
        """Close the socket."""
        self.sock.close()
        self.buffer.clear()


@contextlib.contextmanager
def diff_vdif_stats(receiver: TiedArrayResampledVoltageReceiver) -> Generator[dict[str, int], None, None]:
    """Collect frameset statistics on entry and exit and return differences.

    The context manager value is a dictionary of statistics.
    Note that the dictionary is only populated on exit from the context manager.
    """
    delta_stats: dict[str, int] = {}
    init_missed_framesets = receiver.missed_framesets
    init_frame_older_than_window = receiver.frame_older_than_window
    init_incomplete_frameset_frames = receiver.incomplete_frameset_frames
    init_duplicate_frames = receiver.duplicate_frames
    init_total_framesets = receiver.total_framesets
    yield delta_stats
    final_missed_framesets = receiver.missed_framesets
    final_frame_older_than_window = receiver.frame_older_than_window
    final_incomplete_frameset_frames = receiver.incomplete_frameset_frames
    final_duplicate_frames = receiver.duplicate_frames
    final_total_framesets = receiver.total_framesets
    delta_stats["missed_framesets"] = final_missed_framesets - init_missed_framesets
    delta_stats["frame_older_than_window"] = final_frame_older_than_window - init_frame_older_than_window
    delta_stats["incomplete_frameset_frames"] = final_incomplete_frameset_frames - init_incomplete_frameset_frames
    delta_stats["duplicate_frames"] = final_duplicate_frames - init_duplicate_frames
    delta_stats["total_framesets"] = final_total_framesets - init_total_framesets
