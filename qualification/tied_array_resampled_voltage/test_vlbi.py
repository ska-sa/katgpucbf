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

"""Test for tied-array-resampled-voltage stream."""

import asyncio
import contextlib
import io
import math
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from datetime import UTC, datetime
from math import ceil

import numpy as np
import pytest
from baseband.vdif.header import VDIFHeader
from matplotlib.figure import Figure
from pytest_check import check

from katgpucbf.pytest_plugins.reporter import Reporter, plot_focus
from katgpucbf.utils import TimeConverter
from qualification.cbf import CBFRemoteControl
from qualification.types import AsyncRunner
from test.qualification.test_recv import BasebandVDIFFrame

from ..recv import TiedArrayChannelisedVoltageReceiver, TiedArrayResampledVoltageReceiver, VDIFFrameset

CAPTURE_SECONDS = 5
# Find the impulse above the noise floor by this many standard deviations.
IMPULSE_THRESHOLD_SIGMA = 6.5
DELAY_TOLERANCE = 2e-6  # seconds
FRAMESETS_TO_CAPTURE = 10
VGPU_SAMPLES_PER_FRAME = 32000
STATION = "Me"


async def max_retry_test(
    test_procedure: Callable[[int], Awaitable[bool]], max_attempts: int, retry_interval: float
) -> tuple[bool, int]:
    """
    Test a subroutine with a maximum number of attempts and a retry interval.

    Parameters
    ----------
    test_procedure
        An asynchronous subroutine that takes an integer indicating the attempt number
        and returns a boolean `True` if the test passed or `False` if the test failed.
    max_attempts
        The maximum number of attempts.
    retry_interval
        The retry interval in seconds.

    Returns
    -------
    bool
        Whether the test passed.
    int
        Zero-indexed attempt (whether successful or not).
    """
    loop = asyncio.get_running_loop()
    for attempt_num in range(max_attempts):
        start_time = loop.time()
        if await test_procedure(attempt_num):
            return True, attempt_num
        sleep_period = retry_interval - (loop.time() - start_time)
        await asyncio.sleep(sleep_period)
    return False, attempt_num


@pytest.mark.name("VLBI mean power")
async def test_mean_power(
    pdf_report: Reporter,
    receive_tied_array_resampled_voltage: TiedArrayResampledVoltageReceiver,
    receive_tied_array_channelised_voltage: TiedArrayChannelisedVoltageReceiver,
    cbf: CBFRemoteControl,
    pass_channels: slice,
    run_async: AsyncRunner,
) -> None:
    """Test mean-power sensor values.

    Verification method
    -------------------
    Verified by means of test. Inject a white noise signal on the v polarity dsim stream
    and set beam weights so that a single antenna contributes to the resampled voltages.
    Wait until each ``mean-power`` sensor timestamp is after the system steady-state timestamp
    (plus one ``power-int-time`` so the averaging window is entirely post-steady-state).
    Measure mean power from the tied-array channelised voltage stream v polarity over the
    passband channels, and compare against x polarity ``mean-power`` sensor.
    The values must agree to within 0.5%. During the test the mean power for the y polarity
    is verified to be zero.

    Verify the mean power sensor values are updated every ``power-int-time`` seconds.
    Measured by taking the mean power sensor values at a rate of ``2 / power-int-time`` Hz and verifying
    the time taken for each sensor value update is equal to ``power-int-time``.
    """
    receiver = receive_tied_array_resampled_voltage
    pcc = cbf.product_controller_client

    pdf_report.step("Verify power integration time sensor value is 1.0.")
    power_int_time = cbf.init_sensors[f"{receiver.stream_name}.power-int-time"].value
    with check:
        assert power_int_time == 1.0, "Power integration time is not 1.0"

    pdf_report.step("Set beam weights.")
    async with asyncio.TaskGroup() as tg:
        for i, name in enumerate(receive_tied_array_channelised_voltage.stream_names):
            weights = [0.0] * len(receive_tied_array_channelised_voltage.source_indices[i])
            weights[0] = 1.0
            tg.create_task(pcc.request("beam-weights", name, *weights))

    pdf_report.detail("Beam weights set to use antenna 0.")

    pdf_report.step("Inject white noise signal.")
    dsim_signals = "0;wgn(0.02);"  # [h, v] pol ordering
    async with asyncio.TaskGroup() as tg:
        for dsim_name in cbf.dsim_names:
            tg.create_task(pcc.request("dsim-signals", dsim_name, dsim_signals))
    pdf_report.detail(f"Set dsim signals to {dsim_signals}.")

    pdf_report.step("Wait for mean-power sensors to reach steady state.")
    time_converter = TimeConverter(receiver.sync_time, receiver.scale_factor_timestamp)
    steady_state_unix = time_converter.adc_to_unix(await cbf.steady_state_timestamp())
    min_sensor_time = steady_state_unix + receiver.power_int_time

    sensor_names = [
        f"{receiver.stream_name}.{pol}{chan}.mean-power"
        for pol in receiver.pol_ordering
        for chan in range(receiver.n_chans)
    ]
    x_pol = receiver.pol_ordering.index("x")
    x_indices = slice(x_pol * receiver.n_chans, (x_pol + 1) * receiver.n_chans, receiver.n_chans)
    y_pol = receiver.pol_ordering.index("y")
    y_indices = slice(y_pol * receiver.n_chans, (y_pol + 1) * receiver.n_chans, receiver.n_chans)

    pdf_report.step("Measure power from tied-array channelised voltage.")
    _, tacv_data = await receive_tied_array_channelised_voltage.next_complete_chunk_data()
    tacv_data = tacv_data.astype(np.float64).view(np.complex128)[..., 0]  # Convert to complex128
    # Only use the passband channels for beam zero for the power calculation and the first beam's `v polarity` data.
    tacv_data = tacv_data[1][pass_channels]
    tacv_power = (np.square(tacv_data.real) + np.square(tacv_data.imag)).mean()
    pdf_report.detail(f"Mean TACV power over passband channels: {tacv_power}.")

    sample_rate = 2 / power_int_time  # twice per int-time to guarantee we won't miss the update.
    # TODO: See NGC-2099 & 1689: Because the data is zero for the first several seconds,
    # we can't determine the period of the test to run, so we run for 5 seconds.
    seconds = 5
    samples = ceil(seconds * sample_rate)
    mean_power_sensor_timestamps = np.zeros((len(sensor_names), samples), float)
    mean_power_sensor_values = np.zeros_like(mean_power_sensor_timestamps)

    async def wait_mean_power_steady_state(j: int) -> bool:
        for i, name in enumerate(sensor_names):
            reading = await pcc.sensor_reading(name, float)
            mean_power_sensor_timestamps[i, j] = reading.timestamp
            if reading.status.valid_value():
                mean_power_sensor_values[i, j] = reading.value
            else:
                mean_power_sensor_values[i, j] = np.nan

        return bool(
            np.all(mean_power_sensor_timestamps[:, j] >= min_sensor_time)
            and np.all(mean_power_sensor_values[x_indices, j] == pytest.approx(tacv_power, rel=5e-3))
            and np.all(mean_power_sensor_values[y_indices, :] == pytest.approx(0.0, rel=5e-3))
        )

    pdf_report.step("Compare mean-power sensors against expected TACV power.")
    test_passed, last_attempt = await max_retry_test(wait_mean_power_steady_state, samples, 1 / sample_rate)
    with check:
        assert test_passed, (
            f"X polarity mean power does not agree to within 0.5% of TACV v polarity power after {samples} retries."
        )
        assert tacv_power > 0.0

    pdf_report.detail(
        f"Mean power sensor readings from {datetime.fromtimestamp(np.min(mean_power_sensor_timestamps[:, 0]), UTC)}"
        f" to {datetime.fromtimestamp(np.max(mean_power_sensor_timestamps[:, last_attempt]), UTC)}"
        f" in {last_attempt + 1} steps."
    )

    # Subtract time of first reading to make time relative to first reading
    mean_power_sensor_timestamps -= mean_power_sensor_timestamps[:, :1]
    fig = Figure(tight_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_xlabel("Timestamp (s)")
    ax.set_ylabel("Mean Power (dB)")
    ax.set_title("Mean Power Sensor Values")
    for i, name in enumerate(sensor_names):
        plot_focus(
            ax,
            slice(0, last_attempt + 1),
            mean_power_sensor_timestamps[i, : last_attempt + 1],
            mean_power_sensor_values[i, : last_attempt + 1],
            label=name,
        )
    ax.legend()
    await run_async(pdf_report.figure, fig)

    pdf_report.step("Verify mean-power sensor values are updated at the power-int-time intervals.")
    for i, sensor_name in enumerate(sensor_names):
        timestamp_diffs = np.diff(np.unique(mean_power_sensor_timestamps[i, : last_attempt + 1]))
        assert len(timestamp_diffs) > 0
        with check:
            np.testing.assert_allclose(
                timestamp_diffs,
                power_int_time,
                err_msg=f"{sensor_name} values were not updated at the power-int-time intervals.",
            )
            pdf_report.detail(f"{len(timestamp_diffs)} unique updates found for {sensor_name}.")


@pytest.mark.name("VLBI VDIF output")
async def test_vlbi_vdif(  # noqa: D103
    pdf_report: Reporter,
    receive_tied_array_resampled_voltage: TiedArrayResampledVoltageReceiver,
) -> None:
    # The docstring is re-assigned after the function so that it can use an f-string.
    assert receive_tied_array_resampled_voltage is not None
    receiver = receive_tied_array_resampled_voltage
    pdf_report.step("Collect a valid VDIF frameset.")
    # capture a few valid framesets
    framesets = []
    async with aclosing(receiver.complete_framesets()) as frameset_it:
        async for frameset in frameset_it:
            framesets.append(frameset)
            if len(framesets) >= FRAMESETS_TO_CAPTURE:
                break

    pdf_report.detail(
        "Verify we have `n_chans * len(pol_ordering)` threads in the set and that the VDIFHeader structure is correct."
    )
    with check:
        for frameset in framesets:
            assert len(frameset.frames) == receiver.n_chans * len(receiver.pol_ordering)
            for frame in frameset.frames:
                buffer = io.BytesIO(frame.raw_frame)
                header = VDIFHeader.fromfile(buffer)
                assert header.bps == 2
                assert not header.complex_data
                assert header.edv == 0
                assert header.nchan == 1
                assert header.station == STATION
                assert header.samples_per_frame == VGPU_SAMPLES_PER_FRAME
                assert frame.timestamp.seconds <= 189 * 24 * 3600


test_vlbi_vdif.__doc__ = f"""Test VDIF frame headers and output.

    Verification method
    -------------------
    Collect {FRAMESETS_TO_CAPTURE} framesets. For each frame in each frameset, verify that:

    - EDV is 0.
    - header.complex_data is False.
    - header.nchan is 1.
    - header.station is {STATION}.
    - There are {VGPU_SAMPLES_PER_FRAME} samples.
    - There are 2 bits per sample.
    - The number of seconds since the reference epoch is no more than 186 days.
    """


def dsim_start_sample(
    frameset: VDIFFrameset,
    sync_time: float,
    scale_factor_timestamp: float,
    dsim_period: int,
    sample_rate: float,
) -> int:
    """Output sample index of the next dsim period boundary at or after ``frameset``.

    The dsim waveform repeats every ``dsim_period`` ADC samples and is phase-zero
    at multiples of that period measured from sync.
    """
    adc = (frameset.timestamp.timestamp.unix - sync_time) * scale_factor_timestamp
    boundary = math.ceil(adc / dsim_period) * dsim_period
    start = (boundary - adc) * sample_rate / scale_factor_timestamp
    return max(0, math.ceil(start - 1e-6))


def seek_thread_samples(
    framesets: list[VDIFFrameset],
    sync_time: float,
    scale_factor_timestamp: float,
    dsim_period: int,
    sample_rate: float,
    n_samples: int,
) -> list[np.ndarray] | None:
    """Return ``n_samples`` per thread, starting at the dsim period boundary.

    Parameters
    ----------
    framesets
        Framesets covering the dsim start sample and the samples after it.
    sync_time
        UNIX time of ADC sample 0.
    scale_factor_timestamp
        ADC samples per second.
    dsim_period
        Dsim waveform period in ADC samples.
    sample_rate
        VLBI output samples per second.
    n_samples
        Number of output samples to return from the dsim start.

    Returns
    -------
    list[np.ndarray] | None
        Samples split by thread, or ``None`` when the framesets do not cover
        the dsim start sample and ``n_samples`` after it.
    """
    start = dsim_start_sample(framesets[0], sync_time, scale_factor_timestamp, dsim_period, sample_rate)
    per_thread_id: list = [[] for _ in range(len(framesets[0].frames))]
    for frameset in framesets:
        for k, vdif_frame in enumerate(frameset.frames):
            frame = BasebandVDIFFrame.fromfile(io.BytesIO(vdif_frame.raw_frame))
            per_thread_id[k].append(np.reshape(frame.data, -1))
    thread_samples = [np.concatenate(parts) for parts in per_thread_id]
    if start + n_samples > len(thread_samples[0]):
        raise ValueError("not enough samples to return")
    return [samples[start : start + n_samples] for samples in thread_samples]


def impulse_threshold(magnitude: np.ndarray) -> float:
    """Magnitude above which a sample belongs to the impulse."""
    return float(magnitude.mean() + IMPULSE_THRESHOLD_SIGMA * magnitude.std())


def impulse_location(magnitude: np.ndarray) -> float:
    """Sample index of the single impulse in ``samples``.

    The impulse is the samples whose magnitude is more than ``IMPULSE_THRESHOLD_SIGMA``
    standard deviations above the mean magnitude. It is located midway between the
    first and last of them, or at the largest magnitude if no sample is that far
    above the mean.
    """
    above = np.flatnonzero(magnitude > impulse_threshold(magnitude))
    if above.size == 0:
        return float(np.argmax(magnitude))
    return float(above[0] + above[-1]) / 2


@pytest.mark.name("VLBI group delay compensation")
@pytest.mark.no_capture_start("gpucbf.tied_array_resampled_voltage")
async def test_vlbi_delay_compensation(
    pdf_report: Reporter,
    cbf: CBFRemoteControl,
    receive_tied_array_resampled_voltage: TiedArrayResampledVoltageReceiver,
    receive_tied_array_channelised_voltage: TiedArrayChannelisedVoltageReceiver,
    run_async: AsyncRunner,
) -> None:
    """Measure group delay for one tone spacing, as a fraction of a channel."""
    receiver = receive_tied_array_resampled_voltage
    # TODO(NGC-2186): Refactor `compute_tone_gain` away from the receiver to a utility function.
    b_receiver = receive_tied_array_channelised_voltage
    pcc = cbf.product_controller_client
    # filter-group-delay is in ADC samples; vlbi-delay is in seconds.
    delay_samples = cbf.init_sensors["antenna-channelised-voltage.filter-group-delay"].value
    delay = delay_samples / b_receiver.adc_sample_rate

    dsim_names = cbf.dsim_names
    dsim_period = int(cbf.init_sensors[f"{dsim_names[0]}.max-period"].value)
    dsim_resolution = b_receiver.adc_sample_rate / dsim_period  # in Hz
    receiver_sample_rate = receiver.frame_rate * receiver.n_samples_per_frame
    # One dsim period is not an integer number of VLBI samples, so round to the nearest sample.
    n_samples = round(dsim_period * receiver_sample_rate / receiver.scale_factor_timestamp)
    assert n_samples > 2  # todo: find the correct factor to verify that the frequency resolution is good enough.
    assert len(cbf.dsim_names) == 1
    gain = b_receiver.compute_tone_gain(1, 80)

    pdf_report.step("Setup dsim signals and gains.")
    # set a positive delay so the first comb period is inside the window without measuring the ringing instead.
    dsim_signals = f"signal=delay(comb(0.8, {dsim_resolution}), {int(-2 * delay_samples)})+wgn(0.0001); signal;signal;"
    async with asyncio.TaskGroup() as tg:
        pdf_report.detail(f"Creating comb signal at {dsim_resolution} Hz.")
        for dsim_name in dsim_names:
            tg.create_task(pcc.request("dsim-signals", dsim_name, dsim_signals))
        tg.create_task(cbf.product_controller_client.request("gain-all", "antenna-channelised-voltage", 0))
        tg.create_task(cbf.product_controller_client.request("gain-all", "wideband-antenna-channelised-voltage", 0))
        tg.create_task(pcc.request("vlbi-delay", receiver.stream_name, 0))

    pdf_report.detail(
        f"Setting gain for {len(b_receiver.input_labels)} antenna-channelised-voltage streams to {gain:.3f}."
    )
    await pcc.request("gain", "antenna-channelised-voltage", b_receiver.input_labels[0], gain)
    await pcc.request("gain", "antenna-channelised-voltage", b_receiver.input_labels[1], gain)

    channels_keys = ["high", "low"]
    n_pols = len(receiver.pol_ordering)
    # Each channel's polarisations are adjacent, build the index for each polarisation to thread index.
    # example: [0, 2] for X, [1, 3] for Y.
    pol_channel_indices = [
        [base + channel_i * n_pols for channel_i in range(len(channels_keys))] for base in range(n_pols)
    ]

    def samples_for_window(
        framesets: list[VDIFFrameset],
    ) -> tuple[bool, dict[tuple[str, str], np.ndarray] | None]:
        """Return the samples of one window, split by channel and polarisation.

        ``None`` means the window was dropped because frames were skipped.
        """
        skipped = np.array(
            [  # only care about frames skipped inside the window
                framesets[i + 1].timestamp.linear - framesets[i].timestamp.linear - 1 for i in range(len(framesets) - 1)
            ]
        )
        if np.any(skipped > 0):
            return False, None

        thread_samples = seek_thread_samples(
            framesets,
            receiver.sync_time,
            receiver.scale_factor_timestamp,
            dsim_period,
            receiver_sample_rate,
            n_samples,
        )
        if thread_samples is None:
            return False, None
        # TODO: Compute the group delay from the thread samples.
        window_samples: dict[tuple[str, str], np.ndarray] = {}
        for pol_i, pol in enumerate(receiver.pol_ordering):
            for chan_i, channel in enumerate(channels_keys):
                samples = np.asarray(
                    np.reshape(thread_samples[pol_channel_indices[pol_i][chan_i]], -1), dtype=np.float64
                )
                window_samples[(channel, str(pol))] = samples
        return True, window_samples

    def offset_from_peak(peak_index: float) -> float:
        """Return the impulse offset from sample zero, the dsim period start."""
        return peak_index / receiver_sample_rate

    def window_impulse_offsets(
        window_samples: dict[tuple[str, str], np.ndarray],
    ) -> dict[tuple[str, str], float]:
        """Impulse offset for one dsim-aligned window."""
        found = {}
        for key, samples in window_samples.items():
            found[key] = offset_from_peak(impulse_location(samples))
        return found

    async def measure_delays(
        origin: float,
    ) -> tuple[
        dict[tuple[str, str], np.ndarray],
        dict[tuple[str, str], np.ndarray],
        dict[tuple[str, str], np.ndarray],
    ]:
        """Capture windows that each start on a dsim period boundary.

        Measurements continue until ``CAPTURE_SECONDS`` of samples have been
        analysed. Each returned dict is keyed by ``(channel, polarisation)``.
        The first two arrays are one waveform per channel and polarisation: at each
        sample, the mean absolute value across windows aligned to the dsim boundary. Times are
        seconds from that boundary. The window holds one impulse, located by
        ``impulse_location``. The third value is its offset from sample zero. The
        fourth is the standard deviation of that offset across windows.
        """
        envelopes: dict[tuple[str, str], np.ndarray] = {}
        window_offsets: dict[tuple[str, str], list[float]] = {}
        pdf_report.detail(f"Measure from dsim period start until {CAPTURE_SECONDS * 1e3:.3f} ms has elapsed.")
        elapsed = 0.0
        windows_lost = 0
        n_windows = 0
        time_converter = TimeConverter(receiver.sync_time, receiver.scale_factor_timestamp)
        min_timestamp = round(time_converter.unix_to_adc(origin))
        async with contextlib.aclosing(receiver.complete_framesets(min_timestamp=min_timestamp)) as framesets_generator:
            collected: list[VDIFFrameset] = []
            async for frameset in framesets_generator:
                if collected and frameset.timestamp.seconds != collected[0].timestamp.seconds:
                    collected.clear()
                collected.append(frameset)
                start = dsim_start_sample(
                    collected[0],
                    receiver.sync_time,
                    receiver.scale_factor_timestamp,
                    dsim_period,
                    receiver_sample_rate,
                )
                if len(collected) * receiver.n_samples_per_frame < start + n_samples:
                    continue
                ok, window_samples = await run_async(samples_for_window, collected)
                if not ok or window_samples is None:
                    windows_lost += 1
                else:
                    for key, samples in window_samples.items():
                        # Because the impulse is wobbling both positive and negative,
                        # np.abs prevents the averaging from cancelling itself out.
                        samples = np.abs(samples)
                        if key in envelopes:
                            envelopes[key] += samples
                        else:
                            envelopes[key] = samples
                    detected = await run_async(window_impulse_offsets, window_samples)
                    for key, offset in detected.items():
                        window_offsets.setdefault(key, []).append(offset)
                    n_windows += 1
                    elapsed += n_samples / receiver_sample_rate

                collected = []
                if elapsed >= CAPTURE_SECONDS:
                    break
        assert elapsed >= CAPTURE_SECONDS, "capture ended before CAPTURE_SECONDS elapsed"
        pdf_report.detail(f"Captured {n_windows} windows, {n_samples} samples each, synced to the dsim period.")
        if windows_lost > 0:
            pdf_report.detail(f"Lost {windows_lost} windows due to skipped frames.")
        sample_times = {}
        sample_values = {}
        intervals = {}
        for samples in envelopes.values():
            samples /= n_windows
        for key, samples in envelopes.items():
            sample_times[key] = np.arange(samples.size) / receiver_sample_rate
            sample_values[key] = samples
            location = await run_async(impulse_location, samples)
            # Sample 0 is a dsim boundary, an integer number of comb periods from sync.
            offset = offset_from_peak(location)
            intervals[key] = np.array([offset])
        for key in intervals.keys():
            std = np.array([float(np.std(np.array(window_offsets.get(key)), ddof=1))])
            pdf_report.detail(
                f"Standard deviation of the impulse offset on the {key[0]} {key[1]} thread is {std[0] * 1e6:.3f} µs."
            )
        return sample_times, sample_values, intervals

    async def plot_captured_windows(
        sample_times: dict[tuple[str, str], np.ndarray],
        sample_values: dict[tuple[str, str], np.ndarray],
        description: str,
    ) -> None:
        """Plot the mean waveform of every channel and polarisation on one set of axes."""
        span = float(np.max(next(iter(sample_times.values()))))
        time_scale, time_unit = (1e3, "ms") if span >= 1e-3 else (1e6, "µs")
        fig = Figure(tight_layout=True)
        ax = fig.add_subplot()
        for channel in channels_keys:
            for pol in receiver.pol_ordering:
                key = (channel, str(pol))
                (line,) = ax.plot(
                    sample_times[key] * time_scale, sample_values[key], linewidth=0.6, label=f"{channel} {pol}"
                )
                threshold = impulse_threshold(sample_values[key])
                ax.axhline(threshold, color=line.get_color(), linestyle=":")

        ax.set_xlabel(f"Time from dsim period ({time_unit})")
        ax.set_ylabel("Sample")
        ax.set_title(f"Mean absolute value across windows ({description})")
        # loc="best" searches every plotted point, which is very slow for waveforms this long.
        ax.legend(loc="upper right")
        await run_async(pdf_report.figure, fig)

    await pcc.request("capture-start", receiver.stream_name)
    pdf_report.step("Measure unadjusted delays.")
    time_converter = TimeConverter(receiver.sync_time, receiver.scale_factor_timestamp)
    origin = time_converter.adc_to_unix(await cbf.steady_state_timestamp())

    (
        unadjusted_times,
        unadjusted_values,
        unadjusted_intervals,
    ) = await measure_delays(origin)

    # vlbi-delay is rejected while a capture is running.
    await pcc.request("capture-stop", receiver.stream_name)
    receiver.buffer.clear()
    receiver.last_frameset_timestamp = None
    await plot_captured_windows(
        unadjusted_times,
        unadjusted_values,
        "vlbi-delay set to zero",
    )

    pdf_report.step("Measure adjusted delays.")
    pdf_report.detail(f"Set vlbi-delay to {delay * 1e6:.3f} µs, delay expected.")

    await pcc.request("vlbi-delay", receiver.stream_name, delay)
    await pcc.request("capture-start", receiver.stream_name)
    # vlbi-delay does not move steady-state-timestamp
    origin = await cbf.dsim_time()
    (
        adjusted_times,
        adjusted_values,
        adjusted_intervals,
    ) = await measure_delays(origin)

    await plot_captured_windows(
        adjusted_times,
        adjusted_values,
        f"vlbi-delay set to {delay * 1e6:.3f} µs",
    )
    pdf_report.step(f"Check the adjusted values are within {DELAY_TOLERANCE * 1e6:.3f} µs of the expected value.")
    with check:
        adjusted_vals = np.array(list(adjusted_intervals.values()))
        unadjusted_vals = np.array(list(unadjusted_intervals.values()))

        np.testing.assert_allclose(unadjusted_vals, -3 * delay, atol=DELAY_TOLERANCE)
        pdf_report.detail(f"Unadjusted values are correctly delayed by {-3 * delay * 1e6:.3f} µs.")

        np.testing.assert_allclose(adjusted_vals, -2 * delay, atol=DELAY_TOLERANCE)
        pdf_report.detail(f"Adjusted values are correctly delayed by {-2 * delay * 1e6:.3f} µs.")


test_vlbi_delay_compensation.__doc__ = f"""Test group delay compensation.

    Verification method
    -------------------
    Generate a delayed impulse every dsim period, with vlbi-delay at zero, measure each
    impulse over windows of one dsim period and average over {CAPTURE_SECONDS * 1e3:.3f} ms. Repeat for delay
    vlbi-delay set equal to the group-delay. The difference between the two values should be within
    {DELAY_TOLERANCE * 1e6:.3f} µs. A constant delay is required to prevent the impulse from being on both sides
    of the dsim period boundary.
    """
