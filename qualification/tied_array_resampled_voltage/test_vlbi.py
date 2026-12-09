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
from datetime import UTC, datetime

import numpy as np
import pytest
from matplotlib.figure import Figure
from pytest_check import check

from katgpucbf.pytest_plugins.reporter import Reporter, plot_focus
from katgpucbf.utils import TimeConverter
from qualification.cbf import CBFRemoteControl
from qualification.types import AsyncRunner
from test.qualification.test_recv import BasebandVDIFFrame

from ..recv import TiedArrayChannelisedVoltageReceiver, TiedArrayResampledVoltageReceiver, VDIFFrameset

FRAMESETS_TO_CAPTURE = 10
CAPTURE_SECONDS = 2
TEST_PARAM_ONE = [1]
FRAMESETS_PER_WINDOW = 15  # just enough to always get a single impulse in the window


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
    """Test mean-power sensor values against tied-array channelised voltage.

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
    """
    receiver = receive_tied_array_resampled_voltage
    pcc = cbf.product_controller_client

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

    sensor_names = [f"{receiver.stream_name}.x{chan}.mean-power" for chan in range(receiver.n_chans)]

    pdf_report.step("Measure power from tied-array channelised voltage.")
    _, tacv_data = await receive_tied_array_channelised_voltage.next_complete_chunk_data()
    tacv_data = tacv_data.astype(np.float64).view(np.complex128)[..., 0]  # Convert to complex128
    # Only use the passband channels for beam zero for the power calculation and the first beam's `v polarity` data.
    tacv_data = tacv_data[1][pass_channels]
    tacv_power = (np.square(tacv_data.real) + np.square(tacv_data.imag)).mean()
    pdf_report.detail(f"Mean TACV power over passband channels: {tacv_power}.")

    # TODO: See NGC-2099 & 1689: Because the data is zero for the first several seconds,
    # for now just retry with .2 second intervals (sample rate of 5) since steady state is
    # not known beforehand.
    sample_rate = 5
    seconds = 5
    samples = seconds * sample_rate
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
            and np.all(mean_power_sensor_values[:, j] == pytest.approx(tacv_power, rel=5e-3))
        )

    pdf_report.step("Compare mean-power sensors against TACV power.")
    test_passed, last_attempt = await max_retry_test(wait_mean_power_steady_state, samples, 1 / sample_rate)
    with check:
        assert test_passed, (
            f"X polarity mean power does not agree to within 0.5% of TACV v polarity power after {samples} retries."
        )
        assert tacv_power > 0.0

    pdf_report.step("Y polarity mean power sensors should be zero.")
    for chan in range(receiver.n_chans):
        sensor_name = f"{receiver.stream_name}.y{chan}.mean-power"
        reading = await pcc.sensor_reading(sensor_name, float)
        with check:
            assert reading.value == pytest.approx(0.0, rel=5e-3), (
                f"Y polarity mean power for channel {chan} is not zero: {reading.value}"
            )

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


@pytest.mark.name("VLBI VDIF output")
async def test_vlbi_vdif(
    pdf_report: Reporter,
    receive_tied_array_resampled_voltage: TiedArrayResampledVoltageReceiver,
) -> None:
    """Test VDIF frame output.

    Verification method
    -------------------
    Verified by means of test. Collect ``FRAMESETS_TO_CAPTURE`` valid VDIF framesets.
    Verify the number of threads in the framesets are correct.
    """
    receiver = receive_tied_array_resampled_voltage
    pdf_report.step("Collect a valid VDIF frameset.")
    # capture a few valid framesets
    framesets = np.empty(FRAMESETS_TO_CAPTURE, dtype=object)
    frameset_count = 0
    async for frameset in receiver.complete_framesets():
        framesets[frameset_count] = frameset
        frameset_count += 1
        if frameset_count == FRAMESETS_TO_CAPTURE:
            break

    pdf_report.detail("Verify we have `n_chans * len(pol_ordering)` threads in the set.")
    with check:
        for frameset in framesets:
            assert len(frameset.frames) == receiver.n_chans * len(receiver.pol_ordering)


def sideband_tone_frequency(baseband_freq: float, centre_frequency: float, output_sample_rate: float) -> float:
    """Frequency of a tone in one VLBI sideband.

    A tone above Nyquist aliases to ``adc_sample_rate - centre_frequency``.
    """
    shifted = abs(baseband_freq - centre_frequency) % output_sample_rate
    if shifted > output_sample_rate / 2:
        shifted = output_sample_rate - shifted
    return shifted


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


def peak_decimate(samples: np.ndarray, max_points: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Reduce ``samples`` to at most ``max_points`` by keeping the peak of each bin.

    Returns the sample index and value of each peak. A comb impulse occupies a
    single bin and is kept, which a uniform stride would drop.
    """
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    n = samples.size
    if n <= max_points:
        return np.arange(n), samples
    bin_size = math.ceil(n / max_points)
    n_full = n // bin_size
    peaks_i = np.empty(math.ceil(n / bin_size), dtype=int)
    peaks_v = np.empty(peaks_i.shape, dtype=np.float64)
    if n_full:
        usable = n_full * bin_size
        binned = samples[:usable].reshape(n_full, bin_size)
        local = np.argmax(np.abs(binned), axis=1)
        peaks_i[:n_full] = np.arange(n_full) * bin_size + local
        peaks_v[:n_full] = binned[np.arange(n_full), local]
    if n_full * bin_size < n:
        tail = samples[n_full * bin_size :]
        local = int(np.argmax(np.abs(tail)))
        peaks_i[n_full] = n_full * bin_size + local
        peaks_v[n_full] = tail[local]
    return peaks_i, peaks_v


def impulse_peak(samples: np.ndarray) -> int:
    """Sample index of the single impulse in ``samples``: its largest absolute sample."""
    return int(np.argmax(np.abs(samples)))


async def measure_delay_compensation(
    test_param: int,
    pdf_report: Reporter,
    cbf: CBFRemoteControl,
    receive_tied_array_resampled_voltage: TiedArrayResampledVoltageReceiver,
    receive_tied_array_channelised_voltage: TiedArrayChannelisedVoltageReceiver,
    run_async: AsyncRunner,
) -> None:
    """Measure group delay for one tone spacing, as a fraction of a channel."""
    pdf_report.step(f"Setup for param {test_param}.")
    receiver = receive_tied_array_resampled_voltage
    # TODO(NGC-2186): Refactor `compute_tone_gain` away from the receiver to a utility function.
    b_receiver = receive_tied_array_channelised_voltage
    pcc = cbf.product_controller_client
    # filter-group-delay is in ADC samples; vlbi-delay is in seconds.
    delay_samples = cbf.init_sensors["antenna-channelised-voltage.filter-group-delay"].value
    delay_tolerance = 20e-6
    delay = delay_samples / b_receiver.adc_sample_rate
    dsim_delay = 2 * delay_samples

    dsim_names = cbf.dsim_names
    dsim_period = int(cbf.init_sensors[f"{dsim_names[0]}.max-period"].value)
    dsim_resolution = b_receiver.adc_sample_rate / dsim_period  # in Hz
    receiver_sample_rate = receiver.frame_rate * receiver.n_samples_per_frame
    n_samples = FRAMESETS_PER_WINDOW * receiver.n_samples_per_frame
    # One dsim period is not an integer number of VLBI samples. Take the next
    # whole number of periods that covers the window.
    samples_per_dsim_period = dsim_period * receiver_sample_rate / receiver.scale_factor_timestamp
    n_dsim_periods = math.ceil(n_samples / samples_per_dsim_period)
    n_samples = round(n_dsim_periods * samples_per_dsim_period)
    pdf_report.detail(f"sampling for {n_samples / receiver_sample_rate * 1e3:.3f} ms")
    pdf_report.detail(
        f"The impulse is located at its largest absolute sample, so delays resolve to one sample "
        f"({1e9 / receiver_sample_rate:.3f} ns)."
    )
    fft_resolution = receiver_sample_rate / n_samples
    # A phase step wraps at ±π, so one group-delay step can measure up to half a cycle.
    measurement_max_delay = 1 / (2 * fft_resolution)
    assert measurement_max_delay > abs(delay), "maximum measurement delay must be larger than vlbi-delay"
    assert n_samples > 2  # todo: find the correct factor to verify that the frequency resolution is good enough.
    assert len(cbf.dsim_names) == 1
    gain = b_receiver.compute_tone_gain(1, 80)

    pdf_report.step("Setup dsim signals and gains.")
    # set a positive delay so the first comb period is inside the window without measuring the ringing instead.
    dsim_signals = f"signal=delay(comb(0.8, {dsim_resolution}), {int(-dsim_delay)})+wgn(0.0001); signal;signal;"
    async with asyncio.TaskGroup() as tg:
        pdf_report.detail(f"Creating comb signal at {dsim_resolution} Hz.")
        for dsim_name in dsim_names:
            tg.create_task(pcc.request("dsim-signals", dsim_name, dsim_signals))
        tg.create_task(cbf.product_controller_client.request("gain-all", "antenna-channelised-voltage", 0))
        tg.create_task(cbf.product_controller_client.request("gain-all", "wideband-antenna-channelised-voltage", 0))
        pdf_report.detail(f"group-delay: {delay * 1e6:.3f} µs.")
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
    pdf_report.detail(f"Maximum delay measurable: {measurement_max_delay * 1e6:.3f} µs.")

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

    def offset_from_peak(peak_index: int) -> float:
        """Return the impulse offset from sample zero, the dsim period start."""
        return peak_index / receiver_sample_rate

    def window_impulse_offsets(
        window_samples: dict[tuple[str, str], np.ndarray],
    ) -> dict[tuple[str, str], float]:
        """Impulse offset for one dsim-aligned window."""
        found = {}
        for key, samples in window_samples.items():
            found[key] = offset_from_peak(impulse_peak(samples))
        return found

    def offset_bin_stats(offsets: list[float]) -> tuple[float, int]:
        """Calculate the standard deviation and sample count of the single impulse-offset bin."""
        count = len(offsets)
        std = float(np.std(offsets, ddof=1)) if count > 1 else 0.0
        return std, count

    async def measure_delays(
        origin: float,
    ) -> tuple[
        dict[tuple[str, str], np.ndarray],
        dict[tuple[str, str], np.ndarray],
        dict[tuple[str, str], np.ndarray],
        dict[tuple[str, str], np.ndarray],
        dict[tuple[str, str], np.ndarray],
    ]:
        """Capture windows that each start on a dsim period boundary.

        Measurements continue until ``CAPTURE_SECONDS`` of samples have been
        analysed. Each returned dict is keyed by ``(channel, polarisation)``.
        The first two arrays are one waveform per channel and polarisation: at each
        sample, the mean absolute value across windows aligned to the dsim boundary. Times are
        seconds from that boundary. The window holds one impulse, located at its
        largest absolute sample. The third and fourth values are both its offset
        from sample zero. The fifth is the standard deviation of that offset across
        windows.
        """
        envelopes: dict[tuple[str, str], np.ndarray] = {}
        window_offsets: dict[tuple[str, str], list[float]] = {}
        pdf_report.step(f"Measure from dsim period start until {CAPTURE_SECONDS * 1e3:.3f} ms has elapsed.")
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
                        if key in envelopes:
                            envelopes[key] += np.abs(samples)
                        else:
                            envelopes[key] = np.abs(samples)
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
        interval_times = {}
        for samples in envelopes.values():
            samples /= n_windows
        for key, samples in envelopes.items():
            indices, values = peak_decimate(samples)
            sample_times[key] = indices / receiver_sample_rate
            sample_values[key] = values
            peak = await run_async(impulse_peak, samples)
            # Sample 0 is a dsim boundary, an integer number of comb periods from sync.
            offset = offset_from_peak(peak)
            intervals[key] = np.array([offset])
            interval_times[key] = np.array([offset])
        interval_stds = {}
        for key, times in interval_times.items():
            std, count = offset_bin_stats(window_offsets.get(key, []))
            interval_stds[key] = np.array([std])
            channel, pol = key
            pdf_report.detail(f"{channel} {pol} impulse bin at {times[0] * 1e3:.3f} ms: {count} samples.")
        return sample_times, sample_values, intervals, interval_times, interval_stds

    async def plot_captured_windows(
        sample_times: dict[tuple[str, str], np.ndarray],
        sample_values: dict[tuple[str, str], np.ndarray],
        peak_intervals: dict[tuple[str, str], np.ndarray],
        interval_times: dict[tuple[str, str], np.ndarray],
        interval_stds: dict[tuple[str, str], np.ndarray],
        description: str,
    ) -> None:
        """Plot the mean waveform and each impulse offset."""
        pdf_report.step(f"Plot captured windows ({description}).")
        expected_interval = 1.0 / dsim_resolution
        interval_scale, interval_unit = (1e3, "ms") if expected_interval >= 1e-3 else (1e6, "µs")
        duration_ms = n_samples / receiver_sample_rate * 1e3
        for channel in channels_keys:
            fig = Figure(tight_layout=True)
            ax = fig.add_subplot()
            for pol in receiver.pol_ordering:
                key = (channel, str(pol))
                spacing = peak_intervals[key]
                if spacing.size == 0:
                    continue
                at = interval_times[key]
                yerr = np.nan_to_num(interval_stds[key], nan=0.0) * interval_scale
                ax.errorbar(
                    at * 1e3,
                    spacing * interval_scale,
                    yerr=yerr,
                    marker="o",
                    markersize=3,
                    capsize=2,
                    label=str(pol),
                )
                pdf_report.detail(
                    f"{channel} {pol}: impulse offset {float(spacing[0]) * interval_scale:.3f} {interval_unit}."
                )
            pad = 0.02 * duration_ms
            ax.set_xlim(-pad, duration_ms + pad)
            ax.ticklabel_format(axis="x", useOffset=False, style="plain")
            ax.set_xlabel("Time (µs)")
            ax.set_ylabel(f"Offset within comb period ({interval_unit})")
            ax.set_title(f"Impulse offset ({channel}, {description})")
            ax.legend()
            await run_async(pdf_report.figure, fig)

        span = float(np.max(next(iter(sample_times.values()))))
        time_scale, time_unit = (1e3, "ms") if span >= 1e-3 else (1e6, "µs")
        for channel in channels_keys:
            fig = Figure(tight_layout=True)
            for pol_i, pol in enumerate(receiver.pol_ordering):
                key = (channel, str(pol))
                ax = fig.add_subplot(n_pols, 1, pol_i + 1)
                ax.plot(sample_times[key] * time_scale, sample_values[key], linewidth=0.6)
                ax.set_ylabel("Sample")
                ax.set_title(f"{channel} {pol}")
            ax.set_xlabel(f"Time from dsim period ({time_unit})")
            fig.suptitle(f"Mean absolute value across windows ({channel}, {description})")
            await run_async(pdf_report.figure, fig)

    await pcc.request("capture-start", receiver.stream_name)
    pdf_report.step("Measure unadjusted delays.")
    time_converter = TimeConverter(receiver.sync_time, receiver.scale_factor_timestamp)
    origin = time_converter.adc_to_unix(await cbf.steady_state_timestamp())

    (
        unadjusted_times,
        unadjusted_values,
        unadjusted_intervals,
        unadjusted_at,
        unadjusted_stds,
    ) = await measure_delays(origin)

    with check:
        vals = np.concatenate(list(unadjusted_intervals.values()))
        np.testing.assert_allclose(vals, -2 * delay, atol=delay_tolerance)
    # vlbi-delay is rejected while a capture is running.
    await pcc.request("capture-stop", receiver.stream_name)
    receiver.buffer.clear()
    receiver.last_frameset_timestamp = None
    await plot_captured_windows(
        unadjusted_times,
        unadjusted_values,
        unadjusted_intervals,
        unadjusted_at,
        unadjusted_stds,
        "vlbi-delay set to zero",
    )

    pdf_report.step("Measure adjusted delays.")
    pdf_report.step(f"Set vlbi-delay to {delay * 1e6:.3f} µs, delay expected.")

    await pcc.request("vlbi-delay", receiver.stream_name, delay)
    await pcc.request("capture-start", receiver.stream_name)
    # vlbi-delay does not move steady-state-timestamp
    origin = await cbf.dsim_time()
    (
        adjusted_times,
        adjusted_values,
        adjusted_intervals,
        adjusted_at,
        adjusted_stds,
    ) = await measure_delays(origin)
    with check:
        vals = np.concatenate(list(adjusted_intervals.values()))
        np.testing.assert_allclose(vals, -delay, atol=delay_tolerance)
    await plot_captured_windows(
        adjusted_times,
        adjusted_values,
        adjusted_intervals,
        adjusted_at,
        adjusted_stds,
        f"vlbi-delay set to {delay * 1e6:.3f} µs",
    )


@pytest.mark.name("VLBI group delay compensation")
@pytest.mark.no_capture_start("gpucbf.tied_array_resampled_voltage")
async def test_vlbi_delay_compensation(  # noqa: D103
    pdf_report: Reporter,
    cbf: CBFRemoteControl,
    receive_tied_array_resampled_voltage: TiedArrayResampledVoltageReceiver,
    receive_tied_array_channelised_voltage: TiedArrayChannelisedVoltageReceiver,
    run_async: AsyncRunner,
    narrowband_decimation: int,
) -> None:
    # The docstring is re-assigned after the function so that it can use an f-string.
    receiver = receive_tied_array_resampled_voltage
    for index, test_param in enumerate(TEST_PARAM_ONE):
        if index:
            # The previous spacing left capture running. vlbi-delay is rejected until it stops.
            await cbf.product_controller_client.request("capture-stop", receiver.stream_name)
            receiver.buffer.clear()
            receiver.last_frameset_timestamp = None
        await measure_delay_compensation(
            test_param,
            pdf_report,
            cbf,
            receiver,
            receive_tied_array_channelised_voltage,
            run_async,
        )


test_vlbi_delay_compensation.__doc__ = f"""Test group delay compensation.

    Verification method
    -------------------
    Verified by means of test. Generate {0} tones in the passband separated evenly within the linear
    passband. With vlbi-delay at zero, measure each tone over windows of the maximum measurable delay and store
    those delays until {CAPTURE_SECONDS * 1e3:.3f} ms has elapsed. Stop capture, set vlbi-delay to the mean of the
    stored delays, and repeat the measurement. The adjusted delay should be within 20µs of delay set by vlbi-delay.
    """
