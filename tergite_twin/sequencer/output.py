# This code is part of Tergite
#
# (C) Copyright Chalmers Next Labs AB 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""What a sequencer outputs, sample by sample, from its timeline and its settings.

A path's sample is the static gain times the dynamic gain times the waveform playing, plus
the dynamic offset, all plus the static offset. A modulated sequencer multiplies path 0 plus
i path 1 by its NCO's phasor; the RF output takes that up by its LO, as its upper sideband.
"""

import math
from bisect import bisect_right
from typing import NamedTuple

import numpy as np

from tergite_twin.sequencer.setup import SequencerSetup
from tergite_twin.sequencer.timeline import Timeline
from tergite_twin.signals import Tone, get_turns

# stretches whose baseband a sequencer keeps, so that a run's repeated shots build it once
KEPT_BASEBANDS = 4096
# the radians within which an update leaves the NCO's phase running as it was
PHASE_TOLERANCE = 1e-9


class Segment(NamedTuple):
    """A stretch of a sequencer's output at one NCO frequency and phase offset, in ns."""

    start: int
    stop: int
    nco_frequency: float
    nco_phase: float


class SequencerOutput:
    """A sequencer's output over its run."""

    def __init__(
        self,
        sequencer: SequencerSetup,
        timeline: Timeline,
        is_phase_ahead: bool = False,
    ) -> None:
        """Reads the sequencer's timeline.

        Args:
            sequencer: The sequencer, its waveforms and settings.
            timeline: What its program did in real time.
            is_phase_ahead: Whether its carrier runs ahead by a phase set on its NCO, instead
                of behind.
        """
        sign = 1 if is_phase_ahead else -1
        self._initial_phase = sign * sequencer.nco_offset
        self.sequencer = sequencer
        self.timeline = timeline
        self._update_times = np.array(
            [u.time for u in timeline.updates], dtype=np.int64
        )
        self._gains = np.array([(1.0, 1.0)] + [u.gains for u in timeline.updates])
        self._offsets = np.array([(0.0, 0.0)] + [u.offsets for u in timeline.updates])
        self._play_times = np.array([p.time for p in timeline.plays], dtype=np.int64)
        self._bank, self._bank_starts, self._bank_lengths = _get_bank(sequencer)
        self._play_waveforms = np.array(
            [p.waveforms for p in timeline.plays], dtype=np.int64
        ).reshape(-1, 2)
        self._play_lengths = np.max(
            [
                _read_table(self._bank_lengths, self._play_waveforms[:, path])
                for path in (0, 1)
            ],
            axis=0,
        )
        self._basebands: dict[tuple, np.ndarray] = {}
        # the same, as lists and ids, which a stretch's lookups read faster than arrays
        self._update_list = self._update_times.tolist()
        self._play_list = self._play_times.tolist()
        self._play_length_list = self._play_lengths.tolist()
        self._gain_ids = _get_row_ids(self._gains)
        self._offset_ids = _get_row_ids(self._offsets)
        self._waveform_ids = _get_row_ids(self._play_waveforms)
        self._ncos = [(sequencer.nco_frequency, 0.0, 0)] + [
            (u.nco_frequency, u.nco_phase + sign * u.nco_offset, u.time)
            for u in timeline.updates
        ]

    def get_active_intervals(self) -> list[tuple[int, int]]:
        """Gets the stretches, in ns, in which the output may not be zero, merged and in order.

        Returns:
            The intervals, each its start and stop.
        """
        offsets = np.array(self._get_offset_intervals(), dtype=np.int64).reshape(-1, 2)
        starts = np.concatenate((self._play_times, offsets[:, 0]))
        stops = np.concatenate((self._play_times + self._play_lengths, offsets[:, 1]))
        is_kept = stops > starts
        return _merge(starts[is_kept], stops[is_kept])

    def get_segments(self, start: int, stop: int) -> list[Segment]:
        """Splits a stretch at the NCO's updates.

        Args:
            start: The stretch's start, in ns.
            stop: Its stop, in ns.

        Returns:
            Its segments, each at one frequency and phase offset.
        """
        first = bisect_right(self._update_list, start)
        last = bisect_right(self._update_list, stop - 1)
        bounds = [start, *self._update_list[first:last], stop]
        segments = []
        for first, last in zip(bounds[:-1], bounds[1:], strict=True):
            frequency, phase = self.get_nco(first)
            segments.append(Segment(first, last, frequency, phase))
        return segments

    def get_steady_nco(self, start: int, stop: int) -> tuple[float, float] | None:
        """Gets the NCO's frequency and phase at a stretch's start, if neither jumps in it.

        Args:
            start: The stretch's start, in ns.
            stop: Its stop, in ns.

        Returns:
            The frequency, in Hz, and the phase, in radians; None if an update in the stretch
            sets another frequency or phase.
        """
        first, *rest = self.get_segments(start, stop)
        for segment in rest:
            elapsed = (segment.start - start) * 1e-9
            expected = first.nco_phase + 2 * math.pi * first.nco_frequency * elapsed
            jump = math.remainder(segment.nco_phase - expected, 2 * math.pi)
            if (
                segment.nco_frequency != first.nco_frequency
                or abs(jump) > PHASE_TOLERANCE
            ):
                return None
        return first.nco_frequency, first.nco_phase

    def get_nco(self, time: int) -> tuple[float, float]:
        """Gets the NCO's frequency, in Hz, and phase, in radians, at a time.

        Args:
            time: The time, in ns.

        Returns:
            The frequency and the phase.
        """
        frequency, phase, since = self._ncos[bisect_right(self._update_list, time)]
        elapsed = 2 * math.pi * frequency * (time - since) * 1e-9
        return frequency, self._initial_phase + phase + elapsed

    def get_baseband(self, start: int, stop: int) -> np.ndarray:
        """Gets path 0 plus i path 1, before the NCO, over a stretch.

        Args:
            start: The stretch's start, in ns.
            stop: Its stop, in ns.

        Returns:
            A complex sample a nanosecond, read-only.
        """
        key = self.get_baseband_key(start, stop)
        baseband = self._basebands.get(key)
        if baseband is None:
            baseband = self._compute_baseband(start, stop)
            baseband.flags.writeable = False
            if len(self._basebands) >= KEPT_BASEBANDS:
                self._basebands.clear()
            self._basebands[key] = baseband
        return baseband

    def get_baseband_key(self, start: int, stop: int) -> tuple:
        """Gets what decides a stretch's baseband, so that equal keys mean equal basebands.

        Args:
            start: The stretch's start, in ns.
            stop: Its stop, in ns.

        Returns:
            Its length, and relative to its start the gains and offsets in force and set in
            it, the play still sounding into it and the plays in it.
        """
        first = bisect_right(self._update_list, start)
        last = bisect_right(self._update_list, stop - 1)
        updates = (
            tuple(time - start for time in self._update_list[first:last]),
            tuple(self._gain_ids[first : last + 1]),
            tuple(self._offset_ids[first : last + 1]),
        )
        first = bisect_right(self._play_list, start)
        last = bisect_right(self._play_list, stop - 1)
        sounding = None
        if first:
            elapsed = start - self._play_list[first - 1]
            if elapsed < self._play_length_list[first - 1]:
                sounding = (elapsed, self._waveform_ids[first - 1])
        plays = (
            tuple(time - start for time in self._play_list[first:last]),
            tuple(self._waveform_ids[first:last]),
        )
        return stop - start, updates, sounding, plays

    def _compute_baseband(self, start: int, stop: int) -> np.ndarray:
        """Computes a stretch's baseband sample by sample."""
        times = np.arange(start, stop, dtype=np.int64)
        latest = _count_until(self._update_times, times)
        gains, offsets = self._gains[latest], self._offsets[latest]
        waves = self._get_waves(times)
        static_gains, static_offsets = self.sequencer.gains, self.sequencer.offsets
        path0 = (
            static_gains[0] * (gains[:, 0] * waves[:, 0] + offsets[:, 0])
            + static_offsets[0]
        )
        path1 = (
            static_gains[1] * (gains[:, 1] * waves[:, 1] + offsets[:, 1])
            + static_offsets[1]
        )
        return path0 + 1j * path1

    def get_output(self, start: int, stop: int) -> np.ndarray:
        """Gets the output relative to its LO, the NCO's modulation included, over a stretch.

        Args:
            start: The stretch's start, in ns.
            stop: Its stop, in ns.

        Returns:
            A complex sample a nanosecond.
        """
        baseband = self.get_baseband(start, stop)
        if not self.sequencer.is_modulated:
            return baseband
        return baseband * np.exp(1j * self.get_phases(start, stop))

    def get_frequencies(self, start: int, stop: int, lo_frequency: float) -> np.ndarray:
        """Gets the output's carrier frequency, in Hz, sample by sample over a stretch.

        Args:
            start: The stretch's start, in ns.
            stop: Its stop, in ns.
            lo_frequency: The output's LO frequency, in Hz.

        Returns:
            A frequency a nanosecond.
        """
        frequencies = np.full(stop - start, lo_frequency)
        if self.sequencer.is_modulated:
            for segment in self.get_segments(start, stop):
                frequencies[segment.start - start : segment.stop - start] += (
                    segment.nco_frequency
                )
        return frequencies

    def get_phases(self, start: int, stop: int) -> np.ndarray:
        """Gets the NCO's phase, in radians, sample by sample over a stretch.

        Args:
            start: The stretch's start, in ns.
            stop: Its stop, in ns.

        Returns:
            A phase a nanosecond.
        """
        phases = np.empty(stop - start)
        for segment in self.get_segments(start, stop):
            elapsed = np.arange(segment.stop - segment.start) * 1e-9
            phases[segment.start - start : segment.stop - start] = (
                segment.nco_phase + 2 * math.pi * segment.nco_frequency * elapsed
            )
        return phases

    def _get_offset_intervals(self) -> list[tuple[int, int]]:
        """Gets the stretches in which an offset, dynamic or static, is not zero."""
        if any(self.sequencer.offsets):
            return [(0, self.timeline.duration)]
        intervals, since = [], None
        for update in self.timeline.updates:
            is_offset = any(update.offsets)
            if is_offset and since is None:
                since = update.time
            elif not is_offset and since is not None:
                intervals.append((since, update.time))
                since = None
        if since is not None:
            intervals.append((since, self.timeline.duration))
        return intervals

    def _get_waves(self, times: np.ndarray) -> np.ndarray:
        """Gets the waveform samples playing on each path at each time; 0 where none plays."""
        waves = np.zeros((len(times), 2))
        latest = _count_until(self._play_times, times) - 1
        is_played = latest >= 0
        if not is_played.any():
            return waves
        elapsed = times - self._play_times[np.maximum(latest, 0)]
        for path in range(2):
            indices = self._play_waveforms[np.maximum(latest, 0), path]
            starts = _read_table(self._bank_starts, indices)
            lengths = _read_table(self._bank_lengths, indices)
            is_playing = is_played & (elapsed < lengths)
            waves[is_playing, path] = self._bank[(starts + elapsed)[is_playing]]
        return waves


def get_tones(output: SequencerOutput, lo_frequency: float, scale: float) -> list[Tone]:
    """Gets the tones a sequencer sends down an RF output.

    Args:
        output: The sequencer's output over its run.
        lo_frequency: The output's LO frequency, in Hz.
        scale: The amplitude at the chip of a full-scale sample.

    Returns:
        Its tones, each with its phase in turns at its start.
    """
    tones = []
    # the scaled envelope of each baseband, which equal stretches share
    scaled: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for start, stop in output.get_active_intervals():
        for segment in output.get_segments(start, stop):
            baseband = output.get_baseband(segment.start, segment.stop)
            kept = scaled.get(id(baseband))
            if kept is None or kept[0] is not baseband:
                kept = (baseband, baseband * scale)
                scaled[id(baseband)] = kept
            envelope = kept[1]
            if not envelope.any():
                continue
            nco_frequency, nco_phase = (
                (segment.nco_frequency, segment.nco_phase)
                if output.sequencer.is_modulated
                else (0.0, 0.0)
            )
            phase = nco_phase / (2 * math.pi) + get_turns(lo_frequency, segment.start)
            tones.append(
                Tone(segment.start, envelope, lo_frequency + nco_frequency, phase)
            )
    return tones


def _get_bank(sequencer: SequencerSetup) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lays the waveforms end to end: the samples, and each waveform's start and length, by index."""
    size = max(sequencer.waveforms, default=-1) + 1
    starts, lengths = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64)
    chunks, position = [], 0
    for index, samples in sorted(sequencer.waveforms.items()):
        starts[index], lengths[index] = position, len(samples)
        chunks.append(np.asarray(samples, dtype=float))
        position += len(samples)
    bank = np.concatenate(chunks) if chunks else np.zeros(0)
    return bank, starts, lengths


def _count_until(events: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Counts the sorted event times at or before each of the ascending times."""
    if not len(times):
        return np.zeros(0, dtype=np.int64)
    # a stretch spans few of a run's events, so it searches among those alone
    first = np.searchsorted(events, times[0], side="right")
    last = np.searchsorted(events, times[-1], side="right")
    return first + np.searchsorted(events[first:last], times, side="right")


def _read_table(table: np.ndarray, indices: np.ndarray | int) -> np.ndarray:
    """Reads a table by waveform index; a waveform the sequencer was not sent has length 0."""
    indices = np.asarray(indices)
    is_known = indices < len(table)
    return np.where(
        is_known, table[np.where(is_known, indices, 0)] if len(table) else 0, 0
    )


def _merge(starts: np.ndarray, stops: np.ndarray) -> list[tuple[int, int]]:
    """Merges intervals that overlap or touch, in order of their starts."""
    if not len(starts):
        return []
    order = np.argsort(starts, kind="stable")
    starts, stops = starts[order], np.maximum.accumulate(stops[order])
    is_new = np.concatenate(([True], starts[1:] > stops[:-1]))
    firsts = np.flatnonzero(is_new)
    lasts = np.concatenate((firsts[1:], [len(starts)])) - 1
    return list(zip(starts[firsts].tolist(), stops[lasts].tolist(), strict=True))


def _get_row_ids(rows: np.ndarray) -> list[int]:
    """Gets an id for each row, equal for equal rows."""
    if not len(rows):
        return []
    return np.unique(rows, axis=0, return_inverse=True)[1].ravel().tolist()
