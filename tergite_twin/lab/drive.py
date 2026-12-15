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
"""The pulses the sequencers send down a cell's lines, and the state they leave the cell in."""

import math
from collections.abc import Hashable
from typing import NamedTuple

import numpy as np

from tergite_twin.chip.cell import PHASE_BINS, Cell
from tergite_twin.exc import TwinError
from tergite_twin.lab.signals import SequencerOutput

# the bins of a turn within which stretches between readings take their tones' phases as
# alike: far finer than a gate resolves, and coarse enough that the rounding of a long run's
# phases does not tell repeated shots apart
STRETCH_PHASE_BINS = 2**20


class Tone(NamedTuple):
    """A stretch of a drive line at one carrier frequency, in the lab's time in ns."""

    start: int
    envelope: np.ndarray
    frequency: float
    phase: float

    @property
    def stop(self) -> int:
        """When it stops, in ns."""
        return self.start + len(self.envelope)


class Pulse(NamedTuple):
    """A tone on a line of a cell: a transmon's drive line, or a coupler's flux line."""

    name: str
    tone: Tone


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
            phase = nco_phase / (2 * math.pi) + _get_turns(lo_frequency, segment.start)
            tones.append(
                Tone(segment.start, envelope, lo_frequency + nco_frequency, phase)
            )
    return tones


def get_mixed_down(tone: Tone, mixer_frequency: float) -> Tone:
    """Gets a tone after a mixer brings it down.

    Args:
        tone: The tone.
        mixer_frequency: The mixer's local oscillator frequency, in Hz.

    Returns:
        The tone at the difference of the frequencies, which may be negative.
    """
    return Tone(
        tone.start,
        tone.envelope / 2,
        tone.frequency - mixer_frequency,
        tone.phase - _get_turns(mixer_frequency, tone.start),
    )


def get_read_populations(
    cell: Cell, pulses: list[Pulse], times: list[int]
) -> dict[int, np.ndarray]:
    """Plays the pulses on the cell from its ground state, and reads it at the times.

    A reading dephases it, as a measurement does to the ensemble. Drive tones that overlap on
    distinct transmons are each played as if alone, which holds while the transmons' drives
    commute. A stretch between readings that repeats an earlier one, but for a phase common to
    its tones, is played from what that one did to each dressed state.

    Args:
        cell: The cell.
        pulses: The pulses on its lines.
        times: When it is read, in ns.

    Returns:
        Its population of each dressed state at each time.

    Raises:
        TwinError: Pulses overlap on one line, or a flux pulse with any other, or a reading
            falls within a pulse.
    """
    pulses = sorted(pulses, key=lambda pulse: pulse.tone.start)
    _check_overlaps(cell, pulses)
    read = cell.get_populations(cell.get_ground_state())
    populations: dict[int, np.ndarray] = {}
    start, index = 0, 0
    for time in sorted(set(times)):
        stretch = []
        while index < len(pulses) and pulses[index].tone.start < time:
            pulse = pulses[index]
            if pulse.tone.stop > time:
                raise TwinError(f"{pulse.name} is pulsed while it is read at {time} ns")
            stretch.append(pulse)
            index += 1
        read = _play_stretch(cell, read, stretch, start, time)
        populations[time] = read
        start = time
    return populations


def _get_turns(frequency: float, time: int) -> float:
    """The turns a carrier makes by a time, within one turn, kept precise over long runs."""
    return math.fmod(frequency * 1e-9 * time, 1.0)


def _check_overlaps(cell: Cell, pulses: list[Pulse]) -> None:
    for index, first in enumerate(pulses):
        for later in range(index + 1, len(pulses)):
            second = pulses[later]
            if second.tone.start >= first.tone.stop:
                break
            if first.name == second.name:
                raise TwinError(
                    f"two tones overlap on {first.name} at {second.tone.start} ns; the twin "
                    "plays one tone at a time on a line"
                )
            if {first.name, second.name} & set(cell.couplers):
                raise TwinError(
                    f"a flux pulse overlaps a tone on {first.name} or {second.name} at "
                    f"{second.tone.start} ns, which the twin cannot play"
                )


def _play_stretch(
    cell: Cell, populations: np.ndarray, pulses: list[Pulse], start: int, stop: int
) -> np.ndarray:
    """Plays the pulses of a stretch between readings on the mixture of dressed states the
    first reading left, and gets the populations at the second; what the stretch does to
    each dressed state is kept once it repeats."""
    key = _get_stretch_key(cell, pulses, start, stop)
    kept = cell.get_kept(key)
    if kept is None:
        cell.keep(key, True)
        return _play_through(cell, cell.get_mixture(populations), pulses, start, stop)
    if kept is True:
        dressed = cell.get_mixture(np.eye(len(populations)))
        kept = _play_through(cell, dressed, pulses, start, stop)
        cell.keep(key, kept)
    read = np.clip(kept @ populations, 0.0, None)
    return read / read.sum()


def _get_stretch_key(
    cell: Cell, pulses: list[Pulse], start: int, stop: int
) -> Hashable:
    """Gets what decides what a stretch between readings does to each dressed state."""
    parts = []
    references: dict[str, float] = {}
    for pulse in pulses:
        tone = pulse.tone
        if pulse.name in cell.couplers:
            phase = round(tone.phase * PHASE_BINS) % PHASE_BINS
        else:
            # a phase common to all tones turns the cell about its total excitations, which
            # its evolution keeps and which leaves a mixture of dressed states as it is; one
            # common to a transmon's tones turns it about its own, if the cell keeps those
            turns = tone.phase - _get_turns(cell.frame_frequency, tone.start)
            group = pulse.name if cell.is_each_number_kept else ""
            reference = references.setdefault(group, turns)
            bins = round((turns - reference) % 1.0 * STRETCH_PHASE_BINS)
            phase = bins % STRETCH_PHASE_BINS
        parts.append(
            (
                pulse.name,
                tone.start - start,
                cell.get_envelope_key(tone.envelope),
                round(tone.frequency),
                phase,
            )
        )
    return ("stretch", stop - start, tuple(parts))


def _play_through(
    cell: Cell, state: np.ndarray, pulses: list[Pulse], start: int, stop: int
) -> np.ndarray:
    """Plays a stretch's pulses on a state, or states one a column, and gets their
    populations at its stop."""
    now = start
    for pulse in pulses:
        state = _wait(cell, state, pulse.tone.start - now)
        state = _play(cell, state, pulse)
        now = pulse.tone.stop
    return cell.get_populations(_wait(cell, state, stop - now))


def _wait(cell: Cell, state: np.ndarray, duration: int) -> np.ndarray:
    """Idles the cell for a duration, back in time if it is negative."""
    return cell.get_idle(duration) @ state if duration else state


def _play(cell: Cell, state: np.ndarray, pulse: Pulse) -> np.ndarray:
    tone = pulse.tone
    if pulse.name in cell.couplers:
        return cell.play_flux(
            state, pulse.name, tone.envelope, tone.frequency, tone.phase
        )
    phase = tone.phase - _get_turns(cell.frame_frequency, tone.start)
    return cell.play_tone(state, pulse.name, tone.envelope, tone.frequency, phase)
