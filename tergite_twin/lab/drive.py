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
from bisect import bisect_left
from collections.abc import Collection, Hashable, Iterator
from typing import NamedTuple

import numpy as np

from tergite_twin.chip.cell import PHASE_BINS, Cell
from tergite_twin.control import Repeat
from tergite_twin.exc import TwinError
from tergite_twin.lab.signals import SequencerOutput

NANOSECONDS = 10**9
# the bins of a turn within which stretches between readings take their tones' phases as
# alike: far finer than a gate resolves, and coarse enough that the rounding of a long run's
# phases does not tell repeated shots apart
STRETCH_PHASE_BINS = 2**20
# the turns within which the phases of repeated shots' tones, relative to one another, are taken
# to stay over the whole run
STEADY_TURNS = 1e-5
# the population within which a repeated shot leaves the cell as the one before did
STEADY_POPULATION = 1e-15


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


class Stretch(NamedTuple):
    """What plays on a cell between two readings, in ns, or before the first."""

    start: int
    stop: int
    pulses: list[Pulse]


class RepeatedStretch(NamedTuple):
    """A stretch of a shot that repeats, and the turns each of its tones' phases moves on by a shot."""

    stretch: Stretch
    advances: list[float]


def get_read_populations(
    cell: Cell,
    pulses: list[Pulse],
    times: list[int],
    repeats: Collection[Repeat] = (),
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
        repeats: The shots that the run repeats, whose repeats the pulses and times leave out;
            each reads the cell.

    Returns:
        Its population of each dressed state at each time, the repeated shots' included.

    Raises:
        TwinError: Pulses overlap on one line, or a flux pulse with any other, or a reading
            falls within a pulse.
    """
    pulses = sorted(pulses, key=lambda pulse: pulse.tone.start)
    _check_overlaps(cell, pulses)
    read = cell.get_populations(cell.get_ground_state())
    populations: dict[int, np.ndarray] = {}
    stretches = _split_at_readings(pulses, sorted(set(times)))
    places = _find_repeats(stretches, repeats)
    for index, stretch in enumerate(stretches):
        repeat = places.get(index)
        if repeat is not None:
            shot = _get_repeated_shot(stretches[:index], repeat)
            for n, readings in enumerate(_play_repeats(cell, read, shot, repeat), 1):
                for repeated, read in zip(shot, readings, strict=True):
                    populations[repeated.stretch.stop + n * repeat.period] = read
            # the first stretch after them starts within the last of them
            stretch = _move(shot[0], repeat, repeat.count + 1)
        read = _play_stretch(cell, read, stretch)
        populations[stretch.stop] = read
    return populations


def _get_turns(frequency: float, time: int) -> float:
    """The turns a carrier makes by a time in ns, within one turn: exact, as a float's rounding
    grows over a long run to more than two shots' phases may differ by."""
    numerator, denominator = float(frequency).as_integer_ratio()
    cycle = denominator * NANOSECONDS
    return numerator * time % cycle / cycle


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


def _split_at_readings(pulses: list[Pulse], times: list[int]) -> list[Stretch]:
    """Splits the pulses, in order, into the stretches that end at the times."""
    stretches = []
    start, index = 0, 0
    for time in times:
        played = []
        while index < len(pulses) and pulses[index].tone.start < time:
            pulse = pulses[index]
            if pulse.tone.stop > time:
                raise TwinError(f"{pulse.name} is pulsed while it is read at {time} ns")
            played.append(pulse)
            index += 1
        stretches.append(Stretch(start, time, played))
        start = time
    return stretches


def _find_repeats(
    stretches: list[Stretch], repeats: Collection[Repeat]
) -> dict[int, Repeat]:
    """Finds the index of the first stretch after each repeat."""
    places = {
        bisect_left(
            stretches, repeat.start + repeat.period, key=lambda stretch: stretch.stop
        ): repeat
        for repeat in repeats
    }
    # a cell that is never read has no stretch
    return places if stretches else {}


def _get_repeated_shot(
    stretches: list[Stretch], repeat: Repeat
) -> list[RepeatedStretch]:
    """Gets the stretches of the shot that repeats, the last of those given, each with how its
    tones move on from the same one of the shot before."""
    count = sum(stretch.stop >= repeat.start for stretch in stretches)
    return [
        RepeatedStretch(
            last,
            [
                _get_advance(*pair)
                for pair in zip(before.pulses, last.pulses, strict=True)
            ],
        )
        for before, last in zip(
            stretches[-2 * count : -count], stretches[-count:], strict=True
        )
    ]


def _play_repeats(
    cell: Cell, read: np.ndarray, shot: list[RepeatedStretch], repeat: Repeat
) -> Iterator[list[np.ndarray]]:
    """Gets the populations at each reading of each repeat of a shot.

    Shots whose tones keep their phases relative to one another all do the same to the cell,
    which soon leave it in the same populations; the rest are played shot by shot."""
    is_steady = all(_is_steady(cell, stretch, repeat) for stretch in shot)
    readings: list[np.ndarray] = []
    is_settled = False
    for n in range(1, repeat.count + 1):
        if not is_settled:
            moved = [
                stretch.stretch if is_steady else _move(stretch, repeat, n)
                for stretch in shot
            ]
            earlier, readings = readings, _play_shot(cell, read, moved)
            read = readings[-1]
            is_settled = is_steady and _is_alike(readings, earlier)
        yield readings


def _play_shot(
    cell: Cell, read: np.ndarray, stretches: list[Stretch]
) -> list[np.ndarray]:
    """Plays a shot's stretches from the populations before it, and gets those at each reading."""
    shot = []
    for stretch in stretches:
        read = _play_stretch(cell, read, stretch)
        shot.append(read)
    return shot


def _is_alike(shot: list[np.ndarray], earlier: list[np.ndarray]) -> bool:
    """Whether a shot read the populations the one before it did, if there was one."""
    return bool(earlier) and np.allclose(shot, earlier, rtol=0, atol=STEADY_POPULATION)


def _get_advance(before: Pulse, last: Pulse) -> float:
    """Gets the turns a pulse's phase moves on by from a shot to the next, at most half a turn."""
    return math.remainder(last.tone.phase - before.tone.phase, 1.0)


def _is_steady(cell: Cell, repeated: RepeatedStretch, repeat: Repeat) -> bool:
    """Whether a stretch's tones keep, through all the repeats, the phases that decide what it does."""
    references: dict[str, float] = {}
    for pulse, advance in zip(repeated.stretch.pulses, repeated.advances, strict=True):
        if pulse.name in cell.couplers:
            drift = advance
        else:
            drift = advance - references.setdefault(_get_group(cell, pulse), advance)
        if abs(math.remainder(drift, 1.0)) * repeat.count > STEADY_TURNS:
            return False
    return True


def _move(repeated: RepeatedStretch, repeat: Repeat, count: int) -> Stretch:
    """Moves a stretch on by a count of shots, each of its tones' phases by its advances."""
    delay = count * repeat.period
    stretch, advances = repeated
    pulses = [
        Pulse(
            name,
            tone._replace(start=tone.start + delay, phase=tone.phase + count * advance),
        )
        for (name, tone), advance in zip(stretch.pulses, advances, strict=True)
    ]
    return Stretch(stretch.start + delay, stretch.stop + delay, pulses)


def _get_group(cell: Cell, pulse: Pulse) -> str:
    """Gets what names the drive tones whose common phase leaves a mixture of dressed states as
    it is: one turns the cell about its total excitations, which its evolution keeps, or a
    transmon's about its own, if the cell keeps those."""
    return pulse.name if cell.is_each_number_kept else ""


def _play_stretch(cell: Cell, populations: np.ndarray, stretch: Stretch) -> np.ndarray:
    """Plays the pulses of a stretch between readings on the mixture of dressed states the
    first reading left, and gets the populations at the second; what the stretch does to
    each dressed state is kept once it repeats."""
    key = _get_stretch_key(cell, stretch)
    kept = cell.get_kept(key)
    if kept is None:
        cell.keep(key, True)
        return _play_through(cell, cell.get_mixture(populations), stretch)
    if kept is True:
        dressed = cell.get_mixture(np.eye(len(populations)))
        kept = _play_through(cell, dressed, stretch)
        cell.keep(key, kept)
    read = np.clip(kept @ populations, 0.0, None)
    return read / read.sum()


def _get_stretch_key(cell: Cell, stretch: Stretch) -> Hashable:
    """Gets what decides what a stretch between readings does to each dressed state."""
    parts = []
    references: dict[str, float] = {}
    for pulse in stretch.pulses:
        tone = pulse.tone
        if pulse.name in cell.couplers:
            phase = round(tone.phase * PHASE_BINS) % PHASE_BINS
        else:
            turns = tone.phase - _get_turns(cell.frame_frequency, tone.start)
            reference = references.setdefault(_get_group(cell, pulse), turns)
            bins = round((turns - reference) % 1.0 * STRETCH_PHASE_BINS)
            phase = bins % STRETCH_PHASE_BINS
        parts.append(
            (
                pulse.name,
                tone.start - stretch.start,
                cell.get_envelope_key(tone.envelope),
                round(tone.frequency),
                phase,
            )
        )
    return ("stretch", stretch.stop - stretch.start, tuple(parts))


def _play_through(cell: Cell, state: np.ndarray, stretch: Stretch) -> np.ndarray:
    """Plays a stretch's pulses on a state, or states one a column, and gets their
    populations at its stop."""
    now = stretch.start
    for pulse in stretch.pulses:
        state = _wait(cell, state, pulse.tone.start - now)
        state = _play(cell, state, pulse)
        now = pulse.tone.stop
    return cell.get_populations(_wait(cell, state, stretch.stop - now))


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
