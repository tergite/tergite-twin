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
"""A transmon's drive line: the tones the sequencers send down it, and the state they leave it in."""

import math
from dataclasses import dataclass

import numpy as np

from tergite_sim.chip.transmon import (
    TransmonModel,
    get_dephased,
    get_ground_state,
    get_populations,
)
from tergite_sim.exc import SimError
from tergite_sim.lab.signals import SequencerOutput


@dataclass(frozen=True)
class Tone:
    """A stretch of a drive line at one carrier frequency, in the lab's time in ns."""

    start: int
    envelope: np.ndarray
    frequency: float
    phase: float

    @property
    def stop(self) -> int:
        """When it stops, in ns."""
        return self.start + len(self.envelope)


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
    for start, stop in output.get_active_intervals():
        for segment in output.get_segments(start, stop):
            envelope = output.get_baseband(segment.start, segment.stop) * scale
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


def get_read_populations(
    model: TransmonModel, tones: list[Tone], times: list[int]
) -> dict[int, np.ndarray]:
    """Plays the tones on the transmon from its ground state, and reads it at the times.

    A reading dephases it, as a measurement does to the ensemble.

    Args:
        model: The transmon.
        tones: The tones on its drive line.
        times: When it is read, in ns.

    Returns:
        Its population of each level at each time.

    Raises:
        SimError: Two tones overlap, or a reading falls within a tone.
    """
    tones = sorted(tones, key=lambda tone: tone.start)
    _check_overlaps(model, tones)
    readings = sorted(set(times))
    state, now = get_ground_state(), 0
    populations: dict[int, np.ndarray] = {}
    tone_index = 0
    for time in readings:
        while tone_index < len(tones) and tones[tone_index].start < time:
            tone = tones[tone_index]
            if tone.stop > time:
                raise SimError(
                    f"a drive tone plays on {model.name} while it is read at {time} ns"
                )
            state = _wait(model, state, tone.start - now)
            state = _play(model, state, tone)
            now, tone_index = tone.stop, tone_index + 1
        state = _wait(model, state, time - now)
        now = time
        populations[time] = get_populations(state)
        state = get_dephased(state)
    return populations


def _get_turns(frequency: float, time: int) -> float:
    """The turns a carrier makes by a time, within one turn, kept precise over long runs."""
    return math.fmod(frequency * 1e-9 * time, 1.0)


def _check_overlaps(model: TransmonModel, tones: list[Tone]) -> None:
    for first, second in zip(tones[:-1], tones[1:], strict=True):
        if second.start < first.stop:
            raise SimError(
                f"two drive tones overlap on {model.name} at {second.start} ns; "
                "the twin plays one tone at a time on a drive line"
            )


def _wait(model: TransmonModel, state: np.ndarray, duration: int) -> np.ndarray:
    return model.get_idle(duration) @ state if duration > 0 else state


def _play(model: TransmonModel, state: np.ndarray, tone: Tone) -> np.ndarray:
    detuning = tone.frequency - model.transmon.frequency
    phase = tone.phase - _get_turns(model.transmon.frequency, tone.start)
    return model.get_tone(tone.envelope, detuning, phase) @ state
