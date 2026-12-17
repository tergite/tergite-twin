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
"""The signals that pass between the instruments and the chip, as plain data."""

from collections.abc import Callable, Hashable
from typing import NamedTuple

import numpy as np

NANOSECONDS = 10**9


class Tone(NamedTuple):
    """A stretch of a signal at one carrier frequency, in the run's time in ns."""

    start: int
    envelope: np.ndarray
    frequency: float
    phase: float

    @property
    def stop(self) -> int:
        """When it stops, in ns."""
        return self.start + len(self.envelope)


class Repeat(NamedTuple):
    """A shot that the run went on to repeat, whose repeats the timeline leaves out.

    Each repeat does what the shot does a period after the one before it, its NCO's phases and its
    acquisitions' bins moved on by as much as from the shot before to that one.

    Attributes:
        start: When the shot starts, in ns.
        period: How long it lasts, in ns.
        count: How many repeats of it are left out.
    """

    start: int
    period: int
    count: int

    @property
    def stop(self) -> int:
        """When the last repeat left out stops, in ns."""
        return self.start + (self.count + 1) * self.period


class Transmission(NamedTuple):
    """What a feedline does to the tones that pass it, its transmons in certain levels.

    Attributes:
        key: What tells it from the feedline's others in the run.
        get_factors: Gets the factor, sample by sample, by which it passes a tone, given the
            tone's frequency, in Hz, and its amplitude at the chip.
    """

    key: Hashable
    get_factors: Callable[[np.ndarray, np.ndarray], np.ndarray]


def get_turns(frequency: float, time: int) -> float:
    """Gets the turns a carrier makes by a time, within one turn.

    They are exact, as a float's rounding grows over a long run to more than two shots' phases
    may differ by.

    Args:
        frequency: The carrier's frequency, in Hz.
        time: The time, in ns.

    Returns:
        The turns, from 0 to 1.
    """
    numerator, denominator = float(frequency).as_integer_ratio()
    cycle = denominator * NANOSECONDS
    return numerator * time % cycle / cycle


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
        tone.phase - get_turns(mixer_frequency, tone.start),
    )
