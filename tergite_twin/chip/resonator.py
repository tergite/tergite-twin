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
#
# Modified from tergite-backend
# (https://github.com/tergite/tergite-backend), file:
#   libs/quantum_executor/quantify/simulated_chip/readout.py
"""A readout resonator's transmission, a hanger's, which its transmon and couplers move."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import numpy as np

from tergite_twin.chip.config import Resonator, Transmon
from tergite_twin.signals import Transmission

LEVELS = 3
# a coupler that does not decay has this linewidth, in Hz, so that a tone on it stays finite
MIN_LINEWIDTH = 1.0


class ParkedCoupler(NamedTuple):
    """A parked coupler as the resonator of one of its transmons meets it, in Hz.

    Attributes:
        frequency: The coupler's at its flux.
        offset_frequency: The coupler's at its flux offset, where the chip's values hold.
        coupling: Its coupling to the resonator's transmon.
        other_coupling: Its coupling to its other transmon.
        other_frequency: The frequency of its other transmon.
        linewidth: Its half width at half maximum.
    """

    frequency: float
    offset_frequency: float
    coupling: float
    other_coupling: float
    other_frequency: float
    linewidth: float


class Crossing(NamedTuple):
    """A coupler that exchanges photons with a resonator, through the transmon between them.

    Attributes:
        frequencies: The coupler's, in Hz, by the transmon's level.
        couplings: Its coupling to the resonator, in Hz, by the transmon's level.
        offset_pushes: How far it pushes the dip at its flux offset, in Hz, by the transmon's
            level, which the chip's dips already have in them.
        linewidth: Its half width at half maximum, in Hz.
    """

    frequencies: tuple[float, ...]
    couplings: tuple[float, ...]
    offset_pushes: tuple[float, ...]
    linewidth: float


@dataclass(frozen=True)
class DressedResonator:
    """A resonator as its transmon and the couplers beside it leave it.

    Attributes:
        resonator: The resonator of the chip.
        dips: Its dip's frequency, in Hz, by its transmon's level, as that transmon alone moves it.
        crossings: The couplers that split its dip as they cross it.
    """

    resonator: Resonator
    dips: tuple[float, ...]
    crossings: tuple[Crossing, ...] = ()


@dataclass(frozen=True)
class TwinFeedline:
    """The resonators on a feedline of the chip, by transmon name, as the couplers leave them."""

    resonators: Mapping[str, DressedResonator]

    def get_transmission(self, levels: Mapping[str, int]) -> Transmission:
        """Gets what the feedline does to a tone.

        Args:
            levels: Its transmons' levels.

        Returns:
            The transmission past all its resonators.
        """
        own = tuple(levels[name] for name in self.resonators)
        return Transmission(own, partial(self._get_factors, own))

    def _get_factors(
        self, levels: Sequence[int], frequencies: np.ndarray, amplitudes: np.ndarray
    ) -> np.ndarray:
        passed = np.ones(len(frequencies), dtype=complex)
        for resonator, level in zip(self.resonators.values(), levels, strict=True):
            passed *= get_transmission(resonator, frequencies, level, amplitudes)
        return passed


def get_dressed_resonator(
    resonator: Resonator,
    transmon: Transmon,
    moved: Transmon,
    couplers: Sequence[ParkedCoupler] = (),
) -> DressedResonator:
    """Gets a resonator as its transmon and its parked couplers dress it.

    The resonator couples to its transmon alone, as strongly as its dip's distance from its bare
    frequency says, so a coupler reaches it through that transmon: it moves the transmon's
    frequency, and crosses the resonator with the product of both couplings over their detuning.
    A coupler at its flux offset changes nothing, as the chip has the resonator as it leaves it.

    Args:
        resonator: The resonator.
        transmon: Its transmon, as the chip has it.
        moved: Its transmon, as the couplers' currents leave it.
        couplers: The parked couplers of its transmon.

    Returns:
        The dressed resonator.
    """
    bare = resonator.bare_frequency
    configured = _get_configured_dips(resonator)
    coupling = math.sqrt(
        abs((resonator.frequency - bare) * (bare - transmon.frequency))
    )
    if not couplers or not coupling:
        return DressedResonator(resonator, configured)
    moved_dips = _get_moved_dips(resonator, transmon, moved)
    crossings = []
    for coupler in couplers:
        if coupler.frequency == coupler.offset_frequency:
            continue
        ratio = coupler.coupling / coupling
        offset_frequencies = _get_pushed_frequencies(
            coupler, coupler.offset_frequency, transmon
        )
        exchanges = _get_exchanges(ratio, configured, bare)
        crossings.append(
            Crossing(
                frequencies=_get_pushed_frequencies(coupler, coupler.frequency, moved),
                couplings=_get_exchanges(ratio, moved_dips, bare),
                offset_pushes=tuple(
                    _get_push(exchange**2, dip - frequency)
                    for exchange, dip, frequency in zip(
                        exchanges, configured, offset_frequencies, strict=True
                    )
                ),
                linewidth=max(coupler.linewidth, MIN_LINEWIDTH),
            )
        )
    return DressedResonator(resonator, moved_dips, tuple(crossings))


def get_transmission(
    resonator: Resonator | DressedResonator,
    frequencies: np.ndarray,
    level: int,
    amplitudes: np.ndarray,
) -> np.ndarray:
    """Gets the resonator's transmission of a tone, in steady state.

    Args:
        resonator: The resonator, as its couplers dress it, or the chip's own.
        frequencies: The tone's frequency, in Hz, sample by sample.
        level: Its transmon's level.
        amplitudes: The tone's amplitude at the chip, sample by sample; a stronger tone
            pulls the dip towards the bare frequency, and away from any coupler.

    Returns:
        The complex transmission, sample by sample.
    """
    if isinstance(resonator, Resonator):
        resonator = DressedResonator(resonator, _get_configured_dips(resonator))
    dressed, resonator = resonator, resonator.resonator
    frequencies = np.asarray(frequencies)
    pull = 1 / (1 + (np.asarray(amplitudes) / resonator.critical_amplitude) ** 2)
    dip = (
        resonator.bare_frequency
        + (dressed.dips[level] - resonator.bare_frequency) * pull
    )
    loaded = 1 / (1 / resonator.internal_quality + 1 / resonator.coupling_quality)
    detuning = 2j * loaded * (frequencies - dip) / dip
    for crossing in dressed.crossings:
        offset = 1j * crossing.offset_pushes[level] * pull**2
        away = crossing.linewidth + 1j * (frequencies - crossing.frequencies[level])
        exchange = (crossing.couplings[level] * pull) ** 2 / away
        detuning = detuning + 2 * loaded / dip * (exchange + offset)
    return 1 - (loaded / resonator.coupling_quality) / (1 + detuning)


def _get_configured_dips(resonator: Resonator) -> tuple[float, ...]:
    """Gets the dips the chip gives a resonator, by its transmon's level."""
    return tuple(
        resonator.frequency + level * resonator.dispersive_shift
        for level in range(LEVELS)
    )


def _get_moved_dips(
    resonator: Resonator, transmon: Transmon, moved: Transmon
) -> tuple[float, ...]:
    """Gets the dips by the transmon's level, moved with it as the dispersive shift's formula has it.

    The chip's own shifts are scaled by how the formula's change, so they need not follow it.
    """
    bare = resonator.bare_frequency
    before, after = (
        [_get_dispersive_sum(each, bare, level) for level in (0, 1)]
        for each in (transmon, moved)
    )
    ground = bare + (resonator.frequency - bare) * (after[0] / before[0])
    shift = resonator.dispersive_shift
    if transmon.anharmonicity:
        shift *= (after[1] - after[0]) / (before[1] - before[0])
    return tuple(ground + level * shift for level in range(LEVELS))


def _get_dispersive_sum(transmon: Transmon, frequency: float, level: int) -> float:
    """Gets how far a transmon at a level pushes a mode at a frequency, over their coupling squared."""
    up = transmon.frequency + level * transmon.anharmonicity
    down = up - transmon.anharmonicity
    return (level / (down - frequency) if level else 0.0) - (level + 1) / (
        up - frequency
    )


def _get_exchanges(
    ratio: float, dips: Sequence[float], bare_frequency: float
) -> tuple[float, ...]:
    """Gets a coupler's coupling to the resonator, through the transmon, by the transmon's level.

    The ratio is of the coupler's coupling to the transmon to the resonator's.
    """
    return tuple(abs(ratio * (dip - bare_frequency)) for dip in dips)


def _get_pushed_frequencies(
    coupler: ParkedCoupler, frequency: float, transmon: Transmon
) -> tuple[float, ...]:
    """Gets a coupler's frequency as its transmons push it, by the level of the resonator's, the
    other in |0>."""
    squared = coupler.coupling**2
    other = _get_push(coupler.other_coupling**2, frequency - coupler.other_frequency)
    frequencies = []
    for level in range(LEVELS):
        up = transmon.frequency + level * transmon.anharmonicity
        down = up - transmon.anharmonicity
        push = _get_push((level + 1) * squared, frequency - up)
        push -= _get_push(level * squared, frequency - down)
        frequencies.append(frequency + push + other)
    return tuple(frequencies)


def _get_push(squared_coupling: float, detuning: float) -> float:
    """Gets how far a mode is pushed by another a detuning below it, at most by their coupling."""
    half = abs(detuning) / 2
    return math.copysign(math.sqrt(half**2 + squared_coupling) - half, detuning)
