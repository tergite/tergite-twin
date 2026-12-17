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
"""Tests of how a coupler moves a resonator's dips, against the modes diagonalised together."""

import numpy as np
import pytest

from tergite_twin.chip import Resonator, Transmon
from tergite_twin.chip.resonator import (
    DressedResonator,
    ParkedCoupler,
    get_dressed_resonator,
    get_transmission,
)
from tergite_twin.tests.utils.exact import CoupledModes

BARE_RESONATOR = 7.2581e9
BARE_OTHER = 5.2003e9
OFFSET_FREQUENCY = 6.38e9
COUPLING = 100e6
MODES = CoupledModes(
    frequencies=(BARE_RESONATOR, 4.5116e9, OFFSET_FREQUENCY, BARE_OTHER),
    anharmonicities=(0.0, -210e6, -150e6, -200e6),
    couplings=(74e6, COUPLING, COUPLING),
)
WEAK = 1e-6
# over the crossing's dips, in steps narrower than the faintest one's line
SCAN = BARE_RESONATOR + np.arange(-16e6, 16e6, 100.0)
# a dip this deep or less is not one
DIP_TRANSMISSION = 0.9


@pytest.mark.parametrize("frequency", [5.4e9, 6.1e9, 6.38e9, 6.7e9, 7.0e9, 7.5e9])
@pytest.mark.parametrize("level", [0, 1])
def test_a_distant_coupler_moves_the_dip_by_a_few_kilohertz(frequency, level):
    [line] = MODES.move_coupler(frequency).get_resonator_lines(level)

    [dip] = find_dips(get_resonator(frequency), level)

    assert dip == pytest.approx(line, abs=8e3)


@pytest.mark.parametrize("frequency", [7.2e9, 7.24e9, 7.25e9, 7.26e9, 7.28e9])
@pytest.mark.parametrize("level, tolerance", [(0, 0.02), (1, 0.12)])
def test_a_coupler_crossing_the_resonator_splits_its_dip(frequency, level, tolerance):
    lines = MODES.move_coupler(frequency).get_resonator_lines(level)
    [unmoved] = find_dips(get_resonator(OFFSET_FREQUENCY), level)

    dips = find_dips(get_resonator(frequency), level)

    for line in lines:
        nearest = min(dips, key=lambda dip: abs(dip - line))
        assert nearest - unmoved == pytest.approx(
            line - unmoved, rel=tolerance, abs=1e3
        )


@pytest.mark.parametrize("strength", [WEAK, 0.5, 2.0])
@pytest.mark.parametrize("level", [0, 1, 2])
def test_a_coupler_at_its_flux_offset_leaves_the_chips_own_response(strength, level):
    chips = get_chip_resonator()
    amplitudes = np.full(len(SCAN), strength * chips.critical_amplitude)

    transmission = get_transmission(
        get_resonator(OFFSET_FREQUENCY), SCAN, level, amplitudes
    )

    expected = get_transmission(chips, SCAN, level, amplitudes)
    assert transmission == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("strength", [0.1, 0.5, 1.0, 2.0])
def test_a_coupler_just_off_its_flux_offset_hardly_moves_the_response(strength):
    """Its push is in the chip's dips at every strength of the tone"""
    chips = get_chip_resonator()
    amplitudes = np.full(len(SCAN), strength * chips.critical_amplitude)

    transmission = get_transmission(
        get_resonator(OFFSET_FREQUENCY + 1e3), SCAN, 1, amplitudes
    )

    expected = get_transmission(chips, SCAN, 1, amplitudes)
    assert abs(transmission - expected).max() < 0.02


def test_a_coupler_does_not_split_a_dip_that_a_strong_tone_frees_of_the_transmon():
    resonator = get_resonator(BARE_RESONATOR)
    strong = np.full(len(SCAN), 1e4 * resonator.resonator.critical_amplitude)

    transmission = abs(get_transmission(resonator, SCAN, 0, strong))

    [dip] = SCAN[get_minima(transmission)]
    assert dip == pytest.approx(BARE_RESONATOR, abs=200)


def get_resonator(frequency: float) -> DressedResonator:
    """Gets the resonator with the coupler at a bare frequency, its transmon as it leaves it."""
    coupler = ParkedCoupler(
        frequency=frequency,
        offset_frequency=OFFSET_FREQUENCY,
        coupling=COUPLING,
        other_coupling=COUPLING,
        other_frequency=BARE_OTHER,
        linewidth=0.0,
    )
    return get_dressed_resonator(
        get_chip_resonator(),
        get_transmon(OFFSET_FREQUENCY),
        get_transmon(frequency),
        [coupler],
    )


def get_chip_resonator() -> Resonator:
    """Gets the resonator a chip has, its dips those with the coupler at its flux offset."""
    [ground], [excited] = (MODES.get_resonator_lines(level) for level in (0, 1))
    return Resonator(
        frequency=ground,
        dispersive_shift=excited - ground,
        bare_frequency=BARE_RESONATOR,
        critical_amplitude=0.5,
        internal_quality=1e9,
        coupling_quality=1e6,
    )


def get_transmon(coupler_frequency: float) -> Transmon:
    """Gets the resonator's transmon as the modes' energies have it."""
    modes = MODES.move_coupler(coupler_frequency)
    first, second = (modes.get_transmon_energy(level) for level in (1, 2))
    return Transmon(
        frequency=first,
        anharmonicity=second - 2 * first,
        rabi_frequency=25e6,
        t1=60e-6,
        t2=50e-6,
    )


def find_dips(resonator: DressedResonator, level: int) -> np.ndarray:
    """Finds the dips of a weak tone scanned over the resonator."""
    weak = np.full(len(SCAN), WEAK)
    return SCAN[get_minima(abs(get_transmission(resonator, SCAN, level, weak)))]


def get_minima(transmission: np.ndarray) -> np.ndarray:
    """Gets the indices of a scan's dips."""
    middle = transmission[1:-1]
    is_dip = (middle < transmission[:-2]) & (middle <= transmission[2:])
    return np.flatnonzero(is_dip & (middle < DIP_TRANSMISSION)) + 1
