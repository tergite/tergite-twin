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


import math

import numpy as np
import pytest

from tergite_twin.chip import evolution
from tergite_twin.chip.cell import Cell
from tergite_twin.chip.evolution import Pulse, get_read_populations
from tergite_twin.exc import TwinError
from tergite_twin.signals import Tone
from tergite_twin.tests.utils.cz import (
    CZ_DURATION,
    CZ_FREQUENCY,
    get_coupled_chip,
    get_cz_envelope,
)

COUPLED = get_coupled_chip()
SHOT = 2000
SHOTS = 5


@pytest.mark.parametrize(
    "is_coupled, turns",
    [(True, (0.37, 0.37)), (True, (0.37, 0.11)), (False, (0.37, 0.11))],
)
def test_repeated_stretches_read_as_when_each_is_played_through(
    monkeypatch, is_coupled, turns
):
    """Each shot turns each transmon's tones' phases on by its turns"""
    get_cell = get_coupled_cell if is_coupled else get_uncoupled_cell
    pulses, times = get_shots(get_cell(), is_coupled, turns)
    kept = get_read_populations(get_cell(), pulses, times)
    monkeypatch.setattr(evolution, "_get_stretch_key", lambda *_: object())

    alone = get_read_populations(get_cell(), pulses, times)

    for time in times:
        np.testing.assert_allclose(kept[time], alone[time], atol=1e-9)


def get_coupled_cell() -> Cell:
    return Cell(COUPLED.transmons, COUPLED.couplers)


def get_uncoupled_cell() -> Cell:
    zz = np.zeros((3, 3))
    zz[1, 1] = -0.2e6
    return Cell(COUPLED.transmons, static={("q0", "q1"): zz})


def get_shots(
    cell: Cell, is_coupled: bool, turns: tuple[float, float]
) -> tuple[list[Pulse], list[int]]:
    """Gets shots of overlapping half-pi tones on both transmons, with a CZ if the cell is
    coupled, each read after, each transmon's tones' phases turned on by its turns from
    shot to shot."""
    pulses, times = [], []
    for shot in range(SHOTS):
        start = shot * SHOT
        for (name, offset, phase), turn in zip(
            (("q0", 10, 0.1), ("q1", 15, 0.6)), turns, strict=True
        ):
            pulses.append(get_half_pi(cell, name, start + offset, phase + turn * shot))
        if is_coupled:
            flux = Tone(start + 100, get_cz_envelope(), CZ_FREQUENCY, 0.0)
            pulses.append(Pulse("c", flux))
        times.append(start + 150 + CZ_DURATION)
    return pulses, times


def get_half_pi(cell: Cell, name: str, time: int, phase: float) -> Pulse:
    """Gets a half-pi tone on a transmon whose phase leads the cell's frame by the turns."""
    frame = math.fmod(cell.frame_frequency * 1e-9 * time, 1.0)
    frequency = COUPLED.transmons[name].frequency
    return Pulse(
        name, Tone(time, np.full(10, 1.0, dtype=complex), frequency, phase + frame)
    )


def test_pi_pulses_on_both_transmons_of_a_cell_at_once_excite_both():
    chip = get_coupled_chip()
    cell = Cell(chip.transmons, chip.couplers)

    populations = get_read_populations(
        cell, [get_pi_pulse("q0"), get_pi_pulse("q1")], [50]
    )

    both = [tuple(state) for state in cell.basis].index((1, 1, 0))
    assert populations[50][both] > 0.95


def test_a_flux_pulse_overlapping_a_drive_tone_is_refused():
    chip = get_coupled_chip()
    cell = Cell(chip.transmons, chip.couplers)
    flux = Pulse("c", Tone(10, get_cz_envelope(), CZ_FREQUENCY, 0.0))

    with pytest.raises(TwinError, match="flux pulse overlaps"):
        get_read_populations(cell, [get_pi_pulse("q0"), flux], [1000])


def get_pi_pulse(name: str, start: int = 0) -> Pulse:
    transmon = get_coupled_chip().transmons[name]
    length = round(1 / (2 * transmon.rabi_frequency * 1e-9))
    return Pulse(name, Tone(start, np.ones(length, complex), transmon.frequency, 0.0))
