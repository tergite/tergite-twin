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

from tergite_sim.chip.cell import Cell
from tergite_sim.lab import drive
from tergite_sim.lab.drive import Pulse, Tone, get_read_populations
from tergite_sim.tests.utils.cz import (
    CZ_DURATION,
    CZ_FREQUENCY,
    get_coupled_chip,
    get_cz_envelope,
)

COUPLED = get_coupled_chip()
SHOT = 2000
SHOTS = 5


def test_repeated_stretches_read_as_when_each_is_played_through(monkeypatch):
    pulses, times = get_shots(get_coupled_cell())
    kept = get_read_populations(get_coupled_cell(), pulses, times)
    monkeypatch.setattr(drive, "_get_stretch_key", lambda *_: object())

    alone = get_read_populations(get_coupled_cell(), pulses, times)

    for time in times:
        np.testing.assert_allclose(kept[time], alone[time], atol=1e-9)


def get_coupled_cell() -> Cell:
    return Cell(COUPLED.transmons, COUPLED.couplers)


def get_shots(cell: Cell) -> tuple[list[Pulse], list[int]]:
    """Gets shots of overlapping half-pi tones on both transmons and a CZ, each read after,
    their tones' phases turned on together from shot to shot."""
    pulses, times = [], []
    half_pi = np.full(10, 1.0, dtype=complex)
    for shot in range(SHOTS):
        start = shot * SHOT
        for name, offset, phase in (("q0", 10, 0.1), ("q1", 15, 0.6)):
            time = start + offset
            frame = math.fmod(cell.frame_frequency * 1e-9 * time, 1.0)
            tone = Tone(
                time,
                half_pi,
                COUPLED.transmons[name].frequency,
                phase + 0.37 * shot + frame,
            )
            pulses.append(Pulse(name, tone))
        flux = Tone(start + 100, get_cz_envelope(), CZ_FREQUENCY, 0.0)
        pulses.append(Pulse("c", flux))
        times.append(start + 150 + CZ_DURATION)
    return pulses, times
