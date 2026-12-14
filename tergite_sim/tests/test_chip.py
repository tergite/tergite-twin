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
from pydantic import ValidationError

from tergite_sim.chip import Transmon
from tergite_sim.chip.resonator import get_transmission
from tergite_sim.chip.transmon import (
    TransmonModel,
    get_dephased,
    get_ground_state,
    get_populations,
)
from tergite_sim.tests.utils.lab import PI_LENGTH, RESONATOR_FREQUENCY, get_chip

TRANSMON = get_chip().transmons["q0"]
RESONATOR = get_chip().resonators["q0"]


def test_a_resonant_pi_pulse_excites_the_transmon():
    model = TransmonModel("q0", TRANSMON)

    state = (
        model.get_tone(np.ones(PI_LENGTH, dtype=complex), 0.0, 0.0) @ get_ground_state()
    )

    # a square pulse this short leaks a little into |2>
    assert get_populations(state)[1] > 0.98


def test_two_half_pi_pulses_in_antiphase_undo_each_other():
    model = TransmonModel("q0", TRANSMON)
    # weak and long, so that the pulses barely touch |2>
    half = np.full(5 * PI_LENGTH, 0.1 + 0j)

    state = model.get_tone(half, 0.0, 0.0) @ get_ground_state()
    state = model.get_tone(half, 0.0, 0.5) @ state

    assert get_populations(state)[0] == pytest.approx(1.0, abs=2e-3)


def test_a_far_detuned_pulse_leaves_the_transmon_in_its_ground_state():
    model = TransmonModel("q0", TRANSMON)

    state = (
        model.get_tone(np.ones(PI_LENGTH, dtype=complex), 500e6, 0.0)
        @ get_ground_state()
    )

    assert get_populations(state)[0] > 0.95


def test_the_excited_state_relaxes_at_its_t1():
    model = TransmonModel("q0", TRANSMON)
    excited = (
        model.get_tone(np.ones(PI_LENGTH, dtype=complex), 0.0, 0.0) @ get_ground_state()
    )
    t1 = round(TRANSMON.t1 * 1e9)

    state = model.get_idle(t1) @ get_dephased(excited)

    assert get_populations(state)[1] == pytest.approx(math.exp(-1), abs=5e-3)


def test_a_t2_longer_than_twice_t1_is_refused():
    with pytest.raises(ValidationError, match="t2"):
        Transmon(
            frequency=4e9, anharmonicity=-2e8, rabi_frequency=1e7, t1=1e-5, t2=3e-5
        )


def test_the_dip_moves_by_the_dispersive_shift_when_excited():
    frequencies = RESONATOR_FREQUENCY + np.linspace(-3e6, 1e6, 4001)
    weak = np.zeros_like(frequencies)

    ground = frequencies[
        np.argmin(abs(get_transmission(RESONATOR, frequencies, 0, weak)))
    ]
    excited = frequencies[
        np.argmin(abs(get_transmission(RESONATOR, frequencies, 1, weak)))
    ]

    assert ground == pytest.approx(RESONATOR.frequency, abs=2e3)
    assert excited - ground == pytest.approx(RESONATOR.dispersive_shift, abs=2e3)


def test_a_strong_tone_pulls_the_dip_to_its_bare_frequency():
    strong = np.full(1, 1e3 * RESONATOR.critical_amplitude)

    transmission = get_transmission(
        RESONATOR, np.full(1, RESONATOR.bare_frequency), 1, strong
    )

    assert abs(transmission[0]) < 0.1
