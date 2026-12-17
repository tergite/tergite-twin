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

from tergite_twin.chip import Transmon
from tergite_twin.chip.cell import FOLDED_PLAYS, Cell
from tergite_twin.chip.flux import get_coupler_frequency
from tergite_twin.chip.resonator import get_transmission
from tergite_twin.exc import TwinError
from tergite_twin.tests.utils.cz import (
    CZ_FREQUENCY,
    get_coupled_chip,
    get_cz_envelope,
)
from tergite_twin.tests.utils.transmon import PI_LENGTH, RESONATOR_FREQUENCY, get_chip

TRANSMON = get_chip().transmons["q0"]
RESONATOR = get_chip().resonators["q0"]
COUPLED = get_coupled_chip()
COUPLER = COUPLED.couplers["c"]


def play(cell: Cell, envelope: np.ndarray, detuning: float, phase: float, state=None):
    state = cell.get_ground_state() if state is None else state
    return cell.play_tone(state, "q0", envelope, TRANSMON.frequency + detuning, phase)


def get_coupled_cell() -> Cell:
    return Cell(COUPLED.transmons, COUPLED.couplers)


def get_pair_state(cell: Cell, *labels: tuple[int, int]) -> np.ndarray:
    """Gets the equal superposition of the dressed states of the transmons' levels, the coupler in |0>."""
    index = {tuple(state): i for i, state in enumerate(cell.basis)}
    vector = sum(cell._dressed[:, index[(*label, 0)]] for label in labels)
    vector = vector / np.linalg.norm(vector)
    return np.outer(vector, vector.conj()).ravel()


def get_dressed_matrix(cell: Cell, state: np.ndarray) -> np.ndarray:
    dimension = len(cell.basis)
    return cell._dressed.conj().T @ state.reshape(dimension, dimension) @ cell._dressed


def test_a_resonant_pi_pulse_excites_the_transmon():
    cell = Cell({"q0": TRANSMON})

    state = play(cell, np.ones(PI_LENGTH, dtype=complex), 0.0, 0.0)

    # a square pulse this short leaks a little into |2>
    assert cell.get_populations(state)[1] > 0.98


def test_two_half_pi_pulses_in_antiphase_undo_each_other():
    cell = Cell({"q0": TRANSMON})
    # weak and long, so that the pulses barely touch |2>
    half = np.full(5 * PI_LENGTH, 0.1 + 0j)

    state = play(cell, half, 0.0, 0.0)
    state = play(cell, half, 0.0, 0.5, state)

    assert cell.get_populations(state)[0] == pytest.approx(1.0, abs=2e-3)


def test_a_far_detuned_pulse_leaves_the_transmon_in_its_ground_state():
    cell = Cell({"q0": TRANSMON})

    state = play(cell, np.ones(PI_LENGTH, dtype=complex), 500e6, 0.0)

    assert cell.get_populations(state)[0] > 0.95


def test_the_excited_state_relaxes_at_its_t1():
    cell = Cell({"q0": TRANSMON})
    played = play(cell, np.ones(PI_LENGTH, dtype=complex), 0.0, 0.0)
    excited = cell.get_mixture(cell.get_populations(played))

    state = cell.get_idle(round(TRANSMON.t1 * 1e9)) @ excited

    assert cell.get_populations(state)[1] == pytest.approx(math.exp(-1), abs=5e-3)


def test_idling_back_in_time_undoes_idling_as_long():
    cell = Cell({"q0": TRANSMON})
    state = play(cell, np.ones(PI_LENGTH // 2, dtype=complex), 0.0, 0.0)

    returned = cell.get_idle(-500) @ (cell.get_idle(500) @ state)

    np.testing.assert_allclose(returned, state, atol=1e-9)


def test_a_coupled_cell_keeps_its_transmons_frequencies():
    cell = get_coupled_cell()

    transitions = cell._get_transitions(cell._hamiltonian)

    for (f01, f12), transmon in zip(
        transitions, COUPLED.transmons.values(), strict=True
    ):
        assert f01 == pytest.approx(transmon.frequency, abs=1e3)
        assert f12 - f01 == pytest.approx(transmon.anharmonicity, abs=1e3)


def test_a_coupler_peaks_at_zero_flux_and_falls_with_its_asymmetry_at_half():
    charging = -COUPLER.anharmonicity

    frequencies = get_coupler_frequency(COUPLER, np.array([0.0, 0.5, -0.5]))

    lowest = (COUPLER.max_frequency + charging) * COUPLER.asymmetry**0.5 - charging
    assert frequencies == pytest.approx([COUPLER.max_frequency, lowest, lowest])


def test_a_flux_pulse_at_the_cz_resonance_returns_11_with_a_conditional_phase_of_pi():
    cell = get_coupled_cell()
    state = get_pair_state(cell, (0, 0), (0, 1), (1, 0), (1, 1))

    state = cell.play_flux(state, "c", get_cz_envelope(), CZ_FREQUENCY, 0.0)

    index = {tuple(s): i for i, s in enumerate(cell.basis)}
    matrix = get_dressed_matrix(cell, state)
    ground = index[(0, 0, 0)]
    phases = {
        label: np.angle(matrix[index[(*label, 0)], ground])
        for label in ((0, 1), (1, 0), (1, 1))
    }
    conditional = phases[(1, 1)] - phases[(1, 0)] - phases[(0, 1)]
    assert 4 * matrix[index[(1, 1, 0)], index[(1, 1, 0)]].real > 0.95
    assert abs(np.angle(np.exp(1j * (conditional - math.pi)))) < 0.25


def test_a_flux_pulse_played_often_plays_as_it_did_at_first():
    cell = get_coupled_cell()
    state = get_pair_state(cell, (0, 0), (0, 1), (1, 0), (1, 1))
    first = cell.play_flux(state, "c", get_cz_envelope(), CZ_FREQUENCY, 0.0)

    for _ in range(FOLDED_PLAYS):
        last = cell.play_flux(state, "c", get_cz_envelope(), CZ_FREQUENCY, 0.0)

    np.testing.assert_allclose(last, first, atol=1e-10)


def test_a_flux_pulse_off_the_cz_resonance_does_not_swap_11_into_20():
    cell = get_coupled_cell()
    state = get_pair_state(cell, (1, 1))

    state = cell.play_flux(state, "c", get_cz_envelope(), CZ_FREQUENCY - 40e6, 0.0)

    index = {tuple(s): i for i, s in enumerate(cell.basis)}
    assert cell.get_populations(state)[index[(2, 0, 0)]] < 0.01


def test_a_cell_of_too_many_modes_is_refused():
    transmons = {f"q{index}": TRANSMON for index in range(6)}

    with pytest.raises(TwinError, match="at most"):
        Cell(transmons)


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


def test_a_coupler_with_a_t1_and_no_t2_is_refused():
    with pytest.raises(ValidationError, match="t1 and t2 together"):
        COUPLER.model_validate(COUPLER.model_dump() | {"t2": None})
