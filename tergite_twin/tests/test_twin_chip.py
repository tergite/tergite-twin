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

import numpy as np
import pytest

from tergite_twin.chip import TwinChip
from tergite_twin.chip.cell import get_parked_energies
from tergite_twin.tests.utils.cz import get_coupled_chip


def test_a_current_through_a_parked_coupler_moves_its_transmons_frequency():
    chip = get_biased_chip()
    coupler = chip.config.couplers["c"]
    chip.set_current("c", 2e-3)

    cell = chip._get_cell(("q0",), (), [])

    first, second = (chip.config.transmons[name] for name in coupler.transmons)
    moved = get_parked_energies(first, second, coupler, coupler.flux_offset + 0.02)
    frequency = cell._get_transitions(cell._hamiltonian)[0][0]
    assert frequency == pytest.approx(moved[1, 0], abs=1e3)
    assert abs(frequency - first.frequency) > 1e5


def test_two_driven_transmons_pick_up_their_parked_couplers_static_zz():
    chip = get_biased_chip()
    coupler = chip.config.couplers["c"]
    first, second = (chip.config.transmons[name] for name in coupler.transmons)
    parked = get_parked_energies(first, second, coupler, coupler.flux_offset)

    cell = chip._get_cell(("q0", "q1"), ("c",), [])

    energies = {
        tuple(state): cell._hamiltonian[i, i] for i, state in enumerate(cell.basis)
    }
    zz = energies[(1, 1)] - energies[(1, 0)] - energies[(0, 1)] + energies[(0, 0)]
    assert zz == pytest.approx(parked[1, 1] - parked[1, 0] - parked[0, 1], abs=1.0)
    assert abs(zz) > 1e3


def get_biased_chip() -> TwinChip:
    """Gets the coupled chip, whose coupler moves a hundredth of a flux quantum a mA."""
    chip = get_coupled_chip()
    coupler = chip.couplers["c"].model_copy(update={"flux_per_current": 10.0})
    return TwinChip(
        chip.model_copy(update={"couplers": {"c": coupler}}), np.random.default_rng()
    )
