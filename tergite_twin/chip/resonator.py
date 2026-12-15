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
"""A readout resonator's transmission, a hanger's, which its transmon's level moves."""

import numpy as np

from tergite_twin.chip.config import Resonator


def get_transmission(
    resonator: Resonator,
    frequencies: np.ndarray,
    level: int,
    amplitudes: np.ndarray,
) -> np.ndarray:
    """Gets the resonator's transmission of a tone, in steady state.

    Args:
        resonator: The resonator.
        frequencies: The tone's frequency, in Hz, sample by sample.
        level: Its transmon's level.
        amplitudes: The tone's amplitude at the chip, sample by sample; a stronger tone
            pulls the dip towards the bare frequency.

    Returns:
        The complex transmission, sample by sample.
    """
    dressed = resonator.frequency + level * resonator.dispersive_shift
    pull = 1 / (1 + (np.asarray(amplitudes) / resonator.critical_amplitude) ** 2)
    dip = resonator.bare_frequency + (dressed - resonator.bare_frequency) * pull
    loaded = 1 / (1 / resonator.internal_quality + 1 / resonator.coupling_quality)
    detuning = 2j * loaded * (np.asarray(frequencies) - dip) / dip
    return 1 - (loaded / resonator.coupling_quality) / (1 + detuning)
