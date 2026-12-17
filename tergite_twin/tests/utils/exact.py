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
"""A resonator, its transmon, a coupler and the transmon beyond it, diagonalised together."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

# the levels of each mode kept, enough for two excitations shared between them
LEVELS = 4
STATES = list(product(range(LEVELS), repeat=4))
# a line this part of the photon's or less is too faint for a dip
MIN_WEIGHT = 0.02


@dataclass(frozen=True)
class CoupledModes:
    """The four modes in a chain, each coupled to the next, all bare and in Hz.

    Attributes:
        frequencies: The modes', in the order of the chain.
        anharmonicities: The modes', nought for the resonator.
        couplings: Of each mode to the next.
    """

    frequencies: tuple[float, float, float, float]
    anharmonicities: tuple[float, float, float, float]
    couplings: tuple[float, float, float]

    def move_coupler(self, frequency: float) -> "CoupledModes":
        """Gets the modes with the coupler at another frequency."""
        resonator, transmon, _, other = self.frequencies
        return replace(self, frequencies=(resonator, transmon, frequency, other))

    def get_transmon_energy(self, level: int) -> float:
        """Gets the energy of the resonator's transmon at a level, every other mode in |0>."""
        return self._get_dressed(level)[0]

    def get_resonator_lines(self, level: int) -> dict[float, float]:
        """Gets the frequencies at which the resonator takes a photon, its transmon at a level,
        with the part of the photon each takes."""
        energy, state = self._get_dressed(level)
        energies, states, block = self._diagonalise(level + 1)
        raised = np.zeros(len(STATES))
        for index, (photons, *others) in enumerate(STATES):
            if photons + 1 < LEVELS:
                target = STATES.index((photons + 1, *others))
                raised[target] = np.sqrt(photons + 1) * state[index]
        weights = (raised[block] @ states) ** 2
        return {
            each - energy: weight
            for each, weight in zip(energies, weights, strict=True)
            if weight > MIN_WEIGHT
        }

    def _get_dressed(self, level: int) -> tuple[float, np.ndarray]:
        energies, states, block = self._diagonalise(level)
        found = np.argmax(abs(states[block.index(STATES.index((0, level, 0, 0)))]))
        state = np.zeros(len(STATES))
        state[block] = states[:, found]
        return energies[found], state

    def _diagonalise(
        self, excitations: int
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Diagonalises the states that share a number of excitations, which no coupling changes."""
        block = [i for i, state in enumerate(STATES) if sum(state) == excitations]
        hamiltonian = np.zeros((len(block), len(block)))
        for row, index in enumerate(block):
            state = STATES[index]
            hamiltonian[row, row] = sum(
                n * f + a * n * (n - 1) / 2
                for n, f, a in zip(
                    state, self.frequencies, self.anharmonicities, strict=True
                )
            )
            for mode, coupling in enumerate(self.couplings):
                if state[mode]:
                    moved = list(state)
                    moved[mode] -= 1
                    moved[mode + 1] += 1
                    column = block.index(STATES.index(tuple(moved)))
                    strength = coupling * np.sqrt(state[mode] * moved[mode + 1])
                    hamiltonian[row, column] = hamiltonian[column, row] = strength
        return *np.linalg.eigh(hamiltonian), block
