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
#   libs/quantum_executor/quantify/simulated_chip/transmon.py
"""A transmon of three levels, in the frame that rotates at its frequency for each excitation.

Its state is a density matrix flattened by rows; idling and drive tones act on it as
superoperators, kept for reuse.
"""

import math
from collections.abc import Hashable

import numpy as np
from scipy.linalg import expm

from tergite_sim.chip.config import Transmon

LEVELS = 3
# the drive's envelope is sampled once a nanosecond, as the instruments play it
SAMPLE = 1e-9
# how many superoperators a transmon keeps, of idling and of drive tones
MAX_KEPT = 50_000

_ANNIHILATOR = np.diag(np.sqrt(np.arange(1, LEVELS)), k=1).astype(complex)
_NUMBER = np.diag(np.arange(LEVELS)).astype(complex)
_IDENTITY = np.eye(LEVELS, dtype=complex)
# the excitations by which each element of a flattened density matrix turns in a frame
_COHERENCES = (np.arange(LEVELS)[:, np.newaxis] - np.arange(LEVELS)).ravel()


class TransmonModel:
    """A transmon whose idling and drive tones evolve its state."""

    def __init__(self, name: str, transmon: Transmon) -> None:
        """Models the transmon.

        Args:
            name: Its name on the chip.
            transmon: Its true parameters.
        """
        self.name = name
        self.transmon = transmon
        anharmonicity = 2 * math.pi * transmon.anharmonicity
        self._static = anharmonicity / 2 * _NUMBER @ (_NUMBER - _IDENTITY)
        self._collapses = _get_collapses(transmon)
        self._idles: dict[int, np.ndarray] = {}
        self._tones: dict[Hashable, np.ndarray] = {}

    def get_idle(self, duration: int) -> np.ndarray:
        """Gets the superoperator of idling, undriven.

        Args:
            duration: How long it idles, in ns.

        Returns:
            The superoperator.
        """
        propagator = self._idles.get(duration)
        if propagator is None:
            liouvillian = _get_liouvillian(self._static, self._collapses)
            propagator = expm(liouvillian * duration * SAMPLE)
            _keep(self._idles, duration, propagator)
        return propagator

    def get_tone(
        self, envelope: np.ndarray, detuning: float, phase: float
    ) -> np.ndarray:
        """Gets the superoperator of a drive tone of a constant frequency.

        Args:
            envelope: The tone's complex envelope at the chip, a sample a nanosecond.
            detuning: The tone's frequency less the transmon's, in Hz.
            phase: The turns by which the tone's phase leads the transmon's frame at the
                tone's start.

        Returns:
            The superoperator.
        """
        key = (envelope.tobytes(), round(detuning))
        propagator = self._tones.get(key)
        if propagator is None:
            propagator = self._get_tone_propagator(envelope, detuning)
            _keep(self._tones, key, propagator)
        turns = detuning * len(envelope) * SAMPLE + phase
        before = np.exp(2j * math.pi * phase * _COHERENCES)
        after = np.exp(-2j * math.pi * turns * _COHERENCES)
        return after[:, np.newaxis] * propagator * before

    def _get_tone_propagator(self, envelope: np.ndarray, detuning: float) -> np.ndarray:
        """Gets the superoperator of the tone in its own frame, its phase 0; each run of equal samples at once."""
        static = self._static - 2 * math.pi * detuning * _NUMBER
        rate = math.pi * self.transmon.rabi_frequency
        propagator = np.eye(LEVELS * LEVELS, dtype=complex)
        for value, length in _get_runs(envelope):
            # the mixers send the envelope's upper sideband, so the transmon's raising
            # takes its conjugate
            drive = rate * (np.conj(value) * _ANNIHILATOR.T + value * _ANNIHILATOR)
            liouvillian = _get_liouvillian(static + drive, self._collapses)
            propagator = expm(liouvillian * length * SAMPLE) @ propagator
        return propagator


def get_ground_state() -> np.ndarray:
    """Gets a transmon's ground state.

    Returns:
        Its density matrix, flattened by rows.
    """
    state = np.zeros(LEVELS * LEVELS, dtype=complex)
    state[0] = 1.0
    return state


def get_populations(state: np.ndarray) -> np.ndarray:
    """Gets a transmon's population of each level.

    Args:
        state: Its density matrix, flattened by rows.

    Returns:
        The populations, |0> first, clipped to be a distribution.
    """
    populations = np.clip(state.reshape(LEVELS, LEVELS).diagonal().real, 0.0, None)
    return populations / populations.sum()


def get_dephased(state: np.ndarray) -> np.ndarray:
    """Clears a transmon's coherences, as a measurement in its energy basis does to the ensemble.

    Args:
        state: Its density matrix, flattened by rows.

    Returns:
        The density matrix of its populations alone.
    """
    return np.diag(state.reshape(LEVELS, LEVELS).diagonal()).ravel()


def _get_collapses(transmon: Transmon) -> list[np.ndarray]:
    """Gets the collapse operators of the transmon's relaxation and pure dephasing."""
    dephasing = 1 / transmon.t2 - 1 / (2 * transmon.t1)
    collapses = [math.sqrt(1 / transmon.t1) * _ANNIHILATOR]
    if dephasing > 0:
        collapses.append(math.sqrt(2 * dephasing) * _NUMBER)
    return collapses


def _get_liouvillian(
    hamiltonian: np.ndarray, collapses: list[np.ndarray]
) -> np.ndarray:
    """Gets the Lindblad superoperator on density matrices flattened by rows."""
    liouvillian = -1j * (
        np.kron(hamiltonian, _IDENTITY) - np.kron(_IDENTITY, hamiltonian.T)
    )
    for collapse in collapses:
        decay = collapse.conj().T @ collapse
        liouvillian += np.kron(collapse, collapse.conj())
        liouvillian -= 0.5 * (np.kron(decay, _IDENTITY) + np.kron(_IDENTITY, decay.T))
    return liouvillian


def _get_runs(samples: np.ndarray) -> tuple[tuple[complex, int], ...]:
    """Gets the runs of equal samples, each its value and length."""
    changes = np.flatnonzero(samples[1:] != samples[:-1]) + 1
    starts = np.concatenate(([0], changes))
    lengths = np.diff(np.concatenate((starts, [len(samples)])))
    return tuple(zip(samples[starts], lengths, strict=True))


def _keep(kept: dict, key: Hashable, propagator: np.ndarray) -> None:
    """Keeps the propagator by its key, forgetting all once there are too many."""
    if len(kept) >= MAX_KEPT:
        kept.clear()
    kept[key] = propagator
