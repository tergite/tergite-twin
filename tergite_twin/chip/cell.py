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
# and from tergite-chipcal
# (https://github.com/tergite/tergite-chipcal), file:
#   src/chipcal/sim/multimode.py
"""A cell of the chip: transmons, and the couplers between them, evolving together.

H/h = sum(f_j n_j + alpha_j n_j (n_j - 1) / 2) + sum(g_ij (a_i' a_j + a_j' a_i)), each coupler
at the frequency of its flux, each mode relaxing and dephasing at its T1 and T2. The state is
a density matrix flattened by rows, in a frame that turns every excitation at the cell's
frame frequency; idling and drive tones act on it as superoperators, kept for reuse.
"""

import math
from collections.abc import Hashable, Mapping
from itertools import product

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment

from tergite_twin.chip.config import Coupler, Transmon
from tergite_twin.chip.flux import (
    Tables,
    get_coupler_frequency,
    get_pulse_unitaries,
    get_steps_per_sample,
)
from tergite_twin.exc import TwinError

LEVELS = 3
# a drive's envelope is sampled once a nanosecond, as the instruments play it
SAMPLE = 1e-9
# how many superoperators and pulses a cell keeps
MAX_KEPT = 50_000
# a cell of more modes than this keeps to fewer excitations, and one of more than the
# largest is refused
MAX_MODES_AT_THREE = 3
MAX_MODES = 5
# a flux pulse's loss is applied around each chunk of its unitary, a chunk this long, in ns
DAMPING_CHUNK = 20
# turns of a flux pulse's phase at its start within which its pulses are taken as alike
PHASE_BINS = 64
# the states a flux pulse is played on, chunk by chunk, before its chunks are folded into one
# superoperator, which costs some hundreds of plays to build
FOLDED_PLAYS = 512
FIT_ITERATIONS = 20


class Cell:
    """Transmons, and the couplers between them, whose idling and pulses evolve their state."""

    def __init__(
        self,
        transmons: Mapping[str, Transmon],
        couplers: Mapping[str, Coupler] | None = None,
        fluxes: Mapping[str, float] | None = None,
        static: Mapping[tuple[str, str], np.ndarray] | None = None,
    ) -> None:
        """Models the cell.

        Args:
            transmons: Its transmons, by name.
            couplers: The couplers between them, by name.
            fluxes: Each coupler's flux, in flux quanta; its flux offset if left out.
            static: The energies, in Hz, that parked couplers outside the cell add to pairs of
                its transmons, by pair, each indexed by their levels; see `get_static_energies`.

        Raises:
            TwinError: The cell has too many modes, or a coupler a transmon outside it.
        """
        couplers = dict(couplers or {})
        fluxes = {name: c.flux_offset for name, c in couplers.items()} | dict(
            fluxes or {}
        )
        self.transmons = dict(transmons)
        self.couplers = couplers
        self.modes = {name: mode for mode, name in enumerate([*transmons, *couplers])}
        _check_modes(self.modes, couplers)
        self.fluxes = {name: fluxes[name] for name in couplers}
        self.static = dict(static or {})
        self.frame_frequency = float(np.mean([t.frequency for t in transmons.values()]))
        excitations = 3 if len(self.modes) <= MAX_MODES_AT_THREE else 2
        self.basis = np.array(
            [
                state
                for state in product(range(LEVELS), repeat=len(self.modes))
                if sum(state) <= excitations
            ]
        )
        self._index = {tuple(state): index for index, state in enumerate(self.basis)}
        self._lowerings = [self._get_lowering(mode) for mode in range(len(self.modes))]
        self._totals = self.basis.sum(axis=1)
        self._blocks = [
            np.flatnonzero(self._totals == total) for total in np.unique(self._totals)
        ]
        bare = self._fit_bare()
        self._hamiltonian = self._get_hamiltonian(bare, self.fluxes)
        self._dressed = _get_dressed(self._hamiltonian)
        # with no exchange between modes, each keeps its own excitations
        self.is_each_number_kept = not np.any(
            self._hamiltonian - np.diag(np.diag(self._hamiltonian))
        )
        self._collapses = self._get_collapses()
        self._coherences = (self._totals[:, np.newaxis] - self._totals).ravel()
        self._kept: dict[Hashable, object] = {}
        # each coupler's tables' eigendecompositions, which its flux pulses share
        self._flux_tables: dict[str, dict[int, Tables]] = {
            name: {} for name in self.couplers
        }
        # each envelope's bytes, by its identity, with the envelope to tell a reused id apart
        self._envelope_keys: dict[int, tuple[np.ndarray, bytes]] = {}

    def get_ground_state(self) -> np.ndarray:
        """Gets the cell's ground state.

        Returns:
            Its density matrix, flattened by rows.
        """
        ground = self._dressed[:, 0]
        return np.outer(ground, ground.conj()).ravel()

    def get_idle(self, duration: int) -> np.ndarray:
        """Gets the superoperator of idling, undriven.

        Args:
            duration: How long it idles, in ns; back in time if negative, which undoes
                idling as long.

        Returns:
            The superoperator.
        """
        key = ("idle", duration)
        propagator = self._kept.get(key)
        if propagator is None:
            static = self._hamiltonian - self.frame_frequency * np.diag(self._totals)
            liouvillian = _get_liouvillian(static, self._collapses)
            propagator = expm(liouvillian * duration * SAMPLE)
            self.keep(key, propagator)
        return propagator

    def play_tone(
        self,
        state: np.ndarray,
        name: str,
        envelope: np.ndarray,
        frequency: float,
        phase: float,
    ) -> np.ndarray:
        """Plays a drive tone of a constant frequency on a transmon.

        Args:
            state: The cell's state, its density matrix flattened by rows; or states, one a
                column.
            name: The transmon's name.
            envelope: The tone's complex envelope at the chip, a sample a nanosecond.
            frequency: The tone's frequency, in Hz.
            phase: The turns by which the tone's phase leads the cell's frame at its start.

        Returns:
            The state after the tone, or the states.
        """
        before, propagator, after = self._get_tone_parts(
            name, envelope, frequency, phase
        )
        if state.ndim > 1:
            before, after = before[:, np.newaxis], after[:, np.newaxis]
        return after * (propagator @ (before * state))

    def play_flux(
        self,
        state: np.ndarray,
        name: str,
        envelope: np.ndarray,
        frequency: float,
        phase: float,
    ) -> np.ndarray:
        """Plays a pulse on a coupler's flux line.

        Its flux is its static flux plus the flux per amplitude times
        Re[envelope exp(2 pi i (phase + frequency t))], t from the pulse's start.

        Args:
            state: The cell's state, its density matrix flattened by rows; or states, one a
                column.
            name: The coupler's name.
            envelope: The pulse's complex envelope at the chip, a sample a nanosecond.
            frequency: The pulse's carrier frequency, in Hz.
            phase: The carrier's phase at the pulse's start, in turns.

        Returns:
            The state after the pulse, or the states.
        """
        phase = round(phase * PHASE_BINS) % PHASE_BINS / PHASE_BINS
        key = ("flux", name, self.get_envelope_key(envelope), round(frequency), phase)
        kept = self._kept.get(key)
        if kept is None:
            kept = [self._get_flux_unitaries(name, envelope, frequency, phase), 0]
            self.keep(key, kept)
        if isinstance(kept, np.ndarray):
            return kept @ state
        unitaries, plays = kept
        kept[1] = plays + (state.shape[1] if state.ndim > 1 else 1)
        if kept[1] >= FOLDED_PLAYS:
            folded = self._get_folded(unitaries)
            self.keep(key, folded)
            return folded @ state
        return self._play_chunks(state, unitaries)

    def get_populations(self, state: np.ndarray) -> np.ndarray:
        """Gets the cell's population of each dressed state.

        Args:
            state: Its density matrix, flattened by rows; or states, one a column.

        Returns:
            The populations, in the order of the basis whose labels the dressed states take,
            clipped to be a distribution; a column of them for each state.
        """
        dimension = len(self.basis)
        matrices = state.reshape(dimension, dimension, -1)
        populations = np.einsum(
            "ij,ikn,kj->jn", self._dressed.conj(), matrices, self._dressed
        )
        populations = np.clip(populations.real, 0.0, None)
        populations /= populations.sum(axis=0)
        return populations.reshape((dimension, *state.shape[1:]))

    def get_mixture(self, populations: np.ndarray) -> np.ndarray:
        """Gets the mixture of dressed states of the populations, as a measurement leaves the
        ensemble.

        Args:
            populations: The population of each dressed state, in the order of the basis; or
                a column of them for each mixture.

        Returns:
            Its density matrix, flattened by rows; or theirs, one a column.
        """
        mixed = np.einsum(
            "ik,k...,jk->ij...", self._dressed, populations, self._dressed.conj()
        )
        return mixed.reshape((len(self.basis) ** 2, *populations.shape[1:]))

    def get_envelope_key(self, envelope: np.ndarray) -> bytes:
        """Gets what tells an envelope apart from others, once for each envelope shots share.

        Args:
            envelope: The envelope, which is not to change while the cell keeps it.

        Returns:
            Its bytes.
        """
        kept = self._envelope_keys.get(id(envelope))
        if kept is not None and kept[0] is envelope:
            return kept[1]
        if len(self._envelope_keys) >= MAX_KEPT:
            self._envelope_keys.clear()
        key = envelope.tobytes()
        self._envelope_keys[id(envelope)] = (envelope, key)
        return key

    def get_kept(self, key: Hashable) -> object | None:
        """Gets what the cell keeps by a key, for the runs that repeat what made it.

        Args:
            key: The key.

        Returns:
            The value, or None if it keeps none by the key.
        """
        return self._kept.get(key)

    def keep(self, key: Hashable, value: object) -> None:
        """Keeps a value by its key, forgetting all once there are too many.

        Args:
            key: The key, which tells apart all that decides the value.
            value: The value.
        """
        if len(self._kept) >= MAX_KEPT:
            self._kept.clear()
        self._kept[key] = value

    def get_levels(self, index: int) -> dict[str, int]:
        """Gets each transmon's level in a dressed state.

        Args:
            index: The dressed state's index in the basis.

        Returns:
            The levels, by transmon name.
        """
        return {
            name: int(self.basis[index][self.modes[name]]) for name in self.transmons
        }

    def _get_tone_parts(
        self, name: str, envelope: np.ndarray, frequency: float, phase: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gets a tone's superoperator in its own frame, kept for the tones that repeat it,
        and the phases that turn a state into that frame before it and out of it after."""
        mode = self.modes[name]
        key = ("tone", mode, self.get_envelope_key(envelope), round(frequency))
        propagator = self._kept.get(key)
        if propagator is None:
            propagator = self._get_tone_propagator(mode, envelope, frequency)
            self.keep(key, propagator)
        turns = (frequency - self.frame_frequency) * len(envelope) * SAMPLE + phase
        before = np.exp(2j * math.pi * phase * self._coherences)
        after = np.exp(-2j * math.pi * turns * self._coherences)
        return before, propagator, after

    def _get_tone_propagator(
        self, mode: int, envelope: np.ndarray, frequency: float
    ) -> np.ndarray:
        """Gets the superoperator of the tone in its own frame, its phase 0; each run of equal samples at once."""
        rabi = self.transmons[[*self.modes][mode]].rabi_frequency
        static = self._hamiltonian - frequency * np.diag(self._totals)
        lowering = self._lowerings[mode]
        propagator = np.eye(len(self.basis) ** 2, dtype=complex)
        for value, length in _get_runs(envelope):
            # the mixers send the envelope's upper sideband, so the transmon's raising
            # takes its conjugate
            drive = rabi / 2 * (np.conj(value) * lowering.T + value * lowering)
            liouvillian = _get_liouvillian(static + drive, self._collapses)
            propagator = expm(liouvillian * length * SAMPLE) @ propagator
        return propagator

    def _play_chunks(
        self, state: np.ndarray, unitaries: list[tuple[float, np.ndarray]]
    ) -> np.ndarray:
        """Plays a flux pulse's chunks on a state, or states one a column, each between
        halves of its loss."""
        dimension = len(self.basis)
        columns = state.reshape(dimension**2, -1)
        for duration, unitary in unitaries:
            damping = self._get_damping(duration / 2)
            matrices = (damping @ columns).T.reshape(-1, dimension, dimension)
            turned = unitary @ matrices @ unitary.conj().T
            columns = damping @ turned.reshape(-1, dimension**2).T
        return columns.reshape(state.shape)

    def _get_folded(self, unitaries: list[tuple[float, np.ndarray]]) -> np.ndarray:
        """Gets the superoperator of a flux pulse's chunks, each between halves of its loss."""
        folded = np.eye(len(self.basis) ** 2, dtype=complex)
        for duration, unitary in unitaries:
            damping = self._get_damping(duration / 2)
            # a density matrix flattened by rows turns by U rho U^dagger as by U (x) U*
            folded = damping @ (np.kron(unitary, unitary.conj()) @ (damping @ folded))
        return folded

    def _get_flux_unitaries(
        self, name: str, envelope: np.ndarray, frequency: float, phase: float
    ) -> list[tuple[float, np.ndarray]]:
        """Gets the unitaries of a flux pulse, chunk by chunk, each with its length in seconds."""
        steps = get_steps_per_sample(frequency, SAMPLE)
        step = SAMPLE / steps
        shifts = self._get_flux_shifts(name, envelope, frequency, phase, steps)
        frame = self._hamiltonian - self.frame_frequency * np.diag(self._totals)
        number = self.basis[:, self.modes[name]].astype(float)
        chunk = DAMPING_CHUNK * steps
        unitaries = get_pulse_unitaries(
            frame, number, self._blocks, shifts, step, chunk, self._flux_tables[name]
        )
        lengths = [
            min(chunk, len(shifts) - start) * step
            for start in range(0, len(shifts), chunk)
        ]
        return list(zip(lengths, unitaries, strict=True))

    def _get_flux_shifts(
        self,
        name: str,
        envelope: np.ndarray,
        frequency: float,
        phase: float,
        steps: int,
    ) -> np.ndarray:
        """Gets the coupler's frequency less its static one at the middle of each step, in Hz."""
        coupler = self.couplers[name]
        times = (np.arange(len(envelope) * steps) + 0.5) * SAMPLE / steps
        held = np.repeat(np.asarray(envelope, complex), steps)
        signal = np.real(held * np.exp(2j * math.pi * (phase + frequency * times)))
        static = self.fluxes[name]
        flux = static + coupler.flux_per_amplitude * signal
        return get_coupler_frequency(coupler, flux) - get_coupler_frequency(
            coupler, static
        )

    def _get_damping(self, duration: float) -> np.ndarray:
        """Gets the superoperator of the cell's loss alone over a duration, in seconds."""
        key = ("damping", round(duration * 1e15))
        damping = self._kept.get(key)
        if damping is None:
            zero = np.zeros_like(self._hamiltonian)
            damping = expm(_get_liouvillian(zero, self._collapses) * duration)
            self.keep(key, damping)
        return damping

    def _fit_bare(self) -> list[tuple[float, float]]:
        """Finds each transmon's bare frequency and anharmonicity, so that the cell, its couplers
        at their flux offsets, gives the transmons theirs."""
        offsets = {name: coupler.flux_offset for name, coupler in self.couplers.items()}
        targets = [
            (t.frequency, t.frequency + t.anharmonicity)
            for t in self.transmons.values()
        ]
        bare = [(f01, f12 - f01) for f01, f12 in targets]
        for _ in range(FIT_ITERATIONS):
            dressed = self._get_transitions(self._get_hamiltonian(bare, offsets))
            bare = [
                (
                    frequency + target01 - found01,
                    anharmonicity + (target12 - found12) - (target01 - found01),
                )
                for (frequency, anharmonicity), (target01, target12), (
                    found01,
                    found12,
                ) in zip(bare, targets, dressed, strict=True)
            ]
        return bare

    def _get_transitions(self, hamiltonian: np.ndarray) -> list[tuple[float, float]]:
        """Gets each transmon's dressed transitions from |0> to |1> and |1> to |2>, in Hz."""
        energies, vectors = np.linalg.eigh(hamiltonian)
        rows, columns = linear_sum_assignment(-(abs(vectors) ** 2))
        energies = energies[columns[np.argsort(rows)]]
        ground = energies[0]
        transitions = []
        for mode in range(len(self.transmons)):
            first = energies[self._index[_get_label(len(self.modes), mode, 1)]]
            second = energies[self._index[_get_label(len(self.modes), mode, 2)]]
            transitions.append((first - ground, second - first))
        return transitions

    def _get_hamiltonian(
        self, bare: list[tuple[float, float]], fluxes: Mapping[str, float]
    ) -> np.ndarray:
        """Gets the cell's Hamiltonian, in Hz, from its transmons' bare parameters and its couplers' fluxes."""
        parameters = list(bare) + [
            (float(get_coupler_frequency(coupler, fluxes[name])), coupler.anharmonicity)
            for name, coupler in self.couplers.items()
        ]
        levels = self.basis.astype(float)
        diagonal = sum(
            frequency * levels[:, mode]
            + anharmonicity / 2 * levels[:, mode] * (levels[:, mode] - 1)
            for mode, (frequency, anharmonicity) in enumerate(parameters)
        )
        for (first, second), energies in self.static.items():
            diagonal = (
                diagonal
                + energies[
                    self.basis[:, self.modes[first]], self.basis[:, self.modes[second]]
                ]
            )
        hamiltonian = np.diag(diagonal).astype(float)
        for name, coupler in self.couplers.items():
            for transmon, coupling in zip(
                coupler.transmons, coupler.couplings, strict=True
            ):
                exchange = (
                    self._lowerings[self.modes[transmon]].T
                    @ self._lowerings[self.modes[name]]
                )
                hamiltonian += coupling * (exchange + exchange.T)
        return hamiltonian

    def _get_collapses(self) -> list[np.ndarray]:
        """Gets the collapse operators of each mode's relaxation and pure dephasing."""
        collapses = []
        modes = [*self.transmons.values(), *self.couplers.values()]
        for lowering, mode in zip(self._lowerings, modes, strict=True):
            if mode.t1 is None or mode.t2 is None:
                continue
            number = lowering.T @ lowering
            dephasing = 1 / mode.t2 - 1 / (2 * mode.t1)
            collapses.append(math.sqrt(1 / mode.t1) * lowering)
            if dephasing > 0:
                collapses.append(math.sqrt(2 * dephasing) * number)
        return collapses

    def _get_lowering(self, mode: int) -> np.ndarray:
        """Gets a mode's lowering operator on the cell's basis."""
        lowering = np.zeros((len(self.basis), len(self.basis)))
        for column, state in enumerate(self.basis):
            if state[mode]:
                lower = state.copy()
                lower[mode] -= 1
                lowering[self._index[tuple(lower)], column] = math.sqrt(state[mode])
        return lowering


def get_parked_energies(
    first: Transmon, second: Transmon, coupler: Coupler, flux: float
) -> np.ndarray:
    """Gets the energies of two transmons with a coupler between them parked in its ground state.

    Args:
        first: The coupler's first transmon.
        second: Its second.
        coupler: The coupler.
        flux: Its flux, in flux quanta.

    Returns:
        The energy, in Hz, of each pair of the transmons' levels above their ground state,
        indexed by their levels.
    """
    names = coupler.transmons
    cell = Cell(
        {names[0]: first, names[1]: second}, {"coupler": coupler}, {"coupler": flux}
    )
    energies = np.real(
        np.einsum("ij,ik,kj->j", cell._dressed.conj(), cell._hamiltonian, cell._dressed)
    )
    found = {
        (state[0], state[1]): energies[i] - energies[0]
        for i, state in enumerate(cell.basis)
        if state[2] == 0
    }
    singles = [
        [found[(level, 0)] for level in range(LEVELS)],
        [found[(0, level)] for level in range(LEVELS)],
    ]
    # the levels the cell's basis leaves out pick up no energy of the pair's own
    table = np.add.outer(*singles)
    for levels, energy in found.items():
        table[levels] = energy
    return table


def get_static_energies(parked: np.ndarray) -> np.ndarray:
    """Gets what a parked coupler adds to its transmons' pair beyond each transmon's own energies.

    Args:
        parked: The pair's energies, as `get_parked_energies` gives them.

    Returns:
        The energies, in Hz, indexed by the transmons' levels, nought where either is in |0>.
    """
    return parked - parked[:, :1] - parked[:1, :]


def _check_modes(modes: Mapping[str, int], couplers: Mapping[str, Coupler]) -> None:
    if len(modes) > MAX_MODES:
        raise TwinError(
            f"the twin plays at most {MAX_MODES} coupled transmons and couplers at once, "
            f"not {sorted(modes)}"
        )
    for name, coupler in couplers.items():
        outside = sorted(set(coupler.transmons) - set(modes))
        if outside:
            raise TwinError(
                f"the coupler {name} couples transmons {outside} outside its cell"
            )


def _get_dressed(hamiltonian: np.ndarray) -> np.ndarray:
    """Gets the Hamiltonian's eigenvectors, each in the column of the basis state it is most of."""
    _, vectors = np.linalg.eigh(hamiltonian)
    rows, columns = linear_sum_assignment(-(abs(vectors) ** 2))
    return vectors[:, columns[np.argsort(rows)]].astype(complex)


def _get_label(modes: int, mode: int, level: int) -> tuple[int, ...]:
    """Gets the basis state of one mode at a level and the rest in their ground states."""
    return tuple(level if index == mode else 0 for index in range(modes))


def _get_liouvillian(
    hamiltonian: np.ndarray, collapses: list[np.ndarray]
) -> np.ndarray:
    """Gets the Lindblad superoperator, the Hamiltonian in Hz, on density matrices flattened by rows."""
    identity = np.eye(len(hamiltonian))
    liouvillian = (
        -2j
        * math.pi
        * (np.kron(hamiltonian, identity) - np.kron(identity, hamiltonian.T))
    )
    for collapse in collapses:
        decay = collapse.conj().T @ collapse
        liouvillian = liouvillian + np.kron(collapse, collapse.conj())
        liouvillian -= 0.5 * (np.kron(decay, identity) + np.kron(identity, decay.T))
    return liouvillian


def _get_runs(samples: np.ndarray) -> tuple[tuple[complex, int], ...]:
    """Gets the runs of equal samples, each its value and length."""
    changes = np.flatnonzero(samples[1:] != samples[:-1]) + 1
    starts = np.concatenate(([0], changes))
    lengths = np.diff(np.concatenate((starts, [len(samples)])))
    return tuple(zip(samples[starts], lengths, strict=True))
