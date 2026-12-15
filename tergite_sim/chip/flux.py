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
# Modified from tergite-chipcal
# (https://github.com/tergite/tergite-chipcal), files:
#   src/chipcal/sim/physics.py
#   src/chipcal/sim/multimode.py
# and from tergite-backend
# (https://github.com/tergite/tergite-backend), file:
#   libs/quantum_executor/quantify/simulated_chip/coupler.py
"""A coupler's flux: its frequency at a flux, and the unitaries of a pulse on its flux line.

The coupler follows its instantaneous flux, carrier and all: a pulse's steps are short
enough to follow its modulation, and each step's unitary comes from a table over the
coupler's frequency, corrected exactly for the rest.
"""

import math
from collections.abc import Sequence

import numpy as np

from tergite_sim.chip.config import Coupler

# a step is at most this long, in seconds, and at most this part of a carrier's period
MAX_STEP = 0.125e-9
CARRIER_SAMPLES = 128
# the spacing of a table's coupler frequencies, in Hz, before the power of two that puts
# between MIN_TABLE and MAX_TABLE of them in its pulse's span
TABLE_RESOLUTION = 0.25e6
MIN_TABLE = 64
MAX_TABLE = 8192
# the lattice points of a table's frequencies decomposed together, and kept for later pulses
TABLE_CHUNK = 64

# a block's eigendecompositions at chunks of lattice points, by the lattice's exponent and chunk
Tables = dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]


def get_coupler_frequency(coupler: Coupler, flux: np.ndarray | float) -> np.ndarray:
    """Gets a coupler's frequency at a flux, as a transmon's of its SQUID's Josephson energy.

    Its frequency is sqrt(8 E_J E_C) - E_C, E_C its anharmonicity's opposite and E_J its
    SQUID's at the flux.

    Args:
        coupler: The coupler.
        flux: The flux through its SQUID, in flux quanta.

    Returns:
        Its frequency from |0> to |1>, in Hz.
    """
    phase = math.pi * np.asarray(flux, dtype=float)
    squares = np.cos(phase) ** 2 + coupler.asymmetry**2 * np.sin(phase) ** 2
    charging = -coupler.anharmonicity
    return (coupler.max_frequency + charging) * squares**0.25 - charging


def get_steps_per_sample(frequency: float, sample: float) -> int:
    """Gets how many steps a sample of a pulse is integrated in.

    Args:
        frequency: The pulse's carrier frequency, in Hz.
        sample: A sample's length, in seconds.

    Returns:
        The steps per sample.
    """
    return max(
        math.ceil(sample / MAX_STEP),
        math.ceil(CARRIER_SAMPLES * abs(frequency) * sample),
    )


def get_pulse_unitaries(
    hamiltonian: np.ndarray,
    number: np.ndarray,
    blocks: Sequence[np.ndarray],
    shifts: np.ndarray,
    step: float,
    chunk: int,
    kept: dict[int, Tables],
) -> list[np.ndarray]:
    """Gets the unitaries of a pulse that moves a coupler's frequency, chunk by chunk.

    Args:
        hamiltonian: The static Hamiltonian, in Hz.
        number: The coupler's number operator's diagonal.
        blocks: The indices of each set of states the Hamiltonian keeps to itself.
        shifts: The coupler's frequency less its static one at the middle of each step, in Hz.
        step: A step's length, in seconds.
        chunk: The steps of each unitary; the last may have fewer.
        kept: The eigendecompositions of the tables of the coupler's earlier pulses, by
            block, which this one adds to; empty for a coupler of another Hamiltonian.

    Returns:
        The unitary of each chunk, in order.
    """
    dimension = len(number)
    starts = range(0, len(shifts), chunk)
    unitaries = [np.zeros((dimension, dimension), complex) for _ in starts]
    for index, block in enumerate(blocks):
        steps = _get_block_steps(
            (hamiltonian[np.ix_(block, block)], number[block]),
            shifts,
            step,
            kept.setdefault(index, {}),
        )
        for unitary, start in zip(unitaries, starts, strict=True):
            unitary[np.ix_(block, block)] = _get_ordered_product(
                steps[start : start + chunk]
            )
    return unitaries


def _get_block_steps(
    operators: tuple[np.ndarray, np.ndarray],
    shifts: np.ndarray,
    step: float,
    tables: Tables,
) -> np.ndarray:
    """Gets each step's unitary on a block, from the table's nearest entry.

    The table's frequencies are on a lattice, its spacing the table's resolution by a power
    of two that puts between MIN_TABLE and MAX_TABLE of them in the shifts' span, so that
    pulses share them. The Hamiltonian is linear in the shift, so the rest of it is a
    diagonal phase split around the table's unitary, which keeps each step unitary and right
    to third order.
    """
    number = operators[1]
    exponent = _get_table_exponent(float(shifts.max() - shifts.min()))
    spacing = TABLE_RESOLUTION * 2.0**exponent
    nearest = np.rint(shifts / spacing).astype(np.int64)
    points, inverse = np.unique(nearest, return_inverse=True)
    table = _get_table(operators, exponent, points, step, tables)
    rest = shifts - nearest * spacing
    half = np.exp(-1j * math.pi * rest[:, np.newaxis] * step * number[np.newaxis])
    return half[:, :, np.newaxis] * table[inverse] * half[:, np.newaxis, :]


def _get_table_exponent(span: float) -> int:
    """Gets the power of two by which a table's spacing is its resolution, for a span of
    shifts in Hz."""
    ratio = max(span, 1.0) / TABLE_RESOLUTION
    if ratio > MAX_TABLE:
        return math.ceil(math.log2(ratio / MAX_TABLE))
    if ratio < MIN_TABLE:
        return math.floor(math.log2(ratio / MIN_TABLE))
    return 0


def _get_table(
    operators: tuple[np.ndarray, np.ndarray],
    exponent: int,
    points: np.ndarray,
    step: float,
    tables: Tables,
) -> np.ndarray:
    """Gets a step's unitary on the block at each lattice point, from the eigendecompositions
    of the chunks of points they fall in."""
    size = len(operators[1])
    energies = np.empty((len(points), size))
    vectors = np.empty((len(points), size, size), dtype=complex)
    chunks = points // TABLE_CHUNK
    for chunk in np.unique(chunks):
        chosen = chunks == chunk
        chunk_energies, chunk_vectors = _get_chunk(
            operators, exponent, int(chunk), tables
        )
        offsets = points[chosen] - chunk * TABLE_CHUNK
        energies[chosen] = chunk_energies[offsets]
        vectors[chosen] = chunk_vectors[offsets]
    return (
        vectors * np.exp(-2j * math.pi * energies * step)[:, np.newaxis, :]
    ) @ vectors.conj().swapaxes(-1, -2)


def _get_chunk(
    operators: tuple[np.ndarray, np.ndarray],
    exponent: int,
    chunk: int,
    tables: Tables,
) -> tuple[np.ndarray, np.ndarray]:
    """Gets the eigendecomposition of the block's Hamiltonian at a chunk's lattice points,
    kept for later pulses."""
    kept = tables.get((exponent, chunk))
    if kept is None:
        hamiltonian, number = operators
        spacing = TABLE_RESOLUTION * 2.0**exponent
        grid = (np.arange(TABLE_CHUNK) + chunk * TABLE_CHUNK) * spacing
        kept = np.linalg.eigh(
            hamiltonian[np.newaxis] + grid[:, np.newaxis, np.newaxis] * np.diag(number)
        )
        tables[(exponent, chunk)] = kept
    return kept


def _get_ordered_product(steps: np.ndarray) -> np.ndarray:
    """Gets the product of the steps, the last on the left, by products of pairs."""
    while len(steps) > 1:
        even = len(steps) - len(steps) % 2
        pairs = steps[1:even:2] @ steps[0:even:2]
        steps = np.concatenate((pairs, steps[even:])) if len(steps) % 2 else pairs
    return steps[0]
