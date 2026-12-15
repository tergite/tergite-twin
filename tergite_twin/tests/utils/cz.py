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
"""A chip of two transmons and a coupler between them, its wiring, and the flux pulse of their CZ."""

import numpy as np

from tergite_twin.chip import ChipConfig, Coupler, Resonator, Transmon
from tergite_twin.tests.utils.lab import DRIVE_SLOT, READOUT_SLOT
from tergite_twin.wiring import Feedline, FluxLine, Port, Wiring

CONTROL_FREQUENCY = 4.8e9
TARGET_FREQUENCY = 4.2e9
CONTROL_RESONATOR = 6.5e9
TARGET_RESONATOR = 6.7e9
# the CZ's flux pulse, found by scanning the cell for |11> to return from |20> at its first
# full cycle
CZ_AMPLITUDE = 0.35
CZ_FREQUENCY = 368.25e6
CZ_DURATION = 416
CZ_RAMP = 20
FLUX_SLOT = 3
MIXER_FREQUENCY = 4.4e9


def get_coupled_chip() -> ChipConfig:
    """Gets a chip of transmons q0 and q1 and the coupler c between them, parked off its sweet spot."""
    return ChipConfig(
        transmons={
            "q0": Transmon(
                frequency=CONTROL_FREQUENCY,
                anharmonicity=-230e6,
                rabi_frequency=25e6,
                t1=60e-6,
                t2=50e-6,
            ),
            "q1": Transmon(
                frequency=TARGET_FREQUENCY,
                anharmonicity=-210e6,
                rabi_frequency=25e6,
                t1=60e-6,
                t2=50e-6,
            ),
        },
        resonators={
            name: Resonator(
                frequency=frequency,
                dispersive_shift=-1e6,
                bare_frequency=frequency + 2e6,
                critical_amplitude=0.5,
                internal_quality=1e6,
                coupling_quality=2e4,
            )
            for name, frequency in (("q0", CONTROL_RESONATOR), ("q1", TARGET_RESONATOR))
        },
        couplers={
            "c": Coupler(
                transmons=("q0", "q1"),
                max_frequency=7.0e9,
                asymmetry=0.05,
                anharmonicity=-80e6,
                couplings=(50e6, 50e6),
                t1=10e-6,
                t2=5e-6,
                flux_offset=0.25,
                flux_per_amplitude=0.25,
            )
        },
    )


def get_coupled_wiring(delay: int = 0) -> Wiring:
    """Gets the coupled chip's drive lines on the drive module's two outputs, its feedline on the
    readout module, and the coupler's flux line on the flux module's first output."""
    return Wiring(
        drives={
            "q0": Port(slot=DRIVE_SLOT, index=0),
            "q1": Port(slot=DRIVE_SLOT, index=1),
        },
        feedlines=(
            Feedline(
                transmons=("q0", "q1"),
                source=Port(slot=READOUT_SLOT, index=0),
                sink=Port(slot=READOUT_SLOT, index=0),
                delay=delay,
            ),
        ),
        fluxes={
            "c": FluxLine(
                port=Port(slot=FLUX_SLOT, index=0), mixer_frequency=MIXER_FREQUENCY
            )
        },
    )


def get_cz_envelope(
    amplitude: float = CZ_AMPLITUDE, duration: int = CZ_DURATION
) -> np.ndarray:
    """Gets the CZ's flux envelope at the chip: a square with sine-squared ramps, a sample a ns."""
    ramp = np.sin(np.pi / 2 * (np.arange(CZ_RAMP) + 0.5) / CZ_RAMP) ** 2
    envelope = np.full(duration, amplitude, dtype=complex)
    envelope[:CZ_RAMP] *= ramp
    envelope[-CZ_RAMP:] *= ramp[::-1]
    return envelope
