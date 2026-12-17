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

import dataclasses

import numpy as np

from tergite_twin import TergiteTwin
from tergite_twin.chip import Coupler, Resonator, Transmon, TwinChip
from tergite_twin.instruments import ModuleType, TwinCluster, TwinSpiRack
from tergite_twin.sequencer import parse_program
from tergite_twin.sequencer.setup import ModuleSetup
from tergite_twin.tests.utils.transmon import (
    CLUSTER_NAME,
    DRIVE_LO,
    DRIVE_SLOT,
    MODULES,
    READOUT_SLOT,
    SHOT_PERIOD,
    get_modules,
)
from tergite_twin.wiring import BiasLine, Feedline, FluxLine, Port, Wiring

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
COUPLED_MODULES: dict[int, ModuleType] = {**MODULES, FLUX_SLOT: "QCM_RF"}
RACK_NAME = "spi_rack"
BIAS = BiasLine(component=RACK_NAME, module=2, dac=1)
MIXER_FREQUENCY = 4.4e9
FLUX_LO = 4.65e9


def get_coupled_chip(
    bias: dict[str, float] | None = None, should_simulate_static_zz: bool = True
) -> TwinChip:
    """Gets a chip of transmons q0 and q1 and the coupler c between them, parked off its sweet spot.

    Args:
        bias: The coupler's `flux_offset` and `flux_per_current`, where they are not its own.
        should_simulate_static_zz: As `TwinChip` takes it.

    Returns:
        The chip.
    """
    bias = {"flux_offset": 0.25} | (bias or {})
    return TwinChip(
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
                flux_per_amplitude=0.25,
                **bias,
            )
        },
        should_simulate_static_zz=should_simulate_static_zz,
    )


def get_coupled_wiring(delay: int = 0) -> Wiring:
    """Gets the coupled chip's drive lines on the drive module's two outputs, its feedline on the
    readout module, the coupler's flux line on the flux module's first output, and its bias on an
    output of the SPI rack."""
    return Wiring(
        drives={
            "q0": Port(component=CLUSTER_NAME, slot=DRIVE_SLOT, index=0),
            "q1": Port(component=CLUSTER_NAME, slot=DRIVE_SLOT, index=1),
        },
        feedlines=(
            Feedline(
                transmons=("q0", "q1"),
                source=Port(component=CLUSTER_NAME, slot=READOUT_SLOT, index=0),
                sink=Port(component=CLUSTER_NAME, slot=READOUT_SLOT, index=0),
                delay=delay,
            ),
        ),
        fluxes={
            "c": FluxLine(
                port=Port(component=CLUSTER_NAME, slot=FLUX_SLOT, index=0),
                mixer_frequency=MIXER_FREQUENCY,
            )
        },
        biases={"c": BIAS},
    )


def get_coupled_twin(
    chip: TwinChip | None = None, delay: int = 0, seed: int | None = 0, **options: bool
) -> TergiteTwin:
    """Gets a twin of the coupled chip, or of one that is wired as it is, its cluster and SPI rack.

    Args:
        chip: The chip.
        delay: The feedline's time of flight, in ns.
        seed: The twin's seed.
        options: The rack's, as `TwinSpiRack` takes them.

    Returns:
        The twin.
    """
    chip = chip or get_coupled_chip()
    return TergiteTwin(
        {
            CLUSTER_NAME: TwinCluster(chip, COUPLED_MODULES),
            RACK_NAME: TwinSpiRack(chip, {BIAS.module: "S4g"}, **options),
        },
        get_coupled_wiring(delay),
        seed=seed,
    )


def get_cz_modules(shots: int) -> list[ModuleSetup]:
    """Gets the modules for shots of a pi pulse on each transmon, the CZ's flux pulse and the
    readout of q0, each shot into a bin of its own, and no phase reset between them.

    Args:
        shots: How many times they repeat.

    Returns:
        The drive, readout and flux modules.
    """
    modules = get_modules(
        1.0, shots, readout_frequency=CONTROL_RESONATOR, bins=shots + 1
    )
    drive, readout = modules
    (pi_pulse,), (reading,) = drive.sequencers, readout.sequencers
    flux = parse_program(
        f"""
        move {shots},R0
        shot: wait_sync 4
         wait {SHOT_PERIOD - CZ_DURATION - 100}
         set_awg_gain 32767,32767
         play 0,1,{CZ_DURATION}
         wait 100
         loop R0,@shot
        stop
        """
    )
    envelope = get_cz_envelope(2 * CZ_AMPLITUDE)
    sequencers = [
        dataclasses.replace(
            pi_pulse, index=index, nco_frequency=frequency - DRIVE_LO, outputs=(index,)
        )
        for index, frequency in enumerate((CONTROL_FREQUENCY, TARGET_FREQUENCY))
    ]
    flux_sequencer = dataclasses.replace(
        pi_pulse,
        program=flux,
        waveforms={0: envelope.real, 1: envelope.imag},
        nco_frequency=MIXER_FREQUENCY + CZ_FREQUENCY - FLUX_LO,
    )
    return [
        ModuleSetup(
            DRIVE_SLOT,
            tuple(sequencers),
            output_frequencies=dict.fromkeys((0, 1), DRIVE_LO),
        ),
        dataclasses.replace(readout, sequencers=(reading,)),
        ModuleSetup(FLUX_SLOT, (flux_sequencer,), output_frequencies={0: FLUX_LO}),
    ]


def get_cz_envelope(
    amplitude: float = CZ_AMPLITUDE, duration: int = CZ_DURATION
) -> np.ndarray:
    """Gets the CZ's flux envelope at the chip: a square with sine-squared ramps, a sample a ns."""
    ramp = np.sin(np.pi / 2 * (np.arange(CZ_RAMP) + 0.5) / CZ_RAMP) ** 2
    envelope = np.full(duration, amplitude, dtype=complex)
    envelope[:CZ_RAMP] *= ramp
    envelope[-CZ_RAMP:] *= ramp[::-1]
    return envelope
