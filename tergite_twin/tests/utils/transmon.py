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
"""A one-transmon chip wired to a drive module and a readout module, and Q1 programs for it."""

import dataclasses

import numpy as np

from tergite_twin import TergiteTwin
from tergite_twin.chip import PhaseDirection, Resonator, Transmon, TwinChip
from tergite_twin.instruments import ModuleType, TwinCluster
from tergite_twin.sequencer import (
    AcquiredBins,
    ModuleSetup,
    SequencerSetup,
    parse_program,
)
from tergite_twin.wiring import Feedline, Port, Wiring

CLUSTER_NAME = "cluster"
DRIVE_SLOT = 1
READOUT_SLOT = 2
MODULES: dict[int, ModuleType] = {DRIVE_SLOT: "QCM_RF", READOUT_SLOT: "QRM_RF"}
# the sequencer that reads in every program here
READER = (CLUSTER_NAME, READOUT_SLOT, 0)
TRANSMON_FREQUENCY = 4.0e9
DRIVE_LO = 3.9e9
RESONATOR_FREQUENCY = 6.5e9
READOUT_LO = 6.55e9
# a pulse of this length, at full scale, turns the transmon half a turn
PI_LENGTH = 20
RABI_FREQUENCY = 1 / (2 * PI_LENGTH * 1e-9)
SHOT_PERIOD = 300_000
INTEGRATION = 1000


def get_chip(phase_direction: PhaseDirection = "behind") -> TwinChip:
    """Gets a chip of one transmon, q0, of the phase direction, and its resonator."""
    return TwinChip(
        transmons={
            "q0": Transmon(
                frequency=TRANSMON_FREQUENCY,
                anharmonicity=-200e6,
                rabi_frequency=RABI_FREQUENCY,
                t1=50e-6,
                t2=40e-6,
                phase_direction=phase_direction,
            )
        },
        resonators={
            "q0": Resonator(
                frequency=RESONATOR_FREQUENCY,
                dispersive_shift=-1e6,
                bare_frequency=RESONATOR_FREQUENCY + 2e6,
                critical_amplitude=0.5,
                internal_quality=1e6,
                coupling_quality=2e4,
            )
        },
    )


def get_wiring(noise: float = 0.0, delay: int = 0) -> Wiring:
    """Gets q0's drive line on the drive module and its feedline on the readout module."""
    return Wiring(
        drives={"q0": Port(component=CLUSTER_NAME, slot=DRIVE_SLOT, index=0)},
        feedlines=(
            Feedline(
                transmons=("q0",),
                source=Port(component=CLUSTER_NAME, slot=READOUT_SLOT, index=0),
                sink=Port(component=CLUSTER_NAME, slot=READOUT_SLOT, index=0),
                noise=noise,
                delay=delay,
            ),
        ),
    )


def get_twin(
    wiring: Wiring | None = None,
    seed: int | None = 0,
    phase_direction: PhaseDirection = "behind",
) -> TergiteTwin:
    """Gets a twin of the chip and a cluster of the drive and the readout module.

    Args:
        wiring: Their wiring; that of `get_wiring` if None.
        seed: The twin's seed.
        phase_direction: The transmon's, as `Transmon` takes it.

    Returns:
        The twin.
    """
    cluster = TwinCluster(get_chip(phase_direction), MODULES)
    return TergiteTwin({CLUSTER_NAME: cluster}, wiring or get_wiring(), seed=seed)


def run_modules(twin: TergiteTwin, modules: list[ModuleSetup]) -> AcquiredBins:
    """Runs modules of the cluster, and gets what the reading sequencer acquired."""
    return twin.run({CLUSTER_NAME: modules})[READER][0]


def get_modules(
    amplitude: float,
    shots: int = 1,
    drive_frequency: float = TRANSMON_FREQUENCY,
    readout_frequency: float = RESONATOR_FREQUENCY,
    bins: int = 1,
) -> list[ModuleSetup]:
    """Gets the two modules for shots of a square pulse on q0, then its readout.

    Args:
        amplitude: The pulse's amplitude, in full-scale units.
        shots: How many times the pulse and readout repeat.
        drive_frequency: The pulse's frequency, in Hz.
        readout_frequency: The readout tone's frequency, in Hz.
        bins: How many bins the shots acquire into, in turn.

    Returns:
        The drive module, then the readout module.
    """
    gain = round(amplitude * (2**15 - 1)) & 0xFFFF
    drive = parse_program(
        f"""
        move {shots},R0
        shot: wait_sync 4
         set_awg_gain {gain},{gain}
         play 0,1,{PI_LENGTH}
         wait {SHOT_PERIOD - PI_LENGTH}
         loop R0,@shot
        stop
        """
    )
    # shots with a bin each have no bin to start again from
    wrap = "" if bins >= shots else f"jlt R1,{bins},@next\n move 0,R1\n next: nop"
    readout = parse_program(
        f"""
        move {shots},R0
        move 0,R1
        shot: wait_sync 4
         wait {PI_LENGTH}
         set_awg_offs 8192,0
         upd_param 4
         acquire 0,R1,{INTEGRATION}
         set_awg_offs 0,0
         upd_param 4
         wait {SHOT_PERIOD - PI_LENGTH - INTEGRATION - 8}
         add R1,1,R1
         {wrap}
         loop R0,@shot
        stop
        """
    )
    drive_sequencer = SequencerSetup(
        index=0,
        program=drive,
        waveforms={0: np.ones(PI_LENGTH), 1: np.zeros(PI_LENGTH)},
        weights={},
        bin_counts={},
        nco_frequency=drive_frequency - DRIVE_LO,
        is_modulated=True,
        outputs=(0,),
    )
    readout_sequencer = SequencerSetup(
        index=0,
        program=readout,
        waveforms={},
        weights={},
        bin_counts={0: bins},
        nco_frequency=readout_frequency - READOUT_LO,
        is_modulated=True,
        is_demodulated=True,
        integration_length=INTEGRATION,
        outputs=(0,),
        inputs=(0,),
    )
    return [
        ModuleSetup(DRIVE_SLOT, (drive_sequencer,), output_frequencies={0: DRIVE_LO}),
        ModuleSetup(
            READOUT_SLOT,
            (readout_sequencer,),
            output_frequencies={0: READOUT_LO},
            input_frequencies={0: READOUT_LO},
        ),
    ]


def get_modules_of_two_loops(shots: int) -> list[ModuleSetup]:
    """Gets the modules for shots of a half pi pulse, then shots of a pi pulse from another
    sequencer, each read into a bin of its own.

    Args:
        shots: How many of each.

    Returns:
        The drive module, of two sequencers, then the readout module.
    """
    # shorter than the transmon's relaxation, so that shots start from what the last left
    period = SHOT_PERIOD // 10
    modules = get_modules(1.0)
    (pulse,), (reading,) = (module.sequencers for module in modules)
    play = f"set_awg_gain {{gain}},0\n play 0,1,{PI_LENGTH}\n wait {period - PI_LENGTH}"
    idle = f"wait {period}"
    readout = f"""
        wait {PI_LENGTH}
         set_awg_offs 8192,0
         upd_param 4
         acquire 0,R1,{INTEGRATION}
         add R1,1,R1
         set_awg_offs 0,0
         upd_param 4
         wait {period - PI_LENGTH - INTEGRATION - 8}"""
    first, second, read = (
        parse_program(
            f"""
            move 1,R3
            all: reset_ph
            upd_param 4
            move {shots},R0
            first: {bodies[0]}
             loop R0,@first
            move {shots},R0
            second: {bodies[1]}
             loop R0,@second
            loop R3,@all
            stop
            """
        )
        for bodies in (
            (play.format(gain=16384), idle),
            (idle, play.format(gain=32767)),
            (readout, readout),
        )
    )
    return [
        dataclasses.replace(
            modules[0],
            sequencers=(
                dataclasses.replace(pulse, program=first),
                dataclasses.replace(pulse, index=1, program=second),
            ),
        ),
        dataclasses.replace(
            modules[1],
            sequencers=(
                dataclasses.replace(reading, program=read, bin_counts={0: 2 * shots}),
            ),
        ),
    ]
