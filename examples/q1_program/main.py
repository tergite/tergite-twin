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
"""Resonator spectroscopy from a hand-written Q1 program, on the qcodes driver alone.

Nothing here needs a compiler: whatever talks to a `qblox_instruments.Cluster` can talk to the twin.
"""

import numpy as np

from tergite_twin import TergiteTwin
from tergite_twin.chip import ChipConfig, Resonator, Transmon
from tergite_twin.instruments import ClusterConfig, TwinCluster
from tergite_twin.wiring import Feedline, Port, Wiring

READOUT_SLOT = 2
LO_FREQUENCY = 6.4e9
RESONATOR_FREQUENCY = 6.5e9
POINTS = 41
SPAN = 2e6
# how long each acquisition integrates, in ns
INTEGRATION = 1000
# a Q1 program gives the NCO's frequency in quarters of a hertz
STEPS_PER_HERTZ = 4


def main() -> None:
    """Sweeps the readout tone over the resonator and prints where its dip is."""
    twin = TergiteTwin(
        chip=get_chip(),
        cluster=ClusterConfig(modules={READOUT_SLOT: "QRM_RF"}),
        wiring=get_wiring(),
        seed=0,
    )
    cluster = twin.connect_cluster()
    frequencies = RESONATOR_FREQUENCY + np.linspace(-SPAN / 2, SPAN / 2, POINTS)

    transmission = measure_transmission(cluster, frequencies)

    dip = frequencies[np.argmin(abs(transmission))]
    print(f"resonator found at {dip / 1e9:.5f} GHz")
    cluster.close()


def get_chip() -> ChipConfig:
    """Gets a chip of one transmon and its resonator."""
    return ChipConfig(
        transmons={
            "q0": Transmon(
                frequency=4.0e9,
                anharmonicity=-200e6,
                rabi_frequency=25e6,
                t1=50e-6,
                t2=40e-6,
            )
        },
        resonators={
            "q0": Resonator(
                frequency=RESONATOR_FREQUENCY,
                dispersive_shift=-1e6,
                bare_frequency=6.502e9,
                critical_amplitude=0.5,
                internal_quality=1e6,
                coupling_quality=2e4,
            )
        },
    )


def get_wiring() -> Wiring:
    """Gets the readout module's output and input on the chip's feedline; nothing drives q0."""
    port = Port(slot=READOUT_SLOT, index=0)
    return Wiring(
        drives={},
        feedlines=(Feedline(transmons=("q0",), source=port, sink=port, noise=1e-4),),
    )


def measure_transmission(cluster: TwinCluster, frequencies: np.ndarray) -> np.ndarray:
    """Measures the feedline's transmission at each frequency, as a driver's user would.

    Args:
        cluster: The cluster.
        frequencies: The readout tone's frequencies, in Hz, evenly spaced.

    Returns:
        A complex value per frequency.
    """
    module = cluster.modules[READOUT_SLOT - 1]
    module.out0_in0_lo_freq(LO_FREQUENCY)
    module.disconnect_outputs()
    module.disconnect_inputs()
    sequencer = module.sequencer0
    sequencer.connect_sequencer("io0")
    sequencer.mod_en_awg(True)
    sequencer.demod_en_acq(True)
    sequencer.integration_length_acq(INTEGRATION)
    sequencer.sequence(
        {
            "waveforms": {},
            "weights": {},
            "acquisitions": {
                "dip": {"num_bins": len(frequencies), "index": 0},
            },
            "program": get_sweep_program(frequencies - LO_FREQUENCY),
        }
    )
    module.arm_sequencer(0)
    module.start_sequencer(0)
    module.get_acquisition_status(0, timeout=1)
    bins = module.get_acquisitions(0)["dip"]["acquisition"]["bins"]["integration"]
    return (np.array(bins["path0"]) + 1j * np.array(bins["path1"])) / INTEGRATION


def get_sweep_program(frequencies: np.ndarray) -> str:
    """Gets a Q1 program that plays a tone at each NCO frequency and acquires it into its own bin."""
    start, second = (round(f * STEPS_PER_HERTZ) for f in frequencies[:2])
    return f"""
          move {start}, R0
          move 0, R1
          wait_sync 4
    sweep: set_freq R0
          set_awg_offs 1024, 0
          upd_param 200
          acquire 0, R1, {INTEGRATION}
          set_awg_offs 0, 0
          upd_param 1000
          add R0, {second - start}, R0
          add R1, 1, R1
          nop
          jlt R1, {len(frequencies)}, @sweep
          stop
    """


if __name__ == "__main__":
    main()
