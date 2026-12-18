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
"""A Rabi oscillation: qblox-scheduler compiles it, the twin plays it, and a fit finds the pi pulse."""

import json
from pathlib import Path

import numpy as np
from qblox_scheduler import QuantumDevice, Schedule
from qblox_scheduler.backends import SerialCompiler
from qblox_scheduler.device_under_test.transmon_element import BasicTransmonElement
from qblox_scheduler.instrument_coordinator.components.qblox import ClusterComponent
from qblox_scheduler.operations import Measure, Reset, SquarePulse
from scipy.optimize import curve_fit

from tergite_twin import TergiteTwin
from tergite_twin.chip import Resonator, Transmon, TwinChip
from tergite_twin.instruments import TwinCluster
from tergite_twin.wiring import Feedline, Port, Wiring

HARDWARE_CONFIG_FILE = Path(__file__).parent / "hardware_config.json"
PULSE_DURATION = 20e-9
SHOTS = 300


def main() -> None:
    """Sweeps the drive's amplitude and prints the one that turns the transmon half a turn."""
    cluster = TwinCluster(chip=get_chip(), modules={1: "QCM_RF", 2: "QRM_RF"})
    amplitudes = np.linspace(0.0, 1.0, 21)

    with TergiteTwin(components={"cluster": cluster}, wiring=get_wiring()):
        readings = run_schedule(cluster, get_device(), get_rabi(amplitudes))
    signal = abs(readings - readings[0])

    for amplitude, value in zip(amplitudes, signal, strict=True):
        print(f"{amplitude:.2f} {'#' * round(40 * value / signal.max())}")
    print(f"pi pulse at an amplitude of {fit_pi_amplitude(amplitudes, signal):.3f}")


def get_chip() -> TwinChip:
    """Gets a chip of one transmon, which a resonant drive of amplitude 1 turns at 40 MHz."""
    return TwinChip(
        transmons={
            "q0": Transmon(
                frequency=4.0e9,
                anharmonicity=-200e6,
                rabi_frequency=40e6,
                t1=50e-6,
                t2=40e-6,
            )
        },
        resonators={
            "q0": Resonator(
                frequency=6.5e9,
                dispersive_shift=-1e6,
                bare_frequency=6.502e9,
                critical_amplitude=0.5,
                internal_quality=1e6,
                coupling_quality=2e4,
            )
        },
        noise_seed=0,
    )


def get_wiring() -> Wiring:
    """Gets q0's drive line on module 1 and its feedline on module 2, 100 ns long."""
    readout = Port(component="cluster", slot=2, index=0)
    return Wiring(
        drives={"q0": Port(component="cluster", slot=1, index=0)},
        feedlines=(
            Feedline(
                transmons=("q0",), source=readout, sink=readout, delay=100, noise=1e-3
            ),
        ),
    )


def get_device() -> QuantumDevice:
    """Gets q0 as its calibration knows it, with the compiler's hardware configuration."""
    device = QuantumDevice("device")
    transmon = BasicTransmonElement("q0")
    device.add_element(transmon)
    transmon.clock_freqs.f01 = 4.0e9
    transmon.clock_freqs.readout = 6.5e9
    transmon.measure.acq_delay = 100e-9
    transmon.measure.pulse_amp = 0.05
    transmon.measure.pulse_duration = 1.2e-6
    transmon.measure.integration_time = 1e-6
    transmon.reset.duration = 250e-6
    device.hardware_config = json.loads(HARDWARE_CONFIG_FILE.read_text())
    return device


def get_rabi(amplitudes: np.ndarray) -> Schedule:
    """Gets a schedule that drives q0 at each amplitude, then reads it into the amplitude's bin."""
    schedule = Schedule("rabi", repetitions=SHOTS)
    for amplitude in amplitudes:
        schedule.add(Reset("q0"))
        schedule.add(
            SquarePulse(
                amplitude=amplitude,
                duration=PULSE_DURATION,
                port="q0:mw",
                clock="q0.01",
            )
        )
        schedule.add(Measure("q0"))
    return schedule


def run_schedule(
    cluster: TwinCluster, device: QuantumDevice, schedule: Schedule
) -> np.ndarray:
    """Compiles a schedule and runs it on the cluster, as on a real one.

    Args:
        cluster: The cluster.
        device: The device to compile for.
        schedule: The schedule, of one acquisition channel.

    Returns:
        A complex value per acquisition bin, averaged over the shots.
    """
    compiled = SerialCompiler("compiler").compile(
        schedule, config=device.generate_compilation_config()
    )
    component = ClusterComponent(cluster)
    component.prepare(compiled.compiled_instructions[cluster.name])
    component.start()
    component.wait_done()
    return component.retrieve_acquisition()[0].values


def fit_pi_amplitude(amplitudes: np.ndarray, signal: np.ndarray) -> float:
    """Fits the oscillation and gets the amplitude of its first peak."""
    guess = amplitudes[np.argmax(signal)]
    (pi_amplitude, _), _ = curve_fit(
        lambda amplitude, pi, height: (
            height * np.sin(np.pi * amplitude / (2 * pi)) ** 2
        ),
        amplitudes,
        signal,
        p0=(guess, signal.max()),
    )
    return float(pi_amplitude)


if __name__ == "__main__":
    main()
