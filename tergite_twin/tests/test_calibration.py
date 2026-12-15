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
"""A chip calibrated from rough guesses, then entangled, through compiled schedules alone.

Every value is measured as a lab measures it, on schedules quantify-scheduler compiles and the
qcodes driver uploads, and checked against the chip's true one, which only the twin knows.
"""

from typing import NamedTuple

import numpy as np
import pytest
from qcodes import Instrument
from quantify_scheduler import QuantumDevice, Schedule
from quantify_scheduler.enums import BinMode
from quantify_scheduler.operations import (
    X90,
    IdlePulse,
    Measure,
    NumericalPulse,
    Operation,
    Reset,
    Rxy,
    SetClockFrequency,
    ShiftClockPhase,
    SquarePulse,
    X,
)
from quantify_scheduler.operations.pulse_factories import rxy_drag_pulse
from quantify_scheduler.resources import ClockResource
from quantify_scheduler.waveforms import drag
from scipy.optimize import curve_fit

from tergite_twin.instruments import TwinCluster
from tergite_twin.tests.utils.cz import CZ_FREQUENCY, MIXER_FREQUENCY, get_cz_envelope
from tergite_twin.tests.utils.lab import (
    RABI_FREQUENCY,
    RESONATOR_FREQUENCY,
    TRANSMON_FREQUENCY,
    get_chip,
)
from tergite_twin.tests.utils.scheduler import (
    acquire_channels,
    get_cluster,
    get_coupled_cluster,
    get_coupled_device,
    get_device,
    run_schedule,
)

# the real part of the flux pulse's tone alone drives the coupler, so it is played at twice its amplitude
CZ_PULSE = np.append(2 * get_cz_envelope().real, 0.0)
# quantify's DRAG pulse is cut this many standard deviations from its middle
DRAG_SIGMAS = 4
PAIR = ("q0", "q1")
# the drive LO above the qubit, as the simulated devices of tergite-backend have it
LO_OFFSET = 100e6
PULSE_LENGTH = 80e-9

pytestmark = pytest.mark.slow


class Discriminator(NamedTuple):
    """The mean readings of a transmon in |0> and in |1>."""

    ground: complex
    excited: complex

    def get_populations(self, readings: np.ndarray) -> np.ndarray:
        """Gets how far each reading is from |0>'s towards |1>'s, from 0 to 1."""
        span = self.excited - self.ground
        return np.real((readings - self.ground) * np.conj(span)) / abs(span) ** 2


@pytest.fixture(autouse=True)
def run_in_a_temporary_directory(tmp_path, monkeypatch):
    """The driver's assembler writes into the working directory"""
    monkeypatch.chdir(tmp_path)
    yield
    Instrument.close_all()


def test_a_transmon_is_calibrated_from_rough_guesses():
    cluster, device = get_cluster(), get_device()
    q0 = device.get_element("q0")
    q0.clock_freqs.readout(RESONATOR_FREQUENCY + 1.3e6)
    q0.clock_freqs.f01(TRANSMON_FREQUENCY - 7e6)
    q0.rxy.duration(PULSE_LENGTH)

    q0.clock_freqs.readout(find_resonator(cluster, device))
    assert q0.clock_freqs.readout() == pytest.approx(RESONATOR_FREQUENCY, abs=1e5)

    q0.clock_freqs.f01(find_transmon(cluster, device))
    assert q0.clock_freqs.f01() == pytest.approx(TRANSMON_FREQUENCY, abs=1e6)

    q0.rxy.amp180(find_pi_amplitude(cluster, device))
    assert q0.rxy.amp180() == pytest.approx(get_true_pi_amplitude(), rel=0.03)

    q0.clock_freqs.f01(refine_transmon(cluster, device))
    assert q0.clock_freqs.f01() == pytest.approx(TRANSMON_FREQUENCY, abs=2e4)

    true_t1 = get_chip().transmons["q0"].t1
    assert find_t1(cluster, device) == pytest.approx(true_t1, rel=0.2)


def find_resonator(cluster: TwinCluster, device: QuantumDevice) -> float:
    """Finds the dip of q0's resonator around its device's readout frequency."""
    frequencies = device.get_element("q0").clock_freqs.readout() + np.linspace(
        -3e6, 3e6, 121
    )
    schedule = Schedule("resonator_spectroscopy", repetitions=4)
    for index, frequency in enumerate(frequencies):
        schedule.add(Reset("q0"))
        schedule.add(SetClockFrequency(clock="q0.ro", clock_freq_new=frequency))
        schedule.add(Measure("q0", acq_index=index))
    readings = run_schedule(cluster, device, schedule)
    return frequencies[np.argmin(abs(readings))]


def find_transmon(cluster: TwinCluster, device: QuantumDevice) -> float:
    """Finds q0's transition around its device's f01, with a weak pulse longer than a pi pulse."""
    frequencies = device.get_element("q0").clock_freqs.f01() + np.linspace(
        -15e6, 15e6, 61
    )
    schedule = Schedule("qubit_spectroscopy", repetitions=100)
    for index, frequency in enumerate(frequencies):
        schedule.add(Reset("q0"))
        schedule.add(SetClockFrequency(clock="q0.01", clock_freq_new=frequency))
        schedule.add(
            SquarePulse(amp=0.02, duration=1e-6, port="q0:mw", clock="q0.01"),
        )
        schedule.add(Measure("q0", acq_index=index))
    readings = run_schedule(cluster, device, schedule)
    return frequencies[np.argmax(abs(readings - np.median(readings)))]


def find_pi_amplitude(cluster: TwinCluster, device: QuantumDevice) -> float:
    """Finds the amplitude of q0's DRAG pulse at which its Rabi oscillation first peaks."""
    amplitudes = np.linspace(0.0, 1.0, 31)
    schedule = Schedule("rabi", repetitions=200)
    for index, amplitude in enumerate(amplitudes):
        schedule.add(Reset("q0"))
        schedule.add(
            rxy_drag_pulse(
                amp180=amplitude,
                motzoi=0.0,
                theta=180,
                phi=0,
                port="q0:mw",
                duration=PULSE_LENGTH,
                clock="q0.01",
            )
        )
        schedule.add(Measure("q0", acq_index=index))
    signal = get_signal(run_schedule(cluster, device, schedule))
    first_peak = amplitudes[np.argmax(signal > 0.8 * signal.max())]
    (pi_amplitude, _, _), _ = curve_fit(
        lambda amplitude, pi, height, floor: (
            floor + height * np.sin(np.pi * amplitude / (2 * pi)) ** 2
        ),
        amplitudes,
        signal,
        p0=(first_peak, signal.max(), 0.0),
    )
    return pi_amplitude


def refine_transmon(cluster: TwinCluster, device: QuantumDevice) -> float:
    """Finds q0's transition by the Ramsey fringes of a detuning its second pulse's phase adds."""
    detuning = 1.5e6
    delays = np.arange(1, 61) * 40e-9
    schedule = Schedule("ramsey", repetitions=200)
    for index, delay in enumerate(delays):
        # the precession lasts from the middle of one pulse to that of the other
        phase = 360 * detuning * (delay + PULSE_LENGTH)
        schedule.add(Reset("q0"))
        schedule.add(X90("q0"))
        schedule.add(IdlePulse(delay))
        schedule.add(Rxy(theta=90, phi=phase % 360, qubit="q0"))
        schedule.add(Measure("q0", acq_index=index))
    signal = get_signal(run_schedule(cluster, device, schedule))
    spectrum = abs(np.fft.rfft(signal - signal.mean(), n=1024))
    guess = np.fft.rfftfreq(1024, delays[1] - delays[0])[np.argmax(spectrum)]
    (fringe, *_), _ = curve_fit(
        lambda time, frequency, height, phase, floor: (
            floor + height * np.cos(2 * np.pi * frequency * time + phase)
        ),
        delays,
        signal,
        p0=(guess, np.ptp(signal) / 2, 0.0, signal.mean()),
    )
    return device.get_element("q0").clock_freqs.f01() + detuning - fringe


def find_t1(cluster: TwinCluster, device: QuantumDevice) -> float:
    """Finds how long q0 stays in |1>, by the decay of its reading after a pi pulse."""
    delays = np.linspace(0.0, 160e-6, 17)
    schedule = Schedule("t1", repetitions=400)
    for index, delay in enumerate(delays):
        schedule.add(Reset("q0"))
        schedule.add(X("q0"))
        schedule.add(IdlePulse(4e-9 + delay))
        schedule.add(Measure("q0", acq_index=index))
    signal = get_signal(run_schedule(cluster, device, schedule))
    (t1, _, _), _ = curve_fit(
        lambda time, t1, height, floor: floor + height * np.exp(-time / t1),
        delays,
        signal,
        p0=(40e-6, np.ptp(signal), signal[-1]),
    )
    return t1


def test_a_calibrated_pair_makes_a_bell_state():
    """H on both, the CZ and the local phases its calibration finds, then H on q1, whose parity
    turns with both qubits' phases as an ideal Bell state's: a virtual Z of the wrong sign, or a
    local phase left in, moves it"""
    cluster, device = get_coupled_cluster(), get_coupled_device(LO_OFFSET)
    for name in PAIR:
        transmon = device.get_element(name)
        transmon.rxy.duration(PULSE_LENGTH)
        transmon.rxy.amp180(get_true_pi_amplitude())
    discriminators = find_discriminators(cluster, device)
    phases = {
        "q0": find_local_phase(cluster, device, discriminators, "q0"),
        "q1": find_local_phase(cluster, device, discriminators, "q1"),
    }

    bases = (None, *np.arange(0.0, 180.0, 30.0))
    parities = measure_bell_parities(cluster, device, discriminators, phases, bases)

    assert parities == pytest.approx([get_bell_parity(b) for b in bases], abs=0.25)


def find_discriminators(
    cluster: TwinCluster, device: QuantumDevice
) -> dict[str, Discriminator]:
    """Finds where each of the pair reads in |0> and in |1>."""
    schedule = Schedule("discriminators", repetitions=100)
    for index, gates in enumerate(((), (X("q0"), X("q1")))):
        schedule.add(Reset(*PAIR))
        for gate in gates:
            schedule.add(gate)
        add_pair_measurement(schedule, index)
    readings = acquire_channels(cluster, device, schedule)
    return {
        name: Discriminator(*readings[channel]) for channel, name in enumerate(PAIR)
    }


def find_local_phase(
    cluster: TwinCluster,
    device: QuantumDevice,
    discriminators: dict[str, Discriminator],
    name: str,
) -> float:
    """Finds the phase shift that undoes what the CZ adds to one of the pair, the other in |0>.

    It is measured as tergite-tuner's `cz_local_phases` does: the phase of a Ramsey's fringe over
    its second pulse's phase, with the CZ between the pulses less that with an idle as long.
    """
    angles = np.linspace(0.0, 360.0, 8, endpoint=False)
    schedule = get_pair_schedule("local_phases", shots=200)
    for index, (is_gate_on, angle) in enumerate(
        (is_gate_on, angle) for is_gate_on in (True, False) for angle in angles
    ):
        schedule.add(Reset(*PAIR))
        schedule.add(X90(name))
        schedule.add(
            get_cz_pulse() if is_gate_on else IdlePulse((len(CZ_PULSE) + 3) // 4 * 4e-9)
        )
        schedule.add(Rxy(theta=90, phi=angle, qubit=name))
        add_pair_measurement(schedule, index)
    readings = acquire_channels(cluster, device, schedule)[PAIR.index(name)]
    populations = discriminators[name].get_populations(readings)
    with_gate, without_gate = (
        np.angle(np.sum(part * np.exp(-1j * np.radians(angles))))
        for part in np.split(populations, 2)
    )
    return float(np.degrees(with_gate - without_gate))


def measure_bell_parities(
    cluster: TwinCluster,
    device: QuantumDevice,
    discriminators: dict[str, Discriminator],
    phases: dict[str, float],
    bases: tuple[float | None, ...],
) -> np.ndarray:
    """Measures the pair's parity, shot by shot, in the state the Bell circuit leaves.

    Args:
        cluster: The twin cluster.
        device: The pair's device.
        discriminators: Where each of the pair reads in |0> and in |1>.
        phases: Each one's phase shift after the CZ, in degrees.
        bases: The phase, in degrees, of the quarter turn on both before each reading; None
            for no turn.

    Returns:
        Each basis' parity, from -1 to 1.
    """
    schedule = get_pair_schedule("bell", shots=200)
    for index, basis in enumerate(bases):
        schedule.add(Reset(*PAIR))
        for gate in (Rxy(90, 90, "q0"), Rxy(90, 90, "q1"), get_cz_pulse()):
            schedule.add(gate)
        for name in PAIR:
            schedule.add(ShiftClockPhase(phases[name] % 360, clock=f"{name}.01"))
        schedule.add(Rxy(-90, 90, "q1"))
        if basis is not None:
            schedule.add(Rxy(90, basis, "q0"))
            schedule.add(Rxy(90, basis, "q1"))
        for name in PAIR:
            schedule.add(ShiftClockPhase(-phases[name] % 360, clock=f"{name}.01"))
        add_pair_measurement(schedule, index, BinMode.APPEND)
    readings = acquire_channels(cluster, device, schedule)
    signs = [
        np.where(discriminators[name].get_populations(readings[channel]) > 0.5, -1, 1)
        for channel, name in enumerate(PAIR)
    ]
    return np.mean(signs[0] * signs[1], axis=0)


def get_bell_parity(basis: float | None) -> float:
    """Gets the parity of the circuit of `measure_bell_parities` on ideal qubits."""
    half = get_rotation(90, 90)
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    state = np.diag([1, 1, 1, -1]) @ np.kron(half, half) @ state
    state = np.kron(np.eye(2), get_rotation(-90, 90)) @ state
    if basis is not None:
        turn = get_rotation(90, basis)
        state = np.kron(turn, turn) @ state
    return float(abs(state) ** 2 @ [1, -1, -1, 1])


def get_rotation(theta: float, phi: float) -> np.ndarray:
    """Gets the matrix of quantify's `Rxy`, its angles in degrees."""
    half, axis = np.radians(theta) / 2, np.radians(phi)
    off_diagonal = -1j * np.sin(half)
    return np.array(
        [
            [np.cos(half), off_diagonal * np.exp(-1j * axis)],
            [off_diagonal * np.exp(1j * axis), np.cos(half)],
        ]
    )


def get_pair_schedule(name: str, shots: int) -> Schedule:
    """Gets an empty schedule with the CZ's clock."""
    schedule = Schedule(name, repetitions=shots)
    schedule.add_resource(ClockResource("c.cz", MIXER_FREQUENCY - CZ_FREQUENCY))
    return schedule


def get_cz_pulse() -> Operation:
    """Gets the CZ's flux pulse."""
    return NumericalPulse(
        samples=CZ_PULSE,
        t_samples=np.arange(len(CZ_PULSE)) * 1e-9,
        port="c:fl",
        clock="c.cz",
    )


def add_pair_measurement(
    schedule: Schedule, index: int, bin_mode: BinMode = BinMode.AVERAGE
) -> None:
    """Reads both of the pair at once, each into its own acquisition channel."""
    previous = schedule.add(IdlePulse(4e-9))
    for channel, name in enumerate(PAIR):
        schedule.add(
            Measure(name, acq_channel=channel, acq_index=index, bin_mode=bin_mode),
            ref_op=previous,
        )


def get_true_pi_amplitude() -> float:
    """Gets the amplitude at which the area of quantify's DRAG pulse turns q0 half a turn."""
    times = np.arange(0, PULSE_LENGTH, 1e-9)
    envelope = drag(
        times, G_amp=1.0, D_amp=0.0, duration=PULSE_LENGTH, nr_sigma=DRAG_SIGMAS
    ).real
    return 1 / (2 * RABI_FREQUENCY * envelope.sum() * 1e-9)


def get_signal(readings: np.ndarray) -> np.ndarray:
    """Gets each reading's place along the line the readings vary on most, the first below the rest."""
    centred = readings - readings.mean()
    axis = np.exp(0.5j * np.angle(np.sum(centred**2)))
    signal = np.real(centred * np.conj(axis))
    signal *= -np.sign(signal[0])
    return signal - signal[0]
