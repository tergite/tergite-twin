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
"""A lab's calibration of the coupled chip, from rough guesses to its CZ, on compiled schedules alone.

Each function measures one thing on the twin cluster with the settings its bench holds so far, as a
lab does; none reads the chip's true parameters.
"""

from dataclasses import dataclass, field
from itertools import product
from typing import NamedTuple

import numpy as np
from qblox_instruments.qcodes_drivers.spi_rack_modules import S4gDacChannel
from scipy.optimize import curve_fit

from tergite_twin import TergiteTwin
from tergite_twin.instruments import TwinCluster
from tergite_twin.tests.utils.compiler import (
    X90,
    ClockResource,
    IdlePulse,
    Measure,
    NumericalPulse,
    QuantumDevice,
    Reset,
    Rxy,
    Schedule,
    SetClockFrequency,
    ShiftClockPhase,
    SquarePulse,
    X,
    get_parameter,
    measure_each_shot,
    rxy_drag_pulse,
)
from tergite_twin.tests.utils.cz import CZ_AMPLITUDE, MIXER_FREQUENCY, get_cz_envelope
from tergite_twin.tests.utils.scheduler import acquire_channels, run_schedule

PAIR = ("q0", "q1")
CONTROL, TARGET = PAIR
# the push on the control changes sign by more than this, in Hz, across a crossing only
CROSSING_JUMP = 20e6
# the Ramsey fringes' detuning, through the second pulse's phase
RAMSEY_DETUNING = 1.5e6
# how far either side of the CZ's frequency its conditional phase is measured, in Hz
CZ_STEP = 0.4e6


class Discriminator(NamedTuple):
    """The mean readings of a transmon in |0> and in |1>."""

    ground: complex
    excited: complex

    def get_populations(self, readings: np.ndarray) -> np.ndarray:
        """Gets how far each reading is from |0>'s towards |1>'s, from 0 to 1."""
        span = self.excited - self.ground
        return np.real((readings - self.ground) * np.conj(span)) / abs(span) ** 2


class CzPulse(NamedTuple):
    """The CZ's flux pulse: its frequency at the chip, in Hz, and its duration, in ns."""

    frequency: float
    duration: int


@dataclass
class Bench:
    """A chip behind its twin cluster, and what its calibration has found.

    Attributes:
        twin: The twin, for the coupler's bias current, which no cluster sets.
        cluster: The twin cluster of the twin.
        device: The device, with each transmon's frequencies, pulses and readout.
        discriminators: Where each transmon reads in |0> and in |1>.
        cz: The CZ's flux pulse.
        local_phases: The phase shift, in degrees, each transmon takes after the CZ.
    """

    twin: TergiteTwin
    cluster: TwinCluster
    device: QuantumDevice
    discriminators: dict[str, Discriminator] = field(default_factory=dict)
    cz: CzPulse | None = None
    local_phases: dict[str, float] = field(default_factory=dict)


def find_resonator(bench: Bench, name: str) -> float:
    """Finds the dip of a transmon's resonator around its device's readout frequency."""
    guess = get_parameter(bench.device.get_element(name), "clock_freqs.readout")
    frequencies = guess + np.linspace(-3e6, 3e6, 121)
    schedule = Schedule("resonator_spectroscopy", repetitions=4)
    for index, frequency in enumerate(frequencies):
        schedule.add(Reset(name))
        schedule.add(SetClockFrequency(f"{name}.ro", frequency))
        schedule.add(Measure(name, acq_index=index))
    readings = run_schedule(bench.cluster, bench.device, schedule)
    return frequencies[np.argmin(abs(readings))]


def find_resonator_crossing(
    bench: Bench, name: str, dac: S4gDacChannel, currents: np.ndarray
) -> float:
    """Finds the coupler's bias current at which it crosses a transmon's resonator.

    The coupler pushes the dip up from below it and down from above it, so the dip jumps down
    between the two currents on either side of the crossing.

    Args:
        bench: The bench.
        name: The transmon.
        dac: The output of the SPI rack that biases the coupler.
        currents: The currents to look at, in amperes, rising.

    Returns:
        The current, in amperes.
    """
    dips = []
    for current in currents:
        dac.current(current)
        dips.append(find_resonator(bench, name))
    index = np.argmin(np.diff(dips))
    return float(np.mean(currents[index : index + 2]))


def find_crossings(bench: Bench, currents: np.ndarray) -> np.ndarray:
    """Finds the coupler's bias currents at which it crosses the control.

    The coupler pushes the control down from above it and up from below it, by the square of their
    coupling over their detuning when far, so the inverse of the push passes through zero at a
    crossing.
    """
    guess = get_parameter(bench.device.get_element(CONTROL), "clock_freqs.f01")
    pushes = []
    for current in currents:
        bench.twin.set_current("c", current)
        pushes.append(find_transmon(bench, CONTROL, 60e6, amplitude=0.2) - guess)
    inverses = 1 / np.array(pushes)
    crossings = []
    for index in np.flatnonzero(abs(np.diff(pushes)) > CROSSING_JUMP):
        before, after = inverses[index : index + 2]
        if before * after > 0:
            continue
        step = currents[index + 1] - currents[index]
        crossings.append(currents[index] + step * before / (before - after))
    return np.array(crossings)


def find_transmon(
    bench: Bench, name: str, width: float, amplitude: float = 0.02
) -> float:
    """Finds a transmon's transition around its device's f01, with a pulse of half a turn.

    Args:
        bench: The bench.
        name: The transmon.
        width: How far either side of f01 to look, in Hz.
        amplitude: The pulse's; the stronger and so the shorter it is, the broader the peak.

    Returns:
        The frequency, in Hz.
    """
    frequencies = get_parameter(bench.device.get_element(name), "clock_freqs.f01")
    frequencies += np.linspace(-width, width, 61)
    schedule = Schedule("qubit_spectroscopy", repetitions=100)
    for index, frequency in enumerate(frequencies):
        schedule.add(Reset(name))
        schedule.add(SetClockFrequency(f"{name}.01", frequency))
        schedule.add(
            SquarePulse(
                amplitude,
                duration=round(20 / amplitude) * 1e-9,
                port=f"{name}:mw",
                clock=f"{name}.01",
            )
        )
        schedule.add(Measure(name, acq_index=index))
    readings = run_schedule(bench.cluster, bench.device, schedule)
    heights = abs(readings - np.median(readings))
    is_peak = heights > heights.max() / 2
    return float(np.average(frequencies[is_peak], weights=heights[is_peak]))


def find_pi_amplitude(bench: Bench, name: str) -> float:
    """Finds the amplitude of a transmon's DRAG pulse at which its Rabi oscillation first peaks."""
    amplitudes = np.linspace(0.0, 1.0, 31)
    schedule = Schedule("rabi", repetitions=200)
    for index, amplitude in enumerate(amplitudes):
        schedule.add(Reset(name))
        schedule.add(
            rxy_drag_pulse(
                amplitude,
                0.0,
                theta=180,
                phi=0,
                port=f"{name}:mw",
                duration=get_parameter(bench.device.get_element(name), "rxy.duration"),
                clock=f"{name}.01",
            )
        )
        schedule.add(Measure(name, acq_index=index))
    signal = get_signal(run_schedule(bench.cluster, bench.device, schedule))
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


def refine_transmon(bench: Bench, name: str) -> float:
    """Finds a transmon's transition by the Ramsey fringes of a detuning its second pulse's phase adds."""
    transmon = bench.device.get_element(name)
    delays = np.arange(1, 61) * 40e-9
    schedule = Schedule("ramsey", repetitions=200)
    for index, delay in enumerate(delays):
        # the precession lasts from the middle of one pulse to that of the other
        phase = (
            360 * RAMSEY_DETUNING * (delay + get_parameter(transmon, "rxy.duration"))
        )
        schedule.add(Reset(name))
        schedule.add(X90(name))
        schedule.add(IdlePulse(delay))
        schedule.add(Rxy(theta=90, phi=phase % 360, qubit=name))
        schedule.add(Measure(name, acq_index=index))
    signal = get_signal(run_schedule(bench.cluster, bench.device, schedule))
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
    return get_parameter(transmon, "clock_freqs.f01") + RAMSEY_DETUNING - fringe


def find_t1(bench: Bench, name: str) -> float:
    """Finds how long a transmon stays in |1>, by the decay of its reading after a pi pulse."""
    delays = np.linspace(0.0, 160e-6, 17)
    schedule = Schedule("t1", repetitions=400)
    for index, delay in enumerate(delays):
        schedule.add(Reset(name))
        schedule.add(X(name))
        schedule.add(IdlePulse(4e-9 + delay))
        schedule.add(Measure(name, acq_index=index))
    signal = get_signal(run_schedule(bench.cluster, bench.device, schedule))
    (t1, _, _), _ = curve_fit(
        lambda time, t1, height, floor: floor + height * np.exp(-time / t1),
        delays,
        signal,
        p0=(40e-6, np.ptp(signal), signal[-1]),
    )
    return t1


def find_discriminators(bench: Bench) -> dict[str, Discriminator]:
    """Finds where each of the pair reads in |0> and in |1>."""
    schedule = Schedule("discriminators", repetitions=100)
    for index, gates in enumerate(((), (X(CONTROL), X(TARGET)))):
        schedule.add(Reset(*PAIR))
        for gate in gates:
            schedule.add(gate)
        add_pair_measurement(schedule, index)
    readings = acquire_channels(bench.cluster, bench.device, schedule)
    return {
        name: Discriminator(*readings[channel]) for channel, name in enumerate(PAIR)
    }


def find_cz_pulse(bench: Bench, guess: float) -> CzPulse:
    """Finds the flux pulse that takes |11> through |20> and back once, by its chevron.

    Args:
        bench: The bench.
        guess: The pulse's frequency to look around, in Hz.

    Returns:
        The frequency the exchange is complete at, and the duration of one full cycle there.
    """
    pulses = [
        CzPulse(frequency, duration)
        for frequency in guess + np.linspace(-4e6, 4e6, 9)
        for duration in range(80, 561, 80)
    ]
    schedule = get_pair_schedule("cz_chevron", shots=100)
    for index, pulse in enumerate(pulses):
        schedule.add(Reset(*PAIR))
        schedule.add(X(CONTROL))
        schedule.add(X(TARGET))
        add_cz_pulse(schedule, pulse)
        add_pair_measurement(schedule, index)
    populations = get_populations(bench, schedule)[TARGET]

    frequencies, durations = np.array(pulses, dtype=float).T
    resonance, coupling, dead_time = fit_chevron(
        frequencies, durations * 1e-9, populations
    )
    duration = 4 * round((1 / coupling + dead_time) * 1e9 / 4)
    return CzPulse(resonance, duration)


def fit_chevron(
    frequencies: np.ndarray, durations: np.ndarray, populations: np.ndarray
) -> tuple[float, float, float]:
    """Fits a chevron's resonance and coupling, in Hz, and the time its ramps lose, in seconds."""

    def get_chevron(points, resonance, coupling, dead_time, height, floor):
        rate = np.hypot(coupling, points[0] - resonance)
        cycles = np.sin(np.pi * rate * (points[1] - dead_time)) ** 2
        return floor - height * (coupling / rate) ** 2 * cycles

    points = np.array([frequencies, durations])
    # from the best of a grid, as a fit from one guess can settle on another number of cycles
    guess = min(
        product(np.unique(frequencies), np.linspace(1e6, 6e6, 21), (0.0,), (1,), (1,)),
        key=lambda guess: np.sum((get_chevron(points, *guess) - populations) ** 2),
    )
    (resonance, coupling, dead_time, *_), _ = curve_fit(
        get_chevron,
        points,
        populations,
        p0=guess,
        x_scale=(1e6, 1e6, 1e-8, 1, 1),
        method="trf",
    )
    return float(resonance), float(abs(coupling)), float(dead_time)


def refine_cz_pulse(bench: Bench) -> CzPulse:
    """Finds the frequency near the CZ's at which it turns the target by 180 degrees more with
    the control in |1>, along a straight line through the turns either side."""
    pulse = bench.cz
    frequencies = pulse.frequency + np.array([-CZ_STEP, 0.0, CZ_STEP])
    phases = []
    for frequency in frequencies:
        bench.cz = pulse._replace(frequency=frequency)
        phases.append(measure_conditional_phase(bench))
    bench.cz = pulse
    slope, intercept = np.polyfit(frequencies - pulse.frequency, phases, 1)
    return pulse._replace(frequency=pulse.frequency + (180 - intercept) / slope)


def measure_conditional_phase(bench: Bench) -> float:
    """Measures how much more the CZ turns the target, in degrees, with the control in |1>."""
    phases = [
        measure_phase(bench, TARGET, is_gate_on=True, is_other_excited=is_other_excited)
        for is_other_excited in (True, False)
    ]
    return (phases[0] - phases[1]) % 360


def find_local_phase(bench: Bench, name: str) -> float:
    """Finds the phase shift that undoes what the CZ adds to one of the pair, the other in |0>.

    It is measured as tergite-tuner's `cz_local_phases` does: the phase of a Ramsey's fringe over
    its second pulse's phase, with the CZ between the pulses less that with an idle as long.
    """
    return (
        measure_phase(bench, name, is_gate_on=True)
        - measure_phase(bench, name, is_gate_on=False)
    ) % 360


def measure_phase(
    bench: Bench, name: str, is_gate_on: bool, is_other_excited: bool = False
) -> float:
    """Measures the phase, in degrees, of a Ramsey's fringe around the CZ, or an idle as long."""
    angles = np.linspace(0.0, 360.0, 8, endpoint=False)
    (other,) = set(PAIR) - {name}
    schedule = get_pair_schedule("ramsey_around_cz", shots=200)
    for index, angle in enumerate(angles):
        schedule.add(Reset(*PAIR))
        if is_other_excited:
            schedule.add(X(other))
        schedule.add(X90(name))
        if is_gate_on:
            add_cz_pulse(schedule, bench.cz)
        else:
            schedule.add(IdlePulse(bench.cz.duration * 1e-9))
        schedule.add(Rxy(theta=90, phi=angle, qubit=name))
        add_pair_measurement(schedule, index)
    populations = get_populations(bench, schedule)[name]
    fringe = np.sum(populations * np.exp(-1j * np.radians(angles)))
    return float(np.degrees(np.angle(fringe)))


def measure_bell_parities(bench: Bench, bases: tuple[float | None, ...]) -> list[float]:
    """Measures the pair's parity, shot by shot, in the state a Bell circuit leaves.

    The circuit is Ry(90) on both, the CZ with its local phases, then Ry(-90) on the target.

    Args:
        bench: The bench.
        bases: The phase, in degrees, of the quarter turn on both before each reading; None
            for no turn.

    Returns:
        Each basis' parity, from -1 to 1.
    """
    schedule = get_pair_schedule("bell", shots=200)
    for index, basis in enumerate(bases):
        schedule.add(Reset(*PAIR))
        schedule.add(Rxy(90, 90, CONTROL))
        schedule.add(Rxy(90, 90, TARGET))
        add_cz_pulse(schedule, bench.cz)
        add_phase_shifts(schedule, bench.local_phases)
        schedule.add(Rxy(-90, 90, TARGET))
        if basis is not None:
            schedule.add(Rxy(90, basis, CONTROL))
            schedule.add(Rxy(90, basis, TARGET))
        # the next shot starts with the clocks as this one did
        add_phase_shifts(schedule, {n: -p for n, p in bench.local_phases.items()})
        add_pair_measurement(schedule, index, is_each_shot_kept=True)
    populations = get_populations(bench, schedule)
    signs = [np.where(populations[name] > 0.5, -1, 1) for name in PAIR]
    return list(np.mean(signs[0] * signs[1], axis=0))


def get_pair_schedule(name: str, shots: int) -> Schedule:
    """Gets an empty schedule with the CZ's clock, below the mixer's frequency by the pulse's."""
    schedule = Schedule(name, repetitions=shots)
    schedule.add_resource(ClockResource("c.cz", MIXER_FREQUENCY - 370e6))
    return schedule


def add_cz_pulse(schedule: Schedule, pulse: CzPulse) -> None:
    """Adds the CZ's flux pulse, at twice its amplitude at the chip, as only its real part drives."""
    samples = np.append(2 * get_cz_envelope(CZ_AMPLITUDE, pulse.duration).real, 0.0)
    schedule.add(SetClockFrequency("c.cz", MIXER_FREQUENCY - pulse.frequency))
    schedule.add(
        NumericalPulse(
            samples=samples,
            t_samples=np.arange(len(samples)) * 1e-9,
            port="c:fl",
            clock="c.cz",
        )
    )


def add_phase_shifts(schedule: Schedule, phases: dict[str, float]) -> None:
    """Shifts the phase of each transmon's drive clock, in degrees."""
    for name, phase in phases.items():
        schedule.add(ShiftClockPhase(phase % 360, clock=f"{name}.01"))


def add_pair_measurement(
    schedule: Schedule, index: int, is_each_shot_kept: bool = False
) -> None:
    """Reads both of the pair at once, each into its own acquisition channel."""
    previous = schedule.add(IdlePulse(4e-9))
    for channel, name in enumerate(PAIR):
        if is_each_shot_kept:
            measurement = measure_each_shot(name, channel, index)
        else:
            measurement = Measure(name, acq_channel=channel, acq_index=index)
        schedule.add(measurement, ref_op=previous)


def get_populations(bench: Bench, schedule: Schedule) -> dict[str, np.ndarray]:
    """Runs a schedule that reads the pair, and gets each one's readings from |0>, 0, to |1>, 1."""
    readings = acquire_channels(bench.cluster, bench.device, schedule)
    return {
        name: bench.discriminators[name].get_populations(readings[channel])
        for channel, name in enumerate(PAIR)
    }


def get_signal(readings: np.ndarray) -> np.ndarray:
    """Gets each reading's place along the line the readings vary on most, the first below the rest."""
    centred = readings - readings.mean()
    axis = np.exp(0.5j * np.angle(np.sum(centred**2)))
    signal = np.real(centred * np.conj(axis))
    signal *= -np.sign(signal[0])
    return signal - signal[0]
