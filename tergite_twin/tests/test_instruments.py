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

import asyncio
import json

import numpy as np
import pytest
from qcodes import Instrument

from tergite_twin.exc import TwinError
from tergite_twin.instruments import TwinCluster
from tergite_twin.tests.utils.compiler import (
    ClockResource,
    Measure,
    NumericalPulse,
    Reset,
    Schedule,
    SetClockFrequency,
    ShiftClockPhase,
    SquarePulse,
)
from tergite_twin.tests.utils.cz import (
    CZ_FREQUENCY,
    MIXER_FREQUENCY,
    get_coupled_twin,
    get_cz_envelope,
)
from tergite_twin.tests.utils.scheduler import (
    TIME_OF_FLIGHT,
    get_cluster,
    get_coupled_device,
    get_device,
    run_schedule,
)
from tergite_twin.tests.utils.transmon import (
    CLUSTER_NAME,
    MODULES,
    PI_LENGTH,
    RESONATOR_FREQUENCY,
    get_chip,
)

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def close_instruments():
    yield
    Instrument.close_all()


def get_rabi(amplitudes: int, shots: int) -> Schedule:
    schedule = Schedule("rabi", repetitions=shots)
    for index, amplitude in enumerate(np.linspace(0.0, 1.0, amplitudes)):
        schedule.add(Reset("q0"))
        schedule.add(
            SquarePulse(
                amplitude,
                duration=PI_LENGTH * 1e-9,
                port="q0:mw",
                clock="q0.01",
            )
        )
        schedule.add(Measure("q0", acq_index=index))
    return schedule


def get_excitations(readings: np.ndarray) -> np.ndarray:
    """Gets each reading's distance from the first along the line to the farthest, from 0 to 1."""
    farthest = readings[np.argmax(abs(readings - readings[0]))] - readings[0]
    return np.real((readings - readings[0]) * np.conj(farthest)) / abs(farthest) ** 2


def test_a_compiled_rabi_turns_the_transmon_as_its_amplitude_grows(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    readings = run_schedule(get_cluster(), get_device(), get_rabi(5, shots=300))

    excitations = get_excitations(readings)
    expected = np.sin(np.pi / 2 * np.linspace(0.0, 1.0, 5)) ** 2
    assert excitations == pytest.approx(expected, abs=0.12)
    assert list(tmp_path.iterdir()) == []


def test_a_drive_sent_to_the_wrong_output_leaves_the_transmon_alone():
    readings = run_schedule(
        get_cluster(), get_device(drive_output=1), get_rabi(2, shots=20)
    )

    assert readings[1] == pytest.approx(readings[0], rel=1e-2)


def test_resonator_spectroscopy_finds_the_dip_of_the_ground_state():
    frequencies = RESONATOR_FREQUENCY + np.linspace(-1e6, 1e6, 21)
    schedule = Schedule("spectroscopy", repetitions=1)
    for index, frequency in enumerate(frequencies):
        schedule.add(SetClockFrequency("q0.ro", frequency))
        schedule.add(Measure("q0", acq_index=index))

    readings = run_schedule(get_cluster(), get_device(), schedule)

    assert frequencies[np.argmin(abs(readings))] == pytest.approx(
        RESONATOR_FREQUENCY, abs=1e5
    )


@pytest.mark.parametrize(
    "phase_direction, expected",
    [("behind", [0.5, 1.0, 0.0]), ("ahead", [0.5, 0.0, 1.0])],
)
def test_a_clock_phase_shift_turns_later_pulses_against_their_own_phase_or_with_it(
    phase_direction, expected
):
    """X90, Rz(90), then a quarter turn of phase 90: as gates, they turn |0> to |1>"""
    schedule = Schedule("virtual_z", repetitions=300)
    schedule.add(Reset("q0"))
    schedule.add(Measure("q0", acq_index=0))
    for index, phase in enumerate((0.0, 90.0, -90.0), start=1):
        schedule.add(Reset("q0"))
        schedule.add(get_half_turns("q0", 1))
        schedule.add(ShiftClockPhase(phase_shift=90.0, clock="q0.01"))
        samples = np.full(PI_LENGTH, 0.5 * np.exp(1j * np.radians(phase)))
        schedule.add(
            NumericalPulse(
                samples=np.append(samples, 0.0),
                t_samples=np.arange(PI_LENGTH + 1) * 1e-9,
                port="q0:mw",
                clock="q0.01",
            )
        )
        schedule.add(ShiftClockPhase(phase_shift=-90.0, clock="q0.01"))
        schedule.add(Measure("q0", acq_index=index))

    readings = run_schedule(get_cluster(phase_direction), get_device(), schedule)

    excitations = get_excitations(readings)
    assert excitations[1:] == pytest.approx(expected, abs=0.15)


def test_a_program_the_assembler_rejects_is_refused_as_on_hardware(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cluster = get_cluster()
    sequence = {
        "waveforms": {},
        "weights": {},
        "acquisitions": {},
        "program": "jump nowhere",
    }

    with pytest.raises(RuntimeError, match="Assembly failed"):
        cluster.module1.sequencer0.sequence(sequence)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "modules, message",
    [
        ({3: "QTM"}, "3: .* not 'QTM'"),
        ({1: "QCM-RF"}, "1: .* not 'QCM-RF'"),
        ({21: "QCM_RF"}, "21: .* less than or equal to 20"),
    ],
)
def test_a_module_the_twin_cannot_have_is_refused(modules, message):
    with pytest.raises(TwinError, match=message):
        TwinCluster(get_chip(), modules)


def test_modules_are_taken_as_a_file_gives_them():
    cluster = TwinCluster(get_chip(), json.loads('{"2": "QRM_RF"}'))

    assert cluster.outputs == cluster.inputs == {(2, 0)}


def test_a_cluster_keeps_one_event_loop_open_for_each_connection_until_it_closes(
    monkeypatch,
):
    loops = []
    make_loop = asyncio.new_event_loop
    monkeypatch.setattr(
        asyncio, "new_event_loop", lambda: loops.append(make_loop()) or loops[-1]
    )

    cluster = get_cluster()

    # the cluster's and its modules'; the driver before 1.x makes none
    assert sum(not loop.is_closed() for loop in loops) <= 1 + len(MODULES)
    cluster.close()
    assert all(loop.is_closed() for loop in loops)


def get_conditional_ramsey(phases: np.ndarray, shots: int) -> Schedule:
    """Gets X90 on q1, the CZ, then X90 at each phase, with q0 in |0> and then in |1>; first q1
    in |0> and in |1>, to scale the readings."""
    schedule = Schedule("conditional_ramsey", repetitions=shots)
    schedule.add_resource(ClockResource("c.cz", MIXER_FREQUENCY - CZ_FREQUENCY))
    envelope = np.append(2 * get_cz_envelope().real, 0.0)
    for index, (control, target, phase) in enumerate(
        [(0, 0, None), (0, 1, None)]
        + [(control, 0, phase) for control in (0, 1) for phase in phases]
    ):
        schedule.add(Reset("q0", "q1"))
        if control:
            schedule.add(get_half_turns("q0", 2))
        if phase is None:
            if target:
                schedule.add(get_half_turns("q1", 2))
        else:
            schedule.add(get_half_turns("q1", 1))
            schedule.add(
                NumericalPulse(
                    samples=envelope,
                    t_samples=np.arange(len(envelope)) * 1e-9,
                    port="c:fl",
                    clock="c.cz",
                )
            )
            schedule.add(ShiftClockPhase(phase_shift=phase, clock="q1.01"))
            schedule.add(get_half_turns("q1", 1))
            schedule.add(ShiftClockPhase(phase_shift=-phase, clock="q1.01"))
        schedule.add(Measure("q1", acq_index=index))
    return schedule


def get_half_turns(name: str, quarters: int) -> SquarePulse:
    """Gets a square pulse that turns a transmon by quarters of a turn."""
    return SquarePulse(
        quarters / 2,
        duration=PI_LENGTH * 1e-9,
        port=f"{name}:mw",
        clock=f"{name}.01",
    )


def test_a_compiled_cz_flips_the_target_fringe_when_the_control_is_excited(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    phases = np.linspace(0.0, 360.0, 8, endpoint=False)

    twin = get_coupled_twin(delay=TIME_OF_FLIGHT)
    twin.start()

    readings = run_schedule(
        twin.components[CLUSTER_NAME],
        get_coupled_device(),
        get_conditional_ramsey(phases, shots=200),
    )

    excitations = (
        np.real((readings[2:] - readings[0]) * np.conj(readings[1] - readings[0]))
        / abs(readings[1] - readings[0]) ** 2
    )
    fringes = [
        get_fringe_phase(np.radians(phases), excitations[part])
        for part in (slice(0, len(phases)), slice(len(phases), None))
    ]
    assert abs(np.angle(np.exp(1j * (fringes[1] - fringes[0] - np.pi)))) < 0.3


def get_fringe_phase(phases: np.ndarray, excitations: np.ndarray) -> float:
    """Gets the phase of the fringe a + b cos(phase - phase0) that fits the excitations."""
    design = np.column_stack((np.ones_like(phases), np.cos(phases), np.sin(phases)))
    _, cosine, sine = np.linalg.lstsq(design, excitations, rcond=None)[0]
    return float(np.arctan2(sine, cosine))
