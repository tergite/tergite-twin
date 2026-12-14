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

import numpy as np
import pytest
from qblox_instruments import ClusterType
from qblox_scheduler import Schedule
from qblox_scheduler.operations import Measure, Reset, SetClockFrequency
from qblox_scheduler.operations.expressions import DType
from qblox_scheduler.operations.loop_domains import linspace
from qblox_scheduler.operations.pulse_library import SquarePulse
from qcodes import Instrument

from tergite_sim.exc import SimError
from tergite_sim.instruments import TwinCluster
from tergite_sim.lab import Lab
from tergite_sim.tests.utils.lab import (
    PI_LENGTH,
    RESONATOR_FREQUENCY,
    get_chip,
    get_wiring,
)
from tergite_sim.tests.utils.scheduler import get_cluster, get_device, run_schedule

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def close_instruments():
    yield
    Instrument.close_all()


def get_rabi(amplitudes: int, shots: int) -> Schedule:
    schedule = Schedule("rabi", repetitions=shots)
    with schedule.loop(
        linspace(0.0, 1.0, amplitudes, dtype=DType.AMPLITUDE)
    ) as amplitude:
        schedule.add(Reset("q0"))
        schedule.add(
            SquarePulse(
                amplitude=amplitude,
                duration=PI_LENGTH * 1e-9,
                port="q0:mw",
                clock="q0.01",
            )
        )
        schedule.add(Measure("q0", coords={"amplitude": amplitude}))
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
    with schedule.loop(
        linspace(
            frequencies[0], frequencies[-1], len(frequencies), dtype=DType.FREQUENCY
        )
    ) as frequency:
        schedule.add(SetClockFrequency(clock="q0.ro", frequency=frequency))
        schedule.add(Measure("q0", coords={"frequency": frequency}))

    readings = run_schedule(get_cluster(), get_device(), schedule)

    assert frequencies[np.argmin(abs(readings))] == pytest.approx(
        RESONATOR_FREQUENCY, abs=1e5
    )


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


def test_a_module_the_twin_cannot_play_is_refused():
    lab = Lab(get_chip(), get_wiring())

    with pytest.raises(SimError, match=r"\[3\]"):
        TwinCluster("cluster", lab, {3: ClusterType.CLUSTER_QTM})
