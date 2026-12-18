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
"""Tests of the T1 measurement on twins whose T1 is known."""

import json
from pathlib import Path

import pytest
from qblox_scheduler import QuantumDevice
from qblox_scheduler.device_under_test.transmon_element import BasicTransmonElement
from qcodes import Instrument
from t1 import measure_t1

from tergite_twin import TergiteTwin
from tergite_twin.chip import Resonator, Transmon, TwinChip
from tergite_twin.instruments import TwinCluster
from tergite_twin.wiring import Feedline, Port, Wiring

HARDWARE_CONFIG_FILE = Path(__file__).parent / "hardware_config.json"


@pytest.fixture(autouse=True)
def close_instruments():
    """qcodes refuses a second instrument of a name, as each test's device and compiler have"""
    yield
    Instrument.close_all()


@pytest.fixture
def device() -> QuantumDevice:
    device = QuantumDevice("device")
    transmon = BasicTransmonElement("q0")
    device.add_element(transmon)
    transmon.clock_freqs.f01 = 4.0e9
    transmon.clock_freqs.readout = 6.5e9
    transmon.rxy.amp180 = 0.5
    transmon.rxy.duration = 80e-9
    transmon.measure.acq_delay = 100e-9
    transmon.measure.pulse_amp = 0.05
    transmon.measure.pulse_duration = 1.2e-6
    transmon.measure.integration_time = 1e-6
    transmon.reset.duration = 300e-6
    device.hardware_config = json.loads(HARDWARE_CONFIG_FILE.read_text())
    return device


@pytest.mark.parametrize("t1", [20e-6, 50e-6])
def test_t1_is_the_chips(device, t1):
    with get_twin(t1=t1) as twin:
        found = measure_t1(twin.components["cluster"], device, "q0")

    assert found == pytest.approx(t1, rel=0.2)


def test_a_drive_cabled_to_the_wrong_output_is_reported(device):
    with (
        get_twin(drive_output=1) as twin,
        pytest.raises(ValueError, match="was it excited"),
    ):
        measure_t1(twin.components["cluster"], device, "q0")


def get_twin(t1: float = 50e-6, drive_output: int = 0) -> TergiteTwin:
    """Gets a twin of one transmon, with its T1 and the output its drive line is cabled to."""
    chip = TwinChip(
        transmons={
            "q0": Transmon(
                frequency=4.0e9,
                anharmonicity=-200e6,
                rabi_frequency=40e6,
                t1=t1,
                t2=t1,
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
    readout = Port(component="cluster", slot=2, index=0)
    wiring = Wiring(
        drives={"q0": Port(component="cluster", slot=1, index=drive_output)},
        feedlines=(
            Feedline(
                transmons=("q0",), source=readout, sink=readout, delay=100, noise=1e-3
            ),
        ),
    )
    cluster = TwinCluster(chip, modules={1: "QCM_RF", 2: "QRM_RF"})
    return TergiteTwin({"cluster": cluster}, wiring)
