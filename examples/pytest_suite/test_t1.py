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
from qblox_instruments import ClusterType
from qcodes import Instrument
from quantify_scheduler import QuantumDevice
from quantify_scheduler.device_under_test.transmon_element import BasicTransmonElement
from t1 import measure_t1

from tergite_twin.chip import ChipConfig, Resonator, Transmon
from tergite_twin.instruments import TwinCluster
from tergite_twin.lab import Lab
from tergite_twin.wiring import Feedline, Port, Wiring

HARDWARE_CONFIG_FILE = Path(__file__).parent / "hardware_config.json"


@pytest.fixture(autouse=True)
def close_instruments():
    """qcodes refuses a second instrument of the same name"""
    yield
    Instrument.close_all()


@pytest.fixture
def device() -> QuantumDevice:
    device = QuantumDevice("device")
    transmon = BasicTransmonElement("q0")
    device.add_element(transmon)
    transmon.clock_freqs.f01(4.0e9)
    transmon.clock_freqs.readout(6.5e9)
    transmon.rxy.amp180(0.5)
    transmon.rxy.duration(80e-9)
    transmon.measure.acq_delay(100e-9)
    transmon.measure.pulse_amp(0.05)
    transmon.measure.pulse_duration(1.2e-6)
    transmon.measure.integration_time(1e-6)
    transmon.reset.duration(300e-6)
    device.hardware_config(json.loads(HARDWARE_CONFIG_FILE.read_text()))
    return device


@pytest.mark.parametrize("t1", [20e-6, 50e-6])
def test_t1_is_the_chips(device, t1):
    cluster = get_cluster(t1=t1)

    assert measure_t1(cluster, device, "q0") == pytest.approx(t1, rel=0.2)


def test_a_drive_cabled_to_the_wrong_output_is_reported(device):
    cluster = get_cluster(drive_output=1)

    with pytest.raises(ValueError, match="was it excited"):
        measure_t1(cluster, device, "q0")


def get_cluster(t1: float = 50e-6, drive_output: int = 0) -> TwinCluster:
    """Gets a twin of one transmon, with its T1 and the output its drive line is cabled to."""
    chip = ChipConfig(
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
    )
    readout = Port(slot=2, index=0)
    wiring = Wiring(
        drives={"q0": Port(slot=1, index=drive_output)},
        feedlines=(
            Feedline(
                transmons=("q0",), source=readout, sink=readout, delay=100, noise=1e-3
            ),
        ),
    )
    return TwinCluster(
        "cluster",
        Lab(chip, wiring, seed=0),
        {1: ClusterType.CLUSTER_QCM_RF, 2: ClusterType.CLUSTER_QRM_RF},
    )
