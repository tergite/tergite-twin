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
"""Schedules compiled by quantify-scheduler and run on a twin cluster through its instrument coordinator."""

import numpy as np
from qblox_instruments import ClusterType
from quantify_scheduler import QuantumDevice, Schedule
from quantify_scheduler.backends import SerialCompiler
from quantify_scheduler.device_under_test.transmon_element import BasicTransmonElement
from quantify_scheduler.instrument_coordinator.components.qblox import ClusterComponent

from tergite_twin.chip import ChipConfig
from tergite_twin.instruments import TwinCluster
from tergite_twin.lab import Lab
from tergite_twin.tests.utils.cz import (
    CONTROL_FREQUENCY,
    CONTROL_RESONATOR,
    FLUX_SLOT,
    TARGET_FREQUENCY,
    TARGET_RESONATOR,
    get_coupled_chip,
    get_coupled_wiring,
)
from tergite_twin.tests.utils.lab import (
    DRIVE_LO,
    DRIVE_SLOT,
    READOUT_LO,
    READOUT_SLOT,
    RESONATOR_FREQUENCY,
    TRANSMON_FREQUENCY,
    get_chip,
    get_wiring,
)

CLUSTER_NAME = "cluster"
MODULES = {
    DRIVE_SLOT: ClusterType.CLUSTER_QCM_RF,
    READOUT_SLOT: ClusterType.CLUSTER_QRM_RF,
}
COUPLED_MODULES = MODULES | {FLUX_SLOT: ClusterType.CLUSTER_QCM_RF}
TIME_OF_FLIGHT = 100
HARDWARE_CONFIG_TYPE = (
    "quantify_scheduler.backends.qblox_backend.QbloxHardwareCompilationConfig"
)
FLUX_LO = 3.9e9


def get_cluster() -> TwinCluster:
    """Gets a twin cluster driving the one-transmon chip of `tests.utils.lab`."""
    lab = Lab(get_chip(), get_wiring(delay=TIME_OF_FLIGHT), seed=0)
    return TwinCluster(CLUSTER_NAME, lab, MODULES)


def get_device(drive_output: int = 0) -> QuantumDevice:
    """Gets a device of q0 as its calibration knows it, compiled for the twin cluster.

    Args:
        drive_output: The drive module's output the hardware configuration sends q0's drive to.

    Returns:
        The device.
    """
    device = QuantumDevice("device")
    transmon = BasicTransmonElement("q0")
    device.add_element(transmon)
    transmon.clock_freqs.f01(TRANSMON_FREQUENCY)
    transmon.clock_freqs.readout(RESONATOR_FREQUENCY)
    transmon.measure.acq_delay(TIME_OF_FLIGHT * 1e-9)
    transmon.measure.pulse_amp(0.05)
    transmon.measure.pulse_duration(1.2e-6)
    transmon.measure.integration_time(1e-6)
    transmon.reset.duration(200e-6)
    device.hardware_config(
        {
            "config_type": HARDWARE_CONFIG_TYPE,
            "hardware_description": {
                CLUSTER_NAME: {
                    "instrument_type": "Cluster",
                    "ref": "internal",
                    "modules": {
                        str(DRIVE_SLOT): {"instrument_type": "QCM_RF"},
                        str(READOUT_SLOT): {"instrument_type": "QRM_RF"},
                    },
                }
            },
            "hardware_options": {
                "modulation_frequencies": {
                    "q0:mw-q0.01": {"lo_freq": DRIVE_LO},
                    "q0:res-q0.ro": {"lo_freq": READOUT_LO},
                }
            },
            "connectivity": {
                "graph": [
                    [
                        f"{CLUSTER_NAME}.module{DRIVE_SLOT}.complex_output_{drive_output}",
                        "q0:mw",
                    ],
                    [f"{CLUSTER_NAME}.module{READOUT_SLOT}.complex_output_0", "q0:res"],
                ]
            },
        }
    )
    return device


def get_coupled_lab(chip: ChipConfig) -> Lab:
    """Gets a lab of a chip wired as the coupled chip of `tests.utils.cz` is."""
    return Lab(chip, get_coupled_wiring(delay=TIME_OF_FLIGHT), seed=0)


def get_coupled_cluster(lab: Lab | None = None) -> TwinCluster:
    """Gets a twin cluster driving a coupled chip, by default that of `tests.utils.cz`."""
    lab = lab or get_coupled_lab(get_coupled_chip())
    return TwinCluster(CLUSTER_NAME, lab, COUPLED_MODULES)


def get_coupled_device(drive_lo_offset: float = -100e6) -> QuantumDevice:
    """Gets a device of q0 and q1, and the port c:fl of their coupler's flux line, compiled for
    the coupled twin cluster.

    Args:
        drive_lo_offset: How far each drive's LO is above its transmon's frequency, in Hz.

    Returns:
        The device.
    """
    device = QuantumDevice("device")
    for name, frequency, resonator in (
        ("q0", CONTROL_FREQUENCY, CONTROL_RESONATOR),
        ("q1", TARGET_FREQUENCY, TARGET_RESONATOR),
    ):
        transmon = BasicTransmonElement(name)
        device.add_element(transmon)
        transmon.clock_freqs.f01(frequency)
        transmon.clock_freqs.readout(resonator)
        transmon.measure.acq_delay(TIME_OF_FLIGHT * 1e-9)
        transmon.measure.pulse_amp(0.05)
        transmon.measure.pulse_duration(1.2e-6)
        transmon.measure.integration_time(1e-6)
        # long enough for the coupler and both transmons to relax between shots
        transmon.reset.duration(500e-6)
    device.hardware_config(
        {
            "config_type": HARDWARE_CONFIG_TYPE,
            "hardware_description": {
                CLUSTER_NAME: {
                    "instrument_type": "Cluster",
                    "ref": "internal",
                    "modules": {
                        str(DRIVE_SLOT): {"instrument_type": "QCM_RF"},
                        str(READOUT_SLOT): {"instrument_type": "QRM_RF"},
                        str(FLUX_SLOT): {"instrument_type": "QCM_RF"},
                    },
                }
            },
            "hardware_options": {
                "modulation_frequencies": {
                    "q0:mw-q0.01": {"lo_freq": CONTROL_FREQUENCY + drive_lo_offset},
                    "q1:mw-q1.01": {"lo_freq": TARGET_FREQUENCY + drive_lo_offset},
                    "q0:res-q0.ro": {"lo_freq": READOUT_LO},
                    "q1:res-q1.ro": {"lo_freq": READOUT_LO},
                    "c:fl-c.cz": {"lo_freq": FLUX_LO},
                }
            },
            "connectivity": {
                "graph": [
                    [f"{CLUSTER_NAME}.module{DRIVE_SLOT}.complex_output_0", "q0:mw"],
                    [f"{CLUSTER_NAME}.module{DRIVE_SLOT}.complex_output_1", "q1:mw"],
                    [f"{CLUSTER_NAME}.module{READOUT_SLOT}.complex_output_0", "q0:res"],
                    [f"{CLUSTER_NAME}.module{READOUT_SLOT}.complex_output_0", "q1:res"],
                    [f"{CLUSTER_NAME}.module{FLUX_SLOT}.complex_output_0", "c:fl"],
                ]
            },
        }
    )
    return device


def run_schedule(
    cluster: TwinCluster, device: QuantumDevice, schedule: Schedule
) -> np.ndarray:
    """Compiles a schedule for the device and runs it on the cluster, as the coordinator does.

    Args:
        cluster: The twin cluster.
        device: The device the schedule is compiled for.
        schedule: The schedule, of one acquisition channel.

    Returns:
        The acquisition channel's data, a complex value per bin.
    """
    return acquire_channels(cluster, device, schedule)[0]


def acquire_channels(
    cluster: TwinCluster, device: QuantumDevice, schedule: Schedule
) -> dict[int, np.ndarray]:
    """Compiles a schedule for the device and runs it on the cluster, as the coordinator does.

    Args:
        cluster: The twin cluster.
        device: The device the schedule is compiled for.
        schedule: The schedule.

    Returns:
        Each acquisition channel's data: a complex value per bin, or per shot and bin of a
        schedule that appends its shots.
    """
    compiled = SerialCompiler("compiler").compile(
        schedule, config=device.generate_compilation_config()
    )
    component = get_component(cluster)
    component.prepare(compiled.compiled_instructions[CLUSTER_NAME])
    component.start()
    component.wait_done()
    acquisitions = component.retrieve_acquisition()
    return {channel: data.values for channel, data in acquisitions.data_vars.items()}


def get_component(cluster: TwinCluster) -> ClusterComponent:
    """Gets the coordinator's component of the cluster, made at the first call and kept, as its
    modules' components outlive its `close`; `Instrument.close_all` closes them all."""
    name = f"ic_{cluster.name}"
    if ClusterComponent.exist(name):
        return ClusterComponent.find_instrument(name)
    return ClusterComponent(cluster)
