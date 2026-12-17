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
"""The twin of a coupled pair, read from this folder's files, and how to run a schedule in it."""

import json
import tomllib
from pathlib import Path

import numpy as np
from quantify_scheduler import QuantumDevice, Schedule
from quantify_scheduler.backends import SerialCompiler
from quantify_scheduler.device_under_test.transmon_element import BasicTransmonElement
from quantify_scheduler.instrument_coordinator.components.qblox import ClusterComponent
from quantify_scheduler.operations import SquarePulse

from tergite_twin import TergiteTwin
from tergite_twin.chip import TwinChip
from tergite_twin.instruments import TwinCluster, TwinSpiRack
from tergite_twin.wiring import Wiring

FOLDER = Path(__file__).parent
# drive pulses of this length turn a transmon half a turn at full scale
PI_DURATION = 20e-9


class Pair:
    """Transmons q0 and q1 and the coupler c between them, behind a cluster and an SPI rack."""

    def __init__(self) -> None:
        chip = TwinChip(**tomllib.loads((FOLDER / "chip.toml").read_text()))
        wiring = Wiring(**tomllib.loads((FOLDER / "wiring.toml").read_text()))
        self.cluster = TwinCluster(
            chip, modules={1: "QCM_RF", 2: "QRM_RF", 3: "QCM_RF"}
        )
        self.spi_rack = TwinSpiRack(chip, modules={2: "S4g"})
        self.twin = TergiteTwin(
            components={"cluster": self.cluster, "spi_rack": self.spi_rack},
            wiring=wiring,
            seed=0,
        )
        self.twin.start()
        self.spi_rack.add_spi_module(2, "S4g")
        self.device = get_device()
        self._component = ClusterComponent(self.cluster)

    def set_bias(self, current: float) -> None:
        """Sets the current through the coupler's bias, as on a real rack.

        Args:
            current: The current, in amperes.
        """
        self.spi_rack.module2.dac1.current(current)

    def run(self, schedule: Schedule) -> np.ndarray:
        """Compiles a schedule of one acquisition channel and runs it.

        Args:
            schedule: The schedule.

        Returns:
            A complex value per acquisition bin, averaged over the shots.
        """
        compiled = SerialCompiler("compiler").compile(
            schedule, config=self.device.generate_compilation_config()
        )
        self._component.prepare(compiled.compiled_instructions[self.cluster.name])
        self._component.start()
        self._component.wait_done()
        return self._component.retrieve_acquisition()[0].values


def get_device() -> QuantumDevice:
    """Gets the pair as its calibration knows it, with the compiler's hardware configuration."""
    device = QuantumDevice("device")
    for name, frequency, readout in (("q0", 4.8e9, 6.5e9), ("q1", 4.2e9, 6.7e9)):
        transmon = BasicTransmonElement(name)
        device.add_element(transmon)
        transmon.clock_freqs.f01(frequency)
        transmon.clock_freqs.readout(readout)
        transmon.measure.acq_delay(100e-9)
        transmon.measure.pulse_amp(0.05)
        transmon.measure.pulse_duration(1.2e-6)
        transmon.measure.integration_time(1e-6)
        transmon.reset.duration(500e-6)
    device.hardware_config(json.loads((FOLDER / "hardware_config.json").read_text()))
    return device


def get_turn(name: str, degrees: float) -> SquarePulse:
    """Gets a drive pulse that turns a transmon by an angle of at most 180 degrees."""
    return SquarePulse(
        amp=degrees / 180,
        duration=PI_DURATION,
        port=f"{name}:mw",
        clock=f"{name}.01",
    )
