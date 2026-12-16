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
"""The schedule compiler that goes with the installed qblox-instruments, under one set of names:
qblox-scheduler with 1.x, and quantify-scheduler, which it was forked from, with 0.14.

Its operations' arguments that the fork renamed are to be passed by position.
"""

from collections.abc import Mapping
from functools import reduce
from typing import Any

import numpy as np
from xarray import DataArray

try:
    from qblox_scheduler import QuantumDevice, Schedule
    from qblox_scheduler.backends import SerialCompiler
    from qblox_scheduler.device_under_test.transmon_element import BasicTransmonElement
    from qblox_scheduler.enums import BinMode
    from qblox_scheduler.instrument_coordinator.components.qblox import ClusterComponent
    from qblox_scheduler.operations import (
        X90,
        IdlePulse,
        Measure,
        NumericalPulse,
        Reset,
        Rxy,
        SetClockFrequency,
        ShiftClockPhase,
        SquarePulse,
        X,
    )
    from qblox_scheduler.operations.pulse_factories import rxy_drag_pulse
    from qblox_scheduler.resources import ClockResource
    from qblox_scheduler.waveforms import drag

    IS_QBLOX_SCHEDULER = True
    HARDWARE_CONFIG_TYPE = "QbloxHardwareCompilationConfig"
except ImportError:
    from quantify_scheduler import QuantumDevice, Schedule
    from quantify_scheduler.backends import SerialCompiler
    from quantify_scheduler.device_under_test.transmon_element import (
        BasicTransmonElement,
    )
    from quantify_scheduler.enums import BinMode
    from quantify_scheduler.instrument_coordinator.components.qblox import (
        ClusterComponent,
    )
    from quantify_scheduler.operations import (
        X90,
        IdlePulse,
        Measure,
        NumericalPulse,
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

    IS_QBLOX_SCHEDULER = False
    HARDWARE_CONFIG_TYPE = (
        "quantify_scheduler.backends.qblox_backend.QbloxHardwareCompilationConfig"
    )

__all__ = [
    "HARDWARE_CONFIG_TYPE",
    "X90",
    "BasicTransmonElement",
    "ClockResource",
    "ClusterComponent",
    "IdlePulse",
    "Measure",
    "NumericalPulse",
    "QuantumDevice",
    "Reset",
    "Rxy",
    "Schedule",
    "SerialCompiler",
    "SetClockFrequency",
    "ShiftClockPhase",
    "SquarePulse",
    "X",
    "drag",
    "get_parameter",
    "get_readings",
    "measure_each_shot",
    "rxy_drag_pulse",
    "set_parameters",
]


def measure_each_shot(name: str, channel: int, index: int) -> Measure:
    """Gets a measurement that keeps every shot's reading, for `get_readings`.

    Args:
        name: The device element to read.
        channel: The acquisition channel its readings go to.
        index: Which of the channel's measurements it is.
    """
    if not IS_QBLOX_SCHEDULER:
        return Measure(
            name, acq_channel=channel, acq_index=index, bin_mode=BinMode.APPEND
        )
    # channels whose coordinates are alike share an index, and 1.0.0b6 fails to merge them
    coords = {_get_index_name(channel): index}
    return Measure(name, acq_channel=channel, coords=coords, bin_mode=BinMode.APPEND)


def get_readings(data: DataArray) -> np.ndarray:
    """Gets an acquisition channel's readings: one per measurement, or per shot and measurement
    of those of `measure_each_shot`."""
    index_name = _get_index_name(data.name)
    if index_name not in data.coords:
        return data.values
    data = data[data[index_name].notnull()]
    order = np.lexsort((data[index_name], data["repetition"]))
    return data.values[order].reshape(len(np.unique(data["repetition"])), -1)


def get_parameter(component: BasicTransmonElement | QuantumDevice, path: str) -> Any:
    """Gets a parameter of a device or of one of its elements, such as `clock_freqs.f01`."""
    *submodules, name = path.split(".")
    value = getattr(reduce(getattr, submodules, component), name)
    return value() if callable(value) else value


def set_parameters(
    component: BasicTransmonElement | QuantumDevice, values: Mapping[str, Any]
) -> None:
    """Sets parameters of a device or of one of its elements.

    Args:
        component: The device, or the element.
        values: Each parameter's value, by its path, such as `clock_freqs.f01`.
    """
    for path, value in values.items():
        *submodules, name = path.split(".")
        owner = reduce(getattr, submodules, component)
        parameter = getattr(owner, name)
        if callable(parameter):
            parameter(value)
        else:
            setattr(owner, name, value)


def _get_index_name(channel: int) -> str:
    return f"measurement_{channel}"
