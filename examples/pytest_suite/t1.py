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
"""The code under test: a T1 measurement that knows only of a cluster and a device."""

import numpy as np
from qblox_instruments import Cluster
from quantify_scheduler import QuantumDevice, Schedule
from quantify_scheduler.backends import SerialCompiler
from quantify_scheduler.instrument_coordinator.components.qblox import ClusterComponent
from quantify_scheduler.operations import Measure, Reset, X
from scipy.optimize import curve_fit

DELAYS = np.linspace(0, 150e-6, 16).round(8)
SHOTS = 300
# a decay smaller than this is noise, as the readings are of a tone of 0.05
MIN_CONTRAST = 5e-3


def measure_t1(cluster: Cluster, device: QuantumDevice, name: str) -> float:
    """Measures a transmon's relaxation time.

    Args:
        cluster: The cluster, real or a twin.
        device: The device, which holds the transmon's calibration.
        name: The transmon.

    Returns:
        The T1, in seconds.

    Raises:
        ValueError: The transmon does not decay, so it was not excited.
    """
    schedule = Schedule("t1", repetitions=SHOTS)
    for index, delay in enumerate(DELAYS):
        schedule.add(Reset(name))
        pulse = schedule.add(X(name))
        schedule.add(
            Measure(name, acq_index=index),
            ref_op=pulse,
            ref_pt="end",
            rel_time=delay,
        )
    compiled = SerialCompiler("compiler").compile(
        schedule, config=device.generate_compilation_config()
    )
    component = ClusterComponent(cluster)
    component.prepare(compiled.compiled_instructions[cluster.name])
    component.start()
    component.wait_done()
    readings = component.retrieve_acquisition()[0].values

    signal = abs(readings - readings[-1])
    if signal.max() < MIN_CONTRAST:
        raise ValueError(f"{name} does not decay: was it excited?")
    (_, t1, _), _ = curve_fit(
        lambda delay, height, t1, floor: height * np.exp(-delay / t1) + floor,
        DELAYS,
        signal,
        p0=(signal[0], DELAYS[-1] / 4, 0.0),
    )
    return float(t1)
