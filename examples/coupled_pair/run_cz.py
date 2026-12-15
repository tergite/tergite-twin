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
"""A CZ: a flux pulse on the coupler turns q1's phase by half a turn more when q0 is in |1>."""

import numpy as np
from pair import Pair, get_turn
from quantify_scheduler import Schedule
from quantify_scheduler.operations import (
    Measure,
    NumericalPulse,
    Reset,
    ShiftClockPhase,
)
from quantify_scheduler.resources import ClockResource

# the pulse as a calibration found it: near the difference of |11> and |20>, for one full cycle
CZ_FREQUENCY = 368.25e6
CZ_DURATION = 416
CZ_AMPLITUDE = 0.7
CZ_RAMP = 20
# the flux line's mixer brings the output down by this
MIXER_FREQUENCY = 4.4e9
PHASES = np.arange(0, 360, 45)
SHOTS = 200


def main() -> None:
    """Prints how far the CZ turns q1 with q0 in |1>, less with q0 in |0>."""
    readings = Pair().run(get_conditional_ramsey())

    ground, excited = readings[:2]
    span = excited - ground
    populations = np.real((readings[2:] - ground) * np.conj(span)) / abs(span) ** 2
    idle, conditional = populations.reshape(2, -1)
    turn = get_fringe_phase(conditional) - get_fringe_phase(idle)
    print(f"conditional phase: {turn % 360:.0f} degrees")


def get_conditional_ramsey() -> Schedule:
    """Gets q1's Ramsey fringes around the CZ, with q0 in |0> then in |1>, after q1's two levels."""
    schedule = Schedule("conditional_ramsey", repetitions=SHOTS)
    schedule.add_resource(ClockResource("c.cz", MIXER_FREQUENCY - CZ_FREQUENCY))
    for index, degrees in enumerate((0, 180)):
        schedule.add(Reset("q0", "q1"))
        schedule.add(get_turn("q1", degrees))
        schedule.add(Measure("q1", acq_index=index))
    for index, (control, phase) in enumerate(
        ((control, phase) for control in (0, 180) for phase in PHASES), start=2
    ):
        schedule.add(Reset("q0", "q1"))
        schedule.add(get_turn("q0", control))
        schedule.add(get_turn("q1", 90))
        schedule.add(get_cz())
        schedule.add(ShiftClockPhase(phase_shift=phase, clock="q1.01"))
        schedule.add(get_turn("q1", 90))
        schedule.add(ShiftClockPhase(phase_shift=-phase, clock="q1.01"))
        schedule.add(Measure("q1", acq_index=index))
    return schedule


def get_cz() -> NumericalPulse:
    """Gets the coupler's flux pulse, a square with sine-squared ramps."""
    ramp = np.sin(np.pi / 2 * np.arange(CZ_RAMP) / CZ_RAMP) ** 2
    envelope = np.full(CZ_DURATION + 1, CZ_AMPLITUDE)
    envelope[:CZ_RAMP] *= ramp
    envelope[-CZ_RAMP:] *= ramp[::-1]
    return NumericalPulse(
        samples=envelope,
        t_samples=np.arange(len(envelope)) * 1e-9,
        port="c:fl",
        clock="c.cz",
    )


def get_fringe_phase(populations: np.ndarray) -> float:
    """Gets the phase at which a fringe over `PHASES` peaks, in degrees."""
    return float(np.degrees(np.angle(populations @ np.exp(1j * np.radians(PHASES)))))


if __name__ == "__main__":
    main()
