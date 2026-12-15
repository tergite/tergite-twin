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
"""A coupler's bias current swept until the coupler crosses q0, whose frequency jumps as it does."""

import numpy as np
from pair import Pair
from quantify_scheduler import Schedule
from quantify_scheduler.operations import (
    Measure,
    Reset,
    SetClockFrequency,
    SquarePulse,
)

CURRENTS = np.linspace(-2.5e-3, 1.5e-3, 17)
Q0_FREQUENCY = 4.8e9
SPAN = 80e6


def main() -> None:
    """Prints q0's frequency at each current through the coupler."""
    pair = Pair()
    for current in CURRENTS:
        pair.lab.set_current("c", current)
        shift = find_frequency(pair) - Q0_FREQUENCY
        print(f"{1e3 * current:5.2f} mA: q0 moves by {shift / 1e6:6.1f} MHz")


def find_frequency(pair: Pair) -> float:
    """Finds q0's frequency by qubit spectroscopy.

    Args:
        pair: The pair.

    Returns:
        The frequency, in Hz.
    """
    frequencies = Q0_FREQUENCY + np.linspace(-SPAN / 2, SPAN / 2, 81)
    schedule = Schedule("qubit_spectroscopy", repetitions=50)
    for index, frequency in enumerate(frequencies):
        schedule.add(Reset("q0"))
        schedule.add(SetClockFrequency(clock="q0.01", clock_freq_new=frequency))
        schedule.add(SquarePulse(amp=0.1, duration=200e-9, port="q0:mw", clock="q0.01"))
        schedule.add(Measure("q0", acq_index=index))
    readings = pair.run(schedule)
    heights = abs(readings - np.median(readings))
    is_peak = heights > heights.max() / 2
    return float(np.average(frequencies[is_peak], weights=heights[is_peak]))


if __name__ == "__main__":
    main()
