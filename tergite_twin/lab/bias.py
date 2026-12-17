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
"""What the outputs of an SPI rack hold, which outlasts the driver that set them."""

from dataclasses import dataclass

# the codes an output's DAC tells apart
CODES = 2**18
# the lowest current of each of an output's ranges and how far it reaches from there, in
# amperes, by the code of the range
RANGES = {0: (0.0, 50e-3), 2: (-50e-3, 100e-3), 4: (-25e-3, 50e-3)}
_NARROW, _WIDE = 4, 2


@dataclass
class BiasOutput:
    """An output of the rack: the range and the code its DAC holds, and those written to come.

    It starts as a calibrator leaves one: no current, in the range from -25 to 25 mA.
    """

    span: int = _NARROW
    code: int = CODES // 2
    next_span: int | None = None
    next_code: int | None = None

    @property
    def current(self) -> float:
        """The current the output drives, in amperes."""
        lowest, reach = RANGES[self.span]
        return lowest + self.code * reach / CODES

    def update(self) -> None:
        """Puts the range and code written since the last update on the output, at once."""
        if self.next_span is not None:
            self.span = self.next_span
        if self.next_code is not None:
            self.code = self.next_code
        self.next_span = self.next_code = None

    def set_current(self, current: float) -> None:
        """Sets the code to the step nearest to a current that was not set through the rack.

        Args:
            current: The current, in amperes; the widest range's end if beyond it.
        """
        lowest, reach = RANGES[self.span]
        if not lowest <= current < lowest + reach:
            self.span = _NARROW if abs(current) < -RANGES[_NARROW][0] else _WIDE
            lowest, reach = RANGES[self.span]
        self.code = min(max(round((current - lowest) * CODES / reach), 0), CODES - 1)
