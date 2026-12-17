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
"""The DACs of an SPI rack's S4g modules, which keep their currents when the rack's driver closes."""

from collections.abc import Callable, Collection
from dataclasses import dataclass

from tergite_twin.exc import TwinError
from tergite_twin.instruments.component import Address

# the codes an output's DAC tells apart
CODES = 2**18
# the lowest current of each of an output's ranges and how far it reaches from there, in
# amperes, by the code of the range
RANGES = {0: (0.0, 50e-3), 2: (-50e-3, 100e-3), 4: (-25e-3, 50e-3)}
_NARROW, _WIDE = 4, 2
# the outputs of an S4g module
DACS = 4
# the commands of the S4g's DAC chips, LTC2758s, that its driver sends
_WRITE_SPAN, _WRITE_CODE, _UPDATE = 0b0010, 0b0011, 0b0100
_WRITE_SPAN_AND_UPDATE, _WRITE_CODE_AND_UPDATE = 0b0110, 0b0111
_READ_SPAN, _READ_CODE = 0b1100, 0b1101


@dataclass
class DacOutput:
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


class SpiRackDacs:
    """The DAC chips of the rack's S4g modules, as the modules' driver talks to them over SPI."""

    def __init__(
        self,
        outputs: Collection[Address],
        send_current: Callable[[Address, float], None],
        is_restarted: bool,
    ) -> None:
        """Makes the chips.

        Args:
            outputs: The modules' outputs.
            send_current: Takes an output's current, in amperes, each time one is put on it.
            is_restarted: Whether the rack was just switched on, as `TwinSpiRack` has it.
        """
        self._send_current = send_current
        self._outputs = {
            output: DacOutput(span=0, code=0) if is_restarted else DacOutput()
            for output in outputs
        }

    def set_current(self, output: Address, current: float) -> None:
        """Puts a current on an output without its driver, at the step nearest to it.

        Args:
            output: The output.
            current: The current, in amperes.
        """
        self._outputs[output].set_current(current)

    def write_data(
        self, module: int, chip: int, _mode: int, _speed: int, data: bytearray
    ) -> None:
        """Takes a command that writes an output's range or code, or puts them on the output."""
        command, address = _get_command(module, chip, data)
        output = self._outputs[address]
        if command in (_WRITE_SPAN, _WRITE_SPAN_AND_UPDATE):
            output.next_span = data[2]
        elif command in (_WRITE_CODE, _WRITE_CODE_AND_UPDATE):
            output.next_code = data[1] << 10 | data[2] << 2 | data[3] >> 6
        if command in (_UPDATE, _WRITE_SPAN_AND_UPDATE, _WRITE_CODE_AND_UPDATE):
            output.update()
            self._send_current(address, output.current)

    def read_data(
        self, module: int, chip: int, _mode: int, _speed: int, data: bytearray
    ) -> list[int]:
        """Answers with the range or the code an output holds, not those written to come."""
        command, address = _get_command(module, chip, data)
        output = self._outputs[address]
        if command == _READ_SPAN:
            return [0, 0, output.span, 0]
        if command == _READ_CODE:
            code = output.code
            return [0, code >> 10, code >> 2 & 0xFF, (code & 0b11) << 6]
        raise TwinError(f"the twin's S4g answers no command {command:#06b}")


def _get_command(module: int, chip: int, data: bytearray) -> tuple[int, Address]:
    """Gets what a message to a module's DAC chip asks, and the output it asks it of."""
    # each chip has two DACs, and the module's outputs are wired to them in this order
    dac = {7: 0, 6: 1, 3: 2, 2: 3}[2 * chip + (data[0] >> 1 & 1)]
    return data[0] >> 4, (module, dac)
