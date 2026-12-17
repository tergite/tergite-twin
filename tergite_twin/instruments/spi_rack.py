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
"""A twin of a Qblox SPI rack: qblox-instruments' own driver on simulated DACs."""

import math
from typing import Any

from qblox_instruments import SpiRack
from qblox_instruments.qcodes_drivers.spi_rack_modules import S4gModule

from tergite_twin.exc import TwinError
from tergite_twin.lab import Lab
from tergite_twin.lab.bias import BiasOutput
from tergite_twin.wiring import BiasLine

_MODULES, _DACS = 16, 4
# the commands of the S4g's DAC chips, LTC2758s, that its driver sends
_WRITE_SPAN, _WRITE_CODE, _UPDATE = 0b0010, 0b0011, 0b0100
_WRITE_SPAN_AND_UPDATE, _WRITE_CODE_AND_UPDATE = 0b0110, 0b0111
_READ_SPAN, _READ_CODE = 0b1100, 0b1101


class TwinSpiRack(SpiRack):
    """An SPI rack whose S4g modules bias the couplers of a lab's chip, as its wiring says.

    It is qblox-instruments' `SpiRack` and `S4gModule` on simulated DACs, so whatever drives a
    rack drives it, and meets what it would on one: a current goes down to a step of its range
    and stops at the range's ends, a ramp takes its time, and a change of range moves a current
    that is not zero. The outputs are the lab's: a rack that is closed leaves their currents, and
    one opened after it finds them. An output that biases no coupler moves nothing.
    """

    def __init__(
        self,
        name: str,
        lab: Lab,
        *,
        should_ramp_at_once: bool = False,
        is_restarted: bool = False,
    ) -> None:
        """Makes the rack, without a module until one is added.

        Args:
            name: The instrument's name, unique among qcodes instruments.
            lab: The chip whose couplers it biases, and its wiring.
            should_ramp_at_once: Whether a ramp ends as it starts, so that tests need not wait
                for it.
            is_restarted: Whether the rack was just switched on, which takes every output to 0 A
                in the range from 0 to 50 mA. The first change to a range with negative currents
                then takes an output to that range's lowest. An output otherwise starts at 0 A in
                the range from -25 to 25 mA, as calibrators leave it.
        """
        self._lab = lab
        self._should_ramp_at_once = should_ramp_at_once
        super().__init__(name, "twin", is_dummy=True)
        dacs = _Dacs(lab)
        self.spi_rack.read_data = dacs.read_data
        self.spi_rack.write_data = dacs.write_data
        if is_restarted:
            dacs.reset()

    @property
    def lab(self) -> Lab:
        """The chip whose couplers it biases, and its wiring."""
        return self._lab

    def add_spi_module(
        self, address: int, module_type: Any, name: str | None = None, **kwargs: Any
    ) -> None:
        """Adds a module to the driver.

        Args:
            address: The module's address in the rack.
            module_type: Its type, `"S4g"` or the driver's class of it.
            name: Its name; `module{address}` if None.
            kwargs: The driver's options of the module, such as `reset_currents`.

        Raises:
            TwinError: The module is not an S4g.
        """
        if module_type not in ("S4g", S4gModule):
            raise TwinError(f"the twin has no SPI module {module_type}, only the S4g")
        # the driver's dummy of the module would not reach the DACs
        options = kwargs | {"is_dummy": False}
        super().add_spi_module(address, S4gModule, name, **options)
        if self._should_ramp_at_once:
            for channel in self._modules[address]._channels:  # pylint: disable=protected-access
                channel._set_current_ramp = channel.set_current_instant  # pylint: disable=protected-access

    def close(self) -> None:
        """Closes the rack, which stops its ramps where they are."""
        for module in self._modules.values():
            for channel in module._channels:  # pylint: disable=protected-access
                if channel._is_ramping:  # pylint: disable=protected-access
                    channel._ramp_thread.exit()  # pylint: disable=protected-access
                    channel._ramp_thread.join()  # pylint: disable=protected-access
        super().close()


class _Dacs:
    """The DAC chips of the rack's S4g modules, as the modules' driver talks to them over SPI."""

    def __init__(self, lab: Lab) -> None:
        self._lab = lab
        self._couplers = {line: name for name, line in lab.wiring.biases.items()}

    def reset(self) -> None:
        """Takes every output to what it holds when the rack is switched on."""
        for module in range(_MODULES):
            for dac in range(_DACS):
                line = BiasLine(module=module, dac=dac)
                self._lab.bias_outputs[line] = BiasOutput(span=0, code=0)
                if line in self._couplers:
                    self._lab.set_current(self._couplers[line], 0.0)

    def write_data(
        self, module: int, chip: int, _mode: int, _speed: int, data: bytearray
    ) -> None:
        """Takes a command that writes an output's range or code, or puts them on the output."""
        command, line = _get_command(module, chip, data)
        output = self._get_output(line)
        if command in (_WRITE_SPAN, _WRITE_SPAN_AND_UPDATE):
            output.next_span = data[2]
        elif command in (_WRITE_CODE, _WRITE_CODE_AND_UPDATE):
            output.next_code = data[1] << 10 | data[2] << 2 | data[3] >> 6
        if command in (_UPDATE, _WRITE_SPAN_AND_UPDATE, _WRITE_CODE_AND_UPDATE):
            output.update()
            if line in self._couplers:
                self._lab.set_current(self._couplers[line], output.current)

    def read_data(
        self, module: int, chip: int, _mode: int, _speed: int, data: bytearray
    ) -> list[int]:
        """Answers with the range or the code an output holds, not those written to come."""
        command, line = _get_command(module, chip, data)
        output = self._get_output(line)
        if command == _READ_SPAN:
            return [0, 0, output.span, 0]
        if command == _READ_CODE:
            code = output.code
            return [0, code >> 10, code >> 2 & 0xFF, (code & 0b11) << 6]
        raise TwinError(f"the twin's S4g answers no command {command:#06b}")

    def _get_output(self, line: BiasLine) -> BiasOutput:
        """Gets an output, at its coupler's current if that was set on the lab since."""
        output = self._lab.bias_outputs.setdefault(line, BiasOutput())
        if line in self._couplers:
            current = self._lab.get_current(self._couplers[line])
            if not math.isclose(current, output.current, abs_tol=1e-12):
                output.set_current(current)
        return output


def _get_command(module: int, chip: int, data: bytearray) -> tuple[int, BiasLine]:
    """Gets what a message to a module's DAC chip asks, and the output it asks it of."""
    # each chip has two DACs, and the module's outputs are wired to them in this order
    dac = {7: 0, 6: 1, 3: 2, 2: 3}[2 * chip + (data[0] >> 1 & 1)]
    return data[0] >> 4, BiasLine(module=module, dac=dac)
