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

from typing import Any

from qblox_instruments import SpiRack
from qblox_instruments.qcodes_drivers.spi_rack_modules import S4gModule

from tergite_twin.exc import TwinError
from tergite_twin.instruments.config import SpiRackConfig
from tergite_twin.instruments.dacs import SpiRackDacs


class TwinSpiRack(SpiRack):
    """A driver's connection to the twin's SPI rack, whose S4g modules bias the chip's couplers.

    It is qblox-instruments' `SpiRack` and `S4gModule` on simulated DACs, so whatever drives a
    rack drives it, and meets what it would on one: a current goes down to a step of its range
    and stops at the range's ends, a ramp takes its time, and a change of range moves a current
    that is not zero. Closing it leaves the currents on, and one opened after it finds them. An
    output that biases no coupler moves nothing.

    `TergiteTwin.connect_spi_rack` makes it.
    """

    def __init__(self, config: SpiRackConfig, dacs: SpiRackDacs) -> None:
        """Connects to the rack, without a module until one is added.

        Args:
            config: The rack.
            dacs: Its DACs.
        """
        self._should_ramp_at_once = config.should_ramp_at_once
        super().__init__(config.name, "twin", is_dummy=True)
        self.spi_rack.read_data = dacs.read_data
        self.spi_rack.write_data = dacs.write_data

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
