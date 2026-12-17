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

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter
from qblox_instruments import SpiRack
from qblox_instruments.qcodes_drivers.spi_rack_modules import S4gModule

from tergite_twin.chip import TwinChip
from tergite_twin.exc import TwinError
from tergite_twin.instruments.component import Address, TwinComponent, get_modules
from tergite_twin.instruments.dacs import DACS, SpiRackDacs

# the modules of a rack that the twin has, as its driver names them
SpiModuleType = Literal["S4g"]
_MODULES = TypeAdapter(dict[Annotated[int, Field(ge=0, le=15)], SpiModuleType])


class TwinSpiRack(TwinComponent, SpiRack):
    """An SPI rack of a `TergiteTwin`, whose S4g modules bias the chip's couplers.

    Once its twin starts, it is qblox-instruments' `SpiRack` on simulated DACs, so whatever
    drives a rack drives it, and meets what it would on one: a current goes down to a step of
    its range and stops at the range's ends, a ramp takes its time, and a change of range moves
    a current that is not zero. Its driver starts without a module, until one is added. Stopping
    it leaves the currents on, and starting it again finds them. An output that biases no
    coupler moves nothing.
    """

    def __init__(
        self,
        chip: TwinChip,
        modules: Mapping[int, SpiModuleType],
        *,
        should_ramp_at_once: bool = False,
        is_restarted: bool = False,
    ) -> None:
        """Makes the rack.

        Args:
            chip: The chip it is wired to.
            modules: Each module's type, by its address in the rack.
            should_ramp_at_once: Whether a ramp ends as it starts, so that tests need not wait
                for it.
            is_restarted: Whether it was just switched on, with every output at 0 A in the range
                from 0 to 50 mA. The first change to a range with negative currents then takes
                an output to that range's lowest. An output otherwise starts at 0 A in the range
                from -25 to 25 mA, as calibrators leave it.

        Raises:
            TwinError: A module is not an S4g, or a rack has no such address.
        """
        modules = get_modules(_MODULES, modules)
        outputs = frozenset((m, dac) for m in modules for dac in range(DACS))
        super().__init__(chip, bias_outputs=outputs)
        self._module_types = modules
        self._should_ramp_at_once = should_ramp_at_once
        self._dacs = SpiRackDacs(outputs, self._send_current, is_restarted)

    def add_spi_module(
        self,
        address: int,
        module_type: SpiModuleType | type[S4gModule],
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Adds a module to the driver.

        Args:
            address: The module's address in the rack.
            module_type: Its type, or the driver's class of it.
            name: Its name; `module{address}` if None.
            kwargs: The driver's options of the module, such as `reset_currents`.

        Raises:
            TwinError: The rack has no such module at the address.
        """
        if module_type not in ("S4g", S4gModule) or address not in self._module_types:
            raise TwinError(
                f"{self!r} has no module {module_type} at address {address}, only "
                f"{self._module_types}"
            )
        # the driver's dummy of the module would not reach the DACs
        options = kwargs | {"is_dummy": False}
        super().add_spi_module(address, S4gModule, name, **options)
        if self._should_ramp_at_once:
            for channel in self._modules[address]._channels:  # pylint: disable=protected-access
                channel._set_current_ramp = channel.set_current_instant  # pylint: disable=protected-access

    def close(self) -> None:
        """Closes the rack, if it is open, and stops its ramps where they are."""
        if not self.is_started:
            return
        for module in self._modules.values():
            for channel in module._channels:  # pylint: disable=protected-access
                if channel._is_ramping:  # pylint: disable=protected-access
                    channel._ramp_thread.exit()  # pylint: disable=protected-access
                    channel._ramp_thread.join()  # pylint: disable=protected-access
        super().close()

    def set_current(self, output: Address, current: float) -> None:
        """Puts a current on an output without the driver, at the step nearest to it.

        Args:
            output: The output's module's address and its index there.
            current: The current, in amperes.
        """
        self._dacs.set_current(output, current)

    def _open(self, name: str) -> None:
        SpiRack.__init__(self, name, "twin", is_dummy=True)
        self.spi_rack.read_data = self._dacs.read_data
        self.spi_rack.write_data = self._dacs.write_data

    def _send_current(self, output: Address, current: float) -> None:
        if self._setup is not None:
            self._setup.send_current(self._short_name, output, current)
