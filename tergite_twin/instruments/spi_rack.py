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
"""A twin of a Qblox SPI rack: qblox-instruments' own driver, its currents those of a lab."""

from collections.abc import Mapping
from typing import Any

from qblox_instruments import SpiRack
from qblox_instruments.qcodes_drivers.spi_rack_modules import S4gModule

from tergite_twin.exc import TwinError
from tergite_twin.lab import Lab


class TwinSpiRack(SpiRack):
    """An SPI rack whose S4g modules bias the couplers of a lab's chip, as its wiring says.

    It is qblox-instruments' `SpiRack` in all but its modules, so whatever drives a rack drives
    it. The currents are the lab's: a rack that is closed leaves them, and one opened after it
    finds them. A ramp ends at once. An output that biases no coupler takes a current and moves
    nothing.
    """

    def __init__(self, name: str, lab: Lab) -> None:
        """Makes the rack, without a module until one is added.

        Args:
            name: The instrument's name, unique among qcodes instruments.
            lab: The chip whose couplers it biases, and its wiring.
        """
        self._lab = lab
        super().__init__(name, "twin", is_dummy=True)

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
        super().add_spi_module(address, _TwinS4gModule, name, **kwargs)


class _TwinS4gModule(S4gModule):
    """An S4g module whose outputs' currents are those of the couplers they bias."""

    def __init__(
        self,
        parent: TwinSpiRack,
        name: str,
        address: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent, name, address, **(kwargs | {"is_dummy": True}))
        wired = {
            line.dac: coupler
            for coupler, line in parent.lab.wiring.biases.items()
            if line.module == address
        }
        # the driver's dummy keeps its outputs' currents in a list, whose place the lab's take
        self.api._currents = _LabCurrents(parent.lab, wired)  # pylint: disable=protected-access
        for channel in self._channels:
            channel._set_current_ramp = channel.set_current_instant  # pylint: disable=protected-access
        if kwargs.get("reset_currents"):
            self.set_dacs_zero()


class _LabCurrents(dict[int, float]):
    """The currents of a module's outputs by index, those that bias a coupler kept in the lab."""

    def __init__(self, lab: Lab, wired: Mapping[int, str]) -> None:
        super().__init__()
        self._lab = lab
        self._wired = wired

    def __missing__(self, dac: int) -> float:
        return self._lab.get_current(self._wired[dac]) if dac in self._wired else 0.0

    def __setitem__(self, dac: int, current: float) -> None:
        if dac in self._wired:
            self._lab.set_current(self._wired[dac], float(current))
        else:
            super().__setitem__(dac, current)
