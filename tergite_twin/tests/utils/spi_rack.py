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
"""The SPI rack's outputs, as the driver hands them out."""

from qblox_instruments.qcodes_drivers.spi_rack_modules import S4gDacChannel

from tergite_twin.instruments import TwinSpiRack
from tergite_twin.tests.utils.cz import BIAS


def get_dac(rack: TwinSpiRack, dac: int = BIAS.dac) -> S4gDacChannel:
    """Gets an output of a module it adds to the rack, as the driver leaves one; by default the
    one that biases the coupler of `tests.utils.cz`."""
    rack.add_spi_module(BIAS.module, "S4g")
    module = rack.instrument_modules[f"module{BIAS.module}"]
    return module.instrument_modules[f"dac{dac}"]
