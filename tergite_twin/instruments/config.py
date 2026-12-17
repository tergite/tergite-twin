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
"""What a cluster and an SPI rack are made of, as plain data."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ModuleType = Literal["QCM", "QCM_RF", "QRM", "QRM_RF"]


class ClusterConfig(BaseModel):
    """A Qblox cluster: its name, and the module in each of its slots."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(
        default="cluster",
        description="The instrument's name, which the compiler's hardware configuration "
        "knows it by.",
    )
    modules: dict[int, ModuleType] = Field(
        description="Each module's type, by slot, as the hardware configuration names it."
    )


class SpiRackConfig(BaseModel):
    """A Qblox SPI rack, whose S4g modules are added through its driver."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(default="spi_rack", description="The instrument's name.")
    should_ramp_at_once: bool = Field(
        default=False,
        description="Whether a ramp ends as it starts, so that tests need not wait for it.",
    )
    is_restarted: bool = Field(
        default=False,
        description="Whether it was just switched on, with every output at 0 A in the range "
        "from 0 to 50 mA. The first change to a range with negative currents then takes an "
        "output to that range's lowest. An output otherwise starts at 0 A in the range from "
        "-25 to 25 mA, as calibrators leave it.",
    )
