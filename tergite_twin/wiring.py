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
"""The cables between the cluster and the chip, as the lab wired them.

It is written apart from the compiler's hardware configuration, on purpose: a hardware
configuration that names the wrong output then drives the wrong line, as it would in the lab.
"""

import math
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Port(BaseModel):
    """An RF output or input of a cluster's module, and the gain of the cable on it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slot: int = Field(ge=1, description="The module's slot in the cluster.")
    index: int = Field(ge=0, description="The output's or input's index on the module.")
    gain: float = Field(
        default=0.0,
        description="The cable's gain in dB, attenuators and amplifiers together.",
    )

    @property
    def amplitude_gain(self) -> float:
        """The factor by which the cable scales an amplitude."""
        return math.pow(10.0, self.gain / 20.0)


class Feedline(BaseModel):
    """A readout feedline: the resonators hanging on it, and where it meets the cluster."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transmons: tuple[str, ...] = Field(
        min_length=1, description="The transmons whose resonators hang on it."
    )
    source: Port = Field(description="The output that drives it, its gain to the chip.")
    sink: Port = Field(description="The input it reaches, its gain from the chip.")
    noise: float = Field(
        default=0.0,
        ge=0,
        description="The standard deviation of the I, and of the Q, that the input averages "
        "over a microsecond, in full-scale units.",
    )
    delay: int = Field(
        default=0,
        ge=0,
        description="The time of flight from its output to its input, in ns.",
    )


class FluxLine(BaseModel):
    """A coupler's flux line: the RF output that drives it, through a mixer that brings it down."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    port: Port = Field(description="The output that drives it, its gain to the chip.")
    mixer_frequency: float = Field(
        gt=0,
        description="The frequency of the local oscillator that mixes the output down, in Hz.",
    )


class BiasLine(BaseModel):
    """A coupler's DC bias: the output of an SPI rack's S4g module whose current it takes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    module: int = Field(ge=0, description="The module's address in the rack.")
    dac: int = Field(ge=0, lt=4, description="The output's index on the module.")


class Wiring(BaseModel):
    """How a cluster, and the SPI rack beside it, are wired to a chip."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    drives: dict[str, Port] = Field(
        description="The output that drives each transmon's drive line, by transmon name."
    )
    feedlines: tuple[Feedline, ...]
    fluxes: dict[str, FluxLine] = Field(
        default_factory=dict,
        description="The flux line of each coupler, by coupler name.",
    )
    biases: dict[str, BiasLine] = Field(
        default_factory=dict,
        description="The DC bias of each coupler, by coupler name.",
    )

    @model_validator(mode="after")
    def check_feedlines(self) -> Self:
        """Requires each transmon on one feedline at most.

        Returns:
            The wiring.

        Raises:
            ValueError: A transmon hangs on two feedlines.
        """
        transmons = [transmon for line in self.feedlines for transmon in line.transmons]
        repeated = sorted({t for t in transmons if transmons.count(t) > 1})
        if repeated:
            raise ValueError(f"the transmons {repeated} hang on more than one feedline")
        return self

    @model_validator(mode="after")
    def check_biases(self) -> Self:
        """Requires an output of the SPI rack to bias one coupler at most.

        Returns:
            The wiring.

        Raises:
            ValueError: Two couplers take the current of one output.
        """
        lines = list(self.biases.values())
        shared = sorted(
            name for name, line in self.biases.items() if lines.count(line) > 1
        )
        if shared:
            raise ValueError(f"the couplers {shared} share an output of the SPI rack")
        return self
