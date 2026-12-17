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
"""The cables between a twin's components and its chip, as they are laid.

It is written apart from the compiler's hardware configuration, on purpose: a hardware
configuration that names the wrong output then drives the wrong line, as it would in the lab.
"""

import math
from collections import Counter
from typing import Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Port(BaseModel):
    """An RF output or input of a cluster's module, and the gain of the cable on it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component: str = Field(
        description="The cluster's name among the twin's components."
    )
    slot: int = Field(ge=1, description="The module's slot in the cluster.")
    index: int = Field(ge=0, description="The output's or input's index on the module.")
    gain: float = Field(
        default=0.0,
        description="The cable's gain in dB, attenuators and amplifiers together.",
    )

    @property
    def address(self) -> tuple[int, int]:
        """The slot and the index on it."""
        return self.slot, self.index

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

    component: str = Field(description="The rack's name among the twin's components.")
    module: int = Field(ge=0, description="The module's address in the rack.")
    dac: int = Field(ge=0, description="The output's index on the module.")

    @property
    def address(self) -> tuple[int, int]:
        """The module's address and the output's index on it."""
        return self.module, self.dac


class Cable(NamedTuple):
    """A cable from a component's connector to a line of the chip."""

    line: str
    component: str
    connector: Literal["output", "input", "bias output"]
    address: tuple[int, int]


class Wiring(BaseModel):
    """How the clusters and SPI racks of a twin are wired to its chip."""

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
    def check_connectors(self) -> Self:
        """Requires one cable at most on an input, and on an output of an SPI rack.

        An RF output may be split between lines.

        Returns:
            The wiring.

        Raises:
            ValueError: Two feedlines share an input, or two couplers an output of a rack.
        """
        counts = Counter(cable[1:] for cable in self.get_cables())
        for cable in self.get_cables():
            if cable.connector != "output" and counts[cable[1:]] > 1:
                raise ValueError(
                    f"{cable.line} shares {cable.connector} {cable.address} of "
                    f"{cable.component} with another line"
                )
        return self

    def get_cables(self) -> list[Cable]:
        """Gets every cable.

        Returns:
            The cables, each with what it goes to, named for an error's message.
        """
        cables = [
            Cable(f"the drive line of {name}", port.component, "output", port.address)
            for name, port in self.drives.items()
        ]
        for line in self.feedlines:
            name = f"the feedline of {', '.join(line.transmons)}"
            cables += [
                Cable(name, line.source.component, "output", line.source.address),
                Cable(name, line.sink.component, "input", line.sink.address),
            ]
        cables += [
            Cable(
                f"the flux line of {name}",
                line.port.component,
                "output",
                line.port.address,
            )
            for name, line in self.fluxes.items()
        ]
        cables += [
            Cable(f"the bias of {name}", line.component, "bias output", line.address)
            for name, line in self.biases.items()
        ]
        return cables
