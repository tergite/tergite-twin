# This code is part of Tergite
#
# (C) Copyright Pontus Vikstål (2024)
# (C) Copyright Adilet Tuleouv (2024)
# (C) Copyright Stefan Hill (2024)
# (C) Copyright Martin Ahindura (2024)
# (C) Copyright Chalmers Next Labs AB (2026)
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
#
# Modified from tergite-backend
# (https://github.com/tergite/tergite-backend), file:
#   libs/device_parameters/dtos.py
"""The true parameters of a chip, which its calibration does not see."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# where a drive's carrier goes by a positive phase shift
PhaseDirection = Literal["ahead", "behind"]


class Transmon(BaseModel):
    """A fixed-frequency transmon, as it is, not as its calibration finds it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    frequency: float = Field(
        gt=0,
        description="Of the transition from |0> to |1>, in Hz, with its couplers at their "
        "flux offsets.",
    )
    anharmonicity: float = Field(
        description="The frequency of |1> to |2> less that of |0> to |1>, in Hz, with its "
        "couplers at their flux offsets; negative for a transmon."
    )
    rabi_frequency: float = Field(
        gt=0,
        description="The Rabi frequency, in Hz, of a resonant drive of amplitude 1 at the chip.",
    )
    t1: float = Field(gt=0, description="The relaxation time, in seconds.")
    t2: float = Field(gt=0, description="The dephasing time, in seconds.")
    phase_direction: PhaseDirection = Field(
        default="behind",
        description="Where its drive's carrier goes by a positive phase shift: ahead, as "
        "Qblox documents, or behind, as quantify-scheduler's `Rz` needs.",
    )

    @model_validator(mode="after")
    def check_t2(self) -> Self:
        """Requires a T2 no longer than twice the T1.

        Returns:
            The transmon.

        Raises:
            ValueError: t2 is longer than twice t1.
        """
        if self.t2 > 2 * self.t1:
            raise ValueError(f"t2 {self.t2} is longer than twice t1 {self.t1}")
        return self


class Resonator(BaseModel):
    """A transmon's readout resonator, a hanger on its feedline.

    Its dip moves with its transmon's level, and towards its bare frequency as the readout
    grows stronger.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    frequency: float = Field(
        gt=0,
        description="Of its dip with its transmon in |0>, at a weak readout, in Hz.",
    )
    dispersive_shift: float = Field(
        description="The shift of its dip, in Hz, with its transmon in |1>; twice that in |2>."
    )
    bare_frequency: float = Field(
        gt=0,
        description="Of its dip at a readout too strong for the transmon to shift it, in Hz.",
    )
    critical_amplitude: float = Field(
        gt=0,
        description="The amplitude at the chip at which its dip is half way to its bare frequency.",
    )
    internal_quality: float = Field(gt=0)
    coupling_quality: float = Field(gt=0)


class Coupler(BaseModel):
    """A flux-tunable coupler, a transmon of a SQUID between two transmons."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transmons: tuple[str, str] = Field(description="The transmons it couples.")
    max_frequency: float = Field(
        gt=0, description="Of its transition from |0> to |1> at zero flux, in Hz."
    )
    asymmetry: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Of its SQUID's junctions: the part of its Josephson energy left at half a "
        "flux quantum; 0 for a symmetric SQUID.",
    )
    anharmonicity: float = Field(description="In Hz; negative for a transmon.")
    couplings: tuple[float, float] = Field(
        description="Its exchange coupling to each of its transmons, in their order, in Hz."
    )
    t1: float | None = Field(
        default=None,
        gt=0,
        description="Its relaxation time, in seconds; None if it does not decay.",
    )
    t2: float | None = Field(
        default=None,
        gt=0,
        description="Its dephasing time, in seconds; None with its t1.",
    )
    flux_offset: float = Field(
        default=0.0,
        description="Its flux, in flux quanta, without a current or a pulse.",
    )
    flux_per_current: float = Field(
        default=0.0, description="The flux, in flux quanta, of an ampere of DC current."
    )
    flux_per_amplitude: float = Field(
        description="The flux, in flux quanta, of an amplitude of 1 on its flux line at the chip."
    )

    @model_validator(mode="after")
    def check_coupler(self) -> Self:
        """Requires two distinct transmons, and a T2 with its T1, no longer than twice it.

        Returns:
            The coupler.

        Raises:
            ValueError: It couples a transmon to itself, has one of t1 and t2 alone, or t2 is
                longer than twice t1.
        """
        if self.transmons[0] == self.transmons[1]:
            raise ValueError(f"a coupler couples two transmons, not {self.transmons}")
        if self.t1 is None or self.t2 is None:
            if self.t1 is not None or self.t2 is not None:
                raise ValueError("a coupler takes its t1 and t2 together, or neither")
        elif self.t2 > 2 * self.t1:
            raise ValueError(f"t2 {self.t2} is longer than twice t1 {self.t1}")
        return self


class ChipConfig(BaseModel):
    """The true parameters of a chip: its transmons and their resonators, by transmon name, and its couplers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transmons: dict[str, Transmon]
    resonators: dict[str, Resonator]
    couplers: dict[str, Coupler] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_resonators(self) -> Self:
        """Requires a resonator for each transmon and a transmon for each resonator.

        Returns:
            The chip.

        Raises:
            ValueError: A transmon has no resonator, or a resonator no transmon.
        """
        if set(self.transmons) != set(self.resonators):
            raise ValueError(
                f"the transmons {sorted(self.transmons)} and the resonators "
                f"{sorted(self.resonators)} must be the same names"
            )
        return self

    @model_validator(mode="after")
    def check_couplers(self) -> Self:
        """Requires each coupler's transmons on the chip.

        Returns:
            The chip.

        Raises:
            ValueError: A coupler couples a transmon the chip lacks.
        """
        for name, coupler in self.couplers.items():
            missing = sorted(set(coupler.transmons) - set(self.transmons))
            if missing:
                raise ValueError(
                    f"the coupler {name} couples transmons {missing} the chip lacks"
                )
        return self
