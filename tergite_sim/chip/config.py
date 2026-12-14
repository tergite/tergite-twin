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

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Transmon(BaseModel):
    """A fixed-frequency transmon, as it is, not as its calibration finds it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    frequency: float = Field(
        gt=0, description="Of the transition from |0> to |1>, in Hz."
    )
    anharmonicity: float = Field(
        description="The frequency of |1> to |2> less that of |0> to |1>, in Hz; negative for a transmon."
    )
    rabi_frequency: float = Field(
        gt=0,
        description="The Rabi frequency, in Hz, of a resonant drive of amplitude 1 at the chip.",
    )
    t1: float = Field(gt=0, description="The relaxation time, in seconds.")
    t2: float = Field(gt=0, description="The dephasing time, in seconds.")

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


class ChipConfig(BaseModel):
    """The true parameters of a chip: its transmons and their resonators, by transmon name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transmons: dict[str, Transmon]
    resonators: dict[str, Resonator]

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
