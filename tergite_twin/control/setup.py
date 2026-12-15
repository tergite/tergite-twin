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
"""What a module and its sequencers were sent before a run: programs, waveforms and settings."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from tergite_twin.control.q1 import Program


@dataclass(frozen=True)
class SequencerSetup:
    """A sequencer as it starts a run."""

    index: int
    program: Program
    waveforms: Mapping[int, np.ndarray]
    weights: Mapping[int, np.ndarray]
    bin_counts: Mapping[int, int]
    nco_frequency: float = 0.0
    nco_phase: float = 0.0
    should_phases_advance: bool = False
    is_modulated: bool = False
    is_demodulated: bool = False
    gains: tuple[float, float] = (1.0, 1.0)
    offsets: tuple[float, float] = (0.0, 0.0)
    integration_length: int = 1024
    outputs: tuple[int, ...] = ()
    inputs: tuple[int, ...] = ()


@dataclass(frozen=True)
class ModuleSetup:
    """An RF module as it starts a run, and those of its sequencers that run."""

    slot: int
    sequencers: tuple[SequencerSetup, ...]
    output_frequencies: Mapping[int, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    input_frequencies: Mapping[int, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    output_attenuations: Mapping[int, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    input_attenuations: Mapping[int, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
