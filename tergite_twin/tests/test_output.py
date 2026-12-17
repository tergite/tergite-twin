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

import numpy as np
import pytest

from tergite_twin.sequencer import SequencerSetup, parse_program, run_program
from tergite_twin.sequencer.output import SequencerOutput


def test_static_gains_and_offsets_wrap_the_dynamic_ones():
    program = parse_program(
        """
        set_awg_gain 16384,16384
        set_awg_offs 8192,0
        play 0,1,4
        stop
        """
    )
    sequencer = SequencerSetup(
        index=0,
        program=program,
        waveforms={0: np.ones(4), 1: np.ones(4)},
        weights={},
        bin_counts={},
        gains=(0.5, 1.0),
        offsets=(0.1, 0.0),
    )

    baseband = SequencerOutput(sequencer, run_program(program)).get_baseband(0, 4)

    assert baseband[0] == pytest.approx(0.5 * (0.5 + 0.25) + 0.1 + 0.5j)


def test_the_nco_turns_the_output_at_its_frequency():
    program = parse_program("set_awg_offs 8192,0\nupd_param 8\nstop")
    sequencer = SequencerSetup(
        index=0,
        program=program,
        waveforms={},
        weights={},
        bin_counts={},
        nco_frequency=125e6,
        is_modulated=True,
    )

    output = SequencerOutput(sequencer, run_program(program, 125e6)).get_output(0, 8)

    assert output[2] == pytest.approx(0.25j)
