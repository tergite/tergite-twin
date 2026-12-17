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

import math

import pytest

from tergite_twin.exc import TwinError
from tergite_twin.sequencer import parse_program, run_program


def run(text: str, nco_frequency: float = 0.0):
    return run_program(parse_program(text), nco_frequency)


def test_a_loop_runs_its_body_its_count_of_times():
    timeline = run(
        """
        move 3,R0
        body: play 0,1,20
         wait 80
         loop R0,@body
        stop
        """
    )

    assert [play.time for play in timeline.plays] == [0, 100, 200]
    assert timeline.duration == 300


@pytest.mark.parametrize(
    "body",
    [
        "reset_ph\n set_ph_delta 7\n set_freq 400\n play 0,1,20\n acquire 0,R1,40\n add R1,1,R1",
        # an averaged run takes its bins from the same one each shot
        "acquire 0,R1,20\n add R1,1,R1\n acquire 0,R1,20\n add R1,1,R1\n sub R1,2,R1",
        # phases that no reset stops
        "set_ph_delta 123456789\n set_awg_gain 9,9\n upd_param 8\n wait 93",
        # a sweep within each shot
        "move 5,R2\n move 0,R3\n in: add R3,9,R3\n set_awg_gain R3,R3\n play 0,0,8\n loop R2,@in",
    ],
)
def test_a_folded_run_expands_to_the_whole_one(body):
    program = parse_program(
        f"move 9,R0\n move 2,R1\n wait 12\n shot: {body}\n loop R0,@shot\n add R1,2,R1\n stop"
    )
    whole = run_program(program, 1.3e6)

    folded = run_program(program, 1.3e6, should_fold=True)

    assert folded.repeats[-1].count == 5
    expanded = folded.expand()
    assert expanded.duration == whole.duration
    assert expanded.plays == whole.plays
    assert expanded.acquisitions == whole.acquisitions
    for got, expected in zip(expanded.updates, whole.updates, strict=True):
        assert got._replace(nco_phase=0, nco_offset=0) == expected._replace(
            nco_phase=0, nco_offset=0
        )
        for phase in ("nco_phase", "nco_offset"):
            turn = getattr(got, phase) - getattr(expected, phase)
            assert math.remainder(turn, 2 * math.pi) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize(
    "body",
    [
        # a register that each shot sweeps
        "add R1,9,R1\n set_awg_gain R1,R1\n play 0,0,8",
        # the shot's own number
        "move R0,R2\n acquire 0,R2,8",
        # a branch on how far the bins are
        "acquire 0,R1,8\n add R1,1,R1\n jlt R1,5,@next\n move 0,R1\n next: nop",
        "acquire 0,R1,8\n add R1,1,R1\n cmp R1,5\n jb @next\n move 0,R1\n next: nop",
        # what the last shot set
        "upd_param 8\n set_awg_gain R0,R0",
    ],
)
def test_a_run_whose_shots_differ_is_not_folded(body):
    program = parse_program(
        f"move 9,R0\n move 2,R1\n shot: {body}\n loop R0,@shot\n stop"
    )

    assert run_program(program, should_fold=True) == run_program(program)


def test_parameters_take_effect_at_the_next_play_not_when_set():
    timeline = run(
        """
        set_awg_gain 16384,-16384
        wait 40
        play 0,0,4
        stop
        """
    )

    (update,) = timeline.updates
    assert update.time == 40
    assert update.gains == (0.5, -0.5)


def test_a_gain_from_a_register_is_its_low_16_bits_signed():
    timeline = run(
        """
        move 4160749568,R1
        asr R1,16,R2
        set_awg_gain R2,R2
        upd_param 4
        stop
        """
    )

    assert timeline.updates[0].gains == (-0.0625, -0.0625)


def test_the_nco_phase_runs_at_its_frequency_between_updates():
    timeline = run(
        """
        set_freq 100000000
        upd_param 4
        wait 6
        set_ph_delta 0
        upd_param 4
        stop
        """
    )

    first, second = timeline.updates
    assert first.nco_frequency == 25e6
    assert second.nco_phase - first.nco_phase == pytest.approx(
        2 * math.pi * 25e6 * 10e-9
    )


def test_a_phase_delta_of_a_quarter_of_its_steps_offsets_the_nco_a_quarter():
    timeline = run(
        """
        set_ph_delta 250000000
        upd_param 4
        stop
        """
    )

    assert timeline.updates[0].nco_phase == 0.0
    assert timeline.updates[0].nco_offset == pytest.approx(math.pi / 2)


def test_a_phase_reset_clears_the_accumulated_and_the_set_phase():
    timeline = run(
        """
        set_ph 100000000
        upd_param 100
        reset_ph
        upd_param 4
        stop
        """,
        nco_frequency=10e6,
    )

    assert timeline.updates[-1].nco_phase == 0.0


def test_a_negative_nco_frequency_is_read_as_twos_complement():
    timeline = run(
        """
        set_freq 4294967296
        set_freq -400000000
        upd_param 4
        stop
        """
    )

    assert timeline.updates[0].nco_frequency == -100e6


def test_acquisitions_go_to_the_bins_their_register_names():
    timeline = run(
        """
        move 0,R0
        move 2,R1
        next: acquire 0,R0,1000
         add R0,1,R0
         loop R1,@next
        acquire_weighed 1,7,2,3,500
        stop
        """
    )

    assert [(a.acquisition, a.bin, a.weights) for a in timeline.acquisitions] == [
        (0, 0, None),
        (0, 1, None),
        (1, 7, (2, 3)),
    ]
    assert [a.time for a in timeline.acquisitions] == [0, 1000, 2000]


def test_conditional_jumps_compare_unsigned():
    timeline = run(
        """
        move 4294967295,R0
        jge R0,5,@big
        play 0,0,4
        big: jlt R0,5,@end
        play 1,1,4
        end: stop
        """
    )

    assert [play.waveforms for play in timeline.plays] == [(1, 1)]


def test_a_loop_may_count_down_and_jump_while_its_count_is_not_zero():
    timeline = run(
        """
        move 3,R0
        body: play 0,1,20
         sub R0,1,R0
         jnz @body
        stop
        """
    )

    assert [play.time for play in timeline.plays] == [0, 20, 40]


@pytest.mark.parametrize(
    "a, b, taken",
    [
        (5, 5, {"jz", "jno", "jns", "jge", "jle", "jae", "jbe"}),
        (6, 5, {"jnz", "jno", "jns", "jg", "jge", "ja", "jae"}),
        (-1, 5, {"jnz", "jno", "js", "jl", "jle", "ja", "jae"}),
        (-(2**31), 1, {"jnz", "jo", "jns", "jl", "jle", "ja", "jae"}),
        (2**31 - 1, -1, {"jnz", "jo", "js", "jg", "jge", "jb", "jbe"}),
    ],
)
def test_jumps_after_a_comparison_are_taken_as_its_flags_say(a, b, taken):
    jumps = [
        "jz",
        "jnz",
        "jo",
        "jno",
        "js",
        "jns",
        "jg",
        "jge",
        "jl",
        "jle",
        "ja",
        "jae",
        "jb",
        "jbe",
    ]

    played = {
        jump: not run(
            f"""
            move {a},R0
            cmp R0,{b}
            {jump} @end
            play 0,0,4
            end: stop
            """
        ).plays
        for jump in jumps
    }

    assert {jump for jump, is_taken in played.items() if is_taken} == taken


@pytest.mark.parametrize(
    "instruction, expected",
    [
        ("sub 5,R0,R1", -12),
        ("asr R0,1,R1", -4),
        ("lsr R0,31,R1", 1),
        ("lsl R0,2,R1", -28),
        ("muls16 R0,3,R1", -21),
        ("mulu16 R0,1,R1", 65529),
        ("muls32l R0,3,R1", -21),
        ("muls32h R0,3,R1", -1),
        ("mulu32h R0,3,R1", 2),
    ],
)
def test_a_calculation_on_minus_seven_gives(instruction, expected):
    timeline = run(
        f"""
        move -7,R0
        {instruction}
        cmp R1,{expected}
        jz @right
        stop
        right: play 0,0,4
        stop
        """
    )

    assert len(timeline.plays) == 1


@pytest.mark.parametrize(
    "text, message",
    [
        ("play 0,0,4", "without a stop"),
        ("wait 2\nstop", "at least 4 ns"),
        ("acquire_ttl 0,0,1,4\nstop", "does not run acquire_ttl"),
        ("jmp @nowhere\nstop", "no label nowhere"),
        ("move 0,R64\nstop", "no register R64"),
        ("set_cond 1,1,0,4\nstop", "conditionally"),
        ("again: jmp @again", "without a stop"),
    ],
)
def test_a_program_the_twin_cannot_run_is_refused_with_why(text, message, monkeypatch):
    monkeypatch.setattr("tergite_twin.sequencer.q1.MAX_EXECUTED_INSTRUCTIONS", 1000)

    with pytest.raises(TwinError, match=message):
        run(text)
