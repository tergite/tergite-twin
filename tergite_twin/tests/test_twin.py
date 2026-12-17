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

import dataclasses
import sys
from collections.abc import Callable, Iterator
from functools import partial

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

from tergite_twin import TergiteTwin
from tergite_twin.exc import TwinError
from tergite_twin.sequencer import (
    AcquiredBins,
    ModuleSetup,
    acquisition,
    parse_program,
    run,
    run_program,
)
from tergite_twin.tests.utils.cz import (
    get_coupled_twin,
    get_cz_modules,
)
from tergite_twin.tests.utils.transmon import (
    DRIVE_SLOT,
    PI_LENGTH,
    READOUT_LO,
    RESONATOR_FREQUENCY,
    SHOT_PERIOD,
    TRANSMON_FREQUENCY,
    get_modules,
    get_modules_of_two_loops,
    get_twin,
    get_wiring,
    run_modules,
)


def read(amplitude: float, shots: int = 1, **kwargs) -> np.ndarray:
    """Gets the mean integration of each bin."""
    twin = get_twin()
    acquired = run_modules(twin, get_modules(amplitude, shots, **kwargs))
    return acquired.values / acquired.counts


def test_a_pi_pulse_moves_the_readout_away_from_the_ground_state():
    ground, excited = read(0.0)[0], read(1.0)[0]

    assert abs(excited - ground) > 0.1 * abs(ground)


def test_a_half_pi_pulse_reads_half_way_on_average():
    ground, excited = read(0.0)[0], read(1.0)[0]

    half = read(0.5, shots=400)[0]

    assert abs(half - (ground + excited) / 2) < 0.15 * abs(excited - ground)


def test_a_drive_off_resonance_does_not_excite():
    assert read(1.0, drive_frequency=TRANSMON_FREQUENCY + 300e6)[0] == pytest.approx(
        read(0.0)[0], rel=1e-2
    )


def test_shots_accumulate_into_their_bins_in_turn():
    twin = get_twin()

    acquired = run_modules(twin, get_modules(0.0, shots=6, bins=3))

    assert acquired.counts.tolist() == [2, 2, 2]


def test_the_readout_tone_far_from_the_resonator_passes_through():
    far = read(0.0, readout_frequency=6.0e9)[0]

    assert abs(read(1.0, readout_frequency=6.0e9)[0] - far) < 1e-3 * abs(far)


def test_a_feedline_noise_spreads_the_shots():
    twin = get_twin(get_wiring(noise=0.01))

    acquired = run_modules(twin, get_modules(0.0, shots=4, bins=4))

    assert np.std(acquired.values) > 0


def test_an_acquisition_misses_what_is_still_in_flight():
    twin = get_twin(get_wiring(delay=200))

    acquired = run_modules(twin, get_modules(0.0))

    assert abs(acquired.values[0]) == pytest.approx(0.8 * abs(read(0.0)[0]), rel=1e-2)


def test_repeated_readouts_integrate_as_each_does_alone(monkeypatch):
    modules = get_modules(
        0.5, shots=8, bins=8, readout_frequency=RESONATOR_FREQUENCY + 1e6
    )
    repeated = run_modules(get_twin(get_wiring(delay=40)), modules)
    monkeypatch.setattr(
        run,
        "get_integration",
        lambda *args: acquisition.get_integration(*args[:5]),
    )

    alone = run_modules(get_twin(get_wiring(delay=40)), modules)

    np.testing.assert_allclose(repeated.values, alone.values, rtol=1e-9)


@pytest.mark.parametrize("input_offset", [0.0, 1e3])
def test_repeated_shots_acquire_what_they_do_when_each_is_run(
    monkeypatch, input_offset
):
    """Also where the readout's phase moves on from shot to shot, its two LOs apart"""
    modules = get_modules(0.5, shots=40, bins=64)
    modules[1] = dataclasses.replace(
        modules[1], input_frequencies={0: READOUT_LO + input_offset}
    )
    get_one = partial(get_twin, get_wiring(noise=1e-3, delay=40))

    repeated, alone = run_with_and_without_folding(monkeypatch, get_one, modules)

    np.testing.assert_array_equal(repeated.counts, alone.counts)
    np.testing.assert_allclose(repeated.values, alone.values, rtol=1e-9)


def test_repeated_shots_of_a_cz_acquire_what_they_do_when_each_is_run(monkeypatch):
    """Each shot's flux pulse starts at another phase of its carrier"""
    get_one = get_coupled_twin

    repeated, alone = run_with_and_without_folding(
        monkeypatch, get_one, get_cz_modules(shots=40)
    )

    np.testing.assert_allclose(repeated.values, alone.values, rtol=1e-9)


def test_loops_of_shots_after_one_another_acquire_what_they_do_when_each_is_run(
    monkeypatch,
):
    """As bragi-quantum's, each of its own pulse, which one sequencer plays and another waits
    through, and which a time of flight and a relaxation that outlast a shot tie to the last"""
    modules = get_modules_of_two_loops(shots=40)
    get_one = partial(get_twin, get_wiring(noise=1e-3, delay=40))

    repeated, alone = run_with_and_without_folding(monkeypatch, get_one, modules)

    assert repeated.counts.tolist() == [1] * 80
    np.testing.assert_allclose(repeated.values, alone.values, rtol=1e-9)


def test_a_repeat_one_sequencer_lacks_is_run_shot_by_shot(monkeypatch):
    """The drive sweeps its amplitude from shot to shot while the readout repeats"""
    modules = get_modules(0.5, shots=40, bins=64)
    (drive,) = modules[0].sequencers
    swept = parse_program(
        f"""
        move 40,R0
        move 0,R1
        shot: wait_sync 4
         set_awg_gain R1,R1
         play 0,1,{PI_LENGTH}
         add R1,800,R1
         wait {SHOT_PERIOD - PI_LENGTH}
         loop R0,@shot
        stop
        """
    )
    modules[0] = dataclasses.replace(
        modules[0], sequencers=(dataclasses.replace(drive, program=swept),)
    )

    got = run_modules(get_twin(), modules)
    monkeypatch.setattr(run, "run_program", lambda *args, **_: run_program(*args))
    expected = run_modules(get_twin(), modules)

    np.testing.assert_array_equal(got.values, expected.values)


def run_with_and_without_folding(
    monkeypatch, get_one: Callable[[], TergiteTwin], modules: list[ModuleSetup]
) -> tuple[AcquiredBins, AcquiredBins]:
    """Runs the modules on a twin, then on another like it that runs every shot."""
    programs = [s.program for module in modules for s in module.sequencers]
    assert all(run_program(program, should_fold=True).repeats for program in programs)
    repeated = run_modules(get_one(), modules)
    monkeypatch.setattr(run, "run_program", lambda *args, **_: run_program(*args))
    return repeated, run_modules(get_one(), modules)


def test_an_acquisition_into_a_bin_it_was_not_given_is_refused():
    modules = get_modules(0.0, shots=2, bins=2)
    readout = modules[1]
    starved = dataclasses.replace(readout.sequencers[0], bin_counts={0: 1})
    modules[1] = dataclasses.replace(readout, sequencers=(starved,))

    with pytest.raises(TwinError, match="bin 1"):
        run_modules(get_twin(), modules)


def test_a_drive_module_on_another_slot_drives_nothing():
    modules = get_modules(1.0)
    modules[0] = dataclasses.replace(modules[0], slot=DRIVE_SLOT + 5)
    twin = get_twin()

    acquired = run_modules(twin, modules)

    assert acquired.values[0] == pytest.approx(
        read(0.0)[0] * acquired.counts[0], rel=1e-2
    )


@pytest.fixture
def host_blas_threads() -> Iterator[set[int]]:
    """Gives the host two BLAS threads, for as long as the test runs."""
    with threadpool_limits(limits=2, user_api="blas"):
        threads = get_blas_threads()
        if not threads and sys.platform == "darwin":
            pytest.skip("threadpoolctl cannot limit Accelerate, the BLAS of macOS")
        yield threads


def test_a_run_keeps_blas_to_one_thread_and_gives_the_host_its_own_back(
    monkeypatch, host_blas_threads
):
    twin = get_twin()
    draw_levels = twin.chip.draw_levels
    threads_in_run = []

    def draw_levels_and_record(*args):
        threads_in_run.append(get_blas_threads())
        return draw_levels(*args)

    monkeypatch.setattr(twin.chip, "draw_levels", draw_levels_and_record)

    run_modules(twin, get_modules(1.0))

    assert threads_in_run == [{1}]
    assert get_blas_threads() == host_blas_threads == {2}


def test_a_run_that_raises_gives_the_host_its_blas_threads_back(
    monkeypatch, host_blas_threads
):
    twin = get_twin()
    threads_in_run = []

    def record_and_raise(*_):
        threads_in_run.append(get_blas_threads())
        raise TwinError("no levels")

    monkeypatch.setattr(twin.chip, "draw_levels", record_and_raise)

    with pytest.raises(TwinError, match="no levels"):
        run_modules(twin, get_modules(1.0))

    assert threads_in_run == [{1}]
    assert get_blas_threads() == host_blas_threads == {2}


def get_blas_threads() -> set[int]:
    """Gets how many threads each loaded BLAS uses."""
    return {
        library["num_threads"]
        for library in threadpool_info()
        if library["user_api"] == "blas"
    }
