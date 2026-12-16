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
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from tergite_twin.chip import ChipConfig
from tergite_twin.chip.cell import Cell, get_parked_energies
from tergite_twin.control import parse_program, run_program
from tergite_twin.control.setup import ModuleSetup, SequencerSetup
from tergite_twin.exc import TwinError
from tergite_twin.lab import AcquiredBins, Lab, readout
from tergite_twin.lab import lab as lab_module
from tergite_twin.lab.drive import Pulse, Tone, get_read_populations
from tergite_twin.lab.signals import SequencerOutput
from tergite_twin.tests.utils.cz import (
    CZ_FREQUENCY,
    get_coupled_chip,
    get_coupled_wiring,
    get_cz_envelope,
    get_cz_modules,
)
from tergite_twin.tests.utils.lab import (
    DRIVE_SLOT,
    PI_LENGTH,
    READOUT_LO,
    READOUT_SLOT,
    RESONATOR_FREQUENCY,
    SHOT_PERIOD,
    TRANSMON_FREQUENCY,
    get_chip,
    get_modules,
    get_modules_of_two_loops,
    get_wiring,
)


def read(amplitude: float, shots: int = 1, **kwargs) -> np.ndarray:
    """Gets the mean integration of each bin."""
    lab = Lab(get_chip(), get_wiring(), seed=0)
    acquired = lab.run(get_modules(amplitude, shots, **kwargs))[(READOUT_SLOT, 0)][0]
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
    lab = Lab(get_chip(), get_wiring(), seed=0)

    acquired = lab.run(get_modules(0.0, shots=6, bins=3))[(READOUT_SLOT, 0)][0]

    assert acquired.counts.tolist() == [2, 2, 2]


def test_the_readout_tone_far_from_the_resonator_passes_through():
    far = read(0.0, readout_frequency=6.0e9)[0]

    assert abs(read(1.0, readout_frequency=6.0e9)[0] - far) < 1e-3 * abs(far)


def test_a_feedline_noise_spreads_the_shots():
    lab = Lab(get_chip(), get_wiring(noise=0.01), seed=0)

    acquired = lab.run(get_modules(0.0, shots=4, bins=4))[(READOUT_SLOT, 0)][0]

    assert np.std(acquired.values) > 0


def test_an_acquisition_misses_what_is_still_in_flight():
    lab = Lab(get_chip(), get_wiring(delay=200), seed=0)

    acquired = lab.run(get_modules(0.0))[(READOUT_SLOT, 0)][0]

    assert abs(acquired.values[0]) == pytest.approx(0.8 * abs(read(0.0)[0]), rel=1e-2)


def test_repeated_readouts_integrate_as_each_does_alone(monkeypatch):
    modules = get_modules(
        0.5, shots=8, bins=8, readout_frequency=RESONATOR_FREQUENCY + 1e6
    )
    repeated = Lab(get_chip(), get_wiring(delay=40), seed=0).run(modules)
    monkeypatch.setattr(
        lab_module,
        "get_integration",
        lambda *args: readout.get_integration(*args[:6]),
    )

    alone = Lab(get_chip(), get_wiring(delay=40), seed=0).run(modules)

    key = (READOUT_SLOT, 0)
    np.testing.assert_allclose(repeated[key][0].values, alone[key][0].values, rtol=1e-9)


@pytest.mark.parametrize("input_offset", [0.0, 1e3])
def test_repeated_shots_acquire_what_they_do_when_each_is_run(
    monkeypatch, input_offset
):
    """Also where the readout's phase moves on from shot to shot, its two LOs apart"""
    modules = get_modules(0.5, shots=40, bins=64)
    modules[1] = dataclasses.replace(
        modules[1], input_frequencies={0: READOUT_LO + input_offset}
    )
    get_lab = partial(Lab, get_chip(), get_wiring(noise=1e-3, delay=40), seed=0)

    repeated, alone = run_with_and_without_folding(monkeypatch, get_lab, modules)

    np.testing.assert_array_equal(repeated.counts, alone.counts)
    np.testing.assert_allclose(repeated.values, alone.values, rtol=1e-9)


def test_repeated_shots_of_a_cz_acquire_what_they_do_when_each_is_run(monkeypatch):
    """Each shot's flux pulse starts at another phase of its carrier"""
    get_lab = partial(Lab, get_coupled_chip(), get_coupled_wiring(), seed=0)

    repeated, alone = run_with_and_without_folding(
        monkeypatch, get_lab, get_cz_modules(shots=40)
    )

    np.testing.assert_allclose(repeated.values, alone.values, rtol=1e-9)


def test_loops_of_shots_after_one_another_acquire_what_they_do_when_each_is_run(
    monkeypatch,
):
    """As bragi-quantum's, each of its own pulse, which one sequencer plays and another waits
    through, and which a time of flight and a relaxation that outlast a shot tie to the last"""
    modules = get_modules_of_two_loops(shots=40)
    get_lab = partial(Lab, get_chip(), get_wiring(noise=1e-3, delay=40), seed=0)

    repeated, alone = run_with_and_without_folding(monkeypatch, get_lab, modules)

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
    key = (READOUT_SLOT, 0)

    got = Lab(get_chip(), get_wiring(), seed=0).run(modules)[key][0]
    monkeypatch.setattr(
        lab_module, "run_program", lambda *args, **_: run_program(*args)
    )
    expected = Lab(get_chip(), get_wiring(), seed=0).run(modules)[key][0]

    np.testing.assert_array_equal(got.values, expected.values)


def run_with_and_without_folding(
    monkeypatch, get_lab: Callable[[], Lab], modules: list[ModuleSetup]
) -> tuple[AcquiredBins, AcquiredBins]:
    """Runs the modules on a lab, then on another like it that runs every shot."""
    programs = [s.program for module in modules for s in module.sequencers]
    assert all(run_program(program, should_fold=True).repeats for program in programs)
    key = (READOUT_SLOT, 0)
    repeated = get_lab().run(modules)[key][0]
    monkeypatch.setattr(
        lab_module, "run_program", lambda *args, **_: run_program(*args)
    )
    return repeated, get_lab().run(modules)[key][0]


def test_an_acquisition_into_a_bin_it_was_not_given_is_refused():
    modules = get_modules(0.0, shots=2, bins=2)
    readout = modules[1]
    starved = dataclasses.replace(readout.sequencers[0], bin_counts={0: 1})
    modules[1] = dataclasses.replace(readout, sequencers=(starved,))

    with pytest.raises(TwinError, match="bin 1"):
        Lab(get_chip(), get_wiring(), seed=0).run(modules)


def test_a_wiring_naming_a_missing_transmon_is_refused():
    wiring = get_wiring().model_copy(
        update={"drives": {"q9": get_wiring().drives["q0"]}}
    )

    with pytest.raises(TwinError, match="q9"):
        Lab(get_chip(), wiring)


def test_a_drive_module_on_another_slot_drives_nothing():
    modules = get_modules(1.0)
    modules[0] = dataclasses.replace(modules[0], slot=DRIVE_SLOT + 5)
    lab = Lab(get_chip(), get_wiring(), seed=0)

    acquired = lab.run(modules)[(READOUT_SLOT, 0)][0]

    assert acquired.values[0] == pytest.approx(
        read(0.0)[0] * acquired.counts[0], rel=1e-2
    )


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


def get_pi_pulse(name: str, start: int = 0) -> Pulse:
    transmon = get_coupled_chip().transmons[name]
    length = round(1 / (2 * transmon.rabi_frequency * 1e-9))
    return Pulse(name, Tone(start, np.ones(length, complex), transmon.frequency, 0.0))


def test_a_wiring_naming_a_coupler_the_chip_lacks_is_refused():
    coupled = get_coupled_chip()
    chip = ChipConfig(transmons=coupled.transmons, resonators=coupled.resonators)

    with pytest.raises(TwinError, match="couplers"):
        Lab(chip, get_coupled_wiring())


def test_pi_pulses_on_both_transmons_of_a_cell_at_once_excite_both():
    chip = get_coupled_chip()
    cell = Cell(chip.transmons, chip.couplers)

    populations = get_read_populations(
        cell, [get_pi_pulse("q0"), get_pi_pulse("q1")], [50]
    )

    both = [tuple(state) for state in cell.basis].index((1, 1, 0))
    assert populations[50][both] > 0.95


def test_a_flux_pulse_overlapping_a_drive_tone_is_refused():
    chip = get_coupled_chip()
    cell = Cell(chip.transmons, chip.couplers)
    flux = Pulse("c", Tone(10, get_cz_envelope(), CZ_FREQUENCY, 0.0))

    with pytest.raises(TwinError, match="flux pulse overlaps"):
        get_read_populations(cell, [get_pi_pulse("q0"), flux], [1000])


def get_biased_lab() -> Lab:
    """Gets a lab of the coupled chip whose coupler moves a hundredth of a flux quantum a mA."""
    chip = get_coupled_chip()
    coupler = chip.couplers["c"].model_copy(update={"flux_per_current": 10.0})
    return Lab(
        chip.model_copy(update={"couplers": {"c": coupler}}), get_coupled_wiring()
    )


def test_a_current_through_a_parked_coupler_moves_its_transmons_frequency():
    lab = get_biased_lab()
    coupler = lab.chip.couplers["c"]
    lab.set_current("c", 2e-3)

    cell = lab._get_cell(("q0",), (), [])

    first, second = (lab.chip.transmons[name] for name in coupler.transmons)
    moved = get_parked_energies(first, second, coupler, coupler.flux_offset + 0.02)
    frequency = cell._get_transitions(cell._hamiltonian)[0][0]
    assert frequency == pytest.approx(moved[1, 0], abs=1e3)
    assert abs(frequency - first.frequency) > 1e5


def test_two_driven_transmons_pick_up_their_parked_couplers_static_zz():
    lab = get_biased_lab()
    coupler = lab.chip.couplers["c"]
    first, second = (lab.chip.transmons[name] for name in coupler.transmons)
    parked = get_parked_energies(first, second, coupler, coupler.flux_offset)

    cell = lab._get_cell(("q0", "q1"), ("c",), [])

    energies = {
        tuple(state): cell._hamiltonian[i, i] for i, state in enumerate(cell.basis)
    }
    zz = energies[(1, 1)] - energies[(1, 0)] - energies[(0, 1)] + energies[(0, 0)]
    assert zz == pytest.approx(parked[1, 1] - parked[1, 0] - parked[0, 1], abs=1.0)
    assert abs(zz) > 1e3
