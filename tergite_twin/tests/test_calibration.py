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
"""The coupled chip calibrated from rough guesses, coupler and qubits, up to a Bell state.

Every value is measured as a lab measures it, on schedules the compiler of `tests.utils.compiler` makes and the
qcodes driver uploads, and checked against the chip's true one, which only the twin knows.
"""

from functools import partial

import numpy as np
import pytest
from qcodes import Instrument

from tergite_twin.chip import ChipConfig
from tergite_twin.chip.cell import get_parked_energies
from tergite_twin.chip.flux import get_coupler_frequency
from tergite_twin.instruments import TwinSpiRack
from tergite_twin.tests.utils.calibration import (
    CONTROL,
    PAIR,
    TARGET,
    Bench,
    find_crossings,
    find_cz_pulse,
    find_discriminators,
    find_local_phase,
    find_pi_amplitude,
    find_resonator,
    find_resonator_crossing,
    find_t1,
    find_transmon,
    measure_bell_parities,
    measure_conditional_phase,
    refine_cz_pulse,
    refine_transmon,
)
from tergite_twin.tests.utils.compiler import drag, get_parameter, set_parameters
from tergite_twin.tests.utils.cz import get_coupled_chip
from tergite_twin.tests.utils.scheduler import (
    get_coupled_cluster,
    get_coupled_device,
    get_coupled_lab,
)
from tergite_twin.tests.utils.spi_rack import get_dac

# the coupler's flux without a current, as a stray field leaves it, and what an ampere adds
STRAY_FLUX = 0.2
FLUX_PER_CURRENT = 100.0
# where the coupler is to be parked, between its sweet spot and its crossings of the qubits
PARKED_FLUX = 0.25
# over more than a flux quantum, from one crossing of the control to the third
CURRENTS = np.arange(-6.6e-3, 5.4e-3, 0.25e-3)
# over the coupler's crossings of both resonators, at which it is far from both transmons
RESONATOR_CURRENTS = np.arange(-0.9e-3, 0.0, 0.025e-3)
READOUT_ERRORS = {CONTROL: 1.3e6, TARGET: -1.1e6}
FREQUENCY_ERRORS = {CONTROL: -7e6, TARGET: 6e6}
# the drive LO above the qubit, as the simulated devices of tergite-backend have it
LO_OFFSET = 100e6
PULSE_LENGTH = 80e-9
# quantify's DRAG pulse is cut this many standard deviations from its middle
DRAG_SIGMAS = 4
CZ_FREQUENCY_GUESS = 369.5e6
# of the quarter turn before each reading of the Bell state, in degrees; None for no turn
BASES = (None, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0)

pytestmark = pytest.mark.slow


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """The driver's assembler writes into the working directory"""
    monkeypatch.chdir(tmp_path)
    lab = get_coupled_lab(get_biased_chip())
    yield Bench(lab, get_coupled_cluster(lab), get_coupled_device(LO_OFFSET))
    Instrument.close_all()


def test_a_coupled_pair_is_calibrated_from_rough_guesses_to_a_bell_state(bench):
    chip = bench.lab.chip
    set_rough_guesses(bench)

    for name in PAIR:
        readout = find_resonator(bench, name)
        set_parameters(bench.device.get_element(name), {"clock_freqs.readout": readout})
        assert readout == pytest.approx(chip.resonators[name].frequency, abs=1e5)

    flux_per_current, current = calibrate_coupler(bench)
    flux = STRAY_FLUX + FLUX_PER_CURRENT * current
    assert flux_per_current == pytest.approx(FLUX_PER_CURRENT, rel=0.02)
    assert flux == pytest.approx(PARKED_FLUX, abs=0.005)

    for name, frequency in get_true_frequencies(chip, flux).items():
        t1 = calibrate_transmon(bench, name)
        transmon = bench.device.get_element(name)
        assert get_parameter(transmon, "clock_freqs.f01") == pytest.approx(
            frequency, abs=2e4
        )
        assert get_parameter(transmon, "rxy.amp180") == pytest.approx(
            get_true_pi_amplitude(chip.transmons[name].rabi_frequency), rel=0.03
        )
        assert t1 == pytest.approx(chip.transmons[name].t1, rel=0.2)

    bench.discriminators = find_discriminators(bench)
    bench.cz = find_cz_pulse(bench, CZ_FREQUENCY_GUESS)
    bench.cz = refine_cz_pulse(bench)
    assert measure_conditional_phase(bench) == pytest.approx(180, abs=12)

    bench.local_phases = {name: find_local_phase(bench, name) for name in PAIR}
    parities = measure_bell_parities(bench, BASES)
    assert parities == pytest.approx([get_bell_parity(b) for b in BASES], abs=0.25)


@pytest.mark.parametrize("name", PAIR)
def test_a_sweep_of_the_couplers_current_finds_where_it_crosses_a_resonator(
    bench, name
):
    coupler, resonator = bench.lab.chip.couplers["c"], bench.lab.chip.resonators[name]
    dac = get_dac(TwinSpiRack("rack", bench.lab))

    crossing = find_resonator_crossing(bench, name, dac, RESONATOR_CURRENTS)

    flux = STRAY_FLUX + FLUX_PER_CURRENT * crossing
    assert get_coupler_frequency(coupler, flux) == pytest.approx(
        resonator.frequency, abs=15e6
    )


def get_biased_chip() -> ChipConfig:
    """Gets the coupled chip with its coupler off where it is to be parked, and a bias to move it."""
    chip = get_coupled_chip()
    bias = {"flux_offset": STRAY_FLUX, "flux_per_current": FLUX_PER_CURRENT}
    coupler = chip.couplers["c"].model_copy(update=bias)
    return chip.model_copy(update={"couplers": {"c": coupler}})


def set_rough_guesses(bench: Bench) -> None:
    """Sets each transmon's frequencies off its true ones, and how long its pulses last."""
    for name in PAIR:
        transmon = bench.device.get_element(name)
        readout = get_parameter(transmon, "clock_freqs.readout")
        f01 = get_parameter(transmon, "clock_freqs.f01")
        set_parameters(
            transmon,
            {
                "clock_freqs.readout": readout + READOUT_ERRORS[name],
                "clock_freqs.f01": f01 + FREQUENCY_ERRORS[name],
                "rxy.duration": PULSE_LENGTH,
            },
        )


def calibrate_coupler(bench: Bench) -> tuple[float, float]:
    """Finds the flux of a current through the coupler, and parks it.

    Its frequency is symmetric about every half flux quantum, so the middles of its crossings of
    the control are half a flux quantum apart, the first its sweet spot.

    Returns:
        The flux an ampere adds, in flux quanta, and the current it is parked with, in amperes.
    """
    f01 = find_transmon(bench, CONTROL, width=15e6)
    set_parameters(bench.device.get_element(CONTROL), {"clock_freqs.f01": f01})
    crossings = find_crossings(bench, CURRENTS)
    sweet_spot, half_quantum = (crossings[:-1] + crossings[1:]) / 2
    flux_per_current = 0.5 / (half_quantum - sweet_spot)
    current = sweet_spot + PARKED_FLUX / flux_per_current
    bench.lab.set_current("c", current)
    return flux_per_current, current


def calibrate_transmon(bench: Bench, name: str) -> float:
    """Finds a transmon's frequency and pi pulse, sets them on its device, and returns its T1."""
    transmon = bench.device.get_element(name)
    for path, find in (
        ("clock_freqs.f01", partial(find_transmon, width=15e6)),
        ("rxy.amp180", find_pi_amplitude),
        ("clock_freqs.f01", refine_transmon),
    ):
        set_parameters(transmon, {path: find(bench, name)})
    return find_t1(bench, name)


def get_true_frequencies(chip: ChipConfig, flux: float) -> dict[str, float]:
    """Gets each transmon's frequency, in Hz, as the coupler parked at a flux leaves it."""
    first, second = (chip.transmons[name] for name in PAIR)
    energies = get_parked_energies(first, second, chip.couplers["c"], flux)
    return {CONTROL: energies[1, 0], TARGET: energies[0, 1]}


def get_true_pi_amplitude(rabi_frequency: float) -> float:
    """Gets the amplitude at which the area of quantify's DRAG pulse is half a turn."""
    times = np.arange(0, PULSE_LENGTH, 1e-9)
    envelope = drag(times, 1.0, 0.0, duration=PULSE_LENGTH, nr_sigma=DRAG_SIGMAS).real
    return 1 / (2 * rabi_frequency * envelope.sum() * 1e-9)


def get_bell_parity(basis: float | None) -> float:
    """Gets the parity of the circuit of `measure_bell_parities` on ideal qubits."""
    half = get_rotation(90, 90)
    state = np.zeros(4, dtype=complex)
    state[0] = 1
    state = np.diag([1, 1, 1, -1]) @ np.kron(half, half) @ state
    state = np.kron(np.eye(2), get_rotation(-90, 90)) @ state
    if basis is not None:
        turn = get_rotation(90, basis)
        state = np.kron(turn, turn) @ state
    return float(abs(state) ** 2 @ [1, -1, -1, 1])


def get_rotation(theta: float, phi: float) -> np.ndarray:
    """Gets the matrix of quantify's `Rxy`, its angles in degrees."""
    half, axis = np.radians(theta) / 2, np.radians(phi)
    off_diagonal = -1j * np.sin(half)
    return np.array(
        [
            [np.cos(half), off_diagonal * np.exp(-1j * axis)],
            [off_diagonal * np.exp(1j * axis), np.cos(half)],
        ]
    )
