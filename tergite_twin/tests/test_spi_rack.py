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
"""Tests of the twin SPI rack, driven as bragi-quantum and tergite-autocalibration drive one."""

import time

import pytest
from qblox_instruments.qcodes_drivers.spi_rack_modules import (
    D5aModule,
    S4gDacChannel,
    S4gModule,
)
from qcodes import Instrument, validators

from tergite_twin import TergiteTwin
from tergite_twin.exc import TwinError
from tergite_twin.instruments import TwinSpiRack
from tergite_twin.tests.utils.cz import (
    BIAS,
    RACK_NAME,
    get_coupled_chip,
    get_coupled_twin,
)
from tergite_twin.tests.utils.spi_rack import get_dac

# of an output in the range from -25 to 25 mA
STEP = 50e-3 / 2**18


@pytest.fixture(autouse=True)
def close_instruments():
    yield
    Instrument.close_all()


@pytest.fixture
def twin() -> TergiteTwin:
    return get_twin()


def test_a_ramp_takes_its_time_to_reach_the_coupler_its_output_biases(twin):
    dac = get_ramping_dac(twin.components[RACK_NAME])
    dac.ramp_rate(1e-3)

    start = time.monotonic()
    dac.current(1e-4)
    was_ramping = dac.is_ramping()
    wait_for_ramp(dac)

    assert was_ramping
    assert time.monotonic() - start >= 0.1
    assert dac.current() == pytest.approx(1e-4, abs=STEP)
    assert twin.get_current("c") == dac.current()


def test_a_ramp_ends_at_once_if_the_rack_is_told_so():
    twin = get_twin(should_ramp_at_once=True)
    dac = get_ramping_dac(twin.components[RACK_NAME])

    dac.current(1e-3)

    assert not dac.is_ramping()
    assert twin.get_current("c") == pytest.approx(1e-3, abs=STEP)


def test_a_closed_rack_stops_its_ramps_where_they_are(twin):
    rack = twin.components[RACK_NAME]
    get_ramping_dac(rack).current(1e-3)
    time.sleep(0.1)

    rack.close()
    left = twin.get_current("c")
    time.sleep(0.1)

    assert 0 < left < 1e-3
    assert twin.get_current("c") == left


def test_a_current_goes_down_to_a_step_of_its_range(twin):
    dac = get_dac(twin.components[RACK_NAME])
    current = 1234.5 * STEP

    dac.current(current)

    assert dac.stepsize() == STEP
    assert twin.get_current("c") == pytest.approx(1234 * STEP, abs=STEP / 1000)


@pytest.mark.parametrize(
    "span, current, expected",
    [
        ("range_min_bi", 30e-3, 25e-3),
        ("range_min_bi", -30e-3, -25e-3),
        ("range_max_bi", 30e-3, 30e-3),
        ("range_max_uni", -1e-3, 0.0),
    ],
)
def test_a_current_stops_at_the_ends_of_its_range(twin, span, current, expected):
    dac = get_dac(twin.components[RACK_NAME])
    dac.span(span)

    dac.current(current)

    assert twin.get_current("c") == pytest.approx(expected, abs=2 * STEP)


def test_a_change_of_range_moves_a_current_that_is_not_zero(twin):
    """The driver scales the current by the range the output had, as that is what it reads"""
    dac = get_dac(twin.components[RACK_NAME])
    dac.span("range_max_bi")
    dac.current(2e-3)

    dac.span("range_min_bi")

    assert twin.get_current("c") == pytest.approx(1e-3, abs=2 * STEP)


def test_the_first_negative_range_of_a_restarted_rack_takes_its_lowest_current():
    twin = get_twin(is_restarted=True)
    dac = get_dac(twin.components[RACK_NAME])
    restarted = twin.get_current("c")

    dac.span("range_min_bi")

    assert restarted == 0.0
    assert twin.get_current("c") == -25e-3


def test_an_output_that_biases_no_coupler_moves_none(twin):
    dac = get_dac(twin.components[RACK_NAME], BIAS.dac + 1)

    dac.current(1e-3)

    assert dac.current() == pytest.approx(1e-3, abs=STEP)
    assert twin.get_current("c") == 0.0


def test_a_rack_opened_again_finds_its_outputs_as_it_was_closed_with_them(twin):
    rack = twin.components[RACK_NAME]
    dac = get_dac(rack)
    dac.span("range_max_bi")
    dac.current(1e-3)
    left = twin.get_current("c")
    rack.close()

    rack.start()
    dac = get_dac(rack)

    assert dac.span() == "range_max_bi"
    assert dac.current() == left == twin.get_current("c")


@pytest.mark.parametrize("current", [1e-3, -1e-3, 30e-3])
def test_a_rack_finds_the_current_set_without_it_and_leaves_it(twin, current):
    twin.set_current("c", current)

    dac = get_dac(twin.components[RACK_NAME])

    assert dac.current() == pytest.approx(current, abs=STEP)
    assert twin.get_current("c") == current


@pytest.mark.parametrize("should_add_again", [True, False])
def test_a_rack_takes_its_currents_to_zero(twin, should_add_again):
    twin.set_current("c", 1e-3)
    rack = twin.components[RACK_NAME]
    rack.add_spi_module(BIAS.module, S4gModule, reset_currents=should_add_again)

    if not should_add_again:
        rack.set_dacs_zero()

    assert twin.get_current("c") == pytest.approx(0.0, abs=1e-12)


def test_a_current_outside_the_dacs_limits_is_refused_and_leaves_the_coupler(
    twin,
):
    dac = get_ramping_dac(twin.components[RACK_NAME])

    with pytest.raises(ValueError, match="invalid"):
        dac.current(5e-3)

    assert twin.get_current("c") == 0.0


@pytest.mark.parametrize("module_type", ["D5a", D5aModule])
def test_a_module_that_is_no_current_source_is_refused(twin, module_type):
    with pytest.raises(TwinError, match="has no module"):
        twin.components[RACK_NAME].add_spi_module(BIAS.module, module_type)


def test_a_module_the_rack_lacks_is_not_added(twin):
    with pytest.raises(TwinError, match=f"at address {BIAS.module + 1}"):
        twin.components[RACK_NAME].add_spi_module(BIAS.module + 1, "S4g")


@pytest.mark.parametrize(
    "modules, message", [({3: "D5a"}, "3: .* not 'D5a'"), ({16: "S4g"}, "16: ")]
)
def test_a_rack_is_not_made_with_a_module_the_twin_lacks(modules, message):
    with pytest.raises(TwinError, match=message):
        TwinSpiRack(get_coupled_chip(), modules)


def get_twin(**options: bool) -> TergiteTwin:
    """Gets a started twin of the coupled chip and a rack of the options."""
    twin = get_coupled_twin(**options)
    twin.start()
    return twin


def get_ramping_dac(rack: TwinSpiRack) -> S4gDacChannel:
    """Gets an output of the rack's module set up as the calibrators set theirs up."""
    channel = get_dac(rack)
    channel.span("range_min_bi")
    channel.current.vals = validators.Numbers(min_value=-3.1e-3, max_value=3.1e-3)
    channel.ramping_enabled(True)
    channel.ramp_rate(300e-6)
    channel.ramp_max_step(1e-6)
    return channel


def wait_for_ramp(dac: S4gDacChannel) -> None:
    """Waits until an output's ramp ends."""
    while dac.is_ramping():
        time.sleep(0.01)
