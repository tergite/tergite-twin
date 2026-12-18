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
"""Tests of a twin's components: how they start and stop, and what wiring they allow."""

import dataclasses

import numpy as np
import pytest
from qblox_instruments import Cluster
from qcodes import Instrument

from tergite_twin import TergiteTwin
from tergite_twin.chip import TwinChip
from tergite_twin.exc import TwinError
from tergite_twin.instruments import TwinCluster, TwinSpiRack
from tergite_twin.sequencer import ModuleSetup
from tergite_twin.tests.utils.cz import (
    BIAS,
    COUPLED_MODULES,
    RACK_NAME,
    get_coupled_chip,
    get_coupled_twin,
    get_coupled_wiring,
)
from tergite_twin.tests.utils.transmon import (
    CLUSTER_NAME,
    DRIVE_SLOT,
    MODULES,
    READER,
    get_chip,
    get_modules,
    get_twin,
    get_wiring,
    run_modules,
)
from tergite_twin.wiring import Port, Wiring


@pytest.fixture(autouse=True)
def close_instruments():
    yield
    Instrument.close_all()


def test_a_component_is_the_instrument_of_its_name_while_the_twin_runs():
    twin = get_twin()

    with twin:
        cluster = twin.components[CLUSTER_NAME]
        assert Cluster.find_instrument(CLUSTER_NAME) is cluster
        assert cluster.module2.is_qrm_type

    assert not Instrument.exist(CLUSTER_NAME)


def test_a_stopped_twin_starts_again_on_the_same_chip():
    twin = get_coupled_twin()
    rack = twin.components[RACK_NAME]
    for _ in range(2):
        twin.start()
        rack.add_spi_module(BIAS.module, "S4g")
        twin.set_current("c", 1e-3)
        twin.stop()

    twin.start()

    assert twin.components[CLUSTER_NAME].module1.is_qcm_type
    assert twin.get_current("c") == 1e-3


def test_a_started_twin_opens_what_a_program_closed():
    twin = get_coupled_twin()
    twin.start()
    rack = twin.components[RACK_NAME]
    Instrument.find_instrument(CLUSTER_NAME).close()

    twin.start()

    assert twin.components[CLUSTER_NAME].is_started
    assert twin.components[RACK_NAME] is rack and rack.is_started


def test_a_twin_starts_all_of_its_components_or_none():
    twin = get_coupled_twin()
    other = Instrument(RACK_NAME)

    with pytest.raises(TwinError, match=f"named {RACK_NAME} is open"):
        twin.start()

    assert not Instrument.exist(CLUSTER_NAME)
    assert Instrument.find_instrument(RACK_NAME) is other


def test_a_component_that_is_not_started_says_so():
    cluster = get_twin().components[CLUSTER_NAME]

    assert not hasattr(cluster, "module1")
    with pytest.raises(AttributeError, match="unless it is started"):
        cluster.module1.sequencer0  # noqa: B018


def test_a_component_of_no_twin_does_not_start():
    with pytest.raises(TwinError, match="component of a TergiteTwin"):
        TwinCluster(get_chip(), MODULES).start()


def test_an_error_in_the_block_stops_the_twin():
    with pytest.raises(KeyError), get_twin():
        raise KeyError

    assert not Instrument.exist(CLUSTER_NAME)


@pytest.mark.parametrize(
    "update, message",
    [
        ({"component": "other"}, "none of the components"),
        ({"component": RACK_NAME}, "which has only"),
        ({"slot": 9}, "output 0 of module 9 of cluster"),
        ({"index": 2}, "output 2 of module 1 of cluster"),
    ],
)
def test_a_drive_from_where_no_output_is_is_refused(update, message):
    wiring = get_coupled_wiring()
    port = wiring.drives["q0"].model_copy(update=update)

    with pytest.raises(TwinError, match=message):
        rewire(get_coupled_chip(), drives=wiring.drives | {"q0": port})


def test_a_feedline_to_a_module_without_inputs_is_refused():
    (line,) = get_coupled_wiring().feedlines
    sink = line.sink.model_copy(update={"slot": DRIVE_SLOT})

    with pytest.raises(TwinError, match="input 0 of module 1"):
        rewire(get_coupled_chip(), feedlines=(line.model_copy(update={"sink": sink}),))


@pytest.mark.parametrize("update", [{"module": 3}, {"component": CLUSTER_NAME}])
def test_a_bias_from_where_no_dac_is_is_refused(update):
    with pytest.raises(TwinError, match="the bias of c to bias output"):
        rewire(get_coupled_chip(), biases={"c": BIAS.model_copy(update=update)})


def test_a_wiring_to_what_the_chip_lacks_is_refused():
    wiring = get_coupled_wiring()
    coupled = get_coupled_chip()
    uncoupled = TwinChip(
        coupled.transmons, coupled.resonators, noise_seed=coupled.noise_seed
    )

    with pytest.raises(TwinError, match="transmons \\['q9'\\]"):
        rewire(coupled, drives=wiring.drives | {"q9": wiring.drives["q0"]})
    with pytest.raises(TwinError, match="couplers \\['c'\\]"):
        rewire(uncoupled)


@pytest.mark.parametrize("kind", ["biases", "feedlines"])
def test_two_lines_on_one_dac_or_input_are_refused(kind):
    wiring = get_coupled_wiring()
    (line,) = wiring.feedlines
    shared = {
        "biases": {"c": BIAS, "d": BIAS},
        "feedlines": [
            line.model_copy(update={"transmons": (name,)}) for name in ("q0", "q1")
        ],
    }[kind]

    with pytest.raises(ValueError, match="with another line"):
        Wiring(**(dict(wiring) | {kind: shared}))


def test_components_of_different_chips_are_refused():
    components = {
        CLUSTER_NAME: TwinCluster(get_chip(), MODULES),
        RACK_NAME: TwinSpiRack(get_chip(), {}),
    }

    with pytest.raises(TwinError, match="different chips"):
        TergiteTwin(components, get_wiring())


def test_components_that_do_not_make_one_setup_are_refused():
    cluster = TwinCluster(get_chip(), MODULES)

    with pytest.raises(TwinError, match="at least one"):
        TergiteTwin({}, get_wiring())
    with pytest.raises(TwinError, match="several of the names"):
        TergiteTwin({CLUSTER_NAME: cluster, "other": cluster}, get_wiring())
    with pytest.raises(TwinError, match="underscores"):
        TergiteTwin({"my-cluster": cluster}, get_wiring())
    TergiteTwin({CLUSTER_NAME: cluster}, get_wiring())
    with pytest.raises(TwinError, match="another twin"):
        TergiteTwin({CLUSTER_NAME: cluster}, get_wiring())


def test_two_clusters_drive_and_read_one_chip_as_one_does():
    drive, readout = get_modules(1.0, shots=20)
    expected = run_modules(get_twin(), [drive, readout])

    acquired = get_split_twin().run({"driver": [drive], "reader": [readout]})

    np.testing.assert_array_equal(
        acquired[("reader", *READER[1:])][0].values, expected.values
    )


def test_modules_of_two_clusters_in_one_slot_are_told_apart():
    drive, readout = get_modules(1.0, shots=20)
    drive = dataclasses.replace(drive, slot=readout.slot)

    acquired = get_split_twin(readout.slot).run(
        {"driver": [drive], "reader": [readout]}
    )

    expected = run_modules(get_twin(), get_modules(1.0, shots=20))
    np.testing.assert_array_equal(
        acquired[("reader", *READER[1:])][0].values, expected.values
    )


def test_a_reading_on_one_cluster_runs_what_every_cluster_started(monkeypatch):
    twin = get_split_twin()
    twin.start()
    runs: list[dict[str, list[ModuleSetup]]] = []
    monkeypatch.setattr(twin, "run", lambda modules: runs.append(modules) or {})
    program = {"waveforms": {}, "weights": {}, "acquisitions": {}, "program": "stop"}
    for name, slot in (("driver", DRIVE_SLOT), ("reader", READER[1])):
        module = twin.components[name].modules[slot - 1]
        module.sequencer0.sequence(program)
        module.arm_sequencer(0)
        module.start_sequencer(0)

    twin.components["reader"].modules[READER[1] - 1].get_acquisitions(0)

    (modules,) = runs
    assert {name: [s.slot for s in setups] for name, setups in modules.items()} == {
        "driver": [DRIVE_SLOT],
        "reader": [READER[1]],
    }


def rewire(chip: TwinChip, **changes: object) -> TergiteTwin:
    """Gets a twin of the chip, its cluster and rack wired as the coupled chip's but for changes."""
    wiring = get_coupled_wiring()
    return TergiteTwin(
        {
            CLUSTER_NAME: TwinCluster(chip, COUPLED_MODULES),
            RACK_NAME: TwinSpiRack(chip, {BIAS.module: "S4g"}),
        },
        wiring.model_copy(update=changes),
    )


def get_split_twin(drive_slot: int = DRIVE_SLOT) -> TergiteTwin:
    """Gets a twin whose chip one cluster drives, from a slot, and another reads."""
    chip, wiring = get_chip(), get_wiring()
    (line,) = wiring.feedlines
    port = line.sink.model_copy(update={"component": "reader"})
    return TergiteTwin(
        {
            "driver": TwinCluster(chip, {drive_slot: "QCM_RF"}),
            "reader": TwinCluster(chip, {READER[1]: "QRM_RF"}),
        },
        Wiring(
            drives={"q0": Port(component="driver", slot=drive_slot, index=0)},
            feedlines=(line.model_copy(update={"source": port, "sink": port}),),
        ),
    )
