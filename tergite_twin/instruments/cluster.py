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
"""A twin of a Qblox cluster: qblox-instruments' own driver, its modules' programs played by the twin."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from qblox_instruments import Cluster, ClusterType

from tergite_twin.instruments.config import ClusterConfig
from tergite_twin.instruments.module import TwinModuleTransport
from tergite_twin.sequencer import AcquiredBins, ModuleSetup
from tergite_twin.sequencer.run import SequencerKey

# plays a run of the cluster's sequencers, and gets their bins
Play = Callable[
    [Sequence[ModuleSetup]], Mapping[SequencerKey, Mapping[int, AcquiredBins]]
]


class TwinCluster(Cluster):
    """A driver's connection to the twin's cluster.

    It is qblox-instruments' `Cluster` in all but its transport, so whatever drives a cluster
    drives it: the instrument coordinator, the compiler's settings and programs, the driver.

    `TergiteTwin.connect_cluster` makes it.
    """

    def __init__(self, config: ClusterConfig, play: Play) -> None:
        """Connects to the cluster.

        Args:
            config: The cluster.
            play: Plays the sequencers that the driver started, and gets what they acquired.
        """
        self._play = play
        modules = {
            slot: ClusterType[f"CLUSTER_{kind}"]
            for slot, kind in config.modules.items()
        }
        super().__init__(config.name, dummy_cfg=modules)
        # the driver keeps no state of its own in a module's transport, so the twins take
        # the dummies' places once it has found the modules
        twins = self._transport._modules  # pylint: disable=protected-access
        # from 1.x on, the driver talks to each module on a connection of its own
        has_connections = hasattr(self, "_destroy_mod_handles")
        for slot, module_type in modules.items():
            if has_connections:
                self._destroy_mod_handles(slot)
            replaced = twins[str(slot)]
            twins[str(slot)] = TwinModuleTransport(module_type, slot, self._run_pending)
            if has_connections:
                self._create_mod_handles(slot)
                _close_event_loop(replaced)

    def _run_pending(self) -> None:
        """Plays every module's started sequencers together, and writes their bins."""
        twins = [
            twin
            for twin in self._transport._modules.values()  # pylint: disable=protected-access
            if isinstance(twin, TwinModuleTransport)
        ]
        setups = [setup for setup in (twin.pop_started() for twin in twins) if setup]
        if not setups:
            return
        bins = self._play(setups)
        for twin in twins:
            for (slot, sequencer), acquisitions in bins.items():
                if slot == twin.slot:
                    twin.write_bins(sequencer, acquisitions)


def _close_event_loop(transport: Any) -> None:
    """Closes the event loop a transport made for itself, which the driver leaves open."""
    loop = transport._loop  # pylint: disable=protected-access
    is_shared = transport._loop_threaded  # pylint: disable=protected-access
    if not is_shared and not loop.is_running():
        loop.close()
