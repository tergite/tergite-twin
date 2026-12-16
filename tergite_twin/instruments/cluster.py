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
"""A twin of a Qblox cluster: qblox-instruments' own driver, its modules wired to a lab."""

from collections.abc import Mapping
from typing import Any

from qblox_instruments import Cluster, ClusterType

from tergite_twin.exc import TwinError
from tergite_twin.instruments.module import TwinModuleTransport
from tergite_twin.lab import Lab

_PLAYABLE = frozenset(
    {
        ClusterType.CLUSTER_QCM,
        ClusterType.CLUSTER_QCM_RF,
        ClusterType.CLUSTER_QRM,
        ClusterType.CLUSTER_QRM_RF,
    }
)


class TwinCluster(Cluster):
    """A cluster whose modules play their sequencers on a lab's chip.

    It is qblox-instruments' `Cluster` in all but its transport, so whatever drives a cluster
    drives it: the instrument coordinator, the compiler's settings and programs, the driver.
    """

    def __init__(
        self,
        name: str,
        lab: Lab,
        modules: Mapping[int, ClusterType],
        *,
        should_phases_advance: bool = False,
    ) -> None:
        """Makes the cluster.

        Args:
            name: The instrument's name, unique among qcodes instruments.
            lab: The chip and its wiring that the modules drive.
            modules: Each module's type, by slot.
            should_phases_advance: Whether a sequencer's NCO runs ahead by a phase set on
                it, as Qblox documents and qblox-scheduler's swept pulse phases need. By
                default it lags by the phase, as quantify-scheduler's `Rz` needs.

        Raises:
            TwinError: A module is not one the twin can play.
        """
        unknown = sorted(
            slot for slot, kind in modules.items() if kind not in _PLAYABLE
        )
        if unknown:
            raise TwinError(f"the twin cannot play the modules in slots {unknown}")
        self._lab = lab
        super().__init__(name, dummy_cfg=dict(modules))
        # the driver keeps no state of its own in a module's transport, so the twins take
        # the dummies' places once it has found the modules
        twins = self._transport._modules  # pylint: disable=protected-access
        # from 1.x on, the driver talks to each module on a connection of its own
        has_connections = hasattr(self, "_destroy_mod_handles")
        for slot, module_type in modules.items():
            if has_connections:
                self._destroy_mod_handles(slot)
            replaced = twins[str(slot)]
            twins[str(slot)] = TwinModuleTransport(
                module_type, slot, self._run_pending, should_phases_advance
            )
            if has_connections:
                self._create_mod_handles(slot)
                _close_event_loop(replaced)

    @property
    def lab(self) -> Lab:
        """The chip and its wiring that the modules drive."""
        return self._lab

    def _run_pending(self) -> None:
        """Runs every module's started sequencers together on the lab, and writes their bins."""
        twins = [
            twin
            for twin in self._transport._modules.values()  # pylint: disable=protected-access
            if isinstance(twin, TwinModuleTransport)
        ]
        setups = [setup for setup in (twin.pop_started() for twin in twins) if setup]
        if not setups:
            return
        bins = self._lab.run(setups)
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
