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

from qblox_instruments import Cluster, ClusterType

from tergite_sim.exc import SimError
from tergite_sim.instruments.module import TwinModuleTransport
from tergite_sim.lab import Lab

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

    def __init__(self, name: str, lab: Lab, modules: Mapping[int, ClusterType]) -> None:
        """Makes the cluster.

        Args:
            name: The instrument's name, unique among qcodes instruments.
            lab: The chip and its wiring that the modules drive.
            modules: Each module's type, by slot.

        Raises:
            SimError: A module is not one the twin can play.
        """
        unknown = sorted(
            slot for slot, kind in modules.items() if kind not in _PLAYABLE
        )
        if unknown:
            raise SimError(f"the twin cannot play the modules in slots {unknown}")
        self._lab = lab
        self._module_types = dict(modules)
        super().__init__(name, dummy_cfg=dict(modules))

    def _create_mod_handles(self, slot: int | None = None) -> None:
        """Puts the twins in place of the dummy modules before the driver connects to them."""
        twins = self._transport._modules  # pylint: disable=protected-access
        for key, module_type in self._module_types.items():
            if not isinstance(twins.get(str(key)), TwinModuleTransport):
                twins[str(key)] = TwinModuleTransport(
                    module_type, key, self._run_pending
                )
        super()._create_mod_handles(slot)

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
