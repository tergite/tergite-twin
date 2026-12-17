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

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter
from qblox_instruments import Cluster, ClusterType

from tergite_twin.chip import TwinChip
from tergite_twin.instruments.component import TwinComponent, get_modules
from tergite_twin.instruments.module import TwinModuleTransport
from tergite_twin.sequencer import AcquiredBins, ModuleSetup

# the modules that the twin plays, as the compiler's hardware configuration names them
ModuleType = Literal["QCM", "QCM_RF", "QRM", "QRM_RF"]
# how many outputs and inputs each has
MODULE_CONNECTORS: dict[ModuleType, tuple[int, int]] = {
    "QCM": (4, 0),
    "QCM_RF": (2, 0),
    "QRM": (2, 2),
    "QRM_RF": (1, 1),
}
_MODULES = TypeAdapter(dict[Annotated[int, Field(ge=1, le=20)], ModuleType])


class TwinCluster(TwinComponent, Cluster):
    """A cluster of a `TergiteTwin`, on whose chip its sequencers play.

    Once its twin starts, it is qblox-instruments' `Cluster` in all but its transport, so
    whatever drives a cluster drives it: the instrument coordinator, the compiler's settings
    and programs, the driver.
    """

    def __init__(self, chip: TwinChip, modules: Mapping[int, ModuleType]) -> None:
        """Makes the cluster.

        Args:
            chip: The chip it is wired to.
            modules: Each module's type, by slot, as the compiler's hardware configuration
                names it.

        Raises:
            TwinError: The twin does not play a module's type, or a cluster has no such slot.
        """
        modules = get_modules(_MODULES, modules)
        super().__init__(
            chip,
            outputs=frozenset(
                (slot, index)
                for slot, kind in modules.items()
                for index in range(MODULE_CONNECTORS[kind][0])
            ),
            inputs=frozenset(
                (slot, index)
                for slot, kind in modules.items()
                for index in range(MODULE_CONNECTORS[kind][1])
            ),
        )
        self._module_types = {
            slot: ClusterType[f"CLUSTER_{kind}"] for slot, kind in modules.items()
        }

    def pop_started(self) -> list[ModuleSetup]:
        """Takes the sequencers started since the last run.

        Returns:
            The modules with any, each with those of its sequencers.
        """
        setups = (twin.pop_started() for twin in self._get_module_transports())
        return [setup for setup in setups if setup]

    def write_bins(
        self, bins: Mapping[tuple[int, int], Mapping[int, AcquiredBins]]
    ) -> None:
        """Replaces its sequencers' acquisitions with those of a run.

        Args:
            bins: Each sequencer's bins, by acquisition index, keyed by slot and sequencer index.
        """
        for twin in self._get_module_transports():
            for (slot, sequencer), acquisitions in bins.items():
                if slot == twin.slot:
                    twin.write_bins(sequencer, acquisitions)

    def close(self) -> None:
        """Closes the cluster, if it is open."""
        if not self.is_started:
            return
        transports = [self._transport, *self._get_module_transports()]
        super().close()
        for transport in transports:
            _close_event_loop(transport)

    def _open(self, name: str) -> None:
        Cluster.__init__(self, name, dummy_cfg=self._module_types)
        # the driver keeps no state of its own in a module's transport, so the twins take
        # the dummies' places once it has found the modules
        twins = self._transport._modules  # pylint: disable=protected-access
        # from 1.x on, the driver talks to each module on a connection of its own
        has_connections = hasattr(self, "_destroy_mod_handles")
        for slot, module_type in self._module_types.items():
            if has_connections:
                self._destroy_mod_handles(slot)
            replaced = twins[str(slot)]
            twins[str(slot)] = TwinModuleTransport(
                module_type, slot, self._setup.run_started
            )
            if has_connections:
                self._create_mod_handles(slot)
                _close_event_loop(replaced)

    def _get_module_transports(self) -> list[TwinModuleTransport]:
        return [
            twin
            for twin in self._transport._modules.values()  # pylint: disable=protected-access
            if isinstance(twin, TwinModuleTransport)
        ]


def _close_event_loop(transport: Any) -> None:
    """Closes the event loop a transport made for itself, which the driver leaves open; the
    driver before 1.x makes none."""
    loop = getattr(transport, "_loop", None)
    is_shared = getattr(transport, "_loop_threaded", True)
    if loop is not None and not is_shared and not loop.is_running():
        loop.close()
