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
"""The twin of a whole setup: the instruments, the chip they drive, and the cables between them."""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Self

import numpy as np
from threadpoolctl import threadpool_limits

from tergite_twin.chip import TwinChip
from tergite_twin.exc import TwinError
from tergite_twin.instruments import TwinCluster, TwinComponent
from tergite_twin.sequencer import AcquiredBins, Connector, ModuleSetup, SequencerRun
from tergite_twin.sequencer.run import Receiver, SequencerKey
from tergite_twin.signals import Repeat, Tone, get_mixed_down
from tergite_twin.wiring import Feedline, Port, Wiring


class TergiteTwin:
    """Clusters and SPI racks wired to one chip.

    Its components are closed until it starts, and again once it stops; it can start again. A
    `with` block starts it and stops it. Between, each is the instrument that qcodes knows by its
    name. The chip and the racks keep their currents all along.

    Attributes:
        components: The clusters and SPI racks, by name.
        chip: The chip they are wired to.
        wiring: The cables between them.
    """

    def __init__(
        self,
        components: Mapping[str, TwinComponent],
        wiring: Wiring,
        *,
        seed: int | None = None,
    ) -> None:
        """Wires the components to their chip.

        Args:
            components: Each `TwinCluster` and `TwinSpiRack`, made on one chip, by the names that
                the wiring, qcodes and the compiler's hardware configuration know them by.
            wiring: Which output or input reaches which line of the chip.
            seed: Seeds the shots' levels and noise, so that runs repeat; fresh if None.

        Raises:
            TwinError: The components do not make one setup, or the wiring names a component, an
                output, an input, a transmon or a coupler that is not there.
        """
        _check_components(components)
        self.chip: TwinChip = next(iter(components.values())).chip
        _check_wiring(components, self.chip, wiring)
        self.components = MappingProxyType(dict(components))
        self.wiring = wiring
        self._rng = np.random.default_rng(seed)
        for name, component in components.items():
            component.connect_to(self, name)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def start(self) -> None:
        """Opens the components that are not open, for programs to drive.

        Raises:
            TwinError: Another instrument that has a component's name is open.
        """
        opened = []
        try:
            for component in self.components.values():
                if not component.is_started:
                    component.start()
                    opened.append(component)
        except BaseException:
            for component in opened:
                component.close()
            raise

    def stop(self) -> None:
        """Closes the components that are open."""
        for component in self.components.values():
            component.close()

    def set_current(self, coupler: str, current: float) -> None:
        """Sets the DC current through a coupler's flux bias, without the driver of an SPI rack.

        Its frequency moves with it, and so do those of its transmons and their resonators. The
        output of the rack that biases it, if any, takes it too, at the nearest step it has.

        Args:
            coupler: The coupler's name.
            current: The current, in amperes.

        Raises:
            TwinError: The chip has no such coupler.
        """
        self.chip.set_current(coupler, current)
        line = self.wiring.biases.get(coupler)
        if line is not None:
            self.components[line.component].set_current(line.address, current)

    def get_current(self, coupler: str) -> float:
        """Gets the DC current through a coupler's flux bias.

        Args:
            coupler: The coupler's name.

        Returns:
            The current, in amperes; none flows until one is set.

        Raises:
            TwinError: The chip has no such coupler.
        """
        return self.chip.get_current(coupler)

    # The chip's matrices are so small that BLAS threads cost more than they save
    @threadpool_limits.wrap(limits=1, user_api="blas")
    def run(
        self, modules: Mapping[str, Sequence[ModuleSetup]]
    ) -> Mapping[SequencerKey, Mapping[int, AcquiredBins]]:
        """Runs sequencers on the chip, those of every cluster from a common start.

        BLAS keeps to one thread meanwhile, in the whole process.

        Args:
            modules: Each cluster's modules, by its name, each with the sequencers that run.

        Returns:
            Each acquiring sequencer's bins, by acquisition index, keyed by its cluster's name, its
            slot and its index.

        Raises:
            TwinError: The twin cannot run a program, or play what it outputs.
        """
        run = SequencerRun(modules, self._get_outputs_ahead())
        run.expand_repeats([r for r in run.repeats if self._is_readout_steady(run, r)])
        receivers = [self._receive(run, line) for line in self.wiring.feedlines]
        times = {
            name: receiver.get_times()
            for line, receiver in zip(self.wiring.feedlines, receivers, strict=True)
            for name in line.transmons
        }
        levels = self.chip.draw_levels(
            self._get_tones(run), times, self._rng, run.repeats
        )
        for line, receiver in zip(self.wiring.feedlines, receivers, strict=True):
            feedline = self.chip.get_feedline(line.transmons)
            receiver.acquire(
                lambda time, line=feedline: line.get_transmission(levels[time]),
                self._rng,
            )
        run.count_unwired()
        return run.bins

    def run_started(self) -> None:
        """Runs the sequencers started on every cluster, if any, and writes what they acquire.

        A cluster calls it when an acquisition is read.
        """
        clusters = {
            name: component
            for name, component in self.components.items()
            if isinstance(component, TwinCluster) and component.is_started
        }
        started = {name: cluster.pop_started() for name, cluster in clusters.items()}
        if not any(started.values()):
            return
        bins = self.run(started)
        for name, cluster in clusters.items():
            cluster.write_bins(
                {key[1:]: acquired for key, acquired in bins.items() if key[0] == name}
            )

    def send_current(
        self, component: str, output: tuple[int, int], current: float
    ) -> None:
        """Takes the current of an SPI rack's output to the coupler it is wired to, if any.

        Args:
            component: The rack's name.
            output: The output's module's address and its index there.
            current: The current, in amperes.
        """
        for coupler, line in self.wiring.biases.items():
            if (line.component, line.address) == (component, output):
                self.chip.set_current(coupler, current)

    def _get_outputs_ahead(self) -> list[Connector]:
        """Gets the outputs that drive a transmon whose carrier runs ahead by a set phase."""
        return [
            _get_connector(port)
            for name, port in self.wiring.drives.items()
            if self.chip.transmons[name].phase_direction == "ahead"
        ]

    def _get_tones(self, run: SequencerRun) -> dict[str, list[Tone]]:
        """Takes the clusters' tones down their cables, to each transmon's and coupler's line."""
        drives = {
            name: run.get_tones(_get_connector(port))
            for name, port in self.wiring.drives.items()
        }
        fluxes = {
            name: [
                get_mixed_down(tone, line.mixer_frequency)
                for tone in run.get_tones(_get_connector(line.port))
            ]
            for name, line in self.wiring.fluxes.items()
        }
        return drives | fluxes

    def _receive(self, run: SequencerRun, line: Feedline) -> Receiver:
        return run.receive(
            _get_connector(line.source),
            _get_connector(line.sink),
            noise=line.noise,
            delay=line.delay,
        )

    def _is_readout_steady(self, run: SequencerRun, repeat: Repeat) -> bool:
        """Whether the repeated shot integrates on each feedline what the shot before it does."""
        if not run.is_acquiring():
            return False
        return all(
            self._receive(run, line).is_steady(
                self.chip.get_feedline(line.transmons).get_transmission(
                    dict.fromkeys(line.transmons, 0)
                ),
                repeat,
            )
            for line in self.wiring.feedlines
        )


def _get_connector(port: Port) -> Connector:
    return Connector(port.component, port.slot, port.index, port.amplitude_gain)


def _check_components(components: Mapping[str, TwinComponent]) -> None:
    """Requires named components that are in no other setup, and drive the same chip."""
    if not components:
        raise TwinError("a twin has at least one component")
    for name, component in components.items():
        if not name.isidentifier():
            raise TwinError(
                f"qcodes takes no instrument named {name!r}; use letters, digits and underscores"
            )
        if component.is_in_setup:
            raise TwinError(f"{name} is a component of another twin already")
    if len(set(map(id, components.values()))) < len(components):
        raise TwinError(f"one component has several of the names {list(components)}")
    if len({id(component.chip) for component in components.values()}) > 1:
        raise TwinError(f"the components {list(components)} are on different chips")


def _check_wiring(
    components: Mapping[str, TwinComponent], chip: TwinChip, wiring: Wiring
) -> None:
    """Requires the components, connectors, transmons and couplers that the wiring names."""
    for cable in wiring.get_cables():
        component = components.get(cable.component)
        if component is None:
            raise TwinError(
                f"the wiring takes {cable.line} to {cable.component}, which is none of the "
                f"components {list(components)}"
            )
        connectors = {
            "output": component.outputs,
            "input": component.inputs,
            "bias output": component.bias_outputs,
        }[cable.connector]
        if cable.address not in connectors:
            raise TwinError(
                f"the wiring takes {cable.line} to {cable.connector} {cable.address[1]} of "
                f"module {cable.address[0]} of {cable.component}, which has only "
                f"{sorted(connectors)} as (module, index)"
            )
    transmons = {*wiring.drives, *(t for f in wiring.feedlines for t in f.transmons)}
    for kind, named, known in (
        ("transmons", transmons, chip.transmons),
        ("couplers", {*wiring.fluxes, *wiring.biases}, chip.couplers),
    ):
        unknown = sorted(named - set(known))
        if unknown:
            raise TwinError(f"the wiring names {kind} {unknown} the chip lacks")
