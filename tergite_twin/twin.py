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
"""The twin of a whole setup: a chip, the instruments that drive it, and the cables between them."""

from collections.abc import Mapping, Sequence

import numpy as np

from tergite_twin.chip import ChipConfig, TwinChip
from tergite_twin.exc import TwinError
from tergite_twin.instruments import (
    ClusterConfig,
    SpiRackConfig,
    SpiRackDacs,
    TwinCluster,
    TwinSpiRack,
)
from tergite_twin.sequencer import AcquiredBins, ClusterRun, Connector, ModuleSetup
from tergite_twin.sequencer.run import Receiver, SequencerKey
from tergite_twin.signals import Repeat, Tone, get_mixed_down
from tergite_twin.wiring import BiasLine, Feedline, Port, Wiring


class TergiteTwin:
    """A chip, a cluster and an SPI rack, wired together.

    The chip and the rack keep their currents for as long as the twin lives, while drivers
    connect to the instruments and close, as they do to real ones.
    """

    def __init__(
        self,
        chip: ChipConfig,
        cluster: ClusterConfig,
        wiring: Wiring,
        spi_rack: SpiRackConfig | None = None,
        *,
        seed: int | None = None,
        should_simulate_static_zz: bool = True,
    ) -> None:
        """Wires the setup together.

        Args:
            chip: The chip's true parameters.
            cluster: The cluster.
            wiring: Which output or input reaches which line of the chip.
            spi_rack: The SPI rack, if there is one.
            seed: Seeds the shots' levels and noise, so that runs repeat; fresh if None.
            should_simulate_static_zz: Whether two driven transmons pick up the static ZZ of
                the parked coupler between them, which plays them together.

        Raises:
            TwinError: The wiring names a transmon or coupler the chip lacks.
        """
        _check_wiring(chip, wiring)
        self.cluster = cluster
        self.spi_rack = spi_rack
        self.wiring = wiring
        self._rng = np.random.default_rng(seed)
        self._chip = TwinChip(chip, self._rng, should_simulate_static_zz)
        self._dacs = SpiRackDacs(
            self._send_current, spi_rack is not None and spi_rack.is_restarted
        )

    @property
    def chip(self) -> ChipConfig:
        """The chip's true parameters."""
        return self._chip.config

    def connect_cluster(self) -> TwinCluster:
        """Connects a driver to the cluster.

        Returns:
            The driver, a `qblox_instruments.Cluster`. qcodes refuses a second of its name
            until it is closed.
        """
        return TwinCluster(self.cluster, self.run)

    def connect_spi_rack(self) -> TwinSpiRack:
        """Connects a driver to the SPI rack.

        Returns:
            The driver, a `qblox_instruments.SpiRack`, without a module until one is added.

        Raises:
            TwinError: The twin has no SPI rack.
        """
        if self.spi_rack is None:
            raise TwinError("the twin was given no SPI rack")
        return TwinSpiRack(self.spi_rack, self._dacs)

    def set_current(self, coupler: str, current: float) -> None:
        """Sets the DC current through a coupler's flux bias, without a driver of the SPI rack.

        Its frequency moves with it, and so do those of its transmons and their resonators. The
        output of the rack that biases it, if any, takes it too, at the nearest step it has.

        Args:
            coupler: The coupler's name.
            current: The current, in amperes.

        Raises:
            TwinError: The chip has no such coupler.
        """
        self._chip.set_current(coupler, current)
        line = self.wiring.biases.get(coupler)
        if line is not None:
            self._dacs.set_current(line, current)

    def get_current(self, coupler: str) -> float:
        """Gets the DC current through a coupler's flux bias.

        Args:
            coupler: The coupler's name.

        Returns:
            The current, in amperes; none flows until one is set.

        Raises:
            TwinError: The chip has no such coupler.
        """
        return self._chip.get_current(coupler)

    def run(
        self, modules: Sequence[ModuleSetup]
    ) -> Mapping[SequencerKey, Mapping[int, AcquiredBins]]:
        """Runs the cluster's sequencers on the chip, as its driver does once they are started.

        Args:
            modules: The modules, each with the sequencers that run.

        Returns:
            Each acquiring sequencer's bins, by acquisition index, keyed by slot and sequencer index.

        Raises:
            TwinError: The twin cannot run a program, or play what it outputs.
        """
        run = ClusterRun(modules, self._get_outputs_ahead())
        run.expand_repeats([r for r in run.repeats if self._is_readout_steady(run, r)])
        receivers = [self._receive(run, line) for line in self.wiring.feedlines]
        times = {
            name: receiver.get_times()
            for line, receiver in zip(self.wiring.feedlines, receivers, strict=True)
            for name in line.transmons
        }
        levels = self._chip.draw_levels(self._get_tones(run), times, run.repeats)
        for line, receiver in zip(self.wiring.feedlines, receivers, strict=True):
            feedline = self._chip.get_feedline(line.transmons)
            receiver.acquire(
                lambda time, line=feedline: line.get_transmission(levels[time]),
                self._rng,
            )
        run.count_unwired()
        return run.bins

    def _send_current(self, line: BiasLine, current: float) -> None:
        """Takes the current of an output of the SPI rack to the coupler it is wired to, if any."""
        for coupler, wired in self.wiring.biases.items():
            if wired == line:
                self._chip.set_current(coupler, current)

    def _get_outputs_ahead(self) -> list[Connector]:
        """Gets the outputs that drive a transmon whose carrier runs ahead by a set phase."""
        return [
            _get_connector(port)
            for name, port in self.wiring.drives.items()
            if self.chip.transmons[name].phase_direction == "ahead"
        ]

    def _get_tones(self, run: ClusterRun) -> dict[str, list[Tone]]:
        """Takes the cluster's tones down their cables, to each transmon's and coupler's line."""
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

    def _receive(self, run: ClusterRun, line: Feedline) -> Receiver:
        return run.receive(
            _get_connector(line.source),
            _get_connector(line.sink),
            noise=line.noise,
            delay=line.delay,
        )

    def _is_readout_steady(self, run: ClusterRun, repeat: Repeat) -> bool:
        """Whether the repeated shot integrates on each feedline what the shot before it does."""
        if not run.is_acquiring():
            return False
        return all(
            self._receive(run, line).is_steady(
                self._chip.get_feedline(line.transmons).get_transmission(
                    dict.fromkeys(line.transmons, 0)
                ),
                repeat,
            )
            for line in self.wiring.feedlines
        )


def _get_connector(port: Port) -> Connector:
    return Connector(port.slot, port.index, port.amplitude_gain)


def _check_wiring(chip: ChipConfig, wiring: Wiring) -> None:
    named = set(wiring.drives) | {
        t for line in wiring.feedlines for t in line.transmons
    }
    unknown = sorted(named - set(chip.transmons))
    if unknown:
        raise TwinError(f"the wiring names transmons {unknown} the chip lacks")
    unknown = sorted((set(wiring.fluxes) | set(wiring.biases)) - set(chip.couplers))
    if unknown:
        raise TwinError(f"the wiring names couplers {unknown} the chip lacks")
