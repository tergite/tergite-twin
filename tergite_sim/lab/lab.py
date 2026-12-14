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
"""The lab: a chip wired to a cluster, on which a run of the cluster's sequencers plays."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from tergite_sim.chip.cell import Cell
from tergite_sim.chip.config import ChipConfig, Coupler
from tergite_sim.control import Acquisition, run_program
from tergite_sim.control.setup import ModuleSetup
from tergite_sim.exc import SimError
from tergite_sim.lab.drive import (
    Pulse,
    Tone,
    get_mixed_down,
    get_read_populations,
    get_tones,
)
from tergite_sim.lab.readout import Sink, Source, get_integration, get_noise_deviation
from tergite_sim.lab.signals import SequencerOutput
from tergite_sim.wiring import Feedline, Port, Wiring

SequencerKey = tuple[int, int]
# readings of each transmon, by the time they read it
Levels = dict[int, dict[str, int]]


@dataclass(frozen=True)
class AcquiredBins:
    """An acquisition's bins: the sum of what each bin integrated, and how many times it did."""

    values: np.ndarray
    counts: np.ndarray


class Lab:
    """A chip wired to a cluster."""

    def __init__(
        self, chip: ChipConfig, wiring: Wiring, seed: int | None = None
    ) -> None:
        """Wires the chip.

        Args:
            chip: The chip's true parameters.
            wiring: How the cluster is wired to it.
            seed: Seeds the shots' levels and noise, so that runs repeat; fresh if None.

        Raises:
            SimError: The wiring names a transmon or coupler the chip lacks.
        """
        _check_wiring(chip, wiring)
        self.chip = chip
        self.wiring = wiring
        self._rng = np.random.default_rng(seed)
        self._cells: dict[tuple[tuple[str, ...], tuple[str, ...]], Cell] = {}

    def run(
        self, modules: Sequence[ModuleSetup]
    ) -> dict[SequencerKey, dict[int, AcquiredBins]]:
        """Runs the modules' sequencers together, from their start, and plays them on the chip.

        Args:
            modules: The modules, each with the sequencers that run.

        Returns:
            Each acquiring sequencer's bins, by acquisition index, keyed by slot and sequencer index.

        Raises:
            SimError: The twin cannot run a program, or play what it outputs.
        """
        outputs = {
            (module.slot, sequencer.index): SequencerOutput(
                sequencer, run_program(sequencer.program, sequencer.nco_frequency)
            )
            for module in modules
            for sequencer in module.sequencers
        }
        bins = _get_empty_bins(modules)
        levels = self._draw_levels(modules, outputs)
        for feedline in self.wiring.feedlines:
            self._read_feedline(feedline, modules, outputs, levels, bins)
        _count_unwired_acquisitions(outputs, bins)
        return bins

    def _read_feedline(
        self,
        feedline: Feedline,
        modules: Sequence[ModuleSetup],
        outputs: dict[SequencerKey, SequencerOutput],
        levels: Levels,
        bins: dict[SequencerKey, dict[int, AcquiredBins]],
    ) -> None:
        acquisitions = _get_acquisitions(feedline.sink, outputs)
        if not acquisitions:
            return
        sources = _get_sources(feedline.source, modules, outputs)
        sink = _get_sink(feedline, modules)
        resonators = {name: self.chip.resonators[name] for name in feedline.transmons}
        for key, acquisition in acquisitions:
            value = get_integration(
                outputs[key],
                acquisition,
                sources,
                resonators,
                levels[acquisition.time],
                sink,
            )
            value += self._draw_noise(
                get_noise_deviation(outputs[key], acquisition, sink)
            )
            _add_to_bin(bins, key, acquisition, value)

    def _draw_noise(self, deviation: float) -> complex:
        """Draws the noise on an integration's I and Q."""
        return complex(*self._rng.normal(0.0, deviation, 2)) if deviation else 0j

    def _draw_levels(
        self,
        modules: Sequence[ModuleSetup],
        outputs: dict[SequencerKey, SequencerOutput],
    ) -> Levels:
        """Draws each read transmon's level at each of its readings, a cell's levels jointly.

        Couplers whose flux lines play join their transmons into a cell; every other transmon
        is a cell of its own.
        """
        times = _get_reading_times(self.wiring.feedlines, outputs)
        pulses = {
            name: self._get_line_pulses(name, modules, outputs)
            for name in [*self.chip.transmons, *self.wiring.fluxes]
        }
        active = [name for name in self.wiring.fluxes if pulses[name]]
        levels: Levels = {time: {} for names in times.values() for time in names}
        for transmons, couplers in _get_groups(
            self.chip.couplers, self.chip.transmons, active
        ):
            cell_pulses = [
                pulse for name in [*transmons, *couplers] for pulse in pulses[name]
            ]
            read = {name: times[name] for name in transmons if name in times}
            if read:
                cell = self._get_cell(transmons, couplers)
                self._draw_cell_levels(cell, cell_pulses, read, levels)
        return levels

    def _draw_cell_levels(
        self,
        cell: Cell,
        pulses: list[Pulse],
        times: dict[str, list[int]],
        levels: Levels,
    ) -> None:
        """Draws a cell's state at each reading of its transmons, and records the read ones' levels."""
        read = sorted({time for names in times.values() for time in names})
        populations = get_read_populations(cell, pulses, read)
        for time, draw in zip(read, self._rng.random(len(read)), strict=True):
            cumulative = np.cumsum(populations[time])
            drawn = cell.get_levels(
                int(np.searchsorted(cumulative, draw * cumulative[-1]))
            )
            levels[time].update(
                {name: drawn[name] for name, names in times.items() if time in names}
            )

    def _get_cell(self, transmons: tuple[str, ...], couplers: tuple[str, ...]) -> Cell:
        key = (transmons, couplers)
        cell = self._cells.get(key)
        if cell is None:
            cell = Cell(
                {name: self.chip.transmons[name] for name in transmons},
                {name: self.chip.couplers[name] for name in couplers},
            )
            self._cells[key] = cell
        return cell

    def _get_line_pulses(
        self,
        name: str,
        modules: Sequence[ModuleSetup],
        outputs: dict[SequencerKey, SequencerOutput],
    ) -> list[Pulse]:
        """Gets the pulses on a transmon's drive line or a coupler's flux line."""
        flux = self.wiring.fluxes.get(name)
        if flux is not None:
            tones = _get_port_tones(flux.port, modules, outputs)
            return [Pulse(name, get_mixed_down(t, flux.mixer_frequency)) for t in tones]
        port = self.wiring.drives.get(name)
        if port is None:
            return []
        return [Pulse(name, tone) for tone in _get_port_tones(port, modules, outputs)]


def _check_wiring(chip: ChipConfig, wiring: Wiring) -> None:
    named = set(wiring.drives) | {
        t for line in wiring.feedlines for t in line.transmons
    }
    unknown = sorted(named - set(chip.transmons))
    if unknown:
        raise SimError(f"the wiring names transmons {unknown} the chip lacks")
    unknown = sorted(set(wiring.fluxes) - set(chip.couplers))
    if unknown:
        raise SimError(f"the wiring names couplers {unknown} the chip lacks")


def _get_empty_bins(
    modules: Sequence[ModuleSetup],
) -> dict[SequencerKey, dict[int, AcquiredBins]]:
    return {
        (module.slot, sequencer.index): {
            index: AcquiredBins(
                np.zeros(count, dtype=complex), np.zeros(count, dtype=np.int64)
            )
            for index, count in sequencer.bin_counts.items()
        }
        for module in modules
        for sequencer in module.sequencers
        if sequencer.bin_counts
    }


def _get_acquisitions(
    sink: Port, outputs: dict[SequencerKey, SequencerOutput]
) -> list[tuple[SequencerKey, Acquisition]]:
    """Gets the acquisitions of the sequencers on the input, in time order."""
    acquisitions = [
        (key, acquisition)
        for key, output in outputs.items()
        if key[0] == sink.slot and sink.index in output.sequencer.inputs
        for acquisition in output.timeline.acquisitions
    ]
    return sorted(acquisitions, key=lambda item: (item[1].time, item[0]))


def _get_reading_times(
    feedlines: Sequence[Feedline], outputs: dict[SequencerKey, SequencerOutput]
) -> dict[str, list[int]]:
    """Gets when each transmon is read: when its feedline's input acquires."""
    times: dict[str, list[int]] = {}
    for feedline in feedlines:
        acquired = sorted(
            {a.time for _, a in _get_acquisitions(feedline.sink, outputs)}
        )
        for name in feedline.transmons:
            if acquired:
                times[name] = acquired
    return times


def _get_groups(
    couplers: Mapping[str, Coupler], transmons: Sequence[str], active: Sequence[str]
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Gets the transmons joined by the active couplers, each group with its couplers."""
    group_of = {name: {name} for name in transmons}
    for name in active:
        first, second = couplers[name].transmons
        joined = group_of[first] | group_of[second]
        for member in joined:
            group_of[member] = joined
    groups = []
    for members in {id(g): g for g in group_of.values()}.values():
        ordered = tuple(name for name in transmons if name in members)
        joining = tuple(
            name for name in active if couplers[name].transmons[0] in members
        )
        groups.append((ordered, joining))
    return sorted(groups, key=lambda group: list(transmons).index(group[0][0]))


def _get_port_tones(
    port: Port,
    modules: Sequence[ModuleSetup],
    outputs: dict[SequencerKey, SequencerOutput],
) -> list[Tone]:
    """Gets the tones the sequencers send down an output."""
    module = _find_module(modules, port.slot)
    if module is None:
        return []
    lo_frequency = module.output_frequencies.get(port.index, 0.0)
    scale = _get_output_scale(module, port)
    return [
        tone
        for sequencer in module.sequencers
        if port.index in sequencer.outputs
        for tone in get_tones(
            outputs[(module.slot, sequencer.index)], lo_frequency, scale
        )
    ]


def _get_sources(
    port: Port,
    modules: Sequence[ModuleSetup],
    outputs: dict[SequencerKey, SequencerOutput],
) -> list[Source]:
    module = _find_module(modules, port.slot)
    if module is None:
        return []
    lo_frequency = module.output_frequencies.get(port.index, 0.0)
    scale = _get_output_scale(module, port)
    return [
        Source(outputs[(module.slot, sequencer.index)], lo_frequency, scale)
        for sequencer in module.sequencers
        if port.index in sequencer.outputs
    ]


def _get_sink(feedline: Feedline, modules: Sequence[ModuleSetup]) -> Sink:
    module = _find_module(modules, feedline.sink.slot)
    if module is None:
        raise SimError(
            f"the feedline's input is on slot {feedline.sink.slot}, which did not run"
        )
    attenuation = module.input_attenuations.get(feedline.sink.index, 0.0)
    return Sink(
        lo_frequency=module.input_frequencies.get(feedline.sink.index, 0.0),
        scale=feedline.sink.amplitude_gain * _from_decibels(-attenuation),
        noise=feedline.noise,
        delay=feedline.delay,
    )


def _find_module(modules: Sequence[ModuleSetup], slot: int) -> ModuleSetup | None:
    return next((module for module in modules if module.slot == slot), None)


def _get_output_scale(module: ModuleSetup, port: Port) -> float:
    attenuation = module.output_attenuations.get(port.index, 0.0)
    return port.amplitude_gain * _from_decibels(-attenuation)


def _from_decibels(decibels: float) -> float:
    return math.pow(10.0, decibels / 20.0)


def _add_to_bin(
    bins: dict[SequencerKey, dict[int, AcquiredBins]],
    key: SequencerKey,
    acquisition: Acquisition,
    value: complex,
) -> None:
    acquired = bins.get(key, {}).get(acquisition.acquisition)
    if acquired is None or not 0 <= acquisition.bin < len(acquired.counts):
        raise SimError(
            f"sequencer {key[1]} of slot {key[0]} acquires into bin {acquisition.bin} of "
            f"acquisition {acquisition.acquisition}, which it was not given"
        )
    acquired.values[acquisition.bin] += value
    acquired.counts[acquisition.bin] += 1


def _count_unwired_acquisitions(
    outputs: dict[SequencerKey, SequencerOutput],
    bins: dict[SequencerKey, dict[int, AcquiredBins]],
) -> None:
    """Counts, as zeros, the acquisitions of sequencers whose input no feedline reaches."""
    for key, acquisitions in bins.items():
        if any(acquired.counts.any() for acquired in acquisitions.values()):
            continue
        for acquisition in outputs[key].timeline.acquisitions:
            _add_to_bin(bins, key, acquisition, 0j)
