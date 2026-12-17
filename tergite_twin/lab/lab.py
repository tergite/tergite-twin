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
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from tergite_twin.chip.cell import Cell, get_parked_energies, get_static_energies
from tergite_twin.chip.config import ChipConfig, Coupler, Transmon
from tergite_twin.chip.flux import get_coupler_frequency
from tergite_twin.chip.resonator import (
    DressedResonator,
    ParkedCoupler,
    get_dressed_resonator,
)
from tergite_twin.control import (
    Acquisition,
    Repeat,
    Timeline,
    get_common_repeats,
    run_program,
)
from tergite_twin.control.setup import ModuleSetup, SequencerSetup
from tergite_twin.exc import TwinError
from tergite_twin.lab.bias import BiasOutput
from tergite_twin.lab.drive import (
    Pulse,
    Tone,
    get_mixed_down,
    get_read_populations,
    get_tones,
)
from tergite_twin.lab.readout import Sink, Source, get_integration, get_noise_deviation
from tergite_twin.lab.signals import SequencerOutput
from tergite_twin.wiring import BiasLine, Feedline, Port, Wiring

SequencerKey = tuple[int, int]
# readings of each transmon, by the time they read it
Levels = dict[int, dict[str, int]]
# gets what a sequencer's acquisition integrates with its transmons at the levels
Integrator = Callable[[SequencerKey, Acquisition, Mapping[str, int]], complex]

# how near the readings of two shots are, relative to them, for a run's to be taken as alike
STEADY_READING = 1e-9


@dataclass(frozen=True)
class AcquiredBins:
    """An acquisition's bins: the sum of what each bin integrated, and how many times it did."""

    values: np.ndarray
    counts: np.ndarray


class Lab:
    """A chip wired to a cluster."""

    def __init__(
        self,
        chip: ChipConfig,
        wiring: Wiring,
        seed: int | None = None,
        should_simulate_static_zz: bool = True,
    ) -> None:
        """Wires the chip.

        Args:
            chip: The chip's true parameters.
            wiring: How the cluster is wired to it.
            seed: Seeds the shots' levels and noise, so that runs repeat; fresh if None.
            should_simulate_static_zz: Whether two driven transmons pick up the static ZZ of
                the parked coupler between them, which plays them together.

        Raises:
            TwinError: The wiring names a transmon or coupler the chip lacks.
        """
        _check_wiring(chip, wiring)
        self.chip = chip
        self.wiring = wiring
        self.should_simulate_static_zz = should_simulate_static_zz
        self._rng = np.random.default_rng(seed)
        # what the SPI rack's outputs hold, whether or not a driver of it is open
        self.bias_outputs: dict[BiasLine, BiasOutput] = {}
        self._currents: dict[str, float] = {}
        self._cells: dict[tuple[tuple[str, ...], ...], Cell] = {}
        self._parked: dict[tuple[str, float], np.ndarray] = {}

    def set_current(self, coupler: str, current: float) -> None:
        """Sets the DC current through a coupler's flux bias, which moves its flux.

        Its frequency moves with it, and so do those of its transmons and their resonators.

        Args:
            coupler: The coupler's name.
            current: The current, in amperes.

        Raises:
            TwinError: The chip has no such coupler.
        """
        if coupler not in self.chip.couplers:
            raise TwinError(f"the chip has no coupler {coupler}")
        self._currents[coupler] = current
        # not cleared, as a ramp sets currents while a run adds the cells of the last one
        self._cells = {}

    def get_current(self, coupler: str) -> float:
        """Gets the DC current through a coupler's flux bias.

        Args:
            coupler: The coupler's name.

        Returns:
            The current, in amperes; none flows until one is set.

        Raises:
            TwinError: The chip has no such coupler.
        """
        if coupler not in self.chip.couplers:
            raise TwinError(f"the chip has no coupler {coupler}")
        return self._currents.get(coupler, 0.0)

    def run(
        self, modules: Sequence[ModuleSetup]
    ) -> dict[SequencerKey, dict[int, AcquiredBins]]:
        """Runs the modules' sequencers together, from their start, and plays them on the chip.

        Args:
            modules: The modules, each with the sequencers that run.

        Returns:
            Each acquiring sequencer's bins, by acquisition index, keyed by slot and sequencer index.

        Raises:
            TwinError: The twin cannot run a program, or play what it outputs.
        """
        timelines = {
            (module.slot, sequencer.index): run_program(
                sequencer.program, sequencer.nco_frequency, should_fold=True
            )
            for module in modules
            for sequencer in module.sequencers
        }
        repeats = get_common_repeats(timelines.values())
        outputs = self._get_outputs(modules, timelines, repeats)
        steady = frozenset(
            r for r in repeats if self._is_readout_steady(modules, outputs, r)
        )
        if steady != repeats:
            outputs = self._get_outputs(modules, timelines, steady)
        bins = _get_empty_bins(modules)
        levels = self._draw_levels(modules, outputs, steady)
        for feedline in self.wiring.feedlines:
            self._read_feedline(feedline, modules, outputs, levels, bins)
        _count_unwired_acquisitions(outputs, bins)
        return bins

    def _get_outputs(
        self,
        modules: Sequence[ModuleSetup],
        timelines: Mapping[SequencerKey, Timeline],
        repeats: Collection[Repeat],
    ) -> dict[SequencerKey, SequencerOutput]:
        """Gets what each sequencer outputs over its timeline, which keeps the repeats alone."""
        return {
            (module.slot, sequencer.index): SequencerOutput(
                sequencer,
                timelines[(module.slot, sequencer.index)].expand(repeats),
                self._is_phase_ahead(module.slot, sequencer),
            )
            for module in modules
            for sequencer in module.sequencers
        }

    def _is_readout_steady(
        self,
        modules: Sequence[ModuleSetup],
        outputs: dict[SequencerKey, SequencerOutput],
        repeat: Repeat,
    ) -> bool:
        """Whether the repeated shot integrates on each feedline what the shot before it does,
        which it does not if its tone's phase moves on against its demodulation's, or if it
        leaves one unread that the run reads."""
        for feedline in self.wiring.feedlines:
            acquisitions = _get_played_acquisitions(feedline.sink, outputs)
            if not acquisitions:
                continue
            integrate = self._get_integrator(feedline, modules, outputs)
            ground = dict.fromkeys(feedline.transmons, 0)
            before, last = (
                np.array(
                    [
                        integrate(key, a, ground)
                        for key, a in acquisitions
                        if start <= a.time < start + repeat.period
                    ]
                )
                for start in (repeat.start - repeat.period, repeat.start)
            )
            if not len(last) or np.any(abs(last - before) > STEADY_READING * abs(last)):
                return False
        return any(output.timeline.acquisitions for output in outputs.values())

    def _is_phase_ahead(self, slot: int, sequencer: SequencerSetup) -> bool:
        """Whether the sequencer drives a transmon whose carrier runs ahead by a set phase."""
        return any(
            port.slot == slot
            and port.index in sequencer.outputs
            and self.chip.transmons[name].phase_direction == "ahead"
            for name, port in self.wiring.drives.items()
        )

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
        integrate = self._get_integrator(feedline, modules, outputs)
        sink = _get_sink(feedline, modules)
        for key, acquisition, played in acquisitions:
            value = integrate(key, played, levels[acquisition.time])
            deviation = get_noise_deviation(outputs[key], played, sink)
            _add_to_bin(bins, key, acquisition, value + self._draw_noise(deviation))

    def _get_integrator(
        self,
        feedline: Feedline,
        modules: Sequence[ModuleSetup],
        outputs: dict[SequencerKey, SequencerOutput],
    ) -> Integrator:
        """Gets what integrates a feedline's acquisitions, keeping what they share."""
        sources = _get_sources(feedline.source, modules, outputs)
        sink = _get_sink(feedline, modules)
        resonators = {name: self._get_resonator(name) for name in feedline.transmons}
        kept: dict[Hashable, tuple[float, ...]] = {}
        values: dict[Hashable, complex] = {}

        def integrate(
            key: SequencerKey, acquisition: Acquisition, levels: Mapping[str, int]
        ) -> complex:
            state = (key, acquisition, *(levels[name] for name in resonators))
            if state not in values:
                values[state] = get_integration(
                    outputs[key], acquisition, sources, resonators, levels, sink, kept
                )
            return values[state]

        return integrate

    def _draw_noise(self, deviation: float) -> complex:
        """Draws the noise on an integration's I and Q."""
        return complex(*self._rng.normal(0.0, deviation, 2)) if deviation else 0j

    def _draw_levels(
        self,
        modules: Sequence[ModuleSetup],
        outputs: dict[SequencerKey, SequencerOutput],
        repeats: Collection[Repeat],
    ) -> Levels:
        """Draws each read transmon's level at each of its readings, a cell's levels jointly.

        Couplers whose flux lines play join their transmons into a cell, and so do parked
        couplers between driven transmons if they pick up its static ZZ; every other
        transmon is a cell of its own.
        """
        times = _get_reading_times(self.wiring.feedlines, outputs)
        pulses = {
            name: self._get_line_pulses(name, modules, outputs)
            for name in [*self.chip.transmons, *self.wiring.fluxes]
        }
        active = [name for name in self.wiring.fluxes if pulses[name]]
        links = active + self._get_static_links(pulses, active)
        levels: Levels = {time: {} for names in times.values() for time in names}
        for transmons, couplers in _get_groups(
            self.chip.couplers, self.chip.transmons, links
        ):
            cell_pulses = [
                pulse
                for name in [*transmons, *couplers]
                for pulse in pulses.get(name, [])
            ]
            read = {name: times[name] for name in transmons if name in times}
            if read:
                cell = self._get_cell(transmons, couplers, active)
                self._draw_cell_levels(cell, cell_pulses, read, levels, repeats)
        return levels

    def _get_static_links(
        self, pulses: Mapping[str, list[Pulse]], active: Sequence[str]
    ) -> list[str]:
        """Gets the parked couplers whose static ZZ joins their transmons, both driven."""
        if not self.should_simulate_static_zz:
            return []
        driven = {name for name in self.chip.transmons if pulses[name]}
        driven |= {t for name in active for t in self.chip.couplers[name].transmons}
        return [
            name
            for name, coupler in self.chip.couplers.items()
            if name not in active and set(coupler.transmons) <= driven
        ]

    def _draw_cell_levels(
        self,
        cell: Cell,
        pulses: list[Pulse],
        times: dict[str, list[int]],
        levels: Levels,
        repeats: Collection[Repeat],
    ) -> None:
        """Draws a cell's state at each reading of its transmons, and records the read ones' levels."""
        read = sorted({time for names in times.values() for time in names})
        readings = {name: set(names) for name, names in times.items()}
        played = [
            time
            for time in read
            if not any(r.start + r.period <= time < r.stop for r in repeats)
        ]
        populations = get_read_populations(cell, pulses, played, repeats)
        for time, draw in zip(read, self._rng.random(len(read)), strict=True):
            cumulative = np.cumsum(populations[time])
            drawn = cell.get_levels(
                int(np.searchsorted(cumulative, draw * cumulative[-1]))
            )
            levels[time].update(
                {name: drawn[name] for name, names in readings.items() if time in names}
            )

    def _get_cell(
        self,
        transmons: tuple[str, ...],
        couplers: tuple[str, ...],
        active: Sequence[str],
    ) -> Cell:
        """Gets the cell of the transmons, its active couplers its modes and its parked ones static."""
        modes = tuple(name for name in couplers if name in active)
        static = tuple(name for name in couplers if name not in active)
        parked = tuple(name for name in self.chip.couplers if name not in active)
        key = (transmons, modes, static, parked)
        cells = self._cells
        cell = cells.get(key)
        if cell is None:
            cell = Cell(
                {name: self._get_shifted(name, parked) for name in transmons},
                {name: self.chip.couplers[name] for name in modes},
                {name: self._get_flux(name) for name in modes},
                {
                    self.chip.couplers[name].transmons: get_static_energies(
                        self._get_parked_energies(name)
                    )
                    for name in static
                },
            )
            cells[key] = cell
        return cell

    def _get_resonator(self, name: str) -> DressedResonator:
        """Gets a transmon's resonator as the transmon and its couplers' currents leave it, a
        coupler whose flux line plays as it is between its pulses."""
        resonator, transmon = self.chip.resonators[name], self.chip.transmons[name]
        parked = [n for n, c in self.chip.couplers.items() if name in c.transmons]
        if not parked:
            return get_dressed_resonator(resonator, transmon, transmon)
        couplers = [self._get_parked_coupler(coupler, name) for coupler in parked]
        moved = self._get_shifted(name, parked)
        return get_dressed_resonator(resonator, transmon, moved, couplers)

    def _get_parked_coupler(self, name: str, transmon: str) -> ParkedCoupler:
        """Gets a parked coupler as the resonator of one of its transmons meets it."""
        coupler = self.chip.couplers[name]
        side = coupler.transmons.index(transmon)
        other = self.chip.transmons[coupler.transmons[1 - side]]
        frequency, offset_frequency = (
            float(get_coupler_frequency(coupler, flux))
            for flux in (self._get_flux(name), coupler.flux_offset)
        )
        return ParkedCoupler(
            frequency=frequency,
            offset_frequency=offset_frequency,
            coupling=coupler.couplings[side],
            other_coupling=coupler.couplings[1 - side],
            other_frequency=other.frequency,
            linewidth=1 / (2 * math.pi * coupler.t2) if coupler.t2 else 0.0,
        )

    def _get_shifted(self, name: str, parked: Sequence[str]) -> Transmon:
        """Gets a transmon as the parked couplers' currents move it from its flux offsets."""
        transmon = self.chip.transmons[name]
        frequency, second = (
            transmon.frequency,
            2 * transmon.frequency + transmon.anharmonicity,
        )
        for coupler in parked:
            config = self.chip.couplers[coupler]
            flux = self._get_flux(coupler)
            if name not in config.transmons or flux == config.flux_offset:
                continue
            levels = (1, 0) if config.transmons[0] == name else (0, 1)
            shift = self._get_parked_energies(coupler) - self._get_parked_energies(
                coupler, config.flux_offset
            )
            frequency += shift[levels]
            second += shift[tuple(2 * level for level in levels)]
        return transmon.model_copy(
            update={"frequency": frequency, "anharmonicity": second - 2 * frequency}
        )

    def _get_parked_energies(self, name: str, flux: float | None = None) -> np.ndarray:
        """Gets a parked coupler's transmons' energies, at its flux or another."""
        coupler = self.chip.couplers[name]
        flux = self._get_flux(name) if flux is None else flux
        energies = self._parked.get((name, flux))
        if energies is None:
            first, second = (self.chip.transmons[t] for t in coupler.transmons)
            energies = get_parked_energies(first, second, coupler, flux)
            self._parked[(name, flux)] = energies
        return energies

    def _get_flux(self, name: str) -> float:
        coupler = self.chip.couplers[name]
        return coupler.flux_offset + coupler.flux_per_current * self.get_current(name)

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
        raise TwinError(f"the wiring names transmons {unknown} the chip lacks")
    unknown = sorted((set(wiring.fluxes) | set(wiring.biases)) - set(chip.couplers))
    if unknown:
        raise TwinError(f"the wiring names couplers {unknown} the chip lacks")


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
) -> list[tuple[SequencerKey, Acquisition, Acquisition]]:
    """Gets the acquisitions of the sequencers on the input, in time order, each with the one
    played that it repeats, or itself."""
    acquisitions = [
        (key, acquisition, played)
        for key, output in outputs.items()
        if key[0] == sink.slot and sink.index in output.sequencer.inputs
        for acquisition, played in output.timeline.get_all_acquisitions()
    ]
    return sorted(acquisitions, key=lambda item: (item[1].time, item[0]))


def _get_played_acquisitions(
    sink: Port, outputs: dict[SequencerKey, SequencerOutput]
) -> list[tuple[SequencerKey, Acquisition]]:
    """Gets the acquisitions on the input but for those that only repeat another, in time order."""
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
            {a.time for _, a, _ in _get_acquisitions(feedline.sink, outputs)}
        )
        for name in feedline.transmons:
            if acquired:
                times[name] = acquired
    return times


def _get_groups(
    couplers: Mapping[str, Coupler], transmons: Sequence[str], links: Sequence[str]
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Gets the transmons joined by the linking couplers, each group with its couplers."""
    group_of = {name: {name} for name in transmons}
    for name in links:
        first, second = couplers[name].transmons
        joined = group_of[first] | group_of[second]
        for member in joined:
            group_of[member] = joined
    groups = []
    for members in {id(g): g for g in group_of.values()}.values():
        ordered = tuple(name for name in transmons if name in members)
        joining = tuple(
            name for name in links if couplers[name].transmons[0] in members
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
        raise TwinError(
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
        raise TwinError(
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
        for acquisition, _ in outputs[key].timeline.get_all_acquisitions():
            _add_to_bin(bins, key, acquisition, 0j)
