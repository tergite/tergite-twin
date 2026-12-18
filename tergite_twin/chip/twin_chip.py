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
"""The twin of a chip: what the currents and pulses on its lines do to it, and what it does to a readout."""

import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np

from tergite_twin.chip.cell import Cell, get_parked_energies, get_static_energies
from tergite_twin.chip.config import ChipConfig, Coupler, Resonator, Transmon
from tergite_twin.chip.evolution import Pulse, get_read_populations
from tergite_twin.chip.flux import get_coupler_frequency
from tergite_twin.chip.resonator import (
    DressedResonator,
    ParkedCoupler,
    TwinFeedline,
    get_dressed_resonator,
)
from tergite_twin.exc import TwinError
from tergite_twin.signals import Repeat, Tone

# the read transmons' levels, by the time they are read, in ns
Levels = dict[int, dict[str, int]]


class TwinChip:
    """A chip, which knows its lines by its transmons' and couplers' names, not what drives them."""

    def __init__(
        self,
        transmons: Mapping[str, Transmon],
        resonators: Mapping[str, Resonator],
        couplers: Mapping[str, Coupler] | None = None,
        *,
        should_simulate_static_zz: bool = True,
        noise_seed: int | None = None,
    ) -> None:
        """Makes the chip of its true parameters, each given as a model or as a dict of its fields.

        Args:
            transmons: Its transmons, by name.
            resonators: Each transmon's readout resonator, by the transmon's name.
            couplers: The couplers between its transmons, by name.
            should_simulate_static_zz: Whether two driven transmons pick up the static ZZ of
                the parked coupler between them, which plays them together.
            noise_seed: Seeds which level each of its readings finds and the noise on it, so
                that each twin made on it reads the same; fresh for each twin if None.

        Raises:
            ValueError: A parameter is missing, unknown or out of its range, or the names do not
                match each other.
        """
        self._config = ChipConfig(
            transmons=transmons, resonators=resonators, couplers=couplers or {}
        )
        self.should_simulate_static_zz = should_simulate_static_zz
        self.noise_seed = noise_seed
        self._currents: dict[str, float] = {}
        self._cells: dict[tuple[tuple[str, ...], ...], Cell] = {}
        self._parked: dict[tuple[str, float], np.ndarray] = {}

    @property
    def transmons(self) -> dict[str, Transmon]:
        """Its transmons' true parameters, by name."""
        return self._config.transmons

    @property
    def resonators(self) -> dict[str, Resonator]:
        """Its resonators' true parameters, by their transmons' names."""
        return self._config.resonators

    @property
    def couplers(self) -> dict[str, Coupler]:
        """Its couplers' true parameters, by name."""
        return self._config.couplers

    def set_current(self, coupler: str, current: float) -> None:
        """Sets the DC current through a coupler's flux bias, which moves its flux.

        Its frequency moves with it, and so do those of its transmons and their resonators.

        Args:
            coupler: The coupler's name.
            current: The current, in amperes.

        Raises:
            TwinError: The chip has no such coupler.
        """
        if coupler not in self.couplers:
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
        if coupler not in self.couplers:
            raise TwinError(f"the chip has no coupler {coupler}")
        return self._currents.get(coupler, 0.0)

    def get_feedline(self, transmons: Sequence[str]) -> TwinFeedline:
        """Gets the feedline that reads the transmons, as the couplers' currents leave it.

        Args:
            transmons: The transmons whose resonators hang on it.

        Returns:
            The feedline.
        """
        return TwinFeedline({name: self._get_resonator(name) for name in transmons})

    def draw_levels(
        self,
        tones: Mapping[str, Sequence[Tone]],
        times: Mapping[str, list[int]],
        rng: np.random.Generator,
        repeats: Collection[Repeat] = (),
    ) -> Levels:
        """Plays tones on the chip from its ground state, and draws what each reading finds.

        A cell's levels are drawn jointly. Couplers whose flux lines play join their
        transmons into a cell, and so do parked couplers between driven transmons if they pick
        up its static ZZ; every other transmon is a cell of its own.

        Args:
            tones: The tones on each transmon's drive line and each coupler's flux line, by
                its name.
            times: When each transmon is read, in ns.
            rng: Draws the levels.
            repeats: The shots that the run repeats, whose repeats the tones leave out.

        Returns:
            Each read transmon's level at each of its readings.

        Raises:
            TwinError: The tones overlap where the twin cannot play them together, or a
                reading falls within one.
        """
        pulses = {
            name: [Pulse(name, tone) for tone in tones.get(name, ())]
            for name in [*self.transmons, *self.couplers]
        }
        active = [name for name in self.couplers if pulses[name]]
        links = active + self._get_static_links(pulses, active)
        levels: Levels = {time: {} for names in times.values() for time in names}
        for transmons, couplers in _get_groups(self.couplers, self.transmons, links):
            cell_pulses = [
                pulse
                for name in [*transmons, *couplers]
                for pulse in pulses.get(name, [])
            ]
            read = {name: times[name] for name in transmons if times.get(name)}
            if read:
                cell = self._get_cell(transmons, couplers, active)
                self._draw_cell_levels(cell, cell_pulses, read, levels, rng, repeats)
        return levels

    def _get_static_links(
        self, pulses: Mapping[str, list[Pulse]], active: Sequence[str]
    ) -> list[str]:
        """Gets the parked couplers whose static ZZ joins their transmons, both driven."""
        if not self.should_simulate_static_zz:
            return []
        driven = {name for name in self.transmons if pulses[name]}
        driven |= {t for name in active for t in self.couplers[name].transmons}
        return [
            name
            for name, coupler in self.couplers.items()
            if name not in active and set(coupler.transmons) <= driven
        ]

    def _draw_cell_levels(
        self,
        cell: Cell,
        pulses: list[Pulse],
        times: dict[str, list[int]],
        levels: Levels,
        rng: np.random.Generator,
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
        for time, draw in zip(read, rng.random(len(read)), strict=True):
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
        parked = tuple(name for name in self.couplers if name not in active)
        key = (transmons, modes, static, parked)
        cells = self._cells
        cell = cells.get(key)
        if cell is None:
            cell = Cell(
                {name: self._get_shifted(name, parked) for name in transmons},
                {name: self.couplers[name] for name in modes},
                {name: self._get_flux(name) for name in modes},
                {
                    self.couplers[name].transmons: get_static_energies(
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
        resonator, transmon = self.resonators[name], self.transmons[name]
        parked = [n for n, c in self.couplers.items() if name in c.transmons]
        if not parked:
            return get_dressed_resonator(resonator, transmon, transmon)
        couplers = [self._get_parked_coupler(coupler, name) for coupler in parked]
        moved = self._get_shifted(name, parked)
        return get_dressed_resonator(resonator, transmon, moved, couplers)

    def _get_parked_coupler(self, name: str, transmon: str) -> ParkedCoupler:
        """Gets a parked coupler as the resonator of one of its transmons meets it."""
        coupler = self.couplers[name]
        side = coupler.transmons.index(transmon)
        other = self.transmons[coupler.transmons[1 - side]]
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
        transmon = self.transmons[name]
        frequency, second = (
            transmon.frequency,
            2 * transmon.frequency + transmon.anharmonicity,
        )
        for coupler in parked:
            config = self.couplers[coupler]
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
        coupler = self.couplers[name]
        flux = self._get_flux(name) if flux is None else flux
        energies = self._parked.get((name, flux))
        if energies is None:
            first, second = (self.transmons[t] for t in coupler.transmons)
            energies = get_parked_energies(first, second, coupler, flux)
            self._parked[(name, flux)] = energies
        return energies

    def _get_flux(self, name: str) -> float:
        coupler = self.couplers[name]
        return coupler.flux_offset + coupler.flux_per_current * self.get_current(name)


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
