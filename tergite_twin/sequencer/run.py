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
"""A run of the clusters' sequencers: what they send out of the outputs, and acquire from the inputs."""

import math
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from tergite_twin.exc import TwinError
from tergite_twin.sequencer.acquisition import (
    Sink,
    Source,
    get_integration,
    get_noise_deviation,
)
from tergite_twin.sequencer.output import SequencerOutput, get_tones
from tergite_twin.sequencer.q1 import run_program
from tergite_twin.sequencer.setup import ModuleSetup
from tergite_twin.sequencer.timeline import Acquisition, get_common_repeats
from tergite_twin.signals import Repeat, Tone, Transmission

# a cluster's name, a module's slot in it and, on that, a sequencer's index
SequencerKey = tuple[str, int, int]
# how near the readings of two shots are, relative to them, for a run's to be taken as alike
STEADY_READING = 1e-9


@dataclass(frozen=True)
class AcquiredBins:
    """An acquisition's bins: the sum of what each bin integrated, and how many times it did."""

    values: np.ndarray
    counts: np.ndarray


class Connector(NamedTuple):
    """An output or input on a module's front, and the factor by which its cable scales an amplitude."""

    cluster: str
    slot: int
    index: int
    scale: float = 1.0


class SequencerRun:
    """A run of the started sequencers of every cluster together, from their common start.

    Attributes:
        repeats: The shots that the sequencers repeat together, whose repeats their outputs
            leave out.
        bins: Each acquiring sequencer's bins, by acquisition index.
    """

    def __init__(
        self,
        modules: Mapping[str, Sequence[ModuleSetup]],
        ahead: Collection[Connector] = (),
    ) -> None:
        """Runs the sequencers' programs.

        Args:
            modules: Each cluster's modules, by its name, each with the sequencers that run.
            ahead: The outputs whose line's carrier runs ahead by a set phase, not behind.

        Raises:
            TwinError: The twin cannot run a program.
        """
        self._modules = {
            (cluster, module.slot): module
            for cluster, setups in modules.items()
            for module in setups
        }
        self._ahead = {output[:3] for output in ahead}
        self._timelines = {
            (*place, sequencer.index): run_program(
                sequencer.program, sequencer.nco_frequency, should_fold=True
            )
            for place, module in self._modules.items()
            for sequencer in module.sequencers
        }
        self.repeats = get_common_repeats(self._timelines.values())
        self._outputs = self._get_outputs()
        self.bins = _get_empty_bins(self._modules)

    def expand_repeats(self, kept: Collection[Repeat]) -> None:
        """Adds to the outputs what their repeats left out.

        Args:
            kept: The repeats to keep as they are.
        """
        if set(kept) != self.repeats:
            self.repeats = frozenset(kept)
            self._outputs = self._get_outputs()

    def get_tones(self, output: Connector) -> list[Tone]:
        """Gets the tones that the sequencers send down an output.

        Args:
            output: The output.

        Returns:
            Its tones, their amplitudes those at the cable's other end.
        """
        return [
            tone
            for source in self._get_sources(output)
            for tone in get_tones(source.output, source.lo_frequency, source.scale)
        ]

    def receive(
        self, source: Connector, sink: Connector, noise: float = 0.0, delay: int = 0
    ) -> "Receiver":
        """Gets what reads the tones of an output on the input that they come back to.

        Args:
            source: The output.
            sink: The input.
            noise: The standard deviation of the I, and of the Q, that the input averages over
                a microsecond, in full-scale units.
            delay: The time of flight from the output to the input, in ns.

        Returns:
            The receiver.
        """
        module = self._modules.get(sink[:2], ModuleSetup(sink.slot, ()))
        attenuation = module.input_attenuations.get(sink.index, 0.0)
        receiving = Sink(
            lo_frequency=module.input_frequencies.get(sink.index, 0.0),
            scale=sink.scale * _from_decibels(-attenuation),
            noise=noise,
            delay=delay,
        )
        acquirers = {
            key: sequencer
            for key, sequencer in self._outputs.items()
            if key[:2] == sink[:2] and sink.index in sequencer.sequencer.inputs
        }
        return Receiver(self._get_sources(source), receiving, acquirers, self.bins)

    def is_acquiring(self) -> bool:
        """Whether any sequencer acquires."""
        return any(output.timeline.acquisitions for output in self._outputs.values())

    def count_unwired(self) -> None:
        """Counts, as zeros, the acquisitions of the sequencers whose input nothing reached."""
        for key, acquisitions in self.bins.items():
            if any(acquired.counts.any() for acquired in acquisitions.values()):
                continue
            for acquisition, _ in self._outputs[key].timeline.get_all_acquisitions():
                _add_to_bin(self.bins, key, acquisition, 0j)

    def _get_outputs(self) -> dict[SequencerKey, SequencerOutput]:
        """Gets what each sequencer outputs over its timeline, which keeps the repeats alone."""
        return {
            (*place, sequencer.index): SequencerOutput(
                sequencer,
                self._timelines[(*place, sequencer.index)].expand(self.repeats),
                any((*place, index) in self._ahead for index in sequencer.outputs),
            )
            for place, module in self._modules.items()
            for sequencer in module.sequencers
        }

    def _get_sources(self, output: Connector) -> list[Source]:
        """Gets the sequencers that drive an output."""
        module = self._modules.get(output[:2])
        if module is None:
            return []
        attenuation = module.output_attenuations.get(output.index, 0.0)
        return [
            Source(
                self._outputs[(*output[:2], sequencer.index)],
                module.output_frequencies.get(output.index, 0.0),
                output.scale * _from_decibels(-attenuation),
            )
            for sequencer in module.sequencers
            if output.index in sequencer.outputs
        ]


class Receiver:
    """An input of a cluster, and the sequencers that acquire the tones that come back to it."""

    def __init__(
        self,
        sources: list[Source],
        sink: Sink,
        acquirers: Mapping[SequencerKey, SequencerOutput],
        bins: dict[SequencerKey, dict[int, AcquiredBins]],
    ) -> None:
        """Makes the receiver.

        Args:
            sources: The sequencers whose tones come back to the input.
            sink: The input.
            acquirers: The sequencers that acquire from it.
            bins: The run's bins.
        """
        self._sources = sources
        self._sink = sink
        self._acquirers = acquirers
        self._bins = bins
        # what the acquisitions so far integrated, for those that share it
        self._kept: dict[Hashable, tuple[float, ...]] = {}
        self._values: dict[Hashable, complex] = {}

    def get_times(self) -> list[int]:
        """Gets when the input acquires.

        Returns:
            The times, in ns, in order.
        """
        return sorted({acquisition.time for _, acquisition, _ in self._get_all()})

    def is_steady(self, transmission: Transmission, repeat: Repeat) -> bool:
        """Whether the repeated shot integrates what the shot before it does.

        It does not if its tone's phase moves on against its demodulation's, or if it leaves
        one unread that the run reads.

        Args:
            transmission: What the feedline does to the tones.
            repeat: The repeated shot.
        """
        played = [
            (key, acquisition)
            for key, acquirer in self._acquirers.items()
            for acquisition in acquirer.timeline.acquisitions
        ]
        if not played:
            return True
        played.sort(key=lambda item: (item[1].time, item[0]))
        before, last = (
            np.array(
                [
                    self._integrate(key, a, transmission)
                    for key, a in played
                    if start <= a.time < start + repeat.period
                ]
            )
            for start in (repeat.start - repeat.period, repeat.start)
        )
        return bool(len(last)) and not np.any(
            abs(last - before) > STEADY_READING * abs(last)
        )

    def acquire(
        self,
        get_transmission: Callable[[int], Transmission],
        rng: np.random.Generator,
    ) -> None:
        """Acquires into the run's bins.

        Args:
            get_transmission: Gets what the feedline does to the tones that are read at a
                time, in ns.
            rng: Draws the input's noise.

        Raises:
            TwinError: A sequencer acquires into a bin, or with weights, that it was not given.
        """
        for key, acquisition, played in self._get_all():
            value = self._integrate(key, played, get_transmission(acquisition.time))
            deviation = get_noise_deviation(self._acquirers[key], played, self._sink)
            noise = complex(*rng.normal(0.0, deviation, 2)) if deviation else 0j
            _add_to_bin(self._bins, key, acquisition, value + noise)

    def _get_all(self) -> list[tuple[SequencerKey, Acquisition, Acquisition]]:
        """Gets the input's acquisitions, in time order, each with the one played that it
        repeats, or itself."""
        acquisitions = [
            (key, acquisition, played)
            for key, acquirer in self._acquirers.items()
            for acquisition, played in acquirer.timeline.get_all_acquisitions()
        ]
        return sorted(acquisitions, key=lambda item: (item[1].time, item[0]))

    def _integrate(
        self, key: SequencerKey, acquisition: Acquisition, transmission: Transmission
    ) -> complex:
        state = (key, acquisition, transmission.key)
        if state not in self._values:
            self._values[state] = get_integration(
                self._acquirers[key],
                acquisition,
                self._sources,
                transmission,
                self._sink,
                self._kept,
            )
        return self._values[state]


def _get_empty_bins(
    modules: Mapping[tuple[str, int], ModuleSetup],
) -> dict[SequencerKey, dict[int, AcquiredBins]]:
    return {
        (*place, sequencer.index): {
            index: AcquiredBins(
                np.zeros(count, dtype=complex), np.zeros(count, dtype=np.int64)
            )
            for index, count in sequencer.bin_counts.items()
        }
        for place, module in modules.items()
        for sequencer in module.sequencers
        if sequencer.bin_counts
    }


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
            f"sequencer {key[2]} of slot {key[1]} of {key[0]} acquires into bin {acquisition.bin} of "
            f"acquisition {acquisition.acquisition}, which it was not given"
        )
    acquired.values[acquisition.bin] += value
    acquired.counts[acquisition.bin] += 1
