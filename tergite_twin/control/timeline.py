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
"""What running a program does in real time, and how its shots repeat."""

import math
from bisect import bisect_left
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import NamedTuple

TURN = 2 * math.pi


class Update(NamedTuple):
    """The parameters the real-time pipeline plays with from ``time`` on, in ns."""

    time: int
    gains: tuple[float, float]
    offsets: tuple[float, float]
    nco_frequency: float
    # what the NCO accumulated, and apart from it what the program set on it, in radians: the
    # line it drives decides whether its carrier runs ahead or behind by the second
    nco_phase: float
    nco_offset: float
    markers: int


class Play(NamedTuple):
    """A waveform pair the sequencer starts playing at ``time``, in ns: their indices, path 0 then 1."""

    time: int
    waveforms: tuple[int, int]


class Acquisition(NamedTuple):
    """An acquisition the sequencer starts at ``time``, in ns, into a bin; ``weights`` if weighed."""

    time: int
    acquisition: int
    bin: int
    weights: tuple[int, int] | None


class Repeat(NamedTuple):
    """A shot that the run went on to repeat, whose repeats the timeline leaves out.

    Each repeat does what the shot does a period after the one before it, its NCO's phases and its
    acquisitions' bins moved on by as much as from the shot before to that one.

    Attributes:
        start: When the shot starts, in ns.
        period: How long it lasts, in ns.
        count: How many repeats of it are left out.
    """

    start: int
    period: int
    count: int

    @property
    def stop(self) -> int:
        """When the last repeat left out stops, in ns."""
        return self.start + (self.count + 1) * self.period


@dataclass(frozen=True)
class Timeline:
    """What a run of a program did in real time, each list in time order, and when it stopped.

    What its repeats left out is not in the lists; `expand` adds it.
    """

    updates: tuple[Update, ...]
    plays: tuple[Play, ...]
    acquisitions: tuple[Acquisition, ...]
    duration: int
    repeats: tuple[Repeat, ...] = ()

    def expand(self, kept: Collection[Repeat] = ()) -> "Timeline":
        """Gets the timeline with what its repeats left out.

        Args:
            kept: The repeats to keep as they are.

        Returns:
            The timeline, of only the kept repeats.
        """
        expanded = [repeat for repeat in self.repeats if repeat not in kept]
        if not expanded:
            return self
        updates, plays = [*self.updates], [*self.plays]
        acquisitions = [*self.acquisitions]
        for repeat in expanded:
            updates += _repeat_updates(self.updates, repeat)
            plays += _repeat_plays(self.plays, repeat)
            acquisitions += [a for a, _ in self._repeat_acquisitions(repeat)]
        return Timeline(
            tuple(sorted(updates, key=_get_time)),
            tuple(sorted(plays, key=_get_time)),
            tuple(sorted(acquisitions, key=_get_time)),
            self.duration,
            tuple(repeat for repeat in self.repeats if repeat in kept),
        )

    def get_all_acquisitions(self) -> list[tuple[Acquisition, Acquisition]]:
        """Gets the run's acquisitions, those its repeats left out included, in no order.

        Returns:
            Each acquisition, with the one in the timeline that it repeats, or itself.
        """
        acquisitions = [(acquisition, acquisition) for acquisition in self.acquisitions]
        for repeat in self.repeats:
            acquisitions += self._repeat_acquisitions(repeat)
        return acquisitions

    def is_active(self, start: int, stop: int) -> bool:
        """Whether the sequencer does anything in real time within a stretch, but for waits.

        Args:
            start: The stretch's start, in ns.
            stop: Its stop, in ns.
        """
        return any(
            start <= event.time < stop
            for events in (self.updates, self.plays, self.acquisitions)
            for event in events
        ) or any(r.start < stop and start < r.stop for r in self.repeats)

    def _repeat_acquisitions(
        self, repeat: Repeat
    ) -> list[tuple[Acquisition, Acquisition]]:
        """Gets the acquisitions a repeat left out, each with the one in the timeline it repeats."""
        pairs = _get_repeated(self.acquisitions, repeat)
        return [
            (
                last._replace(
                    time=last.time + n * repeat.period,
                    bin=last.bin + n * (last.bin - before.bin),
                ),
                last,
            )
            for n in range(1, repeat.count + 1)
            for before, last in pairs
        ]


def get_common_repeats(timelines: Collection[Timeline]) -> frozenset[Repeat]:
    """Gets the repeats that sequencers running together share.

    Args:
        timelines: Their timelines.

    Returns:
        The repeats during which each sequencer has the same one, or does nothing.
    """
    return frozenset(
        repeat
        for repeat in {repeat for timeline in timelines for repeat in timeline.repeats}
        if all(
            repeat in timeline.repeats
            or not timeline.is_active(repeat.start - repeat.period, repeat.stop)
            for timeline in timelines
        )
    )


def _get_time(event: Update | Play | Acquisition) -> int:
    return event.time


def _get_repeated[Event: (Update, Play, Acquisition)](
    events: Sequence[Event], repeat: Repeat
) -> list[tuple[Event, Event]]:
    """Gets each event of the repeated shot, with the same one of the shot before."""
    first = bisect_left(events, repeat.start, key=_get_time)
    last = bisect_left(events, repeat.start + repeat.period, key=_get_time)
    before = events[2 * first - last : first]
    return list(zip(before, events[first:last], strict=True))


def _repeat_plays(plays: Sequence[Play], repeat: Repeat) -> list[Play]:
    return [
        play._replace(time=play.time + n * repeat.period)
        for n in range(1, repeat.count + 1)
        for _, play in _get_repeated(plays, repeat)
    ]


def _repeat_updates(updates: Sequence[Update], repeat: Repeat) -> list[Update]:
    return [
        last._replace(
            time=last.time + n * repeat.period,
            nco_phase=_advance_phase(before.nco_phase, last.nco_phase, n),
            nco_offset=_advance_phase(before.nco_offset, last.nco_offset, n),
        )
        for n in range(1, repeat.count + 1)
        for before, last in _get_repeated(updates, repeat)
    ]


def _advance_phase(before: float, last: float, count: int) -> float:
    """Moves a phase on from the last by a count of what it moved on from the one before."""
    return math.remainder(last + count * math.remainder(last - before, TURN), TURN)
