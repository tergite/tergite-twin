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
"""A feedline's readout: the tones through its resonators, and what an acquisition integrates of them."""

import math
from collections.abc import Hashable, Mapping
from dataclasses import dataclass

import numpy as np

from tergite_twin.chip.resonator import DressedResonator, get_transmission
from tergite_twin.control import Acquisition
from tergite_twin.exc import TwinError
from tergite_twin.lab.signals import SequencerOutput

# the integration over which a feedline's noise is defined, in ns
NOISE_INTEGRATION = 1000


@dataclass(frozen=True)
class Source:
    """A sequencer that drives a feedline, its output's LO and its scale to the chip."""

    output: SequencerOutput
    lo_frequency: float
    scale: float


@dataclass(frozen=True)
class Sink:
    """The input a feedline reaches: its LO, the scale from the chip to it, and the delay."""

    lo_frequency: float
    scale: float
    noise: float
    delay: int = 0


def get_integration(
    acquirer: SequencerOutput,
    acquisition: Acquisition,
    sources: list[Source],
    resonators: Mapping[str, DressedResonator],
    levels: Mapping[str, int],
    sink: Sink,
    kept: dict[Hashable, tuple[float, ...]] | None = None,
) -> complex:
    """Gets what an acquisition integrates, its transmons in the levels, without noise.

    Args:
        acquirer: The acquiring sequencer's output, whose NCO demodulates.
        acquisition: The acquisition.
        sources: The sequencers driving the feedline.
        resonators: The resonators on the feedline, as their couplers dress them, by
            transmon name.
        levels: Each of those transmons' level.
        sink: The input the feedline reaches.
        kept: What the run's earlier acquisitions integrated, kept for those that repeat
            them; each acquisition is integrated sample by sample if None.

    Returns:
        The integrated I plus i Q, the sum over the integration, in full-scale units.
    """
    start = acquisition.time
    weights = _get_weights(acquirer, acquisition)
    stop = start + len(weights[0])
    if kept is not None:
        value = _get_kept_integration(
            acquirer, acquisition, weights, sources, resonators, levels, sink, kept
        )
        if value is not None:
            return value
    received = sum(
        (
            _get_received(source, start, stop, resonators, levels, sink)
            for source in sources
        ),
        start=np.zeros(stop - start, dtype=complex),
    )
    if acquirer.sequencer.is_demodulated:
        received = received * np.exp(-1j * acquirer.get_phases(start, stop))
    return complex(
        np.sum(weights[0] * received.real) + 1j * np.sum(weights[1] * received.imag)
    )


def get_noise_deviation(
    acquirer: SequencerOutput, acquisition: Acquisition, sink: Sink
) -> float:
    """Gets the standard deviation of an acquisition's integrated I, and of its Q.

    Args:
        acquirer: The acquiring sequencer's output.
        acquisition: The acquisition.
        sink: The input the feedline reaches.

    Returns:
        The standard deviation, in full-scale units.
    """
    length = len(_get_weights(acquirer, acquisition)[0])
    return sink.noise * math.sqrt(NOISE_INTEGRATION / length) * length


def _get_weights(
    acquirer: SequencerOutput, acquisition: Acquisition
) -> tuple[np.ndarray, np.ndarray]:
    """Gets the weights of each path, ones over the integration length for an unweighed acquisition."""
    sequencer = acquirer.sequencer
    if acquisition.weights is None:
        ones = np.ones(sequencer.integration_length)
        return ones, ones
    try:
        first, second = (
            np.asarray(sequencer.weights[i], dtype=float) for i in acquisition.weights
        )
    except KeyError:
        raise TwinError(
            f"sequencer {sequencer.index} acquires with weights {acquisition.weights} it was not sent"
        ) from None
    if len(first) != len(second):
        raise TwinError(
            f"sequencer {sequencer.index} weighs its two paths over different lengths"
        )
    return first, second


def _get_kept_integration(
    acquirer: SequencerOutput,
    acquisition: Acquisition,
    weights: tuple[np.ndarray, np.ndarray],
    sources: list[Source],
    resonators: Mapping[str, DressedResonator],
    levels: Mapping[str, int],
    sink: Sink,
    kept: dict[Hashable, tuple[float, ...]],
) -> complex | None:
    """Gets an integration from the sums of one that repeats it, but for its NCOs' phases.

    None if an NCO jumps in the integration, which is then integrated sample by sample.
    """
    start = acquisition.time
    stop = start + len(weights[0])
    acquired = _get_steady_nco(acquirer, start, stop, acquirer.sequencer.is_demodulated)
    if acquired is None:
        return None
    value = 0j
    for source in sources:
        sent = _get_steady_nco(
            source.output,
            start - sink.delay,
            stop - sink.delay,
            source.output.sequencer.is_modulated,
        )
        if sent is None:
            return None
        sums = _get_sums(
            source,
            (start - sink.delay, stop - sink.delay),
            (sent[0], acquired[0]),
            (acquirer, acquisition, weights),
            resonators,
            levels,
            sink,
            kept,
        )
        value += _get_turned(
            sums,
            sent[1]
            - acquired[1]
            + 2 * math.pi * (source.lo_frequency - sink.lo_frequency) * 1e-9 * start,
        )
    return value


def _get_turned(sums: tuple[float, ...], turn: float) -> complex:
    """Gets the integration of a pattern turned by a phase, from its weighted sums."""
    cosine, sine = math.cos(turn), math.sin(turn)
    return complex(cosine * sums[0] - sine * sums[1], sine * sums[2] + cosine * sums[3])


def _get_steady_nco(
    output: SequencerOutput, start: int, stop: int, is_used: bool
) -> tuple[float, float] | None:
    """Gets the frequency and starting phase of an NCO over a stretch, zeros if it is not
    used; None if either jumps in the stretch."""
    return output.get_steady_nco(start, stop) if is_used else (0.0, 0.0)


def _get_sums(
    source: Source,
    stretch: tuple[int, int],
    frequencies: tuple[float, float],
    acquiring: tuple[SequencerOutput, Acquisition, tuple[np.ndarray, np.ndarray]],
    resonators: Mapping[str, DressedResonator],
    levels: Mapping[str, int],
    sink: Sink,
    kept: dict[Hashable, tuple[float, ...]],
) -> tuple[float, ...]:
    """Gets each path's weighted sums of the real and imaginary parts of a source's pattern,
    kept for the stretches that repeat it."""
    acquirer, acquisition, weights = acquiring
    key = (
        id(source),
        id(acquirer),
        acquisition.weights,
        source.output.get_baseband_key(*stretch),
        tuple(levels[name] for name in resonators),
        frequencies,
    )
    sums = kept.get(key)
    if sums is None:
        pattern = _get_pattern(
            source, *stretch, frequencies[0] - frequencies[1], resonators, levels, sink
        )
        sums = tuple(
            float(np.dot(weight, part))
            for weight in weights
            for part in (pattern.real, pattern.imag)
        )
        kept[key] = sums
    return sums


def _get_pattern(
    source: Source,
    start: int,
    stop: int,
    detuning: float,
    resonators: Mapping[str, DressedResonator],
    levels: Mapping[str, int],
    sink: Sink,
) -> np.ndarray:
    """Gets what a source's stretch puts on the input, demodulated, but for the phases its
    NCO and the acquirer's have at its start: what repeats from shot to shot."""
    sent = source.output.get_baseband(start, stop) * source.scale
    if not sent.any():
        return np.zeros(stop - start, dtype=complex)
    frequency = source.lo_frequency + (
        source.output.get_nco(start)[0] if source.output.sequencer.is_modulated else 0.0
    )
    frequencies = np.full(stop - start, frequency)
    transmission = _get_transmission(resonators, levels, frequencies, np.abs(sent))
    beat = 2 * math.pi * (source.lo_frequency - sink.lo_frequency) * 1e-9
    ramp = np.exp(1j * (2 * math.pi * detuning * 1e-9 + beat) * np.arange(stop - start))
    lag = math.fmod(source.lo_frequency * sink.delay * 1e-9, 1.0)
    return transmission * sent * sink.scale * ramp * np.exp(-2j * math.pi * lag)


def _get_received(
    source: Source,
    start: int,
    stop: int,
    resonators: Mapping[str, DressedResonator],
    levels: Mapping[str, int],
    sink: Sink,
) -> np.ndarray:
    """Gets what a source's tone puts on the input, relative to the input's LO."""
    sent_start, sent_stop = start - sink.delay, stop - sink.delay
    sent = source.output.get_output(sent_start, sent_stop) * source.scale
    if not sent.any():
        return np.zeros(stop - start, dtype=complex)
    frequencies = source.output.get_frequencies(
        sent_start, sent_stop, source.lo_frequency
    )
    transmission = _get_transmission(resonators, levels, frequencies, np.abs(sent))
    beat = 2 * math.pi * (source.lo_frequency - sink.lo_frequency) * 1e-9
    shift = np.exp(1j * beat * np.arange(start, stop)) if beat else 1.0
    lag = math.fmod(source.lo_frequency * sink.delay * 1e-9, 1.0)
    return transmission * sent * sink.scale * shift * np.exp(-2j * math.pi * lag)


def _get_transmission(
    resonators: Mapping[str, DressedResonator],
    levels: Mapping[str, int],
    frequencies: np.ndarray,
    amplitudes: np.ndarray,
) -> np.ndarray:
    """Gets the feedline's transmission past all its resonators, sample by sample."""
    transmission = np.ones(len(frequencies), dtype=complex)
    for name, resonator in resonators.items():
        transmission *= get_transmission(
            resonator, frequencies, levels[name], amplitudes
        )
    return transmission
