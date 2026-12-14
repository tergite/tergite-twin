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
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from tergite_sim.chip.config import Resonator
from tergite_sim.chip.resonator import get_transmission
from tergite_sim.control import Acquisition
from tergite_sim.exc import SimError
from tergite_sim.lab.signals import SequencerOutput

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
    resonators: Mapping[str, Resonator],
    levels: Mapping[str, int],
    sink: Sink,
) -> complex:
    """Gets what an acquisition integrates, its transmons in the levels, without noise.

    Args:
        acquirer: The acquiring sequencer's output, whose NCO demodulates.
        acquisition: The acquisition.
        sources: The sequencers driving the feedline.
        resonators: The resonators on the feedline, by transmon name.
        levels: Each of those transmons' level.
        sink: The input the feedline reaches.

    Returns:
        The integrated I plus i Q, the sum over the integration, in full-scale units.
    """
    start = acquisition.time
    weights = _get_weights(acquirer, acquisition)
    stop = start + len(weights[0])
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
        raise SimError(
            f"sequencer {sequencer.index} acquires with weights {acquisition.weights} it was not sent"
        ) from None
    if len(first) != len(second):
        raise SimError(
            f"sequencer {sequencer.index} weighs its two paths over different lengths"
        )
    return first, second


def _get_received(
    source: Source,
    start: int,
    stop: int,
    resonators: Mapping[str, Resonator],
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
    resonators: Mapping[str, Resonator],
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
