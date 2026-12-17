# Limits

What the twin does not do. Where it can tell, it raises a `TwinError` that says what it could not play. Where it cannot,
the readings differ from the hardware's without a word, so check the second table before you trust a result.

## Refused

| What | Detail |
| --- | --- |
| Other modules | it plays QCM, QCM-RF, QRM and QRM-RF, and an SPI rack's S4g |
| Conditional playback | `set_cond` must be off; there is no active reset |
| Some instructions | `acquire_ttl`, and any other it does not run |
| Two tones at once on a line | such as drives of two transitions that overlap |
| A flux pulse during another tone | on the coupler or a transmon simulated with it |
| A pulse during a reading | on the transmon being read |
| More than five coupled elements | transmons and couplers that a run plays together |

## Silently different

| What | On the twin |
| --- | --- |
| Program length | a QRM's sequencer holds 12,288 instructions, but the twin runs up to a QCM's 16,384 on it |
| Several clusters | they always share a clock and start together, even if your settings give them no common clock or trigger |
| Output switches | a marker that would leave an RF output off is ignored |
| Mixer corrections | ignored, as every mixer is ideal: no LO leakage, no image |
| Thresholded acquisitions | always 0; threshold the integrated values yourself |
| Scope acquisitions | not recorded |
| Resonators during a flux pulse | each stays where its coupler's DC current leaves it |
| Crosstalk | none, between drive lines or flux lines |
| Drift and flux noise | none; T1, T2 and frequencies are constant |
| Temperature | a run starts in \|0⟩ and transmons relax to it |

## Slow

The twin plays a loop's first shots and repeats what they did for the rest, so more shots cost little. It plays every
shot only of a loop whose shots differ by more than when they play and which bins they acquire into, such as one that
sweeps an amplitude from shot to shot. What takes long is the first play of each pulse, a coupler's flux pulses above
all: a sweep of many of them takes longer than their shots.

The {source}`roadmap <ROADMAP.md>` says which of these are planned.

## Versions

The twin replaces parts of qblox-instruments' driver that are not public, so it supports only the versions its tests
run on:

| qblox-instruments | Compiler |
| --- | --- |
| 0.14 | quantify-scheduler 0.22 |
| 1.3 | qblox-scheduler 1.0.0b6, as bragi-quantum uses |

It needs Python 3.12 or 3.13.
