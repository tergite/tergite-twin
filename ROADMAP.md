# Roadmap

What tergite-twin may do next. Nothing here is promised or dated; the most useful items come first in each list.

Keep it current: the change that finishes an item deletes it here and adds it to the [change log](./CHANGELOG.md), and
one that finds a new gap adds it here and to the docs' [limits](./docs/limits.md).

## Catch more mistakes

Cases where the hardware would fail or differ and the twin says nothing.

- [ ] Refuse a program longer than a readout module's sequencer holds: 12,288 instructions on a QRM, where the assembler
      stops only at a QCM's 16,384.
- [ ] Follow the markers that switch an RF output on, so that a program that leaves it off plays nothing.
- [ ] Return thresholded acquisitions, which are always 0 now.
- [ ] Return scope acquisitions, which time-of-flight measurements read.

## Play more programs

- [ ] Play conditionally on an acquisition (`set_cond` and the latches), for active reset.
- [ ] Stand in for the SPI rack that biases the couplers, so that tergite-tuner's coupler spectroscopy nodes run on the
      twin; a test calls `Lab.set_current` now.
- [ ] Play two tones that overlap on one line, such as drives of both transitions of a transmon.
- [ ] Play a flux pulse while a transmon of its cell is driven.
- [ ] Play a schedule's repeated shots without running its program again for each: a bragi-quantum recalibration of one
      transmon takes minutes, most of them in randomized benchmarking.
- [ ] Support qblox-instruments 1.4, whose driver connects its modules in yet another way.
- [ ] Move the examples and the tutorial to qblox-scheduler, once tergite-backend has left quantify-scheduler.

## Come closer to a real chip

Each of these should be off unless the chip's configuration asks for it, so that tests stay simple.

- [ ] Crosstalk between drive lines and between flux lines.
- [ ] A residual excited population, as a warm chip has.
- [ ] Mixers with LO leakage and an image, so that a mixer calibration has something to correct.
- [ ] Frequencies, T1 and T2 that drift during a run.
- [ ] Measure on a cluster whether `set_ph_delta` advances or delays the NCO, then drop `should_phases_advance` for what
      it does: tergite-autocalibration's CZ phases need the one, Qblox's documentation and bragi's Ramsey the other.
- [ ] Compare the twin's CZ chevron and Rabi with ones measured on a chip whose parameters are known.

## Keep the project in order

- [ ] Publish to PyPI by [trusted publishing](https://docs.pypi.org/trusted-publishers/), with no token to keep.
