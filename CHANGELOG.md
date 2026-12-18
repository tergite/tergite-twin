# Change log

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/)
and this project follows versions of format `{year}.{month}.{patch_number}`.

## [Unreleased]

## [2026.12.5] - 2026-12-18

### Changed

- [BREAKING] Changed the seed of a twin's readings into the chip's `noise_seed`, so that its configuration says all a
  chip does; it was `TergiteTwin`'s `seed`, which is gone
- Changed the examples and the get-started tutorial to compile with qblox-scheduler 1.0.0b6, as tergite-backend and
  bragi-quantum do; they used quantify-scheduler 0.22

## [2026.12.4] - 2026-12-17

### Fixed

- Fixed runs with the OpenBLAS of numpy's and scipy's Linux wheels by keeping BLAS to one thread during a run, after which
  the host's setting returns; its thread per core fought over the twin's small matrices, and runs took several times as long

## [2026.12.3] - 2026-12-17

### Added

- [BREAKING] Added `TergiteTwin`, which takes named components, each a `TwinCluster` or a `TwinSpiRack` made on a `TwinChip`,
  and the wiring between them, and starts and stops them; it replaces `Lab`, which was no part of a real setup
- [BREAKING] Added `TwinChip`, which takes a chip's true parameters in place of `ChipConfig`
- Added several clusters and SPI racks on one chip, played together from a common start; a chip could have one of each
- Added errors, as the twin is made, for a wiring to a component, module, output or input that is not there, or of two
  feedlines to one input; a drive from such an output played nothing, without a word

### Changed

- [BREAKING] Changed `Port` and `BiasLine` to name the component they are on
- [BREAKING] Renamed the package `tergite_twin.control` to `tergite_twin.sequencer`, and moved what was in
  `tergite_twin.lab` to the chip, the sequencer or the instrument that does it

## [2026.12.2] - 2026-12-17

### Added

- Added `TwinSpiRack`, qblox-instruments' `SpiRack` with S4g modules on simulated DACs, whose ranges, steps and ramps are
  a real one's, and `Wiring.biases`, which output of it biases each coupler; code that sweeps a coupler's current through
  a rack had to be patched to call `Lab.set_current`
- Added how a coupler's DC current moves its transmons' readout resonators, their dips splitting where the coupler
  crosses them; they stayed still, so a resonator spectroscopy swept over the current found no crossing

## [2026.12.1] - 2026-12-16

### Added

- Added support for qblox-instruments 1.3 beside 0.14, so that schedules qblox-scheduler 1.0.0b6 compiles play on the twin; it could not be installed with either, nor with bragi-quantum
- Added the arithmetic and jumps of Qblox's newer Q1 instruction set, which qblox-scheduler's hardware agent compiles loops to; the twin refused every program with one
- Added `Transmon.phase_direction`, with which a transmon's carrier runs `"ahead"` by a phase shift, as Qblox documents, instead of `"behind"`; bragi-quantum's Ramsey fringes corrected a frequency the wrong way
- Added `TwinCluster.lab`, by which a caller tells a twin from a cluster

### Changed

- Changed a loop over shots to play its first three and repeat them for the rest, with the same results; each shot was played on its own, and a thousand shots of randomized benchmarking took 75 times as long
- Changed the tutorial and the examples to install from PyPI alone; they had users clone the repository for a compiler that `pip` installs, on Apple silicon too

## [2026.12.0] - 2026-12-15

### Added

- Added `TwinCluster`, qblox-instruments 0.14's `Cluster` whose modules run the Q1 programs, waveforms and settings the driver uploads and play them on a simulated chip of transmons and resonators, wired as the lab is; a test had no way to run a compiled schedule without hardware
- Added flux-tunable couplers to the chip and flux lines to the wiring, so that a compiled CZ's flux pulse plays on the transmons it couples, with the coupler and CZ physics of tergite-chipcal; a CZ had no coupler to play on
- Added `Lab.set_current`, the DC current through a coupler's flux bias, which moves its transmons' frequencies; a parked coupler also gives two driven transmons its static ZZ
- Added `examples/`, four small programs that make a twin and run on it; the README only showed how to make one
- Added a documentation site, <https://tergite.github.io/tergite-twin/>, with a menu of the releases' versions; the README was all a user had
