# Tergite Twin — Design

A map of the twin for contributors: its parts, how a schedule flows from the driver to the chip and back, and
where each kind of code lives. How to test it and the code conventions are in [CONTRIBUTING.md](CONTRIBUTING.md).

## What it is

A Python library (3.12, 3.13) that stands in for Qblox clusters, SPI racks and the chip behind them. The qcodes driver of
qblox-instruments (0.14 with quantify-scheduler, 1.3 with qblox-scheduler) talks to it as to hardware, so everything
above the instrument runs as it would in the lab.

| Part | Path | Role |
| --- | --- | --- |
| Twin | `tergite_twin/twin.py` | `TergiteTwin`: the components wired to one chip; checks the wiring against them, starts and stops them, and in a run takes the clusters' tones to the chip's lines and the feedlines' back to the inputs |
| Wiring | `tergite_twin/wiring.py` | which component's output drives which transmon, which output and mixer drive which coupler's flux line, which output of an SPI rack biases which coupler, and each feedline's output, input, cable gains, noise and time of flight, written apart from the compiler's hardware configuration |
| Signals | `tergite_twin/signals.py` | what passes between the instruments and the chip, as plain data: a tone, a shot that repeats, and what a feedline does to a tone |
| Chip | `tergite_twin/chip/twin_chip.py` | `TwinChip`, of its true parameters: the currents through its couplers, the cells its transmons form, the levels its readings find, and its feedlines |
| Chip's parameters | `tergite_twin/chip/config.py` | the true parameters of the chip's transmons, resonators and couplers |
| Cells | `tergite_twin/chip/cell.py` | transmons and the couplers between them, three levels each, in a frame turning at the cell's frequency: the Lindblad superoperators of idling and drive tones, flux pulses played on the state, and readings in the dressed basis; a transmon's configured frequency is kept as its dressed one by fitting its bare one |
| Evolution | `tergite_twin/chip/evolution.py` | the pulses on a cell's drive and flux lines, played on it from its ground state through a whole run, each reading dephasing it |
| Flux | `tergite_twin/chip/flux.py` | a coupler's frequency at a flux, as a transmon's of its SQUID's Josephson energy, and a flux pulse's unitaries, its steps short enough to follow its carrier |
| Resonators | `tergite_twin/chip/resonator.py` | a hanger's transmission, its dip moved by its transmon's level, split by a coupler that crosses it through the transmon, and pulled to its bare frequency by a strong tone; a feedline's, past all of its resonators |
| Programs | `tergite_twin/sequencer/q1.py` | parses a Q1 program and runs it as a sequencer does: the parameters each `upd_param`, `play` or `acquire` latches, the waveforms played and the acquisitions made, each at its time |
| Timelines | `tergite_twin/sequencer/timeline.py` | what a sequencer's run did in real time, and the shot it went on to repeat |
| Setups | `tergite_twin/sequencer/setup.py` | what a module and its sequencers hold as a run starts: programs, waveforms, weights, NCO, gains, offsets, LO frequencies, attenuations and channel map |
| Outputs | `tergite_twin/sequencer/output.py` | a sequencer's output sample by sample from its timeline: gains, offsets, waveforms and NCO, and the tones it makes at its output's LO |
| Acquisitions | `tergite_twin/sequencer/acquisition.py` | the tones that come back to an input, delayed, downconverted, demodulated and integrated as an acquisition does |
| Runs | `tergite_twin/sequencer/run.py` | the started sequencers of every cluster together: the repeats they share, the tones on each output, and each acquisition accumulated into its bin with noise |
| Components | `tergite_twin/instruments/component.py` | `TwinComponent`, what every component has: its chip, its outputs and inputs, and how it opens as a qcodes instrument when its twin starts and closes when it stops, to start again |
| Modules | `tergite_twin/instruments/module.py` | a module's SCPI transport: keeps what the driver uploads, assembles programs with qblox-instruments' assembler in a temporary directory, and answers an acquisition's read with the run's bins |
| Cluster | `tergite_twin/instruments/cluster.py` | `TwinCluster`, qblox-instruments' `Cluster` with twin modules: at the first acquisition read after a start, it has the twin play every started sequencer together |
| DACs | `tergite_twin/instruments/dacs.py` | the SPI rack's DAC chips: the range and code each output holds, which outlast the rack's driver, and the SPI messages that set them |
| SPI rack | `tergite_twin/instruments/spi_rack.py` | `TwinSpiRack`, qblox-instruments' `SpiRack` and S4g module on those DACs |
| Errors | `tergite_twin/exc.py` | `TwinError` |

The import layers are `signals`, `wiring` < `chip`, `sequencer` < `instruments` < `twin`, and qblox-instruments is
imported in `instruments/` only. `tests/test_styleguide.py` checks both.

Another kind of component is a `TwinComponent` with its own outputs and inputs, which the wiring check covers as it is. One
whose programs are not Q1 also needs `TergiteTwin.run_started` to take what it plays.

## How a run plays on the chip

The driver arms and starts sequencers as on hardware; a sequencer that was not armed does not run. Nothing plays
until the first acquisition is read after a start: then every started sequencer, on every module of every
cluster, runs together on the chip from one common start, and each acquisition's bins are replaced with the run's, as raw sums the driver scales and averages.

Each sequencer's program runs on its own to a timeline. A loop over shots runs three of them. If the registers,
gains and frequency are the same after each, all but the registers that only count acquisitions into their bins, the
others can only repeat the third, a period later each, their phases and bins moved on as from the second to the
third. The run then skips to the last shot and records the repeats it left out. Those that the other sequencers
share, or wait through, the chip does not play either: it repeats what the third shot did to each cell's
populations, and draws each reading's level and noise in the order it would have, so a run's results do not depend
on whether it was folded. The others are put back into the timelines. A CZ is played anew while its carrier's phase
moves on from shot to shot, and so is a loop whose readout's phase does.

A transmon's state evolves through the whole run, shot after shot, without a reset: the tones on its drive line drive
it and the time between them relaxes it, so too short a repetition time leaves it excited, as in the lab. At each
acquisition on its feedline it is read: its level is drawn from its populations and its coherences cleared. The
readout tone passes the feedline's resonators at that level, reaches the input after the feedline's time of flight,
and is demodulated by the acquiring sequencer's NCO and summed into its bin.

A phase offset set on an NCO, by `set_ph`, `set_ph_delta` or its sequencer's `nco_phase_offs`, is one its carrier
lags by, unless the transmon it drives has `phase_direction = "ahead"`. quantify compiles a virtual Z, `Rz(theta)`,
to an offset of theta and gives a pulse's phase phi as `exp(i phi)` on its envelope; were the two to add, a transmon
would turn the later pulse about `-(phi + theta)`, and the virtual Z the wrong way. With this sign, the local phases
of a CZ are undone as tergite-autocalibration undoes them on hardware. Qblox documents the opposite, `exp(i (omega t
+ phi))`, and qblox-scheduler plays a swept pulse phase as an offset of the same sign. The direction is the
transmon's, not the cluster's, because a chip's transmons differ in it: tergite-backend found on hardware that those
whose LO sits below their frequency turn the other way. The interpreter therefore keeps the offset apart from the
phase the NCO accumulates, and the sequencer's output adds or subtracts it by the line the sequencer drives.

A coupler whose flux line plays in a run joins its transmons into one cell, and the cell's levels are drawn
together. A parked coupler, whose line does not play, is left out of the cells as a mode: it shifts its transmons'
frequencies as its current moves it from its flux offset, where their configured frequencies are their
dressed ones, and, unless the chip is told not to, joins two driven transmons into a cell with its static ZZ.
It moves its transmons' resonators too, from the dips configured at its flux offset: a little through the transmon's
frequency, and by an avoided crossing where its own frequency passes theirs. Every other transmon is a cell of its
own: one that is not driven stays in its ground state. In a cell, drive tones that overlap on distinct transmons are
each played as if alone, which holds while their drives commute; a flux pulse that overlaps any other tone is
refused. A flux pulse's carrier phase is kept to 1/64 of a turn, so that the pulses of a run's shots are computed
once.
