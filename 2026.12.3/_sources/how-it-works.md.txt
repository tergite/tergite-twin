# How it works

```text
your program ── compiler ── qcodes driver        unchanged
                                 │  Q1 programs, waveforms, NCO, LO, gains, channel map
                            TwinCluster          runs the sequencers' programs, as the modules do
                                 │  a signal on each output
                              Wiring             takes each output to a line of the chip
                                 │  a tone on each line
                             TwinChip            evolves the qubits, and passes the readout on
                                 │  the readout's tone, back at the input
                            TwinCluster          demodulates and integrates it into bins
                                 │  bins
                            qcodes driver ── your program
```

A `TwinSpiRack` sends each coupler a steady current. `TergiteTwin` is the whole setup: it starts and stops its clusters
and racks, and carries what passes between them and the chip.

## From a program to a signal

The driver talks to the twin with the commands it sends hardware. At the first acquisition you read after a start, every
started sequencer runs, on all modules of every cluster together, from one common start. Each runs its Q1 program instruction by instruction, which gives the
time, gain, offset, NCO frequency and phase of everything it plays. A signal's frequency is its module's LO plus its
sequencer's NCO.

## From a signal to the chip

The wiring takes each output to a line of the chip, where it is a tone with a frequency, a phase and an envelope.

- **Transmons and couplers** have three levels each. A drive, a flux pulse and the time between them evolve their state
  by a Lindblad equation, with the T1 and T2 of the chip.
- **A run starts in the ground state and is never reset.** The state goes on from shot to shot, so a repetition time that
  is too short leaves a transmon excited.
- **A parked coupler** shifts its transmons, and gives two driven ones a static ZZ. One whose flux line plays joins them
  in the simulation.

## From the chip to a reading

When a feedline's input acquires, each of its transmons is read. Its level is drawn at random from its populations, and
its coherence is lost. The readout tone passes the feedline's resonators, whose dips depend on those levels, and reaches
the input after the time of flight. The acquiring sequencer demodulates and integrates it, noise is added, and the result
goes into its bin.

## The direction of a phase

A phase shift, from `set_ph`, `set_ph_delta` or `nco_phase_offs`, moves a transmon's carrier one way or the other. The
transmon's `phase_direction` says which:

| `phase_direction` | The carrier | Who relies on it |
| --- | --- | --- |
| `"behind"`, the default | lags by the shift | quantify-scheduler's `Rz` |
| `"ahead"` | runs ahead by the shift | Qblox's documentation, and qblox-scheduler when you sweep a pulse's phase |

It is set for each transmon because a chip's transmons can differ, for instance by which side of their frequency the LO
sits on.

The {source}`design notes <DESIGN.md>` map this to the code.
