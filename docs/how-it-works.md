# How it works

```text
your program ── compiler ── qcodes driver        unchanged
                                 │  Q1 programs, waveforms, NCO, LO, gains, wiring of outputs
                            TwinCluster          keeps what the driver uploads
                                 │  what each sequencer plays and acquires, and when
                                Lab              the chip, its wiring and the noise
                                 │  bins
                            qcodes driver ── your program
```

## From a program to a signal

The driver talks to the twin with the commands it sends hardware. At the first acquisition you read after a start, every
started sequencer runs, on all modules together. Each runs its Q1 program instruction by instruction, which gives the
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

## The sign of a phase

A phase offset of the NCO, from `set_ph`, `set_ph_delta` or `nco_phase_offs`, is one its carrier *lags* by. Only then does
quantify-scheduler's `Rz`, which compiles to such an offset, turn later pulses the right way.

Qblox documents that the carrier *runs ahead* by the offset, and qblox-scheduler relies on it when you sweep a pulse's
phase. Make the cluster with `TwinCluster(..., should_phases_advance=True)` to have it so.

The {source}`design notes <DESIGN.md>` map this to the code.
