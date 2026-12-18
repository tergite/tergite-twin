# Drive it without a compiler

Anything that talks to a `qblox_instruments.Cluster` can talk to the twin. This uploads a Q1 program through the qcodes
driver and reads its bins:

```{literalinclude} ../../examples/q1_program/main.py
:pyobject: measure_transmission
```

The twin assembles the program with qblox-instruments' own assembler, and refuses what it refuses. Nothing plays until
you read an acquisition. Every sequencer you armed and started then runs, on all modules together.

The {source}`whole program <examples/q1_program/main.py>` finds a resonator.
