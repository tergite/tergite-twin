# A Rabi oscillation

Compiles a schedule with quantify-scheduler, plays it on the twin and fits the amplitude of a pi pulse.

```shell
uv run python examples/rabi/main.py
```

The last line is the result. With a `rabi_frequency` of 40 MHz, a 20 ns square pulse turns the transmon half a turn at
an amplitude of 1 / (2 × 40 MHz × 20 ns) = 0.625:

```text
pi pulse at an amplitude of 0.632
```

Try this: in `get_wiring`, cable the drive to `Port(slot=1, index=1)`. Only noise is left of the
oscillation, as the compiler still sends the pulses to output 0.
