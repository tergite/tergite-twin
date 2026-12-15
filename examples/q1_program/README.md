# A Q1 program without a compiler

Uploads a hand-written Q1 program through the qcodes driver of qblox-instruments. The program sweeps the readout tone
over a resonator, one acquisition bin per frequency.

```shell
uv run python examples/q1_program/main.py
```

```text
resonator found at 6.50000 GHz
```

Try this: raise the tone, the `1024` in `set_awg_offs`, to `8192`. The dip moves up, towards the resonator's
`bare_frequency`, as a strong readout does on a real chip.
