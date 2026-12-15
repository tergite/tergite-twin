# A coupled pair

Two transmons and the flux-tunable coupler between them.

| File | Holds |
| --- | --- |
| `chip.toml` | the chip's true parameters |
| `wiring.toml` | which output and input reaches which line of the chip |
| `hardware_config.json` | the compiler's own view of the wiring |
| `pair.py` | the lab made from those files, and how to run a schedule in it |

`bias_coupler.py` sweeps the DC current through the coupler. As the coupler's frequency passes that of q0, near 1 mA,
it pushes q0 first down, then up:

```shell
uv run python examples/coupled_pair/bias_coupler.py
```

`run_cz.py` plays a CZ, a flux pulse on the coupler, inside a Ramsey sequence, and measures how much further it turns
q1 when q0 is excited. An ideal CZ turns it 180 degrees:

```shell
uv run python examples/coupled_pair/run_cz.py
```

```text
conditional phase: 175 degrees
```
