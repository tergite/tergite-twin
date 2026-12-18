# Describe a chip

A `TwinChip` holds transmons, a resonator for each, and the couplers between them. Frequencies are in Hz, times in
seconds and fluxes in flux quanta.

You can write it in Python, as in [Get started](../get-started.md), or keep it in a file:

```{literalinclude} ../../examples/coupled_pair/chip.toml
:language: toml
```

Make the chip of the file's tables. It refuses a misspelt or missing value:

```python
import tomllib
from pathlib import Path

from tergite_twin.chip import TwinChip

chip = TwinChip(**tomllib.loads(Path("chip.toml").read_text()))
```

## Make runs repeat

A chip's `noise_seed` decides which level each reading finds and the noise on it. With one, a program gives the same
readings each time it runs, on every twin made on the chip. Without one, they differ as in the lab.

## Choose the values

| Value | How to get it |
| --- | --- |
| `frequency` of a transmon | what qubit spectroscopy should find while the couplers sit at their `flux_offset` |
| `rabi_frequency` | 1 / (2 × duration × amplitude) of the square pi pulse you want, with the amplitude at the chip |
| `dispersive_shift` | how far the dip moves from \|0⟩ to \|1⟩, often written 2χ |
| `bare_frequency`, `critical_amplitude` | where the dip goes at a strong readout, and the amplitude that takes it half way |
| `t2` | at most twice `t1` |
| `phase_direction` | `"ahead"` or `"behind"`: where the carrier goes by a positive phase shift ([why](../how-it-works.md#the-direction-of-a-phase)) |

To vary one value, such as in a parametrised test, make another chip of a changed copy:

```python
short_lived = chip.transmons["q0"].model_copy(update={"t1": 20e-6, "t2": 20e-6})
other = TwinChip(
    chip.transmons | {"q0": short_lived},
    chip.resonators,
    chip.couplers,
    noise_seed=chip.noise_seed,
)
```

`chip.transmons`, `chip.resonators` and `chip.couplers` hold the true values, to check what your code finds against.

Every field is in the [API reference](../api.md#the-chip).
