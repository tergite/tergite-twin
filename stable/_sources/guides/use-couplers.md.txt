# Use couplers

A `Coupler` is a flux-tunable transmon between two others. A current through its bias parks it, and a pulse on its flux
line plays a two-qubit gate. The code here is from the
{source}`coupled_pair example <examples/coupled_pair>`.

## Bias a coupler

The bias current comes from an SPI rack. The wiring gives the coupler an output of one of the rack's S4g modules:

```toml
[biases.c]
component = "spi_rack"
module = 2
dac = 1
```

Make the rack on the chip and give it to the twin beside the cluster. Once the twin starts, it is qblox-instruments'
`SpiRack`, to which you add the module as on a real one:

```python
rack = TwinSpiRack(chip, modules={2: "S4g"})
twin = TergiteTwin(components={"cluster": cluster, "spi_rack": rack}, wiring=wiring)

with twin:
    rack.add_spi_module(2, "S4g")
    rack.module2.dac1.current(0.5e-3)  # in amperes
```

A test that is not about the rack can set the current without it: `twin.set_current("c", 0.5e-3)`.

The driver is Qblox's own and only the DACs under it are simulated, so your code meets what it would on a rack:

- A current goes down to a step of its output's range, 0.19 µA from -25 to 25 mA, and stops at the range's ends.
- A ramp takes its time. Make the rack with `should_ramp_at_once=True` in tests that should not wait for it.
- `span` moves a current that is not zero, as the driver sets the new range with the code of the old one: 2 mA in
  `range_max_bi` becomes 1 mA in `range_min_bi`. Take a current to zero before you change its range.
- The currents stay on when the twin stops: start it again and you find them.

After a rack is switched on, the first `span("range_min_bi")` is known to take an output to its lowest current, which heats
the fridge. A rack made with `is_restarted=True` does, as its outputs start at 0 A in the range from 0 to
50 mA. Use it to see whether your code guards against this.

The coupler's flux is `flux_offset + flux_per_current × current`. Moving it shifts the frequencies of its transmons,
most of all near a crossing:

```text
 0.50 mA: q0 moves by   -2.3 MHz
 0.75 mA: q0 moves by   -7.5 MHz
 1.00 mA: q0 moves by   23.5 MHz
 1.25 mA: q0 moves by    7.4 MHz
```

A transmon's resonator follows the current as well. Its dip stays within some ten kHz, until the coupler's own
frequency passes it: the two exchange photons through the transmon, so the dip splits in two and jumps. A sweep of the
current with resonator spectroscopy at each step finds that current. The example's coupler passes q1's resonator near
-1.19 mA and q0's near -0.82 mA.

## Play a CZ

Give the coupler a flux line in the wiring. An RF module cannot play the few hundred MHz a CZ needs, so the line has a
mixer that brings the output down by `mixer_frequency`:

```toml
[fluxes.c]
port = { component = "cluster", slot = 3, index = 0 }
mixer_frequency = 4.4e9
```

The clock of the pulse is then the mixer's frequency less the CZ's:

```python
schedule.add_resource(ClockResource("c.cz", MIXER_FREQUENCY - CZ_FREQUENCY))
```

Half the output's amplitude reaches the chip, as the mixer splits it between two sidebands.

## Leave the static ZZ out

A parked coupler still gives two driven transmons a static ZZ. Without it they are simulated apart, which is faster and
makes single-qubit tests simpler:

```python
chip = TwinChip(**parameters, should_simulate_static_zz=False)
```
