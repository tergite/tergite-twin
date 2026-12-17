# Wire a cluster

A `Wiring` is the chip's cabling: which output or input of which module reaches which line of the chip.

```{literalinclude} ../../examples/coupled_pair/wiring.toml
:language: toml
```

- A module's `slot` counts from 1, and an output's or input's `index` from 0.
- A `Port` takes a `gain` in dB, negative for an attenuator.
- A feedline's `delay` is its time of flight in ns. Set the acquisition delay of your readout to match.
- A feedline's `noise` is what its input averages over a microsecond, in full-scale units.

- A coupler's `biases` name the output of the SPI rack that its current comes from.

Then give a `TergiteTwin` the chip, the instruments and the wiring. A cluster's modules are each a QCM, QCM-RF, QRM or
QRM-RF, named as in the compiler's hardware configuration:

```python
from tergite_twin import TergiteTwin
from tergite_twin.instruments import ClusterConfig, SpiRackConfig

twin = TergiteTwin(
    chip=chip,
    cluster=ClusterConfig(name="cluster", modules={1: "QCM_RF", 2: "QRM_RF", 3: "QCM_RF"}),
    spi_rack=SpiRackConfig(name="spi_rack"),
    wiring=wiring,
    seed=0,
)
cluster = twin.connect_cluster()
spi_rack = twin.connect_spi_rack()
```

The twin is the hardware, and what it connects are drivers: close one and connect again, and the chip and the rack are as
you left them. Leave out `spi_rack` if your setup has none.

With a `seed`, a program gives the same readings each time it runs. Without one, they differ as in the lab.

## Keep it apart from the hardware configuration

The compiler has its own view of the cabling, the hardware configuration. Do not make one from the other: the twin can
only show that the configuration is wrong if it does not share its mistakes. A drive the configuration sends to the
wrong output then drives nothing, as on hardware.
