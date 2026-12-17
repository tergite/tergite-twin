# Wire a cluster

A `Wiring` is the chip's cabling: which output or input of which component reaches which line of the chip. A component is
a cluster or an SPI rack, by the name you give it.

```{literalinclude} ../../examples/coupled_pair/wiring.toml
:language: toml
```

- A module's `slot` counts from 1, and an output's or input's `index` from 0.
- A `Port` takes a `gain` in dB, negative for an attenuator.
- A feedline's `delay` is its time of flight in ns. Set the acquisition delay of your readout to match.
- A feedline's `noise` is what its input averages over a microsecond, in full-scale units.
- A coupler's `biases` name the output of the SPI rack that its current comes from.
- An output may drive several lines, through a splitter whose loss you put in each `gain`. An input takes one feedline.

Then make the components on the chip, and give them to a `TergiteTwin` by the names that the wiring has. A cluster's
modules are each a QCM, QCM-RF, QRM or QRM-RF, named as in the compiler's hardware configuration.
A type or a slot that does not exist is refused as you make the cluster, and your editor marks a misspelt type:

```python
from tergite_twin import TergiteTwin
from tergite_twin.instruments import TwinCluster, TwinSpiRack

twin = TergiteTwin(
    components={
        "cluster": TwinCluster(chip, modules={1: "QCM_RF", 2: "QRM_RF", 3: "QCM_RF"}),
        "spi_rack": TwinSpiRack(chip, modules={2: "S4g"}),
    },
    wiring=wiring,
    seed=0,
)
```

This is where a mistake shows: a `TwinError` says which cable goes to a component, a module, an output, an input, a
transmon or a coupler that is not there.

## Start and stop it

A `with` block opens the components and closes them at its end. In between, `twin.components["cluster"]` is the
`qblox_instruments.Cluster` that qcodes knows by that name, which is also the name your hardware configuration has to use:

```python
with twin:
    run(twin.components["cluster"])
```

`twin.start()` and `twin.stop()` do the same where a block does not fit, such as in a test's fixture. A twin that was
stopped can start again: the chip and the racks are as you left them, and the clusters are as after a power cycle.

## Use several clusters

A chip with more lines than one cluster has outputs takes several. Make each on the same chip, and give each `Port` the
name of its own:

```python
chip = TwinChip(**parameters)
components = {
    "cluster_a": TwinCluster(chip, modules={1: "QCM_RF", 2: "QRM_RF"}),
    "cluster_b": TwinCluster(chip, modules={1: "QCM_RF"}),
}
```

Start the sequencers of every cluster before you read an acquisition, as the first read plays all that were started, from
one common start. On hardware that takes a shared reference clock and an external trigger. The twin takes both for
granted, so it cannot tell you that they are missing.

## Make runs repeat

With a `seed`, a program gives the same readings each time it runs. Without one, they differ as in the lab.

## Keep it apart from the hardware configuration

The compiler has its own view of the cabling, the hardware configuration. Do not make one from the other: the twin can
only show that the configuration is wrong if it does not share its mistakes. A drive the configuration sends to the
wrong output then drives nothing, as on hardware.
