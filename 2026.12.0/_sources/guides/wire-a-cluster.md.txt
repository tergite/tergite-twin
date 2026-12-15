# Wire a cluster

A `Wiring` is the lab's cabling: which output or input of which module reaches which line of the chip.

```{literalinclude} ../../examples/coupled_pair/wiring.toml
:language: toml
```

- A module's `slot` counts from 1, and an output's or input's `index` from 0.
- A `Port` takes a `gain` in dB, negative for an attenuator.
- A feedline's `delay` is its time of flight in ns. Set the acquisition delay of your readout to match.
- A feedline's `noise` is what its input averages over a microsecond, in full-scale units.

Then give `TwinCluster` a module type for each slot: a QCM, QCM-RF, QRM or QRM-RF.

```python
from qblox_instruments import ClusterType

from tergite_twin.instruments import TwinCluster
from tergite_twin.lab import Lab

cluster = TwinCluster(
    "cluster",
    Lab(chip, wiring, seed=0),
    {
        1: ClusterType.CLUSTER_QCM_RF,
        2: ClusterType.CLUSTER_QRM_RF,
        3: ClusterType.CLUSTER_QCM_RF,
    },
)
```

With a `seed`, a program gives the same readings each time it runs. Without one, they differ as in the lab.

## Keep it apart from the hardware configuration

The compiler has its own view of the cabling, the hardware configuration. Do not make one from the other: the twin can
only show that the configuration is wrong if it does not share its mistakes. A drive the configuration sends to the
wrong output then drives nothing, as on hardware.
