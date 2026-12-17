# API reference

## The twin

```{eval-rst}
.. autoclass:: tergite_twin.TergiteTwin
   :class-doc-from: both
   :members: connect_cluster, connect_spi_rack, set_current, get_current, chip
```

## The chip

```{eval-rst}
.. autoclass:: tergite_twin.chip.ChipConfig
.. autoclass:: tergite_twin.chip.Transmon
.. autoclass:: tergite_twin.chip.Resonator
.. autoclass:: tergite_twin.chip.Coupler
```

## The wiring

```{eval-rst}
.. autoclass:: tergite_twin.wiring.Wiring
.. autoclass:: tergite_twin.wiring.Port
.. autoclass:: tergite_twin.wiring.Feedline
.. autoclass:: tergite_twin.wiring.FluxLine
```

## The cluster

```{eval-rst}
.. autoclass:: tergite_twin.instruments.ClusterConfig
.. autoclass:: tergite_twin.instruments.TwinCluster
```

## The SPI rack

```{eval-rst}
.. autoclass:: tergite_twin.instruments.SpiRackConfig
.. autoclass:: tergite_twin.instruments.TwinSpiRack
```

## Errors

```{eval-rst}
.. autoexception:: tergite_twin.exc.TwinError
```
