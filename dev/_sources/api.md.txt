# API reference

## The twin

```{eval-rst}
.. autoclass:: tergite_twin.TergiteTwin
   :class-doc-from: both
   :members: start, stop, set_current, get_current
```

## The chip

```{eval-rst}
.. autoclass:: tergite_twin.chip.TwinChip
   :class-doc-from: both
   :members: transmons, resonators, couplers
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
.. autoclass:: tergite_twin.wiring.BiasLine
```

## The cluster

```{eval-rst}
.. autoclass:: tergite_twin.instruments.TwinCluster
   :class-doc-from: both
```

## The SPI rack

```{eval-rst}
.. autoclass:: tergite_twin.instruments.TwinSpiRack
   :class-doc-from: both
```

## Errors

```{eval-rst}
.. autoexception:: tergite_twin.exc.TwinError
```
