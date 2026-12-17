# API reference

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

## The lab

```{eval-rst}
.. autoclass:: tergite_twin.lab.Lab
   :class-doc-from: both
   :members: set_current, get_current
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
