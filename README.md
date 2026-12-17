# Tergite Twin

![CI](https://github.com/tergite/tergite-twin/actions/workflows/ci.yml/badge.svg)

A digital twin of a superconducting quantum chip and the Qblox instruments that drive it.

The twin stands where the hardware stands. A program compiles its schedules with quantify-scheduler or qblox-scheduler
as for a real cluster, and the qcodes driver sends the cluster what it would send the hardware: Q1 programs, waveforms, NCO and
LO frequencies, gains, offsets and output wiring. The twin runs those programs as the sequencers do, plays what they
output on a simulated chip, and returns the acquisitions the readout modules would. Nothing above the instrument is
replaced, so a test on the twin covers the whole software pipeline: the nodes, the compiler, the hardware
configuration and the drivers.

It is used by [tergite-backend](https://github.com/tergite/tergite-backend), for its simulated backends, and by
calibration libraries such as [tergite-tuner](https://github.com/tergite/tergite-tuner), for tests that run their
nodes end to end without hardware.

**This project is developed by a core group of collaborators.**
**Chalmers Next Labs AB (CNL) takes on the role of managing and maintaining this project.**

Note: The Tergite stack is developed on a separate version control system and mirrored on GitHub.
If you are reading this on GitHub, then you are looking at a mirror.

**Documentation:** <https://tergite.github.io/tergite-twin/>

## Installation

```shell
pip install tergite-twin
```

It needs Python 3.12 or 3.13, and qblox-instruments 0.14, with quantify-scheduler, or 1.3, with qblox-scheduler.

## Usage

Make the chip and the cluster that drives it, and say how they are cabled. While the twin runs, hand the cluster to your
scheduler's instrument coordinator, or to anything else that drives a `qblox_instruments.Cluster`.

```python
from tergite_twin import TergiteTwin
from tergite_twin.chip import Resonator, Transmon, TwinChip
from tergite_twin.instruments import TwinCluster
from tergite_twin.wiring import Feedline, Port, Wiring

chip = TwinChip(
    transmons={
        "q0": Transmon(
            frequency=4.0e9, anharmonicity=-200e6, rabi_frequency=25e6, t1=50e-6, t2=40e-6
        )
    },
    resonators={
        "q0": Resonator(
            frequency=6.5e9,
            dispersive_shift=-1e6,
            bare_frequency=6.502e9,
            critical_amplitude=0.5,
            internal_quality=1e6,
            coupling_quality=2e4,
        )
    },
)
cluster = TwinCluster(chip=chip, modules={1: "QCM_RF", 2: "QRM_RF"})
readout = Port(component="cluster", slot=2, index=0)
twin = TergiteTwin(
    components={"cluster": cluster},
    wiring=Wiring(
        drives={"q0": Port(component="cluster", slot=1, index=0)},
        feedlines=[Feedline(transmons=["q0"], source=readout, sink=readout, delay=100)],
    ),
)

with twin:
    cluster.module1.out0_lo_freq(3.9e9)  # as on a real cluster
```

A chip can have several clusters, and SPI racks that bias its couplers. The twin refuses a wiring that names a component,
an output or an input that is not there.

The wiring is the chip's, not the compiler's: a hardware configuration that sends a drive to the wrong output drives
nothing, as it would on hardware.

The [examples](./examples) play schedules on such a cluster: a Rabi oscillation, a coupled pair's CZ, a hand-written Q1
program and a test suite. The coupled pair's coupler is biased through a twin of an SPI rack. The
[limits](./docs/limits.md) say what the twin leaves out.

## Contribution Guidelines

If you would like to contribute, please have a look at our
[contribution guidelines](./CONTRIBUTING.md).

## Authors

This project is a work of
[many contributors](https://github.com/tergite/tergite-twin/graphs/contributors).

Special credit goes to the authors of this project as seen in the [CREDITS](./CREDITS.md) file.

The physics of the couplers and of their CZ is ported from
[tergite-chipcal](https://github.com/tergite/tergite-chipcal), by Chalmers Next Labs AB; cite it as its
`CITATION.cff` asks.

## Roadmap

What may come next is in [ROADMAP.md](./ROADMAP.md).

## ChangeLog

To view the changelog for each version, have a look at the [CHANGELOG.md](./CHANGELOG.md) file.

## License

[Apache 2.0 License](./LICENSE.txt)

## Acknowledgements

This project was sponsored by:

- [Knut and Alice Wallenberg Foundation](https://kaw.wallenberg.org/en) under
  the [Wallenberg Center for Quantum Technology (WACQT)](https://www.chalmers.se/en/centres/wacqt/) project
  at [Chalmers University of Technology](https://www.chalmers.se)
- [Nordic e-Infrastructure Collaboration (NeIC)](https://neic.no) and [NordForsk](https://www.nordforsk.org/sv) under
  the [NordIQuEst](https://neic.no/nordiquest/) project
- [European Union's Horizon Europe](https://research-and-innovation.ec.europa.eu/funding/funding-opportunities/funding-programmes-and-open-calls/horizon-europe_en)
  under the [OpenSuperQ](https://cordis.europa.eu/project/id/820363) project
- [European Union's Horizon Europe](https://research-and-innovation.ec.europa.eu/funding/funding-opportunities/funding-programmes-and-open-calls/horizon-europe_en)
  under the [OpenSuperQPlus](https://opensuperqplus.eu/) project
