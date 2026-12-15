# Get started

In this tutorial you install tergite-twin, play a Rabi oscillation on a chip of one transmon, and find its pi pulse.

## Install

tergite-twin needs Python 3.12 or 3.13:

```shell
pip install tergite-twin
```

The twin takes whatever reaches a Qblox cluster, so it installs no compiler. This tutorial uses
[quantify-scheduler](https://quantify-os.org/docs/quantify-scheduler/). Get both, with the code below, from a clone and
[uv](https://docs.astral.sh/uv/):

```shell
git clone https://github.com/tergite/tergite-twin.git
cd tergite-twin
uv sync --group test
```

```{note}
On Apple silicon, `pip install quantify-scheduler` fails, as it needs a PyQt5 that has no wheel there. The clone's
`pyproject.toml` overrides that version for uv.
```

## Describe the chip

The chip holds the true values, the ones a calibration has to find. This transmon turns at 40 MHz under a resonant drive
of amplitude 1:

```{literalinclude} ../examples/rabi/main.py
:pyobject: get_chip
```

## Wire it to the cluster

The wiring says which output drives the transmon, and which output and input its readout passes through:

```{literalinclude} ../examples/rabi/main.py
:pyobject: get_wiring
```

## Make the cluster and run

`TwinCluster` is a `qblox_instruments.Cluster` with the two modules the wiring names:

```{literalinclude} ../examples/rabi/main.py
:pyobject: main
```

Compiling and running the schedule is quantify-scheduler's usual code. Nothing in it knows of the twin:

```{literalinclude} ../examples/rabi/main.py
:pyobject: run_schedule
```

Run the {source}`whole program <examples/rabi/main.py>`:

```shell
uv run python examples/rabi/main.py
```

It draws the oscillation and ends with the pi pulse. A 20 ns pulse at 40 MHz should need an amplitude of 0.625:

```text
pi pulse at an amplitude of 0.632
```

## Next steps

- [Describe a chip](guides/describe-a-chip.md) of your own.
- [Test your code](guides/test-your-code.md) on the twin.
