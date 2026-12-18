# Get started

In this tutorial you install tergite-twin, play a Rabi oscillation on a chip of one transmon, and find its pi pulse.

## Install

You need Python 3.12 or 3.13. Install the twin, and
[qblox-scheduler](https://pypi.org/project/qblox-scheduler/) with the qblox-instruments it is for, to compile the
schedule:

```shell
pip install tergite-twin "qblox-scheduler==1.0.0b6" "qblox-instruments~=1.3.1"
```

The twin also runs what quantify-scheduler 0.22 compiles, with qblox-instruments 0.14; see
[the versions](limits.md#versions). Its device elements' settings are called, not assigned, and some of its operations'
arguments have other names, such as `amp` for `amplitude`.

The twin does not install a compiler itself, as it takes whatever reaches a Qblox cluster.

Download the program, {download}`main.py <../examples/rabi/main.py>`, and the compiler's
{download}`hardware_config.json <../examples/rabi/hardware_config.json>` into one folder. The next sections go through
the program.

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

`TwinCluster` is a cluster of two modules on that chip, and `TergiteTwin` puts it and the wiring together. Inside the
`with` block the cluster is open, as a `qblox_instruments.Cluster`:

```{literalinclude} ../examples/rabi/main.py
:pyobject: main
```

Compiling and running the schedule is qblox-scheduler's usual code. Nothing in it knows of the twin:

```{literalinclude} ../examples/rabi/main.py
:pyobject: run_schedule
```

Run the program from its folder:

```shell
python main.py
```

It draws the oscillation and ends with the pi pulse. A 20 ns pulse at 40 MHz should need an amplitude of 0.625:

```text
pi pulse at an amplitude of 0.632
```

## Next steps

- [Describe a chip](guides/describe-a-chip.md) of your own.
- [Test your code](guides/test-your-code.md) on the twin.
