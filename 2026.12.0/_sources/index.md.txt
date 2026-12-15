# tergite-twin

A digital twin of a superconducting quantum chip and the Qblox cluster that drives it.

tergite-twin stands where the hardware stands. Your program compiles its schedules and drives a
`qblox_instruments.Cluster` as it would in the lab. The twin runs the uploaded Q1 programs, plays their output on a
simulated chip and returns the acquisitions. Nothing above the instrument is replaced, so a test on the twin covers your
whole software pipeline.

Use it to:

- test calibration and control software end to end without a cluster or a fridge;
- check a measurement against a chip whose true values you know;
- catch mistakes in the hardware configuration, such as a drive sent to the wrong output.

| To | Read |
| --- | --- |
| install it and play a first schedule | [Get started](get-started.md) |
| do one thing, such as bias a coupler or write a test | [Guides](guides/index.md) |
| know what happens between a program and its readings | [How it works](how-it-works.md) |
| know what the twin leaves out | [Limits](limits.md) |
| look up a class or a parameter | [API reference](api.md) |

tergite-twin is part of [Tergite](https://tergite.github.io/), developed by a core group of collaborators and managed
by Chalmers Next Labs AB.

```{toctree}
:hidden:

get-started
guides/index
how-it-works
limits
api
changelog
```
