# Tergite Sim — Design

A map of the twin for contributors: its parts, how a schedule flows from the driver to the chip and back, and
where each kind of code lives. How to test it and the code conventions are in [CONTRIBUTING.md](CONTRIBUTING.md).

## What it is

A Python library (3.12, 3.13) that stands in for a Qblox cluster and the chip behind it. The qcodes driver of
qblox-instruments talks to it as to hardware, so everything above the instrument runs as it would in the lab.

The import layers are `chip`, `control` < `lab` < `instruments`, and qblox-instruments is imported in
`instruments/` only. `tests/test_styleguide.py` checks both.
