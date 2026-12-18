# Examples

Small programs that make a digital twin and use it. Each folder stands alone.

| Example | Shows | Needs a compiler |
| --- | --- | --- |
| [q1_program](./q1_program) | a hand-written Q1 program on the qcodes driver, which finds a resonator | no |
| [rabi](./rabi) | a chip and its wiring in Python, and a compiled schedule that finds a pi pulse | yes |
| [coupled_pair](./coupled_pair) | a chip and its wiring in TOML files, a coupler biased through an SPI rack, and a CZ | yes |
| [pytest_suite](./pytest_suite) | a test suite that checks a measurement against a chip whose values it knows | yes |

The compiler is [qblox-scheduler](https://pypi.org/project/qblox-scheduler/), with the qblox-instruments it is for,
which tergite-twin does not install:

```shell
pip install tergite-twin "qblox-scheduler==1.0.0b6" "qblox-instruments~=1.3.1"
```

Then run each program from its own folder, as its README says.
