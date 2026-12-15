# Examples

Small programs that make a digital twin and use it. Each folder stands alone.

| Example | Shows | Needs a compiler |
| --- | --- | --- |
| [q1_program](./q1_program) | a hand-written Q1 program on the qcodes driver, which finds a resonator | no |
| [rabi](./rabi) | a chip and its wiring in Python, and a compiled schedule that finds a pi pulse | yes |
| [coupled_pair](./coupled_pair) | a chip and its wiring in TOML files, a coupler's bias current and a CZ | yes |
| [pytest_suite](./pytest_suite) | a test suite that checks a measurement against a chip whose values it knows | yes |

The compiler is [quantify-scheduler](https://quantify-os.org/docs/quantify-scheduler/), which tergite-twin does not
install. From a clone of this repository, [uv](https://docs.astral.sh/uv/) installs it with the tests' dependencies:

```shell
git clone https://github.com/tergite/tergite-twin.git
cd tergite-twin
uv sync --group test
uv run python examples/rabi/main.py
```
