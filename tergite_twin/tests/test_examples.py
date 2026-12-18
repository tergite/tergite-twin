# This code is part of Tergite
#
# (C) Copyright Chalmers Next Labs AB 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""The examples and the README's code, run as a user runs them."""

import re
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.M | re.S)

needs_qblox_scheduler = pytest.mark.skipif(
    find_spec("qblox_scheduler") is None,
    reason="the example compiles its schedules with qblox-scheduler",
)
pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "script, pattern, expected, tolerance",
    [
        ("q1_program/main.py", r"found at (\S+) GHz", 6.5, 1e-4),
        pytest.param(
            "rabi/main.py",
            r"amplitude of (\S+)",
            0.625,
            0.02,
            marks=needs_qblox_scheduler,
        ),
        pytest.param(
            "coupled_pair/run_cz.py",
            r"phase: (\S+) degrees",
            180,
            15,
            marks=needs_qblox_scheduler,
        ),
    ],
)
def test_an_example_finds_what_its_chip_holds(
    tmp_path, script, pattern, expected, tolerance
):
    output = run_python(tmp_path, EXAMPLES / script)

    (found,) = re.findall(pattern, output)
    assert float(found) == pytest.approx(expected, abs=tolerance)


@needs_qblox_scheduler
def test_the_coupler_pushes_q0_down_then_up_as_it_crosses_it(tmp_path):
    output = run_python(tmp_path, EXAMPLES / "coupled_pair" / "bias_coupler.py")

    shifts = [float(shift) for shift in re.findall(r"by +(\S+) MHz", output)]
    lowest, highest = min(shifts), max(shifts)
    assert lowest < -5 and highest > 5
    assert shifts.index(lowest) < shifts.index(highest)


@needs_qblox_scheduler
def test_the_example_test_suite_passes(tmp_path):
    suite = EXAMPLES / "pytest_suite"

    output = run_python(tmp_path, "-m", "pytest", suite, "-p", "no:cacheprovider")

    assert "3 passed" in output


def test_the_readmes_code_runs(tmp_path):
    (code,) = PYTHON_BLOCK.findall((ROOT / "README.md").read_text())

    run_python(tmp_path, "-c", code)


def test_every_example_is_listed():
    folders = {
        path.name for path in EXAMPLES.iterdir() if (path / "README.md").exists()
    }

    listed = re.findall(r"^\| \[(\w+)\]", (EXAMPLES / "README.md").read_text(), re.M)

    assert set(listed) == folders


def run_python(folder: Path, *arguments: str | Path) -> str:
    """Runs Python in a folder, which it must leave empty, and gets what it prints."""
    result = subprocess.run(
        [sys.executable, *map(str, arguments)],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert list(folder.iterdir()) == []
    return result.stdout
