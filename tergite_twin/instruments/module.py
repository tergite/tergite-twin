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
"""A twin of a cluster's module, behind the SCPI commands the qcodes driver sends it.

It keeps what the driver uploads as the hardware does, and answers an acquisition's read with
what the lab measured, running the sequencers started since the last run first.
"""

import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import qblox_instruments
from qblox_instruments import ClusterType

from tergite_twin.control import parse_program
from tergite_twin.control.setup import ModuleSetup, SequencerSetup
from tergite_twin.lab import AcquiredBins

try:
    from qblox_instruments.ieee488_2 import ModuleDummyTransport
except ImportError:
    # its name in 0.14
    from qblox_instruments.ieee488_2 import QcmQrmDummyTransport as ModuleDummyTransport

# the driver divides a bin's integration by the square of the largest 12-bit sample
BIN_SCALE = 2047**2
_ASSEMBLERS = Path(qblox_instruments.__file__).parent / "assemblers"


class TwinModuleTransport(ModuleDummyTransport):
    """A module's transport that keeps its programs and returns the lab's acquisitions."""

    def __init__(
        self,
        module_type: ClusterType,
        slot: int,
        run_pending: Callable[[], None],
        should_phases_advance: bool = False,
    ) -> None:
        """Makes the module.

        Args:
            module_type: The module's type.
            slot: Its slot in the cluster.
            run_pending: Runs every module's started sequencers on the lab, if any are.
            should_phases_advance: Whether its NCOs run ahead by a phase set on them,
                instead of lagging by it.
        """
        super().__init__(module_type)
        self.slot = slot
        self._run_pending = run_pending
        self._should_phases_advance = should_phases_advance
        self._programs: dict[int, str] = {}
        self._armed: set[int] = set()
        self._started: set[int] = set()

    def pop_started(self) -> ModuleSetup | None:
        """Takes the sequencers started since the last run, as they start.

        Returns:
            The module and those sequencers, or None if none was started.
        """
        started, self._started = sorted(self._started), set()
        if not started:
            return None
        sequencers = tuple(self._get_sequencer_setup(index) for index in started)
        lo_frequencies = self._get_lo_frequencies()
        return ModuleSetup(
            slot=self.slot,
            sequencers=sequencers,
            output_frequencies=lo_frequencies,
            input_frequencies=lo_frequencies if self.is_qrm_type else {},
            output_attenuations=self._get_attenuations("out", "out_att"),
            input_attenuations=self._get_attenuations("in", "in_att"),
        )

    def write_bins(self, sequencer: int, bins: Mapping[int, AcquiredBins]) -> None:
        """Replaces a sequencer's acquisitions with those of a run.

        Args:
            sequencer: The sequencer's index.
            bins: Its acquisitions' bins, by acquisition index.
        """
        key = str(sequencer)
        for name, metadata in self._acq_metadata.get(key, {}).items():
            acquired = bins.get(int(metadata["index"]))
            if acquired is not None:
                self._acq_acquisitions[key][name]["acq"]["bins"] = _get_bins(acquired)

    def _set_sequencer_program(
        self,
        cmd_params: list,
        cmd_args: list,  # noqa: ARG002 the dummy's handlers all take it
        bin_in: bytes,
    ) -> None:
        """Assembles the program as the module does, in a directory of its own, and keeps it."""
        text = self._decode_bin(bin_in).decode()
        self._asm_log, self._asm_status = _assemble(text)
        if self._asm_status:
            self._programs[int(cmd_params[0])] = text
        else:
            self._programs.pop(int(cmd_params[0]), None)
            self._system_error.append("Assembly failed.")

    def _arm(self, cmd_params: list, cmd_args: list, bin_in: bytes) -> None:
        super()._arm(cmd_params, cmd_args, bin_in)
        if int(cmd_params[0]) in self._programs:
            self._armed.add(int(cmd_params[0]))

    def _start(self, cmd_params: list, cmd_args: list, bin_in: bytes) -> None:
        super()._start(cmd_params, cmd_args, bin_in)
        index = int(cmd_params[0])
        if index in self._armed:
            self._armed.discard(index)
            self._started.add(index)

    def _stop(self, cmd_params: list, cmd_args: list, bin_in: bytes) -> None:
        super()._stop(cmd_params, cmd_args, bin_in)
        self._armed.discard(int(cmd_params[0]))

    def _get_acq_acquisitions(
        self, cmd_params: list, cmd_args: list, bin_in: bytes
    ) -> None:
        self._run_pending()
        super()._get_acq_acquisitions(cmd_params, cmd_args, bin_in)

    def _get_acq_acquisition_data(
        self, cmd_params: list, cmd_args: list, bin_in: bytes
    ) -> None:
        self._run_pending()
        super()._get_acq_acquisition_data(cmd_params, cmd_args, bin_in)

    def _get_acq_acquisitions_partial(
        self, cmd_params: list, cmd_args: list, bin_in: bytes
    ) -> None:
        self._run_pending()
        super()._get_acq_acquisitions_partial(cmd_params, cmd_args, bin_in)

    def _get_acq_acquisition_data_partial(
        self, cmd_params: list, cmd_args: list, bin_in: bytes
    ) -> None:
        self._run_pending()
        super()._get_acq_acquisition_data_partial(cmd_params, cmd_args, bin_in)

    def _get_sequencer_setup(self, index: int) -> SequencerSetup:
        key = str(index)
        config = json.loads(self._sequencer_cfg.get(key, b"{}"))
        awg = config.get("awg", [{}])[0]
        acq = config.get("acq", [{}])[0]
        nco = awg.get("nco", {})
        nco_phase = math.radians(float(nco.get("po", 0.0)))
        return SequencerSetup(
            index=index,
            program=parse_program(self._programs[index]),
            waveforms=_get_samples(self._awg_waveforms.get(key, {})),
            weights=_get_samples(self._acq_weights.get(key, {})),
            bin_counts={
                int(metadata["index"]): int(metadata["bins"])
                for metadata in self._acq_metadata.get(key, {}).values()
            },
            nco_frequency=float(nco.get("freq_hz", 0.0)),
            nco_phase=nco_phase if self._should_phases_advance else -nco_phase,
            should_phases_advance=self._should_phases_advance,
            is_modulated=bool(awg.get("mixer", {}).get("en", False)),
            is_demodulated=bool(acq.get("demod", {}).get("en", False)),
            gains=tuple(awg.get("gain_path", (1.0, 1.0))),
            offsets=tuple(awg.get("offs_path", (0.0, 0.0))),
            integration_length=int(
                acq.get("th_acq", {}).get("non_weighed_integration_len", 1024)
            ),
            outputs=self._get_ports(self._channelmap.get(key, [])),
            inputs=self._get_ports(self._acq_channelmap.get(key, [])),
        )

    def _get_ports(self, channel_map: list) -> tuple[int, ...]:
        """Gets the outputs or inputs a sequencer's paths reach; an RF port takes two channels."""
        channels = {channel for path in channel_map for channel in path}
        return tuple(sorted({c // 2 if self.is_rf_type else c for c in channels}))

    def _get_lo_frequencies(self) -> dict[int, float]:
        """Gets each RF output's LO frequency; a QRM-RF's output and input share its LO 1."""
        if not self.is_rf_type:
            return {}
        if self.is_qrm_type:
            frequency = self._port_cfg.get("out1", {}).get("lo_freq")
            return {} if frequency is None else {0: float(frequency)}
        return {
            int(port[3:]): float(settings["lo_freq"])
            for port, settings in self._port_cfg.items()
            if port.startswith("out") and "lo_freq" in settings
        }

    def _get_attenuations(self, prefix: str, field: str) -> dict[int, float]:
        return {
            int(port[len(prefix) :]): float(settings[field])
            for port, settings in self._port_cfg.items()
            if port.startswith(prefix) and field in settings
        }


def _assemble(text: str) -> tuple[str, bool]:
    """Runs qblox-instruments' assembler on a program, in a temporary directory.

    Returns:
        The assembler's log, and whether it succeeded.
    """
    assembler = _ASSEMBLERS / {
        "win32": "q1asm_windows.exe",
        "darwin": "q1asm_macos",
    }.get(sys.platform, "q1asm_linux")
    with tempfile.TemporaryDirectory(prefix="tergite-twin-") as directory:
        (Path(directory) / "program.q1asm").write_text(text)
        process = subprocess.run(
            [str(assembler), "-o", "program", "program.q1asm"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=False,
        )
    return process.stdout + process.stderr, process.returncode == 0


def _get_samples(waveforms: Mapping[str, dict]) -> dict[int, np.ndarray]:
    """Gets the samples of uploaded waveforms or weights, by index."""
    return {
        int(waveform["index"]): np.frombuffer(
            bytes(waveform["wave"]), dtype=np.float32
        ).astype(float)
        for waveform in waveforms.values()
    }


def _get_bins(acquired: AcquiredBins) -> list[dict]:
    """Gets the bins as the module reports them: each shot's integration summed, and the count."""
    return [
        {
            "valid": bool(count),
            "int": [round(value.real * BIN_SCALE), round(value.imag * BIN_SCALE)],
            "thres": 0,
            "avg_cnt": int(count),
        }
        for value, count in zip(acquired.values, acquired.counts, strict=True)
    ]
