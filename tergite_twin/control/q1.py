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
"""Q1, the language of a Qblox sequencer: parsing a program, and running it as the sequencer does.

A run yields what the sequencer's real-time pipeline does and when: the parameters each
upd_param, play or acquire latches, the waveforms it plays and the acquisitions it makes. The
numbers follow the Q1 instruction set of the Qblox documentation (ISA v2).
"""

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

from tergite_twin.exc import TwinError

REGISTER_COUNT = 64
REGISTER_MASK = 2**32 - 1
# set_awg_gain and set_awg_offs take signed 16-bit values over the full scale
FULL_SCALE_STEPS = 2**15
NCO_PHASE_STEPS_PER_TURN = 1e9
NCO_FREQUENCY_STEPS_PER_HZ = 4.0
# a run longer than this is taken for a program that never stops
MAX_EXECUTED_INSTRUCTIONS = 50_000_000

REGISTER = "register"
IMMEDIATE = "immediate"
LABEL = "label"

# what each jump on the flags of the last calculation tells of the numbers it compared
_FLAG_JUMPS: Mapping[str, Callable[["Flags"], bool]] = MappingProxyType(
    {
        "jz": lambda flags: flags.is_zero,
        "jnz": lambda flags: not flags.is_zero,
        "jo": lambda flags: flags.is_overflow,
        "jno": lambda flags: not flags.is_overflow,
        "js": lambda flags: flags.is_negative,
        "jns": lambda flags: not flags.is_negative,
        "jg": lambda flags: (
            not flags.is_zero and flags.is_negative == flags.is_overflow
        ),
        "jge": lambda flags: flags.is_negative == flags.is_overflow,
        "jl": lambda flags: flags.is_negative != flags.is_overflow,
        "jle": lambda flags: flags.is_zero or flags.is_negative != flags.is_overflow,
        "ja": lambda flags: not flags.is_zero and not flags.is_carry,
        "jae": lambda flags: not flags.is_carry,
        "jb": lambda flags: flags.is_carry,
        "jbe": lambda flags: flags.is_zero or flags.is_carry,
    }
)

_LINE = re.compile(r"^\s*(?:(?P<label>[A-Za-z_]\w*):)?\s*(?P<body>[^#]*)")
_REGISTER = re.compile(r"^R(\d+)$")
_LABEL_REFERENCE = re.compile(r"^@([A-Za-z_]\w*)$")


@dataclass(frozen=True)
class Operand:
    """An argument of an instruction: a register's number, an immediate value or an instruction's index."""

    kind: str
    value: int


@dataclass(frozen=True)
class Instruction:
    """One instruction of a program, its operands resolved."""

    opcode: str
    operands: tuple[Operand, ...]
    line: int


@dataclass(frozen=True)
class Program:
    """A parsed Q1 program."""

    instructions: tuple[Instruction, ...]
    labels: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))


class Flags(NamedTuple):
    """What a calculation tells the jumps that follow it."""

    is_zero: bool = False
    is_negative: bool = False
    is_carry: bool = False
    is_overflow: bool = False


class Update(NamedTuple):
    """The parameters the real-time pipeline plays with from ``time`` on, in ns."""

    time: int
    gains: tuple[float, float]
    offsets: tuple[float, float]
    nco_frequency: float
    nco_phase: float
    markers: int


class Play(NamedTuple):
    """A waveform pair the sequencer starts playing at ``time``, in ns: their indices, path 0 then 1."""

    time: int
    waveforms: tuple[int, int]


class Acquisition(NamedTuple):
    """An acquisition the sequencer starts at ``time``, in ns, into a bin; ``weights`` if weighed."""

    time: int
    acquisition: int
    bin: int
    weights: tuple[int, int] | None


@dataclass(frozen=True)
class Timeline:
    """What a run of a program did in real time, each list in time order, and when it stopped."""

    updates: tuple[Update, ...]
    plays: tuple[Play, ...]
    acquisitions: tuple[Acquisition, ...]
    duration: int


def parse_program(text: str) -> Program:
    """Parses a Q1 program.

    Args:
        text: The program, as the sequencer is sent it.

    Returns:
        The program.

    Raises:
        TwinError: A line is not Q1, or names a label the program lacks.
    """
    labels: dict[str, int] = {}
    statements: list[tuple[str, list[str], int]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        match = _LINE.match(line)
        if match is None:
            raise TwinError(f"line {number} of the Q1 program is not Q1: {line!r}")
        if match["label"]:
            labels[match["label"]] = len(statements)
        body = match["body"].strip()
        if body:
            opcode, _, arguments = body.partition(" ")
            statements.append((opcode, _split_arguments(arguments), number))
    instructions = tuple(
        Instruction(
            opcode, tuple(_parse_operand(a, labels, line) for a in arguments), line
        )
        for opcode, arguments, line in statements
    )
    return Program(instructions, MappingProxyType(labels))


def run_program(
    program: Program, nco_frequency: float = 0.0, should_phases_advance: bool = False
) -> Timeline:
    """Runs a program as the sequencer does, from its first instruction to ``stop``.

    Args:
        program: The program.
        nco_frequency: The NCO's frequency when the program starts, in Hz, as the
            sequencer's settings set it.
        should_phases_advance: Whether the NCO runs ahead by a phase the program sets,
            instead of lagging by it.

    Returns:
        What it did in real time.

    Raises:
        TwinError: The program uses an instruction the twin does not run, or never stops.
    """
    return _Core(program, nco_frequency, should_phases_advance).run()


def to_signed(value: int) -> int:
    """Reads a 32-bit register value as two's complement.

    Args:
        value: The register's value, 0 to 2**32 - 1.

    Returns:
        The signed value.
    """
    return value - 2**32 if value >= 2**31 else value


def _split_arguments(arguments: str) -> list[str]:
    return [argument.strip() for argument in arguments.split(",") if argument.strip()]


def _parse_operand(text: str, labels: Mapping[str, int], line: int) -> Operand:
    if register := _REGISTER.match(text):
        number = int(register[1])
        if number >= REGISTER_COUNT:
            raise TwinError(f"line {line}: a sequencer has no register {text}")
        return Operand(REGISTER, number)
    if reference := _LABEL_REFERENCE.match(text):
        if reference[1] not in labels:
            raise TwinError(f"line {line}: the program has no label {reference[1]}")
        return Operand(LABEL, labels[reference[1]])
    try:
        return Operand(IMMEDIATE, int(text) & REGISTER_MASK)
    except ValueError:
        raise TwinError(
            f"line {line}: {text!r} is not a register, label or number"
        ) from None


def _get_low_product(a: int, b: int) -> int:
    return (a * b) & REGISTER_MASK


# each takes its registers' values unsigned; only their low 32 bits are kept
_CALCULATIONS: Mapping[str, Callable[[int, int], int]] = MappingProxyType(
    {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "and": lambda a, b: a & b,
        "or": lambda a, b: a | b,
        "xor": lambda a, b: a ^ b,
        "asl": lambda a, b: a << b,
        "lsl": lambda a, b: a << b,
        "asr": lambda a, b: to_signed(a) >> b,
        "lsr": lambda a, b: a >> b,
        "mulu16": lambda a, b: (a & 0xFFFF) * (b & 0xFFFF),
        "muls16": lambda a, b: _to_signed_16(a) * _to_signed_16(b),
        "mulu32l": _get_low_product,
        "muls32l": _get_low_product,
        "mulu32h": lambda a, b: (a * b) >> 32,
        "muls32h": lambda a, b: (to_signed(a) * to_signed(b)) >> 32,
    }
)


class _Core:
    """The sequencer's processor and the real-time pipeline it feeds."""

    def __init__(
        self, program: Program, nco_frequency: float, should_phases_advance: bool
    ) -> None:
        self._program = program
        self._registers = [0] * REGISTER_COUNT
        # the last calculation, whose flags few instructions read: its opcode, what it took
        # and what it gave before the register cut it to 32 bits
        self._calculation = ("", 0, 0, 1)
        self._time = 0
        self._pending: list[tuple[str, tuple[float, ...]]] = []
        self._gains = (1.0, 1.0)
        self._offsets = (0.0, 0.0)
        self._markers = 0
        self._nco_frequency = nco_frequency
        # the NCO's phase in radians at _phase_time: its accumulator, and the offsets set on it
        self._accumulated_phase = 0.0
        self._relative_phase = 0.0
        self._phase_sign = 1 if should_phases_advance else -1
        self._phase_time = 0
        self._updates: list[Update] = []
        self._plays: list[Play] = []
        self._acquisitions: list[Acquisition] = []
        self._handlers: dict[str, Callable[[Instruction], int | None]] = {
            "nop": self._do_nothing,
            "illegal": self._reject,
            "move": self._move,
            "not": self._invert,
            **dict.fromkeys(_CALCULATIONS, self._compute),
            "cmp": self._compare,
            "test": self._compare,
            "jmp": self._jump,
            **dict.fromkeys(_FLAG_JUMPS, self._jump_on_flags),
            "jge": self._jump_if,
            "jlt": self._jump_if,
            "loop": self._loop,
            "set_mrk": self._set_parameter,
            "set_freq": self._set_parameter,
            "reset_ph": self._set_parameter,
            "set_ph": self._set_parameter,
            "set_ph_delta": self._set_parameter,
            "set_awg_gain": self._set_parameter,
            "set_awg_offs": self._set_parameter,
            "set_cond": self._set_condition,
            "upd_param": self._update_parameters,
            "play": self._play,
            "acquire": self._acquire,
            "acquire_weighed": self._acquire,
            "wait": self._wait,
            "wait_sync": self._wait,
            "set_latch_en": self._wait,
            "latch_rst": self._wait,
        }

    def run(self) -> Timeline:
        """Runs the program to its ``stop``.

        Returns:
            What it did in real time.

        Raises:
            TwinError: The program uses an instruction the twin does not run, or never stops.
        """
        instructions = self._program.instructions
        counter = 0
        for _ in range(MAX_EXECUTED_INSTRUCTIONS):
            if counter >= len(instructions):
                raise TwinError(
                    "the Q1 program ran past its last instruction without a stop"
                )
            instruction = instructions[counter]
            if instruction.opcode == "stop":
                return Timeline(
                    tuple(self._updates),
                    tuple(self._plays),
                    tuple(self._acquisitions),
                    self._time,
                )
            handler = self._handlers.get(instruction.opcode)
            if handler is None:
                raise TwinError(
                    f"line {instruction.line}: the twin does not run {instruction.opcode}"
                )
            jump = handler(instruction)
            counter = counter + 1 if jump is None else jump
        raise TwinError(
            f"the Q1 program ran {MAX_EXECUTED_INSTRUCTIONS} instructions without a stop"
        )

    def _read(self, operand: Operand) -> int:
        if operand.kind == REGISTER:
            return self._registers[operand.value]
        return operand.value

    def _write(self, operand: Operand, value: int) -> None:
        self._registers[operand.value] = value & REGISTER_MASK

    def _do_nothing(self, _: Instruction) -> None:
        return None

    def _reject(self, instruction: Instruction) -> None:
        raise TwinError(
            f"line {instruction.line}: the Q1 program reached an illegal instruction"
        )

    def _move(self, instruction: Instruction) -> None:
        source, destination = instruction.operands
        self._write(destination, self._read(source))

    def _invert(self, instruction: Instruction) -> None:
        source, destination = instruction.operands
        value = self._read(source)
        self._calculation = ("not", value, 0, ~value)
        self._write(destination, ~value)

    def _compute(self, instruction: Instruction) -> None:
        a, b = self._read_pair(instruction)
        result = _CALCULATIONS[instruction.opcode](a, b)
        self._calculation = (instruction.opcode, a, b, result)
        self._write(instruction.operands[2], result)

    def _compare(self, instruction: Instruction) -> None:
        a, b = self._read_pair(instruction)
        opcode = "sub" if instruction.opcode == "cmp" else "and"
        self._calculation = (opcode, a, b, _CALCULATIONS[opcode](a, b))

    def _read_pair(self, instruction: Instruction) -> tuple[int, int]:
        """Reads the two numbers of a calculation; an immediate is the second wherever it stands."""
        first, second = instruction.operands[:2]
        if first.kind != REGISTER and second.kind == REGISTER:
            first, second = second, first
        return self._read(first), self._read(second)

    def _jump(self, instruction: Instruction) -> int:
        return self._read(instruction.operands[0])

    def _jump_on_flags(self, instruction: Instruction) -> int | None:
        is_taken = _FLAG_JUMPS[instruction.opcode](_get_flags(*self._calculation))
        return self._read(instruction.operands[0]) if is_taken else None

    def _jump_if(self, instruction: Instruction) -> int | None:
        if len(instruction.operands) == 1:
            return self._jump_on_flags(instruction)
        value, threshold, target = (self._read(o) for o in instruction.operands)
        self._calculation = ("sub", value, threshold, value - threshold)
        is_taken = (
            value >= threshold if instruction.opcode == "jge" else value < threshold
        )
        return target if is_taken else None

    def _loop(self, instruction: Instruction) -> int | None:
        counter, target = instruction.operands
        count = self._read(counter)
        remaining = (count - 1) & REGISTER_MASK
        self._calculation = ("sub", count, 1, count - 1)
        self._write(counter, remaining)
        return self._read(target) if remaining else None

    def _set_parameter(self, instruction: Instruction) -> None:
        values = tuple([self._read(o) for o in instruction.operands])
        self._pending.append((instruction.opcode, values))

    def _set_condition(self, instruction: Instruction) -> None:
        if self._read(instruction.operands[0]):
            raise TwinError(
                f"line {instruction.line}: the twin does not play conditionally on "
                "acquisitions yet; it needs a set_cond that is off"
            )

    def _update_parameters(self, instruction: Instruction) -> None:
        self._latch()
        self._advance(instruction.operands[-1], instruction)

    def _play(self, instruction: Instruction) -> None:
        self._latch()
        first, second, duration = instruction.operands
        self._plays.append(Play(self._time, (self._read(first), self._read(second))))
        self._advance(duration, instruction)

    def _acquire(self, instruction: Instruction) -> None:
        self._latch()
        operands = instruction.operands
        weights = None
        if instruction.opcode == "acquire_weighed":
            weights = (self._read(operands[2]), self._read(operands[3]))
        self._acquisitions.append(
            Acquisition(
                self._time, self._read(operands[0]), self._read(operands[1]), weights
            )
        )
        self._advance(operands[-1], instruction)

    def _wait(self, instruction: Instruction) -> None:
        self._advance(instruction.operands[-1], instruction)

    def _advance(self, duration: Operand, instruction: Instruction) -> None:
        nanoseconds = self._read(duration)
        if nanoseconds < 4:
            raise TwinError(
                f"line {instruction.line}: {instruction.opcode} lasts {nanoseconds} ns; "
                "a real-time instruction lasts at least 4 ns"
            )
        self._time += nanoseconds

    def _latch(self) -> None:
        """Applies the parameters set since the last latch, from now on."""
        if not self._pending:
            return
        # kept within a turn, so that a long run does not lose the phase's precision
        self._accumulated_phase = math.remainder(
            self._get_accumulated_phase(), 2 * math.pi
        )
        self._phase_time = self._time
        for opcode, values in self._pending:
            self._apply(opcode, values)
        self._pending.clear()
        self._updates.append(
            Update(
                time=self._time,
                gains=self._gains,
                offsets=self._offsets,
                nco_frequency=self._nco_frequency,
                nco_phase=self._accumulated_phase
                + self._phase_sign * self._relative_phase,
                markers=self._markers,
            )
        )

    def _get_accumulated_phase(self) -> float:
        elapsed = (self._time - self._phase_time) * 1e-9
        return self._accumulated_phase + 2 * math.pi * self._nco_frequency * elapsed

    def _apply(self, opcode: str, values: tuple[float, ...]) -> None:
        if opcode == "set_mrk":
            self._markers = int(values[0])
        elif opcode == "set_freq":
            self._nco_frequency = to_signed(int(values[0])) / NCO_FREQUENCY_STEPS_PER_HZ
        elif opcode == "reset_ph":
            self._accumulated_phase = 0.0
            self._relative_phase = 0.0
        elif opcode == "set_ph":
            self._relative_phase = _to_radians(values[0])
        elif opcode == "set_ph_delta":
            self._relative_phase += _to_radians(values[0])
        elif opcode == "set_awg_gain":
            self._gains = (_to_full_scale(values[0]), _to_full_scale(values[1]))
        else:
            self._offsets = (_to_full_scale(values[0]), _to_full_scale(values[1]))


def _get_flags(opcode: str, a: int, b: int, result: int) -> Flags:
    """Gets the flags a calculation leaves, from what it took and gave."""
    is_negative = bool(result & 2**31)
    is_carry = is_overflow = False
    if opcode == "add":
        is_carry = a + b > REGISTER_MASK
        is_overflow = to_signed(a) + to_signed(b) != to_signed(result & REGISTER_MASK)
    elif opcode == "sub":
        is_carry = a < b
        is_overflow = to_signed(a) - to_signed(b) != to_signed(result & REGISTER_MASK)
    elif opcode in ("asl", "lsl"):
        is_carry = bool(result & 2**32)
        is_overflow = b > 0 and is_carry != is_negative
    elif opcode in ("asr", "lsr") and b > 0:
        shifted = to_signed(a) if opcode == "asr" else a
        is_carry = bool((shifted >> (b - 1)) & 1)
    return Flags(not result & REGISTER_MASK, is_negative, is_carry, is_overflow)


def _to_radians(steps: float) -> float:
    return 2 * math.pi * steps / NCO_PHASE_STEPS_PER_TURN


def _to_full_scale(value: float) -> float:
    """A gain or offset, as the low 16 bits of its register read as two's complement."""
    return _to_signed_16(int(value)) / FULL_SCALE_STEPS


def _to_signed_16(value: int) -> int:
    low = value & 0xFFFF
    return low - 0x10000 if low >= 0x8000 else low
