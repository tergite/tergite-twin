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
upd_param, play or acquire latches, the waveforms it plays and the acquisitions it makes. A run
of a loop over shots that only move on in time, phase and bin can skip to the last after the
first few, as those between follow from them. The numbers follow the Q1 instruction set of the Qblox documentation (ISA v2).
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, NamedTuple

from tergite_twin.exc import TwinError
from tergite_twin.sequencer.timeline import Acquisition, Play, Repeat, Timeline, Update

REGISTER_COUNT = 64
REGISTER_MASK = 2**32 - 1
# set_awg_gain and set_awg_offs take signed 16-bit values over the full scale
FULL_SCALE_STEPS = 2**15
NCO_PHASE_STEPS_PER_TURN = 1e9
NCO_FREQUENCY_STEPS_PER_HZ = 4.0
# a run longer than this is taken for a program that never stops
MAX_EXECUTED_INSTRUCTIONS = 50_000_000
# the passes of a loop that tell whether the others repeat them: the first may start from another
# state than the others, and two more tell how far each moves on the phases and bins of the last
TELLING_PASSES = 3

OperandKind = Literal["register", "immediate", "label"]
REGISTER: OperandKind = "register"
IMMEDIATE: OperandKind = "immediate"
LABEL: OperandKind = "label"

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

    kind: OperandKind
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
    program: Program, nco_frequency: float = 0.0, should_fold: bool = False
) -> Timeline:
    """Runs a program as the sequencer does, from its first instruction to ``stop``.

    Args:
        program: The program.
        nco_frequency: The NCO's frequency when the program starts, in Hz, as the
            sequencer's settings set it.
        should_fold: Whether to leave the shots that repeat the one before them out of the
            timeline, as its repeats.

    Returns:
        What it did in real time.

    Raises:
        TwinError: The program uses an instruction the twin does not run, or never stops.
    """
    loops = _find_loops(program) if should_fold else {}
    return _Core(program, nco_frequency, loops).run()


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


class _Loop(NamedTuple):
    """A loop whose passes may be told to repeat."""

    # the register it counts its passes down in
    counter: int
    # the registers that no pass does anything with but count on and acquire into their bin
    counted: frozenset[int]
    # the loops it is in, by the index of their loop instruction, each with its counter
    outer: Mapping[int, int]


class _Pass(NamedTuple):
    """How the sequencer is at the end of a pass of a loop."""

    time: int
    event_count: int
    # the registers it only counts on, and the NCO's phases: what may move on by a step a pass
    counts: tuple[int, ...]
    phases: tuple[float, float]
    # all else that decides what the next pass does
    state: tuple


class _Core:
    """The sequencer's processor and the real-time pipeline it feeds."""

    def __init__(
        self,
        program: Program,
        nco_frequency: float,
        loops: Mapping[int, _Loop] = MappingProxyType({}),
    ) -> None:
        self._program = program
        self._loops = loops
        # the first passes of each loop it is in, by the index of its loop instruction
        self._passes: dict[int, list[_Pass]] = {}
        self._repeats: list[Repeat] = []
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
                    tuple(self._repeats),
                )
            handler = self._handlers.get(instruction.opcode)
            if handler is None:
                raise TwinError(
                    f"line {instruction.line}: the twin does not run {instruction.opcode}"
                )
            jump = handler(instruction)
            if counter in self._loops:
                if jump is None:
                    self._passes.pop(counter, None)
                else:
                    self._skip_repeats(counter)
            counter = counter + 1 if jump is None else jump
        raise TwinError(
            f"the Q1 program ran {MAX_EXECUTED_INSTRUCTIONS} instructions without a stop"
        )

    def _skip_repeats(self, index: int) -> None:
        """Skips to a loop's last pass, at the end of one, once its passes are told to repeat."""
        passes = self._passes.setdefault(index, [])
        if len(passes) >= TELLING_PASSES:
            return
        loop = self._loops[index]
        passes.append(self._get_pass(loop))
        if len(passes) < TELLING_PASSES:
            return
        first, before, last = passes
        count = self._registers[loop.counter] - 1
        if count < 1 or not first.state == before.state == last.state:
            return
        period = last.time - before.time
        if last.event_count > before.event_count:
            # an offset held from pass to pass would sound through those left out
            if any(self._offsets) or not self._is_last_pass(loop.outer):
                return
            self._repeats.append(Repeat(before.time, period, count))
        self._registers[loop.counter] = 1
        for register, earlier, value in zip(
            sorted(loop.counted), before.counts, last.counts, strict=True
        ):
            self._registers[register] = (
                value + count * (value - earlier)
            ) & REGISTER_MASK
        self._time += count * period
        self._phase_time = self._time
        self._accumulated_phase, self._relative_phase = (
            phase + count * math.remainder(phase - earlier, 2 * math.pi)
            for earlier, phase in zip(before.phases, last.phases, strict=True)
        )

    def _get_pass(self, loop: _Loop) -> _Pass:
        registers = tuple(
            value
            for register, value in enumerate(self._registers)
            if register != loop.counter and register not in loop.counted
        )
        return _Pass(
            self._time,
            len(self._updates) + len(self._plays) + len(self._acquisitions),
            tuple(self._registers[register] for register in sorted(loop.counted)),
            (self._get_accumulated_phase(), self._relative_phase),
            (
                registers,
                self._gains,
                self._offsets,
                self._markers,
                self._nco_frequency,
                tuple(self._pending),
            ),
        )

    def _is_last_pass(self, outer: Mapping[int, int]) -> bool:
        """Whether no loop around one may yet repeat it, each in its last pass or told not to."""
        return all(
            self._registers[counter] == 1
            or index not in self._loops
            or len(self._passes.get(index, ())) >= TELLING_PASSES
            for index, counter in outer.items()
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
                nco_phase=self._accumulated_phase,
                nco_offset=self._relative_phase,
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


def _find_loops(program: Program) -> dict[int, _Loop]:
    """Finds the loops whose passes may be told to repeat, by the index of their loop instruction."""
    instructions = program.instructions
    spans = {
        index: instruction.operands[1].value
        for index, instruction in enumerate(instructions)
        if instruction.opcode == "loop" and instruction.operands[1].kind == LABEL
    }
    loops = {}
    for index, start in spans.items():
        counter = instructions[index].operands[0].value
        counted = _get_counted(instructions, start, index)
        if counted is not None:
            outer = {
                other: instructions[other].operands[0].value
                for other, other_start in spans.items()
                if other_start <= start and index < other
            }
            loops[index] = _Loop(counter, counted, outer)
    return loops


def _get_counted(
    instructions: Sequence[Instruction], start: int, index: int
) -> frozenset[int] | None:
    """Gets the registers a loop's body only counts on, or None if its passes cannot be told to
    repeat from what they leave."""
    body = instructions[start:index]
    is_plain = all(
        # a jump on flags may read what the pass before calculated
        not (i.opcode in _FLAG_JUMPS and len(i.operands) == 1)
        and not (
            i.opcode in ("jmp", "loop", "jge", "jlt") and i.operands[-1].kind != LABEL
        )
        and all(start <= o.value <= index for o in i.operands if o.kind == LABEL)
        for i in body
    )
    uses = [_get_uses(instruction) for instruction in body]
    used = {register for others, _ in uses for register in others}
    counted = {register for _, counters in uses for register in counters}
    if not is_plain or instructions[index].operands[0].value in used | counted:
        return None
    return frozenset(counted - used)


def _get_uses(instruction: Instruction) -> tuple[set[int], set[int]]:
    """Gets the registers an instruction uses, apart those it only counts on or acquires into."""
    operands = instruction.operands
    counters: set[int] = set()
    is_count = instruction.opcode in ("add", "sub")
    if is_count and operands[0] == operands[2] != operands[1]:
        if operands[1].kind == IMMEDIATE:
            counters = {operands[0].value}
    elif instruction.opcode.startswith("acquire") and operands[1].kind == REGISTER:
        counters = {operands[1].value}
        operands = (operands[0], *operands[2:])
    registers = {o.value for o in operands if o.kind == REGISTER}
    if is_count:
        registers -= counters
    return registers, counters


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
