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
"""What the components of a twin have in common: the lines they connect to, and how they start."""

from collections.abc import Mapping
from typing import Any, Protocol

from pydantic import TypeAdapter, ValidationError
from qcodes import Instrument
from qcodes.instrument.instrument_meta import InstrumentMeta

from tergite_twin.chip import TwinChip
from tergite_twin.exc import TwinError

# a connector on a component's front: a module's slot or address, and the index on it
Address = tuple[int, int]


class Setup(Protocol):
    """The setup that a component is part of, as the component talks to it."""

    def run_started(self) -> None:
        """Runs the sequencers started on every cluster, if any, and writes what they acquire."""

    def send_current(self, component: str, output: Address, current: float) -> None:
        """Takes the current, in amperes, of a component's output down its cable."""


class _StartedLater(InstrumentMeta):
    """Makes an instrument without opening it, where qcodes records each one as it is made."""

    # type checkers read a class's own arguments only if this returns an instance of it
    def __call__[T](cls: type[T], *args: Any, **kwargs: Any) -> T:
        return type.__call__(cls, *args, **kwargs)


class TwinComponent(metaclass=_StartedLater):
    """An instrument of a `TergiteTwin`, which names and starts it.

    It comes before the class of the driver in a component's bases. Until it starts it has
    nothing of the driver's; once closed, it is as it was before, and can start again.

    Attributes:
        chip: The chip it is wired to.
        outputs: The RF outputs it has.
        inputs: The inputs it has.
        bias_outputs: The DC outputs it has.
    """

    def __init__(
        self,
        chip: TwinChip,
        outputs: frozenset[Address] = frozenset(),
        inputs: frozenset[Address] = frozenset(),
        bias_outputs: frozenset[Address] = frozenset(),
    ) -> None:
        self.chip = chip
        self.outputs = outputs
        self.inputs = inputs
        self.bias_outputs = bias_outputs
        self._setup: Setup | None = None
        self._is_open = False

    def __getattr__(self, name: str) -> Any:
        if not vars(self).get("_is_open"):
            raise AttributeError(
                f"{self!r} has no {name!r} unless it is started, as its twin starts it"
            )
        return super().__getattr__(name)

    def __repr__(self) -> str:
        name = vars(self).get("_short_name", "of no twin yet")
        return f"<{type(self).__name__}: {name}>"

    @property
    def is_in_setup(self) -> bool:
        """Whether a twin has it already."""
        return self._setup is not None

    @property
    def is_started(self) -> bool:
        """Whether it is open, for programs to drive."""
        return self._is_open

    def connect_to(self, setup: Setup, name: str) -> None:
        """Makes it part of a setup.

        Args:
            setup: The setup.
            name: Its name there, which qcodes knows it by once it starts.
        """
        self._short_name = name
        self._setup = setup

    def start(self) -> None:
        """Opens it, unless it is open.

        Raises:
            TwinError: It is in no twin, or another instrument of its name is open.
        """
        if self.is_started:
            return
        if self._setup is None:
            raise TwinError(f"{self!r} starts only as a component of a TergiteTwin")
        name = self._short_name
        if Instrument.exist(name):
            raise TwinError(
                f"another instrument named {name} is open; close it before the twin starts"
            )
        state = dict(vars(self))
        self._is_open = True
        try:
            self._open(name)
        except BaseException:
            self._restore(state)
            raise
        self._state_before = state
        self.record_instance(self)

    def close(self) -> None:
        """Closes it, if it is open; it can start again."""
        if self.is_started:
            state = self._state_before
            super().close()
            self._restore(state)

    def _open(self, name: str) -> None:
        """Makes the driver of the name."""
        raise NotImplementedError

    def _restore(self, state: Mapping[str, Any]) -> None:
        vars(self).clear()
        vars(self).update(state)


def get_modules[T](
    kinds: TypeAdapter[dict[int, T]], modules: Mapping[int, T]
) -> dict[int, T]:
    """Gets a component's modules once they are checked.

    Args:
        kinds: Checks the modules' places and types; it takes a place given as text, as files
            give it.
        modules: Each module's type, by its place.

    Returns:
        The modules.

    Raises:
        TwinError: A place is not one of the component's, or the twin has no such type.
    """
    try:
        return kinds.validate_python(dict(modules))
    except ValidationError as error:
        wrong = "; ".join(
            f"{item['loc'][0]}: {item['msg']}, not {item['input']!r}"
            for item in error.errors()
        )
        raise TwinError(f"the twin has no such modules: {wrong}") from None
