"""Typed quantities and step selection. No files are opened here."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, overload

import torch

from torch_sim.integrators.md import MDState
from torch_sim.state import SimState


@dataclass(frozen=True)
class Quantity[State: SimState]:
    """A named batched tensor, with an explicit row per atom or system."""

    name: str
    scope: Literal["atom", "system"]
    source: Callable[[State], torch.Tensor] | str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name
            or "/" in self.name
            or self.name in {".", "..", "<lambda>"}
        ):
            raise ValueError(
                f"Invalid dataset name {self.name!r}. Supply name= explicitly."
            )
        if callable(self.source):
            object.__setattr__(self, "__doc__", self.source.__doc__)

    def __call__(
        self, state: State, /, *, model_outputs: Mapping[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Evaluate once on the batch, using the current predictions for model fields."""
        source = self.source
        if isinstance(source, str):
            outputs = state.model_outputs if model_outputs is None else model_outputs
            if source not in outputs:
                raise ValueError(f"Model did not return property {source!r}")
            value = outputs[source]
        else:
            value = source(state)
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Quantity {self.name!r} must return a tensor")
        # A custom reduction may return an unbatched vector for a single system.
        expected = state.n_atoms if self.scope == "atom" else state.n_systems
        if not value.ndim:
            value = value.unsqueeze(0)
        single_vector = (
            self.scope == "system"
            and expected == 1
            and value.ndim == 1
            and callable(source)
        )
        if value.shape[0] != expected and not single_vector:
            raise ValueError(
                f"Quantity {self.name!r} has shape {tuple(value.shape)}. "
                f"Expected one row per {self.scope} ({expected} rows)."
            )
        return value


def _name(function: object, name: str | None) -> str:
    if not callable(function):
        raise TypeError("Expected a callable quantity")
    if name is None:
        name = getattr(function, "__name__", None)
    if not isinstance(name, str):
        raise TypeError("Supply name= for callable objects without a function name")
    return name


def per_system[State: SimState](
    function: Callable[[State], torch.Tensor], *, name: str | None = None
) -> Quantity[State]:
    """Name a quantity with one row per system. Defaults to the function name."""
    return Quantity(_name(function, name), "system", function)


def per_atom[State: SimState](
    function: Callable[[State], torch.Tensor], *, name: str | None = None
) -> Quantity[State]:
    """Name a quantity with one row per atom. Defaults to the function name."""
    return Quantity(_name(function, name), "atom", function)


@dataclass(frozen=True, slots=True)
class _FrameOptions:
    variable_cell: bool
    variable_masses: bool
    variable_atomic_numbers: bool


@dataclass(frozen=True, slots=True)
class Schedule[State: SimState]:
    """Quantities that share a step predicate, or a schedule of structure frames."""

    due: Callable[[int], bool]
    quantities: tuple[Quantity[State], ...]
    include_final: bool = False
    frame_options: _FrameOptions | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(item, Quantity) for item in self.quantities):
            raise TypeError(
                "Expected quantities. Decorate functions with per_atom or per_system."
            )


def _periodic(interval: int) -> Callable[[int], bool]:
    if not isinstance(interval, int) or isinstance(interval, bool) or interval <= 0:
        raise ValueError(f"Expected a positive integer step interval, got {interval!r}")
    return lambda step: step % interval == 0


def every[State: SimState](
    steps: int,
    first: Quantity[State],
    /,
    *others: Quantity[State],
    include_final: bool = True,
) -> Schedule[State]:
    """Sample every N steps from zero. Set include_final=False for uniform sampling."""
    return Schedule(_periodic(steps), (first, *others), include_final)


def when[State: SimState](
    predicate: Callable[[int], bool], first: Quantity[State], /, *others: Quantity[State]
) -> Schedule[State]:
    """Sample only steps selected by a predicate, evaluated per system."""
    if not callable(predicate):
        raise TypeError("Expected a callable step predicate")
    return Schedule(predicate, (first, *others))


def at[State: SimState](
    steps: Iterable[int], first: Quantity[State], /, *others: Quantity[State]
) -> Schedule[State]:
    """Sample exactly the specified absolute steps."""
    selected = tuple(steps)
    if not selected or any(
        not isinstance(step, int) or isinstance(step, bool) or step < 0
        for step in selected
    ):
        raise ValueError("Expected non-negative integer steps")
    return when(frozenset(selected).__contains__, first, *others)


@overload
def frames(
    *,
    every: int,
    velocities: Literal[False] = False,
    variable_cell: bool = True,
    variable_masses: bool = False,
    variable_atomic_numbers: bool = False,
) -> Schedule[SimState]: ...


@overload
def frames(
    *,
    every: int,
    velocities: bool,
    variable_cell: bool = True,
    variable_masses: bool = False,
    variable_atomic_numbers: bool = False,
) -> Schedule[MDState]: ...


def frames(
    *,
    every: int,
    velocities: bool = False,
    variable_cell: bool = True,
    variable_masses: bool = False,
    variable_atomic_numbers: bool = False,
) -> Schedule[MDState]:
    """Save reconstructable structures periodically and on the final step."""
    from torch_sim.recording import quantities

    options = _FrameOptions(variable_cell, variable_masses, variable_atomic_numbers)
    return Schedule(
        _periodic(every),
        (quantities.velocities,) if velocities else (),
        include_final=True,
        frame_options=options,
    )
