"""Typed quantities and step selection. No files are opened here."""

import functools
import importlib
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar, overload

import torch

from torch_sim.integrators.md import MDState
from torch_sim.state import SimState


# Declared contravariant: from Python 3.13 frozen dataclasses gain __replace__, which
# makes the inferred variance of a PEP 695 parameter invariant, so a quantity of any
# SimState could no longer be scheduled alongside quantities of a narrower state.
State_contra = TypeVar("State_contra", bound=SimState, contravariant=True)


@dataclass(frozen=True, kw_only=True)
class Quantity(Generic[State_contra]):  # noqa: UP046
    """A named batched tensor, with an explicit row per atom or system.

    A stateful quantity accumulates across calls (e.g. a correlation function), so
    it must see every sample of one fixed batch on a uniform step grid: it is never
    sampled off the grid at the final step, and runners reject it when they would
    split, reorder or resume the batch.
    """

    name: str
    scope: Literal["atom", "system"]
    source: Callable[[State_contra], torch.Tensor] | str
    stateful: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or "/" in self.name
            or self.name in {"", ".", "..", "<lambda>"}
        ):
            raise ValueError(
                f"Invalid dataset name {self.name!r}. Supply name= explicitly."
            )
        if callable(self.source):
            object.__setattr__(self, "__doc__", self.source.__doc__)

    def __reduce_ex__(self, protocol: Any) -> Any:
        # A quantity defined with a decorator holds the name of its function, which a
        # pickle would look the function up by, so it pickles by that name instead.
        module = getattr(self.source, "__module__", None)
        path = getattr(self.source, "__qualname__", "")
        named: Any = sys.modules.get(module or "")
        for name in path.split("."):
            named = getattr(named, name, None)
        if named is self:
            return _named, (module, path)
        return super().__reduce_ex__(protocol)

    def __call__(
        self,
        state: State_contra,
        /,
        *,
        model_outputs: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Evaluate once on the batch, using the current predictions for model fields."""
        source = self.source
        if isinstance(source, str):
            outputs = state.model_outputs if model_outputs is None else model_outputs
            if source not in outputs:
                raise ValueError(
                    f"No model prediction {source!r}: the model did not return it or "
                    "the state does not keep it"
                )
            value = outputs[source]
        else:
            value = source(state)
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Quantity {self.name!r} must return a tensor")
        expected = state.n_atoms if self.scope == "atom" else state.n_systems
        if not value.ndim or value.shape[0] != expected:
            raise ValueError(
                f"Quantity {self.name!r} has shape {tuple(value.shape)}. "
                f"Expected one row per {self.scope} ({expected} rows)."
            )
        return value


def _from_function[S: SimState](
    function: Callable[[S], torch.Tensor],
    scope: Literal["atom", "system"],
    name: str | None,
    *,
    stateful: bool,
) -> Quantity[S]:
    if not callable(function):  # a string source would select a model prediction
        raise TypeError(f"Expected a callable quantity, got {function!r}")
    name = getattr(function, "__name__", "") if name is None else name
    return Quantity(name=name, scope=scope, source=function, stateful=stateful)


def per_system[S: SimState](
    function: Callable[[S], torch.Tensor],
    *,
    name: str | None = None,
    stateful: bool = False,
) -> Quantity[S]:
    """Name a quantity with one row per system. Defaults to the function name.

    Set ``stateful=True`` for a calculator that accumulates across calls.
    """
    return _from_function(function, "system", name, stateful=stateful)


def per_atom[S: SimState](
    function: Callable[[S], torch.Tensor],
    *,
    name: str | None = None,
    stateful: bool = False,
) -> Quantity[S]:
    """Name a quantity with one row per atom. Defaults to the function name.

    Set ``stateful=True`` for a calculator that accumulates across calls.
    """
    return _from_function(function, "atom", name, stateful=stateful)


@dataclass(frozen=True, slots=True)
class _FrameOptions:
    variable_cell: bool
    variable_masses: bool
    variable_atomic_numbers: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class Schedule(Generic[State_contra]):  # noqa: UP046
    """Quantities that share a step predicate, or a schedule of structure frames.

    ``include_final`` also samples the last step of a run off the grid, except for
    stateful quantities.
    """

    due: Callable[[int], bool]
    quantities: tuple[Quantity[State_contra], ...]
    include_final: bool = False
    frame_options: _FrameOptions | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(item, Quantity) for item in self.quantities):
            raise TypeError(
                "Expected quantities. Decorate functions with per_atom or per_system."
            )


def _named(module: str, path: str) -> Any:
    """The object at a dotted path in a module, which this imports if need be."""
    return functools.reduce(getattr, path.split("."), importlib.import_module(module))


@dataclass(frozen=True)
class _Every:
    """Whether a step is a multiple of an interval, as a predicate that pickles."""

    interval: int

    def __call__(self, step: int) -> bool:
        return step % self.interval == 0


def _periodic(interval: int) -> Callable[[int], bool]:
    if not isinstance(interval, int) or isinstance(interval, bool) or interval <= 0:
        raise ValueError(f"Expected a positive integer step interval, got {interval!r}")
    return _Every(interval)


def every[S: SimState](
    steps: int,
    first: Quantity[S],
    /,
    *others: Quantity[S],
    include_final: bool = True,
) -> Schedule[S]:
    """Sample every N steps from zero. Set include_final=False for uniform sampling."""
    return Schedule(
        due=_periodic(steps), quantities=(first, *others), include_final=include_final
    )


def when[S: SimState](
    predicate: Callable[[int], bool],
    first: Quantity[S],
    /,
    *others: Quantity[S],
    include_final: bool = False,
) -> Schedule[S]:
    """Sample steps selected by a predicate, evaluated per system.

    Set include_final=True to also sample the last step of a run.
    """
    if not callable(predicate):
        raise TypeError("Expected a callable step predicate")
    return Schedule(
        due=predicate, quantities=(first, *others), include_final=include_final
    )


def at[S: SimState](
    steps: Iterable[int],
    first: Quantity[S],
    /,
    *others: Quantity[S],
    include_final: bool = False,
) -> Schedule[S]:
    """Sample the specified absolute steps.

    Set include_final=True to also sample the last step of a run.
    """
    selected = tuple(steps)
    if not selected or any(
        not isinstance(step, int) or isinstance(step, bool) or step < 0
        for step in selected
    ):
        raise ValueError("Expected non-negative integer steps")
    return when(
        frozenset(selected).__contains__, first, *others, include_final=include_final
    )


@overload
def frames(
    *,
    every: int,
    velocities: Literal[False] = False,
    variable_cell: bool = True,
    variable_masses: bool = False,
    variable_atomic_numbers: bool = False,
    include_final: bool = True,
) -> Schedule[SimState]: ...


@overload
def frames(
    *,
    every: int,
    velocities: bool,
    variable_cell: bool = True,
    variable_masses: bool = False,
    variable_atomic_numbers: bool = False,
    include_final: bool = True,
) -> Schedule[MDState]: ...


def frames(
    *,
    every: int,
    velocities: bool = False,
    variable_cell: bool = True,
    variable_masses: bool = False,
    variable_atomic_numbers: bool = False,
    include_final: bool = True,
) -> Schedule[MDState]:
    """Save reconstructable structures periodically and on the final step.

    Set include_final=False for uniformly spaced frames, at the cost of a file that
    may not hold the structure a later run continues from.
    """
    from torch_sim.recording import quantities

    options = _FrameOptions(variable_cell, variable_masses, variable_atomic_numbers)
    return Schedule(
        due=_periodic(every),
        quantities=(quantities.velocities,) if velocities else (),
        include_final=include_final,
        frame_options=options,
    )
