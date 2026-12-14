"""Evaluate a schedule on batches and write one trajectory per system."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import torch

from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from torch_sim.recording._schedule import Schedule, _FrameOptions

type _Path = str | Path
type _Values = dict[str, torch.Tensor]
_FRAME_NAMES = ("positions", "cell", "masses", "atomic_numbers", "pbc")


@dataclass(frozen=True, slots=True)
class Recording[State: SimState]:
    """Reusable instructions. Files open only inside a runner or `with plan.open()`."""

    filenames: tuple[str, ...]
    schedules: tuple[Schedule[State], ...]
    mode: Literal["w", "a"] = "w"
    compress_data: bool = True
    coerce_to_float32: bool = True
    coerce_to_int32: bool = False
    metadata: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.metadata is not None:
            object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if self.mode not in {"w", "a"}:
            raise ValueError(f"Unknown recording mode {self.mode!r}")
        if len(set(map(os.path.realpath, self.filenames))) != len(self.filenames):
            raise ValueError("All filenames must be unique.")
        names: set[str] = set()
        for schedule in self.schedules:
            fields = [qty.name for qty in schedule.quantities]
            if schedule.frame_options is not None:
                if not self.filenames:
                    raise ValueError("Structure frames require an output file")
                fields.extend(_FRAME_NAMES)
            for name in fields:
                if name in names:
                    raise ValueError(f"Property {name!r} is already scheduled")
                names.add(name)

    @contextmanager
    def open(
        self, n_systems: int | None = None
    ) -> Generator[_Recorder[State], None, None]:
        """Yield a callable accepting a batch and a shared or per-system step."""
        if self.filenames and n_systems is not None and n_systems != len(self.filenames):
            raise ValueError(f"Expected {n_systems} filenames, got {len(self.filenames)}")
        with ExitStack() as stack:
            yield _Recorder(self, stack)

    @property
    def last_written_steps(self) -> list[int | None]:
        """Last sample or completed step in each file, for resuming a run."""
        return self._steps("last_written_step")

    @property
    def last_steps(self) -> list[int | None]:
        """Last structure frame in each file."""
        return self._steps("last_step")

    def _steps(self, attr: Literal["last_written_step", "last_step"]) -> list[int | None]:
        values = []
        for filename in self.filenames:
            with TorchSimTrajectory(filename) as trajectory:
                values.append(getattr(trajectory, attr))
        return values

    def truncate_to_step(self, step: int) -> None:
        """Irreversibly remove all later samples after checking every file."""
        if step <= 0:
            raise ValueError(f"Step must be greater than 0. Got step={step}.")
        latest = [value for value in self.last_written_steps if value is not None]
        if not latest or len(latest) != len(self.filenames):
            raise ValueError("Cannot truncate: one or more trajectories are empty.")
        if step > min(latest):
            raise ValueError(
                f"Step {step} is greater than the minimum last step "
                f"across trajectories ({min(latest)})."
            )
        for filename in self.filenames:
            with TorchSimTrajectory(filename, mode="a") as trajectory:
                trajectory.truncate_to_step(step)


def to_file[State: SimState](
    filenames: _Path | Sequence[_Path],
    first: Schedule[State],
    /,
    *others: Schedule[State],
    mode: Literal["w", "a"] = "w",
    compress_data: bool = True,
    coerce_to_float32: bool = True,
    coerce_to_int32: bool = False,
    metadata: Mapping[str, object] | None = None,
) -> Recording[State]:
    """Plan one HDF5 file per system, in input order.

    Opening the plan overwrites existing files by default. Use mode="a" to
    continue on the absolute step grid. Only explicitly scheduled arrays are
    written. Include frames() to reconstruct structures from the files.
    """
    paths = (filenames,) if isinstance(filenames, (str, Path)) else filenames
    if not paths:
        raise ValueError("Expected at least one filename")
    return Recording(
        tuple(os.fspath(path) for path in paths),
        (first, *others),
        mode,
        compress_data,
        coerce_to_float32,
        coerce_to_int32,
        metadata,
    )


def in_memory[State: SimState](
    first: Schedule[State], /, *others: Schedule[State]
) -> Recording[State]:
    """Compute per-system results without writing files."""
    return Recording((), (first, *others))


class _Recorder[State: SimState]:
    """Open files and per-run state. The same schedule can drive independent runs."""

    def __init__(self, plan: Recording[State], stack: ExitStack) -> None:
        self._plan = plan
        self._stack = stack
        self.files: list[TorchSimTrajectory] = []
        self._indices = {idx: idx for idx in range(len(plan.filenames))}
        self._open(plan.filenames, plan.mode)

    def _open(self, filenames: Sequence[str], mode: Literal["w", "a"]) -> None:
        plan = self._plan
        self.files = [
            self._stack.enter_context(
                TorchSimTrajectory(
                    name,
                    mode=mode,
                    compress_data=plan.compress_data,
                    coerce_to_float32=plan.coerce_to_float32,
                    coerce_to_int32=plan.coerce_to_int32,
                    metadata=dict(plan.metadata) if plan.metadata else None,
                )
            )
            for name in filenames
        ]

    def select(self, indices: Sequence[int]) -> None:
        """Follow an autobatcher's active subset, reopening files only in append mode."""
        if self.files and list(self._indices) != indices:
            self._indices = {idx: pos for pos, idx in enumerate(indices)}
            names = [self._plan.filenames[idx] for idx in indices]
            self._stack.close()
            self._open(names, "a")

    def finish_system(self, index: int, state: State, step: int) -> None:
        """Flush off-grid quantities for a system retiring from an optimizer batch."""
        if state.n_systems != 1:
            raise ValueError(f"Expected a single system, got {state.n_systems}")
        files = [self.files[self._indices[index]]] if self.files else []
        if files and files[0].completed_step == step:
            return  # resumed at the step limit, without taking a step
        self._record(state, [step], files, None, final=True, retiring=True)

    def __call__(
        self,
        state: State,
        step: int | Sequence[int],
        *,
        model_outputs: Mapping[str, torch.Tensor] | None = None,
        final: bool = False,
    ) -> list[_Values]:
        """Return each system's due quantities, writing them when files are configured."""
        if self.files and state.n_systems != len(self.files):
            raise ValueError(f"Expected {state.n_systems} files, got {len(self.files)}")
        steps = [step] * state.n_systems if isinstance(step, int) else step
        if len(steps) != state.n_systems:
            raise ValueError(
                f"Number of steps ({len(steps)}) doesn't match "
                f"number of systems ({state.n_systems})"
            )
        return self._record(state, steps, self.files, model_outputs, final=final)

    def _record(
        self,
        state: State,
        steps: Sequence[int],
        files: list[TorchSimTrajectory],
        model_outputs: Mapping[str, torch.Tensor] | None,
        *,
        final: bool,
        retiring: bool = False,
    ) -> list[_Values]:
        values: list[_Values] = [{} for _ in steps]
        split = _splitter(state)
        frame = None
        for schedule in self._plan.schedules:
            # Retiring systems already ran their regular schedules at this step.
            if retiring and (not schedule.include_final or schedule.due(steps[0])):
                continue
            due = [
                idx
                for idx, step in enumerate(steps)
                if (final and schedule.include_final) or schedule.due(step)
            ]
            if not due:
                continue
            if schedule.frame_options is not None:
                frame = schedule.frame_options, due
            for qty in schedule.quantities:
                if isinstance(qty.source, str) and model_outputs is None:
                    model_outputs = state.model_outputs
                parts = split(qty(state, model_outputs=model_outputs), qty.scope)
                for idx in due:
                    values[idx][qty.name] = parts[idx]

        # Validate the entire batch before writing any arrays.
        if files:
            _write(state, files, steps, values, frame, final=final)
        return values


def _write(
    state: SimState,
    files: list[TorchSimTrajectory],
    steps: Sequence[int],
    values: list[_Values],
    frame: tuple[_FrameOptions, list[int]] | None,
    *,
    final: bool,
) -> None:
    """Only materialize individual states when a structure is due."""
    if frame is not None:
        options, indices = frame
        systems = state.split()
        for idx in indices:
            files[idx].write_state(
                systems[idx],
                steps[idx],
                variable_cell=options.variable_cell,
                variable_masses=options.variable_masses,
                variable_atomic_numbers=options.variable_atomic_numbers,
            )
    for idx, file in enumerate(files):
        if values[idx]:
            file.write_arrays(values[idx], steps[idx])
        if final:
            file.mark_completed(steps[idx])


def _splitter(
    state: SimState,
) -> Callable[[torch.Tensor, Literal["atom", "system"]], Sequence[torch.Tensor]]:
    """Read atom counts from the device at most once per batch."""
    counts = None

    def split(
        value: torch.Tensor, scope: Literal["atom", "system"]
    ) -> Sequence[torch.Tensor]:
        nonlocal counts
        if state.n_systems == 1:
            return (value,)
        if scope == "system":
            return value.split(1)
        if counts is None:
            counts = state.n_atoms_per_system.tolist()
        return value.split(counts)

    return split
