"""Evaluate a schedule on batches and write one trajectory per system."""

from __future__ import annotations

import copy
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, Literal, NamedTuple

import torch

from torch_sim.recording._schedule import State_contra
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from torch_sim.recording._schedule import Schedule, _FrameOptions

type _Path = str | Path
type _Values = dict[str, torch.Tensor]
_FRAME_NAMES = ("positions", "cell", "masses", "atomic_numbers", "pbc")


@dataclass(frozen=True, slots=True, kw_only=True)
class Recording(Generic[State_contra]):  # noqa: UP046
    """Instructions to record a run. Files open only in a runner or `plan.open()`.

    A plan can drive several runs unless it holds stateful quantities, which keep
    accumulating across runs.
    """

    filenames: tuple[str, ...]
    schedules: tuple[Schedule[State_contra], ...]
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

    @property
    def stateful(self) -> bool:
        """Whether any scheduled quantity accumulates across calls."""
        return any(qty.stateful for sch in self.schedules for qty in sch.quantities)

    @contextmanager
    def open(
        self, n_systems: int | None = None, *, defer_creation: bool = False
    ) -> Generator[_Recorder[State_contra], None, None]:
        """Yield a callable accepting a batch and a shared or per-system step.

        By default files are created or truncated up front. Only the current
        batch's files stay open. With ``defer_creation=True`` in mode ``"w"``,
        files are created or truncated on first selection. If initialization
        fails, unselected files retain any previous contents and their
        ``steps_at_open`` entries stay ``None``.
        """
        if self.filenames and n_systems is not None and n_systems != len(self.filenames):
            raise ValueError(f"Expected {n_systems} filenames, got {len(self.filenames)}")
        with ExitStack() as stack:
            yield _Recorder(self, stack, defer_creation=defer_creation)

    @property
    def last_written_steps(self) -> list[int | None]:
        """Last sample or completed step in each file, for resuming a run."""
        values = []
        for filename in self.filenames:
            with TorchSimTrajectory(filename) as trajectory:
                values.append(trajectory.last_written_step)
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


class Series(NamedTuple):
    """Samples of one quantity for one system, on the CPU."""

    steps: torch.Tensor  # (n_samples,)
    values: torch.Tensor  # (n_samples, ...), as TorchSimTrajectory.get_array returns


@dataclass(frozen=True, slots=True, kw_only=True)
class InMemoryRecording(Recording[State_contra]):
    """A recording that keeps its samples instead of writing files.

    Attributes:
        results: One dictionary of quantity names to :class:`Series` per system, in
            input order. Filled when a run ends, also by an error, and replaced by the
            next run.
    """

    results: list[dict[str, Series]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    @contextmanager
    def open(
        self, n_systems: int | None = None, *, defer_creation: bool = False
    ) -> Generator[_Recorder[State_contra], None, None]:
        """Yield a callable accepting a batch and a shared or per-system step."""
        self.results.clear()
        with ExitStack() as stack:
            record = _Recorder(self, stack, keep=True, defer_creation=defer_creation)
            try:
                yield record
            finally:
                samples = record.samples
                for idx in range(n_systems or max(samples, default=-1) + 1):
                    self.results.append(
                        {
                            name: Series(torch.tensor(steps), torch.stack(values))
                            for name, (steps, values) in samples.get(idx, {}).items()
                        }
                    )


def to_file[S: SimState](
    filenames: _Path | Sequence[_Path],
    first: Schedule[S],
    /,
    *others: Schedule[S],
    mode: Literal["w", "a"] = "w",
    compress_data: bool = True,
    coerce_to_float32: bool = True,
    coerce_to_int32: bool = False,
    metadata: Mapping[str, object] | None = None,
) -> Recording[S]:
    """Plan one HDF5 file per system, in input order.

    Opening the plan overwrites existing files by default. Use mode="a" to
    continue on the absolute step grid. Only explicitly scheduled arrays are
    written. Include frames() to reconstruct structures from the files.
    """
    paths = (filenames,) if isinstance(filenames, (str, Path)) else filenames
    if not paths:
        raise ValueError("Expected at least one filename")
    return Recording(
        filenames=tuple(os.fspath(path) for path in paths),
        schedules=(first, *others),
        mode=mode,
        compress_data=compress_data,
        coerce_to_float32=coerce_to_float32,
        coerce_to_int32=coerce_to_int32,
        metadata=metadata,
    )


def in_memory[S: SimState](
    first: Schedule[S], /, *others: Schedule[S]
) -> InMemoryRecording[S]:
    """Keep samples in CPU memory instead of writing files.

    Read them from ``results`` after the run, one dictionary per system::

        log = in_memory(every(10, qty.temperature))
        ts.integrate(..., trajectory=log)
        steps, temperatures = log.results[0]["temperature"]
    """
    return InMemoryRecording(filenames=(), schedules=(first, *others))


class _Recorder(Generic[State_contra]):  # noqa: UP046
    """Files or kept samples of the systems in the current batch."""

    def __init__(
        self,
        plan: Recording[State_contra],
        stack: ExitStack,
        *,
        keep: bool = False,
        defer_creation: bool = False,
    ) -> None:
        self.plan = plan
        self._stack = stack
        self._keep = keep
        # original system index -> quantity name -> steps and values
        self.samples: dict[int, dict[str, tuple[list[int], list[torch.Tensor]]]] = {}
        self.files: list[TorchSimTrajectory] = []
        self._indices: dict[int, int] = {}  # original system index -> batch position
        self.steps_at_open: list[int | None] = []  # last step each file held
        self._interrupted: dict[str, int] = {}  # file -> last frame, before other samples
        self._unopened: set[int] = set()
        if defer_creation and plan.mode == "w":
            self._unopened.update(range(len(plan.filenames)))
            self.steps_at_open = [None] * len(plan.filenames)
            return
        for name in plan.filenames:  # create, or truncate in mode "w"
            with self._trajectory(name, plan.mode) as trajectory:
                last, frame = trajectory.last_written_step, trajectory.last_step
                if frame is not None and last not in {frame, trajectory.completed_step}:
                    self._interrupted[name] = frame
                self.steps_at_open.append(last)

    def _trajectory(self, name: str, mode: Literal["w", "a"]) -> TorchSimTrajectory:
        plan = self.plan
        return TorchSimTrajectory(
            name,
            mode=mode,
            compress_data=plan.compress_data,
            coerce_to_float32=plan.coerce_to_float32,
            coerce_to_int32=plan.coerce_to_int32,
            metadata=dict(plan.metadata) if plan.metadata else None,
        )

    def check_resumable(self) -> None:
        """Reject files of interrupted runs that hold samples past their last frame.

        A run can only continue from that frame, but would number its steps from the
        last sample.
        """
        for name, frame in self._interrupted.items():
            fix = (
                f"Truncate the file with TorchSimTrajectory({name!r}, mode='a')"
                f".truncate_to_step({frame}) and resume from that frame."
                if frame
                else "Start over with mode='w'."
            )
            raise ValueError(
                f"{name} holds samples after its last frame at step {frame}, so its run "
                f"was interrupted and new steps would be misnumbered. {fix} Custom loops "
                "mark a finished run by recording its last step with final=True."
            )

    def select(self, indices: Sequence[int]) -> None:
        """Open the selected files, truncating deferred ones exactly once."""
        if list(self._indices) != list(indices):
            self._stack.close()
            self._indices = {idx: pos for pos, idx in enumerate(indices)}
            if self.plan.filenames:
                self.files = [
                    self._stack.enter_context(
                        self._trajectory(
                            self.plan.filenames[idx],
                            "w" if idx in self._unopened else "a",
                        )
                    )
                    for idx in indices
                ]
                self._unopened.difference_update(indices)

    @contextmanager
    def worker(self) -> Generator[_Recorder[State_contra], None, None]:
        """Yield a recorder for a thread that records other systems of this run.

        It opens files of its own and keeps its samples with this recorder's, which
        threads can share since each writes to different systems.
        """
        with ExitStack() as stack:
            worker = copy.copy(self)
            worker._stack, worker._indices = stack, {}  # noqa: SLF001
            worker.files = []
            yield worker

    def finish_system(self, index: int, state: State_contra, step: int) -> None:
        """Flush off-grid quantities for a system retiring from an optimizer batch."""
        files = [self.files[self._indices[index]]] if self.plan.filenames else []
        if files and files[0].completed_step == step:
            return  # resumed at the step limit, without taking a step
        self._record(state, [step], [index], files, None, final=True, retiring=True)

    def __call__(
        self,
        state: State_contra,
        step: int | Sequence[int],
        *,
        model_outputs: Mapping[str, torch.Tensor] | None = None,
        final: bool = False,
    ) -> list[_Values]:
        """Return each system's due quantities, after writing or keeping them."""
        if not self._indices:
            self.select(range(state.n_systems))
        if state.n_systems != len(self._indices):
            raise ValueError(
                f"Expected a batch of {len(self._indices)} systems, got {state.n_systems}"
            )
        steps = [step] * state.n_systems if isinstance(step, int) else step
        if len(steps) != state.n_systems:
            raise ValueError(
                f"Number of steps ({len(steps)}) doesn't match "
                f"number of systems ({state.n_systems})"
            )
        indices = list(self._indices)
        return self._record(state, steps, indices, self.files, model_outputs, final=final)

    def _record(
        self,
        state: State_contra,
        steps: Sequence[int],
        indices: Sequence[int],
        files: list[TorchSimTrajectory],
        model_outputs: Mapping[str, torch.Tensor] | None,
        *,
        final: bool,
        retiring: bool = False,
    ) -> list[_Values]:
        values: list[_Values] = [{} for _ in steps]
        split = _splitter(state)
        frame = None
        for schedule in self.plan.schedules:
            # Retiring systems already ran their regular schedules at this step.
            if retiring and (not schedule.include_final or schedule.due(steps[0])):
                continue
            on_grid = [idx for idx, step in enumerate(steps) if schedule.due(step)]
            due = list(range(len(steps))) if final and schedule.include_final else on_grid
            if schedule.frame_options is not None and due:
                frame = schedule.frame_options, due
            for qty in schedule.quantities:
                # stateful quantities need equal spacing, so never sample off the grid
                sampled = on_grid if qty.stateful else due
                if not sampled:
                    continue
                if isinstance(qty.source, str) and model_outputs is None:
                    model_outputs = state.model_outputs
                value = qty(state, model_outputs=model_outputs)
                parts = split(value, qty.scope)
                for idx in sampled:
                    values[idx][qty.name] = parts[idx]
                if self._keep:
                    parts = split(value.detach().cpu(), qty.scope)
                    # clone, as the next step may overwrite the state in place, and each
                    # part, as a view would keep the values of systems that aren't due
                    samples = {
                        indices[idx]: (steps[idx], parts[idx].clone()) for idx in sampled
                    }
                    self._append(qty.name, samples)

        # Validate the entire batch before writing any arrays.
        if files:
            _write(state, files, steps, values, frame, final=final)
        return values

    def _append(self, name: str, samples: dict[int, tuple[int, torch.Tensor]]) -> None:
        """Keep one sample of a quantity for each given original system index."""
        for index, (step, value) in samples.items():
            steps, values = self.samples.setdefault(index, {}).setdefault(name, ([], []))
            if values and values[0].shape != value.shape:
                raise ValueError(
                    f"Quantity {name!r} changed shape from {tuple(values[0].shape)} to "
                    f"{tuple(value.shape)}"
                )
            steps.append(step)
            values.append(value)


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
