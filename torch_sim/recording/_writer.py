"""Evaluate a schedule on batches and write its samples to files or keep them."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Generic, Literal, NamedTuple

import numpy as np
import torch

from torch_sim.batch_trajectory import (
    BatchTrajectory,
    Series,
    _is_batch_file,
    _part_prefix,
    _parts,
)
from torch_sim.recording._schedule import State_contra
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory, _to_numpy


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
        self, n_systems: int | None = None
    ) -> Generator[_Recorder[State_contra], None, None]:
        """Yield a callable accepting a batch and a shared or per-system step.

        Every file is created (or truncated in mode "w") up front, but only the files
        of the systems in the current batch stay open. ``n_systems`` is needed to write
        several systems to one file.
        """
        n_files = len(self.filenames)
        if n_files > 1 and n_systems not in {None, n_files}:
            raise ValueError(f"Expected 1 or {n_systems} filenames, got {n_files}")
        # systems that the only file holds, or 0 if each has its own
        n_shared = n_systems if n_files == 1 and n_systems not in {None, 1} else 0
        recorder = _Recorder(self, stack := ExitStack(), n_shared=n_shared)
        try:
            with stack:
                yield recorder
        finally:
            # join what models in their own processes wrote
            if n_shared and _parts(recorder.part_prefix):
                BatchTrajectory(recorder._filenames[0], mode="a").close()  # noqa: SLF001

    @property
    def last_written_steps(self) -> list[int | None]:
        """Last sample or completed step in each file, for resuming a run."""
        if self._is_shared:
            with BatchTrajectory(self.filenames[0]) as batch:
                return batch.last_written_steps
        values = []
        for filename in self.filenames:
            with TorchSimTrajectory(filename) as trajectory:
                values.append(trajectory.last_written_step)
        return values

    @property
    def _is_shared(self) -> bool:
        """Whether one file holds several systems."""
        return len(self.filenames) == 1 and _is_batch_file(self.filenames[0])

    def truncate_to_step(self, step: int) -> None:
        """Irreversibly remove all later samples after checking every file."""
        if step <= 0:
            raise ValueError(f"Step must be greater than 0. Got step={step}.")
        last_steps = self.last_written_steps
        latest = [value for value in last_steps if value is not None]
        if not latest or len(latest) != len(last_steps):
            raise ValueError("Cannot truncate: one or more trajectories are empty.")
        if step > min(latest):
            raise ValueError(
                f"Step {step} is greater than the minimum last step "
                f"across trajectories ({min(latest)})."
            )
        open_file = BatchTrajectory if self._is_shared else TorchSimTrajectory
        for filename in self.filenames:
            with open_file(filename, mode="a") as trajectory:
                trajectory.truncate_to_step(step)


@dataclass(frozen=True, slots=True, kw_only=True)
class InMemoryRecording(Recording[State_contra]):
    """A recording that keeps its samples instead of writing files.

    Attributes:
        results: One dictionary of quantity names to :class:`Series` per system, in
            input order. Filled when a run ends, also by an error unless a model's
            process ran it, and replaced by the next run.
    """

    results: list[dict[str, Series]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    @contextmanager
    def open(
        self, n_systems: int | None = None
    ) -> Generator[_Recorder[State_contra], None, None]:
        """Yield a callable accepting a batch and a shared or per-system step."""
        self.results.clear()
        with ExitStack() as stack:
            record = _Recorder(self, stack, keep=True)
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
    """Plan one HDF5 file per system, in input order, or one that all systems share.

    A single filename for several systems is much faster to write for large batches.
    Read that file with ``ts.BatchTrajectory``, others, also that of a single system,
    with ``ts.TorchSimTrajectory``.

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


class _Sampled(NamedTuple):
    """One quantity of a batch at the current step."""

    value: torch.Tensor  # rows of all systems
    systems: list[int]  # positions in the batch of those that are due
    scope: Literal["atom", "system"]


class _Recorder(Generic[State_contra]):  # noqa: UP046
    """Files or kept samples of the systems in the current batch."""

    def __init__(
        self,
        plan: Recording[State_contra],
        stack: ExitStack,
        *,
        keep: bool = False,
        n_shared: int = 0,
    ) -> None:
        self.plan = plan
        # absolute, as models in their own processes may have another working directory
        self._filenames = [*map(os.path.abspath, plan.filenames)]
        self._stack = stack
        self._keep = keep
        # original system index -> quantity name -> steps and values
        self.samples: dict[int, dict[str, tuple[list[int], list[torch.Tensor]]]] = {}
        self.files: list[TorchSimTrajectory] = []
        self.batch: BatchTrajectory | None = None  # the file that all systems share
        self._n_shared = n_shared
        self._process = os.getpid()
        self._indices: dict[int, int] = {}  # original system index -> batch position
        self.steps_at_open: list[int | None] = []  # last step each file held
        self._interrupted: dict[str, int] = {}  # file -> last frame, before other samples
        if n_shared:
            with self._open(BatchTrajectory, self._filenames[0], plan.mode) as batch:
                self._written = batch._written  # noqa: SLF001
                self.part_prefix = _part_prefix(batch._file)  # noqa: SLF001
                self.steps_at_open = batch.last_written_steps
                for idx, frame in enumerate(batch.interrupted_steps):
                    if frame is not None:
                        self._interrupted[f"System {idx} of {batch.filename}"] = frame
            return
        for name in self._filenames:  # create, or truncate in mode "w"
            with self._open(TorchSimTrajectory, name, plan.mode) as trajectory:
                last, frame = trajectory.last_written_step, trajectory.last_step
                if frame is not None and last not in {frame, trajectory.completed_step}:
                    self._interrupted[name] = frame
                self.steps_at_open.append(last)

    def _open[T: TorchSimTrajectory | BatchTrajectory](
        self, file: type[T], name: str, mode: Literal["w", "a"]
    ) -> T:
        plan = self.plan
        options = {"n_systems": self._n_shared} if self._n_shared else {}
        return file(
            name,
            mode=mode,
            compress_data=plan.compress_data,
            coerce_to_float32=plan.coerce_to_float32,
            coerce_to_int32=plan.coerce_to_int32,
            metadata=dict(plan.metadata or {}),
            **options,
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
            if self._n_shared:
                fix = (
                    "Open the file as BatchTrajectory(..., mode='a'), call its "
                    "truncate_to_step(batch.interrupted_steps) and resume each system "
                    "from its last frame."
                )
            last_frame = (
                "without a frame"
                if frame < 0
                else f"after its last frame at step {frame}"
            )
            raise ValueError(
                f"{name} holds samples {last_frame}, so its run was interrupted and new "
                f"steps would be misnumbered. {fix} Custom loops mark a finished run by "
                "recording its last step with final=True."
            )

    def select(self, indices: Sequence[int]) -> None:
        """Switch to a batch's systems, opening only their files, in append mode."""
        if list(self._indices) != list(indices):
            self._indices = {idx: pos for pos, idx in enumerate(indices)}
            if self._n_shared:
                if self.batch is None:
                    self.batch = self._stack.enter_context(self._open_batch())
                return
            self._stack.close()
            if self.plan.filenames:
                self.files = [
                    self._stack.enter_context(
                        self._open(TorchSimTrajectory, self._filenames[idx], "a")
                    )
                    for idx in indices
                ]

    def _open_batch(self) -> BatchTrajectory:
        """The file all systems share, or a part of it in a model's own process.

        HDF5 files allow one writer, so the parts are joined when the plan closes.
        """
        (name,) = self._filenames
        if os.getpid() == self._process:
            batch = self._open(BatchTrajectory, name, "a")
        else:
            batch = self._open(BatchTrajectory, f"{self.part_prefix}{os.getpid()}", "w")
        batch._continue_from(self._written)  # noqa: SLF001
        return batch

    def finish_systems(
        self, indices: Sequence[int], state: State_contra, steps: Sequence[int]
    ) -> None:
        """Flush off-grid quantities for systems retiring from an optimizer batch."""
        if self.batch is not None:
            marked = self.batch.completed_steps
            completed = [marked[idx] for idx in indices]
        elif self.plan.filenames:
            completed = [self.files[self._indices[idx]].completed_step for idx in indices]
        else:
            completed = [None] * len(indices)
        # others resumed at the step limit, without taking a step
        moved = [
            pos
            for pos, (last, step) in enumerate(zip(completed, steps, strict=True))
            if last != step
        ]
        if not moved:
            return
        if len(moved) < len(indices):
            state = state[moved]
            indices, steps = ([given[pos] for pos in moved] for given in (indices, steps))
        self._record(state, steps, indices, None, final=True, retiring=True)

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
            if len(self.plan.filenames) == 1 < state.n_systems and not self._n_shared:
                raise ValueError(
                    "Open the plan with n_systems to write several systems to one file"
                )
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
        return self._record(state, steps, indices, model_outputs, final=final)

    def _record(
        self,
        state: State_contra,
        steps: Sequence[int],
        indices: Sequence[int],
        model_outputs: Mapping[str, torch.Tensor] | None,
        *,
        final: bool,
        retiring: bool = False,
    ) -> list[_Values]:
        sampled, frame = self._sample(
            state, steps, model_outputs, final=final, retiring=retiring
        )
        split = _splitter(state)
        values: list[_Values] = [{} for _ in steps]
        for name, sample in sampled.items():
            parts = split(sample.value, sample.scope)
            for idx in sample.systems:
                values[idx][name] = parts[idx]
            if self._keep:
                parts = split(sample.value.detach().cpu(), sample.scope)
                kept = {indices[idx]: (steps[idx], parts[idx]) for idx in sample.systems}
                self._append(name, kept)

        # Only write once all quantities of the batch are valid.
        if self.batch is not None:
            _write_batch(state, self.batch, indices, steps, sampled, frame, final=final)
        elif self.plan.filenames:
            files = [self.files[self._indices[idx]] for idx in indices]
            _write(state, files, steps, values, frame, final=final)
        return values

    def _sample(
        self,
        state: State_contra,
        steps: Sequence[int],
        model_outputs: Mapping[str, torch.Tensor] | None,
        *,
        final: bool,
        retiring: bool,
    ) -> tuple[dict[str, _Sampled], tuple[_FrameOptions, list[int]] | None]:
        """Evaluate the due quantities, and find the systems whose frames are due."""
        sampled: dict[str, _Sampled] = {}
        frame = None
        for schedule in self.plan.schedules:
            on_grid = [idx for idx, step in enumerate(steps) if schedule.due(step)]
            due = [*range(len(steps))] if final and schedule.include_final else on_grid
            if retiring:  # they already ran their regular schedules at this step
                due, on_grid = sorted({*due} - {*on_grid}), []
            if schedule.frame_options is not None and due:
                frame = schedule.frame_options, due
            for qty in schedule.quantities:
                # stateful quantities need equal spacing, so never sample off the grid
                systems = on_grid if qty.stateful else due
                if systems:
                    if isinstance(qty.source, str) and model_outputs is None:
                        model_outputs = state.model_outputs
                    # copied, as other quantities may reuse its buffer
                    value = qty(state, model_outputs=model_outputs).clone()
                    sampled[qty.name] = _Sampled(value, systems, qty.scope)
        return sampled, frame

    def _append(self, name: str, samples: dict[int, tuple[int, torch.Tensor]]) -> None:
        """Keep a copy of a quantity's sample for each given original system index."""
        for index, (step, value) in samples.items():
            steps, values = self.samples.setdefault(index, {}).setdefault(name, ([], []))
            if values and values[0].shape != value.shape:
                raise ValueError(
                    f"Quantity {name!r} changed shape from {tuple(values[0].shape)} to "
                    f"{tuple(value.shape)}"
                )
            steps.append(step)
            # copied, as a view would keep the values of systems that aren't due
            values.append(value.clone())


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
    for file, step, sample in zip(files, steps, values, strict=True):
        if sample:
            file.write_arrays(sample, step)
    # the frame last, so that a killed run shows as samples after a file's last frame
    if frame is not None:
        options, indices = frame
        systems = state.split()
        for idx in indices:
            files[idx].write_state(systems[idx], steps[idx], **asdict(options))
    if final:
        for file, step in zip(files, steps, strict=True):
            file.mark_completed(step)


def _write_batch(
    state: SimState,
    batch: BatchTrajectory,
    systems: Sequence[int],
    steps: Sequence[int],
    sampled: dict[str, _Sampled],
    frame: tuple[_FrameOptions, list[int]] | None,
    *,
    final: bool,
) -> None:
    """Write the due rows of all systems together."""
    at, of = np.asarray(steps), np.asarray(systems)
    samples = []
    for name, (value, due, scope) in sampled.items():
        n_rows = np.ones(len(at), dtype=int)
        if scope == "atom":
            n_rows = state.n_atoms_per_system.numpy(force=True)
        is_due = np.isin(np.arange(len(at)), due)
        entries = batch._new_entries(of[is_due], at[is_due], n_rows[is_due])  # noqa: SLF001
        samples.append((name, _to_numpy(value)[np.repeat(is_due, n_rows)], entries))
    if frame is not None:
        options, due = frame
        frames = state if len(due) == len(at) else state[due]
        samples += batch._frame(frames, at[due], of[due], **asdict(options))  # noqa: SLF001
    # the frame last, so that a killed run shows as samples after a system's last frame
    batch._write(samples)  # noqa: SLF001
    if final:
        batch.mark_completed(steps, systems)
        batch.flush()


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
