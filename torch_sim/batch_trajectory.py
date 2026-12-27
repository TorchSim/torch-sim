"""One HDF5 file for the trajectories of many systems."""

import contextlib
import functools
import glob
import itertools
import operator
import os
import secrets
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import h5py
import numpy as np
import torch

from torch_sim.h5md import _chunks
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory, _ArrayFile, _new_file, _to_numpy


if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike

_STATIC = ("cell", "masses", "atomic_numbers", "pbc")  # unless they vary
_KEEP_ALL = np.iinfo(np.int64).max
_copy_numbers = itertools.count()


class Series(NamedTuple):
    """Samples of one quantity for one system, on the CPU."""

    steps: torch.Tensor  # (n_samples,)
    values: torch.Tensor  # (n_samples, ...), as TorchSimTrajectory.get_array returns


class _InMemoryTrajectory(TorchSimTrajectory):
    """A trajectory without a file."""

    _file_options = {"driver": "core", "backing_store": False}  # noqa: RUF012


@dataclass
class _Written:
    """What a file holds of each system, which decides what may follow."""

    completed: np.ndarray  # last step explicitly marked complete, -1 for none
    arrays: dict[str, tuple[tuple[int, ...], np.dtype]]  # shape and dtype of a row
    # name -> last step, number of samples and rows per sample, each per system
    samples: dict[str, np.ndarray] = field(default_factory=dict)
    # name -> system -> its only sample, of arrays that may be static
    static: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)

    def of(self, name: str) -> np.ndarray:
        """Last step, number of samples and rows per sample [3, n_systems]."""
        empty = np.zeros((3, len(self.completed)), dtype=np.int64)
        return self.samples.setdefault(name, empty)

    def add(self, name: str, entries: np.ndarray, values: np.ndarray) -> None:
        """Count new samples, given their index entries [n_samples, 3] and rows."""
        systems, steps, n_rows = entries.T
        last, counts, rows = self.of(name)
        last[systems], rows[systems] = steps, n_rows
        counts[systems] += 1
        if name in _STATIC and (counts[systems] == 1).any():
            samples = np.split(values, np.cumsum(n_rows)[:-1])
            for system, sample in zip(systems.tolist(), samples, strict=True):
                # copied, as the next step may overwrite the state in place
                self.static.setdefault(name, {}).setdefault(system, sample.copy())


class BatchTrajectory(_ArrayFile):
    """Trajectories of many systems in one file, which is much faster to write.

    Recordings with one filename for several systems write such files. Samples of all
    systems are written together, in any order and at steps of their own. A row of an
    array is an atom, a system or a cell vector. Each sample of a system has an entry in
    ``/samples/<name>`` with its system, or -1 once removed, step and number of rows.

    Example::

        with BatchTrajectory("all.h5") as batch:
            steps, energies = batch.get_series("potential_energy")[3]
            trajectory = batch[3]  # a TorchSimTrajectory of system 3, in memory
            atoms = trajectory.get_atoms(-1)
            batch.export_system(3, "system_3.h5")  # to a file of its own
    """

    _index_group = "samples"
    _index_shape = (3,)
    _compressed_groups = ("data",)  # as entries are overwritten in place
    _title = "TorchSim Batch Trajectory"
    _hint = "holds a single system, open it with TorchSimTrajectory"
    _max_chunk_frames = 16_384  # rows, of which each sample has many

    def __init__(
        self,
        filename: str | Path,
        *,
        mode: Literal["w", "a", "r"] = "r",
        n_systems: int | None = None,
        compress_data: bool = True,
        coerce_to_float32: bool = True,
        coerce_to_int32: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Open or create the file.

        Args:
            filename (str | Path): Path to the HDF5 file
            mode ("w" | "a" | "r"): As in ``TorchSimTrajectory``
            n_systems (int, optional): Number of systems. Required for new files, others
                must hold as many.
            compress_data (bool): As in ``TorchSimTrajectory``
            coerce_to_float32 (bool): As in ``TorchSimTrajectory``
            coerce_to_int32 (bool): As in ``TorchSimTrajectory``
            metadata (dict[str, Any], optional): As in ``TorchSimTrajectory``

        Raises:
            ValueError: If the file holds a single system or another number of systems,
                or is opened for reading although a run on several devices was killed
                before it joined their samples, which mode "a" does
        """
        self._read_entries: dict[str, np.ndarray] = {}
        creates = mode == "w" or (mode == "a" and not os.path.isfile(filename))
        if creates and n_systems is None:  # before it overwrites a file
            raise ValueError("A new file needs n_systems")
        self._n_systems = n_systems
        replaced: list[str] = []
        if mode == "w" and os.path.isfile(filename):
            # any file may be overwritten, also a damaged one or one of another kind
            with contextlib.suppress(OSError, KeyError), h5py.File(filename) as file:
                replaced = _parts(_part_prefix(file))
        super().__init__(
            filename,
            mode=mode,
            compress_data=compress_data,
            coerce_to_float32=coerce_to_float32,
            coerce_to_int32=coerce_to_int32,
            metadata=metadata,
        )
        try:
            self._prepare(mode)
        except BaseException:
            self.close()
            raise
        for part in replaced:
            os.remove(part)

    def _prepare(self, mode: Literal["w", "a", "r"]) -> None:
        """Check the number of systems, and join what models' processes wrote."""
        if self._n_systems not in {None, len(self)}:
            raise ValueError(
                f"{self.filename} holds {len(self)} systems, expected {self._n_systems}"
            )
        parts = _parts(_part_prefix(self._file))
        if mode == "r" and parts:
            raise ValueError(
                f"{self.filename} misses the samples in {parts}, of a run that is still "
                "going or was killed. In the latter case open the file with mode='a' once"
            )
        if mode == "a":
            self._drop_loose_rows()
        for part in parts:
            try:
                self._join(part)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                raise ValueError(
                    f"Can't join {part} to {self.filename}, which keeps its samples. "
                    "Rename the part to go on without it. It is a file like this one"
                ) from error
            os.remove(part)

    def _initialize_header(self, metadata_attrs: dict[str, Any]) -> None:
        """Also create the completed steps of all systems, and a name for the parts."""
        if self._n_systems is None:
            raise ValueError("A new file needs n_systems")
        super()._initialize_header(metadata_attrs)
        self._file["header"]["completed_steps"] = np.full(self._n_systems, -1)
        self._file["header"].attrs["recording"] = secrets.token_hex(8)

    def __len__(self) -> int:
        """Number of systems, also of those without samples."""
        return len(self._dataset("header/completed_steps"))

    def __getitem__(self, system: int) -> TorchSimTrajectory:
        """A copy in memory of one system's trajectory."""
        return next(self._copies([operator.index(system)]))

    def __iter__(self) -> Iterator[TorchSimTrajectory]:
        """Read the file once per 100 systems.

        Yields:
            TorchSimTrajectory: A copy in memory of each system's trajectory
        """
        for systems in itertools.batched(range(len(self)), 100):
            yield from self._copies(systems)

    def _copies(self, systems: Sequence[int]) -> Iterator[TorchSimTrajectory]:
        """Read the file once for some systems.

        Yields:
            TorchSimTrajectory: A copy in memory of each system's trajectory
        """
        arrays = {name: self.get_series(name, systems) for name in self.array_registry}
        for idx, system in enumerate(systems):
            trajectory = _InMemoryTrajectory(
                # HDF5 can't open two files of the same name, also in memory
                f"{self.filename}[{system}]-{next(_copy_numbers)}",
                mode="w",
                compress_data=False,
                coerce_to_float32=False,
            )
            self._fill(trajectory, system, {name: arrays[name][idx] for name in arrays})
            yield trajectory

    def export_system(self, system: int, filename: str | Path) -> None:
        """Write one system's trajectory to a ``TorchSimTrajectory`` file.

        Raises:
            FileExistsError: If the file exists
        """
        arrays = {
            name: self.get_series(name, [system])[0] for name in self.array_registry
        }
        with (
            _new_file(filename),
            TorchSimTrajectory(filename, mode="a", coerce_to_float32=False) as trajectory,
        ):
            self._fill(trajectory, system, arrays)

    def _fill(
        self, trajectory: TorchSimTrajectory, system: int, arrays: dict[str, Series]
    ) -> None:
        """Write the samples of one system to an empty trajectory."""
        trajectory._file["metadata"].attrs.update(self._file["metadata"].attrs)  # noqa: SLF001
        for name, (steps, values) in arrays.items():
            if name == "pbc" and values.shape == (1, 3):
                trajectory.write_global_array(name, values[0])
            elif len(steps):
                trajectory.write_arrays({name: values}, steps.tolist())
        if (completed := self.completed_steps[system]) is not None:
            trajectory.mark_completed(completed)

    def get_series(self, name: str, systems: Sequence[int] | None = None) -> list[Series]:
        """The steps and values of an array for each system, in one pass over the file.

        Args:
            name (str): Name of the array
            systems (Sequence[int], optional): The systems to read, by default all

        Returns:
            list[Series]: One per system, with values of shape [n_samples, n_rows, ...],
                where a system has one row for a quantity per system and one row per atom
                for a quantity per atom
        """
        owners, _, n_rows = self._entries(name).T
        chosen = range(len(self))
        if systems is not None:
            chosen = [chosen[system] for system in systems]  # raises for others
        wanted = np.isin(owners, chosen)
        row_shape, dtype = self.array_registry[name]
        data = self._dataset(f"/data/{name}")
        wanted_rows = np.zeros(len(data), dtype=bool)
        wanted_rows[: n_rows.sum()] = np.repeat(wanted, n_rows)
        parts = [data[:0]]
        parts += [
            data[part][wanted_rows[part]]
            for part in _chunks(data)
            if wanted_rows[part].any()
        ]
        # sort by system
        entries = self._entries(name)[wanted]
        rows = np.concatenate(parts).astype(dtype, copy=False)
        rows = rows[np.argsort(np.repeat(entries[:, 0], entries[:, 2]), kind="stable")]
        owners, steps, n_rows = entries[np.argsort(entries[:, 0], kind="stable")].T
        ends = np.concatenate([[0], np.cumsum(n_rows)])
        series = []
        for system in chosen:
            first, stop = np.searchsorted(owners, [system, system + 1])
            shape = (stop - first, n_rows[first] if stop > first else 0, *row_shape)
            series.append(
                Series(
                    torch.from_numpy(steps[first:stop].astype(np.int64)),
                    torch.from_numpy(rows[ends[first] : ends[stop]].reshape(shape)),
                )
            )
        return series

    def _entries(self, name: str) -> np.ndarray:
        """System, step and number of rows of each sample [n_samples, 3], as on file."""
        if name not in self.array_registry:
            raise ValueError(f"Array {name} not found in registry")
        data = self._dataset(f"/samples/{name}")
        entries = self._read_entries.get(name)
        if entries is None or len(entries) != len(data):  # which later writes extend
            entries = self._read_entries[name] = data[:]
        return entries

    @functools.cached_property
    def _written(self) -> _Written:
        """What the file holds, kept up to date by later writes."""
        completed = self._dataset("header/completed_steps")[:]
        written = _Written(completed, self.array_registry)
        for name in self.array_registry:
            entries = self._entries(name)
            systems, steps, n_rows = entries[entries[:, 0] >= 0].T
            last, counts, rows = written.of(name)
            last[systems], rows[systems] = steps, n_rows  # the last of repeated systems
            counts += np.bincount(systems, minlength=len(counts))
            if name in _STATIC and len(once := np.flatnonzero(counts == 1).tolist()):
                samples = [values[0].numpy() for _, values in self.get_series(name, once)]
                written.static[name] = dict(zip(once, samples, strict=True))
        return written

    @property
    def completed_steps(self) -> list[int | None]:
        """Last step of each system explicitly marked complete."""
        return [step if step >= 0 else None for step in self._written.completed.tolist()]

    def last_steps_of(self, name: str) -> list[int | None]:
        """Last recorded step of an array for each system, None without samples."""
        last, counts, _ = self._written.of(name).tolist()
        return [step if count else None for step, count in zip(last, counts, strict=True)]

    @property
    def interrupted_steps(self) -> list[int | None]:
        """Step of the last frame of each system with samples after it, else None.

        It is -1 for systems with samples but no frame, if others have some. Their run was
        interrupted, unless it was marked complete. It can only continue from that frame,
        after a call of ``truncate_to_step`` with these steps.
        """
        if "positions" not in self.array_registry:
            return [None] * len(self)
        written = zip(
            self.last_steps_of("positions"),
            self.last_written_steps,
            self.completed_steps,
            strict=True,
        )
        return [
            None if last in {frame, completed} else -1 if frame is None else frame
            for frame, last, completed in written
        ]

    @property
    def last_written_steps(self) -> list[int | None]:
        """Latest sample or completed step of each system, None without any."""
        steps = [self.completed_steps, *map(self.last_steps_of, self.array_registry)]
        return [
            max((step for step in system if step is not None), default=None)
            for system in zip(*steps, strict=True)
        ]

    def mark_completed(self, steps: Sequence[int], systems: Sequence[int]) -> None:
        """Save the resume points of systems, as ``TorchSimTrajectory`` does."""
        systems, steps, _ = self._new_entries(systems, steps).T
        self._written.completed[systems] = steps
        self._dataset("header/completed_steps")[:] = self._written.completed

    def write_arrays(
        self,
        data: "Mapping[str, np.ndarray | torch.Tensor]",
        steps: Sequence[int],
        systems: Sequence[int],
        *,
        n_rows: Sequence[int] | int = 1,
    ) -> None:
        """Append one sample of each array for several systems.

        Args:
            data (Mapping[str, np.ndarray | torch.Tensor]): Map of array names to the
                rows of all systems [sum(n_rows), ...], one system after the other
            steps (Sequence[int]): Step of each system, after its last one
            systems (Sequence[int]): Index of each system in the file, without repeats
            n_rows (Sequence[int] | int): Number of rows of each system, such as its
                number of atoms, which can't change

        Raises:
            ValueError: If shapes, dtypes or numbers of rows don't match earlier samples,
                or steps don't increase
        """
        entries = self._new_entries(systems, steps, n_rows)
        self._write([(name, _to_numpy(rows), entries) for name, rows in data.items()])

    def _new_entries(
        self,
        systems: "ArrayLike",
        steps: "ArrayLike",
        n_rows: "ArrayLike" = 1,
    ) -> np.ndarray:
        """Index entries [n_systems, 3] for a sample of each system."""
        entries = np.stack(np.broadcast_arrays(systems, steps, n_rows), axis=1)
        known = np.isin(entries[:, 0], range(len(self))).all()
        if not known or not 0 < len(entries) == len(np.unique(entries[:, 0])):
            raise ValueError(f"{systems=} must be different ones of {len(self)}")
        if (entries[:, 1:] < [0, 1]).any():
            raise ValueError(f"Expected {steps=} from 0 and {n_rows=} from 1")
        return entries

    def _write(self, samples: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
        """Append the rows and index entries of arrays, once all of them are valid."""
        for name, values, entries in samples:
            if len(values) != entries[:, 2].sum():
                raise ValueError(
                    f"Array {name} has {len(values)} rows, expected {entries[:, 2].sum()}"
                )
            last, counts, rows = self._written.of(name)[:, entries[:, 0]]
            for wrong, what in (
                (entries[:, 1] <= last, "a step that isn't after its last one"),
                (entries[:, 2] != rows, "another number of rows than before"),
            ):
                if (wrong := wrong & (counts > 0)).any():
                    system = entries[wrong.argmax(), 0]
                    raise ValueError(f"Array {name} of system {system} has {what}")
            self._validate_array(name, values, entries)
        for name, values, _ in samples:  # all first, as a frame is missing without them
            self._initialize_array(name, values)
        for name, values, entries in samples:
            self._serialize_array(name, values, entries)
            self._written.add(name, entries, values)

    def write_state(
        self,
        state: SimState,
        steps: Sequence[int],
        systems: Sequence[int],
        *,
        variable_cell: bool = True,
        variable_masses: bool = False,
        variable_atomic_numbers: bool = False,
    ) -> None:
        """Append one frame for each system of a batched state.

        Args:
            state (SimState): The systems
            steps (Sequence[int]): Step of each system
            systems (Sequence[int]): Index of each system in the file
            variable_cell (bool): Whether cells vary between frames. Arrays that don't are
                saved with a system's first frame only, which later ones must match.
            variable_masses (bool): Whether masses vary between frames
            variable_atomic_numbers (bool): Whether atomic numbers vary between frames

        Raises:
            ValueError: If a static array differs from the system's first frame, or was
                saved as variable, or the reverse
        """
        self._write(
            self._frame(
                state,
                steps,
                systems,
                variable_cell=variable_cell,
                variable_masses=variable_masses,
                variable_atomic_numbers=variable_atomic_numbers,
            )
        )

    def _frame(
        self,
        state: SimState,
        steps: "ArrayLike",
        systems: "ArrayLike",
        *,
        variable_cell: bool,
        variable_masses: bool,
        variable_atomic_numbers: bool,
    ) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """The samples to write for a frame, with static arrays of new systems only."""
        n_atoms = state.n_atoms_per_system.numpy(force=True)
        frame = self._new_entries(systems, steps, n_atoms)
        n_frames = self._written.of("positions")[1, frame[:, 0]]
        samples = []
        for name, value, n_rows, variable in (
            ("cell", state.cell.reshape(-1, 3), 3, variable_cell),
            ("masses", state.masses, n_atoms, variable_masses),
            ("atomic_numbers", state.atomic_numbers, n_atoms, variable_atomic_numbers),
            ("pbc", state.pbc.reshape(-1), 3, False),
            # last, so that a frame only counts once all of it is on file
            ("positions", state.positions, n_atoms, True),
        ):
            values, entries = _to_numpy(value), frame.copy()
            entries[:, 2] = n_rows
            stored = self._written.of(name)[1, frame[:, 0]]
            # samples are paired by index, so an array can't start or stop varying
            if (stored != n_frames if variable else stored > 1).any():
                raise ValueError(
                    f"Cannot write {name} as {'variable' if variable else 'static'} "
                    f"after frames that stored it otherwise. Keep variable_{name} as it "
                    "was or write to a new file."
                )
            if not variable:
                entries[:, 1] = 0
                is_new = stored == 0
                of_new = np.repeat(is_new, entries[:, 2])
                if not is_new.all():
                    first = self._written.static[name]
                    known = [first[system] for system in entries[~is_new, 0].tolist()]
                    self._check_same(name, values[~of_new], np.concatenate(known))
                values, entries = values[of_new], entries[is_new]
            if len(entries):
                samples.append((name, values, entries))
        return samples

    def truncate_to_step(self, step: int | Sequence[int | None]) -> None:
        """Irreversibly remove all samples after a step.

        This only marks them as removed, so the file doesn't get smaller.

        Args:
            step (int | Sequence[int | None]): Last step to keep, of all systems or of
                each, where None keeps all samples and -1 none. ``interrupted_steps``
                lets runs resume that were killed between frames.

        Raises:
            ValueError: If a system has no samples, or none at or after the step
        """
        limits = step if isinstance(step, Sequence) else [step] * len(self)
        cut = np.full(len(self), _KEEP_ALL)
        for system, (limit, last) in enumerate(
            zip(limits, self.last_written_steps, strict=True)
        ):
            if limit is None:
                continue
            if last is None or not -1 <= limit <= last:
                raise ValueError(f"Cannot truncate system {system} to {limit}, {last=}")
            if limit < last:
                cut[system] = limit
        for name in self.array_registry:
            systems, steps, _ = self._entries(name).T
            removed = steps > cut[systems]
            if removed.any():
                index = self._dataset(f"/samples/{name}")
                index[:, 0] = np.where(removed, -1, systems)
        self._read_entries.clear()
        completed = self._written.completed
        del self._written
        for system, frame in enumerate(self.last_steps_of("positions")):
            if completed[system] >= 0 and cut[system] < _KEEP_ALL:
                # without a frame there, a run can't continue from the cut
                completed[system] = cut[system] if frame in {None, cut[system]} else -1
        self._written.completed[:] = completed
        self._dataset("header/completed_steps")[:] = completed
        self.flush()

    def _continue_from(self, written: _Written) -> None:
        """Take over what another file with these systems holds, without its samples."""
        self._written = written
        for name in written.arrays.keys() - self.array_registry.keys():
            self._create_array(name, *written.arrays[name])
        self._read_entries.clear()  # as a long run's index is large
        self.flush()  # so that a process killed before its first sample leaves a file

    def _extend(self, node: h5py.Dataset, values: np.ndarray) -> None:
        """Append rows, so that a killed process leaves the file readable.

        HDF5 moves the last compressed chunk when it grows, and may reuse its old place
        for the next one before the file points to the new place, unless it is flushed in
        between. Index entries follow the rows they are for, which only then count.
        """
        room = -len(node) % node.chunks[0]
        for part in (values[:room], values[room:]):
            if len(part):
                super()._extend(node, part)
                self.flush()

    def _drop_loose_rows(self) -> None:
        """Remove rows without an index entry, which an interrupted write leaves."""
        for name in self.array_registry:
            n_rows, data = self._entries(name)[:, 2].sum(), self._dataset(f"/data/{name}")
            if len(data) > n_rows:
                data.resize(n_rows, axis=0)
                self.flush()  # before other arrays use the freed space

    def _join(self, part: str) -> None:
        """Append the samples a model's process wrote to a file of its own."""
        with BatchTrajectory(part, n_systems=len(self)) as other:
            for name, array in other.array_registry.items():
                if self.array_registry.get(name, array) != array:
                    raise ValueError(
                        f"Array {name} has rows of {array}, others "
                        f"{self.array_registry[name]}"
                    )
                data = other._dataset(f"/data/{name}")
                for rows in _chunks(data):
                    data[rows]  # fails if damaged, before anything is joined
            for name, array in other.array_registry.items():
                self.array_registry[name] = array
                for group in ("samples", "data"):  # as in _create_array
                    if name not in self._file[group]:  # compressed alike, or not
                        node = other._file[group][name]
                        self._file[group].create_dataset_like(
                            name, node, shape=(0, *node.shape[1:])
                        )
                entries, data = other._entries(name), other._dataset(f"/data/{name}")
                # skip samples that were joined before that was interrupted
                last, counts, _ = self._written.of(name)[:, entries[:, 0]]
                joined = (entries[:, 0] >= 0) & (counts > 0) & (entries[:, 1] <= last)
                n_joined = np.flatnonzero(joined).max(initial=-1) + 1
                start = entries[:n_joined, 2].sum()
                stop = entries[:, 2].sum()
                for rows in _chunks(data):
                    values = data[max(start, rows.start) : min(stop, rows.stop)]
                    self._extend(self._dataset(f"/data/{name}"), values)
                self._extend(self._dataset(f"/samples/{name}"), entries[n_joined:])
            completed = self._dataset("header/completed_steps")
            completed[:] = np.maximum(completed[:], other._written.completed)
        self.__dict__.pop("_written", None)  # is read again, with the new samples
        self.flush()


def _part_prefix(file: h5py.File) -> str:
    """How the parts of a batch file are named, up to the id of the process.

    The name holds the random id of the recording, so that no other file is a part.
    """
    return f"{file.filename}.part-{file['header'].attrs['recording']}-"


def _parts(prefix: str) -> list[str]:
    """Files with samples of a batch trajectory that a model's process wrote."""
    parts = glob.glob(f"{glob.escape(prefix)}*")
    return sorted(part for part in parts if part.rpartition("-")[2].isdigit())


def _is_batch_file(filename: str | Path) -> bool:
    """Whether a trajectory file holds several systems."""
    with h5py.File(filename) as file:
        return BatchTrajectory._index_group in file  # noqa: SLF001
