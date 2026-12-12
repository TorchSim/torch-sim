"""Trajectory format and reporting.

This module provides classes for reading and writing trajectory data in HDF5 format.
The core classes (TorchSimTrajectory and TrajectoryReporter) allow efficient storage
and retrieval of atomic positions, forces, energies, and other properties from
molecular dynamics simulations.

The TorchSimTrajectory does not aim to be a new trajectory standard, but rather
a simple interface for storing and retrieving trajectory data from HDF5 files.
It aims to support arbitrary arrays from the user in a natural way, allowing
it to be seamlessly extended to whatever attributes are important to the user.

Example:
    Reading and writing a trajectory file::

        # Writing to multiple trajectory files with a reporter
        reporter = TrajectoryReporter(["traj1.hdf5", "traj2.hdf5"], state_frequency=100)
        reporter.report(state, step=0, model=model)

        # Reading the file with a TorchSimTrajectory
        with TorchSimTrajectory("simulation.hdf5", mode="r") as traj:
            state = traj.get_state(frame=0)

Notes:
    This module uses h5py (HDF5) for efficient I/O operations and supports
    compression to reduce file sizes. It can interoperate with ASE and pymatgen
    for visualization and analysis.
"""

import inspect
import json
import logging
import math
import os
import pathlib
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Self

import h5py
import numpy as np
import torch

from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ase import Atoms
    from ase.io.trajectory import TrajectoryReader

_DTYPE_NAMES = ("float32", "float64", "int32", "int64", "bool")
# numpy and torch dtypes, and bool, mapped to the numpy dtype they are stored as
_DATA_TYPE_MAP: dict[Any, np.dtype[Any]] = {
    **{np.dtype(name): np.dtype(name) for name in _DTYPE_NAMES},
    **{getattr(torch, name): np.dtype(name) for name in _DTYPE_NAMES},
    bool: np.dtype("bool"),
}
_PYTABLES_SYSTEM_ATTRS = frozenset({"CLASS", "FILTERS", "TITLE", "VERSION"})
_TARGET_CHUNK_BYTES = 65_536
_MAX_CHUNK_FRAMES = 1024


def _dataset_dtype(node: h5py.Dataset) -> np.dtype[Any]:
    """Logical numpy dtype of a dataset: PyTables stores bools as 1-byte BITFIELDs."""
    if isinstance(node.id.get_type(), h5py.h5t.TypeBitfieldID):
        return np.dtype("bool")
    return np.dtype(node.dtype.name)  # native byte order, as written


def _to_json(obj: Any) -> Any:
    """Convert numpy and torch values for ``json.dumps``, rejecting anything else."""
    if isinstance(obj, (np.ndarray, np.generic, torch.Tensor)):
        return obj.tolist()
    raise TypeError(f"Metadata value {obj!r} is not JSON serializable")


def _encode_metadata(value: Any) -> str | np.bytes_:
    """Store str as a UTF-8 string and anything else as JSON in an ASCII string."""
    return (
        value
        if type(value) is str  # h5py rejects str subclasses like np.str_ and enums
        else np.bytes_(json.dumps(value, default=_to_json))
    )


def _read_attr(attrs: h5py.AttributeManager, name: str, *, pytables: bool) -> Any:
    """Read a metadata attribute, never unpickling legacy PyTables values.

    ASCII strings hold JSON in files written by h5py. PyTables writes str as UTF-8
    strings, bytes and pickled objects as ASCII strings (returned as raw bytes),
    empty strings without a dataspace and bools as BITFIELDs.
    """
    value, attr_type = attrs[name], attrs.get_id(name).get_type()
    if isinstance(attr_type, h5py.h5t.TypeStringID):
        if isinstance(value, h5py.Empty):
            return ""
        if isinstance(value, bytes):
            if attr_type.get_cset() == h5py.h5t.CSET_UTF8:
                return value.decode()
            return bytes(value) if pytables else json.loads(value)
    if isinstance(attr_type, h5py.h5t.TypeBitfieldID):
        return value.astype(bool)
    return value


def _chunk_shape(frame_shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """Choose a frame-aligned chunk shape targeting ~64 KiB, capped at 1024 frames."""
    frame_bytes = math.prod(frame_shape) * itemsize
    chunk_frames = min(_MAX_CHUNK_FRAMES, max(1, _TARGET_CHUNK_BYTES // frame_bytes))
    return (chunk_frames, *frame_shape)


def _holds_step(trajectory: "TorchSimTrajectory", name: str, step: int) -> bool:
    """Whether a trajectory already holds array ``name`` at or beyond ``step``."""
    return (last := trajectory.last_step_of(name)) is not None and last >= step


def _with_model_arg(prop_fn: Callable) -> Callable:
    """Let a property calculator that only takes the state also accept the model."""
    if len(inspect.signature(prop_fn).parameters) == 1:
        return lambda state, _model=None: prop_fn(state)
    return prop_fn


def _property_splitter(
    state: SimState,
) -> Callable[[str, torch.Tensor], Sequence[torch.Tensor]]:
    """Fetch atom counts from the device at most once per batch of properties."""
    counts = None

    def split(name: str, result: torch.Tensor) -> Sequence[torch.Tensor]:
        nonlocal counts
        if result.ndim == 0:
            result = result.unsqueeze(0)
        if state.n_systems == 1:
            return [result]
        if result.shape[0] == state.n_systems:
            return result.split(1)
        if result.shape[0] == state.n_atoms:
            if counts is None:
                counts = state.n_atoms_per_system.tolist()
            return torch.split(result, counts)
        raise ValueError(
            f"Property {name!r} has shape {tuple(result.shape)} for a batch of "
            f"{state.n_systems} systems and {state.n_atoms} atoms. Properties must "
            "have one row per system or per atom."
        )

    return split


class TrajectoryReporter:
    """Trajectory reporter for saving simulation data at specified intervals.

    This class manages writing multiple trajectory files simultaneously.
    It handles periodic saving of full system states and custom property calculations.

    Attributes:
        state_frequency (int): How often to save full states (in simulation steps)
        prop_calculators (dict): Map of frequencies to property calculators.
            A value of ``None`` marks a direct model output.
        state_kwargs (dict): Additional arguments for state writing
        metadata (dict): Metadata to save in trajectory files
        trajectories (list): TorchSimTrajectory instances
        filenames (list): Trajectory file paths
        array_registry (dict): Map of array names to (shape, dtype) tuples

    Example::

        reporter = TrajectoryReporter(
            ["system1.h5", "system2.h5"],
            state_frequency=100,
            model_properties={10: ["energy", "stress"]},
        )
        for step in range(1000):
            state = step_fn(state)  # run a simulation step
            reporter.report(state, step, model)
        reporter.close()
    """

    state_frequency: int
    trajectory_kwargs: dict[str, Any]
    prop_calculators: dict[int, dict[str, Callable | None]]
    state_kwargs: dict[str, Any]
    metadata: dict[str, Any] | None
    trajectories: list["TorchSimTrajectory"]

    def __init__(
        self,
        filenames: str | pathlib.Path | Sequence[str | pathlib.Path] | None,
        state_frequency: int = 100,
        *,
        prop_calculators: Mapping[int, Mapping[str, Callable]] | None = None,
        model_properties: Mapping[int, Sequence[str]] | None = None,
        state_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        trajectory_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a TrajectoryReporter.

        Args:
            filenames (str | pathlib.Path | list[str | pathlib.Path]): Path(s) to
                save trajectory file(s). If None, the reporter will not save any
                trajectories but `TrajectoryReporter.report` can still
                be used to compute properties directly.
            state_frequency (int): How often to save state (in steps)
            prop_calculators (dict[int, dict[str, Callable]], optional): Map of
                frequencies to property calculators where each calculator is a
                function that takes a state and optionally a model and returns a tensor.
                Calculators receive the whole batched state once per report and must
                return one row per system (leading dim ``n_systems``) or per atom
                (leading dim ``n_atoms``), which are split across the systems. Any
                shape is accepted for a single system. Results are split by their
                leading dim alone, so a whole-batch vector whose length happens to equal
                ``n_systems`` (e.g. a batch-COM of shape ``(3,)`` for 3 systems) is
                split per system. If ``n_atoms == n_systems`` (only single-atom
                systems), per-atom and per-system rows coincide.
                Defaults to None.
            model_properties (Mapping[int, Sequence[str]], optional): Model output
                names by reporting frequency, e.g. ``{10: ["stress", "energies"]}``.
                Uses the predictions from the current step, including raw forces
                before constraint projection. The model must provide each requested
                tensor. This does not trigger a new model evaluation. Names must be
                distinct from calculated properties and saved state arrays.
            state_kwargs (dict, optional): Additional arguments for state writing.
                Passed to the `TorchSimTrajectory.write_state` method. These can be
                set to save the velocities and forces or to allow variable masses,
                and atomic numbers across the trajectory.
            metadata (dict[str, Any], optional): Metadata to save in trajectory file,
                see ``TorchSimTrajectory``.
            trajectory_kwargs (dict, optional): Additional arguments for trajectory
                initialization. Passed to the `TorchSimTrajectory.__init__` method.

        Raises:
            ValueError: If filenames are not unique
        """
        self.state_frequency = state_frequency
        # default is to force overwrite
        self.trajectory_kwargs = {"mode": "w", **(trajectory_kwargs or {})}
        self.prop_calculators = {
            frequency: {name: _with_model_arg(fn) for name, fn in calculators.items()}
            for frequency, calculators in (prop_calculators or {}).items()
        }
        self.state_kwargs = dict(state_kwargs or {})
        if model_properties:
            self._add_model_properties(model_properties)
        self.metadata = metadata

        self.trajectories = []
        if filenames is not None:
            # Unlike reopen_trajectories, a "w" mode starts the files fresh
            self._open_trajectories(filenames, self.trajectory_kwargs["mode"])

    def _add_model_properties(
        self, model_properties: Mapping[int, Sequence[str]]
    ) -> None:
        """Schedule model outputs, rejecting duplicate writes before opening files."""
        names = {name for props in self.prop_calculators.values() for name in props}
        if self.state_frequency:
            names.update({"positions", "cell", "masses", "atomic_numbers", "pbc"})
            for name in ("forces", "velocities"):
                if self.state_kwargs.get(f"save_{name}"):
                    names.add(name)
        for frequency, keys in model_properties.items():
            if not isinstance(frequency, int) or frequency < 0:
                raise ValueError("Model property frequency must be an integer >= 0")
            if isinstance(keys, str):
                raise TypeError("Pass a list or tuple of model property names")
            for name in keys:
                if not isinstance(name, str) or not name or "/" in name:
                    raise ValueError(f"Invalid model property name {name!r}")
                if name in names:
                    raise ValueError(f"Property {name!r} is already scheduled")
                names.add(name)
                self.prop_calculators.setdefault(frequency, {})[name] = None

    @property
    def filenames(self) -> list[str] | None:
        """The list of trajectory filenames.

        Returns:
            list[str] | None: List of trajectory file paths,
                or None if no trajectories are loaded.
        """
        if not self.trajectories:
            return None
        return [traj.filename for traj in self.trajectories]

    def reopen_trajectories(
        self, filenames: str | pathlib.Path | Sequence[str | pathlib.Path]
    ) -> None:
        """Closes any existing trajectory files and reopens new ones given by filenames.

        Args:
            filenames (str | pathlib.Path | list[str | pathlib.Path]): Path(s) to save
                trajectory file(s)

        Raises:
            ValueError: If filenames are not unique
        """
        self.finish()
        self.trajectories = []  # drop refs so HDF5 finalizes before new opens
        # Append to reopened files instead of wiping them (read mode is unaffected)
        mode = "r" if self.trajectory_kwargs["mode"] == "r" else "a"
        self._open_trajectories(filenames, mode)

    def _open_trajectories(
        self,
        filenames: str | pathlib.Path | Sequence[str | pathlib.Path],
        mode: Literal["w", "a", "r"],
    ) -> None:
        """Open a trajectory per filename in ``mode``."""
        filenames = (
            [filenames] if isinstance(filenames, (str, pathlib.Path)) else list(filenames)
        )
        # resolved, so one file can't slip through as a relative and an absolute path,
        # with ".." segments or behind a symlink
        if len({os.path.realpath(filename) for filename in filenames}) != len(filenames):
            raise ValueError("All filenames must be unique.")
        kwargs: dict[str, Any] = {**self.trajectory_kwargs, "mode": mode}
        self.trajectories = [
            TorchSimTrajectory(filename=filename, metadata=self.metadata, **kwargs)
            for filename in filenames
        ]

    @property
    def array_registry(self) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
        """Registry of array shapes and dtypes."""
        # Return the registry from the first trajectory
        if self.trajectories:
            return self.trajectories[0].array_registry
        return {}

    def truncate_to_step(self, step: int) -> None:
        """Truncate all trajectory files to the specified step.

        **WARNING**: This operation is irreversible and will remove data from
        the trajectory files.

        Args:
            step (int): The step to truncate to.
        """
        if step <= 0:
            raise ValueError(f"Step must be greater than 0. Got step={step}.")
        all_last_steps = self.last_written_steps
        last_steps = [s for s in all_last_steps if s is not None]
        if len(last_steps) < len(all_last_steps):
            raise ValueError("Cannot truncate: one or more trajectories are empty.")
        if step > min(last_steps):
            raise ValueError(
                f"Step {step} is greater than the minimum last step "
                f"across trajectories ({min(last_steps)})."
            )
        for trajectory in self.trajectories:
            # trajectory file could be closed
            if trajectory.is_open:
                trajectory.truncate_to_step(step)
            else:
                with TorchSimTrajectory(trajectory.filename, mode="a") as traj:
                    traj.truncate_to_step(step)

    def report(
        self,
        state: SimState,
        step: int | list[int],
        model: ModelInterface | None = None,
        *,
        model_outputs: Mapping[str, torch.Tensor] | None = None,
        force: bool = False,
    ) -> list[dict[str, torch.Tensor]]:
        """Report a state and step to the trajectory files.

        Writes states and calculated properties to all trajectory files at the
        specified frequencies. Splits multi-system states across separate trajectory
        files. The number of systems must match the number of trajectory files.
        Each calculator runs once on the complete batch when any system is due, so
        stateful calculators (e.g. VelocityAutoCorrelation) see every system once per
        report, and returned properties are selected by each system's step.

        Args:
            state (SimState): Current system state with n_systems equal to
                len(filenames)
            step (int | list[int]): Current simulation step per system, setting step
                to 0 will write the state and all properties. If a list is provided, it
                must have length equal to n_systems. Otherwise, a single integer step
                is broadcast to all systems.
            model (ModelInterface, optional): Model passed to calculators accepting
                a second argument.
            model_outputs (Mapping[str, torch.Tensor], optional): Predictions for
                ``model_properties`` on the entire batch. By default uses
                ``state.model_outputs`` populated by the simulation. Pass the
                outputs explicitly when reporting a manually evaluated state.
            force (bool): If True, bypass the frequency gates and write every array
                whose last recorded step is below ``step``. Used to capture the
                initial and final frames of a run, which need not lie on the
                cadence grid. For in-memory reporting, computes and returns all enabled
                properties. Defaults to False.

        Returns:
            list[dict[str, torch.Tensor]]: Map of property names to tensors for each
                system.

        Raises:
            ValueError: If number of systems doesn't match number of trajectory files
        """
        if self.filenames is not None and state.n_systems != len(self.trajectories):
            raise ValueError(
                f"Number of systems ({state.n_systems}) doesn't match "
                f"number of trajectory files ({len(self.trajectories)})"
            )
        if isinstance(step, list) and len(step) != state.n_systems:
            raise ValueError(
                f"Number of steps ({len(step)}) doesn't match "
                f"number of systems ({state.n_systems})"
            )
        steps = step if isinstance(step, list) else [step] * state.n_systems
        all_props = self._extract_props_batched(
            state,
            steps,
            model,
            model_outputs=model_outputs,
            bypass_cadence=force,
            trajectories=self.trajectories if force and self.filenames else None,
        )
        # Fast path: no files to write, avoid N SimState constructions from split()
        if self.filenames is None:
            return all_props

        due = [
            bool(props) or self._state_due(sys_step, force=force)
            for sys_step, props in zip(steps, all_props, strict=True)
        ]
        if any(due):  # split only when writing, as most steps write nothing
            for idx, substate in enumerate(state.split()):
                if due[idx]:
                    self._write_system(
                        idx, substate, steps[idx], all_props[idx], force=force
                    )

        return all_props

    def _state_due(self, step: int, *, force: bool) -> bool:
        """Whether the state is written at ``step``, by cadence or when forced."""
        return bool(self.state_frequency) and (force or step % self.state_frequency == 0)

    def _write_system(
        self,
        idx: int,
        substate: SimState,
        sys_step: int,
        props: dict[str, torch.Tensor],
        *,
        force: bool = False,
    ) -> None:
        """Write a system's state (if due) and its due ``props`` to file ``idx``.

        ``force`` bypasses the state frequency gate, writing the state unless the
        file already holds a frame at or beyond ``sys_step``.
        """
        trajectory = self.trajectories[idx]
        if self._state_due(sys_step, force=force) and not (
            force and _holds_step(trajectory, "positions", sys_step)
        ):
            trajectory.write_state(substate, sys_step, **self.state_kwargs)
        if props:
            trajectory.write_arrays(props, sys_step)

    def report_final_frame(
        self,
        index: int,
        state: SimState,
        step: int,
        model: ModelInterface | None = None,
        *,
        model_outputs: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Write the final frame of a single system, bypassing the cadence grid.

        Runs generally terminate at a step that is not a multiple of
        ``state_frequency``, which would leave the final state absent from its own
        trajectory. This writes it unconditionally, skipping any array that already
        holds a step at or beyond ``step`` so a run that ends on-grid is not
        double-written.

        Args:
            index (int): Index of the trajectory file to write to
            state (SimState): Single-system final state
            step (int): Final step of that system
            model (ModelInterface, optional): Model used for simulation
            model_outputs (Mapping[str, torch.Tensor], optional): Single-system
                predictions, defaulting to ``state.model_outputs``.
        """
        if state.n_systems != 1:
            raise ValueError(
                f"report_final_frame takes a single system, got {state.n_systems}"
            )
        props = self._extract_props_batched(
            state,
            [step],
            model,
            model_outputs=model_outputs,
            bypass_cadence=True,
            trajectories=[self.trajectories[index]],
        )
        self._write_system(index, state, step, props[0], force=True)

    def _extract_props_batched(
        self,
        state: SimState,
        steps: list[int],
        model: ModelInterface | None = None,
        *,
        model_outputs: Mapping[str, torch.Tensor] | None = None,
        bypass_cadence: bool = False,
        trajectories: "list[TorchSimTrajectory] | None" = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Extract properties from a batched state without splitting into SimStates.

        Args:
            state (SimState): Batched system state.
            steps (list[int]): Current simulation step per system.
            model (ModelInterface, optional): Model used for simulation.
            model_outputs (Mapping[str, torch.Tensor], optional): Predictions for
                model properties, defaulting to ``state.model_outputs``.
            bypass_cadence (bool): Bypass cadence for enabled property calculators.
            trajectories (list[TorchSimTrajectory], optional): The systems' files. A
                property already recorded at or beyond a system's step is not
                recomputed for it, so forced reports don't sample stateful
                calculators twice at the same step.

        Returns:
            list[dict[str, torch.Tensor]]: Property dictionaries, one per system.
        """
        all_props: list[dict[str, torch.Tensor]] = [{} for _ in range(state.n_systems)]
        split = _property_splitter(state)
        for frequency, calculators in self.prop_calculators.items():
            due = [
                frequency != 0 and (bypass_cadence or value % frequency == 0)
                for value in steps
            ]
            for prop_name, prop_fn in calculators.items():
                prop_due = [
                    is_due
                    and not (
                        trajectories
                        and _holds_step(trajectories[idx], prop_name, steps[idx])
                    )
                    for idx, is_due in enumerate(due)
                ]
                if not any(prop_due):
                    continue
                if prop_fn is None:
                    if model_outputs is None:
                        model_outputs = state.model_outputs
                    if prop_name not in model_outputs:
                        raise ValueError(f"Model did not return property {prop_name!r}")
                    result = model_outputs[prop_name]
                    if not isinstance(result, torch.Tensor):
                        raise TypeError(f"Model property {prop_name!r} must be a tensor")
                else:
                    result = prop_fn(state, model)
                splits = split(prop_name, result)
                for idx, is_due in enumerate(prop_due):
                    if is_due:
                        all_props[idx][prop_name] = splits[idx]

        return all_props

    def finish(self) -> None:
        """Close all trajectory files, writing their data to disk."""
        for trajectory in self.trajectories:
            trajectory.close()

    close = finish

    @property
    def mode(self) -> Literal["r", "w", "a"]:
        """The mode of the first trajectory file.

        Returns:
            "r" | "w" | "a": Mode from the trajectory_kwargs used during initialization.
        """
        if not self.trajectories:
            raise ValueError("No trajectories loaded.")
        return self.trajectory_kwargs["mode"]

    @property
    def last_steps(self) -> list[int | None]:
        """The last logged step across all trajectory files.

        This is useful for resuming optimizations from where they left off.

        Returns:
            list[int | None]: The last step number for each trajectory, or None if
                the trajectory is empty. Returns empty list if no trajectories exist.
        """
        return self._read_each("last_step")

    @property
    def last_written_steps(self) -> list[int | None]:
        """The largest step recorded across all arrays of each trajectory file.

        Unlike :attr:`last_steps`, which only tracks the ``positions`` cadence, this
        is the correct basis for resuming a run when different arrays are written at
        different frequencies.

        Returns:
            list[int | None]: The largest recorded step number for each trajectory,
                or None if the trajectory is empty. Returns an empty list if no
                trajectories exist.
        """
        return self._read_each("last_written_step")

    def _read_each(self, attr: str) -> list[int | None]:
        """Read ``attr`` of every trajectory, reopening closed files to read it."""
        values = []
        for trajectory in self.trajectories:
            if trajectory.is_open:
                values.append(getattr(trajectory, attr))
            else:
                with TorchSimTrajectory(trajectory.filename, mode="r") as traj:
                    values.append(getattr(traj, attr))
        return values

    def __enter__(self) -> Self:
        """Enter the context, returning the reporter."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close all trajectory files when exiting the context."""
        self.close()


class TorchSimTrajectory:  # noqa: PLR0904
    """Trajectory storage and retrieval for molecular dynamics simulations.

    This class provides a low-level interface for reading and writing trajectory data
    to/from HDF5 files. It supports storing SimState objects, raw arrays, and
    conversion to common molecular modeling formats (ASE, pymatgen).

    Attributes:
        _file (h5py.File): The HDF5 file handle
        array_registry (dict): Registry mapping array names to (shape, dtype) tuples
        type_map (dict): Mapping of numpy/torch dtypes to target numpy dtypes

    Example::

        # Writing a trajectory
        with TorchSimTrajectory("output.hdf5", mode="w") as traj:
            for step, state in enumerate(simulation):
                traj.write_state(state, step)

        # Reading a trajectory
        with TorchSimTrajectory("output.hdf5", mode="r") as traj:
            state = traj.get_state(frame=10)
            structure = traj.get_structure(frame=-1)  # Last frame
    """

    def __init__(
        self,
        filename: str | pathlib.Path,
        *,
        mode: Literal["w", "a", "r"] = "r",
        compress_data: bool = True,
        coerce_to_float32: bool = True,
        coerce_to_int32: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the trajectory file.

        Args:
            filename (str | pathlib.Path): Path to the HDF5 file
            mode ("w" | "a" | "r"): Mode to open the file in. "w" will create
                a new file and overwrite any existing file, "a" will append to the
                existing file and "r" will open the file for reading only. Defaults to
                "r".
            compress_data (bool): Whether to compress the data using gzip compression.
                Defaults to True.
            coerce_to_float32 (bool): Whether to coerce float64 data to float32.
                Defaults to True.
            coerce_to_int32 (bool): Whether to coerce int64 data to int32.
                Defaults to False.
            metadata (dict[str, Any], optional): Additional metadata to save in
                trajectory. Strings are stored as-is, other values as JSON (numpy
                and torch values as lists or scalars), so tuples read back as
                lists and dict keys as str; bytes, sets and other objects raise
                TypeError.

        Raises:
            OSError: If the HDF5 file cannot be opened
            ValueError: If a read-only file is not a valid TorchSim trajectory
        """
        if mode not in {"r", "w", "a"}:
            raise ValueError(f"{mode=} must be one of 'r', 'w' or 'a'")
        filename = pathlib.Path(filename)
        # encode before opening so a rejected value can't clobber an existing file
        metadata_attrs = {
            key: _encode_metadata(value) for key, value in (metadata or {}).items()
        }

        self._compression_kwargs: dict[str, Any] = (
            {"compression": "gzip", "compression_opts": 1, "shuffle": True}
            if compress_data
            else {}
        )

        # create parent directory if opening for writing
        if mode != "r":
            filename.parent.mkdir(parents=True, exist_ok=True)
        self._filename = str(filename)
        self._file = h5py.File(self._filename, mode=mode)
        # datasets are cached: reopening one per call drops its chunk cache
        self._datasets: dict[str, h5py.Dataset] = {}
        try:
            if "header" not in self._file:
                self._initialize_header(metadata_attrs)
            # Registry of single-frame array shapes and dtypes to validate later writes
            self.array_registry: dict[str, tuple[tuple[int, ...], np.dtype]] = {
                name: (node.shape[1:], _dataset_dtype(node))
                for name, node in self._file["data"].items()
            }
        except BaseException:
            self._file.close()
            raise

        # Map numpy/torch dtypes to stored numpy dtypes, optionally coercing to 32 bit
        self.type_map = _DATA_TYPE_MAP.copy()
        if coerce_to_int32:
            self.type_map[torch.int64] = np.dtype("int32")
            self.type_map[np.dtype("int64")] = np.dtype("int32")
        if coerce_to_float32:
            self.type_map[torch.float64] = np.dtype("float32")
            self.type_map[np.dtype("float64")] = np.dtype("float32")

    def _dataset(self, path: str) -> h5py.Dataset:
        """Return the (cached) HDF5 dataset at ``path``."""
        if path not in self._datasets:
            self._datasets[path] = self._file[path]
        return self._datasets[path]

    def _initialize_header(self, metadata_attrs: dict[str, Any]) -> None:
        """Create the header, metadata, data and steps groups of a new file."""
        if self._file.mode == "r":
            raise ValueError(f"Trajectory file {self.filename!r} has no 'header' group")
        # create every group before writing attributes, which may reject values
        for group in ("header", "metadata", "data", "steps"):
            self._file.create_group(group)
        self._file["header"].attrs.update(
            {"program": "TorchSim", "title": "TorchSim Trajectory"}
        )
        self._file["metadata"].attrs.update(metadata_attrs)

    def write_arrays(
        self,
        data: "Mapping[str, np.ndarray | np.generic | torch.Tensor]",
        steps: int | list[int],
    ) -> None:
        """Write arrays to the trajectory file.

        This function is used to write arrays to the trajectory file. If steps is an
        integer, we assume that the arrays in data are for a single frame. If steps is
        a list, we assume that the arrays in data are for multiple frames. This
        determines whether we pad arrays with a first dimension of size 1.

        We also validate that the arrays are compatible with the existing arrays in the
        file and that the steps are monotonically increasing.

        Args:
            data (Mapping[str, np.ndarray | np.generic | torch.Tensor]): Map of array
                names to numpy arrays or torch tensors with shapes [n_frames, ...]
            steps (int | list[int]): Step number(s) for the frame(s) being written.
                If steps is an integer, arrays will be treated as single frame data.

        Raises:
            ValueError: If array shapes or dtypes don't match existing arrays,
                or if steps are not monotonically increasing
        """
        pad_first_dim = isinstance(steps, int)  # a single frame gets a frame axis
        if pad_first_dim:
            steps = [steps]

        for name, value in data.items():
            if isinstance(value, torch.Tensor):
                array = value.cpu().detach().numpy()
            else:  # numpy arrays pass through, scalars become 0-d arrays
                array = np.asarray(value)
            if pad_first_dim:
                array = np.expand_dims(array, axis=0)

            if name not in self.array_registry:
                self._initialize_array(name, array)

            self._validate_array(name, array, steps)
            self._serialize_array(name, array, steps)

        self.flush()

    def write_global_array(self, name: str, array: np.ndarray | torch.Tensor) -> None:
        """Write an array that holds for the whole trajectory, labeled step 0."""
        self.write_arrays({name: array}, [0])

    def _initialize_array(self, name: str, array: np.ndarray) -> None:
        """Create empty data and steps datasets for ``array`` [n_frames, ...]."""
        if array.dtype not in self.type_map:
            raise ValueError(f"Unsupported {array.dtype=}")
        if "/" in name:
            raise ValueError(f"Array {name=} must not contain '/'")
        if 0 in array.shape[1:]:
            raise ValueError(f"Array {name} has an empty frame shape {array.shape[1:]}")

        target_dtype = self.type_map[array.dtype]
        # frames grow along the first, unlimited axis of both datasets
        for group, frame_shape, dtype in (
            ("data", array.shape[1:], target_dtype),
            ("steps", (), np.dtype(np.int32)),
        ):
            self._file[group].create_dataset(
                name,
                shape=(0, *frame_shape),
                maxshape=(None, *frame_shape),
                dtype=dtype,
                chunks=_chunk_shape(frame_shape, dtype.itemsize),
                **self._compression_kwargs,
            )

        # in the registry we store the shape of the single-frame array
        # because the multi-frame array shape will change over time
        self.array_registry[name] = (array.shape[1:], target_dtype)

    def _validate_array(self, name: str, data: np.ndarray, steps: list[int]) -> None:
        """Check ``data`` [n_frames, ...] and ``steps`` can extend array ``name``."""
        registered_shape, registered_dtype = self.array_registry[name]
        if data.shape[1:] != registered_shape:
            raise ValueError(
                f"Array {name} shape mismatch. Expected {registered_shape}, "
                f"got {data.shape}"
            )

        if data.dtype not in self.type_map:
            raise ValueError(f"Unsupported {data.dtype=}")

        # Compare mapped target dtypes so coerced writes (e.g. float64 -> float32) match
        if self.type_map[data.dtype] != self.type_map[registered_dtype]:
            raise ValueError(
                f"Array {name} dtype mismatch. Cannot convert {data.dtype} "
                f"to match stored dtype {registered_dtype}"
            )

        # Validate step monotonicity via O(1) tail lookup
        last_step = self.last_step_of(name)
        if last_step is not None and steps[0] <= last_step:
            raise ValueError(
                f"{steps[0]=} must be greater than the last recorded "
                f"step {last_step} for array {name}"
            )

    @property
    def is_open(self) -> bool:
        """Whether the underlying HDF5 file handle is currently open."""
        return bool(self._file)  # h5py handles are falsy once closed

    @property
    def filename(self) -> str:
        """Path to the HDF5 file."""
        return self._filename

    def _serialize_array(self, name: str, data: np.ndarray, steps: list[int]) -> None:
        """Append frames ``data`` [n_frames, ...] and their steps to array ``name``."""
        if len(steps) > 1 and data.shape[0] != len(steps):
            raise ValueError(
                f"Number of steps {len(steps)} must match the number of frames "
                f"{data.shape[0]} for array {name}"
            )

        int32_info = np.iinfo(np.int32)
        if any(s < int32_info.min or s > int32_info.max for s in steps):
            raise OverflowError(
                f"Step values must fit in int32 [{int32_info.min}, {int32_info.max}]"
            )

        data_node = self._dataset(f"/data/{name}")
        steps_node = self._dataset(f"/steps/{name}")
        steps_array = np.asarray(steps, dtype=np.int32)
        old_data_len, old_steps_len = data_node.shape[0], steps_node.shape[0]
        try:
            data_node.resize(old_data_len + data.shape[0], axis=0)
            data_node[old_data_len:] = data
            steps_node.resize(old_steps_len + len(steps_array), axis=0)
            steps_node[old_steps_len:] = steps_array
        except BaseException:  # incl. KeyboardInterrupt
            # roll back so /data and /steps keep equal lengths
            data_node.resize(old_data_len, axis=0)
            steps_node.resize(old_steps_len, axis=0)
            raise

    def get_array(
        self,
        name: str,
        start: int | None = None,
        stop: int | None = None,
        step: int = 1,
    ) -> np.ndarray:
        """Get an array from the file.

        Retrieves a subset of frames from the specified array.

        Args:
            name (str): Name of the array to retrieve
            start (int, optional): Starting frame index. Defaults to None.
            stop (int, optional): Ending frame index (exclusive). Defaults to None.
            step (int, optional): Step size between frames. Defaults to 1.

        Returns:
            np.ndarray: Array data as numpy array with shape [n_selected_frames, ...]

        Raises:
            ValueError: If array name not found in registry
        """
        if name not in self.array_registry:
            raise ValueError(f"Array {name} not found in registry")
        arr = self._dataset(f"/data/{name}")[start:stop:step]
        return arr.astype(self.array_registry[name][1], copy=False)

    def get_steps(self, name: str) -> np.ndarray:
        """Get the simulation steps [n_frames] of the frames of array ``name``."""
        return self._dataset(f"/steps/{name}")[:]

    @property
    def last_step(self) -> int | None:
        """The last step number from the trajectory.

        Retrieves the last time step recorded in the trajectory based
        on the "positions" array.

        Returns:
            int | None: The last recorded step number, or None if no data exists
        """
        return self.last_step_of("positions")

    def last_step_of(self, name: str) -> int | None:
        """Get the last recorded step of a single array.

        Uses a direct slice of the steps node rather than reading the whole
        array, which is O(1) rather than O(rows).

        Args:
            name (str): Name of the array

        Returns:
            int | None: The last recorded step, or None if the array is absent
        """
        if name not in self.array_registry:
            return None
        steps_node = self._dataset(f"/steps/{name}")
        return int(steps_node[-1]) if len(steps_node) else None

    @property
    def last_written_step(self) -> int | None:
        """Largest step recorded across *all* arrays.

        Unlike :attr:`last_step`, which only tracks the ``positions`` cadence,
        this is the correct basis for resuming a run: writing strictly beyond it
        guarantees the per-array step monotonicity that ``_validate_array``
        enforces, whatever cadence each individual array uses.

        Returns:
            int | None: The largest recorded step number, or None if the
                trajectory holds no data.
        """
        if not self.array_registry:
            return None
        last_steps = [
            step
            for step in (self.last_step_of(name) for name in self.array_registry)
            if step is not None
        ]
        return max(last_steps) if last_steps else None

    def __str__(self) -> str:
        """Summary of the arrays in the file with their shapes and dtypes."""
        summary = ["Arrays in file:"]
        for name, (shape, dtype) in self.array_registry.items():
            steps = len(self._dataset(f"/data/{name}"))
            summary.append(f"  {name}: {steps=} with {shape=} and {dtype=}")
        return "\n".join(summary)

    def write_state(  # noqa: C901
        self,
        state: SimState | list[SimState],
        steps: int | list[int],
        system_index: int | None = None,
        *,
        save_velocities: bool = False,
        save_forces: bool = False,
        variable_cell: bool = True,
        variable_masses: bool = False,
        variable_atomic_numbers: bool = False,
    ) -> None:
        """Write a SimState or list of SimStates to the file.

        Extracts and stores position, velocity, force, and other data from
        SimState objects. Static data (like cell parameters) is stored only
        once unless flagged as variable.

        If a list, the states are assumed to be different configurations of
        the same system, representing a trajectory.

        Args:
            state (SimState | list[SimState]): SimState or list of SimStates to write
            steps (int | list[int]): Step number(s) for the frame(s)
            system_index (int, optional): Index of the system to save from batched
                states. Required when the states hold more than one system.
            save_velocities (bool, optional): Whether to save velocities.
            save_forces (bool, optional): Whether to save forces.
            variable_cell (bool, optional): Whether the cell varies between frames.
            variable_masses (bool, optional): Whether masses vary between frames.
            variable_atomic_numbers (bool, optional): Whether atomic numbers vary
                between frames.

        Raises:
            ValueError: If number of states doesn't match number of steps or if
                required attributes are missing
        """
        if isinstance(state, SimState):
            state = [state]
        if isinstance(steps, int):
            steps = [steps]

        # Trajectory files hold a single system, so select it from batched states
        if system_index is not None:
            state = [frame[system_index] for frame in state]
        elif state[0].n_systems > 1:
            raise ValueError(
                "System index must be specified if there are multiple systems"
            )

        if len(state) != len(steps):
            raise ValueError(f"{len(state)=} must match the {len(steps)=}")

        data = {"positions": torch.stack([s.positions for s in state])}
        optional_arrays = {"velocities": save_velocities, "forces": save_forces}
        for array_name, should_save in optional_arrays.items():
            if should_save:
                if not hasattr(state[0], array_name):
                    raise ValueError(
                        f"{array_name.capitalize()} can only be saved "
                        f"if included in the state being reported."
                    )
                data[array_name] = torch.stack([getattr(s, array_name) for s in state])

        # Static arrays are saved for the first frame only
        is_variable = {
            "cell": variable_cell,
            "masses": variable_masses,
            "atomic_numbers": variable_atomic_numbers,
        }
        for name, variable in is_variable.items():
            # drop the single system's cell axis to get one (3, 3) cell per frame
            frames = [s.cell[0] if name == "cell" else getattr(s, name) for s in state]
            if variable:
                data[name] = torch.stack(frames)
            elif name not in self.array_registry:
                self.write_arrays({name: frames[0]}, 0)

        if "pbc" not in self.array_registry:
            self.write_global_array("pbc", state[0].pbc.reshape(-1))

        self.write_arrays(data, steps)

    def _get_state_arrays(self, frame: int) -> dict[str, np.ndarray]:
        """Get all available state tensors for a given frame.

        Retrieves all state-related arrays (positions, cell, masses, etc.) for a
        specific frame.

        Args:
            frame (int): Frame index to retrieve (-1 for last frame)

        Returns:
            dict[str, np.ndarray]: Map of array names to their values

        Raises:
            ValueError: If required arrays are missing from trajectory or frame is
                out of range
        """
        if "positions" not in self.array_registry:
            keys = list(self.array_registry)
            raise ValueError(
                f"Positions not found in trajectory so cannot get structure. Have {keys=}"
            )
        n_frames = len(self)
        if not -n_frames <= frame < n_frames:
            raise ValueError(f"{frame=} is out of range. Total frames: {n_frames:,}")
        frame %= n_frames

        def frame_of(name: str) -> np.ndarray:
            # static arrays hold a single frame shared by every frame
            idx = frame if len(self._dataset(f"/data/{name}")) > 1 else 0
            return self.get_array(name, start=idx, stop=idx + 1)[0]

        return {
            "positions": frame_of("positions"),
            "cell": np.expand_dims(frame_of("cell"), axis=0),
            "atomic_numbers": frame_of("atomic_numbers"),
            "masses": frame_of("masses"),
            "pbc": self.get_array("pbc", start=0, stop=3),
        }

    def get_structure(self, frame: int = -1, **kwargs: Any) -> Any:
        """Get a pymatgen Structure object for a given frame.

        Converts the state at the specified frame to a pymatgen Structure object
        for analysis and visualization.

        Args:
            frame (int, optional): Frame index to retrieve. Defaults to -1 for last frame.
            **kwargs: Additional keyword arguments to pass to ``state_to_structures``.

        Returns:
            Structure: Pymatgen Structure object for the specified frame

        Raises:
            ImportError: If pymatgen is not installed
        """
        from torch_sim.io import state_to_structures

        return state_to_structures(
            self.get_state(frame, device=torch.device("cpu")), **kwargs
        )[0]

    def get_atoms(self, frame: int = -1, **kwargs: Any) -> "Atoms":
        """Get an ASE Atoms object for a given frame.

        Converts the state at the specified frame to an ASE Atoms object
        for analysis and visualization.

        Args:
            frame (int): Frame index to retrieve (-1 for last frame)
            **kwargs: Additional keyword arguments passed to `state_to_atoms`.

        Returns:
            Atoms: ASE Atoms object for the specified frame

        Raises:
            ImportError: If ASE is not installed
        """
        from torch_sim.io import state_to_atoms

        return state_to_atoms(
            self.get_state(frame, device=torch.device("cpu")), **kwargs
        )[0]

    def get_state(
        self,
        frame: int = -1,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> SimState:
        """Get a SimState object for a given frame.

        Reconstructs a SimState object from the data stored for a specific frame.

        Args:
            frame (int): Frame index to retrieve (-1 for last frame)
            device (torch.device, optional): Device to place tensors on. Defaults to None.
            dtype (torch.dtype, optional): Data type for tensors. Defaults to None.

        Returns:
            SimState: State object containing all available data for the frame with
                shapes matching the original stored state
        """
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or torch.float64

        arrays = self._get_state_arrays(frame)

        # Create SimState with required attributes
        return SimState(
            positions=torch.tensor(arrays["positions"], device=device, dtype=dtype),
            masses=torch.tensor(arrays["masses"], device=device, dtype=dtype),
            cell=torch.tensor(arrays["cell"], device=device, dtype=dtype),
            pbc=torch.tensor(arrays["pbc"], device=device, dtype=torch.bool),
            atomic_numbers=torch.tensor(
                arrays["atomic_numbers"], device=device, dtype=torch.int
            ),
        )

    @property
    def metadata(self) -> dict[str, Any]:
        """Metadata for the trajectory."""
        attrs = self._file["metadata"].attrs
        pytables = "PYTABLES_FORMAT_VERSION" in self._file.attrs
        return {
            name: _read_attr(attrs, name, pytables=pytables)
            for name in attrs
            if not (pytables and name in _PYTABLES_SYSTEM_ATTRS)
        }

    def close(self) -> None:
        """Write all data to disk and release the HDF5 file handle."""
        if self.is_open:
            self._file.close()

    def __enter__(self) -> Self:
        """Enter the context, returning the trajectory."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the file when exiting the context."""
        self.close()

    def flush(self) -> None:
        """Write all buffered data to disk."""
        if self.is_open:
            self._file.flush()

    def __len__(self) -> int:
        """Number of positions frames in the trajectory."""
        if "positions" not in self.array_registry:
            return 0
        return int(self._dataset("/data/positions").shape[0])

    def write_ase_trajectory(self, filename: str | pathlib.Path) -> "TrajectoryReader":
        """Convert trajectory to ASE Trajectory format.

        Writes the entire trajectory to a new file in ASE format for compatibility
        with ASE analysis tools.

        Args:
            filename (str | pathlib.Path): Path to the output ASE trajectory file

        Returns:
            ase.io.trajectory.TrajectoryReader: ASE trajectory object

        Raises:
            ImportError: If ASE is not installed
        """
        try:
            from ase.io.trajectory import Trajectory
        except ImportError:
            raise ImportError(
                "ASE is required to convert to ASE trajectory. Run `uv pip install ase`"
            ) from None

        with Trajectory(filename, mode="w") as traj:
            for frame in range(len(self)):
                traj.write(self.get_atoms(frame))
        return Trajectory(filename, mode="r")

    def truncate_to_step(self, step: int) -> None:
        """Truncate the trajectory to a specified step.

        **WARNING**: This operation is irreversible and will permanently
        modify the trajectory file.

        Removes frames from the end of the trajectory to reduce its length such that the
        last logged step is `step`.

        Args:
            step (int): Desired last step of the trajectory after truncation
        """
        last_written_step = self.last_written_step
        if last_written_step is None:
            raise ValueError(
                "Cannot truncate an empty trajectory (no data has been written)."
            )
        if last_written_step < step:
            raise ValueError(
                f"Cannot truncate to a step greater than the last step."
                f" {last_written_step=} < {step=}"
            )
        if last_written_step == step:
            return  # no array holds steps beyond `step`, nothing to truncate
        if step <= 0:
            raise ValueError(f"Step must be larger than 0. Got {step=}")
        for name in self.array_registry:
            steps_node = self._dataset(f"/steps/{name}")
            steps_data = steps_node[:]
            if set(steps_data) == {0}:
                continue  # skip global arrays
            # Keep frames up to the last at or before `step`; an array written
            # entirely after `step` is emptied.
            indices = np.where(steps_data <= step)[0]
            length = int(indices[-1]) + 1 if len(indices) else 0
            self._dataset(f"/data/{name}").resize(length, axis=0)
            steps_node.resize(length, axis=0)

        self.flush()
