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
import logging
import math
import pathlib
from collections.abc import Callable, Mapping, Sequence
from functools import partial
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

_DATA_TYPE_MAP: dict[Any, np.dtype[Any]] = {
    np.dtype("float32"): np.dtype("float32"),
    np.dtype("float64"): np.dtype("float64"),
    np.dtype("int32"): np.dtype("int32"),
    np.dtype("int64"): np.dtype("int64"),
    np.dtype("bool"): np.dtype("bool"),
    torch.float32: np.dtype("float32"),
    torch.float64: np.dtype("float64"),
    torch.int32: np.dtype("int32"),
    torch.int64: np.dtype("int64"),
    torch.bool: np.dtype("bool"),
    bool: np.dtype("bool"),
}
_PYTABLES_SYSTEM_ATTRS = frozenset({"CLASS", "FILTERS", "TITLE", "VERSION"})
_TARGET_CHUNK_BYTES = 65_536
_MAX_CHUNK_FRAMES = 1024


def _is_pytables_bool_dataset(node: h5py.Dataset) -> bool:
    """Whether an HDF5 dataset uses PyTables' 1-byte BITFIELD encoding for booleans."""
    dtype_id = node.id.get_type()
    return dtype_id.get_class() == h5py.h5t.BITFIELD and dtype_id.get_size() == 1


def _dataset_dtype(node: h5py.Dataset) -> np.dtype[Any]:
    """Return the logical numpy dtype of an HDF5 dataset, mapping PyTables booleans."""
    return np.dtype("bool") if _is_pytables_bool_dataset(node) else node.dtype


def _is_resizable(node: h5py.Dataset) -> bool:
    """Whether an HDF5 dataset is chunked and resizable along axis 0."""
    return (
        node.chunks is not None
        and node.maxshape is not None
        and len(node.maxshape) > 0
        and node.maxshape[0] is None
    )


def _normalize_attr_value(value: Any) -> Any:
    """Decode HDF5 attribute values without unpickling legacy binary blobs."""
    if (
        isinstance(value, h5py.Empty)
        and value.dtype is not None
        and (
            value.dtype.kind in {"S", "U"}
            or h5py.check_string_dtype(value.dtype) is not None
        )
    ):
        return ""
    if isinstance(value, (bytes, np.bytes_)):
        try:
            return value.decode()
        except UnicodeDecodeError:
            return bytes(value)
    return value


def _chunk_shape(frame_shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """Choose a frame-aligned chunk shape targeting ~64 KiB, capped at 1024 frames."""
    # HDF5 forbids zero-sized chunk dimensions; clamp empty axes to 1
    safe_frame_shape = tuple(max(1, dim) for dim in frame_shape)
    frame_bytes = math.prod(safe_frame_shape) * max(1, itemsize)
    chunk_frames = min(_MAX_CHUNK_FRAMES, max(1, _TARGET_CHUNK_BYTES // frame_bytes))
    return (chunk_frames, *safe_frame_shape)


def _holds_step(trajectory: "TorchSimTrajectory", name: str, step: int) -> bool:
    """Whether a trajectory already holds array ``name`` at or beyond ``step``."""
    return (last := trajectory.last_step_of(name)) is not None and last >= step


class TrajectoryReporter:
    """Trajectory reporter for saving simulation data at specified intervals.

    This class manages writing multiple trajectory files simultaneously.
    It handles periodic saving of full system states and custom property calculations.

    Attributes:
        state_frequency (int): How often to save full states (in simulation steps)
        prop_calculators (dict): Map of frequencies to property calculators
        state_kwargs (dict): Additional arguments for state writing
        metadata (dict): Metadata to save in trajectory files
        trajectories (list): TorchSimTrajectory instances
        filenames (list): Trajectory file paths
        array_registry (dict): Map of array names to (shape, dtype) tuples

    Example::

        reporter = TrajectoryReporter(
            ["system1.h5", "system2.h5"],
            state_frequency=100,
            prop_calculators={10: {"energy": calculate_energy}},
        )
        for step in range(1000):
            state = step_fn(state)  # run a simulation step
            reporter.report(state, step, model)
        reporter.close()
    """

    state_frequency: int
    trajectory_kwargs: dict[str, Any]
    prop_calculators: dict[int, dict[str, Callable]]
    state_kwargs: dict[str, Any]
    metadata: dict[str, str] | None
    trajectories: list["TorchSimTrajectory"]

    def __init__(
        self,
        filenames: str | pathlib.Path | Sequence[str | pathlib.Path] | None,
        state_frequency: int = 100,
        *,
        prop_calculators: Mapping[int, Mapping[str, Callable]] | None = None,
        state_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, str] | None = None,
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
            state_kwargs (dict, optional): Additional arguments for state writing.
                Passed to the `TorchSimTrajectory.write_state` method. These can be
                set to save the velocities and forces or to allow variable masses,
                and atomic numbers across the trajectory.
            metadata (dict[str, str], optional): Metadata to save in trajectory file.
            trajectory_kwargs (dict, optional): Additional arguments for trajectory
                initialization. Passed to the `TorchSimTrajectory.__init__` method.

        Raises:
            ValueError: If filenames are not unique
        """
        self.state_frequency = state_frequency
        self.trajectory_kwargs = trajectory_kwargs or {}
        # default is to force overwrite
        self.trajectory_kwargs["mode"] = self.trajectory_kwargs.get("mode", "w")

        self.prop_calculators = {
            frequency: dict(calculators)
            for frequency, calculators in (prop_calculators or {}).items()
        }
        self.state_kwargs = state_kwargs or {}
        self.metadata = metadata

        self.trajectories = []
        if filenames is not None:
            filenames = (
                [filenames]
                if isinstance(filenames, (str, pathlib.Path))
                else list(filenames)
            )
            # Initialize trajectories for the first time. Unlike in reopen_trajectories,
            # if the user specified "w" mode, we respect that here and start fresh.
            self.trajectories = [
                TorchSimTrajectory(
                    filename=filename, metadata=self.metadata, **self.trajectory_kwargs
                )
                for filename in filenames
            ]

        self._add_model_arg_to_prop_calculators()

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

        filenames = (
            [filenames] if isinstance(filenames, (str, pathlib.Path)) else list(filenames)
        )
        filenames = [pathlib.Path(filename) for filename in filenames]
        if len(set(filenames)) != len(filenames):
            raise ValueError("All filenames must be unique.")
        # Avoid wiping existing trajectory files when reopening them, hence
        # we set to "a" mode temporarily (read mode is unaffected).
        original_mode = self.trajectory_kwargs.get("mode", "w")
        self.trajectory_kwargs["mode"] = "a" if original_mode in {"a", "w"} else "r"
        self.trajectories = [
            TorchSimTrajectory(
                filename=filename,
                metadata=self.metadata,
                **self.trajectory_kwargs,
            )
            for filename in filenames
        ]
        # Restore original mode
        self.trajectory_kwargs["mode"] = original_mode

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

    def _add_model_arg_to_prop_calculators(self) -> None:
        """Add model argument to property calculators that only accept state.

        Transforms single-argument (state) property calculators to accept the
        dual-argument (state, model) interface by creating partial functions with an
        optional second argument.
        """
        for frequency in self.prop_calculators:
            for name, prop_fn in self.prop_calculators[frequency].items():
                # Get function signature
                sig = inspect.signature(prop_fn)
                # If function only takes one parameter, wrap it to accept two
                if len(sig.parameters) == 1:
                    # we partially evaluate the function to create a new function with
                    # an optional second argument, this can be set to state later on
                    new_fn = partial(
                        lambda state, _=None, fn=None: None if fn is None else fn(state),
                        fn=prop_fn,
                    )
                    self.prop_calculators[frequency][name] = new_fn

    def report(
        self,
        state: SimState,
        step: int | list[int],
        model: ModelInterface | None = None,
        *,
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
            model (ModelInterface, optional): Model used for simulation.
                Defaults to None. Must be provided if any prop_calculators
                are provided.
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
        all_props = self._extract_props_batched(
            state,
            step,
            model,
            bypass_cadence=force,
            trajectories=self.trajectories if force and self.filenames else None,
        )
        # Fast path: no files to write, avoid N SimState constructions from split()
        if self.filenames is None:
            return all_props

        steps = step if isinstance(step, list) else [step] * state.n_systems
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
        """Write a single system's state and properties to its trajectory file.

        Args:
            idx (int): Index of the trajectory file to write to
            substate (SimState): Single-system state to write
            sys_step (int): Step to label the written frames with
            props (dict[str, torch.Tensor]): The system's properties due at
                ``sys_step``, as returned by :meth:`_extract_props_batched`
            force (bool): Bypass the state frequency gate, writing the state unless
                the file already holds a frame at or beyond ``sys_step``.
        """
        trajectory = self.trajectories[idx]

        # Write state to trajectory if it's time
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
        """
        if state.n_systems != 1:
            raise ValueError(
                f"report_final_frame takes a single system, got {state.n_systems}"
            )
        props = self._extract_props_batched(
            state,
            step,
            model,
            bypass_cadence=True,
            trajectories=[self.trajectories[index]],
        )
        self._write_system(index, state, step, props[0], force=True)

    def _extract_props_batched(
        self,
        state: SimState,
        step: int | list[int],
        model: ModelInterface | None = None,
        *,
        bypass_cadence: bool = False,
        trajectories: "list[TorchSimTrajectory] | None" = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Extract properties from a batched state without splitting into SimStates.

        Args:
            state (SimState): Batched system state.
            step (int | list[int]): Current simulation step per system.
            model (ModelInterface, optional): Model used for simulation.
            bypass_cadence (bool): Bypass cadence for enabled property calculators.
            trajectories (list[TorchSimTrajectory], optional): The systems' files. A
                property already recorded at or beyond a system's step is not
                recomputed for it, so forced reports don't sample stateful
                calculators twice at the same step.

        Returns:
            list[dict[str, torch.Tensor]]: Property dictionaries, one per system.
        """
        n_sys, n_atoms = state.n_systems, state.n_atoms
        all_props: list[dict[str, torch.Tensor]] = [{} for _ in range(n_sys)]

        steps = [step[idx] if isinstance(step, list) else step for idx in range(n_sys)]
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
                result = prop_fn(state, model)
                if result.dim() == 0:
                    result = result.unsqueeze(0)

                # infer per-atom vs per-system from shape
                if n_sys == 1:
                    splits = [result]
                elif result.shape[0] == n_atoms:
                    splits = torch.split(result, state.n_atoms_per_system.tolist())
                elif result.shape[0] == n_sys:
                    splits = [result[i : i + 1] for i in range(n_sys)]
                else:
                    raise ValueError(
                        f"Property {prop_name!r} has shape {tuple(result.shape)} for a "
                        f"batch of {n_sys} systems and {n_atoms} atoms. Property "
                        "calculators must return one row per system or per atom."
                    )

                for idx in range(n_sys):
                    if prop_due[idx]:
                        all_props[idx][prop_name] = splits[idx]

        return all_props

    def finish(self) -> None:
        """Finish writing the trajectory files.

        Closes all open trajectory files.
        """
        for trajectory in self.trajectories:
            trajectory.close()

    def close(self) -> None:
        """Close all trajectory files.

        Ensures all data is written to disk and releases the file handles.
        """
        for trajectory in self.trajectories:
            trajectory.close()

    @property
    def mode(self) -> Literal["r", "w", "a"]:
        """The mode of the first trajectory file.

        Returns:
            "r" | "w" | "a": Mode from the trajectory_kwargs used during initialization.
        """
        if not self.trajectories:
            raise ValueError("No trajectories loaded.")
        # Key is guaranteed to exist because we set it during initialization.
        return self.trajectory_kwargs["mode"]

    @property
    def last_steps(self) -> list[int | None]:
        """The last logged step across all trajectory files.

        This is useful for resuming optimizations from where they left off.

        Returns:
            list[int | None]: The last step number for each trajectory, or None if
                the trajectory is empty. Returns empty list if no trajectories exist.
        """
        if not self.trajectories:
            return []
        last_steps = []
        for trajectory in self.trajectories:
            if trajectory.is_open:
                last_steps.append(trajectory.last_step)
            else:
                with TorchSimTrajectory(trajectory.filename, mode="r") as traj:
                    last_steps.append(traj.last_step)
        return last_steps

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
        if not self.trajectories:
            return []
        last_steps = []
        for trajectory in self.trajectories:
            if trajectory.is_open:
                last_steps.append(trajectory.last_written_step)
            else:
                with TorchSimTrajectory(trajectory.filename, mode="r") as traj:
                    last_steps.append(traj.last_written_step)
        return last_steps

    def __enter__(self) -> Self:
        """Support the context manager protocol.

        Returns:
            TrajectoryReporter: The reporter instance
        """
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Support the context manager protocol.

        Closes all trajectory files when exiting the context.

        Args:
            *exc_info: Exception information
        """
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
        metadata: dict[str, str] | None = None,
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
            metadata (dict[str, str], optional): Additional metadata to save in
                trajectory.

        Raises:
            OSError: If the HDF5 file cannot be opened
            ValueError: If a read-only file is not a valid TorchSim trajectory
        """
        filename = pathlib.Path(filename)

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
        self.array_registry: dict[str, tuple[tuple[int, ...], np.dtype]] = {}

        try:
            self._init_open_file(
                mode=mode,
                coerce_to_float32=coerce_to_float32,
                coerce_to_int32=coerce_to_int32,
                metadata=metadata,
            )
        except Exception:
            self._file.close()
            raise

    def _init_open_file(
        self,
        *,
        mode: Literal["w", "a", "r"],
        coerce_to_float32: bool,
        coerce_to_int32: bool,
        metadata: dict[str, str] | None,
    ) -> None:
        """Initialize header, registry, and type map on an opened HDF5 handle."""
        if "header" not in self._file:
            if mode == "r":
                raise ValueError(
                    f"Trajectory file {self._filename!r} is missing required "
                    "'header' group"
                )
            self._initialize_header(metadata)

        self._initialize_registry()
        self.type_map = self._initialize_type_map(
            coerce_to_float32=coerce_to_float32, coerce_to_int32=coerce_to_int32
        )

    def _group(self, path: str) -> h5py.Group:
        """Return an HDF5 group at ``path``, validating its node type."""
        node = self._file[path]
        if not isinstance(node, h5py.Group):
            raise TypeError(f"Expected HDF5 Group at {path!r}, got {type(node).__name__}")
        return node

    def _dataset(self, path: str) -> h5py.Dataset:
        """Return an HDF5 dataset at ``path``, validating its node type."""
        node = self._file[path]
        if not isinstance(node, h5py.Dataset):
            raise TypeError(
                f"Expected HDF5 Dataset at {path!r}, got {type(node).__name__}"
            )
        return node

    def _initialize_header(self, metadata: dict[str, str] | None = None) -> None:
        """Initialize the HDF5 file header with metadata.

        Creates the basic structure of the HDF5 file with header, metadata, data,
        and steps groups.

        Args:
            metadata (dict[str, str], optional): Metadata to store in the header.
        """
        header = self._file.create_group("header")
        header.attrs["program"] = "TorchSim"
        header.attrs["title"] = "TorchSim Trajectory"

        metadata_group = self._file.create_group("metadata")
        if metadata:
            metadata_group.attrs.update(metadata)

        self._file.create_group("data")
        self._file.create_group("steps")

    def _initialize_registry(self) -> None:
        """Initialize the array registry from an existing file.

        Scans the HDF5 file to build a registry of array names, shapes, and data types
        for validation of subsequent write operations.
        """
        for name, node in self._group("data").items():
            if not isinstance(node, h5py.Dataset):
                continue
            self.array_registry[name] = (node.shape[1:], _dataset_dtype(node))

    def _initialize_type_map(
        self, *, coerce_to_float32: bool, coerce_to_int32: bool
    ) -> dict[Any, np.dtype[Any]]:
        """Initialize the type map for data type coercion.

        Creates a mapping from numpy/torch data types to target numpy dtypes,
        with optional type coercion for reduced file size.

        Args:
            coerce_to_float32 (bool): Whether to coerce float64 data to float32
            coerce_to_int32 (bool): Whether to coerce int64 data to int32

        Returns:
            dict: Map of numpy/torch dtypes to target numpy dtypes
        """
        type_map = _DATA_TYPE_MAP.copy()
        if coerce_to_int32:
            type_map[torch.int64] = np.dtype("int32")
            type_map[np.dtype("int64")] = np.dtype("int32")
        if coerce_to_float32:
            type_map[torch.float64] = np.dtype("float32")
            type_map[np.dtype("float64")] = np.dtype("float32")
        return type_map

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
        if isinstance(steps, int):
            pad_first_dim = True
            steps = [steps]
        else:
            pad_first_dim = False

        for name, value in data.items():
            if isinstance(value, torch.Tensor):
                array = value.cpu().detach().numpy()
            else:  # numpy arrays pass through, scalars become 0-d arrays
                array = np.asarray(value)

            if pad_first_dim:
                # pad 1st dim of array with 1
                array = np.expand_dims(array, axis=0)

            if name not in self.array_registry:
                self._initialize_array(name, array)

            self._validate_array(name, array, steps)
            self._serialize_array(name, array, steps)

        self.flush()

    def write_global_array(self, name: str, array: np.ndarray | torch.Tensor) -> None:
        """Write a global array to the trajectory file.

        This function is used to write a global array to the trajectory file.
        """
        if isinstance(array, torch.Tensor):
            array = array.cpu().detach().numpy()

        steps = [0]
        if name not in self.array_registry:
            self._initialize_array(name, array)
        self._validate_array(name, array, steps)
        self._serialize_array(name, array, steps)

    def _initialize_array(self, name: str, array: np.ndarray) -> None:
        """Initialize a single array and add it to the registry.

        Creates a new array in the HDF5 file and registers its shape and dtype.

        Args:
            name (str): Name of the array
            array (np.ndarray): Array data to initialize with shape [n_frames, ...]

        Raises:
            ValueError: If the array dtype is not supported
        """
        if array.dtype not in self.type_map:
            raise ValueError(f"Unsupported {array.dtype=}")

        target_dtype = self.type_map[array.dtype]
        self._group("data").create_dataset(
            name,
            shape=(0, *array.shape[1:]),
            maxshape=(None, *array.shape[1:]),
            dtype=target_dtype,
            chunks=_chunk_shape(array.shape[1:], target_dtype.itemsize),
            **self._compression_kwargs,
        )

        self._group("steps").create_dataset(
            name,
            shape=(0,),
            maxshape=(None,),
            dtype=np.int32,
            chunks=_chunk_shape((), np.dtype(np.int32).itemsize),
            **self._compression_kwargs,
        )

        # in the registry we store the shape of the single-frame array
        # because the multi-frame array shape will change over time
        self.array_registry[name] = (array.shape[1:], target_dtype)

    def _validate_array(self, name: str, data: np.ndarray, steps: list[int]) -> None:
        """Validate that the data is compatible with the existing array.

        Checks that the array shape, dtype, and step numbers are compatible with
        the existing array in the file.

        Args:
            name (str): Name of the array
            data (np.ndarray): Array data to validate with shape [n_frames, ...]
            steps (list[int]): Step numbers to validate

        Raises:
            ValueError: If array shape or dtype doesn't match, or if steps aren't
                monotonically increasing
        """
        # Get the registered shape and dtype
        registered_shape, registered_dtype = self.array_registry[name]

        # Validate shape
        if data.shape[1:] != registered_shape:
            # TODO: update this message
            raise ValueError(
                f"Array {name} shape mismatch. Expected {registered_shape}, "
                f"got {data.shape}"
            )

        if data.dtype not in self.type_map:
            raise ValueError(f"Unsupported {data.dtype=}")

        # Compare mapped target dtypes so coerced writes (e.g. float64 -> float32) match
        expected_dtype = self.type_map[data.dtype]
        stored_dtype = self.type_map[registered_dtype]
        if expected_dtype != stored_dtype:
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
        """Whether the underlying HDF5 file handle is currently open.

        Returns:
            bool: True if the file handle is open, False otherwise
        """
        return bool(self._file.id.valid)

    @property
    def filename(self) -> str:
        """The filename of the trajectory file.

        Returns:
            str: Path to the HDF5 file
        """
        return self._filename

    def _serialize_array(self, name: str, data: np.ndarray, steps: list[int]) -> None:
        """Add additional contents to an array already in the registry.

        Appends frames to an existing array and its associated step numbers.

        Args:
            name (str): Name of the array
            data (np.ndarray): Array data to serialize with shape [n_frames, ...]
            steps (list[int]): Step numbers for the frames

        Raises:
            ValueError: If number of steps doesn't match number of frames
            TypeError: If the underlying datasets are not resizable along axis 0
        """
        if len(steps) > 1 and data.shape[0] != len(steps):
            raise ValueError(
                f"Number of steps {len(steps)} must match the number of frames "
                f"{data.shape[0]} for array {name}"
            )

        data_node = self._dataset(f"/data/{name}")
        steps_node = self._dataset(f"/steps/{name}")
        if not _is_resizable(data_node) or not _is_resizable(steps_node):
            raise TypeError(
                f"Datasets for '{name}' must be chunked and resizable along axis 0"
            )

        steps_array = np.asarray(steps, dtype=np.int32)
        old_data_len = data_node.shape[0]
        old_steps_len = steps_node.shape[0]
        try:
            data_node.resize(old_data_len + data.shape[0], axis=0)
            data_node[old_data_len:] = data
            steps_node.resize(old_steps_len + len(steps_array), axis=0)
            steps_node[old_steps_len:] = steps_array
        except Exception:
            # Keep /data and /steps lengths synchronized if writing fails mid-append
            if data_node.shape[0] != old_data_len:
                data_node.resize(old_data_len, axis=0)
            if steps_node.shape[0] != old_steps_len:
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

        node = self._dataset(f"/data/{name}")
        arr = np.asarray(node[start:stop:step])
        return arr.astype(np.bool_) if _is_pytables_bool_dataset(node) else arr

    def get_steps(
        self,
        name: str,
    ) -> np.ndarray:
        """Get the steps for an array.

        Retrieves the simulation step numbers associated with frames in an array.

        Args:
            name (str): Name of the array

        Returns:
            np.ndarray: Array of step numbers with shape [n_selected_frames]
        """
        return np.asarray(self._dataset(f"/steps/{name}")[:])

    @property
    def last_step(self) -> int | None:
        """The last step number from the trajectory.

        Retrieves the last time step recorded in the trajectory based
        on the "positions" array.

        Returns:
            int | None: The last recorded step number, or None if no data exists
        """
        if not self.array_registry or "positions" not in self.array_registry:
            return None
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
        """Get a string representation of the trajectory.

        Returns:
            str: Summary of arrays in the file including shapes and dtypes
        """
        # summarize arrays and steps in the file
        summary = ["Arrays in file:"]
        for name, node in self._group("data").items():
            if not isinstance(node, h5py.Dataset):
                continue
            steps = node.shape[0]
            shape = node.shape[1:]
            dtype = _dataset_dtype(node)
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
        # TODO: consider changing this reporting later

        # we wrap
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

        # Initialize data dictionary with required arrays
        data = {
            "positions": torch.stack([s.positions for s in state]),
        }

        # Add optional arrays based on flags
        # Define optional arrays to save based on flags
        optional_arrays = {
            "velocities": save_velocities,
            "forces": save_forces,
        }
        # Loop through optional arrays and add them if requested
        for array_name, should_save in optional_arrays.items():
            if should_save:
                if not hasattr(state[0], array_name):
                    raise ValueError(
                        f"{array_name.capitalize()} can only be saved "
                        f"if included in the state being reported."
                    )
                data[array_name] = torch.stack([getattr(s, array_name) for s in state])

        # Handle cell and masses based on variable flags
        if variable_cell:
            data["cell"] = torch.cat([s.cell for s in state])
        elif "cell" not in self.array_registry:  # Save cell only for first frame
            # we but cell in list because it doesn't need to be padded
            self.write_arrays({"cell": state[0].cell}, [0])

        if variable_masses:
            data["masses"] = torch.stack([s.masses for s in state])
        elif "masses" not in self.array_registry:  # Save masses only for first frame
            self.write_arrays({"masses": state[0].masses}, 0)

        if variable_atomic_numbers:
            data["atomic_numbers"] = torch.stack([s.atomic_numbers for s in state])
        elif "atomic_numbers" not in self.array_registry:
            # Save atomic numbers only for first frame
            self.write_arrays({"atomic_numbers": state[0].atomic_numbers}, 0)

        if "pbc" not in self.array_registry:
            self.write_global_array("pbc", state[0].pbc.reshape(-1))

        # Write all arrays to file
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
        arrays: dict[str, np.ndarray] = {}

        # Get required data
        if "positions" not in self.array_registry:
            keys = list(self.array_registry)
            raise ValueError(
                f"Positions not found in trajectory so cannot get structure. Have {keys=}"
            )

        # check length of positions array
        n_frames = len(self)

        if frame < 0:
            frame = n_frames + frame

        if frame > n_frames:
            raise ValueError(f"{frame=} is out of range. Total frames: {n_frames:,}")

        arrays["positions"] = self.get_array("positions", start=frame, stop=frame + 1)[0]

        def get_frame_prop(prop: str) -> np.ndarray:
            idx = frame if self._dataset(f"/data/{prop}").shape[0] > 1 else 0
            return self.get_array(prop, start=idx, stop=idx + 1)[0]

        arrays["cell"] = np.expand_dims(get_frame_prop("cell"), axis=0)
        arrays["atomic_numbers"] = get_frame_prop("atomic_numbers")
        arrays["masses"] = get_frame_prop("masses")
        arrays["pbc"] = self.get_array("pbc", start=0, stop=3)

        return arrays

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
            masses=torch.tensor(arrays.get("masses", None), device=device, dtype=dtype),
            cell=torch.tensor(arrays["cell"], device=device, dtype=dtype),
            pbc=torch.tensor(arrays["pbc"], device=device, dtype=torch.bool),
            atomic_numbers=torch.tensor(
                arrays["atomic_numbers"], device=device, dtype=torch.int
            ),
        )

    @property
    def metadata(self) -> dict[str, Any]:
        """Metadata for the trajectory."""
        attrs = self._group("metadata").attrs
        is_pytables_file = "PYTABLES_FORMAT_VERSION" in self._file.attrs
        return {
            name: _normalize_attr_value(value)
            for name, value in attrs.items()
            if not (is_pytables_file and name in _PYTABLES_SYSTEM_ATTRS)
        }

    def close(self) -> None:
        """Close the HDF5 file handle.

        Ensures all data is written to disk and releases the file handle.
        """
        if self.is_open:
            self._file.close()

    def __enter__(self) -> Self:
        """Support the context manager protocol.

        Returns:
            TorchSimTrajectory: The trajectory instance
        """
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Support the context manager protocol.

        Closes the file when exiting the context.

        Args:
            *exc_info: Exception information
        """
        self.close()

    def flush(self) -> None:
        """Write all buffered data to the disk file.

        Forces any pending data to be written to the physical storage.
        """
        if self.is_open:
            self._file.flush()

    def __len__(self) -> int:
        """Get the number of frames in the trajectory.

        Returns:
            int: Number of frames in the trajectory
        """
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

        # Create ASE trajectory
        traj = Trajectory(filename, mode="w")

        # Write each frame
        for frame in range(len(self)):
            atoms = self.get_atoms(frame)
            traj.write(atoms)

        traj.close()
        return Trajectory(filename, mode="r")  # Reopen in read mode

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
        # Compute target lengths and verify resizability before mutating any dataset
        plan: list[tuple[h5py.Dataset, h5py.Dataset, int]] = []
        for name in self.array_registry:
            steps_node = self._dataset(f"/steps/{name}")
            steps_data = np.asarray(steps_node[:])
            if set(steps_data) == {0}:
                continue  # skip global arrays
            data_node = self._dataset(f"/data/{name}")
            if not _is_resizable(data_node) or not _is_resizable(steps_node):
                raise TypeError(
                    f"Datasets for '{name}' must be chunked and resizable along axis 0"
                )
            # Find the index where the step is less than or equal to the desired step
            indices = np.where(steps_data <= step)[0]
            # +1 because we want to include this index; an array written entirely
            # after `step` is emptied.
            length = int(indices[-1]) + 1 if len(indices) else 0
            plan.append((data_node, steps_node, length))

        for data_node, steps_node, length in plan:
            data_node.resize(length, axis=0)
            steps_node.resize(length, axis=0)

        self.flush()
