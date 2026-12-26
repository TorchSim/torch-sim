"""Read and write HDF5 trajectory files. See torch_sim.recording for schedules."""

import bisect
import contextlib
import functools
import itertools
import json
import math
import os
import pathlib
from collections.abc import Collection, Generator
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import h5py
import numpy as np
import torch

from torch_sim import h5md
from torch_sim.state import SimState


if TYPE_CHECKING:
    from collections.abc import Mapping

    from ase import Atoms
    from numpy.typing import ArrayLike

_DTYPE_NAMES = ("float32", "float64", "int32", "int64", "bool")
# numpy and torch dtypes, and bool, mapped to the numpy dtype they are stored as
_DATA_TYPE_MAP: dict[Any, np.dtype[Any]] = {
    **{np.dtype(name): np.dtype(name) for name in _DTYPE_NAMES},
    **{getattr(torch, name): np.dtype(name) for name in _DTYPE_NAMES},
    bool: np.dtype("bool"),
}
_PYTABLES_SYSTEM_ATTRS = frozenset({"CLASS", "FILTERS", "TITLE", "VERSION"})
_TARGET_CHUNK_BYTES = 65_536


def _dataset_dtype(node: h5py.Dataset) -> np.dtype[Any]:
    """Logical numpy dtype of a dataset: PyTables stores bools as 1-byte BITFIELDs."""
    if isinstance(node.id.get_type(), h5py.h5t.TypeBitfieldID):
        return np.dtype("bool")
    return np.dtype(node.dtype.name)  # native byte order, as written


def _to_numpy(value: torch.Tensor | np.ndarray | np.generic) -> np.ndarray:
    """Convert to a NumPy array, 0-dimensional for scalars."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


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


def _chunk_shape(
    frame_shape: tuple[int, ...], itemsize: int, max_frames: int
) -> tuple[int, ...]:
    """Choose a frame-aligned chunk shape targeting ~64 KiB, capped at max_frames."""
    frame_bytes = math.prod(frame_shape) * itemsize
    chunk_frames = min(max_frames, max(1, _TARGET_CHUNK_BYTES // frame_bytes))
    return (chunk_frames, *frame_shape)


@contextlib.contextmanager
def _new_file(filename: str | pathlib.Path) -> Generator[None]:
    """Create an empty HDF5 file, never an existing one, and remove it on failure."""
    h5py.File(filename, "x").close()  # atomic, so it can't remove another's file
    try:
        yield
    except BaseException:
        os.remove(filename)
        raise


class _ArrayFile:
    """HDF5 file of arrays at ``/data/<name>`` that grow along their first axis.

    The entries at ``/<index group>/<name>`` say what each part of an array belongs to.
    """

    _index_group: ClassVar[str]
    _index_shape: ClassVar[tuple[int, ...]] = ()  # of one entry
    _compressed_groups: ClassVar[tuple[str, ...]] = ("data", "steps")
    _title: ClassVar[str]
    _hint: ClassVar[str]  # what to do with a file of the other subclass
    _max_chunk_frames: ClassVar[int] = 1024
    _file_options: ClassVar[dict[str, Any]] = {}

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
        creates = mode == "w" or (mode == "a" and not filename.is_file())
        # Files remember their free space, or each compressed chunk that is rewritten
        # after reopening the file (a frame appended) would leave its old copy behind
        self._file = (
            h5py.File(
                self._filename,
                mode="w" if mode == "w" else "x",
                **self._file_options,
                fs_strategy="fsm",
                fs_persist=True,
                fs_threshold=1,
            )
            if creates
            else h5py.File(self._filename, mode=mode)
        )
        # datasets are cached: reopening one per call drops its chunk cache
        self._datasets: dict[str, h5py.Dataset] = {}
        try:
            if "header" not in self._file:
                self._initialize_header(metadata_attrs)
            if self._index_group not in self._file:
                raise ValueError(  # noqa: TRY301
                    f"{self._filename!r} {self._hint}"
                )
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
        """Create the header, metadata, data and index groups of a new file."""
        if self._file.mode == "r":
            raise ValueError(f"Trajectory file {self.filename!r} has no 'header' group")
        # create every group before writing attributes, which may reject values
        for group in ("header", "metadata", "data", self._index_group):
            self._file.create_group(group)
        self._file["header"].attrs.update({"program": "TorchSim", "title": self._title})
        self._file["metadata"].attrs.update(metadata_attrs)

    def _initialize_array(self, name: str, data: np.ndarray) -> None:
        """Create the datasets for valid ``data`` [n_frames, ...] of a new array."""
        if name not in self.array_registry:
            self._create_array(name, data.shape[1:], self.type_map[data.dtype])

    def _create_array(self, name: str, shape: tuple[int, ...], dtype: np.dtype) -> None:
        """Create empty datasets for frames of a shape, and for their index entries."""
        # frames grow along the first, unlimited axis of both datasets
        for group, frame_shape, item_type in (
            ("data", shape, dtype),
            (self._index_group, self._index_shape, np.dtype(np.int32)),
        ):
            self._file[group].create_dataset(
                name,
                shape=(0, *frame_shape),
                maxshape=(None, *frame_shape),
                dtype=item_type,
                chunks=_chunk_shape(
                    frame_shape, item_type.itemsize, self._max_chunk_frames
                ),
                **(self._compression_kwargs if group in self._compressed_groups else {}),
            )

        # in the registry we store the shape of the single-frame array
        # because the multi-frame array shape will change over time
        self.array_registry[name] = (shape, dtype)

    def _validate_array(self, name: str, data: np.ndarray, index: "ArrayLike") -> None:
        """Check ``data`` [n_frames, ...] and its ``index`` entries fit array ``name``."""
        if data.dtype not in self.type_map:
            raise ValueError(f"Unsupported array.dtype={data.dtype}")
        dtype = self.type_map[data.dtype]
        if name in self.array_registry:
            registered_shape, registered_dtype = self.array_registry[name]
            if data.shape[1:] != registered_shape:
                raise ValueError(
                    f"Array {name} shape mismatch. Expected {registered_shape}, "
                    f"got {data.shape}"
                )
            # Compare mapped dtypes so coerced writes (e.g. float64 -> float32) match
            if dtype != self.type_map[registered_dtype]:
                raise ValueError(
                    f"Array {name} dtype mismatch. Cannot convert {data.dtype} "
                    f"to match stored dtype {registered_dtype}"
                )
            dtype = registered_dtype
        elif "/" in name:
            raise ValueError(f"Array {name=} must not contain '/'")
        elif 0 in data.shape[1:]:
            raise ValueError(f"Array {name} has an empty frame shape {data.shape[1:]}")

        int32_info, entries = np.iinfo(np.int32), np.asarray(index)
        if entries.size and max(-1 - entries.min(), entries.max()) > int32_info.max:
            raise OverflowError(
                f"Step values must fit in int32 [{int32_info.min}, {int32_info.max}]"
            )
        narrows = data.dtype == np.int64 and dtype == np.int32 and data.size
        if narrows and max(-1 - int(data.min()), int(data.max())) > int32_info.max:
            raise OverflowError(f"Values of array {name} must fit in int32")

    def _check_same(self, name: str, values: np.ndarray, expected: np.ndarray) -> None:
        """Raise if a static array of a frame isn't the one on file."""
        # either may have been rounded to float32
        if expected.shape != values.shape or not np.allclose(
            values, expected, rtol=1e-6, atol=1e-6
        ):
            hint = "" if name == "pbc" else f", or save all with variable_{name}=True"
            raise ValueError(
                f"{self._filename} stores other {name} than a frame to append. Check "
                f"that the frames belong to the file's systems{hint}."
            )

    def _extend(self, node: h5py.Dataset, values: np.ndarray) -> None:
        """Append rows to a dataset."""
        node.resize(len(node) + len(values), axis=0)
        node[len(node) - len(values) :] = values

    @property
    def is_open(self) -> bool:
        """Whether the underlying HDF5 file handle is currently open."""
        return bool(self._file)  # h5py handles are falsy once closed

    @property
    def filename(self) -> str:
        """Path to the HDF5 file."""
        return self._filename

    def _serialize_array(self, name: str, data: np.ndarray, index: "ArrayLike") -> None:
        """Append valid ``data`` [n_frames, ...] and its ``index`` entries to an array."""
        data_node = self._dataset(f"/data/{name}")
        index_node = self._dataset(f"/{self._index_group}/{name}")
        old_lengths = len(data_node), len(index_node)
        try:
            for node, values in ((data_node, data), (index_node, np.asarray(index))):
                self._extend(node, values)
        except BaseException:  # incl. KeyboardInterrupt
            # roll back so an array and its index keep matching lengths
            for node, length in zip((data_node, index_node), old_lengths, strict=True):
                node.resize(length, axis=0)
            raise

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


class TorchSimTrajectory(_ArrayFile):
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
            atoms = traj.get_atoms(frame=-1)  # Last frame, with momenta if saved
            structure = traj.get_state(frame=-1).to_structures()[0]  # pymatgen
            # ASE trajectory file of all frames
            ase.io.write("output.traj", [traj.get_atoms(idx) for idx in range(len(traj))])
    """

    _index_group = "steps"
    _title = "TorchSim Trajectory"
    _hint = (
        "holds several systems, open it with BatchTrajectory, or a recording with "
        "their number"
    )

    @functools.cached_property
    def _static_arrays(self) -> dict[str, np.ndarray]:
        """Static arrays on file that frames were compared with."""
        return {}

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
            array = _to_numpy(value)
            if pad_first_dim:
                array = np.expand_dims(array, axis=0)
            if array.shape[:1] != (len(steps),):
                raise ValueError(
                    f"Number of steps {len(steps)} must match the number of frames "
                    f"in array {name} of shape {array.shape}"
                )
            self._append(name, array, steps)

        self.flush()

    def write_global_array(self, name: str, array: np.ndarray | torch.Tensor) -> None:
        """Write an array that holds for the whole trajectory, labeled step 0."""
        self._append(name, _to_numpy(array), [0])
        self.flush()

    def _append(self, name: str, array: np.ndarray, steps: list[int]) -> None:
        """Append ``array`` [n_frames, ...], creating its datasets if it is new."""
        self._validate_array(name, array, steps)
        # Validate step monotonicity, against stored steps via O(1) tail lookup
        if any(later <= step for step, later in itertools.pairwise(steps)):
            raise ValueError(f"{steps=} must increase for array {name}")
        last_step = self.last_step_of(name)
        if last_step is not None and steps[0] <= last_step:
            raise ValueError(
                f"{steps[0]=} must be greater than the last recorded "
                f"step {last_step} for array {name}"
            )
        self._initialize_array(name, array)
        self._serialize_array(name, array, steps)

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
    def completed_step(self) -> int | None:
        """Last step explicitly marked complete, even between sample intervals."""
        value = self._file["header"].attrs.get("completed_step")
        return int(value) if value is not None else None

    @property
    def last_written_step(self) -> int | None:
        """Latest sample or completed runner step, including strict sparse schedules."""
        completed = self.completed_step
        steps = [
            step
            for key in self.array_registry
            if (step := self.last_step_of(key)) is not None
        ]
        if completed is not None:
            steps.append(completed)
        return max(steps, default=None)

    def mark_completed(self, step: int) -> None:
        """Save the resume point even when no quantity was due on the final step."""
        self._file["header"].attrs["completed_step"] = step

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

        # Static arrays are saved for the first frame only, which all others must match
        static = {"pbc": [s.pbc.reshape(-1) for s in state]}
        is_variable = {
            "cell": variable_cell,
            "masses": variable_masses,
            "atomic_numbers": variable_atomic_numbers,
        }
        for name, variable in is_variable.items():
            # drop the single system's cell axis to get one (3, 3) cell per frame
            frames = [s.cell[0] if name == "cell" else getattr(s, name) for s in state]
            # frames are paired by index, so an array can't start or stop varying
            n_stored, n_positions = (
                len(self._dataset(f"/data/{key}")) if key in self.array_registry else 0
                for key in (name, "positions")
            )
            if n_stored != n_positions if variable else n_stored > 1:
                raise ValueError(
                    f"Cannot write {name} as {'variable' if variable else 'static'} "
                    f"after {n_positions} frames that stored it otherwise. Keep "
                    f"variable_{name} as it was or write to a new file."
                )
            if variable:
                data[name] = torch.stack(frames)
            else:
                static[name] = frames

        for name, frames in static.items():
            self._check_static(name, frames)
        for name in static.keys() - self.array_registry.keys():
            if name == "pbc":
                self.write_global_array(name, static[name][0])
            else:
                self.write_arrays({name: static[name][0]}, 0)
        self.write_arrays(data, steps)

    def _check_static(self, name: str, frames: list[torch.Tensor]) -> None:
        """Raise if a frame's static array isn't the stored one, or the first frame's."""
        values = torch.stack(frames).detach().cpu().numpy().reshape(len(frames), -1)
        if name in self.array_registry and name not in self._static_arrays:
            self._static_arrays[name] = self.get_array(name).ravel()
        expected = self._static_arrays.get(name, values[0])
        for frame in values:
            self._check_same(name, frame, expected)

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

    def get_atoms(self, frame: int = -1, **kwargs: Any) -> "Atoms":
        """Get an ASE Atoms object for a given frame.

        Converts the state at the specified frame to an ASE Atoms object
        for analysis and visualization. Velocities saved at the frame's step
        become the momenta of the atoms.

        Args:
            frame (int): Frame index to retrieve (-1 for last frame)
            **kwargs: Additional keyword arguments passed to `state_to_atoms`.

        Returns:
            Atoms: ASE Atoms object for the specified frame

        Raises:
            ImportError: If ASE is not installed
        """
        from torch_sim.io import state_to_atoms

        atoms = state_to_atoms(
            self.get_state(frame, device=torch.device("cpu")), **kwargs
        )[0]
        if "velocities" in self.array_registry:
            # velocities may be saved at fewer steps than positions, so match by step
            step = self._dataset("/steps/positions")[frame]
            velocity_steps = self._dataset("/steps/velocities")
            idx = bisect.bisect_left(velocity_steps, step)
            if idx < len(velocity_steps) and velocity_steps[idx] == step:
                velocities = self.get_array("velocities", start=idx, stop=idx + 1)[0]
                atoms.set_velocities(velocities)
        return atoms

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

    def __len__(self) -> int:
        """Number of positions frames in the trajectory."""
        if "positions" not in self.array_registry:
            return 0
        return int(self._dataset("/data/positions").shape[0])

    def write_h5md(
        self,
        filename: str | pathlib.Path,
        *,
        timestep: float,
        author: str = "unknown",
        allow_other_steps: bool | Collection[str] = False,
    ) -> None:
        """Export to a new H5MD file, e.g. for analysis with MDAnalysis.

        Positions, cells, velocities, forces, masses and atomic numbers go to the
        particle group ``trajectory``, in Å, ps, amu and kJ/(mol·Å). Other arrays
        become observables without units, and global arrays and single frames at
        step 0 parameters. Cells are rotated to have a along x and b in the xy plane,
        as MDAnalysis assumes, together with positions, velocities and forces, while
        observables such as stresses keep their axes. Left-handed cells come out
        mirrored. MDAnalysis reads no box for cells with fewer than three vectors.

        Args:
            filename (str | pathlib.Path): Path of the file, which must not exist yet
            timestep (float): Duration of one step in ps
            author (str): Name stored as the file's author
            allow_other_steps (bool | Collection[str]): Names of arrays to export
                although they are saved at other steps than the positions, e.g.
                energies recorded more often than frames, or True for all. This is
                valid H5MD, but MDAnalysis pairs velocities, forces and observables
                with the positions by frame index, so it misreads them or fails.

        Raises:
            FileExistsError: If the file exists
            ValueError: If the trajectory holds no states or saves them globally, has
                arrays at other steps than the positions that ``allow_other_steps``
                doesn't allow, has no cell at the steps of velocities or forces, or
                ``allow_other_steps`` names arrays it doesn't have
        """
        with _new_file(filename), h5py.File(filename, "a") as file:
            h5md.write_h5md(
                self,
                file,
                timestep=timestep,
                author=author,
                allow_other_steps=allow_other_steps,
            )

    @classmethod
    def from_h5md(
        cls, filename: str | pathlib.Path, destination: str | pathlib.Path
    ) -> Self:
        """Import an H5MD file with one particle group into a new trajectory file.

        Species must be atomic numbers, and states can only be read back if the file
        has species and masses. Other elements of the particles, parameters and
        observables become arrays of their names, with the names of their subgroups
        and an underscore in front. Only steps are kept, not times.

        Args:
            filename (str | pathlib.Path): Path of the H5MD file
            destination (str | pathlib.Path): Path of the trajectory file to create,
                which must not exist yet

        Returns:
            TorchSimTrajectory: The new trajectory, opened for reading

        Raises:
            FileExistsError: If the destination exists
            ValueError: If the file can't be converted faithfully, e.g. with several
                particle groups, unknown units, or a cell at other steps than the
                positions
        """
        with (
            h5py.File(filename, "r") as file,
            _new_file(destination),
            cls(destination, mode="a", coerce_to_float32=False) as trajectory,
        ):
            h5md.read_h5md(file, trajectory)
        return cls(destination)

    def truncate_to_step(self, step: int) -> None:
        """Truncate the trajectory to a specified step.

        **WARNING**: This operation is irreversible and will permanently
        modify the trajectory file.

        Removes frames from the end of the trajectory to reduce its length such that the
        last logged step is `step`.

        Args:
            step (int): Desired last step of the trajectory after truncation. If the
                file has frames but none at this step, a run resumes from the last
                frame before it.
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

        if "completed_step" in self._file["header"].attrs:
            if self.last_step in {None, step}:
                self.mark_completed(step)
            else:  # there is no frame to continue from at `step`
                del self._file["header"].attrs["completed_step"]
        self.flush()
