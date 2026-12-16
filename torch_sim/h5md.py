"""Convert trajectories to and from H5MD 1.1 files with one group of particles.

See https://h5md.nongnu.org. ``TorchSimTrajectory.write_h5md`` and
``TorchSimTrajectory.from_h5md`` are the entry points. Positions, velocities, forces and
the cell carry units that MDAnalysis reads too. Species are atomic numbers.
"""

import math
from collections.abc import Iterator
from importlib.metadata import version
from typing import TYPE_CHECKING

import h5py
import numpy as np

from torch_sim.units import BaseConstant, MetalUnits


if TYPE_CHECKING:
    from torch_sim.trajectory import TorchSimTrajectory

_EV_TO_KJ_MOL = BaseConstant.e * BaseConstant.n_av / 1000
# H5MD element of each state array
_ELEMENTS = {
    "positions": "position",
    "velocities": "velocity",
    "forces": "force",
    "masses": "mass",
    "atomic_numbers": "species",
}
# Factors from H5MD to native units. The first unit of each array is the exported one.
_UNITS: dict[str, dict[str, float]] = {
    "positions": {"Angstrom": 1, "nm": 10, "pm": 0.01},
    "velocities": {
        "Angstrom ps-1": MetalUnits.velocity,
        "Angstrom fs-1": 1000 * MetalUnits.velocity,
        "nm ps-1": 10 * MetalUnits.velocity,
    },
    # MDAnalysis doesn't know eV Angstrom-1
    "forces": {
        "kJ mol-1 Angstrom-1": 1 / _EV_TO_KJ_MOL,
        "kJ mol-1 nm-1": 0.1 / _EV_TO_KJ_MOL,
        "eV Angstrom-1": 1,
    },
    "masses": {"u": 1, "amu": 1, "Da": 1, "g mol-1": 1},
}
_UNITS["cell"] = _UNITS["positions"]


def _chunks(data: h5py.Dataset) -> Iterator[slice]:
    """Slices of at most 8 MiB, or one frame, so long trajectories fit in memory.

    Yields:
        slice: Consecutive frames
    """
    frame_bytes = math.prod(data.shape[1:]) * data.dtype.itemsize
    n_frames = max(1, (8 << 20) // max(1, frame_bytes))
    for start in range(0, len(data), n_frames):
        yield slice(start, start + n_frames)


def _unit_factor(name: str, data: h5py.Dataset) -> float:
    """Factor from the unit of an H5MD dataset to the native one."""
    unit = data.attrs.get("unit")
    if isinstance(unit, bytes):
        unit = unit.decode()
    if unit not in _UNITS[name]:
        raise ValueError(
            f"H5MD {data.name} has unit {unit!r}, expected one of {list(_UNITS[name])}"
        )
    return _UNITS[name][unit]


def write_h5md(
    trajectory: "TorchSimTrajectory", file: h5py.File, *, timestep: float, author: str
) -> None:
    """Fill an empty H5MD file, see ``TorchSimTrajectory.write_h5md``."""
    if missing := {"positions", "cell", "pbc"} - trajectory.array_registry.keys():
        raise ValueError(
            f"H5MD needs trajectories with states, missing {sorted(missing)}"
        )
    source = trajectory._file  # noqa: SLF001
    file.create_group("h5md").attrs["version"] = [1, 1]
    file.create_group("h5md/author").attrs["name"] = np.bytes_(author.encode())
    file.create_group("h5md/creator").attrs.update(
        name=np.bytes_("TorchSim"), version=np.bytes_(version("torch-sim-atomistic"))
    )
    file.create_group("h5md/modules/units").attrs["version"] = [1, 0]

    def write_series(parent: h5py.Group, key: str, name: str) -> h5py.Group:
        """Write an array as the value, step and time of an H5MD element."""
        data, element = source[f"data/{name}"], parent.create_group(key)
        steps = element["step"] = source[f"steps/{name}"][:]
        element["time"] = steps * timestep
        element["time"].attrs["unit"] = "ps"
        unit, factor = next(iter(_UNITS.get(name, {"": 1}).items()))
        value = element.create_dataset(
            "value",
            data.shape,
            data.dtype,
            maxshape=data.maxshape,
            chunks=data.chunks,
            compression="gzip",
        )
        for frames in _chunks(data):
            value[frames] = data[frames] if factor == 1 else data[frames] / factor
        if unit:
            # a variable-length string, since MDAnalysis rejects fixed-length ones
            value.attrs["unit"] = unit
        return element

    particles = file.create_group("particles/all")
    position = write_series(particles, "position", "positions")
    pbc = source["data/pbc"][:].reshape(3)
    box = particles.create_group("box")
    box.attrs["dimension"] = 3
    box.attrs["boundary"] = np.where(pbc, b"periodic", b"none")
    # MDAnalysis needs one cell per frame, also if it is constant. Rows are the vectors.
    cells, n_frames = source["data/cell"][:].swapaxes(-1, -2), len(position["step"])
    if len(cells) > 1 and not np.array_equal(source["steps/cell"], position["step"]):
        raise ValueError("H5MD needs the cell at the same steps as the positions")
    edges = box.create_group("edges")
    edges["value"] = np.broadcast_to(cells, (n_frames, 3, 3))
    edges["value"].attrs["unit"] = "Angstrom"
    edges["step"], edges["time"] = position["step"], position["time"]  # hard links

    for name in trajectory.array_registry.keys() - {"positions", "cell", "pbc"}:
        data, steps = source[f"data/{name}"], source[f"steps/{name}"]
        key = _ELEMENTS.get(name, name)
        parent = file.require_group("observables") if key == name else particles
        # constant species, masses and global arrays have no steps in H5MD
        if name in {"masses", "atomic_numbers"} and len(data) == 1:
            parent[key] = data[0]
            if name == "masses":
                parent[key].attrs["unit"] = "u"
        elif len(steps) < len(data):
            parent[key] = data[:]
        else:
            write_series(parent, key, name)


def _axis(data: h5py.Dataset, n_frames: int) -> np.ndarray:
    """Steps of all frames, stored one by one or as an interval and offset."""
    if data.ndim == 0:
        return data.attrs.get("offset", 0) + np.arange(n_frames) * data[()]
    return data[:]


def _read_element(
    trajectory: "TorchSimTrajectory", name: str, element: h5py.Group | h5py.Dataset
) -> None:
    """Copy a constant or time-dependent H5MD element to the array ``name``."""
    if name in trajectory.array_registry:
        raise ValueError(f"H5MD {element.name} clashes with the array {name!r}")
    data = element if isinstance(element, h5py.Dataset) else element["value"]
    factor = _unit_factor(name, data) if name in _UNITS else 1

    def convert(values: np.ndarray) -> np.ndarray:
        """Convert frames [n_frames, ...] to native types, units and cells."""
        if values.dtype.kind in "iu":
            values = values.astype(np.int64)
        if name == "cell":  # the lengths of an orthogonal cell, or vectors as rows
            if values.shape[1:] == (3,):
                values = values[:, None] * np.eye(3)
            values = values.swapaxes(-1, -2)
        return values if factor == 1 else values * factor

    if isinstance(element, h5py.Dataset):
        values = np.asarray(data[()])
        if name in _UNITS or name in _ELEMENTS or values.ndim == 0:
            trajectory.write_arrays({name: convert(values[None])}, [0])
        else:
            trajectory.write_global_array(name, convert(values))
        return
    steps = _axis(element["step"], len(data))
    if len(steps) != len(data) or (np.diff(steps) <= 0).any():
        raise ValueError(f"H5MD {element.name} needs one increasing step per frame")
    for frames in _chunks(data):
        trajectory.write_arrays({name: convert(data[frames])}, steps[frames].tolist())


def _read_box(trajectory: "TorchSimTrajectory", box: h5py.Group) -> None:
    """Copy the periodicity and the cell, which is zero if the file has none."""
    pbc = np.asarray(box.attrs["boundary"], dtype="S") == b"periodic"
    trajectory.write_global_array("pbc", pbc)
    if "edges" in box:
        _read_element(trajectory, "cell", box["edges"])
    elif pbc.any():
        raise ValueError("H5MD box has periodic boundaries but no edges")
    else:
        trajectory.write_arrays({"cell": np.zeros((3, 3))}, 0)


def _check_shapes(trajectory: "TorchSimTrajectory") -> None:
    """Check that all particle arrays hold the same atoms in three dimensions."""
    n_atoms = trajectory.array_registry["positions"][0][0]
    for name, (shape, _) in trajectory.array_registry.items():
        per_atom = () if name in {"masses", "atomic_numbers"} else (3,)
        if shape != (n_atoms, *per_atom):
            raise ValueError(f"Unexpected shape {shape} of one frame of H5MD {name}")


def read_h5md(file: h5py.File, trajectory: "TorchSimTrajectory") -> None:
    """Fill an empty trajectory, see ``TorchSimTrajectory.from_h5md``."""
    groups = list(file.get("particles", ()))
    if "h5md" not in file or len(groups) != 1:
        raise ValueError(f"Expected an H5MD file with one particle group, got {groups}")
    particles = file["particles"][groups[0]]
    if "value" in particles.get("id", ()):
        raise ValueError("H5MD particles that change their order are not supported")
    if "position" not in particles:
        raise ValueError(f"H5MD {particles.name} has no positions")
    for name, key in _ELEMENTS.items():
        if key in particles:
            _read_element(trajectory, name, particles[key])
    _check_shapes(trajectory)
    _read_box(trajectory, particles["box"])
    for name, element in file.get("observables", {}).items():
        if isinstance(element, h5py.Dataset) or "value" in element:
            _read_element(trajectory, name, element)
        else:  # observables of one particle group
            for key, nested in element.items():
                _read_element(trajectory, f"{name}_{key}", nested)
