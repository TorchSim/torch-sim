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


def _standard_rotations(cells: np.ndarray) -> np.ndarray | None:
    """Rotations that turn cells (vectors as rows) lower triangular, None if all are.

    MDAnalysis keeps only the lengths and angles of a cell and assumes this
    orientation, with a along x and b in the xy plane, so other cells would give wrong
    periodic distances there.
    """
    if not np.triu(cells, 1).any():
        return None
    rotation, triangle = np.linalg.qr(cells.swapaxes(-1, -2))
    # positive cell lengths, so the rotation is improper only for left-handed cells
    return rotation * np.sign(np.diagonal(triangle, axis1=-2, axis2=-1))[..., None, :]


def _frame_rotations(
    rotations: np.ndarray | None, cell_steps: np.ndarray, steps: np.ndarray
) -> np.ndarray | None:
    """The rotation of the cell at each step, which a variable cell must have."""
    if rotations is None:
        return None
    if len(rotations) == 1:
        return np.broadcast_to(rotations, (len(steps), 3, 3))
    frames = np.searchsorted(cell_steps, steps).clip(max=len(cell_steps) - 1)
    if not np.array_equal(cell_steps[frames], steps):
        raise ValueError("H5MD needs the cell at the steps of all atom vectors")
    return rotations[frames]


def _write_series(
    element: h5py.Group,
    data: h5py.Dataset,
    times: np.ndarray,
    units: dict[str, float],
    rotations: np.ndarray | None,
) -> None:
    """Write frames as the value and time of an H5MD element, in the first of units."""
    element["time"] = times
    element["time"].attrs["unit"] = "ps"
    unit, factor = next(iter(units.items()))
    value = element.create_dataset(
        "value",
        data.shape,
        data.dtype,
        maxshape=data.maxshape,
        chunks=data.chunks,
        compression="gzip",
    )
    for frames in _chunks(data):
        values = data[frames] if rotations is None else data[frames] @ rotations[frames]
        value[frames] = values if factor == 1 else values / factor
    if unit:  # a variable-length string, since MDAnalysis rejects fixed-length ones
        value.attrs["unit"] = unit


def write_h5md(
    trajectory: "TorchSimTrajectory", file: h5py.File, *, timestep: float, author: str
) -> None:
    """Fill an empty H5MD file, see ``TorchSimTrajectory.write_h5md``."""
    names = trajectory.array_registry.keys()
    if missing := {"positions", "cell", "pbc"} - names:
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

    cells, cell_steps = source["data/cell"][:].swapaxes(-1, -2), source["steps/cell"][:]
    position_steps = source["steps/positions"][:]
    if len(cells) > 1 and not np.array_equal(cell_steps, position_steps):
        raise ValueError("H5MD needs the cell at the same steps as the positions")
    rotations = _standard_rotations(cells)
    # named as by MDAnalysis, which only finds atoms in this group without a topology
    particles = file.create_group("particles/trajectory")
    for name in names - {"cell", "pbc"}:
        data, steps = source[f"data/{name}"], source[f"steps/{name}"][:]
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
            vectors = name in {"positions", "velocities", "forces"}
            turns = _frame_rotations(rotations, cell_steps, steps) if vectors else None
            element = parent.create_group(key)
            element["step"] = steps
            units = _UNITS.get(name, {"": 1})
            _write_series(element, data, steps * timestep, units, turns)

    box = particles.create_group("box")
    box.attrs["dimension"] = 3
    box.attrs["boundary"] = np.where(
        source["data/pbc"][:].reshape(3), b"periodic", b"none"
    )
    # MDAnalysis needs one cell per frame, also if it is constant. Rows are the vectors.
    if rotations is not None:
        cells = np.tril(cells @ rotations)
    edges = box.create_group("edges")
    edges["value"] = np.broadcast_to(cells, (len(position_steps), 3, 3))
    edges["value"].attrs["unit"] = "Angstrom"
    position = particles["position"]
    edges["step"], edges["time"] = position["step"], position["time"]  # hard links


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
