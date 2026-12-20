"""Convert trajectories to and from H5MD 1.1 files with one group of particles.

See https://h5md.nongnu.org. ``TorchSimTrajectory.write_h5md`` and
``TorchSimTrajectory.from_h5md`` are the entry points. Positions, velocities, forces and
the cell carry units that MDAnalysis reads too. Species are atomic numbers.
"""

import math
from importlib.metadata import version
from typing import TYPE_CHECKING

import h5py
import numpy as np

from torch_sim.units import BaseConstant, MetalUnits


if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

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
    "positions": {"Angstrom": 1, "nm": 10},
    "velocities": {
        "Angstrom ps-1": float(MetalUnits.velocity),
        "nm ps-1": 10 * MetalUnits.velocity,
    },
    # MDAnalysis doesn't know eV Angstrom-1
    "forces": {
        "kJ mol-1 Angstrom-1": 1 / _EV_TO_KJ_MOL,
        "kJ mol-1 nm-1": 0.1 / _EV_TO_KJ_MOL,
    },
    "masses": {"u": 1},
}
_UNITS["cell"] = _UNITS["positions"]
# arrays that H5MD particle elements fill, which no other H5MD data may overwrite
_STATE_ARRAYS = {*_ELEMENTS, "cell", "pbc"}
_NAMES = {key: name for name, key in _ELEMENTS.items()}


def _chunks(data: h5py.Dataset) -> list[slice]:
    """Slices of at most 8 MiB, or one frame, so long trajectories fit in memory."""
    frame_bytes = math.prod(data.shape[1:]) * data.dtype.itemsize
    n_frames = max(1, (8 << 20) // max(1, frame_bytes))
    return [slice(start, start + n_frames) for start in range(0, len(data), n_frames)]


def _unit_factor(name: str, data: h5py.Dataset) -> float:
    """Factor from the unit of an H5MD dataset to the native one."""
    unit = data.attrs.get("unit")
    if isinstance(unit, bytes):
        unit = unit.decode()
    if not isinstance(unit, str) or unit not in _UNITS[name]:
        raise ValueError(
            f"H5MD {data.name} has unit {unit!r}, expected one of {list(_UNITS[name])}"
        )
    return _UNITS[name][unit]


def _standard_rotations(cells: np.ndarray) -> np.ndarray:
    """Rotations that turn cells (vectors as rows) lower triangular, diagonal >= 0.

    MDAnalysis keeps only the lengths and angles of a cell and assumes this
    orientation, with a along x and b in the xy plane, so other cells would give wrong
    periodic distances there. Cells that have it already get the identity.
    """
    rotation, triangle = np.linalg.qr(cells.swapaxes(-1, -2))
    diagonal = np.diagonal(triangle, axis1=-2, axis2=-1)
    # not np.sign, which would zero the axes that absent cell vectors leave open
    rotation = (
        rotation * np.where(diagonal < 0, -1, 1).astype(rotation.dtype)[..., None, :]
    )
    # The sign of an axis without a cell vector is free: pick the one that turns
    # rather than mirrors, so atoms stay on their side of slabs
    scale = np.linalg.norm(cells, axis=(-2, -1))[..., None]
    free = np.abs(diagonal) <= 1e-10 * scale
    mirrored = np.flatnonzero((np.linalg.det(rotation) < 0) & free.any(axis=-1))
    rotation[mirrored, :, free[mirrored].argmax(axis=-1)] *= -1
    return rotation


def _cell_frames(name: str, cell_steps: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """The frame of the cell at each step of ``name``, which a variable cell must have."""
    if len(cell_steps) == 1:
        return np.zeros(len(steps), dtype=int)
    if len(missing := np.setdiff1d(steps, cell_steps)):
        raise ValueError(
            f"H5MD needs the cell at the steps of {name}, missing {missing[:5].tolist()}"
        )
    return np.searchsorted(cell_steps, steps)


def _write_series(
    element: h5py.Group,
    data: h5py.Dataset,
    times: np.ndarray,
    unit: tuple[str, float] | None,
    rotations: np.ndarray | None,
) -> None:
    """Write frames as the value and time of an H5MD element.

    ``unit`` is the name of the unit to write in and its factor from native units.
    """
    element["time"] = times
    element["time"].attrs["unit"] = "ps"
    value = element.create_dataset(
        "value",
        data.shape,
        data.dtype,
        maxshape=data.maxshape,
        chunks=data.chunks,
        compression="gzip",
        compression_opts=1,
        shuffle=True,
    )
    factor = 1 if unit is None else unit[1]
    for frames in _chunks(data):
        values = data[frames] if rotations is None else data[frames] @ rotations[frames]
        value[frames] = values if factor == 1 else values / factor
    if unit is not None:  # a variable-length string, since MDAnalysis rejects others
        value.attrs["unit"] = unit[0]


def _allowed(
    allow_other_steps: "bool | Collection[str]", names: "Collection[str]"
) -> set[str]:
    """The names of arrays that ``allow_other_steps`` allows, which must exist."""
    if isinstance(allow_other_steps, bool):
        return set(names) if allow_other_steps else set()
    if unknown := (allowed := set(allow_other_steps)) - set(names):
        raise ValueError(f"allow_other_steps names unknown arrays {sorted(unknown)}")
    return allowed


def write_h5md(
    trajectory: "TorchSimTrajectory",
    file: h5py.File,
    *,
    timestep: float,
    author: str,
    allow_other_steps: "bool | Collection[str]",
) -> None:
    """Fill an empty H5MD file, see ``TorchSimTrajectory.write_h5md``."""
    names = trajectory.array_registry.keys()
    if missing := {"positions", "cell", "pbc"} - names:
        raise ValueError(
            f"H5MD needs trajectories with states, missing {sorted(missing)}"
        )
    allowed = _allowed(allow_other_steps, names)
    source = trajectory._file  # noqa: SLF001
    steps = {name: source[f"steps/{name}"][:] for name in names - {"cell", "pbc"}}
    position_steps = steps["positions"]
    lengths = {name: len(source[f"data/{name}"]) for name in steps}
    # Global arrays, and single frames at step 0 such as constant custom arrays, which
    # TorchSim stores alike. MDAnalysis ignores parameters.
    parameters = {
        name
        for name, values in steps.items()
        if len(values) < lengths[name]
        or (
            name not in _ELEMENTS
            and values.tolist() == [0]
            and not np.array_equal(values, position_steps)
        )
    }
    if global_states := sorted(parameters & _ELEMENTS.keys()):
        raise ValueError(f"H5MD needs {global_states} saved per frame, not globally")
    constants = {name for name in ("masses", "atomic_numbers") if lengths.get(name) == 1}
    series = sorted(steps.keys() - parameters - constants)
    others = [name for name in series if not np.array_equal(steps[name], position_steps)]
    if misplaced := sorted({"masses", "atomic_numbers"} & {*others}):
        raise ValueError(f"H5MD {misplaced} must be constant or at the position steps")
    if disallowed := [name for name in others if name not in allowed]:
        raise ValueError(
            f"{disallowed} have other steps than the positions, which MDAnalysis pairs "
            "with them by frame index. Add them to allow_other_steps to export them at "
            "their own steps anyway"
        )
    cells, cell_steps = source["data/cell"][:].swapaxes(-1, -2), source["steps/cell"][:]
    rotations = _standard_rotations(cells)
    cell_frames = {  # vectors turn with the cell at their step, which must exist
        name: _cell_frames(name, cell_steps, steps[name])
        for name in {"positions", "velocities", "forces"} & {*series}
    }

    file.create_group("h5md").attrs["version"] = [1, 1]
    file.create_group("h5md/author").attrs["name"] = np.bytes_(author.encode())
    file.create_group("h5md/creator").attrs.update(
        name=np.bytes_("TorchSim"), version=np.bytes_(version("torch-sim-atomistic"))
    )
    file.create_group("h5md/modules/units").attrs["version"] = [1, 0]
    # named as by MDAnalysis, which only finds atoms in this group without a topology
    particles = file.create_group("particles/trajectory")
    for name in sorted(parameters):
        file.require_group("parameters")[name] = source[f"data/{name}"][:]
    for name in sorted(constants):
        particles[_ELEMENTS[name]] = source[f"data/{name}"][0]
        if name == "masses":
            particles["mass"].attrs["unit"] = "u"
    for name in series:
        parent = particles if name in _ELEMENTS else file.require_group("observables")
        element = parent.create_group(_ELEMENTS.get(name, name))
        element["step"] = steps[name]
        unit = next(iter(_UNITS[name].items())) if name in _UNITS else None
        data = source[f"data/{name}"]
        turns = rotations[cell_frames[name]] if name in cell_frames else None
        _write_series(element, data, steps[name] * timestep, unit, turns)

    box = particles.create_group("box")
    box.attrs["dimension"] = 3
    box.attrs["boundary"] = np.where(
        source["data/pbc"][:].reshape(3), b"periodic", b"none"
    )
    edges, position = box.create_group("edges"), particles["position"]
    # MDAnalysis needs one cell per frame, also if it is constant. Rows are the vectors.
    edges["value"] = np.tril(cells @ rotations)[cell_frames["positions"]]
    edges["value"].attrs["unit"] = "Angstrom"
    edges["step"], edges["time"] = position["step"], position["time"]  # hard links


def _axis(data: h5py.Dataset, n_frames: int) -> np.ndarray:
    """Steps of all frames, stored one by one or as an interval and offset."""
    offset = np.asarray(data.attrs.get("offset", 0))
    if data.dtype.kind not in "iu" or offset.dtype.kind not in "iu":
        raise ValueError(f"H5MD {data.name} needs integer steps and offset")
    if data.ndim == 0:
        return offset + np.arange(n_frames) * data[()]
    return data[:]


def _native(values: np.ndarray, data: h5py.Dataset) -> np.ndarray:
    """Values of ``data`` in native byte order, with integers as int64."""
    values = values.astype(values.dtype.newbyteorder("="))
    if values.dtype.kind in "iu":
        if values.size and values.max() > np.iinfo(np.int64).max:
            raise ValueError(f"H5MD {data.name} has integers above the int64 range")
        values = values.astype(np.int64)
    return values


def _read_element(
    trajectory: "TorchSimTrajectory",
    name: str,
    element: h5py.Group | h5py.Dataset,
    *,
    per_atom: bool,
) -> None:
    """Copy a constant or time-dependent H5MD element to the array ``name``.

    Constant elements of atoms become a frame at step 0, other constant arrays global
    arrays.
    """
    data = element if isinstance(element, h5py.Dataset) else element["value"]
    if data.dtype.kind not in ("iuf" if name in _UNITS else "biuf"):
        raise ValueError(f"H5MD {data.name} has unsupported dtype {data.dtype}")
    factor = _unit_factor(name, data) if name in _UNITS else 1

    def convert(values: np.ndarray) -> np.ndarray:
        """Convert frames [n_frames, ...] to native types, units and cells."""
        values = _native(values, data)
        if name == "cell":  # the lengths of an orthogonal cell, or vectors as rows
            if values.shape[1:] == (3,):
                values = values[:, None] * np.eye(3)
            values = values.swapaxes(-1, -2)
        return values if factor == 1 else values * factor

    if isinstance(element, h5py.Dataset):
        values = np.asarray(data[()])
        if per_atom or values.ndim == 0:
            trajectory.write_arrays({name: convert(values[None])}, [0])
        else:
            trajectory.write_global_array(name, convert(values))
        return
    steps = _axis(element["step"], len(data))
    if not len(data) or len(steps) != len(data) or (np.diff(steps) <= 0).any():
        raise ValueError(f"H5MD {element.name} needs one increasing step per frame")
    for frames in _chunks(data):
        trajectory.write_arrays({name: convert(data[frames])}, steps[frames].tolist())


def _read_box(trajectory: "TorchSimTrajectory", box: h5py.Group) -> None:
    """Copy the periodicity and the cell, which is zero if the file has none."""
    boundary = np.asarray(box.attrs["boundary"], dtype="S")
    if boundary.shape != (3,) or not np.isin(boundary, (b"periodic", b"none")).all():
        raise ValueError(
            "H5MD box boundary must be 'periodic' or 'none' along each of 3 axes, got "
            f"{boundary.tolist()}"
        )
    pbc = boundary == b"periodic"
    trajectory.write_global_array("pbc", pbc)
    if "edges" in box:
        _read_element(trajectory, "cell", box["edges"], per_atom=True)
    elif pbc.any():
        raise ValueError("H5MD box has periodic boundaries but no edges")
    else:
        trajectory.write_arrays({"cell": np.zeros((3, 3))}, 0)


def _check_atoms(trajectory: "TorchSimTrajectory") -> None:
    """Check that the arrays of atoms fit the positions, which ``get_state`` needs.

    All hold the same atoms, the cell has three dimensions, and the cell, masses and
    species are constant or at the steps of the positions.
    """
    registry = trajectory.array_registry
    n_atoms = registry["positions"][0][0]
    vectors, scalars = (n_atoms, 3), (n_atoms,)
    shapes: dict[str, tuple[int, ...]] = {
        **dict.fromkeys(("positions", "velocities", "forces"), vectors),
        **dict.fromkeys(("masses", "atomic_numbers"), scalars),
        "cell": (3, 3),
        "pbc": (),
    }
    for name, (shape, _) in registry.items():
        if shape != shapes.get(name, (n_atoms, *shape[1:])):
            raise ValueError(f"Unexpected shape {shape} of one frame of H5MD {name}")
    position_steps = trajectory.get_steps("positions")
    for name in {"cell", "masses", "atomic_numbers"} & registry.keys():
        steps = trajectory.get_steps(name)
        if len(steps) > 1 and not np.array_equal(steps, position_steps):
            raise ValueError(f"H5MD {name} must be constant or at the position steps")


def _custom_name(
    trajectory: "TorchSimTrajectory", name: str, element: h5py.Group | h5py.Dataset
) -> str:
    """Name of an array that H5MD data other than state elements fill."""
    if name in _STATE_ARRAYS or name in trajectory.array_registry:
        raise ValueError(f"H5MD {element.name} clashes with the array {name!r}")
    return name


def _flatten(
    group: h5py.Group, prefix: str = ""
) -> "Iterator[tuple[str, h5py.Group | h5py.Dataset]]":
    """Elements in a group and its subgroups, such as the observables of particles.

    Yields:
        tuple[str, h5py.Group | h5py.Dataset]: Each element, named after it and the
            subgroups it is in, joined by underscores
    """
    for key, node in group.items():
        if isinstance(node, h5py.Dataset):
            yield f"{prefix}{key}", node
        elif "value" in node or "step" in node:  # an element, which holds datasets
            groups = [child for child in node.values() if isinstance(child, h5py.Group)]
            if "value" not in node or groups:
                raise ValueError(f"H5MD {node.name} needs a value and no subgroups")
            yield f"{prefix}{key}", node
        else:
            yield from _flatten(node, f"{prefix}{key}_")


def read_h5md(file: h5py.File, trajectory: "TorchSimTrajectory") -> None:
    """Fill an empty trajectory, see ``TorchSimTrajectory.from_h5md``."""
    groups = list(file.get("particles", ()))
    if "h5md" not in file or len(groups) != 1:
        raise ValueError(f"Expected an H5MD file with one particle group, got {groups}")
    particles = file["particles"][groups[0]]
    if particles.get("id", getclass=True) is h5py.Group:
        raise ValueError("H5MD particles that change their order are not supported")
    if missing := {"position", "box"} - particles.keys():
        raise ValueError(f"H5MD {particles.name} has no {' or '.join(sorted(missing))}")
    for key, element in particles.items():
        if key not in {"box", "id"}:
            name = _NAMES.get(key) or _custom_name(trajectory, key, element)
            _read_element(trajectory, name, element, per_atom=True)
    _read_box(trajectory, particles["box"])
    _check_atoms(trajectory)
    roots = [root for root in ("parameters", "observables") if root in file]
    if h5py.Dataset in {file.get(root, getclass=True) for root in roots}:
        raise ValueError("H5MD /parameters and /observables must be groups")
    custom = [item for root in roots for item in _flatten(file[root])]
    for key, element in custom:
        name = _custom_name(trajectory, key, element)
        _read_element(trajectory, name, element, per_atom=False)
