"""Tests of the H5MD export and import against the file layout, not each other."""

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from torch_sim.integrators import MDState
from torch_sim.trajectory import TorchSimTrajectory
from torch_sim.units import BaseConstant, MetalUnits


CELL = np.array([[3.0, 0.2, 0.3], [0, 4, 0.4], [0, 0, 5]])  # vectors as columns
EV_TO_KJ_MOL = float(BaseConstant.e * BaseConstant.n_av / 1000)


def _write_run(path: Path, *, variable: bool) -> list[MDState]:
    """Write states at steps 0, 10 and 20 and a property at steps 0 and 15."""
    rng = np.random.default_rng(0)
    states = [
        MDState(
            positions=torch.tensor(rng.random((2, 3))),
            momenta=torch.tensor(rng.random((2, 3))),
            forces=torch.tensor(rng.random((2, 3))),
            energy=torch.zeros(1, dtype=torch.float64),
            masses=torch.tensor([1.0, 16.0], dtype=torch.float64),
            atomic_numbers=torch.tensor([1, 8]),
            cell=torch.tensor(CELL * (1 + 0.1 * idx * variable))[None],
            pbc=[True, False, True],
        )
        for idx in range(3)
    ]
    with TorchSimTrajectory(path, mode="w", coerce_to_float32=False) as traj:
        traj.write_state(
            [*states],
            [0, 10, 20],
            save_velocities=True,
            save_forces=True,
            variable_cell=variable,
            variable_masses=variable,
            variable_atomic_numbers=variable,
        )
        traj.write_arrays({"dipole": np.arange(6.0).reshape(2, 3)}, [0, 15])
        traj.write_global_array("labels", np.arange(4))
        traj.write_global_array("seed", np.array([7]))  # alike a frame at step 0
        traj.write_arrays({"charges": np.array([0.4, -0.8])}, 0)  # constant
    return states


@pytest.mark.parametrize("variable", [True, False])
def test_write_and_read_h5md(tmp_path: Path, *, variable: bool) -> None:
    """Exports follow the H5MD layout in their units and re-import without loss."""
    states = _write_run(tmp_path / "run.h5", variable=variable)
    with TorchSimTrajectory(tmp_path / "run.h5") as traj:
        traj.write_h5md(  # the dipole has steps of its own
            tmp_path / "run.h5md",
            timestep=0.002,
            author="Ada",
            allow_other_steps=["dipole"],
        )
        arrays = {key: traj.get_array(key) for key in traj.array_registry}
        steps = {key: traj.get_steps(key) for key in traj.array_registry}

    with h5py.File(tmp_path / "run.h5md") as file:
        assert file["h5md"].attrs["version"].tolist() == [1, 1]
        assert file["h5md/author"].attrs["name"] == b"Ada"
        particles = file["particles/trajectory"]
        boundary = particles["box"].attrs["boundary"].tolist()
        assert boundary == [b"periodic", b"none", b"periodic"]
        ps = float(MetalUnits.time)
        for key, unit, expected in (
            ("position", "Angstrom", [state.positions for state in states]),
            ("velocity", "Angstrom ps-1", [state.velocities * ps for state in states]),
            (
                "force",
                "kJ mol-1 Angstrom-1",
                [state.forces * EV_TO_KJ_MOL for state in states],
            ),
            ("box/edges", "Angstrom", [state.cell[0].mT for state in states]),
        ):
            value = particles[key]["value"]
            assert value.attrs["unit"] == unit  # a str, as MDAnalysis needs
            np.testing.assert_allclose(value, torch.stack(expected), rtol=1e-15)
            assert particles[key]["step"][:].tolist() == [0, 10, 20]
            np.testing.assert_allclose(particles[key]["time"], [0, 0.02, 0.04])
            assert particles[key]["time"].attrs["unit"] == "ps"
        for axis in ("step", "time"):  # the standard wants hard links
            assert particles["box/edges"][axis] == particles["position"][axis]
        species = particles["species/value"][2] if variable else particles["species"][:]
        assert species.tolist() == [1, 8]
        np.testing.assert_allclose(file["observables/dipole/time"], [0, 0.03])
        assert file["parameters/labels"][:].tolist() == [0, 1, 2, 3]
        assert file["parameters/seed"][:].tolist() == [7]
        assert file["parameters/charges"][:].tolist() == [[0.4, -0.8]]

    if not variable:  # exports repeat a constant cell for every frame
        arrays["cell"], steps["cell"] = arrays["cell"].repeat(3, 0), steps["positions"]
    with TorchSimTrajectory.from_h5md(
        tmp_path / "run.h5md", tmp_path / "imported.h5"
    ) as imported:
        assert imported.array_registry.keys() == arrays.keys()
        for key, values in arrays.items():
            np.testing.assert_array_equal(imported.get_steps(key), steps[key])
            # velocities and forces are divided and multiplied once
            rtol = 4e-16 if key in {"velocities", "forces"} else 0
            np.testing.assert_allclose(imported.get_array(key), values, rtol=rtol, atol=0)
        # an imported trajectory exports again
        imported.write_h5md(
            tmp_path / "again.h5md", timestep=0.002, allow_other_steps=True
        )


@pytest.mark.parametrize(
    ("variable", "flat"), [(True, False), (False, False), (False, True)]
)
def test_h5md_rotates_cells_to_standard_orientation(
    tmp_path: Path, *, variable: bool, flat: bool
) -> None:
    """Slanted cells turn lower triangular, with the atoms' vectors turning alongside."""
    atoms = bulk("NaCl", "rocksalt", a=5.64)  # primitive cell vectors (0, a/2, a/2), ...
    atoms.rattle(0.1, seed=1)
    atoms.cell[2] *= not flat  # a slab without a third cell vector
    states = []
    for idx in range(3):  # a cell that keeps rotating for variable cells
        angle = 0.3 * idx * variable
        turn = torch.tensor(
            [
                [1, 0, 0],
                [0, np.cos(angle), -np.sin(angle)],
                [0, np.sin(angle), np.cos(angle)],
            ]
        )
        state = ts.io.atoms_to_state(atoms, torch.device("cpu"), torch.float64)
        states.append(
            MDState.from_state(
                state,
                positions=state.positions @ turn.mT,
                cell=turn @ state.cell,
                momenta=torch.randn(2, 3, dtype=torch.float64),
                forces=torch.randn(2, 3, dtype=torch.float64),
                energy=torch.zeros(1, dtype=torch.float64),
            )
        )
    with TorchSimTrajectory(
        tmp_path / "run.h5", mode="w", coerce_to_float32=False
    ) as traj:
        traj.write_state([*states], [0, 1, 2], save_forces=True, variable_cell=variable)
        # velocities skip a step, so their frames must find the cell by step
        velocity_steps = [0, 2]
        traj.write_arrays(
            {
                "velocities": torch.stack(
                    [states[idx].velocities for idx in velocity_steps]
                )
            },
            velocity_steps,
        )
        traj.write_h5md(
            tmp_path / "run.h5md", timestep=0.002, allow_other_steps={"velocities"}
        )
    with h5py.File(tmp_path / "run.h5md") as file:
        particles = file["particles/trajectory"]
        edges = particles["box/edges/value"][:]
        positions, velocities, forces = (
            particles[f"{key}/value"][:] for key in ("position", "velocity", "force")
        )
    for frame, state in enumerate(states):
        # MDAnalysis builds its cell from lengths and angles, with positive diagonal
        assert not np.triu(edges[frame], 1).any()
        assert (np.diagonal(edges[frame])[: 3 - flat] > 0).all()
        cell = state.cell[0].mT.numpy()  # rows
        np.testing.assert_allclose(  # same lengths and angles
            edges[frame] @ edges[frame].T, cell @ cell.T, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(  # same distances, also along absent cell vectors
            positions[frame] @ positions[frame].T,
            state.positions.numpy() @ state.positions.numpy().T,
            rtol=0,
            atol=1e-13,
        )
        # a turn, not a mirror, which would move atoms to the other side of slabs
        np.testing.assert_allclose(
            np.linalg.det([*edges[frame][:2], positions[frame][0]]),
            np.linalg.det([*cell[:2], state.positions[0].numpy()]),
            rtol=0,
            atol=1e-12,
        )
        # one rotation turns cell and vectors: dot products with the cell are kept
        vectors = [
            (positions[frame], state.positions, 1),
            (forces[frame], state.forces, EV_TO_KJ_MOL),
        ]
        if frame in velocity_steps:
            velocity = velocities[velocity_steps.index(frame)]
            vectors.append((velocity, state.velocities, float(MetalUnits.time)))
        for exported, original, factor in vectors:
            np.testing.assert_allclose(
                exported @ edges[frame].T,
                factor * original.numpy() @ cell.T,
                rtol=1e-13,
                atol=1e-13,
            )


def _external_file(path: Path) -> None:
    """H5MD as other programs may write it: other units, fixed intervals, a cuboid."""
    with h5py.File(path, "w") as file:
        file.create_group("h5md").attrs["version"] = [1, 1]
        particles = file.create_group("particles/water")
        box = particles.create_group("box")
        box.attrs.update(dimension=3, boundary=["periodic", "periodic", "none"])
        box["edges"] = [1.0, 1.25, 2.0]
        box["edges"].attrs["unit"] = np.bytes_("nm")
        position = particles.create_group("position")
        position["value"] = np.array([[[0, 0, 0]], [[0.25, 0.5, 1]]], dtype=np.float32)
        position["value"].attrs["unit"] = np.bytes_("nm")
        position["step"] = 5
        position["step"].attrs["offset"] = 10
        velocity = particles.create_group("velocity")
        velocity["value"], velocity["step"] = np.ones((3, 1, 3)), [10, 12, 15]
        velocity["value"].attrs["unit"] = "nm ps-1"
        force = particles.create_group("force")
        force["value"], force["step"] = np.ones((2, 1, 3)), [10, 15]
        force["value"].attrs["unit"] = "kJ mol-1 nm-1"
        particles["charge"] = [-1.0]
        file["parameters/seed"] = [7, 8]
        file["parameters/thermostat/tau"] = 0.1
        file["observables/water/ions/count"] = 3
        particles["mass"], particles["species"] = [4.0], np.array([2], dtype=np.uint8)
        particles["mass"].attrs["unit"] = "u"
        file["observables/density"] = 0.4
        energy = file.create_group("observables/water/energy")
        energy["value"] = np.array([1.0, 2.0], dtype=">f8")  # big-endian
        energy["step"] = [10, 15]


def test_read_external_h5md(tmp_path: Path) -> None:
    """Files of other programs convert to native units, steps and cells."""
    _external_file(tmp_path / "external.h5md")
    with TorchSimTrajectory.from_h5md(
        tmp_path / "external.h5md", tmp_path / "imported.h5"
    ) as traj:
        assert traj.get_steps("positions").tolist() == [10, 15]
        assert traj.get_steps("velocities").tolist() == [10, 12, 15]
        velocities = traj.get_array("velocities") * float(MetalUnits.time)
        np.testing.assert_allclose(velocities, 10, rtol=1e-15)
        forces = traj.get_array("forces") * EV_TO_KJ_MOL
        np.testing.assert_allclose(forces, 0.1, rtol=1e-15)
        assert traj.get_array("charge").tolist() == [[-1]]
        assert traj.get_array("seed").tolist() == [7, 8]
        assert traj.get_array("density").tolist() == [0.4]
        assert traj.get_array("water_energy").tolist() == [1, 2]
        assert traj.get_array("thermostat_tau").tolist() == [0.1]
        assert traj.get_array("water_ions_count").tolist() == [3]
        # constants go back to parameters, the velocities at their own steps
        traj.write_h5md(
            tmp_path / "again.h5md", timestep=0.002, allow_other_steps={"velocities"}
        )
        state = traj.get_state(1, device=torch.device("cpu"))
    assert state.positions.tolist() == [[2.5, 5, 10]]
    assert state.cell[0].tolist() == np.diag([10, 12.5, 20]).tolist()
    assert state.atomic_numbers.tolist() == [2]
    assert state.pbc.tolist() == [[True, True, False]]
    with h5py.File(tmp_path / "again.h5md") as file:
        assert sorted(file["parameters"]) == [
            "charge",
            "density",
            "seed",
            "thermostat_tau",
            "water_ions_count",
        ]
        assert sorted(file["observables"]) == ["water_energy"]


def _replace(group: h5py.Group, key: str, value: Any) -> None:
    """Overwrite a dataset, also with another shape or type, keeping its unit."""
    attrs = dict(group[key].attrs)
    del group[key]
    group[key] = value
    group[key].attrs.update(attrs)


def _moved(group: h5py.Group, key: str, steps: list[int]) -> None:
    """Turn a constant dataset into an element with a frame at each step."""
    attrs, value = dict(group[key].attrs), group[key][()]
    del group[key]
    element = group.create_group(key)
    element["value"], element["step"] = np.stack([value] * len(steps)), steps
    element["value"].attrs.update(attrs)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda group: group["position/value"].attrs.update(unit="mile"), "'mile'"),
        (lambda group: group["velocity/value"].attrs.pop("unit"), "unit None"),
        (lambda group: _replace(group, "velocity/step", [10, 15, 15]), "increasing"),
        (lambda group: _replace(group, "velocity/step", [10, 15]), "one increasing"),
        (lambda group: _replace(group, "velocity/step", [10.0, 12.5, 15.0]), "integer"),
        (lambda group: group["position/step"].attrs.update(offset=10.5), "integer"),
        (
            lambda group: group.file.create_dataset("parameters/name", data=b"water"),
            "unsupported dtype",
        ),
        (
            lambda group: _replace(group, "position/value", np.ones((2, 1, 3), bool)),
            "unsupported dtype",
        ),
        (
            lambda group: group.file.create_dataset(
                "parameters/big", data=np.array([2**63 + 5], dtype=np.uint64)
            ),
            "int64 range",
        ),
        (
            lambda group: group.file.create_dataset("observables/temp/step", data=[10]),
            "needs a value",
        ),
        (
            lambda group: group.file.create_dataset(
                "observables/water/energy/kinetic/value", data=[1]
            ),
            "no subgroups",
        ),
        (
            lambda group: (
                group.file.move("parameters", "unused")
                or group.file.create_dataset("parameters", data=1)
            ),
            "must be groups",
        ),
        (
            lambda group: (
                _replace(group, "velocity/value", np.ones((0, 1, 3)))
                or _replace(group, "velocity/step", np.zeros(0, dtype=int))
            ),
            "step per frame",
        ),
        (lambda group: group["velocity/value"].attrs.update(unit=["nm ps-1"]), "unit"),
        (lambda group: _replace(group, "charge", [1.0, 2.0]), "shape"),
        (lambda group: _replace(group, "velocity/value", np.ones((3, 2, 3))), "shape"),
        (lambda group: group["box"].pop("edges"), "no edges"),
        (lambda group: _replace(group["box"], "edges", [1.0, 2.0]), "shape"),
        (lambda group: _moved(group["box"], "edges", [10, 12]), "position steps"),
        (lambda group: _moved(group, "mass", [10, 12]), "position steps"),
        (lambda group: group["box"].attrs.update(boundary=["none"] * 2), "boundary"),
        (
            lambda group: group["box"].attrs.update(boundary=["none", "none", "open"]),
            "boundary",
        ),
        (lambda group: group.pop("position"), "no position"),
        (lambda group: group.pop("box"), "no box"),
        (lambda group: group.create_dataset("id/value", data=[[0], [0]]), "order"),
        (lambda group: group.parent.create_group("ions"), "one particle group"),
        (
            lambda group: group.file.create_dataset("parameters/density", data=1),
            "clashes",  # with the observable
        ),
        (
            lambda group: group.file.create_dataset("observables/positions", data=1),
            "clashes",
        ),
        (
            lambda group: (
                group.move("force", "unused")
                or group.file.create_dataset("parameters/forces", data=1)
            ),
            "clashes",
        ),
    ],
)
def test_invalid_h5md_leaves_no_file(tmp_path: Path, change: Any, match: str) -> None:
    """Files that can't be converted faithfully raise and leave no partial output."""
    _external_file(tmp_path / "external.h5md")
    with h5py.File(tmp_path / "external.h5md", "a") as file:
        change(file["particles/water"])
    with pytest.raises(ValueError, match=match):
        TorchSimTrajectory.from_h5md(tmp_path / "external.h5md", tmp_path / "new.h5")
    assert not (tmp_path / "new.h5").is_file()


@pytest.mark.parametrize(
    ("change", "allowed", "match"),
    [
        (None, False, r"\['dipole'\] have other steps than the positions"),
        (None, {"velocities"}, r"\['dipole'\] have other steps"),
        (
            lambda traj: traj.write_arrays({"energy": np.ones(2)}, [1, 2]),
            False,
            r"\['dipole', 'energy'\] have other steps",  # all at once
        ),
        (None, {"dipole", "dipol"}, r"unknown arrays \['dipol'\]"),
        (None, "dipole", r"unknown arrays \['d', 'e', 'i', 'l', 'o', 'p'\]"),
        (  # from_h5md couldn't read these back, whatever MDAnalysis does
            lambda traj: traj.write_arrays({"masses": np.ones(2)}, 25),
            True,
            r"\['masses'\] must be constant",
        ),
        (
            lambda traj: traj.write_arrays({"velocities": np.zeros((2, 3))}, 25),
            True,
            r"cell at the steps of velocities, missing \[25\]",
        ),
    ],
)
def test_invalid_h5md_export_leaves_no_file(
    tmp_path: Path, change: Any, allowed: Any, match: str
) -> None:
    """Exports MDAnalysis would misread or bad arguments raise and leave no file."""
    _write_run(tmp_path / "run.h5", variable=True)  # the dipole has steps of its own
    with TorchSimTrajectory(
        tmp_path / "run.h5", mode="a", coerce_to_float32=False
    ) as traj:
        if change is not None:
            change(traj)
        with pytest.raises(ValueError, match=match):
            traj.write_h5md(
                tmp_path / "new.h5md", timestep=0.002, allow_other_steps=allowed
            )
    assert not (tmp_path / "new.h5md").is_file()


def test_h5md_never_overwrites(tmp_path: Path) -> None:
    """Conversions keep existing files, exports of missing states leave no file."""
    states = _write_run(tmp_path / "run.h5", variable=True)
    target = tmp_path / "out.h5md"
    target.write_bytes(b"earlier run")
    _external_file(tmp_path / "external.h5md")
    with TorchSimTrajectory(tmp_path / "run.h5") as traj, pytest.raises(FileExistsError):
        traj.write_h5md(target, timestep=0.002, allow_other_steps=True)
    with pytest.raises(FileExistsError):
        TorchSimTrajectory.from_h5md(tmp_path / "external.h5md", target)
    assert target.read_bytes() == b"earlier run"
    with TorchSimTrajectory(tmp_path / "empty.h5", mode="w") as traj:
        traj.write_arrays({"energy": np.ones(1)}, 0)
        with pytest.raises(ValueError, match="missing"):
            traj.write_h5md(tmp_path / "new.h5md", timestep=0.002)
    with TorchSimTrajectory(tmp_path / "global.h5", mode="w") as traj:
        traj.write_state(states[0], 0)
        traj.write_global_array("velocities", np.zeros((2, 3)))
        with pytest.raises(ValueError, match=r"\['velocities'\] saved per frame"):
            traj.write_h5md(tmp_path / "new.h5md", timestep=0.002)
    assert not (tmp_path / "new.h5md").is_file()


def test_single_frame_h5md(tmp_path: Path) -> None:
    """In one frame at step 0, single frames are observables MDAnalysis reads."""
    state = _write_run(tmp_path / "run.h5", variable=False)[0]
    with TorchSimTrajectory(tmp_path / "frame.h5", mode="w") as traj:
        traj.write_state(state, 0)
        traj.write_global_array("labels", np.arange(4))
        traj.write_global_array("seed", np.array([7]))
        traj.write_arrays({"charges": np.array([0.4, -0.8])}, 0)
        traj.write_h5md(tmp_path / "frame.h5md", timestep=0.002)
    with h5py.File(tmp_path / "frame.h5md") as file:
        assert sorted(file["parameters"]) == ["labels"]
        assert sorted(file["observables"]) == ["charges", "seed"]
        assert file["observables/seed/step"][:].tolist() == [0]


def test_float32_h5md(tmp_path: Path) -> None:
    """Float32 trajectories stay float32 through rotations and unit factors."""
    states = _write_run(tmp_path / "run.h5", variable=True)
    with TorchSimTrajectory(tmp_path / "float32.h5", mode="w") as traj:
        traj.write_state([*states], [0, 10, 20], save_velocities=True, variable_cell=True)
        traj.write_h5md(tmp_path / "float32.h5md", timestep=0.002)
    with h5py.File(tmp_path / "float32.h5md") as file:
        assert file["particles/trajectory/box/edges/value"].dtype == np.float32
    with TorchSimTrajectory.from_h5md(
        tmp_path / "float32.h5md", tmp_path / "imported.h5"
    ) as traj:
        assert traj.get_array("velocities").dtype == np.float32


def test_long_h5md(tmp_path: Path) -> None:
    """Arrays above the 8 MiB chunk size keep the order of their frames and steps."""
    values = np.arange(1_200_000.0)
    with h5py.File(tmp_path / "long.h5md", "w") as file:
        file.create_group("h5md").attrs["version"] = [1, 1]
        particles = file.create_group("particles/all")
        particles.create_group("box").attrs.update(dimension=3, boundary=["none"] * 3)
        particles["position"] = np.zeros((1, 3))
        particles["position"].attrs["unit"] = "Angstrom"
        energy = file.create_group("observables/energy")
        energy["value"], energy["step"] = values, 2
    with TorchSimTrajectory.from_h5md(
        tmp_path / "long.h5md", tmp_path / "long.h5"
    ) as traj:
        np.testing.assert_array_equal(traj.get_array("energy"), values)
        np.testing.assert_array_equal(traj.get_steps("energy"), 2 * values)
        traj.write_h5md(tmp_path / "again.h5md", timestep=0.5, allow_other_steps=True)
    with h5py.File(tmp_path / "again.h5md") as file:
        np.testing.assert_array_equal(file["observables/energy/value"], values)
        np.testing.assert_array_equal(file["observables/energy/time"], values)
