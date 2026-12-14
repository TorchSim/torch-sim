import os
import shutil
import sys
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch
from ase import Atoms

import torch_sim as ts
from tests.conftest import DEVICE
from torch_sim.autobatching import InFlightAutoBatcher
from torch_sim.integrators import MDState
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory, TrajectoryReporter


@pytest.fixture
def test_file(tmp_path: Path) -> Path:
    """Temporary file path for testing."""
    return tmp_path / "test_trajectory_temp.h5"


@pytest.fixture
def random_state() -> MDState:
    """Create a random MDState for testing."""
    return MDState(
        positions=torch.randn(10, 3),
        momenta=torch.randn(10, 3),
        energy=torch.tensor(1.0),
        forces=torch.randn(10, 3),
        masses=torch.ones(10),
        cell=torch.tensor([[[4.0, -4.0, 0.0], [4.0, 4.0, 0.0], [0.0, 0.0, 8.0]]]),
        atomic_numbers=torch.ones(10, dtype=torch.int32),
        system_idx=torch.zeros(10, dtype=torch.int32),
        pbc=[True, True, False],
    )


@pytest.fixture
def trajectory(test_file: Path) -> Generator[TorchSimTrajectory]:
    """Create a trajectory file for testing."""
    traj = TorchSimTrajectory(test_file, compress_data=True, mode="w")
    yield traj
    traj.close()


@pytest.fixture
def positions() -> np.ndarray:
    """Random float32 positions of 10 atoms."""
    return np.random.default_rng(seed=0).random((10, 3)).astype(np.float32)


def test_initialization(test_file: Path) -> None:
    """New files store header, metadata and bool arrays that read back exactly."""
    metadata = {
        "author": "bob",
        "unicode": "Åström 日本",
        "empty": "",
        "json_like": "[1]",  # a str stays a str
        "TITLE": "only PyTables' TITLE is a system attribute",
        "str_subclass": np.str_("np.str_"),
        "count": 3,
        "temperature": 300.5,
        "flag": True,
        "none": None,
        "opts": {"cutoff": 5.0, "species": ["Si", "Ö"]},
        "array": np.arange(3),
        "tensor": torch.tensor([0.5, 1.5]),
        "scalar": np.float32(0.25),
    }
    traj = TorchSimTrajectory(test_file, mode="w", metadata=metadata)
    traj.write_arrays({"converged": torch.tensor([True, False])}, steps=1)
    traj.close()

    with TorchSimTrajectory(test_file) as traj:
        assert traj.metadata == {
            **metadata,
            "array": [0, 1, 2],
            "tensor": [0.5, 1.5],
            "scalar": 0.25,
        }
        assert type(traj.metadata["count"]) is int
        assert traj._file["metadata"].attrs["author"] == "bob"  # stored as native str
        assert dict(traj._file["header"].attrs) == {
            "program": "TorchSim",
            "title": "TorchSim Trajectory",
        }
        assert traj._file["/data/converged"].dtype == np.bool_
        converged = traj.get_array("converged")
        assert (converged.dtype, converged.tolist()) == (np.bool_, [[True, False]])


def assert_atoms_match(atoms: Atoms, state: SimState) -> None:
    """ASE Atoms hold the cell, positions, atomic numbers and pbc of a single system."""
    assert len(atoms) == len(state.atomic_numbers)
    np.testing.assert_allclose(atoms.get_cell(), state.row_vector_cell.numpy()[0])
    np.testing.assert_allclose(atoms.get_positions(), state.positions.numpy())
    np.testing.assert_allclose(atoms.get_atomic_numbers(), state.atomic_numbers.numpy())
    np.testing.assert_array_equal(atoms.pbc, state.pbc[0].numpy())


def test_write_arrays(trajectory: TorchSimTrajectory, positions: np.ndarray) -> None:
    """Arrays are registered and frames stack, keeping their (non-contiguous) steps."""
    trajectory.write_arrays({"positions": positions, "velocities": positions}, steps=0)
    assert {"positions", "velocities"} <= trajectory.array_registry.keys()
    assert len(trajectory) == 1

    trajectory.write_arrays({"positions": positions + 0.1}, steps=5)

    assert len(trajectory) == 2
    assert trajectory.get_array("positions").shape == (2, 10, 3)
    assert trajectory.get_steps("positions").tolist() == [0, 5]


@pytest.mark.parametrize("n_frames", [1, 2])
def test_write_state(
    trajectory: TorchSimTrajectory, random_state: MDState, n_frames: int
) -> None:
    """Positions and cell get a row per frame; atomic numbers and pbc are static."""
    if n_frames == 1:
        trajectory.write_state(random_state, steps=0)
    else:
        trajectory.write_state([random_state] * n_frames, list(range(n_frames)))

    assert len(trajectory) == n_frames
    assert trajectory.get_array("positions").shape == (n_frames, 10, 3)
    assert trajectory.get_array("atomic_numbers").shape == (1, 10)
    assert trajectory.get_array("cell").shape == (n_frames, 3, 3)
    assert trajectory.get_array("pbc").shape == (3,)


def test_write_state_selects_system_from_batch(
    trajectory: TorchSimTrajectory, si_double_sim_state: SimState
) -> None:
    """system_index writes only that system's arrays and pbc; batches need it."""
    batch = si_double_sim_state.clone()
    batch.pbc = torch.tensor([[True, True, True], [True, True, False]], device=DEVICE)
    batch.positions[batch.system_idx == 1] += 0.5
    with pytest.raises(ValueError, match="System index must be specified"):
        trajectory.write_state(batch, steps=0)

    trajectory.write_state(batch, steps=0, system_index=1)
    written = trajectory.get_state(0)
    expected = batch[1]
    assert written.n_atoms == expected.n_atoms
    assert written.pbc.tolist() == [[True, True, False]]
    torch.testing.assert_close(
        written.positions, expected.positions.to(written.positions)
    )


def test_optional_and_variable_arrays(
    trajectory: TorchSimTrajectory, random_state: MDState
) -> None:
    """Optional velocities/forces and per-frame cell, masses, atomic numbers."""
    trajectory.write_state(
        [random_state, random_state],
        [0, 1],
        save_velocities=True,
        save_forces=True,
        variable_cell=True,
        variable_masses=True,
        variable_atomic_numbers=True,
    )

    for name in ("velocities", "forces"):
        expected = getattr(random_state, name).numpy()
        np.testing.assert_array_equal(trajectory.get_array(name), [expected] * 2)
    assert trajectory.get_array("cell").shape == (2, 3, 3)
    assert trajectory.get_array("masses").shape == (2, 10)
    assert trajectory.get_array("atomic_numbers").shape == (2, 10)

    # a state without the requested optional array is rejected
    plain_state = SimState.from_state(random_state)
    for name in ("velocities", "forces"):
        with pytest.raises(ValueError, match=f"{name.title()} can only be saved"):
            trajectory.write_state(plain_state, 2, **{f"save_{name}": True})


def test_invalid_writes(trajectory: TorchSimTrajectory, positions: np.ndarray) -> None:
    """Test error handling for invalid writes."""
    trajectory.write_arrays({"positions": positions}, steps=0)

    with pytest.raises(ValueError, match="must be greater than the last recorded step"):
        trajectory.write_arrays({"positions": positions}, steps=0)

    wrong_shape = np.zeros((11, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        trajectory.write_arrays({"positions": wrong_shape}, steps=1)

    with pytest.raises(ValueError, match="must not contain '/'"):
        trajectory.write_arrays({"forces/x": positions}, steps=1)
    with pytest.raises(ValueError, match="empty frame shape"):
        trajectory.write_arrays({"empty": np.zeros((0, 3))}, steps=1)
    two_frames = np.stack([positions, positions])
    with pytest.raises(ValueError, match="steps 3 must match the number of frames 2"):
        trajectory.write_arrays({"positions": two_frames}, steps=[1, 2, 3])
    with pytest.raises(OverflowError):  # steps are int32 on disk
        trajectory.write_arrays({"positions": positions}, steps=2**31)
    assert trajectory.get_steps("positions").tolist() == [0]
    assert list(trajectory.array_registry) == ["positions"]


def test_legacy_pytables_trajectory(tmp_path: Path) -> None:
    """A file written by the PyTables backend reads, appends and truncates intact."""
    legacy_file = tmp_path / "legacy.h5"
    shutil.copy(f"{os.path.dirname(__file__)}/files/pytables_trajectory.h5", legacy_file)
    with TorchSimTrajectory(legacy_file, mode="a") as traj:
        metadata = traj.metadata
        # pickled values stay raw protocol-0 bytes, never unpickled
        assert metadata.pop("settings").startswith(b"(dp0\nVtemperature")
        assert metadata == {
            "author": "alice",
            "count": 3,
            "empty": "",
            "flag": True,
            "raw": b"raw\xff",
            "unicode": "Åström 日本",
        }
        assert metadata["flag"] is np.True_  # BITFIELD attribute
        assert [type(metadata[key]) for key in ("author", "raw")] == [str, bytes]
        assert (len(traj), traj.last_step) == (2, 2)
        assert "converged: steps=2 with shape=(1,) and dtype=dtype('bool')" in str(traj)
        assert "positions: steps=2 with shape=(2, 3) and dtype=dtype('float32')" in str(
            traj
        )
        state = traj.get_state(frame=-1)
        assert state.positions.tolist() == [[1, 1, 1], [2, 2, 2]]
        assert state.pbc.tolist() == [[True, True, False]]
        assert state.atomic_numbers.tolist() == [14, 8]
        assert traj.get_array("energy").tolist() == [[-1.5], [-3.0]]

        traj.write_arrays(
            {"converged": np.array([True]), "energy": np.array([-4.5])}, steps=3
        )
        converged = traj.get_array("converged")
        assert converged.dtype == np.bool_
        assert converged.tolist() == [[False], [True], [True]]
        traj.truncate_to_step(1)
        assert traj.get_steps("converged").tolist() == [1]
        assert len(traj) == 1
    with TorchSimTrajectory(legacy_file) as traj:
        assert traj.get_array("energy").tolist() == [[-1.5]]


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_failed_append_rolls_back(
    trajectory: TorchSimTrajectory,
    monkeypatch: pytest.MonkeyPatch,
    error: type[BaseException],
) -> None:
    """A write failing after /data grew leaves /data and /steps unchanged."""
    trajectory.write_arrays({"energy": np.array([1.0])}, steps=1)
    set_item = h5py.Dataset.__setitem__

    def fail_on_steps(dataset: h5py.Dataset, key: Any, value: Any) -> None:
        if dataset.name.startswith("/steps/"):
            raise error("disk full")
        set_item(dataset, key, value)

    monkeypatch.setattr(h5py.Dataset, "__setitem__", fail_on_steps)
    with pytest.raises(error, match="disk full"):
        trajectory.write_arrays({"energy": np.array([2.0])}, steps=2)
    monkeypatch.undo()
    assert trajectory.get_array("energy").tolist() == [[1.0]]
    assert trajectory.get_steps("energy").tolist() == [1]
    trajectory.write_arrays({"energy": np.array([3.0])}, steps=3)
    assert trajectory.get_steps("energy").tolist() == [1, 3]


def test_failed_init_closes_handle(tmp_path: Path) -> None:
    """Failed opens close the file; a rejected metadata value leaves it reopenable."""
    bad_file = tmp_path / "not_a_traj.h5"
    with h5py.File(bad_file, mode="w") as h5:
        h5.create_group("other")
    # keep the exception (and its traceback frames) alive so a leaked handle stays open
    with pytest.raises(ValueError, match="has no 'header' group") as exc_info:
        TorchSimTrajectory(bad_file, mode="r")
    with h5py.File(bad_file, mode="a") as h5:
        assert "other" in h5
    del exc_info

    # a rejected metadata value raises before mode "w" truncates an existing file
    existing = tmp_path / "existing.h5"
    with TorchSimTrajectory(existing, mode="w", metadata={"author": "bob"}) as traj:
        traj.write_arrays({"positions": np.zeros((2, 3))}, steps=1)
    with pytest.raises(TypeError, match="Metadata value b'bytes' is not JSON"):
        TorchSimTrajectory(existing, mode="w", metadata={"raw": b"bytes"})
    with TorchSimTrajectory(existing) as traj:
        assert (len(traj), traj.metadata) == (1, {"author": "bob"})

    with pytest.raises(ValueError, match=r"mode='r\+' must be one of"):
        TorchSimTrajectory(bad_file, mode="r+")  # ty: ignore[invalid-argument-type]


def test_file_modes_and_last_step(test_file: Path, positions: np.ndarray) -> None:
    """The context manager creates and closes the file; last_step is None when empty
    and persists across read and append modes.
    """
    with TorchSimTrajectory(test_file, mode="w") as traj:
        assert os.path.isfile(test_file)
        assert traj.is_open
        assert traj.last_step is None
        assert len(traj) == 0
    assert not traj.is_open
    assert traj.filename == str(test_file)

    with TorchSimTrajectory(test_file, mode="a") as traj:
        traj.write_arrays({"positions": positions}, steps=0)
        assert traj.last_step == 0

    with TorchSimTrajectory(test_file, mode="r") as traj:
        assert len(traj) == 1
        assert traj.last_step == 0

    with TorchSimTrajectory(test_file, mode="a") as traj:
        traj.write_arrays({"positions": positions + 0.1}, steps=1)
        assert len(traj) == 2


def test_compression(test_file: Path) -> None:
    """Compressed files use gzip with frame-aligned chunks and are smaller."""
    base = np.linspace(0.0, 10.0, 300, dtype=np.float32).reshape(100, 3)
    frames = np.stack([base + 0.001 * idx for idx in range(60)], axis=0)
    sizes = {}
    for compress_data in (True, False):
        with TorchSimTrajectory(test_file, compress_data=compress_data, mode="w") as traj:
            traj.write_arrays({"data": frames}, steps=list(range(60)))
            data, steps_node = traj._file["/data/data"], traj._file["/steps/data"]
            # frame-aligned ~64 KiB chunks: 65536 // (100 * 3 * 4 bytes) = 54 frames,
            # and int32 steps hit the 1024-frame cap
            assert (data.chunks, steps_node.chunks) == ((54, 100, 3), (1024,))
            assert steps_node.dtype == np.int32
            expected = ("gzip", 1, True) if compress_data else (None, None, False)
            assert (data.compression, data.compression_opts, data.shuffle) == expected
            assert steps_node.compression == expected[0]
        sizes[compress_data] = os.path.getsize(test_file)

    assert sizes[True] < sizes[False]


@pytest.mark.parametrize("coerce", [True, False])
def test_data_type_conversions(test_file: Path, *, coerce: bool) -> None:
    """NumPy and torch arrays and scalars keep their dtype unless coerced to
    float32/int32; bools are never coerced.
    """
    rng = np.random.default_rng(seed=0)
    # keys are <library>_<dtype>[_scalar]
    test_data: dict[str, np.ndarray | np.generic | torch.Tensor] = {
        "np_float64": rng.random((10, 3)).astype(np.float64),
        "np_float32": rng.random((10, 3)).astype(np.float32),
        "np_int64": rng.integers(0, 10, (10, 3), dtype=np.int64),
        "np_int32": rng.integers(0, 10, (10, 3), dtype=np.int32),
        "np_bool": rng.choice([True, False], (10, 3)),
        "torch_float64": torch.randn(10, 3, dtype=torch.float64),
        "torch_float32": torch.randn(10, 3, dtype=torch.float32),
        "torch_int64": torch.randint(0, 10, (10, 3), dtype=torch.int64),
        "torch_int32": torch.randint(0, 10, (10, 3), dtype=torch.int32),
        "torch_bool": torch.randint(0, 2, (10, 3), dtype=torch.bool),
        "np_float64_scalar": np.float64(1.0),
        "np_float32_scalar": np.float32(1.0),
        "np_int64_scalar": np.int64(1),
        "np_int32_scalar": np.int32(1),
        "np_bool_scalar": np.bool_(True),  # noqa: FBT003
        "torch_float64_scalar": torch.tensor(1.0, dtype=torch.float64),
        "torch_int64_scalar": torch.tensor(1, dtype=torch.int64),
        "torch_bool_scalar": torch.tensor(data=True),
    }
    coerced = {"float64": "float32", "int64": "int32"} if coerce else {}
    with TorchSimTrajectory(
        test_file, coerce_to_float32=coerce, coerce_to_int32=coerce, mode="w"
    ) as traj:
        traj.write_arrays(test_data, steps=0)
        for name in test_data:
            dtype = name.split("_")[1]
            expected_dtype = np.dtype(coerced.get(dtype, dtype))
            assert traj.get_array(name).dtype == expected_dtype, f"Wrong dtype for {name}"


def test_mixed_precision_writes(trajectory: TorchSimTrajectory) -> None:
    """float64 and float32 frames are both stored as float32."""
    trajectory.write_arrays({"positions": torch.randn(10, 3, dtype=torch.float64)}, 0)
    trajectory.write_arrays({"positions": torch.randn(10, 3, dtype=torch.float32)}, 1)

    stored_data = trajectory.get_array("positions")
    assert stored_data.dtype == np.float32
    assert stored_data.shape == (2, 10, 3)


@pytest.mark.parametrize(
    "array",
    [
        np.random.default_rng(seed=0).random((10, 3)).astype(np.float16),
        np.array([["a", "b", "c"]] * 10),
    ],
    ids=["float16", "string"],
)
def test_invalid_dtype_handling(
    trajectory: TorchSimTrajectory, array: np.ndarray
) -> None:
    """Unsupported dtypes are rejected."""
    with pytest.raises(ValueError, match=r"Unsupported array.dtype="):
        trajectory.write_arrays({"array": array}, steps=0)


def test_get_structure(trajectory: TorchSimTrajectory, random_state: MDState) -> None:
    """Test retrieving a pymatgen Structure from trajectory."""
    from pymatgen.core import Structure

    trajectory.write_state(random_state, steps=0)
    structure = trajectory.get_structure(frame=0)

    assert isinstance(structure, Structure)
    assert len(structure) == len(random_state.atomic_numbers)
    np.testing.assert_allclose(random_state.cell.numpy()[0], structure.lattice.matrix.T)
    np.testing.assert_allclose(structure.cart_coords, random_state.positions.numpy())
    expected_species = [int(num) for num in random_state.atomic_numbers]
    assert [int(site.specie.Z) for site in structure] == expected_species


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_get_state(
    trajectory: TorchSimTrajectory, random_state: MDState, dtype: torch.dtype
) -> None:
    """get_state returns the written state on the requested device and dtype."""
    frames: list[SimState] = [random_state]
    for shift in (1.0, 2.0):  # later frames have moved atoms and a strained cell
        frame = random_state.clone()
        frame.positions = frame.positions + shift
        frame.cell = frame.cell * (1 + shift)
        frames.append(frame)
    trajectory.write_state(frames, [0, 4, 9])
    device = torch.device("cpu")
    state = trajectory.get_state(frame=0, device=device, dtype=dtype)

    assert state.positions.shape == random_state.positions.shape
    assert state.atomic_numbers.shape == random_state.atomic_numbers.shape
    assert state.cell.shape == random_state.cell.shape
    assert state.positions.device == state.cell.device == device
    assert state.positions.dtype == state.cell.dtype == dtype
    assert state.atomic_numbers.dtype == torch.int
    assert state.pbc.dtype == torch.bool

    np.testing.assert_allclose(state.positions, random_state.positions)
    np.testing.assert_allclose(state.cell, random_state.cell)
    np.testing.assert_allclose(state.atomic_numbers, random_state.atomic_numbers)
    assert torch.equal(state.pbc, random_state.pbc)
    # negative frames count from the end; positions and cell are read per frame, the
    # static masses and atomic numbers from their single frame
    for frame, expected in ((1, frames[1]), (2, frames[2]), (-1, frames[2])):
        state = trajectory.get_state(frame=frame, device=device, dtype=dtype)
        np.testing.assert_allclose(state.positions, expected.positions)
        np.testing.assert_allclose(state.cell, expected.cell)
        np.testing.assert_allclose(state.masses, expected.masses)
        np.testing.assert_allclose(state.atomic_numbers, expected.atomic_numbers)
    # one past either end of the 3-frame trajectory
    for bad_frame in (3, -4):
        with pytest.raises(ValueError, match=f"frame={bad_frame} is out of range"):
            trajectory.get_state(frame=bad_frame)

    # get_states batches a slice of frames as systems, sharing the static arrays
    for (start, stop, step), expected in (
        ((None, None, 1), frames),
        ((1, None, 1), frames[1:]),
        ((None, None, 2), frames[::2]),
        ((-2, -1, 1), frames[1:2]),
    ):
        states = trajectory.get_states(start, stop, step, device=device, dtype=dtype)
        assert states.n_systems == len(expected)
        assert states.positions.dtype == states.cell.dtype == dtype
        assert torch.equal(states.pbc, random_state.pbc.expand(len(expected), 3))
        for idx, frame in enumerate(expected):
            state = states[idx]
            np.testing.assert_allclose(state.positions, frame.positions, rtol=1e-6)
            np.testing.assert_allclose(state.cell, frame.cell, rtol=1e-6)
            np.testing.assert_allclose(state.masses, frame.masses, rtol=1e-6)
            assert torch.equal(state.atomic_numbers, frame.atomic_numbers.int())
    with pytest.raises(ValueError, match="No frames in"):
        trajectory.get_states(3)
    with pytest.raises(ValueError, match="step must be >= 1"):
        trajectory.get_states(None, None, -1)


def test_write_ase_trajectory(
    tmp_path: Path, trajectory: TorchSimTrajectory, random_state: MDState
) -> None:
    """get_atoms and write_ase_trajectory convert frames to ASE Atoms."""
    from ase.io.trajectory import TrajectoryReader

    trajectory.write_state(random_state, steps=0)
    trajectory.write_state(random_state, steps=1)
    ase_traj = trajectory.write_ase_trajectory(tmp_path / "temp.traj")

    assert isinstance(ase_traj, TrajectoryReader)
    assert len(ase_traj) == 2
    for atoms in (*ase_traj, trajectory.get_atoms()):
        assert isinstance(atoms, Atoms)
        assert_atoms_match(atoms, random_state)
    ase_traj.close()


def center_of_mass(state: SimState) -> torch.Tensor:
    """Per-system center of mass with shape (n_systems, 3)."""
    zeros = torch.zeros(state.n_systems, 3, dtype=state.dtype, device=state.device)
    weighted = zeros.index_add(
        0, state.system_idx, state.positions * state.masses[:, None]
    )
    total_mass = zeros[:, 0].index_add(0, state.system_idx, state.masses)
    return weighted / total_mass[:, None]


@pytest.fixture
def prop_calculators() -> dict[int, dict[str, Callable]]:
    """Create per-system property calculators for testing."""
    return {
        1: {  # Report every step
            "ones": lambda state: torch.ones(state.n_systems),
            "center_of_mass": center_of_mass,
        }
    }


@pytest.mark.parametrize("with_props", [False, True])
def test_single_system_reporter(
    si_sim_state: SimState, tmp_path: Path, prop_calculators: dict, *, with_props: bool
) -> None:
    """A single-system reporter writes state arrays and any requested properties."""
    filename = tmp_path / "single_system.hdf5"
    reporter = TrajectoryReporter(
        filename,
        state_frequency=1,
        prop_calculators=prop_calculators if with_props else None,
    )
    for step in range(5):
        reporter.report(si_sim_state, step)
    reporter.close()

    with TorchSimTrajectory(filename, mode="r") as trajectory:
        assert len(trajectory) == 5  # 5 frames
        assert "positions" in trajectory.array_registry
        assert "cell" in trajectory.array_registry
        assert "atomic_numbers" in trajectory.array_registry
        assert ("center_of_mass" in trajectory.array_registry) is with_props
        if with_props:
            assert trajectory.get_array("ones").shape[0] == 5


def test_multi_batch_reporter_filenames_none(
    si_double_sim_state: SimState, prop_calculators: dict
) -> None:
    """In-memory reports select properties by each system's step or force."""
    enabled = prop_calculators[1]

    def on_grid(state: SimState) -> torch.Tensor:  # one argument, wrapped for the model
        return torch.ones(state.n_systems, dtype=state.dtype)

    def on_grid_with_model(state: SimState, _model: object = None) -> torch.Tensor:
        return torch.ones(state.n_systems, dtype=state.dtype)

    on_grid.sample_off_grid = False  # ty: ignore[missing-attribute]
    on_grid_with_model.sample_off_grid = False  # ty: ignore[missing-attribute]
    grid_only = {"on_grid": on_grid, "on_grid_with_model": on_grid_with_model}
    reporter = TrajectoryReporter(
        None,
        prop_calculators={
            2: {**enabled, **grid_only},
            0: {"disabled": enabled["ones"]},
        },
    )

    first, second = reporter.report(si_double_sim_state, 0)
    assert first.keys() == second.keys() == enabled.keys() | grid_only.keys()

    first, second = reporter.report(si_double_sim_state, [2, 3])
    assert first.keys() == enabled.keys() | grid_only.keys()
    assert second == {}

    # forced reports off the grid skip calculators that need equal spacing
    first, second = reporter.report(si_double_sim_state, [4, 5], force=True)
    assert first.keys() == enabled.keys() | grid_only.keys()
    assert second.keys() == enabled.keys()


def test_multi_batch_reporter(
    si_double_sim_state: SimState, tmp_path: Path, prop_calculators: dict
) -> None:
    """Test TrajectoryReporter with multiple batches."""
    # Stateful calculators like VelocityAutoCorrelation must see the whole batch
    # once per report, not one call per file with the systems interleaved
    calls: list[int] = []

    def system_ids(state: SimState) -> torch.Tensor:
        calls.append(state.n_systems)
        return torch.arange(state.n_systems, dtype=state.dtype)

    reporter = TrajectoryReporter(
        [tmp_path / "batch0.hdf5", tmp_path / "batch1.hdf5"],
        state_frequency=1,
        prop_calculators={1: {**prop_calculators[1], "system_id": system_ids}},
    )

    for step in range(5):
        reporter.report(si_double_sim_state, step)

    reporter.close()
    assert calls == [2] * 5
    # systems can't share a file, whether named at init or when reopening, as a str
    # or a Path, with ".." segments or as a relative and an absolute path
    batch0 = tmp_path / "batch0.hdf5"
    spellings = (
        str(batch0),
        tmp_path / "sub" / ".." / batch0.name,
        os.path.relpath(batch0),
    )
    for open_duplicates in (TrajectoryReporter, reporter.reopen_trajectories):
        for spelling in spellings:
            with pytest.raises(ValueError, match="All filenames must be unique"):
                open_duplicates([batch0, spelling])
    with TorchSimTrajectory(batch0) as traj:  # rejected before any file was opened
        assert len(traj) == 5
    # one step per system, also when no files are written
    in_memory = TrajectoryReporter(None, prop_calculators=prop_calculators)
    with pytest.raises(ValueError, match=r"Number of steps \(1\) doesn't match"):
        in_memory.report(si_double_sim_state, [0])

    atoms_per_system = si_double_sim_state.n_atoms // 2
    for sys_idx in range(2):
        with TorchSimTrajectory(tmp_path / f"batch{sys_idx}.hdf5", mode="r") as traj:
            assert len(traj) == 5  # 5 frames
            assert traj.get_array("positions").shape[1] == atoms_per_system
            assert "ones" in traj.array_registry
            assert "center_of_mass" in traj.array_registry
            # each file holds its own system's row of the batched result
            assert traj.get_array("system_id").ravel().tolist() == [sys_idx] * 5


def test_property_model_consistency(
    si_sim_state: SimState,
    ar_supercell_sim_state: SimState,
    tmp_path: Path,
    prop_calculators: dict,
) -> None:
    """Per-system properties match between single and multi-system reporting."""
    # two different systems, so a property leaking between files is caught
    double_state = ts.concatenate_states([si_sim_state, ar_supercell_sim_state])
    per_atom = {"doubled_positions": lambda state: 2 * state.positions}
    prop_calculators = {1: {**prop_calculators[1], **per_atom}}
    for system_idx in range(2):
        with TrajectoryReporter(
            tmp_path / f"single_{system_idx}.hdf5",
            state_frequency=1,
            prop_calculators=prop_calculators,
        ) as reporter:
            reporter.report(double_state[system_idx], 0)
    with TrajectoryReporter(
        [tmp_path / "multi_0.hdf5", tmp_path / "multi_1.hdf5"],
        state_frequency=1,
        prop_calculators=prop_calculators,
    ) as multi_reporter:
        multi_reporter.report(double_state, 0)

    coms = []
    for system_idx in range(2):
        with (
            TorchSimTrajectory(
                tmp_path / f"single_{system_idx}.hdf5", mode="r"
            ) as single,
            TorchSimTrajectory(tmp_path / f"multi_{system_idx}.hdf5", mode="r") as multi,
        ):
            for name in ("ones", "center_of_mass", "doubled_positions"):
                np.testing.assert_array_equal(
                    single.get_array(name)[0], multi.get_array(name)[0]
                )
            coms.append(multi.get_array("center_of_mass")[0])
    assert not np.allclose(*coms)  # the two systems differ

    # a single value for the whole batch can't be split across the files
    batch_reporter = TrajectoryReporter(
        [tmp_path / "batch_0.hdf5", tmp_path / "batch_1.hdf5"],
        prop_calculators={1: {"total_mass": lambda state: state.masses.sum()}},
    )
    with pytest.raises(ValueError, match=r"Property 'total_mass' has shape \(1,\)"):
        batch_reporter.report(double_state, 0)
    with pytest.raises(ValueError, match="takes a single system, got 2"):
        batch_reporter.report_final_frame(0, double_state, 0)
    batch_reporter.close()

    # any shape is kept whole for a single system, even if it matches neither count
    assert si_sim_state.n_atoms != 3
    with TrajectoryReporter(
        tmp_path / "single_vector.hdf5",
        prop_calculators={1: {"pos_sum": lambda state: state.positions.sum(dim=0)}},
    ) as vector_reporter:
        vector_reporter.report(si_sim_state, 0)
        stored = vector_reporter.trajectories[0].get_array("pos_sum")
    expected = si_sim_state.positions.sum(dim=0).cpu().numpy()
    np.testing.assert_allclose(stored, expected[None], rtol=1e-6, atol=0)


def test_reporter_mixed_pbc_batch(
    ar_supercell_sim_state: SimState, benzene_sim_state: SimState, tmp_path: Path
) -> None:
    """Each per-system trajectory file stores that system's (3,) pbc row."""
    state = ts.concatenate_states([ar_supercell_sim_state, benzene_sim_state])
    filenames = [tmp_path / "periodic.hdf5", tmp_path / "molecule.hdf5"]
    reporter = TrajectoryReporter(filenames, state_frequency=1)
    reporter.report(state, 0)
    reporter.close()

    expected_rows = ([True] * 3, [False] * 3)
    for filename, expected in zip(filenames, expected_rows, strict=True):
        with TorchSimTrajectory(filename, mode="r") as traj:
            pbc_arr = traj.get_array("pbc")
            assert pbc_arr.shape == (3,)
            assert pbc_arr.tolist() == expected
            round_trip = traj.get_state(frame=0)
        assert round_trip.pbc.tolist() == [expected]


def test_reporter_with_model(
    si_double_sim_state: SimState, tmp_path: Path, lj_model: LennardJonesModel
) -> None:
    """Property calculators taking a model get it from report()."""

    def energy_calculator(state: SimState, model: ModelInterface) -> torch.Tensor:
        return model(state)["energy"]

    filenames = [tmp_path / "model_0.hdf5", tmp_path / "model_1.hdf5"]
    reporter = TrajectoryReporter(
        filenames, state_frequency=1, prop_calculators={1: {"energy": energy_calculator}}
    )
    props = reporter.report(si_double_sim_state, 0, lj_model)
    reporter.close()

    assert len(props) == 2  # One dict per system
    for sys_idx, (system_props, filename) in enumerate(
        zip(props, filenames, strict=True)
    ):
        assert set(system_props) == {"energy"}
        assert isinstance(system_props["energy"], torch.Tensor)
        assert system_props["energy"].shape == (1,)
        assert system_props["energy"] == pytest.approx(49.4150)

        with TorchSimTrajectory(filename, mode="r") as trajectory:
            file_energy = trajectory.get_array("energy")[0]
        expected = lj_model(si_double_sim_state[sys_idx])["energy"]
        np.testing.assert_allclose(file_energy, expected)
        np.testing.assert_allclose(system_props["energy"], expected)
        np.testing.assert_allclose(system_props["energy"], file_energy)


@pytest.mark.parametrize(
    ("modules", "convert", "match"),
    [
        (
            ["ase"],
            lambda traj, _tmp_path: traj.get_atoms(0),
            "ASE is required for state_to_atoms conversion",
        ),
        (
            ["ase", "ase.io", "ase.io.trajectory"],
            lambda traj, tmp_path: traj.write_ase_trajectory(tmp_path / "dummy.traj"),
            "ASE is required to convert to ASE trajectory",
        ),
    ],
    ids=["get_atoms", "write_ase_trajectory"],
)
def test_ase_conversion_importerror(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    trajectory: TorchSimTrajectory,
    random_state: MDState,
    modules: list[str],
    convert: Callable[[TorchSimTrajectory, Path], object],
    match: str,
) -> None:
    """ASE conversions raise ImportError when ASE is missing."""
    for module in modules:
        monkeypatch.setitem(sys.modules, module, None)
    trajectory.write_state(random_state, steps=0)
    with pytest.raises(ImportError, match=match):
        convert(trajectory, tmp_path)


def _integrate(
    system: SimState, model: ModelInterface, reporter: TrajectoryReporter, n_steps: int
) -> SimState:
    """Run 300 K NVT Langevin MD reporting to the given reporter."""
    return ts.integrate(
        system=system,
        model=model,
        timestep=0.001,
        n_steps=n_steps,
        temperature=300.0,
        integrator=ts.Integrator.nvt_langevin,
        trajectory_reporter=reporter,
    )


def _run_integrate(
    system: SimState,
    model: LennardJonesModel,
    traj_files: list[str],
    *,
    n_steps: int,
    state_freq: int = 1,
    prop_freq: int = 1,
    mode: str = "w",
    energy_fn: Callable[[SimState], torch.Tensor] | None = None,
) -> SimState:
    """Run ts.integrate with independent state and property cadences."""
    energy_fn = energy_fn or (lambda state: state.energy)
    reporter = ts.TrajectoryReporter(
        traj_files,
        state_frequency=state_freq,
        prop_calculators={prop_freq: {"potential_energy": energy_fn}},
        trajectory_kwargs={"mode": mode},
    )
    return _integrate(system, model, reporter, n_steps)


def _per_array_steps(traj_file: str | Path) -> dict[str, np.ndarray]:
    """Map array name to its recorded steps, skipping global (step-0-only) arrays."""
    with TorchSimTrajectory(traj_file, mode="r") as traj:
        return {
            name: traj.get_steps(name)
            for name in traj.array_registry
            if set(traj.get_steps(name).tolist()) != {0}
        }


def assert_positions_steps(traj_files: list[str], expected_steps: range) -> None:
    """Every trajectory file holds positions at exactly the expected steps."""
    for traj_file in traj_files:
        with TorchSimTrajectory(traj_file, mode="r") as traj:
            np.testing.assert_allclose(traj.get_steps("positions"), expected_steps)


def assert_last_frames_match(traj_files: list[str], final_state: SimState) -> None:
    """Each file's last positions frame is its system's final geometry."""
    for traj_file, system in zip(traj_files, final_state.split(), strict=True):
        with TorchSimTrajectory(traj_file, mode="r") as traj:
            last_positions = torch.tensor(traj.get_array("positions")[-1])
        torch.testing.assert_close(
            last_positions.to(dtype=final_state.dtype), system.positions
        )


def assert_no_inconsistent_steps_warning(
    recwarn: pytest.WarningsRecorder, caplog: pytest.LogCaptureFixture
) -> None:
    """Neither a warning nor a log record complains about inconsistent last steps."""
    assert not [w for w in recwarn if "Inconsistent last steps" in str(w.message)]
    assert not [rec for rec in caplog.records if "Inconsistent last steps" in rec.message]


def test_optimize_append_to_trajectory(
    si_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """ts.optimize writes step 0 and appends to existing trajectories."""
    traj_files = [str(tmp_path / f"optimize_{idx}.h5") for idx in range(2)]
    opt_state = si_double_sim_state
    for max_steps, mode in ((5, "w"), (7, "a")):
        opt_state = ts.optimize(
            system=opt_state,
            model=lj_model,
            max_steps=max_steps,
            optimizer=ts.Optimizer.fire,
            trajectory_reporter=ts.TrajectoryReporter(
                traj_files, state_frequency=1, trajectory_kwargs={"mode": mode}
            ),
            steps_between_swaps=100,
        )
        # max_steps counts from the start of the first run
        assert_positions_steps(traj_files, range(max_steps + 1))


def test_integrate_append_to_trajectory(
    si_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """ts.integrate writes step 0 and appends to existing trajectories."""
    traj_files = [str(tmp_path / f"integrate_{idx}.h5") for idx in range(2)]
    # without steps, the state is still initialized and written as step 0
    state = _run_integrate(si_double_sim_state, lj_model, traj_files, n_steps=0)
    assert isinstance(state, MDState)
    assert_positions_steps(traj_files, range(1))
    state = _run_integrate(state, lj_model, traj_files, n_steps=5, mode="a")
    assert_positions_steps(traj_files, range(6))
    _run_integrate(state, lj_model, traj_files, n_steps=7, mode="a")
    assert_positions_steps(traj_files, range(13))  # 5 + 7 steps
    # a "w" reporter starts over, and continues once the caller reopened its files
    reporter = ts.TrajectoryReporter(traj_files, state_frequency=1)
    state = _integrate(si_double_sim_state, lj_model, reporter, 3)
    reporter.reopen_trajectories(traj_files)
    _integrate(state, lj_model, reporter, 4)
    assert_positions_steps(traj_files, range(8))  # 3 + 4 steps


@pytest.fixture
def integrated_reporter(
    si_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> TrajectoryReporter:
    """Reporter after 5 MD steps of two systems, recording per-atom velocities."""
    reporter = ts.TrajectoryReporter(
        [str(tmp_path / f"integrated_{idx}.h5") for idx in range(2)],
        state_frequency=1,
        prop_calculators={1: {"velocities": lambda state: state.velocities}},
    )
    _integrate(si_double_sim_state, lj_model, reporter, n_steps=5)
    return reporter


def test_truncate_trajectory(integrated_reporter: TrajectoryReporter) -> None:
    """TorchSimTrajectory.truncate_to_step trims every array and validates the step."""
    filename = integrated_reporter.trajectories[1].filename
    with TorchSimTrajectory(filename, mode="a") as traj:
        traj.truncate_to_step(3)
        global_lengths = {"atomic_numbers": 1, "masses": 1, "pbc": 3}  # step 0 only
        for name in traj.array_registry:
            assert len(traj.get_array(name)) == global_lengths.get(name, 4)
            target_steps = [0] if name in global_lengths else [0, 1, 2, 3]
            np.testing.assert_allclose(traj.get_steps(name), target_steps)
        with pytest.raises(
            ValueError,
            match=(
                r"Cannot truncate to a step greater than the last step\. "
                r"last_written_step=3 < step=10"
            ),
        ):
            traj.truncate_to_step(10)
        with pytest.raises(ValueError, match=r"Step must be larger than 0\. Got step=0"):
            traj.truncate_to_step(0)


def test_truncate_trajectory_reporter(integrated_reporter: TrajectoryReporter) -> None:
    """TrajectoryReporter.truncate_to_step truncates all files to a common step,
    reopening the closed files to read and truncate them.
    """
    reporter = integrated_reporter
    assert not any(traj.is_open for traj in reporter.trajectories)
    assert reporter.last_written_steps == [5, 5]
    reporter.truncate_to_step(step=5)
    assert reporter.last_written_steps == [5, 5]
    with pytest.raises(
        ValueError,
        match=r"Step 7 is greater than the minimum last step across trajectories \(5\)\.",
    ):
        reporter.truncate_to_step(7)
    with pytest.raises(ValueError, match=r"Step must be greater than 0\. Got step=-2"):
        reporter.truncate_to_step(-2)
    reporter.truncate_to_step(3)
    assert reporter.last_written_steps == reporter.last_steps == [3, 3]


def test_integrate_uneven_trajectory_append(
    integrated_reporter: TrajectoryReporter,
    si_double_sim_state: SimState,
    lj_model: LennardJonesModel,
) -> None:
    """ts.integrate refuses to resume files that disagree on their last step.

    It advances a single step counter for the whole batch, so the caller must
    truncate the files to a common step explicitly.
    """
    traj_files = [traj.filename for traj in integrated_reporter.trajectories]
    with TorchSimTrajectory(traj_files[1], mode="a") as traj:
        traj.truncate_to_step(3)

    reporter = ts.TrajectoryReporter(
        traj_files, state_frequency=1, trajectory_kwargs={"mode": "a"}
    )
    with pytest.raises(
        ValueError,
        match=r"last steps: \{[35], [35]\}\. Cannot resume integration from "
        r"inconsistent states\. You can truncate",
    ):
        _integrate(si_double_sim_state, lj_model, reporter, n_steps=4)
    reporter.close()


# ----------------------------------------------------------------------------------
# Resuming and truncating with mismatched array cadences
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("state_freq", "prop_freq"),
    [(1, 1), (10, 1), (100, 10), (100, 30), (10, 100)],
    ids=["matched", "sparse_state", "multiple", "non_multiple", "sparse_prop"],
)
def test_resume_preserves_data_and_monotonicity(
    state_freq: int,
    prop_freq: int,
    si_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    recwarn: pytest.WarningsRecorder,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Resuming with any cadences, incl. non-multiples, keeps every existing row,
    strictly increasing steps per array, and doesn't warn about inconsistent steps.
    """
    traj_files = [str(tmp_path / f"resume_{idx}.h5") for idx in range(2)]
    state = _run_integrate(
        si_double_sim_state,
        lj_model,
        traj_files,
        n_steps=15,
        state_freq=state_freq,
        prop_freq=prop_freq,
    )
    before = {traj_file: _per_array_steps(traj_file) for traj_file in traj_files}

    recwarn.clear()
    with caplog.at_level("WARNING", logger="torch_sim.trajectory"):
        _run_integrate(
            state,
            lj_model,
            traj_files,
            n_steps=12,
            state_freq=state_freq,
            prop_freq=prop_freq,
            mode="a",
        )
    assert_no_inconsistent_steps_warning(recwarn, caplog)

    for traj_file in traj_files:
        after = _per_array_steps(traj_file)
        for name, steps in after.items():
            assert np.all(np.diff(steps) > 0), f"{name} steps not monotonic: {steps}"
        for name, steps in before[traj_file].items():
            assert len(after[name]) >= len(steps)
            assert after[name][-1] >= steps[-1]
            # the pre-existing rows must be preserved verbatim
            np.testing.assert_array_equal(after[name][: len(steps)], steps)


def test_resume_continues_on_absolute_grid(
    si_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Each array resumes on its own absolute lattice."""
    traj_files = [str(tmp_path / f"abs_grid_{idx}.h5") for idx in range(2)]
    state, state_freq, prop_freq = si_double_sim_state, 10, 3

    # both runs end on a step divisible by 10 and by 3, so no final frame is
    # written off-grid and every step must lie on its array's own lattice
    for mode in ("w", "a"):
        state = _run_integrate(
            state,
            lj_model,
            traj_files,
            n_steps=30,
            state_freq=state_freq,
            prop_freq=prop_freq,
            mode=mode,
        )

    for traj_file in traj_files:
        with TorchSimTrajectory(traj_file, mode="r") as traj:
            pos_steps = traj.get_steps("positions")
            energy_steps = traj.get_steps("potential_energy")
        assert np.all(pos_steps % state_freq == 0)
        assert np.all(energy_steps % prop_freq == 0)
        # both grids span the interruption at step 30
        assert pos_steps[-1] == 60
        assert energy_steps[-1] == 60
        assert 30 in pos_steps.tolist()
        assert 33 in energy_steps.tolist()


def test_truncate_aligns_all_arrays(test_file: Path, random_state: MDState) -> None:
    """last_step tracks positions, last_written_step all arrays; truncation trims every
    array, not just those on the positions grid, and is a no-op for a step no array
    exceeds.
    """
    with TorchSimTrajectory(test_file, mode="w") as traj:
        assert traj.last_step is None
        assert traj.last_written_step is None
        for step in (0, 100):
            traj.write_state(random_state, step)
        for step in range(0, 121, 30):
            traj.write_arrays({"potential_energy": torch.tensor([float(step)])}, step)

        assert traj.last_step == traj.last_step_of("positions") == 100
        assert traj.last_written_step == traj.last_step_of("potential_energy") == 120
        assert traj.last_step_of("not_an_array") is None

        before = {name: traj.get_steps(name).copy() for name in traj.array_registry}
        traj.truncate_to_step(120)
        for name, steps in before.items():
            np.testing.assert_array_equal(traj.get_steps(name), steps)

        # align every array to the last positions frame
        traj.truncate_to_step(100)
        assert traj.last_written_step == 100
        for name in traj.array_registry:
            assert traj.get_steps(name)[-1] <= 100

        # a subsequent write at step 101 must now succeed
        traj.write_state(random_state, 101)
        traj.write_arrays({"potential_energy": torch.tensor([101.0])}, 101)
        assert traj.last_written_step == 101


def test_autobatcher_swap_does_not_warn(
    lj_model: LennardJonesModel,
    ar_supercell_sim_state: SimState,
    tmp_path: Path,
    recwarn: pytest.WarningsRecorder,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The InFlightAutoBatcher reopen path stays quiet under mismatched cadences."""
    torch.manual_seed(0)
    # staggered perturbations make systems converge in different swaps, so that a
    # surviving system's file is reopened mid-run with its property array ahead of
    # its positions array - the only configuration that trips the removed check
    substates = []
    for scale in (0.02, 0.05, 0.08, 0.12, 0.16, 0.2):
        substate = ar_supercell_sim_state.clone()
        substate.positions = (
            substate.positions + torch.randn_like(substate.positions) * scale
        )
        substates.append(substate)
    multi_state = ts.initialize_state(substates, lj_model.device, lj_model.dtype)

    traj_files = [
        str(tmp_path / f"swap_{idx}.h5") for idx in range(multi_state.n_systems)
    ]
    reporter = ts.TrajectoryReporter(
        traj_files,
        state_frequency=10,
        prop_calculators={1: {"potential_energy": lambda state: state.energy}},
    )
    autobatcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=70
    )

    opened: set[str] = set()
    reopened_mid_run: list[str] = []
    original_reopen = reporter.reopen_trajectories

    def spy(filenames: list[str]) -> None:
        for name in map(str, filenames):
            if name in opened:
                reopened_mid_run.append(name)
            opened.add(name)
        original_reopen(filenames)

    monkeypatch.setattr(reporter, "reopen_trajectories", spy)

    recwarn.clear()
    with caplog.at_level("WARNING", logger="torch_sim.trajectory"):
        ts.optimize(
            system=multi_state,
            model=lj_model,
            optimizer=ts.Optimizer.fire,
            convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
            trajectory_reporter=reporter,
            autobatcher=autobatcher,
            max_steps=200,
            steps_between_swaps=5,
        )

    assert reopened_mid_run, "no system survived a swap, scenario not exercised"
    assert_no_inconsistent_steps_warning(recwarn, caplog)


# ----------------------------------------------------------------------------------
# final frame recording
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("state_freq", "prop_freq", "n_steps"),
    [
        (10, 10, 10),
        (10, 10, 13),
        (100, 10, 150),
        (10, 1, 15),
        (100, 30, 155),
        (10, 3, 20),
    ],
    ids=[
        "on_grid",
        "off_grid",
        "on_prop_grid",
        "dense_prop",
        "non_multiple",
        "on_state_grid",
    ],
)
def test_final_frame_is_recorded(
    state_freq: int,
    prop_freq: int,
    n_steps: int,
    si_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
) -> None:
    """The last recorded frame is the final state, on-grid or not.

    The ``on_prop_grid`` and ``dense_prop`` cases end on the property cadence but
    off the state cadence, so a guard keyed off the largest step across all arrays
    would skip the final state write. ``on_state_grid`` ends on the state cadence
    only, so a guard keyed off the positions would skip the final properties.
    """
    traj_files = [str(tmp_path / f"final_frame_{idx}.h5") for idx in range(2)]
    final_state = _run_integrate(
        si_double_sim_state,
        lj_model,
        traj_files,
        n_steps=n_steps,
        state_freq=state_freq,
        prop_freq=prop_freq,
    )

    for traj_file in traj_files:
        with TorchSimTrajectory(traj_file, mode="r") as traj:
            assert traj.get_steps("positions")[-1] == n_steps
            assert traj.get_steps("potential_energy")[-1] == n_steps
    assert_last_frames_match(traj_files, final_state)


@pytest.mark.parametrize(
    ("prop_freq", "n_steps"), [(5, 10), (1, 12), (5, 12)], ids=["on", "dense", "off"]
)
def test_no_duplicate_final_frame(
    prop_freq: int,
    n_steps: int,
    si_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
) -> None:
    """The final frame is written, and calculators sampled, once per step."""
    traj_files = [str(tmp_path / f"no_dupe_{idx}.h5") for idx in range(2)]
    n_calls = 0

    def energy(state: SimState) -> torch.Tensor:
        nonlocal n_calls  # stateful calculators must not see the last step twice
        n_calls += 1
        return state.energy

    _run_integrate(
        si_double_sim_state,
        lj_model,
        traj_files,
        n_steps=n_steps,
        state_freq=5,
        prop_freq=prop_freq,
        energy_fn=energy,
    )

    prop_steps = sorted({*range(0, n_steps + 1, prop_freq), n_steps})
    state_steps = sorted({*range(0, n_steps + 1, 5), n_steps})
    assert n_calls == len(prop_steps)
    for traj_file in traj_files:
        with TorchSimTrajectory(traj_file, mode="r") as traj:
            np.testing.assert_array_equal(traj.get_steps("positions"), state_steps)
            np.testing.assert_array_equal(traj.get_steps("potential_energy"), prop_steps)


def test_optimize_records_converged_state(
    si_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """The converged geometry appears in its own trajectory."""
    traj_files = [str(tmp_path / f"opt_final_{idx}.h5") for idx in range(2)]
    state = si_double_sim_state
    state.positions += torch.randn_like(state.positions) * 0.05

    reporter = ts.TrajectoryReporter(traj_files, state_frequency=10)
    final_states = ts.optimize(
        system=state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        trajectory_reporter=reporter,
        max_steps=100,
        steps_between_swaps=5,
    )

    assert_last_frames_match(traj_files, final_states)


def test_optimize_final_frame_for_early_converging_systems(
    lj_model: LennardJonesModel,
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    tmp_path: Path,
) -> None:
    """Systems popped out mid-run still get their final frame written."""
    torch.manual_seed(0)
    states = [
        ar_supercell_sim_state,
        fe_supercell_sim_state,
        ar_supercell_sim_state,
        fe_supercell_sim_state,
    ]
    multi_state = ts.initialize_state(states, lj_model.device, lj_model.dtype)
    for sub, scale in enumerate((0.01, 0.05, 0.1, 0.2)):
        mask = multi_state.system_idx == sub
        multi_state.positions[mask] += (
            torch.randn_like(multi_state.positions[mask]) * scale
        )

    traj_files = [
        str(tmp_path / f"early_conv_{idx}.h5") for idx in range(multi_state.n_systems)
    ]
    reporter = ts.TrajectoryReporter(traj_files, state_frequency=10)
    autobatcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=260
    )

    final_states = ts.optimize(
        system=multi_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        trajectory_reporter=reporter,
        autobatcher=autobatcher,
        max_steps=50,
        steps_between_swaps=5,
    )

    # every file, not just those in the final batch, ends at its system's final geometry
    assert_last_frames_match(traj_files, final_states)
