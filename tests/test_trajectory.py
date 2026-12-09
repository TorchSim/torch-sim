import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch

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
    assert os.path.isfile(test_file)
    assert traj.is_open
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


def test_write_arrays_basic(trajectory: TorchSimTrajectory) -> None:
    """Test writing basic arrays."""
    rng = np.random.default_rng(seed=0)
    positions = rng.random((10, 3)).astype(np.float32)
    velocities = rng.random((10, 3)).astype(np.float32)

    data = {"positions": positions, "velocities": velocities}
    trajectory.write_arrays(data, steps=0)

    assert "positions" in trajectory.array_registry
    assert "velocities" in trajectory.array_registry
    assert len(trajectory) == 1


def test_write_arrays_multiple_frames(trajectory: TorchSimTrajectory) -> None:
    """Test writing multiple frames."""
    rng = np.random.default_rng(seed=0)
    positions1 = rng.random((10, 3)).astype(np.float32)
    positions2 = positions1 + 0.1

    trajectory.write_arrays({"positions": positions1}, steps=0)
    trajectory.write_arrays({"positions": positions2}, steps=1)

    assert len(trajectory) == 2
    read_positions = trajectory.get_array("positions")
    assert read_positions.shape == (2, 10, 3)


def test_write_state_single(
    trajectory: TorchSimTrajectory, random_state: MDState
) -> None:
    """Test writing a single MDState."""
    trajectory.write_state(random_state, steps=0)

    assert "positions" in trajectory.array_registry
    assert len(trajectory) == 1

    assert trajectory.get_array("positions").shape == (1, 10, 3)
    assert trajectory.get_array("atomic_numbers").shape == (1, 10)
    assert trajectory.get_array("cell").shape == (1, 3, 3)
    assert trajectory.get_array("pbc").shape == (3,)


def test_write_state_multiple(
    trajectory: TorchSimTrajectory, random_state: MDState
) -> None:
    """Test writing multiple MDStates."""
    trajectory.write_state([random_state, random_state], [0, 1])

    assert len(trajectory) == 2
    assert trajectory.get_array("positions").shape == (2, 10, 3)
    assert trajectory.get_array("atomic_numbers").shape == (1, 10)
    assert trajectory.get_array("cell").shape == (2, 3, 3)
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


def test_optional_arrays(trajectory: TorchSimTrajectory, random_state: MDState) -> None:
    """Test writing optional arrays."""
    trajectory.write_state(
        random_state,
        steps=0,
        save_velocities=True,
        save_forces=True,
    )

    assert "velocities" in trajectory.array_registry
    assert "forces" in trajectory.array_registry


def test_variable_cell_masses_atomic_numbers(
    trajectory: TorchSimTrajectory, random_state: MDState
) -> None:
    """Test handling of variable cell and masses."""
    trajectory.write_state(
        [random_state, random_state],
        [0, 1],
        variable_cell=True,
        variable_masses=True,
        variable_atomic_numbers=True,
    )

    assert "cell" in trajectory.array_registry
    assert "masses" in trajectory.array_registry
    assert "atomic_numbers" in trajectory.array_registry

    assert trajectory.get_array("cell").shape == (2, 3, 3)
    assert trajectory.get_array("masses").shape == (2, 10)
    assert trajectory.get_array("atomic_numbers").shape == (2, 10)


def test_data_type_coercion(test_file: Path) -> None:
    """Test data type coercion options."""
    traj = TorchSimTrajectory(
        test_file,
        coerce_to_float32=True,
        coerce_to_int32=True,
        mode="w",
    )

    rng = np.random.default_rng(seed=0)
    float64_data = rng.random((10, 3)).astype(np.float64)
    int64_data = rng.integers(0, 10, (10, 3), dtype=np.int64)

    traj.write_arrays(
        {"float_array": float64_data, "int_array": int64_data},
        steps=0,
    )

    assert traj.get_array("float_array").dtype == np.float32
    assert traj.get_array("int_array").dtype == np.int32
    traj.close()


def test_invalid_writes(trajectory: TorchSimTrajectory) -> None:
    """Test error handling for invalid writes."""
    rng = np.random.default_rng(seed=0)
    positions = rng.random((10, 3)).astype(np.float32)
    trajectory.write_arrays({"positions": positions}, steps=0)

    # Test duplicate step
    with pytest.raises(ValueError, match="must be greater than the last recorded step"):
        trajectory.write_arrays({"positions": positions}, steps=0)

    # Test wrong shape
    wrong_shape = rng.random((11, 3)).astype(np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        trajectory.write_arrays({"positions": wrong_shape}, steps=1)

    with pytest.raises(ValueError, match="must not contain '/'"):
        trajectory.write_arrays({"forces/x": positions}, steps=1)
    with pytest.raises(ValueError, match="empty frame shape"):
        trajectory.write_arrays({"empty": np.zeros((0, 3))}, steps=1)
    with pytest.raises(ValueError, match="must match the number of frames"):
        trajectory.write_arrays({"positions": np.zeros((2, 10, 3))}, steps=[1, 2, 3])
    with pytest.raises(OverflowError):  # steps are int32 on disk
        trajectory.write_arrays({"positions": positions}, steps=2**31)
    assert trajectory.get_steps("positions").tolist() == [0]
    assert list(trajectory.array_registry) == ["positions"]


def test_context_manager(test_file: Path) -> None:
    """Test context manager protocol."""
    with TorchSimTrajectory(test_file, mode="w") as traj:
        assert traj.is_open
        rng = np.random.default_rng(seed=0)
        positions = rng.random((10, 3)).astype(np.float32)
        traj.write_arrays({"positions": positions}, steps=0)

    assert not traj.is_open
    assert traj.filename == str(test_file)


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


def test_closed_reporter_reopen_operations(
    tmp_path: Path, si_sim_state: SimState
) -> None:
    """TrajectoryReporter methods reopen closed files cleanly."""
    reporter = TrajectoryReporter(tmp_path / "closed_reopen.h5", state_frequency=1)
    reporter.report(si_sim_state, step=1)
    reporter.report(si_sim_state, step=2)
    reporter.close()
    assert not reporter.trajectories[0].is_open
    assert reporter.last_steps == [2]
    assert reporter.last_written_steps == [2]
    reporter.truncate_to_step(1)
    assert reporter.last_steps == [1]
    assert reporter.last_written_steps == [1]


def test_get_steps(trajectory: TorchSimTrajectory) -> None:
    """Test step number retrieval."""
    rng = np.random.default_rng(seed=0)
    positions = rng.random((10, 3)).astype(np.float32)
    trajectory.write_arrays({"positions": positions}, steps=5)

    steps = trajectory.get_steps("positions")
    assert steps == [5]


def test_last_step_returns_none_for_empty(test_file: Path) -> None:
    """Test that last_step returns None for empty trajectories."""
    # Test with empty trajectory
    with TorchSimTrajectory(test_file, mode="w") as traj:
        assert traj.last_step is None

    # Test after writing step 0
    rng = np.random.default_rng()
    with TorchSimTrajectory(test_file, mode="a") as traj:
        positions = rng.random((10, 3)).astype(np.float32)
        traj.write_arrays({"positions": positions}, steps=0)
        assert traj.last_step == 0

    # Test that it persists when reopening
    with TorchSimTrajectory(test_file, mode="r") as traj:
        assert traj.last_step == 0


def test_compression(test_file: Path) -> None:
    """Test file compression and frame-aligned chunking."""
    # Write multi-frame structured data with and without compression
    base = np.linspace(0.0, 10.0, 300, dtype=np.float32).reshape(100, 3)
    frames = np.stack([base + 0.001 * idx for idx in range(60)], axis=0)
    steps = list(range(60))

    traj_compressed = TorchSimTrajectory(test_file, compress_data=True, mode="w")
    traj_compressed.write_arrays({"data": frames}, steps=steps)
    data, steps_node = (
        traj_compressed._file["/data/data"],
        traj_compressed._file["/steps/data"],
    )
    # frame-aligned ~64 KiB chunks: 65536 // (100 * 3 * 4 bytes) = 54 frames, and
    # int32 steps hit the 1024-frame cap
    assert (data.chunks, steps_node.chunks) == ((54, 100, 3), (1024,))
    assert (data.compression, data.compression_opts, data.shuffle) == ("gzip", 1, True)
    assert (steps_node.dtype, steps_node.compression) == (np.int32, "gzip")
    traj_compressed.close()
    size_compressed = os.path.getsize(test_file)

    traj_uncompressed = TorchSimTrajectory(
        test_file,
        compress_data=False,
        mode="w",
    )
    traj_uncompressed.write_arrays({"data": frames}, steps=steps)
    assert traj_uncompressed._file["/data/data"].compression is None
    traj_uncompressed.close()
    size_uncompressed = os.path.getsize(test_file)

    assert size_compressed < size_uncompressed


def test_file_modes(test_file: Path) -> None:
    """Test different file opening modes."""
    # Write initial data
    traj = TorchSimTrajectory(test_file, mode="w")
    rng = np.random.default_rng(seed=0)
    positions = rng.random((10, 3)).astype(np.float32)
    traj.write_arrays({"positions": positions}, steps=0)
    traj.close()

    # Try to open in read mode
    traj_read = TorchSimTrajectory(test_file, mode="r")
    assert len(traj_read) == 1
    traj_read.close()

    # Try to append
    traj_append = TorchSimTrajectory(test_file, mode="a")
    positions2 = positions + 0.1
    traj_append.write_arrays({"positions": positions2}, steps=1)
    assert len(traj_append) == 2
    traj_append.close()


def test_data_type_conversions(test_file: Path) -> None:
    """Test various data type conversions for both numpy and torch tensors."""
    traj = TorchSimTrajectory(
        test_file,
        coerce_to_float32=True,
        coerce_to_int32=True,
        mode="w",
    )

    rng = np.random.default_rng(seed=0)
    # Test data with different types
    test_data: dict[str, np.ndarray | torch.Tensor] = {
        # NumPy arrays
        "np_float64": rng.random((10, 3)).astype(np.float64),
        "np_float32": rng.random((10, 3)).astype(np.float32),
        "np_int64": rng.integers(0, 10, (10, 3), dtype=np.int64),
        "np_int32": rng.integers(0, 10, (10, 3), dtype=np.int32),
        "np_bool": rng.choice([True, False], (10, 3)),
        # PyTorch tensors
        "torch_float64": torch.randn(10, 3, dtype=torch.float64),
        "torch_float32": torch.randn(10, 3, dtype=torch.float32),
        "torch_int64": torch.randint(0, 10, (10, 3), dtype=torch.int64),
        "torch_int32": torch.randint(0, 10, (10, 3), dtype=torch.int32),
        "torch_bool": torch.randint(0, 2, (10, 3), dtype=torch.bool),
    }

    # Write all arrays
    traj.write_arrays(test_data, steps=0)

    # Expected dtype mappings with coercion
    expected_dtypes = {
        "np_float64": np.float32,  # Coerced to float32
        "np_float32": np.float32,  # Already float32
        "np_int64": np.int32,  # Coerced to int32
        "np_int32": np.int32,  # Already int32
        "np_bool": np.bool_,  # Bools unchanged
        "torch_float64": np.float32,  # Coerced to float32
        "torch_float32": np.float32,  # Already float32
        "torch_int64": np.int32,  # Coerced to int32
        "torch_int32": np.int32,  # Already int32
        "torch_bool": np.bool_,  # Bools unchanged
    }

    # Verify all dtypes
    for name, expected_dtype in expected_dtypes.items():
        stored_array = traj.get_array(name)
        assert stored_array.dtype == expected_dtype, f"Wrong dtype for {name}"

    traj.close()


def test_no_data_type_coercion(test_file: Path) -> None:
    """Test behavior when coercion is disabled."""
    traj = TorchSimTrajectory(
        test_file,
        coerce_to_float32=False,
        coerce_to_int32=False,
        mode="w",
    )

    rng = np.random.default_rng(seed=0)
    test_data = {
        "float64": rng.random((10, 3)).astype(np.float64),
        "int64": rng.integers(0, 10, (10, 3), dtype=np.int64),
    }

    traj.write_arrays(test_data, steps=0)

    # Verify dtypes are preserved
    assert traj.get_array("float64").dtype == np.float64
    assert traj.get_array("int64").dtype == np.int64

    traj.close()


def test_mixed_precision_writes(test_file: Path) -> None:
    """Test writing mixed precision data across multiple frames."""
    traj = TorchSimTrajectory(
        test_file,
        coerce_to_float32=True,
        mode="w",
    )

    # Write float64 first
    frame1 = {"positions": torch.randn(10, 3, dtype=torch.float64)}
    traj.write_arrays(frame1, steps=0)

    # Write float32 second
    frame2 = {"positions": torch.randn(10, 3, dtype=torch.float32)}
    traj.write_arrays(frame2, steps=1)

    # Both should be stored as float32
    stored_data = traj.get_array("positions")
    assert stored_data.dtype == np.float32
    assert stored_data.shape == (2, 10, 3)

    traj.close()


def test_invalid_dtype_handling(test_file: Path) -> None:
    """Test handling of unsupported data types."""
    traj = TorchSimTrajectory(test_file, mode="w")

    # Test complex numbers
    complex_data = {
        "complex": np.random.default_rng(seed=0).random((10, 3)).astype(np.float16)
    }
    with pytest.raises(ValueError, match=r"Unsupported array.dtype="):
        traj.write_arrays(complex_data, steps=0)

    # Test string data
    string_data = {"strings": np.array([["a", "b", "c"]] * 10)}
    with pytest.raises(ValueError, match=r"Unsupported array.dtype="):
        traj.write_arrays(string_data, steps=0)

    traj.close()


def test_scalar_dtype_handling(test_file: Path) -> None:
    """Test handling of scalar values with different dtypes."""
    traj = TorchSimTrajectory(
        test_file, coerce_to_float32=True, coerce_to_int32=True, mode="w"
    )

    scalar_data: dict[str, np.ndarray | np.generic | torch.Tensor] = {
        "float64_scalar": np.float64(1.0),
        "float32_scalar": np.float32(1.0),
        "int64_scalar": np.int64(1),
        "int32_scalar": np.int32(1),
        "bool_scalar": np.bool_(True),  # noqa: FBT003
        "torch_float_scalar": torch.tensor(1.0, dtype=torch.float64),
        "torch_int_scalar": torch.tensor(1, dtype=torch.int64),
        "torch_bool_scalar": torch.tensor(data=True),
    }

    traj.write_arrays(scalar_data, steps=0)

    # Verify scalar dtypes
    assert traj.get_array("float64_scalar").dtype == np.float32
    assert traj.get_array("int64_scalar").dtype == np.int32
    assert traj.get_array("bool_scalar").dtype == np.bool_
    assert traj.get_array("torch_float_scalar").dtype == np.float32
    assert traj.get_array("torch_int_scalar").dtype == np.int32
    assert traj.get_array("torch_bool_scalar").dtype == np.bool_

    traj.close()


def test_get_structure(trajectory: TorchSimTrajectory, random_state: MDState) -> None:
    """Test retrieving a pymatgen Structure from trajectory."""
    from pymatgen.core import Structure

    # Write a state to the trajectory
    trajectory.write_state(random_state, steps=0)

    # Get structure
    structure = trajectory.get_structure(frame=0)

    # Test return type
    assert isinstance(structure, Structure)

    # Test basic properties
    assert len(structure) == len(random_state.atomic_numbers)
    np.testing.assert_allclose(random_state.cell.numpy()[0], structure.lattice.matrix.T)
    np.testing.assert_allclose(structure.cart_coords, random_state.positions.numpy())

    # Test species assignment
    expected_species = [int(num) for num in random_state.atomic_numbers]
    assert [int(site.specie.Z) for site in structure] == expected_species


def test_get_atoms(trajectory: TorchSimTrajectory, random_state: MDState) -> None:
    """Test retrieving an ASE Atoms object from trajectory."""
    from ase import Atoms

    # Write a state to the trajectory
    trajectory.write_state(random_state, steps=0)

    # Get atoms
    atoms = trajectory.get_atoms(frame=0)

    # Test return type
    assert isinstance(atoms, Atoms)

    # Test basic properties
    assert len(atoms) == len(random_state.atomic_numbers)
    np.testing.assert_allclose(atoms.get_cell(), random_state.row_vector_cell.numpy()[0])
    np.testing.assert_allclose(atoms.get_positions(), random_state.positions.numpy())
    np.testing.assert_allclose(
        atoms.get_atomic_numbers(), random_state.atomic_numbers.numpy()
    )
    np.testing.assert_array_equal(atoms.pbc, random_state.pbc[0].detach().cpu().numpy())


def test_get_state(trajectory: TorchSimTrajectory, random_state: MDState) -> None:
    """Test retrieving a SimState object from trajectory."""
    # Write a state to the trajectory
    trajectory.write_state(random_state, steps=0)

    # Get state with different device/dtype combinations
    test_cases = [
        (torch.device("cpu"), torch.float32),  # Explicit CPU, float32
        (torch.device("cpu"), torch.float64),  # Explicit CPU, float64
    ]

    for device, dtype in test_cases:
        state = trajectory.get_state(frame=0, device=device, dtype=dtype)

        # Test basic properties
        assert state.positions.shape == random_state.positions.shape
        assert state.atomic_numbers.shape == random_state.atomic_numbers.shape
        assert state.cell.shape == random_state.cell.shape

        # Test device placement
        expected_device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        assert state.positions.device == expected_device
        assert state.cell.device == expected_device

        # Test dtype
        expected_dtype = dtype or torch.float64
        assert state.positions.dtype == expected_dtype
        assert state.cell.dtype == expected_dtype
        assert state.atomic_numbers.dtype == torch.int  # Should always be int
        assert state.pbc.dtype == torch.bool  # Should always be bool

        # Test values (convert to CPU for comparison)
        np.testing.assert_allclose(state.positions, random_state.positions)
        np.testing.assert_allclose(state.cell, random_state.cell)
        np.testing.assert_allclose(state.atomic_numbers, random_state.atomic_numbers)
        assert torch.equal(state.pbc, random_state.pbc)


def test_write_ase_trajectory(
    tmp_path: Path, trajectory: TorchSimTrajectory, random_state: MDState
) -> None:
    """Test converting a trajectory to an ASE Trajectory object."""
    from ase.io.trajectory import TrajectoryReader

    # Write states to the trajectory
    trajectory.write_state(random_state, steps=0)
    trajectory.write_state(random_state, steps=1)

    # Convert to ASE trajectory
    ase_traj = trajectory.write_ase_trajectory(tmp_path / "temp.traj")

    # Test that it's the right type
    assert isinstance(ase_traj, TrajectoryReader)

    # Test number of frames
    assert len(ase_traj) == 2

    # Test frame contents
    for atoms in ase_traj:
        # Check basic properties match
        assert len(atoms) == len(random_state.atomic_numbers)
        np.testing.assert_allclose(
            atoms.get_cell(), random_state.row_vector_cell.numpy()[0]
        )
        np.testing.assert_allclose(atoms.get_positions(), random_state.positions.numpy())
        np.testing.assert_allclose(
            atoms.get_atomic_numbers(), random_state.atomic_numbers.numpy()
        )
        np.testing.assert_array_equal(atoms.pbc, random_state.pbc[0].numpy())

    # Clean up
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


def test_report_no_properties(si_sim_state: SimState, tmp_path: Path) -> None:
    """Test TrajectoryReporter with no properties."""
    reporter = TrajectoryReporter(tmp_path / "no_properties.hdf5", state_frequency=1)
    # Run several steps
    for step in range(5):
        reporter.report(si_sim_state, step)

    reporter.close()

    # Verify file was created
    assert os.path.isfile(tmp_path / "no_properties.hdf5")

    # Open trajectory and check contents
    with TorchSimTrajectory(tmp_path / "no_properties.hdf5", mode="r") as trajectory:
        assert len(trajectory) == 5  # 5 frames
        assert "positions" in trajectory.array_registry
        assert "cell" in trajectory.array_registry
        assert "atomic_numbers" in trajectory.array_registry


def test_report_no_filenames(si_sim_state: SimState, prop_calculators: dict) -> None:
    """Test TrajectoryReporter with no filenames."""
    triple_state = ts.initialize_state(
        [si_sim_state.clone() for _ in range(3)],
        device=si_sim_state.device,
        dtype=si_sim_state.dtype,
    )

    reporter = TrajectoryReporter(
        filenames=None,
        state_frequency=1,
        prop_calculators=prop_calculators,
    )
    # Run several steps
    all_props = []
    for step in range(5):
        props = reporter.report(triple_state, step)
        all_props.append(props)

    reporter.close()

    # 5 steps, 3 batches, 2 properties
    assert len(all_props) == 5
    assert len(all_props[0]) == 3
    assert len(all_props[0][0]) == 2


def test_single_batch_reporter(
    si_sim_state: SimState, tmp_path: Path, prop_calculators: dict
) -> None:
    """Test TrajectoryReporter with a single batch."""
    # Create a reporter with a single file
    reporter = TrajectoryReporter(
        tmp_path / "single_batch.hdf5",
        state_frequency=1,
        prop_calculators=prop_calculators,
    )

    # Run several steps
    for step in range(5):
        reporter.report(si_sim_state, step)

    reporter.close()

    # Verify file was created
    assert os.path.isfile(tmp_path / "single_batch.hdf5")

    # Open trajectory and check contents
    trajectory = TorchSimTrajectory(tmp_path / "single_batch.hdf5", mode="r")

    # Check state data
    assert len(trajectory) == 5  # 5 frames
    assert "positions" in trajectory.array_registry
    assert "cell" in trajectory.array_registry
    assert "atomic_numbers" in trajectory.array_registry

    # Check property data
    assert "ones" in trajectory.array_registry
    assert "center_of_mass" in trajectory.array_registry
    assert trajectory.get_array("ones").shape[0] == 5  # 5 frames

    trajectory.close()


def test_multi_batch_reporter_filenames_none(
    si_double_sim_state: SimState, prop_calculators: dict
) -> None:
    """In-memory reports select properties by each system's step or force."""
    enabled = prop_calculators[1]
    reporter = TrajectoryReporter(
        None,
        prop_calculators={2: enabled, 0: {"disabled": enabled["ones"]}},
    )

    first, second = reporter.report(si_double_sim_state, 0)
    assert first.keys() == second.keys() == enabled.keys()

    first, second = reporter.report(si_double_sim_state, [2, 3])
    assert first.keys() == enabled.keys()
    assert second == {}

    first, second = reporter.report(si_double_sim_state, [3, 5], force=True)
    assert first.keys() == second.keys() == enabled.keys()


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

    # Run several steps
    for step in range(5):
        reporter.report(si_double_sim_state, step)

    reporter.close()
    assert calls == [2] * 5

    # Verify files were created
    assert os.path.isfile(tmp_path / "batch0.hdf5")
    assert os.path.isfile(tmp_path / "batch1.hdf5")

    # Open trajectories and check contents
    traj0 = TorchSimTrajectory(tmp_path / "batch0.hdf5", mode="r")
    traj1 = TorchSimTrajectory(tmp_path / "batch1.hdf5", mode="r")

    # Check state data in both files
    assert len(traj0) == 5  # 5 frames
    assert len(traj1) == 5  # 5 frames

    # Check that each trajectory has the correct number of atoms
    # (should be half of the total in the double state)
    atoms_per_system = si_double_sim_state.positions.shape[0] // 2
    assert traj0.get_array("positions").shape[1] == atoms_per_system
    assert traj1.get_array("positions").shape[1] == atoms_per_system

    # Check property data
    assert "ones" in traj0.array_registry
    assert "center_of_mass" in traj0.array_registry
    assert "ones" in traj1.array_registry
    assert "center_of_mass" in traj1.array_registry
    # each file holds its own system's row of the batched result
    assert traj0.get_array("system_id").ravel().tolist() == [0] * 5
    assert traj1.get_array("system_id").ravel().tolist() == [1] * 5

    traj0.close()
    traj1.close()


def test_property_model_consistency(
    si_sim_state: SimState,
    ar_supercell_sim_state: SimState,
    tmp_path: Path,
    prop_calculators: dict,
) -> None:
    """Per-system properties match between single and multi-system reporting."""
    # two different systems, so a property leaking between files is caught
    double_state = ts.concatenate_states([si_sim_state, ar_supercell_sim_state])
    single_reporters = []
    for system_idx in range(2):
        # Extract single batch states
        single_state = double_state[system_idx]
        reporter = TrajectoryReporter(
            tmp_path / f"single_{system_idx}.hdf5",
            state_frequency=1,
            prop_calculators=prop_calculators,
        )
        # Run one step
        reporter.report(single_state, 0)
        reporter.close()
        single_reporters.append(
            TorchSimTrajectory(tmp_path / f"single_{system_idx}.hdf5", mode="r")
        )

    # Create multi-batch reporter
    multi_reporter = TrajectoryReporter(
        [tmp_path / "multi_0.hdf5", tmp_path / "multi_1.hdf5"],
        state_frequency=1,
        prop_calculators=prop_calculators,
    )
    multi_reporter.report(double_state, 0)
    multi_reporter.close()

    multi_trajectories = [
        TorchSimTrajectory(tmp_path / "multi_0.hdf5", mode="r"),
        TorchSimTrajectory(tmp_path / "multi_1.hdf5", mode="r"),
    ]

    # Compare property values between single and multi-system approaches
    for system_idx in range(2):
        single_ke = single_reporters[system_idx].get_array("ones")[0]
        multi_ke = multi_trajectories[system_idx].get_array("ones")[0]
        assert torch.allclose(torch.tensor(single_ke), torch.tensor(multi_ke))

        single_com = single_reporters[system_idx].get_array("center_of_mass")[0]
        multi_com = multi_trajectories[system_idx].get_array("center_of_mass")[0]
        np.testing.assert_array_equal(single_com, multi_com)
    coms = [traj.get_array("center_of_mass")[0] for traj in multi_trajectories]
    assert not np.allclose(*coms)  # the two systems differ

    # Close all trajectories
    for traj in single_reporters + multi_trajectories:
        traj.close()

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
    """Test TrajectoryReporter with a model argument in property calculators."""

    # Create a property calculator that uses the model
    def energy_calculator(state: SimState, model: ModelInterface) -> torch.Tensor:
        output = model(state)
        # Calculate a property that depends on the model
        return output["energy"]

    prop_calculators = {1: {"energy": energy_calculator}}

    # Create reporter
    reporter = TrajectoryReporter(
        [tmp_path / "model_0.hdf5", tmp_path / "model_1.hdf5"],
        state_frequency=1,
        prop_calculators=prop_calculators,
    )

    # Run with model and get properties
    props = reporter.report(si_double_sim_state, 0, lj_model)
    reporter.close()

    # Verify properties were returned
    assert len(props) == 2  # One dict per system
    for system_props in props:
        assert set(system_props) == {"energy"}
        assert isinstance(system_props["energy"], torch.Tensor)
        assert system_props["energy"].shape == (1,)
        assert system_props["energy"] == pytest.approx(49.4150)

    # Verify property was calculated correctly
    trajectories = [
        TorchSimTrajectory(tmp_path / "model_0.hdf5", mode="r"),
        TorchSimTrajectory(tmp_path / "model_1.hdf5", mode="r"),
    ]

    for sys_idx, trajectory in enumerate(trajectories):
        # Get the property value from file
        file_energy = trajectory.get_array("energy")[0]
        system_props = props[sys_idx]

        # Calculate expected value
        substate = si_double_sim_state[sys_idx]
        expected = lj_model(substate)["energy"]

        # Compare file contents with expected
        np.testing.assert_allclose(file_energy, expected)
        # Compare returned properties with expected
        np.testing.assert_allclose(system_props["energy"], expected)
        # Compare returned properties with file contents
        np.testing.assert_allclose(system_props["energy"], file_energy)

        trajectory.close()


def test_get_atoms_importerror(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Simulate missing ase
    monkeypatch.setitem(sys.modules, "ase", None)

    traj = TorchSimTrajectory(tmp_path / "dummy.h5", mode="w")
    # Write minimal data so get_atoms can be called
    state = SimState(
        positions=torch.zeros(1, 3),
        masses=torch.ones(1),
        cell=torch.eye(3).unsqueeze(0),
        pbc=True,
        atomic_numbers=torch.ones(1, dtype=torch.int),
    )
    traj.write_state(state, steps=0)

    with pytest.raises(
        ImportError,
        match="ASE is required for state_to_atoms conversion",
    ):
        traj.get_atoms(0)
    traj.close()


def test_write_ase_trajectory_importerror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Simulate missing ase.io.trajectory
    monkeypatch.setitem(sys.modules, "ase", None)
    monkeypatch.setitem(sys.modules, "ase.io", None)
    monkeypatch.setitem(sys.modules, "ase.io.trajectory", None)

    traj = TorchSimTrajectory(tmp_path / "dummy.h5", mode="w")
    # Write minimal data so write_ase_trajectory can be called
    state = SimState(
        positions=torch.zeros(1, 3),
        masses=torch.ones(1),
        cell=torch.eye(3).unsqueeze(0),
        pbc=True,
        atomic_numbers=torch.ones(1, dtype=torch.int),
    )
    traj.write_state(state, steps=0)

    with pytest.raises(ImportError, match="ASE is required to convert to ASE trajectory"):
        traj.write_ase_trajectory(tmp_path / "dummy.traj")
    traj.close()


def test_optimize_append_to_trajectory(
    si_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Test appending to an existing trajectory when running ts.optimize."""

    # Create a temporary trajectory file
    with tempfile.TemporaryDirectory() as temp_dir:
        traj_files = [f"{temp_dir}/optimize_trajectory_{idx}.h5" for idx in range(2)]

        # Initialize model and state
        trajectory_reporter = ts.TrajectoryReporter(
            traj_files,
            state_frequency=1,
        )

        # First optimization run
        opt_state = ts.optimize(
            system=si_double_sim_state,
            model=lj_model,
            max_steps=5,
            optimizer=ts.Optimizer.fire,
            trajectory_reporter=trajectory_reporter,
            steps_between_swaps=100,
        )

        for traj in trajectory_reporter.trajectories:
            with TorchSimTrajectory(traj.filename, mode="r") as read_traj:
                # Check that the trajectory file has 5 frames
                np.testing.assert_allclose(read_traj.get_steps("positions"), range(6))

        trajectory_reporter_2 = ts.TrajectoryReporter(
            traj_files, state_frequency=1, trajectory_kwargs={"mode": "a"}
        )
        _ = ts.optimize(
            system=opt_state,
            model=lj_model,
            max_steps=7,
            optimizer=ts.Optimizer.fire,
            trajectory_reporter=trajectory_reporter_2,
            steps_between_swaps=100,
        )
        for traj in trajectory_reporter_2.trajectories:
            with TorchSimTrajectory(traj.filename, mode="r") as read_traj:
                # Check that the trajectory file now has 7 frames
                np.testing.assert_allclose(read_traj.get_steps("positions"), range(8))


def test_integrate_append_to_trajectory(
    si_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Test appending to an existing trajectory when running ts.integrate."""

    # Create a temporary trajectory file
    with tempfile.TemporaryDirectory() as temp_dir:
        traj_files = [f"{temp_dir}/integrate_trajectory_{idx}.h5" for idx in range(2)]

        # Initialize model and state
        trajectory_reporter = ts.TrajectoryReporter(
            traj_files,
            state_frequency=1,
        )

        # First integration run
        int_state = ts.integrate(
            system=si_double_sim_state,
            model=lj_model,
            timestep=0.001,
            n_steps=5,
            temperature=300.0,
            integrator=ts.Integrator.nvt_langevin,
            trajectory_reporter=trajectory_reporter,
        )

        for traj in trajectory_reporter.trajectories:
            with TorchSimTrajectory(traj.filename, mode="r") as read_traj:
                # Check that the trajectory file has 5 frames
                np.testing.assert_allclose(read_traj.get_steps("positions"), range(6))

        trajectory_reporter_2 = ts.TrajectoryReporter(
            traj_files, state_frequency=1, trajectory_kwargs={"mode": "a"}
        )
        # run 7 more steps of integration.
        _ = ts.integrate(
            system=int_state,
            model=lj_model,
            timestep=0.001,
            temperature=300.0,
            n_steps=7,
            integrator=ts.Integrator.nvt_langevin,
            trajectory_reporter=trajectory_reporter_2,
        )
        for traj in trajectory_reporter_2.trajectories:
            with TorchSimTrajectory(traj.filename, mode="r") as read_traj:
                # Check that the trajectory file now has 12 (5 + 7) frames
                np.testing.assert_allclose(read_traj.get_steps("positions"), range(13))


def test_truncate_trajectory(
    si_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """
    Test trajectory.truncate_to_step().
    """

    # Create a temporary trajectory file
    with tempfile.TemporaryDirectory() as temp_dir:
        traj_files = [f"{temp_dir}/truncate_trajectory_{idx}.h5" for idx in range(2)]

        # Initialize model and state
        trajectory_reporter = ts.TrajectoryReporter(
            traj_files,
            state_frequency=1,
            prop_calculators={1: {"velocities": lambda state: state.velocities}},
        )

        # First integration run for 5 steps.
        _ = ts.integrate(
            system=si_double_sim_state,
            model=lj_model,
            timestep=0.001,
            n_steps=5,
            temperature=300.0,
            integrator=ts.Integrator.nvt_langevin,
            trajectory_reporter=trajectory_reporter,
        )

        # Manually remove last two frames from second trajectory to create unevenness
        with TorchSimTrajectory(traj_files[1], mode="a") as traj:
            traj.truncate_to_step(3)
            # Verify that it has 3 frames now.
            for array_name in traj.array_registry:
                target_length = 4
                target_steps = [0, 1, 2, 3]
                # Special cases: global arrays
                if array_name in {"atomic_numbers", "masses"}:
                    target_length = 1
                    target_steps = [0]
                if array_name == "pbc":
                    target_length = 3
                    target_steps = [0]
                assert len(traj.get_array(array_name)) == target_length
                np.testing.assert_allclose(traj.get_steps(array_name), target_steps)
            with pytest.raises(
                ValueError,
                match=(
                    r"Cannot truncate to a step greater than the last step\. "
                    r"last_written_step=3 < step=10"
                ),
            ):
                traj.truncate_to_step(10)
            with pytest.raises(
                ValueError, match=r"Step must be larger than 0\. Got step=0"
            ):
                traj.truncate_to_step(0)


def test_truncate_trajectory_reporter(
    si_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """
    Test TrajectoryReporter.truncate_to_step().
    """

    # Create a temporary trajectory file
    with tempfile.TemporaryDirectory() as temp_dir:
        traj_files = [
            f"{temp_dir}/truncate_reporter_trajectory_{idx}.h5" for idx in range(2)
        ]

        # Initialize model and state
        trajectory_reporter = ts.TrajectoryReporter(
            traj_files,
            state_frequency=1,
            prop_calculators={1: {"velocities": lambda state: state.velocities}},
        )

        # First integration run for 5 steps.
        _ = ts.integrate(
            system=si_double_sim_state,
            model=lj_model,
            timestep=0.001,
            n_steps=5,
            temperature=300.0,
            integrator=ts.Integrator.nvt_langevin,
            trajectory_reporter=trajectory_reporter,
        )

        assert trajectory_reporter.last_written_steps == [5, 5]
        trajectory_reporter.truncate_to_step(step=5)
        assert trajectory_reporter.last_written_steps == [5, 5]
        with pytest.raises(
            ValueError,
            match=(
                "Step 7 is greater than the minimum last step "
                r"across trajectories \(5\)\."
            ),
        ):
            trajectory_reporter.truncate_to_step(7)
        # try negative number
        with pytest.raises(
            ValueError, match=r"Step must be greater than 0\. Got step=-2"
        ):
            trajectory_reporter.truncate_to_step(-2)
        # truncate to step 3
        trajectory_reporter.truncate_to_step(3)
        assert trajectory_reporter.last_written_steps == [3, 3]


def test_integrate_uneven_trajectory_append(
    si_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """
    Test appending to trajectory files that disagree on their last step.
    ts.integrate advances a single step counter for the whole batch, so its files
    must agree before it can resume. Disagreement is an error the caller resolves
    by truncating to a common step explicitly.
    """

    # Create a temporary trajectory file
    with tempfile.TemporaryDirectory() as temp_dir:
        traj_files = [
            f"{temp_dir}/uneven_integrate_trajectory_{idx}.h5" for idx in range(2)
        ]

        # Initialize model and state
        trajectory_reporter = ts.TrajectoryReporter(
            traj_files,
            state_frequency=1,
            prop_calculators={1: {"velocities": lambda state: state.velocities}},
        )

        # First integration run for 5 steps.
        _ = ts.integrate(
            system=si_double_sim_state,
            model=lj_model,
            timestep=0.001,
            n_steps=5,
            temperature=300.0,
            integrator=ts.Integrator.nvt_langevin,
            trajectory_reporter=trajectory_reporter,
        )

        # Manually remove last two frames from second trajectory to create unevenness
        with TorchSimTrajectory(traj_files[1], mode="a") as traj:
            traj.truncate_to_step(3)

        trajectory_reporter_2 = ts.TrajectoryReporter(
            traj_files, state_frequency=1, trajectory_kwargs={"mode": "a"}
        )
        # Should raise a ValueError:
        with pytest.raises(
            ValueError, match="Cannot resume integration from inconsistent states"
        ):
            _ = ts.integrate(
                system=si_double_sim_state,
                model=lj_model,
                timestep=0.001,
                temperature=300.0,
                n_steps=4,
                integrator=ts.Integrator.nvt_langevin,
                trajectory_reporter=trajectory_reporter_2,
            )
        trajectory_reporter_2.close()


def test_integrate_save_initial_state(
    si_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Test that ts.integrate writes step 0 to trajectory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        traj_files = [f"{temp_dir}/integrate_with_initial_{idx}.h5" for idx in range(2)]
        trajectory_reporter = ts.TrajectoryReporter(traj_files, state_frequency=1)
        _ = ts.integrate(
            system=si_double_sim_state,
            model=lj_model,
            timestep=0.001,
            n_steps=3,
            temperature=300.0,
            integrator=ts.Integrator.nvt_langevin,
            trajectory_reporter=trajectory_reporter,
        )

        for traj_file in traj_files:
            with TorchSimTrajectory(traj_file, mode="r") as traj:
                steps = traj.get_steps("positions")
                # Should start at step 0
                np.testing.assert_allclose(steps, [0, 1, 2, 3])


def test_optimize_save_initial_state(
    si_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Test that ts.optimize writes step 0 to trajectory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        traj_files = [f"{temp_dir}/optimize_with_initial_{idx}.h5" for idx in range(2)]
        trajectory_reporter = ts.TrajectoryReporter(traj_files, state_frequency=1)
        _ = ts.optimize(
            system=si_double_sim_state,
            model=lj_model,
            max_steps=3,
            optimizer=ts.Optimizer.fire,
            trajectory_reporter=trajectory_reporter,
            steps_between_swaps=100,
        )

        for traj_file in traj_files:
            with TorchSimTrajectory(traj_file, mode="r") as traj:
                steps = traj.get_steps("positions")
                # Should start at step 0
                np.testing.assert_allclose(steps, [0, 1, 2, 3])


# ----------------------------------------------------------------------------------
# Resuming and truncating with mismatched array cadences
# ----------------------------------------------------------------------------------


def _per_array_steps(traj_file: str | Path) -> dict[str, np.ndarray]:
    """Map array name to its recorded steps, skipping global (step-0-only) arrays."""
    with TorchSimTrajectory(traj_file, mode="r") as traj:
        return {
            name: traj.get_steps(name)
            for name in traj.array_registry
            if set(traj.get_steps(name).tolist()) != {0}
        }


def _run_integrate(
    system: SimState,
    model: LennardJonesModel,
    traj_files: list[str],
    *,
    n_steps: int,
    state_freq: int,
    prop_freq: int,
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
    return ts.integrate(
        system=system,
        model=model,
        timestep=0.001,
        n_steps=n_steps,
        temperature=300.0,
        integrator=ts.Integrator.nvt_langevin,
        trajectory_reporter=reporter,
    )


def test_last_written_step_vs_last_step(test_file: Path, random_state: MDState) -> None:
    """last_step tracks positions; last_written_step tracks all arrays."""
    with TorchSimTrajectory(test_file, mode="w") as traj:
        # both are None for an empty trajectory
        assert traj.last_step is None
        assert traj.last_written_step is None

        traj.write_state(random_state, 0)
        traj.write_state(random_state, 10)
        for step in range(16):
            traj.write_arrays({"potential_energy": torch.tensor([float(step)])}, step)

        assert traj.last_step == 10
        assert traj.last_written_step == 15
        assert traj.last_step_of("positions") == 10
        assert traj.last_step_of("potential_energy") == 15
        assert traj.last_step_of("not_an_array") is None


@pytest.mark.parametrize(
    ("state_freq", "prop_freq"),
    [(1, 1), (10, 1), (100, 10), (100, 30), (10, 100)],
    ids=["matched", "sparse_state", "multiple", "non_multiple", "sparse_prop"],
)
def test_resume_preserves_monotonicity(
    state_freq: int,
    prop_freq: int,
    si_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
) -> None:
    """Resumption preserves strict per-array step monotonicity for any combination
    of cadences, including non-multiples."""
    traj_files = [str(tmp_path / f"monotonic_{idx}.h5") for idx in range(2)]

    state = _run_integrate(
        si_double_sim_state,
        lj_model,
        traj_files,
        n_steps=15,
        state_freq=state_freq,
        prop_freq=prop_freq,
    )
    _run_integrate(
        state,
        lj_model,
        traj_files,
        n_steps=12,
        state_freq=state_freq,
        prop_freq=prop_freq,
        mode="a",
    )

    for traj_file in traj_files:
        for name, steps in _per_array_steps(traj_file).items():
            assert np.all(np.diff(steps) > 0), f"{name} steps not monotonic: {steps}"


def test_resume_does_not_discard_data(
    si_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """No array may lose rows across a close/reopen cycle."""
    traj_files = [str(tmp_path / f"no_discard_{idx}.h5") for idx in range(2)]

    state = _run_integrate(
        si_double_sim_state,
        lj_model,
        traj_files,
        n_steps=15,
        state_freq=100,
        prop_freq=10,
    )
    before = {traj_file: _per_array_steps(traj_file) for traj_file in traj_files}

    _run_integrate(
        state,
        lj_model,
        traj_files,
        n_steps=12,
        state_freq=100,
        prop_freq=10,
        mode="a",
    )

    for traj_file in traj_files:
        after = _per_array_steps(traj_file)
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
    state_freq, prop_freq = 10, 3

    # both runs end on a step divisible by 10 and by 3, so no final frame is
    # written off-grid and every step must lie on its array's own lattice
    state = _run_integrate(
        si_double_sim_state,
        lj_model,
        traj_files,
        n_steps=30,
        state_freq=state_freq,
        prop_freq=prop_freq,
    )
    _run_integrate(
        state,
        lj_model,
        traj_files,
        n_steps=30,
        state_freq=state_freq,
        prop_freq=prop_freq,
        mode="a",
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
    """Explicit truncation trims every array, not just those on the positions grid."""
    with TorchSimTrajectory(test_file, mode="w") as traj:
        for step in (0, 100):
            traj.write_state(random_state, step)
        for step in range(0, 121, 30):
            traj.write_arrays({"potential_energy": torch.tensor([float(step)])}, step)

        assert traj.last_step == 100
        assert traj.last_written_step == 120

        # align every array to the last positions frame
        traj.truncate_to_step(100)
        assert traj.last_written_step == 100
        for name in traj.array_registry:
            assert traj.get_steps(name)[-1] <= 100

        # a subsequent write at step 101 must now succeed
        traj.write_state(random_state, 101)
        traj.write_arrays({"potential_energy": torch.tensor([101.0])}, 101)
        assert traj.last_written_step == 101


def test_truncate_to_last_written_step_is_noop(
    test_file: Path, random_state: MDState
) -> None:
    """Truncating to a step no array exceeds leaves every array untouched."""
    with TorchSimTrajectory(test_file, mode="w") as traj:
        for step in (0, 100):
            traj.write_state(random_state, step)
        for step in range(0, 121, 30):
            traj.write_arrays({"potential_energy": torch.tensor([float(step)])}, step)

        before = {name: traj.get_steps(name).copy() for name in traj.array_registry}
        traj.truncate_to_step(120)
        for name, steps in before.items():
            np.testing.assert_array_equal(traj.get_steps(name), steps)


def test_mismatched_cadence_emits_no_warning(
    si_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    recwarn: pytest.WarningsRecorder,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reopening a multi-cadence trajectory is not an error condition."""
    traj_files = [str(tmp_path / f"no_warn_{idx}.h5") for idx in range(2)]
    _run_integrate(
        si_double_sim_state,
        lj_model,
        traj_files,
        n_steps=15,
        state_freq=10,
        prop_freq=1,
    )

    recwarn.clear()
    with caplog.at_level("WARNING", logger="torch_sim.trajectory"):
        for traj_file in traj_files:
            TorchSimTrajectory(traj_file, mode="a").close()

    assert not [w for w in recwarn if "Inconsistent last steps" in str(w.message)]
    assert not [rec for rec in caplog.records if "Inconsistent last steps" in rec.message]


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
    assert not [w for w in recwarn if "Inconsistent last steps" in str(w.message)]
    assert not [rec for rec in caplog.records if "Inconsistent last steps" in rec.message]


# ----------------------------------------------------------------------------------
# final frame recording
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("state_freq", "prop_freq", "n_steps"),
    [(10, 10, 10), (10, 10, 13), (100, 10, 150), (10, 1, 15), (100, 30, 155)],
    ids=["on_grid", "off_grid", "on_prop_grid", "dense_prop", "non_multiple"],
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
    would skip the final state write.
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

    for idx, traj_file in enumerate(traj_files):
        with TorchSimTrajectory(traj_file, mode="r") as traj:
            assert traj.get_steps("positions")[-1] == n_steps
            assert traj.get_steps("potential_energy")[-1] == n_steps
            last_positions = torch.tensor(traj.get_array("positions")[-1])
        torch.testing.assert_close(
            last_positions.to(dtype=final_state.dtype),
            final_state.split()[idx].positions,
        )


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

    for idx, traj_file in enumerate(traj_files):
        with TorchSimTrajectory(traj_file, mode="r") as traj:
            last_positions = torch.tensor(traj.get_array("positions")[-1])
        torch.testing.assert_close(
            last_positions.to(dtype=final_states.dtype),
            final_states.split()[idx].positions,
        )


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

    # every file - not just those in the final batch - must end at its own
    # system's final geometry
    for idx, traj_file in enumerate(traj_files):
        with TorchSimTrajectory(traj_file, mode="r") as traj:
            last_positions = torch.tensor(traj.get_array("positions")[-1])
        torch.testing.assert_close(
            last_positions.to(dtype=final_states.dtype),
            final_states.split()[idx].positions,
        )
