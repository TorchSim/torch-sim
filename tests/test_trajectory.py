import functools
import os
import shutil
import sys
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, Literal, assert_type

import h5py
import numpy as np
import pytest
import torch
from ase import Atoms

import torch_sim as ts
from tests.conftest import DEVICE
from torch_sim.integrators import MDState
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.recording import (
    InMemoryRecording,
    Recording,
    at,
    every,
    frames,
    in_memory,
    per_atom,
    per_system,
    to_file,
    when,
)
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory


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

    # frames are paired by index, so an array can't stop or start varying
    with pytest.raises(ValueError, match="Cannot write cell as static after 2 frames"):
        trajectory.write_state(random_state, 2, variable_cell=False)
    assert trajectory.get_steps("positions").tolist() == [0, 1]


def test_static_arrays_stay_static(
    trajectory: TorchSimTrajectory, random_state: MDState
) -> None:
    """A static cell can start to vary after the frame it was saved for, not later."""
    trajectory.write_state(random_state, 0, variable_cell=False)
    grown = random_state.clone()
    grown.cell = 1.1 * grown.cell
    trajectory.write_state(grown, 1, variable_cell=True)
    for frame, expected in enumerate((random_state, grown)):
        cell = trajectory.get_state(frame).cell
        torch.testing.assert_close(cell, expected.cell.to(cell))
    with pytest.raises(ValueError, match="Cannot write masses as variable after 2"):
        trajectory.write_state(grown, 2, variable_cell=True, variable_masses=True)


@pytest.mark.parametrize("name", ["atomic_numbers", "masses", "pbc", "cell"])
def test_static_arrays_must_match(
    test_file: Path, random_state: MDState, name: str
) -> None:
    """All frames must share the arrays that are only stored once."""
    with TorchSimTrajectory(test_file, mode="w") as traj:
        traj.write_state(random_state, 0, variable_cell=False)
    with TorchSimTrajectory(test_file, mode="a") as traj:
        traj.write_state(random_state, 1, variable_cell=False)
    other = random_state.clone()
    old = getattr(other, name)
    setattr(other, name, ~old if name == "pbc" else 2 * old)
    appended: list[SimState | list[SimState]] = [other, [random_state, other]]
    with TorchSimTrajectory(test_file, mode="a") as traj:
        for step in (2, 3):  # another system at first, or after a frame that matched
            for states in appended:
                steps = step if states is other else [step, step + 1]
                with pytest.raises(ValueError, match=f"stores other {name}"):
                    traj.write_state(states, steps, variable_cell=False)
                assert traj.last_step == step - 1
            traj.write_state(random_state, step, variable_cell=False)
    # frames that disagree with each other leave a new file empty
    with TorchSimTrajectory(test_file, mode="w") as traj:
        with pytest.raises(ValueError, match=f"stores other {name}"):
            traj.write_state([random_state, other], [0, 1], variable_cell=False)
        assert not traj.array_registry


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
    for steps in ([1], [1, 2, 3]):
        with pytest.raises(ValueError, match="must match the number of frames"):
            trajectory.write_arrays({"positions": two_frames}, steps=steps)
    for steps in ([1, 3, 3], [3, 2, 1]):
        with pytest.raises(ValueError, match="must increase for array positions"):
            trajectory.write_arrays({"positions": np.stack([positions] * 3)}, steps=steps)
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

    # Reopening the file for each frame, as batches that swap systems do, rewrites
    # the last chunk each time, which must not leave its old copies behind
    test_file.unlink()
    for idx, frame in enumerate(frames):  # 3x the size with leftovers
        with TorchSimTrajectory(test_file, compress_data=True, mode="a") as traj:
            traj.write_arrays({"data": frame}, steps=idx)
    assert os.path.getsize(test_file) < 1.5 * sizes[True]
    with TorchSimTrajectory(test_file) as traj:
        np.testing.assert_array_equal(traj.get_array("data"), frames)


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
    """Rejected arrays don't create datasets."""
    with pytest.raises(ValueError, match=r"Unsupported array.dtype="):
        trajectory.write_arrays({"array": array}, steps=0)
    with pytest.raises(ValueError, match="must increase for array array"):
        trajectory.write_arrays({"array": np.ones((2, 3))}, steps=[1, 0])
    trajectory.write_arrays({"array": np.arange(2)}, steps=0)  # neither set its shape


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


def test_get_atoms(trajectory: TorchSimTrajectory, random_state: MDState) -> None:
    """get_atoms converts frames to ASE Atoms with momenta where velocities are saved."""
    random_state.masses = torch.linspace(1, 4, 10)  # tells momenta from velocities
    momenta = random_state.momenta.numpy().copy()
    trajectory.write_state(random_state, steps=0, save_velocities=True)
    trajectory.write_state(random_state, steps=1)
    random_state.momenta = 2 * random_state.momenta
    trajectory.write_state(random_state, steps=2, save_velocities=True)

    frame_momenta = {0: momenta, 1: None, 2: 2 * momenta, -1: 2 * momenta}
    for frame, expected in frame_momenta.items():
        atoms = trajectory.get_atoms(frame)
        assert isinstance(atoms, Atoms)
        assert_atoms_match(atoms, random_state)
        assert atoms.has("momenta") == (expected is not None)
        if expected is not None:  # float32 velocities times float64 masses
            np.testing.assert_allclose(atoms.get_momenta(), expected, rtol=1e-6)


@per_system
def ones(state: SimState) -> torch.Tensor:
    """Return one value per system."""
    return torch.ones(state.n_systems)


@pytest.mark.parametrize("with_props", [False, True])
def test_single_system_recording(
    si_sim_state: SimState, tmp_path: Path, *, with_props: bool
) -> None:
    """Write frames and optional quantities without opening a file during setup."""
    filename = tmp_path / "single_system.hdf5"
    extra = [every(1, ones, qty.center_of_mass)] if with_props else []
    plan = to_file(filename, frames(every=1), *extra)
    assert not filename.is_file()
    with plan.open() as record:
        for step in range(5):
            record(si_sim_state, step)

    with TorchSimTrajectory(filename, mode="r") as trajectory:
        assert len(trajectory) == 5  # 5 frames
        assert "positions" in trajectory.array_registry
        assert "cell" in trajectory.array_registry
        assert "atomic_numbers" in trajectory.array_registry
        assert ("center_of_mass" in trajectory.array_registry) is with_props
        if with_props:
            assert trajectory.get_array("ones").shape[0] == 5


@pytest.mark.parametrize("write_files", [False, True])
def test_per_system_schedules(
    si_double_sim_state: SimState,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    write_files: bool,
) -> None:
    """Steps, predicates and explicit final sampling are independent per system."""

    def unexpected_split(_state: SimState) -> None:
        raise AssertionError("Property-only recording must not split full states")

    monkeypatch.setattr(SimState, "split", unexpected_split)
    schedules = (
        every(2, ones, qty.center_of_mass),
        at([2, 4], qty.volume),
        when(lambda step: step == 3, qty.model.per_system("energy")),
    )
    paths = [tmp_path / "first.h5", tmp_path / "second.h5"]
    plan = to_file(paths, *schedules) if write_files else in_memory(*schedules)
    assert_type(plan, Recording[SimState])
    enabled = {"ones", "center_of_mass"}
    with plan.open() as record:
        first, second = record(si_double_sim_state, 0)
        assert first.keys() == second.keys() == enabled
        first, second = record(si_double_sim_state, [2, 5])
        assert first.keys() == enabled | {"volume"}
        assert second == {}
        first, second = record(
            si_double_sim_state,
            [3, 5],
            final=True,
            model_outputs={"energy": torch.tensor([2.0, 3.0])},
        )
        assert first.keys() == enabled | {"energy"}
        assert first["energy"].item() == 2
        assert second.keys() == enabled


def test_recorder_opens_only_batch_files(
    si_double_sim_state: SimState, tmp_path: Path
) -> None:
    """Opening a plan creates every file but keeps only the batch's files open."""
    paths = [tmp_path / f"system_{idx}.h5" for idx in range(3)]
    paths[1].write_bytes(b"stale")  # truncated in mode "w"
    with to_file(paths, frames(every=1)).open(3) as record:
        assert all(path.is_file() for path in paths)
        assert record.files == []
        record.select([2, 0])
        assert [file.filename for file in record.files] == [str(paths[2]), str(paths[0])]
        record(si_double_sim_state, 0)
        record.select([1])
        assert [file.filename for file in record.files] == [str(paths[1])]
    for idx, path in enumerate(paths):
        with TorchSimTrajectory(path) as traj:
            assert ("positions" in traj.array_registry) == (idx != 1)


@pytest.mark.parametrize("interval", [0, -1, True, 2.5])
def test_invalid_recording_interval(interval: int) -> None:
    """Reject invalid step intervals when building either kind of schedule."""
    with pytest.raises(ValueError, match="positive integer"):
        every(interval, ones)
    with pytest.raises(ValueError, match="positive integer"):
        frames(every=interval)


@pytest.mark.parametrize("steps", [[], [-1], [1, True], [0, 1.5]])
def test_invalid_recording_steps(steps: list[int]) -> None:
    """An explicit step selection requires non-negative integers."""
    with pytest.raises(ValueError, match="non-negative integer"):
        at(steps, ones)


def test_declared_quantity_scope(si_double_sim_state: SimState, tmp_path: Path) -> None:
    """Catch invalid definitions, and wrong dimensions before writing a partial frame."""
    for unnamed in (lambda batch: batch.volume, functools.partial(ones)):
        with pytest.raises(ValueError, match="Supply name= explicitly"):
            per_system(unnamed)
    with pytest.raises(ValueError, match=r"Invalid dataset name \('ones',\)"):
        per_system(ones, name=("ones",))  # ty: ignore[invalid-argument-type]
    for decorator in (per_atom, per_system):
        with pytest.raises(TypeError, match="Expected a callable quantity, got 'energy'"):
            decorator("energy", name="energy")  # ty: ignore[invalid-argument-type]
    state = si_double_sim_state
    filename = tmp_path / "scope.h5"

    @per_atom
    def wrong_atoms(batch: SimState) -> torch.Tensor:
        return batch.volume

    @per_system
    def wrong_systems(batch: SimState) -> torch.Tensor:
        return batch.positions

    for field in (wrong_atoms, wrong_systems):
        plan = to_file(
            [filename, tmp_path / "other.h5"], frames(every=1), every(1, field)
        )
        with (
            plan.open() as record,
            pytest.raises(ValueError, match="Expected one row per"),
        ):
            record(state, 0)
        assert plan.last_written_steps == [None, None]


def test_built_in_quantities(si_double_sim_state: SimState) -> None:
    """Built-ins keep systems separate and accept state or prediction data directly."""
    state = si_double_sim_state
    state.positions[state.system_idx == 1] += 2
    expected = []
    for system in state.split():
        mass = system.masses
        expected.append((system.positions * mass[:, None]).sum(0) / mass.sum())
    # One weighted reduction per system, bounded by one epsilon per addition.
    torch.testing.assert_close(
        qty.center_of_mass(state),
        torch.stack(expected),
        atol=0,
        rtol=state.n_atoms * torch.finfo(state.dtype).eps,
    )
    assert torch.equal(qty.volume(state), state.volume)
    stress = torch.ones_like(state.cell)
    assert qty.model.stress(state, model_outputs={"stress": stress}) is stress
    assert "in K" in (qty.temperature.__doc__ or "")
    thermal = every(5, qty.volume, qty.kinetic_energy, qty.temperature)
    assert_type(in_memory(thermal), InMemoryRecording[MDState])
    momenta = torch.zeros_like(state.positions)
    momenta[:, 0] = 2
    md = MDState.from_state(
        state,
        momenta=momenta,
        forces=momenta.clone(),
        energy=state.positions.new_tensor([1, 2]),
    )
    assert torch.equal(qty.max_force(md), md.energy.new_tensor([2, 2]))
    assert torch.equal(qty.potential_energy(md), md.energy)
    assert torch.equal(qty.temperature(md), md.calc_temperature())
    expected_ke = torch.stack([(2 / part.masses).sum() for part in md.split()])
    torch.testing.assert_close(
        qty.kinetic_energy(md),
        expected_ke,
        atol=0,
        rtol=state.n_atoms * torch.finfo(state.dtype).eps,
    )
    single = state[0]
    with pytest.raises(ValueError, match="Expected one row per system"):
        qty.model.per_system("forces")(single, model_outputs={"forces": single.positions})


def test_multi_batch_recording(si_double_sim_state: SimState, tmp_path: Path) -> None:
    """Each quantity sees the full batch once, regardless of the number of files."""
    calls: list[int] = []

    def system_ids(state: SimState) -> torch.Tensor:
        calls.append(state.n_systems)
        return torch.arange(state.n_systems, dtype=state.dtype)

    plan = to_file(
        [tmp_path / "batch0.hdf5", tmp_path / "batch1.hdf5"],
        frames(every=1),
        every(1, ones, qty.center_of_mass, per_system(system_ids, name="system_id")),
    )
    with plan.open() as record:
        for step in range(5):
            record(si_double_sim_state, step)
    assert calls == [2] * 5
    # Different spellings of a single file cannot be used for separate systems.
    batch0 = tmp_path / "batch0.hdf5"
    spellings = (
        str(batch0),
        tmp_path / "sub" / ".." / batch0.name,
        os.path.relpath(batch0),
    )
    for duplicate in spellings:
        with pytest.raises(ValueError, match="All filenames must be unique"):
            to_file([batch0, duplicate], frames(every=1))
    with TorchSimTrajectory(batch0) as traj:
        assert len(traj) == 5

    with (
        in_memory(every(1, ones)).open() as record,
        pytest.raises(ValueError, match=r"Number of steps \(1\) doesn't match"),
    ):
        record(si_double_sim_state, [0])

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
) -> None:
    """Per-system properties match between single and multi-system reporting."""
    # two different systems, so a property leaking between files is caught
    double_state = ts.concatenate_states([si_sim_state, ar_supercell_sim_state])

    @per_atom
    def doubled_positions(state: SimState) -> torch.Tensor:
        return 2 * state.positions

    fields = every(1, ones, qty.center_of_mass, doubled_positions)
    for system_idx in range(2):
        with to_file(
            tmp_path / f"single_{system_idx}.hdf5", frames(every=1), fields
        ).open() as record:
            record(double_state[system_idx], 0)
    with to_file(
        [tmp_path / "multi_0.hdf5", tmp_path / "multi_1.hdf5"], frames(every=1), fields
    ).open() as record:
        record(double_state, 0)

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
    @per_system
    def total_mass(state: SimState) -> torch.Tensor:
        return state.masses.sum()

    with (
        in_memory(every(1, total_mass)).open() as record,
        pytest.raises(ValueError, match=r"Quantity 'total_mass' has shape \(\)"),
    ):
        record(double_state, 0)

    # a single system still needs its row: an unbatched vector is not one
    @per_system
    def pos_sum(state: SimState) -> torch.Tensor:
        return state.positions.sum(dim=0)

    with (
        in_memory(every(1, pos_sum)).open() as record,
        pytest.raises(ValueError, match=r"Quantity 'pos_sum' has shape \(3,\)"),
    ):
        record(si_sim_state, 0)


def test_in_memory_samples_hold_only_systems_that_are_due(
    ar_double_sim_state: SimState,
) -> None:
    """Systems at other steps, as after a batch swap, leave no values in the samples."""
    with in_memory(every(2, qty.volume)).open() as record:
        record(ar_double_sim_state, [1, 2])
        assert list(record.samples) == [1]
        ((sample,),) = [values for _steps, values in record.samples[1].values()]
    assert torch.equal(sample, ar_double_sim_state.volume[1:].cpu())
    assert sample.untyped_storage().nbytes() == sample.numel() * sample.element_size()


def test_recording_mixed_pbc_batch(
    ar_supercell_sim_state: SimState, benzene_sim_state: SimState, tmp_path: Path
) -> None:
    """Each per-system trajectory file stores that system's (3,) pbc row."""
    state = ts.concatenate_states([ar_supercell_sim_state, benzene_sim_state])
    filenames = [tmp_path / "periodic.hdf5", tmp_path / "molecule.hdf5"]
    with to_file(filenames, frames(every=1)).open() as record:
        record(state, 0)

    expected_rows = ([True] * 3, [False] * 3)
    for filename, expected in zip(filenames, expected_rows, strict=True):
        with TorchSimTrajectory(filename, mode="r") as traj:
            pbc_arr = traj.get_array("pbc")
            assert pbc_arr.shape == (3,)
            assert pbc_arr.tolist() == expected
            round_trip = traj.get_state(frame=0)
        assert round_trip.pbc.tolist() == [expected]


def test_recording_with_model(
    si_double_sim_state: SimState, tmp_path: Path, lj_model: LennardJonesModel
) -> None:
    """Explicit model calls in a custom quantity operate on the full batch."""

    @per_system
    def energy(state: SimState) -> torch.Tensor:
        return lj_model(state)["energy"]

    filenames = [tmp_path / "model_0.hdf5", tmp_path / "model_1.hdf5"]
    with to_file(filenames, every(1, energy)).open() as record:
        props = record(si_double_sim_state, 0)

    assert len(props) == 2  # One dict per system
    for sys_idx, (system_props, filename) in enumerate(
        zip(props, filenames, strict=True)
    ):
        assert set(system_props) == {"energy"}
        assert isinstance(system_props["energy"], torch.Tensor)
        assert system_props["energy"].shape == (1,)
        assert system_props["energy"].item() == pytest.approx(49.4150)

        with TorchSimTrajectory(filename, mode="r") as trajectory:
            file_energy = trajectory.get_array("energy")[0]
        recorded = system_props["energy"].cpu()
        expected = lj_model(si_double_sim_state[sys_idx])["energy"].cpu()
        np.testing.assert_allclose(file_energy, expected)
        np.testing.assert_allclose(recorded, expected)
        np.testing.assert_allclose(recorded, file_energy)


def test_get_atoms_importerror(
    monkeypatch: pytest.MonkeyPatch,
    trajectory: TorchSimTrajectory,
    random_state: MDState,
) -> None:
    """get_atoms raises ImportError when ASE is missing."""
    monkeypatch.setitem(sys.modules, "ase", None)
    trajectory.write_state(random_state, steps=0)
    with pytest.raises(ImportError, match="ASE is required for state_to_atoms"):
        trajectory.get_atoms(0)


def _integrate(
    system: SimState, model: ModelInterface, plan: Recording[MDState], n_steps: int
) -> SimState:
    """Run 300 K NVT Langevin MD reporting to the given plan."""
    return ts.integrate(
        system=system,
        model=model,
        timestep=0.001,
        n_steps=n_steps,
        temperature=300.0,
        integrator=ts.Integrator.nvt_langevin,
        trajectory=plan,
    )


def _run_integrate(
    system: SimState,
    model: LennardJonesModel,
    traj_files: list[str],
    *,
    n_steps: int,
    state_freq: int = 1,
    prop_freq: int = 1,
    mode: Literal["w", "a"] = "w",
    energy_fn: Callable[[SimState], torch.Tensor] | None = None,
) -> SimState:
    """Run ts.integrate with independent state and property cadences."""
    energy = (
        qty.potential_energy
        if energy_fn is None
        else per_system(energy_fn, name="potential_energy")
    )
    plan = to_file(
        traj_files, frames(every=state_freq), every(prop_freq, energy), mode=mode
    )
    return _integrate(system, model, plan, n_steps)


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
            last_positions.to(dtype=final_state.dtype), system.positions.cpu()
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
            trajectory=to_file(traj_files, frames(every=1), mode=mode),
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
    # Opening for writing starts over, appending continues across independent plans.
    state = _integrate(
        si_double_sim_state, lj_model, to_file(traj_files, frames(every=1)), 3
    )
    _integrate(state, lj_model, to_file(traj_files, frames(every=1), mode="a"), 4)
    assert_positions_steps(traj_files, range(8))  # 3 + 4 steps


@pytest.fixture
def integrated_plan(
    si_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> Recording[MDState]:
    """Files after five MD steps with per-atom velocities."""
    plan = to_file(
        [tmp_path / f"integrated_{idx}.h5" for idx in range(2)],
        frames(every=1),
        every(1, qty.velocities),
    )
    _integrate(si_double_sim_state, lj_model, plan, n_steps=5)
    return plan


def test_truncate_trajectory(integrated_plan: Recording[MDState]) -> None:
    """TorchSimTrajectory.truncate_to_step trims every array and validates the step."""
    filename = integrated_plan.filenames[1]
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


def test_truncate_recording(integrated_plan: Recording[MDState]) -> None:
    """Truncate all files after a run and validate the common step."""
    plan = integrated_plan
    for filename in plan.filenames:
        with TorchSimTrajectory(filename, mode="a") as file:
            assert file.last_step == 5
    assert plan.last_written_steps == [5, 5]
    plan.truncate_to_step(step=5)
    assert plan.last_written_steps == [5, 5]
    with pytest.raises(
        ValueError,
        match=r"Step 7 is greater than the minimum last step across trajectories \(5\)\.",
    ):
        plan.truncate_to_step(7)
    with pytest.raises(ValueError, match=r"Step must be greater than 0\. Got step=-2"):
        plan.truncate_to_step(-2)
    plan.truncate_to_step(3)
    assert plan.last_written_steps == [3, 3]
    for filename in plan.filenames:  # frames are truncated too
        with TorchSimTrajectory(filename) as traj:
            assert traj.last_step == 3


def test_integrate_uneven_trajectory_append(
    integrated_plan: Recording[MDState],
    si_double_sim_state: SimState,
    lj_model: LennardJonesModel,
) -> None:
    """ts.integrate refuses to resume files that disagree on their last step, as it
    counts one step for all of them. Its advice to resume them apart works."""
    traj_files = integrated_plan.filenames
    with TorchSimTrajectory(traj_files[1], mode="a") as traj:
        traj.truncate_to_step(3)

    plan = to_file(traj_files, frames(every=1), mode="a")
    with pytest.raises(
        ValueError,
        match=r"(?s)last steps: \{[35], [35]\}\. Cannot resume integration from "
        r"inconsistent states\. Continue systems that share a step with "
        r"state\[indices\], in their own files or a new one\.$",
    ):
        _integrate(si_double_sim_state, lj_model, plan, n_steps=4)
    for idx, last_step in enumerate((5, 3)):
        plan = to_file(traj_files[idx], frames(every=1), mode="a")
        _integrate(si_double_sim_state[[idx]], lj_model, plan, n_steps=4)
        with TorchSimTrajectory(traj_files[idx]) as traj:
            assert traj.last_step == last_step + 4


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


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        (at([10], qty.volume), [10]),
        (at([10], qty.volume, include_final=True), [7, 10, 11]),
        (when(lambda step: step == 10, qty.volume, include_final=True), [7, 10, 11]),
        (every(10, qty.volume, include_final=False), [0, 10]),
    ],
)
def test_sparse_resume(
    si_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    samples: ts.recording.Schedule[SimState],
    expected: list[int],
) -> None:
    """An off-grid endpoint advances the restart counter even without any frames."""
    si_sim_state.seed(42)
    path = tmp_path / "sparse.h5"
    state = _integrate(si_sim_state, lj_model, to_file(path, samples), 7)
    plan = to_file(path, samples, mode="a")
    assert plan.last_written_steps == [7]
    _integrate(state, lj_model, plan, 4)
    with TorchSimTrajectory(path) as file:
        assert file.get_steps("volume").tolist() == expected
        assert file.last_written_step == 11
    plan.truncate_to_step(7)
    assert plan.last_written_steps == [7]
    _integrate(state, lj_model, plan, 4)
    with TorchSimTrajectory(path) as file:
        assert file.get_steps("volume").tolist() == expected


def test_truncate_between_frames(
    si_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Truncating to a step without a frame resumes from the last frame instead."""
    si_sim_state.seed(42)
    path = tmp_path / "between.h5"
    state = _integrate(si_sim_state, lj_model, to_file(path, frames(every=10)), 20)
    plan = to_file(path, frames(every=10), mode="a")
    plan.truncate_to_step(15)
    assert plan.last_written_steps == [10]
    _integrate(state, lj_model, plan, 5)
    with TorchSimTrajectory(path) as file:
        assert file.get_steps("positions").tolist() == [0, 10, 15]

    # a sample after the last frame can't be resumed from
    both = (frames(every=10), every(5, qty.volume))
    state = _integrate(si_sim_state, lj_model, to_file(path, *both), 20)
    plan = to_file(path, *both, mode="a")
    plan.truncate_to_step(15)
    with pytest.raises(ValueError, match="holds samples after its last frame at step 10"):
        _integrate(state, lj_model, plan, 5)

    # nor one of a run that was killed before it wrote the frame of step 20
    write_state = TorchSimTrajectory.write_state

    def killed(self: TorchSimTrajectory, state: Any, steps: int, **kwargs: Any) -> None:
        if steps == 20:
            raise KeyboardInterrupt
        write_state(self, state, steps, **kwargs)

    both = (frames(every=10), every(10, qty.volume))
    with monkeypatch.context() as patch:
        patch.setattr(TorchSimTrajectory, "write_state", killed)
        with pytest.raises(KeyboardInterrupt):
            _integrate(si_sim_state, lj_model, to_file(path, *both), 20)
    with pytest.raises(ValueError, match="holds samples after its last frame at step 10"):
        _integrate(state, lj_model, to_file(path, *both, mode="a"), 5)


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
    """The in-flight reopen path stays quiet under mismatched cadences."""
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
    plan = to_file(traj_files, frames(every=10), every(1, qty.potential_energy))
    autobatcher = ts.Batching(max_atoms=70)

    opened: set[str] = set()
    reopened_mid_run: list[str] = []
    original_enter = TorchSimTrajectory.__enter__

    def spy(file: TorchSimTrajectory) -> TorchSimTrajectory:
        if file.filename in opened:
            reopened_mid_run.append(file.filename)
        opened.add(file.filename)
        return original_enter(file)

    monkeypatch.setattr(TorchSimTrajectory, "__enter__", spy)

    recwarn.clear()
    with caplog.at_level("WARNING", logger="torch_sim.trajectory"):
        ts.optimize(
            system=multi_state,
            model=lj_model,
            optimizer=ts.Optimizer.fire,
            convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
            trajectory=plan,
            batching=autobatcher,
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

    plan = to_file(traj_files, frames(every=10))
    final_states = ts.optimize(
        system=state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        trajectory=plan,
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
    plan = to_file(traj_files, frames(every=10))
    autobatcher = ts.Batching(max_atoms=260)

    final_states = ts.optimize(
        system=multi_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        trajectory=plan,
        batching=autobatcher,
        max_steps=50,
        steps_between_swaps=5,
    )

    # every file, not just those in the final batch, ends at its system's final geometry
    assert_last_frames_match(traj_files, final_states)
