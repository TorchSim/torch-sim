"""One trajectory file for several systems."""

import itertools
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch

import torch_sim as ts
from tests.conftest import ar_state, assert_same_files
from torch_sim.batch_trajectory import BatchTrajectory, _part_prefix
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.recording import at, every, frames, in_memory, per_system, to_file
from torch_sim.recording import quantities as qty
from torch_sim.trajectory import TorchSimTrajectory, _ArrayFile


SIZES = [(1, 1, 1), (2, 1, 1), (1, 1, 2)]


def never_converged(state: ts.SimState) -> torch.Tensor:
    """Run an optimizer to its last step."""
    return torch.zeros(state.n_systems, dtype=torch.bool)


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let samples and their index entries cross the borders of chunks."""
    monkeypatch.setattr(ts.trajectory, "_TARGET_CHUNK_BYTES", 24)


@pytest.fixture
def shared(tmp_path: Path) -> Path:
    """Systems 0 and 1 with frames at steps 0, 2, 4 and energies up to steps 4 and 5."""
    state, filename = ar_state(SIZES), tmp_path / "all.h5"
    with BatchTrajectory(filename, mode="w", n_systems=3) as batch:
        for step in (0, 2, 4):
            batch.write_state(state[[1, 0]], [step, step], [1, 0])
        batch.write_arrays({"energy": torch.arange(2.0)}, [4, 5], [0, 1])
    return filename


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@pytest.mark.parametrize("batching", [None, ts.Batching(max_atoms=8)])
@pytest.mark.parametrize("runner", ["integrate", "optimize"])
def test_shared_file_matches_separate_ones(
    runner: str, batching: ts.Batching | None, tmp_path: Path, lj_model: LennardJonesModel
) -> None:
    """A shared file holds what separate ones do, also when truncated and resumed."""
    state, shared = ar_state(SIZES), tmp_path / "all.h5"
    separate = [tmp_path / f"{idx}.h5" for idx in range(state.n_systems)]
    schedules = (
        frames(every=3, velocities=runner == "integrate"),
        every(2, qty.potential_energy, qty.model.stress, qty.model.forces),
        at([1, 5], qty.max_force),
    )

    def run(files: Any, n_steps: int, mode: Any) -> None:
        kwargs: Any = {"batching": batching, "model": lj_model}
        kwargs["trajectory"] = to_file(files, *schedules, mode=mode, metadata={"run": 1})
        systems = ar_state(SIZES)
        systems.seed(0)
        if runner == "optimize":
            kwargs |= {"max_steps": n_steps, "convergence_fn": never_converged}
            ts.optimize(systems, optimizer=ts.Optimizer.fire, **kwargs)
            return
        kwargs |= {"temperature": 50, "timestep": 0.002, "external_pressure": 0.0}
        npt = ts.Integrator.npt_langevin
        ts.integrate(systems, integrator=npt, n_steps=n_steps, **kwargs)

    for files in (separate, shared):
        run(files, 7, "w")
    assert_same_files(shared, separate, atol=0)
    for files in (separate, shared):
        plan = to_file(files, *schedules)
        assert plan.last_written_steps == [7, 7, 7]
        plan.truncate_to_step(3)
        assert plan.last_written_steps == [3, 3, 3]
        # step 10 isn't on the grid of the frames
        run(files, 10 if runner == "optimize" else 7, "a")
        assert plan.last_written_steps == [10, 10, 10]
    if runner == "optimize":  # only system 1 has steps left
        with TorchSimTrajectory(separate[1], mode="a") as trajectory:
            trajectory.truncate_to_step(3)
        with BatchTrajectory(shared, mode="a") as batch:
            batch.truncate_to_step([None, 3, None])
        for files in (separate, shared):
            run(files, 10, "a")
    assert_same_files(shared, separate, atol=0)
    with BatchTrajectory(shared) as batch:
        exported = [tmp_path / f"exported_{idx}.h5" for idx in range(len(batch))]
        for idx, filename in enumerate(exported):
            batch.export_system(idx, filename)
            with TorchSimTrajectory(filename) as trajectory:
                for name in trajectory.array_registry:
                    steps, values = batch.get_series(name)[idx]
                    assert steps.tolist() == trajectory.get_steps(name).tolist()
                    expected = trajectory.get_array(name)
                    assert np.array_equal(values.reshape(expected.shape), expected)
        with pytest.raises(FileExistsError):
            batch.export_system(0, exported[0])
    assert_same_files(exported, separate, atol=0)


def test_systems_at_their_own_steps(shared: Path) -> None:
    """Systems have samples at their own steps, or none, and are cut at their own."""
    with BatchTrajectory(shared) as batch:
        assert len(batch) == 3
        assert batch.last_written_steps == [4, 5, None]
        assert batch.last_steps_of("energy") == [4, 5, None]
        assert [len(steps) for steps, _ in batch.get_series("positions")] == [3, 3, 0]
        assert [len(trajectory) for trajectory in batch] == [3, 3, 0]
        chosen = batch.get_series("energy", [2, -2])
        assert [series.steps.tolist() for series in chosen] == [[], [5]]
        first, again = batch[-2], batch[-2]  # both are open
        assert len(first) == len(again) == 3
        assert batch[2].array_registry == {}
        with pytest.raises(IndexError):
            batch[3]
        with pytest.raises(ValueError, match="Array missing not found"):
            batch.get_series("missing")
    with BatchTrajectory(shared, mode="a") as batch:
        for step in (3, [3, 6, None], [-2, None, None]):
            with pytest.raises(ValueError, match="Cannot truncate system"):
                batch.truncate_to_step(step)
        batch.mark_completed([4, 5], [0, 1])
        batch.truncate_to_step([2, 3, None])
        # system 0 has a frame to continue from at its last step, 1 doesn't
        assert batch.completed_steps == [2, None, None]
        assert batch.last_written_steps == [2, 2, None]
        assert batch.get_series("positions")[1].steps.tolist() == [0, 2]
        batch.truncate_to_step([0, 0, None])
        assert batch.last_written_steps == [0, 0, None]
        state = ar_state(SIZES)
        state.positions += 1
        batch.write_state(state[[0, 1]], [1, 1], [0, 1])  # as many as were cut
        added = state[2]
        batch.write_state(added, [1], [2])
        added.masses *= 2  # in place, which must not change what later ones must match
        with pytest.raises(ValueError, match="stores other masses"):
            batch.write_state(added, [2], [2])
        added.masses /= 2
        added.cell *= 2
        with pytest.raises(ValueError, match="stores other cell"):
            batch.write_state(added, [2], [2], variable_cell=False)
        steps, positions = zip(*batch.get_series("positions"), strict=True)
        assert [each.tolist() for each in steps] == [[0, 1], [0, 1], [1]]
        last = torch.cat([each[-1] for each in positions])
        torch.testing.assert_close(last, state.positions.float())


def test_quantities_of_systems_at_different_steps(tmp_path: Path) -> None:
    """Custom loops may record systems at different steps, of which only some are due."""
    state, shared = ar_state(SIZES), tmp_path / "all.h5"
    outputs = {"energy": torch.arange(3.0), "forces": state.positions}
    separate = [tmp_path / f"{idx}.h5" for idx in range(3)]
    schedules = (
        frames(every=3),
        every(2, qty.model.per_system("energy"), qty.model.forces),
    )
    for files in (separate, shared):
        with to_file(files, *schedules).open(3) as record:
            for steps in ([0, 1, 2], [1, 2, 3], [2, 3, 4]):
                record(state, steps, model_outputs=outputs)
    assert_same_files(shared, separate, atol=0)
    with BatchTrajectory(shared) as batch:
        steps = [series.steps.tolist() for series in batch.get_series("forces")]
    assert steps == [[0, 2], [2], [2, 4]]


def write_state(**kwargs: Any) -> Callable[[BatchTrajectory], None]:
    """Write a frame of systems 0 and 1, from a changed state."""
    options = {key: kwargs.pop(key) for key in [*kwargs] if key.startswith("variable")}

    def write(batch: BatchTrajectory) -> None:
        state = ar_state(SIZES)[[0, 1]]
        for name, value in kwargs.items():
            setattr(state, name, value * getattr(state, name))
        batch.write_state(state, [9, 9], [0, 1], **({"variable_cell": True} | options))

    return write


def write_energy(values: Any, steps: Any, systems: Any, **kwargs: Any) -> Callable:
    """Write samples of an array."""
    return lambda batch: batch.write_arrays({"energy": values}, steps, systems, **kwargs)


@pytest.mark.parametrize(
    ("write", "error"),
    [
        (write_energy(torch.ones(2), [9, 5], [0, 1]), "energy of system 1 has a step"),
        (write_energy(torch.ones(2), [9], [0], n_rows=2), "0 has another number of rows"),
        (write_energy(torch.ones(3), [9, 9], [0, 1]), "has 3 rows, expected 2"),
        (write_energy(torch.ones(2, 1), [9, 9], [0, 1]), "shape mismatch"),
        (write_energy(torch.ones(2, dtype=torch.int64), [9, 9], [0, 1]), "dtype"),
        (
            lambda batch: batch.write_arrays(
                {"new": torch.ones(2), "energy": torch.ones(2, 1)}, [9, 9], [0, 1]
            ),
            "shape mismatch",
        ),
        (write_energy(torch.ones(2), [9, 9], [1, 1]), "must be different ones of 3"),
        (write_energy(torch.ones(2), [9, 9], [2, 3]), "must be different ones of 3"),
        (write_energy(torch.ones(2), [8, 9], [0]), "must be different ones of 3"),
        (write_energy(torch.ones(1), [9], [2], n_rows=0), "n_rows=0 from 1"),
        (write_energy(torch.ones(1), [-1], [2]), r"Expected steps=\[-1\] from 0"),
        (lambda batch: batch.mark_completed([9], [-1]), "must be different ones of 3"),
        # system 2 has no frames yet, whose static arrays must not stay behind
        (
            lambda batch: batch.write_state(ar_state(SIZES), [9, 4, 9], [0, 1, 2]),
            "of system 1 has a step",
        ),
        (lambda batch: batch.write_state(ar_state(SIZES), [9], [0]), "must be different"),
        (write_state(masses=2), "stores other masses .* variable_masses=True"),
        (write_state(variable_cell=False), "Cannot write cell as static"),
        (write_state(variable_masses=True), "Cannot write masses as variable"),
    ],
)
def test_rejected_writes_change_nothing(
    shared: Path, write: Callable[[BatchTrajectory], None], error: str
) -> None:
    """Samples that don't fit those of their system are refused."""
    with BatchTrajectory(shared, mode="a") as batch:
        before, completed = samples_of(batch), batch.completed_steps
        with pytest.raises(ValueError, match=error):
            write(batch)
        assert samples_of(batch) == before
        assert batch._file["data"].keys() == before.keys()
        assert batch.completed_steps == completed


def test_wrong_files_are_rejected(shared: Path, tmp_path: Path) -> None:
    """Files only open with their own class and number of systems, and stay unchanged."""
    single = tmp_path / "single.h5"
    TorchSimTrajectory(single, mode="w").close()
    with pytest.raises(ValueError, match="open it with BatchTrajectory"):
        TorchSimTrajectory(shared)
    with pytest.raises(ValueError, match="open it with TorchSimTrajectory"):
        BatchTrajectory(single)
    with pytest.raises(ValueError, match="needs n_systems"):
        BatchTrajectory(shared, mode="w")
    plan = to_file(shared, every(1, qty.volume), mode="a")
    with pytest.raises(ValueError, match="holds 3 systems, expected 2"), plan.open(2):
        pass
    plan = to_file(tmp_path / "new.h5", every(1, qty.volume))
    with plan.open() as record, pytest.raises(ValueError, match="Open the plan with n_"):
        record(ar_state(SIZES), 0)
    plan = to_file([shared, single], every(1, qty.volume))
    with pytest.raises(ValueError, match="1 or 3 filenames, got 2"), plan.open(3):
        pass
    assert BatchTrajectory(shared).last_written_steps == [4, 5, None]


def test_interrupted_run_resumes_from_its_frames(
    shared: Path, lj_model: LennardJonesModel
) -> None:
    """A run killed between frames can continue once cut to each system's last frame."""

    def resume(max_steps: int) -> None:
        ts.optimize(
            ar_state(SIZES),
            lj_model,
            optimizer=ts.Optimizer.fire,
            max_steps=max_steps,
            convergence_fn=never_converged,
            trajectory=to_file(shared, frames(every=2), every(3, qty.volume), mode="a"),
        )

    with pytest.raises(ValueError, match=r"batch\.interrupted_steps"):
        resume(6)
    with BatchTrajectory(shared, mode="a") as batch:
        assert batch.interrupted_steps == [None, 4, None]
        batch.truncate_to_step(batch.interrupted_steps)
        batch.mark_completed([4], [0])  # unlike 1, which has no volume at its last step
    for max_steps in (4, 6):
        with pytest.warns(UserWarning, match="without converging"):
            resume(max_steps)
    with BatchTrajectory(shared) as batch:
        steps = [series.steps.tolist() for series in batch.get_series("positions")]
        volumes = batch.get_series("volume")
    assert steps == [[0, 2, 4, 6]] * 3
    assert [each.steps.tolist() for each in volumes] == [[6], [4, 6], [0, 3, 4, 6]]
    torch.testing.assert_close(volumes[1].values[0], volumes[1].values[1])


def part_of(shared: Path, process: int) -> Path:
    """The file that a process of the same recording writes."""
    with h5py.File(shared) as file:
        return Path(f"{_part_prefix(file)}{process}")


def samples_of(batch: BatchTrajectory) -> dict[str, list[tuple[list, list]]]:
    """Steps and values of each array and system."""
    return {
        name: [(steps.tolist(), values.tolist()) for steps, values in series]
        for name in batch.array_registry
        for series in [batch.get_series(name)]
    }


def test_truncation_keeps_other_samples(shared: Path) -> None:
    """Cutting one system leaves the values of the others, and new ones can follow."""
    state = ar_state(SIZES)
    with BatchTrajectory(shared, mode="a") as batch:
        expected = samples_of(batch)
        for name in ("positions", "cell"):
            steps, values = expected[name][1]
            expected[name][1] = (steps[:2], values[:2])
        expected["energy"][1] = ([], [])
        for _ in range(2):  # again if it was interrupted
            batch.truncate_to_step([None, 2, None])
            assert samples_of(batch) == expected
        # a compressed index could be damaged by a kill while entries are overwritten
        assert batch._dataset("/samples/positions").compression is None
        batch.write_state(state[1], [3], [1])
        assert batch[1].get_steps("positions").tolist() == [0, 2, 3]
    with BatchTrajectory(shared) as batch:
        steps, values = samples_of(batch)["positions"][1]
        assert steps == [0, 2, 3]
        assert values[:2] == expected["positions"][1][1]
        assert values[2] == state[1].positions.float().tolist()
        assert samples_of(batch)["positions"][0] == expected["positions"][0]


@pytest.mark.parametrize("n_writes", range(18))
def test_interrupted_join_loses_nothing(
    shared: Path, n_writes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Samples of a killed process are joined once, however often that is interrupted."""
    state = ar_state(SIZES)
    options: Any = {"coerce_to_float32": False, "compress_data": False}
    with BatchTrajectory(part_of(shared, 7), mode="w", n_systems=3, **options) as batch:
        batch.write_arrays({"energy64": torch.ones(1).double() / 3}, [6], [1])
        batch.write_arrays({"energy": torch.ones(1)}, [6], [1])
    with BatchTrajectory(part_of(shared, 8), mode="w", n_systems=3) as batch:
        for step in range(4):
            batch.write_state(state[2], [step], [2])
            batch.write_arrays({"energy": torch.ones(1) * step}, [step], [2])
        batch.mark_completed([3], [2])
        added = samples_of(batch)
    with pytest.raises(ValueError, match=r"misses the samples in .*part-\w+-7"):
        BatchTrajectory(shared)

    write, calls = h5py.Dataset.__setitem__, itertools.count()

    def interrupted(*args: Any) -> None:  # when the dataset has already grown
        if next(calls) == n_writes:
            raise OSError("disk full")
        write(*args)

    with monkeypatch.context() as patch:
        patch.setattr(h5py.Dataset, "__setitem__", interrupted)
        with pytest.raises(ValueError, match=r"Can't join .*part-"):
            BatchTrajectory(shared, mode="a")
    with BatchTrajectory(shared, mode="a") as batch:
        assert os.listdir(shared.parent) == [shared.name]
        assert batch.last_written_steps == [4, 6, 3]
        assert batch.completed_steps == [None, None, 3]
        joined = samples_of(batch)
        assert joined["energy64"][1] == ([6], [[1 / 3]])  # still float64
        assert batch._dataset("/data/energy64").compression is None
        for name, samples in added.items():
            assert joined[name][2] == samples[2]
        batch.write_state(state, [7, 7, 7], [0, 1, 2])  # finds the masses of the part
        steps = [series.steps.tolist() for series in batch.get_series("positions")]
        assert steps == [[0, 2, 4, 7], [0, 2, 4, 7], [0, 1, 2, 3, 7]]


@pytest.mark.parametrize("mode", ["r", "a", "w"])
def test_files_of_others_are_no_parts(shared: Path, mode: Any) -> None:
    """Only files that a recording's own processes wrote are joined or removed."""
    other = Path(f"{shared}.part-7")  # which would fit
    with BatchTrajectory(other, mode="w", n_systems=3) as batch:
        batch.write_arrays({"energy": torch.ones(1)}, [9], [1])
    content = other.read_bytes()
    if mode == "w":  # overwriting a killed recording drops its parts too
        BatchTrajectory(part_of(shared, 8), mode="w", n_systems=3).close()
    with BatchTrajectory(shared, mode=mode, n_systems=3) as batch:
        assert batch.last_written_steps == ([None] * 3 if mode == "w" else [4, 5, None])
    assert other.read_bytes() == content
    assert {*os.listdir(shared.parent)} == {shared.name, other.name}


@pytest.mark.parametrize("group", ["samples", "data"])
def test_interrupted_creation_of_an_array(
    shared: Path, group: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An array of which only one dataset was created doesn't block the file."""
    create = h5py.Group.create_dataset

    def interrupted(self: h5py.Group, *args: Any, **kwargs: Any) -> h5py.Dataset:
        if self.name == f"/{group}":
            raise OSError("disk full")
        return create(self, *args, **kwargs)

    def write(name: str, filename: Path = shared) -> None:
        with BatchTrajectory(filename, mode="a", n_systems=3) as batch:
            batch.write_arrays({name: torch.ones(1)}, [6], [1])

    write("joined", part_of(shared, 7))
    for error in ("Can't join", "disk full"):  # in the join, then in a write
        with monkeypatch.context() as patch:
            patch.setattr(h5py.Group, "create_dataset", interrupted)
            with pytest.raises((ValueError, OSError), match=error):
                write("written")
        if error == "Can't join":
            BatchTrajectory(shared, mode="a").close()
    write("written")
    with BatchTrajectory(shared) as batch:
        assert batch.last_steps_of("joined") == batch.last_steps_of("written")


def test_quantities_may_reuse_a_buffer() -> None:
    """A sample is copied before the next quantity overwrites it."""
    buffer = torch.zeros(3)
    quantities = [
        per_system(lambda _state, value=value: buffer.fill_(value), name=f"{value}")
        for value in (1, 2)
    ]
    with (log := in_memory(every(1, *quantities))).open() as record:
        record(ar_state(SIZES), 0)
    assert [log.results[0][name].values.item() for name in "12"] == [1, 2]


def test_parts_are_joined_from_another_directory(
    shared: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run may change the working directory of a relative filename."""
    monkeypatch.chdir(shared.parent)
    with to_file(shared.name, every(1, qty.volume), mode="a").open(3) as record:
        with BatchTrajectory(f"{record.part_prefix}7", mode="w", n_systems=3) as part:
            part.write_arrays({"energy": torch.ones(1)}, [9], [2])
        monkeypatch.chdir("/")
    assert BatchTrajectory(shared).last_written_steps == [4, 5, 9]


@pytest.mark.parametrize("problem", ["shape", "systems", "chunk", "file"])
def test_part_that_does_not_fit(shared: Path, problem: str) -> None:
    """The error names the part, of which nothing is joined, so both stay usable."""
    part, n_systems = part_of(shared, 7), 4 if problem == "systems" else 3
    values = torch.ones(1, 2) if problem == "shape" else torch.ones(1)
    with BatchTrajectory(part, mode="w", n_systems=n_systems) as batch:
        batch.write_arrays({"a_first": torch.ones(1), "energy": values}, [6], [1])
        batch.flush()
        chunk = batch._file["data/energy"].id.get_chunk_info(0)
    content = bytearray(part.read_bytes())
    if problem == "chunk":
        content[chunk.byte_offset : chunk.byte_offset + chunk.size] = bytes(chunk.size)
    part.write_bytes(b"not HDF5" if problem == "file" else content)
    with pytest.raises(ValueError, match=r"Rename the part to go on without it"):
        BatchTrajectory(shared, mode="a")
    renamed = part.rename(f"{part}.bak")
    with BatchTrajectory(shared, mode="a") as batch:
        assert batch.last_written_steps == [4, 5, None]
        assert "a_first" not in batch.array_registry
    renamed.rename(part)
    with BatchTrajectory(shared, mode="w", n_systems=3) as batch:
        assert batch.last_written_steps == [None] * 3
    assert not part.is_file()


@pytest.mark.parametrize("n_writes", range(22))
def test_torn_step_is_detected_and_repeated(
    n_writes: int, tmp_path: Path, lj_model: LennardJonesModel
) -> None:
    """A run killed at any write of its first or next step resumes without gaps."""
    shared, extend, calls = tmp_path / "all.h5", _ArrayFile._extend, itertools.count()
    schedules = frames(every=1), every(1, qty.potential_energy, qty.volume)

    def run(mode: Any) -> None:
        state, optimizer = ar_state(SIZES), ts.Optimizer.fire
        kwargs: Any = {"max_steps": 3, "convergence_fn": never_converged}
        kwargs["trajectory"] = to_file(shared, *schedules, mode=mode)
        ts.optimize(state, lj_model, optimizer=optimizer, **kwargs)

    def killed(*args: Any) -> None:
        if next(calls) >= n_writes:  # all later writes are lost as well
            raise KeyboardInterrupt
        extend(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ts.trajectory, "_TARGET_CHUNK_BYTES", 1024)
        patch.setattr(_ArrayFile, "_extend", killed)
        with pytest.raises(KeyboardInterrupt):
            run("w")
    with BatchTrajectory(shared, mode="a") as batch:
        if any(step is not None for step in batch.interrupted_steps):
            batch.truncate_to_step(batch.interrupted_steps)
    with pytest.warns(UserWarning, match="without converging"):
        run("a")
    with BatchTrajectory(shared) as batch:
        for name in ("positions", "cell", "volume", "potential_energy"):
            for steps, _ in batch.get_series(name):
                assert steps.tolist() == [0, 1, 2, 3], name


def test_process_killed_before_its_first_sample(shared: Path) -> None:
    """The part of a process is a valid file from the start."""
    with BatchTrajectory(shared, mode="a") as batch:
        part = BatchTrajectory(part_of(shared, 7), mode="w", n_systems=3)
        part._continue_from(batch._written)
        killed = Path(part.filename).read_bytes()  # what is on disk by now
        part.close()
    Path(part.filename).write_bytes(killed)
    with BatchTrajectory(shared, mode="a") as batch:
        assert batch.last_written_steps == [4, 5, None]
    assert os.listdir(shared.parent) == [shared.name]
