"""Runs in several batches on one device, against the same runs in one."""

import functools
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch

import torch_sim as ts
from tests.conftest import (
    DTYPE,
    ar_state,
    assert_same_files,
    assert_same_states,
    open_trajectories,
)
from torch_sim.constraints import FixAtoms
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.neighbors import torch_nl_linked_cell
from torch_sim.recording import every, frames, in_memory, to_file
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState, _slice_system_range, to_device
from torch_sim.trajectory import TorchSimTrajectory


ARGON: dict[str, Any] = {
    "sigma": 3.405,
    "epsilon": 0.0104,
    "cutoff": 2.5 * 3.405,
    "dtype": DTYPE,
    "compute_stress": True,
}


def test_convergence_interval_survives_short_swaps() -> None:
    """One system hitting max_steps cannot trigger an early check for its neighbor."""
    state = ar_state([(1, 1, 1)] * 6)
    state.system_extras["index"] = torch.arange(6)
    log = in_memory(every(1, qty.potential_energy))
    with pytest.warns(UserWarning, match="1 of 6"):
        ts.optimize(
            state,
            LennardJonesModel(**ARGON),
            optimizer=ts.Optimizer.fire,
            max_steps=6,
            steps_between_swaps=5,
            convergence_fn=lambda batch: batch.index != 1,
            batching=ts.Batching(max_atoms=8),
            trajectory=log,
        )
    last_steps = [int(result["potential_energy"].steps[-1]) for result in log.results]
    assert last_steps == [5, 6, 5, 5, 5, 5]


@pytest.mark.filterwarnings("ignore:.*without converging")
def test_resumed_optimization_keeps_its_convergence_checks(tmp_path: Path) -> None:
    """A run cut at step 7 checks convergence at step 10 like an uninterrupted one,
    and a resume at its step limit checks before it retires.
    """
    state, model = ar_state([(2, 1, 1)]), LennardJonesModel(**ARGON)
    files = [tmp_path / "relax.h5"]
    checked: list[bool] = []

    def converged(batch: SimState, *, done: bool) -> torch.Tensor:
        checked.append(done)
        return torch.full((batch.n_systems,), done)

    for max_steps, mode, done in ((7, "w", False), (7, "a", True), (30, "a", True)):
        state = ts.optimize(
            state,
            model,
            optimizer=ts.Optimizer.fire,
            max_steps=max_steps,
            steps_between_swaps=5,
            convergence_fn=functools.partial(converged, done=done),
            trajectory=to_file(files, frames(every=1), mode=mode),
        )
    # steps 5 and 7, then 7 again before retiring, then 10
    assert checked == [False, False, True, True]
    with TorchSimTrajectory(files[0]) as traj:
        assert traj.get_steps("positions").tolist() == list(range(11))


def run_one_by_one(
    runner: str, state: SimState, model: LennardJonesModel, n_steps: int, **kwargs: Any
) -> Any:
    """Run each 4-atom system in a batch of its own."""
    kwargs |= {"system": state, "model": model, "batching": ts.Batching(max_atoms=4)}
    if runner == "static":
        return ts.static(**kwargs)
    if runner == "optimize":
        return ts.optimize(optimizer=ts.Optimizer.fire, max_steps=n_steps, **kwargs)
    nve = ts.Integrator.nve
    return ts.integrate(
        integrator=nve, n_steps=n_steps, temperature=0, timestep=0.001, **kwargs
    )


class Reusing(LennardJonesModel):
    """LJ that returns the same buffer from every call."""

    def __init__(self) -> None:
        super().__init__(compute_stress=False)
        self.buffer = torch.empty(1, dtype=self.dtype)

    def forward(self, state: SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
        """Overwrite the buffer with the first coordinate and return it."""
        self.buffer.copy_(state.positions[:1, 0])
        return {
            "energy": self.buffer,
            "forces": torch.zeros_like(state.positions),
            "extra": self.buffer,
        }


@pytest.mark.filterwarnings("ignore:.*without converging")
@pytest.mark.parametrize("runner", ["static", "integrate", "optimize"])
def test_reused_output_buffers(runner: str) -> None:
    """Later model calls must not overwrite the predictions of earlier batches."""
    state = ar_state([(1, 1, 1)] * 6)
    result = run_one_by_one(runner, state, Reusing(), n_steps=0)
    if runner == "static":
        outputs = [
            torch.cat([props[key] for props in result])
            for key in ("potential_energy", "extra")
        ]
    else:
        outputs = [result.energy, result.system_extras["extra"]]
    for output in outputs:
        assert torch.equal(output, state.positions[::4, 0])


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("runner", ["static", "integrate", "optimize"])
def test_failed_batch_leaves_queued_files_empty(
    tmp_path: Path, runner: str, *, shared: bool
) -> None:
    """Mode "w" empties every file up front, so a resume cannot reuse an older run's,
    and finished systems are complete on file before the next batch starts."""
    state = ar_state([(1, 1, 1)] * 3)
    state.system_extras["index"] = torch.arange(3)
    files = [tmp_path / f"queued-{idx}.h5" for idx in range(1 if shared else 3)]
    for file in files:
        file.write_bytes(b"previous run")

    class FailsAfterFirst(LennardJonesModel):
        def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            if state.index[0]:
                raise RuntimeError("failed batch")
            return super().forward(state, **kwargs)

    plan = to_file(files, frames(every=5))
    with pytest.raises(RuntimeError, match="failed batch"):
        run_one_by_one(runner, state, FailsAfterFirst(), n_steps=2, trajectory=plan)
    steps = []
    for trajectory in open_trajectories(files[0] if shared else files):
        with trajectory as traj:
            steps.append(
                traj.get_steps("positions").tolist() if traj.array_registry else []
            )
    assert steps == [[0] if runner == "static" else [0, 2], [], []]


def test_to_device_moves_only_what_is_elsewhere() -> None:
    """Nested tensors move, and what holds nothing to move stays the same object."""
    tensor, log = torch.ones(2), [1]
    value = {"pair": (tensor, "label"), "log": log}
    held = value | {"state": ar_state([(1, 1, 1)])}
    assert to_device(held, tensor.device) is held
    moved = to_device(value, torch.device("meta"))
    assert moved["pair"][0].is_meta
    assert moved["pair"][1] == "label"
    assert moved["log"] is log  # a callback's list stays the caller's own
    assert not tensor.is_meta


def test_npt_constraint_warning_names_the_caller_of_integrate() -> None:
    """The NPT constraint warning points at the caller of ts.integrate."""
    state = ar_state([(1, 1, 1)] * 2)
    state.constraints = [FixAtoms(atom_idx=torch.tensor([0]))]
    for batching in (None, ts.Batching()):
        with pytest.warns(UserWarning, match="Constraints are present") as caught:
            ts.integrate(
                state,
                LennardJonesModel(**ARGON),
                integrator=ts.Integrator.npt_langevin,
                n_steps=0,
                temperature=300,
                timestep=0.002,
                external_pressure=0.0,
                batching=batching,
            )
        assert {warning.filename for warning in caught} == {__file__}


class CrampedLJ(LennardJonesModel):
    """LJ that runs out of memory above a load. It grows faster with a
    system's size than the cost the model reports for batching."""

    capacity, n_failed = 200, 0

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Fail like a full GPU above the capacity."""
        if (state.n_atoms_per_system**1.5).sum() > self.capacity:
            self.n_failed += 1
            raise RuntimeError("CUDA error: out of memory")
        return super().forward(state, **kwargs)


def run_in_batches(runner: str, state: SimState, models: Any, files: list[Path]) -> Any:
    """Run 72-atom batches of a runner, recording to files."""
    batching = ts.Batching(max_atoms=72)
    if runner == "static":
        trajectory = to_file(files, every(1, qty.potential_energy, qty.max_force))
        return ts.static(state.clone(), models, batching=batching, trajectory=trajectory)
    trajectory = to_file(files, frames(every=5))
    if runner == "optimize":
        return ts.optimize(
            state.clone(),
            models,
            optimizer=ts.Optimizer.fire,
            cell_filter=ts.CellFilter.frechet,
            convergence_fn=ts.generate_force_convergence_fn(1e-3),
            batching=batching,
            trajectory=trajectory,
        )
    return ts.integrate(
        state.clone(),
        models,
        integrator=ts.Integrator[runner],
        n_steps=12,
        temperature=300,
        timestep=0.002,
        external_pressure=1e-4,
        batching=batching,
        trajectory=trajectory,
    )


def assert_same_run(result: Any, expected: Any, atol: float) -> None:
    """Two runs end in the same state, or give the same properties of each system."""
    if not isinstance(expected, list):
        assert_same_states(result, expected, atol)
        return
    for props, ref in zip(result, expected, strict=True):
        assert props.keys() == ref.keys()
        for key in ref:
            torch.testing.assert_close(props[key], ref[key], rtol=0, atol=atol, msg=key)


@pytest.mark.parametrize(
    ("runner", "n_failed"), [("static", 2), ("npt_langevin", 5), ("optimize", 3)]
)
def test_out_of_memory_model_calls_run_again_in_chunks(
    runner: str, n_failed: int, tmp_path: Path
) -> None:
    """Runs whose batches don't fit the device equal runs on a roomy one."""
    # a 32-atom system alone has a load of 181, batches of 72 atoms up to 385
    state = ar_state([(2, 2, 2), (1, 1, 1), (2, 2, 1), (2, 1, 1)] * 4)
    state.seed(0)
    files, expected_files = (
        [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        for name in ("cramped", "roomy")
    )
    expected = run_in_batches(runner, state, LennardJonesModel(**ARGON), expected_files)
    model = CrampedLJ(**ARGON)
    with pytest.warns(UserWarning, match="ran out of memory on cpu") as caught:
        result = run_in_batches(runner, state, model, files)
    assert_same_run(result, expected, atol=1e-12)
    assert_same_files(files, expected_files, atol=1e-12)
    # A failed call is not repeated as it was. Each MD batch finds its own split, while
    # static and optimize keep what they learned from earlier batches.
    assert model.n_failed == n_failed
    warned = [(str(entry.message).split(" model")[0], entry.filename) for entry in caught]
    assert warned == [(str(n_failed), __file__)]
    # a run that fails in the end, as one system alone doesn't fit, still warns
    model.capacity = 150
    with (
        pytest.warns(UserWarning, match="ran out of memory on cpu"),
        pytest.raises(RuntimeError, match="out of memory"),
    ):
        run_in_batches(runner, state, model, files)


def test_optimize_frees_the_batch_before_a_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    """The systems that stay in a batch don't also survive as a copy once others join
    them, which would double the memory of their optimizer history, nor do those that
    left."""
    parts: list[weakref.ref] = []
    retire = ts.autobatching._RunningBatch.retire

    def tracked_retire(*args: Any) -> tuple[SimState | None, SimState | None]:
        remaining, retired = retire(*args)
        if remaining is not None and retired is not None:
            parts.extend(map(weakref.ref, (remaining, retired)))
        return remaining, retired

    def step(state: ts.FireState, model: Any) -> ts.FireState:
        assert all(part() is None or part() is state for part in parts)
        return ts.fire_step(state, model)

    monkeypatch.setattr(ts.autobatching._RunningBatch, "retire", tracked_retire)
    state, model = ar_state([(1, 1, 1), (2, 1, 1)] * 4), LennardJonesModel(**ARGON)
    for warm_up in (state[[0]], state):  # torch keeps the frames of calls it traces
        ts.fire_init(warm_up, model)
    # systems further from their minimum take longer
    noise = torch.rand_like(state.positions, generator=torch.Generator().manual_seed(0))
    state.positions += 0.05 * (state.system_idx[:, None] + 1) * noise
    ts.optimize(
        state,
        model,
        optimizer=(ts.fire_init, step),
        batching=ts.Batching(max_atoms=24),
        convergence_fn=ts.generate_force_convergence_fn(5e-3),
        steps_between_swaps=1,
        keep_optimizer_state=False,
    )
    assert len(parts) >= 8


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="needs a GPU or MPS",
)
def test_a_device_holds_its_active_batch_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Systems that wait for a batch or for the end of the run are on the CPU, and the
    result is on the model's device."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "mps")
    dtype, atol = (torch.float32, 1e-4) if device.type == "mps" else (DTYPE, 1e-10)
    # Warp, which the default neighbor list runs on, doesn't support MPS
    overrides: dict[str, Any] = {"dtype": dtype, "neighbor_list_fn": torch_nl_linked_cell}
    model = LennardJonesModel(device=device, **ARGON | overrides)
    state = ar_state([(2, 1, 1), (1, 1, 1), (2, 2, 1)], dtype=dtype).to(device)
    state.seed(0)
    waiting: list[SimState] = []
    called_on: set[str] = set()

    def join(states: list[SimState]) -> SimState:
        waiting.extend(states)
        return ts.concatenate_states(states)

    def materialize(*args: Any) -> SimState:
        waiting.append(_slice_system_range(*args))
        return waiting[-1]

    monkeypatch.setattr(ts.runners, "concatenate_states", join)
    monkeypatch.setattr(ts.autobatching, "_slice_system_range", materialize)
    model.register_forward_pre_hook(
        lambda _model, args: called_on.add(args[0].device.type)
    )

    def run(batching: ts.Batching | None) -> list[Any]:
        run_kwargs: dict[str, Any] = {"model": model, "batching": batching}
        md = ts.integrate(
            state.clone(),
            integrator=ts.Integrator.nvt_langevin,
            n_steps=3,
            temperature=80,
            timestep=0.002,
            **run_kwargs,
        )
        with pytest.warns(UserWarning, match="maximum number of steps"):
            relaxed = ts.optimize(
                state.clone(),
                optimizer=ts.Optimizer.lbfgs,
                convergence_fn=ts.generate_force_convergence_fn(force_tol=0),
                max_steps=4,
                **run_kwargs,
            )
        return [md, relaxed, ts.static(state.clone(), **run_kwargs)]

    whole, batched = run(None), run(ts.Batching(max_atoms=16))
    assert {part.device.type for part in waiting} == {"cpu"}
    assert len(waiting) > 6
    assert called_on == {device.type}
    for result, expected in zip(batched, whole, strict=True):
        assert_same_run(result, expected, atol)
        for part in result if isinstance(result, list) else [vars(result)]:
            tensors = [val for val in part.values() if isinstance(val, torch.Tensor)]
            assert {tensor.device for tensor in tensors} == {state.device}
