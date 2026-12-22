"""Runs in several batches on one device, against the same runs in one."""

import contextlib
import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

import torch_sim as ts
from tests.conftest import (
    DTYPE,
    SimulatedGpu,
    ar_state,
    assert_same_files,
    assert_same_states,
)
from torch_sim.autobatching import _materialize
from torch_sim.constraints import FixAtoms
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.neighbors import torch_nl_linked_cell
from torch_sim.recording import every, frames, in_memory, to_file
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState, to_device
from torch_sim.trajectory import TorchSimTrajectory


def argon_lj(**kwargs: Any) -> LennardJonesModel:
    """LJ with argon's parameters and stress."""
    kwargs = {"dtype": DTYPE, "compute_stress": True} | kwargs
    return LennardJonesModel(sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, **kwargs)


def index_is_not_one(state: SimState, _last_energy: torch.Tensor) -> torch.Tensor:
    """Every system but the one with index 1 has converged."""
    return state.index != 1


def small_converged(state: SimState, _last_energy: torch.Tensor) -> torch.Tensor:
    """Systems of up to eight atoms have converged."""
    return state.n_atoms_per_system <= 8


def test_convergence_interval_survives_short_swaps() -> None:
    """One system hitting max_steps cannot trigger an early check for its neighbor."""
    state = ar_state([(1, 1, 1)] * 6)
    state.system_extras["index"] = torch.arange(6)
    log = in_memory(every(1, qty.potential_energy))
    with pytest.warns(UserWarning, match="1 of 6"):
        ts.optimize(
            state,
            argon_lj(),
            optimizer=ts.Optimizer.fire,
            max_steps=6,
            steps_between_swaps=5,
            convergence_fn=index_is_not_one,
            batching=ts.Batching(max_atoms=8),
            trajectory=log,
        )
    assert [int(series["potential_energy"].steps[-1]) for series in log.results] == [
        5,
        6,
        5,
        5,
        5,
        5,
    ]


def test_resumed_optimization_keeps_its_convergence_checks(tmp_path: Path) -> None:
    """A run cut at step 7 checks convergence at step 10 like an uninterrupted one,
    and a resume at its step limit checks before it retires.
    """
    state, model = ar_state([(2, 1, 1)]), argon_lj()
    files = [tmp_path / "relax.h5"]
    checked: list[bool] = []

    def converged(batch: SimState, _last: torch.Tensor, *, done: bool) -> torch.Tensor:
        checked.append(done)
        return torch.full((batch.n_systems,), done)

    for max_steps, mode, done in ((7, "w", False), (7, "a", True), (30, "a", True)):
        with (
            contextlib.nullcontext()
            if done
            else pytest.warns(UserWarning, match="without")
        ):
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


class Reusing(LennardJonesModel):
    """LJ that returns the same buffer from every call."""

    def __init__(self) -> None:
        super().__init__()
        self.buffer = torch.empty(1, dtype=self.dtype)

    def forward(self, state: SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
        """Overwrite the buffer with the first coordinate and return it."""
        self.buffer.copy_(state.positions[:1, 0])
        return {
            "energy": self.buffer,
            "forces": torch.zeros_like(state.positions),
            "extra": self.buffer,
        }


@pytest.mark.parametrize("runner", ["static", "integrate", "optimize"])
def test_reused_output_buffers(runner: str) -> None:
    """Later model calls must not overwrite the predictions of earlier batches."""
    model = Reusing()
    state = ar_state([(1, 1, 1)] * 6)
    expected = state.positions[::4, 0]
    batcher = ts.Batching(max_atoms=4)
    if runner == "static":
        props = ts.static(state, model, batching=batcher)
        for key in ("potential_energy", "extra"):
            assert torch.equal(
                torch.stack([system[key] for system in props]).flatten(), expected
            )
        return
    if runner == "integrate":
        result = ts.integrate(
            state,
            model,
            integrator=ts.Integrator.nve,
            n_steps=0,
            temperature=0,
            timestep=0.001,
            batching=batcher,
        )
    else:
        with pytest.warns(UserWarning, match="6 of 6"):
            result = ts.optimize(
                state, model, optimizer=ts.Optimizer.fire, max_steps=0, batching=batcher
            )
    assert torch.equal(result.energy, expected)
    assert torch.equal(result.system_extras["extra"], expected)


def test_late_arrivals_record_their_input_at_step_zero() -> None:
    """Systems that join survivors of a batch start their recording from their input."""
    state = ar_state([(2, 2, 1), (1, 1, 1), (2, 1, 1)] * 3)
    record = in_memory(every(1000, qty.potential_energy))
    with pytest.warns(UserWarning, match="without converging"):
        ts.optimize(
            state.clone(),
            argon_lj(),
            optimizer=ts.Optimizer.fire,
            # the small systems retire at once, the large ones never
            convergence_fn=small_converged,
            max_steps=4,
            steps_between_swaps=1,
            batching=ts.Batching(max_atoms=24),
            trajectory=record,
        )
    for result, props in zip(record.results, ts.static(state, argon_lj()), strict=True):
        energy = result["potential_energy"]
        assert energy.steps[0] == 0
        assert float(energy.values[0]) == pytest.approx(float(props["potential_energy"]))


@pytest.mark.parametrize("max_steps", [0, 2])
def test_failed_refill_leaves_queued_files_empty(tmp_path: Path, max_steps: int) -> None:
    """Mode "w" empties every file up front, so a resume cannot reuse an older run's."""
    state = ar_state([(1, 1, 1)] * 3)
    files = [tmp_path / f"queued-{idx}.h5" for idx in range(3)]
    for file in files:
        file.write_bytes(b"previous run")
    calls = 0

    def initialize(**kwargs: Any) -> ts.FireState | ts.CellFireState:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("failed refill")
        return ts.fire_init(**kwargs)

    with pytest.raises(RuntimeError, match="failed refill"):
        ts.optimize(
            state,
            argon_lj(),
            optimizer=(initialize, ts.fire_step),
            max_steps=max_steps,
            steps_between_swaps=2,
            batching=ts.Batching(max_atoms=4),
            trajectory=to_file(files, frames(every=5)),
        )
    with TorchSimTrajectory(files[0]) as traj:
        assert traj.get_steps("positions").tolist() == ([0, 2] if max_steps else [0])
        assert traj.completed_step == max_steps
    for file in files[1:]:
        with TorchSimTrajectory(file) as traj:
            assert traj.last_written_step is None


def test_reusable_plan_checks_layout_and_costs() -> None:
    """Validate costs, limit and group coverage on every bind without caching state."""
    state = ar_state([(1, 1, 1)] * 5)
    state.group_idx = torch.tensor([0, 0, 1, 2, 2])
    model = argon_lj()
    costs = [2.0, 1.0, 2.0]
    policy = ts.Batching(metric=lambda _: costs, limit=3)
    plan = policy.plan(state, model, batches=[[2, 1], [0]])
    for _ in range(2):
        actual = ts.static(state, model, batching=plan)
        expected = ts.static(state, model)
        for computed, reference in zip(actual, expected, strict=True):
            assert torch.equal(computed["forces"], reference["forces"])
        state.positions[0, 0] += 0.02
    with pytest.raises(ValueError, match="duplicate"):
        policy.plan(state, model, batches=[[0], [0, 1, 2]])
    with pytest.raises(ValueError, match="every group"):
        policy.plan(state, model, batches=[[0], [1]])
    with pytest.raises(ValueError, match="layout"):
        ts.static(state[:3], model, batching=plan)
    with pytest.raises(ValueError, match="finite and positive"):
        ts.static(state, model, batching=replace(plan, limit=float("nan")))
    costs[1] = 2.0
    with pytest.raises(ValueError, match="exceeds"):
        ts.static(state, model, batching=plan)
    for invalid_cost in [-1, float("nan"), float("inf")]:
        costs[1] = invalid_cost
        with pytest.raises(ValueError, match="nonnegative"):
            policy.plan(state, model)


def test_probe_target_is_soft(
    monkeypatch: pytest.MonkeyPatch, simulated_gpu: SimulatedGpu
) -> None:
    """A throughput plateau can shrink batches without rejecting a larger group."""
    model = argon_lj()
    state = ar_state([(1, 1, 1)] * 4 + [(3, 1, 1)])

    def sweep(*_args: Any, **_kwargs: Any) -> tuple[float, list[tuple[float, float]]]:
        return 32, [(4, 60), (8, 98), (16, 100)]

    simulated_gpu.capacity = 20  # too little for the whole input
    monkeypatch.setattr(ts.autobatching, "_sweep", sweep)
    assert ts.Batching(metric="n_atoms").plan(state, model).batches == (
        (4,),
        (0, 1),
        (2, 3),
    )
    assert ts.Batching(max_atoms=32).plan(state, model).batches == ((0, 1, 2, 3, 4),)


def test_fractional_cost_at_capacity() -> None:
    """Packing and dispatch agree on 6 additions of 0.1 at a 0.6 limit."""
    state = ar_state([(1, 1, 1)] * 18)
    policy = ts.Batching(metric=lambda batch: [0.1] * batch.n_groups, limit=0.6)
    assert len(ts.static(state, argon_lj(), batching=policy)) == 18


def test_single_model_needs_no_model_interface() -> None:
    """A single model that only duck-types ModelInterface runs, e.g. a wrapper."""
    model, state = argon_lj(), ar_state([(1, 1, 1)] * 2)

    class Wrapper:  # the least a runner reads
        device, dtype = model.device, model.dtype
        compute_forces, compute_stress = True, False

        def __call__(self, state: SimState) -> dict[str, torch.Tensor]:
            return model(state)

    wrapped: Any = Wrapper()
    expected = ts.static(state, model)
    for props, ref in zip(ts.static(state, wrapped), expected, strict=True):
        assert torch.equal(props["potential_energy"], ref["potential_energy"])


def test_to_device_moves_only_what_is_elsewhere() -> None:
    """Nested states and tensors move, and those already there pass through uncopied."""
    tensor, state = torch.ones(2), ar_state([(1, 1, 1)])
    value = {"tensors": [tensor], "pair": (state, "label"), "n_steps": 2}
    same = to_device(value, torch.device("cpu"))
    assert same["tensors"][0] is tensor
    assert same["pair"][0] is state
    moved = to_device({"tensors": [tensor], "n": (2, "a")}, torch.device("meta"))
    assert moved["tensors"][0].is_meta
    assert moved["n"] == (2, "a")
    assert tensor.device.type == "cpu"
    # a callback's list stays the caller's own
    log: list[int] = []
    moved = to_device({"log": log, "x": tensor}, torch.device("meta"))
    assert moved["log"] is log
    assert moved["x"].is_meta


def test_npt_constraint_warning_names_the_caller_of_integrate() -> None:
    """The NPT constraint warning points at the caller of ts.integrate."""
    state = ar_state([(1, 1, 1)] * 2)
    state.constraints = [FixAtoms(atom_idx=torch.tensor([0]))]
    for batching in (None, ts.Batching()):
        with pytest.warns(UserWarning, match="Constraints are present") as caught:
            ts.integrate(
                state,
                argon_lj(),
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

    def __init__(self, capacity: float) -> None:
        super().__init__(
            sigma=3.405,
            epsilon=0.0104,
            cutoff=2.5 * 3.405,
            dtype=DTYPE,
            compute_stress=True,
        )
        self.capacity, self.n_failed = capacity, 0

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
    expected = run_in_batches(runner, state, argon_lj(), expected_files)
    model = CrampedLJ(capacity=200)
    with pytest.warns(UserWarning, match="ran out of memory on cpu") as caught:
        result = run_in_batches(runner, state, model, files)
    assert_same_run(result, expected, atol=1e-12)
    assert_same_files(files, expected_files, atol=1e-12)
    # A failed call is not repeated as it was. Each MD batch finds its own split, while
    # static and optimize keep what they learned from earlier batches.
    assert model.n_failed == n_failed
    warned = [(str(entry.message).split(" model")[0], entry.filename) for entry in caught]
    assert warned == [(str(n_failed), __file__)]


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
    model = argon_lj(device=device, dtype=dtype, neighbor_list_fn=torch_nl_linked_cell)
    state = ar_state([(2, 1, 1), (1, 1, 1), (2, 2, 1)], dtype=dtype).to(device)
    state.seed(0)

    def run() -> tuple[SimState, SimState, list[dict[str, torch.Tensor]]]:
        props = ts.static(state.clone(), model, batching=ts.Batching(max_atoms=16))
        md = ts.integrate(
            state.clone(),
            model,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=3,
            temperature=80,
            timestep=0.002,
            batching=ts.Batching(max_atoms=16),
        )
        with pytest.warns(UserWarning, match="maximum number of steps"):
            relaxed = ts.optimize(
                state.clone(),
                model,
                optimizer=ts.Optimizer.lbfgs,
                convergence_fn=ts.generate_force_convergence_fn(force_tol=0),
                max_steps=4,
            )
        return md, relaxed, props

    *expected, expected_props = run()
    waiting: list[SimState] = []

    def join(states: list[SimState]) -> SimState:
        waiting.extend(states)
        return ts.concatenate_states(states)

    def materialize(*args: Any) -> SimState:
        waiting.append(_materialize(*args))
        return waiting[-1]

    called_on: set[str] = set()

    def called(_model: Any, args: tuple) -> None:
        called_on.add(args[0].device.type)

    monkeypatch.setattr(ts.runners, "concatenate_states", join)
    monkeypatch.setattr(ts.autobatching, "_materialize", materialize)
    with model.register_forward_pre_hook(called):
        *results, props = run()
    assert {part.device.type for part in waiting} == {"cpu"}
    assert len(waiting) > 6
    assert called_on == {device.type}
    single = ts.static(state.clone(), model)
    for system_props, ref, alone in zip(props, expected_props, single, strict=True):
        assert system_props.keys() == ref.keys() == alone.keys()
        for key, value in system_props.items():
            assert value.device == state.device
            for other in (ref[key], alone[key]):
                torch.testing.assert_close(value, other, rtol=0, atol=atol)
    for result, ref in zip(results, expected, strict=True):
        assert result.device == ref.device == state.device
        assert type(result) is type(ref)
        assert_same_states(result, ref, atol=atol)
