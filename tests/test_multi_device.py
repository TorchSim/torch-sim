"""Runners spreading autobatched work over replicas in processes of their own."""

import contextlib
import functools
import gc
import io
import math
import multiprocessing
import threading
import weakref
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DTYPE, SimulatedGpu
from torch_sim import _multi_device
from torch_sim.autobatching import _InFlightBatches, _materialize
from torch_sim.constraints import FixAtoms
from torch_sim.enhanced_sampling import (
    exchange_acceptance,
    parallel_tempering,
    replica_ladder,
)
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.process import ProcessModel, _modes, _Stopped, check_stop
from torch_sim.neighbors import torch_nl_linked_cell
from torch_sim.recording import every, frames, in_memory, per_system, to_file
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState, _draw
from torch_sim.trajectory import TorchSimTrajectory


N_DEVICES = 3
SPAWN = multiprocessing.get_context("spawn")


class ReplicaLJ(LennardJonesModel):
    """LJ replica that counts its calls, can fail on a given one, and waits for the
    other replicas in its first call after a barrier was shared with it.

    The barrier makes every replica draw work before any finishes, so a fast first
    replica can't drain the queue alone.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(
            sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, compute_stress=True, **kwargs
        )
        self.barrier: Any = None
        self.fail_on_call, self.n_calls, self.most_atoms = 0, 0, 0

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Count a call, wait for the other replicas or fail, then evaluate LJ."""
        self.n_calls += 1
        self.most_atoms = max(self.most_atoms, state.n_atoms)
        if self.barrier is not None:
            barrier, self.barrier = self.barrier, None
            barrier.wait()
        if self.n_calls == self.fail_on_call:
            raise RuntimeError("device failure")
        return super().forward(state, **kwargs)


def replica_on(device: str = "cpu", dtype: torch.dtype = DTYPE, **kwargs: Any) -> Any:
    """A ``ReplicaLJ`` to build in a model's process."""
    return ReplicaLJ(device=torch.device(device), dtype=dtype, **kwargs)


def configure(model: Any, attrs: dict[str, Any]) -> None:
    """Set attributes of the model in its process."""
    for name, value in attrs.items():
        setattr(model, name, value)


def attribute(model: Any, name: str) -> Any:
    """An attribute of the model in its process."""
    return getattr(model, name)


def counts(models: list[ProcessModel], name: str = "n_calls") -> list[Any]:
    """An attribute of each replica's model."""
    return [model.run_job(attribute, (name,)) for model in models]


def spawn(make_model: Callable[[], Any], n_replicas: int) -> list[ProcessModel]:
    """Replicas whose torch ops run on one thread, like the tests'."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return [ProcessModel(make_model) for _ in range(n_replicas)]
    finally:
        torch.set_num_threads(n_threads)


@pytest.fixture(scope="module")
def pool() -> Iterator[list[ProcessModel]]:
    """Four LJ replicas in processes of their own, shared by this module's tests."""
    models = spawn(replica_on, 4)
    yield models
    for model in models:
        model.close()


@pytest.fixture(scope="module")
def manager() -> Iterator[Any]:
    """Shares barriers with the replicas' processes."""
    with SPAWN.Manager() as shared:
        yield shared


@pytest.fixture
def share_barrier(manager: Any) -> Callable[..., list[ProcessModel]]:
    """Reset the replicas' counts and make them wait for each other in their next
    first call, failing on a given call if asked."""

    def share(models: list[ProcessModel], fail_on: int = 0) -> list[ProcessModel]:
        barrier = manager.Barrier(len(models), timeout=30)
        for idx, model in enumerate(models):
            fail_on_call = fail_on if idx == 1 else 0
            attrs = {"barrier": barrier, "n_calls": 0, "fail_on_call": fail_on_call}
            model.run_job(configure, (attrs,))
        return models

    return share


def reset(models: list[ProcessModel]) -> list[ProcessModel]:
    """Reset the replicas' call counts."""
    for model in models:
        attrs = {"n_calls": 0, "most_atoms": 0, "barrier": None, "fail_on_call": 0}
        model.run_job(configure, (attrs,))
    return models


@pytest.fixture(autouse=True)
def _one_intra_op_thread() -> Iterator[None]:
    """Run each torch op on one thread, so reductions don't depend on thread load."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n_threads)


def ar_state(repeats: list[tuple[int, int, int]], dtype: torch.dtype = DTYPE) -> SimState:
    """Rattled argon supercells, rattled more for later systems."""
    atoms = []
    for idx, repeat in enumerate(repeats):
        system = bulk("Ar", "fcc", a=5.26, cubic=True).repeat(repeat)
        system.rattle(0.02 * (1 + idx % 4), seed=idx)
        atoms.append(system)
    return ts.io.atoms_to_state(atoms, torch.device("cpu"), dtype)


def assert_same_files(filenames: list[Path], expected: list[Path], atol: float) -> None:
    """Each trajectory file holds the arrays and steps of its expected counterpart."""
    for filename, expected_name in zip(filenames, expected, strict=True):
        with (
            TorchSimTrajectory(filename) as traj,
            TorchSimTrajectory(expected_name) as ref,
        ):
            assert traj.array_registry.keys() == ref.array_registry.keys()
            for name in ref.array_registry:
                assert traj.get_steps(name).tolist() == ref.get_steps(name).tolist()
                torch.testing.assert_close(
                    torch.as_tensor(traj.get_array(name)),
                    torch.as_tensor(ref.get_array(name)),
                    rtol=0,
                    atol=atol,
                )


def assert_same_states(state: SimState, expected: SimState, atol: float) -> None:
    """Two states hold the same tensors, in the same system order."""
    for name in ("positions", "momenta", "cell", "energy", "forces", "stress"):
        if hasattr(expected, name):
            actual, ref = getattr(state, name), getattr(expected, name)
            torch.testing.assert_close(actual, ref, rtol=0, atol=atol, msg=name)


def replica_walker(state: SimState) -> torch.Tensor:
    """The walker in each replica of a ladder."""
    return state.replica_walker


def index_is_not_one(state: SimState, _last_energy: torch.Tensor) -> torch.Tensor:
    """Every system but the one with index 1 has converged."""
    return state.index != 1


def never_converged(state: SimState, _last_energy: torch.Tensor) -> torch.Tensor:
    """No system converges."""
    return torch.zeros(state.n_systems, dtype=torch.bool, device=state.device)


def small_converged(state: SimState, _last_energy: torch.Tensor) -> torch.Tensor:
    """Systems of up to eight atoms have converged."""
    return state.n_atoms_per_system <= 8


N_MD_SYSTEMS = 8
md_settings: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {  # init, step kwargs
    "nvt_langevin": ({}, {"gamma": torch.linspace(5, 20, N_MD_SYSTEMS)}),
    "npt_langevin": (
        {"cell_dof": "triclinic", "b_tau": torch.linspace(0.5, 1, N_MD_SYSTEMS)},
        {"external_pressure": torch.linspace(0, 1e-4, N_MD_SYSTEMS)},
    ),
}


@pytest.mark.parametrize("integrator", md_settings)
def test_integrate_matches_one_device(
    integrator: str, tmp_path: Path, pool: list[ProcessModel], share_barrier: Any
) -> None:
    """Langevin MD on three replicas equals one device, also when it resumes."""
    # several systems per batch, batched and seeded as on a single device
    state = ar_state([(3, 2, 1), (2, 2, 2), (3, 3, 1), (2, 2, 2)] * 2)
    n_systems = state.n_systems
    init_kwargs, step_kwargs = md_settings[integrator]
    kwargs: dict[str, Any] = {
        "integrator": ts.Integrator[integrator],
        "n_steps": 5,
        "temperature": torch.linspace(100, 400, n_systems),
        "timestep": torch.linspace(0.001, 0.004, n_systems),
        **step_kwargs,
    }
    replicas = pool[:N_DEVICES]
    results, filenames = [], []
    for name in ("one", "many"):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(n_systems)]
        schedules = frames(every=2), every(3, qty.kinetic_energy, include_final=False)
        md_state: SimState = state.clone()
        md_state.seed(0)
        for mode in ("w", "a"):
            model = replica_on() if name == "one" else share_barrier(replicas)
            md_state = ts.integrate(
                md_state,
                model,
                **kwargs,
                **(init_kwargs if mode == "w" else {}),  # a resumed state keeps them
                batching=ts.Batching(max_atoms=72),
                trajectory=to_file(files, *schedules, mode=mode),
            )
        results.append(md_state)
        filenames.append(files)
    assert all(n_calls > 1 for n_calls in counts(replicas))
    assert_same_states(results[1], results[0], atol=0)
    assert not torch.equal(results[0]._rng_streams[:, 1], torch.zeros(n_systems))
    assert torch.equal(results[1]._rng_streams, results[0]._rng_streams)
    assert_same_files(filenames[1], filenames[0], atol=0)
    with TorchSimTrajectory(filenames[1][0]) as traj:
        assert traj.get_steps("positions").tolist() == [0, 2, 4, 5, 6, 8, 10]


class CrampedReplica(ReplicaLJ):
    """LJ replica that runs out of memory above a load. By default it grows faster
    with a system's size than the cost the model reports for batching, and with a
    power of 0 it is the number of systems."""

    def __init__(self, capacity: float, power: float = 1.5) -> None:
        super().__init__(device=torch.device("cpu"), dtype=DTYPE)
        self.capacity, self.power, self.n_failed = capacity, power, 0

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Fail like a full GPU above the capacity."""
        if (state.n_atoms_per_system**self.power).sum() > self.capacity:
            self.n_failed += 1
            raise RuntimeError("CUDA error: out of memory")
        return super().forward(state, **kwargs)


# one and three devices that fit a large system each but not one with a small system
# beside it, and two that fit any one system
@pytest.mark.parametrize(("n_devices", "power"), [(1, 1.5), (3, 1.5), (2, 0)])
@pytest.mark.parametrize("runner", ["static", "npt_langevin", "optimize"])
def test_out_of_memory_model_calls_run_again_in_chunks(
    runner: str,
    n_devices: int,
    power: float,
    tmp_path: Path,
    pool: list[ProcessModel],
    share_barrier: Any,
) -> None:
    """Runs whose batches don't fit a device equal runs on roomy devices."""
    # a 32-atom system alone has a load of 181, batches of 72 atoms up to 385
    state = ar_state([(2, 2, 2), (1, 1, 1), (2, 2, 1), (2, 1, 1)] * 4)
    state.seed(0)
    n_steps = 12

    def run(models: Any, name: str) -> tuple[Any, list[Path]]:
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        batching = ts.Batching(max_atoms=72)
        if runner == "static":
            trajectory = to_file(files, every(1, qty.potential_energy, qty.max_force))
            result = ts.static(
                state.clone(), models, batching=batching, trajectory=trajectory
            )
            return result, files
        trajectory = to_file(files, frames(every=5))
        if runner == "optimize":
            result = ts.optimize(
                state.clone(),
                models,
                optimizer=ts.Optimizer.fire,
                cell_filter=ts.CellFilter.frechet,
                convergence_fn=ts.generate_force_convergence_fn(1e-3),
                batching=batching,
                trajectory=trajectory,
            )
            return result, files
        result = ts.integrate(
            state.clone(),
            models,
            integrator=ts.Integrator[runner],
            n_steps=n_steps,
            temperature=300,
            timestep=0.002,
            external_pressure=1e-4,
            batching=batching,
            trajectory=trajectory,
        )
        return result, files

    capacities = ((200, 195, 190) if power else (1, 1))[:n_devices]
    if n_devices == 1:
        expected, expected_files = run(replica_on(), "roomy")
        cramped: Any = CrampedReplica(capacities[0], power)
    else:
        expected, expected_files = run(share_barrier(pool[:n_devices]), "roomy")
        cramped = [
            ProcessModel(functools.partial(CrampedReplica, capacity, power))
            for capacity in capacities
        ]
        share_barrier(cramped)
    with pytest.warns(UserWarning, match="ran out of memory on cpu") as caught:
        result, files = run(cramped, "cramped")
    if runner == "static":
        for props, ref in zip(result, expected, strict=True):
            assert props.keys() == ref.keys()
            for key in ref:
                torch.testing.assert_close(props[key], ref[key], rtol=0, atol=1e-12)
    else:
        assert_same_states(result, expected, atol=1e-12)
    assert_same_files(files, expected_files, atol=1e-12)
    # A failed call is not repeated as it was. Each MD batch finds its own split,
    # static and optimize keep what a replica learned from its earlier batches. The
    # relaxation's batches change, and larger chunks it tries to save calls fail twice.
    in_this_process = isinstance(cramped, CrampedReplica)
    n_failed = [cramped.n_failed] if in_this_process else counts(cramped, "n_failed")
    assert all(n_failed), n_failed
    warned = [(str(entry.message).split(" model")[0], entry.filename) for entry in caught]
    assert warned == [(str(sum(n_failed)), __file__)]
    n_batches = len(ts.Batching(max_atoms=72).plan(state, cramped).batches)
    if n_devices == 1:  # several devices take their batches in any order
        assert n_failed == [{"static": 2, "npt_langevin": 5, "optimize": 3}[runner]]
    else:
        for model in cramped:
            model.close()
    # Each MD batch finds its split anew, and tries a larger chunk once it runs.
    most = 4 * n_batches if runner == "npt_langevin" else 4 * n_devices
    assert sum(n_failed) <= most < n_steps * n_batches, n_failed


def seed_then_init(state: SimState, model: Any, *, kT: torch.Tensor) -> Any:
    """Seed the state, then initialize NVT Langevin."""
    state.seed(7)
    return ts.nvt_langevin_init(state=state, model=model, kT=kT)


def test_several_devices_seed_an_unseeded_state(pool: list[ProcessModel]) -> None:
    """Replicas don't draw from torch's global generator, so the run seeds a copy of
    the state from it, while one device draws from the generator itself. Either way
    an unseeded state stays unseeded."""
    state = ar_state([(1, 1, 1)] * 4)
    replicas = pool[:N_DEVICES]
    kwargs: dict[str, Any] = {
        "integrator": ts.Integrator.nvt_langevin,
        "n_steps": 3,
        "temperature": 100,
        "timestep": 0.002,
    }
    runs = []
    for model in (replicas, replicas, replica_on()):
        torch.manual_seed(3)
        runs.append(ts.integrate(state, model, **kwargs))
    assert state._rng_streams is None
    assert [run._rng_streams for run in runs] == [None] * 3
    assert_same_states(runs[1], runs[0], atol=0)
    assert not torch.equal(runs[2].positions, runs[0].positions)
    # equal systems draw different noise, also when they run on different devices
    momenta = runs[0].momenta.view(4, -1)
    assert len(torch.unique(momenta, dim=0)) == 4
    # optimizers draw nothing, so they neither seed the state nor use the generator
    before = torch.get_rng_state()
    relaxed = ts.optimize(state, replicas, optimizer=ts.Optimizer.fire, max_steps=2)
    assert relaxed._rng_streams is None
    assert torch.equal(torch.get_rng_state(), before)
    # a pair of your own may draw, so optimize seeds a copy like integrate does
    kT = 100 * ts.units.MetalUnits.temperature
    pair = (
        functools.partial(ts.nvt_langevin_init, kT=kT),
        functools.partial(
            ts.nvt_langevin_step, dt=0.002 * ts.units.MetalUnits.time, kT=kT
        ),
    )
    stochastic = []
    for _ in range(2):
        torch.manual_seed(3)
        with pytest.warns(UserWarning, match="4 of 4 systems"):
            stochastic.append(
                ts.optimize(
                    state,
                    replicas,
                    optimizer=pair,
                    max_steps=2,
                    convergence_fn=never_converged,
                )
            )
    assert [run._rng_streams for run in stochastic] == [None] * 2
    assert_same_states(stochastic[1], stochastic[0], atol=0)
    assert len(torch.unique(stochastic[0].momenta.view(4, -1), dim=0)) == 4
    # a run on one device seeds nothing, so streams that an init of your own made stay
    seeding = (seed_then_init, ts.nvt_langevin_step)
    kept = ts.integrate(state.clone(), replica_on(), **{**kwargs, "integrator": seeding})
    assert kept._rng_streams is not None


def test_parallel_tempering_matches_one_device(
    pool: list[ProcessModel], share_barrier: Any
) -> None:
    """Ladders stay whole on their device, so exchanges and samples equal one device."""
    ladders, temperatures = replica_ladder(
        ar_state([(2, 2, 1), (3, 1, 1)] * 3), [20, 25, 31]
    )
    ladders.seed(0)
    walker = per_system(replica_walker, name="walker")
    replicas = pool[:N_DEVICES]
    results, samples = [], []
    for model in (replica_on(), share_barrier(replicas)):
        log = in_memory(every(1, walker, qty.potential_energy))
        results.append(
            ts.integrate(
                ladders.clone(),
                model,
                integrator=parallel_tempering(
                    ts.Integrator.nvt_langevin, exchange_interval=2
                ),
                n_steps=8,
                temperature=temperatures,
                timestep=0.002,
                batching=ts.Batching(max_atoms=50),
                trajectory=log,
            )
        )
        samples.append(log.results)
    assert all(n_calls > 1 for n_calls in counts(replicas))
    assert exchange_acceptance(results[0]).nansum() > 0
    assert_same_states(results[1], results[0], atol=0)
    for key, value in results[0].system_extras.items():
        torch.testing.assert_close(results[1].system_extras[key], value, rtol=0, atol=0)
    for series, expected in zip(*reversed(samples), strict=True):
        assert series.keys() == expected.keys() == {"walker", "potential_energy"}
        for name, (steps, values) in expected.items():
            assert series[name].steps.tolist() == steps.tolist() == list(range(9))
            assert torch.equal(series[name].values, values)


def test_static_matches_one_device(
    tmp_path: Path, pool: list[ProcessModel], share_barrier: Any
) -> None:
    """Static properties and files on three replicas equal one device, in order."""
    state = ar_state([(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)] * 3)
    replicas = pool[:N_DEVICES]
    results, filenames = [], []
    for model, name in ((replica_on(), "one"), (share_barrier(replicas), "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        results.append(
            ts.static(
                state.clone(),
                model,
                batching=ts.Batching(max_atoms=40),
                trajectory=to_file(files, every(1, qty.potential_energy, qty.max_force)),
            )
        )
        filenames.append(files)
    assert all(n_calls >= 1 for n_calls in counts(replicas))
    for props, expected in zip(*reversed(results), strict=True):
        assert props.keys() == expected.keys()
        for key in expected:
            torch.testing.assert_close(props[key], expected[key], rtol=0, atol=0)
    assert_same_files(filenames[1], filenames[0], atol=0)


def test_optimize_matches_one_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pool: list[ProcessModel],
    share_barrier: Any,
) -> None:
    """FIRE with a cell filter and a shared queue of systems equals one device."""
    state = ar_state([(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)] * 3)
    # the largest, most rattled systems first, so later ones retire before them
    state = state[list(reversed(range(state.n_systems)))]
    observed = []
    restore = _InFlightBatches.restore_original_order

    def capture(runtime: _InFlightBatches, completed: list[SimState]) -> list[SimState]:
        observed.append(runtime)
        return restore(runtime, completed)

    monkeypatch.setattr(_InFlightBatches, "restore_original_order", capture)
    max_step = torch.linspace(0.05, 0.2, state.n_systems)
    replicas = pool[:N_DEVICES]
    results, filenames = [], []
    for model, name in ((replica_on(), "one"), (share_barrier(replicas), "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        results.append(
            ts.optimize(
                state.clone(),
                model,
                optimizer=ts.Optimizer.fire,
                cell_filter=ts.CellFilter.frechet,
                max_step=max_step,
                convergence_fn=ts.generate_force_convergence_fn(1e-3),
                batching=ts.Batching(max_atoms=60),
                trajectory=to_file(files, frames(every=5)),
            )
        )
        filenames.append(files)
    assert sorted(observed[-1].retired_idx) == list(range(state.n_groups))
    # each replica initialized one of three batches, then stepped in-flight batches
    assert all(n_calls > 2 for n_calls in counts(replicas))
    assert_same_states(results[1], results[0], atol=1e-12)
    assert_same_files(filenames[1], filenames[0], atol=1e-12)
    # a single system leaves the other replicas without a batch
    with pytest.warns(UserWarning, match="1 of 1"):
        single = ts.optimize(
            state[:1],
            reset(replicas),
            optimizer=ts.Optimizer.fire,
            max_steps=2,
            convergence_fn=never_converged,
        )
    assert single.n_systems == 1
    assert counts(replicas)[1:] == [0, 0]


@pytest.mark.parametrize("n_devices", [1, 2])
def test_convergence_interval_survives_short_swaps(
    n_devices: int, pool: list[ProcessModel]
) -> None:
    """One system hitting max_steps cannot trigger an early check for its neighbor."""
    state = ar_state([(1, 1, 1)] * 6)
    state.system_extras["index"] = torch.arange(6)
    log = in_memory(every(1, qty.potential_energy))
    with pytest.warns(UserWarning, match="1 of 6"):
        ts.optimize(
            state,
            pool[:n_devices] if n_devices > 1 else replica_on(),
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
    state, model = ar_state([(2, 1, 1)]), replica_on()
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


def test_optimize_resumes_like_one_device(
    tmp_path: Path, pool: list[ProcessModel]
) -> None:
    """Stopping at max_steps and continuing on the same files equals one device."""
    state = ar_state([(2, 2, 1), (2, 1, 1), (2, 2, 2)] * 2)
    replicas = reset(pool[:N_DEVICES])
    results, filenames = [], []
    for model, name in ((replica_on(), "one"), (replicas, "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        opt_state: SimState = state.clone()
        for mode, max_steps in (("w", 5), ("a", 10)):
            with pytest.warns(UserWarning, match=rf"6 of 6 systems .* \({max_steps}\)"):
                opt_state = ts.optimize(
                    opt_state,
                    model,
                    optimizer=ts.Optimizer.fire,
                    max_steps=max_steps,
                    convergence_fn=ts.generate_force_convergence_fn(1e-12),
                    batching=ts.Batching(max_atoms=1000),
                    trajectory=to_file(files, frames(every=2), mode=mode),
                )
        results.append(opt_state)
        filenames.append(files)
    # Each replica initializes its groups, takes 5 steps, reads the resumed state's
    # energies and forces again and takes 5 more.
    assert counts(replicas) == [12, 12, 12]
    assert_same_states(results[1], results[0], atol=1e-12)
    assert_same_files(filenames[1], filenames[0], atol=1e-12)
    with TorchSimTrajectory(filenames[1][0]) as traj:
        assert traj.get_steps("positions").tolist() == [0, 2, 4, 5, 6, 8, 10]


def run_with_timeout(run: Callable[[], object], timeout: float = 120) -> BaseException:
    """Run ``run`` in a thread, failing the test if it hangs, and return its error."""
    errors: list[BaseException] = []

    def target() -> None:
        try:
            run()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "the run hung after a device failed"
    assert errors, "the run didn't raise the device failure"
    return errors[0]


@pytest.mark.parametrize("runner", ["integrate", "optimize", "static"])
def test_device_failure_surfaces(
    runner: str, tmp_path: Path, pool: list[ProcessModel], share_barrier: Any
) -> None:
    """A replica's error reaches the caller, the others stop, all files are closed and
    every replica serves the next run."""
    # Three batches of two leave optimizer groups pending, which every swap asks for.
    # Static has no step to stop at, so it gets far more batches than it can run
    # before the stop reaches it.
    state = ar_state([(2, 2, 1)] * (240 if runner == "static" else 9))
    replicas = share_barrier(pool[:N_DEVICES], fail_on=1 if runner == "static" else 20)
    n_steps = 5000  # far more than the others take before the stop reaches them
    runs: dict[str, Callable[..., object]] = {
        "integrate": functools.partial(
            ts.integrate,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=n_steps,
            temperature=300,
            timestep=0.002,
            batching=ts.Batching(max_atoms=32),
        ),
        "optimize": functools.partial(
            ts.optimize,
            optimizer=ts.Optimizer.fire,
            max_steps=n_steps,
            convergence_fn=never_converged,
            batching=ts.Batching(max_atoms=32),
        ),
        "static": functools.partial(ts.static, batching=ts.Batching(max_atoms=16)),
    }
    files = [tmp_path / f"{idx}.h5" for idx in range(state.n_systems)]
    plan = to_file(files, frames(every=1))
    error = run_with_timeout(lambda: runs[runner](state, replicas, trajectory=plan))
    assert isinstance(error, RuntimeError)
    assert str(error) == "device failure"
    # the others stopped long before running out of steps or batches
    n_calls = counts(replicas)
    most = state.n_systems // 2 if runner == "static" else n_steps
    assert sum(n_calls) < most, n_calls
    with plan.open():  # HDF5 refuses to truncate a file that is still open
        pass
    # with steps of its own, which a stop left over from the failed run would end
    again = runs["integrate"](state[:3], reset(replicas), n_steps=2)
    assert again.n_systems == 3


def fail_first_or_later(_model: Any, _record: None, role: str) -> None:
    """Fail at once as "first", or as "later" once the caller stops the job."""
    if role == "first":
        raise ValueError("first")
    try:
        while True:
            check_stop()
    except _Stopped:
        raise RuntimeError("later") from None


def test_first_failure_is_raised_with_later_ones_as_notes(
    pool: list[ProcessModel],
) -> None:
    """The failure that stopped the others is raised, whichever replica it came from."""
    args = [("later",), ("first",)]
    with pytest.raises(ValueError, match="first") as error:
        _multi_device._run_jobs(pool[:2], fail_first_or_later, args, [{}, {}], None)
    assert error.value.__notes__[-1] == (
        "Another device also failed: RuntimeError('later')"
    )
    assert len(ts.static(ar_state([(1, 1, 1)] * 2), reset(pool[:2]))) == 2  # usable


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


@pytest.fixture(scope="module")
def reusing() -> Iterator[list[ProcessModel]]:
    """Two replicas that return the same buffer from every call."""
    models = spawn(Reusing, 2)
    yield models
    for model in models:
        model.close()


@pytest.mark.parametrize("n_devices", [1, 2])
@pytest.mark.parametrize("runner", ["static", "integrate", "optimize"])
def test_reused_output_buffers(
    n_devices: int, runner: str, reusing: list[ProcessModel]
) -> None:
    """Later model calls must not overwrite the predictions of earlier batches."""
    model: Any = reusing if n_devices > 1 else Reusing()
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


class CallersStream(io.StringIO):
    """A stream that stays in the caller's process, as a terminal's does."""

    def __reduce__(self) -> Any:
        raise TypeError("a stream of the caller's process doesn't pickle")


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@pytest.mark.parametrize("runner", ["integrate", "optimize", "static"])
@pytest.mark.parametrize("n_devices", [1, 2])
def test_multi_device_progress(
    n_devices: int, runner: str, pool: list[ProcessModel]
) -> None:
    """The caller's bar counts every system, and no replica draws a bar per batch."""
    stream = CallersStream()
    models: Any = reset(pool[:n_devices]) if n_devices > 1 else reset(pool[:1])[0]
    settings: dict[str, Any] = {
        "batching": ts.Batching(max_atoms=4),
        "pbar": {"disable": False, "file": stream},
    }
    state = ar_state([(1, 1, 1)] * 4)
    if runner == "integrate":
        nve = ts.Integrator.nve
        ts.integrate(
            state,
            models,
            integrator=nve,
            n_steps=1,
            temperature=0,
            timestep=0.001,
            **settings,
        )
    elif runner == "optimize":
        ts.optimize(state, models, optimizer=ts.Optimizer.fire, max_steps=1, **settings)
    else:
        ts.static(state, models, **settings)
    assert "Batch systems" not in stream.getvalue()
    assert "4/4" in stream.getvalue()


def modes_in_process(model: Any, _record: None) -> tuple:
    """The grad, inference and autocast modes a job runs in."""
    return _modes(model.device)


@pytest.mark.parametrize(
    "mode",
    [torch.no_grad, torch.inference_mode, functools.partial(torch.autocast, "cpu")],
)
def test_jobs_run_in_the_callers_modes(
    mode: Callable[[], Any], pool: list[ProcessModel]
) -> None:
    """Replicas' processes run in the caller's grad, inference and autocast modes,
    which the threads that serve them don't inherit."""
    with mode():
        expected = _modes(torch.device("cpu"))
        results = _multi_device._run_jobs(
            pool[:2], modes_in_process, [()] * 2, [{}, {}], None
        )
    assert results == [expected] * 2


def lj(**kwargs: Any) -> LennardJonesModel:
    """An LJ model on the CPU."""
    return LennardJonesModel(sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, **kwargs)


def lj_on(device: str) -> LennardJonesModel:
    """An LJ model claiming to run on ``device``, without allocating there."""
    model = lj()
    model._device = torch.device(device)
    return model


replica_cases: dict[str, tuple[type[Exception] | None, str]] = {
    "cpu_twice": (None, ""),
    "empty": (TypeError, "non-empty sequence"),
    "in_this_process": (TypeError, "must each be a ProcessModel"),
    "same_object": (ValueError, "its own model object"),
    "dtype": (ValueError, "share their dtype"),
    "same_gpu": (ValueError, "one replica only"),
}


@pytest.mark.parametrize(
    ("case", "error", "match"), [(k, *v) for k, v in replica_cases.items()]
)
def test_as_replicas_checks_replicas(
    case: str, error: type[Exception] | None, match: str, pool: list[ProcessModel]
) -> None:
    """Replicas must be distinct models in processes of their own, with the same
    settings, one per accelerator."""
    makers = {
        "dtype": [lj, functools.partial(lj, dtype=torch.float32)],
        "same_gpu": [functools.partial(lj_on, "cuda:0")] * 2,
    }
    spawned = [ProcessModel(make) for make in makers.get(case, [])]
    models = {
        "cpu_twice": pool[:2],
        "empty": [],
        "in_this_process": [lj(), lj()],
        "same_object": [pool[0], pool[0]],
        "dtype": spawned,
        "same_gpu": spawned,
    }[case]
    try:
        if error is None:
            assert _multi_device.as_replicas(models) == models
            return
        with pytest.raises(error, match=match):
            _multi_device.as_replicas(models)
        with pytest.raises(error, match=match):
            ts.Batching().plan(ar_state([(1, 1, 1)]), models)
    finally:
        for model in spawned:
            model.close()


@pytest.mark.parametrize("runner", ["integrate", "optimize", "static"])
def test_runners_reject_unsupported_multi_device_setups(
    runner: str, pool: list[ProcessModel]
) -> None:
    """Runs that need a fixed batch or stateful quantities are rejected."""
    state = ar_state([(1, 1, 1)] * 2)
    replicas = pool[:2]
    runs: dict[str, Callable[..., object]] = {
        "integrate": functools.partial(
            ts.integrate,
            integrator=ts.Integrator.nve,
            n_steps=1,
            temperature=300,
            timestep=0.002,
        ),
        "optimize": functools.partial(ts.optimize, optimizer=ts.Optimizer.fire),
        "static": ts.static,
    }
    run = runs[runner]
    batcher = ts.Batching(max_atoms=8)
    with pytest.raises(ValueError, match="need batching"):
        run(state, replicas, batching=None)
    stateful = per_system(lambda state: state.energy, name="sum", stateful=True)
    with pytest.raises(ValueError, match=r"(?i)stateful quantities"):
        run(
            state,
            replicas,
            batching=batcher,
            trajectory=in_memory(every(1, stateful)),
        )
    if runner == "integrate":
        with pytest.raises(ValueError, match=r"stop_when requires .* a single model"):
            run(state, replicas, batching=batcher, stop_when=lambda _state: True)


def test_npt_constraint_warning_names_the_caller_of_integrate(
    pool: list[ProcessModel],
) -> None:
    """The NPT constraint warning points at the caller of ts.integrate, also when it
    was raised in a replica's process."""
    state = ar_state([(1, 1, 1)] * 2)
    state.constraints = [FixAtoms(atom_idx=torch.tensor([0]))]
    batching = ts.Batching(limit=1000000000.0)
    cases = (
        (lj(compute_stress=True), None),
        (lj(compute_stress=True), batching),
        (reset(pool[:2]), batching),
    )
    for model, autobatcher in cases:
        with pytest.warns(UserWarning, match="Constraints are present") as caught:
            ts.integrate(
                state,
                model,
                integrator=ts.Integrator.npt_langevin,
                n_steps=0,
                temperature=300,
                timestep=0.002,
                external_pressure=0.0,
                batching=autobatcher,
            )
        assert {warning.filename for warning in caught} == {__file__}


def test_single_model_needs_no_model_interface() -> None:
    """A single model that only duck-types ModelInterface runs, e.g. a wrapper."""
    model, state = lj(), ar_state([(1, 1, 1)] * 2)

    class Wrapper:  # the least a runner reads
        device, dtype = model.device, model.dtype
        compute_forces, compute_stress = True, False

        def __call__(self, state: SimState) -> dict[str, torch.Tensor]:
            return model(state)

    wrapped: Any = Wrapper()
    expected = ts.static(state, model)
    for props, ref in zip(ts.static(state, wrapped), expected, strict=True):
        assert torch.equal(props["potential_energy"], ref["potential_energy"])


def test_sweep_runs_on_the_gpu_with_least_free_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memory limit is looked for on the fullest GPU."""
    free = {torch.device("cuda", 0): 30, torch.device("cuda", 1): 10}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free[device], 40))
    models = [lj_on("cuda:0"), lj_on("cuda:1")]
    assert ts.autobatching._fullest(models) is models[1]


def test_to_device_moves_only_what_is_elsewhere() -> None:
    """Nested states and tensors move, and those already there pass through uncopied."""
    tensor, state = torch.ones(2), ar_state([(1, 1, 1)])
    value = {"tensors": [tensor], "pair": (state, "label"), "n_steps": 2}
    same = _multi_device.to_device(value, torch.device("cpu"))
    assert same["tensors"][0] is tensor
    assert same["pair"][0] is state
    moved = _multi_device.to_device(
        {"tensors": [tensor], "n": (2, "a")}, torch.device("meta")
    )
    assert moved["tensors"][0].is_meta
    assert moved["n"] == (2, "a")
    assert tensor.device.type == "cpu"
    # a callback's list stays the caller's own
    log: list[int] = []
    moved = _multi_device.to_device({"log": log, "x": tensor}, torch.device("meta"))
    assert moved["log"] is log
    assert moved["x"].is_meta


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_moved_state_continues_random_stream() -> None:
    """A state moved to another GPU draws the noise it would draw on the first."""
    state = ar_state([(1, 1, 1)]).to(torch.device("cuda", 0))
    state.seed(27)
    _draw(state, state.positions.shape)
    moved = state.to(torch.device("cuda", 1))
    assert torch.equal(
        _draw(moved, moved.positions.shape).cpu(),
        _draw(state, state.positions.shape).cpu(),
    )


def gpus() -> list[str]:
    """The GPUs of this machine."""
    return [f"cuda:{idx}" for idx in range(torch.cuda.device_count())]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("nearly_full", [False, True], ids=["idle", "nearly_full"])
def test_probed_budget_on_gpus_matches_one_gpu(
    *, dtype: torch.dtype, nearly_full: bool
) -> None:
    """With the budget probed on real GPUs, the last of them nearly full or not, seeded
    runs on all GPUs match one GPU, and the caller holds no more memory after a second
    round."""
    devices = gpus()
    replicas = [
        ProcessModel(functools.partial(replica_on, device, dtype)) for device in devices
    ]
    sizes = [(3, 2, 1), (2, 2, 2), (1, 1, 1), (3, 3, 2), (2, 1, 1), (4, 2, 2)]
    if nearly_full:  # about 200 MB per GPU, of which the last has 128 MB left
        sizes = [(2 * nx, 2 * ny, 2 * nz) for nx, ny, nz in sizes] * 5 * len(devices)
    state = ar_state(sizes * 2, dtype=dtype)
    state.seed(0)
    # two float32 runs on one GPU already differ by 2e-4 eV for 576 atoms (nearly_full)
    atol = 1e-10 if dtype == torch.float64 else 1e-3 if nearly_full else 1e-4

    def run(model: Any, batching: ts.Batching) -> tuple[Any, ...]:
        md = ts.integrate(
            state.clone(),
            model,
            integrator=ts.Integrator.npt_langevin,
            n_steps=5,
            temperature=100,
            timestep=0.002,
            external_pressure=1e-4,
            batching=batching,
        )
        with pytest.warns(UserWarning, match="maximum number of steps"):
            relaxed = ts.optimize(
                state.clone(),
                model,
                optimizer=ts.Optimizer.fire,
                cell_filter="frechet",
                convergence_fn=ts.generate_force_convergence_fn(force_tol=0),
                max_steps=12,
                batching=batching,
            )
        return md, relaxed, ts.static(state.clone(), model, batching=batching)

    one, many = ts.Batching(), ts.Batching()
    expected = run(replica_on(devices[0], dtype), one)
    hog = None
    if nearly_full:
        run(replicas, ts.Batching())  # loads the CUDA libraries, which take memory too
        free, _total = torch.cuda.mem_get_info(devices[-1])
        hog = torch.empty(free - 128 * 2**20, dtype=torch.uint8, device=devices[-1])
    allocated = []
    for _round in range(2):
        md, relaxed, props = run(replicas, many)
        assert all(counts(replicas))
        assert_same_states(md, expected[0], atol=atol)
        assert_same_states(relaxed, expected[1], atol=atol)
        for sys_props, ref in zip(props, expected[2], strict=True):
            for key in ref:
                torch.testing.assert_close(sys_props[key], ref[key], rtol=0, atol=atol)
        del md, relaxed, props, sys_props
        gc.collect()
        allocated.append([torch.cuda.memory_allocated(device) for device in devices])
    assert allocated[1] == allocated[0]
    if nearly_full:  # the sweep ran on the GPU with the least free memory
        swept = [
            replica
            for replica in replicas
            if any(probe.capacity < math.inf for probe in many._probes[replica].values())
        ]
        assert swept == [replicas[-1]]
    del hog
    torch.cuda.empty_cache()  # or the GPU stays nearly full for later tests
    for replica in replicas:
        replica.close()


def peak_memory(model: Any) -> tuple[int, int]:
    """The peak memory the model's process allocated on its GPU, and what it holds
    once its cache is emptied."""
    device = model.device
    torch.cuda.empty_cache()
    return torch.cuda.max_memory_allocated(device), torch.cuda.memory_reserved(device)


def cap_memory(model: Any, cap: float | None) -> None:
    """Cap the memory of the model's process on its GPU, or lift the cap."""
    device = model.device
    total = torch.cuda.mem_get_info(device)[1]
    torch.cuda.set_per_process_memory_fraction(
        1.0 if cap is None else cap / total, device
    )
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("n_devices", [1, 2])
def test_gpu_out_of_memory_runs_again_in_chunks(n_devices: int) -> None:
    """Batches above a GPU memory cap fail for real and match uncapped ones, also on
    every GPU at once."""
    devices = gpus()[:n_devices]
    if len(devices) < n_devices:
        pytest.skip("needs two GPUs")
    make = functools.partial(lj, dtype=DTYPE, compute_stress=True)
    replicas = [
        ProcessModel(functools.partial(make, device=torch.device(device)))
        for device in devices
    ]
    state = ar_state([(5, 5, 5)] * 48)
    state.seed(0)

    def run() -> tuple[SimState, SimState, list[dict[str, torch.Tensor]]]:
        batching = ts.Batching(max_atoms=state.n_atoms)
        md = ts.integrate(
            state.clone(),
            replicas,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=5,
            temperature=80,
            timestep=0.002,
            batching=batching,
        )
        with pytest.warns(UserWarning, match="maximum number of steps"):
            relaxed = ts.optimize(
                state.clone(),
                replicas,
                optimizer=ts.Optimizer.fire,
                cell_filter="frechet",
                convergence_fn=ts.generate_force_convergence_fn(force_tol=0),
                max_steps=6,
                batching=batching,
            )
        return md, relaxed, ts.static(state.clone(), replicas, batching=batching)

    expected = run()
    for replica in replicas:
        # room for a third of what its largest batch takes, so halves fail too
        peak, reserved = replica.run_job(peak_memory, ())
        replica.run_job(cap_memory, (reserved + peak / 3,))
    with pytest.warns(UserWarning, match="ran out of memory on cuda") as caught:
        md, relaxed, props = run()
    # every runner failed and said so: MD, optimize after its step warning, static
    assert sum("ran out of memory" in str(warning.message) for warning in caught) == 3
    assert_same_states(md, expected[0], atol=1e-10)
    assert_same_states(relaxed, expected[1], atol=1e-10)
    for sys_props, ref in zip(props, expected[2], strict=True):
        for key in ref:
            torch.testing.assert_close(sys_props[key], ref[key], rtol=0, atol=1e-10)
    for replica in replicas:
        replica.close()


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
    model = lj(device=device, dtype=dtype, neighbor_list_fn=torch_nl_linked_cell)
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


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="needs a GPU or MPS",
)
def test_replica_lets_go_of_a_result_before_the_next_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The result that a replica's process sends with its next request is on the CPU."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "mps")
    model = lj_on(str(device))
    batches = [(idx, ar_state([(1, 1, 1)], dtype=torch.float32), [idx]) for idx in "abc"]
    on_device: list[weakref.ref] = []

    def ask(_name: str, done: tuple | None) -> tuple | None:
        assert done is None or done[2].device.type == "cpu"
        return batches.pop(0) if batches else None

    def run_batch(_model: Any, batch: SimState, *_args: Any) -> SimState:
        assert batch.device.type == device.type
        assert not any(ref() for ref in on_device)
        result = batch.clone()
        on_device.append(weakref.ref(result))
        return result

    monkeypatch.setattr(_multi_device, "ask", ask)
    _multi_device._serve_batches(model, None, run_batch)
    assert len(on_device) == 3


def check_slices(sliced_from: list[SimState], name: str) -> None:
    """Replicas in processes of their own get every batch from one copy on the CPU."""
    if name == "many":
        assert len({id(source) for source in sliced_from}) == 1
        assert sliced_from[0].device.type == "cpu"
    sliced_from.clear()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_runners_on_real_devices_match_one_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manager: Any
) -> None:
    """Batches, settings and random streams reach the right one of two real GPUs,
    sliced on the CPU, not on the GPU holding the input."""
    state = ar_state([(3, 2, 1), (2, 2, 2), (3, 3, 1), (2, 2, 2)])
    state.seed(0)  # one device and several draw the same noise only from streams
    devices = gpus()[:2]
    replicas = [
        ProcessModel(
            functools.partial(replica_on, device, neighbor_list_fn=torch_nl_linked_cell)
        )
        for device in devices
    ]
    reference = replica_on(devices[0], neighbor_list_fn=torch_nl_linked_cell)
    primary = torch.device(devices[0])
    n_systems = state.n_systems
    batcher = ts.Batching(max_atoms=36)

    def prepare(model: Any) -> Any:
        if model is reference:
            return model
        barrier = manager.Barrier(len(model), timeout=30)
        for replica in model:
            replica.run_job(configure, ({"barrier": barrier, "n_calls": 0},))
        return model

    sliced_from: list[SimState] = []
    materialize = ts.autobatching._materialize

    def record_slice(source: SimState, *args: Any) -> SimState:
        sliced_from.append(source)
        return materialize(source, *args)

    monkeypatch.setattr(ts.autobatching, "_materialize", record_slice)
    for model, name in ((reference, "one"), (replicas, "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(n_systems)]
        md = ts.integrate(
            state.clone(),
            prepare(model),
            integrator=ts.Integrator.nvt_langevin,
            temperature=torch.linspace(100, 400, n_systems),
            gamma=torch.linspace(5, 20, n_systems),
            n_steps=6,
            timestep=torch.linspace(0.001, 0.004, n_systems),
            batching=batcher,
            trajectory=to_file(files, frames(every=2, velocities=True)),
        )
        check_slices(sliced_from, name)
        # its step adds the per-system pressure to the stress on the batch's device
        npt = ts.integrate(
            state.clone(),
            prepare(model),
            integrator=ts.Integrator.npt_langevin,
            n_steps=3,
            temperature=torch.linspace(100, 400, n_systems),
            timestep=0.002,
            external_pressure=torch.linspace(0, 1e-4, n_systems),
            batching=batcher,
        )
        check_slices(sliced_from, name)
        relaxed = ts.optimize(
            state.clone(),
            prepare(model),
            optimizer=ts.Optimizer.fire,
            max_step=torch.linspace(0.05, 0.2, n_systems),
            batching=batcher,
        )
        check_slices(sliced_from, name)
        assert name == "one" or all(n_calls > 1 for n_calls in counts(replicas))
        props = ts.static(state.clone(), prepare(model), batching=batcher)
        check_slices(sliced_from, name)
        if name == "one":
            expected = md, relaxed, props, files, npt
            continue
        assert md.device == relaxed.device == props[0]["potential_energy"].device
        assert md.device == npt.device == primary
        assert all(counts(replicas))
        assert_same_states(npt, expected[4], atol=1e-10)
        assert_same_states(md, expected[0], atol=1e-10)
        assert_same_states(relaxed, expected[1], atol=1e-10)
        for sys_props, ref in zip(props, expected[2], strict=True):
            for key in ref:
                torch.testing.assert_close(sys_props[key], ref[key], rtol=0, atol=1e-10)
        assert_same_files(files, expected[3], atol=1e-10)
    for replica in replicas:
        replica.close()


@pytest.mark.parametrize("n_systems", [8, 32])
@pytest.mark.parametrize("runner", ["integrate", "static", "optimize"])
def test_auto_balances_when_all_groups_fit(
    runner: str, n_systems: int, pool: list[ProcessModel], share_barrier: Any
) -> None:
    """All four replicas get one batch even if one could take the full input."""
    state = ar_state([(1, 1, 1)] * n_systems)
    replicas = share_barrier(pool)
    if runner == "static":
        assert len(ts.static(state, replicas)) == n_systems
    elif runner == "integrate":
        ts.integrate(
            state,
            replicas,
            integrator=ts.Integrator.nve,
            n_steps=0,
            temperature=0,
            timestep=0.001,
        )
    else:
        with pytest.warns(UserWarning, match=f"{n_systems} of {n_systems}"):
            ts.optimize(state, replicas, optimizer=ts.Optimizer.fire, max_steps=0)
    assert counts(replicas) == [1] * 4


@pytest.mark.parametrize(
    ("costs", "n_replicas", "limit", "expected"),
    [
        # packing to capacity: batches of 10, 10 and 5
        ([6, 5, 4, 3, 2, 2, 2, 1], 2, 10, [6, 6, 6, 7]),
        ([1] * 10, 2, 3, [2, 2, 3, 3]),  # contiguous, not 3, 3, 3 and 1
        ([9, 8, 7, 6, 5, 4, 3, 3, 2, 2, 1, 1, 1], 3, 12, [8, 8, 9, 9, 9, 9]),
    ],
)
def test_batches_come_in_rounds_of_equal_work(
    costs: list[int],
    n_replicas: int,
    limit: int,
    expected: list[int],
    pool: list[ProcessModel],
) -> None:
    """Each replica gets as many batches of about equal work, so none idles at the end."""
    state = ar_state([(1, 1, 1)] * len(costs))
    policy = ts.Batching(metric=lambda _: costs, limit=limit)
    plan = policy.plan(state, pool[:n_replicas])
    assert sorted(sum(costs[idx] for idx in batch) for batch in plan.batches) == expected
    if len(set(costs)) == 1:
        assert [idx for batch in plan.batches for idx in batch] == list(range(len(costs)))


@pytest.mark.parametrize(
    "integrator",
    [ts.Integrator.nvt_langevin, ts.Integrator.nvt_vrescale, ts.Integrator.npt_langevin],
)
def test_system_streams_survive_repacking(
    integrator: ts.Integrator, tmp_path: Path, pool: list[ProcessModel]
) -> None:
    """Checkpointing and repacking unequal systems preserve the next random draws."""
    models = pool[:2]
    state = ar_state([(2, 1, 1), (1, 1, 1), (2, 2, 1), (1, 1, 1)])
    state.seed(71)
    settings: dict[str, Any] = {
        "integrator": integrator,
        "temperature": 80,
        "timestep": 0.001,
    }
    if integrator == ts.Integrator.npt_langevin:
        settings.update(external_pressure=0.0, cell_dof="triclinic")
    reference = ts.integrate(state.clone(), replica_on(), n_steps=4, **settings)
    plan = ts.Batching(max_atoms=20).plan(state, models, batches=[[2, 3], [1, 0]])
    first = ts.integrate(state.clone(), models, n_steps=2, batching=plan, **settings)
    path = tmp_path / "restart.pt"
    torch.save(first, path)
    resumed = torch.load(path, weights_only=False)
    settings.pop("cell_dof", None)  # stored on the resumed NPT state
    result = ts.integrate(
        resumed, models, n_steps=2, batching=ts.Batching(max_atoms=16), **settings
    )
    assert torch.equal(reference._rng_streams, result._rng_streams)
    # Double precision small-system reductions can change order across batch shapes.
    for attr in ("positions", "momenta", "cell", "energy", "forces"):
        torch.testing.assert_close(
            getattr(result, attr), getattr(reference, attr), rtol=0, atol=1e-12
        )


def test_reusable_plan_checks_layout_and_costs(pool: list[ProcessModel]) -> None:
    """Validate costs, limit and group coverage on every bind without caching state."""
    state = ar_state([(1, 1, 1)] * 5)
    state.group_idx = torch.tensor([0, 0, 1, 2, 2])
    replicas = pool[:2]
    costs = [2.0, 1.0, 2.0]
    policy = ts.Batching(metric=lambda _: costs, limit=3)
    plan = policy.plan(state, replicas, batches=[[2, 1], [0]])
    for _ in range(2):
        actual = ts.static(state, replicas, batching=plan)
        expected = ts.static(state, replica_on())
        for computed, reference in zip(actual, expected, strict=True):
            assert torch.equal(computed["forces"], reference["forces"])
        state.positions[0, 0] += 0.02
    with pytest.raises(ValueError, match="duplicate"):
        policy.plan(state, replicas, batches=[[0], [0, 1, 2]])
    with pytest.raises(ValueError, match="every group"):
        policy.plan(state, replicas, batches=[[0], [1]])
    with pytest.raises(ValueError, match="layout"):
        ts.static(state[:3], replicas, batching=plan)
    with pytest.raises(ValueError, match="finite and positive"):
        ts.static(state, replicas, batching=replace(plan, limit=float("nan")))
    costs[1] = 2.0
    with pytest.raises(ValueError, match="exceeds"):
        ts.static(state, replicas, batching=plan)
    for invalid_cost in [-1, float("nan"), float("inf")]:
        costs[1] = invalid_cost
        with pytest.raises(ValueError, match="nonnegative"):
            policy.plan(state, replicas)


@pytest.mark.parametrize(
    ("costs", "limit"),
    [([1, 0, 0, 0], 3), ([0, 0, 0, 0], 3), ([1] * 7, 3), ([0] * 125, 12)],
)
def test_use_all_workers_when_costs_vary(
    costs: list[int], limit: int, pool: list[ProcessModel]
) -> None:
    """Keep enough work for four replicas even with indivisible or free groups."""
    state = ar_state([(1, 1, 1)] * len(costs))
    policy = ts.Batching(metric=lambda _: costs, limit=limit)
    plan = policy.plan(state, pool)
    assert len(plan.batches) == 4
    if not any(costs):
        sizes = list(map(len, plan.batches))
        assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize(("workers", "probe_size"), [(2, 9), (4, 5)])
def test_auto_probes_one_balanced_batch(
    simulated_gpu: SimulatedGpu, workers: int, probe_size: int
) -> None:
    """One padded probe per worker suffices when equal groups fit in one pass."""
    state = ar_state([(1, 1, 1)] * 16)
    state.seed(0)  # the probe's copies of a group need streams of their own
    # probed in this process, as it is in a model's own
    policy, models = ts.Batching(), [lj()] * workers
    plan, _ = policy._plan(state, models)
    assert simulated_gpu.tried == [4 * probe_size] * workers
    assert [len(batch) for batch in plan.batches] == [16 // workers] * workers
    # a size that fits is no capacity: larger systems are probed anew, but only once
    larger = ar_state([(2, 1, 1)] * 16)
    larger.seed(0)
    for _ in range(2):
        plan, _ = policy._plan(larger, models)
        assert simulated_gpu.tried[workers:] == [8 * probe_size] * workers
        assert [len(batch) for batch in plan.batches] == [16 // workers] * workers


def test_probe_target_is_soft(
    monkeypatch: pytest.MonkeyPatch, simulated_gpu: SimulatedGpu
) -> None:
    """A throughput plateau can shrink batches without rejecting a larger group."""
    model = lj()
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


@pytest.mark.parametrize("n_devices", [1, 2])
def test_late_arrivals_record_their_input_at_step_zero(
    n_devices: int, pool: list[ProcessModel]
) -> None:
    """Systems that join survivors of a batch start their recording from their input."""
    state = ar_state([(2, 2, 1), (1, 1, 1), (2, 1, 1)] * 3)
    record = in_memory(every(1000, qty.potential_energy))
    models = reset(pool[:n_devices])
    with pytest.warns(UserWarning, match="without converging"):
        ts.optimize(
            state.clone(),
            models if n_devices > 1 else replica_on(),
            optimizer=ts.Optimizer.fire,
            # the small systems retire at once, the large ones never
            convergence_fn=small_converged,
            max_steps=4,
            steps_between_swaps=1,
            batching=ts.Batching(max_atoms=24),
            trajectory=record,
        )
    for result, props in zip(record.results, ts.static(state, replica_on()), strict=True):
        energy = result["potential_energy"]
        assert energy.steps[0] == 0
        assert float(energy.values[0]) == pytest.approx(float(props["potential_energy"]))
    if n_devices > 1:  # the groups that joined a replica's survivors fit beside them
        assert 0 < max(counts(models, "most_atoms")) <= 24


@pytest.mark.parametrize(
    ("costs", "n_models", "expected"),
    [
        # adding 0.4 + 0.2 + 0.1 would exceed the limit that 0.1 + 0.4 + 0.2 gives
        ([0.1, 0.4, 0.2], 1, ((0, 1, 2),)),
        # unequal costs that fit one batch per replica leave no small batch over
        ([2.0, *[1.0] * 6], 2, ((0, 3, 5), (1, 2, 4, 6))),
        ([0.0, 0.0, 0.0], 3, ((0,), (1,), (2,))),
    ],
)
def test_one_batch_per_replica_when_all_fits(
    costs: list[float],
    n_models: int,
    expected: tuple[tuple[int, ...], ...],
    pool: list[ProcessModel],
) -> None:
    """Without a limit on the CPU, every replica gets one batch of about equal work."""
    state = ar_state([(1, 1, 1)] * len(costs))
    policy = ts.Batching(metric=lambda _batch: costs, limit=max(sum(costs), 1.0))
    models = pool[:n_models] if n_models > 1 else lj()
    assert policy.plan(state, models).batches == expected


def test_fractional_cost_at_capacity(pool: list[ProcessModel]) -> None:
    """Packing and dispatch agree on 6 additions of 0.1 at a 0.6 limit."""
    state = ar_state([(1, 1, 1)] * 18)
    policy = ts.Batching(metric=lambda batch: [0.1] * batch.n_groups, limit=0.6)
    assert len(ts.static(state, pool[:2], batching=policy)) == 18


class Cached(LennardJonesModel):
    """Returns forces in a buffer it reuses. Its second call on eight atoms waits for
    another replica's third call, on four, so that the other one refills first."""

    def __init__(self, ready: Any) -> None:
        super().__init__(dtype=DTYPE)
        self.forces = torch.empty(8, 3, dtype=DTYPE)
        self.calls, self.ready = 0, ready

    def forward(self, state: SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
        """The negative positions as forces, in the reused buffer."""
        self.calls += 1
        if state.n_atoms == 8 and self.calls == 2:
            assert self.ready.wait(10)
        if self.calls == 3 and state.n_atoms == 4:
            self.ready.set()
        buffer = self.forces[: state.n_atoms]
        buffer.copy_(-state.positions)
        return {"energy": torch.zeros(state.n_systems, dtype=DTYPE), "forces": buffer}


def test_survivor_predictions_during_refill() -> None:
    """Initializing arrivals must not overwrite live gradients on the same replica."""
    ready = SPAWN.Event()
    replicas = spawn(functools.partial(Cached, ready), 2)
    state = ar_state([(1, 1, 1), (2, 1, 1), (1, 1, 1)])
    state.positions.copy_((state.system_idx + 1)[:, None])
    with pytest.warns(UserWarning, match="3 of 3"):
        result = ts.optimize(
            state,
            replicas,
            optimizer=ts.Optimizer.gradient_descent,
            batching=ts.Batching(max_atoms=8),
            pos_lr=0.01,
            max_steps=2,
            steps_between_swaps=1,
            convergence_fn=never_converged,
        )
    for replica in replicas:
        replica.close()
    expected = state.positions.clone()
    for _ in range(2):
        expected -= 0.01 * expected
    assert torch.equal(result.positions, expected)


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
            replica_on(),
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
