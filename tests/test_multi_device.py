"""Runners spreading autobatched work over several devices."""

import contextlib
import copy
import functools
import gc
import io
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DTYPE
from torch_sim import _multi_device
from torch_sim.autobatching import _FixedBatches, _InFlightBatches
from torch_sim.constraints import FixAtoms
from torch_sim.enhanced_sampling import (
    exchange_acceptance,
    parallel_tempering,
    replica_ladder,
)
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.neighbors import torch_nl_linked_cell, torchsim_nl
from torch_sim.recording import every, frames, in_memory, per_system, to_file
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState, _draw
from torch_sim.trajectory import TorchSimTrajectory


N_DEVICES = 3


class ReplicaLJ(LennardJonesModel):
    """LJ replica that counts its calls in worker threads, which skips the warm-up in
    the caller's thread, and waits for the others in its first one.

    The barrier makes every replica draw work before any finishes, so a fast first
    worker can't drain the queue alone. A replica can fail on a given worker call.
    """

    def __init__(
        self, barrier: threading.Barrier | None, fail_on_call: int = 0, **kwargs: Any
    ) -> None:
        super().__init__(
            sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, compute_stress=True, **kwargs
        )
        self.barrier, self.fail_on_call, self.n_calls = barrier, fail_on_call, 0

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Count a worker call, fail or wait for the other replicas, then evaluate LJ."""
        if threading.current_thread().name.startswith("torch_sim_device"):
            self.n_calls += 1
            if self.barrier is not None:
                barrier, self.barrier = self.barrier, None
                barrier.wait()
            if self.n_calls == self.fail_on_call:
                raise RuntimeError("device failure")
        return super().forward(state, **kwargs)


def make_replicas(n_devices: int = N_DEVICES) -> list[ReplicaLJ]:
    """Replicas on the CPU, which stands in for several devices."""
    return [
        ReplicaLJ(None, device=torch.device("cpu"), dtype=DTYPE) for _ in range(n_devices)
    ]


def share_barrier(replicas: list[ReplicaLJ]) -> list[ReplicaLJ]:
    """Make the replicas wait for each other in their next run's first worker call."""
    barrier = threading.Barrier(len(replicas), timeout=30)
    for replica in replicas:
        replica.barrier, replica.n_calls = barrier, 0
    return replicas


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


N_MD_SYSTEMS = 8
md_settings: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {  # init, step kwargs
    "nvt_langevin": ({}, {"gamma": torch.linspace(5, 20, N_MD_SYSTEMS)}),
    "npt_langevin": (
        {"cell_dof": "triclinic", "b_tau": torch.linspace(0.5, 1, N_MD_SYSTEMS)},
        {"external_pressure": torch.linspace(0, 1e-4, N_MD_SYSTEMS)},
    ),
}


@pytest.mark.parametrize("integrator", md_settings)
def test_integrate_matches_one_device(integrator: str, tmp_path: Path) -> None:
    """Langevin MD on three replicas equals one device, also when it resumes."""
    # several systems per batch, batched and seeded as on a single device, and
    # enough steps to be worth warming up all three replicas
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
    replicas = make_replicas()
    results, filenames = [], []
    for model, name in ((replicas[0], "one"), (share_barrier(replicas), "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(n_systems)]
        schedules = frames(every=2), every(3, qty.kinetic_energy, include_final=False)
        md_state: SimState = state.clone()
        md_state.seed(0)
        for mode in ("w", "a"):
            batcher = ts.Batching(max_atoms=72)
            md_state = ts.integrate(
                md_state,
                model,
                **kwargs,
                **(init_kwargs if mode == "w" else {}),  # a resumed state keeps them
                batching=batcher,
                trajectory=to_file(files, *schedules, mode=mode),
            )
        results.append(md_state)
        filenames.append(files)
    assert all(replica.n_calls > 1 for replica in replicas)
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
        super().__init__(None, device=torch.device("cpu"), dtype=DTYPE)
        self.capacity, self.power, self.n_failed = capacity, power, 0

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Fail like a full GPU above the capacity."""
        if (state.n_atoms_per_system**self.power).sum() > self.capacity:
            self.n_failed += 1
            raise RuntimeError("CUDA error: out of memory")
        return super().forward(state, **kwargs)


# one and three devices that fit a large system each, and two that fit any one system,
# so that the warm-up call on two systems fails too
@pytest.mark.parametrize(("n_devices", "power"), [(1, 1.5), (3, 1.5), (2, 0)])
@pytest.mark.parametrize("runner", ["static", "npt_langevin", "optimize"])
def test_out_of_memory_model_calls_run_again_in_chunks(
    runner: str, n_devices: int, power: float, tmp_path: Path
) -> None:
    """Runs whose batches don't fit a device equal runs on roomy devices."""
    # a 32-atom system alone has a load of 181, batches of 72 atoms up to 385
    state = ar_state([(2, 2, 2), (1, 1, 1), (2, 2, 1), (2, 1, 1)] * 4)
    state.seed(0)
    n_steps = 12

    def run(models: list[ReplicaLJ], name: str) -> tuple[Any, list[Path]]:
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

    expected, expected_files = run(share_barrier(make_replicas(n_devices)), "roomy")
    capacities = (200, 260, 190) if power else (1, 1)
    cramped = [CrampedReplica(capacity, power) for capacity in capacities[:n_devices]]
    with pytest.warns(UserWarning, match="ran out of memory on cpu") as caught:
        result, files = run(share_barrier([*cramped]), "cramped")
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
    n_failed = [replica.n_failed for replica in cramped]
    assert all(n_failed), n_failed
    warned = [(str(entry.message).split(" model")[0], entry.filename) for entry in caught]
    assert warned == [(str(sum(n_failed)), __file__)]
    n_batches = len(ts.Batching(max_atoms=72).plan(state, cramped[:1]).batches)
    if n_devices == 1:  # several devices take their batches in any order
        assert n_failed == [{"static": 2, "npt_langevin": 5, "optimize": 3}[runner]]
    most = 3 * n_batches if runner == "npt_langevin" else 4 * n_devices
    assert sum(n_failed) <= most < n_steps * n_batches, n_failed


def test_several_devices_seed_an_unseeded_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replicas must not share torch's global generator, so the run seeds a copy of
    the state from it, while one device draws from the generator itself. Either way
    an unseeded state stays unseeded. Probing memory copies a group of that seeded copy.
    """
    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _: True)
    monkeypatch.setattr(
        ts.autobatching, "_measure_model_memory_forward", lambda *_args: 0.1
    )
    state = ar_state([(1, 1, 1)] * 4)
    replicas = make_replicas()
    kwargs: dict[str, Any] = {
        "integrator": ts.Integrator.nvt_langevin,
        "n_steps": 3,
        "temperature": 100,
        "timestep": 0.002,
    }
    runs = []
    for model in (replicas, replicas, replicas[0]):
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
                    convergence_fn=lambda batch, _last: torch.zeros(
                        batch.n_systems, dtype=torch.bool
                    ),
                )
            )
    assert [run._rng_streams for run in stochastic] == [None] * 2
    assert_same_states(stochastic[1], stochastic[0], atol=0)
    assert len(torch.unique(stochastic[0].momenta.view(4, -1), dim=0)) == 4


def test_parallel_tempering_matches_one_device() -> None:
    """Ladders stay whole on their device, so exchanges and samples equal one device."""
    ladders, temperatures = replica_ladder(
        ar_state([(2, 2, 1), (3, 1, 1)] * 3), [20, 25, 31]
    )
    ladders.seed(0)
    walker = per_system(lambda state: state.replica_walker, name="walker")
    replicas = make_replicas()
    results, samples = [], []
    for model in (replicas[0], share_barrier(replicas)):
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
    assert all(replica.n_calls > 1 for replica in replicas)
    assert exchange_acceptance(results[0]).nansum() > 0
    assert_same_states(results[1], results[0], atol=0)
    for key, value in results[0].system_extras.items():
        torch.testing.assert_close(results[1].system_extras[key], value, rtol=0, atol=0)
    for series, expected in zip(*reversed(samples), strict=True):
        assert series.keys() == expected.keys() == {"walker", "potential_energy"}
        for name, (steps, values) in expected.items():
            assert series[name].steps.tolist() == steps.tolist() == list(range(9))
            assert torch.equal(series[name].values, values)


def test_static_matches_one_device(tmp_path: Path) -> None:
    """Static properties and files on three replicas equal one device, in order."""
    state = ar_state([(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)] * 3)
    replicas = make_replicas()
    results, filenames = [], []
    for model, name in ((replicas[0], "one"), (share_barrier(replicas), "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        batcher = ts.Batching(max_atoms=40)
        results.append(
            ts.static(
                state.clone(),
                model,
                batching=batcher,
                trajectory=to_file(files, every(1, qty.potential_energy, qty.max_force)),
            )
        )
        filenames.append(files)
    assert all(replica.n_calls >= 1 for replica in replicas)
    for props, expected in zip(*reversed(results), strict=True):
        assert props.keys() == expected.keys()
        for key in expected:
            torch.testing.assert_close(props[key], expected[key], rtol=0, atol=0)
    assert_same_files(filenames[1], filenames[0], atol=0)


def test_optimize_matches_one_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    replicas = make_replicas()
    results, filenames = [], []
    for model, name in ((replicas[0], "one"), (share_barrier(replicas), "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        batcher = ts.Batching(max_atoms=60)
        results.append(
            ts.optimize(
                state.clone(),
                model,
                optimizer=ts.Optimizer.fire,
                cell_filter=ts.CellFilter.frechet,
                max_step=max_step,
                convergence_fn=ts.generate_force_convergence_fn(1e-3),
                batching=batcher,
                trajectory=to_file(files, frames(every=5)),
            )
        )
        filenames.append(files)
    batcher = observed[-1]
    copy.deepcopy(batcher)  # fails if the run leaves a lock on it
    assert sorted(batcher.retired_idx) == list(range(state.n_groups))
    # each replica initialized one of three batches, then stepped in-flight batches
    assert all(replica.n_calls > 2 for replica in replicas)
    assert_same_states(results[1], results[0], atol=1e-12)
    assert_same_files(filenames[1], filenames[0], atol=1e-12)


@pytest.mark.parametrize("n_devices", [1, 2])
def test_convergence_interval_survives_short_swaps(n_devices: int) -> None:
    """One system hitting max_steps cannot trigger an early check for its neighbor."""
    state = ar_state([(1, 1, 1)] * 6)
    state.system_extras["index"] = torch.arange(6)
    replicas = make_replicas(n_devices)
    log = in_memory(every(1, qty.potential_energy))
    with pytest.warns(UserWarning, match="1 of 6"):
        ts.optimize(
            state,
            replicas,
            optimizer=ts.Optimizer.fire,
            max_steps=6,
            steps_between_swaps=5,
            convergence_fn=lambda state, _: state.index != 1,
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
    state, model = ar_state([(2, 1, 1)]), make_replicas(1)[0]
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


def test_optimize_resumes_like_one_device(tmp_path: Path) -> None:
    """Stopping at max_steps and continuing on the same files equals one device."""
    state = ar_state([(2, 2, 1), (2, 1, 1), (2, 2, 2)] * 2)
    replicas = make_replicas()
    results, filenames = [], []
    for model, name in ((replicas[0], "one"), (replicas, "many")):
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
    # Each worker initializes its groups, takes 5 steps, reads the resumed state's
    # energies and forces again and takes 5 more.
    assert [replica.n_calls for replica in replicas] == [12, 12, 12]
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
def test_device_failure_surfaces(runner: str, tmp_path: Path) -> None:
    """A replica's error reaches the caller, the others stop and all files are closed."""
    # static needs this much work to be worth warming up every replica
    state = ar_state([(2, 2, 1)] * (24 if runner == "static" else 6))
    replicas = share_barrier(make_replicas())
    replicas[1].fail_on_call = 1 if runner == "static" else 2
    n_steps = 200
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
            convergence_fn=lambda state, _energy: torch.zeros(  # never converges
                state.n_systems, dtype=torch.bool
            ),
            batching=ts.Batching(max_atoms=32),
        ),
        "static": functools.partial(
            ts.static,
            batching=ts.Batching(max_atoms=16),
        ),
    }
    files = [tmp_path / f"{idx}.h5" for idx in range(state.n_systems)]
    plan = to_file(files, frames(every=1))
    error = run_with_timeout(lambda: runs[runner](state, replicas, trajectory=plan))
    assert isinstance(error, RuntimeError)
    assert str(error) == "device failure"
    if runner != "static":  # the others stopped long before running out of steps
        assert all(replica.n_calls < n_steps for replica in replicas)
    with plan.open():  # HDF5 refuses to truncate a file that is still open
        pass


def test_first_failure_is_raised_with_later_ones_as_notes() -> None:
    """The failure that stopped the others is raised, whichever device it came from."""
    replicas = make_replicas(2)

    def work(model: object, _record: None) -> None:
        if model is replicas[1]:
            raise ValueError("first")
        try:
            while True:
                _multi_device.check_stop()
        except _multi_device._Stopped:
            raise RuntimeError("later") from None

    with pytest.raises(ValueError, match="first") as error:
        _multi_device.run_workers(replicas, work, [ar_state([(1, 1, 1)])], None)
    assert error.value.__notes__ == ["Another device also failed: RuntimeError('later')"]


def test_overlapping_worker_pools() -> None:
    """Nested pools cannot overwrite the process-wide compiler stance."""
    replicas = make_replicas(2)
    samples = [ar_state([(1, 1, 1)])]

    def nested(model: object, _record: None) -> None:
        if model is replicas[0]:
            with pytest.raises(RuntimeError, match="overlap"):
                _multi_device.run_workers(replicas, lambda *_: None, samples, None)

    _multi_device.run_workers(replicas, nested, samples, None)
    _multi_device.run_workers(replicas, lambda *_: None, samples, None)


@pytest.mark.parametrize(("n_bins", "group_size"), [(1, 1), (2, 1), (2, 3)])
def test_only_active_replicas_warm_up(n_bins: int, group_size: int) -> None:
    """Only active replicas warm up, and they see whole optimizer groups."""
    calls = []

    class Counted(LennardJonesModel):
        def forward(self, state: SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
            assert torch.bincount(state.group_idx).eq(group_size).all()
            calls.append(self)
            return {"energy": state.positions[::4, 0]}

    replicas = [Counted(compute_forces=False) for _ in range(4)]
    # each bin needs more work than a warm-up on a group and on two
    state = ar_state([(1, 1, 1)] * (16 * group_size))
    state.group_idx = torch.arange(16).repeat_interleave(group_size)
    batches = [list(range(16))] if n_bins == 1 else [list(range(8)), list(range(8, 16))]
    ts.static(
        state,
        replicas,
        batching=ts.Batching(max_atoms=state.n_atoms // n_bins).plan(
            state, replicas, batches=batches
        ),
    )
    assert set(calls) == set(replicas[:n_bins])
    if n_bins == 1:
        assert calls == replicas[:1]


@pytest.mark.parametrize("n_devices", [1, 2])
@pytest.mark.parametrize("runner", ["static", "integrate", "optimize"])
def test_reused_output_buffers(n_devices: int, runner: str) -> None:
    """Later model calls must not overwrite the predictions of earlier batches."""

    class Reusing(LennardJonesModel):
        def __init__(self) -> None:
            super().__init__()
            self.buffer = torch.empty(1, dtype=self.dtype)

        def forward(self, state: SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
            self.buffer.copy_(state.positions[:1, 0])
            return {
                "energy": self.buffer,
                "forces": torch.zeros_like(state.positions),
                "extra": self.buffer,
            }

    replicas = [Reusing() for _ in range(n_devices)]
    state = ar_state([(1, 1, 1)] * 6)
    expected = state.positions[::4, 0]
    batcher = ts.Batching(max_atoms=4)
    if runner == "static":
        props = ts.static(state, replicas, batching=batcher)
        for key in ("potential_energy", "extra"):
            assert torch.equal(
                torch.stack([system[key] for system in props]).flatten(), expected
            )
        return
    if runner == "integrate":
        result = ts.integrate(
            state,
            replicas,
            integrator=ts.Integrator.nve,
            n_steps=0,
            temperature=0,
            timestep=0.001,
            batching=batcher,
        )
    else:
        with pytest.warns(UserWarning, match="6 of 6"):
            result = ts.optimize(
                state,
                replicas,
                optimizer=ts.Optimizer.fire,
                max_steps=0,
                batching=batcher,
            )
    assert torch.equal(result.energy, expected)
    assert torch.equal(result.system_extras["extra"], expected)


def test_multi_device_progress() -> None:
    """A shared progress bar closes on return without printing worker bars."""
    replicas = make_replicas(2)
    stream = io.StringIO()
    ts.integrate(
        ar_state([(1, 1, 1)] * 4),
        replicas,
        integrator=ts.Integrator.nve,
        n_steps=1,
        temperature=0,
        timestep=0.001,
        batching=ts.Batching(max_atoms=4),
        pbar={"disable": False, "file": stream},
    )
    assert "Batch systems" not in stream.getvalue()
    assert "4/4" in stream.getvalue()


def test_workers_get_recorders_of_their_own(tmp_path: Path) -> None:
    """The caller's recorder closes its files before the workers open their own."""
    state = ar_state([(1, 1, 1)] * 2)
    files = [tmp_path / f"{idx}.h5" for idx in range(state.n_systems)]
    plan = to_file(files, every(1, qty.potential_energy))
    with plan.open(state.n_systems) as record:
        record.select([1])  # as optimize leaves it after writing the initial states
        assert len(record.files) == 1

        held = record.files[0]

        def work(_model: object, own: Any) -> tuple[bool, bool]:
            return own is not record, held.is_open

        results = _multi_device.run_workers([lj(), lj()], work, [state], record)
    assert results == [(True, False)] * 2


class BufferLJ(LennardJonesModel):
    """LJ holding a buffer, standing in for a model's weights."""

    def __init__(self, scale: torch.Tensor, **kwargs: Any) -> None:
        super().__init__(sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, **kwargs)
        self.register_buffer("scale", scale)


def lj(**kwargs: Any) -> LennardJonesModel:
    """An LJ model on the CPU."""
    return LennardJonesModel(sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, **kwargs)


def lj_on(device: str) -> LennardJonesModel:
    """An LJ model claiming to run on ``device``, without allocating there."""
    model = lj()
    model._device = torch.device(device)
    return model


shared = lj()
replica_cases: dict[str, tuple[Any, type[Exception] | None, str]] = {
    "cpu_twice": ([lj(), lj()], None, ""),
    "empty": ([], TypeError, "non-empty sequence"),
    "not_a_model": ([lj(), "cpu"], TypeError, "must be a ModelInterface"),
    "same_object": ([shared, shared], ValueError, "its own model object"),
    "dtype": ([lj(), lj(dtype=torch.float32)], ValueError, "share their dtype"),
    "outputs": ([lj(), lj(compute_stress=True)], ValueError, "compute_stress"),
    "type": ([lj(), BufferLJ(torch.ones(1))], ValueError, "all be LennardJonesModel"),
    "same_gpu": ([lj_on("cuda:0"), lj_on("cuda:0")], ValueError, "one replica only"),
    "mps_first": ([lj_on("mps"), lj()], ValueError, "MPS replica can't come first"),
    "weights_elsewhere": (
        [BufferLJ(torch.ones(1)), BufferLJ(torch.ones(1, device="meta"))],
        ValueError,
        "holds weights on another device",
    ),
}


@pytest.mark.parametrize(
    ("models", "error", "match"), replica_cases.values(), ids=replica_cases.keys()
)
def test_as_replicas_checks_replicas(
    models: Any, error: type[Exception] | None, match: str
) -> None:
    """Replicas must be distinct models of one kind, one per accelerator."""
    if error is None:
        assert _multi_device.as_replicas(models) == models
        return
    with pytest.raises(error, match=match):
        _multi_device.as_replicas(models)
    with pytest.raises(error, match=match):
        ts.Batching().plan(ar_state([(1, 1, 1)]), models)


@pytest.mark.parametrize("runner", ["integrate", "optimize", "static"])
def test_runners_reject_unsupported_multi_device_setups(runner: str) -> None:
    """Runs that need a fixed batch or a thread-local torch mode are rejected."""
    state = ar_state([(1, 1, 1)] * 2)
    replicas = [lj(compute_stress=True), lj(compute_stress=True)]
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
    with torch.device("cpu"), pytest.raises(RuntimeError, match="torch function modes"):
        run(state, replicas, batching=batcher)


def test_npt_constraint_warning_names_the_caller_of_integrate() -> None:
    """The NPT constraint warning points at the caller of ts.integrate."""
    state = ar_state([(1, 1, 1)] * 2)
    state.constraints = [FixAtoms(atom_idx=torch.tensor([0]))]
    model = lj(compute_stress=True)
    for autobatcher in (None, ts.Batching(limit=1000000000.0)):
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


@pytest.mark.parametrize(("limit", "copies", "cost"), [(8, 2, 12), (7, 1, 4)])
def test_warm_up_runs_on_the_cheapest_group(limit: int, copies: int, cost: int) -> None:
    """Warm-up uses the cheapest group, twice only if two copies fit every replica."""
    state = ar_state([(2, 1, 1), (1, 1, 1), (3, 1, 1)])
    batcher = _FixedBatches(state, *ts.Batching(max_atoms=12)._plan(state, [lj()]))
    sample, warm_up = _multi_device._warm_up_sample(batcher, limit)
    assert sample.n_atoms_per_system.tolist() == [4] * copies
    assert sample.group_idx.tolist() == list(range(copies))
    assert warm_up == cost


@pytest.mark.parametrize("group_size", [1, 3])
def test_warm_up_precedes_workers(
    monkeypatch: pytest.MonkeyPatch, group_size: int
) -> None:
    """The caller's thread runs each replica and the default neighbor list first."""
    events: list[tuple[str, object]] = []

    def neighbors(*args: Any) -> Any:
        assert threading.current_thread() is threading.main_thread()
        events.append(("neighbors", bool(args[2].all())))
        return torchsim_nl(*args)

    class Logged(LennardJonesModel):
        def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            assert threading.current_thread() is threading.main_thread()
            state.rand((state.n_systems,))
            events.append(("model", state.n_systems))
            return super().forward(state, **kwargs)

    monkeypatch.setattr(_multi_device, "torchsim_nl", neighbors)
    sample = ar_state([(1, 1, 1)] * (3 * group_size))
    sample.group_idx = torch.arange(3).repeat_interleave(group_size)
    sample.seed(123)
    before = sample._rng_streams.clone()
    _multi_device.run_workers(
        [Logged(), Logged()],
        lambda _model, _record: events.append(("work", None)),
        [sample],
        None,
    )
    assert torch.equal(sample._rng_streams, before)
    warm_up = [
        ("model", group_size),
        ("model", 2 * group_size),
        ("neighbors", True),
        ("neighbors", False),
    ]
    assert events == [*warm_up, *warm_up, ("work", None), ("work", None)]


def test_workers_compile_nothing() -> None:
    """Workers run batches of new shapes without compiling, also for a compiled model."""
    torch._dynamo.reset()  # forget shapes that earlier tests compiled
    compiled_in: list[str] = []

    def backend(graph: torch.fx.GraphModule, _inputs: object) -> Callable[..., Any]:
        compiled_in.append(threading.current_thread().name)
        return graph.forward

    class Compiled(LennardJonesModel):
        def __init__(self) -> None:
            super().__init__(sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405)
            self.shift = torch.compile(lambda positions: positions + 1, backend=backend)

        def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            self.shift(state.positions)
            return super().forward(state, **kwargs)

    state = ar_state([(1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 1, 1), (3, 2, 1)] * 2)
    replicas = [Compiled(), Compiled(), Compiled()]
    batcher = ts.Batching(max_atoms=30)
    props = ts.static(state, replicas, batching=batcher)
    assert compiled_in  # the warm-up compiled in the caller's thread
    assert not any(name.startswith("torch_sim_device") for name in compiled_in)
    expected = ts.static(state, replicas[0])
    for actual, ref in zip(props, expected, strict=True):
        torch.testing.assert_close(actual["potential_energy"], ref["potential_energy"])


@pytest.mark.parametrize(
    "mode",
    [torch.no_grad, torch.inference_mode, functools.partial(torch.autocast, "cpu")],
)
def test_workers_inherit_thread_local_modes(mode: Callable[[], Any]) -> None:
    """Workers run in the caller's grad, inference and autocast modes."""

    def modes(_model: object, _record: None) -> tuple[bool, bool, bool]:
        return (
            torch.is_grad_enabled(),
            torch.is_inference_mode_enabled(),
            torch.is_autocast_enabled("cpu"),
        )

    class Idle(LennardJonesModel):  # warms up without grad
        def forward(self, *_args: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
            return {}

    replicas = [Idle(), Idle()]
    with mode():
        expected = modes(None, None)
        results = _multi_device.run_workers(
            replicas, modes, [ar_state([(1, 1, 1)])], None
        )
    assert results == [expected] * 2


def test_probe_model_picks_gpu_with_least_free_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memory limit is probed on the fullest GPU, or the primary off CUDA."""
    free = {torch.device("cuda", 0): 30, torch.device("cuda", 1): 10}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free[device], 40))
    models = [lj_on("cuda:0"), lj_on("cuda:1")]
    assert ts.autobatching._probe_model(models) is models[1]
    cpu_models = [lj(), lj()]
    assert ts.autobatching._probe_model(cpu_models) is cpu_models[0]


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


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_workers_inherit_cuda_streams() -> None:
    """Workers slice the primary state and run their model on the caller's streams."""
    devices = [torch.device("cuda", idx) for idx in range(2)]
    streams = [torch.cuda.Stream(device=device) for device in devices]
    replicas = [lj(device=device) for device in devices]

    def check_streams(model: Any, _record: None) -> None:
        assert torch.cuda.current_device() == model.device.index
        for idx in {0, model.device.index}:
            assert torch.cuda.current_stream(devices[idx]) == streams[idx]

    with torch.cuda.stream(streams[0]), torch.cuda.stream(streams[1]):
        samples = [ar_state([(1, 1, 1)]).to(devices[0])]
        _multi_device.run_workers(replicas, check_streams, samples, None)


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


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("free_gb", [None, 1], ids=["idle", "nearly_full"])
def test_probed_budget_on_gpus_matches_one_gpu(
    dtype: torch.dtype, free_gb: int | None
) -> None:
    """With the budget probed on real GPUs, the last of them nearly full or not, seeded
    runs on all GPUs match one GPU and release the memory they took."""
    devices = [torch.device("cuda", idx) for idx in range(torch.cuda.device_count())]
    replicas = [ReplicaLJ(None, device=device, dtype=dtype) for device in devices]
    sizes = [(3, 2, 1), (2, 2, 2), (1, 1, 1), (3, 3, 2), (2, 1, 1), (4, 2, 2)]
    state = ar_state(sizes * 2, dtype=dtype)
    state.seed(0)
    if free_gb:  # the probe then runs on this GPU
        free, _total = torch.cuda.mem_get_info(devices[-1])
        hog = torch.empty(free - free_gb * 2**30, dtype=torch.uint8, device=devices[-1])
    atol = 1e-10 if dtype == torch.float64 else 1e-4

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
    expected = run(replicas[0], one)
    allocated = []
    for _round in range(2):
        md, relaxed, props = run(replicas, many)
        assert all(replica.n_calls for replica in replicas)
        assert_same_states(md, expected[0], atol=atol)
        assert_same_states(relaxed, expected[1], atol=atol)
        for sys_props, ref in zip(props, expected[2], strict=True):
            for key in ref:
                torch.testing.assert_close(sys_props[key], ref[key], rtol=0, atol=atol)
        del md, relaxed, props, sys_props
        gc.collect()
        allocated.append([torch.cuda.memory_allocated(device) for device in devices])
    assert allocated[1] == allocated[0]
    if free_gb:
        assert list(many._probes) == [replicas[-1]]
        del hog
        torch.cuda.empty_cache()  # or the GPU stays nearly full for later tests


def accelerator_pairs() -> list[tuple[str, str]]:
    """Pairs of different devices on this machine: two GPUs, a GPU and the CPU with
    either holding the input, or the CPU and MPS, which can't come first."""
    pairs = []
    if torch.cuda.device_count() >= 2:
        pairs.append(("cuda:0", "cuda:1"))
    if torch.cuda.is_available():
        pairs += [("cuda:0", "cpu"), ("cpu", "cuda:0")]
    elif torch.backends.mps.is_available():
        pairs.append(("cpu", "mps"))
    return pairs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("devices", [("cuda:0",), *accelerator_pairs()])
def test_gpu_out_of_memory_runs_again_in_chunks(devices: tuple[str, ...]) -> None:
    """Batches above a GPU memory cap fail for real and match uncapped ones, also
    while another device works."""
    replicas = [
        lj(device=torch.device(name), dtype=DTYPE, compute_stress=True)
        for name in devices
    ]
    model: Any = replicas[0] if len(replicas) == 1 else replicas
    gpus = [replica.device for replica in replicas if replica.device.type == "cuda"]
    state = ar_state([(5, 5, 5)] * 48).to(replicas[0].device)
    state.seed(0)

    def run() -> tuple[SimState, SimState, list[dict[str, torch.Tensor]]]:
        batching = ts.Batching(max_atoms=state.n_atoms)
        md = ts.integrate(
            state.clone(),
            model,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=5,
            temperature=80,
            timestep=0.002,
            batching=batching,
        )
        with pytest.warns(UserWarning, match="maximum number of steps"):
            relaxed = ts.optimize(
                state.clone(),
                model,
                optimizer=ts.Optimizer.fire,
                cell_filter="frechet",
                convergence_fn=ts.generate_force_convergence_fn(force_tol=0),
                max_steps=6,
                batching=batching,
            )
        return md, relaxed, ts.static(state.clone(), model, batching=batching)

    torch.cuda.init()  # the replicas allocate nothing before their first call
    for gpu in gpus:
        torch.cuda.reset_peak_memory_stats(gpu)
    held = [torch.cuda.memory_allocated(gpu) for gpu in gpus]
    expected = run()
    torch.cuda.empty_cache()
    for gpu, before in zip(gpus, held, strict=True):
        # room for a third of what its largest batch takes, so halves fail too
        peak = torch.cuda.max_memory_allocated(gpu) - before
        cap = torch.cuda.memory_reserved(gpu) + peak / 3
        torch.cuda.set_per_process_memory_fraction(
            cap / torch.cuda.mem_get_info(gpu)[1], gpu
        )
    try:
        with pytest.warns(UserWarning, match="ran out of memory on cuda:0") as caught:
            md, relaxed, props = run()
    finally:
        for gpu in gpus:
            torch.cuda.set_per_process_memory_fraction(1.0, gpu)
    # every runner failed and said so: MD, optimize after its step warning, static
    assert sum("ran out of memory" in str(warning.message) for warning in caught) == 3
    assert_same_states(md, expected[0], atol=1e-10)
    assert_same_states(relaxed, expected[1], atol=1e-10)
    for sys_props, ref in zip(props, expected[2], strict=True):
        for key in ref:
            torch.testing.assert_close(sys_props[key], ref[key], rtol=0, atol=1e-10)


@pytest.mark.skipif(not accelerator_pairs(), reason="needs a GPU or MPS")
def test_final_states_join_on_cpu_when_device_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Final states that run out of device memory when joined are joined on the CPU."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "mps")
    dtype, atol = (torch.float32, 1e-4) if device.type == "mps" else (DTYPE, 1e-10)
    # Warp, which the default neighbor list runs on, doesn't support MPS
    model = lj(device=device, dtype=dtype, neighbor_list_fn=torch_nl_linked_cell)
    state = ar_state([(2, 1, 1), (1, 1, 1), (2, 2, 1)], dtype=dtype).to(device)
    state.seed(0)

    def run() -> tuple[SimState, SimState]:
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
        return md, relaxed

    expected = run()
    joined_on: list[set[str]] = []
    error: Exception = torch.cuda.OutOfMemoryError("CUDA out of memory")

    def full_device(states: list[SimState]) -> SimState:
        joined_on.append({part.device.type for part in states})
        if joined_on[-1] != {"cpu"}:
            raise error
        return ts.concatenate_states(states)

    monkeypatch.setattr(ts.runners, "concatenate_states", full_device)
    for result, ref in zip(run(), expected, strict=True):
        assert result.device == ref.device == state.device
        assert type(result) is type(ref)
        assert_same_states(result, ref, atol=atol)
    assert joined_on == [{device.type}, {"cpu"}] * 2
    error = ValueError("broken")  # other errors are not the device's
    with pytest.raises(ValueError, match="broken"):
        run()


def check_slices(sliced_from: list[SimState], name: str) -> None:
    """Several devices slice every batch of a run from one copy on the CPU."""
    if name == "many":
        assert len({id(source) for source in sliced_from}) == 1
        assert sliced_from[0].device.type == "cpu"
    sliced_from.clear()


@pytest.mark.skipif(not accelerator_pairs(), reason="needs two different devices")
@pytest.mark.parametrize("devices", accelerator_pairs())
def test_runners_on_real_devices_match_one_device(
    devices: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batches, settings and random streams reach the right one of two real devices.

    Several devices slice batches on the CPU, not on the device holding the input.
    """
    dtype = torch.float32 if "mps" in devices else torch.float64
    atol = 1e-4 if "mps" in devices else 1e-10
    state = ar_state([(3, 2, 1), (2, 2, 2), (3, 3, 1), (2, 2, 2)], dtype=dtype)
    state.seed(0)  # one device and several draw the same noise only from streams
    # Warp, which the default neighbor list runs on, doesn't support MPS
    replicas = [
        ReplicaLJ(
            None,
            device=torch.device(device),
            dtype=dtype,
            neighbor_list_fn=torch_nl_linked_cell,
        )
        for device in devices
    ]
    primary = replicas[0].device
    n_systems = state.n_systems

    batcher = ts.Batching(max_atoms=36)

    def prepare(model: ReplicaLJ | list[ReplicaLJ]) -> ReplicaLJ | list[ReplicaLJ]:
        return share_barrier(model) if isinstance(model, list) else model

    # Noise differs by a few ulp between device types, which MD amplifies, so those
    # compare deterministic MD (NVE from rest), and GPUs compare Langevin MD.
    md_kwargs: dict[str, Any]
    if replicas[0].device.type == replicas[1].device.type:
        md_kwargs = {
            "integrator": ts.Integrator.nvt_langevin,
            "temperature": torch.linspace(100, 400, n_systems),
            "gamma": torch.linspace(5, 20, n_systems),
        }
    else:
        md_kwargs = {"integrator": ts.Integrator.nve, "temperature": 0.0}
    sliced_from: list[SimState] = []
    materialize = ts.autobatching._materialize

    def record_slice(source: SimState, *args: Any) -> SimState:
        sliced_from.append(source)
        return materialize(source, *args)

    monkeypatch.setattr(ts.autobatching, "_materialize", record_slice)
    for model, name in ((replicas[0], "one"), (replicas, "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(n_systems)]
        md = ts.integrate(
            state.clone(),
            prepare(model),
            **md_kwargs,
            n_steps=6,
            timestep=torch.linspace(0.001, 0.004, n_systems),
            batching=batcher,
            trajectory=to_file(files, frames(every=2, velocities=True)),
        )
        check_slices(sliced_from, name)
        assert name == "one" or all(replica.n_calls for replica in replicas)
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
        assert name == "one" or all(replica.n_calls for replica in replicas)
        relaxed = ts.optimize(
            state.clone(),
            prepare(model),
            optimizer=ts.Optimizer.fire,
            max_step=torch.linspace(0.05, 0.2, n_systems),
            batching=batcher,
        )
        check_slices(sliced_from, name)
        assert name == "one" or all(replica.n_calls > 1 for replica in replicas)
        props = ts.static(state.clone(), prepare(model), batching=batcher)
        check_slices(sliced_from, name)
        if name == "one":
            expected = md, relaxed, props, files, npt
            continue
        assert npt.device == primary
        if replicas[0].device.type == replicas[1].device.type:
            assert_same_states(npt, expected[4], atol=atol)
        else:
            assert npt.positions.isfinite().all()
        assert md.device == relaxed.device == props[0]["potential_energy"].device
        assert md.device == primary
        assert all(replica.n_calls > 0 for replica in replicas)
        assert_same_states(md, expected[0], atol=atol)
        assert_same_states(relaxed, expected[1], atol=atol)
        for sys_props, ref in zip(props, expected[2], strict=True):
            for key in ref:
                torch.testing.assert_close(sys_props[key], ref[key], rtol=0, atol=atol)
        assert_same_files(files, expected[3], atol=atol)


@pytest.mark.parametrize("n_systems", [8, 32])
@pytest.mark.parametrize("runner", ["integrate", "static", "optimize"])
def test_auto_balances_when_all_groups_fit(runner: str, n_systems: int) -> None:
    """All four workers get useful work even if one could take the full input.

    For a single forward, 8 systems are too little work to warm up other replicas,
    so the first one runs them in the caller's thread. Optimizing takes many steps.
    """
    state = ar_state([(1, 1, 1)] * n_systems)
    replicas = share_barrier(make_replicas(4))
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
    idle = n_systems == 8 and runner != "optimize"
    assert [replica.n_calls for replica in replicas] == [0 if idle else 1] * 4


@pytest.mark.parametrize("limits", [(4, 32), (32, 4)])
@pytest.mark.parametrize("runner", ["static", "optimize"])
def test_asymmetric_budgets(limits: tuple[int, int], runner: str) -> None:
    """A small replica skips oversized groups, even if the primary is idle."""

    class Limited(ReplicaLJ):
        cap: int

        def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            assert state.n_atoms <= self.cap
            return super().forward(state, **kwargs)

    models = [Limited(None, device=torch.device("cpu"), dtype=DTYPE) for _ in limits]
    for replica, limit in zip(models, limits, strict=True):
        replica.cap = limit
    for sizes in [[8], [8, 1, 8, 1, 1]]:
        state = ar_state([(size, 1, 1) for size in sizes])
        policy = ts.Batching(max_atoms=limits)
        if runner == "static":
            props = ts.static(state, models, batching=policy)
            assert [len(prop["forces"]) for prop in props] == [4 * size for size in sizes]
        else:
            with pytest.warns(UserWarning, match=f"{len(sizes)} of {len(sizes)}"):
                result = ts.optimize(
                    state,
                    models,
                    optimizer=ts.Optimizer.fire,
                    max_steps=0,
                    batching=policy,
                )
            assert torch.equal(result.positions, state.positions)


@pytest.mark.parametrize(
    "integrator",
    [ts.Integrator.nvt_langevin, ts.Integrator.nvt_vrescale, ts.Integrator.npt_langevin],
)
def test_system_streams_survive_repacking(
    integrator: ts.Integrator, tmp_path: Path
) -> None:
    """Checkpointing and repacking unequal systems preserve the next random draws."""
    models = make_replicas(2)
    state = ar_state([(2, 1, 1), (1, 1, 1), (2, 2, 1), (1, 1, 1)])
    state.seed(71)
    settings: dict[str, Any] = {
        "integrator": integrator,
        "temperature": 80,
        "timestep": 0.001,
    }
    if integrator == ts.Integrator.npt_langevin:
        settings.update(external_pressure=0.0, cell_dof="triclinic")
    reference = ts.integrate(state.clone(), models[0], n_steps=4, **settings)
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


def test_reusable_plan_checks_layout_and_costs() -> None:
    """Validate costs and group coverage on every bind without caching state."""
    state = ar_state([(1, 1, 1)] * 5)
    state.group_idx = torch.tensor([0, 0, 1, 2, 2])
    replicas = make_replicas(2)
    costs = [2.0, 1.0, 2.0]
    policy = ts.Batching(metric=lambda _: costs, limit=3)
    plan = policy.plan(state, replicas, batches=[[2, 1], [0]])
    for _ in range(2):
        actual = ts.static(state, replicas, batching=plan)
        expected = ts.static(state, replicas[0])
        for computed, reference in zip(actual, expected, strict=True):
            assert torch.equal(computed["forces"], reference["forces"])
        state.positions[0, 0] += 0.02
    with pytest.raises(ValueError, match="duplicate"):
        policy.plan(state, replicas, batches=[[0], [0, 1, 2]])
    with pytest.raises(ValueError, match="every group"):
        policy.plan(state, replicas, batches=[[0], [1]])
    with pytest.raises(ValueError, match="layout"):
        ts.static(state[:3], replicas, batching=plan)
    costs[1] = 2.0
    with pytest.raises(ValueError, match="exceeds"):
        ts.static(state, replicas, batching=plan)
    for invalid_cost in [-1, float("nan"), float("inf")]:
        costs[1] = invalid_cost
        with pytest.raises(ValueError, match="nonnegative"):
            policy.plan(state, replicas)


@pytest.mark.parametrize("limits", [(4, 64), (64, 4)])
def test_large_worker_uses_its_budget(limits: tuple[int, int]) -> None:
    """One small GPU must not force single-group batches on every other GPU."""
    state = ar_state([(1, 1, 1)] * 16)
    plan = ts.Batching(max_atoms=limits).plan(state, make_replicas(2))
    assert sorted(map(len, plan.batches)) == [1, 15]
    with pytest.raises(ValueError, match="finite positive"):
        ts.static(
            state, make_replicas(2), batching=replace(plan, limits=(4, float("nan")))
        )


@pytest.mark.parametrize(
    ("costs", "limit"),
    [
        ([1, 0, 0, 0], 3),
        ([0, 0, 0, 0], 3),
        ([1] * 7, 3),
        ([0] * 125, (12, 12, 12, 16)),
    ],
)
def test_use_all_workers_when_costs_vary(
    costs: list[int], limit: int | tuple[int, ...]
) -> None:
    """Keep enough work for four replicas even with indivisible or free groups."""
    state = ar_state([(1, 1, 1)] * len(costs))
    policy = ts.Batching(metric=lambda _: costs, limit=limit)
    plan = policy.plan(state, make_replicas(4))
    assert len(plan.batches) == 4
    if not any(costs):
        sizes = list(map(len, plan.batches))
        assert max(sizes) - min(sizes) <= 1


def test_unequal_limits_over_many_rounds() -> None:
    """Later batches must still fit the smaller workers while filling the large one."""
    state = ar_state([(1, 1, 1)] * 125)
    plan = ts.Batching(max_atoms=(12, 12, 12, 16)).plan(state, make_replicas(4))
    sizes = list(map(len, plan.batches))
    # Nine full rounds of three small batches and one large batch fit in 125 groups.
    assert sizes.count(3) >= 27
    assert sizes.count(4) >= 9


@pytest.mark.parametrize(("workers", "probe_size"), [(2, 9), (4, 5)])
def test_auto_probes_one_balanced_batch(
    monkeypatch: pytest.MonkeyPatch, workers: int, probe_size: int
) -> None:
    """One padded probe suffices when equal groups fit in one pass per worker."""
    probes: list[int] = []

    def measure(state: SimState, _model: Any) -> float:
        probes.append(state.n_groups)
        return 0.1

    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _: True)
    monkeypatch.setattr(ts.autobatching, "_measure_model_memory_forward", measure)
    state = ar_state([(1, 1, 1)] * 16)
    state.seed(0)  # the probe's copies of a group need streams of their own
    plan = ts.Batching().plan(state, make_replicas(workers))
    assert probes == [probe_size]
    assert [len(batch) for batch in plan.batches] == [16 // workers] * workers


def test_probe_target_is_soft(monkeypatch: pytest.MonkeyPatch) -> None:
    """A throughput plateau can shrink batches without rejecting a larger group."""
    models = make_replicas(1)
    state = ar_state([(1, 1, 1)] * 4 + [(3, 1, 1)])

    def measure(*_args: Any, timings: list, **_kwargs: Any) -> int:
        timings.extend([(4, 60), (8, 98), (16, 100)])
        return 32

    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _: True)
    monkeypatch.setattr(ts.autobatching, "estimate_max_memory_scaler", measure)
    assert ts.Batching(metric="n_atoms").plan(state, models).batches == (
        (4,),
        (0, 1),
        (2, 3),
    )
    assert ts.Batching(max_atoms=32).plan(state, models).batches == ((0, 1, 2, 3, 4),)


@pytest.mark.parametrize("n_devices", [1, 2])
def test_late_arrivals_record_their_input_at_step_zero(n_devices: int) -> None:
    """Systems that join survivors of a batch start their recording from their input."""
    state = ar_state([(2, 2, 1), (1, 1, 1), (2, 1, 1)] * 3)
    models = make_replicas(n_devices)
    record = in_memory(every(1000, qty.potential_energy))
    with pytest.warns(UserWarning, match="without converging"):
        ts.optimize(
            state.clone(),
            models if n_devices > 1 else models[0],
            optimizer=ts.Optimizer.fire,
            # the small systems retire at once, the large ones never
            convergence_fn=lambda batch, _last: batch.n_atoms_per_system <= 8,
            max_steps=4,
            steps_between_swaps=1,
            batching=ts.Batching(max_atoms=24),
            trajectory=record,
        )
    for result, props in zip(record.results, ts.static(state, models[0]), strict=True):
        energy = result["potential_energy"]
        assert energy.steps[0] == 0
        assert float(energy.values[0]) == pytest.approx(float(props["potential_energy"]))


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
    costs: list[float], n_models: int, expected: tuple[tuple[int, ...], ...]
) -> None:
    """Without a limit on the CPU, every replica gets one batch of about equal work."""
    state = ar_state([(1, 1, 1)] * len(costs))
    policy = ts.Batching(metric=lambda _batch: costs, limit=max(sum(costs), 1.0))
    assert policy.plan(state, make_replicas(n_models)).batches == expected


def test_fractional_cost_at_capacity() -> None:
    """Packing and dispatch agree on 6 additions of 0.1 at a 0.6 limit."""
    state = ar_state([(1, 1, 1)] * 18)
    models = make_replicas(2)
    policy = ts.Batching(metric=lambda batch: [0.1] * batch.n_groups, limit=0.6)
    assert len(ts.static(state, models, batching=policy)) == 18


def test_survivor_predictions_during_refill() -> None:
    """Initializing arrivals must not overwrite live gradients on the same worker."""
    ready = threading.Event()

    class Cached(LennardJonesModel):
        def __init__(self) -> None:
            super().__init__(dtype=DTYPE)
            self.forces = torch.empty(8, 3, dtype=DTYPE)
            self.calls = 0

        def forward(self, state: SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
            if threading.current_thread().name.startswith("torch_sim_device"):
                self.calls += 1
                if state.n_atoms == 8 and self.calls == 2:
                    assert ready.wait(10)
                if self.calls == 3 and state.n_atoms == 4:
                    ready.set()
            buffer = self.forces[: state.n_atoms]
            buffer.copy_(-state.positions)
            return {"energy": torch.zeros(state.n_systems, dtype=DTYPE), "forces": buffer}

    state = ar_state([(1, 1, 1), (2, 1, 1), (1, 1, 1)])
    state.positions.copy_((state.system_idx + 1)[:, None])
    with pytest.warns(UserWarning, match="3 of 3"):
        result = ts.optimize(
            state,
            [Cached(), Cached()],
            optimizer=ts.Optimizer.gradient_descent,
            batching=ts.Batching(max_atoms=8),
            pos_lr=0.01,
            max_steps=2,
            steps_between_swaps=1,
            convergence_fn=lambda batch, _prev: torch.zeros(
                batch.n_systems, dtype=torch.bool
            ),
        )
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
            make_replicas(1)[0],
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
