"""Runners spreading autobatched work over several devices."""

import functools
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DTYPE
from torch_sim import multi_device
from torch_sim.autobatching import BinningAutoBatcher, InFlightAutoBatcher
from torch_sim.enhanced_sampling import (
    exchange_acceptance,
    parallel_tempering,
    replica_ladder,
)
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.neighbors import torch_nl_linked_cell, torchsim_nl
from torch_sim.recording import every, frames, in_memory, per_system, to_file
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState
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
            if self.n_calls == self.fail_on_call:
                raise RuntimeError("device failure")
            if self.barrier is not None:
                barrier, self.barrier = self.barrier, None
                barrier.wait()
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


def test_integrate_matches_one_device(tmp_path: Path) -> None:
    """Langevin MD over three replicas equals one device, also when it resumes from the
    returned state and files: per-system temperatures, timesteps and gammas, random
    seeds and trajectory files follow their systems.
    """
    # several systems per batch, batched and seeded as on a single device
    state = ar_state([(3, 2, 1), (2, 2, 2), (3, 3, 1), (2, 2, 2)] * 2)
    n_systems = state.n_systems
    kwargs: dict[str, Any] = {
        "integrator": ts.Integrator.nvt_langevin,
        "n_steps": 3,
        "temperature": torch.linspace(100, 400, n_systems),
        "timestep": torch.linspace(0.001, 0.004, n_systems),
        "gamma": torch.linspace(5, 20, n_systems),
    }
    replicas = make_replicas()
    results, filenames = [], []
    for model, name in ((replicas[0], "one"), (share_barrier(replicas), "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(n_systems)]
        schedules = frames(every=2), every(3, qty.kinetic_energy, include_final=False)
        md_state: SimState = state.clone()
        torch.manual_seed(0)
        for mode in ("w", "a"):
            batcher = BinningAutoBatcher(
                replicas[0], memory_scales_with="n_atoms", max_memory_scaler=72
            )
            md_state = ts.integrate(
                md_state,
                model,
                **kwargs,
                autobatcher=batcher,
                trajectory=to_file(files, *schedules, mode=mode),
            )
        results.append(md_state)
        filenames.append(files)
    assert all(replica.n_calls > 1 for replica in replicas)
    assert_same_states(results[1], results[0], atol=0)
    torch.testing.assert_close(
        results[1].rng.get_state(), results[0].rng.get_state(), rtol=0, atol=0
    )
    assert_same_files(filenames[1], filenames[0], atol=0)
    with TorchSimTrajectory(filenames[1][0]) as traj:
        assert traj.get_steps("positions").tolist() == [0, 2, 3, 4, 6]


def test_parallel_tempering_matches_one_device() -> None:
    """Ladders stay whole on the device they run on, so their exchanges, walkers and
    in-memory samples equal those of one device.
    """
    ladders, temperatures = replica_ladder(
        ar_state([(2, 2, 1), (3, 1, 1)] * 3), [20, 25, 31]
    )
    walker = per_system(lambda state: state.replica_walker, name="walker")
    replicas = make_replicas()
    results, samples = [], []
    for model in (replicas[0], share_barrier(replicas)):
        log = in_memory(every(1, walker, qty.potential_energy))
        torch.manual_seed(0)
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
                autobatcher=BinningAutoBatcher(
                    replicas[0], memory_scales_with="n_atoms", max_memory_scaler=50
                ),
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
    """Static properties and files over three replicas equal those of one device,
    in input order, with several systems per batch.
    """
    state = ar_state([(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)] * 3)
    replicas = make_replicas()
    results, filenames = [], []
    for model, name in ((replicas[0], "one"), (share_barrier(replicas), "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        batcher = BinningAutoBatcher(
            replicas[0], memory_scales_with="n_atoms", max_memory_scaler=40
        )
        results.append(
            ts.static(
                state.clone(),
                model,
                autobatcher=batcher,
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


def test_optimize_matches_one_device(tmp_path: Path) -> None:
    """FIRE with a cell filter over three replicas, sharing the in-flight queue, equals
    one device for systems that converge at different steps, with per-group settings
    and trajectory files.
    """
    state = ar_state([(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)] * 3)
    # the largest, most rattled systems first, so later ones retire before them
    state = state[list(reversed(range(state.n_systems)))]
    max_step = torch.linspace(0.05, 0.2, state.n_systems)
    replicas = make_replicas()
    results, filenames = [], []
    for model, name in ((replicas[0], "one"), (share_barrier(replicas), "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(state.n_systems)]
        batcher = InFlightAutoBatcher(
            replicas[0], memory_scales_with="n_atoms", max_memory_scaler=60
        )
        results.append(
            ts.optimize(
                state.clone(),
                model,
                optimizer=ts.Optimizer.fire,
                cell_filter=ts.CellFilter.frechet,
                max_step=max_step,
                convergence_fn=ts.generate_force_convergence_fn(1e-3),
                autobatcher=batcher,
                trajectory=to_file(files, frames(every=5)),
            )
        )
        filenames.append(files)
    # each replica initialized one of three batches, then stepped in-flight batches
    assert all(replica.n_calls > 2 for replica in replicas)
    assert_same_states(results[1], results[0], atol=1e-12)
    assert_same_files(filenames[1], filenames[0], atol=1e-12)


def test_optimize_resumes_like_one_device(tmp_path: Path) -> None:
    """A run stopped by max_steps and its continuation on the same files equal one
    device, also in the number of unconverged systems, and every replica gets systems
    even if one could hold them all.
    """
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
                    autobatcher=InFlightAutoBatcher(
                        replicas[0], memory_scales_with="n_atoms", max_memory_scaler=1000
                    ),
                    trajectory=to_file(files, frames(every=2), mode=mode),
                )
        results.append(opt_state)
        filenames.append(files)
    assert all(replica.n_calls >= 10 for replica in replicas)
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
    """A replica failing mid-run raises its error in the caller, the other devices
    stop at their next step, and every trajectory file is closed.
    """
    state = ar_state([(2, 2, 1)] * 6)
    replicas = share_barrier(make_replicas())
    replicas[1].fail_on_call = 2  # its second batch or step, in a worker
    n_steps = 200
    runs: dict[str, Callable[..., object]] = {
        "integrate": functools.partial(
            ts.integrate,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=n_steps,
            temperature=300,
            timestep=0.002,
            autobatcher=BinningAutoBatcher(
                replicas[0], memory_scales_with="n_atoms", max_memory_scaler=32
            ),
        ),
        "optimize": functools.partial(
            ts.optimize,
            optimizer=ts.Optimizer.fire,
            max_steps=n_steps,
            convergence_fn=lambda state, _energy: torch.zeros(  # never converges
                state.n_systems, dtype=torch.bool
            ),
            autobatcher=InFlightAutoBatcher(
                replicas[0], memory_scales_with="n_atoms", max_memory_scaler=32
            ),
        ),
        "static": functools.partial(
            ts.static,
            autobatcher=BinningAutoBatcher(
                replicas[0], memory_scales_with="n_atoms", max_memory_scaler=16
            ),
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
shared_scale = torch.ones(1)
replica_cases: dict[str, tuple[Any, type[Exception] | None, str]] = {
    # empty tensors all report address 0, but share no memory
    "empty_weights": ([BufferLJ(torch.ones(0)), BufferLJ(torch.ones(0))], None, ""),
    "cpu_twice": ([lj(), lj()], None, ""),
    "empty": ([], TypeError, "non-empty list or tuple"),
    "module_list": (torch.nn.ModuleList([lj(), lj()]), TypeError, "ModuleList"),
    "not_a_model": ([lj(), "cpu"], TypeError, "must be a ModelInterface"),
    "same_object": ([shared, shared], ValueError, "its own model object"),
    "dtype": ([lj(), lj(dtype=torch.float32)], ValueError, "share their dtype"),
    "outputs": ([lj(), lj(compute_stress=True)], ValueError, "compute_stress"),
    "type": ([lj(), BufferLJ(torch.ones(1))], ValueError, "all be LennardJonesModel"),
    "same_gpu": ([lj_on("cuda:0"), lj_on("cuda:0")], ValueError, "one replica only"),
    "mps_first": ([lj_on("mps"), lj()], ValueError, "MPS replica can't come first"),
    "shared_weights": (
        [BufferLJ(shared_scale), BufferLJ(shared_scale)],
        ValueError,
        "must not share weights",
    ),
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
    """Replicas must be distinct models of one kind, each with weights of its own on a
    device of its own (unless that device is the CPU).
    """
    if error is None:
        assert multi_device.as_replicas(models, autobatcher=True) == models
        return
    with pytest.raises(error, match=match):
        multi_device.as_replicas(models, autobatcher=True)


@pytest.mark.parametrize("runner", ["integrate", "optimize", "static"])
def test_runners_reject_unsupported_multi_device_setups(runner: str) -> None:
    """Several replicas need an autobatcher, which rules out stop_when and stateful
    quantities, and run without active torch function modes, which threads don't
    inherit.
    """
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
    batcher_cls = InFlightAutoBatcher if runner == "optimize" else BinningAutoBatcher
    batcher: Any = batcher_cls(
        replicas[0], memory_scales_with="n_atoms", max_memory_scaler=8
    )
    with pytest.raises(ValueError, match="need an autobatcher"):
        run(state, replicas, autobatcher=False)
    stateful = per_system(lambda state: state.energy, name="sum", stateful=True)
    with pytest.raises(ValueError, match=r"(?i)stateful quantities"):
        run(
            state,
            replicas,
            autobatcher=batcher,
            trajectory=in_memory(every(1, stateful)),
        )
    if runner == "integrate":
        with pytest.raises(ValueError, match=r"stop_when requires .* a single model"):
            run(state, replicas, autobatcher=batcher, stop_when=lambda _state: True)
    with torch.device("cpu"), pytest.raises(RuntimeError, match="torch function modes"):
        run(state, replicas, autobatcher=batcher)


def test_warm_up_precedes_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Before any worker starts, the caller's thread runs each replica and the default
    neighbor list, for periodic and open systems. Warp fails, and stays broken, when
    threads load a kernel at once, which happens in some fresh processes only.
    """
    events: list[tuple[str, object]] = []

    def neighbors(*args: Any) -> Any:
        assert threading.current_thread() is threading.main_thread()
        events.append(("neighbors", bool(args[2].all())))
        return torchsim_nl(*args)

    class Logged(LennardJonesModel):
        def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            assert threading.current_thread() is threading.main_thread()
            events.append(("model", None))
            return super().forward(state, **kwargs)

    monkeypatch.setattr(multi_device, "torchsim_nl", neighbors)
    multi_device.run_workers(
        [Logged(), Logged()],
        lambda _model, _record: events.append(("work", None)),
        ar_state([(1, 1, 1)]),
        None,
    )
    warm_up = [("model", None), ("neighbors", True), ("neighbors", False)]
    assert events == [*warm_up, *warm_up, ("work", None), ("work", None)]


def test_workers_compile_nothing() -> None:
    """Workers run batches of new shapes without compiling: while Dynamo compiles in
    one thread, host-only code of the default neighbor list fails in the others.
    """
    torch._dynamo.reset()  # forget shapes that earlier tests compiled
    state = ar_state([(1, 1, 1), (2, 1, 1), (2, 2, 1), (3, 1, 1), (3, 2, 1)] * 2)
    replicas = make_replicas()
    batcher = BinningAutoBatcher(
        replicas[0], memory_scales_with="n_atoms", max_memory_scaler=30
    )
    props = ts.static(state, replicas, autobatcher=batcher)
    expected = ts.static(state, replicas[0])
    for actual, ref in zip(props, expected, strict=True):
        torch.testing.assert_close(actual["potential_energy"], ref["potential_energy"])


@pytest.mark.parametrize(
    "mode",
    [torch.no_grad, torch.inference_mode, functools.partial(torch.autocast, "cpu")],
)
def test_workers_inherit_thread_local_modes(mode: Callable[[], Any]) -> None:
    """Workers run in the caller's grad, inference and autocast modes, which are
    thread-local.
    """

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
        results = multi_device.run_workers(replicas, modes, ar_state([(1, 1, 1)]), None)
    assert results == [expected] * 2


def test_probe_model_picks_gpu_with_least_free_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The memory limit is estimated on the GPU with the least free memory, which the
    limit then fits on every device, and on the primary off CUDA.
    """
    free = {torch.device("cuda", 0): 30, torch.device("cuda", 1): 10}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free[device], 40))
    models = [lj_on("cuda:0"), lj_on("cuda:1")]
    assert multi_device.probe_model(models) is models[1]
    cpu_models = [lj(), lj()]
    assert multi_device.probe_model(cpu_models) is cpu_models[0]


class Params(NamedTuple):
    scale: torch.Tensor
    shift: float


@dataclass(frozen=True)
class Converted:
    scale: torch.Tensor
    inits: ClassVar[list[int]] = []

    def __post_init__(self) -> None:
        self.inits.append(1)  # e.g. a unit conversion, which must run once


def test_to_device_copies_only_what_moves() -> None:
    """Values already on the device pass through as they are, and moved ones keep their
    type, without running dataclass initializers again or modifying the caller's.
    """
    value = {"params": Params(torch.ones(2), 1.0), "conv": Converted(torch.ones(1))}
    value["tags"] = ["label"]
    assert multi_device.to_device(value, torch.device("cpu")) is value
    moved = multi_device.to_device(value, torch.device("meta"))
    assert type(moved["params"]) is Params
    assert moved["params"].shift == 1.0
    assert type(moved["conv"]) is Converted
    assert Converted.inits == [1]
    assert moved["params"].scale.is_meta
    assert moved["conv"].scale.is_meta
    assert moved["tags"] is value["tags"]
    assert value["params"].scale.device.type == "cpu"
    assert value["conv"].scale.device.type == "cpu"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_state_to_device_continues_random_stream() -> None:
    """A state moved to another GPU draws the noise it would draw on the first."""
    state = ar_state([(1, 1, 1)]).to(torch.device("cuda", 0))
    state.rng = torch.Generator(state.device).manual_seed(7)
    moved = multi_device.state_to_device(state, torch.device("cuda", 1))
    expected = torch.randn(4, generator=state.rng, device=state.device)
    drawn = torch.randn(4, generator=moved.rng, device=moved.device)
    assert torch.equal(drawn.cpu(), expected.cpu())


def accelerator_pairs() -> list[tuple[str, str]]:
    """Pairs of different devices on this machine: two GPUs, or the CPU and MPS."""
    if torch.cuda.device_count() >= 2:
        return [("cuda:0", "cuda:1")]
    if torch.backends.mps.is_available():
        return [("cpu", "mps")]
    return []


@pytest.mark.skipif(not accelerator_pairs(), reason="needs two different devices")
@pytest.mark.parametrize("devices", accelerator_pairs())
def test_runners_on_real_devices_match_one_device(
    devices: tuple[str, str], tmp_path: Path
) -> None:
    """On two real devices, every batch, setting and random stream reaches the device
    it runs on, and the runners match the first device alone.
    """
    dtype = torch.float32 if "mps" in devices else torch.float64
    atol = 1e-4 if "mps" in devices else 1e-10
    state = ar_state([(3, 2, 1), (2, 2, 2), (3, 3, 1), (2, 2, 2)], dtype=dtype)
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

    def batcher(cls: type) -> Any:
        return cls(replicas[0], memory_scales_with="n_atoms", max_memory_scaler=36)

    # Generators of different device types draw different streams from one seed, so
    # those compare deterministic MD (NVE from rest), and GPUs compare Langevin MD.
    md_kwargs: dict[str, Any]
    if replicas[0].device.type == replicas[1].device.type:
        md_kwargs = {
            "integrator": ts.Integrator.nvt_langevin,
            "temperature": torch.linspace(100, 400, n_systems),
            "gamma": torch.linspace(5, 20, n_systems),
        }
    else:
        md_kwargs = {"integrator": ts.Integrator.nve, "temperature": 0.0}
    for model, name in ((replicas[0], "one"), (replicas, "many")):
        files = [tmp_path / f"{name}_{idx}.h5" for idx in range(n_systems)]
        torch.manual_seed(0)
        md = ts.integrate(
            state.clone(),
            model,
            **md_kwargs,
            n_steps=6,
            timestep=torch.linspace(0.001, 0.004, n_systems),
            autobatcher=batcher(BinningAutoBatcher),
            trajectory=to_file(files, frames(every=2, velocities=True)),
        )
        relaxed = ts.optimize(
            state.clone(),
            model,
            optimizer=ts.Optimizer.fire,
            max_step=torch.linspace(0.05, 0.2, n_systems),
            autobatcher=batcher(InFlightAutoBatcher),
        )
        props = ts.static(state.clone(), model, autobatcher=batcher(BinningAutoBatcher))
        if name == "one":
            expected = md, relaxed, props, files
            continue
        assert md.device == relaxed.device == props[0]["potential_energy"].device
        assert md.device == primary
        assert all(replica.n_calls > 0 for replica in replicas)
        assert_same_states(md, expected[0], atol=atol)
        assert_same_states(relaxed, expected[1], atol=atol)
        for sys_props, ref in zip(props, expected[2], strict=True):
            for key in ref:
                torch.testing.assert_close(sys_props[key], ref[key], rtol=0, atol=atol)
        assert_same_files(files, expected[3], atol=atol)
