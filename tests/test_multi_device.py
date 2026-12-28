"""Models in processes of their own, and runners that spread batches over them."""

import copy
import functools
import gc
import itertools
import math
import multiprocessing
import operator
import os
import pickle  # noqa: S403
import signal
import subprocess  # noqa: S404
import sys
import time
import types
import weakref
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch

import torch_sim as ts
from tests.conftest import DTYPE, ar_state, assert_same_files, assert_same_states
from tests.test_batched_runs import assert_same_run
from torch_sim import _multi_device
from torch_sim.autobatching import _Budget, _fits, _sweep
from torch_sim.constraints import FixAtoms
from torch_sim.enhanced_sampling import (
    exchange_acceptance,
    parallel_tempering,
    replica_ladder,
)
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.process import (
    _SETTINGS,
    ProcessModel,
    _check_stop,
    _result_of,
    _run_on_each,
    _Stopped,
)
from torch_sim.neighbors import torch_nl_linked_cell
from torch_sim.recording import every, frames, in_memory, per_system, to_file
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState, _draw


SPAWN = multiprocessing.get_context("spawn")


class Replica(LennardJonesModel):
    """Argon LJ that counts its calls and can reuse its output buffers. ``set_up`` has its
    next call wait for the other replicas, so that a fast one can't take all the work,
    a given call fail, and calls above a load run out of memory."""

    def __init__(
        self,
        barrier: Any = None,
        device: str = "cpu",
        dtype: torch.dtype = DTYPE,
        *,
        reuse_outputs: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            sigma=3.405,
            epsilon=0.0104,
            cutoff=2.5 * 3.405,
            compute_stress=True,
            device=torch.device(device),
            dtype=dtype,
            **kwargs,
        )
        self.barrier, self.reuse_outputs = barrier, reuse_outputs
        self.outputs: dict[str, torch.Tensor] = {}
        self.set_up(n_replicas=1)

    def set_up(
        self, n_replicas: int = 3, fail_on: int = 0, capacity: float = math.inf
    ) -> None:
        """Reset the counts and set what the next calls of a run do."""
        self.wait, self.fail_on, self.capacity = n_replicas > 1, fail_on, capacity
        self.n_calls = self.n_failed = self.most_atoms = 0

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Evaluate LJ, unless the call is set up to fail."""
        self.n_calls += 1
        self.most_atoms = max(self.most_atoms, state.n_atoms)
        if self.wait:
            self.wait = False
            self.barrier.wait()
        if self.n_calls == self.fail_on:
            raise RuntimeError("device failure")
        # grows faster with a system's size than the cost LJ reports for batching
        if (state.n_atoms_per_system**1.5).sum() > self.capacity:
            self.n_failed += 1
            raise RuntimeError("CUDA error: out of memory")
        output = super().forward(state, **kwargs)
        if not self.reuse_outputs:
            return output
        return {
            key: self.outputs.setdefault(key, value.clone())
            .resize_(value.shape)
            .copy_(value)[:]
            for key, value in output.items()
        }


n_calls = operator.attrgetter("n_calls")


@pytest.fixture(scope="module")
def pool() -> Iterator[list[ProcessModel]]:
    """Three replicas in processes of their own, shared by this module's tests."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # so that reductions don't depend on thread load
    with SPAWN.Manager() as manager:  # whose barriers pickle
        make_model = functools.partial(
            Replica, manager.Barrier(3, timeout=30), reuse_outputs=True
        )
        models = [ProcessModel(make_model) for _ in range(3)]
        yield models
        for model in models:
            model.close()
    torch.set_num_threads(n_threads)


def never_converged(state: SimState) -> torch.Tensor:
    """No system converges."""
    return torch.zeros(state.n_systems, dtype=torch.bool, device=state.device)


RUNS: dict[str, Callable[..., Any]] = {
    "integrate": functools.partial(
        ts.integrate,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=5,
        temperature=100,
        timestep=0.002,
    ),
    "optimize": functools.partial(
        ts.optimize,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(1e-3),
    ),
    "static": ts.static,
}
each_runner = pytest.mark.parametrize("runner", RUNS)
# a large system ends a first batch early, which smaller ones then join
MIXED_SIZES = [(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)] * 3


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@pytest.mark.parametrize("n_replicas", [1, 3])
@each_runner
def test_replicas_match_a_model_in_this_process(
    runner: str,
    n_replicas: int,
    tmp_path: Path,
    pool: list[ProcessModel],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs in batches give the results and files of a model in this process, also when
    they resume, and draw one progress bar here."""
    replies: list[tuple[bool, Any]] = []

    def record_reply(future: Any) -> tuple[bool, Any]:
        replies.append(_result_of(future))
        return replies[-1]

    monkeypatch.setattr(_multi_device, "_result_of", record_reply)
    monkeypatch.chdir(tmp_path)  # after the replicas started in another directory
    state = ar_state(MIXED_SIZES)
    state.seed(0)
    per_system_values = torch.linspace(0.05, 0.2, state.n_systems)
    first_kwargs: dict[str, Any] = {
        "integrate": {"temperature": 1000 * per_system_values},
        "optimize": {
            "cell_filter": "frechet",
            "max_step": per_system_values,
            "max_steps": 5,
        },
    }.get(runner, {})
    schedules = frames(every=2), every(3, qty.max_force)
    metadata = {"label": "argon"}  # held in a mapping that doesn't pickle
    replicas = pool if n_replicas > 1 else pool[0]
    batching: Any = ts.Batching(max_atoms=48)
    if runner != "optimize":  # the same batches for both, however many replicas
        batching = batching.plan(state, replicas)
    results, filenames = [], []
    for model in (Replica(), replicas):
        name = type(model).__name__
        files: Any = [Path(f"{name}_{idx}.h5") for idx in range(state.n_systems)]
        if (model is replicas) == (n_replicas > 1):  # one run writes a shared file
            files = Path(f"{name}.h5")
        result: Any = state
        for mode in "w" if runner == "static" else "wa":
            _run_on_each(pool, Replica.set_up, n_replicas)
            with (tmp_path / name).open("w") as bar:  # which doesn't pickle
                result = RUNS[runner](
                    result,
                    model,
                    batching=batching,
                    trajectory=to_file(files, *schedules, mode=mode, metadata=metadata),
                    pbar={"disable": False, "file": bar},
                    **first_kwargs if mode == "w" else {},
                )
        results.append(result)
        filenames.append(files)
    # A system's last bits depend on the systems that share its batch, which in optimize
    # depend on timing, as any replica may take a waiting system.
    atol = 1e-12 if runner == "optimize" else 0
    assert_same_run(results[1], results[0], atol)
    assert_same_files(filenames[1], filenames[0], atol)
    assert max(_run_on_each(pool, operator.attrgetter("most_atoms"))) <= 48
    progress = (tmp_path / name).read_text()
    assert "12/12" in progress
    assert "Batch systems" not in progress
    if runner == "optimize":  # a state per system would take the caller long to unpack
        finished = [value[1] for ended, value in replies if not ended and value[1]]
        assert all(isinstance(done.state, SimState) for done in finished)
        # the run and its resumption
        assert sum(done.state.n_systems for done in finished) == 2 * state.n_systems


def is_large(state: SimState) -> torch.Tensor:
    """Systems of 32 atoms."""
    return state.n_atoms_per_system == 32


@pytest.mark.filterwarnings("ignore:.*stopped early")
@pytest.mark.parametrize("runner", ["integrate", "optimize"])
def test_replicas_stop_systems_and_pass_on_finished_ones(
    runner: str, pool: list[ProcessModel], tmp_path: Path
) -> None:
    """Conditions hold in the replicas' processes, while the callback runs in this one and
    needn't pickle. A shared file has every system up to its last step."""
    state = ar_state(MIXED_SIZES)
    state.seed(0)
    _run_on_each(pool, Replica.set_up)
    ends: list[dict[int, tuple[int, str]]] = []
    results = []
    for model, name in ((Replica(), "here"), (pool, "replicas")):
        finished: list[ts.FinishedSystems[Any]] = []
        result = RUNS[runner](
            state,
            model,
            batching=ts.Batching(max_atoms=48),
            trajectory=to_file(tmp_path / f"{name}.h5", frames(every=2)),
            stop_when={"large": is_large},
            on_finish=lambda done, finished=finished: finished.append(done),
        )
        results.append(result)
        ends.append({})
        for done in finished:
            assert_same_states(done.state, result[done.system_indices], 0)
            ends[-1] |= dict(
                zip(
                    done.system_indices,
                    zip(done.steps, done.reasons, strict=True),
                    strict=True,
                )
            )
        with ts.BatchTrajectory(tmp_path / f"{name}.h5") as batch:
            last_steps = [ends[-1][idx][0] for idx in range(state.n_systems)]
            assert batch.last_written_steps == last_steps
    assert ends[1] == ends[0]
    first_check = 0 if runner == "integrate" else 5
    for idx, large in enumerate(is_large(state).tolist()):
        step, reason = ends[0][idx]
        assert (step == first_check, reason == "large") == (large, large)
    assert_same_run(results[1], results[0], atol=1e-12)


@each_runner
def test_out_of_memory_calls_run_again_in_chunks(
    runner: str, pool: list[ProcessModel]
) -> None:
    """Batches too large for the replicas give the same results and warn here."""
    state = ar_state(MIXED_SIZES)
    state.seed(0)
    kwargs: dict[str, Any] = {"batching": ts.Batching(max_atoms=72)}
    if runner == "integrate":
        npt = ts.Integrator.npt_langevin
        kwargs |= {"integrator": npt, "external_pressure": 1e-4}
    expected = RUNS[runner](state, Replica(), **kwargs)
    # a 32-atom system alone has a load of 181, batches of 72 atoms up to 385
    _run_on_each(pool, Replica.set_up, 3, 0, 195)
    with pytest.warns(UserWarning, match="ran out of memory on cpu") as caught:
        result = RUNS[runner](state, pool, **kwargs)
    assert_same_run(result, expected, atol=1e-12)
    n_failed = _run_on_each(pool, operator.attrgetter("n_failed"))
    assert all(n_failed), n_failed
    warned = {(str(entry.message).split(" model")[0], entry.filename) for entry in caught}
    assert warned == {(str(count), __file__) for count in n_failed}


def replica_walker(state: SimState) -> torch.Tensor:
    """The walker in each replica of a ladder."""
    return state.replica_walker


def test_parallel_tempering_matches_a_model_in_this_process(
    pool: list[ProcessModel],
) -> None:
    """Ladders stay whole in a planned batch, and samples in memory come back."""
    ladders, temperatures = replica_ladder(
        ar_state([(2, 2, 1), (3, 1, 1)] * 3), [20, 25, 31]
    )
    ladders.seed(0)
    walker = per_system(replica_walker, name="walker")
    plan = ts.Batching(max_atoms=50).plan(ladders, pool)
    results, samples = [], []
    for model in (Replica(), pool):
        _run_on_each(pool, Replica.set_up)
        log = in_memory(every(1, walker, qty.potential_energy))
        results.append(
            RUNS["integrate"](
                ladders,
                model,
                integrator=parallel_tempering(
                    ts.Integrator.nvt_langevin, exchange_interval=2
                ),
                n_steps=8,
                temperature=temperatures,
                batching=plan,
                trajectory=log,
            )
        )
        samples.append(log.results)
    assert exchange_acceptance(results[0]).nansum() > 0
    assert_same_states(results[1], results[0], atol=0)
    for key, value in results[0].system_extras.items():
        torch.testing.assert_close(results[1].system_extras[key], value, rtol=0, atol=0)
    for series, expected in zip(*reversed(samples), strict=True):
        assert series.keys() == expected.keys() == {"walker", "potential_energy"}
        for name, (steps, values) in expected.items():
            assert series[name].steps.tolist() == steps.tolist() == list(range(9))
            assert torch.equal(series[name].values, values)


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
def test_unseeded_runs_follow_the_callers_seed(pool: list[ProcessModel]) -> None:
    """An unseeded state draws its noise from streams that the caller's generator seeds,
    not the generators of the processes, and stays unseeded."""
    state = ar_state([(1, 1, 1)] * 4)
    seeded = state.clone()
    seeded.seed()
    kT = 100 * ts.units.MetalUnits.temperature
    dt = 0.002 * ts.units.MetalUnits.time
    pair = (
        functools.partial(ts.nvt_langevin_init, kT=kT),
        functools.partial(ts.nvt_langevin_step, dt=dt, kT=kT),
    )
    relax = functools.partial(RUNS["optimize"], optimizer=pair, max_steps=2)
    for run in (RUNS["integrate"], relax):
        expected = run(seeded, Replica())
        for models in (pool[0], pool[:2]):
            torch.manual_seed(0)
            result = run(state, models)
            assert state._rng_streams is result._rng_streams is None
            # not to the last bit, which depends on the systems in a batch
            assert_same_states(result, expected, atol=1e-12)
    # optimizers draw nothing, so they leave the generator alone, here with a system
    # for one of two replicas
    before = torch.get_rng_state()
    RUNS["optimize"](state[:1], pool[:2], max_steps=2)
    assert torch.equal(torch.get_rng_state(), before)


@each_runner
def test_replica_failure_surfaces(
    runner: str, tmp_path: Path, pool: list[ProcessModel]
) -> None:
    """A replica's error reaches the caller, the others stop, all files are closed and
    every replica serves the next run."""
    # Three batches of two leave optimizer groups pending, which every swap asks for.
    # Static has no step to stop at, so it gets far more batches than it can run
    # before the stop reaches it.
    state = ar_state([(2, 2, 1)] * (240 if runner == "static" else 9))
    fail_on, most_calls, kwargs = {
        "integrate": (20, 5000, {"n_steps": 5000}),
        "optimize": (20, 5000, {"max_steps": 5000, "convergence_fn": never_converged}),
        "static": (1, 120, {}),
    }[runner]
    _run_on_each(pool, Replica.set_up)
    pool[1]._run_job(Replica.set_up, (3, fail_on))
    shared = tmp_path / "all.h5"
    files = [tmp_path / f"{idx}.h5" for idx in range(state.n_systems)]
    plan = to_file(shared if runner == "integrate" else files, frames(every=1))
    batching = ts.Batching(max_atoms=32)
    with pytest.raises(RuntimeError, match=r"^device failure$") as caught:
        RUNS[runner](state, pool, batching=batching, trajectory=plan, **kwargs)
    assert "in forward" in str(caught.value.__cause__)  # where it was raised
    assert sum(_run_on_each(pool, n_calls)) < most_calls
    if runner == "integrate":  # the samples before the failure are all in one file
        assert os.listdir(tmp_path) == [shared.name]
        with ts.BatchTrajectory(shared) as batch:
            assert sum(len(steps) for steps, _ in batch.get_series("positions")) > 20
    # HDF5 refuses to truncate a file that is still open
    with plan.open(state.n_systems):
        pass
    # with steps of its own, which a stop left over from the failed run would end
    assert RUNS["integrate"](state[:3], pool).n_systems == 3


def fail_first_or_later(_model: Any, _record: None, role: str, running: str) -> Generator:
    """Fail as "later" once the caller stops the job, or as "first" while that runs."""
    if role == "first":
        while not os.path.isfile(running):
            _check_stop()
            time.sleep(0.001)
        raise ValueError("first")
    open(running, "wb").close()
    try:
        for _ in range(10_000_000):  # not forever if nothing stops it
            _check_stop()
    except _Stopped:
        raise RuntimeError("later") from None
    yield


def test_first_failure_is_raised_with_later_ones_as_notes(
    pool: list[ProcessModel], tmp_path: Path
) -> None:
    """The failure that stopped the others is raised, whichever replica it came from."""
    running = f"{tmp_path}/running"
    args, answers = [("later", running), ("first", running)], [lambda _request: None] * 2
    with pytest.raises(ValueError, match="first") as error:
        _multi_device._run_jobs(pool[:2], fail_first_or_later, args, answers, None)
    assert error.value.__notes__[-1] == (
        "Another device also failed: RuntimeError('later')"
    )


def test_a_second_interrupt_does_not_wait_for_a_hung_model(
    pool: list[ProcessModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first Ctrl-C lets the models end their step, another one returns at once."""
    state = ar_state([(1, 1, 1)] * 2)
    with monkeypatch.context() as patch:
        wait = Mock(side_effect=KeyboardInterrupt)
        patch.setattr(_multi_device, "as_completed", wait)
        with pytest.raises(KeyboardInterrupt):
            ts.static(state, pool[:2])
    assert wait.call_count == 2
    assert len(ts.static(state, pool[:2])) == 2  # the models still serve later runs


class TwoPartError(Exception):
    """An error that pickles, but whose class needs two arguments to unpickle."""

    def __init__(self, first: str, second: str) -> None:
        super().__init__(f"{first} {second}")


def fail_to_unpickle(_model: Any) -> None:
    """Raise an error that doesn't unpickle in the caller."""
    raise TwoPartError("pickles but", "won't unpickle")


def echo(_model: Any, value: Any) -> Any:
    """What the job was given."""
    return value


def test_jobs_exchange_values_and_errors(pool: list[ProcessModel]) -> None:
    """Views travel without the rest of their storage, and errors that don't pickle, of
    a job or its settings, are raised here."""
    model = pool[0]
    sent = torch.arange(9.0)[3:5]
    received = model._run_job(echo, (sent,))
    assert torch.equal(received, sent)
    assert received.untyped_storage().nbytes() == sent.nbytes
    with pytest.raises(RuntimeError, match="TwoPartError: pickles but won't unpickle"):
        model._run_job(fail_to_unpickle, ())
    # an AttributeError before Python 3.14
    unpicklable = (pickle.PicklingError, AttributeError)
    with pytest.raises(unpicklable, match="local object") as caught:
        model._run_job(lambda _model: None, ())
    assert "has to pickle" in caught.value.__notes__[-1]
    assert model(ar_state([(1, 1, 1)]))["energy"].shape == (1,)  # still usable


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@each_runner
def test_failure_in_the_caller_closes_the_files(
    runner: str, tmp_path: Path, pool: list[ProcessModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run whose caller fails to hand out a batch or groups can be tried again."""
    state = ar_state([(1, 1, 1)] * 6)
    _run_on_each(pool, Replica.set_up)
    log = to_file([tmp_path / f"{idx}.h5" for idx in range(6)], frames(every=1))
    kwargs: dict[str, Any] = {"batching": ts.Batching(max_atoms=4), "trajectory": log}
    slice_systems, n_slices = ts.autobatching._slice_system_range, 0

    def fail_later(*args: Any) -> SimState:
        nonlocal n_slices
        n_slices += 1
        if n_slices > 4:
            raise ValueError("no more")
        return slice_systems(*args)

    with monkeypatch.context() as patch:
        patch.setattr(ts.autobatching, "_slice_system_range", fail_later)
        with pytest.raises(ValueError, match="no more"):
            RUNS[runner](state, pool, **kwargs)
    RUNS[runner](state, pool, **kwargs)


def torch_modes(_model: Any = None) -> tuple:
    """The grad, inference and autocast modes of the calling process."""
    return (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cpu"),
    )


@pytest.mark.parametrize(
    "mode",
    [torch.no_grad, torch.inference_mode, functools.partial(torch.autocast, "cpu")],
)
def test_jobs_run_in_the_callers_modes(
    mode: Callable[[], Any], pool: list[ProcessModel]
) -> None:
    """Jobs run in the caller's grad, inference and autocast modes."""
    with mode():
        assert _run_on_each(pool[:2], torch_modes) == [torch_modes()] * 2


def test_npt_constraint_warning_names_the_caller_of_integrate(
    pool: list[ProcessModel],
) -> None:
    """A warning that every replica raises is shown once, for the caller's line."""
    state = ar_state([(1, 1, 1)] * 2)
    state.constraints = [FixAtoms(atom_idx=torch.tensor([0, 4]))]
    npt = ts.Integrator.npt_langevin
    with pytest.warns(UserWarning, match="Constraints are present") as caught:
        RUNS["integrate"](state, pool[:2], integrator=npt, external_pressure=0.0)
    assert [warning.filename for warning in caught] == [__file__]


def system_energy(state: SimState) -> torch.Tensor:
    """Each system's energy, for a quantity that pickles by reference."""
    return state.energy


def test_runners_reject_what_replicas_cannot_run(
    pool: list[ProcessModel], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Replicas must be alike, on GPUs of their own and in processes of their own, which
    can't drive stateful quantities, whose files stay as they are, or stop together."""
    state = ar_state([(1, 1, 1)] * 2)
    local: Any = Replica()
    for models, error, match in (
        ([], TypeError, "non-empty sequence"),
        ([local, Replica()], TypeError, "must each be a ProcessModel"),
    ):
        with pytest.raises(error, match=match):
            ts.static(state, models)
    counter = per_system(system_energy, name="counter", stateful=True)
    files = [tmp_path / f"{idx}.h5" for idx in range(state.n_systems)]
    ts.static(state, Replica(), trajectory=to_file(files, frames(every=1)))
    earlier = [file.read_bytes() for file in files]
    for runner, models in itertools.product(RUNS, (pool[0], pool[:1], pool[:2])):
        with pytest.raises(ValueError, match=r"(?i)stateful quantities"):
            RUNS[runner](state, models, trajectory=to_file(files, every(1, counter)))
        assert [file.read_bytes() for file in files] == earlier
    first, second = (model._settings for model in pool[:2])
    for settings, name, value, match in (
        ([first], "dtype", torch.float32, "share their dtype"),
        ([first, second], "device", torch.device("cuda:0"), "one replica only"),
    ):
        with monkeypatch.context() as patch:
            for reported in settings:
                patch.setitem(reported, name, value)
            with pytest.raises(ValueError, match=match):
                _multi_device.as_replicas(pool[:2])


def test_process_model_reports_its_models_settings(
    pool: list[ProcessModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runners see the settings of the model the process built, and probe it there."""
    model = pool[0]
    settings = model._settings
    assert settings == {name: getattr(Replica(), name) for name in _SETTINGS}
    monkeypatch.setitem(settings, "conserves_momentum", False)  # noqa: FBT003
    for name, value in settings.items():
        assert getattr(model, name) == value, name
    assert _run_on_each([model], num_threads) == [torch.get_num_threads()] == [1]
    with pytest.raises((ValueError, RuntimeError)) as caught:  # nothing to probe
        _sweep(ar_state([(1, 1, 1)]), [model], [1.0], max_atoms=4)
    assert "in _sweep_groups" in str(caught.value.__cause__)


def test_runs_without_batching_probe_replicas_once(
    pool: list[ProcessModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Later runs of any kind reuse the memory limit that the first one found."""
    probes = []

    def probe(models: Any, job: Callable[..., Any], *args: Any) -> list[Any]:
        if job is not _fits:
            return _run_on_each(models, job, *args)
        probes.append(args)
        return [True] * len(models)

    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _model: True)
    monkeypatch.setattr(ts.autobatching, "_run_on_each", probe)
    _run_on_each(pool, Replica.set_up, 1)
    state = ar_state([(1, 1, 1)] * 6)
    for run in RUNS.values():
        run(state, pool)
        assert len(probes) == 1
    ts.static(state, pool, batching=ts.Batching())  # a new object probes again
    assert len(probes) == 2


def num_threads(_model: Any) -> int:
    """The number of threads torch runs on in a model's process."""
    return torch.get_num_threads()


def process_id(_model: Any) -> int:
    """The process a job runs in."""
    return os.getpid()


def test_closing_a_model_ends_its_run_in_another_thread() -> None:
    """Closing a model ends its run soon, and later uses raise."""
    state = ar_state([(1, 1, 1)] * 2)
    closed = ProcessModel(Replica)
    pid = closed._run_job(process_id, ())
    with ThreadPoolExecutor(1) as executor:
        run = executor.submit(RUNS["integrate"], state, closed, n_steps=20_000)
        while not (closed._pool._pending_work_items or run.done()):
            time.sleep(0.01)
        closed.close()
        with pytest.raises(RuntimeError, match=r"^The model's process was closed$"):
            run.result()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    with pytest.raises(RuntimeError, match=r"^The model's process was closed$"):
        closed(state)
    with pytest.raises(RuntimeError, match="only be shared between processes"):
        copy.deepcopy(closed)


def test_unusable_processes_fail_early() -> None:
    """A model that can't be built and a killed process raise, while Ctrl-C leaves the
    process to its caller."""
    unbuilt, killed = ProcessModel(functools.partial(int, 3)), ProcessModel(Replica)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Building the model raised Attr"):
            _ = unbuilt.device
    state = ar_state([(1, 1, 1)])
    pid = killed._run_job(process_id, ())
    os.kill(pid, signal.SIGINT)
    assert killed(state)["energy"].shape == (1,)
    os.kill(pid, signal.SIGKILL)
    for _ in range(2):
        with pytest.raises(BrokenProcessPool, match="terminated abruptly"):
            killed(state)


def sleep_job(_model: Any) -> None:
    """Hold the model's process for a while."""
    print("asleep", flush=True)
    time.sleep(60)


def test_process_exits_with_its_killed_caller() -> None:
    """A model's process ends soon after its caller is killed, also during a job."""
    script = (
        "from tests.test_multi_device import ProcessModel, Replica, sleep_job\n"
        "ProcessModel(Replica)._run_job(sleep_job, ())"
    )
    with subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[1],
        stdout=subprocess.PIPE,
        text=True,
    ) as caller:
        assert caller.stdout is not None
        # libraries may print to the same stream as they load
        assert any(line == "asleep\n" for line in caller.stdout)
        caller.kill()
        start = time.perf_counter()
        caller.stdout.read()  # until every process that can write to it has exited
    assert time.perf_counter() - start < 30


def test_quantities_pickle_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A decorated quantity pickles by name and unpickles where its module isn't
    imported yet."""
    data = pickle.dumps(qty.potential_energy)
    monkeypatch.delitem(sys.modules, qty.__name__)
    monkeypatch.setattr(ts.recording, "quantities", qty)  # the import replaces it too
    loaded = pickle.loads(data)  # noqa: S301
    assert loaded is sys.modules[qty.__name__].potential_energy
    assert loaded is not qty.potential_energy


@pytest.mark.parametrize(
    ("costs", "n_workers", "limit", "expected"),
    [
        # packing to capacity: batches of 10, 10 and 5
        ([6, 5, 4, 3, 2, 2, 2, 1], 2, 10, [[0], [1, 6], [2, 5], [3, 4, 7]]),
        # equal costs are cut into slices, not 3, 3, 3 and 1
        ([1] * 10, 2, 3, [[0, 1], [2, 3, 4], [5, 6], [7, 8, 9]]),
        # unequal costs that fit one batch per replica leave no small batch over
        ([2, *[1] * 6], 2, 8, [[0, 3, 5], [1, 2, 4, 6]]),
        # indivisible and free groups leave no replica idle
        ([1, 0, 0, 0], 4, 3, [[0], [1], [2], [3]]),
        ([0] * 5, 3, 3, [[0], [1, 2], [3, 4]]),
    ],
)
def test_batches_come_in_rounds_of_equal_work(
    costs: list[float], n_workers: int, limit: float, expected: list[list[int]]
) -> None:
    """Each replica gets as many batches of about equal work, so none idles at the end."""
    bins = _Budget(costs, limit, n_workers).pack()
    assert sorted(bins) == expected


needs_two_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="needs two GPUs"
)


@needs_two_gpus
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


def run_all(
    state: SimState, model: Any, batching: ts.Batching, max_steps: int, **md: Any
) -> list[Any]:
    """Run MD, a relaxation that doesn't converge and a static calculation."""
    final = ts.integrate(
        state.clone(), model, n_steps=5, timestep=0.002, batching=batching, **md
    )
    with pytest.warns(UserWarning, match="maximum number of steps"):
        relaxed = ts.optimize(
            state.clone(),
            model,
            optimizer=ts.Optimizer.fire,
            cell_filter="frechet",
            convergence_fn=ts.generate_force_convergence_fn(force_tol=0),
            max_steps=max_steps,
            batching=batching,
        )
    return [final, relaxed, ts.static(state.clone(), model, batching=batching)]


@needs_two_gpus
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
        ProcessModel(functools.partial(Replica, device=device, dtype=dtype))
        for device in devices
    ]
    sizes = [(3, 2, 1), (2, 2, 2), (1, 1, 1), (3, 3, 2), (2, 1, 1), (4, 2, 2)]
    if nearly_full:  # about 200 MB per GPU, of which the last has 128 MB left
        sizes = [(2 * nx, 2 * ny, 2 * nz) for nx, ny, nz in sizes] * 5 * len(devices)
    state = ar_state(sizes * 2, dtype=dtype)
    state.seed(0)
    # two float32 runs on one GPU already differ by 2e-4 eV for 576 atoms (nearly_full)
    atol = 1e-10 if dtype == torch.float64 else 1e-3 if nearly_full else 1e-4
    run = functools.partial(
        run_all,
        state,
        max_steps=12,
        integrator=ts.Integrator.npt_langevin,
        temperature=100,
        external_pressure=1e-4,
    )
    reference = Replica(device=devices[0], dtype=dtype)
    expected = run(reference, ts.Batching())
    hog = None
    if nearly_full:
        run(replicas, ts.Batching())  # loads the CUDA libraries, which take memory too
        free, _total = torch.cuda.mem_get_info(devices[-1])
        hog = torch.empty(free - 128 * 2**20, dtype=torch.uint8, device=devices[-1])
    batching = ts.Batching()
    allocated = []
    for _round in range(2):
        for result, ref in zip(run(replicas, batching), expected, strict=True):
            assert_same_run(result, ref, atol)
        del result, ref
        assert all(_run_on_each(replicas, n_calls))
        gc.collect()
        allocated.append([torch.cuda.memory_allocated(device) for device in devices])
    assert allocated[1] == allocated[0]
    if nearly_full:  # the GPU with the least free memory has the lowest limit
        limits = [
            min(probe.capacity for probe in batching._probes[replica].values())
            for replica in replicas
        ]
        assert limits.index(min(limits)) == len(replicas) - 1, limits
    del hog
    torch.cuda.empty_cache()  # or the GPU stays nearly full for later tests
    for replica in replicas:
        replica.close()


def peak_memory(model: Any) -> tuple[int, int]:
    """The peak memory the model's process allocated on its GPU, and what it holds
    once its cache is emptied."""
    torch.cuda.empty_cache()
    return (
        torch.cuda.max_memory_allocated(model.device),
        torch.cuda.memory_reserved(model.device),
    )


def cap_memory(model: Any, cap: float) -> None:
    """Cap the memory of the model's process on its GPU."""
    total = torch.cuda.mem_get_info(model.device)[1]
    torch.cuda.set_per_process_memory_fraction(cap / total, model.device)
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("n_devices", [1, 2])
def test_gpu_out_of_memory_runs_again_in_chunks(n_devices: int) -> None:
    """Batches above a GPU memory cap fail for real and match uncapped ones, also on
    every GPU at once."""
    devices = gpus()[:n_devices]
    if len(devices) < n_devices:
        pytest.skip("needs two GPUs")
    replicas = [
        ProcessModel(functools.partial(Replica, device=device)) for device in devices
    ]
    state = ar_state([(5, 5, 5)] * 48)
    state.seed(0)
    run = functools.partial(
        run_all,
        state,
        replicas,
        ts.Batching(max_atoms=state.n_atoms),
        max_steps=6,
        integrator=ts.Integrator.nvt_langevin,
        temperature=80,
    )
    expected = run()
    for replica in replicas:
        # room for a third of what its largest batch takes, so halves fail too
        peak, reserved = replica._run_job(peak_memory, ())
        replica._run_job(cap_memory, (reserved + peak / 3,))
    with pytest.warns(UserWarning, match="ran out of memory on cuda") as caught:
        results = run()
    # every runner failed and said so: MD, optimize after its step warning, static
    out_of_memory = [entry for entry in caught if "ran out of" in str(entry.message)]
    # replicas that failed equally often share a warning
    assert 3 <= len(out_of_memory) <= 3 * n_devices
    for result, reference in zip(results, expected, strict=True):
        assert_same_run(result, reference, atol=1e-10)
    for replica in replicas:
        replica.close()


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="needs a GPU or MPS",
)
def test_model_lets_go_of_a_result_before_the_next_batch() -> None:
    """A batch's result waits for the others on the CPU."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "mps")
    model: Any = types.SimpleNamespace(device=device)
    batches = [(ar_state([(1, 1, 1)], dtype=torch.float32), [idx]) for idx in range(3)]
    on_device: list[weakref.ref] = []

    def run_batch(_model: Any, batch: SimState, indices: list[int], _record: Any) -> Any:
        assert batch.device.type == device.type
        assert not any(ref() for ref in on_device)
        result = batch.clone()
        on_device.append(weakref.ref(result))
        yield indices, result

    results = _multi_device.map_batches([model], batches, run_batch, None, None)
    assert [indices for indices, _ in results] == [[0], [1], [2]]
    assert {result.device.type for _, result in results} == {"cpu"}


@needs_two_gpus
def test_runners_on_real_devices_match_one_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batches, settings and random streams reach the right one of two real GPUs,
    sliced on the CPU, not on the GPU holding the input."""
    state = ar_state([(3, 2, 1), (2, 2, 2), (3, 3, 1), (2, 2, 2)])
    state.seed(0)  # one device and several draw the same noise only from streams
    devices = gpus()[:2]
    manager, neighbors = SPAWN.Manager(), torch_nl_linked_cell
    barrier = manager.Barrier(2, timeout=30)
    replicas = [
        ProcessModel(
            functools.partial(Replica, barrier, device, neighbor_list_fn=neighbors)
        )
        for device in devices
    ]
    reference = Replica(device=devices[0], neighbor_list_fn=neighbors)
    n_systems = state.n_systems
    per_system_values = functools.partial(torch.linspace, steps=n_systems)
    files, expected_files = (
        [tmp_path / f"{name}_{idx}.h5" for idx in range(n_systems)]
        for name in ("many", "one")
    )
    runs: list[Callable[..., Any]] = [
        functools.partial(
            ts.integrate,
            integrator=ts.Integrator.nvt_langevin,
            temperature=per_system_values(100, 400),
            gamma=per_system_values(5, 20),
            n_steps=6,
            timestep=per_system_values(0.001, 0.004),
        ),
        # its step adds the per-system pressure to the stress on the batch's device
        functools.partial(
            ts.integrate,
            integrator=ts.Integrator.npt_langevin,
            n_steps=3,
            temperature=per_system_values(100, 400),
            timestep=0.002,
            external_pressure=per_system_values(0, 1e-4),
        ),
        functools.partial(
            ts.optimize,
            optimizer=ts.Optimizer.fire,
            max_step=per_system_values(0.05, 0.2),
        ),
        ts.static,
    ]
    sliced_from: list[SimState] = []
    slice_systems = ts.autobatching._slice_system_range

    def record_slice(source: SimState, *args: Any) -> SimState:
        sliced_from.append(source)
        return slice_systems(source, *args)

    monkeypatch.setattr(ts.autobatching, "_slice_system_range", record_slice)
    for run in runs:
        results = []
        for model, names in ((reference, expected_files), (replicas, files)):
            sliced_from.clear()
            _run_on_each(replicas, Replica.set_up)
            recorded = to_file(names, frames(every=2, velocities=True))
            kwargs = {"trajectory": recorded} if run is runs[0] else {}
            batching = ts.Batching(max_atoms=36)
            results.append(run(state.clone(), model, batching=batching, **kwargs))
        # the replicas get every batch from one copy on the CPU
        assert {source.device.type for source in sliced_from} == {"cpu"}
        assert len(set(map(id, sliced_from))) == 1
        assert all(_run_on_each(replicas, n_calls))
        assert_same_run(*results, atol=1e-10)  # on the first device, like the reference
    assert_same_files(files, expected_files, atol=1e-10)
    for replica in replicas:
        replica.close()
    manager.shutdown()
