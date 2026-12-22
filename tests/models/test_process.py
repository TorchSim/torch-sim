"""Tests for models that run in a process of their own."""

import copy
import functools
import os
import pickle  # noqa: S403
import signal
import subprocess  # noqa: S404
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from torch_sim.autobatching import estimate_max_memory_scaler
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.process import ProcessModel, ask
from torch_sim.recording import every, frames, in_memory, to_file
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory


DTYPE = torch.float64
make_lj = functools.partial(
    LennardJonesModel,
    sigma=3.405,
    epsilon=0.0104,
    cutoff=2.5 * 3.405,
    dtype=DTYPE,
    compute_stress=True,
)


class Cramped(LennardJonesModel):
    """LJ that runs out of memory on more than two systems, and on request fails or
    reports only whether it runs with grad enabled, which LJ needs."""

    conserves_momentum = False  # unlike LJ, so that callers have to ask

    def __init__(self) -> None:
        super().__init__(sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, dtype=DTYPE)

    def forward(self, state: SimState, **kwargs: object) -> dict[str, torch.Tensor]:
        """Fail like a full GPU above two systems, or as asked."""
        if kwargs.get("fail"):
            raise ValueError("asked to fail")
        if kwargs.get("modes"):
            enabled = torch.is_grad_enabled()
            return {"grad_enabled": torch.full((state.n_systems,), enabled)}
        if state.n_systems > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate")
        return super().forward(state)


class FailsOnLarge(LennardJonesModel):
    """LJ that raises on systems of more than four atoms after its first calls."""

    def __init__(self, n_calls: int = 0) -> None:
        super().__init__(sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, dtype=DTYPE)
        self.n_calls = n_calls

    def forward(self, state: SimState, **kwargs: object) -> dict[str, torch.Tensor]:
        """Raise on a large system once the first calls are made, else evaluate LJ."""
        self.n_calls -= 1
        if (state.n_atoms_per_system > 4).any() and self.n_calls < 0:
            raise ValueError("too large")
        return super().forward(state, **kwargs)


def system_energy(state: SimState) -> torch.Tensor:
    """Each system's energy, for a quantity that pickles by reference."""
    return state.energy


def argon(n_systems: int, *, seeded: bool = True) -> SimState:
    """Rattled argon supercells of one to two cells."""
    atoms = []
    for idx in range(n_systems):
        system = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((1 + idx % 2, 1, 1))
        system.rattle(0.02 * (1 + idx % 4), seed=idx)
        atoms.append(system)
    state = ts.io.atoms_to_state(atoms, torch.device("cpu"), DTYPE)
    if seeded:
        state.seed(11)
    return state


@pytest.fixture(scope="module")
def replicas() -> Iterator[list[ProcessModel]]:
    """Two LJ replicas in processes of their own, shared by this module's tests."""
    models = [ProcessModel(make_lj) for _ in range(2)]
    yield models
    for model in models:
        model.close()


class TwoPartError(Exception):
    """An error that pickles, but whose class needs two arguments to unpickle."""

    def __init__(self, first: str, second: str) -> None:
        super().__init__(f"{first} {second}")


def raise_two_part_error(_model: object) -> None:
    """Raise an error that doesn't unpickle in the caller."""
    raise TwoPartError("pickles but", "won't unpickle")


def model_name(model: object) -> str:
    """The class of the model a process built."""
    return type(model).__name__


def n_torch_threads(_model: object) -> int:
    """The number of threads torch runs on in a model's process."""
    return torch.get_num_threads()


def ask_caller(_model: object, name: str) -> object:
    """The caller's answer to a request."""
    return ask(name)


def refuse() -> None:
    """An answer that fails in the caller."""
    raise KeyError("refused")


def sleep_job(_model: object, seconds: float) -> None:
    """Hold the model's process for a while."""
    time.sleep(seconds)


def raise_if_called(*_args: object, **_kwargs: object) -> None:
    """Stand in for a per-call path that a run must not take."""
    raise AssertionError("called from the caller's process")


def run_on(runner: str, model: Any, state: SimState, trajectory: Any) -> Any:
    """Run a few steps of a runner on 12-atom batches."""
    batching = ts.Batching(max_atoms=12)
    if runner == "static":
        return ts.static(state, model, batching=batching, trajectory=trajectory)
    if runner == "optimize":
        return ts.optimize(
            state,
            model,
            optimizer=ts.Optimizer.fire,
            cell_filter=ts.CellFilter.frechet,
            max_steps=8,
            batching=batching,
            trajectory=trajectory,
        )
    return ts.integrate(
        state,
        model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=6,
        temperature=80,
        timestep=0.002,
        batching=batching,
        trajectory=trajectory,
    )


def assert_same_results(actual: Any, expected: Any, atol: float) -> None:
    """A run's final state, or properties of each system, match to within atol."""
    if isinstance(expected, list):
        for props, reference in zip(actual, expected, strict=True):
            assert props.keys() == reference.keys()
            for key in reference:
                torch.testing.assert_close(
                    props[key], reference[key], rtol=0, atol=atol, msg=key
                )
        return
    for name in ("positions", "momenta", "cell", "energy", "forces", "stress"):
        if hasattr(expected, name):
            torch.testing.assert_close(
                getattr(actual, name), getattr(expected, name), rtol=0, atol=atol
            )


def assert_same_files(actual: Any, expected: Any, names: list[str], atol: float) -> None:
    """Two recordings wrote the same steps, and values within atol, to their files."""
    for actual_name, expected_name in zip(
        actual.filenames, expected.filenames, strict=True
    ):
        with (
            TorchSimTrajectory(actual_name) as written,
            TorchSimTrajectory(expected_name) as reference,
        ):
            for name in names:
                np.testing.assert_array_equal(
                    written.get_steps(name), reference.get_steps(name)
                )
                np.testing.assert_allclose(
                    written.get_array(name), reference.get_array(name), rtol=0, atol=atol
                )


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@pytest.mark.parametrize(
    ("n_replicas", "recording"), [(2, "memory"), (2, "files"), (1, "files")]
)
@pytest.mark.parametrize("runner", ["integrate", "optimize", "static"])
def test_runs_match_in_process_models(
    replicas: list[ProcessModel],
    runner: str,
    n_replicas: int,
    recording: str,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replicas in processes of their own run whole batches, recording included, and
    give the results and samples of a model in this one."""
    state = argon(6)
    # Bit for bit where the batches are those of the model in this process. Which of
    # two replicas takes a waiting system as others converge depends on timing, and
    # a system's last bits on the systems that share its batch.
    atol = 1e-12 if (runner, n_replicas) == ("optimize", 2) else 0.0
    second = qty.max_force if runner != "static" else qty.volume
    # frames need files, and static records step zero only
    with_frames = recording == "files" and runner != "static"
    schedules = [every(2, qty.potential_energy, second)]
    if with_frames:
        schedules.append(frames(every=3))

    def recording_of(label: str) -> Any:
        if recording == "memory":
            return in_memory(*schedules)
        return to_file(
            [tmp_path / f"{label}-{idx}.h5" for idx in range(state.n_systems)],
            *schedules,
            metadata={"label": "argon"},
        )

    local_log, remote_log = recording_of("local"), recording_of("remote")
    local = run_on(runner, make_lj(), state, local_log)
    # the batches step in the replicas' processes, so nothing here calls a model
    monkeypatch.setattr(ProcessModel, "forward", raise_if_called)
    remote_models = replicas[:n_replicas] if n_replicas > 1 else replicas[0]
    assert_same_results(run_on(runner, remote_models, state, remote_log), local, atol)
    if recording == "files":
        names = ["potential_energy", "positions" if with_frames else "volume"]
        assert_same_files(remote_log, local_log, names, atol)
        return
    assert len(remote_log.results) == state.n_systems
    for actual, expected in zip(remote_log.results, local_log.results, strict=True):
        assert actual.keys() == expected.keys()
        assert expected
        for key, (steps, values) in expected.items():
            assert torch.equal(actual[key].steps, steps), key
            torch.testing.assert_close(actual[key].values, values, rtol=0, atol=atol)


@pytest.mark.parametrize("n_replicas", [1, 2])
def test_unseeded_runs_follow_the_callers_seed(
    replicas: list[ProcessModel], n_replicas: int
) -> None:
    """An unseeded state draws noise from streams seeded by the caller's generator,
    though a model's process has a generator of its own."""
    state = argon(4, seeded=False)
    settings: dict[str, Any] = {
        "integrator": ts.Integrator.nvt_langevin,
        "n_steps": 3,
        "temperature": 80,
        "timestep": 0.002,
        "batching": ts.Batching(max_atoms=12),
    }
    torch.manual_seed(0)
    streams = copy.copy(state)
    streams.seed()
    expected = ts.integrate(streams, make_lj(), **settings)
    models = replicas[:n_replicas] if n_replicas > 1 else replicas[0]
    for _ in range(2):
        torch.manual_seed(0)
        final = ts.integrate(state, models, **settings)
        assert torch.equal(final.positions, expected.positions)


def test_settings_come_from_the_model_process(replicas: list[ProcessModel]) -> None:
    """Runners see the settings of the model the process built."""
    reference = make_lj()
    names = ("device", "dtype", "compute_forces", "compute_stress", "conserves_momentum")
    for name in names:
        assert getattr(replicas[0], name) == getattr(reference, name), name
    assert replicas[0].memory_scales_with == reference.memory_scales_with
    assert not replicas[0].requires_fixed_batch
    assert repr(replicas[0]) == "ProcessModel(LennardJonesModel on cpu)"
    assert replicas[0].run_job(n_torch_threads, ()) == torch.get_num_threads()


def test_out_of_memory_calls_split_and_modes_carry_over() -> None:
    """Calls that run out of memory split in the model's process, warning the caller,
    and grad modes reach the model."""
    model = ProcessModel(Cramped)
    # a first job in given modes waits for the model, like any other first use
    modes = (False, False, False, torch.bfloat16)
    assert model.run_job(model_name, (), modes=modes) == "Cramped"
    state = argon(6)
    # MD counts all DOF of a model with external forces, in this process and the model's
    kwargs: dict[str, Any] = {"temperature": 100, "timestep": 0.001, "n_steps": 1}
    kwargs["integrator"] = ts.Integrator.nve
    for md_state in (
        ts.nve_init(state[:2], model, kT=0.01),
        ts.integrate(state[:2], model, batching=None, **kwargs),
    ):
        n_dof = md_state.get_number_of_degrees_of_freedom()
        assert torch.equal(n_dof, 3 * md_state.n_atoms_per_system)
    with pytest.warns(UserWarning, match="ran out of memory on cpu"):
        props = ts.static(state, model, batching=ts.Batching(max_atoms=1000))
    expected = ts.static(state, make_lj())
    for actual, reference in zip(props, expected, strict=True):
        torch.testing.assert_close(
            actual["potential_energy"], reference["potential_energy"], rtol=0, atol=1e-12
        )
        # each system's part of a batch arrives without the rest of the batch
        forces = actual["forces"]
        assert forces.untyped_storage().nbytes() == forces.nbytes
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            assert model(state[:2], modes=True)["grad_enabled"].tolist() == [grad] * 2
    # an error leaves the process serving, with its traceback as a note
    with pytest.raises(ValueError, match="asked to fail") as caught:
        model(state[:1], fail=True)
    assert "Raised in the model's process" in caught.value.__notes__[-1]
    assert model(state[:1])["energy"].shape == (1,)
    # memory is probed where the model runs, here on a CPU, which can't
    with pytest.raises(ValueError, match="does not make sense on CPU") as caught:
        estimate_max_memory_scaler(state, model, [1.0] * state.n_systems)
    assert "Raised in the model's process" in caught.value.__notes__[-1]
    model.close()


def test_memory_probe_sends_only_the_extreme_groups(
    replicas: list[ProcessModel], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model's process is sent the cheapest and the costliest group alone, and
    probes them to the result of a probe in this process."""
    state, local = argon(6), make_lj()
    costs = [3.0, 1.0, 2.0, 5.0, 6.0, 4.0]

    def copies(group: SimState, *_args: object, **_kwargs: object) -> int:
        return 100 // group.n_atoms

    monkeypatch.setattr(ts.autobatching, "_determine_max_batch_size", copies)
    expected = estimate_max_memory_scaler(state, local, costs)
    assert expected == 12.0  # 12 copies of the cheapest group, which has 8 atoms
    sent: list[SimState] = []

    def run_here(_self: ProcessModel, job: Any, args: tuple, **_kwargs: Any) -> Any:
        sent.extend(group for group, _cost in args[0])
        return job(local, *args)

    monkeypatch.setattr(ProcessModel, "run_job", run_here)
    assert estimate_max_memory_scaler(state, replicas[0], costs) == expected
    for group, idx in zip(sent, [1, 4], strict=True):
        assert torch.equal(group.positions, state[idx].positions)


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
def test_failed_runs_leave_processes_usable(replicas: list[ProcessModel]) -> None:
    """A run that fails in a model's process, or with settings that don't pickle,
    raises in the caller and leaves every process ready for the next run."""
    failing = [ProcessModel(FailsOnLarge) for _ in range(2)]
    state = argon(8)  # even systems have four atoms, odd ones eight
    small = state[[0, 2, 4, 6]]
    settings: dict[str, Any] = {
        "integrator": ts.Integrator.nvt_langevin,
        "n_steps": 3,
        "temperature": 80,
        "timestep": 0.002,
        "batching": ts.Batching(max_atoms=8),
    }
    with pytest.raises(ValueError, match="too large") as caught:
        ts.integrate(state, failing, **settings)
    assert "Raised in the model's process" in caught.value.__notes__[0]
    expected = ts.integrate(small, make_lj(), **settings)
    final = ts.integrate(small, failing, **settings)
    assert torch.equal(final.positions, expected.positions)
    for model in failing:
        model.close()

    # an AttributeError before Python 3.14
    unpicklable = (pickle.PicklingError, AttributeError)
    with pytest.raises(unpicklable, match="local object") as caught:
        ts.optimize(
            small,
            replicas,
            optimizer=ts.Optimizer.fire,
            convergence_fn=lambda state, _: state.energy < 0,
            max_steps=4,
        )
    assert any("has to pickle" in note for note in caught.value.__notes__)
    final = ts.optimize(small, replicas, optimizer=ts.Optimizer.fire, max_steps=4)
    assert final.n_systems == small.n_systems

    with pytest.raises(RuntimeError, match="TwoPartError: pickles but won't unpickle"):
        replicas[0].run_job(raise_two_part_error, ())
    assert replicas[0](small)["energy"].shape == (small.n_systems,)

    # an answer that fails raises its own error in the caller, and only jobs can ask
    with pytest.raises(KeyError, match="refused"):
        replicas[0].run_job(ask_caller, ("refuse",), {"refuse": refuse})
    assert replicas[0].run_job(ask_caller, ("name",), {"name": lambda: "caller"}) == (
        "caller"
    )
    with pytest.raises(RuntimeError, match="Only a job in a model's process"):
        ask("name")


@pytest.mark.parametrize("n_models", [1, 2])
def test_close_stops_a_run_in_another_thread(n_models: int) -> None:
    """Closing a model while another thread runs on it ends that run soon."""
    models = [ProcessModel(make_lj) for _ in range(n_models)]
    errors: list[BaseException] = []

    def run() -> None:
        try:
            ts.integrate(
                argon(2 * n_models),
                models if n_models > 1 else models[0],
                integrator=ts.Integrator.nve,
                n_steps=1_000_000,  # far longer than the test waits
                temperature=80,
                timestep=0.002,
                batching=ts.Batching(max_atoms=8) if n_models > 1 else None,
            )
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    for model in models:  # building a model and its first call can take seconds
        model(argon(2))
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(1)
    start = time.perf_counter()
    models[0].close()
    thread.join(60)
    assert not thread.is_alive()
    # a step and the exit of a process, where the run would take minutes
    assert time.perf_counter() - start < 30
    (error,) = errors
    assert isinstance(error, RuntimeError)
    assert "closed" in str(error)
    assert not models[0]._process.is_alive()
    for model in models[1:]:
        model.close()


def test_process_exits_with_its_killed_caller() -> None:
    """A model's process ends soon after its caller is killed, also during a job."""
    script = (
        "from tests.models.test_process import make_lj, sleep_job\n"
        "from torch_sim.models.process import ProcessModel\n"
        "model = ProcessModel(make_lj)\n"
        "model.device\n"  # wait until it is built
        "print(f'pid {model._process.pid}', flush=True)\n"
        "model.run_job(sleep_job, (60,))\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", script], cwd=root, stdout=subprocess.PIPE, text=True
    ) as caller:
        assert caller.stdout is not None
        # libraries may print to the same stream as they load
        line = next(line for line in caller.stdout if line.startswith("pid "))
        pid = int(line.split()[1])
        time.sleep(3)  # the job runs by now
        caller.kill()
    deadline = time.perf_counter() + 10
    while time.perf_counter() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(pid, signal.SIGKILL)
    pytest.fail("the model's process outlived its caller")


def test_failure_stops_the_other_processes(tmp_path: Any) -> None:
    """A replica that fails stops the others at their next step, and the caller gets
    the failure itself."""
    failing = [ProcessModel(functools.partial(FailsOnLarge, 100)) for _ in range(2)]
    state = argon(4)[[0, 2, 1]]  # two small systems in one batch, a large one alone
    log = to_file(
        [tmp_path / f"{idx}.h5" for idx in range(3)], every(1, qty.potential_energy)
    )
    n_steps = 2000
    with pytest.raises(ValueError, match="too large"):
        ts.integrate(
            state,
            failing,
            integrator=ts.Integrator.nve,
            n_steps=n_steps,
            temperature=80,
            timestep=0.002,
            batching=ts.Batching(max_atoms=8),
            trajectory=log,
        )
    for model in failing:
        model.close()
    for filename in log.filenames[:2]:
        with TorchSimTrajectory(filename) as written:
            last_step = int(written.get_steps("potential_energy")[-1])
        assert last_step < n_steps / 2  # it would run to the end


def test_stateful_quantities_are_refused(replicas: list[ProcessModel]) -> None:
    """A quantity that accumulates in this process can't record a model elsewhere."""
    counter = ts.recording.per_system(system_energy, name="counter", stateful=True)
    with pytest.raises(ValueError, match="Stateful quantities accumulate"):
        ts.integrate(
            argon(1),
            replicas[0],
            integrator=ts.Integrator.nve,
            n_steps=2,
            temperature=80,
            timestep=0.002,
            batching=None,
            trajectory=in_memory(every(1, counter)),
        )


def test_quantities_pickle_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A decorated quantity pickles by name and unpickles where its module isn't
    imported yet."""
    data = pickle.dumps(qty.potential_energy)
    monkeypatch.delitem(sys.modules, qty.__name__)
    loaded = pickle.loads(data)  # noqa: S301
    assert loaded is sys.modules[qty.__name__].potential_energy
    assert loaded is not qty.potential_energy


def test_unusable_processes_fail_early() -> None:
    """A model that can't be built, a killed process and a closed one all raise, while
    Ctrl-C leaves the process to its caller."""
    unbuilt = ProcessModel(functools.partial(int, 3))
    with pytest.raises(TypeError, match="make_model returned a int"):
        _ = unbuilt.device
    with pytest.raises(RuntimeError, match="building the model raised TypeError"):
        _ = unbuilt.dtype

    killed = ProcessModel(make_lj)
    state = argon(1)
    assert killed(state)["energy"].shape == (1,)
    assert killed._process.pid is not None
    os.kill(killed._process.pid, signal.SIGINT)
    assert killed(state)["energy"].shape == (1,)
    os.kill(killed._process.pid, signal.SIGKILL)
    killed._process.join()
    with pytest.raises(RuntimeError, match=f"exited with code -{int(signal.SIGKILL)}"):
        killed(state)
    with pytest.raises(RuntimeError, match="can't be used: it exited"):
        killed(state)

    closed = ProcessModel(make_lj)
    closed.close()
    assert not closed._process.is_alive()
    with pytest.raises(RuntimeError, match="can't be used: it was closed"):
        closed(state)
    for copier in (copy.deepcopy, copy.copy, pickle.dumps):
        with pytest.raises(TypeError, match="can't be copied or pickled"):
            copier(closed)
