"""Conditions that stop single systems of a run, and delivery of those that finished."""

from pathlib import Path
from typing import Any

import pytest
import torch

import torch_sim as ts
from tests.conftest import ar_state, assert_same_files, assert_same_states
from tests.test_batched_runs import ARGON
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.recording import every, frames, in_memory, per_atom, per_system, to_file
from torch_sim.recording import quantities as qty
from torch_sim.state import SimState


SIZES = [(1, 1, 1), (2, 1, 1), (2, 2, 1), (1, 1, 1), (3, 1, 1), (2, 1, 1)]
N_SYSTEMS, N_STEPS = len(SIZES), 20
INTEGRATORS: dict[str, dict[str, Any]] = {
    "nvt_langevin": {"gamma": torch.linspace(1, 20, N_SYSTEMS)},
    "npt_nose_hoover": {"external_pressure": torch.linspace(0, 0.01, N_SYSTEMS)},
}
positions = per_atom(lambda state: state.positions, name="xyz")
last_energy = per_system(lambda state: state.last_energy, name="last_energy")


def argon() -> SimState:
    """Six argon crystals with random streams of their own."""
    state = ar_state(SIZES)
    state.seed(0)
    return state


def never_converged(state: SimState) -> torch.Tensor:
    """No system converges."""
    return torch.zeros(state.n_systems, dtype=torch.bool)


def run(
    name: str, state: SimState | None = None, model: Any = None, **kwargs: Any
) -> Any:
    """Integrate or relax argon with settings that differ between systems and steps."""
    state = argon() if state is None else state
    model = model or LennardJonesModel(**ARGON)
    defaults: dict[str, Any]
    if name == "optimize":
        defaults = {
            "optimizer": ts.Optimizer.fire,
            "convergence_fn": never_converged,
            "max_steps": N_STEPS,
            "cell_filter": ts.CellFilter.frechet,
        }
        return ts.optimize(state, model, **defaults | kwargs)
    ramps = torch.linspace(1, 2, N_STEPS)[:, None] * torch.linspace(40, 90, N_SYSTEMS)
    defaults = {
        "n_steps": N_STEPS,
        "temperature": ramps[:, : state.n_systems],
        "timestep": torch.linspace(0.002, 0.004, N_SYSTEMS)[: state.n_systems],
        **{key: val[: state.n_systems] for key, val in INTEGRATORS[name].items()},
    }
    return ts.integrate(state, model, integrator=ts.Integrator[name], **defaults | kwargs)


def outcomes(finished: list[ts.FinishedSystems[Any]]) -> list[tuple[int, str]]:
    """The last step and the reason of each system."""
    by_system = {
        idx: (step, reason)
        for done in finished
        for idx, step, reason in zip(
            done.system_indices, done.steps, done.reasons, strict=True
        )
    }
    return [by_system[idx] for idx in range(len(by_system))]


each_run = pytest.mark.parametrize("name", [*INTEGRATORS, "optimize"])
each_batching = pytest.mark.parametrize(
    "batching", [None, ts.Batching(max_atoms=28)], ids=["whole", "batches"]
)


@pytest.mark.filterwarnings("ignore:.*(without converging|stopped early)")
@each_run
@each_batching
def test_stopped_systems_leave_and_others_go_on(
    name: str, batching: ts.Batching | None, tmp_path: Path
) -> None:
    """Each system ends where its condition first held in a run without conditions, with
    its own settings, and its files end there too."""
    quantities = [qty.max_force, positions]
    if name == "optimize":
        quantities += [qty.potential_energy, last_energy]
    log = in_memory(every(1, *quantities))
    run(name, trajectory=log)
    if name == "optimize":
        for system in log.results:
            energies = system["potential_energy"].values
            assert torch.equal(system["last_energy"].values[1:], energies[:-1])
    forces = torch.stack([system["max_force"].values[:, 0] for system in log.results])
    # a limit that some systems pass on the way, some at once and some never
    limit = forces[:, 5:].median()
    passed = forces < limit if name == "optimize" else forces > limit
    if name == "optimize":  # checks from the first swap on
        passed &= torch.arange(N_STEPS + 1) % 5 == 0
        passed[:, 0] = False
    stops = [row.nonzero()[0].item() if row.any() else N_STEPS for row in passed]
    assert len(set(stops)) > 2
    assert N_STEPS in stops

    def reached(state: Any) -> torch.Tensor:
        force = ts.system_wise_max_force(state)
        return force < limit if name == "optimize" else force > limit

    finished: list[ts.FinishedSystems[Any]] = []
    shared, separate = tmp_path / "all.h5", [tmp_path / f"{idx}.h5" for idx in range(6)]
    kwargs: dict[str, Any] = {"batching": batching, "stop_when": {"limit": reached}}
    schedules = frames(every=3), every(4, qty.max_force)
    final = run(
        name, trajectory=to_file(shared, *schedules), on_finish=finished.append, **kwargs
    )
    assert_same_states(
        run(name, trajectory=to_file(separate, *schedules), **kwargs), final, 1e-12
    )
    assert_same_files(shared, separate, 1e-12)
    with ts.BatchTrajectory(shared) as batch:
        assert batch.last_written_steps == batch.completed_steps == stops
        for series, stop in zip(batch.get_series("positions"), stops, strict=True):
            assert series.steps.tolist() == sorted({*range(0, stop, 3), stop})
    for idx, stop in enumerate(stops):
        expected = log.results[idx]["xyz"].values[stop]
        torch.testing.assert_close(final[idx].positions, expected, rtol=0, atol=1e-10)

    # every system once, in batches, with why it finished
    assert sorted(idx for done in finished for idx in done.system_indices) == list(
        range(N_SYSTEMS)
    )
    other = "max_steps" if name == "optimize" else "completed"
    for done in finished:
        indices = done.system_indices
        assert done.steps == [stops[idx] for idx in indices]
        assert done.reasons == [
            "limit" if passed[idx].any() else other for idx in indices
        ]
        assert_same_states(done.state, final[indices], 0)


@pytest.mark.parametrize("cell_filter", [None, "frechet"])
@pytest.mark.parametrize("optimizer", ts.Optimizer)
def test_optimize_stops_diverged_systems(optimizer: Any, cell_filter: Any) -> None:
    """One bad prediction ends its system only, also at the last step. Its atoms at NaN
    lose their neighbors, so that later forces of zero would pass for convergence."""

    class FailsOnce(LennardJonesModel):
        n_calls = 0

        def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            output = super().forward(state, **kwargs)
            self.n_calls += 1
            if self.n_calls == 3:
                output["forces"][state.system_idx == 1] = torch.nan
            if self.n_calls == 4:  # which systems recover from
                output["energy"][0] = torch.nan
            return output

    kwargs: dict[str, Any] = {
        "optimizer": optimizer,
        "cell_filter": cell_filter,
        "convergence_fn": ts.generate_force_convergence_fn(5e-2),
        "max_steps": 500,
    }
    state, finished = ar_state(SIZES[:3]), []
    with pytest.warns(
        UserWarning, match=r"^1 of 3 systems stopped early: 'diverged' \(1\)$"
    ):
        final = run(
            "optimize", state, FailsOnce(**ARGON), on_finish=finished.append, **kwargs
        )
    ends = outcomes(finished)
    assert ends.pop(1) == (5, "diverged")
    assert {reason for _, reason in ends} == {"converged"}
    assert final[1].positions.isnan().any()
    expected = run("optimize", state, **kwargs)
    assert_same_states(final[[0, 2]].clone(), expected[[0, 2]].clone(), 1e-10)
    kwargs |= {"max_steps": 2, "convergence_fn": never_converged}
    with (
        pytest.warns(UserWarning, match="without converging"),
        pytest.warns(UserWarning, match="stopped early"),
    ):
        run("optimize", state, FailsOnce(**ARGON), on_finish=finished.append, **kwargs)
    assert outcomes(finished) == [(2, "max_steps"), (2, "diverged"), (2, "max_steps")]


@each_run
def test_first_condition_of_a_group_wins(name: str) -> None:
    """Groups stop as one, for the first condition that any member meets, which wins over
    convergence. They converge once all members do."""
    state, finished = argon(), []
    state.group_idx = torch.tensor([0, 1, 1, 2, 2, 3])
    assert state.n_atoms_per_system.tolist() == [4, 8, 16, 4, 12, 8]
    stop_when = {
        "large": lambda state: state.n_atoms_per_system == 12,
        "small": lambda state: state.n_atoms_per_system == 4,
    }
    kwargs: dict[str, Any] = {"stop_when": stop_when, "on_finish": finished.append}
    if name == "optimize":
        kwargs["convergence_fn"] = lambda state: state.n_atoms_per_system < 16
        expected = r"^3 of 6 .* early: 'small' \(0\), 'large' \(3, 4\)$"
        with (
            pytest.warns(UserWarning, match=expected),
            pytest.warns(UserWarning, match="^1 of 4 optimizer groups reached"),
        ):
            run(name, state, **kwargs)
        first, rest = 5, [*[(N_STEPS, "max_steps")] * 2, (5, "converged")]
    else:
        run(name, state, **kwargs)
        first, rest = 0, [(N_STEPS, "completed")] * 3
    small, large = (first, "small"), (first, "large")
    assert outcomes(finished) == [small, *rest[:2], large, large, rest[2]]


@pytest.mark.parametrize("needs", ["stateful quantity", "fixed batch"])
def test_systems_that_need_each_other_stop_together(needs: str) -> None:
    """Some quantities and models can't do without a system of their batch."""
    n_seen: list[int] = []

    def count(state: SimState) -> torch.Tensor:
        n_seen.append(state.n_systems)
        return torch.zeros(state.n_systems)

    model, finished = LennardJonesModel(**ARGON), []
    model.requires_fixed_batch = needs == "fixed batch"
    counter = per_system(count, stateful=needs == "stateful quantity")
    run(
        "nvt_langevin",
        model=model,
        trajectory=in_memory(every(1, counter)),
        stop_when={
            "third step": lambda state: state.n_atoms_per_system // len(n_seen) < 2
        },
        on_finish=finished.append,
    )
    assert n_seen == [N_SYSTEMS] * 3
    assert outcomes(finished) == [(2, "third step")] * N_SYSTEMS


def test_conditions_only_judge_systems_at_their_check(tmp_path: Path) -> None:
    """Systems that resume at different steps are checked at their own multiples."""
    state, files = argon()[[0, 3]], [tmp_path / "0.h5", tmp_path / "1.h5"]
    for idx, n_steps in enumerate((3, 6)):
        plan = to_file(files[idx], frames(every=1))
        with pytest.warns(UserWarning, match="without converging"):
            run("optimize", state[idx], max_steps=n_steps, trajectory=plan)
    finished: list[ts.FinishedSystems[Any]] = []
    with pytest.warns(UserWarning, match="stopped early"):
        run(
            "optimize",
            state,
            trajectory=to_file(files, frames(every=1), mode="a"),
            stop_when={"any": lambda state: state.volume > 0},
            on_finish=finished.append,
        )
    assert outcomes(finished) == [(5, "any"), (10, "any")]


@pytest.mark.filterwarnings("ignore:.*(without converging|stopped early)")
@each_run
def test_finished_systems_arrive_during_the_run_as_copies(
    name: str, tmp_path: Path
) -> None:
    """What the callback does to its argument never reaches the result, also for one
    system. An error of the callback ends the run and leaves complete files."""
    model = LennardJonesModel(**ARGON)
    calls: list[int] = []
    model.register_forward_pre_hook(lambda *_args: calls.append(0))
    seen: list[int] = []

    def spoil(done: ts.FinishedSystems[Any]) -> None:
        seen.append(len(calls))
        done.state.positions.fill_(torch.nan)
        for values in (done.system_indices, done.steps, done.reasons):
            values.clear()

    batches: dict[str, Any] = {"batching": ts.Batching(max_atoms=28)}
    stops = {"stop_when": {"small": lambda state: state.n_atoms_per_system == 4}}
    # a stopped system arrives before the others of its batch go on
    for state, settings, n_arrivals in (
        (argon(), batches, 2),
        (argon(), stops, 2),
        (argon()[0], batches, 1),
    ):
        kwargs: dict[str, Any] = {"model": model, **settings}
        final = run(name, state, on_finish=spoil, **kwargs)
        assert len(seen) >= n_arrivals
        assert (seen[0] < len(calls)) == (n_arrivals > 1)
        assert_same_states(final, run(name, state, **kwargs), 0)
        seen.clear()
        calls.clear()

    names = iter(["first"])

    def fail(_done: ts.FinishedSystems[Any]) -> None:
        next(names)  # whose StopIteration mustn't pass for the end of the run

    files = [tmp_path / f"{idx}.h5" for idx in range(N_SYSTEMS)]
    plan = to_file(files, frames(every=N_STEPS))
    with pytest.raises(StopIteration):
        run(name, on_finish=fail, trajectory=plan, **kwargs)
    completed = []
    for file in files:
        with ts.TorchSimTrajectory(file, mode="a") as trajectory:
            completed.append(trajectory.completed_step)
    assert N_STEPS in completed


@each_run
@pytest.mark.parametrize(
    ("stop_when", "message"),
    [
        (lambda _state: True, "stop_when must map reasons to functions"),
        ({"a": lambda _state: True}, "Condition 'a' must .* got <class 'bool'>"),
        ({"converged": lambda _state: True}, "own reasons .'converged'"),
        ({"a": lambda state: state.volume}, r"got torch.float64 of shape \(6,\)"),
        ({"a": lambda state: state.positions[:, 0] > 0}, r"torch.bool of shape \(52,\)"),
    ],
)
def test_invalid_conditions(name: str, stop_when: Any, message: str) -> None:
    """Conditions must give a boolean for each system."""
    with pytest.raises((TypeError, ValueError), match=message):
        run(name, stop_when=stop_when)


def test_invalid_convergence_flags() -> None:
    """So must the convergence function."""
    with pytest.raises(TypeError, match=r"convergence_fn must .* got torch.int64"):
        run("optimize", convergence_fn=lambda state: state.n_atoms_per_system)


def test_resumed_integrate_counts_steps_from_the_first_run(tmp_path: Path) -> None:
    """Appending to files continues their step count."""
    finished: list[ts.FinishedSystems[Any]] = []
    for mode in ("w", "a"):
        plan = to_file(tmp_path / "md.h5", frames(every=1), mode=mode)
        kwargs: dict[str, Any] = {"trajectory": plan, "on_finish": finished.append}
        run("nvt_langevin", n_steps=5, temperature=50, **kwargs)
    assert [done.steps for done in finished] == [[5] * N_SYSTEMS, [10] * N_SYSTEMS]


def test_zero_steps_and_a_resumed_stop() -> None:
    """A condition that holds from the start leaves a system as it is."""
    finished: list[ts.FinishedSystems[Any]] = []
    stop_when = {"small": lambda state: state.n_atoms_per_system == 4}
    kwargs: dict[str, Any] = {"stop_when": stop_when, "on_finish": finished.append}
    first = run("nvt_langevin", n_steps=0, temperature=50, **kwargs)
    small, others = (0, "small"), (0, "completed")
    assert outcomes(finished) == [small, others, others, small, others, others]
    second = ts.integrate(
        first,
        LennardJonesModel(**ARGON),
        integrator=ts.Integrator.nvt_langevin,
        n_steps=3,
        temperature=50,
        timestep=0.002,
        **kwargs,
    )
    for idx, n_atoms in enumerate(first.n_atoms_per_system.tolist()):
        same = torch.equal(first[idx].positions, second[idx].positions)
        assert same == (n_atoms == 4)
