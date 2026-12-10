import functools
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from ase.build.bulk import bulk

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.autobatching import BinningAutoBatcher, InFlightAutoBatcher
from torch_sim.integrators.md import MDState, TimeArg
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.runners import _unit_kwargs
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory, TrajectoryReporter


if TYPE_CHECKING:
    # TYPE_CHECKING-only on purpose: _unit_kwargs must skip unresolvable annotations
    from torch_sim.models.interface import ModelInterface  # noqa: TC004


def test_integrate_nve(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Test NVE integration with LJ potential."""
    traj_file = tmp_path / "nve.h5md"
    reporter = TrajectoryReporter(
        filenames=traj_file,
        state_frequency=1,
        prop_calculators={
            1: {
                "ke": lambda state: ts.calc_kinetic_energy(
                    momenta=state.momenta,
                    masses=state.masses,
                    system_idx=state.system_idx,
                )
            }
        },
    )

    final_state = ts.integrate(
        system=ar_supercell_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nve,
        n_steps=10,
        temperature=100.0,  # K
        timestep=0.001,  # ps
        trajectory_reporter=reporter,
    )

    assert isinstance(final_state, SimState)
    assert traj_file.is_file()

    # Check energy conservation
    with TorchSimTrajectory(traj_file) as traj:
        energies = traj.get_array("ke")
        std_energy = np.std(energies)
        assert std_energy / np.mean(energies) < 0.1  # 10% tolerance


def test_integrate_single_nvt(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Test NVT integration with LJ potential."""
    traj_file = tmp_path / "nvt.h5md"
    reporter = TrajectoryReporter(
        filenames=traj_file,
        state_frequency=1,
        prop_calculators={
            1: {
                "ke": lambda state: ts.calc_kinetic_energy(
                    momenta=state.momenta,
                    masses=state.masses,
                    system_idx=state.system_idx,
                )
            }
        },
    )

    final_state = ts.integrate(
        system=ar_supercell_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=10,
        temperature=100.0,  # K
        timestep=0.001,  # ps
        trajectory_reporter=reporter,
    )

    assert isinstance(final_state, SimState)
    assert traj_file.is_file()

    # Check energy fluctuations
    with TorchSimTrajectory(traj_file) as traj:
        energies = traj.get_array("ke")
        std_energy = np.std(energies)
        assert std_energy / np.mean(energies) < 0.2  # 20% tolerance for NVT


def test_integrate_double_nvt(
    ar_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Test NVT integration with LJ potential."""
    final_state = ts.integrate(
        system=ar_double_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=10,
        temperature=100.0,  # K
        timestep=0.001,  # ps
        init_kwargs={},
    )

    assert isinstance(final_state, SimState)
    assert final_state.n_atoms == 64
    assert not torch.isnan(final_state.energy).any()


@pytest.mark.parametrize("as_tuple", [False, True])
def test_integrate_converts_init_kwarg(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, *, as_tuple: bool
) -> None:
    """integrate scales Nose-Hoover `tau` to internal units like `timestep`.

    Otherwise `tau` is ~98x too small for metal units, giving an over-stiff
    thermostat that diverges on force spikes. Passing the (init, step) functions
    instead of the Integrator key converts the same way.

    See https://github.com/TorchSim/torch-sim/issues/579 for more info
    """
    tau = 0.1  # ps, same convention as `timestep`
    integrator = ts.Integrator.nvt_nose_hoover
    final = ts.integrate(
        system=ar_supercell_sim_state,
        model=lj_model,
        integrator=ts.integrators.INTEGRATOR_REGISTRY[integrator]
        if as_tuple
        else integrator,
        n_steps=1,
        temperature=100.0,
        timestep=0.002,
        init_kwargs={"tau": tau},
    )
    expected = tau * ts.units.MetalUnits.time
    assert torch.allclose(final.chain.tau, torch.full_like(final.chain.tau, expected))


def test_unit_kwargs_read_from_annotations() -> None:
    """Unit factors come from annotations, also through partials and string hints."""
    time = ts.units.MetalUnits.time
    nh_init, nh_step = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator.nvt_nose_hoover]
    # kT carries a unit annotation with factor 1 (temperature is converted separately)
    assert _unit_kwargs(nh_init) == {"kT": 1.0, "dt": time, "tau": time}
    assert _unit_kwargs(nh_step) == {"kT": 1.0, "dt": time}
    _, langevin_step = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator.nvt_langevin]
    langevin_units = {"kT": 1.0, "dt": time, "gamma": 1 / time}
    assert _unit_kwargs(langevin_step) == langevin_units
    assert _unit_kwargs(functools.partial(langevin_step, gamma=1.0)) == langevin_units

    # string annotations, as with `from __future__ import annotations`, resolve in the
    # function's globals (TimeArg is imported above); names imported only under
    # TYPE_CHECKING can't be resolved and carry no unit
    def user_step(
        state: SimState,
        model: "ModelInterface",
        *,
        dt: "TimeArg",
        tau: "TimeArg | None" = None,
    ) -> SimState:
        del model, dt, tau
        return state

    assert _unit_kwargs(user_step) == {"dt": time, "tau": time}

    if sys.version_info >= (3, 14):  # unquoted, lazily evaluated annotations

        def lazy_step(state: SimState, model: ModelInterface, *, dt: TimeArg) -> SimState:
            del model, dt
            return state

        assert _unit_kwargs(lazy_step) == {"dt": time}


def test_integrate_converts_step_kwarg(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """integrate divides inverse-time kwargs (e.g. Langevin `gamma`) by the unit factor.

    The opposite direction from relaxation times: `gamma` is a rate, so it scales as
    1/time, not time. It is a step kwarg, so it travels through `**integrator_kwargs`
    to the step function (issue #579 / InverseTimeArg).
    """
    gamma = 10.0  # 1/ps, same time convention as `timestep`
    # gamma is consumed inside the step function and never stored on the state, so
    # unlike the tau test in test_integrate_converts_init_kwarg, we must spy on the
    # step call to see the converted value. The spy keeps the step's annotations,
    # which integrate reads the units from.
    received: dict[str, object] = {}
    init, real_step = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator.nvt_langevin]

    @functools.wraps(real_step)
    def spy_step(**kwargs: object) -> MDState:
        received["gamma"] = kwargs["gamma"]
        return real_step(**kwargs)

    ts.integrate(
        system=ar_supercell_sim_state,
        model=lj_model,
        integrator=(init, spy_step),
        n_steps=1,
        temperature=100.0,
        timestep=0.002,
        gamma=gamma,
    )
    assert received["gamma"] == gamma / ts.units.MetalUnits.time


def test_integrate_double_nvt_multiple_temperatures(
    ar_double_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Test NVT integration with LJ potential."""
    n_steps = 5
    _ = ts.integrate(
        system=ar_double_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=n_steps,
        temperature=[100.0, 200.0],  # K
        timestep=0.001,  # ps
        init_kwargs={},
    )

    batcher = ts.autobatching.BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=ar_double_sim_state[0].n_atoms,
    )
    _ = ts.integrate(
        system=ar_double_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=n_steps,
        temperature=[100.0, 200.0],  # K
        timestep=0.001,  # ps
        autobatcher=batcher,
        init_kwargs={},
    )

    # Temperature tensor with correct shape (n_steps, n_systems)
    _ = ts.integrate(
        system=ar_double_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=n_steps,
        temperature=torch.tensor([100.0, 200.0])[None, :].repeat(n_steps, 1),
        timestep=0.001,  # ps
        autobatcher=batcher,
        init_kwargs={},
    )

    # Temperature tensor with incorrect shape (n_systems, n_steps)
    with pytest.raises(ValueError, match="first dimension must be n_steps"):
        _ = ts.integrate(
            system=ar_double_sim_state,
            model=lj_model,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=n_steps,
            temperature=torch.tensor([100.0, 200.0])[None, :].repeat(n_steps, 1).T,  # K
            timestep=0.001,  # ps
            autobatcher=batcher,
            init_kwargs={},
        )

    # n_steps == n_systems: 1D temperatures are per system, 2D are (n_steps, n_systems)
    init, real_step = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator.nvt_langevin]
    step_kTs: list[torch.Tensor] = []

    def spy_step(**kwargs: object) -> MDState:
        kT = kwargs["kT"]
        assert isinstance(kT, torch.Tensor)
        step_kTs.append(kT)
        return real_step(**kwargs)

    temps = torch.tensor([100.0, 200.0], dtype=DTYPE, device=DEVICE)
    for temperature in (temps, temps.expand(2, 2)):
        step_kTs.clear()
        ambiguous = temperature.ndim == 1
        with (
            pytest.warns(UserWarning, match="n_systems is equal to n_steps")
            if ambiguous
            else nullcontext()
        ):
            ts.integrate(
                system=ar_double_sim_state,
                model=lj_model,
                integrator=(init, spy_step),
                n_steps=2,
                temperature=temperature,
                timestep=0.001,
            )
        assert len(step_kTs) == 2
        for kT in step_kTs:
            torch.testing.assert_close(kT, temps * ts.units.MetalUnits.temperature)


def test_integrate_double_nvt_with_reporter(
    ar_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Test NVT integration with LJ potential."""
    trajectory_files = [tmp_path / "nvt_0.h5md", tmp_path / "nvt_1.h5md"]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={
            1: {
                "ke": lambda state: ts.calc_kinetic_energy(
                    momenta=state.momenta,
                    masses=state.masses,
                    system_idx=state.system_idx,
                )
            }
        },
    )

    final_state = ts.integrate(
        system=ar_double_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=10,
        temperature=100.0,  # K
        timestep=0.001,  # ps
        trajectory_reporter=reporter,
    )

    assert isinstance(final_state, SimState)
    assert final_state.n_atoms == 64
    assert all(traj_file.is_file() for traj_file in trajectory_files)

    # Check energy fluctuations
    for traj_file in trajectory_files:
        with TorchSimTrajectory(traj_file) as traj:
            energies = traj.get_array("ke")
        std_energy = np.std(energies)
        assert (std_energy / np.mean(energies) < 0.2).all()  # 20% tolerance for NVT
    assert not torch.isnan(final_state.energy).any()


def test_integrate_many_nvt(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
) -> None:
    """Test NVT integration with LJ potential."""
    triple_state = ts.initialize_state(
        [ar_supercell_sim_state, ar_supercell_sim_state, fe_supercell_sim_state],
        lj_model.device,
        lj_model.dtype,
    )
    trajectory_files = [
        tmp_path / f"nvt_{sys_idx}.h5md" for sys_idx in range(triple_state.n_systems)
    ]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={
            1: {
                "ke": lambda state: ts.calc_kinetic_energy(
                    momenta=state.momenta,
                    masses=state.masses,
                    system_idx=state.system_idx,
                )
            }
        },
    )

    final_state = ts.integrate(
        system=triple_state,
        model=lj_model,
        integrator=ts.Integrator.nve,
        n_steps=10,
        temperature=300.0,  # K
        timestep=0.001,  # ps
        trajectory_reporter=reporter,
    )

    assert isinstance(final_state, SimState)
    assert all(traj_file.is_file() for traj_file in trajectory_files)
    assert not torch.isnan(final_state.energy).any()
    assert not torch.isnan(final_state.positions).any()
    assert not torch.isnan(final_state.momenta).any()

    assert torch.allclose(final_state.energy[0], final_state.energy[1], atol=1e-2)
    assert not torch.allclose(final_state.energy[0], final_state.energy[2], atol=1e-2)


def test_integrate_with_autobatcher(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test integration with autobatcher."""
    states = [ar_supercell_sim_state, fe_supercell_sim_state, ar_supercell_sim_state]
    triple_state = ts.initialize_state(
        states,
        lj_model.device,
        lj_model.dtype,
    )
    autobatcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=260,
    )
    final_states = ts.integrate(
        system=triple_state,
        model=lj_model,
        integrator=ts.Integrator.nve,
        n_steps=10,
        temperature=300.0,
        timestep=0.001,
        autobatcher=autobatcher,
    )

    assert isinstance(final_states, SimState)
    for init_state, final_state in zip(states, final_states.split(), strict=True):
        assert torch.all(final_state.atomic_numbers == init_state.atomic_numbers)
        assert torch.any(final_state.positions != init_state.positions)

    # Replicas in different batches get different noise, reproducibly for a seed
    replicas = ts.initialize_state(
        [ar_supercell_sim_state] * 2, lj_model.device, lj_model.dtype
    )
    replicas.rng = 7
    one_per_batch = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=40
    )
    runs = [
        ts.integrate(
            system=replicas.clone(),
            model=lj_model,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=5,
            temperature=300.0,
            timestep=0.001,
            autobatcher=one_per_batch,
        ).positions
        for _ in range(2)
    ]
    n_atoms = ar_supercell_sim_state.n_atoms
    assert not torch.equal(runs[0][:n_atoms], runs[0][n_atoms:])
    torch.testing.assert_close(runs[0], runs[1])


@pytest.mark.parametrize("group_idx", [None, [0, 1, 1]])
def test_integrate_with_autobatcher_and_reporting(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    group_idx: list[int] | None,
) -> None:
    """Each system's trajectory ends in its final state, also when optimizer groups
    span several systems."""
    states = [ar_supercell_sim_state, fe_supercell_sim_state, ar_supercell_sim_state]
    triple_state = ts.initialize_state(
        states,
        lj_model.device,
        lj_model.dtype,
    )
    if group_idx is not None:
        triple_state.group_idx = torch.tensor(group_idx, device=triple_state.device)
    autobatcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=300,
    )
    trajectory_files = [
        tmp_path / f"nvt_{sys_idx}.h5md" for sys_idx in range(triple_state.n_systems)
    ]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={1: {"pe": lambda state: state.energy}},
    )
    final_states = ts.integrate(
        system=triple_state,
        model=lj_model,
        integrator=ts.Integrator.nve,
        n_steps=10,
        temperature=300.0,
        timestep=0.001,
        trajectory_reporter=reporter,
        autobatcher=autobatcher,
    )

    assert all(traj_file.is_file() for traj_file in trajectory_files)

    assert isinstance(final_states, SimState)
    for init_state, final_state in zip(states, final_states.split(), strict=True):
        assert torch.all(final_state.atomic_numbers == init_state.atomic_numbers)
        assert torch.any(final_state.positions != init_state.positions)

    for init_state, final_state, traj_file in zip(
        states, final_states.split(), trajectory_files, strict=True
    ):
        with TorchSimTrajectory(traj_file) as traj:
            traj_state = traj.get_state(
                -1, device=init_state.device, dtype=init_state.dtype
            )
            energies = traj.get_array("pe")
            energy_steps = traj.get_steps("pe")
            assert len(energies) == 11  # includes initial state at step 0, hence 10 + 1
            assert len(energy_steps) == 11

        # trajectories store float32: a few ulp of 10 A coordinates
        torch.testing.assert_close(
            traj_state.positions, final_state.positions, rtol=0, atol=1e-5
        )
        assert torch.any(traj_state.positions != init_state.positions)


def test_optimize_fire(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Test FIRE optimization with LJ potential."""
    trajectory_files = [tmp_path / "opt.h5md"]
    reporter = TrajectoryReporter(
        filenames=[tmp_path / "opt.h5md"],
        prop_calculators={1: {"energy": lambda state: state.energy}},
    )
    ar_supercell_sim_state.positions += (
        torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    original_state = ar_supercell_sim_state.clone()

    final_state = ts.optimize(
        system=ar_supercell_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        trajectory_reporter=reporter,
        cell_filter=ts.CellFilter.unit,
    )

    with TorchSimTrajectory(trajectory_files[0]) as traj:
        energies = traj.get_array("energy")

    # Check force convergence
    assert torch.all(final_state.forces < 3e-1)
    assert energies.shape[0] >= 11
    assert energies[0] > energies[-1]
    assert not torch.allclose(original_state.positions, final_state.positions)


def test_force_convergence_fn_w_cell_filter(lj_model: LennardJonesModel) -> None:
    """Tests that we can calculate static properties after an optimize run."""
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    initial_state = ts.io.atoms_to_state(
        atoms, device=lj_model.device, dtype=lj_model.dtype
    )

    ts.optimize(
        system=initial_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(),
        max_steps=100,
    )


def test_default_converged_fn(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Test default converged function."""
    ar_supercell_sim_state.positions += (
        torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    traj_file = tmp_path / "opt.h5md"
    reporter = TrajectoryReporter(
        filenames=traj_file,
        prop_calculators={1: {"energy": lambda state: state.energy}},
    )

    original_state = ar_supercell_sim_state.clone()

    final_state = ts.optimize(
        system=ar_supercell_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        trajectory_reporter=reporter,
        cell_filter=ts.CellFilter.unit,
    )

    with TorchSimTrajectory(traj_file) as traj:
        energies = traj.get_array("energy")

    # Check that overall energy decreases (first to last)
    assert energies[0] > energies[-1]
    assert not torch.allclose(original_state.positions, final_state.positions)


def test_batched_optimize_fire(
    ar_double_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
) -> None:
    """Test batched FIRE optimization with LJ potential."""
    trajectory_files = [
        tmp_path / f"nvt_{idx}.h5md" for idx in range(ar_double_sim_state.n_systems)
    ]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={
            1: {
                "ke": lambda state: ts.calc_kinetic_energy(
                    velocities=state.velocities,
                    masses=state.masses,
                    system_idx=state.system_idx,
                )
            }
        },
    )

    final_state = ts.optimize(
        system=ar_double_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-5),
        trajectory_reporter=reporter,
        max_steps=500,
        cell_filter=ts.CellFilter.unit,
    )

    assert torch.all(final_state.forces < 1e-4)


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@pytest.mark.parametrize("group_idx", [[0, 1, 2], [0, 0, 1]])
def test_optimize_per_system_kwargs_follow_their_systems(
    si_sim_state: SimState,
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    group_idx: list[int],
) -> None:
    """Per-system and per-group tensors reach their systems and stay with them, although
    the state is initialized in memory-sorted batches."""
    state = ts.concatenate_states([si_sim_state, ar_supercell_sim_state, si_sim_state])
    state.group_idx = torch.tensor(group_idx, device=DEVICE)
    cell_factor = torch.tensor([10.0, 20.0, 30.0], device=DEVICE, dtype=DTYPE)
    dt_start = torch.tensor([0.01, 0.02, 0.03], device=DEVICE, dtype=DTYPE)
    dt_start = dt_start[: state.n_groups]
    max_step = 2 * dt_start
    cell_filters = [ts.CellFilter.unit, ts.CellFilter.frechet, ts.CellFilter.unit]
    final_state = ts.optimize(
        state,
        lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=1,
        cell_filter=cell_filters,
        cell_factor=cell_factor,
        dt_start=dt_start,
        max_step=max_step,
    )
    assert final_state.cell_filter.tolist() == [
        ts.CellFilter.unit,
        ts.CellFilter.frechet,
        ts.CellFilter.unit,
    ]
    assert torch.equal(final_state.cell_factor.flatten(), cell_factor)
    assert torch.equal(final_state.dt, dt_start)  # FIRE's first step keeps dt
    assert torch.equal(final_state.max_step, max_step)
    with pytest.raises(ValueError, match="dt_start must have"):
        ts.optimize(state, lj_model, optimizer=ts.Optimizer.fire, dt_start=torch.ones(4))


def test_optimize_with_autobatcher(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test optimize with autobatcher."""
    states = [ar_supercell_sim_state, fe_supercell_sim_state, ar_supercell_sim_state]
    triple_state = ts.initialize_state(
        states,
        lj_model.device,
        lj_model.dtype,
    )
    autobatcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=260
    )
    final_states = ts.optimize(
        system=triple_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        autobatcher=autobatcher,
        cell_filter=ts.CellFilter.unit,
    )

    assert isinstance(final_states, SimState)
    for init_state, final_state in zip(states, final_states.split(), strict=True):
        assert torch.all(final_state.atomic_numbers == init_state.atomic_numbers)
        assert torch.any(final_state.positions != init_state.positions)


@pytest.mark.parametrize("group_idx", [None, [0, 1, 1]])
def test_optimize_with_autobatcher_and_reporting(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    group_idx: list[int] | None,
) -> None:
    """Each system's trajectory ends in its converged state, also when optimizer
    groups span several systems."""
    states = [ar_supercell_sim_state, fe_supercell_sim_state, ar_supercell_sim_state]
    triple_state = ts.initialize_state(
        states,
        lj_model.device,
        lj_model.dtype,
    )
    triple_state.positions += torch.randn_like(triple_state.positions) * 0.1
    if group_idx is not None:
        triple_state.group_idx = torch.tensor(group_idx, device=triple_state.device)

    autobatcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=300,
    )

    trajectory_files = [
        tmp_path / f"opt_{sys_idx}.h5md" for sys_idx in range(triple_state.n_systems)
    ]
    # off the cadence, final states come from the write for newly converged systems
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1000,
        prop_calculators={1: {"pe": lambda state: state.energy}},
    )

    final_states = ts.optimize(
        system=triple_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        trajectory_reporter=reporter,
        autobatcher=autobatcher,
        cell_filter=ts.CellFilter.unit,
    )

    assert all(traj_file.is_file() for traj_file in trajectory_files)

    assert isinstance(final_states, SimState)
    for init_state, final_state in zip(states, final_states.split(), strict=True):
        assert torch.all(final_state.atomic_numbers == init_state.atomic_numbers)
        assert torch.any(final_state.positions != init_state.positions)
        assert torch.all(final_state.forces < 1e-1)

    for init_state, final_state, traj_file in zip(
        states, final_states.split(), trajectory_files, strict=True
    ):
        with TorchSimTrajectory(traj_file) as traj:
            traj_state = traj.get_state(
                -1, device=init_state.device, dtype=init_state.dtype
            )
            energies = traj.get_array("pe")
            energy_steps = traj.get_steps("pe")
            assert len(energies) > 0
            assert len(energy_steps) > 0
            # Check that energy decreases during optimization
            assert energies[0] > energies[-1]

        # trajectories store float32: a few ulp of 10 A coordinates
        torch.testing.assert_close(
            traj_state.positions, final_state.positions, rtol=0, atol=1e-5
        )
        assert torch.any(traj_state.positions != init_state.positions)


def test_integrate_with_default_autobatcher(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test integration with autobatcher."""

    def mock_estimate(*_args: object, **_kwargs: object) -> float:
        return 10_000.0

    monkeypatch.setattr(
        "torch_sim.autobatching.estimate_max_memory_scaler", mock_estimate
    )

    states = [ar_supercell_sim_state, fe_supercell_sim_state, ar_supercell_sim_state]
    triple_state = ts.initialize_state(states, lj_model.device, lj_model.dtype)

    final_states = ts.integrate(
        system=triple_state,
        model=lj_model,
        integrator=ts.Integrator.nve,
        n_steps=10,
        temperature=300.0,
        timestep=0.001,
        autobatcher=True,
    )

    assert isinstance(final_states, SimState)
    for init_state, final_state in zip(states, final_states.split(), strict=True):
        assert torch.all(final_state.atomic_numbers == init_state.atomic_numbers)
        assert torch.any(final_state.positions != init_state.positions)


def test_optimize_with_default_autobatcher(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test optimize with autobatcher."""

    def mock_estimate(*_args: object, **_kwargs: object) -> float:
        return 200

    monkeypatch.setattr("torch_sim.autobatching.determine_max_batch_size", mock_estimate)

    states = [ar_supercell_sim_state, fe_supercell_sim_state, ar_supercell_sim_state]
    triple_state = ts.initialize_state(
        states,
        lj_model.device,
        lj_model.dtype,
    )

    final_states = ts.optimize(
        system=triple_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-1),
        autobatcher=True,
        cell_filter=ts.CellFilter.unit,
    )

    assert isinstance(final_states, SimState)
    for init_state, final_state in zip(states, final_states.split(), strict=True):
        assert torch.all(final_state.atomic_numbers == init_state.atomic_numbers)
        assert torch.any(final_state.positions != init_state.positions)


def test_static_single(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Test static calculation with LJ potential."""
    traj_file = tmp_path / "static.h5md"
    reporter = TrajectoryReporter(
        filenames=traj_file,
        state_frequency=1,
        prop_calculators={1: {"potential_energy": lambda state: state.energy}},
        state_kwargs={"save_forces": True},  # Enable force saving
    )

    props = ts.static(
        system=ar_supercell_sim_state,
        model=lj_model,
        trajectory_reporter=reporter,
    )

    assert isinstance(props, list)
    assert len(props) == 1  # Single system = single props dict
    assert "potential_energy" in props[0]
    assert traj_file.is_file()

    # Check that energy was computed and saved correctly
    with TorchSimTrajectory(traj_file) as traj:
        saved_energy = traj.get_array("potential_energy")
        assert len(saved_energy) == 1  # Static calc = single frame
        np.testing.assert_allclose(saved_energy[0], props[0]["potential_energy"].numpy())

        # Verify state_kwargs were applied correctly
        assert traj.get_array("atomic_numbers").shape == (
            1,
            ar_supercell_sim_state.n_atoms,
        )
        assert traj.get_array("masses").shape == (1, ar_supercell_sim_state.n_atoms)
        if lj_model.compute_forces:
            assert "forces" in traj.array_registry


def test_static_double(
    ar_double_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Test static calculation with multiple systems."""
    trajectory_files = [tmp_path / "static_0.h5md", tmp_path / "static_1.h5md"]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={1: {"potential_energy": lambda state: state.energy}},
    )

    props = ts.static(
        system=ar_double_sim_state,
        model=lj_model,
        trajectory_reporter=reporter,
    )

    assert isinstance(props, list)
    assert len(props) == 2  # Two systems = two prop dicts
    assert all("potential_energy" in p for p in props)
    assert all(f.is_file() for f in trajectory_files)

    # Check energies were saved correctly
    for idx, traj_file in enumerate(trajectory_files):
        with TorchSimTrajectory(traj_file) as traj:
            saved_energy = traj.get_array("potential_energy")
            assert len(saved_energy) == 1
            np.testing.assert_allclose(
                saved_energy[0], props[idx]["potential_energy"].numpy()
            )


@pytest.mark.parametrize(
    ("reporter_kwargs", "expect_forces"),
    [
        ({}, True),  # Default forces property
        ({"state_kwargs": None}, True),
        ({"prop_calculators": {1: {"energy": lambda state: state.energy}}}, True),
        (
            {
                "prop_calculators": {1: {"energy": lambda state: state.energy}},
                "state_kwargs": {"save_forces": False},
            },
            False,
        ),
    ],
)
def test_static_dict_reporter_forces(
    *,
    rattled_ar_supercell_stretched_sim_state: SimState,
    lj_model: LennardJonesModel,
    tmp_path: Path,
    reporter_kwargs: dict,
    expect_forces: bool,
) -> None:
    """Test that a dict reporter writes forces once unless the user disables them."""
    state = rattled_ar_supercell_stretched_sim_state
    traj_file = tmp_path / "static.h5md"
    ts.static(
        system=state,
        model=lj_model,
        trajectory_reporter=dict(filenames=[traj_file], **reporter_kwargs),
    )

    with TorchSimTrajectory(traj_file) as traj:
        assert ("forces" in traj.array_registry) == expect_forces
        if expect_forces:
            np.testing.assert_allclose(
                traj.get_array("forces"),
                lj_model(state)["forces"][None].numpy(),
            )


def test_static_with_autobatcher(
    ar_supercell_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test static calculation with autobatcher."""
    states = [ar_supercell_sim_state, fe_supercell_sim_state, ar_supercell_sim_state]
    triple_state = ts.initialize_state(
        states,
        lj_model.device,
        lj_model.dtype,
    )
    autobatcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=260,
    )

    props = ts.static(
        system=triple_state,
        model=lj_model,
        autobatcher=autobatcher,
    )

    assert isinstance(props, list)
    assert len(props) == 3  # Three systems = three prop dicts

    # Check that identical systems have identical energies
    assert torch.allclose(props[0]["potential_energy"], props[2]["potential_energy"])
    # Check that different systems have different energies
    assert not torch.allclose(props[0]["potential_energy"], props[1]["potential_energy"])


@pytest.mark.parametrize(
    ("group_idx", "max_memory_scaler"), [(None, 10), ([0, 1, 2, 2], 12)]
)
def test_static_with_autobatcher_and_reporting(
    lj_model: LennardJonesModel,
    tmp_path: Path,
    group_idx: list[int] | None,
    max_memory_scaler: float,
) -> None:
    """Test static calculation with autobatcher, trajectory reporting, and robust
    reordering, also of multi-system optimizer groups."""
    from ase.build import bulk

    # 1. Create diverse SimState objects for robust binning test
    # Atom counts: Ar(4), Fe(8), Cu(8), Ar(4, different lattice)
    s0_atoms = bulk("Ar", "fcc", a=5.2, cubic=True)
    s1_atoms = bulk("Fe", "bcc", a=2.8, cubic=True).repeat((2, 2, 1))
    s2_atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 1, 1))
    s3_atoms = bulk("Ar", "fcc", a=5.3, cubic=True)  # Different params from s0_atoms

    initial_sim_states: list[SimState] = []
    for idx, atoms_obj in enumerate((s0_atoms, s1_atoms, s2_atoms, s3_atoms)):
        sim_state_batched = ts.initialize_state(
            atoms_obj, device=lj_model.device, dtype=lj_model.dtype
        )
        sim_state = sim_state_batched.split()[0]
        torch.manual_seed(idx)  # Ensure different perturbations for each state
        sim_state.positions += torch.randn_like(sim_state.positions) * 0.05
        initial_sim_states.append(sim_state)

    batched_initial_state = ts.initialize_state(
        initial_sim_states, lj_model.device, lj_model.dtype
    )
    if group_idx is not None:
        batched_initial_state.group_idx = torch.tensor(
            group_idx, device=batched_initial_state.device
        )
    split_initial_states = batched_initial_state.split()

    # 2. Pre-calculate expected potential energies
    expected_energies = [
        lj_model(state)["energy"].item() for state in split_initial_states
    ]

    uniq_energies = set(expected_energies)
    assert len(uniq_energies) == len(expected_energies), (
        f"Need unique energies for robust ordering test. Got: {expected_energies}"
    )

    # 3. Configure BinningAutoBatcher to force multiple batches
    # Atom counts: 4, 8, 8, 4, so systems are batched like [4,4], [8], [8] and the
    # groups of 4, 8 and 12 atoms like [12], [8, 4], a bin that reverses their order
    autobatcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=max_memory_scaler,
    )

    # 4. Call ts.static with trajectory reporting
    trajectory_files = [
        tmp_path / f"static_merged_reorder_{idx}.h5md"
        for idx in range(len(split_initial_states))
    ]
    reporter = TrajectoryReporter(
        filenames=trajectory_files,
        state_frequency=1,
        prop_calculators={1: {"potential_energy": lambda state: state.energy}},
    )

    returned_props = ts.static(
        system=batched_initial_state,
        model=lj_model,
        autobatcher=autobatcher,
        trajectory_reporter=reporter,
    )

    # 5. Assertions
    assert len(returned_props) == len(expected_energies), (
        f"Expected {len(expected_energies)} prop dicts, got {len(returned_props)}"
    )
    assert all(traj_file.is_file() for traj_file in trajectory_files), (
        "Not all trajectory files were created."
    )

    for idx in range(len(expected_energies)):
        # Check returned properties list order
        actual_energy = returned_props[idx]["potential_energy"].cpu()
        err_msg = f"Energy mismatch in returned props for original state {idx}"
        np.testing.assert_allclose(
            actual_energy, expected_energies[idx], rtol=1e-5, err_msg=err_msg
        )

        # Check trajectory file content and order
        with TorchSimTrajectory(trajectory_files[idx]) as traj:
            saved_energies = traj.get_array("potential_energy")
            assert len(saved_energies) == 1
            saved_energy_traj = saved_energies[0]

            file_name = trajectory_files[idx].name
            err_msg = (
                f"Trajectory energy mismatch for original state={idx} in {file_name=}"
            )
            np.testing.assert_allclose(
                saved_energy_traj, expected_energies[idx], rtol=1e-5, err_msg=err_msg
            )

            original_state_for_traj = split_initial_states[idx]
            saved_atomic_numbers = traj.get_array("atomic_numbers")[0]
            np.testing.assert_equal(
                saved_atomic_numbers,
                original_state_for_traj.atomic_numbers[0].cpu(),
                err_msg=f"Atomic numbers mismatch for state {idx} in {file_name=}",
            )


@pytest.mark.parametrize("mode", ["w", "a"])
def test_runners_with_reporter_without_filenames(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, mode: str
) -> None:
    """static, integrate and optimize accept a reporter with property calculators only."""
    reporter = TrajectoryReporter(
        filenames=None,
        state_frequency=1,
        prop_calculators={1: {"potential_energy": lambda state: state.energy}},
        trajectory_kwargs={"mode": mode},
    )

    props = ts.static(
        system=ar_supercell_sim_state, model=lj_model, trajectory_reporter=reporter
    )

    assert isinstance(props, list)
    assert len(props) == 1
    assert "potential_energy" in props[0]
    assert isinstance(props[0]["potential_energy"], torch.Tensor)

    md_state = ts.integrate(
        system=ar_supercell_sim_state,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=3,
        temperature=300.0,
        timestep=0.002,
        trajectory_reporter=reporter,
    )
    assert isinstance(md_state, MDState)
    opt_state = ts.optimize(
        system=ar_supercell_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=3,
        steps_between_swaps=1,
        trajectory_reporter=reporter,
    )
    assert isinstance(opt_state, ts.optimizers.FireState)


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
def test_optimize_resumes_with_partial_batch(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel, tmp_path: Path
) -> None:
    """Resuming with only some systems in flight reports to just their files."""
    n_systems = 4
    systems = ts.concatenate_states([ar_supercell_sim_state] * n_systems)
    generator = torch.Generator(device=systems.device).manual_seed(0)
    systems.positions += 0.05 * torch.randn(
        systems.positions.shape,
        generator=generator,
        dtype=systems.dtype,
        device=systems.device,
    )
    filenames = [tmp_path / f"resume_{idx}.h5" for idx in range(n_systems)]
    never_converged = lambda state, _energy: torch.zeros(  # noqa: E731
        state.n_systems, dtype=torch.bool, device=state.device
    )
    for max_steps, mode in ((10, "w"), (20, "a")):  # the second call resumes
        autobatcher = InFlightAutoBatcher(  # 2 of 4 systems fit
            lj_model,
            memory_scales_with="n_atoms",
            max_memory_scaler=2 * ar_supercell_sim_state.n_atoms,
        )
        ts.optimize(
            systems,
            lj_model,
            optimizer=ts.Optimizer.fire,
            convergence_fn=never_converged,
            max_steps=max_steps,
            steps_between_swaps=5,
            autobatcher=autobatcher,
            trajectory_reporter={
                "filenames": filenames,
                "state_frequency": 1,
                "trajectory_kwargs": {"mode": mode},
            },
        )

    for filename in filenames:
        with TorchSimTrajectory(filename, mode="r") as traj:
            assert traj.get_steps("positions").tolist() == list(range(21))


FRECHET = {"cell_filter": ts.CellFilter.frechet}
FIRE, CELL_FIRE = ts.optimizers.FireState, ts.optimizers.CellFireState
UNIT = {"cell_filter": ts.CellFilter.unit}
FIRE_OPT = ts.Optimizer.fire


@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
@pytest.mark.parametrize(
    (
        "first_init_kwargs",
        "second_optimizer",
        "second_init_kwargs",
        "expected_type",
        "reinit",
    ),
    [
        pytest.param(None, FIRE_OPT, None, FIRE, False, id="resume-fire"),
        pytest.param(FRECHET, FIRE_OPT, FRECHET, CELL_FIRE, False, id="resume-cell"),
        pytest.param(FRECHET, FIRE_OPT, None, CELL_FIRE, False, id="resume-no-kwargs"),
        pytest.param(
            None, FIRE_OPT, {"dt_start": 0.05}, FIRE, False, id="keep-initial-values"
        ),
        pytest.param(
            None, FIRE_OPT, {"fire_flavor": "ase_fire"}, FIRE, False, id="same-setting"
        ),
        pytest.param(None, FIRE_OPT, {"max_step": 0.1}, FIRE, True, id="change-setting"),
        pytest.param(
            None, FIRE_OPT, {"fire_flavor": "vv_fire"}, FIRE, True, id="change-flavor"
        ),
        pytest.param(None, FIRE_OPT, FRECHET, CELL_FIRE, True, id="add-cell-filter"),
        pytest.param(UNIT, FIRE_OPT, FRECHET, CELL_FIRE, True, id="switch-cell-filter"),
        *(
            pytest.param(
                FRECHET, FIRE_OPT, FRECHET | change, CELL_FIRE, True, id=f"change-{key}"
            )
            for change in (
                {"scalar_pressure": 0.1},
                {"hydrostatic_strain": True},
                {"constant_volume": True},
                {"cell_factor": 5.0},
                {"frechet_method": "BE"},
            )
            for key in change
        ),
        pytest.param(
            FRECHET, FIRE_OPT, {"cell_filter": None}, FIRE, True, id="drop-cell-filter"
        ),
        pytest.param(
            None, ts.Optimizer.bfgs, None, ts.optimizers.BFGSState, True, id="to-bfgs"
        ),
    ],
)
def test_optimize_from_optimizer_state(
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    *,
    first_init_kwargs: dict | None,
    second_optimizer: ts.Optimizer,
    second_init_kwargs: dict | None,
    expected_type: type,
    reinit: bool,
) -> None:
    """optimize continues an optimizer state unless the requested init differs."""
    expanded = ar_supercell_sim_state.clone()
    expanded.set_cell(1.05 * expanded.cell, scale_atoms=True)
    first = ts.optimize(
        expanded,
        lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=20,
        **(first_init_kwargs or {}),
    )
    init_fn, step_fn = ts.optimizers.OPTIM_REGISTRY[second_optimizer]
    n_init_calls = 0

    def counting_init(**kwargs: object) -> ts.optimizers.OptimState:
        nonlocal n_init_calls
        n_init_calls += 1
        return init_fn(**kwargs)

    monkeypatch.setitem(
        ts.optimizers.OPTIM_REGISTRY, second_optimizer, (counting_init, step_fn)
    )
    second = ts.optimize(
        first,
        lj_model,
        optimizer=second_optimizer,
        max_steps=20,
        **(second_init_kwargs or {}),
    )
    assert type(second) is expected_type
    assert (n_init_calls > 0) == reinit
    if isinstance(second, ts.optimizers.CellFireState):  # requested settings hold
        kwargs = second_init_kwargs or first_init_kwargs or {}
        assert second.cell_filter.tolist() == [kwargs["cell_filter"]]
        hydrostatic_strain = kwargs.get("hydrostatic_strain", False)
        assert second.hydrostatic_strain.tolist() == [hydrostatic_strain]
        constant_volume = kwargs.get("constant_volume", False)
        assert second.constant_volume.tolist() == [constant_volume]
        pressure = kwargs.get("scalar_pressure", 0.0)
        eye = torch.eye(3, device=DEVICE, dtype=DTYPE)
        assert (second.pressure == pressure * eye).all()
        cell_factor = kwargs.get("cell_factor", ar_supercell_sim_state.n_atoms)
        assert second.cell_factor.flatten().tolist() == [cell_factor]
        assert second.frechet_method == kwargs.get("frechet_method")


def test_static_after_optimize(lj_model: LennardJonesModel) -> None:
    """Tests that we can calculate static properties after an optimize run."""
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    initial_state = ts.io.atoms_to_state(
        atoms, device=lj_model.device, dtype=lj_model.dtype
    )

    final_state = ts.optimize(
        system=initial_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=100,
    )

    results = ts.static(
        system=final_state,
        model=lj_model,
    )
    assert results[0]["potential_energy"] == final_state.energy


def test_readme_example(lj_model: LennardJonesModel, tmp_path: Path) -> None:
    # this tests the example from the readme, update as needed

    from ase.build import bulk

    cu_atoms = bulk("Cu", "fcc", a=3.58, cubic=True).repeat((2, 2, 2))
    many_cu_atoms = [cu_atoms] * 5
    trajectory_files = [tmp_path / f"Cu_traj_{i}.h5md" for i in range(len(many_cu_atoms))]

    # run them all simultaneously with batching
    final_state = ts.integrate(
        system=many_cu_atoms,
        model=lj_model,  # using LJ instead of MACE for testing
        n_steps=50,
        timestep=0.002,
        temperature=1000,
        integrator=ts.Integrator.nvt_langevin,
        trajectory_reporter={"filenames": trajectory_files, "state_frequency": 10},
    )

    # extract the final energy from the trajectory file
    final_energies = []
    for filename in trajectory_files:
        with ts.TorchSimTrajectory(filename) as traj:
            final_energies.append(traj.get_array("potential_energy")[-1])

    assert len(final_energies) == len(trajectory_files)

    # relax all of the high temperature states
    relaxed_state = ts.optimize(
        system=final_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        # autobatcher left off for the CPU-based LJ model in this test
        cell_filter=ts.CellFilter.frechet,
    )

    assert relaxed_state.energy.shape == (final_state.n_systems,)


@pytest.fixture
def mock_state() -> Callable:
    """Create a mock state for testing convergence functions."""
    n_systems, n_atoms = 2, 8
    torch.manual_seed(0)  # deterministic forces

    class MockState:
        def __init__(self, *, include_cell_forces: bool = True) -> None:
            self.forces = torch.randn(n_atoms, 3, device=DEVICE, dtype=DTYPE)
            self.system_idx = torch.repeat_interleave(
                torch.arange(n_systems), n_atoms // n_systems
            )
            self.device = DEVICE
            self.dtype = DTYPE
            self.n_systems = n_systems
            if include_cell_forces:
                self.cell_forces = torch.randn(
                    n_systems, 3, 3, device=DEVICE, dtype=DTYPE
                )

    return MockState


@pytest.mark.parametrize(
    ("force_tol", "include_cell_forces", "has_cell_forces", "should_error"),
    [
        (1e-2, True, True, False),  # Standard case with cell forces
        (1e-2, False, False, False),  # Standard case without cell forces
        (1e2, True, True, False),  # High tolerance - should converge
        (1e-6, True, True, False),  # Low tolerance - may not converge
        (1e-2, True, False, True),  # Error case - cell forces required but missing
    ],
)
def test_generate_force_convergence_fn(
    *,
    ar_supercell_sim_state: SimState,
    lj_model: LennardJonesModel,
    mock_state: Callable,
    force_tol: float,
    include_cell_forces: bool,
    has_cell_forces: bool,
    should_error: bool,
) -> None:
    """Test generate_force_convergence_fn with various parameter combinations."""
    # Use mock state for error case, real state otherwise
    if should_error:
        state = mock_state(include_cell_forces=False)
    else:
        # Create a proper state with forces from the model output
        model_output = lj_model(ar_supercell_sim_state)

        state = MDState.from_state(
            ar_supercell_sim_state,
            energy=model_output["energy"],
            forces=model_output["forces"],
            momenta=torch.zeros_like(ar_supercell_sim_state.positions),
        )

        if has_cell_forces:
            state.cell_forces = torch.randn(
                *(ar_supercell_sim_state.n_systems, 3, 3),
                device=ar_supercell_sim_state.device,
                dtype=ar_supercell_sim_state.dtype,
            )

    convergence_fn = ts.generate_force_convergence_fn(
        force_tol=force_tol, include_cell_forces=include_cell_forces
    )

    if should_error:
        with pytest.raises(ValueError, match="cell_forces not found in state"):
            convergence_fn(state)
    else:
        result = convergence_fn(state)
        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.bool
        assert result.shape == (state.n_systems,)


def test_generate_force_convergence_fn_tolerance_ordering(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Test that higher tolerances are less restrictive than lower ones."""
    model_output = lj_model(ar_supercell_sim_state)

    test_state = MDState.from_state(
        ar_supercell_sim_state,
        energy=model_output["energy"],
        forces=model_output["forces"],
        momenta=torch.zeros_like(ar_supercell_sim_state.positions),
    )
    test_state.cell_forces = torch.randn(
        ar_supercell_sim_state.n_systems,
        3,
        3,
        device=ar_supercell_sim_state.device,
        dtype=ar_supercell_sim_state.dtype,
    )

    tolerances = [1e-4, 1e-2, 1e0, 1e2]
    results = [
        ts.generate_force_convergence_fn(force_tol=tol)(test_state) for tol in tolerances
    ]

    # If converged at lower tolerance, must be converged at higher tolerance
    for idx in range(len(tolerances) - 1):
        # Logical implication: results[idx] → results[idx + 1]
        # Equivalent to: ~results[idx] | results[idx + 1]
        implication = torch.logical_or(torch.logical_not(results[idx]), results[idx + 1])
        assert implication.all()


@pytest.mark.parametrize(
    ("atomic_forces", "cell_forces", "force_tol", "expected_convergence"),
    [
        ([0.05, 0.05], [0.05, 0.05], 0.1, [True, True]),  # Both converged
        ([0.15, 0.05], [0.05, 0.05], 0.1, [False, True]),  # Only second converged
        ([0.05, 0.05], [0.15, 0.05], 0.1, [False, True]),  # Cell forces block first
        ([0.15, 0.15], [0.15, 0.15], 0.1, [False, False]),  # None converged
    ],
)
def test_generate_force_convergence_fn_logic(
    atomic_forces: list[float],
    cell_forces: list[float],
    force_tol: float,
    expected_convergence: list[bool],
) -> None:
    """Test convergence logic with controlled force values."""
    device, dtype = torch.device("cpu"), torch.float64
    n_systems, n_atoms = len(atomic_forces), 8

    class ControlledMockState:
        def __init__(self) -> None:
            self.n_systems = n_systems
            self.device, self.dtype = device, dtype
            self.system_idx = torch.repeat_interleave(
                torch.arange(n_systems), n_atoms // n_systems
            )

            # Set specific force magnitudes per system
            self.forces = torch.zeros(n_atoms, 3, device=device, dtype=dtype)
            self.cell_forces = torch.zeros(n_systems, 3, 3, device=device, dtype=dtype)

            for sys_idx, (atomic_force, cell_force) in enumerate(
                zip(atomic_forces, cell_forces, strict=False)
            ):
                system_mask = self.system_idx == sys_idx
                self.forces[system_mask, 0] = atomic_force
                self.cell_forces[sys_idx, 0, 0] = cell_force

    state = ControlledMockState()
    convergence_fn = ts.generate_force_convergence_fn(
        force_tol=force_tol, include_cell_forces=True
    )
    result = convergence_fn(state)

    assert result.tolist() == expected_convergence


def test_generate_force_convergence_fn_ignores_last_energy(
    ar_supercell_sim_state: SimState, lj_model: LennardJonesModel
) -> None:
    """Test that convergence function ignores last_energy parameter."""
    model_output = lj_model(ar_supercell_sim_state)

    test_state = MDState.from_state(
        ar_supercell_sim_state,
        energy=model_output["energy"],
        forces=model_output["forces"],
        momenta=torch.zeros_like(ar_supercell_sim_state.positions),
    )

    convergence_fn = ts.generate_force_convergence_fn(
        force_tol=1e-2, include_cell_forces=False
    )

    results = [
        convergence_fn(test_state),
        convergence_fn(test_state, last_energy=torch.tensor([1.0])),
        convergence_fn(test_state, last_energy=None),
    ]

    # All results should be identical
    assert all(torch.equal(results[0], result) for result in results[1:])


def test_generate_force_convergence_fn_default_behavior(
    mock_state: Callable,
) -> None:
    """Test that default behavior includes cell forces."""
    state = mock_state(include_cell_forces=True)
    # Set very small forces to ensure convergence
    state.forces.fill_(0.01)
    state.cell_forces.fill_(0.01)

    # Default and explicit should give same results
    default_fn = ts.generate_force_convergence_fn(force_tol=0.1)
    explicit_fn = ts.generate_force_convergence_fn(
        force_tol=0.1, include_cell_forces=True
    )

    result_default = default_fn(state)
    result_explicit = explicit_fn(state)

    assert torch.equal(result_default, result_explicit)
    assert result_default.all()  # Should converge with low forces
