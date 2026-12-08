from collections.abc import Callable

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, make_left_handed
from torch_sim.integrators import initialize_momenta
from torch_sim.integrators.md import MDState, momentum_step
from torch_sim.integrators.npt import _npt_langevin_anisotropic_compute_cell_force
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.state import coerce_prng
from torch_sim.units import MetalUnits


def test_initialize_momenta_basic() -> None:
    """Test basic functionality of initialize_momenta."""
    seed = 42

    # Create test inputs for 3 systems with 2 atoms each
    n_atoms = 8
    positions = torch.randn(n_atoms, 3, dtype=DTYPE, device=DEVICE)
    masses = torch.rand(n_atoms, dtype=DTYPE, device=DEVICE) + 0.5
    system_idx = torch.tensor(
        [0, 0, 1, 1, 2, 2, 3, 3], device=DEVICE
    )  # 3 systems with 2 atoms each
    kT = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=DTYPE, device=DEVICE)

    # Run the function
    gen = coerce_prng(seed, device=DEVICE)
    momenta = initialize_momenta(positions, masses, system_idx, kT, generator=gen)

    # Basic checks
    assert momenta.shape == positions.shape
    assert momenta.dtype == DTYPE
    assert momenta.device == DEVICE

    # Check that each system has zero center of mass momentum
    for sys_idx in range(4):
        system_mask = system_idx == sys_idx
        system_momenta = momenta[system_mask]
        com_momentum = torch.mean(system_momenta, dim=0)
        assert torch.allclose(
            com_momentum, torch.zeros(3, dtype=DTYPE, device=DEVICE), atol=1e-10
        )

    # Check that the center of mass velocity is removed from every atom
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    raw_momenta = torch.randn(
        positions.shape, device=DEVICE, dtype=DTYPE, generator=generator
    ) * torch.sqrt(masses * kT[system_idx]).unsqueeze(-1)
    for sys_idx in range(4):
        system_mask = system_idx == sys_idx
        system_masses = masses[system_mask].unsqueeze(-1)
        com_velocity = raw_momenta[system_mask].sum(dim=0) / system_masses.sum()
        expected = raw_momenta[system_mask] - system_masses * com_velocity
        assert torch.allclose(momenta[system_mask], expected)


def test_initialize_momenta_single_atoms() -> None:
    """Test that initialize_momenta preserves momentum for systems with single atoms."""
    seed = 42

    # Create test inputs with some systems having single atoms
    positions = torch.randn(5, 3, dtype=DTYPE, device=DEVICE)
    masses = torch.rand(5, dtype=DTYPE, device=DEVICE) + 0.5
    system_idx = torch.tensor(
        [0, 1, 1, 2, 3], device=DEVICE
    )  # systems 0, 2, and 3 have single atoms
    kT = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=DTYPE, device=DEVICE)

    # Generate momenta and save the raw values before COM correction
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    raw_momenta = torch.randn(
        positions.shape, device=DEVICE, dtype=DTYPE, generator=generator
    ) * torch.sqrt(masses * kT[system_idx]).unsqueeze(-1)

    # Run the function
    gen = coerce_prng(seed, device=DEVICE)
    momenta = initialize_momenta(positions, masses, system_idx, kT, generator=gen)

    # Check that single-atom systems have unchanged momenta
    for sys_idx in (0, 2, 3):  # Single atom systems
        system_mask = system_idx == sys_idx
        # The momentum should be exactly the same as the raw value for single atoms
        assert torch.allclose(momenta[system_mask], raw_momenta[system_mask])

    # Check that multi-atom systems have zero COM
    for sys_idx in (1,):  # Multi-atom systems
        system_mask = system_idx == sys_idx
        system_momenta = momenta[system_mask]
        com_momentum = torch.mean(system_momenta, dim=0)
        assert torch.allclose(
            com_momentum, torch.zeros(3, dtype=DTYPE, device=DEVICE), atol=1e-10
        )


@pytest.mark.parametrize(
    ("init_fn", "conserves_momentum"),
    [
        (ts.nve_init, True),
        (ts.nvt_vrescale_init, True),
        (ts.nvt_nose_hoover_init, True),
        (ts.npt_nose_hoover_isotropic_init, True),
        (ts.npt_crescale_init, True),
        (ts.nvt_langevin_init, False),
        (ts.npt_langevin_isotropic_init, False),
        (ts.npt_langevin_anisotropic_init, False),
    ],
)
@pytest.mark.parametrize("from_langevin", [False, True])
def test_initial_temperature_matches_target(
    lj_model: LennardJonesModel,
    init_fn: Callable[..., MDState],
    *,
    conserves_momentum: bool,
    from_langevin: bool,
) -> None:
    """Sampled or continued momenta read the target temperature on average."""
    # Momentum-conserving dynamics drop the COM motion and its 3 DOF, also when
    # continuing from Langevin, whose noise thermalizes it, so Langevin keeps it and
    # counts all 3N DOF. Getting either wrong is off by (N - 1) / N = 0.875 for 8
    # atoms, ~7 standard errors here.
    n_sys, temperature = 256, 40.0
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((2, 1, 1))
    state = ts.io.atoms_to_state([atoms] * n_sys, device=DEVICE, dtype=DTYPE)
    state.rng = 0
    kT = temperature * MetalUnits.temperature
    if from_langevin:  # momenta with COM motion
        state = ts.nvt_langevin_init(state, lj_model, kT=kT)
    md_state = init_fn(state, lj_model, kT=kT, dt=0.004 * MetalUnits.time)

    n_dof = 3 * len(atoms) - (3 if conserves_momentum else 0)
    assert md_state.get_number_of_degrees_of_freedom().tolist() == [n_dof] * n_sys
    total = torch.zeros(n_sys, 3, dtype=DTYPE, device=DEVICE)
    total.index_add_(0, md_state.system_idx, md_state.momenta)
    assert (total.norm(dim=1).max() < 1e-12) == conserves_momentum
    mean_ratio = (md_state.calc_temperature() / temperature).mean().item()
    assert abs(mean_ratio - 1) < 0.05  # ~3 standard errors


def test_npt_langevin(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    n_steps = 200
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    external_pressure = torch.tensor(10.0, dtype=DTYPE) * MetalUnits.pressure
    alpha = 40 * dt
    cell_alpha = alpha
    b_tau = 1 / (1000 * dt)

    # Initialize integrator using new direct API
    ar_double_sim_state.rng = 42
    state = ts.npt_langevin_anisotropic_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        alpha=alpha,
        cell_alpha=cell_alpha,
        b_tau=b_tau,
    )

    # Run dynamics for several steps
    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.npt_langevin_anisotropic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    for mean_temp in mean_temps:
        assert (
            abs(mean_temp - kT.item() / MetalUnits.temperature) < 150.0
        )  # Allow for thermal fluctuations

    # Check energy is stable for each trajectory
    for traj in energies_list:
        energy_std = torch.tensor(traj).std()
        assert energy_std < 1.0  # Adjust threshold as needed

    # Check positions and momenta have correct shapes
    n_atoms = 8

    # Verify the two systems remain distinct
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001  # Systems should remain separated


def test_npt_langevin_isotropic(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    n_steps = 200
    dt = torch.tensor(0.001, dtype=DTYPE) * MetalUnits.time
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    external_pressure = torch.tensor(10.0, dtype=DTYPE) * MetalUnits.pressure
    alpha = 1 * dt
    cell_alpha = 10 * dt
    b_tau = 30 * dt

    ar_double_sim_state.rng = 42
    state = ts.npt_langevin_isotropic_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        alpha=alpha,
        cell_alpha=cell_alpha,
        b_tau=b_tau,
    )

    # Check strain state shape
    assert state.cell_positions.shape == (2,)  # scalar strain per system

    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.npt_langevin_isotropic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )

        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    temperatures_tensor = torch.stack(temperatures)
    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    assert len(energies_list[0]) == n_steps

    mean_temps = torch.mean(temperatures_tensor, dim=0)
    for mean_temp in mean_temps:
        assert abs(mean_temp - kT.item() / MetalUnits.temperature) < 150.0

    for traj in energies_list:
        energy_std = torch.tensor(traj).std()
        assert energy_std < 1.0

    # Cell reconstruction is consistent
    assert torch.allclose(state.cell, state.current_cell)


def test_npt_langevin_multi_kt(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    n_steps = 200
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor([300, 10_000], dtype=DTYPE) * MetalUnits.temperature
    external_pressure = torch.tensor(0, dtype=DTYPE) * MetalUnits.pressure
    alpha = 40 * dt
    cell_alpha = alpha
    b_tau = 1 / (1000 * dt)

    # Initialize integrator using new direct API
    ar_double_sim_state.rng = 42
    state = ts.npt_langevin_anisotropic_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        alpha=alpha,
        cell_alpha=cell_alpha,
        b_tau=b_tau,
    )

    # Run dynamics for several steps
    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.npt_langevin_anisotropic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    assert torch.allclose(mean_temps, kT / MetalUnits.temperature, rtol=0.5)


def test_nvt_langevin(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    n_steps = 100
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300, dtype=DTYPE) * MetalUnits.temperature

    # Initialize integrator
    ar_double_sim_state.rng = 42
    state = ts.nvt_langevin_init(state=ar_double_sim_state, model=lj_model, kT=kT)
    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.nvt_langevin_step(state=state, model=lj_model, dt=dt, kT=kT)

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    for mean_temp in mean_temps:
        assert (
            abs(mean_temp - kT.item() / MetalUnits.temperature) < 100.0
        )  # Allow for thermal fluctuations

    # Check energy is stable for each trajectory
    for traj in energies_list:
        energy_std = torch.tensor(traj).std()
        assert energy_std < 1.0  # Adjust threshold as needed

    # Check positions and momenta have correct shapes
    n_atoms = 8

    # Verify the two systems remain distinct
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001  # Systems should remain separated


def test_nvt_langevin_multi_kt(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    n_steps = 200
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor([300, 10_000], dtype=DTYPE) * MetalUnits.temperature

    # Initialize integrator
    ar_double_sim_state.rng = 42
    state = ts.nvt_langevin_init(state=ar_double_sim_state, model=lj_model, kT=kT)
    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.nvt_langevin_step(state=state, model=lj_model, dt=dt, kT=kT)

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    assert torch.allclose(mean_temps, kT / MetalUnits.temperature, rtol=0.5)


def test_nvt_nose_hoover(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    dtype = torch.float64
    n_steps = 100
    dt = torch.tensor(0.001, dtype=dtype)
    kT = torch.tensor(300, dtype=dtype) * MetalUnits.temperature

    # Run dynamics for several steps
    ar_double_sim_state.rng = 42
    state = ts.nvt_nose_hoover_init(
        state=ar_double_sim_state, model=lj_model, dt=dt, kT=kT
    )
    energies = []
    temperatures = []
    invariants = []
    for _step in range(n_steps):
        state = ts.nvt_nose_hoover_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
        )

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)
        invariants.append(ts.nvt_nose_hoover_invariant(state, kT))

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]
    assert torch.allclose(
        temperatures_tensor[-1],
        torch.tensor([305.6400, 305.4556], dtype=dtype),
    )

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    invariants_tensor = torch.stack(invariants)

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    for mean_temp in mean_temps:
        assert (
            abs(mean_temp - kT.item() / MetalUnits.temperature) < 100.0
        )  # Allow for thermal fluctuations

    # Check energy is stable for each trajectory
    for traj in energies_list:
        energy_std = torch.tensor(traj).std()
        assert energy_std < 1.0  # Adjust threshold as needed

    # Check invariant conservation (should be roughly constant)
    for traj_idx in range(invariants_tensor.shape[1]):
        invariant_traj = invariants_tensor[:, traj_idx]
        invariant_std = invariant_traj.std()
        # Allow for some drift but should be relatively stable
        # Less than 10% relative variation
        assert invariant_std / invariant_traj.mean() < 0.1

    # Check positions and momenta have correct shapes
    n_atoms = 8

    # Verify the two systems remain distinct
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001  # Systems should remain separated


def test_nvt_nose_hoover_multi_equivalent_to_single(
    mixed_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test that nvt_nose_hoover with multiple identical kT values behaves like
    running different single kT, assuming same initial state
    (most importantly same momenta)."""
    dtype = torch.float64
    n_steps = 100
    dt = torch.tensor(0.001, dtype=dtype)
    kT = torch.tensor(300, dtype=dtype) * MetalUnits.temperature

    final_temperatures = []
    initial_momenta = []
    # Run dynamics for several steps
    for i in range(mixed_double_sim_state.n_systems):
        sub_state = mixed_double_sim_state[i]
        sub_state.rng = 42
        state = ts.nvt_nose_hoover_init(state=sub_state, model=lj_model, dt=dt, kT=kT)
        initial_momenta.append(state.momenta.clone())
        for _step in range(n_steps):
            state = ts.nvt_nose_hoover_step(
                state=state,
                model=lj_model,
                dt=dt,
                kT=kT,
            )

            # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        final_temperatures.append(temp / MetalUnits.temperature)

    initial_momenta_tensor = torch.concat(initial_momenta)
    final_temperatures = torch.concat(final_temperatures)
    mixed_double_sim_state.rng = 42
    state = ts.nvt_nose_hoover_init(
        state=mixed_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        momenta=initial_momenta_tensor,
    )
    for _step in range(n_steps):
        state = ts.nvt_nose_hoover_step(state=state, model=lj_model, dt=dt, kT=kT)

        # Calculate instantaneous temperature from kinetic energy
    temp = ts.calc_kT(
        masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
    )

    assert torch.allclose(final_temperatures, temp / MetalUnits.temperature)

    # Slicing, splitting and .to() keep each system's own chain
    torch.testing.assert_close(state[1].chain.momenta, state.chain.momenta[1:])
    rejoined = ts.concatenate_states(state.split())
    torch.testing.assert_close(rejoined.chain.momenta, state.chain.momenta)
    assert state.to(dtype=torch.float32).chain.momenta.dtype == torch.float32


def test_nvt_nose_hoover_multi_kt(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    dtype = torch.float64
    n_steps = 200
    dt = torch.tensor(0.001, dtype=dtype)
    kT = torch.tensor([300, 10_000], dtype=dtype) * MetalUnits.temperature

    # Run dynamics for several steps
    ar_double_sim_state.rng = 42
    state = ts.nvt_nose_hoover_init(
        state=ar_double_sim_state, model=lj_model, dt=dt, kT=kT
    )
    energies = []
    temperatures = []
    invariants = []
    for _step in range(n_steps):
        state = ts.nvt_nose_hoover_step(state=state, model=lj_model, dt=dt, kT=kT)

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)
        invariants.append(ts.nvt_nose_hoover_invariant(state, kT))

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    invariants_tensor = torch.stack(invariants)

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    assert torch.allclose(mean_temps, kT / MetalUnits.temperature, rtol=0.5)

    # Check invariant conservation for each system
    for traj_idx in range(invariants_tensor.shape[1]):
        invariant_traj = invariants_tensor[:, traj_idx]
        invariant_std = invariant_traj.std()
        # Allow for some drift but should be relatively stable
        # Less than 10% relative variation
        assert invariant_std / invariant_traj.mean() < 0.1


def test_nvt_vrescale(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    n_steps = 100
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300, dtype=DTYPE) * MetalUnits.temperature

    # Initialize integrator
    ar_double_sim_state.rng = 42
    state = ts.nvt_vrescale_init(state=ar_double_sim_state, model=lj_model, kT=kT)
    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.nvt_vrescale_step(model=lj_model, state=state, dt=dt, kT=kT)

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    for mean_temp in mean_temps:
        assert (
            abs(mean_temp - kT.item() / MetalUnits.temperature) < 100.0
        )  # Allow for thermal fluctuations

    # Check energy is stable for each trajectory
    for traj in energies_list:
        energy_std = torch.tensor(traj).std()
        assert energy_std < 1.0  # Adjust threshold as needed

    # Check positions and momenta have correct shapes
    n_atoms = 8

    # Verify the two systems remain distinct
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001  # Systems should remain separated


def test_npt_crescale_triclinic(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    n_steps = 200
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    external_pressure = torch.tensor(10.0, dtype=DTYPE) * MetalUnits.pressure
    tau_p = torch.tensor(0.1, dtype=DTYPE)
    isothermal_compressibility = torch.tensor(1e-4, dtype=DTYPE)

    # Initialize integrator using new direct API
    ar_double_sim_state.rng = 42
    state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        tau_p=tau_p,
        isothermal_compressibility=isothermal_compressibility,
    )

    # Run dynamics for several steps
    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.npt_crescale_triclinic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    for mean_temp in mean_temps:
        assert (
            abs(mean_temp - kT.item() / MetalUnits.temperature) < 150.0
        )  # Allow for thermal fluctuations

    # Check energy is stable for each trajectory
    for traj in energies_list:
        energy_std = torch.tensor(traj).std()
        assert energy_std < 1.0  # Adjust threshold as needed

    # Check positions and momenta have correct shapes
    n_atoms = 8

    # Verify the two systems remain distinct
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001  # Systems should remain separated


@pytest.mark.parametrize(
    "integrator_name", ["npt_crescale_isotropic", "npt_crescale_triclinic"]
)
def test_npt_crescale_default_coupling_is_stable(integrator_name: str) -> None:
    """The barostat defaults must not blow the cell up.

    Every other c-rescale test passes ``tau_p``/``isothermal_compressibility``
    explicitly, so the *defaults* were never exercised. With ``tau_p = 3 * dt``
    the barostat relaxes pressure on the timescale of a single step, so it
    integrates the instantaneous virial-pressure noise of a small cell as if it
    were signal: this equilibrated LJ solid, held at its own pressure, tripled
    in volume within ~4 steps and then crashed the neighbour list.

    Guidance puts the barostat time at 10^2-10^4 timesteps (GROMACS' default
    tau-p is 5 ps and its first-order coupling requires >=5 steps per tau;
    LAMMPS recommends "a Pdamp of around 1000 timesteps").

    Uses a local reduced-unit LJ model rather than the ``lj_model`` fixture:
    the fixture's argon is far softer than the default compressibility assumes
    (1e-6 bar^-1 ~ 100 GPa), and since only the ratio beta/tau_p enters the
    equations of motion that mismatch lengthens the effective coupling time and
    masks the instability.
    """
    model = LennardJonesModel(
        sigma=1.0,
        epsilon=1.0,
        cutoff=1.2,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
    )
    atoms = bulk("Ar", "fcc", a=2**0.5 * 2 ** (1 / 6)).repeat((3, 3, 3))
    state = ts.io.atoms_to_state([atoms], device=DEVICE, dtype=DTYPE)
    state.rng = 42

    step_fn = getattr(ts, f"{integrator_name}_step")
    dt = torch.tensor(0.002, dtype=DTYPE)
    kT = torch.tensor(5.0, dtype=DTYPE) * MetalUnits.temperature
    # Hold the system at its own pressure: any volume runaway is the barostat's
    # doing, not a response to a genuine pressure imbalance.
    external_pressure = torch.tensor(0.0, dtype=DTYPE)

    state = ts.npt_crescale_init(state=state, model=model, dt=dt, kT=kT)
    initial_volume = state.volume.clone()

    for step in range(100):
        state = step_fn(
            state=state, model=model, dt=dt, kT=kT, external_pressure=external_pressure
        )
        assert torch.isfinite(state.cell).all(), (
            f"{integrator_name}: non-finite cell at step {step + 1} with default "
            "barostat coupling"
        )

    ratio = (state.volume / initial_volume).tolist()
    assert all(0.5 < r < 2.0 for r in ratio), (
        f"{integrator_name}: default barostat changed the volume by {ratio} in "
        "100 steps at the system's own pressure"
    )


def test_npt_crescale_init_accepts_per_system_coupling(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """``tau_p``/``isothermal_compressibility`` may be given per system.

    Both are declared ``float | torch.Tensor``, stored as ``[n_systems]`` and
    consumed per system by the barostat, so a batch must be able to mix (say)
    a soft and a stiff material. A ``x or default`` guard silently broke this:
    a multi-element tensor raises "Boolean value of Tensor with more than one
    value is ambiguous", and a legitimate 0.0 was replaced by the default.
    """
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    tau_p = torch.tensor([0.1, 0.05], dtype=DTYPE, device=DEVICE)
    compressibility = torch.tensor([1e-4, 5e-5], dtype=DTYPE, device=DEVICE)

    ar_double_sim_state.rng = 42
    state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        tau_p=tau_p,
        isothermal_compressibility=compressibility,
    )

    assert torch.allclose(state.tau_p, tau_p)
    assert torch.allclose(state.isothermal_compressibility, compressibility)

    # Scalars still broadcast to every system.
    ar_double_sim_state.rng = 42
    scalar_state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        tau_p=0.1,
        isothermal_compressibility=1e-4,
    )
    assert scalar_state.tau_p.shape == (ar_double_sim_state.n_systems,)
    assert scalar_state.isothermal_compressibility.shape == (
        ar_double_sim_state.n_systems,
    )


def test_npt_crescale_triclinic_shear(  # noqa: PLR0915
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test anisotropic crescale with off-diagonal (shear) external stress."""
    n_steps = 200
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    tau_p = torch.tensor(0.1, dtype=DTYPE)
    isothermal_compressibility = torch.tensor(1e-4, dtype=DTYPE)

    # Full 3x3 external pressure tensor with shear components
    p_hydro = 10.0 * MetalUnits.pressure
    shear = 1.0 * MetalUnits.pressure
    external_pressure = torch.tensor(
        [
            [p_hydro, shear, 0.0],
            [shear, p_hydro, 0.0],
            [0.0, 0.0, p_hydro],
        ],
        dtype=DTYPE,
    )

    # Initialize integrator
    ar_double_sim_state.rng = 42
    state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        tau_p=tau_p,
        isothermal_compressibility=isothermal_compressibility,
    )

    # Verify initial cell fields are stored
    assert state.initial_cell is not None
    assert state.initial_cell_inv is not None
    assert state.initial_volume is not None

    initial_cell = state.cell.clone()

    # Run dynamics
    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.npt_crescale_triclinic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    temperatures_tensor = torch.stack(temperatures)
    energies_tensor = torch.stack(energies)

    # Basic sanity checks
    assert len(energies[0]) == state.n_systems

    # Check temperature is roughly maintained
    mean_temps = torch.mean(temperatures_tensor, dim=0)
    for mean_temp in mean_temps:
        assert abs(mean_temp - kT.item() / MetalUnits.temperature) < 150.0

    # With no forces or noise and tiny momenta, atoms must move with the cell
    free_model = LennardJonesModel(
        sigma=3.405, epsilon=0.0, device=DEVICE, dtype=DTYPE, compute_stress=True
    )
    zero_kT = torch.tensor(0.0, dtype=DTYPE)
    free_state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=free_model,
        dt=dt,
        kT=zero_kT,
        tau_p=10 * dt,
        isothermal_compressibility=torch.tensor(1.0, dtype=DTYPE),
    )
    free_state.momenta = torch.full_like(free_state.momenta, 1e-9)

    def frac_positions(state: ts.SimState) -> torch.Tensor:
        cells = state.cell[state.system_idx]
        return torch.linalg.solve(cells, state.positions.unsqueeze(-1)).squeeze(-1)

    frac_before = frac_positions(free_state)
    free_state = ts.npt_crescale_triclinic_step(
        state=free_state,
        model=free_model,
        dt=dt,
        kT=zero_kT,
        external_pressure=1e4 * external_pressure,
    )
    torch.testing.assert_close(
        frac_positions(free_state), frac_before, atol=1e-10, rtol=0
    )
    # The rotation-free update keeps the upper-triangular cells upper-triangular
    assert torch.all(free_state.cell.tril(-1) == 0)

    # The same crystal in another lattice basis must deform the same way
    basis_change = torch.tensor(
        [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=DTYPE
    )
    shear_strain = torch.tensor(
        [[1.0, 0.05, 0.0], [0.0, 1.0, 0.02], [0.0, 0.0, 0.97]], dtype=DTYPE
    )
    deviatoric_pressure = MetalUnits.pressure * torch.diag(
        torch.tensor([1e4, 0.0, -1e4], dtype=DTYPE)
    )
    deformations = []
    for basis in (torch.eye(3, dtype=DTYPE), basis_change):
        crystal = ts.io.atoms_to_state(
            bulk("Ar", "fcc", a=5.26, cubic=True), DEVICE, DTYPE
        )
        crystal.cell = crystal.cell @ basis
        crystal = ts.npt_crescale_init(
            state=crystal,
            model=free_model,
            dt=dt,
            kT=zero_kT,
            tau_p=10 * dt,
            isothermal_compressibility=torch.tensor(1e-2, dtype=DTYPE),
        )
        crystal.momenta = torch.full_like(crystal.momenta, 1e-9)
        # Shear away from the reference cell, moving the atoms with it
        crystal.cell = shear_strain @ crystal.cell
        crystal.positions = crystal.positions @ shear_strain.T
        cell_before = crystal.cell.clone()
        crystal = ts.npt_crescale_triclinic_step(
            state=crystal,
            model=free_model,
            dt=dt,
            kT=zero_kT,
            external_pressure=deviatoric_pressure,
        )
        deformations.append(crystal.cell @ torch.linalg.inv(cell_before))
    torch.testing.assert_close(deformations[0], deformations[1], atol=1e-12, rtol=0)

    # Check energy is stable
    for traj in energies_tensor.T:
        energy_std = traj.std()
        assert energy_std < 1.0

    # Verify cell has changed from initial (shear should deform the cell)
    cell_change = torch.norm(state.cell - initial_cell)
    assert cell_change > 1e-6, "Cell should have changed under shear stress"

    # Verify the two systems remain distinct
    n_atoms = 8
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001


def test_npt_crescale_isotropic(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    n_steps = 200
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    external_pressure = torch.tensor(10.0, dtype=DTYPE) * MetalUnits.pressure
    tau_p = torch.tensor(0.1, dtype=DTYPE)
    isothermal_compressibility = torch.tensor(1e-4, dtype=DTYPE)

    # Initialize integrator using new direct API
    ar_double_sim_state.rng = 42
    state = ts.npt_crescale_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        tau_p=tau_p,
        isothermal_compressibility=isothermal_compressibility,
    )

    # Run dynamics for several steps
    energies = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.npt_crescale_isotropic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    for mean_temp in mean_temps:
        assert (
            abs(mean_temp - kT.item() / MetalUnits.temperature) < 150.0
        )  # Allow for thermal fluctuations

    # Check energy is stable for each trajectory
    for traj in energies_list:
        energy_std = torch.tensor(traj).std()
        assert energy_std < 1.0  # Adjust threshold as needed

    # Check positions and momenta have correct shapes
    n_atoms = 8

    # Verify the two systems remain distinct
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001  # Systems should remain separated


def test_npt_nose_hoover(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    dtype = torch.float64
    n_steps = 100
    dt = torch.tensor(0.001, dtype=dtype)
    kT = torch.tensor(300, dtype=dtype) * MetalUnits.temperature
    external_pressure = torch.tensor(0.0, dtype=dtype) * MetalUnits.pressure

    # Run dynamics for several steps
    ar_double_sim_state.rng = 42
    state = ts.npt_nose_hoover_isotropic_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        external_pressure=external_pressure,
    )
    energies = []
    temperatures = []
    invariants = []
    for _step in range(n_steps):
        state = ts.npt_nose_hoover_isotropic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)
        invariants.append(
            ts.npt_nose_hoover_isotropic_invariant(state, kT, external_pressure)
        )

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]
    assert torch.allclose(
        temperatures_tensor[-1],
        torch.tensor([283.1162, 313.1624], dtype=dtype),
    )

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    invariants_tensor = torch.stack(invariants)

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    for mean_temp in mean_temps:
        assert (
            abs(mean_temp - kT.item() / MetalUnits.temperature) < 100.0
        )  # Allow for thermal fluctuations

    # Check energy is stable for each trajectory (NPT allows energy fluctuations)
    for traj in energies_list:
        energy_std = torch.tensor(traj).std()
        assert energy_std < 2.0  # Allow more fluctuation than NVT due to volume changes

    # Check invariant conservation (should be roughly constant)
    for traj_idx in range(invariants_tensor.shape[1]):
        invariant_traj = invariants_tensor[:, traj_idx]
        invariant_std = invariant_traj.std()
        # Allow for some drift but should be relatively stable
        # Less than 15% relative variation (more lenient than NVT)
        assert invariant_std / invariant_traj.mean() < 0.15

    # Check positions and momenta have correct shapes
    n_atoms = 8

    # Verify the two systems remain distinct
    pos_diff = torch.norm(
        state.positions[:n_atoms].mean(0) - state.positions[n_atoms:].mean(0)
    )
    assert pos_diff > 0.0001  # Systems should remain separated


def test_npt_nose_hoover_step_accepts_float_inputs(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """npt_nose_hoover_isotropic_step accepts float dt/kT/external_pressure inputs."""
    state = ts.npt_nose_hoover_isotropic_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=0.001,
        kT=300 * MetalUnits.temperature,
        external_pressure=0.0 * MetalUnits.pressure,
    )

    next_state = ts.npt_nose_hoover_isotropic_step(
        state=state,
        model=lj_model,
        dt=0.001,
        kT=300 * MetalUnits.temperature,
        external_pressure=0.0 * MetalUnits.pressure,
    )
    assert next_state.positions.shape == state.positions.shape
    assert next_state.momenta.shape == state.momenta.shape


def test_npt_nose_hoover_multi_equivalent_to_single(
    mixed_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test that nvt_nose_hoover with multiple identical kT values behaves like
    running different single kT, assuming same initial state
    (most importantly same momenta)."""
    dtype = torch.float64
    n_steps = 100
    dt = torch.tensor(0.001, dtype=dtype)
    kT = torch.tensor(300, dtype=dtype) * MetalUnits.temperature
    external_pressure = torch.tensor(0.0, dtype=dtype) * MetalUnits.pressure

    final_temperatures = []
    initial_momenta = []
    # Run dynamics for several steps
    for i in range(mixed_double_sim_state.n_systems):
        sub_state = mixed_double_sim_state[i]
        sub_state.rng = 42
        state = ts.npt_nose_hoover_isotropic_init(
            state=sub_state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )
        initial_momenta.append(state.momenta.clone())
        for _step in range(n_steps):
            state = ts.npt_nose_hoover_isotropic_step(
                state=state,
                model=lj_model,
                dt=dt,
                kT=kT,
                external_pressure=external_pressure,
            )

            # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        final_temperatures.append(temp / MetalUnits.temperature)

    initial_momenta_tensor = torch.concat(initial_momenta)
    final_temperatures = torch.concat(final_temperatures)
    mixed_double_sim_state.rng = 42
    state = ts.npt_nose_hoover_isotropic_init(
        state=mixed_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        external_pressure=external_pressure,
        momenta=initial_momenta_tensor,
    )
    for _step in range(n_steps):
        state = ts.npt_nose_hoover_isotropic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )

        # Calculate instantaneous temperature from kinetic energy
    temp = ts.calc_kT(
        masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
    )

    assert torch.allclose(final_temperatures, temp / MetalUnits.temperature)

    # Slicing, splitting and .to() keep each system's own chains
    for chain_name in ("thermostat", "barostat"):
        chain = getattr(state, chain_name)
        torch.testing.assert_close(
            getattr(state[1], chain_name).momenta, chain.momenta[1:]
        )
        rejoined = getattr(ts.concatenate_states(state.split()), chain_name)
        torch.testing.assert_close(rejoined.momenta, chain.momenta)
    assert state.to(dtype=torch.float32).thermostat.momenta.dtype == torch.float32


def test_npt_nose_hoover_multi_kt(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    dtype = torch.float64
    n_steps = 200
    dt = torch.tensor(0.001, dtype=dtype)
    kT = torch.tensor([300, 10_000], dtype=dtype) * MetalUnits.temperature
    external_pressure = torch.tensor(0.0, dtype=dtype) * MetalUnits.pressure

    # Run dynamics for several steps
    ar_double_sim_state.rng = 42
    state = ts.npt_nose_hoover_isotropic_init(
        state=ar_double_sim_state,
        model=lj_model,
        dt=dt,
        kT=kT,
        external_pressure=external_pressure,
    )
    energies = []
    temperatures = []
    invariants = []
    for _step in range(n_steps):
        state = ts.npt_nose_hoover_isotropic_step(
            state=state,
            model=lj_model,
            dt=dt,
            kT=kT,
            external_pressure=external_pressure,
        )

        # Calculate instantaneous temperature from kinetic energy
        temp = ts.calc_kT(
            masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
        )
        energies.append(state.energy)
        temperatures.append(temp / MetalUnits.temperature)
        invariants.append(
            ts.npt_nose_hoover_isotropic_invariant(state, kT, external_pressure)
        )

    # Convert temperatures list to tensor
    temperatures_tensor = torch.stack(temperatures)
    temperatures_list = [t.tolist() for t in temperatures_tensor.T]

    energies_tensor = torch.stack(energies)
    energies_list = [t.tolist() for t in energies_tensor.T]

    invariants_tensor = torch.stack(invariants)

    # Basic sanity checks
    assert len(energies_list[0]) == n_steps
    assert len(temperatures_list[0]) == n_steps

    # Check temperature is roughly maintained for each trajectory
    mean_temps = torch.mean(temperatures_tensor, dim=0)  # Mean temp for each trajectory
    assert torch.allclose(mean_temps, kT / MetalUnits.temperature, rtol=0.5)

    # Check invariant conservation for each system
    for traj_idx in range(invariants_tensor.shape[1]):
        invariant_traj = invariants_tensor[:, traj_idx]
        invariant_std = invariant_traj.std()
        # Allow for some drift but should be relatively stable
        # Less than 15% relative variation (more lenient than NVT)
        assert invariant_std / invariant_traj.mean() < 0.15


@pytest.mark.parametrize("atoms_per_system", [(2, 2), (2, 2, 2), (1, 3), (1, 2, 3)])
@pytest.mark.parametrize("per_system_dt", [False, True])
def test_nve_free_particle_timestep(
    atoms_per_system: tuple[int, ...], *, per_system_dt: bool
) -> None:
    """Free particles move isotropically with their own system's timestep."""
    n_systems, n_atoms = len(atoms_per_system), sum(atoms_per_system)
    positions = torch.zeros(n_atoms, 3, dtype=DTYPE)
    positions[:, 0] = torch.cat(
        [2.0 * torch.arange(count, dtype=DTYPE) for count in atoms_per_system]
    )
    state = ts.SimState(
        positions=positions,
        masses=torch.ones(n_atoms, dtype=DTYPE),
        cell=(10.0 * torch.eye(3, dtype=DTYPE)).repeat(n_systems, 1, 1),
        pbc=False,
        atomic_numbers=torch.full((n_atoms,), 18),
        system_idx=torch.arange(n_systems).repeat_interleave(
            torch.tensor(atoms_per_system)
        ),
    )
    free_model = LennardJonesModel(sigma=1.0, epsilon=0.0, dtype=DTYPE, cutoff=3.0)
    state = ts.nve_init(state, free_model, kT=0.0)
    state.momenta = torch.ones_like(state.momenta)
    initial_positions = state.positions.clone()
    dt = torch.tensor([0.1, 0.2, 0.3][:n_systems], dtype=DTYPE) if per_system_dt else 0.2

    state = ts.nve_step(state, free_model, dt=dt)

    for system in range(n_systems):
        displacement = [0.1, 0.2, 0.3][system] if per_system_dt else 0.2
        torch.testing.assert_close(
            (state.positions - initial_positions)[state.system_idx == system],
            torch.full((atoms_per_system[system], 3), displacement, dtype=DTYPE),
        )
    torch.testing.assert_close(state.momenta, torch.ones_like(state.momenta))


@pytest.mark.parametrize("atoms_per_system", [(2, 2), (2, 2, 2), (1, 3), (1, 2, 3)])
@pytest.mark.parametrize("per_system_dt", [False, True])
def test_momentum_step_timestep(
    atoms_per_system: tuple[int, ...], *, per_system_dt: bool
) -> None:
    """Constant forces advance every momentum component by its system's dt."""
    n_systems, n_atoms = len(atoms_per_system), sum(atoms_per_system)
    state = MDState(
        positions=torch.zeros(n_atoms, 3, dtype=DTYPE),
        masses=torch.ones(n_atoms, dtype=DTYPE),
        cell=torch.eye(3, dtype=DTYPE).repeat(n_systems, 1, 1),
        pbc=False,
        atomic_numbers=torch.full((n_atoms,), 18),
        system_idx=torch.arange(n_systems).repeat_interleave(
            torch.tensor(atoms_per_system)
        ),
        momenta=torch.zeros(n_atoms, 3, dtype=DTYPE),
        forces=torch.ones(n_atoms, 3, dtype=DTYPE),
        energy=torch.zeros(n_systems, dtype=DTYPE),
    )
    dt = torch.tensor([0.1, 0.2, 0.3][:n_systems], dtype=DTYPE) if per_system_dt else 0.2

    state = momentum_step(state, dt)

    for system in range(n_systems):
        increment = [0.1, 0.2, 0.3][system] if per_system_dt else 0.2
        torch.testing.assert_close(
            state.momenta[state.system_idx == system],
            torch.full((atoms_per_system[system], 3), increment, dtype=DTYPE),
        )


def test_nve(ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel) -> None:
    n_steps = 100
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature

    # Initialize integrator
    ar_double_sim_state.rng = 42
    state = ts.nve_init(state=ar_double_sim_state, model=lj_model, kT=kT)

    # Run dynamics for several steps
    energies = []
    for _step in range(n_steps):
        state = ts.nve_step(state=state, model=lj_model, dt=dt)

        energies.append(state.energy)

    energies_tensor = torch.stack(energies)

    # assert conservation of energy
    assert torch.allclose(energies_tensor[:, 0], energies_tensor[0, 0], atol=1e-4)
    assert torch.allclose(energies_tensor[:, 1], energies_tensor[0, 1], atol=1e-4)


@pytest.mark.parametrize(
    "sim_state_fixture_name", ["casio3_sim_state", "ar_supercell_sim_state"]
)
def test_compare_single_vs_batched_integrators(
    sim_state_fixture_name: str,
    request: pytest.FixtureRequest,
    lj_model: LennardJonesModel,
) -> None:
    """Test NVE single vs batched for a tilted cell to verify PBC wrapping.

    NOTE: added triclinic cell after #171.
    Although the addition doesn't fail if we do not add the changes suggested in issue.
    """
    sim_state = request.getfixturevalue(sim_state_fixture_name)
    n_steps = 100

    initial_states = {
        "single": sim_state,
        "batched": ts.concatenate_states([sim_state, sim_state]),
    }

    final_states = {}
    for state_name, init_state in initial_states.items():
        # Initialize integrator
        kT = torch.tensor(100.0) * MetalUnits.temperature
        dt = torch.tensor(0.001)  # Small timestep for stability

        # Initialize momenta (even if zero) and get forces
        state = ts.nve_init(
            state=init_state, model=lj_model, kT=kT
        )  # kT is ignored if momenta are set below
        # Ensure momenta start at zero AFTER init which might randomize them based on kT
        state.momenta = torch.zeros_like(state.momenta)  # Start from rest

        for _step in range(n_steps):
            state = ts.nve_step(state=state, model=lj_model, dt=dt)

        final_states[state_name] = state

    # Check energy conservation
    single_state = final_states["single"]
    batched_state_0 = final_states["batched"][0]
    batched_state_1 = final_states["batched"][1]

    # Compare single state results with each part of the batched state
    for final_state in (batched_state_0, batched_state_1):
        # Check positions first - most likely to fail with incorrect PBC
        torch.testing.assert_close(single_state.positions, final_state.positions)
        # Check other state components
        torch.testing.assert_close(single_state.momenta, final_state.momenta)
        torch.testing.assert_close(single_state.forces, final_state.forces)
        torch.testing.assert_close(single_state.masses, final_state.masses)
        torch.testing.assert_close(single_state.cell, final_state.cell)
        torch.testing.assert_close(single_state.energy, final_state.energy)


def test_compute_cell_force_atoms_per_system() -> None:
    """Test that compute_cell_force correctly scales by number of atoms per system."""

    # Setup minimal state with two systems having 8:1 atom ratio
    s1, s2 = torch.zeros(8, dtype=torch.long), torch.ones(64, dtype=torch.long)

    state = ts.NPTLangevinAnisotropicState(
        positions=torch.zeros((72, 3)),
        momenta=torch.zeros((72, 3)),
        energy=torch.zeros(2),
        forces=torch.zeros((72, 3)),
        masses=torch.ones(72),
        cell=torch.eye(3).repeat(2, 1, 1),
        pbc=True,
        system_idx=torch.cat([s1, s2]),
        atomic_numbers=torch.ones(72, dtype=torch.long),
        stress=torch.zeros((2, 3, 3)),
        reference_cell=torch.eye(3).repeat(2, 1, 1),
        cell_positions=torch.zeros(2, 3),
        cell_velocities=torch.zeros(2, 3),
        cell_masses=torch.ones(2),
        alpha=torch.ones(2),
        cell_alpha=torch.ones(2),
        b_tau=torch.ones(2),
    )

    # Get forces and compare ratio (per-dimension force)
    P_ext = torch.zeros(2, 3)
    cell_force = _npt_langevin_anisotropic_compute_cell_force(
        state, P_ext, torch.tensor([1.0, 1.0])
    )
    # Check the first dimension's force ratio
    force_ratio = cell_force[1, 0] / cell_force[0, 0]

    # Force ratio should match atom ratio (8:1) with the fix
    assert abs(force_ratio - 8.0) / 8.0 < 0.1


def test_nvt_langevin_reproducibility(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Two runs with the same prng seed must produce identical trajectories."""
    n_steps = 10
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300, dtype=DTYPE) * MetalUnits.temperature

    def _run(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        ar_double_sim_state.rng = seed
        state = ts.nvt_langevin_init(state=ar_double_sim_state, model=lj_model, kT=kT)
        for _ in range(n_steps):
            state = ts.nvt_langevin_step(state=state, model=lj_model, dt=dt, kT=kT)
        return state.positions.clone(), state.momenta.clone()

    pos_a, mom_a = _run(123)
    pos_b, mom_b = _run(123)

    torch.testing.assert_close(pos_a, pos_b)
    torch.testing.assert_close(mom_a, mom_b)

    # Different seeds should diverge
    pos_c, mom_c = _run(456)
    assert not torch.allclose(pos_a, pos_c)
    assert not torch.allclose(mom_a, mom_c)


def test_npt_langevin_reproducibility(
    ar_double_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Two runs with the same seed must produce identical NPT Langevin trajectories."""
    n_steps = 20
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    external_pressure = torch.tensor(10, dtype=DTYPE) * MetalUnits.pressure
    alpha = 40 * dt
    cell_alpha = alpha
    b_tau = dt  # make this very small to ensure the barostat is active

    def _run(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ar_double_sim_state.rng = seed
        # NOTE: this init function clones the state so we can use the same fixture
        # for all the runs without concern.
        state = ts.npt_langevin_anisotropic_init(
            state=ar_double_sim_state,
            model=lj_model,
            dt=dt,
            kT=kT,
            alpha=alpha,
            cell_alpha=cell_alpha,
            b_tau=b_tau,
        )
        for _ in range(n_steps):
            state = ts.npt_langevin_anisotropic_step(
                state=state,
                model=lj_model,
                dt=dt,
                kT=kT,
                external_pressure=external_pressure,
            )
        return state.positions.clone(), state.momenta.clone(), state.cell.clone()

    pos_a, mom_a, cell_a = _run(123)
    pos_b, mom_b, cell_b = _run(123)

    torch.testing.assert_close(pos_a, pos_b)
    torch.testing.assert_close(mom_a, mom_b)
    torch.testing.assert_close(cell_a, cell_b)

    # Different seeds should diverge
    pos_c, mom_c, cell_c = _run(456)
    assert not torch.allclose(pos_a, pos_c)
    assert not torch.allclose(mom_a, mom_c)
    assert not torch.allclose(cell_a, cell_c)


@pytest.mark.parametrize(
    ("init_fn", "step_fn"),
    [
        (ts.npt_crescale_init, ts.npt_crescale_isotropic_step),
        (ts.npt_crescale_init, ts.npt_crescale_triclinic_step),
        (ts.npt_nose_hoover_isotropic_init, ts.npt_nose_hoover_isotropic_step),
        (ts.npt_langevin_isotropic_init, ts.npt_langevin_isotropic_step),
    ],
    ids=["crescale_isotropic", "crescale_triclinic", "nose_hoover", "langevin"],
)
def test_npt_is_independent_of_cell_handedness(
    init_fn: Callable,
    step_fn: Callable,
    ar_double_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """NPT dynamics of a left-handed cell match the right-handed description.

    The barostats use the cell volume (e.g. sqrt(V)), which must be |det(cell)|:
    a signed determinant gives NaN or the wrong pressure for a left-handed cell.
    """
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    external_pressure = torch.tensor(10.0, dtype=DTYPE) * MetalUnits.pressure

    final = {}
    for name, start in (
        ("right", ar_double_sim_state.clone()),
        ("left", make_left_handed(ar_double_sim_state)),
    ):
        start.rng = 42
        state = init_fn(state=start, model=lj_model, dt=dt, kT=kT)
        for _ in range(10):
            state = step_fn(
                state=state,
                model=lj_model,
                dt=dt,
                kT=kT,
                external_pressure=external_pressure,
            )
        final[name] = state

    assert torch.isfinite(final["left"].energy).all()
    # The triclinic barostat re-orthonormalises its random deformation, so the two
    # trajectories agree to ~1e-6
    for attr in ("energy", "volume", "positions"):
        torch.testing.assert_close(
            getattr(final["left"], attr),
            getattr(final["right"], attr),
            rtol=1e-5,
            atol=1e-5,
        )
