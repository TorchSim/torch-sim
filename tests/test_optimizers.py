import copy
import warnings
from collections.abc import Callable
from typing import Any, get_args

import pytest
import torch
from ase.build import bulk
from ase.cluster import Icosahedron

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, make_left_handed
from torch_sim.constraints import FixSymmetry
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.optimizers import BFGSState, FireFlavor, FireState, LBFGSState, OptimState
from torch_sim.optimizers.cell_filters import CellLBFGSState, CellOptimState, deform_grad
from torch_sim.state import SimState


def test_gradient_descent_optimization(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test that the Gradient Descent optimizer actually minimizes energy."""
    # Add some random displacement to positions
    perturbed_positions = (
        ar_supercell_sim_state.positions
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    ar_supercell_sim_state.positions = perturbed_positions
    initial_state = ar_supercell_sim_state

    # Initialize Gradient Descent optimizer
    state = ts.gradient_descent_init(state=ar_supercell_sim_state, model=lj_model)

    # Run optimization for a few steps
    energies = [1000, state.energy.item()]
    while abs(energies[-2] - energies[-1]) > 1e-6:
        state = ts.gradient_descent_step(state=state, model=lj_model, pos_lr=0.01)
        energies.append(state.energy.item())

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"Gradient Descent optimization should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    assert max_force < 0.2, f"Forces should be small after optimization, got {max_force=}"

    assert not torch.allclose(state.positions, initial_state.positions)


def test_unit_cell_gradient_descent_optimization(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test that the Gradient Descent optimizer actually minimizes energy."""
    # Add some random displacement to positions
    perturbed_positions = (
        ar_supercell_sim_state.positions
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    ar_supercell_sim_state.positions = perturbed_positions
    initial_state = ar_supercell_sim_state

    # Initialize Gradient Descent optimizer with unit cell filter
    state = ts.gradient_descent_init(
        state=ar_supercell_sim_state, model=lj_model, cell_filter=ts.CellFilter.unit
    )

    # Run optimization for a few steps
    energies = [1000, state.energy.item()]
    while abs(energies[-2] - energies[-1]) > 1e-6:
        state = ts.gradient_descent_step(
            state=state, model=lj_model, pos_lr=0.01, cell_lr=0.1
        )
        energies.append(state.energy.item())

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"Gradient Descent optimization should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    pressure = torch.trace(state.stress.squeeze(0)) / 3.0
    assert pressure < 0.01, (
        f"Pressure should be small after optimization, got {pressure=}"
    )
    assert max_force < 0.2, f"Forces should be small after optimization, got {max_force=}"

    assert not torch.allclose(state.positions, initial_state.positions)
    assert not torch.allclose(state.cell, initial_state.cell)


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
def test_fire_optimization(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface, fire_flavor: FireFlavor
) -> None:
    """Test that the FIRE optimizer actually minimizes energy."""
    # Add some random displacement to positions
    # Create a fresh copy for each test run to avoid interference

    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    current_sim_state = SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=ar_supercell_sim_state.cell.clone(),
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )

    initial_state_positions = current_sim_state.positions.clone()

    # Initialize FIRE optimizer
    state = ts.fire_init(current_sim_state, lj_model, dt_start=0.1)

    if fire_flavor == "vv_fire":
        # A step past n_min mixes velocities with the current alpha, then decays it
        check = state.clone()
        check.n_pos = torch.full_like(check.n_pos, 10)
        inv_mass = 1 / check.masses.unsqueeze(-1)
        # Not parallel to the forces, so the mixing changes it
        check.velocities = (check.forces + check.forces.roll(1, dims=1)) * inv_mass
        alpha, dt, forces = check.alpha.clone(), check.dt.clone(), check.forces.clone()
        velocities = check.velocities.clone()
        check = ts.fire_step(state=check, model=lj_model, fire_flavor=fire_flavor)
        velocities += 0.5 * dt * (forces + check.forces) * inv_mass
        expected = (1 - alpha) * velocities + alpha * check.forces * (
            velocities.norm() / check.forces.norm()
        )
        torch.testing.assert_close(check.velocities, expected)
        assert check.alpha < alpha

    # Run optimization for a few steps
    energies = [1000, state.energy.item()]
    max_steps = 1000  # Add max step to prevent infinite loop
    steps_taken = 0
    while abs(energies[-2] - energies[-1]) > 1e-6 and steps_taken < max_steps:
        state = ts.fire_step(
            state=state, model=lj_model, dt_max=0.3, fire_flavor=fire_flavor
        )
        energies.append(state.energy.item())
        steps_taken += 1

    assert steps_taken < max_steps, (
        f"FIRE optimization for {fire_flavor=} did not converge in {max_steps=}"
    )

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"FIRE optimization for {fire_flavor=} should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    # bumped up the tolerance to 0.3 to account for the fact that ase_fire is more lenient
    # in beginning steps
    assert max_force < 0.3, (
        f"{fire_flavor=} forces should be small after optimization, got {max_force=}"
    )

    assert not torch.allclose(state.positions, initial_state_positions), (
        f"{fire_flavor=} positions should have changed after optimization."
    )


class AtomwiseWellModel(ModelInterface):
    """Every atom sits in its own anharmonic well, so its force doesn't depend on
    which system holds it."""

    def __init__(self) -> None:
        super().__init__()
        self._device, self._dtype = DEVICE, DTYPE
        self._compute_forces, self._compute_stress = True, False

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        radius_sq = (state.positions**2).sum(dim=1)
        energy = torch.zeros(state.n_systems, device=DEVICE, dtype=DTYPE)
        return {
            "energy": energy.index_add(0, state.system_idx, (radius_sq - 1) ** 2),
            "forces": -4 * (radius_sq - 1).unsqueeze(-1) * state.positions,
        }


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
@pytest.mark.parametrize("group_idx", [[0, 0, 1], [0, 1, 1], [0, 0, 0]])
def test_fire_steps_each_group_as_one_system(
    fire_flavor: FireFlavor, group_idx: list[int]
) -> None:
    """FIRE moves a group of systems like one system holding all their atoms, and
    differently from ungrouped systems."""
    positions = torch.tensor(
        [[1.6, 0.2, 0.0], [0.1, 0.3, -1.4], [0.5, 0.5, 0.6]], device=DEVICE, dtype=DTYPE
    )
    masses = torch.tensor([1.0, 2.0, 3.0], device=DEVICE, dtype=DTYPE)

    def make_state(atom_idx: list[int], system_idx: list[int]) -> SimState:
        return SimState(
            positions=positions[atom_idx],
            masses=masses[atom_idx],
            cell=torch.eye(3, device=DEVICE, dtype=DTYPE).repeat(
                max(system_idx) + 1, 1, 1
            ),
            pbc=False,
            atomic_numbers=torch.ones(len(atom_idx), device=DEVICE, dtype=torch.long),
            system_idx=torch.tensor(system_idx, device=DEVICE),
        )

    def relax(state: SimState) -> torch.Tensor:
        state = ts.fire_init(state, model)
        for _ in range(20):
            state = ts.fire_step(state, model, fire_flavor=fire_flavor)
        return state.positions

    model = AtomwiseWellModel()
    grouped = make_state([0, 1, 2], [0, 1, 2])
    grouped.group_idx = torch.tensor(group_idx, device=DEVICE)

    relaxed = relax(grouped)

    for group in set(group_idx):
        atom_idx = [idx for idx, grp in enumerate(group_idx) if grp == group]
        merged = relax(make_state(atom_idx, [0] * len(atom_idx)))
        # same arithmetic up to the order of the group sums: a few ulp
        torch.testing.assert_close(relaxed[atom_idx], merged, rtol=0, atol=1e-14)
    ungrouped = relax(make_state([0, 1, 2], [0, 1, 2]))
    assert (relaxed - ungrouped).abs().max() > 1e-3


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
def test_fire_group_of_copies_relaxes_like_one_copy(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    fire_flavor: FireFlavor,
    cell_filter: ts.CellFilter,
) -> None:
    """With the cell relaxed too, a group of identical systems moves like one of them:
    every group sum, atoms and cell alike, doubles together. Two such groups with
    different starting step sizes batched together keep them apart."""
    generator = torch.Generator().manual_seed(0)
    states = []
    for scale in (1.05, 1.02):
        state = ar_supercell_sim_state.clone()
        noise = torch.randn(state.positions.shape, generator=generator, dtype=DTYPE)
        state.positions = state.positions + 0.1 * noise.to(DEVICE)
        state.cell = state.cell * scale
        states.append(state)
    pairs = ts.concatenate_states([states[0], states[0], states[1], states[1]])
    pairs.group_idx = torch.tensor([0, 0, 1, 1], device=DEVICE, dtype=torch.long)

    dt_starts = (0.1, 0.05)

    def relax(init_state: SimState, dt_start: float | torch.Tensor) -> SimState:
        opt_state = ts.fire_init(
            init_state,
            lj_model,
            dt_start=dt_start,
            cell_filter=cell_filter,
        )
        for _ in range(10):
            opt_state = ts.fire_step(opt_state, lj_model, fire_flavor=fire_flavor)
        return opt_state

    grouped = relax(pairs, torch.tensor(dt_starts, device=DEVICE, dtype=DTYPE))

    for group_idx, (state, dt_start) in enumerate(zip(states, dt_starts, strict=True)):
        single = relax(state, dt_start)
        for copy_idx in (2 * group_idx, 2 * group_idx + 1):
            copy = grouped[copy_idx]
            torch.testing.assert_close(
                copy.positions, single.positions, rtol=0, atol=1e-12
            )
            torch.testing.assert_close(copy.cell, single.cell, rtol=0, atol=1e-12)


def test_fire_group_attributes_roundtrip_through_split_groups(
    si_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, fe_supercell_sim_state])
    grouped.group_idx = torch.tensor([0, 0, 1], device=grouped.device, dtype=torch.long)
    dt_start = torch.tensor([0.1, 0.2], device=grouped.device)
    alpha_start = torch.tensor([0.3, 0.4], device=grouped.device)
    state = ts.fire_init(
        grouped,
        lj_model,
        dt_start=dt_start,
        alpha_start=alpha_start,
    )
    state.n_pos = torch.tensor([3, 4], device=grouped.device, dtype=torch.int32)

    split_groups = state.split_groups()
    roundtrip = ts.concatenate_states(split_groups)

    assert len(split_groups) == 2
    assert split_groups[0].n_systems == 2
    assert split_groups[1].n_systems == 1
    assert torch.allclose(roundtrip.dt, state.dt)
    assert torch.allclose(roundtrip.alpha, state.alpha)
    assert torch.equal(roundtrip.n_pos, state.n_pos)
    assert torch.equal(roundtrip.group_idx, grouped.group_idx)
    # splitting by system hands every system its group's row
    assert [system.dt.item() for system in state.split()] == pytest.approx(
        [0.1, 0.1, 0.2]
    )


def test_bfgs_optimization(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test that the BFGS optimizer actually minimizes energy."""
    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    current_sim_state = SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=ar_supercell_sim_state.cell.clone(),
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )

    initial_state_positions = current_sim_state.positions.clone()

    # Initialize BFGS optimizer
    state = ts.bfgs_init(current_sim_state, lj_model)

    # Run optimization for a few steps
    energies = [1000, state.energy.item()]
    max_steps = 1000
    steps_taken = 0
    while abs(energies[-2] - energies[-1]) > 1e-6 and steps_taken < max_steps:
        state = ts.bfgs_step(state=state, model=lj_model)
        energies.append(state.energy.item())
        steps_taken += 1

    assert steps_taken < max_steps, f"BFGS optimization did not converge in {max_steps=}"

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"BFGS optimization should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    assert max_force < 0.3, f"Forces should be small after optimization, got {max_force=}"

    assert not torch.allclose(state.positions, initial_state_positions), (
        "BFGS positions should have changed after optimization."
    )


def test_lbfgs_optimization(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test that the L-BFGS optimizer actually minimizes energy."""
    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    current_sim_state = SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=ar_supercell_sim_state.cell.clone(),
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )

    initial_state_positions = current_sim_state.positions.clone()

    # Initialize L-BFGS optimizer
    state = ts.lbfgs_init(current_sim_state, lj_model)

    # Run optimization for a few steps
    energies = [1000, state.energy.item()]
    max_steps = 1000
    steps_taken = 0
    while abs(energies[-2] - energies[-1]) > 1e-6 and steps_taken < max_steps:
        state = ts.lbfgs_step(state=state, model=lj_model)
        energies.append(state.energy.item())
        steps_taken += 1

    assert steps_taken < max_steps, (
        f"L-BFGS optimization did not converge in {max_steps=}"
    )

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"L-BFGS optimization should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    assert max_force < 0.3, f"Forces should be small after optimization, got {max_force=}"

    assert not torch.allclose(state.positions, initial_state_positions), (
        "L-BFGS positions should have changed after optimization."
    )


def test_lbfgs_skips_negative_curvature_pairs(lj_model: ModelInterface) -> None:
    """L-BFGS relaxes an expanded Ar13 cluster through negative curvature like FIRE."""
    cluster = Icosahedron("Ar", 2, latticeconstant=1.15 * 5.26)
    cluster.center(vacuum=15.0)
    cluster.pbc = True
    cluster.rattle(0.05, seed=0)
    initial = ts.io.atoms_to_state(cluster, DEVICE, DTYPE)
    fmax = ts.generate_force_convergence_fn(force_tol=1e-3)
    energies = {
        optimizer: ts.optimize(
            initial, lj_model, optimizer=optimizer, convergence_fn=fmax, max_steps=1000
        ).energy.item()
        for optimizer in (ts.Optimizer.lbfgs, ts.Optimizer.fire)
    }
    # the icosahedral minimum is at -0.461 eV, the bug ended at -0.010 eV
    assert energies[ts.Optimizer.lbfgs] < -0.46
    assert energies[ts.Optimizer.lbfgs] == pytest.approx(
        energies[ts.Optimizer.fire], abs=1e-4
    )


@pytest.mark.parametrize(
    ("init_fn", "step_fn"),
    [
        (ts.fire_init, ts.fire_step),
        (ts.bfgs_init, ts.bfgs_step),
        (ts.lbfgs_init, ts.lbfgs_step),
        (ts.gradient_descent_init, ts.gradient_descent_step),
    ],
)
@pytest.mark.parametrize("filter_kwarg", ["hydrostatic_strain", "constant_volume"])
def test_cell_filter_constraints_keep_model_dtype(
    init_fn: Callable, step_fn: Callable, filter_kwarg: str
) -> None:
    """Constrained cell filters run a float32 model under a float64 torch default."""
    model = LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        device=DEVICE,
        dtype=torch.float32,
        compute_stress=True,
    )
    state = ts.io.atoms_to_state(
        bulk("Ar", "fcc", a=5.4, cubic=True), DEVICE, torch.float32
    )
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # as mace_mp(default_dtype="float64") does
    try:
        opt_state = init_fn(
            state, model, cell_filter=ts.CellFilter.unit, **{filter_kwarg: True}
        )
        opt_state = step_fn(state=opt_state, model=model)
    finally:
        torch.set_default_dtype(default_dtype)
    assert opt_state.cell.dtype == opt_state.cell_forces.dtype == torch.float32


@pytest.mark.parametrize(
    ("init_fn", "kwargs", "match"),
    [
        # the FIRE flavor is a fire_step argument, fire_init used to drop it
        (ts.fire_init, {"fire_flavor": "vv_fire"}, "need a cell_filter"),
        # max_step is an lbfgs_step argument, lbfgs_init used to drop it
        (ts.lbfgs_init, {"max_step": 0.002}, "need a cell_filter"),
        (ts.gradient_descent_init, {"pos_lr": 0.1}, "need a cell_filter"),
        (
            ts.fire_init,
            {"cell_filter": ts.CellFilter.unit, "hydrostatic": True},
            "unexpected keyword argument 'hydrostatic'",
        ),
        (
            ts.bfgs_init,
            {"cell_filter": ts.CellFilter.frechet, "fire_flavor": "vv_fire"},
            "unexpected keyword argument 'fire_flavor'",
        ),
    ],
)
def test_optimizer_init_rejects_unused_kwargs(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    init_fn: Callable,
    kwargs: dict[str, Any],
    match: str,
) -> None:
    """Optimizer inits raise on keyword arguments they would otherwise ignore."""
    with pytest.raises(TypeError, match=match):
        init_fn(ar_supercell_sim_state, lj_model, **kwargs)


@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
def test_bfgs_cell_optimization(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    cell_filter: ts.CellFilter,
) -> None:
    """Test that BFGS with cell filter actually minimizes energy."""
    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )
    current_cell = (
        ar_supercell_sim_state.cell.clone()
        + torch.randn_like(ar_supercell_sim_state.cell) * 0.01
    )

    current_sim_state = SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=current_cell,
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )

    initial_state_positions = current_sim_state.positions.clone()
    initial_state_cell = current_sim_state.cell.clone()

    # Initialize BFGS optimizer with cell filter
    state = ts.bfgs_init(
        state=current_sim_state,
        model=lj_model,
        cell_filter=cell_filter,
    )

    # Run optimization
    energies = [1000.0, state.energy.item()]
    max_steps = 1000
    steps_taken = 0

    while abs(energies[-2] - energies[-1]) > 1e-6 and steps_taken < max_steps:
        state = ts.bfgs_step(state=state, model=lj_model)
        energies.append(state.energy.item())
        steps_taken += 1

    assert steps_taken < max_steps, (
        f"BFGS {cell_filter.name} optimization did not converge in {max_steps=}"
    )

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"BFGS {cell_filter.name} optimization should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    pressure = torch.trace(state.stress.squeeze(0)) / 3.0

    assert torch.abs(pressure) < 0.05, (
        f"Pressure should be small after {cell_filter.name} optimization, got {pressure=}"
    )
    assert max_force < 0.3, (
        f"Forces should be small after {cell_filter.name} optimization, got {max_force=}"
    )

    assert not torch.allclose(state.positions, initial_state_positions, atol=1e-5), (
        f"BFGS {cell_filter.name} positions should have changed after optimization."
    )
    assert not torch.allclose(state.cell, initial_state_cell, atol=1e-5), (
        f"BFGS {cell_filter.name} cell should have changed after optimization."
    )


def test_unit_cell_bfgs_multi_batch(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test BFGS optimization with multiple batches."""
    generator = torch.Generator(device=ar_supercell_sim_state.device)

    ar_supercell_sim_state_1 = copy.deepcopy(ar_supercell_sim_state)
    ar_supercell_sim_state_2 = copy.deepcopy(ar_supercell_sim_state)

    for state in (ar_supercell_sim_state_1, ar_supercell_sim_state_2):
        generator.manual_seed(43)
        state.positions += (
            torch.randn(
                state.positions.shape,
                device=state.device,
                generator=generator,
            )
            * 0.1
        )

    multi_state = ts.concatenate_states(
        [ar_supercell_sim_state_1, ar_supercell_sim_state_2],
        device=ar_supercell_sim_state.device,
    )

    # Initialize BFGS optimizer with unit cell filter
    state = ts.bfgs_init(
        state=multi_state, model=lj_model, cell_filter=ts.CellFilter.unit
    )
    initial_state = copy.deepcopy(state)

    # Run optimization
    prev_energy = torch.ones(2, device=state.device, dtype=state.energy.dtype) * 1000
    current_energy = initial_state.energy
    step = 0
    while not torch.allclose(current_energy, prev_energy, atol=1e-9):
        prev_energy = current_energy
        state = ts.bfgs_step(state=state, model=lj_model)
        current_energy = state.energy

        step += 1
        if step > 500:
            raise ValueError("BFGS optimization did not converge")

    # Check that we actually optimized
    assert step > 5

    # Check that energy decreased for both batches
    assert torch.all(state.energy < initial_state.energy), (
        "BFGS optimization should reduce energy for all batches"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    assert torch.all(max_force < 0.2), (
        f"Forces should be small after optimization, got {max_force=}"
    )

    n_ar_atoms = ar_supercell_sim_state.n_atoms
    assert not torch.allclose(
        state.positions[:n_ar_atoms], multi_state.positions[:n_ar_atoms]
    )
    assert not torch.allclose(
        state.positions[n_ar_atoms:], multi_state.positions[n_ar_atoms:]
    )

    # We are evolving identical systems
    assert torch.allclose(current_energy[0], current_energy[1])

    # A smaller system relaxes its cell as it does alone, however the batch is built
    small = ts.io.atoms_to_state(
        bulk("Ar", "fcc", a=5.5, cubic=True), multi_state.device, multi_state.dtype
    )
    alone = ts.bfgs_init(state=small, model=lj_model, cell_filter=ts.CellFilter.unit)
    mixed = ts.bfgs_init(
        state=ts.concatenate_states([small, ar_supercell_sim_state_1]),
        model=lj_model,
        cell_filter=ts.CellFilter.unit,
    )
    large = ts.bfgs_init(
        state=ar_supercell_sim_state_1, model=lj_model, cell_filter=ts.CellFilter.unit
    )
    merged = ts.concatenate_states([alone, large])
    for _ in range(5):
        alone = ts.bfgs_step(state=alone, model=lj_model)
        mixed = ts.bfgs_step(state=mixed, model=lj_model)
        merged = ts.bfgs_step(state=merged, model=lj_model)
    assert not torch.allclose(alone.cell, small.cell)
    torch.testing.assert_close(mixed.cell[:1], alone.cell)
    torch.testing.assert_close(merged.cell[:1], alone.cell)


@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
def test_lbfgs_cell_optimization(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    cell_filter: ts.CellFilter,
) -> None:
    """Test that L-BFGS with cell filter actually minimizes energy."""
    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )
    current_cell = (
        ar_supercell_sim_state.cell.clone()
        + torch.randn_like(ar_supercell_sim_state.cell) * 0.01
    )

    current_sim_state = SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=current_cell,
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )

    initial_state_positions = current_sim_state.positions.clone()
    initial_state_cell = current_sim_state.cell.clone()

    # Initialize L-BFGS optimizer with cell filter
    state = ts.lbfgs_init(
        state=current_sim_state,
        model=lj_model,
        cell_filter=cell_filter,
    )

    # Run optimization
    energies = [1000.0, state.energy.item()]
    max_steps = 1000
    steps_taken = 0

    while abs(energies[-2] - energies[-1]) > 1e-6 and steps_taken < max_steps:
        state = ts.lbfgs_step(state=state, model=lj_model)
        energies.append(state.energy.item())
        steps_taken += 1

    assert steps_taken < max_steps, (
        f"L-BFGS {cell_filter.name} optimization did not converge in {max_steps=}"
    )

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"L-BFGS {cell_filter.name} optimization should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    pressure = torch.trace(state.stress.squeeze(0)) / 3.0

    assert torch.abs(pressure) < 0.05, (
        f"Pressure should be small after {cell_filter.name} optimization, got {pressure=}"
    )
    assert max_force < 0.3, (
        f"Forces should be small after {cell_filter.name} optimization, got {max_force=}"
    )

    assert not torch.allclose(state.positions, initial_state_positions, atol=1e-5), (
        f"L-BFGS {cell_filter.name} positions should have changed after optimization."
    )
    assert not torch.allclose(state.cell, initial_state_cell, atol=1e-5), (
        f"L-BFGS {cell_filter.name} cell should have changed after optimization."
    )


def test_unit_cell_lbfgs_multi_batch(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test L-BFGS optimization with multiple batches."""
    generator = torch.Generator(device=ar_supercell_sim_state.device)

    ar_supercell_sim_state_1 = copy.deepcopy(ar_supercell_sim_state)
    ar_supercell_sim_state_2 = copy.deepcopy(ar_supercell_sim_state)

    for state in (ar_supercell_sim_state_1, ar_supercell_sim_state_2):
        generator.manual_seed(43)
        state.positions += (
            torch.randn(
                state.positions.shape,
                device=state.device,
                generator=generator,
            )
            * 0.1
        )

    multi_state = ts.concatenate_states(
        [ar_supercell_sim_state_1, ar_supercell_sim_state_2],
        device=ar_supercell_sim_state.device,
    )

    # Initialize L-BFGS optimizer with unit cell filter
    state = ts.lbfgs_init(
        state=multi_state, model=lj_model, cell_filter=ts.CellFilter.unit
    )
    initial_state = copy.deepcopy(state)

    # Run optimization
    prev_energy = torch.ones(2, device=state.device, dtype=state.energy.dtype) * 1000
    current_energy = initial_state.energy
    step = 0
    while not torch.allclose(current_energy, prev_energy, atol=1e-9):
        prev_energy = current_energy
        state = ts.lbfgs_step(state=state, model=lj_model)
        current_energy = state.energy

        step += 1
        if step > 500:
            raise ValueError("L-BFGS optimization did not converge")

    # Check that we actually optimized
    assert step > 5

    # Check that energy decreased for both batches
    assert torch.all(state.energy < initial_state.energy), (
        "L-BFGS optimization should reduce energy for all batches"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    assert torch.all(max_force < 0.2), (
        f"Forces should be small after optimization, got {max_force=}"
    )

    n_ar_atoms = ar_supercell_sim_state.n_atoms
    assert not torch.allclose(
        state.positions[:n_ar_atoms], multi_state.positions[:n_ar_atoms]
    )
    assert not torch.allclose(
        state.positions[n_ar_atoms:], multi_state.positions[n_ar_atoms:]
    )

    # We are evolving identical systems
    assert torch.allclose(current_energy[0], current_energy[1])

    # Concatenating mid-run states of different sizes and history lengths keeps
    # each history consistent
    small = ts.io.atoms_to_state(
        bulk("Ar", "fcc", a=5.5, cubic=True), multi_state.device, multi_state.dtype
    )
    alone = ts.lbfgs_init(state=small, model=lj_model, cell_filter=ts.CellFilter.unit)
    large = ts.lbfgs_init(
        state=ar_supercell_sim_state_1, model=lj_model, cell_filter=ts.CellFilter.unit
    )
    for _ in range(3):
        alone = ts.lbfgs_step(state=alone, model=lj_model)
    large = ts.lbfgs_step(state=large, model=lj_model)
    merged = ts.concatenate_states([alone, large])
    for _ in range(3):
        alone = ts.lbfgs_step(state=alone, model=lj_model)
        large = ts.lbfgs_step(state=large, model=lj_model)
        merged = ts.lbfgs_step(state=merged, model=lj_model)
    torch.testing.assert_close(merged.cell[:1], alone.cell)
    torch.testing.assert_close(merged.positions[alone.n_atoms :], large.positions)


@pytest.mark.parametrize(
    ("optimizer_fn", "expected_state_type"),
    [
        (ts.Optimizer.fire, FireState),
        (ts.Optimizer.gradient_descent, OptimState),
        (ts.Optimizer.bfgs, BFGSState),
        (ts.Optimizer.lbfgs, LBFGSState),
    ],
)
def test_simple_optimizer_init_with_dict(
    optimizer_fn: ts.Optimizer,
    expected_state_type: FireState | OptimState,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Test simple optimizer init_fn with a SimState."""
    init_fn, _ = ts.OPTIM_REGISTRY[optimizer_fn]
    opt_state = init_fn(model=lj_model, state=ar_supercell_sim_state)
    assert isinstance(opt_state, expected_state_type)
    assert opt_state.energy is not None
    assert opt_state.forces is not None


@pytest.mark.parametrize("cell_filter", [None, ts.CellFilter.unit])
def test_optimizer_invalid_fire_flavor(
    cell_filter: ts.CellFilter | None,
    lj_model: ModelInterface,
    ar_supercell_sim_state: SimState,
) -> None:
    """fire_step with an invalid fire_flavor raises ValueError."""
    state = ts.fire_init(ar_supercell_sim_state, lj_model, cell_filter=cell_filter)
    with pytest.raises(ValueError, match="Unknown fire_flavor"):
        ts.fire_step(state, lj_model, fire_flavor="invalid_flavor")


def test_fire_ase_negative_power_branch(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test that the ASE FIRE P<0 branch behaves as expected."""
    f_dec = 0.5  # Default from fire optimizer
    alpha_start = 0.1  # Default from fire optimizer
    dt_start_val = 0.1

    state = ts.fire_init(
        state=ar_supercell_sim_state,
        model=lj_model,
        alpha_start=alpha_start,
        dt_start=dt_start_val,
    )

    # Save parameters from initial state
    initial_dt_batch = state.dt.clone()  # per-system dt

    # Manipulate state to ensure P < 0 for the step_fn
    # Ensure forces are non-trivial
    state.forces += torch.sign(state.forces + 1e-6) * 1e-2
    state.forces[torch.abs(state.forces) < 1e-3] = 1e-3
    # Set velocities directly opposite to current forces
    state.velocities = -state.forces * 0.1  # v = -k * F

    # Store forces that will be used in the power calculation and v += dt*F step
    forces_at_power_calc = state.forces.clone()

    # Deepcopy state as step_fn modifies it in-place
    state_to_update = copy.deepcopy(state)
    updated_state = ts.fire_step(
        state=state_to_update,
        model=lj_model,
        f_dec=f_dec,
        dt_max=1.0,
        max_step=10.0,  # Large max_step to not interfere with velocity check
    )

    # Assertions for P < 0 branch being taken
    # Check for a single-batch state (ar_supercell_sim_state is single batch)
    expected_dt_val = initial_dt_batch[0] * f_dec
    assert torch.allclose(updated_state.dt[0], expected_dt_val)
    assert torch.allclose(
        updated_state.alpha[0],
        torch.tensor(
            alpha_start,
            dtype=updated_state.alpha.dtype,
            device=updated_state.alpha.device,
        ),
    )
    assert updated_state.n_pos[0] == 0

    # Assertions for velocity update in ASE P < 0 case:
    # v_after_mixing_is_0, then v_final = dt_new * F_at_power_calc
    expected_final_velocities = (
        expected_dt_val * forces_at_power_calc[updated_state.system_idx == 0]
    )
    assert torch.allclose(
        updated_state.velocities[updated_state.system_idx == 0],
        expected_final_velocities,
        atol=1e-6,
    )


def test_fire_vv_negative_power_branch(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Attempt to trigger and test the VV FIRE P<0 branch."""
    f_dec = 0.5
    alpha_start = 0.1
    # Use a very large dt_start to encourage overshooting and P<0 inside _vv_fire_step
    dt_start_val = 2.0
    dt_max_val = 2.0

    state = ts.fire_init(
        state=ar_supercell_sim_state,
        model=lj_model,
        alpha_start=alpha_start,
        dt_start=dt_start_val,
    )

    initial_dt_batch = state.dt.clone()
    initial_alpha_batch = state.alpha.clone()  # Already alpha_start

    state_to_update = copy.deepcopy(state)
    updated_state = ts.fire_step(
        state=state_to_update,
        model=lj_model,
        f_dec=f_dec,
        dt_max=dt_max_val,
        n_min=0,  # Allow dt to change immediately
        fire_flavor="vv_fire",
    )

    # Check if the P<0 branch was likely hit (params changed accordingly for batch 0)
    expected_dt_val = initial_dt_batch[0] * f_dec
    expected_alpha_val = torch.tensor(
        alpha_start,
        dtype=initial_alpha_batch.dtype,
        device=initial_alpha_batch.device,
    )

    p_lt_0_branch_taken = (
        torch.allclose(updated_state.dt[0], expected_dt_val)
        and torch.allclose(updated_state.alpha[0], expected_alpha_val)
        and updated_state.n_pos[0] == 0
    )

    if not p_lt_0_branch_taken:
        return

    # If P<0 branch was taken, velocities should be zeroed
    assert torch.allclose(
        updated_state.velocities[updated_state.system_idx == 0],
        torch.zeros_like(updated_state.velocities[updated_state.system_idx == 0]),
        atol=1e-7,
    )


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
@pytest.mark.parametrize("cell_filter", [None, ts.CellFilter.unit, ts.CellFilter.frechet])
def test_fire_nan_velocities_dont_affect_other_systems(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    fire_flavor: "FireFlavor",
    cell_filter: "ts.CellFilter | None",
) -> None:
    """Injecting NaN velocities into one system must not alter another's trajectory.

    Regression: _ase_fire_step used ``if nan_velocities.any()`` to skip force
    transformation AND FIRE mixing for ALL systems. When the InFlightAutoBatcher
    swaps in a new state (NaN velocities from fire_init), retained systems got
    skipped FIRE mixing and untransformed forces. This test clones a state,
    injects NaN into one copy's system 1, and verifies system 0 is identical.
    """
    multi = ts.concatenate_states(
        [ar_supercell_sim_state, copy.deepcopy(ar_supercell_sim_state)]
    )

    init_kwargs: dict[str, Any] = {}
    if cell_filter is not None:
        multi.cell = multi.cell * 0.85
        multi.positions = multi.positions * 0.85
        init_kwargs["cell_filter"] = cell_filter

    state = ts.fire_init(state=multi, model=lj_model, **init_kwargs)

    # Evolve 10 steps so system 0 has non-trivial FIRE state (dt, alpha, n_pos)
    for _ in range(10):
        state = ts.fire_step(state=state, model=lj_model, fire_flavor=fire_flavor)

    # Clone, then inject NaN into system 1 of one copy
    state_clean = copy.deepcopy(state)
    state_mixed = copy.deepcopy(state)

    sys1_atoms = state_mixed.system_idx == 1
    state_mixed.velocities[sys1_atoms] = float("nan")
    if cell_filter is not None:
        state_mixed.cell_velocities[1] = float("nan")

    # One step each
    state_clean = ts.fire_step(state=state_clean, model=lj_model, fire_flavor=fire_flavor)
    state_mixed = ts.fire_step(state=state_mixed, model=lj_model, fire_flavor=fire_flavor)

    # System 0 must be identical regardless of system 1's NaN velocities
    sys0 = state_clean.system_idx == 0
    assert torch.equal(state_mixed.positions[sys0], state_clean.positions[sys0]), (
        "System 0 positions differ when system 1 has NaN velocities"
    )
    assert torch.equal(state_mixed.velocities[sys0], state_clean.velocities[sys0]), (
        "System 0 velocities differ when system 1 has NaN velocities"
    )
    assert state_mixed.dt[0] == state_clean.dt[0], (
        "System 0 dt differs when system 1 has NaN velocities"
    )
    assert state_mixed.alpha[0] == state_clean.alpha[0], (
        "System 0 alpha differs when system 1 has NaN velocities"
    )
    assert state_mixed.n_pos[0] == state_clean.n_pos[0], (
        "System 0 n_pos differs when system 1 has NaN velocities"
    )
    if cell_filter is not None:
        assert torch.equal(state_mixed.cell[0], state_clean.cell[0]), (
            "System 0 cell differs when system 1 has NaN velocities"
        )

    # System 1 now takes a first step, which leaves dt, alpha and n_pos unchanged
    if fire_flavor == "ase_fire":
        for attr in ("dt", "alpha", "n_pos"):
            assert getattr(state_mixed, attr)[1] == getattr(state, attr)[1], attr


@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
def test_vv_fire_nan_cell_velocities_with_finite_atomic_velocities(
    ar_double_sim_state: SimState,
    lj_model: ModelInterface,
    cell_filter: ts.CellFilter,
) -> None:
    """Cell NaNs reset that system's cell velocity independently of atomic NaNs."""
    ar_double_sim_state.cell *= 0.85
    ar_double_sim_state.positions *= 0.85
    state = ts.fire_init(ar_double_sim_state, lj_model, cell_filter=cell_filter)
    state.velocities.fill_(0.01)
    state.cell_velocities.fill_(0.02)

    # A single NaN should reset the whole cell velocity for that system.
    expected = state.clone()
    expected.cell_velocities[1] = 0
    state.cell_velocities[1, 0, 0] = float("nan")

    expected = ts.fire_step(state=expected, model=lj_model, fire_flavor="vv_fire")
    actual = ts.fire_step(state=state, model=lj_model, fire_flavor="vv_fire")

    for attr in (
        "positions",
        "velocities",
        "cell",
        "cell_velocities",
        "dt",
        "alpha",
        "n_pos",
    ):
        torch.testing.assert_close(getattr(actual, attr), getattr(expected, attr))


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
def test_unit_cell_fire_optimization(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface, fire_flavor: FireFlavor
) -> None:
    """Test that the Unit Cell FIRE optimizer actually minimizes energy."""

    # Add random displacement to positions and cell
    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )
    current_cell = (
        ar_supercell_sim_state.cell.clone()
        + torch.randn_like(ar_supercell_sim_state.cell) * 0.01
    )

    current_sim_state = SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=current_cell,
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )

    initial_state_positions = current_sim_state.positions.clone()
    initial_state_cell = current_sim_state.cell.clone()

    # Initialize FIRE optimizer with unit cell filter
    state = ts.fire_init(
        state=current_sim_state,
        model=lj_model,
        dt_start=0.1,
        cell_filter=ts.CellFilter.unit,
    )

    # Run optimization for a few steps
    energies = [1000.0, state.energy.item()]
    max_steps = 1000
    steps_taken = 0

    while abs(energies[-2] - energies[-1]) > 1e-6 and steps_taken < max_steps:
        state = ts.fire_step(
            state=state, model=lj_model, dt_max=0.3, fire_flavor=fire_flavor
        )
        energies.append(state.energy.item())
        steps_taken += 1

    assert steps_taken < max_steps, (
        f"Unit Cell FIRE {fire_flavor=} optimization did not converge in {max_steps=}"
    )

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"Unit Cell FIRE {fire_flavor=} optimization should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    pressure = torch.trace(state.stress.squeeze(0)) / 3.0
    assert pressure < 0.01, (
        f"Pressure should be small after optimization, got {pressure=}"
    )
    assert max_force < 0.3, (
        f"{fire_flavor=} forces should be small after optimization, got {max_force}"
    )

    assert not torch.allclose(state.positions, initial_state_positions), (
        f"{fire_flavor=} positions should have changed after optimization."
    )
    assert not torch.allclose(state.cell, initial_state_cell), (
        f"{fire_flavor=} cell should have changed after optimization."
    )


@pytest.mark.parametrize(
    ("optimizer_fn", "cell_filter", "expected_state_type", "cell_factor_val"),
    [
        (ts.Optimizer.fire, ts.CellFilter.unit, ts.CellFireState, 100),
        (
            ts.Optimizer.gradient_descent,
            ts.CellFilter.unit,
            ts.CellOptimState,
            50.0,
        ),
        (ts.Optimizer.fire, ts.CellFilter.frechet, ts.CellFireState, 75.0),
        (ts.Optimizer.bfgs, ts.CellFilter.unit, ts.CellBFGSState, 100),
        (ts.Optimizer.bfgs, ts.CellFilter.frechet, ts.CellBFGSState, 75.0),
        (ts.Optimizer.lbfgs, ts.CellFilter.unit, ts.CellLBFGSState, 100),
        (ts.Optimizer.lbfgs, ts.CellFilter.frechet, ts.CellLBFGSState, 75.0),
    ],
)
def test_cell_optimizer_init_with_dict_and_cell_factor(
    optimizer_fn: ts.Optimizer,
    expected_state_type: OptimState,
    cell_filter: ts.CellFilter,
    cell_factor_val: float,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Test cell optimizer init_fn with explicit cell_factor."""
    init_fn, _ = ts.OPTIM_REGISTRY[optimizer_fn]
    opt_state = init_fn(
        model=lj_model,
        state=ar_supercell_sim_state,
        cell_factor=cell_factor_val,
        cell_filter=cell_filter,
    )

    assert isinstance(opt_state, expected_state_type)
    assert opt_state.energy is not None
    assert opt_state.forces is not None
    assert opt_state.stress is not None
    # Check cell_factor is stored in cell_state
    expected_cf_tensor = torch.full(
        (opt_state.n_systems, 1, 1),
        float(cell_factor_val),  # Ensure float for comparison if int is passed
        device=lj_model.device,
        dtype=lj_model.dtype,
    )
    assert torch.allclose(opt_state.cell_factor, expected_cf_tensor)


@pytest.mark.parametrize(
    ("optimizer_fn", "cell_filter", "expected_state_type"),
    [
        (ts.Optimizer.fire, ts.CellFilter.unit, ts.CellFireState),
        (ts.Optimizer.fire, ts.CellFilter.frechet, ts.CellFireState),
        (
            ts.Optimizer.gradient_descent,
            ts.CellFilter.unit,
            ts.CellOptimState,
        ),
        (
            ts.Optimizer.gradient_descent,
            ts.CellFilter.frechet,
            ts.CellOptimState,
        ),
        (ts.Optimizer.bfgs, ts.CellFilter.unit, ts.CellBFGSState),
        (ts.Optimizer.bfgs, ts.CellFilter.frechet, ts.CellBFGSState),
        (ts.Optimizer.lbfgs, ts.CellFilter.unit, ts.CellLBFGSState),
        (ts.Optimizer.lbfgs, ts.CellFilter.frechet, ts.CellLBFGSState),
    ],
)
def test_cell_optimizer_init_cell_factor_none(
    optimizer_fn: ts.Optimizer,
    cell_filter: ts.CellFilter,
    expected_state_type: OptimState,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Test cell optimizer init_fn with cell_factor=None."""
    init_fn, _ = ts.OPTIM_REGISTRY[optimizer_fn]
    opt_state = init_fn(
        model=lj_model,
        state=ar_supercell_sim_state,
        cell_factor=None,
        cell_filter=cell_filter,
    )
    # Ensure n_systems > 0 for cell_factor calculation from counts
    assert ar_supercell_sim_state.n_systems > 0
    assert isinstance(opt_state, expected_state_type)
    system_idx = ar_supercell_sim_state.system_idx
    assert system_idx is not None
    _, counts = torch.unique(system_idx, return_counts=True)
    expected_cf_tensor = counts.to(dtype=lj_model.dtype).view(-1, 1, 1)

    # Check cell_factor is stored in cell_state for new API
    assert torch.allclose(opt_state.cell_factor, expected_cf_tensor)

    assert opt_state.energy is not None
    assert opt_state.forces is not None
    assert opt_state.stress is not None


@pytest.mark.filterwarnings("ignore:WARNING: Non-positive volume detected")
def test_unit_cell_fire_ase_non_positive_volume_warning(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    capsys: pytest.CaptureFixture,
) -> None:
    """Attempt to trigger non-positive volume warning in ASE unit cell fire."""
    # Use a state that might lead to cell inversion with aggressive steps
    # Make a copy and slightly perturb the cell to make it prone to issues
    perturbed_state = ar_supercell_sim_state.clone()
    perturbed_state.cell += (
        torch.randn_like(perturbed_state.cell) * 0.5
    )  # Large perturbation
    # Also ensure no PBC issues by slightly expanding cell if it got too small
    if ts.quantities.cell_volume(perturbed_state.cell[0]) < 1.0:
        perturbed_state.cell[0] *= 2.0

    state = ts.fire_init(
        state=perturbed_state,
        model=lj_model,
        dt_start=1.0,
        alpha_start=0.99,  # Aggressive alpha
        cell_filter=ts.CellFilter.unit,
    )

    # Run a few steps hoping to trigger the warning
    for _ in range(5):
        state = ts.fire_step(
            state=state,
            model=lj_model,
            dt_max=5.0,  # Large dt
            max_step=2.0,  # Large max_step
            f_dec=0.99,  # Slow down dt decrease
        )
        if "WARNING: Non-positive volume detected" in capsys.readouterr().err:
            break  # Warning captured

    assert state is not None  # Ensure optimizer ran


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
def test_frechet_cell_fire_optimization(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface, fire_flavor: FireFlavor
) -> None:
    """Test that the Frechet Cell FIRE optimizer actually minimizes energy for different
    fire_flavors."""

    # Add random displacement to positions and cell
    # Create a fresh copy for each test run to avoid interference
    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )
    current_cell = (
        ar_supercell_sim_state.cell.clone()
        + torch.randn_like(ar_supercell_sim_state.cell) * 0.01
    )

    current_sim_state = SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=current_cell,
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )

    initial_state_positions = current_sim_state.positions.clone()
    initial_state_cell = current_sim_state.cell.clone()

    state = ts.fire_init(
        state=current_sim_state,
        model=lj_model,
        dt_start=0.1,
        cell_filter=ts.CellFilter.frechet,
    )

    # Run optimization for a few steps
    energies = [1000.0, state.energy.item()]  # Ensure float for comparison
    max_steps = 1000
    steps_taken = 0

    while abs(energies[-2] - energies[-1]) > 1e-6 and steps_taken < max_steps:
        state = ts.fire_step(
            state=state, model=lj_model, dt_max=0.3, fire_flavor=fire_flavor
        )
        energies.append(state.energy.item())
        steps_taken += 1

    assert steps_taken < max_steps, (
        f"Frechet FIRE {fire_flavor=} optimization did not converge in {max_steps=}"
    )

    energies = energies[1:]

    # Check that energy decreased
    assert energies[-1] < energies[0], (
        f"Frechet FIRE {fire_flavor=} optimization should reduce energy "
        f"(initial: {energies[0]}, final: {energies[-1]})"
    )

    # Check force convergence
    max_force = torch.max(torch.norm(state.forces, dim=1))
    # Assumes single batch for this state stress access
    pressure = torch.trace(state.stress.squeeze(0)) / 3.0

    # Adjust tolerances if needed, Frechet might behave slightly differently
    pressure_tol, force_tol = 0.01, 0.2

    assert torch.abs(pressure) < pressure_tol, (
        f"{fire_flavor=} pressure should be below {pressure_tol=} after Frechet "
        f"optimization, got {pressure.item()}"
    )
    assert max_force < force_tol, (
        f"{fire_flavor=} forces should be below {force_tol=} after Frechet optimization, "
        f"got {max_force}"
    )

    assert not torch.allclose(state.positions, initial_state_positions, atol=1e-5), (
        f"{fire_flavor=} positions should have changed after Frechet optimization."
    )
    assert not torch.allclose(state.cell, initial_state_cell, atol=1e-5), (
        f"{fire_flavor=} cell should have changed after Frechet optimization."
    )


@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
def test_cell_optim_state_deform_grad_forces(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    cell_filter: ts.CellFilter,
) -> None:
    """deform_grad_forces applies forces @ deform_grad, like ASE's cell filters."""
    state = ts.fire_init(
        state=ar_supercell_sim_state, model=lj_model, cell_filter=cell_filter
    )
    assert isinstance(state, CellOptimState)

    # freshly initialized, cell == reference_cell, so the transform is a no-op
    torch.testing.assert_close(state.deform_grad_forces(), state.forces)

    # against a reference cell scaled by s, deform_grad = I / s, so the
    # transform scales the forces by 1 / s
    scale = 0.95
    state.reference_cell = state.cell.clone() * scale
    torch.testing.assert_close(state.deform_grad_forces(), state.forces / scale)


def test_frechet_lbfgs_clamps_extreme_deformation(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """LBFGS + Frechet cell filter clamps extreme log-space deformation.

    Injects extreme cell_positions so that cell_positions / cell_factor > 2.0,
    then verifies: (1) the clamp warning fires, (2) the log-space deformation
    is bounded after the step, and (3) positions/cell remain finite.
    """
    state = ts.lbfgs_init(
        state=ar_supercell_sim_state,
        model=lj_model,
        cell_filter=ts.CellFilter.frechet,
    )

    # Inject extreme cell_positions: log-deform = cell_positions/cell_factor = 10
    # This far exceeds the MAX_LOG_DEFORM=2.0 clamp threshold.
    state.cell_positions = state.cell_positions + 10.0 * state.cell_factor.view(
        -1, 1, 1
    ) * torch.eye(3, device=state.cell.device, dtype=state.cell.dtype).unsqueeze(0)

    log_deform_before = (
        (state.cell_positions / state.cell_factor.view(-1, 1, 1)).abs().max().item()
    )
    assert log_deform_before > 5.0, "Setup: log-deform should be extreme before step"

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        state = ts.lbfgs_step(state=state, model=lj_model)

    # 1. Log-space deformation must be bounded after the clamp
    log_deform_after = (
        (state.cell_positions / state.cell_factor.view(-1, 1, 1)).abs().max().item()
    )
    assert log_deform_after <= 2.5, (
        f"Log-space deformation should be clamped to ~2.0, got {log_deform_after:.2f}"
    )

    # 2. Positions and cell must remain finite
    assert not torch.isnan(state.positions).any(), "Positions contain NaN"
    assert not torch.isinf(state.positions).any(), "Positions contain Inf"
    assert not torch.isnan(state.cell).any(), "Cell contains NaN"
    assert not torch.isinf(state.cell).any(), "Cell contains Inf"

    # 3. The clamp warning must have fired
    clamp_warnings = [
        warn for warn in caught_warnings if "Clamping log-space" in str(warn.message)
    ]
    assert len(clamp_warnings) > 0, "Expected clamping warning but none was emitted"


@pytest.mark.parametrize(
    "filter_func",
    [None, ts.CellFilter.unit, ts.CellFilter.frechet],
)
def test_optimizer_batch_consistency(
    filter_func: ts.CellFilter | None,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Test batched optimizer is consistent with individual optimizations."""
    # Create two distinct initial states by cloning and perturbing
    state1_orig = ar_supercell_sim_state.clone()
    state1_orig.rng = 0

    # Apply identical perturbations to state1_orig
    # for state_item in [state1_orig, state2_orig]: # Old loop structure
    state1_orig.positions += (
        torch.randn(
            state1_orig.positions.shape,
            device=state1_orig.device,
            generator=state1_orig.rng,
        )
        * 0.1
    )
    if filter_func:
        state1_orig.cell += (
            torch.randn(
                state1_orig.cell.shape,
                device=state1_orig.device,
                generator=state1_orig.rng,
            )
            * 0.01
        )

    # Ensure state2_orig is identical to perturbed state1_orig
    state2_orig = state1_orig.clone()

    final_individual_states = []

    def energy_converged(e_current: torch.Tensor, e_prev: torch.Tensor) -> bool:
        """Check for energy convergence (scalar energies)."""
        return not torch.allclose(e_current, e_prev, atol=1e-6)

    for state_for_indiv_opt in [state1_orig.clone(), state2_orig.clone()]:
        init_fn_indiv, step_fn_indiv = ts.OPTIM_REGISTRY[ts.Optimizer.fire]
        opt_state_indiv = init_fn_indiv(
            model=lj_model,
            state=state_for_indiv_opt,
            dt_start=0.1,
            cell_filter=filter_func,
        )

        current_e_indiv = opt_state_indiv.energy
        # Ensure prev_e_indiv is different to start the loop
        e_prev_indiv = current_e_indiv + torch.tensor(
            1.0, device=current_e_indiv.device, dtype=current_e_indiv.dtype
        )

        steps_indiv = 0
        while energy_converged(current_e_indiv, e_prev_indiv):
            e_prev_indiv = current_e_indiv
            opt_state_indiv = step_fn_indiv(
                model=lj_model, state=opt_state_indiv, dt_max=0.3
            )
            current_e_indiv = opt_state_indiv.energy
            steps_indiv += 1
            if steps_indiv > 1000:
                filter_name = filter_func.name if filter_func else "position-only"
                raise ValueError(f"Individual opt for {filter_name} did not converge")
        final_individual_states.append(opt_state_indiv)

    # Batched optimization
    multi_state_initial = ts.concatenate_states(
        [state1_orig.clone(), state2_orig.clone()],
        device=ar_supercell_sim_state.device,
    )

    init_fn_batch, step_fn_batch = ts.OPTIM_REGISTRY[ts.Optimizer.fire]
    batch_opt_state = init_fn_batch(
        model=lj_model, state=multi_state_initial, cell_filter=filter_func
    )

    e_current_batch = batch_opt_state.energy.clone()
    # Ensure e_prev_batch requires update and has same shape
    e_prev_batch = e_current_batch + torch.tensor(
        1.0, device=e_current_batch.device, dtype=e_current_batch.dtype
    )

    steps_batch = 0
    # Converge when all batch energies have converged
    while not torch.allclose(e_current_batch, e_prev_batch, atol=1e-6):
        e_prev_batch = e_current_batch.clone()
        batch_opt_state = step_fn_batch(model=lj_model, state=batch_opt_state, dt_max=0.3)
        e_current_batch = batch_opt_state.energy.clone()
        steps_batch += 1
        if steps_batch > 1000:
            filter_name = filter_func.name if filter_func else "position-only"
            raise ValueError(f"Batched opt for {filter_name} did not converge")

    individual_final_energies = [s.energy.item() for s in final_individual_states]
    for idx, indiv_energy in enumerate(individual_final_energies):
        assert abs(e_current_batch[idx].item() - indiv_energy) < 1e-4, (
            f"Energy batch {idx} ({filter_func=}): "
            f"{e_current_batch[idx].item()} vs indiv {indiv_energy}"
        )

    # Check positions changed for both parts of the batch
    n_atoms_first_state = state1_orig.positions.shape[0]
    assert not torch.allclose(
        batch_opt_state.positions[:n_atoms_first_state],
        multi_state_initial.positions[:n_atoms_first_state],
        atol=1e-5,  # Added tolerance as in original frechet test
    ), f"{filter_func=} positions batch 0 did not change."
    assert not torch.allclose(
        batch_opt_state.positions[n_atoms_first_state:],
        multi_state_initial.positions[n_atoms_first_state:],
        atol=1e-5,
    ), f"{filter_func=} positions batch 1 did not change."

    if filter_func:
        assert not torch.allclose(
            batch_opt_state.cell, multi_state_initial.cell, atol=1e-5
        ), f"{filter_func.name} cell did not change."


def test_unit_cell_fire_multi_batch(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test FIRE optimization with multiple batches."""
    # Create a multi-batch system by duplicating ar_fcc_state

    generator = torch.Generator(device=ar_supercell_sim_state.device)

    ar_supercell_sim_state_1 = copy.deepcopy(ar_supercell_sim_state)
    ar_supercell_sim_state_2 = copy.deepcopy(ar_supercell_sim_state)

    for state in (ar_supercell_sim_state_1, ar_supercell_sim_state_2):
        generator.manual_seed(43)
        state.positions += (
            torch.randn(
                state.positions.shape,
                device=state.device,
                generator=generator,
            )
            * 0.1
        )

    multi_state = ts.concatenate_states(
        [ar_supercell_sim_state_1, ar_supercell_sim_state_2],
        device=ar_supercell_sim_state.device,
    )

    # Initialize FIRE optimizer with unit cell filter
    state = ts.fire_init(
        state=multi_state, model=lj_model, dt_start=0.1, cell_filter=ts.CellFilter.unit
    )
    initial_state = copy.deepcopy(state)

    # Run optimization for a few steps
    prev_energy = torch.ones(2, device=state.device, dtype=state.energy.dtype) * 1000
    current_energy = initial_state.energy
    step = 0
    while not torch.allclose(current_energy, prev_energy, atol=1e-9):
        prev_energy = current_energy
        state = ts.fire_step(state=state, model=lj_model, dt_max=0.3)
        current_energy = state.energy

        step += 1
        if step > 500:
            raise ValueError("Optimization did not converge")

    # check that we actually optimized
    assert step > 10

    # Check that energy decreased for both batches
    assert torch.all(state.energy < initial_state.energy), (
        "FIRE optimization should reduce energy for all batches"
    )

    # transfer the energy and force checks to the batched optimizer
    max_force = torch.max(torch.norm(state.forces, dim=1))
    assert torch.all(max_force < 0.1), (
        f"Forces should be small after optimization, got {max_force=}"
    )

    n_ar_atoms = ar_supercell_sim_state.n_atoms
    assert not torch.allclose(
        state.positions[:n_ar_atoms], multi_state.positions[:n_ar_atoms]
    )
    assert not torch.allclose(
        state.positions[n_ar_atoms:], multi_state.positions[n_ar_atoms:]
    )

    # we are evolving identical systems
    assert current_energy[0] == current_energy[1]


def test_fire_fixed_cell_unit_cell_consistency(  # noqa: C901
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Test batched Frechet Fixed cell FIRE optimization is
    consistent with FIRE (position only) optimizations."""
    generator = torch.Generator(device=ar_supercell_sim_state.device)

    ar_supercell_sim_state_1 = copy.deepcopy(ar_supercell_sim_state)
    ar_supercell_sim_state_2 = copy.deepcopy(ar_supercell_sim_state)

    # Add same random perturbation to both states
    for state in (ar_supercell_sim_state_1, ar_supercell_sim_state_2):
        generator.manual_seed(43)
        state.positions += (
            torch.randn(state.positions.shape, device=state.device, generator=generator)
            * 0.1
        )

    # Optimize each state individually
    final_individual_states_unit_cell = []
    total_steps_unit_cell = []

    def energy_converged(current_energy: torch.Tensor, prev_energy: torch.Tensor) -> bool:
        """Check if optimization should continue based on energy convergence."""
        return not torch.allclose(current_energy, prev_energy, atol=1e-6)

    for state in (ar_supercell_sim_state_1, ar_supercell_sim_state_2):
        state_opt = ts.fire_init(
            state,
            lj_model,
            dt_start=0.1,
            cell_filter=ts.CellFilter.unit,
            hydrostatic_strain=True,
            constant_volume=True,
        )

        # Run optimization until convergence
        current_energy = state_opt.energy
        prev_energy = current_energy + 1

        step = 0
        while energy_converged(current_energy, prev_energy):
            prev_energy = current_energy
            state_opt = ts.fire_step(state=state_opt, model=lj_model, dt_max=0.3)
            current_energy = state_opt.energy
            step += 1
            if step > 1000:
                raise ValueError("Optimization did not converge")

        final_individual_states_unit_cell.append(state_opt)
        total_steps_unit_cell.append(step)

    # Optimize each state individually
    final_individual_states_fire = []
    total_steps_fire = []

    def energy_converged(current_energy: torch.Tensor, prev_energy: torch.Tensor) -> bool:
        """Check if optimization should continue based on energy convergence."""
        return not torch.allclose(current_energy, prev_energy, atol=1e-6)

    for state in (ar_supercell_sim_state_1, ar_supercell_sim_state_2):
        state_opt = ts.fire_init(state=state, model=lj_model, dt_start=0.1)

        # Run optimization until convergence
        current_energy = state_opt.energy
        prev_energy = current_energy + 1

        step = 0
        while energy_converged(current_energy, prev_energy):
            prev_energy = current_energy
            state_opt = ts.fire_step(state=state_opt, model=lj_model, dt_max=0.3)
            current_energy = state_opt.energy
            step += 1
            if step > 1000:
                raise ValueError(f"Optimization did not converge in {step=}")

        final_individual_states_fire.append(state_opt)
        total_steps_fire.append(step)

    individual_energies_unit_cell = [
        state.energy.item() for state in final_individual_states_unit_cell
    ]
    individual_energies_fire = [
        state.energy.item() for state in final_individual_states_fire
    ]
    # Check that final energies from fixed cell optimization match
    # position only optimizations
    for step, energy_unit_cell in enumerate(individual_energies_unit_cell):
        assert abs(energy_unit_cell - individual_energies_fire[step]) < 1e-4, (
            f"Energy for system {step} doesn't match position only optimization: "
            f"system={energy_unit_cell}, individual={individual_energies_fire[step]}"
        )


# Test for charge and spin preservation
# GitHub Issue https://github.com/TorchSim/torch-sim/issues/389
@pytest.mark.parametrize(
    ("optimizer_fn", "cell_filter"),
    [
        (ts.Optimizer.fire, None),
        (ts.Optimizer.gradient_descent, None),
        (ts.Optimizer.fire, ts.CellFilter.unit),
        (ts.Optimizer.gradient_descent, ts.CellFilter.frechet),
        (ts.Optimizer.bfgs, None),
        (ts.Optimizer.lbfgs, None),
        (ts.Optimizer.bfgs, ts.CellFilter.unit),
        (ts.Optimizer.lbfgs, ts.CellFilter.frechet),
    ],
)
def test_optimizer_preserves_charge_spin(
    optimizer_fn: ts.Optimizer,
    cell_filter: ts.CellFilter | None,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Test that optimizers preserve charge and spin through initialization and steps."""
    # Add perturbation to positions for meaningful optimization
    ar_supercell_sim_state.positions = (
        ar_supercell_sim_state.positions
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    # Set non-zero charge and spin values
    original_charge = torch.tensor(
        [5.0], device=ar_supercell_sim_state.device, dtype=ar_supercell_sim_state.dtype
    )
    original_spin = torch.tensor(
        [6.0], device=ar_supercell_sim_state.device, dtype=ar_supercell_sim_state.dtype
    )

    ar_supercell_sim_state.store_model_extras(
        {
            "charge": original_charge.clone(),
            "spin": original_spin.clone(),
        }
    )

    init_fn, step_fn = ts.OPTIM_REGISTRY[optimizer_fn]
    opt_state = init_fn(
        model=lj_model, state=ar_supercell_sim_state, cell_filter=cell_filter
    )

    # Verify after initialization
    assert torch.allclose(opt_state.charge, original_charge)
    assert torch.allclose(opt_state.spin, original_spin)

    # Run several optimization steps and verify preservation
    for _ in range(3):
        if optimizer_fn == ts.Optimizer.fire:
            opt_state = step_fn(state=opt_state, model=lj_model, dt_max=0.3)
        elif optimizer_fn == ts.Optimizer.gradient_descent:
            opt_state = step_fn(state=opt_state, model=lj_model, pos_lr=0.01, cell_lr=0.1)
        else:
            opt_state = step_fn(state=opt_state, model=lj_model)

        assert torch.allclose(opt_state.charge, original_charge)
        assert torch.allclose(opt_state.spin, original_spin)


def test_lbfgs_prev_cell_positions_stored_before_step(lj_model: ModelInterface) -> None:
    """prev_cell_positions captures start-of-step, prev_positions use adjusted frame."""
    atoms = bulk("Ti", "hcp", a=2.95, c=4.68).repeat([2, 2, 2])
    state = ts.io.atoms_to_state(atoms, lj_model.device, lj_model.dtype)
    constraint = FixSymmetry.from_state(state, symprec=0.01)
    state.constraints = [constraint]
    state.cell = state.cell * 0.95
    state.positions = state.positions * 0.95

    opt_state = ts.lbfgs_init(state, lj_model, cell_filter=ts.CellFilter.frechet)
    assert isinstance(opt_state, CellLBFGSState)

    # Save cell_positions BEFORE the step
    cell_pos_before = opt_state.cell_positions.clone()

    # Run one step
    opt_state = ts.lbfgs_step(state=opt_state, model=lj_model)

    # prev_cell_positions should equal the pre-step value (not the post-resync value)
    assert torch.allclose(opt_state.prev_cell_positions, cell_pos_before, atol=1e-6), (
        "prev_cell_positions should capture start-of-step, not post-resync. "
        f"max diff from pre-step = {(opt_state.prev_cell_positions - cell_pos_before).abs().max():.2e}, "  # noqa: E501
        f"max diff from current = {(opt_state.prev_cell_positions - opt_state.cell_positions).abs().max():.2e}"  # noqa: E501
    )

    # prev_cell_positions should NOT equal the current (post-step) cell_positions
    # (unless the step was zero, which shouldn't happen on a compressed structure)
    assert not torch.allclose(
        opt_state.prev_cell_positions, opt_state.cell_positions, atol=1e-6
    ), "prev_cell_positions equals current cell_positions — s_new_cell would be zero"

    # prev_positions should be in the adjusted (post-adjust_cell) frame
    cur_dg = deform_grad(opt_state.reference_cell.mT, opt_state.row_vector_cell)
    expected_prev = torch.linalg.solve(
        cur_dg[opt_state.system_idx],
        opt_state.positions.unsqueeze(-1),
    ).squeeze(-1)
    assert torch.allclose(opt_state.prev_positions, expected_prev, atol=1e-5), (
        "prev_positions should be fractional coords in the adjusted cell frame. "
        f"max diff = {(opt_state.prev_positions - expected_prev).abs().max():.2e}"
    )


@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
@pytest.mark.parametrize("include_cell_forces", [False, True])
def test_cell_optimization_is_independent_of_cell_handedness(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    cell_filter: ts.CellFilter,
    *,
    include_cell_forces: bool,
) -> None:
    """A left-handed description of a crystal relaxes exactly like the right-handed.

    The cell filters turn the stress into cell forces through the cell volume, which
    must be |det(cell)|: a signed volume flips the cell forces, so the cell relaxes
    the wrong way. A force criterion only sees their norm, so a left-handed cell would
    still be reported as converged (`include_cell_forces=True`).
    """
    strained = ar_supercell_sim_state.clone()
    strained.cell = strained.cell * 1.05
    strained.positions = strained.positions * 1.05
    initial_volume = strained.volume.clone()
    convergence_fn = (
        ts.generate_force_convergence_fn(force_tol=1e-3, include_cell_forces=True)
        if include_cell_forces
        else None  # ts.optimize falls back to its default energy criterion
    )

    initial_cell_forces, final = {}, {}
    for name, start in (("right", strained), ("left", make_left_handed(strained))):
        state = ts.fire_init(state=start, model=lj_model, cell_filter=cell_filter)
        initial_cell_forces[name] = state.cell_forces
        final[name] = ts.optimize(
            system=start,
            model=lj_model,
            optimizer=ts.Optimizer.fire,
            convergence_fn=convergence_fn,
            init_kwargs={"cell_filter": cell_filter},
            max_steps=1000,
        )
        if convergence_fn is not None:
            assert convergence_fn(final[name]).all()

    # The cell forces come from the (Cartesian) stress and the physical volume, so they
    # must not depend on the handedness, and for a stretched crystal they point inward.
    torch.testing.assert_close(initial_cell_forces["left"], initial_cell_forces["right"])
    assert (torch.diagonal(initial_cell_forces["right"], dim1=-2, dim2=-1) < 0).all()

    # The strained Ar crystal is under tension, so the volume must shrink.
    assert (final["right"].volume < initial_volume).all()
    torch.testing.assert_close(final["left"].volume, final["right"].volume)
    torch.testing.assert_close(final["left"].energy, final["right"].energy)
    torch.testing.assert_close(final["left"].positions, final["right"].positions)
