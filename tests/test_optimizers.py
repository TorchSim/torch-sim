import copy
import math
from collections.abc import Callable
from typing import Any, get_args
from unittest.mock import patch

import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.cluster import Icosahedron

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, OPTIMIZERS, assert_same, make_left_handed
from torch_sim.constraints import FixSymmetry
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.morse import MorseModel
from torch_sim.optimizers import BFGSState, FireFlavor, FireState, LBFGSState, OptimState
from torch_sim.optimizers.cell_filters import (
    CellLBFGSState,
    CellOptimState,
    _frechet_cell_forces,
)
from torch_sim.optimizers.lbfgs import _apply_inverse_hessian
from torch_sim.state import SimState


def _relax[T: OptimState](
    state: T, step_fn: Callable[[T], T], max_steps: int = 1000
) -> tuple[T, int]:
    """Step until no system's energy changes by more than 1e-6 eV."""
    for n_steps in range(1, max_steps + 1):
        prev_energy = state.energy.clone()
        state = step_fn(state)
        if (state.energy - prev_energy).abs().max() <= 1e-6:
            return state, n_steps
    raise AssertionError(f"optimization did not converge in {max_steps=}")


def _assert_same_state(actual: SimState, expected: SimState) -> None:
    """Assert that all tensors of two states are the same."""
    actual_tensors, expected_tensors = (
        {key: val for key, val in vars(state).items() if isinstance(val, torch.Tensor)}
        for state in (actual, expected)
    )
    assert actual_tensors.keys() == expected_tensors.keys()
    for name, value in actual_tensors.items():
        assert_same(value, expected_tensors[name], name)


def _perturbed(state: SimState, seed: int = 43) -> SimState:
    """Copy of state with positions displaced by seeded 0.1 A Gaussian noise."""
    generator = torch.Generator().manual_seed(seed)  # the same noise on every device
    noise = torch.randn(state.positions.shape, generator=generator).to(state.device)
    perturbed = state.clone()
    perturbed.positions = perturbed.positions + 0.1 * noise
    return perturbed


@pytest.mark.parametrize(
    ("optimizer", "cell_filter", "force_tol", "pressure_tol"),
    [
        ("gradient_descent", None, 0.2, None),
        ("gradient_descent", ts.CellFilter.unit, 0.2, 0.01),
        ("vv_fire", None, 0.3, None),
        ("ase_fire", None, 0.3, None),
        ("vv_fire", ts.CellFilter.unit, 0.3, 0.01),
        ("ase_fire", ts.CellFilter.unit, 0.3, 0.01),
        ("vv_fire", ts.CellFilter.frechet, 0.2, 0.01),
        ("ase_fire", ts.CellFilter.frechet, 0.2, 0.01),
        ("bfgs", None, 0.3, None),
        ("bfgs", ts.CellFilter.unit, 0.3, 0.05),
        ("bfgs", ts.CellFilter.frechet, 0.3, 0.05),
        ("lbfgs", None, 0.3, None),
        ("lbfgs", ts.CellFilter.unit, 0.3, 0.05),
        ("lbfgs", ts.CellFilter.frechet, 0.3, 0.05),
    ],
)
def test_optimizer_minimizes_energy(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    optimizer: str,
    cell_filter: ts.CellFilter | None,
    force_tol: float,
    pressure_tol: float | None,
) -> None:
    """Optimizers lower the energy and converge forces, and pressure if cells relax."""
    sim_state = _perturbed(ar_supercell_sim_state)
    if cell_filter is not None:
        sim_state.cell = sim_state.cell + torch.randn_like(sim_state.cell) * 0.01
    init_fn, init_kwargs, step_fn = OPTIMIZERS[optimizer]
    state = init_fn(sim_state, lj_model, cell_filter=cell_filter, **init_kwargs)
    initial_energy = state.energy.item()

    state, _ = _relax(
        state,
        lambda st: step_fn(state=st, model=lj_model),
        # gradient descent takes about 1500 steps
        max_steps=2000 if optimizer == "gradient_descent" else 1000,
    )

    assert state.energy.item() < initial_energy
    max_force = state.forces.norm(dim=1).max()
    assert max_force < force_tol, f"{max_force=}"
    assert not torch.allclose(state.positions, sim_state.positions, atol=1e-5)
    if pressure_tol is not None:  # set exactly for the cell-filter cases
        pressure = torch.trace(state.stress.squeeze(0)) / 3.0
        assert pressure.abs() < pressure_tol, f"{pressure=}"
        assert not torch.allclose(state.cell, sim_state.cell, atol=1e-5)


def test_vv_fire_mixes_velocities_past_n_min(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """A vv_fire step past n_min mixes velocities with the current alpha, then decays."""
    check = ts.fire_init(
        _perturbed(ar_supercell_sim_state), lj_model, dt_start=0.1, fire_flavor="vv_fire"
    )
    check.n_pos = torch.full_like(check.n_pos, 10)
    inv_mass = 1 / check.masses.unsqueeze(-1)
    # Not parallel to the forces, so the mixing changes it
    check.velocities = (check.forces + check.forces.roll(1, dims=1)) * inv_mass
    alpha, dt, forces = check.alpha.clone(), check.dt.clone(), check.forces.clone()
    velocities = check.velocities.clone()
    check = ts.fire_step(state=check, model=lj_model)
    velocities += 0.5 * dt * (forces + check.forces) * inv_mass
    expected = (1 - alpha) * velocities + alpha * check.forces * (
        velocities.norm() / check.forces.norm()
    )
    torch.testing.assert_close(check.velocities, expected)
    assert check.alpha < alpha


class AtomwiseWellModel(ModelInterface):
    """Every atom sits in its own anharmonic well, so its force doesn't depend on
    which system holds it."""

    def __init__(self, dtype: torch.dtype = DTYPE) -> None:
        super().__init__()
        self._device, self._dtype = DEVICE, dtype
        self._compute_forces, self._compute_stress = True, False

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        radius_sq = (state.positions**2).sum(dim=1)
        energy = state.positions.new_zeros(state.n_systems)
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
        state = ts.fire_init(state, model, fire_flavor=fire_flavor)
        for _ in range(20):
            state = ts.fire_step(state, model)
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
    different starting step sizes and step caps batched together keep them apart."""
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

    # ase_fire caps the norm of a group's step, sqrt(2) times that of one copy
    dt_starts, max_steps = (0.1, 0.05), (0.002, 0.001)

    def relax(
        init_state: SimState,
        dt_start: float | torch.Tensor,
        max_step: float | torch.Tensor,
    ) -> tuple[SimState, torch.Tensor]:
        opt_state = ts.fire_init(
            init_state,
            lj_model,
            fire_flavor=fire_flavor,
            dt_start=dt_start,
            max_step=max_step,
            cell_filter=cell_filter,
        )
        # ase_fire caps the step in its parameters: reference-frame positions and the
        # cell positions, so measure the first step there rather than in Cartesians
        assert isinstance(opt_state, CellOptimState)
        frac, cell = opt_state.frac_positions(), opt_state.cell_positions.clone()
        opt_state = ts.fire_step(opt_state, lj_model)
        assert isinstance(opt_state, CellOptimState)
        first_step = torch.cat(
            [
                (opt_state.frac_positions() - frac).flatten(),
                (opt_state.cell_positions - cell).flatten(),
            ]
        )
        for _ in range(9):
            opt_state = ts.fire_step(opt_state, lj_model)
        return opt_state, first_step

    grouped, _ = relax(
        pairs,
        torch.tensor(dt_starts, device=DEVICE, dtype=DTYPE),
        torch.tensor(max_steps, device=DEVICE, dtype=DTYPE),
    )

    for group_idx, (state, dt_start) in enumerate(zip(states, dt_starts, strict=True)):
        single_cap = max_steps[group_idx] / 2**0.5
        single, first_step = relax(state, dt_start, single_cap)
        if fire_flavor == "ase_fire":  # the cap binds, shared by atoms and cell
            assert first_step.norm().item() == pytest.approx(single_cap, rel=1e-9)
        for copy_idx in (2 * group_idx, 2 * group_idx + 1):
            copy = grouped[copy_idx]
            torch.testing.assert_close(
                copy.positions, single.positions, rtol=0, atol=1e-12
            )
            torch.testing.assert_close(copy.cell, single.cell, rtol=0, atol=1e-12)


@pytest.mark.parametrize("cell_filter", [None, ts.CellFilter.frechet])
@pytest.mark.parametrize(
    ("optimizer", "kwargs"),
    [
        (ts.Optimizer.fire, {"fire_flavor": "ase_fire"}),
        (ts.Optimizer.fire, {"fire_flavor": "vv_fire"}),
        (ts.Optimizer.bfgs, {}),
        (ts.Optimizer.lbfgs, {}),
        (ts.Optimizer.gradient_descent, {}),
    ],
)
def test_stepping_a_split_state_leaves_its_parent_alone(
    ar_double_sim_state: SimState,
    lj_model: ModelInterface,
    optimizer: ts.Optimizer,
    kwargs: dict[str, Any],
    cell_filter: ts.CellFilter | None,
) -> None:
    """Split states share their parent's tensors, which no step may overwrite."""
    init, step = ts.OPTIMIZER_REGISTRY[optimizer]
    ar_double_sim_state.positions += 0.05 * torch.sin(ar_double_sim_state.positions)
    state = init(ar_double_sim_state, lj_model, cell_filter=cell_filter, **kwargs)
    for _ in range(2):  # before the first step and after it
        expected = state.clone()
        part = state.split()[0]
        for _ in range(2):
            part = step(part, lj_model)
        _assert_same_state(state, expected)
        state = step(state, lj_model)


def test_fire_group_attributes_roundtrip_through_split_groups(
    si_sim_state: SimState,
    fe_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """split_groups and concatenate_states round-trip FIRE's per-group attributes."""
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, fe_supercell_sim_state])
    grouped.group_idx = torch.tensor([0, 0, 1], device=grouped.device, dtype=torch.long)
    # a column of per-group values is flattened to one row per group
    dt_start = torch.tensor([[0.1], [0.2]], device=grouped.device)
    alpha_start = torch.tensor([0.3, 0.4], device=grouped.device)
    state = ts.fire_init(
        grouped,
        lj_model,
        dt_start=dt_start,
        alpha_start=alpha_start,
    )
    assert state.dt.shape == state.alpha.shape == (2,)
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


@pytest.mark.parametrize("dtype", [DTYPE, torch.float32, torch.float16, torch.bfloat16])
def test_lbfgs_matches_dense_inverse_hessian(dtype: torch.dtype) -> None:
    """Compare against dense BFGS across blocks with skipped pairs."""
    atoms = Atoms("Ar", positions=[[0.1, 0.2, 0.3]])
    state = ts.lbfgs_init(ts.io.atoms_to_state(atoms, DEVICE, DTYPE), AtomwiseWellModel())
    s = state.positions.new_zeros(35, 3)
    y = torch.zeros_like(s)
    # Pair 30 has zero curvature, pair 33 has negative curvature
    s[30] = s.new_tensor([0.1, 0.1, 0])
    y[30] = y.new_tensor([0.1, -0.1, 0])
    s[[0, 32, 33, 34]] = s.new_tensor([[1, 0, 1], [1, 1, 0], [0, 1, 0], [2, 1, 0]])
    y[[0, 32, 33, 34]] = y.new_tensor([[2, 1, 1], [0, 2, 1], [1, -1, 0], [1, 3, 1]])
    state.s_history = s[None, :, None, :]
    state.y_history = y[None, :, None, :]

    eye = torch.eye(3, dtype=DTYPE, device=DEVICE)
    h = eye * (s[-1] @ y[-1]) / (y[-1] @ y[-1])
    for i in (0, 32, 34):
        rho = 1 / (s[i] @ y[i])
        v = eye - rho * torch.outer(s[i], y[i])
        h = v @ h @ v.T + rho * torch.outer(s[i], s[i])
    state = state.to(dtype=dtype)
    expected = h @ state.forces[0].to(h)
    result = _apply_inverse_hessian(state, state.forces, state.energy.new_zeros(1))
    torch.testing.assert_close(result[0], expected.to(result))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lbfgs_caps_step_before_casting(dtype: torch.dtype) -> None:
    """Both 1/alpha and the uncapped step exceed the float16 range."""
    model = AtomwiseWellModel(dtype)
    atoms = Atoms("Ar", positions=[[3.0, 0, 0]])
    state = ts.io.atoms_to_state(atoms, DEVICE, dtype)
    opt = ts.lbfgs_init(state, model, alpha=1e-5, max_step=0.25)
    opt = ts.lbfgs_step(opt, model)

    expected = torch.tensor([[2.75, 0, 0]], device=DEVICE, dtype=dtype)
    torch.testing.assert_close(opt.positions, expected)
    assert opt.forces.dtype == opt.s_history.dtype == opt.y_history.dtype == dtype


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


def test_lbfgs_keeps_curvature_near_the_minimum() -> None:
    """L-BFGS relaxes a stiff crystal to tight tolerances.

    The curvature <y, s> vanishes at the minimum, so an absolute cutoff would drop good
    pairs there: this took over 400 steps instead of 60, with rising forces between.
    """
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    atoms.rattle(0.03, seed=1)
    model = MorseModel(
        sigma=2.55,
        epsilon=3.429,
        alpha=1.8,
        cutoff=6.0,
        dtype=DTYPE,
        compute_stress=True,
        device=DEVICE,
    )
    is_converged = ts.generate_force_convergence_fn(1e-8, include_cell_forces=True)
    relaxed = ts.optimize(
        atoms,
        model,
        optimizer=ts.Optimizer.lbfgs,
        cell_filter=ts.CellFilter.frechet,
        convergence_fn=is_converged,
        max_steps=120,
    )
    assert is_converged(relaxed).all()


def test_lbfgs_stays_converged_in_float32() -> None:
    """Steps as small as the round-off of the positions don't enter the history.

    Their curvature is noise, which threw converged crystals out of the minimum again.
    """
    crystals = [bulk("Ar", cubic=True, a=5.3) for _ in range(48)]
    for seed, atoms in enumerate(crystals):
        atoms.rattle(0.1, seed=seed)
    state = ts.io.atoms_to_state(crystals, DEVICE, torch.float32)
    model = LennardJonesModel(
        sigma=3.405, epsilon=1.0, cutoff=8.0, dtype=torch.float32, device=DEVICE
    )
    state = ts.lbfgs_init(state, model)
    max_forces = []
    for _ in range(150):
        state = ts.lbfgs_step(state, model)
        max_forces.append(state.forces.norm(dim=-1).max())
    # 1e-3 is usual, and 0.09 to 7 where noise entered the history
    assert torch.stack(max_forces[70:]).max().item() < 2e-2


@pytest.mark.parametrize(
    ("init_fn", "step_fn"),
    [
        (ts.fire_init, ts.fire_step),
        (ts.bfgs_init, ts.bfgs_step),
        (ts.lbfgs_init, ts.lbfgs_step),
        (ts.gradient_descent_init, ts.gradient_descent_step),
    ],
)
@pytest.mark.parametrize("cell_strain", ["hydrostatic", "constant_volume"])
def test_cell_filter_constraints_keep_model_dtype(
    init_fn: Callable, step_fn: Callable, cell_strain: str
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
            state, model, cell_filter=ts.CellFilter.unit, cell_strain=cell_strain
        )
        opt_state = step_fn(state=opt_state, model=model)
    finally:
        torch.set_default_dtype(default_dtype)
    assert opt_state.cell.dtype == opt_state.cell_forces.dtype == torch.float32


@pytest.mark.parametrize(
    ("init_fn", "kwargs", "match"),
    [
        (ts.fire_init, {"max_history": 5}, "need a cell_filter"),
        (ts.lbfgs_init, {"external_pressure": 0.1}, "need a cell_filter"),
        (ts.gradient_descent_init, {"cell_lr": 0.1}, "need a cell_filter"),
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


@pytest.mark.parametrize(
    ("optimizer", "min_steps", "force_tol", "energy_atol"),
    [("ase_fire", 10, 0.1, 0), ("bfgs", 5, 0.2, 1e-12), ("lbfgs", 5, 0.2, 0)],
)
def test_unit_cell_multi_batch(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    optimizer: str,
    min_steps: int,
    force_tol: float,
    energy_atol: float,
) -> None:
    """Batched unit cell relaxation of identical copies lowers both energies equally."""
    perturbed = _perturbed(ar_supercell_sim_state)
    multi_state = ts.concatenate_states([perturbed, perturbed.clone()])
    init_fn, init_kwargs, step_fn = OPTIMIZERS[optimizer]
    initial_state = init_fn(
        multi_state, lj_model, cell_filter=ts.CellFilter.unit, **init_kwargs
    )

    state, n_steps = _relax(
        initial_state.clone(),
        lambda st: step_fn(state=st, model=lj_model),
        max_steps=500,
    )

    assert n_steps > min_steps
    assert torch.all(state.energy < initial_state.energy)
    max_force = state.forces.norm(dim=1).max()
    assert max_force < force_tol, f"{max_force=}"
    n_ar_atoms = ar_supercell_sim_state.n_atoms
    for atoms in (slice(None, n_ar_atoms), slice(n_ar_atoms, None)):
        assert not torch.allclose(state.positions[atoms], multi_state.positions[atoms])
    # identical systems end at the same energy, up to BFGS's batched eigh round-off
    assert_same(state.energy[0], state.energy[1], atol=energy_atol)


@pytest.mark.parametrize("cell_filter", list(ts.CellFilter))
def test_bfgs_cell_relaxation_independent_of_batch(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    cell_filter: ts.CellFilter,
) -> None:
    """A smaller system relaxes its cell as it does alone, however the batch is built."""
    perturbed = _perturbed(ar_supercell_sim_state)
    small = ts.io.atoms_to_state(
        bulk("Ar", "fcc", a=5.5, cubic=True), perturbed.device, perturbed.dtype
    )
    small.cell = small.cell + 0.1 * torch.tensor(
        [[0.3, -0.1, 0.2], [0.1, 0.2, -0.3], [-0.2, 0.3, 0.1]],
        device=small.device,
        dtype=small.dtype,
    )
    alone = ts.bfgs_init(state=small, model=lj_model, cell_filter=cell_filter)
    mixed = ts.bfgs_init(
        state=ts.concatenate_states([small, perturbed]),
        model=lj_model,
        cell_filter=cell_filter,
    )
    large = ts.bfgs_init(state=perturbed, model=lj_model, cell_filter=cell_filter)
    merged = ts.concatenate_states([alone, large])
    for _ in range(5):
        alone = ts.bfgs_step(state=alone, model=lj_model)
        mixed = ts.bfgs_step(state=mixed, model=lj_model)
        merged = ts.bfgs_step(state=merged, model=lj_model)
    assert not torch.allclose(alone.cell, small.cell)
    # the same arithmetic per system, so a few ulp of the 5.5 A cell (1e-15 A) that
    # five BFGS steps amplify; a lone matrix_exp used to be off by 1e-10
    torch.testing.assert_close(mixed.cell[:1], alone.cell, rtol=0, atol=1e-12)
    torch.testing.assert_close(merged.cell[:1], alone.cell, rtol=0, atol=1e-12)


def test_lbfgs_concatenated_mid_run_histories_stay_consistent(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Concatenating mid-run L-BFGS states of different sizes and history lengths keeps
    each history consistent."""
    perturbed = _perturbed(ar_supercell_sim_state)
    small = ts.io.atoms_to_state(
        bulk("Ar", "fcc", a=5.5, cubic=True), perturbed.device, perturbed.dtype
    )
    alone = ts.lbfgs_init(state=small, model=lj_model, cell_filter=ts.CellFilter.unit)
    large = ts.lbfgs_init(state=perturbed, model=lj_model, cell_filter=ts.CellFilter.unit)
    for _ in range(3):
        alone = ts.lbfgs_step(state=alone, model=lj_model)
    large = ts.lbfgs_step(state=large, model=lj_model)
    merged = ts.concatenate_states([alone, large])
    for history in (merged.s_history, merged.y_history):
        assert not history[0, :, alone.n_atoms : -3].count_nonzero()
        assert not history[1, :-1].count_nonzero()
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
    expected_state_type: type[OptimState],
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Test simple optimizer init_fn with a SimState."""
    init_fn, _ = ts.OPTIMIZER_REGISTRY[optimizer_fn]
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
    """An invalid fire_flavor raises, given to fire_init or written onto the state."""
    with pytest.raises(ValueError, match="Unknown fire_flavor"):
        ts.fire_init(
            ar_supercell_sim_state,
            lj_model,
            cell_filter=cell_filter,
            fire_flavor="invalid_flavor",  # ty: ignore[invalid-argument-type]
        )
    state = ts.fire_init(ar_supercell_sim_state, lj_model, cell_filter=cell_filter)
    state.fire_flavor = "vv"  # ty: ignore[invalid-assignment]
    with pytest.raises(ValueError, match=r"Unknown state.fire_flavor='vv'"):
        ts.fire_step(state, lj_model)


def test_fire_ase_negative_power_branch(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """ase_fire stops, shrinks dt and resets alpha when the power turns negative."""
    # alpha_start differs from its default, which an uphill step used to reset to
    f_dec, alpha_start, dt_start = 0.5, 0.3, 0.1
    # a large max_step keeps the step cap out of the velocity check
    state = ts.fire_init(
        ar_supercell_sim_state,
        lj_model,
        alpha_start=alpha_start,
        dt_start=dt_start,
        f_dec=f_dec,
        max_step=10.0,
    )
    state.alpha.fill_(0.05)
    # non-trivial forces and velocities opposite to them, so the power is negative
    state.forces += torch.sign(state.forces + 1e-6) * 1e-2
    state.forces[torch.abs(state.forces) < 1e-3] = 1e-3
    state.velocities = -state.forces * 0.1
    forces = state.forces.clone()

    updated = ts.fire_step(state, lj_model)

    expected_dt = torch.tensor(dt_start * f_dec, device=DEVICE, dtype=DTYPE)
    assert torch.allclose(updated.dt[0], expected_dt)
    assert torch.allclose(
        updated.alpha[0], torch.tensor(alpha_start, device=DEVICE, dtype=DTYPE)
    )
    assert updated.n_pos[0] == 0
    # velocities restart from rest, then accelerate: v = dt_new * F
    assert torch.allclose(updated.velocities, expected_dt * forces, atol=1e-6)


def test_fire_vv_negative_power_branch(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """vv_fire stops, shrinks dt and resets alpha when the power turns negative."""
    f_dec, alpha_start, dt_start = 0.5, 0.3, 0.1
    state = ts.fire_init(
        _perturbed(ar_supercell_sim_state),
        lj_model,
        fire_flavor="vv_fire",
        alpha_start=alpha_start,
        dt_start=dt_start,
        f_dec=f_dec,
        n_min=0,
    )
    state.alpha.fill_(0.05)
    state.n_pos.fill_(3)
    # uphill velocities, fast enough to stay uphill through both half steps
    state.velocities = -10 * state.forces / state.masses.unsqueeze(-1)

    updated = ts.fire_step(state=state, model=lj_model)

    assert updated.dt.tolist() == [dt_start * f_dec]
    assert updated.alpha.tolist() == [alpha_start]
    assert updated.n_pos.tolist() == [0]
    assert torch.all(updated.velocities == 0)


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
    transformation AND FIRE mixing for ALL systems. When an in-flight batch
    swaps in a new state (NaN velocities from fire_init), retained systems got
    skipped FIRE mixing and untransformed forces. This test clones a state,
    injects NaN into one copy's system 1, and verifies system 0 is identical.
    """
    multi = ts.concatenate_states(
        [ar_supercell_sim_state, copy.deepcopy(ar_supercell_sim_state)]
    )

    if cell_filter is not None:
        multi.cell = multi.cell * 0.85
        multi.positions = multi.positions * 0.85

    state = ts.fire_init(
        state=multi, model=lj_model, fire_flavor=fire_flavor, cell_filter=cell_filter
    )

    # Evolve 10 steps so system 0 has non-trivial FIRE state (dt, alpha, n_pos)
    for _ in range(10):
        state = ts.fire_step(state=state, model=lj_model)

    # Clone, then inject NaN into system 1 of one copy
    state_clean = copy.deepcopy(state)
    state_mixed = copy.deepcopy(state)

    sys1_atoms = state_mixed.system_idx == 1
    state_mixed.velocities[sys1_atoms] = float("nan")
    if cell_filter is not None:
        state_mixed.cell_velocities[1] = float("nan")

    # One step each
    state_clean = ts.fire_step(state=state_clean, model=lj_model)
    state_mixed = ts.fire_step(state=state_mixed, model=lj_model)

    # System 0 must be identical regardless of system 1's NaN velocities
    sys0 = state_clean.system_idx == 0
    for attr in ("positions", "velocities"):
        assert_same(
            getattr(state_mixed, attr)[sys0], getattr(state_clean, attr)[sys0], attr
        )
    for attr in ("dt", "alpha", "n_pos", "cell"):
        assert_same(getattr(state_mixed, attr)[0], getattr(state_clean, attr)[0], attr)

    # System 1 now takes a first step, which leaves dt, alpha and n_pos unchanged
    if fire_flavor == "ase_fire":
        for attr in ("dt", "alpha", "n_pos"):
            assert getattr(state_mixed, attr)[1] == getattr(state, attr)[1], attr


@pytest.mark.parametrize("bad_value", [math.nan, math.inf])
@pytest.mark.parametrize("cell_filter", [None, *ts.CellFilter])
@pytest.mark.parametrize("optimizer", ts.Optimizer)
def test_diverged_system_leaves_its_batch_alone(
    optimizer: ts.Optimizer,
    cell_filter: "ts.CellFilter | None",
    bad_value: float,
) -> None:
    """A system whose predictions stop being finite must not affect or stop others."""
    xenon = 54

    class DivergingModel(LennardJonesModel):
        n_calls = 0

        def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
            output = super().forward(state, **kwargs)
            self.n_calls += 1
            if self.n_calls > 3:
                is_bad = state.atomic_numbers == xenon
                output["forces"][is_bad] = bad_value
                for key in ("energy", "stress"):
                    output[key][state.system_idx[is_bad]] = bad_value
            return output

    # LAPACK's eigh only raises on non-finite matrices of small systems
    atoms = bulk("Ar", "fcc", a=5.4, cubic=True)
    atoms.rattle(0.1, seed=0)
    healthy = ts.initialize_state(atoms, DEVICE, DTYPE)
    diverging = healthy.clone()
    diverging.atomic_numbers = torch.full_like(diverging.atomic_numbers, xenon)

    init_fn, step_fn = ts.OPTIMIZER_REGISTRY[optimizer]
    kwargs = {} if cell_filter is None else {"cell_filter": cell_filter}
    results = []
    for state in (healthy, ts.concatenate_states([healthy, diverging])):
        model = DivergingModel(
            sigma=3.405, epsilon=0.0104, device=DEVICE, dtype=DTYPE, compute_stress=True
        )
        opt_state = init_fn(state, model, **kwargs)
        for _ in range(10):
            opt_state = step_fn(state=opt_state, model=model)
        results.append(opt_state)
    alone, batched = results
    assert not batched.energy[1].isfinite()
    for attr in ("positions", "cell", "energy", "forces"):
        # the batch may round differently, but no more than that
        actual = getattr(batched[0], attr)
        assert actual.isfinite().all()
        torch.testing.assert_close(actual, getattr(alone, attr), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
def test_vv_fire_nan_cell_velocities_with_finite_atomic_velocities(
    ar_double_sim_state: SimState,
    lj_model: ModelInterface,
    cell_filter: ts.CellFilter,
) -> None:
    """Cell NaNs reset that system's cell velocity independently of atomic NaNs."""
    ar_double_sim_state.cell *= 0.85
    ar_double_sim_state.positions *= 0.85
    state = ts.fire_init(
        ar_double_sim_state, lj_model, fire_flavor="vv_fire", cell_filter=cell_filter
    )
    state.velocities.fill_(0.01)
    state.cell_velocities.fill_(0.02)

    # A single NaN should reset the whole cell velocity for that system.
    expected = state.clone()
    expected.cell_velocities[1] = 0
    state.cell_velocities[1, 0, 0] = float("nan")

    expected = ts.fire_step(state=expected, model=lj_model)
    actual = ts.fire_step(state=state, model=lj_model)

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


@pytest.mark.parametrize(
    ("optimizer_fn", "expected_state_type"),
    [
        (ts.Optimizer.fire, ts.CellFireState),
        (ts.Optimizer.gradient_descent, ts.CellOptimState),
        (ts.Optimizer.bfgs, ts.CellBFGSState),
        (ts.Optimizer.lbfgs, ts.CellLBFGSState),
    ],
)
@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
@pytest.mark.parametrize("cell_factor", [None, 100, 75.0])
def test_cell_optimizer_init_cell_factor(
    optimizer_fn: ts.Optimizer,
    expected_state_type: type[OptimState],
    cell_filter: ts.CellFilter,
    cell_factor: float | None,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Cell optimizer inits store cell_factor, defaulting to the atoms per system."""
    init_fn, _ = ts.OPTIMIZER_REGISTRY[optimizer_fn]
    opt_state = init_fn(
        model=lj_model,
        state=ar_supercell_sim_state,
        cell_factor=cell_factor,
        cell_filter=cell_filter,
    )

    assert isinstance(opt_state, expected_state_type)
    assert opt_state.energy is not None
    assert opt_state.forces is not None
    assert opt_state.stress is not None
    if cell_factor is None:
        expected = ar_supercell_sim_state.n_atoms_per_system.to(lj_model.dtype)
    else:
        expected = torch.full(
            (opt_state.n_systems,), float(cell_factor), device=DEVICE, dtype=DTYPE
        )
    torch.testing.assert_close(opt_state.cell_factor, expected.view(-1, 1, 1))


def test_unit_cell_fire_survives_aggressive_steps(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Unit cell ASE FIRE with large steps on a strongly distorted cell stays finite."""
    perturbed_state = ar_supercell_sim_state.clone()
    perturbed_state.cell += torch.randn_like(perturbed_state.cell) * 0.5
    state = ts.fire_init(
        state=perturbed_state,
        model=lj_model,
        dt_start=1.0,
        alpha_start=0.99,
        dt_max=5.0,
        max_step=2.0,
        f_dec=0.99,
        cell_filter=ts.CellFilter.unit,
    )
    for _ in range(5):
        state = ts.fire_step(state=state, model=lj_model)
    assert torch.isfinite(state.positions).all()
    assert torch.isfinite(state.cell).all()
    assert state.volume.item() > 0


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


@pytest.mark.parametrize("cell_strain", ["hydrostatic", "constant_volume", "fixed"])
def test_unit_cell_forces_are_projected_after_deform_grad_transform(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface, cell_strain: str
) -> None:
    """Like ASE's UnitCellFilter, the unit filter projects the cell forces of a deformed
    cell, not the virial they are transformed from."""
    state = ts.fire_init(
        _perturbed(ar_supercell_sim_state),
        lj_model,
        cell_filter=ts.CellFilter.unit,
        cell_strain=cell_strain,
    )
    assert isinstance(state, CellOptimState)
    deformation = torch.tensor(
        [[1.0, 0.05, 0.0], [0.0, 1.02, 0.03], [0.04, 0.0, 0.97]],
        device=DEVICE,
        dtype=DTYPE,
    )
    state.reference_cell = deformation @ state.cell
    ts.optimizers.cell_filters._set_cell_forces(lj_model(state), state)

    cell_forces = state.cell_forces[0]
    if cell_strain == "fixed":
        assert not cell_forces.any()
        return
    assert cell_forces.abs().max() > 1e-5
    isotropic = cell_forces.diagonal().mean() * torch.eye(3, device=DEVICE, dtype=DTYPE)
    # exact up to round-off of the 1e-3 eV/A cell forces
    expected = isotropic if cell_strain == "hydrostatic" else cell_forces * 0
    projected = cell_forces if cell_strain == "hydrostatic" else isotropic
    torch.testing.assert_close(projected, expected, rtol=0, atol=1e-17)


@pytest.mark.parametrize("optimizer", list(OPTIMIZERS))
def test_batch_mixes_cell_filter_settings(
    ar_supercell_sim_state: SimState,
    si_sim_state: SimState,
    lj_model: ModelInterface,
    optimizer: str,
) -> None:
    """Mixed cell settings survive batching, slicing and reinitialization."""
    init_fn, init_kwargs, step_fn = OPTIMIZERS[optimizer]
    systems = [_perturbed(ar_supercell_sim_state), _perturbed(si_sim_state)]
    start = ts.concatenate_states(systems)
    per_system: dict[str, list[Any]] = {
        "cell_filter": ["unit", ts.CellFilter.frechet],
        "cell_strain": ["constant_volume", ts.CellStrain.hydrostatic],
        "external_pressure": [0.0, 0.01],
        "cell_factor": [20.0, 5.0],
    }
    batch_kwargs: dict[str, Any] = {
        name: per_system[name] for name in ("cell_filter", "cell_strain")
    }
    for name in ("external_pressure", "cell_factor"):
        batch_kwargs[name] = torch.tensor(per_system[name], device=DEVICE, dtype=DTYPE)

    singles = [
        init_fn(
            system.clone(),
            lj_model,
            **init_kwargs,
            **{name: values[system_idx] for name, values in per_system.items()},
        )
        for system_idx, system in enumerate(systems)
    ]
    with patch.object(lj_model, "forward", wraps=lj_model.forward) as forward:
        batched = init_fn(start.clone(), lj_model, **init_kwargs, **batch_kwargs)
    assert forward.call_count == 1
    assert batched.cell_filter.tolist() == [ts.CellFilter.unit, ts.CellFilter.frechet]
    for name, replacement in (
        ("cell_filter", ts.CellFilter.frechet),
        ("cell_factor", 10.0),
        ("cell_strain", ts.CellStrain.fixed),
        ("pressure", 0.02),
    ):
        original = getattr(batched, name)
        with pytest.raises(ValueError, match=f"Changing {name}.*to the init instead"):
            setattr(batched, name, replacement)
        assert getattr(batched, name) is original
    # reinitializing from the exported settings with a new pressure matches an
    # explicit init, also for a reordered single system
    new_pressure = torch.tensor([0.02, -0.01], device=DEVICE, dtype=DTYPE)
    explicit = init_fn(
        start.clone(),
        lj_model,
        **init_kwargs,
        **batch_kwargs | {"external_pressure": new_pressure},
    )
    reinitialized = init_fn(
        ts.SimState.from_state(batched),
        lj_model,
        **init_kwargs,
        **batched.cell_filter_kwargs() | {"external_pressure": new_pressure},
    )
    second = init_fn(
        systems[1].clone(), lj_model, **init_kwargs, **batched[1].cell_filter_kwargs()
    )

    # NaN marks unset FIRE velocities and dynamic L-BFGS alpha.
    for actual, expected in ((reinitialized, explicit), (second, singles[1])):
        _assert_same_state(actual, expected)
    batched.cell_factor.requires_grad_()
    ts.state.detach_state_graph(batched)
    assert not batched.cell_factor.requires_grad
    concatenated = ts.concatenate_states([single.clone() for single in singles])

    for _ in range(5):
        singles = [step_fn(single, lj_model) for single in singles]
        batched = step_fn(batched, lj_model)
        concatenated = step_fn(concatenated, lj_model)
    assert (batched.positions - start.positions).abs().max() > 1e-4
    # every cell moves, by 3e-6 A for vv_fire, whose cell DOFs carry the system mass
    assert (batched.cell - start.cell).abs().amax(dim=(1, 2)).min() > 1e-6
    # BFGS's batched eigh differs from the single-system one by round-off, measured
    # at 1e-13 A after 12 steps. The other optimizers agree exactly.
    for attr in ("positions", "cell", "cell_positions"):
        expected = torch.cat([getattr(single, attr) for single in singles])
        for state in (batched, concatenated):
            torch.testing.assert_close(getattr(state, attr), expected, rtol=0, atol=1e-12)

    for option in (*ts.CellFilter, *ts.CellStrain):  # print as names, all truthy
        assert option
        assert str(option) == f"{option}" == option.name
    for bogus in ("bogus", "Frechet"):  # exact member names
        with pytest.raises(ValueError, match=r"must be one of \['unit', 'frechet'\]"):
            init_fn(systems[0], lj_model, cell_filter=bogus)
    with pytest.raises(ValueError, match="cell_filter must have 1 values, got 2"):
        init_fn(systems[0], lj_model, cell_filter=per_system["cell_filter"])
    # a state without Frechet systems takes a frechet_method too, as a batch of a mixed
    # autobatched run does, and concatenates with the default
    unit_only = init_fn(
        systems[0], lj_model, **init_kwargs, cell_filter="unit", frechet_method="SPS"
    )
    assert unit_only.frechet_method == singles[1].frechet_method == "SPS"
    ts.concatenate_states([unit_only, singles[1]])
    with pytest.raises(ValueError, match="frechet_method must be 'SPS' or 'BE'"):
        init_fn(
            systems[1], lj_model, cell_filter="frechet", frechet_method="blockEnlarge"
        )
    other_method = init_fn(  # differs from singles[1] only in frechet_method
        systems[1], lj_model, **init_kwargs, cell_filter="frechet", frechet_method="BE"
    )
    with pytest.raises(ValueError, match="states with different frechet_method"):
        ts.concatenate_states([singles[1], other_method])


@pytest.mark.parametrize("cell_filter", list(ts.CellFilter))
def test_lbfgs_cell_history_takes_each_gradient_at_its_own_deform_grad(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface, cell_filter: ts.CellFilter
) -> None:
    """Like ASE's forces0, the gradient before a cell step uses the cell before it."""
    state = ts.lbfgs_init(
        _perturbed(ar_supercell_sim_state), lj_model, cell_filter=cell_filter
    )
    for _ in range(2):  # the second step starts from a deformed cell
        assert isinstance(state, CellLBFGSState)
        old_gradient = -state.deform_grad_forces()
        old_cell_gradient = -state.cell_forces[0]
        old_cell = state.cell.clone()
        state = ts.lbfgs_step(state, lj_model)
        assert isinstance(state, CellLBFGSState)
        assert not torch.allclose(state.cell, old_cell)
        # one subtraction of 1e-2 eV/A gradients, atom rows then cell rows
        torch.testing.assert_close(
            state.y_history[0, -1],
            torch.cat(
                [
                    -state.deform_grad_forces() - old_gradient,
                    -state.cell_forces[0] - old_cell_gradient,
                ]
            ),
            rtol=0,
            atol=1e-16,
        )


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
@pytest.mark.parametrize(
    "param", ["dt_max", "n_min", "f_inc", "f_dec", "alpha_start", "f_alpha", "max_step"]
)
def test_fire_settings_take_one_value_per_group(
    ar_double_sim_state: SimState,
    lj_model: ModelInterface,
    fire_flavor: FireFlavor,
    param: str,
) -> None:
    """Settings of shape (n_groups, 1) act like (n_groups,) ones and don't broadcast
    dt and alpha to (n_groups, n_groups); other sizes raise."""
    values = torch.tensor([2.0, 3.0] if param == "n_min" else [0.3, 0.6], dtype=DTYPE)

    def relax(value: torch.Tensor) -> FireState:
        state = ts.fire_init(
            _perturbed(ar_double_sim_state),
            lj_model,
            fire_flavor=fire_flavor,
            cell_filter=ts.CellFilter.unit,
            **{param: value},
        )
        for _ in range(8):
            state = ts.fire_step(state, lj_model)
        return state

    flat, column = relax(values), relax(values.view(2, 1))
    assert column.dt.shape == column.alpha.shape == column.n_pos.shape == (2,)
    assert_same(column.positions, flat.positions)
    assert_same(column.dt, flat.dt)
    with pytest.raises(
        ValueError, match=rf"{param} must have 2 values.*got shape \(3,\)"
    ):
        relax(torch.ones(3, dtype=DTYPE))


@pytest.mark.parametrize("optimizer", list(ts.Optimizer))
def test_frechet_clamps_extreme_deformation(
    optimizer: ts.Optimizer,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Frechet cell steps warn at the caller, clamp extreme log-space deformation (far
    beyond MAX_LOG_DEFORM = 2) and keep positions and cell finite."""
    init_fn, step_fn = ts.OPTIMIZER_REGISTRY[optimizer]
    state = init_fn(
        state=ar_supercell_sim_state, model=lj_model, cell_filter=ts.CellFilter.frechet
    )
    # log-space deformation cell_positions / cell_factor = 10 on the diagonal
    eye = torch.eye(3, device=DEVICE, dtype=DTYPE)
    state.cell_positions = state.cell_positions + 10.0 * state.cell_factor * eye
    log_deform_before = (state.cell_positions / state.cell_factor).abs().max().item()
    assert log_deform_before > 5.0, f"{log_deform_before=}"

    with pytest.warns(UserWarning, match="Clamping log-space") as record:
        state = step_fn(state=state, model=lj_model)
    assert {warning.filename for warning in record} == {__file__}

    log_deform_after = (state.cell_positions / state.cell_factor).abs().max().item()
    assert log_deform_after <= 2.5, f"{log_deform_after=}"
    assert torch.isfinite(state.positions).all()
    assert torch.isfinite(state.cell).all()


@pytest.mark.parametrize("cell_filter", [None, ts.CellFilter.unit, ts.CellFilter.frechet])
def test_optimizer_batch_consistency(
    cell_filter: ts.CellFilter | None,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Batched FIRE relaxes two identical systems like a single one."""
    perturbed = _perturbed(ar_supercell_sim_state)
    if cell_filter is not None:
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        noise = torch.randn(perturbed.cell.shape, device=DEVICE, generator=generator)
        perturbed.cell = perturbed.cell + 0.01 * noise

    def relax(state: SimState) -> OptimState:
        opt_state = ts.fire_init(
            state, lj_model, dt_start=0.1, dt_max=0.3, cell_filter=cell_filter
        )
        return _relax(opt_state, lambda st: ts.fire_step(state=st, model=lj_model))[0]

    single = relax(perturbed)
    multi = ts.concatenate_states([perturbed, perturbed.clone()])
    batched = relax(multi)

    torch.testing.assert_close(batched.energy, single.energy.expand(2), rtol=0, atol=1e-4)
    n_atoms = perturbed.n_atoms
    for atoms in (slice(None, n_atoms), slice(n_atoms, None)):
        assert not torch.allclose(
            batched.positions[atoms], multi.positions[atoms], atol=1e-5
        )
    if cell_filter is not None:
        assert not torch.allclose(batched.cell, multi.cell, atol=1e-5)


def test_fire_fixed_cell_unit_cell_consistency(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """A unit cell FIRE relaxation at fixed cell shape and volume matches a position-only
    FIRE relaxation."""
    perturbed = _perturbed(ar_supercell_sim_state)
    energies = []
    unit_cell_kwargs: dict[str, Any] = {
        "cell_filter": ts.CellFilter.unit,
        "cell_strain": ts.CellStrain.fixed,
    }
    for cell_kwargs in (unit_cell_kwargs, {}):
        state = ts.fire_init(perturbed, lj_model, dt_start=0.1, dt_max=0.3, **cell_kwargs)
        state, _ = _relax(state, lambda st: ts.fire_step(state=st, model=lj_model))
        energies.append(state.energy.item())
    assert abs(energies[0] - energies[1]) < 1e-4, f"{energies=}"


# GitHub Issue https://github.com/TorchSim/torch-sim/issues/389
@pytest.mark.parametrize(
    ("optimizer", "cell_filter"),
    [
        ("ase_fire", None),
        ("gradient_descent", None),
        ("ase_fire", ts.CellFilter.unit),
        ("gradient_descent", ts.CellFilter.frechet),
        ("bfgs", None),
        ("lbfgs", None),
        ("bfgs", ts.CellFilter.unit),
        ("lbfgs", ts.CellFilter.frechet),
    ],
)
def test_optimizer_preserves_charge_spin(
    optimizer: str,
    cell_filter: ts.CellFilter | None,
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
) -> None:
    """Optimizers preserve charge and spin through initialization and steps."""
    sim_state = _perturbed(ar_supercell_sim_state)
    charge, spin = (
        torch.tensor([value], device=DEVICE, dtype=DTYPE) for value in (5.0, 6.0)
    )
    sim_state.store_model_extras({"charge": charge.clone(), "spin": spin.clone()})

    init_fn, init_kwargs, step_fn = OPTIMIZERS[optimizer]
    opt_state = init_fn(sim_state, lj_model, cell_filter=cell_filter, **init_kwargs)
    for n_steps in range(4):
        assert torch.allclose(opt_state.charge, charge), f"{n_steps=}"
        assert torch.allclose(opt_state.spin, spin), f"{n_steps=}"
        if n_steps < 3:
            opt_state = step_fn(state=opt_state, model=lj_model)


@pytest.mark.parametrize("cell_filter", list(ts.CellFilter))
def test_gradient_descent_cell_step_scales_atoms(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface, cell_filter: ts.CellFilter
) -> None:
    """A strained perfect crystal relaxes its cell with the atoms staying on their
    lattice sites, where they feel no forces."""
    strained = ar_supercell_sim_state.clone()
    strained.cell, strained.positions = strained.cell * 1.05, strained.positions * 1.05
    state = ts.gradient_descent_init(
        strained, lj_model, cell_lr=0.1, cell_filter=cell_filter
    )
    frac_positions = torch.linalg.solve(state.cell[0], state.positions.T)
    for _ in range(5):
        state = ts.gradient_descent_step(state, lj_model)

    assert state.volume.item() < 0.999 * strained.volume.item()
    # forces cancel to round-off, kept Cartesian positions gave 2e-4 eV/A
    assert state.forces.abs().max() < 1e-13
    torch.testing.assert_close(
        torch.linalg.solve(state.cell[0], state.positions.T),
        frac_positions,
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.parametrize("max_history", [0, 2])
def test_lbfgs_history_is_capped(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    max_history: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L-BFGS keeps the last max_history (s, y) pairs, none gives steepest descent."""
    alpha = 70.0
    sim_state = _perturbed(ar_supercell_sim_state)
    # A model may return the same output buffer on every call.
    force_buffer = torch.empty_like(sim_state.positions)
    forward = lj_model.forward

    def reuse_forces(state: SimState) -> dict[str, torch.Tensor]:
        output = forward(state)
        output["forces"] = force_buffer.copy_(output["forces"])
        return output

    monkeypatch.setattr(lj_model, "forward", reuse_forces)
    state = ts.lbfgs_init(
        sim_state, lj_model, alpha=alpha, max_history=max_history, max_step=1.0
    )
    for n_steps in range(1, 5):
        positions, forces = state.positions.clone(), state.forces.clone()
        state = ts.lbfgs_step(state, lj_model)
        n_pairs = min(n_steps, max_history)
        assert state.s_history.shape[1] == state.y_history.shape[1] == n_pairs
        if max_history == 0:
            torch.testing.assert_close(state.positions, positions + forces / alpha)
        else:  # the newest pair comes last
            torch.testing.assert_close(
                state.s_history[0, -1], state.positions - positions
            )
            assert torch.equal(state.y_history[0, -1], forces - state.forces)
    with pytest.raises(
        ValueError, match=r"max_step must have 1 values.*got shape \(2,\)"
    ):
        ts.lbfgs_init(sim_state, lj_model, max_step=torch.ones(2, dtype=DTYPE))


def test_lbfgs_dynamic_h0_is_a_nan_alpha_not_a_small_alpha(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """Only a NaN alpha rescales H0 dynamically, any positive alpha fixes it at
    1/alpha, and systems of either kind batch together."""
    sim_state = _perturbed(ar_supercell_sim_state)
    dynamic = ts.lbfgs_init(sim_state, lj_model)
    assert dynamic.alpha.isnan().tolist() == [True]
    # alpha below 1e-6 used to count as dynamic: a first step along the forces, here
    # of 0.18 A. As a fixed H0 = 1e7 A^2/eV, the step runs into the 0.2 A max_step cap.
    soft = ts.lbfgs_init(sim_state, lj_model, alpha=1e-7)
    assert soft.alpha.isnan().tolist() == [False]
    for bad_alpha in (0.0, math.inf):  # an infinite alpha would never move
        with pytest.raises(ValueError, match="alpha must be positive and finite"):
            ts.lbfgs_init(sim_state, lj_model, alpha=bad_alpha)
    two = ts.concatenate_states([sim_state, sim_state.clone()])
    with pytest.raises(ValueError, match="alpha must be positive and finite"):
        ts.lbfgs_init(two, lj_model, alpha=torch.tensor([70.0, -1.0], dtype=DTYPE))

    singles = [dynamic, soft]
    batched = ts.concatenate_states([single.clone() for single in singles])
    for n_steps in range(3):
        singles = [ts.lbfgs_step(single, lj_model) for single in singles]
        batched = ts.lbfgs_step(batched, lj_model)
        if n_steps == 0:
            dynamic_step, soft_step = (
                (single.positions - sim_state.positions).norm(dim=1).max().item()
                for single in singles
            )
            assert dynamic_step < 0.19
            assert soft_step == pytest.approx(0.2, rel=1e-12)
    positions = torch.cat([single.positions for single in singles])
    assert_same(batched.positions, positions)


def test_lbfgs_history_gets_resynced_cell_displacement(lj_model: ModelInterface) -> None:
    """The cell rows of an L-BFGS (s, y) pair hold the displacement constraints leave."""
    atoms = bulk("Ti", "hcp", a=2.95, c=4.68).repeat([2, 2, 2])
    state = ts.io.atoms_to_state(atoms, lj_model.device, lj_model.dtype)
    constraint = FixSymmetry.from_state(state, symprec=0.01)
    state.constraints = [constraint]
    state.cell = state.cell * 0.95
    state.positions = state.positions * 0.95

    opt_state = ts.lbfgs_init(state, lj_model, cell_filter=ts.CellFilter.frechet)
    assert isinstance(opt_state, CellLBFGSState)

    cell_pos_before = opt_state.cell_positions.clone()
    opt_state = ts.lbfgs_step(state=opt_state, model=lj_model)
    assert isinstance(opt_state, CellLBFGSState)

    # measured from the start-of-step cell positions to the resynced ones, which is
    # non-zero on this compressed structure
    cell_displacement = opt_state.cell_positions - cell_pos_before
    assert cell_displacement.abs().max() > 1e-6
    assert torch.equal(opt_state.s_history[:, -1, state.n_atoms :], cell_displacement)


@pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
@pytest.mark.parametrize("force_criterion", [False, True])
def test_cell_optimization_is_independent_of_cell_handedness(
    ar_supercell_sim_state: SimState,
    lj_model: ModelInterface,
    cell_filter: ts.CellFilter,
    *,
    force_criterion: bool,
) -> None:
    """A left-handed description of a crystal relaxes exactly like the right-handed.

    The cell filters turn the stress into cell forces through the cell volume, which
    must be |det(cell)|: a signed volume flips the cell forces, so the cell relaxes
    the wrong way. A force criterion only sees their norm, so a left-handed cell would
    still be reported as converged. The atomic forces vanish by symmetry throughout, so
    the force criterion must include the cell forces by default.
    """
    strained = ar_supercell_sim_state.clone()
    strained.cell = strained.cell * 1.05
    strained.positions = strained.positions * 1.05
    initial_volume = strained.volume.clone()
    convergence_fn = (
        ts.generate_force_convergence_fn(force_tol=1e-3)
        if force_criterion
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
            cell_filter=cell_filter,
            max_steps=1000,
        )
        if convergence_fn is not None:
            assert convergence_fn(final[name]).all()
            assert (final[name].cell_forces.norm(dim=2) < 1e-3).all()

    # The cell forces come from the (Cartesian) stress and the physical volume, so they
    # must not depend on the handedness, and for a stretched crystal they point inward.
    torch.testing.assert_close(initial_cell_forces["left"], initial_cell_forces["right"])
    assert (torch.diagonal(initial_cell_forces["right"], dim1=-2, dim2=-1) < 0).all()

    # The strained Ar crystal is under tension, so the volume must shrink.
    assert (final["right"].volume < initial_volume).all()
    torch.testing.assert_close(final["left"].volume, final["right"].volume)
    torch.testing.assert_close(final["left"].energy, final["right"].energy)
    torch.testing.assert_close(final["left"].positions, final["right"].positions)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("optimizer", list(OPTIMIZERS))
def test_fixed_cells_in_a_mixed_batch(optimizer: str, dtype: torch.dtype) -> None:
    """Fixed skew and absent cells stay fixed alongside a relaxing crystal, exactly,
    also in float32, where the fixed cells drifted by up to 1e-5 A when recomputed."""
    lj_model = LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        cutoff=2.5 * 3.405,
        dtype=dtype,
        compute_stress=True,
        device=DEVICE,
    )
    crystal = bulk("Ar", "fcc", a=5.0, cubic=True)
    molecule = Atoms("Ar2", positions=[[0, 0, 0], [3.6, 0, 0]])
    state = ts.io.atoms_to_state([crystal, molecule, crystal], DEVICE, dtype)
    # float32 round-off, as in BFGS's differently sized eigensolve
    atol = 1e-12 if dtype == torch.float64 else 1e-4
    state.cell[0, 0, 1] = 0.3
    state.cell[0, 1, 0] = 0.4
    init_fn, settings, step_fn = OPTIMIZERS[optimizer]
    batched = init_fn(
        state,
        lj_model,
        **settings,
        cell_filter=["unit", "frechet", "unit"],
        cell_strain=["fixed", "fixed", "full"],
    )
    single = init_fn(state[1], lj_model, **settings)
    for _ in range(3):
        step_fn(batched, lj_model)
        step_fn(single, lj_model)
    assert torch.equal(batched.cell[:2], state.cell[:2])
    assert not torch.equal(batched.cell[2], state.cell[2])
    # The extra cell DOFs change the size of the BFGS eigensolve.
    torch.testing.assert_close(batched[1].positions, single.positions, rtol=0, atol=atol)
    # a fixed crystal's atoms still follow a rescaled cell (0.26 A off when its
    # transform was the identity), up to the solve's 3e-17 A round-off near the origin
    before = batched.positions.clone()
    batched.set_cell(batched.cell * 1.1, scale_atoms=True)
    crystal_atoms = batched.system_idx == 0
    torch.testing.assert_close(
        batched.positions[crystal_atoms],
        before[crystal_atoms] * 1.1,
        rtol=1e-14 if dtype == torch.float64 else 1e-6,
        atol=1e-15 if dtype == torch.float64 else 1e-6,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_frechet_cell_forces_adjoint(dtype: torch.dtype) -> None:
    """The adjoint contraction agrees with all nine derivatives, for both methods."""
    log_deform = torch.randn(4, 3, 3, dtype=dtype) * 0.1
    log_deform[0].zero_()
    log_deform[-1].diagonal().copy_(torch.tensor([2.0, -2.0, 0.0]))
    gradient = torch.randn_like(log_deform)
    expected = torch.empty_like(gradient)
    for idx, direction in enumerate(torch.eye(9, dtype=dtype).view(9, 3, 3)):
        _, deriv = ts.math.expm_frechet(log_deform, direction.expand_as(log_deform))
        expected.flatten(1)[:, idx] = (deriv * gradient).sum((1, 2))
    # Two 3x3 solves and nine terms in the contraction; allow 32 eps at unit scale.
    tolerance = 32 * torch.finfo(dtype).eps
    for method in ("SPS", "BE"):
        torch.testing.assert_close(
            _frechet_cell_forces(log_deform, gradient, method),
            expected,
            rtol=tolerance,
            atol=tolerance,
        )


def test_lbfgs_alpha_mixes_dynamic_and_fixed_h0_through_init(
    ar_supercell_sim_state: SimState, lj_model: ModelInterface
) -> None:
    """A NaN entry of alpha makes that system's H0 dynamic, in a batch as alone."""
    sim_state = _perturbed(ar_supercell_sim_state)
    both = ts.concatenate_states([sim_state, sim_state.clone()])
    alpha = torch.tensor([torch.nan, 70.0], dtype=DTYPE, requires_grad=True)
    mixed = ts.lbfgs_init(both, lj_model, alpha=alpha)
    assert mixed.alpha.isnan().tolist() == [True, False]
    singles = [
        ts.lbfgs_init(sim_state, lj_model),
        ts.lbfgs_init(sim_state, lj_model, alpha=70.0),
    ]
    for _ in range(3):
        mixed = ts.lbfgs_step(mixed, lj_model)
        singles = [ts.lbfgs_step(single, lj_model) for single in singles]
    positions = torch.cat([single.positions for single in singles])
    # the two kinds take different steps, so the mix isn't trivially one of them
    assert (singles[0].positions - singles[1].positions).abs().max() > 1e-3
    assert_same(mixed.positions, positions)
    gradient = torch.autograd.grad(mixed.positions.sum(), alpha)[0]
    assert gradient[0] == 0
    assert gradient[1].isfinite()
