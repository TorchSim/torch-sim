from collections.abc import Callable
from typing import Any, get_args

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DTYPE
from torch_sim.constraints import (
    Constraint,
    FixAtoms,
    FixCom,
    FixSymmetry,
    count_degrees_of_freedom,
    merge_constraints,
    validate_constraints,
)
from torch_sim.integrators.md import initialize_momenta
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.optimizers import FireFlavor
from torch_sim.transforms import get_centers_of_mass
from torch_sim.units import MetalUnits


KT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
DT = torch.tensor(0.001, dtype=DTYPE)


def _run_quasi_newton(
    state: ts.BFGSState | ts.LBFGSState, model: ModelInterface, max_steps: int = 500
) -> ts.SimState:
    """Run BFGS/LBFGS until energy change converges or max steps reached."""
    energies = [1000, state.energy.item()]
    for _ in range(max_steps):
        if abs(energies[-2] - energies[-1]) <= 1e-6:
            break
        if isinstance(state, ts.BFGSState):
            state = ts.bfgs_step(state=state, model=model)
        else:
            state = ts.lbfgs_step(state=state, model=model)
        energies.append(state.energy.item())
    return state


def test_fix_com(
    ar_supercell_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test adjustment of positions and momenta with FixCom constraint."""
    ar_supercell_sim_state.constraints = [FixCom([0])]
    initial_positions = ar_supercell_sim_state.positions.clone()
    ar_supercell_sim_state.set_constrained_positions(initial_positions + 0.5)
    assert torch.allclose(ar_supercell_sim_state.positions, initial_positions, atol=1e-8)

    ar_supercell_md_state = ts.nve_init(
        state=ar_supercell_sim_state,
        model=lj_model,
        kT=torch.tensor(10.0, dtype=DTYPE),
    )
    ar_supercell_md_state.set_constrained_momenta(
        torch.randn_like(ar_supercell_md_state.momenta) * 0.1
    )
    assert torch.allclose(
        ar_supercell_md_state.momenta.mean(dim=0),
        torch.zeros(3, dtype=DTYPE),
        atol=1e-8,
    )


def test_fix_atoms(
    ar_supercell_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test adjustment of positions and momenta with FixAtoms constraint."""
    indices_to_fix = torch.tensor([0, 5, 10], dtype=torch.long)
    ar_supercell_sim_state.constraints = [FixAtoms(atom_idx=indices_to_fix)]
    initial_positions = ar_supercell_sim_state.positions.clone()
    displacement = 0.5
    ar_supercell_sim_state.set_constrained_positions(initial_positions + displacement)
    assert torch.allclose(
        ar_supercell_sim_state.positions[indices_to_fix],
        initial_positions[indices_to_fix],
        atol=1e-8,
    )
    # Check that other positions have changed
    unfixed_indices = torch.tensor(
        [i for i in range(ar_supercell_sim_state.n_atoms) if i not in indices_to_fix],
        dtype=torch.long,
    )
    assert not torch.allclose(
        ar_supercell_sim_state.positions[unfixed_indices],
        initial_positions[unfixed_indices],
        atol=1e-8,
    )

    ar_supercell_md_state = ts.nve_init(
        state=ar_supercell_sim_state,
        model=lj_model,
        kT=torch.tensor(10.0, dtype=DTYPE),
    )
    ar_supercell_md_state.set_constrained_momenta(
        torch.randn_like(ar_supercell_md_state.momenta) * 0.1
    )
    assert torch.allclose(
        ar_supercell_md_state.momenta[indices_to_fix],
        torch.zeros_like(ar_supercell_md_state.momenta[indices_to_fix]),
        atol=1e-8,
    )


def test_fix_com_nvt_langevin(
    cu_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test FixCom constraint in NVT Langevin dynamics."""
    n_steps = 1000
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300, dtype=DTYPE) * MetalUnits.temperature

    dofs_before = cu_sim_state.get_number_of_degrees_of_freedom()
    cu_sim_state.constraints = [FixCom([0])]
    assert torch.allclose(
        cu_sim_state.get_number_of_degrees_of_freedom(), dofs_before - 3
    )

    state = ts.nvt_langevin_init(state=cu_sim_state, model=lj_model, kT=kT)
    positions = []
    system_masses = torch.zeros((state.n_systems, 1), dtype=DTYPE).scatter_add_(
        0,
        state.system_idx.unsqueeze(-1).expand(-1, 1),
        state.masses.unsqueeze(-1),
    )
    temperatures = []
    for _step in range(n_steps):
        state = ts.nvt_langevin_step(model=lj_model, state=state, dt=dt, kT=kT)
        positions.append(state.positions.clone())
        temp = ts.calc_kT(
            masses=state.masses,
            momenta=state.momenta,
            system_idx=state.system_idx,
            dof_per_system=state.get_number_of_degrees_of_freedom(),
        )
        temperatures.append(temp / MetalUnits.temperature)
    temperatures = torch.stack(temperatures)

    traj_positions = torch.stack(positions)

    system_idx = state.system_idx
    assert system_idx is not None
    coms = torch.zeros((n_steps, state.n_systems, 3), dtype=DTYPE).scatter_add_(
        1,
        system_idx[None, :, None].expand(n_steps, -1, 3),
        state.masses.unsqueeze(-1) * traj_positions,
    )
    coms /= system_masses
    coms_drift = coms - coms[0]
    assert torch.allclose(coms_drift, torch.zeros_like(coms_drift), atol=1e-6)
    assert (torch.mean(temperatures[len(temperatures) // 2 :]) - 300) / 300 < 0.30


def test_fix_atoms_nvt_langevin(
    cu_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test FixAtoms constraint in NVT Langevin dynamics."""
    n_steps = 1000
    dt = torch.tensor(0.001, dtype=DTYPE)
    kT = torch.tensor(300, dtype=DTYPE) * MetalUnits.temperature

    dofs_before = cu_sim_state.get_number_of_degrees_of_freedom()
    cu_sim_state.constraints = [FixAtoms(atom_idx=torch.tensor([0, 1], dtype=torch.long))]
    assert torch.allclose(
        cu_sim_state.get_number_of_degrees_of_freedom(), dofs_before - torch.tensor([6])
    )
    state = ts.nvt_langevin_init(state=cu_sim_state, model=lj_model, kT=kT)
    positions = []
    temperatures = []
    for _step in range(n_steps):
        state = ts.nvt_langevin_step(model=lj_model, state=state, dt=dt, kT=kT)
        positions.append(state.positions.clone())
        temp = ts.calc_kT(
            masses=state.masses,
            momenta=state.momenta,
            system_idx=state.system_idx,
            dof_per_system=state.get_number_of_degrees_of_freedom(),
        )
        temperatures.append(temp / MetalUnits.temperature)
    temperatures = torch.stack(temperatures)
    traj_positions = torch.stack(positions)

    diff_positions = traj_positions - traj_positions[0]
    assert torch.max(diff_positions[:, :2]) < 1e-8
    assert torch.max(diff_positions[:, 2:]) > 1e-3
    assert (torch.mean(temperatures[len(temperatures) // 2 :]) - 300) / 300 < 0.30


@pytest.mark.filterwarnings("ignore:Using FixCom together with other constraints")
def test_state_manipulation_with_constraints(ar_double_sim_state: ts.SimState) -> None:
    """Test that constraints are properly propagated during state manipulation."""
    # Set up constraints on the original state
    ar_double_sim_state.constraints = [
        FixAtoms(atom_idx=torch.tensor([0, 1])),  # Only applied to first system
        FixCom([0, 1]),
    ]

    # Extract individual systems from the double system state
    first_system = ar_double_sim_state[0]  # FixAtoms + FixCom
    second_system = ar_double_sim_state[1]  # FixCom only
    concatenated_state = ts.concatenate_states(
        [first_system, first_system, second_system]
    )

    # Verify constraint propagation to subsystems
    assert len(first_system.constraints) == 2
    assert len(second_system.constraints) == 1
    assert len(concatenated_state.constraints) == 2

    # Verify FixAtoms constraint indices are correctly mapped
    assert isinstance(first_system.constraints[0], FixAtoms)
    assert torch.all(first_system.constraints[0].atom_idx == torch.tensor([0, 1]))
    assert isinstance(concatenated_state.constraints[0], FixAtoms)
    assert torch.all(
        concatenated_state.constraints[0].atom_idx == torch.tensor([0, 1, 32, 33])
    )

    # Verify FixCom constraint system masks
    assert isinstance(concatenated_state.constraints[1], FixCom)
    assert torch.all(
        concatenated_state.constraints[1].system_idx == torch.tensor([0, 1, 2])
    )

    # Test constraint propagation after splitting concatenated state
    split_systems = concatenated_state.split()
    assert len(split_systems[0].constraints) == 2
    assert isinstance(split_systems[0].constraints[0], FixAtoms)
    assert torch.all(split_systems[0].constraints[0].atom_idx == torch.tensor([0, 1]))
    assert isinstance(split_systems[1].constraints[0], FixAtoms)
    assert torch.all(split_systems[1].constraints[0].atom_idx == torch.tensor([0, 1]))
    assert len(split_systems[2].constraints) == 1

    # Test constraint manipulation with different configurations
    ar_double_sim_state.constraints = []
    ar_double_sim_state.constraints = [FixCom([0, 1])]
    isolated_system = ar_double_sim_state[0]
    assert isinstance(isolated_system.constraints[0], FixCom)
    assert torch.all(
        isolated_system.constraints[0].system_idx == torch.tensor([0], dtype=torch.long)
    )

    # Test concatenation with mixed constraint states
    isolated_system.constraints = []
    mixed_concatenated_state = ts.concatenate_states(
        [isolated_system, ar_double_sim_state, isolated_system]
    )
    assert isinstance(mixed_concatenated_state.constraints[0], FixCom)
    assert torch.all(
        mixed_concatenated_state.constraints[0].system_idx == torch.tensor([1, 2])
    )


def test_fix_com_gradient_descent_optimization(
    ar_supercell_sim_state: ts.SimState, lj_model: ModelInterface
) -> None:
    """Test FixCom constraint in Gradient Descent optimization."""
    # Add some random displacement to positions
    perturbed_positions = (
        ar_supercell_sim_state.positions
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    ar_supercell_sim_state.positions = perturbed_positions
    initial_state = ar_supercell_sim_state
    ar_supercell_sim_state.constraints = [FixCom([0])]

    initial_coms = get_centers_of_mass(
        positions=initial_state.positions,
        masses=initial_state.masses,
        system_idx=initial_state.system_idx,
        n_systems=initial_state.n_systems,
    )

    # Initialize Gradient Descent optimizer
    state = ts.gradient_descent_init(state=ar_supercell_sim_state, model=lj_model)

    # Run optimization for a few steps
    energies = [1000, state.energy.item()]
    while abs(energies[-2] - energies[-1]) > 1e-6:
        state = ts.gradient_descent_step(state=state, model=lj_model, pos_lr=0.01)
        energies.append(state.energy.item())

    final_coms = get_centers_of_mass(
        positions=state.positions,
        masses=state.masses,
        system_idx=state.system_idx,
        n_systems=initial_state.n_systems,
    )

    assert torch.allclose(final_coms, initial_coms, atol=1e-4)
    assert not torch.allclose(state.positions, initial_state.positions)


def test_fix_atoms_gradient_descent_optimization(
    ar_supercell_sim_state: ts.SimState, lj_model: ModelInterface
) -> None:
    """Test FixAtoms constraint in Gradient Descent optimization."""
    # Add some random displacement to positions
    perturbed_positions = (
        ar_supercell_sim_state.positions
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    ar_supercell_sim_state.positions = perturbed_positions
    initial_state = ar_supercell_sim_state
    initial_state.constraints = [FixAtoms(atom_idx=[0])]
    initial_position = initial_state.positions[0].clone()

    # Initialize Gradient Descent optimizer
    state = ts.gradient_descent_init(state=ar_supercell_sim_state, model=lj_model)

    # Run optimization for a few steps
    energies = [1000, state.energy.item()]
    while abs(energies[-2] - energies[-1]) > 1e-6:
        state = ts.gradient_descent_step(state=state, model=lj_model, pos_lr=0.01)
        energies.append(state.energy.item())

    final_position = state.positions[0]

    assert torch.allclose(final_position, initial_position, atol=1e-5)
    assert not torch.allclose(state.positions, initial_state.positions)


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
def test_test_atoms_fire_optimization(
    ar_supercell_sim_state: ts.SimState,
    lj_model: ModelInterface,
    fire_flavor: FireFlavor,
) -> None:
    """Test FixAtoms constraint in FIRE optimization."""
    # Add some random displacement to positions
    # Create a fresh copy for each test run to avoid interference

    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    current_sim_state = ts.SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=ar_supercell_sim_state.cell.clone(),
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )
    indices = torch.tensor([0, 2], dtype=torch.long)
    current_sim_state.constraints = [FixAtoms(atom_idx=indices)]

    # Initialize FIRE optimizer
    state = ts.fire_init(current_sim_state, lj_model, dt_start=0.1)
    initial_position = state.positions[indices].clone()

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

    final_position = state.positions[indices]

    assert torch.allclose(final_position, initial_position, atol=1e-5)


@pytest.mark.parametrize("fire_flavor", get_args(FireFlavor))
def test_fix_com_fire_optimization(
    ar_supercell_sim_state: ts.SimState,
    lj_model: ModelInterface,
    fire_flavor: FireFlavor,
) -> None:
    """Test FixCom constraint in FIRE optimization."""
    # Add some random displacement to positions
    # Create a fresh copy for each test run to avoid interference

    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    current_sim_state = ts.SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=ar_supercell_sim_state.cell.clone(),
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )
    current_sim_state.constraints = [FixCom([0])]

    # Initialize FIRE optimizer
    state = ts.fire_init(current_sim_state, lj_model, dt_start=0.1)
    initial_com = get_centers_of_mass(
        positions=state.positions,
        masses=state.masses,
        system_idx=state.system_idx,
        n_systems=state.n_systems,
    )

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

    final_com = get_centers_of_mass(
        positions=state.positions,
        masses=state.masses,
        system_idx=state.system_idx,
        n_systems=state.n_systems,
    )

    assert torch.allclose(final_com, initial_com, atol=1e-4)


@pytest.mark.parametrize("optimizer", ["bfgs", "lbfgs"])
def test_fix_atoms_bfgs_lbfgs_optimization(
    ar_supercell_sim_state: ts.SimState,
    lj_model: ModelInterface,
    optimizer: str,
) -> None:
    """Test FixAtoms constraint in BFGS/LBFGS optimization."""
    # Create a fresh copy with random displacement
    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    current_sim_state = ts.SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=ar_supercell_sim_state.cell.clone(),
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )
    indices = torch.tensor([0, 2], dtype=torch.long)
    current_sim_state.constraints = [FixAtoms(atom_idx=indices)]

    # Initialize optimizer
    state = (
        ts.bfgs_init(current_sim_state, lj_model)
        if optimizer == "bfgs"
        else ts.lbfgs_init(current_sim_state, lj_model)
    )
    initial_position = state.positions[indices].clone()
    state = _run_quasi_newton(state, lj_model)

    final_position = state.positions[indices]
    assert torch.allclose(final_position, initial_position, atol=1e-5)


@pytest.mark.parametrize("optimizer", ["bfgs", "lbfgs"])
def test_fix_com_bfgs_lbfgs_optimization(
    ar_supercell_sim_state: ts.SimState,
    lj_model: ModelInterface,
    optimizer: str,
) -> None:
    """Test FixCom constraint in BFGS/LBFGS optimization."""
    # Create a fresh copy with random displacement
    current_positions = (
        ar_supercell_sim_state.positions.clone()
        + torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )

    current_sim_state = ts.SimState(
        positions=current_positions,
        masses=ar_supercell_sim_state.masses.clone(),
        cell=ar_supercell_sim_state.cell.clone(),
        pbc=ar_supercell_sim_state.pbc,
        atomic_numbers=ar_supercell_sim_state.atomic_numbers.clone(),
        system_idx=ar_supercell_sim_state.system_idx.clone(),
    )
    current_sim_state.constraints = [FixCom([0])]

    # Initialize optimizer
    state = (
        ts.bfgs_init(current_sim_state, lj_model)
        if optimizer == "bfgs"
        else ts.lbfgs_init(current_sim_state, lj_model)
    )
    initial_com = get_centers_of_mass(
        positions=state.positions,
        masses=state.masses,
        system_idx=state.system_idx,
        n_systems=state.n_systems,
    )
    state = _run_quasi_newton(state, lj_model)

    final_com = get_centers_of_mass(
        positions=state.positions,
        masses=state.masses,
        system_idx=state.system_idx,
        n_systems=state.n_systems,
    )

    assert torch.allclose(final_com, initial_com, atol=1e-4)


def test_fix_atoms_validation() -> None:
    """Test FixAtoms construction and validation."""
    # Boolean mask conversion
    mask = torch.zeros(10, dtype=torch.bool)
    mask[:3] = True
    assert torch.all(FixAtoms(atom_mask=mask).atom_idx == torch.tensor([0, 1, 2]))

    # Invalid indices
    with pytest.raises(ValueError, match="Indices must be integers"):
        FixAtoms(atom_idx=torch.tensor([0.5, 1.5]))
    with pytest.raises(ValueError, match="Duplicate"):
        FixAtoms(atom_idx=torch.tensor([0, 1, 1]))
    with pytest.raises(ValueError, match="wrong number of dimensions"):
        FixAtoms(atom_idx=torch.tensor([[0, 1]]))


def test_constraint_validation_warnings(ar_double_sim_state: ts.SimState) -> None:
    """Test validation warnings for constraint conflicts."""
    with pytest.warns(UserWarning, match="Multiple constraints.*same atoms"):
        validate_constraints(
            [FixAtoms(atom_idx=[0, 1, 2]), FixAtoms(atom_idx=[2, 3, 4])],
            ar_double_sim_state,
        )
    with pytest.warns(UserWarning, match="FixCom together with other constraints"):
        validate_constraints(
            [FixCom([0]), FixAtoms(atom_idx=[0, 1])], ar_double_sim_state
        )
    if torch.cuda.is_available() or torch.backends.mps.is_available():
        # constraints built from lists keep CPU indices on an accelerator state
        accel_state = ar_double_sim_state.to(
            torch.device("cuda" if torch.cuda.is_available() else "mps"), torch.float32
        )
        with pytest.warns(UserWarning, match="FixCom together with other constraints"):
            validate_constraints([FixCom([0]), FixAtoms(atom_idx=[0, 1])], accel_state)


def test_constraint_validation_errors(
    cu_sim_state: ts.SimState,
    ar_supercell_sim_state: ts.SimState,
) -> None:
    """Test validation errors for invalid constraints."""
    # Out of bounds
    with pytest.raises(ValueError, match=r"has indices up to.*only has.*atoms"):
        cu_sim_state.constraints = [FixAtoms(atom_idx=[0, 1, 100])]

    # Validation in __post_init__
    with pytest.raises(ValueError, match="Duplicate"):
        ts.SimState(
            positions=ar_supercell_sim_state.positions.clone(),
            masses=ar_supercell_sim_state.masses,
            cell=ar_supercell_sim_state.cell,
            pbc=ar_supercell_sim_state.pbc,
            atomic_numbers=ar_supercell_sim_state.atomic_numbers,
            system_idx=ar_supercell_sim_state.system_idx,
            _constraints=[FixAtoms(atom_idx=[0, 0, 1])],
        )


def test_system_constraint_validation_with_unbatched_cell(
    ar_supercell_sim_state: ts.SimState,
) -> None:
    """System constraints are validated correctly for an unbatched cell."""
    kwargs: dict[str, Any] = {
        "positions": ar_supercell_sim_state.positions.clone(),
        "masses": ar_supercell_sim_state.masses,
        "cell": ar_supercell_sim_state.cell[0],  # (3, 3) cell without the batch dim
        "pbc": ar_supercell_sim_state.pbc,
        "atomic_numbers": ar_supercell_sim_state.atomic_numbers,
        "system_idx": ar_supercell_sim_state.system_idx,
    }
    # FixCom on system 0 is valid since the state has one system.
    state = ts.SimState(**kwargs, _constraints=[FixCom([0])])
    assert state.n_systems == 1

    # FixCom on system 1 is out of bounds and must be rejected.
    with pytest.raises(ValueError, match=r"has indices up to.*only has.*atoms"):
        ts.SimState(**kwargs, _constraints=[FixCom([1])])


@pytest.mark.parametrize(
    ("integrator", "constraint", "n_steps"),
    [
        ("nve", FixAtoms(atom_idx=[0, 1]), 100),
        ("nvt_nose_hoover", FixCom([0]), 200),
        ("npt_langevin_anisotropic", FixAtoms(atom_idx=[0, 3]), 200),
        ("npt_nose_hoover_isotropic", FixCom([0]), 200),
    ],
)
def test_integrators_with_constraints(
    cu_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    integrator: str,
    constraint: Constraint,
    n_steps: int,
) -> None:
    """Test all integrators respect constraints."""
    cu_sim_state.constraints = [constraint]
    kT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
    dt = torch.tensor(0.001, dtype=DTYPE)

    # Store initial state
    if isinstance(constraint, FixAtoms):
        initial = cu_sim_state.positions[constraint.atom_idx].clone()
    else:
        initial = get_centers_of_mass(
            cu_sim_state.positions,
            cu_sim_state.masses,
            cu_sim_state.system_idx,
            cu_sim_state.n_systems,
        )

    # Run integration
    if integrator == "nve":
        state = ts.nve_init(cu_sim_state, lj_model, kT=kT)
        for _ in range(n_steps):
            state = ts.nve_step(state, lj_model, dt=dt)
    elif integrator == "nvt_nose_hoover":
        state = ts.nvt_nose_hoover_init(cu_sim_state, lj_model, kT=kT, dt=dt)
        for _ in range(n_steps):
            state = ts.nvt_nose_hoover_step(state, lj_model, dt=dt, kT=kT)
    elif integrator == "npt_langevin_anisotropic":
        with pytest.warns(UserWarning, match="compatible with NPT Langevin"):
            state = ts.npt_langevin_anisotropic_init(cu_sim_state, lj_model, kT=kT, dt=dt)
        for _ in range(n_steps):
            state = ts.npt_langevin_anisotropic_step(
                state,
                lj_model,
                dt=dt,
                kT=kT,
                external_pressure=torch.tensor(0.0, dtype=DTYPE),
            )
    else:  # npt_nose_hoover_isotropic
        with pytest.warns(UserWarning, match="compatible with NPT Nosé Hoover"):
            state = ts.npt_nose_hoover_isotropic_init(
                cu_sim_state, lj_model, kT=kT, dt=dt
            )
        for _ in range(n_steps):
            state = ts.npt_nose_hoover_isotropic_step(
                state,
                lj_model,
                dt=torch.tensor(0.001, dtype=DTYPE),
                kT=kT,
                external_pressure=torch.tensor(0.0, dtype=DTYPE),
            )

    # Verify constraint held
    if isinstance(constraint, FixAtoms):
        assert torch.allclose(state.positions[constraint.atom_idx], initial, atol=1e-6)
    else:
        final = get_centers_of_mass(
            state.positions, state.masses, state.system_idx, state.n_systems
        )
        assert torch.allclose(final, initial, atol=1e-5)


@pytest.mark.filterwarnings("ignore:Using FixCom together with other constraints")
def test_multiple_constraints_and_dof(
    cu_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test multiple constraints together with correct DOF calculation."""
    # Test DOF calculation
    n = cu_sim_state.n_atoms
    assert torch.all(cu_sim_state.get_number_of_degrees_of_freedom() == 3 * n)
    cu_sim_state.constraints = [FixAtoms(atom_idx=[0])]
    assert torch.all(cu_sim_state.get_number_of_degrees_of_freedom() == 3 * n - 3)
    cu_sim_state.constraints = [FixCom([0]), FixAtoms(atom_idx=[0])]
    assert torch.all(cu_sim_state.get_number_of_degrees_of_freedom() == 3 * n - 6)

    # Verify both constraints hold during dynamics
    initial_pos = cu_sim_state.positions[0].clone()
    initial_com = get_centers_of_mass(
        cu_sim_state.positions,
        cu_sim_state.masses,
        cu_sim_state.system_idx,
        cu_sim_state.n_systems,
    )
    state = ts.nvt_langevin_init(
        cu_sim_state,
        lj_model,
        kT=torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature,
    )
    for _ in range(200):
        state = ts.nvt_langevin_step(
            state,
            lj_model,
            dt=torch.tensor(0.001, dtype=DTYPE),
            kT=torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature,
        )
    assert torch.allclose(state.positions[0], initial_pos, atol=1e-6)
    final_com = get_centers_of_mass(
        state.positions, state.masses, state.system_idx, state.n_systems
    )
    assert torch.allclose(final_com, initial_com, atol=1e-5)


@pytest.mark.filterwarnings("ignore:Constraints are present in the system")
@pytest.mark.parametrize(
    ("make_constraints", "removed_dof"),
    [
        (lambda _n_atoms: [], 3),
        (lambda _n_atoms: [FixCom([1])], 3),
        (lambda n_atoms: [FixAtoms(atom_idx=[n_atoms, n_atoms + 1])], 6),
    ],
    ids=["none", "fix_com", "fix_atoms"],
)
def test_momentum_conserving_thermostats_remove_com_dof_once(
    cu_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    make_constraints: Callable[[int], list[Constraint]],
    removed_dof: int,
) -> None:
    """NVE and thermostats remove the COM DOF once per system, also on re-init."""
    n_atoms = cu_sim_state.n_atoms
    state = ts.concatenate_states([cu_sim_state, cu_sim_state.clone()])
    state.constraints = make_constraints(n_atoms)  # system 0 stays unconstrained
    nvt_nh = ts.nvt_nose_hoover_init(state, lj_model, kT=KT, dt=DT)
    nvt_nh_again = ts.nvt_nose_hoover_init(nvt_nh, lj_model, kT=KT, dt=DT)
    npt_nh = ts.npt_nose_hoover_isotropic_init(nvt_nh, lj_model, kT=KT, dt=DT)
    vrescale = ts.nvt_vrescale_init(state, lj_model, kT=KT)
    crescale = ts.npt_crescale_init(state, lj_model, kT=KT, dt=DT)
    nve = ts.nve_init(state, lj_model, kT=KT)
    dofs = {
        "nvt_nh_chain": nvt_nh.chain.degrees_of_freedom,
        "nvt_nh_reinit_chain": nvt_nh_again.chain.degrees_of_freedom,
        "npt_nh_reinit_chain": npt_nh.thermostat.degrees_of_freedom,
        "nvt_nh": nvt_nh.get_number_of_degrees_of_freedom(),
        "npt_nh": npt_nh.get_number_of_degrees_of_freedom(),
        "vrescale": vrescale.get_number_of_degrees_of_freedom(),
        "crescale": crescale.get_number_of_degrees_of_freedom(),
        "nve": nve.get_number_of_degrees_of_freedom(),
    }
    expected = (3 * n_atoms - 3, 3 * n_atoms - removed_dof)
    assert {name: tuple(dof.tolist()) for name, dof in dofs.items()} == dict.fromkeys(
        dofs, expected
    )


def test_single_atom_system_keeps_com_dof(lj_model: LennardJonesModel) -> None:
    """A single-atom system keeps its 3 DOF, so its temperature stays finite."""
    state = ts.io.atoms_to_state(
        [bulk("Ar", "fcc", a=5.26), bulk("Ar", "fcc", a=5.26, cubic=True)],
        lj_model.device,
        lj_model.dtype,
    )
    vrescale = ts.nvt_vrescale_init(state, lj_model, kT=KT)
    nose_hoover = ts.nvt_nose_hoover_init(state, lj_model, kT=KT, dt=DT)
    for md_state in (
        ts.nvt_vrescale_step(lj_model, vrescale, dt=DT, kT=KT),
        ts.nvt_nose_hoover_step(nose_hoover, lj_model, dt=DT, kT=KT),
    ):
        assert md_state.get_number_of_degrees_of_freedom().tolist() == [3, 9]
        assert torch.isfinite(md_state.calc_temperature()).all()
        assert torch.isfinite(md_state.momenta).all()


@pytest.mark.filterwarnings("ignore:Constraints are present in the system")
@pytest.mark.parametrize(
    "init_fn",
    [
        ts.nve_init,
        ts.nvt_langevin_init,
        ts.nvt_nose_hoover_init,
        ts.nvt_vrescale_init,
        ts.npt_langevin_isotropic_init,
        ts.npt_langevin_anisotropic_init,
        ts.npt_nose_hoover_isotropic_init,
        ts.npt_crescale_init,
    ],
)
def test_md_init_samples_momenta_through_constraints(
    cu_sim_state: ts.SimState, lj_model: LennardJonesModel, init_fn: Callable
) -> None:
    """Fixed atoms start at rest, mobile ones keep their sample without COM removal."""
    cu_sim_state.constraints = [FixAtoms(atom_idx=[0, 1])]
    cu_sim_state.rng = 7
    momenta = init_fn(cu_sim_state, lj_model, kT=KT, dt=DT).momenta
    assert torch.all(momenta[:2] == 0)
    raw = initialize_momenta(
        cu_sim_state.positions,
        cu_sim_state.masses,
        cu_sim_state.system_idx,
        KT,
        torch.Generator().manual_seed(7),
        remove_com=torch.tensor([False]),
    )
    torch.testing.assert_close(momenta[2:], raw[2:], rtol=0, atol=0)


def _assert_dof_per_system(
    state: ts.SimState, constraint_list: list[Constraint], expected_dof: list[int]
) -> None:
    """Assert per-system DOF values for a given state and constraint list."""
    computed_dof = count_degrees_of_freedom(state, constraint_list)
    expected_dof_tensor = torch.tensor(
        expected_dof,
        device=state.device,
        dtype=state.n_atoms_per_system.dtype,
    )
    assert torch.equal(computed_dof, expected_dof_tensor)


@pytest.mark.parametrize(
    ("constraint_list", "removed_dof"),
    [
        ([], 0),
        ([FixAtoms(atom_idx=[0, 1])], 6),
        ([FixCom([0])], 3),
        pytest.param(
            [FixCom([0]), FixAtoms(atom_idx=[0])],
            6,
            marks=pytest.mark.filterwarnings(
                "ignore:Using FixCom together with other constraints"
            ),
        ),
    ],
)
def test_count_degrees_of_freedom_single_system(
    cu_sim_state: ts.SimState, constraint_list: list[Constraint], removed_dof: int
) -> None:
    """count_degrees_of_freedom returns per-system tensor for one system."""
    total_dof = 3 * cu_sim_state.n_atoms
    _assert_dof_per_system(cu_sim_state, constraint_list, [total_dof - removed_dof])


@pytest.mark.filterwarnings("ignore:Using FixCom together with other constraints")
def test_count_degrees_of_freedom_multi_system_sum(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """count_degrees_of_freedom returns per-system dof for multi-system states."""
    n_atoms_in_first_system = int(mixed_double_sim_state.n_atoms_per_system[0].item())
    constraint_list: list[Constraint] = [
        FixCom([0, 1]),
        FixAtoms(atom_idx=[0, n_atoms_in_first_system]),
    ]
    total_dof_per_system = 3 * mixed_double_sim_state.n_atoms_per_system
    expected_dof = (total_dof_per_system - 6).tolist()
    _assert_dof_per_system(mixed_double_sim_state, constraint_list, expected_dof)


def test_count_degrees_of_freedom_partial_system_constraint(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """count_degrees_of_freedom only changes systems targeted by a constraint."""
    total_dof_per_system = 3 * mixed_double_sim_state.n_atoms_per_system
    constraint_list: list[Constraint] = [FixCom([0])]
    expected_dof = total_dof_per_system.clone()
    expected_dof[0] -= 3
    _assert_dof_per_system(mixed_double_sim_state, constraint_list, expected_dof.tolist())


def test_count_degrees_of_freedom_matches_sim_state_method(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """DOF helper and SimState method agree for strictly positive DOF."""
    n_atoms_in_first_system = int(mixed_double_sim_state.n_atoms_per_system[0].item())
    constraint_list: list[Constraint] = [FixAtoms(atom_idx=[0, n_atoms_in_first_system])]
    mixed_double_sim_state.constraints = constraint_list
    dof_from_method = mixed_double_sim_state.get_number_of_degrees_of_freedom()
    dof_from_helper = count_degrees_of_freedom(mixed_double_sim_state, constraint_list)
    assert torch.equal(dof_from_method, dof_from_helper)


def test_count_degrees_of_freedom_none_constraints_returns_unconstrained(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """Omitting constraints returns unconstrained DOF (3 * n_atoms_per_system)."""
    expected_dof = 3 * mixed_double_sim_state.n_atoms_per_system
    dof = count_degrees_of_freedom(mixed_double_sim_state)
    assert torch.equal(dof, expected_dof)


@pytest.mark.filterwarnings("ignore:Using FixCom together with other constraints")
def test_count_degrees_of_freedom_helper_clamps_but_state_method_raises(
    cu_sim_state: ts.SimState,
) -> None:
    """Helper clamps zero DOF while SimState method rejects non-positive DOF."""
    all_atom_indices = torch.arange(cu_sim_state.n_atoms, device=cu_sim_state.device)
    constraint_list: list[Constraint] = [FixAtoms(atom_idx=all_atom_indices), FixCom([0])]
    _assert_dof_per_system(cu_sim_state, constraint_list, [0])

    cu_sim_state.constraints = constraint_list
    with pytest.raises(ValueError, match="Degrees of freedom cannot be zero or negative"):
        cu_sim_state.get_number_of_degrees_of_freedom()


@pytest.mark.parametrize(
    "invalid_constraints",
    [
        [FixAtoms(atom_idx=[999])],
        [FixCom([999])],
    ],
)
def test_count_degrees_of_freedom_rejects_out_of_bounds_constraint(
    cu_sim_state: ts.SimState,
    invalid_constraints: list[Constraint],
) -> None:
    """count_degrees_of_freedom rejects constraints with out-of-bounds indices."""
    with pytest.raises(ValueError, match=r"has indices up to.*only has.*atoms"):
        count_degrees_of_freedom(cu_sim_state, invalid_constraints)


@pytest.mark.parametrize(
    ("cell_filter", "fire_flavor"),
    [
        (ts.CellFilter.unit, "ase_fire"),
        (ts.CellFilter.frechet, "ase_fire"),
        (ts.CellFilter.frechet, "vv_fire"),
    ],
)
def test_cell_optimization_with_constraints(
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    cell_filter: ts.CellFilter,
    fire_flavor: FireFlavor,
) -> None:
    """Test cell filters work with constraints."""
    ar_supercell_sim_state.positions += (
        torch.randn_like(ar_supercell_sim_state.positions) * 0.05
    )
    ar_supercell_sim_state.constraints = [FixAtoms(atom_idx=[0, 1])]
    state = ts.fire_init(
        ar_supercell_sim_state,
        lj_model,
        cell_filter=cell_filter,
    )
    for _ in range(50):
        state = ts.fire_step(state, lj_model, dt_max=0.1, fire_flavor=fire_flavor)
        if state.forces.abs().max() < 0.05:
            break
    assert len(state.constraints) > 0


@pytest.mark.parametrize(
    ("cell_filter", "optimizer"),
    [
        (ts.CellFilter.unit, "bfgs"),
        (ts.CellFilter.frechet, "bfgs"),
        (ts.CellFilter.unit, "lbfgs"),
        (ts.CellFilter.frechet, "lbfgs"),
    ],
)
def test_cell_optimization_with_constraints_bfgs_lbfgs(
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    cell_filter: ts.CellFilter,
    optimizer: str,
) -> None:
    """Test cell filters work with constraints for BFGS/LBFGS."""
    ar_supercell_sim_state.positions += (
        torch.randn_like(ar_supercell_sim_state.positions) * 0.05
    )
    ar_supercell_sim_state.constraints = [FixAtoms(atom_idx=[0, 1])]

    if optimizer == "bfgs":
        state = ts.bfgs_init(ar_supercell_sim_state, lj_model, cell_filter=cell_filter)
        for _ in range(50):
            state = ts.bfgs_step(state, lj_model)
            if state.forces.abs().max() < 0.05:
                break
    else:
        state = ts.lbfgs_init(ar_supercell_sim_state, lj_model, cell_filter=cell_filter)
        for _ in range(50):
            state = ts.lbfgs_step(state, lj_model)
            if state.forces.abs().max() < 0.05:
                break
    assert len(state.constraints) > 0


def test_batched_constraints(ar_double_sim_state: ts.SimState) -> None:
    """Test system-specific constraints in batched states."""
    s1, s2 = ar_double_sim_state.split()
    s1.constraints = [FixAtoms(atom_idx=[0, 1])]
    s2.constraints = [FixCom([0])]
    combined = ts.concatenate_states([s1, s2])
    assert len(combined.constraints) == 2
    assert isinstance(combined.constraints[0], FixAtoms)
    assert torch.all(combined.constraints[0].atom_idx == torch.tensor([0, 1]))
    assert isinstance(combined.constraints[1], FixCom)
    assert torch.all(combined.constraints[1].system_idx == torch.tensor([1]))


def test_constraints_with_non_pbc(lj_model: LennardJonesModel) -> None:
    """Test constraints work with non-periodic boundaries."""
    state = ts.SimState(
        positions=torch.tensor(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            dtype=DTYPE,
        ),
        masses=torch.ones(4, dtype=DTYPE) * 39.948,
        cell=torch.eye(3, dtype=DTYPE).unsqueeze(0) * 10.0,
        pbc=False,
        atomic_numbers=torch.full((4,), 18, dtype=torch.long),
        system_idx=torch.zeros(4, dtype=torch.long),
    )
    state.constraints = [FixCom([0])]
    initial = get_centers_of_mass(
        state.positions, state.masses, state.system_idx, state.n_systems
    )
    md_state = ts.nve_init(state, lj_model, kT=torch.tensor(100.0, dtype=DTYPE))
    for _ in range(100):
        md_state = ts.nve_step(md_state, lj_model, dt=torch.tensor(0.001, dtype=DTYPE))
    final = get_centers_of_mass(
        md_state.positions, md_state.masses, md_state.system_idx, md_state.n_systems
    )
    assert torch.allclose(final, initial, atol=1e-5)


def test_high_level_api_with_constraints(
    cu_sim_state: ts.SimState,
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test high-level integrate() and optimize() APIs with constraints."""
    # Test integrate()
    cu_sim_state.constraints = [FixCom([0])]
    initial_com = get_centers_of_mass(
        cu_sim_state.positions,
        cu_sim_state.masses,
        cu_sim_state.system_idx,
        cu_sim_state.n_systems,
    )
    final = ts.integrate(
        cu_sim_state,
        lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=50,
        temperature=300.0,
        timestep=0.001,
    )
    final_com = get_centers_of_mass(
        final.positions, final.masses, final.system_idx, final.n_systems
    )
    assert torch.allclose(final_com, initial_com, atol=1e-5)

    # Test optimize()
    ar_supercell_sim_state.positions += (
        torch.randn_like(ar_supercell_sim_state.positions) * 0.1
    )
    ar_supercell_sim_state.constraints = [FixAtoms(atom_idx=[0, 1, 2])]
    initial_pos = ar_supercell_sim_state.positions[[0, 1, 2]].clone()
    final = ts.optimize(
        ar_supercell_sim_state, lj_model, optimizer=ts.Optimizer.fire, max_steps=500
    )
    assert torch.allclose(final.positions[[0, 1, 2]], initial_pos, atol=1e-5)


def test_temperature_with_constrained_dof(
    cu_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Test temperature calculation uses constrained DOF."""
    target = 300.0
    cu_sim_state.constraints = [FixAtoms(atom_idx=[0, 1, 2])]
    state = ts.nvt_langevin_init(
        cu_sim_state,
        lj_model,
        kT=torch.tensor(target, dtype=DTYPE) * MetalUnits.temperature,
    )
    temps = []
    for _ in range(4000):
        state = ts.nvt_langevin_step(
            state,
            lj_model,
            dt=torch.tensor(0.001, dtype=DTYPE),
            kT=torch.tensor(target, dtype=DTYPE) * MetalUnits.temperature,
        )
        temp = state.calc_kT()
        temps.append(temp / MetalUnits.temperature)
    avg = torch.mean(torch.stack(temps)[500:])
    assert abs(avg - target) / target < 0.30


def test_system_constraint_update_and_select() -> None:
    """Test select_constraint and select_sub_constraint for SystemConstraint."""
    # Create a FixCom constraint for systems 0, 1, 2
    constraint = FixCom([0, 1, 2])

    # Test select_constraint with system_mask
    # Keep systems 0 and 2 (drop system 1)
    atom_mask = torch.ones(10, dtype=torch.bool)
    system_mask = torch.tensor([True, False, True], dtype=torch.bool)
    updated_constraint = constraint.select_constraint(atom_mask, system_mask)
    assert updated_constraint is not None

    # System indices should be renumbered: [0, 2] -> [0, 1]
    assert torch.all(updated_constraint.system_idx == torch.tensor([0, 1]))

    # Test select_sub_constraint
    # Select system 1 from the original constraint
    constraint = FixCom([0, 1, 2])
    atom_idx = torch.arange(5, 10)  # Atoms for a specific system
    sys_idx = 1
    sub_constraint = constraint.select_sub_constraint(atom_idx, sys_idx)

    # Should return a constraint with system_idx = [0] (renumbered from 1)
    assert sub_constraint is not None
    assert torch.all(sub_constraint.system_idx == torch.tensor([0]))

    # Test when system is not in constraint
    constraint = FixCom([0, 2])
    sub_constraint = constraint.select_sub_constraint(atom_idx, sys_idx=1)
    assert sub_constraint is None


def test_atom_indexed_constraint_update_and_select() -> None:
    """Test select_constraint and select_sub_constraint for AtomConstraint."""
    # Create a FixAtoms constraint for atoms 0, 1, 5, 8
    constraint = FixAtoms(atom_idx=[0, 1, 5, 8])

    # Test select_constraint with atom_mask
    # Keep atoms 0, 1, 2, 3, 5, 6, 7, 8 (drop atoms 4)
    atom_mask = torch.tensor(
        [True, True, True, True, False, True, True, True, True], dtype=torch.bool
    )
    system_mask = torch.ones(2, dtype=torch.bool)
    updated_constraint = constraint.select_constraint(atom_mask, system_mask)
    assert updated_constraint is not None

    # Atom indices should be renumbered: original indices 0, 1, 5, 8 become
    # 0, 1, 4, 7 after dropping atom 4 (indices above 4 shift down by 1)
    assert torch.all(updated_constraint.atom_idx == torch.tensor([0, 1, 4, 7]))

    # Test select_sub_constraint
    # Select atoms that belong to a specific system
    constraint = FixAtoms(atom_idx=[0, 1, 5, 8])
    atom_idx = torch.tensor([0, 1, 2, 3, 4])  # Atoms for first system
    sys_idx = 0
    sub_constraint = constraint.select_sub_constraint(atom_idx, sys_idx)

    # Should return a constraint with only atoms 0, 1 (within atom_idx range)
    # Renumbered to start from 0
    assert sub_constraint is not None
    assert torch.all(sub_constraint.atom_idx == torch.tensor([0, 1]))

    # Test with different atom range
    constraint = FixAtoms(atom_idx=[0, 1, 5, 8])
    atom_idx = torch.tensor([5, 6, 7, 8, 9])  # Atoms for second system
    sys_idx = 1
    sub_constraint = constraint.select_sub_constraint(atom_idx, sys_idx)

    # Should return a constraint with atoms 5, 8 renumbered to [0, 3]
    assert sub_constraint is not None
    assert torch.all(sub_constraint.atom_idx == torch.tensor([0, 3]))

    # Test when no atoms in range
    constraint = FixAtoms(atom_idx=[0, 1])
    atom_idx = torch.tensor([5, 6, 7, 8])
    sub_constraint = constraint.select_sub_constraint(atom_idx, sys_idx=1)
    assert sub_constraint is None


def test_constraint_atom_idx_remapped_on_reordered_slice(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """Slicing a batched state with reversed system order must remap constraint
    atom_idx so the constraint targets the same physical atoms in the new ordering.
    """
    state = mixed_double_sim_state
    n_sys0 = state.n_atoms_per_system[0].item()
    fix_global_idx = n_sys0 + 1  # second atom of system 1
    state.constraints = [FixAtoms(atom_idx=torch.tensor([fix_global_idx]))]

    # Reverse system order: system 1's atoms come first in the new ordering,
    # so the fixed atom (second of old system 1) lands at new index 1.
    sliced = state[[1, 0]]
    expected_atom_idx = 1

    constraint = sliced.constraints[0]
    assert isinstance(constraint, FixAtoms)

    assert constraint.atom_idx.item() == expected_atom_idx

    forces = torch.ones(sliced.n_atoms, 3, dtype=DTYPE)
    constraint.adjust_forces(sliced, forces)
    assert torch.all(forces[expected_atom_idx] == 0.0)
    assert torch.all(forces[:expected_atom_idx] == 1.0)
    assert torch.all(forces[expected_atom_idx + 1 :] == 1.0)


def test_merge_constraints(mixed_double_sim_state: ts.SimState) -> None:
    """Test merge_constraints combines constraints from multiple systems."""
    # Split the double system state
    s1, s2 = mixed_double_sim_state.split()
    n_atoms_s1 = s1.n_atoms
    n_atoms_s2 = s2.n_atoms

    # Create constraints for each system
    # System 1: Fix atoms 0, 1 and fix COM for system 0
    s1_constraints = [
        FixAtoms(atom_idx=[0, 1]),
        FixCom([0]),
    ]

    # System 2: Fix atoms 2, 3 and fix COM for system 0
    s2_constraints = [
        FixAtoms(atom_idx=[2, 3]),
        FixCom([0]),
    ]

    # Merge constraints
    constraint_lists = [s1_constraints, s2_constraints]
    num_atoms_per_state = torch.tensor([n_atoms_s1, n_atoms_s2])
    merged_constraints = merge_constraints(constraint_lists, num_atoms_per_state)

    # Should have 2 constraints: one FixAtoms and one FixCom
    assert len(merged_constraints) == 2

    # Find FixAtoms and FixCom in merged list
    fix_atoms = None
    fix_com = None
    for constraint in merged_constraints:
        if isinstance(constraint, FixAtoms):
            fix_atoms = constraint
        elif isinstance(constraint, FixCom):
            fix_com = constraint

    assert fix_atoms is not None
    assert fix_com is not None

    # FixAtoms should have indices [0, 1] from s1 and [2+n_atoms_s1, 3+n_atoms_s1] from s2
    expected_atom_indices = torch.tensor([0, 1, 2 + n_atoms_s1, 3 + n_atoms_s1])
    assert torch.all(fix_atoms.atom_idx == expected_atom_indices)

    # FixCom should have system_idx [0, 1] (one for each original system)
    expected_system_indices = torch.tensor([0, 1])
    assert torch.all(fix_com.system_idx == expected_system_indices)

    # Test with three systems
    s3 = s1.clone()
    s3_constraints = [FixAtoms(atom_idx=[0])]
    constraint_lists = [s1_constraints, s2_constraints, s3_constraints]
    num_atoms_per_state = torch.tensor([n_atoms_s1, n_atoms_s2, s3.n_atoms])
    merged_constraints = merge_constraints(constraint_lists, num_atoms_per_state)

    # Find FixAtoms
    fix_atoms = None
    for constraint in merged_constraints:
        if isinstance(constraint, FixAtoms):
            fix_atoms = constraint
            break

    assert fix_atoms is not None
    # Should include atoms from all three systems with proper offsets
    expected_atom_indices = torch.tensor(
        [0, 1, 2 + n_atoms_s1, 3 + n_atoms_s1, 0 + n_atoms_s1 + n_atoms_s2]
    )
    assert torch.all(fix_atoms.atom_idx == expected_atom_indices)


@pytest.mark.parametrize(
    ("merge_cls", "constraints"),
    [
        (FixAtoms, []),
        (FixCom, []),
        (FixAtoms, [FixCom([0])]),
        (FixCom, [FixAtoms(atom_idx=[0])]),
    ],
)
def test_constraint_merge_rejects_empty_or_wrong_type(
    merge_cls: type[Constraint], constraints: list[Constraint]
) -> None:
    """Constraint.merge raises clear ValueError on empty or mismatched inputs."""
    with pytest.raises(ValueError, match="requires at least one"):
        merge_cls.merge(constraints)


def test_fix_symmetry_system_idx_remapped_on_reordered_slice(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """Slicing with reversed system order must remap FixSymmetry so each
    system's rotations/symm_maps stay paired with the correct output system.
    """
    state = mixed_double_sim_state  # 2 systems

    # Create distinct per-system rotation tensors so we can verify mapping
    rot0 = torch.eye(3, dtype=DTYPE).unsqueeze(0)  # identity, (1, 3, 3)
    rot1 = -torch.eye(3, dtype=DTYPE).unsqueeze(0)  # -identity, (1, 3, 3)

    n0 = int(state.n_atoms_per_system[0].item())
    n1 = int(state.n_atoms_per_system[1].item())

    smap0 = torch.arange(n0).unsqueeze(0)  # (1, n0)
    smap1 = torch.arange(n1).unsqueeze(0)  # (1, n1)

    state.constraints = [
        FixSymmetry(
            rotations=[rot0, rot1],
            symm_maps=[smap0, smap1],
            system_idx=torch.tensor([0, 1]),
        )
    ]

    # Reverse system order
    sliced = state[[1, 0]]
    assert len(sliced.constraints) == 1
    c = sliced.constraints[0]
    assert isinstance(c, FixSymmetry)

    # In the output state, system 0 is old system 1 and system 1 is old
    # system 0. The constraint's rotations list is still [rot0, rot1] (mask
    # order), but system_idx should be remapped so ci=0 (rot0) points to
    # output system 1 (old 0) and ci=1 (rot1) points to output system 0
    # (old 1).
    si_to_ci = {si.item(): ci for ci, si in enumerate(c.system_idx)}

    # Output system 0 = old system 1 → should use rot1
    ci_for_output0 = si_to_ci[0]
    assert torch.equal(c.rotations[ci_for_output0], rot1)

    # Output system 1 = old system 0 → should use rot0
    ci_for_output1 = si_to_ci[1]
    assert torch.equal(c.rotations[ci_for_output1], rot0)


def test_fix_com_system_idx_remapped_on_reordered_slice(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """Slicing with reversed system order must remap FixCom's system_idx
    so it still targets the correct output systems.
    """
    state = mixed_double_sim_state  # 2 systems

    # Constrain only system 0
    state.constraints = [FixCom(system_idx=torch.tensor([0]))]

    # Reverse system order: old system 0 becomes output system 1
    sliced = state[[1, 0]]
    assert len(sliced.constraints) == 1
    c = sliced.constraints[0]
    assert isinstance(c, FixCom)
    assert c.system_idx.tolist() == [1]

    # Constrain both systems and verify both are remapped
    state.constraints = [FixCom(system_idx=torch.tensor([0, 1]))]
    sliced = state[[1, 0]]
    c = sliced.constraints[0]
    assert isinstance(c, FixCom)
    assert sorted(c.system_idx.tolist()) == [0, 1]


class TestConstraintToDeviceDtype:
    """Test that state.to() propagates device/dtype to constraint tensors."""

    def test_fix_atoms_dtype_propagation(
        self, ar_supercell_sim_state: ts.SimState
    ) -> None:
        """FixAtoms indices should be moved to the new device by state.to()."""
        indices = torch.tensor([0, 3, 5], dtype=torch.long)
        ar_supercell_sim_state.constraints = [FixAtoms(atom_idx=indices)]
        new_state = ar_supercell_sim_state.to(dtype=torch.float32)

        c = new_state.constraints[0]
        assert isinstance(c, FixAtoms)
        assert torch.equal(c.atom_idx, indices)
        # dtype change should not affect integer indices, but the constraint
        # object must be a distinct copy
        assert c is not ar_supercell_sim_state.constraints[0]

    def test_fix_com_dtype_propagation(self, ar_supercell_sim_state: ts.SimState) -> None:
        """FixCom's cached coms tensor should follow state dtype changes."""
        ar_supercell_sim_state.constraints = [FixCom([0])]
        # Trigger lazy COM initialisation
        ar_supercell_sim_state.set_constrained_positions(
            ar_supercell_sim_state.positions.clone()
        )
        fix_com = ar_supercell_sim_state.constraints[0]
        assert isinstance(fix_com, FixCom)
        assert fix_com.coms is not None

        new_state = ar_supercell_sim_state.to(dtype=torch.float32)
        c = new_state.constraints[0]
        assert isinstance(c, FixCom)
        assert c.coms is not None
        assert c.coms.dtype == torch.float32

    @pytest.mark.parametrize("target_dtype", [torch.float32, torch.float64])
    def test_fix_symmetry_dtype_propagation(self, target_dtype: torch.dtype) -> None:
        """FixSymmetry rotations must follow dtype changes."""
        rotations = [torch.eye(3, dtype=torch.float64).unsqueeze(0)]
        symm_maps = [torch.zeros(1, 2, dtype=torch.long)]

        state = ts.SimState(
            positions=torch.zeros(2, 3, dtype=torch.float64),
            masses=torch.ones(2, dtype=torch.float64),
            cell=torch.eye(3, dtype=torch.float64).unsqueeze(0) * 5.0,
            pbc=True,
            atomic_numbers=torch.tensor([14, 14]),
            system_idx=torch.zeros(2, dtype=torch.long),
        )
        state.constraints = [FixSymmetry(rotations, symm_maps)]

        new_state = state.to(dtype=target_dtype)
        c = new_state.constraints[0]
        assert isinstance(c, FixSymmetry)
        assert c.rotations[0].dtype == target_dtype
        # integer symm_maps must stay long
        assert c.symm_maps[0].dtype == torch.long
        # original constraint unchanged
        orig = state.constraints[0]
        assert isinstance(orig, FixSymmetry)
        assert orig.rotations[0].dtype == torch.float64
