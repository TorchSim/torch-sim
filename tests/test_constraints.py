import contextlib
from collections.abc import Callable
from typing import Any

import pytest
import torch
from ase.build import bulk

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, OPTIMIZERS, md_init
from torch_sim.constraints import (
    Constraint,
    FixAtoms,
    FixCom,
    FixSymmetry,
    SystemConstraint,
    count_degrees_of_freedom,
    merge_constraints,
    validate_constraints,
)
from torch_sim.integrators.md import MDState, sample_momenta
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.state import _split_state
from torch_sim.transforms import get_centers_of_mass
from torch_sim.units import MetalUnits


KT = torch.tensor(300.0, dtype=DTYPE) * MetalUnits.temperature
DT = torch.tensor(0.001, dtype=DTYPE)


def test_fix_com(
    casio3_sim_state: ts.SimState, ar_supercell_sim_state: ts.SimState
) -> None:
    """FixCom pins the center of mass, total momentum and mass-weighted net force of
    its systems with one shift per system, and leaves the other systems alone."""
    state = ts.concatenate_states(
        [casio3_sim_state, ar_supercell_sim_state, casio3_sim_state]
    )
    constraint, constrained = FixCom([0, 2]), [0, 2]
    state.constraints = [constraint]
    masses = state.masses.unsqueeze(-1)
    generator = torch.Generator().manual_seed(0)
    zeros = torch.zeros(2, 3, dtype=DTYPE, device=DEVICE)

    def per_system(atom_values: torch.Tensor) -> torch.Tensor:
        sums = torch.zeros(3, atom_values.shape[1], dtype=DTYPE, device=DEVICE)
        return sums.index_add(0, state.system_idx, atom_values)

    def adjust(method: Callable, proposed: torch.Tensor) -> torch.Tensor:
        adjusted = proposed.clone()
        method(state, adjusted)
        return adjusted

    def assert_one_shift_per_system(shift: torch.Tensor) -> None:
        mean_shift = per_system(shift) / state.n_atoms_per_system.unsqueeze(-1)
        assert mean_shift[constrained].norm(dim=1).min() > 1e-3
        torch.testing.assert_close(
            shift, mean_shift[state.system_idx], atol=1e-13, rtol=0
        )
        assert torch.all(shift[state.system_idx == 1] == 0)

    noise = [
        torch.randn(state.positions.shape, generator=generator, dtype=DTYPE).to(DEVICE)
        for _ in range(3)
    ]
    initial_com = per_system(masses * state.positions) / per_system(masses)
    proposed = state.positions + noise[0]
    positions = adjust(constraint.adjust_positions, proposed)
    com = per_system(masses * positions) / per_system(masses)
    torch.testing.assert_close(
        com[constrained], initial_com[constrained], atol=1e-12, rtol=0
    )
    assert_one_shift_per_system(positions - proposed)

    momenta = adjust(constraint.adjust_momenta, noise[1])
    torch.testing.assert_close(
        per_system(momenta)[constrained], zeros, atol=1e-12, rtol=0
    )
    assert_one_shift_per_system((momenta - noise[1]) / masses)  # one velocity shift

    # as in ASE, the force correction is proportional to the mass
    forces = adjust(constraint.adjust_forces, noise[2])
    torch.testing.assert_close(
        per_system(forces * masses)[constrained], zeros, atol=1e-12, rtol=0
    )
    assert_one_shift_per_system((forces - noise[2]) / masses)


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
    unfixed_mask = torch.ones(ar_supercell_sim_state.n_atoms, dtype=torch.bool)
    unfixed_mask[indices_to_fix] = False
    assert not torch.allclose(
        ar_supercell_sim_state.positions[unfixed_mask],
        initial_positions[unfixed_mask],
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


@pytest.mark.parametrize(
    ("constraint", "removed_dof"),
    [(FixCom([0]), 3), (FixAtoms(atom_idx=[0, 1]), 6)],
    ids=["fix_com", "fix_atoms"],
)
def test_constraint_nvt_langevin(
    cu_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    constraint: Constraint,
    removed_dof: int,
) -> None:
    """Constraints hold in NVT Langevin and the constrained-DOF temperature is right."""
    dofs_before = cu_sim_state.get_number_of_degrees_of_freedom()
    cu_sim_state.constraints = [constraint]
    assert torch.equal(
        cu_sim_state.get_number_of_degrees_of_freedom(), dofs_before - removed_dof
    )

    state = ts.nvt_langevin_init(state=cu_sim_state, model=lj_model, kT=KT)
    positions, temperatures = [], []
    for _step in range(1000):
        state = ts.nvt_langevin_step(model=lj_model, state=state, dt=DT, kT=KT)
        positions.append(state.positions.clone())
        temperatures.append(state.calc_kT() / MetalUnits.temperature)
    traj_positions = torch.stack(positions)

    if isinstance(constraint, FixCom):
        coms = torch.stack(
            [
                get_centers_of_mass(pos, state.masses, state.system_idx, state.n_systems)
                for pos in traj_positions
            ]
        )
        coms_drift = coms - coms[0]
        assert torch.allclose(coms_drift, torch.zeros_like(coms_drift), atol=1e-6)
    else:
        diff_positions = traj_positions - traj_positions[0]
        assert torch.max(diff_positions[:, :2]) < 1e-8
        assert torch.max(diff_positions[:, 2:]) > 1e-3
    temperatures = torch.stack(temperatures)
    assert (torch.mean(temperatures[len(temperatures) // 2 :]) - 300) / 300 < 0.30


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
    assert first_system.constraints[0].atom_idx.tolist() == [0, 1]
    assert isinstance(concatenated_state.constraints[0], FixAtoms)
    assert concatenated_state.constraints[0].atom_idx.tolist() == [0, 1, 32, 33]

    # Verify FixCom constraint system masks
    assert isinstance(concatenated_state.constraints[1], FixCom)
    assert concatenated_state.constraints[1].system_idx.tolist() == [0, 1, 2]

    # Test constraint propagation after splitting concatenated state
    split_systems = concatenated_state.split()
    assert len(split_systems[0].constraints) == 2
    assert isinstance(split_systems[0].constraints[0], FixAtoms)
    assert split_systems[0].constraints[0].atom_idx.tolist() == [0, 1]
    assert isinstance(split_systems[1].constraints[0], FixAtoms)
    assert split_systems[1].constraints[0].atom_idx.tolist() == [0, 1]
    assert len(split_systems[2].constraints) == 1

    # Test constraint manipulation with different configurations
    ar_double_sim_state.constraints = []
    ar_double_sim_state.constraints = [FixCom([0, 1])]
    isolated_system = ar_double_sim_state[0]
    assert isinstance(isolated_system.constraints[0], FixCom)
    assert isolated_system.constraints[0].system_idx.tolist() == [0]

    # Test concatenation with mixed constraint states
    isolated_system.constraints = []
    mixed_concatenated_state = ts.concatenate_states(
        [isolated_system, ar_double_sim_state, isolated_system]
    )
    assert isinstance(mixed_concatenated_state.constraints[0], FixCom)
    assert mixed_concatenated_state.constraints[0].system_idx.tolist() == [1, 2]


@pytest.mark.parametrize("optimizer", list(OPTIMIZERS))
@pytest.mark.parametrize("constraint_type", ["fix_atoms", "fix_com"])
def test_optimizers_respect_constraints(
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    optimizer: str,
    constraint_type: str,
) -> None:
    """Optimizers keep fixed atoms in place and the center of mass constant."""
    sim_state = ar_supercell_sim_state.clone()
    sim_state.positions = (
        sim_state.positions + torch.randn_like(sim_state.positions) * 0.1
    )
    # with unequal masses, forces that sum to zero still move the center of mass
    sim_state.masses = sim_state.masses * torch.linspace(
        1, 3, sim_state.n_atoms, device=DEVICE
    )
    fixed_idx = torch.tensor([0, 2])
    sim_state.constraints = [
        FixAtoms(atom_idx=fixed_idx) if constraint_type == "fix_atoms" else FixCom([0])
    ]
    initial_positions = sim_state.positions.clone()
    init_fn, settings, step_fn = OPTIMIZERS[optimizer]
    state = init_fn(sim_state, lj_model, **settings)
    energies = [1000, state.energy.item()]
    for _ in range(5000):  # gradient descent needs ~3300 steps with FixAtoms
        if abs(energies[-2] - energies[-1]) <= 1e-6:
            break
        state = step_fn(state=state, model=lj_model)
        energies.append(state.energy.item())
    else:
        raise AssertionError(f"{optimizer} did not converge in 5000 steps")

    assert not torch.allclose(state.positions, initial_positions)
    if constraint_type == "fix_atoms":
        assert torch.equal(state.positions[fixed_idx], initial_positions[fixed_idx])
    else:
        coms = [
            get_centers_of_mass(positions, state.masses, state.system_idx, 1)
            for positions in (initial_positions, state.positions)
        ]
        torch.testing.assert_close(coms[1], coms[0], rtol=0, atol=1e-11)


def test_fix_atoms_validation() -> None:
    """Test FixAtoms construction and validation."""
    # Boolean mask conversion
    mask = torch.zeros(10, dtype=torch.bool)
    mask[:3] = True
    assert FixAtoms(atom_mask=mask).atom_idx.tolist() == [0, 1, 2]
    assert FixAtoms(atom_idx=[]).atom_idx.tolist() == []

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


def test_constraint_validation_errors(
    cu_sim_state: ts.SimState,
    ar_supercell_sim_state: ts.SimState,
) -> None:
    """Test validation errors for invalid constraints."""
    # Out of bounds
    with pytest.raises(ValueError, match=r"indices from .* only has indices from 0 to"):
        cu_sim_state.constraints = [FixAtoms(atom_idx=[0, 1, 100])]
    # -1 would mean another atom once the state is split or concatenated
    with pytest.raises(ValueError, match="FixAtoms has indices from -1 to 0"):
        cu_sim_state.constraints = [FixAtoms(atom_idx=[0, -1])]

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

    # two of a type would both remove the center-of-mass DOF
    with pytest.raises(ValueError, match="Several FixCom constraints act on the same"):
        cu_sim_state.constraints = [FixCom([0]), FixCom([0])]

    class Restraint(SystemConstraint):
        """A user's constraint, of which several may act on a system."""

        def get_removed_dof(self, state: ts.SimState) -> torch.Tensor:
            return torch.zeros_like(state.n_atoms_per_system)

        def adjust_positions(
            self, state: ts.SimState, new_positions: torch.Tensor
        ) -> None:
            pass

        def adjust_forces(self, state: ts.SimState, forces: torch.Tensor) -> None:
            pass

    cu_sim_state.constraints = [Restraint([0]), Restraint([0])]
    assert len(cu_sim_state.constraints) == 2


def test_fixed_atoms_must_respect_fixed_symmetry(cu_sim_state: ts.SimState) -> None:
    """Symmetrization would average the zero displacement of a fixed atom with those of
    its equivalent atoms, so all or none of them are fixed."""
    state = ts.concatenate_states([cu_sim_state, cu_sim_state])
    symmetry = FixSymmetry.from_state(state)
    state.constraints = [symmetry, FixAtoms(atom_idx=[4, 5, 6, 7])]  # all of system 1
    partly_fixed = FixAtoms(atom_idx=[0, 1, 2, 3, 5])
    orders: list[list[Constraint]]
    orders = [[symmetry, partly_fixed], [partly_fixed, symmetry]]
    for constraints in orders:
        with pytest.raises(ValueError, match=r"keep the symmetry of systems \[1\]"):
            state.constraints = constraints
    with pytest.raises(ValueError, match="FixAtoms has indices from 0 to 100"):
        state.constraints = [symmetry, FixAtoms(atom_idx=[0, 100])]
    # free to leave the symmetric positions
    state.constraints = [
        partly_fixed,
        FixSymmetry.from_state(state, adjust_positions=False),
    ]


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
    with pytest.raises(ValueError, match=r"indices from .* only has indices from 0 to"):
        ts.SimState(**kwargs, _constraints=[FixCom([1])])


@pytest.mark.parametrize(
    ("integrator", "constraint", "n_steps"),
    [
        ("nve", FixAtoms(atom_idx=[0, 1]), 100),
        ("nvt_nose_hoover", FixCom([0]), 200),
        ("npt_langevin", FixAtoms(atom_idx=[0, 3]), 200),
        ("npt_langevin", FixCom([0]), 200),
        ("npt_nose_hoover", FixAtoms(atom_idx=[0, 3]), 200),
        ("npt_nose_hoover", FixCom([0]), 200),
    ],
)
def test_integrators_with_constraints(
    cu_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    integrator: str,
    constraint: Constraint,
    n_steps: int,
) -> None:
    """Fixed atoms and centers of mass only move along with the cell, if at all."""
    cu_sim_state.constraints = [constraint]
    initial_cell = cu_sim_state.row_vector_cell[0].clone()
    if isinstance(constraint, FixAtoms):
        initial = cu_sim_state.positions[constraint.atom_idx].clone()
    else:
        initial = get_centers_of_mass(
            cu_sim_state.positions,
            cu_sim_state.masses,
            cu_sim_state.system_idx,
            cu_sim_state.n_systems,
        )

    if integrator == "nve":
        state = ts.nve_init(cu_sim_state, lj_model, kT=KT)
        for _ in range(n_steps):
            state = ts.nve_step(state, lj_model, dt=DT)
    elif integrator == "nvt_nose_hoover":
        state = ts.nvt_nose_hoover_init(cu_sim_state, lj_model, kT=KT, dt=DT)
        for _ in range(n_steps):
            state = ts.nvt_nose_hoover_step(state, lj_model, dt=DT, kT=KT)
    else:  # NPT warns about constraints, attributed to the caller of ts.integrate
        name = "Langevin" if "langevin" in integrator else "Nosé Hoover"
        with pytest.warns(UserWarning, match=f"compatible with NPT {name}") as record:
            state = ts.integrate(
                cu_sim_state,
                lj_model,
                integrator=ts.Integrator(integrator),
                n_steps=n_steps,
                temperature=300.0,
                timestep=float(DT / MetalUnits.time),
                external_pressure=0.0,
            )
        assert {rec.filename for rec in record if "NPT" in str(rec.message)} == {__file__}

    stretch = torch.linalg.solve(initial_cell, state.row_vector_cell[0])
    assert ((stretch.diag() - 1).abs().max() > 1e-3) == integrator.startswith("npt")
    if isinstance(constraint, FixAtoms):
        final = state.positions[constraint.atom_idx]
    else:
        final = get_centers_of_mass(
            state.positions, state.masses, state.system_idx, state.n_systems
        )
    torch.testing.assert_close(final, initial @ stretch, rtol=0, atol=1e-9)


@pytest.mark.parametrize("reverse", [False, True])
def test_multiple_constraints_and_dof(
    cu_sim_state: ts.SimState, lj_model: LennardJonesModel, *, reverse: bool
) -> None:
    """Fixed atoms and a fixed center of mass hold together in either order."""
    # with unequal masses, forces that sum to zero still move the center of mass
    cu_sim_state.masses = cu_sim_state.masses * torch.linspace(
        1, 3, cu_sim_state.n_atoms, device=DEVICE
    )
    # Test DOF calculation
    n = cu_sim_state.n_atoms
    assert torch.all(cu_sim_state.get_number_of_degrees_of_freedom() == 3 * n)
    cu_sim_state.constraints = [FixAtoms(atom_idx=[0])]
    assert torch.all(cu_sim_state.get_number_of_degrees_of_freedom() == 3 * n - 3)
    both: list[Constraint] = [FixCom([0]), FixAtoms(atom_idx=[0])]
    cu_sim_state.constraints = both[::-1] if reverse else both
    assert torch.all(cu_sim_state.get_number_of_degrees_of_freedom() == 3 * n - 6)

    # Verify both constraints hold during dynamics
    initial_pos = cu_sim_state.positions[0].clone()
    initial_com = get_centers_of_mass(
        cu_sim_state.positions,
        cu_sim_state.masses,
        cu_sim_state.system_idx,
        cu_sim_state.n_systems,
    )
    state = ts.nvt_langevin_init(cu_sim_state, lj_model, kT=KT)
    for _ in range(200):
        state = ts.nvt_langevin_step(state, lj_model, dt=DT, kT=KT)
    assert torch.equal(state.positions[0], initial_pos)
    displacements = state.positions[1:] - cu_sim_state.positions[1:]
    assert displacements.norm(dim=-1).min() > 1e-4  # single components can stay near 0
    final_com = get_centers_of_mass(
        state.positions, state.masses, state.system_idx, state.n_systems
    )
    torch.testing.assert_close(final_com, initial_com, rtol=0, atol=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_fix_com_adjusts_only_movable_atoms(
    ar_double_sim_state: ts.SimState, *, reverse: bool, device: str
) -> None:
    """FixCom leaves fixed atoms to FixAtoms, also in a system without movable atoms."""
    if device != "cpu" and not getattr(torch, device).is_available():
        pytest.skip(f"{device} not available")
    dtype, atol = (torch.float32, 1e-3) if device == "mps" else (DTYPE, 1e-11)
    state = ar_double_sim_state.to(torch.device(device), dtype)
    n_first = int(state.n_atoms_per_system[0])
    scale = torch.linspace(1, 3, state.n_atoms, dtype=dtype, device=state.device)
    scale[-1] = 0  # massless atoms shift along
    state.masses = state.masses * scale
    both: list[Constraint] = [FixCom([0, 1]), FixAtoms(atom_idx=list(range(n_first + 2)))]
    state.constraints = both[::-1] if reverse else both
    movable = slice(n_first + 2, None)
    masses = state.masses[movable, None]
    generator = torch.Generator(device=state.device).manual_seed(0)
    update = torch.randn(
        state.positions.shape, dtype=dtype, device=state.device, generator=generator
    )

    positions, momenta, forces = state.positions + update, update.clone(), update.clone()
    for constraint in state.constraints:
        constraint.adjust_positions(state, positions)
        constraint.adjust_momenta(state, momenta)
        constraint.adjust_forces(state, forces)

    for adjusted, weights in (
        (positions - state.positions, masses),
        (momenta, 1),
        (forces, masses),
    ):
        assert not adjusted[: n_first + 2].any()
        net = (adjusted[movable] * weights).sum(dim=0)
        torch.testing.assert_close(net, torch.zeros_like(net), rtol=0, atol=atol)
    com_shift = (positions - state.positions - update)[movable]
    assert com_shift.abs().min() > 0
    torch.testing.assert_close(
        com_shift, com_shift[:1].expand_as(com_shift), rtol=0, atol=atol
    )


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_constraints_follow_state_device(
    ar_double_sim_state: ts.SimState, device: str
) -> None:
    """Constraints built on the CPU work on states on any device, however set."""
    if device != "cpu" and not getattr(torch, device).is_available():
        pytest.skip(f"{device} not available")
    state = ar_double_sim_state.to(torch.device(device), torch.float32)
    n_first = int(state.n_atoms_per_system[0])
    fix_atoms, fix_com = FixAtoms([n_first + 1, 0]), FixCom([1])
    identity = torch.eye(3, dtype=torch.float64)[None]
    fix_symmetry = FixSymmetry([identity], [torch.arange(n_first)[None]])
    constraints: list[Constraint] = [fix_atoms, fix_com, fix_symmetry]
    state.constraints = constraints
    attrs: dict[str, Any] = state.attributes | {"_constraints": constraints}
    built = ts.SimState(**attrs)

    first, second = state.split()
    joined = ts.concatenate_states([second, first])
    for result, atoms in (
        (state, [n_first + 1, 0]),
        (built, [n_first + 1, 0]),
        (first, [0]),
        (second, [1]),
        (state[1], [1]),
        (state.clone().pop([0])[0], [0]),
        (joined, [1, n_first]),
    ):
        tensors = []
        for constraint in result.constraints:
            for value in vars(constraint).values():
                tensors += value if isinstance(value, list) else [value]
            if isinstance(constraint, FixAtoms):
                assert constraint.atom_idx.tolist() == atoms
            if isinstance(constraint, FixSymmetry):
                assert constraint.rotations[0].dtype == state.dtype
        devices = {val.device for val in tensors if isinstance(val, torch.Tensor)}
        assert devices == {state.device}

    # the caller's constraints stay as they were
    assert fix_symmetry.rotations[0].dtype == torch.float64
    assert fix_atoms.atom_idx.device.type == fix_com.system_idx.device.type == "cpu"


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
    npt_nh = ts.npt_nose_hoover_init(nvt_nh, lj_model, kT=KT, dt=DT)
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
        ts.npt_langevin_init,
        ts.npt_nose_hoover_init,
        ts.npt_crescale_init,
    ],
)
def test_md_init_samples_momenta_through_constraints(
    cu_sim_state: ts.SimState, lj_model: LennardJonesModel, init_fn: Callable
) -> None:
    """Fixed atoms start at rest, mobile ones keep their sample without COM removal."""
    cu_sim_state.seed(7)
    # an unconstrained Langevin state keeps the raw Maxwell-Boltzmann sample
    raw = sample_momenta(cu_sim_state.clone(), KT, MDState)
    cu_sim_state.constraints = [FixAtoms(atom_idx=[0, 1])]
    # barostats move all atoms with the cell
    is_npt = init_fn in {
        ts.npt_langevin_init,
        ts.npt_nose_hoover_init,
        ts.npt_crescale_init,
    }
    warns = pytest.warns(UserWarning, match="Constraints are present")
    with warns if is_npt else contextlib.nullcontext():
        state = md_init(init_fn, state=cu_sim_state, model=lj_model, kT=KT, dt=DT)
    momenta = state.momenta
    assert torch.all(momenta[:2] == 0)
    assert raw[:2].abs().min() > 0
    torch.testing.assert_close(momenta[2:], raw[2:], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("constraint_list", "removed_dof"),
    [
        ([], 0),
        ([FixAtoms(atom_idx=[0, 1])], 6),
        ([FixCom([0])], 3),
        ([FixCom([0]), FixAtoms(atom_idx=[0])], 6),
    ],
)
def test_count_degrees_of_freedom_single_system(
    cu_sim_state: ts.SimState, constraint_list: list[Constraint], removed_dof: int
) -> None:
    """count_degrees_of_freedom returns per-system tensor for one system."""
    dof = count_degrees_of_freedom(cu_sim_state, constraint_list)
    assert dof.tolist() == [3 * cu_sim_state.n_atoms - removed_dof]


@pytest.mark.parametrize(
    ("make_constraints", "removed_dof"),
    [
        (lambda _n_atoms_0: None, [0, 0]),
        (lambda _n_atoms_0: [FixCom([0])], [3, 0]),
        (lambda n_atoms_0: [FixCom([0, 1]), FixAtoms(atom_idx=[0, n_atoms_0])], [6, 6]),
    ],
    ids=["unconstrained", "fix_com_one_system", "fix_com_and_atoms_both_systems"],
)
def test_count_degrees_of_freedom_multi_system(
    mixed_double_sim_state: ts.SimState,
    make_constraints: Callable[[int], list[Constraint] | None],
    removed_dof: list[int],
) -> None:
    """count_degrees_of_freedom only changes the systems a constraint targets."""
    n_atoms_per_system = mixed_double_sim_state.n_atoms_per_system
    constraint_list = make_constraints(int(n_atoms_per_system[0]))
    expected_dof = 3 * n_atoms_per_system - torch.tensor(removed_dof, device=DEVICE)
    dof = count_degrees_of_freedom(mixed_double_sim_state, constraint_list)
    assert torch.equal(dof, expected_dof)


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


def test_count_degrees_of_freedom_helper_clamps_but_state_method_raises(
    cu_sim_state: ts.SimState,
) -> None:
    """Helper clamps zero DOF while SimState method rejects non-positive DOF."""
    all_atom_indices = torch.arange(cu_sim_state.n_atoms, device=cu_sim_state.device)
    constraint_list: list[Constraint] = [FixAtoms(atom_idx=all_atom_indices), FixCom([0])]
    assert count_degrees_of_freedom(cu_sim_state, constraint_list).tolist() == [0]

    cu_sim_state.constraints = constraint_list
    with pytest.raises(ValueError, match=r"cannot be zero or negative.*systems \[0\]"):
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
    with pytest.raises(ValueError, match=r"indices from .* only has indices from 0 to"):
        count_degrees_of_freedom(cu_sim_state, invalid_constraints)


@pytest.mark.parametrize("constraint_type", ["fix_atoms", "fix_com"])
@pytest.mark.parametrize("cell_filter", list(ts.CellFilter))
@pytest.mark.parametrize("optimizer", list(OPTIMIZERS))
def test_cell_optimization_with_constraints(
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    cell_filter: ts.CellFilter,
    optimizer: str,
    constraint_type: str,
) -> None:
    """Fixed atoms and a fixed center of mass follow the relaxing cell at fixed
    fractional coordinates, as in ASE."""
    sim_state = ar_supercell_sim_state
    sim_state.positions += torch.randn_like(sim_state.positions) * 0.05
    # with unequal masses, forces that sum to zero still move the center of mass
    sim_state.masses = sim_state.masses * torch.linspace(
        1, 3, sim_state.n_atoms, device=DEVICE
    )
    fixed_idx = [0, 1]
    is_fix_atoms = constraint_type == "fix_atoms"
    sim_state.constraints = [
        FixAtoms(atom_idx=fixed_idx) if is_fix_atoms else FixCom([0])
    ]
    init_fn, settings, step_fn = OPTIMIZERS[optimizer]
    if optimizer.endswith("fire"):  # smaller max time step for FIRE
        settings = settings | {"dt_max": 0.1}
    state = init_fn(sim_state, lj_model, cell_filter=cell_filter, **settings)
    initial_energy, initial_cell = state.energy.clone(), state.cell.clone()

    def constrained_frac() -> torch.Tensor:
        if is_fix_atoms:
            positions = state.positions[fixed_idx]
        else:
            positions = get_centers_of_mass(
                state.positions, state.masses, state.system_idx, state.n_systems
            )
        return torch.linalg.solve(state.cell[0], positions.T)

    initial_frac = constrained_frac()
    for _ in range(50):
        state = step_fn(state=state, model=lj_model)

    assert state.energy < initial_energy
    assert (state.cell - initial_cell).abs().max() > 1e-4
    if is_fix_atoms:
        assert torch.all(state.forces[fixed_idx] == 0)
    torch.testing.assert_close(constrained_frac(), initial_frac, rtol=0, atol=1e-12)


def test_batched_constraints(ar_double_sim_state: ts.SimState) -> None:
    """Test system-specific constraints in batched states."""
    s1, s2 = ar_double_sim_state.split()
    s1.constraints = [FixAtoms(atom_idx=[0, 1])]
    s2.constraints = [FixCom([0])]
    combined = ts.concatenate_states([s1, s2])
    assert len(combined.constraints) == 2
    assert isinstance(combined.constraints[0], FixAtoms)
    assert combined.constraints[0].atom_idx.tolist() == [0, 1]
    assert isinstance(combined.constraints[1], FixCom)
    assert combined.constraints[1].system_idx.tolist() == [1]


def test_constraints_with_non_pbc(lj_model: LennardJonesModel) -> None:
    """Test constraints work with non-periodic boundaries."""
    state = ts.SimState(
        positions=torch.tensor(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            dtype=DTYPE,
            device=DEVICE,
        ),
        masses=torch.ones(4, dtype=DTYPE, device=DEVICE) * 39.948,
        cell=torch.eye(3, dtype=DTYPE, device=DEVICE).unsqueeze(0) * 10.0,
        pbc=False,
        atomic_numbers=torch.full((4,), 18, dtype=torch.long, device=DEVICE),
        system_idx=torch.zeros(4, dtype=torch.long, device=DEVICE),
    )
    state.constraints = [FixCom([0])]
    initial = get_centers_of_mass(
        state.positions, state.masses, state.system_idx, state.n_systems
    )
    md_state = ts.nve_init(
        state, lj_model, kT=torch.tensor(100.0, dtype=DTYPE, device=DEVICE)
    )
    for _ in range(100):
        md_state = ts.nve_step(
            md_state, lj_model, dt=torch.tensor(0.001, dtype=DTYPE, device=DEVICE)
        )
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
    cu_sim_state.constraints = [FixAtoms(atom_idx=[0, 1, 2])]
    state = ts.nvt_langevin_init(cu_sim_state, lj_model, kT=KT)
    temps = []
    for _ in range(4000):
        state = ts.nvt_langevin_step(state, lj_model, dt=DT, kT=KT)
        temps.append(state.calc_kT() / MetalUnits.temperature)
    avg = torch.mean(torch.stack(temps)[500:])
    assert abs(avg - 300) / 300 < 0.30


def test_system_constraint_update_and_select() -> None:
    """Test select_constraint and split for SystemConstraint."""
    constraint = FixCom([0, 1, 2])
    # dropping system 1 renumbers systems [0, 2] -> [0, 1]
    atom_mask = torch.ones(10, dtype=torch.bool)
    system_mask = torch.tensor([True, False, True])
    updated_constraint = constraint.select_constraint(atom_mask, system_mask)
    assert updated_constraint is not None
    assert updated_constraint.system_idx.tolist() == [0, 1]

    # every constrained system is renumbered to 0, an unconstrained one gives None
    split = FixCom([2, 0]).split(torch.tensor([5, 1, 4]))
    assert [con and con.system_idx.tolist() for con in split] == [[0], None, [0]]


def test_atom_indexed_constraint_update_and_select() -> None:
    """Test select_constraint and split for AtomConstraint."""
    constraint = FixAtoms(atom_idx=[0, 1, 5, 8])
    # dropping atom 4 shifts the indices above it down by 1
    atom_mask = torch.tensor([True, True, True, True, False, True, True, True, True])
    system_mask = torch.ones(2, dtype=torch.bool)
    updated_constraint = constraint.select_constraint(atom_mask, system_mask)
    assert updated_constraint is not None
    assert updated_constraint.atom_idx.tolist() == [0, 1, 4, 7]

    # atoms are renumbered from the first one of their system and keep their order,
    # systems without fixed atoms give None
    split = FixAtoms([8, 5, 0, 1, 4]).split(torch.tensor([5, 3, 1, 2]))
    assert [con and con.atom_idx.tolist() for con in split] == [
        [0, 1, 4],
        [0],
        [0],
        None,
    ]
    # not views of the whole batch's indices, which every copy would duplicate
    sizes = [con.atom_idx.untyped_storage().nbytes() for con in split if con]
    assert sizes == [3 * 8, 8, 8]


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

    forces = torch.ones(sliced.n_atoms, 3, dtype=DTYPE, device=DEVICE)
    constraint.adjust_forces(sliced, forces)
    assert torch.all(forces[expected_atom_idx] == 0.0)
    assert torch.all(forces[:expected_atom_idx] == 1.0)
    assert torch.all(forces[expected_atom_idx + 1 :] == 1.0)


def test_slices_and_initialized_states_own_their_constraints(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """Constraints that update tensors of their own don't do so in the source state."""
    on_cpu = mixed_double_sim_state.to(torch.device("cpu"))
    constraint = FixAtoms(atom_idx=torch.arange(on_cpu.n_atoms))
    vars(constraint)["n_calls"] = torch.zeros(1)
    on_cpu.constraints = [constraint]
    for state in (on_cpu[0], on_cpu[[1, 0]], ts.initialize_state(on_cpu, DEVICE)):
        vars(state.constraints[0])["n_calls"] += 1
    assert vars(on_cpu.constraints[0])["n_calls"] == 0


def test_split_by_group_matches_indexing(
    cu_sim_state: ts.SimState, si_sim_state: ts.SimState
) -> None:
    """Groups of systems of different sizes keep their constraints."""
    state = ts.concatenate_states(
        [si_sim_state, cu_sim_state, si_sim_state, cu_sim_state, si_sim_state]
    )
    state.group_idx = torch.tensor([0, 1, 1, 2, 2], device=state.device)
    # the last atom of every system, so that any wrong offset shows
    last_atoms = state.n_atoms_per_system.cumsum(0) - 1
    state.constraints = [FixAtoms(last_atoms), FixCom([0, 2, 4])]
    for group, systems in zip(
        _split_state(state, by="group"), ([0], [1, 2], [3, 4]), strict=True
    ):
        fix_atoms, fix_com = group.constraints
        expected_atoms, expected_com = state[systems].constraints
        assert isinstance(fix_atoms, FixAtoms)
        assert isinstance(fix_com, FixCom)
        assert isinstance(expected_atoms, FixAtoms)
        assert isinstance(expected_com, FixCom)
        assert torch.equal(fix_atoms.atom_idx, expected_atoms.atom_idx)
        assert torch.equal(fix_atoms.atom_idx, group.n_atoms_per_system.cumsum(0) - 1)
        assert torch.equal(fix_com.system_idx, expected_com.system_idx)


def test_merge_constraints(mixed_double_sim_state: ts.SimState) -> None:
    """Test merge_constraints combines constraints from multiple systems."""
    s1, s2 = mixed_double_sim_state.split()
    n_atoms_s1, n_atoms_s2 = s1.n_atoms, s2.n_atoms
    s1_constraints = [FixAtoms(atom_idx=[0, 1]), FixCom([0])]
    s2_constraints = [FixAtoms(atom_idx=[2, 3]), FixCom([0])]

    merged_constraints = merge_constraints(
        [s1_constraints, s2_constraints], torch.tensor([n_atoms_s1, n_atoms_s2])
    )
    fix_atoms, fix_com = merged_constraints
    assert isinstance(fix_atoms, FixAtoms)
    assert isinstance(fix_com, FixCom)
    # atom indices of the second state are offset by the atoms of the first
    expected_atom_indices = [0, 1, 2 + n_atoms_s1, 3 + n_atoms_s1]
    assert fix_atoms.atom_idx.tolist() == expected_atom_indices
    # one COM system per state
    assert fix_com.system_idx.tolist() == [0, 1]

    # three states
    merged_constraints = merge_constraints(
        [s1_constraints, s2_constraints, [FixAtoms(atom_idx=[0])]],
        torch.tensor([n_atoms_s1, n_atoms_s2, n_atoms_s1]),
    )
    fix_atoms = next(c for c in merged_constraints if isinstance(c, FixAtoms))
    expected_atom_indices = [
        0,
        1,
        2 + n_atoms_s1,
        3 + n_atoms_s1,
        0 + n_atoms_s1 + n_atoms_s2,
    ]
    assert fix_atoms.atom_idx.tolist() == expected_atom_indices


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
    # distinct rotations (identity, -identity) to tell the systems apart
    rot0, rot1 = (
        torch.eye(3, dtype=DTYPE, device=DEVICE)[None],
        -torch.eye(3, dtype=DTYPE, device=DEVICE)[None],
    )
    symm_maps = [
        torch.arange(int(n_atoms), device=DEVICE)[None]
        for n_atoms in state.n_atoms_per_system
    ]
    state.constraints = [
        FixSymmetry([rot0, rot1], symm_maps, torch.tensor([0, 1], device=DEVICE))
    ]

    sliced = state[[1, 0]]
    assert len(sliced.constraints) == 1
    c = sliced.constraints[0]
    assert isinstance(c, FixSymmetry)

    # rotations keep their order, system_idx is remapped: output system 0 (old
    # system 1) must use rot1 and output system 1 (old system 0) rot0
    si_to_ci = {si.item(): ci for ci, si in enumerate(c.system_idx)}
    assert torch.equal(c.rotations[si_to_ci[0]], rot1)
    assert torch.equal(c.rotations[si_to_ci[1]], rot0)


def test_fix_com_system_idx_remapped_on_reordered_slice(
    mixed_double_sim_state: ts.SimState,
) -> None:
    """Slicing with reversed system order must remap FixCom's system_idx
    so it still targets the correct output systems.
    """
    state = mixed_double_sim_state  # 2 systems
    # reversing the system order makes old system 0 output system 1
    state.constraints = [FixCom(system_idx=torch.tensor([0]))]
    sliced = state[[1, 0]]
    assert len(sliced.constraints) == 1
    c = sliced.constraints[0]
    assert isinstance(c, FixCom)
    assert c.system_idx.tolist() == [1]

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
        assert c.atom_idx.tolist() == indices.tolist()
        # dtype change should not affect integer indices, but the constraint
        # object must be a distinct copy
        assert c is not ar_supercell_sim_state.constraints[0]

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
