"""Tests for the FixSymmetry constraint."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixSymmetry as ASEFixSymmetry
from ase.spacegroup import crystal
from ase.spacegroup.symmetrize import refine_symmetry as ase_refine_symmetry
from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.constraints import Constraint, FixAtoms, FixCom, FixSymmetry
from torch_sim.integrators.md import sample_momenta
from torch_sim.integrators.nve import NVEState
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.optimizers.cell_filters import deform_grad
from torch_sim.optimizers.fire import fire_init, fire_step
from torch_sim.optimizers.lbfgs import lbfgs_init, lbfgs_step
from torch_sim.symmetrize import get_symmetry_datasets
from torch_sim.units import MetalUnits


pytest.importorskip("moyopy")
pytest.importorskip("spglib")  # needed by ASE's FixSymmetry

SPACEGROUPS = {"fcc": 225, "hcp": 194, "diamond": 227, "bcc": 229, "p6bar": 174}
MAX_STEPS = 30
SYMPREC = 0.01
REPEATS = 2
KT = torch.tensor(300 * MetalUnits.temperature, dtype=DTYPE)


def make_structure(name: str, repeats: int = REPEATS) -> Atoms:
    """Create a test structure by name (fcc/hcp/diamond/bcc/p6bar + _rotated suffix)."""
    base = name.replace("_rotated", "")
    builders = {
        "fcc": lambda: bulk("Cu", "fcc", a=3.6),
        "hcp": lambda: bulk("Ti", "hcp", a=2.95, c=4.68),
        "diamond": lambda: bulk("Si", "diamond", a=5.43),
        "bcc": lambda: bulk("Al", "bcc", a=4 / np.sqrt(3), cubic=True),
        "p6bar": lambda: crystal(
            "Si",
            [(0.3, 0.1, 0.25)],
            spacegroup=174,
            cellpar=[3.0, 3.0, 5.0, 90, 90, 120],
        ),
    }
    atoms = builders[base]()
    # make a supercell to exaggerate the impact of symmetry breaking noise
    atoms = atoms.repeat([repeats, repeats, repeats])
    if "_rotated" in name:
        rotation_product = np.eye(3)
        for axis_idx in range(3):
            axes = list(range(3))
            axes.remove(axis_idx)
            row_idx, col_idx = axes
            rot_mat = np.eye(3)
            theta = 0.1 * (axis_idx + 1)
            rot_mat[row_idx, row_idx] = np.cos(theta)
            rot_mat[col_idx, col_idx] = np.cos(theta)
            rot_mat[row_idx, col_idx] = np.sin(theta)
            rot_mat[col_idx, row_idx] = -np.sin(theta)
            rotation_product = np.dot(rotation_product, rot_mat)
        atoms.set_cell(atoms.cell @ rotation_product, scale_atoms=True)
    return atoms


def make_state(*names: str, repeats: int = REPEATS) -> ts.SimState:
    """Batched SimState of the named test structures."""
    return ts.io.atoms_to_state(
        [make_structure(name, repeats) for name in names], DEVICE, DTYPE
    )


def make_compressed_state(*names: str) -> ts.SimState:
    """State with FixSymmetry attached, then cell and positions compressed by 5%."""
    state = make_state(*names)
    state.constraints = [FixSymmetry.from_state(state, symprec=SYMPREC)]
    state.cell = state.cell * 0.95
    state.positions = state.positions * 0.95
    return state


@pytest.fixture
def fcc_diamond() -> tuple[ts.SimState, FixSymmetry]:
    """Batched FCC + diamond state and its FixSymmetry constraint."""
    state = make_state("fcc", "diamond")
    return state, FixSymmetry.from_state(state, symprec=SYMPREC)


@pytest.fixture
def model() -> LennardJonesModel:
    """LJ model for testing."""
    return LennardJonesModel(
        sigma=1.0,
        epsilon=0.05,
        cutoff=6.0,
        compute_stress=True,
        dtype=DTYPE,
        device=DEVICE,
    )


class NoisyModelWrapper(ModelInterface):
    """Wrapper that adds Weibull-distributed noise to forces and stress.

    Uses Weibull noise (heavy-tailed) rather than Gaussian so that occasional
    large perturbations can break symmetry in negative-control tests. This
    also better mimics real ML potential errors, which have heavy tails.

    With ``symmetry_breaking_only`` the symmetric part of the noise is removed, so
    FixSymmetry cancels it exactly.
    """

    model: LennardJonesModel
    noise_scale: float
    concentration: float

    def __init__(
        self,
        model: LennardJonesModel,
        noise_scale: float = 1e-1,
        concentration: float = 1.0,
        *,
        symmetry_breaking_only: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.noise_scale = noise_scale
        self.concentration = concentration
        self._device = model.device
        self._dtype = model.dtype
        self._compute_stress = model.compute_stress
        self._compute_forces = model.compute_forces
        self.symmetry_breaking_only = symmetry_breaking_only

    def forward(self, state: ts.SimState, **kwargs: object) -> dict[str, torch.Tensor]:
        """Forward pass with added Weibull noise."""
        results = self.model(state, **kwargs)
        for key in ("forces", "stress"):  # noqa: PLR1702
            if key in results:
                shape = results[key].shape
                # Random direction on the unit sphere (per element for stress)
                direction = state.randn(shape)
                direction = direction / torch.norm(direction, dim=-1, keepdim=True).clamp(
                    min=1e-12
                )
                # Weibull magnitude via inverse CDF: scale * (-ln(U))^(1/k)
                u = state.rand((shape[0],))
                magnitudes = self.noise_scale * (-torch.log(u)).pow(
                    1.0 / self.concentration
                )
                if key == "forces":
                    noise = magnitudes.unsqueeze(-1) * direction
                else:
                    noise = magnitudes.view(-1, 1, 1) * direction
                if self.symmetry_breaking_only:
                    symmetric = noise.to(results[key].dtype, copy=True)
                    for constraint in state.constraints:
                        if isinstance(constraint, FixSymmetry):
                            if key == "forces":
                                constraint.adjust_forces(state, symmetric)
                            else:
                                constraint.adjust_stress(state, symmetric)
                    noise = noise - symmetric
                results[key] = results[key] + noise
        return results


@pytest.fixture
def noisy_lj_model(model: LennardJonesModel) -> NoisyModelWrapper:
    """LJ model with noise added to forces/stress."""
    return NoisyModelWrapper(model, noise_scale=5e-1, concentration=1.0)


@pytest.fixture
def symmetry_breaking_lj_model() -> NoisyModelWrapper:
    """LJ model with sigma near the hcp neighbor distance, so the strained cells feel
    real forces, and large noise that FixSymmetry removes exactly.
    """
    model = LennardJonesModel(
        sigma=2.5,
        epsilon=0.05,
        cutoff=6.0,
        compute_stress=True,
        dtype=DTYPE,
        device=DEVICE,
    )
    return NoisyModelWrapper(
        model, noise_scale=5e-1, concentration=1.0, symmetry_breaking_only=True
    )


@pytest.fixture
def p6bar_both_constraints() -> tuple[ts.SimState, FixSymmetry, Atoms, ASEFixSymmetry]:
    """P-6 structure with both TorchSim and ASE constraints (shared setup)."""
    atoms = make_structure("p6bar")
    state = ts.io.atoms_to_state(atoms, DEVICE, DTYPE)
    ts_constraint = FixSymmetry.from_state(state, symprec=SYMPREC)
    ase_atoms = atoms.copy()
    ase_refine_symmetry(ase_atoms, symprec=SYMPREC)
    ase_constraint = ASEFixSymmetry(ase_atoms, symprec=SYMPREC)
    return state, ts_constraint, ase_atoms, ase_constraint


def run_optimization_check_symmetry(
    state: ts.SimState,
    model: ModelInterface,
    constraint: FixSymmetry | None = None,
    *,
    adjust_cell: bool = True,
    max_steps: int = MAX_STEPS,
    force_tol: float = 0.001,
) -> tuple[int, int]:
    """Run FIRE optimization and return initial/final space group numbers."""
    initial = get_symmetry_datasets(state, SYMPREC)[0].number
    if constraint is not None:
        state.constraints = [constraint]
    cell_filter = ts.CellFilter.frechet if adjust_cell else None
    convergence_fn = ts.generate_force_convergence_fn(
        force_tol=force_tol,
        include_cell_forces=adjust_cell,
    )
    final_state = ts.optimize(
        system=state,
        model=model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=convergence_fn,
        cell_filter=cell_filter,
        max_steps=max_steps,
        steps_between_swaps=1,
    )
    return initial, get_symmetry_datasets(final_state, SYMPREC)[0].number


class TestFixSymmetryCreation:
    """Tests for FixSymmetry creation and basic behavior."""

    def test_from_state_batched(self, fcc_diamond: tuple) -> None:
        """Batched state with FCC + diamond gets correct ops, atom counts, and DOF."""
        state, constraint = fcc_diamond
        assert len(constraint.rotations) == 2
        n_ops = 48 * REPEATS**3  # cubic x supercell translations
        assert constraint.rotations[0].shape[0] == n_ops
        assert constraint.symm_maps[0].shape == (n_ops, REPEATS**3)
        assert constraint.symm_maps[1].shape == (n_ops, 2 * REPEATS**3)
        # symmetry holds every atom of these crystals in place
        n_dof = 3 * state.n_atoms_per_system
        assert constraint.get_removed_dof(state).tolist() == n_dof.tolist()

    def test_p1_identity_is_noop(self) -> None:
        """P1 structure has 1 op and symmetrization is a no-op for forces and stress."""
        atoms = Atoms(
            "SiGe",
            positions=[[0.1, 0.2, 0.3], [1.1, 0.9, 1.3]],
            cell=[[3.0, 0.1, 0.2], [0.15, 3.5, 0.1], [0.2, 0.15, 4.0]],
            pbc=True,
        )
        state = ts.io.atoms_to_state(atoms, DEVICE, DTYPE)
        constraint = FixSymmetry.from_state(state, symprec=SYMPREC)
        assert constraint.rotations[0].shape[0] == 1

        forces = torch.randn(2, 3, dtype=DTYPE, device=DEVICE)
        orig_forces = forces.clone()
        constraint.adjust_forces(state, forces)
        assert torch.allclose(forces, orig_forces, atol=1e-10)

        stress = torch.randn(1, 3, 3, dtype=DTYPE, device=DEVICE)
        stress = (stress + stress.mT) / 2
        orig_stress = stress.clone()
        constraint.adjust_stress(state, stress)
        assert torch.allclose(stress, orig_stress, atol=1e-10)

    @pytest.mark.parametrize("refine", [True, False])
    def test_from_state_refine_symmetry(self, *, refine: bool) -> None:
        """refine=False leaves perturbed positions as-is; refine=True moves them."""
        atoms = make_structure("fcc")
        rng = np.random.default_rng(42)
        atoms.positions += rng.standard_normal(atoms.positions.shape) * 0.001
        state = ts.io.atoms_to_state(atoms, DEVICE, DTYPE)
        orig_pos = state.positions.clone()
        FixSymmetry.from_state(state, symprec=SYMPREC, refine_symmetry_state=refine)
        assert torch.allclose(state.positions, orig_pos) != refine

    @pytest.mark.parametrize("structure_name", ["fcc", "hcp", "diamond", "p6bar"])
    def test_refine_symmetry_produces_correct_spacegroup(
        self,
        structure_name: str,
    ) -> None:
        """Perturbed structure recovers correct spacegroup after refinement."""
        atoms = make_structure(structure_name)
        rng = np.random.default_rng(42)
        atoms.positions += rng.standard_normal(atoms.positions.shape) * 0.001
        state = ts.io.atoms_to_state(atoms, DEVICE, DTYPE)
        FixSymmetry.from_state(state, symprec=SYMPREC)  # refines state in place

        datasets = get_symmetry_datasets(state, symprec=1e-4)
        assert datasets[0].number == SPACEGROUPS[structure_name]

    def test_cubic_forces_vanish(self, fcc_diamond: tuple) -> None:
        """Asymmetric force on cubic atoms symmetrizes to zero."""
        state, constraint = fcc_diamond
        n_atoms = state.positions.shape[0]
        # Random asymmetric forces on all atoms
        forces = state.randn((n_atoms, 3))
        constraint.adjust_forces(state, forces)
        # All FCC atoms (first REPEATS**3) should have zero forces
        n_fcc = REPEATS**3
        assert torch.allclose(
            forces[:n_fcc], torch.zeros(n_fcc, 3, dtype=DTYPE, device=DEVICE), atol=1e-10
        )

    def test_large_deformation_clamped(self) -> None:
        """Per-step deformation > 0.25 is clamped rather than rejected."""
        state = make_state("fcc")
        constraint = FixSymmetry.from_state(state, symprec=SYMPREC)
        orig_cell = state.cell.clone()
        new_cell = state.cell.clone() * 1.5  # 50% strain, well over 0.25
        constraint.adjust_cell(state, new_cell)
        # Cell should have changed (not rejected) but less than requested
        assert not torch.allclose(new_cell, orig_cell * 1.5, atol=1e-6)
        # Per-step clamp limits single-step strain to 0.25
        identity = torch.eye(3, dtype=DTYPE, device=DEVICE)
        cur_cell = state.row_vector_cell[0]
        strain = torch.linalg.solve(cur_cell, new_cell[0].mT) - identity
        assert torch.abs(strain).max().item() <= 0.25 + 1e-6

    def test_nan_deformation_raises(self) -> None:
        """NaN in proposed cell raises RuntimeError instead of propagating."""
        state = make_state("fcc")
        constraint = FixSymmetry.from_state(state, symprec=SYMPREC)
        new_cell = state.cell.clone()
        new_cell[0, 0, 0] = float("nan")
        with pytest.raises(RuntimeError, match="singular or ill-conditioned"):
            constraint.adjust_cell(state, new_cell)

    def test_cell_steps_are_limited_per_system(self) -> None:
        """One system's large or broken cell step leaves the others' steps alone."""
        state = make_state("fcc", "hcp", "diamond")
        constraint = FixSymmetry.from_state(state, symprec=SYMPREC)
        scales = torch.tensor([1.5, 1.1, 0.5], dtype=DTYPE, device=DEVICE)
        new_cell = state.cell * scales[:, None, None]
        constraint.adjust_cell(state, new_cell)
        limited = torch.tensor([1.25, 1.1, 0.75], dtype=DTYPE, device=DEVICE)
        expected = state.cell * limited[:, None, None]
        torch.testing.assert_close(new_cell, expected, rtol=0, atol=1e-13)
        new_cell[1, 0, 0] = torch.inf
        with pytest.raises(RuntimeError, match=r"systems \[1\]"):
            constraint.adjust_cell(state, new_cell)

    def test_operations_must_form_a_group(self) -> None:
        """Averages over other sets of operations would leave no symmetry."""
        state = make_state("hcp")
        full = FixSymmetry.from_state(state, symprec=SYMPREC)
        full.adjust_forces(state, torch.ones_like(state.positions))
        partial = FixSymmetry([full.rotations[0][1:]], [full.symm_maps[0][1:]])
        # the same for operations that are assigned later
        full.rotations, full.symm_maps = partial.rotations, partial.symm_maps
        # no atom changes place here, but a 90 degree rotation needs the other three
        rotations = torch.eye(3, dtype=DTYPE, device=DEVICE).repeat(2, 1, 1)
        rotations[1, :2, :2] = rotations.new_tensor([[0, -1], [1, 0]])
        single_atom = ts.io.atoms_to_state(bulk("Po", "sc", a=3.3), DEVICE, DTYPE)
        symm_map = torch.zeros(2, 1, dtype=torch.long, device=DEVICE)
        for crystal_state, constraint in (
            (state, partial),
            (state, full),
            (single_atom, FixSymmetry([rotations], [symm_map])),
        ):
            with pytest.raises(ValueError, match="don't form a group"):
                constraint.adjust_forces(
                    crystal_state, torch.ones_like(crystal_state.positions)
                )

    def test_operations_must_match_the_atoms(self) -> None:
        """Operations of another crystal are rejected when they are attached."""
        state = make_state("fcc", "hcp")
        constraint = FixSymmetry.from_state(state, symprec=SYMPREC)
        constraint.system_idx = constraint.system_idx.flip(0)
        with pytest.raises(ValueError, match=r"maps \[8, 16\] atoms .* \[16, 8\]"):
            state.constraints = [constraint]

    def test_init_mismatched_lengths_raises(self) -> None:
        """Mismatched rotations/symm_maps lengths raise ValueError."""
        rots = [torch.eye(3).unsqueeze(0)]
        smaps = [torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 2, dtype=torch.long)]
        with pytest.raises(ValueError, match="length mismatch"):
            FixSymmetry(rots, smaps)

    @pytest.mark.parametrize("method", ["adjust_positions", "adjust_cell"])
    def test_adjust_skipped_when_disabled(self, method: str) -> None:
        """adjust_positions=False / adjust_cell=False leaves data unchanged."""
        state = make_state("fcc")
        constraint = FixSymmetry.from_state(state, symprec=SYMPREC, **{method: False})
        if method == "adjust_positions":
            data = state.positions.clone() + 0.1
        else:
            data = state.cell.clone() * 1.01
        expected = data.clone()
        getattr(constraint, method)(state, data)
        assert torch.equal(data, expected)


class TetherModel(ModelInterface):
    """Springs that tie every atom to a site, also in states with constraints."""

    conserves_momentum = False

    def __init__(self, sites: torch.Tensor, spring_constant: float) -> None:
        super().__init__()
        self._device, self._dtype = sites.device, sites.dtype
        self._compute_forces, self._compute_stress = True, False
        self.sites, self.spring_constant = sites.clone(), spring_constant

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return the spring energies and forces."""
        forces = self.spring_constant * (self.sites - state.positions)
        atom_energies = forces.square().sum(-1) / (2 * self.spring_constant)
        energy = torch.zeros(state.n_systems, dtype=self.dtype, device=self.device)
        energy.index_add_(0, state.system_idx, atom_energies)
        return {"energy": energy, "forces": forces}


def make_free_state() -> ts.SimState:
    """Crystals of 6, 6, 4 and 9 atoms whose symmetry leaves 1, 9, 2 and 9 displacements
    free, and their centers of mass 0, 3, 1 and 3 directions to move in."""
    rutile = crystal(
        ["Ti", "O"],
        [(0, 0, 0), (0.3, 0.3, 0)],
        spacegroup=136,
        cellpar=[4.6, 4.6, 2.95, 90, 90, 90],
    )
    # repeated below, so that translations are its only symmetry
    translated = Atoms(
        ["Si", "Ge", "Si"],
        scaled_positions=[[0.1, 0.2, 0.3], [0.4, 0.3, 0.6], [0.7, 0.85, 0.05]],
        cell=[4.0, 5.0, 6.0, 80, 95, 105],
        pbc=True,
    )
    wurtzite = bulk("ZnO", "wurtzite", a=3.25, c=5.2)
    return ts.io.atoms_to_state(
        [rutile, translated.repeat((2, 1, 1)), wurtzite, translated.repeat((1, 3, 1))],
        DEVICE,
        DTYPE,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_batch_matches_average_over_operations(dtype: torch.dtype) -> None:
    """A mixed batch in any order gets each system's plain average over its operations."""
    state = ts.concatenate_states([make_state("p6bar", "hcp"), make_free_state()])
    every = FixSymmetry.from_state(state, symprec=SYMPREC)
    order = [4, 0, 5, 2, 1]  # system 3 is unconstrained
    constraint = FixSymmetry(
        [every.rotations[idx] for idx in order],
        [every.symm_maps[idx] for idx in order],
        torch.tensor(order, device=DEVICE),
    ).to(dtype=dtype)
    state = state.to(dtype=dtype)
    generator = torch.Generator().manual_seed(0)
    vectors, stress = (
        torch.randn(shape, generator=generator, dtype=dtype).to(DEVICE)
        for shape in (state.positions.shape, state.cell.shape)
    )
    expected_vectors, expected_stress = vectors.clone(), stress.clone()
    for sys_idx in order:
        atoms = state.system_idx == sys_idx
        lattice = state.row_vector_cell[sys_idx]
        summed = torch.zeros_like(vectors[atoms])
        total = torch.zeros_like(lattice)
        rotations = every.rotations[sys_idx].to(dtype)
        for frac_rot, symm_map in zip(rotations, every.symm_maps[sys_idx], strict=True):
            # row vectors in Cartesian coordinates
            rotation = torch.linalg.inv(lattice) @ frac_rot.mT @ lattice
            summed[symm_map] += vectors[atoms] @ rotation
            total += rotation.mT @ stress[sys_idx] @ rotation
        expected_vectors[atoms] = summed / len(rotations)
        expected_stress[sys_idx] = total / len(rotations)
    atol = 50 * torch.finfo(dtype).eps
    given = vectors.clone()
    constraint.adjust_forces(state, vectors)
    constraint.adjust_stress(state, stress)
    torch.testing.assert_close(vectors, expected_vectors, rtol=0, atol=atol)
    torch.testing.assert_close(stress, expected_stress, rtol=0, atol=atol)

    # a round trip to the other dtype doesn't leave the round-off of float32
    other = torch.float32 if dtype == torch.float64 else torch.float64
    again = given.clone()
    constraint.to(dtype=other).to(dtype=dtype).adjust_forces(state, again)
    torch.testing.assert_close(again, expected_vectors, rtol=0, atol=atol)

    # slices, single systems and merged batches keep the averages made above
    state.constraints = [constraint]
    singles = state.split()
    for part, systems in (
        (state[[1, 3, 4]], [1, 3, 4]),
        (state[[4, 2]], [4, 2]),
        (singles[5], [5]),
        (ts.concatenate_states([state[[0, 5]], singles[2], singles[3]]), [0, 5, 2, 3]),
        (ts.concatenate_states([singles[idx] for idx in (4, 3, 1)]), [4, 3, 1]),
    ):
        (kept,) = part.constraints
        assert isinstance(kept, FixSymmetry)
        assert kept._made_average is not None
        atoms = torch.cat([(state.system_idx == idx).nonzero()[:, 0] for idx in systems])
        forces = given[atoms]
        kept.adjust_forces(part, forces)
        torch.testing.assert_close(forces, expected_vectors[atoms], rtol=0, atol=atol)
        removed = kept.get_removed_dof(part)
        assert torch.equal(removed, constraint.get_removed_dof(state)[systems])


@pytest.mark.filterwarnings("ignore:Constraints are present in the system")
@pytest.mark.parametrize("fix_com", [False, True])
@pytest.mark.parametrize("fix_atoms", [False, True])
def test_dof_are_the_rank_of_the_constraints(*, fix_com: bool, fix_atoms: bool) -> None:
    """DOF count the independent momenta that all constraints together let through."""
    state = make_free_state()
    n_systems, sizes = state.n_systems, state.n_atoms_per_system.tolist()
    symmetry = FixSymmetry.from_state(state, symprec=SYMPREC)
    constraints: list[Constraint] = [symmetry]
    if fix_com:
        constraints.append(FixCom(list(range(n_systems))))
    if fix_atoms:  # Ti in rutile, Si in the first triclinic crystal, Zn in wurtzite
        numbers = state.atomic_numbers
        is_fixed = (numbers == 22) | (numbers == 14) | (numbers == 30)
        is_fixed &= state.system_idx < 3
        constraints.append(FixAtoms(atom_mask=is_fixed))
    state.constraints = constraints

    def ranks(state_cls: type[ts.MDState]) -> list[int]:
        units = torch.eye(3 * max(sizes), dtype=DTYPE, device=DEVICE)
        columns = []
        for unit in units:  # one momentum per system at a time
            momenta = torch.cat([unit[: 3 * size].view(-1, 3) for size in sizes])
            columns.append(sample_momenta(state, KT, state_cls, momenta))
        projected = torch.stack(columns).split(sizes, dim=1)
        return [torch.linalg.matrix_rank(val.flatten(1)).item() for val in projected]

    if not (fix_com or fix_atoms):
        assert ranks(ts.MDState) == [1, 9, 2, 9]
    assert symmetry.com_dof(state).tolist() == [0, 3, 1, 3]
    if fix_com and fix_atoms:  # the free atoms of these crystals only move together
        with pytest.raises(ValueError, match=r"remove all of them in systems \[1, 2\]"):
            state.get_number_of_degrees_of_freedom()
        state = state[[0, 3]]
        sizes = state.n_atoms_per_system.tolist()
    dof = state.get_number_of_degrees_of_freedom().tolist()
    assert dof == ranks(ts.MDState)
    conserving = NVEState.from_state(
        state,
        momenta=state.positions,
        forces=state.positions,
        energy=state.cell[:, 0, 0],
    )
    assert conserving.get_number_of_degrees_of_freedom().tolist() == ranks(NVEState)


def test_dof_of_many_atoms_in_float32() -> None:
    """Fractional DOF per atom, here 2/3, don't add up to wrong counts in float32."""
    rotation = torch.tensor([[0.0, -1, 0], [1, -1, 0], [0, 0, 1]], device=DEVICE)
    mirror = torch.tensor([[0.0, -1, 0], [-1, 0, 0], [0, 0, 1]], device=DEVICE)
    turns = [torch.linalg.matrix_power(rotation, n_turns) for n_turns in range(3)]
    # each orbit has 3 atoms on mirrors, numbered by the turns that lead to them
    turn, n_orbits = torch.arange(3, device=DEVICE), 10_000
    orbit_maps = [(turn + shift) % 3 for shift in range(3)]
    orbit_maps += [(-turn - shift) % 3 for shift in range(3)]
    first_atoms = 3 * torch.arange(n_orbits, device=DEVICE)[:, None]
    symm_map = torch.stack([(first_atoms + idx).flatten() for idx in orbit_maps])
    rotations = torch.stack([*turns, *(mirror @ turn for turn in turns)])
    ones = torch.ones(3 * n_orbits, device=DEVICE)
    state = ts.SimState(
        positions=torch.zeros(len(ones), 3, device=DEVICE),
        masses=ones,
        cell=torch.eye(3, device=DEVICE)[None],
        pbc=True,
        atomic_numbers=ones.long(),
    )
    state.constraints = [FixSymmetry([rotations], [symm_map])]
    assert state.get_number_of_degrees_of_freedom().tolist() == [2 * n_orbits]


def test_dof_need_whole_orbits_fixed() -> None:
    """Without position symmetrization FixAtoms may break the symmetry, but then the
    two constraints share no well-defined degrees of freedom."""
    state = make_free_state()
    symmetry = FixSymmetry.from_state(state, symprec=SYMPREC, adjust_positions=False)
    state.constraints = [symmetry, FixAtoms(atom_idx=[0])]
    with pytest.raises(ValueError, match=r"symmetry of systems \[0\]"):
        state.get_number_of_degrees_of_freedom()


@pytest.mark.filterwarnings("ignore:Constraints are present:UserWarning")
@pytest.mark.parametrize(
    "integrator", ["npt_langevin", "npt_nose_hoover", "npt_crescale_isotropic"]
)
def test_npt_preserves_symmetry(integrator: str) -> None:
    """A crystal with a free internal coordinate keeps its space group as it expands."""
    atoms = bulk("Ar", "fcc", a=5.3, cubic=True) * (2, 2, 2)
    # double layers of Ar and Kr along z, free to change their spacing
    layers = (4 * atoms.get_scaled_positions()[:, 2]).round() % 4
    atoms.symbols[layers >= 2] = "Kr"
    state = ts.io.atoms_to_state(atoms, DEVICE, DTYPE)
    state.seed(0)
    state.constraints = [FixSymmetry.from_state(state, symprec=SYMPREC)]
    model = LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        cutoff=8.0,
        device=DEVICE,
        dtype=DTYPE,
        compute_stress=True,
    )
    init_fn, step_fn = ts.INTEGRATOR_REGISTRY[ts.Integrator(integrator)]
    kwargs = {"dt": 0.002 * MetalUnits.time, "kT": 20 * MetalUnits.temperature}
    barostat = (
        {"tau_p": 100 * kwargs["dt"], "isothermal_compressibility": 20.0}
        if "crescale" in integrator
        else {}
    )
    md_state = init_fn(state, model, **kwargs, **barostat)
    for _ in range(300):
        md_state = step_fn(md_state, model, external_pressure=0.004, **kwargs)
    assert (md_state.volume / state.volume - 1).abs().item() > 0.01
    groups = [
        get_symmetry_datasets(ts.SimState.from_state(each), symprec=1e-5)[0].number
        for each in (state, md_state)
    ]
    assert groups == [129, 129]


@pytest.mark.parametrize("integrator", ["nvt_langevin", "nvt_vrescale"])
def test_free_mode_is_thermalized(integrator: str) -> None:
    """Rutile's only symmetric mode gets kT/2 of potential energy and reads 300 K."""
    n_systems = 400
    single = make_free_state()[0]
    symmetry = FixSymmetry.from_state(single, symprec=SYMPREC)
    state = ts.concatenate_states([single] * n_systems)
    state.seed(0)
    dt = 0.002 * MetalUnits.time
    model = TetherModel(state.positions, spring_constant=5)
    state.constraints = [
        FixSymmetry(symmetry.rotations * n_systems, symmetry.symm_maps * n_systems)
    ]
    kwargs = {"gamma": 0.1 / dt} if integrator == "nvt_langevin" else {"tau": 10 * dt}
    init_fn, step_fn = ts.integrators.INTEGRATOR_REGISTRY[ts.Integrator(integrator)]
    md_state = init_fn(state=state, model=model, kT=KT)
    potential, temperature = [], []
    for step in range(300):
        md_state = step_fn(state=md_state, model=model, dt=dt, kT=KT, **kwargs)
        if step >= 100 and step % 5 == 0:
            potential.append(md_state.energy.mean() / (KT / 2))
            temperature.append(md_state.calc_temperature().mean() / 300)
    assert torch.stack(potential).mean().item() == pytest.approx(1, abs=0.15)
    assert torch.stack(temperature).mean().item() == pytest.approx(1, abs=0.15)


class TestFixSymmetryComparisonWithASE:
    """Compare TorchSim FixSymmetry with ASE's implementation on P-6 structure."""

    def test_force_symmetrization_matches_ase(
        self, p6bar_both_constraints: tuple
    ) -> None:
        """Force symmetrization matches ASE."""
        state, ts_c, ase_atoms, ase_c = p6bar_both_constraints
        rng = np.random.default_rng(42)
        forces_np = rng.standard_normal((len(ase_atoms), 3))
        forces_ts = torch.tensor(forces_np.copy(), dtype=DTYPE, device=DEVICE)
        ts_c.adjust_forces(state, forces_ts)
        ase_c.adjust_forces(ase_atoms, forces_np)
        assert np.allclose(forces_ts.cpu().numpy(), forces_np, atol=1e-10)

    def test_stress_symmetrization_matches_ase(
        self, p6bar_both_constraints: tuple
    ) -> None:
        """Stress symmetrization matches ASE."""
        state, ts_c, ase_atoms, ase_c = p6bar_both_constraints
        stress_3x3 = np.array([[10.0, 1.0, 0.5], [1.0, 8.0, 0.3], [0.5, 0.3, 6.0]])
        stress_voigt = full_3x3_to_voigt_6_stress(stress_3x3).copy()
        stress_ts = torch.tensor(stress_3x3[None], dtype=DTYPE, device=DEVICE)
        ts_c.adjust_stress(state, stress_ts)
        ase_c.adjust_stress(ase_atoms, stress_voigt)
        assert np.allclose(
            stress_ts[0].cpu().numpy(),
            voigt_6_to_full_3x3_stress(stress_voigt),
            atol=1e-10,
        )

    def test_cell_deformation_matches_ase(self, p6bar_both_constraints: tuple) -> None:
        """Cell deformation symmetrization matches ASE."""
        state, ts_c, ase_atoms, ase_c = p6bar_both_constraints
        deformed = ase_atoms.get_cell().copy()
        deformed[0, 1] += 0.05
        new_cell_ts = torch.tensor(np.array(deformed).T[None], dtype=DTYPE, device=DEVICE)
        ts_c.adjust_cell(state, new_cell_ts)
        ase_cell = deformed.copy()
        ase_c.adjust_cell(ase_atoms, ase_cell)
        assert np.allclose(new_cell_ts[0].mT.cpu().numpy(), ase_cell, atol=1e-10)

    def test_position_symmetrization_matches_ase(
        self, p6bar_both_constraints: tuple
    ) -> None:
        """Position displacement symmetrization matches ASE."""
        state, ts_c, ase_atoms, ase_c = p6bar_both_constraints
        rng = np.random.default_rng(42)
        disp = rng.standard_normal((len(ase_atoms), 3)) * 0.01
        new_pos_ts = state.positions.clone() + torch.tensor(
            disp, dtype=DTYPE, device=DEVICE
        )
        new_pos_ase = ase_atoms.positions.copy() + disp
        ts_c.adjust_positions(state, new_pos_ts)
        ase_c.adjust_positions(ase_atoms, new_pos_ase)
        assert np.allclose(new_pos_ts.cpu().numpy(), new_pos_ase, atol=1e-10)


class TestFixSymmetryMergeSelectReindex:
    """Tests for reindex/merge API, select, and concatenation."""

    def test_reindex_preserves_symmetry_data(self) -> None:
        """reindex shifts system_idx but preserves rotations and symm_maps."""
        orig = FixSymmetry.from_state(make_state("fcc"), symprec=SYMPREC)
        shifted = orig.reindex(atom_offset=100, system_offset=5)
        assert shifted.system_idx.item() == 5
        assert torch.equal(shifted.rotations[0], orig.rotations[0])
        assert torch.equal(shifted.symm_maps[0], orig.symm_maps[0])

    @pytest.mark.parametrize(
        ("names_a", "names_b"),
        [
            pytest.param(["fcc"], ["diamond"], id="single-systems"),
            pytest.param(["fcc", "diamond", "hcp"], ["bcc", "fcc"], id="multi-systems"),
        ],
    )
    def test_merge_reindexed(self, names_a: list[str], names_b: list[str]) -> None:
        """Merging reindexed constraints uses cumulative system offsets."""
        c_a = FixSymmetry.from_state(make_state(*names_a))
        c_b = FixSymmetry.from_state(make_state(*names_b))
        merged = FixSymmetry.merge(
            [c_a, c_b.reindex(atom_offset=0, system_offset=len(names_a))]
        )
        n_systems = len(names_a) + len(names_b)
        assert len(merged.rotations) == n_systems
        assert merged.system_idx.tolist() == list(range(n_systems))

    def test_system_constraint_merge_multi_system_via_concatenate(self) -> None:
        """Regression: merging multi-system FixCom via concatenate_states."""
        s1, s2 = make_state("fcc", "diamond"), make_state("bcc", "hcp")
        s1.constraints = [FixCom(system_idx=torch.tensor([0, 1]))]
        s2.constraints = [FixCom(system_idx=torch.tensor([0, 1]))]
        combined = ts.concatenate_states([s1, s2])
        first_constraint = combined.constraints[0]
        assert isinstance(first_constraint, FixCom)
        assert first_constraint.system_idx.tolist() == [0, 1, 2, 3]

    def test_concatenate_states_with_fix_symmetry(self) -> None:
        """FixSymmetry survives concatenate_states and still symmetrizes correctly."""
        s1, s2 = make_state("fcc"), make_state("diamond")
        s1.constraints = [FixSymmetry.from_state(s1, symprec=SYMPREC)]
        s2.constraints = [FixSymmetry.from_state(s2, symprec=SYMPREC)]
        combined = ts.concatenate_states([s1, s2])
        constraint = combined.constraints[0]
        assert isinstance(constraint, FixSymmetry)
        assert constraint.system_idx.tolist() == [0, 1]
        assert len(constraint.rotations) == 2
        # Forces on FCC atoms should still vanish after symmetrization
        n_atoms = combined.positions.shape[0]
        n_fcc = REPEATS**3
        forces = combined.randn((n_atoms, 3))
        constraint.adjust_forces(combined, forces)
        assert torch.allclose(
            forces[:n_fcc], torch.zeros(n_fcc, 3, dtype=DTYPE, device=DEVICE), atol=1e-10
        )

    def test_split(self, fcc_diamond: tuple) -> None:
        """Every system gets its own operations, systems without any give None."""
        state, constraint = fcc_diamond
        # operations are matched by system_idx, not by their position in the lists
        swapped = FixSymmetry(
            constraint.rotations[::-1], constraint.symm_maps[::-1], torch.tensor([2, 0])
        )
        n_fcc, n_diamond = state.n_atoms_per_system.tolist()
        fcc, unconstrained, diamond = swapped.split(torch.tensor([n_fcc, 4, n_diamond]))
        assert unconstrained is None
        for selected, idx in ((fcc, 0), (diamond, 1)):
            assert selected is not None
            assert selected.system_idx.tolist() == [0]
            assert torch.equal(selected.rotations[0], constraint.rotations[idx])
            assert torch.equal(selected.symm_maps[0], constraint.symm_maps[idx])

    def test_select_constraint_by_mask(self, fcc_diamond: tuple) -> None:
        """Select first system via system_mask."""
        state, constraint = fcc_diamond
        n_atoms = state.positions.shape[0]
        atom_mask = torch.zeros(n_atoms, dtype=torch.bool, device=DEVICE)
        atom_mask[0] = True  # keep at least one atom from first system
        selected = constraint.select_constraint(
            atom_mask=atom_mask,
            system_mask=torch.tensor([True, False], device=DEVICE),
        )
        assert selected is not None
        assert len(selected.rotations) == 1
        n_ops = 48 * REPEATS**3  # cubic x supercell translations
        assert selected.rotations[0].shape[0] == n_ops

    def test_select_returns_none_for_nonexistent(self, fcc_diamond: tuple) -> None:
        """select_constraint returns None when no system matches."""
        state, constraint = fcc_diamond
        n_atoms = state.positions.shape[0]
        assert (
            constraint.select_constraint(
                atom_mask=torch.zeros(n_atoms, dtype=torch.bool, device=DEVICE),
                system_mask=torch.zeros(2, dtype=torch.bool, device=DEVICE),
            )
            is None
        )


def test_build_symmetry_map_chunked_matches_vectorized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One-op chunks give the same map as a single vectorized chunk."""
    import torch_sim.symmetrize as sym_mod
    from torch_sim.symmetrize import _symmetry_ops, build_symmetry_map

    state = make_state("p6bar")
    cell, positions = state.row_vector_cell[0], state.positions
    rotations, translations = _symmetry_ops(
        cell, positions, state.atomic_numbers, symprec=1e-4, angle_tolerance=None
    )
    frac = positions @ torch.linalg.inv(cell)

    vectorized = build_symmetry_map(rotations, translations, frac)
    monkeypatch.setattr(sym_mod, "_SYMM_MAP_CHUNK_ELEMENTS", 1)  # one op per chunk
    chunked = build_symmetry_map(rotations, translations, frac)
    assert torch.equal(vectorized, chunked)


# MAX_STEPS caps runs that only check space groups, not convergence
@pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps")
class TestFixSymmetryWithOptimization:
    """Test FixSymmetry with actual optimization routines."""

    @pytest.mark.parametrize("structure_name", ["fcc", "hcp", "diamond"])
    @pytest.mark.parametrize(
        ("adjust_positions", "adjust_cell"),
        [(True, True), (False, False)],
    )
    def test_distorted_preserves_symmetry(
        self,
        noisy_lj_model: NoisyModelWrapper,
        structure_name: str,
        *,
        adjust_positions: bool,
        adjust_cell: bool,
    ) -> None:
        """Compressed structure relaxes while preserving symmetry."""
        state = make_state(structure_name)
        constraint = FixSymmetry.from_state(
            state,
            symprec=SYMPREC,
            adjust_positions=adjust_positions,
            adjust_cell=adjust_cell,
        )
        state.cell = state.cell * 0.9
        state.positions = state.positions * 0.9
        _, final = run_optimization_check_symmetry(
            state,
            noisy_lj_model,
            constraint=constraint,
            adjust_cell=adjust_cell,
            force_tol=0.01,
        )
        assert final == SPACEGROUPS[structure_name]

    @pytest.mark.parametrize("cell_filter", [ts.CellFilter.unit, ts.CellFilter.frechet])
    def test_cell_filter_preserves_symmetry(
        self,
        model: LennardJonesModel,
        cell_filter: ts.CellFilter,
    ) -> None:
        """Cell filters with FixSymmetry preserve symmetry."""
        state = make_state("fcc")
        state.constraints = [FixSymmetry.from_state(state, symprec=SYMPREC)]
        initial = get_symmetry_datasets(state, symprec=SYMPREC)
        final_state = ts.optimize(
            system=state,
            model=model,
            optimizer=ts.Optimizer.gradient_descent,
            convergence_fn=ts.generate_force_convergence_fn(force_tol=0.01),
            cell_filter=cell_filter,
            max_steps=MAX_STEPS,
        )
        final = get_symmetry_datasets(final_state, symprec=SYMPREC)
        assert initial[0].number == final[0].number

    @pytest.mark.parametrize(
        ("optimizer", "structure"),
        [(ts.Optimizer.lbfgs, "bcc"), (ts.Optimizer.bfgs, "hcp")],
    )
    @pytest.mark.parametrize("cell_filter", [ts.CellFilter.frechet, ts.CellFilter.unit])
    def test_quasi_newton_preserves_symmetry(
        self,
        noisy_lj_model: NoisyModelWrapper,
        cell_filter: ts.CellFilter,
        optimizer: ts.Optimizer,
        structure: str,
    ) -> None:
        """Regression: L-BFGS and BFGS must use set_constrained_cell for FixSymmetry."""
        final_state = ts.optimize(
            system=make_compressed_state(structure),
            model=noisy_lj_model,
            optimizer=optimizer,
            convergence_fn=ts.generate_force_convergence_fn(
                force_tol=0.01,
                include_cell_forces=True,
            ),
            cell_filter=cell_filter,
            max_steps=MAX_STEPS,
        )
        final = get_symmetry_datasets(final_state, symprec=SYMPREC)
        assert final[0].number == SPACEGROUPS[structure]

    def test_noisy_model_loses_symmetry_without_constraint(
        self,
        noisy_lj_model: NoisyModelWrapper,
    ) -> None:
        """Negative control: without FixSymmetry, Weibull noise breaks BCC symmetry."""
        # Need supercell to reliably break symmetry. Previously test pinned to magic seed.
        state = make_state("bcc_rotated", repeats=max(REPEATS, 2))
        initial, final = run_optimization_check_symmetry(state, noisy_lj_model)
        assert initial == 229
        assert final != 229

    @pytest.mark.parametrize("rotated", [False, True])
    def test_noisy_model_preserves_symmetry_with_constraint(
        self,
        noisy_lj_model: NoisyModelWrapper,
        *,
        rotated: bool,
    ) -> None:
        """With FixSymmetry, noisy forces still preserve symmetry."""
        state = make_state("bcc_rotated" if rotated else "bcc")
        constraint = FixSymmetry.from_state(state, symprec=SYMPREC)
        initial, final = run_optimization_check_symmetry(
            state, noisy_lj_model, constraint=constraint
        )
        assert initial == final == 229


INIT_STEP_FNS = [
    pytest.param((fire_init, fire_step), id="fire"),
    pytest.param((lbfgs_init, lbfgs_step), id="lbfgs"),
]


class TestFixSymmetryCellPositionsResync:
    """Tests that cell_positions stays consistent with the actual cell after
    optimizer steps with FixSymmetry.  These catch cell_positions desyncs and
    batching discrepancies.
    """

    @pytest.mark.parametrize("optimizer", INIT_STEP_FNS)
    def test_cell_positions_consistent_after_step(
        self,
        model: LennardJonesModel,
        optimizer: tuple,
    ) -> None:
        """cell_positions matches actual cell after one step with FixSymmetry."""
        init_fn, step_fn = optimizer
        state = make_compressed_state("hcp")
        opt_state = init_fn(state, model, cell_filter=ts.CellFilter.frechet)
        opt_state = step_fn(state=opt_state, model=model)

        # Recompute expected cell_positions from the actual cell
        cur_dg = deform_grad(
            reference_cell=opt_state.reference_cell.mT,
            current_cell=opt_state.row_vector_cell,
        )
        expected_cp = ts.math.matrix_log_33(
            cur_dg, sim_dtype=opt_state.dtype
        ) * opt_state.cell_factor.view(opt_state.n_systems, 1, 1)
        # cell_positions in sync with the actual cell
        torch.testing.assert_close(
            opt_state.cell_positions, expected_cp, rtol=1e-5, atol=1e-5
        )

    @pytest.mark.parametrize("optimizer", INIT_STEP_FNS)
    def test_optimizer_sym_batch1_matches_batch_n(
        self,
        model: LennardJonesModel,
        optimizer: tuple,
    ) -> None:
        """Batch=1 and batch=2 give the same per-system trajectory with FixSymmetry."""
        init_fn, step_fn = optimizer
        energies_1, energies_2_sys0 = [], []
        for names, energies in ((["hcp"], energies_1), (["hcp", "hcp"], energies_2_sys0)):
            opt_state = init_fn(
                make_compressed_state(*names), model, cell_filter=ts.CellFilter.frechet
            )
            energies.append(opt_state.energy[0].item())
            for _ in range(10):
                opt_state = step_fn(state=opt_state, model=model)
                energies.append(opt_state.energy[0].item())

        # Per-step energies should match
        for step, (e1, e2) in enumerate(zip(energies_1, energies_2_sys0, strict=True)):
            assert abs(e1 - e2) < 1e-4, (
                f"Energy diverged at step {step}: batch=1 {e1:.6f} vs "
                f"batch=2[sys0] {e2:.6f} (diff={abs(e1 - e2):.2e})"
            )

    @pytest.mark.parametrize(
        "optimizer",
        [
            pytest.param(ts.Optimizer.fire, id="fire"),
            pytest.param(ts.Optimizer.lbfgs, id="lbfgs"),
        ],
    )
    def test_optimizer_sym_converges(
        self,
        symmetry_breaking_lj_model: NoisyModelWrapper,
        optimizer: ts.Optimizer,
    ) -> None:
        """FixSymmetry + Frechet optimizer converges on anisotropically strained HCP."""
        state = make_state("hcp")
        state.constraints = [FixSymmetry.from_state(state, symprec=SYMPREC)]
        # Compress a/b and stretch c by 10% so the cell must change shape
        # under the symmetry constraint
        strain = torch.eye(3, dtype=DTYPE, device=DEVICE)
        strain[0, 0] = 0.90
        strain[1, 1] = 0.90
        strain[2, 2] = 1.10
        state.cell = torch.bmm(state.cell, strain.unsqueeze(0).expand_as(state.cell))
        state.positions = state.positions @ strain

        convergence_fn = ts.generate_force_convergence_fn(
            force_tol=0.01,
            include_cell_forces=True,
        )
        final_state = ts.optimize(
            system=state,
            model=symmetry_breaking_lj_model,
            optimizer=optimizer,
            convergence_fn=convergence_fn,
            cell_filter=ts.CellFilter.frechet,
            max_steps=2 * MAX_STEPS,
            steps_between_swaps=1,
        )
        fmax = ts.system_wise_max_force(final_state).item()
        cell_fmax = final_state.cell_forces.norm(dim=2).max().item()
        assert fmax < 0.01, f"Atomic forces not converged: fmax={fmax:.4f}"
        assert cell_fmax < 0.01, f"Cell forces not converged: cell_fmax={cell_fmax:.4f}"
