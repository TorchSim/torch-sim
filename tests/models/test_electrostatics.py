"""Tests for the electrostatics ModelInterface wrappers."""

from __future__ import annotations

import functools
import itertools
import math
from typing import TYPE_CHECKING

import pytest
import torch
from ase.build import bulk, graphene, molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, assert_same
from tests.models.conftest import (
    finite_difference_forces,
    finite_strain_stress,
    make_validate_model_outputs_test,
)
from torch_sim.units import UnitConversion


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_sim.models.interface import ModelInterface


try:
    from torch_sim.models.electrostatics import (
        DSFCoulombModel,
        EwaldModel,
        PMEModel,
        _pad_vacuum,
    )
except (ImportError, OSError, RuntimeError) as exc:
    # skip at module level: the parametrize lists below reference the model classes
    pytest.skip(f"nvalchemiops not installed: {exc}", allow_module_level=True)

pytestmark = [
    # TODO: nvalchemiops deprecated the direct-output flags EwaldModel and PMEModel
    # pass; switch them to autograd forces and stress, then drop this filter
    pytest.mark.filterwarnings("ignore:The direct-output flags:DeprecationWarning"),
]


def _add_partial_charges(state: ts.SimState, charge: float = 0.5) -> ts.SimState:
    """Inject alternating +/- charge site charges into a state."""
    charges = torch.zeros(state.n_atoms, dtype=state.dtype, device=state.device)
    charges[::2] = charge
    charges[1::2] = -charge
    state._atom_extras["partial_charges"] = charges
    return state


def _make_charged_state(repeat: int = 1) -> ts.SimState:
    """Build a small NaCl-like state with alternating +1/-1 site charges."""
    atoms = bulk("NaCl", crystalstructure="rocksalt", a=5.64, cubic=True).repeat(repeat)
    return _add_partial_charges(ts.io.atoms_to_state(atoms, DEVICE, DTYPE), 1.0)


EWALD_PME_CLASSES = [
    pytest.param(EwaldModel, id="ewald"),
    pytest.param(PMEModel, id="pme"),
]
EWALD_PME_PARTIALS = [
    pytest.param(functools.partial(EwaldModel, cutoff=8.0, accuracy=1e-6), id="ewald"),
    pytest.param(
        functools.partial(PMEModel, cutoff=8.0, accuracy=1e-6, mesh_spacing=1.0), id="pme"
    ),
]


@pytest.fixture
def dsf_model() -> DSFCoulombModel:
    return DSFCoulombModel(cutoff=8.0, alpha=0.2, device=DEVICE, dtype=DTYPE)


@pytest.fixture
def ewald_model() -> EwaldModel:
    return EwaldModel(cutoff=8.0, accuracy=1e-6, device=DEVICE, dtype=DTYPE)


@pytest.fixture
def pme_model() -> PMEModel:
    return PMEModel(cutoff=8.0, accuracy=1e-6, device=DEVICE, dtype=DTYPE)


test_dsf_model_outputs, test_ewald_model_outputs, test_pme_model_outputs = (
    make_validate_model_outputs_test(name, state_modifiers=[_add_partial_charges])
    for name in ("dsf_model", "ewald_model", "pme_model")
)


def test_dsf_energy(dsf_model: DSFCoulombModel, ewald_model: EwaldModel) -> None:
    """DSF approximates the Ewald energy of rocksalt, to 2% at this cutoff and alpha."""
    state = _make_charged_state()
    ewald_energy = ewald_model(state)["energy"]
    assert ewald_energy.abs().item() > 1  # two vanishing energies would agree too
    torch.testing.assert_close(
        dsf_model(state)["energy"], ewald_energy, rtol=0.03, atol=0
    )

    # A molecule has no cell volume, so its stress is zero rather than NaN
    water = molecule("H2O")
    water.set_initial_charges([-0.8, 0.4, 0.4])
    water_state = ts.io.atoms_to_state(
        water,
        DEVICE,
        DTYPE,
        atom_extras_map={"partial_charges": "initial_charges"},
    )
    stress = dsf_model(water_state)["stress"]
    torch.testing.assert_close(stress, torch.zeros_like(stress))


@pytest.mark.parametrize(
    ("model_cls", "tolerances"),
    [
        pytest.param(EwaldModel, {}, id="ewald"),
        # the systems of a batch share one mesh, which the padded slab and wire widen,
        # so each agrees with its own mesh to the accuracy of 1e-6 only
        pytest.param(
            PMEModel, {"energy": 2e-5, "forces": 1e-4, "stress": 5e-7}, id="pme"
        ),
    ],
)
def test_mixed_pbc_batch_matches_systems_alone(
    model_cls: type[EwaldModel | PMEModel],
    tolerances: dict[str, float],
    benzene_sim_state: ts.SimState,
) -> None:
    """A batch of bulk, slab, wire, molecule and one atom matches each system alone."""
    model = model_cls(cutoff=8.0, device=DEVICE, dtype=DTYPE)
    bulk = _make_charged_state()
    # rattled, so that multipole corrections don't vanish by symmetry
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    bulk.positions += 0.2 * torch.randn(
        bulk.positions.shape, generator=generator, dtype=DTYPE, device=DEVICE
    )
    slab = bulk.clone()
    slab.pbc = torch.tensor([True, True, False], device=DEVICE)
    wire = bulk.clone()
    wire.pbc = torch.tensor([False, True, False], device=DEVICE)
    molecule = _add_partial_charges(benzene_sim_state)
    # one atom is at its own center, where the wires' multipoles vanish
    atom = ts.SimState(
        positions=torch.zeros(1, 3, dtype=DTYPE, device=DEVICE),
        masses=torch.ones(1, dtype=DTYPE, device=DEVICE),
        cell=6 * torch.eye(3, dtype=DTYPE, device=DEVICE)[None],
        pbc=True,
        atomic_numbers=torch.tensor([18], device=DEVICE),
    )
    atom._atom_extras["partial_charges"] = torch.zeros(1, dtype=DTYPE, device=DEVICE)
    systems = [bulk, slab, wire, molecule, atom]

    out = model(ts.concatenate_states(systems))
    atom_start = 0
    for sys_idx, system in enumerate(systems):
        ref = model(system)
        atoms = slice(atom_start, atom_start + system.n_atoms)
        for key, value in ref.items():
            batched = (
                out[key][atoms] if key == "forces" else out[key][sys_idx : sys_idx + 1]
            )
            atol = tolerances.get(key, 1e-7)
            torch.testing.assert_close(batched, value, rtol=1e-7, atol=atol)
        atom_start += system.n_atoms
    # the slab and wire corrections must apply to their system only
    assert out["energy"][:3].unique().numel() == 3


@pytest.mark.parametrize(
    "make_model",
    [
        pytest.param(functools.partial(DSFCoulombModel, cutoff=8.0, alpha=0.2), id="dsf"),
        *EWALD_PME_PARTIALS,
    ],
)
@pytest.mark.parametrize(
    "pbc",
    [True, [True, False, True], [False, True, False]],
    ids=["bulk", "slab", "wire"],
)
def test_electrostatics_forces_and_stress_match_energy_derivatives(
    make_model: Callable[..., ModelInterface], *, pbc: bool | list[bool]
) -> None:
    """Stress matches dE/dstrain/V (not the virial sign) and forces match -dE/dr.

    The slab and the wire have no vacuum at all in this cell.
    """
    row_cell = torch.tensor(
        [[5.2, 0.3, 0.1], [0.2, 5.6, 0.4], [0.15, 0.35, 6.1]],
        dtype=DTYPE,
        device=DEVICE,
    )
    positions = torch.tensor(
        [[0.4, 0.5, 0.6], [1.9, 1.4, 2.3], [3.1, 2.6, 1.7], [4.0, 3.4, 4.2]],
        dtype=DTYPE,
        device=DEVICE,
    )
    charges = torch.tensor([0.8, -0.7, 0.4, -0.5], dtype=DTYPE, device=DEVICE)
    state = ts.SimState(
        positions=positions,
        masses=torch.ones(4, dtype=DTYPE, device=DEVICE),
        cell=row_cell.mT.unsqueeze(0),
        pbc=pbc,
        atomic_numbers=torch.tensor([11, 17, 11, 17], dtype=torch.int64, device=DEVICE),
    )
    state._atom_extras["partial_charges"] = charges

    model = make_model(
        device=DEVICE, dtype=DTYPE, compute_forces=True, compute_stress=True
    )
    # stresses of ~1e-2 eV/A^3 agree to ~2e-7, or 1e-5 relative. A strain doesn't
    # stretch the vacuum a slab or wire is padded with, so there the error of the
    # PME mesh shows too. At a 1 A spacing it depends on how the kernel sizes the
    # mesh: 8 x 8 x 8 in nvalchemiops 0.4 and 6 x 6 x 7 in 0.6, where the slab is
    # off by 7.6e-5 eV/A^3. At 0.5 A both are off by 3.6e-6 (slab) and 9e-8 (wire).
    pme_atol = {"slab": 1e-5, "wire": 5e-7}
    geometry = {3: "bulk", 2: "slab", 1: "wire"}[int(state.pbc.sum())]
    is_pme = isinstance(model, PMEModel)
    if is_pme and geometry != "bulk":
        make_model = functools.partial(make_model, mesh_spacing=0.5)
        model = make_model(
            device=DEVICE, dtype=DTYPE, compute_forces=True, compute_stress=True
        )

    out = model(state)
    torch.testing.assert_close(
        out["stress"][0],
        finite_strain_stress(model, state),
        rtol=1e-4,
        atol=pme_atol.get(geometry, 1e-7) if is_pme else 1e-7,
    )
    # A padded length is whole Angstrom less a hair, whose round-off mustn't take
    # it past the whole number under a strain: a mesh sized by ceil(length /
    # spacing) would flip, as the wire's did from 18 to 20 points per axis.
    if isinstance(model, PMEModel) and geometry != "bulk":
        row_cell = state.row_vector_cell[0]
        frac_positions = torch.linalg.solve(row_cell.mT, state.positions.mT).mT
        strains = itertools.product((1e-3, -1e-3), range(3), (DTYPE, torch.float32))
        for strain, axis, dtype in strains:
            strained_cell = row_cell.clone()
            strained_cell[:, axis] *= 1 + strain
            strained = ts.SimState.from_state(
                state,
                positions=frac_positions @ strained_cell,
                cell=strained_cell.mT.unsqueeze(0),
            ).to(dtype=dtype)
            lengths = _pad_vacuum(strained, 1e-6, model.cutoff).cell[0].norm(dim=-1)
            padded = lengths[~state.pbc[0]]
            assert (padded < padded.ceil()).all()
            torch.testing.assert_close(padded.ceil(), padded.round(), rtol=0, atol=0)
    # forces of ~1 eV/A agree to ~2e-6, limited by nvalchemiops' approximate erfc
    torch.testing.assert_close(
        out["forces"], finite_difference_forces(model, state), rtol=0, atol=5e-6
    )

    # the stress doesn't depend on the forces being asked for
    stress_only = make_model(
        device=DEVICE, dtype=DTYPE, compute_forces=False, compute_stress=True
    )(state)
    assert set(stress_only) == {"energy", "stress"}
    assert_same(stress_only["stress"], out["stress"])

    # outputs are detached and in the model's dtype, whatever the state's graph
    attached = ts.SimState.from_state(state, positions=positions.clone().requires_grad_())
    assert not any(value.requires_grad for value in model(attached).values())
    out_32 = make_model(
        device=DEVICE, dtype=torch.float32, compute_forces=True, compute_stress=True
    )(state.to(dtype=torch.float32))
    for key, value in out.items():
        assert out_32[key].dtype == torch.float32
        torch.testing.assert_close(out_32[key].to(DTYPE), value, rtol=1e-4, atol=1e-4)


def test_ewald_pme_energy_agreement(ewald_model: EwaldModel, pme_model: PMEModel) -> None:
    """Ewald and PME should give the same converged Coulomb energy."""
    state = _make_charged_state()
    torch.testing.assert_close(
        ewald_model(state)["energy"], pme_model(state)["energy"], atol=1e-3, rtol=1e-3
    )

    # A primitive cell batched with a large supercell keeps its single-system stress
    small = _add_partial_charges(
        ts.io.atoms_to_state(bulk("MgO", "rocksalt", a=4.21), DEVICE, DTYPE)
    )
    large = _add_partial_charges(
        ts.io.atoms_to_state(
            bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(2), DEVICE, DTYPE
        )
    )
    batch = ts.concatenate_states([small, large])
    for model in (ewald_model, pme_model):
        torch.testing.assert_close(
            model(batch)["stress"][:1], model(small)["stress"], rtol=1e-4, atol=1e-6
        )


def _slab_reference_energy_forces(
    positions: torch.Tensor, charges: torch.Tensor, box: float, n_max: int = 100
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference slab energy and forces from a direct Coulomb sum over x and y images.

    Images within a circle of radius n_max * box are summed directly, and the
    cells outside it are added analytically as point dipoles.
    """
    positions = positions.clone().requires_grad_()
    # In-plane image shifts within the circle
    idx = torch.arange(-n_max, n_max + 1, dtype=positions.dtype, device=DEVICE)
    # The z shift is always zero because a slab has no images along z
    shifts = torch.cartesian_prod(idx, idx, torch.zeros_like(idx[:1])) * box
    shifts = shifts[shifts.norm(dim=-1) <= n_max * box]
    # Pair distances and charge products over all images
    pair_vectors = positions[:, None] - positions[None, :] + shifts[:, None, None]
    dist_sq = pair_vectors.pow(2).sum(dim=-1)
    pair_charges = (charges[:, None] * charges[None, :]).expand_as(dist_sq)
    # Direct sum without the i = j, n = 0 terms
    is_pair = dist_sq > 0
    energy = 0.5 * (pair_charges[is_pair] * dist_sq[is_pair].rsqrt()).sum()
    # Dipole term of the cells outside the circle
    dipole_sq = (charges[:, None] * positions).sum(dim=0).pow(2)
    energy = energy + math.pi * (dipole_sq[2] - 0.5 * dipole_sq[:2].sum()) / (
        n_max * box**3
    )
    # e^2 / Angstrom to eV
    energy = energy * UnitConversion.e2_per_Ang_to_eV
    forces = -torch.autograd.grad(energy, positions)[0]
    return energy.detach(), forces


def _wire_reference_energy_forces(
    positions: torch.Tensor, charges: torch.Tensor, period: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference wire energy and forces from a direct Coulomb sum over its images.

    Images up to n_max periods away are summed directly, and the cells beyond are
    added analytically as point dipoles.
    """
    n_max = 2000
    positions = positions.clone().requires_grad_()
    image_idx = torch.arange(-n_max, n_max + 1, dtype=positions.dtype, device=DEVICE)
    pair_vectors = (
        positions[:, None]
        - positions[None, :]
        + (image_idx[:, None] * period)[:, None, None]
    )
    dist_sq = pair_vectors.pow(2).sum(dim=-1)
    pair_charges = (charges[:, None] * charges[None, :]).expand_as(dist_sq)
    is_pair = dist_sq > 0
    energy = 0.5 * (pair_charges[is_pair] * dist_sq[is_pair].rsqrt()).sum()
    # Two dipoles n periods apart interact by (p^2 - 3 p_axis^2) / (n * length)^3,
    # and the sum of n^-3 beyond n_max is 1 / (2 * (n_max + 1/2)^2)
    dipole = (charges[:, None] * positions).sum(dim=0)
    length = period.norm()
    dipole_term = dipole.pow(2).sum() - 3 * (dipole @ period / length) ** 2
    energy = energy + dipole_term / (2 * (n_max + 0.5) ** 2 * length**3)
    energy = energy * UnitConversion.e2_per_Ang_to_eV
    forces = -torch.autograd.grad(energy, positions)[0]
    return energy.detach(), forces


@pytest.mark.parametrize(
    ("row_cell", "stretch"),
    [  # the wire runs along the second cell vector, tilted against all Cartesian axes
        ([[30.0, 0.0, 0.0], [1.5, 6.0, 2.0], [0.0, 0.0, 30.0]], [1.0, 1.0, 1.0]),
        # no vacuum, left-handed
        ([[0.0, 0.0, 7.0], [1.5, 6.0, 2.0], [5.0, -4.0, 1.0]], [1.0, 1.0, 1.0]),
        # 6 times wider than its period, where the high multipole orders matter
        ([[0.0, 0.0, 30.0], [0.0, 3.0, 0.0], [30.0, 0.0, 0.0]], [3.0, 0.5, 3.0]),
        # a straight chain, whose atoms all lie on the wire's center line
        ([[10.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 10.0]], [0.0, 1.0, 0.0]),
        # the fields that vary along a period this short decay well within the cutoff
        ([[5.0, 0.0, 0.0], [0.0, 2.8, 0.0], [0.0, 0.0, 5.0]], [0.3, 0.5, 0.3]),
    ],
    ids=["vacuum", "no-vacuum", "wide", "chain", "short-period"],
)
@pytest.mark.parametrize("model_cls", EWALD_PME_CLASSES)
def test_wire_matches_1d_lattice_sum(
    model_cls: type[EwaldModel | PMEModel],
    row_cell: list[list[float]],
    stretch: list[float],
) -> None:
    """A wire should match the direct Coulomb sum over its images, in any cell.

    Without the wire correction the energy is off by 0.05 eV even with 30 A of vacuum.
    """
    positions = torch.tensor(
        [[0.3, 0.4, 0.8], [3.1, 2.7, 5.1], [1.4, 4.2, 2.6], [4.4, 1.0, 3.3]],
        dtype=DTYPE,
        device=DEVICE,
    ) * torch.tensor(stretch, dtype=DTYPE, device=DEVICE)
    charges = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=DTYPE, device=DEVICE)
    cell = torch.tensor(row_cell, dtype=DTYPE, device=DEVICE)
    state = ts.SimState(
        positions=positions,
        masses=torch.ones(4, dtype=DTYPE, device=DEVICE),
        cell=cell.mT.unsqueeze(0),
        pbc=[False, True, False],
        atomic_numbers=torch.tensor([11, 17, 11, 17], dtype=torch.int64, device=DEVICE),
    )
    state._atom_extras["partial_charges"] = charges

    model = model_cls(device=DEVICE, dtype=DTYPE)
    out = model(state)
    energy, forces = _wire_reference_energy_forces(positions, charges, cell[1])
    torch.testing.assert_close(out["energy"][0], energy, atol=2e-5, rtol=0)
    torch.testing.assert_close(out["forces"], forces, atol=5e-5, rtol=0)
    with torch.no_grad():  # the correction's forces don't need the caller's graph
        out_no_grad = model(state)
    for key, value in out.items():
        assert_same(out_no_grad[key], value, key)

    # the energy of a charged wire diverges
    state._atom_extras["partial_charges"] = charges + 0.1
    with pytest.raises(ValueError, match="energy of a charged wire diverges"):
        model_cls(device=DEVICE, dtype=DTYPE)(state)


@pytest.mark.parametrize(
    ("in_plane", "height", "min_height"),
    [
        ([[6.0, 0.0], [0.0, 6.0]], 20.0, 16),
        ([[6.0, 0.0], [0.0, 6.0]], 3.0, 16),
        # the fields that vary along a period this short decay well within the cutoff
        ([[2.8, 0.0], [0.0, 2.8]], 3.0, 13),
        # the same lattice in a skewed basis: its shortest vector, which sets the
        # vacuum, is none of the cell vectors, their sum or their difference
        ([[12.0, 6.0], [30.0, 18.0]], 3.0, 16),
    ],
    ids=["vacuum", "no-vacuum", "short-period", "skewed"],
)
@pytest.mark.parametrize("model_cls", EWALD_PME_CLASSES)
def test_slab_matches_2d_lattice_sum(
    model_cls: type[EwaldModel | PMEModel],
    in_plane: list[list[float]],
    height: float,
    min_height: int,
) -> None:
    """A slab state should match the direct Coulomb sum over its 2D lattice.

    That holds whatever vacuum the cell has: at a height of 3 A the slab would
    overlap its images, which without padding is off by 2.5 eV.
    """
    is_skewed = in_plane[0][1] != 0
    box = 6.0 if is_skewed else in_plane[0][0]
    row_cell = torch.zeros(3, 3, dtype=DTYPE, device=DEVICE)
    row_cell[:2, :2] = torch.tensor(in_plane, dtype=DTYPE, device=DEVICE)
    row_cell[2, 2] = height
    positions = torch.tensor(
        [[0.3, 0.4, 8.8], [3.1, 2.7, 11.1], [1.4, 4.2, 10.6], [4.4, 1.0, 9.3]],
        dtype=DTYPE,
        device=DEVICE,
    )
    charges = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=DTYPE, device=DEVICE)
    state = ts.SimState(
        positions=positions,
        masses=torch.ones(4, dtype=DTYPE, device=DEVICE),
        cell=row_cell.mT.unsqueeze(0),
        pbc=[True, True, False],
        atomic_numbers=torch.tensor([11, 17, 11, 17], dtype=torch.int64, device=DEVICE),
    )
    state._atom_extras["partial_charges"] = charges

    model = model_cls(device=DEVICE, dtype=DTYPE)
    out = model(state)
    energy, forces = _slab_reference_energy_forces(positions, charges, box)
    torch.testing.assert_close(out["energy"][0], energy, atol=1e-4, rtol=0)
    # the default PME mesh is off by 2.4e-4 eV/A in the skewed basis, as it is for
    # the bulk crystal in that cell and with 60 A of vacuum
    is_skewed_pme = model_cls is PMEModel and is_skewed
    force_atol = 5e-4 if is_skewed_pme else 1e-4
    torch.testing.assert_close(out["forces"], forces, atol=force_atol, rtol=0)

    # an explicit mesh keeps its spacing in the padding
    if model_cls is PMEModel and box == 6 and not is_skewed:
        out = PMEModel(mesh_dimensions=(12, 12, 12), device=DEVICE, dtype=DTYPE)(state)
        atol = 2e-3 if height < 10 else 5e-2  # 0.25 A or 1.7 A between mesh planes
        torch.testing.assert_close(out["forces"], forces, atol=atol, rtol=0)

    # a charged slab's energy depends on the cell height, so the cell must give it
    state._atom_extras["partial_charges"] = charges + 0.1
    if height < 10:
        with pytest.raises(ValueError, match=rf"charged slab.*must span {min_height} A"):
            model(state)
    else:
        assert torch.isfinite(model(state)["energy"]).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("model_cls", EWALD_PME_CLASSES)
def test_molecules_match_direct_coulomb_sum(
    model_cls: type[EwaldModel | PMEModel], dtype: torch.dtype
) -> None:
    """Batched molecules should match the bare Coulomb sum over their atom pairs.

    Molecules get zero stress with or without a vacuum box.
    """
    molecule_charges_vacuum = [
        ("H2O", [-0.8, 0.4, 0.4], 4.0),
        ("NH3", [-0.9, 0.3, 0.3, 0.3], None),
        ("CH3CH2OH", [-0.2, 0.1, -0.6, 0.4, 0.05, 0.05, 0.05, 0.075, 0.075], 6.0),
    ]
    states = []
    for name, charges, vacuum in molecule_charges_vacuum:
        atoms = molecule(name, vacuum=vacuum)
        atoms.set_initial_charges(charges)
        extras_map = {"partial_charges": "initial_charges"}
        states.append(
            ts.io.atoms_to_state(atoms, DEVICE, dtype, atom_extras_map=extras_map)
        )
    state = ts.concatenate_states(states)
    out = model_cls(device=DEVICE, dtype=dtype)(state)

    positions = state.positions.clone().requires_grad_()
    charges = state.partial_charges
    # Every ordered pair of distinct atoms within one molecule
    is_pair = state.system_idx[:, None] == state.system_idx[None, :]
    is_pair.fill_diagonal_(fill_value=False)
    i, j = is_pair.nonzero().T
    distances = (positions[i] - positions[j]).norm(dim=-1)
    pair_energy = 0.5 * charges[i] * charges[j] / distances
    energy = torch.zeros(state.n_systems, dtype=dtype, device=DEVICE)
    energy = energy.index_add(0, state.system_idx[i], pair_energy)
    energy = energy * UnitConversion.e2_per_Ang_to_eV
    (position_grad,) = torch.autograd.grad(energy.sum(), positions)

    torch.testing.assert_close(out["energy"], energy.detach())
    torch.testing.assert_close(out["forces"], -position_grad)
    torch.testing.assert_close(out["stress"], torch.zeros_like(out["stress"]))


@pytest.mark.parametrize("model_cls", EWALD_PME_CLASSES)
def test_zero_nonperiodic_cell_vector_raises(
    model_cls: type[EwaldModel | PMEModel],
) -> None:
    """A slab without a cell vector on its non-periodic axis should raise."""
    atoms = graphene()
    atoms.set_initial_charges([0.5, -0.5])
    state = ts.io.atoms_to_state(
        atoms,
        DEVICE,
        DTYPE,
        atom_extras_map={"partial_charges": "initial_charges"},
    )
    with pytest.raises(ValueError, match="zero cell vector"):
        model_cls(device=DEVICE, dtype=DTYPE)(state)


@pytest.mark.parametrize("model_cls", EWALD_PME_CLASSES)
def test_bulk_matches_madelung_energy(model_cls: type[EwaldModel | PMEModel]) -> None:
    """A 216-atom NaCl crystal should match its Madelung energy at the default cutoff."""
    state = _make_charged_state(repeat=3)
    madelung = 1.7475645946  # rocksalt, per ion pair at the nearest-neighbor distance
    nearest_neighbor = 5.64 / 2
    energy = -state.n_atoms / 2 * madelung / nearest_neighbor
    energy *= UnitConversion.e2_per_Ang_to_eV
    out = model_cls(device=DEVICE, dtype=DTYPE)(state)
    # nvalchemiops 0.4's approximate erfc leaves ~1e-6 relative error in the energy
    torch.testing.assert_close(
        out["energy"][0],
        torch.tensor(energy, dtype=DTYPE, device=DEVICE),
        atol=0,
        rtol=3e-6,
    )


def test_sum_model_lj_plus_dsf(dsf_model: DSFCoulombModel) -> None:
    """LJ + DSF should be additive through SumModel."""
    from torch_sim.models.interface import SumModel
    from torch_sim.models.lennard_jones import LennardJonesModel

    lj = LennardJonesModel(
        sigma=2.8, epsilon=0.01, cutoff=7.0, device=DEVICE, dtype=DTYPE
    )
    combined = SumModel(lj, dsf_model)
    state = _make_charged_state()
    lj_out = lj(state)
    dsf_out = dsf_model(state)
    sum_out = combined(state)
    torch.testing.assert_close(sum_out["energy"], lj_out["energy"] + dsf_out["energy"])
    torch.testing.assert_close(sum_out["forces"], lj_out["forces"] + dsf_out["forces"])
