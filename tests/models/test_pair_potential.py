"""Tests for the general pair potential model and pair forces model."""

import functools
from collections.abc import Callable
from typing import Any

import pytest
import torch
from ase.build import bulk, molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, assert_same
from tests.models.conftest import make_validate_model_outputs_test
from torch_sim import io
from torch_sim.models.lennard_jones import (
    LennardJonesModel,
    lennard_jones_pair,
    lennard_jones_pair_force,
)
from torch_sim.models.morse import MorseModel, morse_pair, morse_pair_force
from torch_sim.models.pair_potential import (
    PairForcesModel,
    PairPotentialModel,
    full_to_half_list,
)
from torch_sim.models.particle_life import ParticleLifeModel, particle_life_pair_force
from torch_sim.models.soft_sphere import (
    SoftSphereModel,
    SoftSphereMultiModel,
    soft_sphere_pair,
    soft_sphere_pair_force,
)
from torch_sim.neighbors import torch_nl_n2


# BMHTF (Born-Meyer-Huggins-Tosi-Fumi) potential for NaCl
# Na-Cl interaction parameters
BMHTF_A = 20.3548
BMHTF_B = 3.1546
BMHTF_C = 674.4793
BMHTF_D = 837.0770
BMHTF_SIGMA = 2.755
BMHTF_CUTOFF = 10.0


def bmhtf_pair(
    dr: torch.Tensor,
    zi: torch.Tensor,  # noqa: ARG001
    zj: torch.Tensor,  # noqa: ARG001
    A: torch.Tensor | float,
    B: float,
    C: float,
    D: float,
    sigma: float,
) -> torch.Tensor:
    """Born-Meyer-Huggins-Tosi-Fumi (BMHTF) potential for ionic crystals."""
    exp_term = A * torch.exp(B * (sigma - dr))
    r6_term = C / dr.pow(6)
    r8_term = D / dr.pow(8)
    energy = exp_term - r6_term - r8_term
    return torch.where(dr > 0, energy, torch.zeros_like(energy))


def _bmhtf_nacl(A: torch.Tensor | float = BMHTF_A) -> functools.partial[torch.Tensor]:
    """BMHTF pair function with the NaCl parameters."""
    return functools.partial(
        bmhtf_pair, A=A, B=BMHTF_B, C=BMHTF_C, D=BMHTF_D, sigma=BMHTF_SIGMA
    )


@pytest.fixture
def nacl_sim_state() -> ts.SimState:
    """NaCl structure for BMHTF potential tests."""
    nacl_atoms = bulk("NaCl", "rocksalt", a=5.64)
    return io.atoms_to_state(nacl_atoms, device=DEVICE, dtype=DTYPE)


@pytest.fixture
def rattled_nacl_sim_state() -> ts.SimState:
    """Rattled NaCl structure, so that atoms feel nonzero forces."""
    nacl_atoms = bulk("NaCl", "rocksalt", a=5.64)
    nacl_atoms.rattle(stdev=0.1, seed=0)
    return io.atoms_to_state(nacl_atoms, device=DEVICE, dtype=DTYPE)


@pytest.fixture
def rattled_batch_state() -> ts.SimState:
    """Rattled hcp Mg batched with a one-atom Ar cell that only has self-image pairs."""
    mg_atoms = bulk("Mg", "hcp", a=3.21, c=5.21).repeat([2, 2, 1])
    mg_atoms.rattle(stdev=0.1, seed=0)
    return io.atoms_to_state([mg_atoms, bulk("Ar", "fcc", a=3.9)], DEVICE, DTYPE)


@pytest.fixture
def bmhtf_model_pp() -> PairPotentialModel:
    """BMHTF model using PairPotentialModel to test general case."""
    return PairPotentialModel(
        pair_fn=_bmhtf_nacl(),
        cutoff=BMHTF_CUTOFF,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
        per_atom_energies=True,
        per_atom_stresses=True,
        device=DEVICE,
    )


@pytest.fixture
def particle_life_model() -> PairForcesModel:
    return PairForcesModel(
        force_fn=functools.partial(particle_life_pair_force, A=1.0, beta=0.3, sigma=5.26),
        cutoff=5.26,
        dtype=DTYPE,
        compute_stress=True,
        per_atom_stresses=True,
        device=DEVICE,
    )


test_pair_potential_model_outputs = make_validate_model_outputs_test("bmhtf_model_pp")
test_pair_forces_model_outputs = make_validate_model_outputs_test("particle_life_model")


def test_full_to_half_list_removes_duplicates() -> None:
    """i < j mask halves a symmetric full neighbor list."""
    # 3-atom full list: (0,1),(1,0),(0,2),(2,0),(1,2),(2,1)
    mapping = torch.tensor([[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]])
    system_mapping = torch.zeros(6, dtype=torch.long)
    shifts_idx = torch.zeros(6, 3)
    m, _s, _sh = full_to_half_list(mapping, system_mapping, shifts_idx)
    assert m.shape[1] == 3
    assert (m[0] < m[1]).all()


def test_full_to_half_list_preserves_system_and_shifts() -> None:
    """Kept pairs carry their system and shift; self-images keep the copy whose
    first non-zero shift component is positive."""
    mapping = torch.tensor([[0, 1, 2, 3, 0, 0, 3, 3], [1, 0, 3, 2, 0, 0, 3, 3]])
    system_mapping = torch.tensor([0, 0, 1, 1, 0, 0, 1, 1])
    shifts = [[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0]]  # of the i != j pairs
    self_shifts = [[0, -1, 1], [0, 1, -1], [-1, 0, 0], [1, 0, 0]]
    shifts_idx = torch.tensor(shifts + self_shifts, dtype=torch.float32)
    m, s, sh = full_to_half_list(mapping, system_mapping, shifts_idx)
    assert m.tolist() == [[0, 2, 0, 3], [1, 3, 0, 3]]
    assert s.tolist() == [0, 1, 0, 1]
    assert sh.tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, -1], [1, 0, 0]]
    empty = full_to_half_list(mapping[:, :0], system_mapping[:0], shifts_idx[:0])
    assert [tensor.numel() for tensor in empty] == [0, 0, 0]


@pytest.mark.parametrize("key", ["energy", "energies", "forces", "stress", "stresses"])
def test_half_list_matches_full(rattled_batch_state: ts.SimState, key: str) -> None:
    """reduce_to_half_list=True gives the same result as the default full list."""
    fn = functools.partial(lennard_jones_pair, sigma=3.405, epsilon=0.0104)  # argon
    needs_forces = key in {"forces", "stress", "stresses"}
    needs_stress = key in {"stress", "stresses"}
    make_model = functools.partial(
        PairPotentialModel,
        pair_fn=fn,
        cutoff=2.5 * 3.405,
        dtype=DTYPE,
        compute_forces=needs_forces,
        compute_stress=needs_stress,
        per_atom_energies=(key == "energies"),
        per_atom_stresses=(key == "stresses"),
        device=DEVICE,
    )
    out_full = make_model()(rattled_batch_state)
    out_half = make_model(reduce_to_half_list=True)(rattled_batch_state)
    assert out_full[key].abs().max() > 1e-4
    torch.testing.assert_close(out_half[key], out_full[key], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "make_model",
    [
        functools.partial(
            LennardJonesModel, sigma=3.0, epsilon=0.01, cutoff=7.0, device=DEVICE
        ),
        functools.partial(
            MorseModel, sigma=3.0, epsilon=0.3, alpha=1.2, cutoff=6.0, device=DEVICE
        ),
        functools.partial(
            SoftSphereModel, sigma=4.5, epsilon=0.5, alpha=2.5, device=DEVICE
        ),
        functools.partial(
            SoftSphereMultiModel,
            device=DEVICE,
            atomic_numbers=torch.tensor([12, 18], device=DEVICE),
            sigma_matrix=torch.tensor(
                [[4.0, 4.5], [4.5, 5.0]], dtype=DTYPE, device=DEVICE
            ),
            alpha_matrix=torch.tensor(
                [[2.5, 2.0], [2.0, 3.0]], dtype=DTYPE, device=DEVICE
            ),
        ),
        functools.partial(
            PairPotentialModel, pair_fn=_bmhtf_nacl(), cutoff=7.0, device=DEVICE
        ),
    ],
)
def test_forces_and_stress_are_energy_derivatives(
    make_model: Callable[..., PairPotentialModel], rattled_batch_state: ts.SimState
) -> None:
    """Forces equal -dE/dr and stress equals dE/dstrain / V, per system of a batch."""
    state = rattled_batch_state
    model = make_model(dtype=DTYPE, compute_stress=True, retain_graph=True)
    positions = state.positions.clone().requires_grad_()
    strain = torch.zeros(
        state.n_systems, 3, 3, dtype=DTYPE, requires_grad=True, device=DEVICE
    )
    deformation = torch.eye(3, dtype=DTYPE, device=DEVICE) + 0.5 * (strain + strain.mT)
    strained_state = ts.SimState.from_state(
        state,
        positions=torch.einsum("ni,nij->nj", positions, deformation[state.system_idx]),
        cell=(state.row_vector_cell @ deformation).mT,
    )
    out = model(strained_state)
    position_grad, strain_grad = torch.autograd.grad(
        out["energy"].sum(), (positions, strain)
    )
    assert out["forces"].abs().max() > 1e-3  # rattled, so forces don't vanish
    assert out["stress"].abs().amax(dim=(1, 2)).min() > 1e-4
    expected = {
        "forces": -position_grad,
        "stress": strain_grad / state.volume[:, None, None],
    }
    for key, value in expected.items():
        torch.testing.assert_close(out[key].detach(), value, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    ("pair_fn", "force_fn", "params"),
    [
        (lennard_jones_pair, lennard_jones_pair_force, {"sigma": 3.0, "epsilon": 0.01}),
        (morse_pair, morse_pair_force, {"sigma": 3.0, "epsilon": 0.3, "alpha": 1.2}),
        (
            soft_sphere_pair,
            soft_sphere_pair_force,
            {"sigma": 4.5, "epsilon": 0.5, "alpha": 2.5},
        ),
    ],
)
def test_analytic_force_fn_matches_potential_model(
    pair_fn: Callable[..., torch.Tensor],
    force_fn: Callable[..., torch.Tensor],
    params: dict[str, float],
    rattled_batch_state: ts.SimState,
) -> None:
    """PairForcesModel with each analytic pair force matches its energy model."""
    kwargs: dict[str, Any] = {"cutoff": 4.5, "dtype": DTYPE, "compute_stress": True}
    kwargs |= {"per_atom_stresses": True}
    out_pp = PairPotentialModel(
        functools.partial(pair_fn, **params), **kwargs, device=DEVICE
    )(rattled_batch_state)
    out_pf = PairForcesModel(
        functools.partial(force_fn, **params), **kwargs, device=DEVICE
    )(rattled_batch_state)
    assert out_pp["forces"].abs().max() > 1e-3
    for key in ("forces", "stress", "stresses"):
        torch.testing.assert_close(out_pf[key], out_pp[key], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "pair_fn",
    [
        lennard_jones_pair,
        lennard_jones_pair_force,
        morse_pair,
        morse_pair_force,
        soft_sphere_pair,
        soft_sphere_pair_force,
        particle_life_pair_force,
    ],
)
def test_pair_fn_parameters_are_keyword_only(pair_fn: Callable) -> None:
    """A parameter passed positionally would land in zi, so it must be named."""
    dr, z = torch.tensor([1.1, 1.4]), torch.ones(2, dtype=torch.long)
    assert pair_fn(dr, z, z).shape == dr.shape
    with pytest.raises(TypeError, match="positional argument"):
        pair_fn(dr, z, z, 1.0)


@pytest.mark.parametrize(
    ("potential", "sim_state_name"),
    [
        ("bmhtf", "nacl_sim_state"),
        ("bmhtf", "rattled_nacl_sim_state"),
        ("morse", "si_double_sim_state"),
        ("morse", "rattled_si_sim_state"),
        ("soft_sphere", "si_double_sim_state"),
        ("soft_sphere", "rattled_si_sim_state"),
    ],
)
def test_autograd_force_fn_matches_potential_model(
    potential: str, sim_state_name: str, request: pytest.FixtureRequest
) -> None:
    """PairForcesModel with -dV/dr force fn matches PairPotentialModel forces/stress."""
    sim_state = request.getfixturevalue(sim_state_name)
    pair_fn, cutoff = {
        "bmhtf": (_bmhtf_nacl(), BMHTF_CUTOFF),
        "morse": (functools.partial(morse_pair, sigma=4.0, epsilon=5.0, alpha=5.0), 5.0),
        "soft_sphere": (
            functools.partial(soft_sphere_pair, sigma=5, epsilon=0.0104, alpha=2.0),
            5.0,
        ),
    }[potential]

    def force_fn(dr: torch.Tensor, zi: torch.Tensor, zj: torch.Tensor) -> torch.Tensor:
        dr_g = dr.requires_grad_()
        e = pair_fn(dr_g, zi, zj)
        (dv_dr,) = torch.autograd.grad(e.sum(), dr_g)
        return -dv_dr

    model_pp = PairPotentialModel(
        pair_fn=pair_fn,
        cutoff=cutoff,
        dtype=sim_state.dtype,
        compute_forces=True,
        compute_stress=True,
        per_atom_stresses=True,
        device=DEVICE,
    )
    model_pf = PairForcesModel(
        force_fn=force_fn,
        cutoff=cutoff,
        dtype=sim_state.dtype,
        compute_stress=True,
        per_atom_stresses=True,
        device=DEVICE,
    )
    out_pp = model_pp(sim_state)
    out_pf = model_pf(sim_state)

    if "rattled" in sim_state_name:  # else the forces vanish by symmetry
        assert out_pp["forces"].abs().max() > 1e-4  # 100x the atol below

    for key in ("forces", "stress", "stresses"):
        torch.testing.assert_close(out_pp[key], out_pf[key], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "sim_state_name", ["si_double_sim_state", "rattled_si_sim_state"]
)
@pytest.mark.parametrize("key", ["forces", "stress", "stresses"])
def test_forces_model_half_list_matches_full(
    sim_state_name: str, key: str, request: pytest.FixtureRequest
) -> None:
    """PairForcesModel: reduce_to_half_list gives the same result as full list."""
    sim_state = request.getfixturevalue(sim_state_name)
    fn = functools.partial(particle_life_pair_force, A=1.0, beta=0.3, sigma=5.26)
    needs_stress = key in {"stress", "stresses"}
    make_model = functools.partial(
        PairForcesModel,
        force_fn=fn,
        cutoff=5.26,
        dtype=DTYPE,
        compute_stress=needs_stress,
        per_atom_stresses=(key == "stresses"),
        device=DEVICE,
    )
    model_full = make_model()
    model_half = make_model(reduce_to_half_list=True)
    out_full = model_full(sim_state)
    out_half = model_half(sim_state)
    torch.testing.assert_close(out_half[key], out_full[key], rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize(
    ("make_model", "cutoff"),
    [
        (
            functools.partial(
                LennardJonesModel, sigma=3.405, epsilon=0.0104, device=DEVICE
            ),
            2.5 * 3.405,
        ),
        (
            functools.partial(
                MorseModel, sigma=2.55, epsilon=0.436, alpha=1.359, device=DEVICE
            ),
            6.0,
        ),
        (
            functools.partial(SoftSphereModel, sigma=5.0, epsilon=0.0104, device=DEVICE),
            5.0,
        ),
        (
            functools.partial(
                ParticleLifeModel, epsilon=1.0, beta=0.3, sigma=5.26, device=DEVICE
            ),
            None,
        ),
        (
            functools.partial(PairPotentialModel, pair_fn=_bmhtf_nacl(), device=DEVICE),
            BMHTF_CUTOFF,
        ),
    ],
)
def test_wrapped_model_shapes_and_force_conservation(
    make_model: Callable[..., PairPotentialModel | PairForcesModel],
    cutoff: float | None,
    si_double_sim_state: ts.SimState,
) -> None:
    """Pair models return per-system outputs, forces summing to zero, symmetric stress."""
    cutoff_kwargs = {} if cutoff is None else {"cutoff": cutoff}
    model = make_model(dtype=DTYPE, compute_stress=True, **cutoff_kwargs)
    if cutoff is None:  # particle life defaults the cutoff to sigma
        assert model.cutoff == 5.26
    state = si_double_sim_state.clone()  # rattled, so forces don't vanish by symmetry
    generator = torch.Generator(device=state.device).manual_seed(0)
    noise = torch.randn(state.positions.shape, generator=generator, device=state.device)
    state.positions = state.positions + 0.1 * noise.to(DTYPE)
    results = model(state)
    assert results["forces"].abs().max() > 1e-5  # far above the 1e-10 sum tolerance
    n_systems, n_atoms = state.n_systems, state.n_atoms
    assert results["energy"].shape == (n_systems,)
    assert results["forces"].shape == (n_atoms, 3)
    assert results["stress"].shape == (n_systems, 3, 3)
    torch.testing.assert_close(
        results["stress"], results["stress"].mT, rtol=0, atol=1e-10
    )
    if isinstance(model, PairForcesModel):  # force-only models report zero energy
        torch.testing.assert_close(results["energy"], torch.zeros_like(results["energy"]))
    for sys_idx in range(n_systems):
        mask = state.system_idx == sys_idx
        torch.testing.assert_close(
            results["forces"][mask].sum(dim=0),
            torch.zeros(3, dtype=DTYPE, device=DEVICE),
            rtol=0,
            atol=1e-10,
        )
    with torch.no_grad():  # forces don't need the caller's graph
        results_no_grad = model(state)
    for key, value in results.items():
        assert_same(results_no_grad[key], value, key)


def test_zero_volume_stress() -> None:
    """A molecule has no cell volume, so its stress and its gradient are zero."""
    state = io.atoms_to_state(molecule("H2O"), device=DEVICE, dtype=DTYPE)
    state.positions.requires_grad_()
    model = LennardJonesModel(
        cutoff=5.0,
        dtype=DTYPE,
        device=DEVICE,
        compute_stress=True,
        per_atom_stresses=True,
        retain_graph=True,
    )
    out = model(state)
    for key in ("stress", "stresses"):
        torch.testing.assert_close(out[key], torch.zeros_like(out[key]))
        (grad,) = torch.autograd.grad(out[key].sum(), state.positions, retain_graph=True)
        torch.testing.assert_close(grad, torch.zeros_like(grad))


def test_unwrapped_positions_consistency(lj_model: LennardJonesModel) -> None:
    """Wrapped and unwrapped positions give identical results."""
    ar_atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat([2, 2, 2])
    ar_atoms.rattle(stdev=0.05, seed=0)  # so forces don't vanish by symmetry
    cell = torch.tensor(ar_atoms.get_cell().array, dtype=torch.float64, device=DEVICE)

    state_wrapped = ts.io.atoms_to_state(ar_atoms, DEVICE, torch.float64)

    positions_unwrapped = state_wrapped.positions.clone()
    n_atoms = positions_unwrapped.shape[0]
    positions_unwrapped[: n_atoms // 2] += cell[0]
    positions_unwrapped[n_atoms // 4 : n_atoms // 2] -= cell[1]

    state_unwrapped = ts.SimState.from_state(state_wrapped, positions=positions_unwrapped)

    results_wrapped = lj_model(state_wrapped)
    results_unwrapped = lj_model(state_unwrapped)

    assert results_wrapped["forces"].abs().max() > 1e-3
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(
            results_wrapped[key], results_unwrapped[key], rtol=1e-10, atol=1e-10
        )


@pytest.mark.parametrize("retain_graph", [True, False])
def test_retain_graph_controls_param_grad(
    nacl_sim_state: ts.SimState, *, retain_graph: bool
) -> None:
    """Energy, forces and stress stay differentiable w.r.t. pair parameters after the
    force pass only with retain_graph=True; otherwise the freed graph makes autograd
    raise."""
    state = nacl_sim_state.clone()
    noise = torch.randn(
        state.positions.shape, generator=torch.Generator().manual_seed(0), dtype=DTYPE
    )
    state.positions += 0.1 * noise.to(DEVICE)  # the same noise on every device

    def outputs(A: torch.Tensor) -> dict[str, torch.Tensor]:
        model = PairPotentialModel(
            pair_fn=_bmhtf_nacl(A),
            cutoff=BMHTF_CUTOFF,
            dtype=state.dtype,
            compute_forces=True,
            compute_stress=True,
            neighbor_list_fn=torch_nl_n2,
            retain_graph=retain_graph,
            device=DEVICE,
        )
        return model(state)

    A = torch.tensor(BMHTF_A, dtype=DTYPE, device=DEVICE, requires_grad=True)
    out = outputs(A)
    if retain_graph:
        step = 1e-4
        plus, minus = outputs(A.detach() + step), outputs(A.detach() - step)
        for key in ("energy", "forces", "stress"):  # forces are a second derivative
            (grad,) = torch.autograd.grad(out[key].square().sum(), A, retain_graph=True)
            finite_diff = (plus[key].square().sum() - minus[key].square().sum()) / (
                2 * step
            )
            assert finite_diff.abs() > 1e-6, key
            torch.testing.assert_close(grad, finite_diff, rtol=1e-6, atol=0, msg=key)
    else:
        with pytest.raises(RuntimeError, match="does not require grad"):
            torch.autograd.grad(out["energy"].sum(), A)


@pytest.mark.parametrize("reduce_to_half_list", [False, True])
def test_batched_atom_energies_unequal_system_sizes(*, reduce_to_half_list: bool) -> None:
    """Atom energies sum to each system's total for unequal-sized systems."""
    state = ts.SimState(
        positions=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
            ],
            dtype=DTYPE,
            device=DEVICE,
        ),
        cell=(10 * torch.eye(3, dtype=DTYPE, device=DEVICE)).repeat(2, 1, 1),
        pbc=False,
        masses=torch.ones(5, dtype=DTYPE, device=DEVICE),
        atomic_numbers=torch.ones(5, dtype=torch.long, device=DEVICE),
        system_idx=torch.tensor([0, 0, 0, 1, 1], device=DEVICE),
    )
    model = PairPotentialModel(
        pair_fn=soft_sphere_pair,
        cutoff=1.0,
        dtype=DTYPE,
        per_atom_energies=True,
        reduce_to_half_list=reduce_to_half_list,
        device=DEVICE,
    )
    out = model(state)
    # System 0 has two adjacent r=0.5 pairs; system 1 has one such pair.
    torch.testing.assert_close(
        out["energy"], torch.tensor([0.25, 0.125], dtype=DTYPE, device=DEVICE)
    )
    torch.testing.assert_close(
        out["energies"],
        torch.tensor([0.0625, 0.125, 0.0625, 0.0625, 0.0625], dtype=DTYPE, device=DEVICE),
    )
    for system in range(state.n_systems):
        atom_energy_sum = out["energies"][state.system_idx == system].sum()
        torch.testing.assert_close(atom_energy_sum, out["energy"][system])


def test_full_list_direct_forces_preserve_asymmetric_interactions() -> None:
    """Each directed interaction contributes only to its source atom."""
    state = ts.SimState(
        positions=torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=DTYPE),
        cell=10 * torch.eye(3, dtype=DTYPE),
        pbc=False,
        masses=torch.ones(2, dtype=DTYPE),
        atomic_numbers=torch.tensor([1, 2]),
    )

    def asymmetric_force(
        dr: torch.Tensor,
        zi: torch.Tensor,
        zj: torch.Tensor,  # noqa: ARG001
    ) -> torch.Tensor:
        return zi.to(dr)

    model = PairForcesModel(
        force_fn=asymmetric_force, cutoff=1.0, dtype=DTYPE, device=DEVICE
    )
    expected = torch.tensor([[-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=DTYPE)
    torch.testing.assert_close(model(state)["forces"], expected)

    # the net force moves the center of mass, unlike the opposite forces of a half list
    half = PairForcesModel(
        force_fn=asymmetric_force,
        cutoff=1.0,
        device=state.device,
        dtype=DTYPE,
        reduce_to_half_list=True,
    )
    for pair_forces, n_dof in ((model, 6), (half, 3)):
        md_state = ts.nve_init(state, pair_forces, kT=1.0)
        assert md_state.get_number_of_degrees_of_freedom().item() == n_dof
        conserves = pair_forces(state)["forces"].sum(dim=0).abs().max() < 1e-12
        assert conserves == pair_forces.conserves_momentum


def test_full_list_asymmetric_pair_fn_forces_are_conservative() -> None:
    """Full-list forces of an asymmetric pair_fn equal -grad(E) and sum to zero."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.3, 1.1, 0.0]],
        dtype=torch.float64,
        device=DEVICE,
    )

    def make_state(pos: torch.Tensor) -> ts.SimState:
        return ts.SimState(
            positions=pos,
            masses=torch.ones(3, dtype=torch.float64, device=DEVICE),
            cell=30 * torch.eye(3, dtype=torch.float64, device=DEVICE),
            pbc=False,
            atomic_numbers=torch.tensor([1, 2, 2], device=DEVICE),
        )

    def asymmetric(dr: torch.Tensor, zi: torch.Tensor, zj: torch.Tensor) -> torch.Tensor:
        del zj
        return torch.where(zi == 1, 1.0, 3.0).to(dr) * torch.exp(-dr)

    model = PairPotentialModel(
        pair_fn=asymmetric, cutoff=5.0, dtype=torch.float64, device=DEVICE
    )
    forces = model(make_state(positions))["forces"]
    step = 1e-5
    grad = torch.zeros_like(positions)
    for atom, dim in torch.cartesian_prod(
        torch.arange(3, device=DEVICE), torch.arange(3, device=DEVICE)
    ).tolist():
        shift = torch.zeros_like(positions)
        shift[atom, dim] = step
        e_plus = model(make_state(positions + shift))["energy"]
        e_minus = model(make_state(positions - shift))["energy"]
        grad[atom, dim] = (e_plus - e_minus).item() / (2 * step)
    # central differences with step 1e-5 are accurate to ~1e-10 here
    torch.testing.assert_close(forces, -grad, rtol=0, atol=1e-9)
    torch.testing.assert_close(
        forces.sum(dim=0), torch.zeros(3, dtype=torch.float64, device=DEVICE)
    )
