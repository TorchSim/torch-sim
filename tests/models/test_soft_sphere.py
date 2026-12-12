"""Tests for the soft sphere pair functions, wrapped model, and multi-species models."""

import pytest
import torch

import torch_sim as ts
from tests.models.conftest import dummy_z
from torch_sim.models.soft_sphere import (
    MultiSoftSpherePairFn,
    SoftSphereMultiModel,
    soft_sphere_pair,
    soft_sphere_pair_force,
)


def _make_mss(
    sigma: float = 1.0, epsilon: float = 1.0, alpha: float = 2.0
) -> MultiSoftSpherePairFn:
    """Two-species MultiSoftSpherePairFn with uniform parameters."""
    return MultiSoftSpherePairFn(
        atomic_numbers=torch.tensor([18, 36]),
        sigma_matrix=torch.full((2, 2), sigma),
        epsilon_matrix=torch.full((2, 2), epsilon),
        alpha_matrix=torch.full((2, 2), alpha),
    )


@pytest.mark.parametrize(
    ("alpha", "active_energy", "active_gradient"),
    [
        (0.5, 1.4142135623730951, -1.4142135623730951),
        (2.5, 0.07071067811865477, -0.3535533905932738),
    ],
)
def test_soft_sphere_fractional_gradient_inside_and_beyond_sigma(
    alpha: float, active_energy: float, active_gradient: float
) -> None:
    """Fractional powers preserve active pairs and have zero gradient beyond sigma."""
    dr = torch.tensor([0.5, 1.5, 2.0], dtype=torch.float64, requires_grad=True)
    z = dummy_z(len(dr))
    energy = soft_sphere_pair(dr, z, z, sigma=1.0, alpha=alpha)
    (gradient,) = torch.autograd.grad(energy.sum(), dr)

    torch.testing.assert_close(
        energy, torch.tensor([active_energy, 0.0, 0.0], dtype=torch.float64)
    )
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(
        gradient, torch.tensor([active_gradient, 0.0, 0.0], dtype=torch.float64)
    )


@pytest.mark.parametrize(
    ("positions_x", "atomic_numbers", "energy", "force_x"),
    [
        pytest.param([0.0, 1.5, 5.0], [18, 18, 36], 0.0, [0.0, 0.0, 0.0], id="inactive"),
        # Only the r=0.5 pair is active: V=0.4*0.5**2.5 and |F|=0.5**1.5.
        pytest.param(
            [0.0, 0.5, 1.7, 5.0],
            [18, 18, 18, 36],
            0.07071067811865477,
            [-0.3535533905932738, 0.3535533905932738, 0.0, 0.0],
            id="active",
        ),
    ],
)
def test_multispecies_fractional_pair_support(
    positions_x: list[float],
    atomic_numbers: list[int],
    energy: float,
    force_x: list[float],
) -> None:
    """Neighbors outside their species sigma get finite zero force beside active pairs."""
    model = SoftSphereMultiModel(
        atomic_numbers=torch.tensor([18, 36]),
        sigma_matrix=torch.tensor([[1.0, 2.0], [2.0, 2.0]], dtype=torch.float64),
        alpha_matrix=torch.full((2, 2), 2.5, dtype=torch.float64),
        dtype=torch.float64,
        compute_forces=True,
    )
    n_atoms = len(positions_x)
    positions = torch.zeros(n_atoms, 3, dtype=torch.float64)
    positions[:, 0] = torch.tensor(positions_x, dtype=torch.float64)
    state = ts.SimState(
        positions=positions,
        cell=10.0 * torch.eye(3, dtype=torch.float64),
        pbc=False,
        masses=torch.ones(n_atoms, dtype=torch.float64),
        atomic_numbers=torch.tensor(atomic_numbers),
    )
    results = model(state)
    torch.testing.assert_close(
        results["energy"], torch.tensor([energy], dtype=torch.float64)
    )
    expected_forces = torch.zeros_like(positions)
    expected_forces[:, 0] = torch.tensor(force_x, dtype=torch.float64)
    torch.testing.assert_close(results["forces"], expected_forces)


@pytest.mark.parametrize("multi_species", [False, True], ids=["single", "multi"])
def test_soft_sphere_support(*, multi_species: bool) -> None:
    """Energy is non-negative for r < sigma and zero for r >= sigma."""
    pair_fn = _make_mss(sigma=1.0) if multi_species else soft_sphere_pair
    dr = torch.cat([torch.linspace(0.1, 0.99, 50), torch.tensor([1.0, 1.5, 2.0])])
    z = torch.full((len(dr),), 18)
    energy = pair_fn(dr, z, z)
    assert (energy[:50] >= 0).all()
    assert (energy[50:] == 0).all()


@pytest.mark.parametrize(
    ("distance", "expected"),
    [(0.5, 0.125), (1.0, 0.0), (1.5, 0.0)],
    ids=["inside", "at_sigma", "beyond"],
)
def test_soft_sphere_pair_single(distance: float, expected: float) -> None:
    """Soft-sphere energy for sigma=1, epsilon=1, alpha=2 at single distances."""
    z = dummy_z(1)
    energy = soft_sphere_pair(torch.tensor([distance]), z, z, sigma=1.0, alpha=2.0)
    torch.testing.assert_close(energy, torch.tensor([expected]))


@pytest.mark.parametrize("alpha", [1.5, 2.0, 2.5])
def test_soft_sphere_pair_force_is_negative_energy_gradient(alpha: float) -> None:
    """soft_sphere_pair_force equals -dE/dr of soft_sphere_pair, zero beyond sigma."""
    dr = torch.tensor([0.2, 0.5, 0.9, 1.0, 1.3], dtype=torch.float64, requires_grad=True)
    z = dummy_z(len(dr))
    params = {"sigma": 1.0, "epsilon": 0.7, "alpha": alpha}
    (grad,) = torch.autograd.grad(soft_sphere_pair(dr, z, z, **params).sum(), dr)
    force = soft_sphere_pair_force(dr.detach(), z, z, **params)
    torch.testing.assert_close(force, -grad, rtol=1e-12, atol=1e-14)
    assert torch.equal(force[dr.detach() >= 1.0], torch.zeros(2, dtype=torch.float64))


def test_multi_soft_sphere_species_lookup() -> None:
    """Different species pairs use the correct off-diagonal parameters."""
    fn = MultiSoftSpherePairFn(
        atomic_numbers=torch.tensor([18, 36]),
        sigma_matrix=torch.tensor([[1.0, 2.0], [2.0, 3.0]]),
        epsilon_matrix=torch.ones(2, 2),
        alpha_matrix=torch.full((2, 2), 2.0),
    )
    # r=0.5 is inside both sigma=1.0 (18-18) and sigma=2.0 (18-36), but the cross
    # pair's larger sigma makes (1 - r/sigma) and hence its energy larger
    e_same, e_cross = fn(
        torch.tensor([0.5, 0.5]), torch.tensor([18, 18]), torch.tensor([18, 36])
    )
    assert e_cross > e_same > 0
    # species without parameters raise instead of borrowing another species' row
    for unknown in (10, 54):
        with pytest.raises(ValueError, match=rf"atomic numbers \[{unknown}\]"):
            fn(torch.tensor([0.5]), torch.tensor([18]), torch.tensor([unknown]))


def test_multi_soft_sphere_alpha_matrix_default() -> None:
    """Omitting alpha_matrix defaults to 2.0 for all pairs, in sigma's dtype."""
    ones_64 = torch.ones(2, 2, dtype=torch.float64)
    fn_64 = MultiSoftSpherePairFn(torch.tensor([18, 36]), ones_64, ones_64)
    assert fn_64.alpha_matrix.dtype == torch.float64
    fn_default = MultiSoftSpherePairFn(
        atomic_numbers=torch.tensor([18, 36]),
        sigma_matrix=torch.full((2, 2), 1.0),
        epsilon_matrix=torch.full((2, 2), 1.0),
    )
    fn_explicit = _make_mss(sigma=1.0, epsilon=1.0, alpha=2.0)
    dr = torch.tensor([0.5])
    zi = zj = torch.tensor([18])
    torch.testing.assert_close(fn_default(dr, zi, zj), fn_explicit(dr, zi, zj))


def test_multispecies_initialization_defaults() -> None:
    """Multi-species model initializes with default parameters in its dtype."""
    for dtype in (torch.float32, torch.float64):
        model = SoftSphereMultiModel(atomic_numbers=torch.tensor([0, 1]), dtype=dtype)
        for matrix, value in (
            (model.sigma_matrix, 1.0),
            (model.epsilon_matrix, 1.0),
            (model.alpha_matrix, 2.0),
        ):
            torch.testing.assert_close(matrix, torch.full((2, 2), value, dtype=dtype))


def test_multispecies_initialization_custom() -> None:
    """Multi-species model stores custom parameter matrices."""
    sigma_matrix = torch.tensor([[1.0, 1.5], [1.5, 2.0]], dtype=torch.float64)
    epsilon_matrix = torch.tensor([[1.0, 0.5], [0.5, 1.5]], dtype=torch.float64)
    alpha_matrix = torch.tensor([[2.0, 3.0], [3.0, 4.0]], dtype=torch.float64)

    model = SoftSphereMultiModel(
        atomic_numbers=torch.tensor([0, 1]),
        sigma_matrix=sigma_matrix,
        epsilon_matrix=epsilon_matrix,
        alpha_matrix=alpha_matrix,
        cutoff=3.0,
        dtype=torch.float64,
    )

    assert model.sigma_matrix is sigma_matrix  # kept as is, e.g. to stay a graph leaf
    assert torch.allclose(model.epsilon_matrix, epsilon_matrix)
    assert torch.allclose(model.alpha_matrix, alpha_matrix)
    assert model.cutoff == 3.0

    # matrices of another dtype are cast to the model's, so that it can evaluate
    model_32 = SoftSphereMultiModel(
        atomic_numbers=torch.tensor([0, 1]),
        sigma_matrix=sigma_matrix,
        epsilon_matrix=epsilon_matrix,
        dtype=torch.float32,
    )
    assert model_32.sigma_matrix.dtype == model_32.alpha_matrix.dtype == torch.float32
    state = ts.SimState(
        positions=torch.tensor([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]]),
        cell=torch.eye(3) * 5.0,
        pbc=True,
        masses=torch.ones(2),
        atomic_numbers=torch.tensor([0, 1]),
    )
    energy = model_32(state)["energy"]
    assert energy.dtype == torch.float32
    # epsilon / alpha * (1 - r / sigma)^alpha for the 0-1 pair
    torch.testing.assert_close(energy, torch.tensor([0.5 / 2 * (1 - 0.7 / 1.5) ** 2]))


def test_multispecies_matrix_validation() -> None:
    """Incorrectly sized matrices raise ValueError."""
    sigma_matrix = torch.tensor([[1.0, 1.5], [1.5, 2.0]])
    epsilon_matrix = torch.tensor([[1.0, 0.5], [0.5, 1.5]])

    with pytest.raises(ValueError, match="sigma_matrix must have shape"):
        SoftSphereMultiModel(
            atomic_numbers=torch.tensor([0, 1, 2]),
            sigma_matrix=sigma_matrix,
            epsilon_matrix=epsilon_matrix,
        )


@pytest.mark.parametrize(
    ("matrix_name", "matrix"),
    [
        ("sigma_matrix", torch.tensor([[1.0, 1.5], [2.0, 2.0]])),
        ("epsilon_matrix", torch.tensor([[1.0, 0.5], [0.7, 1.5]])),
        ("alpha_matrix", torch.tensor([[2.0, 3.0], [4.0, 4.0]])),
    ],
)
def test_matrix_symmetry_validation(matrix_name: str, matrix: torch.Tensor) -> None:
    """Parameter matrices are validated for symmetry."""
    symmetric_matrix = torch.tensor([[1.0, 1.5], [1.5, 2.0]])
    matrices = dict.fromkeys(
        ("sigma_matrix", "epsilon_matrix", "alpha_matrix"), symmetric_matrix
    )
    matrices[matrix_name] = matrix

    with pytest.raises(ValueError, match="is not symmetric"):
        SoftSphereMultiModel(
            atomic_numbers=torch.tensor([0, 1]),
            sigma_matrix=matrices["sigma_matrix"],
            epsilon_matrix=matrices["epsilon_matrix"],
            alpha_matrix=matrices["alpha_matrix"],
        )


def test_multispecies_cutoff_default() -> None:
    """Default cutoff is the maximum sigma value."""
    sigma_matrix = torch.tensor([[1.0, 1.5, 2.0], [1.5, 2.0, 2.5], [2.0, 2.5, 3.0]])
    model = SoftSphereMultiModel(
        atomic_numbers=torch.tensor([0, 1, 2]), sigma_matrix=sigma_matrix
    )
    assert model.cutoff == 3.0


def test_multispecies_evaluation() -> None:
    """Energy and forces match an explicit sum over same- and cross-species pairs."""
    sigma_matrix = torch.tensor([[1.0, 0.8], [0.8, 0.6]], dtype=torch.float64)
    epsilon_matrix = torch.tensor([[1.0, 0.5], [0.5, 2.0]], dtype=torch.float64)
    alpha_matrix = torch.tensor([[2.0, 1.5], [1.5, 2.5]], dtype=torch.float64)
    model = SoftSphereMultiModel(
        atomic_numbers=torch.tensor([0, 1]),
        sigma_matrix=sigma_matrix,
        epsilon_matrix=epsilon_matrix,
        alpha_matrix=alpha_matrix,
        dtype=torch.float64,
        compute_forces=True,
    )
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.5, 0.1, 0.0], [0.1, 0.4, 0.0], [0.55, 0.5, 0.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    species = torch.tensor([0, 0, 1, 1])
    state = ts.SimState(
        positions=positions.detach(),
        cell=torch.eye(3, dtype=torch.float64) * 2.0,
        pbc=True,
        masses=torch.ones(4, dtype=torch.float64),
        atomic_numbers=species,
    )
    results = model(state)

    # periodic images are at least 1.45 apart, beyond every sigma
    idx_i, idx_j = torch.triu_indices(4, 4, offset=1)
    species_i, species_j = species[idx_i], species[idx_j]
    energy = soft_sphere_pair(
        (positions[idx_i] - positions[idx_j]).norm(dim=1),
        species_i,
        species_j,
        sigma=sigma_matrix[species_i, species_j],
        epsilon=epsilon_matrix[species_i, species_j],
        alpha=alpha_matrix[species_i, species_j],
    ).sum()
    (grad,) = torch.autograd.grad(energy, positions)
    assert energy > 0.1
    assert grad.abs().min() > 1e-3  # every force component is non-trivial
    torch.testing.assert_close(results["energy"], energy.detach()[None])
    torch.testing.assert_close(results["forces"], -grad)
