"""Tests for the particle life force function and wrapped model."""

import pytest
import torch

import torch_sim as ts
from torch_sim.models.particle_life import ParticleLifeModel, particle_life_pair_force


def _dummy_z(n: int) -> torch.Tensor:
    return torch.ones(n, dtype=torch.long)


@pytest.mark.parametrize("sigma", [1.0, 5.26])
def test_force_sign_and_sigma_scaling(sigma: float) -> None:
    """Core repels, hump attracts, and the shape scales with sigma without jumps."""
    x = torch.tensor([0.1, 0.2, 0.5, 0.65, 0.9, 0.999, 1.0], dtype=torch.float64)
    z = _dummy_z(len(x))
    force = particle_life_pair_force(x * sigma, z, z, A=1.0, beta=0.3, sigma=sigma)
    expected = torch.tensor(
        [2 / 3, 1 / 3, -4 / 7, -1.0, -2 / 7, -0.002 / 0.7, 0.0], dtype=torch.float64
    )
    torch.testing.assert_close(force, expected, rtol=0, atol=1e-12)


def test_model_rejects_unknown_kwargs() -> None:
    """Misspelled or legacy keyword arguments raise instead of being ignored."""
    with pytest.raises(TypeError, match="unexpected keyword argument 'A'"):
        ParticleLifeModel(A=2.0)  # ty: ignore[unknown-argument]


def test_model_core_pushes_particles_apart() -> None:
    """Two particles closer than beta * sigma are pushed apart."""
    state = ts.SimState(
        positions=torch.tensor([[5.0, 5.0, 5.0], [5.1, 5.0, 5.0]], dtype=torch.float64),
        masses=torch.ones(2, dtype=torch.float64),
        cell=20 * torch.eye(3, dtype=torch.float64),
        pbc=False,
        atomic_numbers=torch.ones(2, dtype=torch.long),
    )
    model = ParticleLifeModel(sigma=1.0, epsilon=1.0, beta=0.3, cutoff=1.0)
    forces = model(state)["forces"]
    expected = torch.tensor([[-2 / 3, 0, 0], [2 / 3, 0, 0]], dtype=torch.float64)
    torch.testing.assert_close(forces, expected, rtol=0, atol=1e-12)


def test_zero_beyond_sigma() -> None:
    """Force is zero at and beyond sigma."""
    dr = torch.tensor([1.0, 1.5])
    z = _dummy_z(2)
    f = particle_life_pair_force(dr, z, z, A=1.0, beta=0.3, sigma=1.0)
    assert (f == 0.0).all()


def test_amplitude_scaling() -> None:
    """Outer-region force scales with A."""
    dr = torch.tensor([0.6])  # between beta and sigma
    z = _dummy_z(1)
    f1 = particle_life_pair_force(dr, z, z, A=1.0, beta=0.3, sigma=1.0)
    f2 = particle_life_pair_force(dr, z, z, A=3.0, beta=0.3, sigma=1.0)
    torch.testing.assert_close(f2, 3.0 * f1)


def test_particle_life_model_evaluation(si_double_sim_state: ts.SimState) -> None:
    """ParticleLifeModel (wrapped PairForcesModel) evaluates correctly."""
    model = ParticleLifeModel(
        epsilon=1.0,
        beta=0.3,
        sigma=5.26,
        dtype=si_double_sim_state.dtype,
        compute_stress=True,
    )
    assert model.cutoff == 5.26  # force is zero beyond sigma
    results = model(si_double_sim_state)
    assert "energy" in results
    assert "forces" in results
    assert "stress" in results
    assert results["energy"].shape == (si_double_sim_state.n_systems,)
    assert results["forces"].shape == (si_double_sim_state.n_atoms, 3)
    assert results["stress"].shape == (si_double_sim_state.n_systems, 3, 3)
    # Energy should be zeros for PairForcesModel
    assert torch.allclose(
        results["energy"],
        torch.zeros(si_double_sim_state.n_systems, dtype=si_double_sim_state.dtype),
    )


def test_particle_life_model_force_conservation(
    si_double_sim_state: ts.SimState,
) -> None:
    """ParticleLifeModel forces sum to zero (Newton's third law)."""
    model = ParticleLifeModel(epsilon=1.0, beta=0.3, sigma=5.26, dtype=torch.float64)
    results = model(si_double_sim_state)
    for sys_idx in range(si_double_sim_state.n_systems):
        mask = si_double_sim_state.system_idx == sys_idx
        assert torch.allclose(
            results["forces"][mask].sum(dim=0),
            torch.zeros(3, dtype=torch.float64),
            atol=1e-10,
        )
