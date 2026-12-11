"""Tests for the Morse pair functions and wrapped model."""

import torch

from tests.models.conftest import dummy_z
from torch_sim.models.morse import morse_pair, morse_pair_force


def test_morse_pair_minimum_at_sigma() -> None:
    """Morse minimum is at r = sigma with energy -epsilon."""
    dr = torch.linspace(0.5, 2.0, 500)
    z = dummy_z(len(dr))
    energies = morse_pair(dr, z, z, sigma=1.0, epsilon=5.0, alpha=5.0)
    min_r = dr[energies.argmin()]
    assert abs(min_r.item() - 1.0) < 0.01
    e_min = morse_pair(torch.tensor([1.0]), z[:1], z[:1], sigma=1.0, epsilon=5.0)
    torch.testing.assert_close(e_min, torch.tensor([-5.0]), rtol=1e-5, atol=1e-5)


def test_morse_pair_epsilon_scaling() -> None:
    """Energy and force scale linearly with epsilon."""
    dr = torch.tensor([1.5])
    z = dummy_z(1)
    e1 = morse_pair(dr, z, z, epsilon=1.0)
    e2 = morse_pair(dr, z, z, epsilon=2.0)
    torch.testing.assert_close(e2, 2.0 * e1, rtol=1e-5, atol=1e-5)
    f1 = morse_pair_force(dr, z, z, epsilon=1.0)
    f2 = morse_pair_force(dr, z, z, epsilon=2.0)
    torch.testing.assert_close(f2, 2.0 * f1)


def test_morse_force_energy_consistency() -> None:
    """Force is consistent with the energy gradient."""
    dr = torch.linspace(0.8, 2.0, 100, dtype=torch.float64, requires_grad=True)
    z = dummy_z(len(dr))
    params = {"sigma": 1.1, "epsilon": 0.7, "alpha": 3.0}
    (grad,) = torch.autograd.grad(morse_pair(dr, z, z, **params).sum(), dr)
    force = morse_pair_force(dr.detach(), z, z, **params)
    torch.testing.assert_close(force, -grad, rtol=1e-12, atol=1e-12)


def test_morse_alpha_effect() -> None:
    """Larger alpha values make the potential well narrower."""
    dr = torch.linspace(0.8, 1.2, 100)
    z = dummy_z(len(dr))

    energy1 = morse_pair(dr, z, z, alpha=5.0)
    energy2 = morse_pair(dr, z, z, alpha=10.0)

    def get_well_width(energy: torch.Tensor) -> torch.Tensor:
        min_e = torch.min(energy)
        half_e = min_e / 2
        mask = energy < half_e
        return dr[mask].max() - dr[mask].min()

    assert get_well_width(energy2) < get_well_width(energy1)
