"""Tests for the Lennard-Jones pair functions and wrapped model."""

import torch

import torch_sim as ts
from tests.conftest import DEVICE
from tests.models.conftest import dummy_z
from torch_sim.models.lennard_jones import (
    LennardJonesModel,
    lennard_jones_pair,
    lennard_jones_pair_force,
)


def test_lennard_jones_pair_minimum() -> None:
    """Minimum of LJ is at r = 2^(1/6) * sigma with energy -epsilon."""
    dr = torch.linspace(0.9, 1.5, 500)
    z = dummy_z(len(dr))
    energies = lennard_jones_pair(dr, z, z, sigma=1.0, epsilon=1.0)
    min_r = dr[energies.argmin()]
    assert abs(min_r.item() - 2 ** (1 / 6)) < 0.01
    r_min = torch.tensor([2 ** (1 / 6)])
    e_min = lennard_jones_pair(r_min, dummy_z(1), dummy_z(1), sigma=1.0, epsilon=2.0)
    torch.testing.assert_close(e_min, torch.tensor([-2.0]), rtol=1e-5, atol=1e-5)


def test_lennard_jones_pair_epsilon_scaling() -> None:
    """Energy and force scale linearly with epsilon."""
    dr = torch.tensor([1.5])
    z = dummy_z(1)
    e1 = lennard_jones_pair(dr, z, z, sigma=1.0, epsilon=1.0)
    e3 = lennard_jones_pair(dr, z, z, sigma=1.0, epsilon=3.0)
    torch.testing.assert_close(e3, 3.0 * e1)
    f1 = lennard_jones_pair_force(dr, z, z, sigma=1.0, epsilon=1.0)
    f2 = lennard_jones_pair_force(dr, z, z, sigma=1.0, epsilon=2.0)
    torch.testing.assert_close(f2, 2.0 * f1)


def test_lennard_jones_pair_repulsive_core() -> None:
    """Energy and force are repulsive at short and attractive at long distances."""
    z = dummy_z(1)
    close, far = torch.tensor([0.5]), torch.tensor([2.0])
    e_close, e_far = lennard_jones_pair(close, z, z), lennard_jones_pair(far, z, z)
    assert e_close > 0 > e_far
    f_close = lennard_jones_pair_force(close, z, z)
    f_far = lennard_jones_pair_force(far, z, z)
    assert f_close > 0 > f_far
    assert abs(f_close) > abs(f_far)


def test_lennard_jones_pair_zero_distance() -> None:
    """Energy, its gradient and the force are finite at zero distance."""
    dr = torch.zeros(2, requires_grad=True)
    z = dummy_z(2)
    energy = lennard_jones_pair(dr, z, z)
    assert torch.isfinite(energy).all()
    assert torch.isfinite(torch.autograd.grad(energy.sum(), dr)[0]).all()
    assert torch.isfinite(lennard_jones_pair_force(dr.detach(), z, z)).all()


def test_lennard_jones_force_energy_consistency() -> None:
    """Force is consistent with the energy gradient."""
    dr = torch.linspace(0.8, 2.0, 100, dtype=torch.float64, requires_grad=True)
    z = dummy_z(len(dr))
    params = {"sigma": 1.1, "epsilon": 0.7}
    (grad,) = torch.autograd.grad(lennard_jones_pair(dr, z, z, **params).sum(), dr)
    force = lennard_jones_pair_force(dr.detach(), z, z, **params)
    torch.testing.assert_close(force, -grad, rtol=1e-12, atol=1e-12)


def test_lennard_jones_model_mixed_pbc_batch(
    ar_supercell_sim_state: ts.SimState, benzene_sim_state: ts.SimState
) -> None:
    """A batch mixing periodic and non-periodic systems matches per-system results."""
    model = LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        cutoff=2.5 * 3.405,
        dtype=torch.float64,
        compute_forces=True,
        device=DEVICE,
    )
    mixed = ts.concatenate_states([ar_supercell_sim_state, benzene_sim_state])
    assert mixed.pbc.tolist() == [[True, True, True], [False, False, False]]

    batched = model(mixed)
    for sys_idx, single in enumerate((ar_supercell_sim_state, benzene_sim_state)):
        single_results = model(single)
        torch.testing.assert_close(
            batched["energy"][sys_idx], single_results["energy"][0]
        )
        mask = mixed.system_idx == sys_idx
        torch.testing.assert_close(batched["forces"][mask], single_results["forces"])
