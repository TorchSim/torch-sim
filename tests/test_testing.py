"""Tests for torch_sim.testing."""

import pytest
import torch
from ase import Atoms
from ase.calculators.lj import LennardJones

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.constraints import FixAtoms
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.testing import SIMSTATE_GENERATORS, assert_model_calculator_consistency


@pytest.mark.parametrize("name", ["si_sim_state", "sio2_sim_state"])
def test_rattled_states_are_seeded(name: str) -> None:
    """Rattled generators displace every atom, identically whatever the global seed."""
    crystal = SIMSTATE_GENERATORS[name](DEVICE, DTYPE)
    rattled = SIMSTATE_GENERATORS[f"rattled_{name}"](DEVICE, DTYPE)
    torch.manual_seed(1)
    assert torch.equal(
        SIMSTATE_GENERATORS[f"rattled_{name}"](DEVICE, DTYPE).positions, rattled.positions
    )

    distances = (rattled.positions - crystal.positions).norm(dim=-1)
    assert 0 < distances.min() < distances.max() < 1  # Weibull distances of scale 0.1 A
    assert torch.equal(rattled.cell, crystal.cell)


def test_model_calculator_consistency_ignores_constraints(
    ar_atoms: Atoms, lj_model: LennardJonesModel
) -> None:
    """Raw forces are compared, as models don't apply the constraints of a state."""
    ar_atoms.rattle(0.1, seed=0)
    state = ts.io.atoms_to_state(ar_atoms, DEVICE, DTYPE)
    state.constraints = [FixAtoms(atom_idx=[0])]
    calculator = LennardJones(sigma=3.405, epsilon=0.0104, rc=2.5 * 3.405)
    # ASE shifts the pair energy to zero at the cutoff, which forces don't see
    assert_model_calculator_consistency(lj_model, calculator, state, energy_atol=0.03)
