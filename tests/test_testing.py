"""Tests for torch_sim.testing."""

import pytest
import torch

from tests.conftest import DEVICE, DTYPE
from torch_sim.testing import SIMSTATE_GENERATORS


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
