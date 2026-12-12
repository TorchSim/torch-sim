import pytest
import torch

from torch_sim.constraints import FixAtoms
from torch_sim.optimizers.state import BFGSState, FireState, LBFGSState, OptimState
from torch_sim.state import SimState, concatenate_states


F64 = torch.float64
POSITIONS = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=F64)
FORCES = torch.tensor([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]], dtype=F64)


@pytest.mark.parametrize(
    ("state_cls", "extra_data"),
    [
        (OptimState, {}),
        (
            FireState,
            {
                "velocities": torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=F64),
                "dt": torch.tensor([0.01], dtype=F64),
                "alpha": torch.tensor([0.1], dtype=F64),
                "n_pos": torch.tensor([5], dtype=torch.int32),
            },
        ),
        (
            BFGSState,
            {
                "hessian": torch.eye(6, dtype=F64).unsqueeze(0),
                "prev_forces": FORCES.clone(),
                "prev_positions": POSITIONS.clone(),
                "alpha": torch.tensor([70.0], dtype=F64),
                "max_step": torch.tensor([0.2], dtype=F64),
                "n_iter": torch.tensor([0], dtype=torch.int32),
                "atom_idx_in_system": torch.arange(2),
                "max_atoms": torch.tensor([2]),
            },
        ),
        (
            LBFGSState,
            {
                "prev_forces": FORCES.clone(),
                "prev_positions": POSITIONS.clone(),
                "s_history": torch.zeros((1, 0, 2, 3), dtype=F64),  # [S, H, M, 3]
                "y_history": torch.zeros((1, 0, 2, 3), dtype=F64),
                "step_size": torch.tensor([1.0], dtype=F64),
                "alpha": torch.tensor([70.0], dtype=F64),
                "n_iter": torch.tensor([0], dtype=torch.int32),
                "max_atoms": torch.tensor([2]),
            },
        ),
    ],
    ids=["optim", "fire", "bfgs", "lbfgs"],
)
def test_optimizer_state_stores_fields(
    state_cls: type[OptimState], extra_data: dict[str, torch.Tensor]
) -> None:
    """Optimizer states keep every field they are constructed with."""
    sim_state = SimState(
        positions=POSITIONS.clone(),
        masses=torch.tensor([1.0, 2.0], dtype=F64),
        cell=torch.eye(3, dtype=F64).unsqueeze(0),
        pbc=True,
        atomic_numbers=torch.tensor([1, 6]),
        system_idx=torch.zeros(2, dtype=torch.int64),
    )
    data = {
        "forces": FORCES.clone(),
        "energy": torch.tensor([1.5], dtype=F64),
        "stress": torch.zeros(1, 3, 3, dtype=F64),
        **extra_data,
    }

    state = state_cls(**sim_state.attributes, **data)

    for name, value in data.items():
        assert torch.equal(getattr(state, name), value), name

    state.store_model_extras({"forces": state.forces})
    for copied in (state.clone(), state[0], concatenate_states([state, state])):
        assert copied.model_outputs["forces"] is copied.forces
    override = state_cls.from_state(state, forces=torch.zeros_like(FORCES))
    assert torch.equal(override.model_outputs["forces"], override.forces)

    state.constraints = FixAtoms(atom_idx=[0])
    constrained = state.split()[0]
    assert constrained.forces[0].count_nonzero() == 0
    assert torch.equal(state.forces, FORCES)
    assert torch.equal(constrained.model_outputs["forces"], FORCES)
    assert torch.equal(constrained.clone().model_outputs["forces"], FORCES)
