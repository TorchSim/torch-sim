"""Gradient descent optimizer implementation."""

from typing import TYPE_CHECKING, Any

import torch

from torch_sim.optimizers.cell_filters import (
    CellOptimState,
    _broadcast_param,
    _init_optim_state,
    _update_from_model,
    check_filter_kwargs,
)
from torch_sim.optimizers.state import OptimState
from torch_sim.state import SimState


if TYPE_CHECKING:
    from torch_sim.models.interface import ModelInterface
    from torch_sim.optimizers.cell_filters import CellFilter, CellFilterFuncs


def gradient_descent_init(
    state: SimState,
    model: "ModelInterface",
    *,
    cell_filter: "CellFilter | CellFilterFuncs | None" = None,
    **filter_kwargs: Any,
) -> "OptimState | CellOptimState":
    """Initialize a gradient descent optimization state.

    Args:
        state: SimState containing positions, masses, cell, etc.
        model: Model that computes energies, forces, and optionally stress
        cell_filter: Filter for cell optimization (None for position-only optimization)
        **filter_kwargs: Additional arguments passed to cell filter initialization

    Returns:
        Initialized OptimState with forces, energy, and optional cell state

    Notes:
        Use cell_filter=None for position-only optimization.
        Use cell_filter=CellFilter.unit or CellFilter.frechet for cell optimization.
    """
    check_filter_kwargs(cell_filter, filter_kwargs)
    return _init_optim_state(
        state,
        model,
        model(state),
        (OptimState, CellOptimState),
        cell_filter,
        filter_kwargs,
    )


def gradient_descent_step(
    state: "OptimState | CellOptimState",
    model: "ModelInterface",
    *,
    pos_lr: float | torch.Tensor = 0.01,
    cell_lr: float | torch.Tensor = 0.1,
) -> "OptimState | CellOptimState":
    """Perform one gradient descent optimization step.

    Updates atomic positions and optionally cell parameters based on the filter.

    Args:
        state: Current optimization state
        model: Model that computes energies, forces, and optionally stress
        pos_lr: Learning rate(s) for atomic positions
        cell_lr: Learning rate(s) for cell optimization (ignored if no cell filter)

    Returns:
        Updated OptimState after one optimization step
    """
    pos_lr = _broadcast_param(
        pos_lr, state.n_systems, device=model.device, dtype=model.dtype, name="pos_lr"
    )
    atom_lr = pos_lr[state.system_idx].unsqueeze(-1)
    state.set_constrained_positions(state.positions + atom_lr * state.forces)

    if isinstance(state, CellOptimState):
        _init_fn, step_fn = state.cell_filter
        step_fn(state, cell_lr)

    _update_from_model(state, model)
    return state
