"""Gradient descent optimizer implementation."""

from typing import TYPE_CHECKING, Any

from torch_sim.optimizers.cell_filters import (
    CellGradientDescentState,
    _apply_cell_step,
    _broadcast_param,
    _init_optim_state,
    _update_from_model,
    check_filter_kwargs,
)
from torch_sim.optimizers.state import GradientDescentState, PerSystemArg
from torch_sim.state import SimState


if TYPE_CHECKING:
    from torch_sim.models.interface import ModelInterface
    from torch_sim.optimizers.cell_filters import CellFilter, CellFilterFuncs


def gradient_descent_init(
    state: SimState,
    model: "ModelInterface",
    *,
    pos_lr: PerSystemArg = 0.01,
    cell_lr: PerSystemArg | None = None,
    cell_filter: "CellFilter | CellFilterFuncs | None" = None,
    **filter_kwargs: Any,
) -> "GradientDescentState | CellGradientDescentState":
    """Initialize a gradient descent optimization state.

    Args:
        state: SimState containing positions, masses, cell, etc.
        model: Model that computes energies, forces, and optionally stress
        pos_lr: Learning rate for atomic positions, a scalar or one value per system
        cell_lr: Learning rate for the cell, a scalar or one value per system.
            Defaults to 0.1 and needs a cell filter.
        cell_filter: Filter for cell optimization (None for position-only optimization)
        **filter_kwargs: Additional arguments passed to cell filter initialization

    Returns:
        Initialized state with forces, energy, learning rates and optional cell state

    Notes:
        Use cell_filter=None for position-only optimization.
        Use cell_filter=CellFilter.unit or CellFilter.frechet for cell optimization.
    """
    check_filter_kwargs(
        cell_filter, filter_kwargs if cell_lr is None else {"cell_lr": cell_lr}
    )
    broadcast = {"device": model.device, "dtype": model.dtype}
    n_systems = state.n_systems
    lrs = {"pos_lr": _broadcast_param(pos_lr, n_systems, name="pos_lr", **broadcast)}
    if cell_filter is not None:
        lrs["cell_lr"] = _broadcast_param(
            0.1 if cell_lr is None else cell_lr, n_systems, name="cell_lr", **broadcast
        )
    return _init_optim_state(
        state,
        model,
        model(state),
        (GradientDescentState, CellGradientDescentState),
        cell_filter,
        filter_kwargs,
        **lrs,
    )


def gradient_descent_step(
    state: "GradientDescentState | CellGradientDescentState", model: "ModelInterface"
) -> "GradientDescentState | CellGradientDescentState":
    """Perform one gradient descent step with the learning rates stored on the state.

    Moves the atoms along their forces. With a cell filter, the cell then moves along
    its forces and scales the atoms with it: the cell forces are the energy gradient at
    fixed fractional coordinates, so atoms that kept their Cartesian positions would
    leave e.g. the sites of a strained perfect crystal.

    Args:
        state: Current optimization state
        model: Model that computes energies, forces, and optionally stress

    Returns:
        Updated state after one optimization step
    """
    atom_lr = state.pos_lr[state.system_idx].unsqueeze(-1)
    state.set_constrained_positions(state.positions + atom_lr * state.forces)

    if isinstance(state, CellGradientDescentState):
        cell_lr = state.cell_lr.view(state.n_systems, 1, 1)
        _apply_cell_step(state, cell_lr * state.cell_forces)

    _update_from_model(state, model)
    return state
