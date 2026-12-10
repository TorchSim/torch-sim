"""FIRE (Fast Inertial Relaxation Engine) optimizer implementation."""

from typing import TYPE_CHECKING, Any, get_args

import torch

import torch_sim.math as tsm
from torch_sim._duecredit import dcite
from torch_sim.math import _sum_per_system
from torch_sim.optimizers.cell_filters import (
    CellFireState,
    _apply_cell_step,
    _broadcast_param,
    _init_optim_state,
    _update_from_model,
    check_filter_kwargs,
)
from torch_sim.optimizers.state import FireState
from torch_sim.state import SimState


if TYPE_CHECKING:
    from torch_sim.models.interface import ModelInterface
    from torch_sim.optimizers import FireFlavor
    from torch_sim.optimizers.cell_filters import CellFilter, CellFilterFuncs


@dcite("10.1103/PhysRevLett.97.170201")
def fire_init(
    state: SimState,
    model: "ModelInterface",
    *,
    dt_start: float | torch.Tensor = 0.1,
    alpha_start: float | torch.Tensor = 0.1,
    cell_filter: "CellFilter | CellFilterFuncs | None" = None,
    **filter_kwargs: Any,
) -> "FireState | CellFireState":
    """Initialize a FIRE optimization state.

    Creates an optimizer that performs FIRE (Fast Inertial Relaxation Engine)
    optimization on atomic positions and optionally cell parameters.

    Args:
        state: Input SimState
        model: Model that computes energies, forces, and optionally stress
        dt_start: Initial timestep per optimizer group (scalar or shape ``(n_groups,)``)
        alpha_start: Initial mixing parameter per optimizer group
            (scalar or shape ``(n_groups,)``)
        cell_filter: Filter for cell optimization (None for position-only optimization)
        **filter_kwargs: Additional arguments passed to cell filter initialization

    Returns:
        FireState with initialized optimization tensors

    Notes:
        - The FIRE flavor is a ``fire_step`` argument
        - Use cell_filter=CellFilter.unit or CellFilter.frechet for cell optimization
    """
    check_filter_kwargs(cell_filter, filter_kwargs)
    device, dtype = model.device, model.dtype
    n_groups = state.n_groups
    fire_state = _init_optim_state(
        state,
        model,
        model(state),
        (FireState, CellFireState),
        cell_filter,
        filter_kwargs,
        # NaN velocities mark groups that haven't taken a step yet
        velocities=torch.full(
            state.positions.shape, torch.nan, device=device, dtype=dtype
        ),
        dt=_broadcast_param(
            dt_start, n_groups, device=device, dtype=dtype, name="dt_start"
        ),
        alpha=_broadcast_param(
            alpha_start, n_groups, device=device, dtype=dtype, name="alpha_start"
        ),
        n_pos=torch.zeros((n_groups,), device=device, dtype=torch.int32),
    )
    if isinstance(fire_state, CellFireState):
        fire_state.cell_velocities = torch.full(
            fire_state.cell_forces.shape, torch.nan, device=device, dtype=dtype
        )
    return fire_state


def fire_step(
    state: "FireState | CellFireState",
    model: "ModelInterface",
    *,
    dt_max: float | torch.Tensor = 1.0,
    n_min: int | torch.Tensor = 5,
    f_inc: float | torch.Tensor = 1.1,
    f_dec: float | torch.Tensor = 0.5,
    alpha_start: float | torch.Tensor = 0.1,
    f_alpha: float | torch.Tensor = 0.99,
    max_step: float | torch.Tensor = 0.2,
    fire_flavor: "FireFlavor" = "ase_fire",
) -> "FireState | CellFireState":
    """Perform one FIRE optimization step.

    Args:
        state: Current FIRE optimization state
        model: Model that computes energies, forces, and optionally stress
        dt_max: Maximum allowed timestep
        n_min: Minimum steps before timestep increase
        f_inc: Factor for timestep increase when power is positive
        f_dec: Factor for timestep decrease when power is negative
        alpha_start: Initial velocity mixing parameter
        f_alpha: Factor for mixing parameter decrease
        max_step: Cap on the norm of each optimizer group's step, over its atoms and
            cell DOFs (ase_fire only). Like the other parameters, a scalar or one
            value per group.
        fire_flavor: Optimization flavor ("vv_fire" or "ase_fire")

    Returns:
        Updated FireState after one optimization step
    """
    from torch_sim.optimizers import FireFlavor, vv_fire_key

    if fire_flavor not in get_args(FireFlavor):
        raise ValueError(f"Unknown {fire_flavor=}, must be one of {get_args(FireFlavor)}")

    device, dtype = model.device, model.dtype
    params = {
        "dt_max": dt_max,
        "n_min": n_min,
        "f_inc": f_inc,
        "f_dec": f_dec,
        "alpha_start": alpha_start,
        "f_alpha": f_alpha,
        "max_step": max_step,
    }
    # One value per group, so that e.g. an (n_groups, 1) tensor can't broadcast the
    # state's dt and alpha to (n_groups, n_groups)
    step_kwargs: dict[str, Any] = {
        name: _broadcast_param(
            value, state.n_groups, device=device, dtype=dtype, name=name
        )
        for name, value in params.items()
    }
    step_kwargs["eps"] = 1e-8 if dtype == torch.float32 else 1e-16
    if fire_flavor == vv_fire_key:
        del step_kwargs["max_step"]
        return _vv_fire_step(state, model, **step_kwargs)
    return _ase_fire_step(state, model, **step_kwargs)


def _group_power(
    state: "FireState | CellFireState",
    forces: torch.Tensor,
    atom_group_idx: torch.Tensor,
) -> torch.Tensor:
    """FIRE power F · v of every optimizer group, cell DOFs included."""
    power = tsm.batched_vdot(
        forces, state.velocities, atom_group_idx, n_systems=state.n_groups
    )
    if isinstance(state, CellFireState):
        cell_power = (state.cell_forces * state.cell_velocities).sum(dim=(1, 2))
        power += _sum_per_system(cell_power, state.group_idx, state.n_groups)
    return power


def _mix_velocities(
    state: "FireState | CellFireState",
    forces: torch.Tensor,
    atom_group_idx: torch.Tensor,
    mix_mask: torch.Tensor,
    eps: float,
) -> None:
    """Mix velocities toward the forces, ``v <- (1 - alpha) v + alpha |v| F / |F|``.

    Norms run over each optimizer group, cell DOFs included. Groups outside
    ``mix_mask`` restart from rest.
    """
    n_systems, n_groups = state.n_systems, state.n_groups
    v_scaling_system = tsm.batched_vdot(
        state.velocities, state.velocities, atom_group_idx, n_systems=n_groups
    )
    f_scaling_system = tsm.batched_vdot(
        forces, forces, atom_group_idx, n_systems=n_groups
    )

    if isinstance(state, CellFireState):
        by_group = (state.group_idx, n_groups)
        v_scaling_system += _sum_per_system(
            state.cell_velocities.pow(2).sum(dim=(1, 2)), *by_group
        )
        f_scaling_system += _sum_per_system(
            state.cell_forces.pow(2).sum(dim=(1, 2)), *by_group
        )

        v_scaling_cell = torch.sqrt(
            v_scaling_system[state.group_idx].view(n_systems, 1, 1)
        )
        f_scaling_cell = torch.sqrt(
            f_scaling_system[state.group_idx].view(n_systems, 1, 1)
        )
        v_mixing_cell = state.cell_forces / (f_scaling_cell + eps) * v_scaling_cell

        alpha_cell_bc = state.alpha[state.group_idx].view(n_systems, 1, 1)
        state.cell_velocities = torch.where(
            mix_mask[state.group_idx].view(n_systems, 1, 1),
            (1.0 - alpha_cell_bc) * state.cell_velocities + alpha_cell_bc * v_mixing_cell,
            torch.zeros_like(state.cell_velocities),
        )

    v_scaling_atom = torch.sqrt(v_scaling_system[atom_group_idx].unsqueeze(-1))
    f_scaling_atom = torch.sqrt(f_scaling_system[atom_group_idx].unsqueeze(-1))
    v_mixing_atom = forces * (v_scaling_atom / (f_scaling_atom + eps))

    alpha_atom = state.alpha[atom_group_idx].unsqueeze(-1)
    state.velocities = torch.where(
        mix_mask[atom_group_idx].unsqueeze(-1),
        (1.0 - alpha_atom) * state.velocities + alpha_atom * v_mixing_atom,
        torch.zeros_like(state.velocities),
    )


def _vv_fire_step[T: "FireState | CellFireState"](
    state: T,
    model: "ModelInterface",
    *,
    dt_max: torch.Tensor,
    n_min: torch.Tensor,
    f_inc: torch.Tensor,
    f_dec: torch.Tensor,
    alpha_start: torch.Tensor,
    f_alpha: torch.Tensor,
    eps: float,
) -> T:
    """Perform one Velocity-Verlet based FIRE optimization step."""
    n_systems = state.n_systems
    atom_group_idx = state.group_idx[state.system_idx]
    is_cell_state = isinstance(state, CellFireState)

    # Initialize velocities if NaN
    nan_velocities = state.velocities.isnan().any(dim=1)
    state.velocities.masked_fill_(nan_velocities.unsqueeze(-1), 0)
    if is_cell_state:
        nan_cell_vel = state.cell_velocities.isnan().any(dim=(1, 2))
        state.cell_velocities.masked_fill_(nan_cell_vel.view(n_systems, 1, 1), 0)

    # First half of velocity update
    atom_wise_dt = state.dt[atom_group_idx].unsqueeze(-1)
    state.velocities += 0.5 * atom_wise_dt * state.forces / state.masses.unsqueeze(-1)
    if is_cell_state:
        cell_wise_dt = state.dt[state.group_idx].view(n_systems, 1, 1)
        # the cell DOFs carry the mass of their system
        cell_masses = _sum_per_system(state.masses, state.system_idx, n_systems)
        half_kick = 0.5 * cell_wise_dt / cell_masses.view(n_systems, 1, 1)
        state.cell_velocities += half_kick * state.cell_forces

    # Position update, then the cell update scales the atoms with the cell
    state.set_constrained_positions(state.positions + atom_wise_dt * state.velocities)
    if is_cell_state:
        _apply_cell_step(state, cell_wise_dt * state.cell_velocities)

    _update_from_model(state, model)

    # Second half of velocity update
    state.velocities += 0.5 * atom_wise_dt * state.forces / state.masses.unsqueeze(-1)
    if is_cell_state:
        state.cell_velocities += half_kick * state.cell_forces

    pos_mask_system = _group_power(state, state.forces, atom_group_idx) > 0.0
    neg_mask_system = ~pos_mask_system
    _mix_velocities(state, state.forces, atom_group_idx, pos_mask_system, eps)

    # Update dt, alpha, n_pos after mixing with the current alpha, as in the FIRE paper
    state.n_pos = torch.where(pos_mask_system, state.n_pos + 1, 0)
    inc_mask = (state.n_pos > n_min) & pos_mask_system
    state.dt = torch.where(inc_mask, torch.minimum(state.dt * f_inc, dt_max), state.dt)
    state.alpha = torch.where(inc_mask, state.alpha * f_alpha, state.alpha)

    state.dt = torch.where(neg_mask_system, state.dt * f_dec, state.dt)
    state.alpha = torch.where(neg_mask_system, alpha_start, state.alpha)

    return state


def _ase_fire_step[T: "FireState | CellFireState"](
    state: T,
    model: "ModelInterface",
    *,
    dt_max: torch.Tensor,
    n_min: torch.Tensor,
    f_inc: torch.Tensor,
    f_dec: torch.Tensor,
    alpha_start: torch.Tensor,
    f_alpha: torch.Tensor,
    max_step: torch.Tensor,
    eps: float,
) -> T:
    """Perform one ASE-style FIRE optimization step."""
    n_systems, n_groups = state.n_systems, state.n_groups
    atom_group_idx = state.group_idx[state.system_idx]
    is_cell_state = isinstance(state, CellFireState)

    # NaN velocities mark systems/groups that haven't stepped yet, including ones swapped
    # in by an autobatcher; reduce without a GPU-syncing Python branch
    nan_velocities = state.velocities.isnan().any(dim=1).to(torch.int32)
    is_first_step_system = _sum_per_system(
        nan_velocities, state.system_idx, n_systems
    ).bool()
    is_first_step_group = _sum_per_system(nan_velocities, atom_group_idx, n_groups).bool()
    state.velocities.nan_to_num_(nan=0.0)
    if is_cell_state:
        state.cell_velocities.nan_to_num_(nan=0.0)

    # Only cell states have a reference cell to define deform_grad; ASE's cell
    # filters hand FIRE `forces @ deform_grad`, a plain FireState uses raw forces.
    forces = state.forces
    if is_cell_state:
        forces = torch.where(
            is_first_step_system[state.system_idx].unsqueeze(-1),
            forces,
            state.deform_grad_forces(),
        )

    # Newly zeroed groups have zero power. As in ASE, each group's first step leaves
    # dt, alpha and n_pos unchanged.
    pos_mask_system = _group_power(state, forces, atom_group_idx) > 0.0
    neg_mask_system = ~pos_mask_system & ~is_first_step_group
    pos_mask_system &= ~is_first_step_group

    # As in ASE, mix with the current alpha before adapting it and before acceleration;
    # uphill and first-step groups restart from rest
    _mix_velocities(state, forces, atom_group_idx, pos_mask_system, eps)

    # Update dt, alpha, n_pos
    inc_mask = (state.n_pos > n_min) & pos_mask_system
    state.dt = torch.where(inc_mask, torch.minimum(state.dt * f_inc, dt_max), state.dt)
    state.alpha = torch.where(inc_mask, state.alpha * f_alpha, state.alpha)
    state.n_pos = state.n_pos + pos_mask_system.to(state.n_pos.dtype)

    state.dt = torch.where(neg_mask_system, state.dt * f_dec, state.dt)
    state.alpha = torch.where(neg_mask_system, alpha_start, state.alpha)
    state.n_pos = torch.where(neg_mask_system, 0, state.n_pos)

    # Acceleration (single forward-Euler, no mass for ASE FIRE), then cap each
    # group's step at max_step
    atom_wise_dt = state.dt[atom_group_idx].unsqueeze(-1)
    state.velocities += forces * atom_wise_dt
    dr_atom = state.velocities * atom_wise_dt
    dr_scaling_system = tsm.batched_vdot(
        dr_atom, dr_atom, atom_group_idx, n_systems=n_groups
    )

    if is_cell_state:
        cell_wise_dt = state.dt[state.group_idx].view(n_systems, 1, 1)
        state.cell_velocities += state.cell_forces * cell_wise_dt
        dr_cell = state.cell_velocities * cell_wise_dt

        dr_scaling_system += _sum_per_system(
            dr_cell.pow(2).sum(dim=(1, 2)), state.group_idx, n_groups
        )
        dr_scaling_cell = torch.sqrt(
            dr_scaling_system[state.group_idx].view(n_systems, 1, 1)
        )
        max_step_cell = max_step[state.group_idx].view(n_systems, 1, 1)
        dr_cell = torch.where(
            dr_scaling_cell > max_step_cell,
            max_step_cell * dr_cell / (dr_scaling_cell + eps),
            dr_cell,
        )

    dr_scaling_atom = torch.sqrt(dr_scaling_system)[atom_group_idx].unsqueeze(-1)
    max_step_atom = max_step[atom_group_idx].unsqueeze(-1)
    dr_atom = torch.where(
        dr_scaling_atom > max_step_atom,
        max_step_atom * dr_atom / (dr_scaling_atom + eps),
        dr_atom,
    )

    if is_cell_state:
        # As in ASE, atoms take their step in the reference frame of the old cell,
        # then follow the new cell
        new_frac_positions = state.frac_positions() + dr_atom
        _apply_cell_step(state, dr_cell)
        state.set_constrained_positions(state.positions_from_frac(new_frac_positions))
    else:
        state.set_constrained_positions(state.positions + dr_atom)

    _update_from_model(state, model)
    return state
