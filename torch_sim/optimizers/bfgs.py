"""BFGS (Broyden-Fletcher-Goldfarb-Shanno) optimizer implementation.

This module provides a batched BFGS optimizer that maintains the full Hessian
matrix for each system. This is suitable for systems with a small to moderate
number of atoms, where the $O(N^2)$ memory cost is acceptable.

The implementation handles batches of systems with different numbers of atoms
by padding vectors to the maximum number of atoms in the batch. The Hessian
matrices are similarly padded to shape (n_systems, 3*max_atoms, 3*max_atoms).

Note: When cell_filter is active, forces are transformed using the deformation gradient
to work in the same scaled coordinate space as ASE's UnitCellFilter/FrechetCellFilter.
"""

from typing import TYPE_CHECKING, Any

import torch

from torch_sim.optimizers.cell_filters import (
    CellBFGSState,
    CellFilterArg,
    _apply_cell_step,
    _broadcast_param,
    _compute_atom_idx,
    _init_optim_state,
    _update_from_model,
    check_filter_kwargs,
)
from torch_sim.optimizers.state import BFGSState
from torch_sim.state import SimState
from torch_sim.typing import PerSystemArg


if TYPE_CHECKING:
    from torch_sim.models.interface import ModelInterface

BFGS_EPS = 1e-7  # eps kept same as ASE's BFGS.


def bfgs_init(
    state: SimState,
    model: "ModelInterface",
    *,
    max_step: PerSystemArg = 0.2,
    alpha: PerSystemArg = 70.0,
    cell_filter: CellFilterArg | None = None,
    **filter_kwargs: Any,
) -> "BFGSState | CellBFGSState":
    """Create an initial BFGSState.

    Initializes the Hessian as Identity matrix * alpha.

    Shape notation:
        N = total atoms across all systems (n_atoms)
        S = number of systems (n_systems)
        M = max atoms per system (max_atoms)
        D = 3*M (position DOFs)
        D_ext = 3*M + 9 (extended DOFs with cell)

    Args:
        state: Input state
        model: Model
        max_step: Maximum step size (Angstrom)
        alpha: Initial Hessian stiffness (eV/A^2)
        cell_filter: Cell filter, or one per system (None for position-only
            optimization)
        **filter_kwargs: Cell filter settings, see
            :func:`~torch_sim.optimizers.cell_filters.cell_filter_settings`

    Returns:
        BFGSState or CellBFGSState if cell_filter is provided
    """
    check_filter_kwargs(cell_filter, filter_kwargs)
    device, dtype = model.device, model.dtype
    n_systems = state.n_systems  # S
    counts = state.n_atoms_per_system  # [S]
    global_max_atoms = int(counts.max().item())  # M

    model_output = model(state)
    alpha_t = _broadcast_param(alpha, n_systems, device=device, dtype=dtype, name="alpha")

    # The extra 9 DOFs of a cell filter are the flattened 3x3 cell positions
    dim = 3 * global_max_atoms + (9 if cell_filter is not None else 0)  # D or D_ext
    hessian = torch.eye(dim, device=device, dtype=dtype) * alpha_t[:, None, None]

    return _init_optim_state(
        state,
        model_output,
        (BFGSState, CellBFGSState),
        cell_filter,
        filter_kwargs,
        hessian=hessian,
        alpha=alpha_t,  # [S]
        max_step=_broadcast_param(
            max_step, n_systems, device=device, dtype=dtype, name="max_step"
        ),  # [S]
    )


def bfgs_step(  # noqa: PLR0915
    state: "BFGSState | CellBFGSState",
    model: "ModelInterface",
) -> "BFGSState | CellBFGSState":
    """Perform one BFGS optimization step.

    Moves the atoms, then updates the Hessian estimate with the step taken. If state
    is a CellBFGSState, positions and forces are those of ASE's cell filters:
    reference-frame positions and forces transformed by the deformation gradient.

    Shape notation:
        N = total atoms across all systems (n_atoms)
        S = number of systems (n_systems)
        M = max atoms per system (max_atoms)
        D = 3*M (position DOFs)
        D_ext = 3*M + 9 (extended DOFs with cell)

    Args:
        state: Current optimization state
        model: Calculator model

    Returns:
        Updated state
    """
    n_systems = state.n_systems  # S
    is_cell_state = isinstance(state, CellBFGSState)
    # Derive global_max_atoms from hessian shape
    hessian_dim = state.hessian.shape[1]  # D or D_ext
    global_max_atoms = (hessian_dim - (9 if is_cell_state else 0)) // 3  # M
    atom_dim = 3 * global_max_atoms  # D
    n_atoms_per_system = state.n_atoms_per_system  # [S]
    atom_idx = _compute_atom_idx(state.system_idx, n_atoms_per_system)  # [N]

    def extended() -> tuple[torch.Tensor, torch.Tensor]:
        """Positions and forces as padded per-system rows, [S, D] or [S, D_ext].

        With a cell filter these are ASE's filter coordinates: reference-frame
        positions and ``forces @ deform_grad``, followed by the cell DOFs.
        """
        cell_state = state if isinstance(state, CellBFGSState) else None
        atom_values = (
            (state.positions, state.forces)
            if cell_state is None
            else (cell_state.frac_positions(), cell_state.deform_grad_forces())
        )
        rows = []
        for values in atom_values:
            dense = values.new_zeros(n_systems, global_max_atoms, 3)
            dense[state.system_idx, atom_idx] = values
            rows.append(dense.reshape(n_systems, -1))
        if cell_state is not None:
            cell_rows = (cell_state.cell_positions, cell_state.cell_forces)
            rows = [
                torch.cat([row, cell.flatten(1)], dim=1)
                for row, cell in zip(rows, cell_rows, strict=True)
            ]
        return rows[0], rows[1]

    pos_old, forces_old = extended()  # [S, dim]

    # Calculate step direction using eigendecomposition
    # step = V @ (|omega|^-1) @ V^T @ forces (pseudo-inverse via eigendecomposition)
    # Note (AG): We use eigendecomposition rather than directly inverting H so we can
    # take the absolute value of eigenvalues (|omega|). This ensures the step is always
    # in a descent direction even if the Hessian approximation has negative eigenvalues.

    # Size-binned eigendecomposition: group systems by actual Hessian size
    step_dense = torch.zeros(
        n_systems, hessian_dim, device=state.device, dtype=state.dtype
    )  # [S, dim]

    # Get unique sizes and process each group with batched eigendecomp
    # TODO(AG): If we sort and get the sizes before hand we can reduce the
    # python loop overhead.
    for size in n_atoms_per_system.unique():
        dof_idx = torch.arange(int(3 * size.item()), device=state.device)  # [d]
        if is_cell_state:
            # Cell DOFs follow the padded atom block, not this system's atoms
            cell_idx = torch.arange(atom_dim, atom_dim + 9, device=state.device)  # [9]
            dof_idx = torch.cat([dof_idx, cell_idx])  # [d]
        indices = (n_atoms_per_system == size).nonzero(as_tuple=True)[0]  # [G]

        # Extract actual-sized Hessians and forces for this group in one gather
        H_group = state.hessian[
            indices[:, None, None], dof_idx[:, None], dof_idx
        ]  # [G, d, d]
        f_group = forces_old[indices[:, None], dof_idx]  # [G, d]

        # Batched eigendecomposition on actual size (no padding overhead)
        # eigh may raise for the whole batch on a Hessian that isn't finite. Such a
        # system has diverged, so its step is NaN.
        finite = H_group.isfinite().flatten(1).all(dim=1)  # [G]
        H_group = torch.where(finite[:, None, None], H_group, 0)
        omega, V = torch.linalg.eigh(H_group)  # omega: [G, d], V: [G, d, d]
        abs_omega = torch.abs(omega).clamp(min=1e-30)  # [G, d]
        abs_omega = torch.where(finite[:, None], abs_omega, torch.nan)

        # Compute step: V @ (V^T @ f / |omega|)
        vt_f = torch.bmm(V.transpose(1, 2), f_group.unsqueeze(2))  # [G, d, 1]
        step_group = torch.bmm(V, vt_f / abs_omega.unsqueeze(2)).squeeze(2)  # [G, d]

        # Place results back into step_dense (padded to hessian_dim)
        step_dense[indices[:, None], dof_idx] = step_group

    # Split step into position and cell components, then scale it down where the
    # largest atom (or cell row) displacement exceeds max_step
    step_pos = step_dense[:, :atom_dim]  # [S, D]
    step_norms = step_pos.view(n_systems, global_max_atoms, 3).norm(dim=2)  # [S, M]
    if is_cell_state:
        step_cell = step_dense[:, atom_dim:]  # [S, 9]
        cell_norms = step_cell.view(n_systems, 3, 3).norm(dim=2)  # [S, 3]
        step_norms = torch.cat([step_norms, cell_norms], dim=1)  # [S, M+3]
    max_disp_per_sys = step_norms.max(dim=1).values  # [S]

    scale = torch.ones_like(max_disp_per_sys)  # [S]
    needs_scale = max_disp_per_sys > state.max_step  # [S] bool
    scale[needs_scale] = state.max_step[needs_scale] / (
        max_disp_per_sys[needs_scale] + 1e-30
    )

    # Unpack dense step to flat: [S, M, 3] -> [N, 3]
    step_pos = step_pos * scale.unsqueeze(1)  # [S, D]
    flat_step = step_pos.view(n_systems, global_max_atoms, 3)[
        state.system_idx, atom_idx
    ]  # [N, 3]

    if is_cell_state:
        frac_positions = pos_old[:, :atom_dim].reshape(n_systems, -1, 3)[
            state.system_idx, atom_idx
        ]
        dr_cell = (step_cell * scale.unsqueeze(1)).view(n_systems, 3, 3)
        _apply_cell_step(state, dr_cell)
        # Apply position step in fractional space, then convert to Cartesian
        state.set_constrained_positions(
            state.positions_from_frac(frac_positions + flat_step)
        )
    else:
        state.set_constrained_positions(state.positions + flat_step)  # [N, 3]

    _update_from_model(state, model)

    # BFGS update of the Hessian with the displacement and force change of this step,
    # for systems that moved
    pos_new, forces_new = extended()  # [S, dim]
    dpos = pos_new - pos_old  # [S, dim]
    dforces = forces_new - forces_old  # [S, dim]
    update_mask = torch.max(torch.abs(dpos), dim=1).values >= BFGS_EPS  # [S] bool
    if update_mask.any():
        idx = update_mask
        H = state.hessian[idx]  # [S_active, dim, dim]

        dp = dpos[idx].unsqueeze(2)  # [S_active, dim, 1]
        df = dforces[idx].unsqueeze(2)  # [S_active, dim, 1]

        # a = dp^T @ df: [S_active, 1, dim] @ [S_active, dim, 1] -> [S_active, 1, 1]
        a = torch.bmm(dp.transpose(1, 2), df).squeeze(2)  # [S_active, 1]
        # dg = H @ dp: [S_active, dim, dim] @ [S_active, dim, 1] -> [S_active, dim, 1]
        dg = torch.bmm(H, dp)  # [S_active, dim, 1]
        # b = dp^T @ dg: [S_active, 1, dim] @ [S_active, dim, 1] -> [S_active, 1, 1]
        b = torch.bmm(dp.transpose(1, 2), dg).squeeze(2)  # [S_active, 1]

        # term1 = df @ df^T / a: [S_active, dim, dim]
        term1 = torch.bmm(df, df.transpose(1, 2)) / (a.unsqueeze(2) + 1e-30)
        # term2 = dg @ dg^T / b: [S_active, dim, dim]
        term2 = torch.bmm(dg, dg.transpose(1, 2)) / (b.unsqueeze(2) + 1e-30)

        # Assign rather than write in place: split states share the parent's tensor
        hessian = state.hessian.clone()
        hessian[idx] = H - term1 - term2  # [S_active, dim, dim]
        state.hessian = hessian.detach()
    return state
