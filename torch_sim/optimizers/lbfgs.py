"""L-BFGS (Limited-memory BFGS) optimizer implementation.

This module provides a batched L-BFGS optimizer for atomic structure relaxation.
L-BFGS is a quasi-Newton method that approximates the inverse Hessian using
a limited history of position and gradient differences, making it memory-efficient
for large systems while achieving superlinear convergence near the minimum.

When cell_filter is active, forces are transformed using the deformation gradient
to work in the same scaled coordinate space as ASE's UnitCellFilter/FrechetCellFilter.
The history pairs are differences in that scaled/fractional space, as in ASE.
"""

from typing import TYPE_CHECKING, Any

import torch

from torch_sim.optimizers.cell_filters import (
    CellFilterArg,
    CellLBFGSState,
    _apply_cell_step,
    _broadcast_param,
    _compute_atom_idx,
    _init_optim_state,
    _update_from_model,
    check_filter_kwargs,
)
from torch_sim.optimizers.state import LBFGSState
from torch_sim.state import SimState
from torch_sim.typing import PerSystemArg


if TYPE_CHECKING:
    from torch_sim.models.interface import ModelInterface


def _per_system_vdot(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Per-system dot product of [S, M, 3] tensors over the valid [S, M] mask."""
    return ((a * b).sum(dim=-1) * mask.float()).sum(dim=-1)


def lbfgs_init(
    state: SimState,
    model: "ModelInterface",
    *,
    step_size: PerSystemArg = 1.0,
    alpha: PerSystemArg | None = None,
    max_step: PerSystemArg = 0.2,
    max_history: int = 20,
    curvature_eps: float = 1e-12,
    cell_filter: CellFilterArg | None = None,
    **filter_kwargs: Any,
) -> "LBFGSState | CellLBFGSState":
    r"""Create an initial LBFGSState from a SimState.

    Initializes forces/energy, clears the (s, y) memory, and broadcasts the
    fixed step size to all systems.

    Shape notation:
        N = total atoms across all systems (n_atoms)
        S = number of systems (n_systems)
        M = max atoms per system (global_max_atoms)
        H = history length (starts at 0)
        M_ext = M + 3 (extended with cell DOFs per system)

    Args:
        state: Input SimState
        model: Model that computes energies, forces, and optionally stress
        step_size: Fixed per-system step length (damping factor).
        alpha: Initial inverse Hessian stiffness guess (ASE parameter).
            If provided (e.g. 70.0), fixes H0 = 1/alpha for all steps (ASE-style).
            If None (default), H0 is updated dynamically (Standard L-BFGS). A tensor
            with one value per system can mix both, with NaN marking dynamic H0.
        max_step: Cap on the largest atom (or cell row) displacement per iteration,
            a scalar or one value per system.
        max_history: Number of (s, y) pairs retained for the two-loop recursion.
        curvature_eps: History pairs with curvature ⟨y, s⟩ / (|y||s|) at or below this are
            skipped, so the inverse Hessian estimate stays positive definite and
            every step points downhill.
        cell_filter: Cell filter, or one per system (None for position-only
            optimization)
        **filter_kwargs: Cell filter settings, see
            :func:`~torch_sim.optimizers.cell_filters.cell_filter_settings`

    Returns:
        LBFGSState with initialized optimization tensors, or CellLBFGSState if
        cell_filter is provided

    Notes:
        The optimizer supports two modes of operation:
        1. **Standard L-BFGS (default)**: Set `alpha=None`. The inverse Hessian
           diagonal $H_0$ is updated dynamically at each step using the scaling
           $\gamma_k = (s^T y) / (y^T y)$. This is the standard behavior described
           by Nocedal & Wright.
        2. **ASE Compatibility Mode**: Set `alpha` (e.g. 70.0) and `step_size=1.0`.
           The inverse Hessian diagonal is fixed at $H_0 = 1/\alpha$ throughout the
           optimization, and the step is scaled by `step_size` (damping).
           This matches `ase.optimize.LBFGS(alpha=70.0, damping=1.0)`.
    """
    check_filter_kwargs(cell_filter, filter_kwargs)
    # NaN where H0 is dynamic, which doesn't use alpha
    alpha_t = _broadcast_param(
        torch.nan if alpha is None else alpha,
        state.n_systems,
        device=model.device,
        dtype=model.dtype,
        name="alpha",
    )
    if not (alpha_t.isnan() | ((alpha_t > 0) & alpha_t.isfinite())).all():
        raise ValueError(
            f"alpha must be positive and finite, or NaN (dynamic H0), got {alpha}"
        )
    device, dtype = model.device, model.dtype
    n_systems = state.n_systems  # S
    counts = state.n_atoms_per_system  # [S]
    model_output = model(state)
    # Per-system history, cell DOFs extend it by 3 "virtual atoms" per system
    history_size = int(counts.max().item()) + (3 if cell_filter is not None else 0)

    return _init_optim_state(
        state,
        model_output,
        (LBFGSState, CellLBFGSState),
        cell_filter,
        filter_kwargs,
        s_history=torch.zeros(
            (n_systems, 0, history_size, 3), device=device, dtype=dtype
        ),
        y_history=torch.zeros(
            (n_systems, 0, history_size, 3), device=device, dtype=dtype
        ),
        step_size=_broadcast_param(
            step_size, n_systems, device=device, dtype=dtype, name="step_size"
        ),
        alpha=alpha_t,
        max_step=_broadcast_param(
            max_step, n_systems, device=device, dtype=dtype, name="max_step"
        ),
        max_history=max_history,
        curvature_eps=curvature_eps,
    )


def lbfgs_step(  # noqa: PLR0915
    state: "LBFGSState | CellLBFGSState", model: "ModelInterface"
) -> "LBFGSState | CellLBFGSState":
    r"""Advance one L-BFGS iteration using the two-loop recursion.

    Computes the search direction via the two-loop recursion, applies a
    fixed step with optional per-system capping, evaluates new forces and
    energy, and appends the new (s, y) pair to the limited-memory history. The
    settings are those stored on the state by ``lbfgs_init``.

    When cell_filter is active, forces are transformed using the deformation
    gradient to work in the same scaled coordinate space as ASE's cell filters.
    The history pair is taken between fractional coordinates and scaled forces,
    exactly matching ASE's pos0/forces0.

    Shape notation:
        N = total atoms across all systems (n_atoms)
        S = number of systems (n_systems)
        M = max atoms per system (history dimension)
        H = current history length
        M_ext = M + 3 (extended with cell DOFs per system)

    Args:
        state: Current L-BFGS optimization state
        model: Model that computes energies, forces, and optionally stress

    Returns:
        Updated LBFGSState after one optimization step

    Notes:
        - Where `state.alpha` is NaN (Standard mode), $H_0$ varies at each step based
          on the curvature of the most recent history pair.
        - Elsewhere (ASE mode), the initial inverse Hessian estimate is fixed at
          $H_0 = 1/\alpha$.

    References:
        - Nocedal & Wright, Numerical Optimization (L-BFGS two-loop recursion).
    """
    device, dtype = model.device, model.dtype
    eps = 1e-8 if dtype == torch.float32 else 1e-16
    n_systems = state.n_systems  # S
    is_cell_state = isinstance(state, CellLBFGSState)

    # Derive max_atoms from history shape: [S, H, M, 3] or [S, H, M_ext, 3]
    max_atoms = state.s_history.shape[2] - (3 if is_cell_state else 0)  # M

    counts = state.n_atoms_per_system
    atom_idx = _compute_atom_idx(state.system_idx, counts)

    def pad(atom_values: torch.Tensor) -> torch.Tensor:
        """Convert atom-indexed [N, 3] to zero-padded per-system [S, M, 3]."""
        padded = atom_values.new_zeros((n_systems, max_atoms, 3))
        padded[state.system_idx, atom_idx] = atom_values
        return padded

    # Valid atom mask for per-system operations, extended by the cell DOFs: [S, M_ext]
    ext_mask = torch.arange(max_atoms, device=device)[None] < counts[:, None]
    if is_cell_state:
        cell_mask = torch.ones((n_systems, 3), device=device, dtype=torch.bool)
        ext_mask = torch.cat([ext_mask, cell_mask], dim=1)

    # Gradient (= -forces) in the extended per-system format [S, M_ext, 3]
    if is_cell_state:
        forces_scaled = state.deform_grad_forces()  # [N, 3]
        frac_positions = state.frac_positions()  # [N, 3]
        g = torch.cat([pad(-forces_scaled), -state.cell_forces], dim=1)
    else:
        g = pad(-state.forces)

    # Two-loop recursion to compute search direction d = -H_k g_k
    cur_history_len = state.s_history.shape[1]  # H
    q = g.clone()  # [S, M_ext, 3]
    alphas: list[torch.Tensor] = []  # list of [S] tensors
    rhos: list[torch.Tensor] = []  # list of [S] tensors, 0 for skipped pairs

    # Shorter steps are round-off of the positions, so their curvature means nothing
    largest_position = pad(state.positions).abs().amax(dim=(1, 2))  # [S]
    min_step = 4 * torch.finfo(dtype).eps * largest_position  # [S]

    # First loop (from newest to oldest)
    for i in range(cur_history_len - 1, -1, -1):
        s_i = state.s_history[:, i]  # [S, M_ext, 3]
        y_i = state.y_history[:, i]  # [S, M_ext, 3]
        ys = _per_system_vdot(y_i, s_i, ext_mask)  # [S]
        y_norm, s_norm = (
            _per_system_vdot(vec, vec, ext_mask).sqrt() for vec in (y_i, s_i)
        )  # [S]
        # relative to |y||s|, as ⟨y, s⟩ of good pairs also vanishes at the minimum
        is_valid = ys > state.curvature_eps * y_norm * s_norm
        is_valid &= s_norm > min_step
        rho = torch.where(is_valid, 1.0 / ys, torch.zeros_like(ys))  # [S]
        alpha = rho * _per_system_vdot(s_i, q, ext_mask)  # [S]
        alphas.append(alpha)
        rhos.append(rho)
        q = q - alpha.view(-1, 1, 1) * y_i  # [S, M_ext, 3]

    # Initial H0 scaling: gamma = (s^T y)/(y^T y) from the last pair, if its
    # curvature is positive
    if cur_history_len > 0:
        y_last = state.y_history[:, -1]  # [S, M_ext, 3]
        yy = _per_system_vdot(y_last, y_last, ext_mask)  # [S]
        rho = rhos[0]  # 1 / ⟨y, s⟩ of the last pair, or 0
        gamma_dynamic = torch.where(rho > 0, 1.0 / (rho * yy), torch.ones_like(yy))
    else:
        gamma_dynamic = torch.ones((n_systems,), device=device, dtype=dtype)  # [S]

    # Fixed gamma (ASE style: 1/alpha) unless H0 is dynamic
    # Mask before division so the unused branch has a finite backward pass.
    dynamic = state.alpha.isnan()
    gamma = torch.where(
        dynamic, gamma_dynamic, state.alpha.masked_fill(dynamic, 1).reciprocal()
    )
    z = gamma.view(-1, 1, 1) * q  # [S, M_ext, 3]

    # Second loop (from oldest to newest)
    for i in range(cur_history_len):
        s_i = state.s_history[:, i]  # [S, M_ext, 3]
        y_i = state.y_history[:, i]  # [S, M_ext, 3]
        beta = rhos[cur_history_len - 1 - i] * _per_system_vdot(y_i, z, ext_mask)
        coeff = (alphas[cur_history_len - 1 - i] - beta).view(-1, 1, 1)  # [S, 1, 1]
        z = z + s_i * coeff  # [S, M_ext, 3]

    # Step along the search direction d = -z, scaled by step_size and capped at
    # max_step over each system's valid atoms/DOFs
    step = state.step_size.view(-1, 1, 1) * -z  # [S, M_ext, 3]
    step_norms = torch.linalg.norm(step, dim=-1) * ext_mask.float()  # [S, M_ext]
    sys_max = step_norms.max(dim=1).values  # [S]
    scale = torch.where(
        sys_max > state.max_step,
        state.max_step / (sys_max + eps),
        torch.ones_like(sys_max),
    )  # [S]
    step = scale.view(-1, 1, 1) * step  # [S, M_ext, 3]
    step_positions = step[:, :max_atoms][state.system_idx, atom_idx]  # [N, 3]

    if is_cell_state:
        # The cell positions and forces at the start of the step, so that the history
        # gets the cell displacement that the constraints and resync actually leave
        prev_cell_positions = state.cell_positions  # [S, 3, 3]
        prev_cell_forces = state.cell_forces  # [S, 3, 3]
        _apply_cell_step(state, step[:, max_atoms:])

        # As ASE's pos0 and forces0: the reference-frame positions, which the cell
        # step leaves unchanged, and the gradient at the start of the step, i.e. the
        # old forces under the old deformation gradient
        prev_positions = state.frac_positions()  # [N, 3]

        # Apply position step in fractional space, then convert to Cartesian
        new_frac = frac_positions + step_positions  # [N, 3]
        state.set_constrained_positions(state.positions_from_frac(new_frac))  # [N, 3]
    else:
        prev_positions = state.positions
        state.set_constrained_positions(state.positions + step_positions)  # [N, 3]

    _update_from_model(state, model)

    # New (s, y) pair: s = position difference, y = gradient difference
    # = forces_old - forces_new, in per-system format [S, M_ext, 3]
    if is_cell_state:
        new_positions = state.frac_positions()  # [N, 3]
        new_forces = state.deform_grad_forces()  # [N, 3]
        s_new_cell = state.cell_positions - prev_cell_positions  # [S, 3, 3]
        y_new_cell = prev_cell_forces - state.cell_forces  # [S, 3, 3]
    else:
        new_positions = state.positions  # [N, 3]
        new_forces = state.forces  # [N, 3]
    s_new = pad(new_positions - prev_positions)  # [S, M, 3]
    # The padded gradient owns the old forces even if the model reused its buffer.
    y_new = -g[:, :max_atoms] - pad(new_forces)
    if is_cell_state:
        s_new = torch.cat([s_new, s_new_cell], dim=1)  # [S, M_ext, 3]
        y_new = torch.cat([y_new, y_new_cell], dim=1)  # [S, M_ext, 3]

    # Like ASE, every pair enters the history. Pairs without positive curvature
    # are skipped in the two-loop recursion by zeroing rho.
    n_drop = max(
        cur_history_len + 1 - state.max_history, 0
    )  # oldest pairs beyond the limit
    state.s_history = torch.cat([state.s_history, s_new.unsqueeze(1)], dim=1)[
        :, n_drop:
    ].detach()  # [S, H, M_ext, 3]
    state.y_history = torch.cat([state.y_history, y_new.unsqueeze(1)], dim=1)[
        :, n_drop:
    ].detach()
    return state
