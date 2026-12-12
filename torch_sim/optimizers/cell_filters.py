"""Cell filters for optimization algorithms.

This module provides filter functions that can be applied to optimization algorithms
to handle different types of cell optimization constraints and parameterizations.
Filters encapsulate the logic for computing cell forces and updating cell parameters
during optimization.
"""

import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar

import torch

import torch_sim.math as tsm
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers.state import BFGSState, FireState, LBFGSState, OptimState
from torch_sim.state import DEFERRED, DeformGradMixin, SimState


MAX_LOG_DEFORM = 2.0


def _clamp_deform_grad_log(
    deform_grad_log: torch.Tensor, *, max_log_deform: float = MAX_LOG_DEFORM
) -> torch.Tensor:
    """Clamp log-space deformation gradient to prevent matrix_exp overflow.

    When cell positions grow unbounded (from diverging structures or extreme
    steps), matrix_exp overflows to Inf/NaN.

    Args:
        deform_grad_log: Log of the deformation gradient, shape (S, 3, 3).
        max_log_deform: Maximum absolute value for log-space entries.

    Returns:
        The clamped deform_grad_log.
    """
    exceeds = deform_grad_log.abs() > max_log_deform
    if exceeds.any():
        n_clamped = int(exceeds.any(dim=(-2, -1)).sum().item())
        warnings.warn(
            f"Clamping log-space deformation gradient for {n_clamped} "
            f"system(s) to [-{max_log_deform}, {max_log_deform}] "
            f"(max |log(F)| = {deform_grad_log.abs().max().item():.2f}). "
            f"This prevents matrix_exp overflow from diverging cell optimization.",
            # point at the first caller outside torch_sim
            skip_file_prefixes=(os.path.dirname(tsm.__file__),),
        )
        deform_grad_log = deform_grad_log.clamp(-max_log_deform, max_log_deform)
    return deform_grad_log


def _broadcast_param(
    value: float | torch.Tensor,
    n_values: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    """Expand a scalar optimizer parameter to (n_values,) or flatten a tensor of n_values.

    Scalars are cloned after expanding so that in-place updates of one system or group
    don't leak into the others.
    """
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.ndim == 0:
        return tensor.expand(n_values).clone()
    if tensor.numel() != n_values:
        raise ValueError(f"{name} must have {n_values} values, got {tensor.numel()}")
    return tensor.reshape(n_values)


def _compute_atom_idx(system_idx: torch.Tensor, n_systems: int) -> torch.Tensor:
    """Index of each atom within its system, for atoms grouped by system.

    Args:
        system_idx: System index for each atom [N]
        n_systems: Number of systems S

    Returns:
        Tensor [N] like [0, 1, 2, ..., 0, 1, ...]
    """
    counts = torch.bincount(system_idx, minlength=n_systems)
    offsets = torch.zeros(n_systems, device=system_idx.device, dtype=torch.long)
    offsets[1:] = counts[:-1].cumsum(0)
    return torch.arange(len(system_idx), device=system_idx.device) - offsets[system_idx]


def _setup_cell_factor(
    state: SimState,
    cell_factor: float | torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Cell factor per system, shape (n_systems, 1, 1), defaulting to the atom count."""
    if cell_factor is None:
        cell_factor = state.n_atoms_per_system
    cell_factor = _broadcast_param(
        cell_factor, state.n_systems, device=device, dtype=dtype, name="cell_factor"
    )
    return cell_factor.view(state.n_systems, 1, 1)


def _virial(model_output: dict[str, torch.Tensor], state: "AnyCellState") -> torch.Tensor:
    """Virial of the constrained stress under the target pressure, shape (S, 3, 3)."""
    stress = model_output["stress"]
    if state.constraints:
        stress = stress.clone()
        for constraint in state.constraints:
            constraint.adjust_stress(state, stress)
    return -state.volume.view(state.n_systems, 1, 1) * (stress + state.pressure)


def _project_strain(virial: torch.Tensor, state: "AnyCellState") -> torch.Tensor:
    """Apply the state's hydrostatic_strain and constant_volume to a (S, 3, 3) virial.

    Hydrostatic strain keeps the isotropic part, constant volume removes it.
    """
    eye = torch.eye(3, device=virial.device, dtype=virial.dtype)
    if state.hydrostatic_strain:
        virial = torch.diagonal(virial, dim1=1, dim2=2).mean(dim=1)[:, None, None] * eye
    if state.constant_volume:
        trace_mean = torch.diagonal(virial, dim1=1, dim2=2).mean(dim=1)
        virial = virial - trace_mean[:, None, None] * eye
    return virial


def check_filter_kwargs(cell_filter: object, filter_kwargs: dict[str, object]) -> None:
    """Raise if an optimizer init got extra kwargs but no cell filter to pass them to."""
    if filter_kwargs and cell_filter is None:
        raise TypeError(
            f"Unexpected init keyword arguments {sorted(filter_kwargs)}: extra init "
            "kwargs are cell filter options (e.g. scalar_pressure) and need a "
            "cell_filter. Step options (e.g. fire_flavor) go to the step function, "
            "i.e. optimize(..., fire_flavor=...) rather than init_kwargs."
        )


def deform_grad(reference_cell: torch.Tensor, current_cell: torch.Tensor) -> torch.Tensor:
    """Compute deformation gradient between current and reference cells."""
    return DeformGradMixin._deform_grad(reference_cell, current_cell)  # noqa: SLF001


def _frechet_cell_forces(
    deform_grad_log: torch.Tensor,
    ucf_cell_grad: torch.Tensor,
    frechet_method: str | None = None,
) -> torch.Tensor:
    """Compute cell forces via the Frechet derivative of the matrix exponential.

    Maps gradients from deformation-gradient space back to the log-space
    parameterisation used by the Frechet cell filter.

    Args:
        deform_grad_log: Log of the deformation gradient, shape (n_systems, 3, 3).
        ucf_cell_grad: Cell gradient in deformation-gradient space,
            shape (n_systems, 3, 3).
        frechet_method: Algorithm for computing the Frechet derivative. One of
            ``"SPS"`` (default) or ``"blockEnlarge"``.

    Returns:
        Cell forces in log-space, shape (n_systems, 3, 3).
    """
    device, dtype = deform_grad_log.device, deform_grad_log.dtype
    n_systems = deform_grad_log.shape[0]

    # Unit direction matrices spanning the 3x3 space
    directions = torch.eye(9, device=device, dtype=dtype).view(9, 3, 3)

    # Batch Frechet derivatives over systems and directions
    A_batch = deform_grad_log.unsqueeze(1).expand(n_systems, 9, 3, 3).reshape(-1, 3, 3)
    E_batch = directions.unsqueeze(0).expand(n_systems, 9, 3, 3).reshape(-1, 3, 3)
    _, expm_derivs_batch = tsm.expm_frechet(A_batch, E_batch, method=frechet_method)
    expm_derivs = expm_derivs_batch.reshape(n_systems, 9, 3, 3)

    # Contract Frechet derivatives with the cell gradient
    forces_flat = (expm_derivs * ucf_cell_grad.unsqueeze(1)).sum(dim=(2, 3))
    return forces_flat.reshape(n_systems, 3, 3)


def _init_cell_filter(
    state: "AnyCellState",
    model: ModelInterface,
    *,
    cell_factor: float | torch.Tensor | None,
    hydrostatic_strain: bool,
    constant_volume: bool,
    scalar_pressure: float,
) -> torch.Tensor:
    """Set the cell filter attributes both filters share and return the initial virial.

    The current cell becomes the reference cell.
    """
    device, dtype = model.device, model.dtype
    n_systems = state.n_systems
    state.cell_factor = _setup_cell_factor(state, cell_factor, device, dtype)
    pressure = scalar_pressure * torch.eye(3, device=device, dtype=dtype)
    state.pressure = pressure.unsqueeze(0).expand(n_systems, -1, -1)
    cell_masses = _sum_per_system(state.masses, state.system_idx, n_systems)
    state.cell_masses = cell_masses.unsqueeze(-1).expand(-1, 3)
    state.hydrostatic_strain = hydrostatic_strain
    state.constant_volume = constant_volume
    state.reference_cell = state.cell.clone()
    return _project_strain(_virial(model(state), state), state)


def unit_cell_filter_init[T: AnyCellState](
    state: T,
    model: ModelInterface,
    *,
    cell_factor: float | torch.Tensor | None = None,
    hydrostatic_strain: bool = False,
    constant_volume: bool = False,
    scalar_pressure: float = 0.0,
) -> None:
    """Initialize unit cell filter state."""
    virial = _init_cell_filter(
        state,
        model,
        cell_factor=cell_factor,
        hydrostatic_strain=hydrostatic_strain,
        constant_volume=constant_volume,
        scalar_pressure=scalar_pressure,
    )
    state.cell_forces = virial / state.cell_factor
    # Cell positions are the deformation gradient scaled by the cell factor
    state.cell_positions = state.deform_grad() * state.cell_factor


def frechet_cell_filter_init[T: AnyCellState](
    state: T,
    model: ModelInterface,
    *,
    cell_factor: float | torch.Tensor | None = None,
    hydrostatic_strain: bool = False,
    constant_volume: bool = False,
    scalar_pressure: float = 0.0,
    frechet_method: str | None = None,
) -> None:
    """Initialize Frechet cell filter state."""
    virial = _init_cell_filter(
        state,
        model,
        cell_factor=cell_factor,
        hydrostatic_strain=hydrostatic_strain,
        constant_volume=constant_volume,
        scalar_pressure=scalar_pressure,
    )
    # The deformation gradient starts at the identity, whose Frechet derivative
    # leaves the cell gradient unchanged
    cur_deform_grad = state.deform_grad()
    ucf_cell_grad = torch.bmm(virial, torch.linalg.inv(cur_deform_grad.transpose(1, 2)))
    state.cell_forces = ucf_cell_grad / state.cell_factor
    # Cell positions are the log of the deformation gradient, zero at the start
    state.cell_positions = torch.zeros(
        (state.n_systems, 3, 3), device=model.device, dtype=model.dtype
    )
    state.frechet_method = frechet_method


class CellFilter(StrEnum):
    """Enumeration of the cell filters."""

    unit = "unit"
    frechet = "frechet"


def _is_frechet(state: "AnyCellState") -> bool:
    return state.cell_filter[0] is frechet_cell_filter_init


def compute_cell_forces[T: AnyCellState](
    model_output: dict[str, torch.Tensor], state: T
) -> None:
    """Compute cell forces for both unit and frechet methods."""
    virial = _virial(model_output, state)
    cur_deform_grad = state.deform_grad()
    if _is_frechet(state):
        # Projecting the virial equals ASE's projection of the log-space cell forces:
        # their trace is the virial's, as d log det(exp(A)) = tr(dA)
        virial = _project_strain(virial, state)
        ucf_cell_grad = torch.bmm(
            virial, torch.linalg.inv(torch.transpose(cur_deform_grad, 1, 2))
        )
        # Map gradient back to log-space via Frechet derivative of matrix exp
        deform_grad_log = tsm.matrix_log_33(
            cur_deform_grad, sim_dtype=cur_deform_grad.dtype
        )
        # Clamp to the limit of the cell steps to keep NaN out of expm_frechet.
        # Systems hitting the clamp have diverging cells; their cell forces will be
        # approximate but finite.
        deform_grad_log = deform_grad_log.clamp(-MAX_LOG_DEFORM, MAX_LOG_DEFORM)
        cell_forces = _frechet_cell_forces(
            deform_grad_log, ucf_cell_grad, frechet_method=state.frechet_method
        )
        state.cell_forces = cell_forces / state.cell_factor
    else:
        # Like ASE's np.linalg.solve(cur_deform_grad, virial.T).T, which ASE's
        # UnitCellFilter also projects only after this transform
        virial_transformed = torch.linalg.solve(
            cur_deform_grad, virial.transpose(-2, -1)
        ).transpose(-2, -1)
        state.cell_forces = _project_strain(virial_transformed, state) / state.cell_factor


def _apply_cell_step(state: "AnyCellState", dr_cell: torch.Tensor) -> None:
    """Move the cell positions by dr_cell and update the cell, scaling the atoms with it.

    Unit cell positions are ``deform_grad * cell_factor``, Frechet ones
    ``log(deform_grad) * cell_factor``, clamped to keep matrix_exp from overflowing.
    The new cell passes through the cell constraints, then the cell positions are
    resynced to the adjusted cell, so the next step builds on the correct base. Without
    the resync, any constraint that modifies the cell (e.g. FixSymmetry) causes a
    zigzag where the optimizer repeatedly proposes from stale cell positions.

    Args:
        state: Cell optimization state, updated in place
        dr_cell: Step of the cell positions, shape (n_systems, 3, 3)
    """
    is_frechet = _is_frechet(state)
    cell_positions = state.cell_positions + dr_cell
    if is_frechet:
        deform_grad_log = _clamp_deform_grad_log(cell_positions / state.cell_factor)
        new_deform_grad = tsm.matrix_exp(deform_grad_log)
    else:
        new_deform_grad = cell_positions / state.cell_factor
    state.set_constrained_cell(
        torch.bmm(new_deform_grad, state.reference_cell), scale_atoms=True
    )
    adjusted_deform_grad = state.deform_grad()
    if is_frechet:
        adjusted_deform_grad = tsm.matrix_log_33(
            adjusted_deform_grad, sim_dtype=state.dtype
        )
    state.cell_positions = adjusted_deform_grad * state.cell_factor


def unit_cell_step[T: AnyCellState](state: T, cell_lr: float | torch.Tensor) -> None:
    """Move the cell along its forces by cell_lr, scaling the atoms with it.

    The cell forces are the energy gradient at fixed fractional coordinates, so atoms
    that kept their Cartesian positions would leave e.g. the sites of a strained
    perfect crystal.
    """
    cell_lr = _broadcast_param(
        cell_lr, state.n_systems, device=state.device, dtype=state.dtype, name="cell_lr"
    )
    _apply_cell_step(state, cell_lr.view(state.n_systems, 1, 1) * state.cell_forces)


frechet_cell_step = unit_cell_step  # the state's cell filter sets the parameterization


def _init_optim_state[T: OptimState](
    state: SimState,
    model: ModelInterface,
    model_output: dict[str, torch.Tensor],
    state_types: tuple[type[T], type[T]],
    cell_filter: "CellFilter | CellFilterFuncs | None",
    filter_kwargs: dict[str, Any],
    **attrs: Any,
) -> T:
    """Build an optimizer state from the model output and optimizer attributes.

    Args:
        state: Input state
        model: Model, passed to the cell filter init
        model_output: Model output for ``state``
        state_types: State class without and with a cell filter
        cell_filter: Cell filter, or None for position-only optimization
        filter_kwargs: Keyword arguments of the cell filter init
        **attrs: Optimizer-specific state attributes

    Returns:
        The optimizer state, a cell state with initialized filter attributes if
        ``cell_filter`` is given
    """
    attrs |= {
        "forces": model_output["forces"],
        "energy": model_output["energy"],
        "stress": model_output.get("stress"),
    }
    plain_type, cell_type = state_types
    if cell_filter is None:
        opt_state = plain_type.from_state(state, **attrs)
    else:
        filter_funcs = get_cell_filter(cell_filter)
        opt_state = cell_type.from_state(
            state, reference_cell=state.cell.clone(), cell_filter=filter_funcs, **attrs
        )
        init_fn, _step_fn = filter_funcs
        init_fn(opt_state, model, **filter_kwargs)
    opt_state.store_model_extras(model_output)
    return opt_state


def _update_from_model(state: OptimState, model: ModelInterface) -> None:
    """Evaluate the model and store its constrained forces, energy, stress and extras.

    Cell states also get their cell forces updated.
    """
    model_output = model(state)
    state.set_constrained_forces(model_output["forces"])
    state.energy = model_output["energy"]
    if "stress" in model_output:
        state.stress = model_output["stress"]
    state.store_model_extras(model_output)
    if isinstance(state, CellOptimState):
        compute_cell_forces(model_output, state)


def _init_prev_frame(state: BFGSState | LBFGSState) -> None:
    """Move a cell state's raw prev_* to the reference frame, as ASE's pos0, forces0."""
    if isinstance(state, CellBFGSState | CellLBFGSState):
        state.prev_positions = state.frac_positions()  # [N, 3]
        state.prev_forces = state.deform_grad_forces(state.prev_forces)  # [N, 3]
        state.prev_cell_positions = state.cell_positions.clone()  # [S, 3, 3]
        state.prev_cell_forces = state.cell_forces.clone()  # [S, 3, 3]


CellFilterFuncs = tuple[Callable[..., None], Callable[..., None]]  # (init_fn, update_fn)

CELL_FILTER_REGISTRY: dict[CellFilter, CellFilterFuncs] = {
    CellFilter.unit: (unit_cell_filter_init, unit_cell_step),
    CellFilter.frechet: (frechet_cell_filter_init, frechet_cell_step),
}


def get_cell_filter(cell_filter: "CellFilter | str | tuple") -> CellFilterFuncs:
    """Resolve cell filter into a tuple of init and update functions."""
    if isinstance(cell_filter, str) and cell_filter in CELL_FILTER_REGISTRY:
        return CELL_FILTER_REGISTRY[CellFilter(cell_filter)]
    if (
        isinstance(cell_filter, tuple)
        and len(cell_filter) == 2
        and all(map(callable, cell_filter))
    ):
        return cell_filter
    raise ValueError(
        f"Unknown {cell_filter=}, must be one of {list(map(str, CellFilter))} or "
        "2-tuple of callables"
    )


@dataclass(kw_only=True)
class CellOptimState(OptimState, DeformGradMixin):
    """State class for cell optimization."""

    cell_filter: CellFilterFuncs
    cell_factor: torch.Tensor = DEFERRED
    pressure: torch.Tensor = DEFERRED
    hydrostatic_strain: bool = False
    constant_volume: bool = False
    frechet_method: str | None = None
    cell_positions: torch.Tensor = DEFERRED
    cell_forces: torch.Tensor = DEFERRED
    cell_masses: torch.Tensor = DEFERRED

    _system_attributes: ClassVar[set[str]] = {
        "cell_factor",
        "pressure",
        "cell_positions",
        "cell_forces",
        "cell_masses",
        "cell_filter",
    }
    _global_attributes: ClassVar[set[str]] = {
        "hydrostatic_strain",
        "constant_volume",
        "frechet_method",
    }

    def deform_grad_forces(self, forces: torch.Tensor | None = None) -> torch.Tensor:
        """Atomic forces in deformation gradient space, ``forces @ deform_grad``.

        Mirrors the transform ASE's ``get_forces_unitcellfilter`` and
        ``get_forces_frechet`` apply to the atomic forces. Equals ``forces`` when
        the cell is undeformed relative to the reference cell.

        Args:
            forces: Forces to transform, shape (n_atoms, 3), ``self.forces`` if None

        Returns:
            The transformed atomic forces, shape (n_atoms, 3)
        """
        forces = self.forces if forces is None else forces
        # per-atom row vector @ its system's deform_grad:
        # (n_atoms, 1, 3) @ (n_atoms, 3, 3) -> (n_atoms, 1, 3) -> (n_atoms, 3)
        return torch.bmm(
            forces.unsqueeze(1), self.deform_grad()[self.system_idx]
        ).squeeze(1)

    def frac_positions(self) -> torch.Tensor:
        """Atomic positions in the reference cell frame, ``solve(deform_grad, r)``.

        Returns:
            The reference-frame positions, shape (n_atoms, 3)
        """
        return torch.linalg.solve(
            self.deform_grad()[self.system_idx], self.positions.unsqueeze(-1)
        ).squeeze(-1)

    def positions_from_frac(self, frac_positions: torch.Tensor) -> torch.Tensor:
        """Cartesian positions from reference-frame positions, ``frac @ deform_grad.mT``.

        Args:
            frac_positions: Reference-frame positions, shape (n_atoms, 3)

        Returns:
            The Cartesian positions, shape (n_atoms, 3)
        """
        return torch.bmm(
            frac_positions.unsqueeze(1), self.deform_grad()[self.system_idx].mT
        ).squeeze(1)


@dataclass(kw_only=True)
class CellFireState(CellOptimState, FireState):
    """State class for FIRE optimization with cell optimization."""

    cell_velocities: torch.Tensor = DEFERRED

    _system_attributes: ClassVar[set[str]] = {"cell_velocities"}


@dataclass(kw_only=True)
class CellBFGSState(CellOptimState, BFGSState):
    """State class for BFGS optimization with cell optimization.

    Combines BFGS position optimization with cell filter for simultaneous
    optimization of atomic positions and unit cell parameters using a unified
    extended coordinate space (positions + cell DOFs).
    """

    # Previous cell state for Hessian update
    prev_cell_positions: torch.Tensor = DEFERRED
    prev_cell_forces: torch.Tensor = DEFERRED

    _system_attributes: ClassVar[set[str]] = {"prev_cell_positions", "prev_cell_forces"}


@dataclass(kw_only=True)
class CellLBFGSState(CellOptimState, LBFGSState):
    """State class for L-BFGS optimization with cell optimization.

    Combines L-BFGS position optimization with cell filter for simultaneous
    optimization of atomic positions and unit cell parameters using a unified
    extended coordinate space (positions + cell DOFs).
    """

    # Previous cell state for history update
    prev_cell_positions: torch.Tensor = DEFERRED
    prev_cell_forces: torch.Tensor = DEFERRED

    _system_attributes: ClassVar[set[str]] = {"prev_cell_positions", "prev_cell_forces"}


AnyCellState = CellFireState | CellOptimState | CellBFGSState | CellLBFGSState
