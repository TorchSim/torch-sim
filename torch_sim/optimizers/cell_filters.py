"""Cell filters for optimization algorithms.

Cell filters add the cell to the degrees of freedom an optimizer relaxes. This module
holds their per-system settings, the cell forces and cell steps of the unit and Frechet
parameterizations, and the cell variants of the optimizer states.
"""

import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Annotated, Any, ClassVar, Self

import torch

import torch_sim.math as tsm
from torch_sim._duecredit import dcite
from torch_sim.integrators.md import PerSystemPressureArg
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers.state import (
    BFGSState,
    FireState,
    GradientDescentState,
    LBFGSState,
    OptimState,
)
from torch_sim.state import DeformGradMixin, SimState
from torch_sim.typing import PER_SYSTEM, PerSystemArg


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
    """Expand a shared optimizer parameter to (n_values,), or flatten one of n_values.

    A single value (a scalar or e.g. shape (1,)) is shared by all systems or groups,
    and is cloned after expanding so that in-place updates of one system or group
    don't leak into the others. Otherwise the leading dim must hold the n_values, as
    in (n_values,) or (n_values, 1), the way ts.optimize hands them to batches.
    """
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    if tensor.numel() == 1:
        return tensor.reshape(()).expand(n_values).clone()
    if tensor.shape[0] != n_values or tensor.numel() != n_values:
        raise ValueError(
            f"{name} must have {n_values} values along its leading dim, or a single "
            f"one shared by all, got shape {tuple(tensor.shape)}"
        )
    return tensor.reshape(n_values)


def _compute_atom_idx(system_idx: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Atom indices within systems, given each system's atom count."""
    offsets = counts.cumsum(0) - counts
    return torch.arange(len(system_idx), device=system_idx.device) - offsets[system_idx]


class _PerSystemOption(IntEnum):
    """A cell option that cell states store per system as integers.

    ``state.cell_filter == CellFilter.frechet`` then masks a batch. Init functions also
    accept the member names, e.g. ``cell_filter="frechet"``. Members print as their
    names and count from 1, so all are truthy.
    """

    def __str__(self) -> str:
        return self.name

    @classmethod
    def parse(cls, value: "_PerSystemOption | str") -> Self:
        """The member given by itself or its name."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str) and value in cls.__members__:
            return cls[value]
        raise ValueError(
            f"Unknown {cls.__name__} {value!r}, must be one of {list(cls.__members__)}"
        )

    @classmethod
    def per_system(
        cls,
        value: "_PerSystemOption | str | Sequence[_PerSystemOption | str]",
        state: SimState,
        name: str,
    ) -> torch.Tensor:
        """One member for all systems of ``state`` or one per system, as a tensor."""
        if isinstance(value, (str, _PerSystemOption)):
            values = [value] * state.n_systems
        else:
            values = list(value)
        if len(values) != state.n_systems:
            raise ValueError(
                f"{name} must have {state.n_systems} values, got {len(values)}"
            )
        return torch.tensor(
            [cls.parse(member) for member in values],
            device=state.device,
            dtype=torch.long,
        )


class CellFilter(_PerSystemOption):
    """How a cell optimizer parameterizes the cell of each system."""

    unit = 1  # the deformation gradient
    frechet = 2  # the log of the deformation gradient


class CellStrain(_PerSystemOption):
    """Which cell deformations a cell optimizer allows each system."""

    full = 1  # any deformation
    hydrostatic = 2  # isotropic scaling only, ASE's hydrostatic_strain
    # volume-preserving deformations only, ASE's constant_volume: exactly with the
    # Frechet filter, to first order in the strain step with the unit filter (as in ASE)
    constant_volume = 3
    fixed = 4  # none, so the system relaxes its positions in a fixed cell


# One option for all systems or one per system
CellFilterArg = Annotated[CellFilter | str | Sequence[CellFilter | str], PER_SYSTEM]
CellStrainArg = Annotated[CellStrain | str | Sequence[CellStrain | str], PER_SYSTEM]


def cell_filter_settings(
    state: SimState,
    *,
    cell_filter: CellFilterArg,
    cell_factor: PerSystemArg | None = None,
    cell_strain: CellStrainArg = CellStrain.full,
    external_pressure: PerSystemPressureArg = 0.0,
    frechet_method: str = "SPS",
) -> dict[str, Any]:
    """The cell filter settings a cell optimizer state stores.

    Every setting but ``frechet_method`` is a single value for all systems or holds
    one value per system, so a batch can mix e.g. unit and Frechet filters or target
    pressures.

    Args:
        state: State to relax the cells of
        cell_filter: A :class:`CellFilter` or its name, for all systems or per system
        cell_factor: Scale of the cell DOFs relative to the atomic ones, defaults to
            the number of atoms of each system
        cell_strain: A :class:`CellStrain` or its name, for all systems or per system
        external_pressure: Target pressure in eV/Å³, or in bar as a setting of
            :func:`~torch_sim.runners.optimize`
        frechet_method: Algorithm for the Frechet derivative of the matrix exponential
            that Frechet systems use, ``"SPS"`` or ``"BE"``. A state without Frechet
            systems stores it too, e.g. a batch of an autobatched mixed run.

    Returns:
        The state attributes ``cell_filter``, ``cell_factor``, ``pressure``,
        ``cell_strain`` and ``frechet_method``
    """
    n_systems, device, dtype = state.n_systems, state.device, state.dtype
    cell_filters = CellFilter.per_system(cell_filter, state, "cell_filter")
    if frechet_method not in {"SPS", "BE"}:
        raise ValueError(f"frechet_method must be 'SPS' or 'BE', got {frechet_method!r}")

    def per_system(
        name: str, value: float | torch.Tensor, tensor_dtype: torch.dtype
    ) -> torch.Tensor:
        return _broadcast_param(
            value, n_systems, device=device, dtype=tensor_dtype, name=name
        )

    if cell_factor is None:
        cell_factor = state.n_atoms_per_system
    pressure = per_system("external_pressure", external_pressure, dtype)
    eye = torch.eye(3, device=device, dtype=dtype)
    return {
        "cell_filter": cell_filters,
        "cell_factor": per_system("cell_factor", cell_factor, dtype).view(-1, 1, 1),
        "pressure": pressure.view(-1, 1, 1) * eye,
        "cell_strain": CellStrain.per_system(cell_strain, state, "cell_strain"),
        "frechet_method": frechet_method,
    }


def _virial(
    stress: torch.Tensor, state: SimState, pressure: torch.Tensor
) -> torch.Tensor:
    """Virial of the constrained stress under the target pressure, shape (S, 3, 3)."""
    if state.constraints:
        stress = stress.clone()
        for constraint in state.constraints:
            constraint.adjust_stress(state, stress)
    return -state.volume.view(state.n_systems, 1, 1) * (stress + pressure)


def _project_strain(virial: torch.Tensor, cell_strain: torch.Tensor) -> torch.Tensor:
    """Restrict a (S, 3, 3) virial to the deformations each system's CellStrain allows.

    Hydrostatic strain keeps the isotropic part, constant volume removes it and a
    fixed cell zeroes the virial.
    """
    eye = torch.eye(3, device=virial.device, dtype=virial.dtype)
    isotropic = torch.diagonal(virial, dim1=1, dim2=2).mean(dim=1)[:, None, None] * eye
    projected = {
        CellStrain.hydrostatic: isotropic,
        CellStrain.constant_volume: virial - isotropic,
        CellStrain.fixed: torch.zeros_like(virial),
    }
    for strain, strain_virial in projected.items():
        virial = torch.where(
            (cell_strain == strain)[:, None, None], strain_virial, virial
        )
    return virial


def check_filter_kwargs(cell_filter: object, filter_kwargs: dict[str, object]) -> None:
    """Raise if an optimizer init got extra kwargs but no cell filter to pass them to."""
    if filter_kwargs and cell_filter is None:
        raise TypeError(
            f"Unexpected init keyword arguments {sorted(filter_kwargs)}: extra init "
            "kwargs are cell filter options (e.g. external_pressure) and need a "
            "cell_filter."
        )


def deform_grad(reference_cell: torch.Tensor, current_cell: torch.Tensor) -> torch.Tensor:
    """Compute deformation gradient between current and reference cells."""
    return DeformGradMixin._deform_grad(reference_cell, current_cell)  # noqa: SLF001


def _frechet_cell_forces(
    deform_grad_log: torch.Tensor,
    ucf_cell_grad: torch.Tensor,
    frechet_method: str = "SPS",
) -> torch.Tensor:
    """Compute cell forces via the Frechet derivative of the matrix exponential.

    Maps gradients from deformation-gradient space back to the log-space
    parameterisation used by the Frechet cell filter.

    Args:
        deform_grad_log: Log of the deformation gradient, shape (n_systems, 3, 3).
        ucf_cell_grad: Cell gradient in deformation-gradient space,
            shape (n_systems, 3, 3).
        frechet_method: Algorithm for computing the Frechet derivative. One of
            ``"SPS"`` (default) or ``"BE"``.

    Returns:
        Cell forces in log-space, shape (n_systems, 3, 3), NaN for systems whose
        inputs are not finite.
    """
    finite = (deform_grad_log + ucf_cell_grad).isfinite().all(dim=2).all(dim=1)
    finite = finite[:, None, None]
    deform_grad_log = torch.where(finite, deform_grad_log, 0)
    ucf_cell_grad = torch.where(finite, ucf_cell_grad, 0)
    # The adjoint of the exponential's derivative at A is its derivative at A.T. BE
    # also scales by the direction, so the direction is normalized for accuracy.
    norm = (
        ucf_cell_grad.flatten(1)
        .norm(dim=1)
        .clamp_min(torch.finfo(ucf_cell_grad.dtype).tiny)
    )
    direction = ucf_cell_grad / norm[:, None, None]
    _, deriv = tsm.expm_frechet(
        deform_grad_log.mT, direction, method=frechet_method, check_finite=False
    )
    return torch.where(finite, deriv * norm[:, None, None], torch.nan)


def _unit_cell_forces(
    virial: torch.Tensor,
    deform_grad: torch.Tensor,
    cell_strain: torch.Tensor,
    _frechet_method: str,
) -> torch.Tensor:
    """Cell forces of unit-filter systems, before the division by cell_factor."""
    # Like ASE's np.linalg.solve(deform_grad, virial.T).T, which ASE's UnitCellFilter
    # also projects only after this transform
    return _project_strain(torch.linalg.solve(deform_grad, virial.mT).mT, cell_strain)


def _log_cell_forces(
    virial: torch.Tensor,
    deform_grad: torch.Tensor,
    cell_strain: torch.Tensor,
    frechet_method: str,
) -> torch.Tensor:
    """Cell forces of Frechet-filter systems, before the division by cell_factor."""
    # Projecting the virial equals ASE's projection of the log-space cell forces:
    # their trace is the virial's, as d log det(exp(A)) = tr(dA)
    ucf_cell_grad = torch.bmm(
        _project_strain(virial, cell_strain), torch.linalg.inv(deform_grad.mT)
    )
    # Clamp to the limit of the cell steps. Systems hitting the clamp have diverging
    # cells; their cell forces will be approximate but finite.
    deform_grad_log = tsm.matrix_log_33(deform_grad, sim_dtype=deform_grad.dtype)
    deform_grad_log = deform_grad_log.clamp(-MAX_LOG_DEFORM, MAX_LOG_DEFORM)
    return _frechet_cell_forces(
        deform_grad_log, ucf_cell_grad, frechet_method=frechet_method
    )


_CELL_FORCES = {CellFilter.unit: _unit_cell_forces, CellFilter.frechet: _log_cell_forces}


@dcite("10.1103/PhysRevB.59.235", "Joint relaxation of atoms and cell")
def _set_cell_forces(
    model_output: dict[str, torch.Tensor], state: "AnyCellState"
) -> None:
    """Set the cell forces of every system from the stress, as its cell filter does."""
    virial = _virial(model_output["stress"], state, state.pressure)
    deform_grad = state.deform_grad()
    cell_forces = torch.empty_like(virial)
    for cell_filter, filter_cell_forces in _CELL_FORCES.items():
        mask = state.cell_filter == cell_filter
        if mask.any():
            cell_forces[mask] = filter_cell_forces(
                virial[mask],
                deform_grad[mask],
                state.cell_strain[mask],
                state.frechet_method,
            )
    state.cell_forces = cell_forces / state.cell_factor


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
    is_frechet = state.cell_filter == CellFilter.frechet
    has_frechet = bool(is_frechet.any())
    new_deform_grad = (state.cell_positions + dr_cell) / state.cell_factor
    if has_frechet:
        deform_grad_log = _clamp_deform_grad_log(new_deform_grad[is_frechet])
        new_deform_grad[is_frechet] = tsm.matrix_exp(deform_grad_log)
    new_cell = torch.bmm(new_deform_grad, state.reference_cell)
    fixed = (state.cell_strain == CellStrain.fixed)[:, None, None]
    state.set_constrained_cell(torch.where(fixed, state.cell, new_cell), scale_atoms=True)
    adjusted_deform_grad = state.deform_grad()
    if has_frechet:
        adjusted_deform_grad[is_frechet] = tsm.matrix_log_33(
            adjusted_deform_grad[is_frechet], sim_dtype=state.dtype
        )
    state.cell_positions = adjusted_deform_grad * state.cell_factor


def _init_optim_state[T: OptimState](
    state: SimState,
    model_output: dict[str, torch.Tensor],
    state_types: tuple[type[T], type[T]],
    cell_filter: CellFilterArg | None,
    filter_kwargs: dict[str, Any],
    **attrs: Any,
) -> T:
    """Build an optimizer state from the model output and optimizer attributes.

    Args:
        state: Input state
        model_output: Model output for ``state``
        state_types: State class without and with a cell filter
        cell_filter: Cell filter(s), or None for position-only optimization
        filter_kwargs: Other keyword arguments of :func:`cell_filter_settings`
        **attrs: Optimizer-specific state attributes

    Returns:
        The optimizer state, a cell state with the current cell as its reference cell
        if ``cell_filter`` is given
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
        settings = cell_filter_settings(state, cell_filter=cell_filter, **filter_kwargs)
        cell_factor = settings["cell_factor"]
        virial = _virial(model_output["stress"], state, settings["pressure"])
        virial = _project_strain(virial, settings["cell_strain"])
        # Unit cell positions are the deformation gradient scaled by the cell factor,
        # Frechet ones the log of it. It starts at the identity, where both filters
        # have the projected virial as their cell gradient.
        eye = torch.eye(3, device=state.device, dtype=state.dtype)
        cell_positions = torch.where(
            (settings["cell_filter"] == CellFilter.frechet)[:, None, None],
            0.0,
            eye * cell_factor,
        )
        opt_state = cell_type.from_state(
            state,
            reference_cell=state.cell.clone(),
            cell_positions=cell_positions,
            cell_forces=virial / cell_factor,
            **settings,
            **attrs,
        )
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
        _set_cell_forces(model_output, state)


@dataclass(kw_only=True)
class CellOptimState(OptimState, DeformGradMixin):
    """State class for cell optimization.

    The cell coordinates, forces and history depend on the filter, cell factor,
    strain mode and pressure. To change one, reinitialize with the others from
    :meth:`cell_filter_kwargs`, e.g. ``fire_init(SimState.from_state(state), model,
    **state.cell_filter_kwargs() | {"external_pressure": 0.01})``. In-place edits of
    these tensors are unsupported.

    Attributes:
        cell_filter: Each system's :class:`CellFilter`, i.e. whether its cell positions
            are its deformation gradient (unit) or the log of it (Frechet), times
            ``cell_factor`` [n_systems]
        cell_factor: Scale of the cell DOFs relative to the atomic ones [n_systems, 1, 1]
        pressure: Target pressure tensor [n_systems, 3, 3]
        cell_strain: Each system's :class:`CellStrain` [n_systems]
        frechet_method: Algorithm for the Frechet derivative of the matrix exponential
        cell_positions: Cell DOFs [n_systems, 3, 3]
        cell_forces: Forces on the cell DOFs [n_systems, 3, 3]
    """

    cell_filter: torch.Tensor
    cell_factor: torch.Tensor
    pressure: torch.Tensor
    cell_strain: torch.Tensor
    frechet_method: str
    cell_positions: torch.Tensor
    cell_forces: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {
        "cell_filter",
        "cell_factor",
        "pressure",
        "cell_strain",
        "cell_positions",
        "cell_forces",
    }
    _global_attributes: ClassVar[set[str]] = {"frechet_method"}

    def _sized_value(self, name: str, value: object, scope: str) -> object:
        """Reject changes that would invalidate the stored cell coordinates or forces."""
        if name in {"cell_filter", "cell_factor", "cell_strain", "pressure"}:
            setting = "external_pressure" if name == "pressure" else name
            raise ValueError(
                f"Changing {name} invalidates the cell optimizer state. Pass "
                "SimState.from_state(state), state.cell_filter_kwargs() and the new "
                f"{setting} to the init instead, e.g. fire_init."
            )
        return super()._sized_value(name, value, scope)

    def cell_filter_kwargs(self) -> dict[str, Any]:
        """One value per system of each cell filter setting, for an init function.

        The pressure is in eV/Å³, while :func:`~torch_sim.runners.optimize` takes bar.
        """
        return {
            "cell_filter": [CellFilter(code) for code in self.cell_filter.tolist()],
            "cell_factor": self.cell_factor.view(-1).clone(),
            "cell_strain": [CellStrain(code) for code in self.cell_strain.tolist()],
            "external_pressure": self.pressure[:, 0, 0].clone(),
            "frechet_method": self.frechet_method,
        }

    def _cell_transform(
        self, old_cell: torch.Tensor, new_cell: torch.Tensor
    ) -> torch.Tensor:
        """The identity for fixed systems without a cell (e.g. molecules)."""
        no_cell = (self.cell_strain == CellStrain.fixed) & (old_cell.det() == 0)
        eye = torch.eye(3, device=self.device, dtype=self.dtype)
        return super()._cell_transform(
            torch.where(no_cell[:, None, None], eye, old_cell),
            torch.where(no_cell[:, None, None], eye, new_cell),
        )

    def deform_grad(self) -> torch.Tensor:
        """Column-vector deformation gradient from the reference cell."""
        return self._cell_transform(self.reference_cell, self.cell).mT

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
class CellGradientDescentState(CellOptimState, GradientDescentState):
    """State class for gradient descent with cell optimization.

    Attributes:
        cell_lr: Learning rate of the cell positions [n_systems]
    """

    cell_lr: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {"cell_lr"}


@dataclass(kw_only=True)
class CellFireState(CellOptimState, FireState):
    """State class for FIRE optimization with cell optimization."""

    cell_velocities: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {"cell_velocities"}


@dataclass(kw_only=True)
class CellBFGSState(CellOptimState, BFGSState):
    """State class for BFGS optimization with cell optimization.

    Combines BFGS position optimization with cell filter for simultaneous
    optimization of atomic positions and unit cell parameters using a unified
    extended coordinate space (positions + cell DOFs).
    """


@dataclass(kw_only=True)
class CellLBFGSState(CellOptimState, LBFGSState):
    """State class for L-BFGS optimization with cell optimization.

    Combines L-BFGS position optimization with cell filter for simultaneous
    optimization of atomic positions and unit cell parameters using a unified
    extended coordinate space (positions + cell DOFs).
    """


AnyCellState = (
    CellOptimState
    | CellGradientDescentState
    | CellFireState
    | CellBFGSState
    | CellLBFGSState
)
