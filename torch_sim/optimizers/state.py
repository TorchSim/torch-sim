"""Optimizer state classes."""

import typing
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import torch

from torch_sim.state import SimState


@dataclass(frozen=True)
class ScopeAnnotation:
    """Marks an optimizer init argument that takes one value per system or group."""

    scope: Literal["per-system", "per-group"]


# A scalar for all systems (or optimizer groups), or a tensor with one value for each.
# ts.optimize initializes states in batches and hands each batch its own values.
PER_SYSTEM, PER_GROUP = ScopeAnnotation("per-system"), ScopeAnnotation("per-group")
PerSystemArg = Annotated[float | torch.Tensor, PER_SYSTEM]
PerGroupArg = Annotated[float | torch.Tensor, PER_GROUP]


def scope_from_annotation(hint: object) -> str | None:
    """Return the scope of an annotation, including optional annotations."""
    scopes: set[str] = {
        meta.scope
        for meta in getattr(hint, "__metadata__", ())
        if isinstance(meta, ScopeAnnotation)
    }
    for argument in typing.get_args(hint):
        if (scope := scope_from_annotation(argument)) is not None:
            scopes.add(scope)
    if len(scopes) > 1:
        raise TypeError(f"Annotation {hint!r} contains multiple scopes")
    return next(iter(scopes), None)


@dataclass(kw_only=True)
class OptimState(SimState):
    """Unified state class for optimization algorithms.

    This class extends SimState to store and track the evolution of system state
    during optimization. It maintains the energies, forces, and optional cell
    optimization state needed for structure relaxation.
    """

    forces: torch.Tensor
    energy: torch.Tensor
    stress: torch.Tensor

    _atom_attributes: ClassVar[set[str]] = {"forces"}
    _system_attributes: ClassVar[set[str]] = {"energy", "stress"}

    def set_constrained_forces(self, new_forces: torch.Tensor) -> None:
        """Set new forces in the optimization state."""
        for constraint in self._constraints:
            constraint.adjust_forces(self, new_forces)
        self.forces = new_forces

    def __post_init__(self) -> None:
        """Validate the state and constrain the forces."""
        super().__post_init__()
        self.set_constrained_forces(self.forces)


@dataclass(kw_only=True)
class FireState(OptimState):
    """State class for FIRE optimization.

    Extends OptimState with the velocities, the adaptive timestep ``dt``, mixing
    parameter ``alpha`` and downhill step count ``n_pos`` of each optimizer group, and
    with the FIRE settings, which ``fire_init`` documents.
    """

    velocities: torch.Tensor
    dt: torch.Tensor
    alpha: torch.Tensor
    n_pos: torch.Tensor
    dt_max: torch.Tensor
    n_min: torch.Tensor
    f_inc: torch.Tensor
    f_dec: torch.Tensor
    alpha_start: torch.Tensor
    f_alpha: torch.Tensor
    max_step: torch.Tensor
    fire_flavor: Literal["vv_fire", "ase_fire"]

    _atom_attributes: ClassVar[set[str]] = {"velocities"}
    _group_attributes: ClassVar[set[str]] = {
        "dt",
        "alpha",
        "n_pos",
        "dt_max",
        "n_min",
        "f_inc",
        "f_dec",
        "alpha_start",
        "f_alpha",
        "max_step",
    }
    _global_attributes: ClassVar[set[str]] = {"fire_flavor"}


@dataclass(kw_only=True)
class GradientDescentState(OptimState):
    """State class for gradient descent.

    Attributes:
        pos_lr: Learning rate of the atomic positions [n_systems]
    """

    pos_lr: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {"pos_lr"}


@dataclass(kw_only=True)
class BFGSState(OptimState):
    """State for batched BFGS optimization.

    Stores the state needed to run a batched BFGS optimizer that maintains
    an approximate Hessian matrix.

    Attributes:
        hessian: Hessian matrix [n_systems, dim, dim] where dim = 3*max_atoms
            for position-only or 3*max_atoms + 9 with cell filter.
            May be padded when systems have different sizes.
        alpha: Initial Hessian scale (stiffness) [n_systems]
        max_step: Maximum step size per atom [n_systems]
    """

    hessian: torch.Tensor
    alpha: torch.Tensor
    max_step: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {"hessian", "alpha", "max_step"}
    # Attributes that need padding when concatenating different-sized systems
    _padded_system_attributes: ClassVar[set[str]] = {"hessian"}


@dataclass(kw_only=True)
class LBFGSState(OptimState):
    """State for batched L-BFGS minimization (no line search).

    Stores the state needed to run a batched Limited-memory BFGS optimizer that
    uses a fixed step size and the classical two-loop recursion to compute
    approximate inverse-Hessian-vector products. All tensors are batched across
    systems via `system_idx`.

    Attributes:
        s_history: Displacement history [n_systems, h, max_atoms, 3] per-system.
            For cell filter: [n_systems, h, max_atoms + 3, 3] to include cell DOFs.
            May be padded when systems have different sizes.
        y_history: Gradient-diff history [n_systems, h, max_atoms, 3] per-system.
            For cell filter: [n_systems, h, max_atoms + 3, 3] to include cell DOFs.
            May be padded when systems have different sizes.
        step_size: Per-system fixed step size [n_systems]
        dynamic_h0: Whether the initial inverse Hessian H0 is rescaled every step from
            the curvature of the newest history pair, instead of fixed [n_systems]
        alpha: Stiffness of the fixed H0 = 1/alpha, NaN where H0 is dynamic [n_systems]
        max_step: Cap on the largest atom (or cell row) displacement [n_systems]
        max_history: Number of (s, y) pairs kept
        curvature_eps: Pairs with curvature ⟨y, s⟩ at or below this are skipped
    """

    s_history: torch.Tensor
    y_history: torch.Tensor
    step_size: torch.Tensor
    dynamic_h0: torch.Tensor
    alpha: torch.Tensor
    max_step: torch.Tensor
    max_history: int
    curvature_eps: float

    _system_attributes: ClassVar[set[str]] = {
        "step_size",
        "dynamic_h0",
        "alpha",
        "max_step",
        "s_history",
        "y_history",
    }
    _global_attributes: ClassVar[set[str]] = {"max_history", "curvature_eps"}
    # Attributes that need padding when concatenating different-sized systems
    _padded_system_attributes: ClassVar[set[str]] = {"s_history", "y_history"}
