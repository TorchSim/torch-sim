"""Optimizer state classes."""

from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self

import torch

from torch_sim.state import DEFERRED, SimState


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
    _model_forces: torch.Tensor = DEFERRED
    # Energy before the last step that ts.optimize took, infinite if it took none. A
    # resumed system is judged with it, so a converged one takes no further step.
    _last_energy: torch.Tensor = DEFERRED

    _atom_attributes: ClassVar[set[str]] = {"forces", "_model_forces"}
    _system_attributes: ClassVar[set[str]] = {"energy", "stress", "_last_energy"}

    @classmethod
    def from_state(cls, state: SimState, **additional_attrs: Any) -> Self:
        """A new force prediction supersedes any previous raw forces."""
        if "forces" in additional_attrs:
            additional_attrs["_model_forces"] = additional_attrs["forces"]
        return super().from_state(state, **additional_attrs)

    def set_constrained_forces(self, new_forces: torch.Tensor) -> None:
        """Project a private copy only when constraints can modify the prediction."""
        self._model_forces = new_forces
        if self._constraints:
            new_forces = new_forces.clone()
        for constraint in self._constraints:
            constraint.adjust_forces(self, new_forces)
        self.forces = new_forces

    def __post_init__(self) -> None:
        """Validate the state and constrain the forces."""
        if self._last_energy is DEFERRED:
            self._last_energy = torch.full_like(self.energy, torch.inf)
        super().__post_init__()
        # A split can drop the constraints on some systems. Unconstrained states
        # need only one tensor, even after cloning or concatenating.
        raw = (
            self._model_forces
            if self._constraints and self._model_forces is not DEFERRED
            else self.forces
        )
        self.set_constrained_forces(raw)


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
        alpha: Stiffness of the fixed H0 = 1/alpha, NaN where H0 is instead rescaled
            every step from the curvature of the newest history pair [n_systems]
        max_step: Cap on the largest atom (or cell row) displacement [n_systems]
        max_history: Number of (s, y) pairs kept
        curvature_eps: Pairs with curvature ⟨y, s⟩ / (|y||s|) at or below this are skipped
    """

    s_history: torch.Tensor
    y_history: torch.Tensor
    step_size: torch.Tensor
    alpha: torch.Tensor
    max_step: torch.Tensor
    max_history: int
    curvature_eps: float

    _system_attributes: ClassVar[set[str]] = {
        "step_size",
        "alpha",
        "max_step",
        "s_history",
        "y_history",
    }
    _global_attributes: ClassVar[set[str]] = {"max_history", "curvature_eps"}
    # Attributes that need padding when concatenating different-sized systems
    _padded_system_attributes: ClassVar[set[str]] = {"s_history", "y_history"}
