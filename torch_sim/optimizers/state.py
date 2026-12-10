"""Optimizer state classes."""

from dataclasses import dataclass
from typing import ClassVar

import torch

from torch_sim.state import SimState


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

    Extends OptimState with FIRE-specific parameters for velocity-based optimization.
    """

    velocities: torch.Tensor
    dt: torch.Tensor
    alpha: torch.Tensor
    n_pos: torch.Tensor

    _atom_attributes: ClassVar[set[str]] = {"velocities"}
    _group_attributes: ClassVar[set[str]] = {"dt", "alpha", "n_pos"}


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
        alpha: Initial inverse Hessian scale (stiffness) [n_systems]
    """

    s_history: torch.Tensor
    y_history: torch.Tensor
    step_size: torch.Tensor
    alpha: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {
        "step_size",
        "alpha",
        "s_history",
        "y_history",
    }
    # Attributes that need padding when concatenating different-sized systems
    _padded_system_attributes: ClassVar[set[str]] = {"s_history", "y_history"}


# there's no GradientDescentState, it's the same as OptimState
