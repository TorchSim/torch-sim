"""Implementations of NVE integrators."""

from typing import ClassVar

from torch_sim._duecredit import dcite
from torch_sim.integrators.md import (
    EnergyArg,
    MDState,
    TimeArg,
    _init_md_state,
    velocity_verlet_step,
)
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState


class NVEState(MDState):
    """State for NVE dynamics, which conserve each system's total momentum.

    Momenta are sampled without center-of-mass motion and velocity Verlet keeps it
    at zero, so temperatures count 3N - 3 degrees of freedom like the deterministic
    thermostats rather than 3N.
    """

    momentum_conserving: ClassVar[bool] = True


def nve_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
) -> NVEState:
    """Initialize an NVE state with the model's energy and forces.

    Momenta are sampled from a Maxwell-Boltzmann distribution at ``kT`` unless
    ``state`` already has them. Call ``state.seed(seed)`` first to seed
    the random numbers.

    Args:
        state: SimState with positions, masses, cell, pbc and other state variables
        model: Model that computes energies and forces
        kT: Temperature in energy units for the momenta, scalar or [n_systems]

    Returns:
        NVEState: Initialized state with positions, momenta, forces and energy
    """
    return _init_md_state(NVEState, state, model, kT)


@dcite("10.1063/1.442716", "Velocity Verlet integrator")
def nve_step[T: MDState](state: T, model: ModelInterface, *, dt: TimeArg) -> T:
    r"""Perform one complete NVE (microcanonical) integration step.

    Implements the velocity Verlet algorithm for NVE dynamics, which provides
    energy-conserving, time-reversible integration of Hamilton's equations of motion.

    **Equations** (standard velocity Verlet):

    .. math::

        \mathbf{p}_i(t + \Delta t/2) &= \mathbf{p}_i(t)
            + \frac{\Delta t}{2}\,\mathbf{F}_i(t) \\
        \mathbf{r}_i(t + \Delta t) &= \mathbf{r}_i(t)
            + \Delta t\,\frac{\mathbf{p}_i(t + \Delta t/2)}{m_i} \\
        \mathbf{F}_i(t + \Delta t) &= -\nabla_{\mathbf{r}_i} U\bigl(
            \mathbf{r}(t + \Delta t)\bigr) \\
        \mathbf{p}_i(t + \Delta t) &= \mathbf{p}_i(t + \Delta t/2)
            + \frac{\Delta t}{2}\,\mathbf{F}_i(t + \Delta t)

    Symplectic, time-reversible and second-order accurate, O(dt²).

    Args:
        state: Current state with positions, momenta and forces
        model: Model that computes energies and forces
        dt: Integration timestep, scalar or [n_systems]

    Returns:
        MDState: Updated state with new positions, momenta, forces and energy
    """
    return velocity_verlet_step(state, dt, model)
