"""Boxed molecular dynamics in energy space (BXDE).

BXDE (Shannon et al., 10.1021/acs.jctc.8b00515) drives a system into
high-energy regions by ratcheting up a reflective lower bound on its potential
energy:

1. Run Langevin MD, tracking the window's maximum potential energy.
2. Once ``i_samp`` steps of the window are accepted, the next step that beats
   that maximum places a new lower boundary at it and opens a new window.
3. A step that would drop the energy below the active boundary is undone and
   the velocity component along the energy gradient is reversed. An energy
   equal to the boundary is allowed.

As in the reference implementation (ChemDyME's BXD integrators), every
undone step reverses that component, also when the previous reversal already
pointed it uphill and the force or the noise carried the system across again;
reflecting only incoming velocities did not lower the rejection rate in tests.

The Langevin noise lets the trajectory diffuse along a boundary instead of
sticking to it, since the physical force always points below it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from torch_sim.enhanced_sampling._langevin import init_langevin
from torch_sim.integrators.nvt import nvt_langevin_step


if TYPE_CHECKING:
    from torch_sim.integrators.md import MDState
    from torch_sim.models.interface import ModelInterface
    from torch_sim.state import SimState
    from torch_sim.trajectory import TrajectoryReporter


def velocity_inversion(
    momenta: torch.Tensor, forces: torch.Tensor, masses: torch.Tensor
) -> torch.Tensor:
    r"""Reverse the velocity component along the potential-energy gradient.

    BXD reflection (Eqs 2-3 of 10.1021/acs.jctc.8b00515) for a boundary in
    potential energy, whose gradient is :math:`-F`:

    .. math::

        p' = p - 2\,\frac{F \cdot v}{F \cdot M^{-1} F}\,F, \qquad v = M^{-1} p

    This flips the sign of :math:`F \cdot v` and conserves the kinetic energy.
    Under constraints, pass forces projected like momenta (as
    :func:`run_boxed_md` does), or the update moves constrained momenta.

    Args:
        momenta: Momenta of a single system [n_atoms, 3].
        forces: Forces [n_atoms, 3].
        masses: Masses [n_atoms].

    Returns:
        Reflected momenta [n_atoms, 3].
    """
    inv_mass = 1.0 / masses.unsqueeze(-1)
    f_dot_v = (forces * momenta * inv_mass).sum()
    f_minv_f = (forces.pow(2) * inv_mass).sum()
    return momenta - 2 * f_dot_v / f_minv_f.clamp_min(1e-30) * forces


@dataclass
class BoxedMDResult:
    """Outcome of :func:`run_boxed_md`.

    Attributes:
        final_state: State after the last step.
        floors: Placed boundaries [n_boundaries] in eV, in placement order, which
            is non-decreasing.
    """

    final_state: MDState
    floors: torch.Tensor


def run_boxed_md(
    state: SimState,
    model: ModelInterface,
    *,
    n_steps: int,
    i_samp: int,
    timestep: float,
    temperature: float,
    gamma: float | None = None,
    seed: int | None = None,
    trajectory_reporter: TrajectoryReporter | None = None,
) -> BoxedMDResult:
    """Run BXDE Langevin dynamics on a single system.

    Units follow :func:`~torch_sim.runners.integrate` (metal: ps, K, 1/ps).
    Every attempted step calls ``model`` once, undone steps included, so a
    history-dependent bias such as
    :class:`~torch_sim.enhanced_sampling.metadynamics.RMSDBiasModel` also counts
    (and may store) the rejected configurations.

    Args:
        state: State of one system; it is copied, not modified. A plain
            :class:`SimState` gets Maxwell-Boltzmann momenta at ``temperature``;
            an :class:`~torch_sim.integrators.md.MDState` keeps its momenta.
        model: Energy and force model.
        n_steps: Number of attempted steps, undone ones included.
        i_samp: Accepted steps per window before a boundary can be placed.
        timestep: Timestep in ps.
        temperature: Temperature in K.
        gamma: Langevin friction in 1/ps. Defaults to the integrator's
            ``1/(100 dt)``.
        seed: Seed for the initial momenta and the thermostat noise.
        trajectory_reporter: Reporter called on the initial state (step 0) and
            after every attempted step. The caller closes it.

    Returns:
        BoxedMDResult: The final state and the placed boundaries.

    Raises:
        ValueError: If ``state`` holds more than one system, ``n_steps < 0``,
            ``i_samp < 1`` or a step yields a non-finite energy.
    """
    if n_steps < 0 or i_samp < 1:
        raise ValueError(f"need {n_steps=} >= 0 and {i_samp=} >= 1")
    state, step_kwargs = init_langevin(
        state, model, temperature=temperature, timestep=timestep, gamma=gamma, seed=seed
    )
    if trajectory_reporter is not None:
        trajectory_reporter.report(state, 0, model)

    floors: list[float] = []
    window_max, window_len = -float("inf"), 0
    for step in range(1, n_steps + 1):
        prev = state.clone() if floors else None
        state = nvt_langevin_step(state, model, **step_kwargs)
        energy = state.energy.item()
        if not math.isfinite(energy):
            raise ValueError(f"step {step} gave the non-finite energy {energy}")
        if prev is not None and energy < floors[-1]:
            # undo the step but keep the advanced noise, so the retry differs
            prev.rng = state.rng
            state = prev
            # reflect along the force projected like a momentum onto the
            # constraints (e.g. zero on fixed atoms), so the reflected momenta
            # stay constrained and F.v flips exactly at constant kinetic energy
            direction = state.forces.clone()
            for constraint in state.constraints:
                constraint.adjust_momenta(state, direction)
            state.momenta = velocity_inversion(state.momenta, direction, state.masses)
        else:
            window_len += 1
            if energy > window_max:
                if window_len > i_samp:
                    floors.append(window_max)
                    window_len = 1  # the boundary step opens the next window
                window_max = energy
        if trajectory_reporter is not None:
            trajectory_reporter.report(state, step, model)
    floors_tensor = torch.tensor(floors, device=state.device, dtype=state.dtype)
    return BoxedMDResult(final_state=state, floors=floors_tensor)
