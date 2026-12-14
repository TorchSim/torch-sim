"""Batched quantities for direct use or scheduling with torch_sim.recording."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch_sim import quantities as _physics
from torch_sim.math import _sum_per_system
from torch_sim.recording import _schedule
from torch_sim.recording.quantities import model as model


if TYPE_CHECKING:
    import torch

    from torch_sim.integrators.md import MDState
    from torch_sim.monte_carlo import SwapMCState
    from torch_sim.optimizers.state import OptimState
    from torch_sim.runners import StaticState
    from torch_sim.state import SimState


@_schedule.per_system
def potential_energy(
    state: MDState | OptimState | StaticState | SwapMCState,
) -> torch.Tensor:
    """Potential energy per system in eV."""
    return state.energy


@_schedule.per_system
def kinetic_energy(state: MDState) -> torch.Tensor:
    """Kinetic energy per system in eV."""
    return _physics.calc_kinetic_energy(
        masses=state.masses,
        momenta=state.momenta,
        system_idx=state.system_idx,
        n_systems=state.n_systems,
    )


@_schedule.per_system
def temperature(state: MDState) -> torch.Tensor:
    """Temperature per system in K, accounting for constrained degrees of freedom."""
    return state.calc_temperature()


@_schedule.per_system
def center_of_mass(state: SimState) -> torch.Tensor:
    """Center of mass per system in Å, using the stored positions without wrapping."""

    def total(values: torch.Tensor) -> torch.Tensor:
        return _sum_per_system(values, state.system_idx, state.n_systems)

    masses = state.masses[:, None]
    return total(state.positions * masses) / total(masses)


@_schedule.per_system
def volume(state: SimState) -> torch.Tensor:
    """Cell volume per system in Å³."""
    return state.volume


@_schedule.per_system
def max_force(state: MDState | OptimState | StaticState) -> torch.Tensor:
    """Largest norm per system in eV/Å of the forces used for stepping.

    These include constraint and cell-filter projections. Record the raw prediction
    with ``quantities.model.forces``.
    """
    norms = state.forces.norm(dim=1)
    return norms.new_zeros(state.n_systems).scatter_reduce(
        0, state.system_idx, norms, reduce="amax"
    )


@_schedule.per_atom
def velocities(state: MDState) -> torch.Tensor:
    """Atomic velocities in Å per internal time unit."""
    return state.velocities
