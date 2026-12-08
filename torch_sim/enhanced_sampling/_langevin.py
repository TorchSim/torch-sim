"""Langevin setup shared by the single-system enhanced-sampling runners."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import torch

import torch_sim as ts
from torch_sim.integrators import INTEGRATOR_KWARG_UNITS, Integrator
from torch_sim.integrators.nvt import nvt_langevin_init
from torch_sim.units import UnitSystem


if TYPE_CHECKING:
    from torch_sim.integrators.md import MDState
    from torch_sim.models.interface import ModelInterface
    from torch_sim.state import SimState


def init_langevin(
    state: SimState,
    model: ModelInterface,
    *,
    temperature: float,
    timestep: float,
    gamma: float | None,
    seed: int | None,
) -> tuple[MDState, dict[str, Any]]:
    """Copy one system and prepare Langevin steps with ``ts.integrate``'s units.

    Args:
        state: State of a single system; it is copied, never modified.
        model: Model whose device and dtype the copy adopts.
        temperature: Temperature in K.
        timestep: Timestep in ps.
        gamma: Langevin friction in 1/ps, or None for the integrator default.
        seed: Seed for the copy's generator, or None to keep its own.

    Returns:
        The copy as an :class:`MDState` with fresh energy and forces from
        ``model`` (an MDState input keeps its momenta, other states get
        Maxwell-Boltzmann ones), and the ``nvt_langevin_step`` keyword arguments
        in internal units.
    """
    if state.n_systems != 1:
        raise ValueError(f"needs a single system, got {state.n_systems}")
    state = ts.initialize_state(state, model.device, model.dtype)
    if seed is not None:
        state.rng = seed
    # converted in the same order as integrate, so float32 runs match it bitwise
    step_kwargs: dict[str, Any] = {"gamma": gamma}
    for key, meta in INTEGRATOR_KWARG_UNITS[Integrator.nvt_langevin].items():
        for channel, factor in meta.factors:
            if channel == "step" and step_kwargs.get(key) is not None:
                step_kwargs[key] = step_kwargs[key] * factor
    metal = UnitSystem.metal
    as_tensor = partial(torch.as_tensor, device=state.device, dtype=state.dtype)
    step_kwargs["dt"] = as_tensor(timestep * metal.time)
    step_kwargs["kT"] = as_tensor(temperature) * metal.temperature
    return nvt_langevin_init(state, model, kT=step_kwargs["kT"]), step_kwargs
