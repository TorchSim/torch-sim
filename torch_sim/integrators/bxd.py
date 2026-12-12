"""Boxed molecular dynamics in energy space (BXDE) as a Langevin integrator.

BXDE (Shannon et al., 10.1021/acs.jctc.8b00515) ratchets up a reflective
floor on each system's potential energy. After ``window_steps`` accepted
steps, the next record high sets the floor to the previous maximum and
opens a new window. Equality with the floor is allowed.

A trial below the floor restores the system, applies the Langevin O-step
to its original momenta and reflects them along the energy gradient. The
thermostat keeps acting even through consecutive rejections, when the
force's half-kick alone can send either sign of the velocity below the floor.

The boundaries live on the state, so integrating a :class:`BoxedMDState` again
continues its run. Use with :func:`~torch_sim.runners.integrate`::

    state.rng = 0
    state = ts.integrate(
        state,
        model,
        integrator=ts.Integrator.bxd_langevin,
        n_steps=10_000,
        timestep=0.001,
        temperature=300,
        window_steps=10,
        stop_when=lambda state: bool((state.n_floors >= 5).any()),
    )

For an energy threshold instead, use e.g. ``(state.energy_floor >= 0.2).any()``
with energies in eV. To release the floor and let products relax, pass the
returned state to ``ts.integrate`` with ``Integrator.nvt_langevin``.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch

from torch_sim.integrators.md import (
    EnergyArg,
    MDState,
    PerSystemInverseTimeArg,
    TimeArg,
    _detach_md_state,
    _init_md_state,
    _update_from_model,
)
from torch_sim.integrators.nvt import _ou_step, nvt_langevin_step
from torch_sim.math import batched_vdot
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState


_BXD_FIELDS = (
    "energy_floor",
    "window_max",
    "window_len",
    "n_floors",
    "n_rejected",
    "trial_energy",
    "rejected",
)


@dataclass(kw_only=True)
class BoxedMDState(MDState):
    """Langevin MD state with a BXDE energy boundary per system.

    Every placed floor is a window maximum and floors only rise, so the active
    floor and the count describe the boundaries placed so far. To keep every
    floor, record ``energy_floor`` with a reporter, e.g. ``prop_calculators=
    {1: {"energy_floor": lambda state: state.energy_floor}}``.

    Attributes:
        energy_floor: Active lower boundary on the potential energy in eV
            [n_systems], -inf before the first is placed.
        window_max: Highest potential energy accepted in the current window in
            eV [n_systems], -inf before the first step.
        window_len: Accepted steps in the current window [n_systems]; the step
            that placed the active floor counts as the window's first.
        n_floors: Boundaries placed so far [n_systems].
        n_rejected: Steps undone so far for crossing the floor [n_systems].
        trial_energy: Potential energy before rollback in eV [n_systems].
            Starts at the initial potential energy.
        rejected: Whether the last trial was undone [n_systems].
    """

    energy_floor: torch.Tensor
    window_max: torch.Tensor
    window_len: torch.Tensor
    n_floors: torch.Tensor
    n_rejected: torch.Tensor
    trial_energy: torch.Tensor
    rejected: torch.Tensor

    _system_attributes: ClassVar[set[str]] = set(_BXD_FIELDS)


def velocity_inversion(
    momenta: torch.Tensor,
    forces: torch.Tensor,
    masses: torch.Tensor,
    system_idx: torch.Tensor,
    n_systems: int,
) -> torch.Tensor:
    r"""Reverse each system's velocity component along its potential-energy gradient.

    BXD reflection (Eqs 2-3 of 10.1021/acs.jctc.8b00515) for a boundary in
    potential energy, whose gradient is :math:`-F`:

    .. math::

        p' = p - 2\,\frac{F \cdot v}{F \cdot M^{-1} F}\,F, \qquad v = M^{-1} p

    with the dot products taken per system. This flips the sign of each
    system's :math:`F \cdot v` and conserves its kinetic energy. Under
    constraints, pass forces projected like momenta (as
    :func:`bxd_langevin_step` does), or the update moves constrained momenta.

    Args:
        momenta: Momenta [n_atoms, 3].
        forces: Forces [n_atoms, 3].
        masses: Masses [n_atoms].
        system_idx: System index of each atom [n_atoms].
        n_systems: Number of systems.

    Returns:
        Reflected momenta [n_atoms, 3]. A system without force keeps its momenta.
    """
    # Reflection depends only on direction. Normalize before squaring so a
    # weak wall force still reflects in float32 even when its square vanishes.
    peak = forces.new_zeros(n_systems).scatter_reduce_(
        0, system_idx, forces.abs().amax(dim=-1), "amax"
    )
    forces = forces / peak.masked_fill(peak == 0, 1)[system_idx, None]
    inv_mass = 1 / masses.unsqueeze(-1)
    f_dot_v = batched_vdot(forces, momenta * inv_mass, system_idx, n_systems=n_systems)
    f_minv_f = batched_vdot(forces, forces * inv_mass, system_idx, n_systems=n_systems)
    scale = 2 * f_dot_v / f_minv_f.masked_fill(f_minv_f == 0, 1)
    return momenta - scale[system_idx].unsqueeze(-1) * forces


def _restore(mask: torch.Tensor, old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """Take ``old`` where the leading-dim ``mask`` is set, else ``new``."""
    return torch.where(mask.reshape(-1, *[1] * (old.ndim - 1)), old, new)


def _check_trial(state: BoxedMDState, initial: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Check the starting floor and trial energy with one host sync."""
    below = ~(initial.isfinite() & (initial >= state.energy_floor))
    reject = state.energy < state.energy_floor
    bad = ~state.energy.isfinite()
    invalid, nonfinite, rejected = torch.stack(
        [below.any(), bad.any(), reject.any()]
    ).tolist()
    if nonfinite:
        indices = bad.nonzero().flatten().tolist()
        raise ValueError(
            f"system(s) {indices} reached the non-finite energies "
            f"{state.energy[indices].tolist()}"
        )
    if invalid:
        raise ValueError(
            f"system(s) {below.nonzero().flatten().tolist()} start below "
            "their floor or have invalid starting energies or floors"
        )
    return reject, rejected


def _check_bxd(model: ModelInterface, window_steps: int = 1) -> None:
    """A rejected trial cannot change the potential against which floors were set."""
    if type(window_steps) is not int or window_steps < 1:
        raise ValueError(f"{window_steps=} must be >= 1")
    if any(bias.update_interval is not None for bias in model.md_biases):
        raise ValueError("BXDE requires a static potential. Set update_interval=None.")


def bxd_langevin_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg | None = None,
) -> BoxedMDState:
    """Refresh energy and forces, preserving existing momenta and BXDE windows.

    Set ``state.rng`` to seed the Maxwell-Boltzmann draw at ``kT`` for a state
    without momenta. A resumed system must still lie at or above its floor.
    """
    del dt  # supplied by integrate, used only in the step
    _check_bxd(model)
    if isinstance(state, BoxedMDState):
        # Reapplying constraints on resume can change already projected momenta.
        boxed = _update_from_model(state.clone(), model, initial=True)
    else:
        size = (state.n_systems,)
        fields = {
            "energy_floor": state.positions.new_full(size, -torch.inf),
            "window_max": state.positions.new_full(size, -torch.inf),
            "window_len": state.system_idx.new_zeros(size, dtype=torch.long),
            "n_floors": state.system_idx.new_zeros(size, dtype=torch.long),
            "n_rejected": state.system_idx.new_zeros(size, dtype=torch.long),
            "trial_energy": state.positions.new_empty(size),
            "rejected": state.system_idx.new_zeros(size, dtype=torch.bool),
        }
        boxed = _init_md_state(BoxedMDState, state, model, kT, **fields)
        boxed.trial_energy.copy_(boxed.energy.detach())
    _detach_md_state(boxed)
    _check_trial(boxed, boxed.energy)
    return boxed


def bxd_langevin_step(
    state: BoxedMDState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    window_steps: int,
    gamma: PerSystemInverseTimeArg | None = None,
) -> BoxedMDState:
    """Take one BXDE Langevin step for every system.

    Uses the standard NVT Langevin step until a floor is crossed. Floors
    include all biases, so only use static potentials. Depositing new hills
    lifts the floor and can reverse the motion they were meant to drive.
    Each trial evaluates the model once. If any system crosses its floor,
    the extra thermostat step draws noise for the whole batch. Rejections
    can therefore change the random stream of neighboring systems.

    Args:
        state: Current state.
        model: Energy and force model.
        dt: Timestep, scalar or [n_systems].
        kT: Temperature in energy units, scalar or [n_systems].
        window_steps: Accepted steps a window must hold before a step that
            beats its maximum energy places the next floor.
        gamma: Langevin friction, scalar or [n_systems]. Defaults to
            ``1/(100 dt)``.

    Returns:
        BoxedMDState: The state after the step.

    Raises:
        ValueError: If ``window_steps < 1`` or a system's energy is not finite.
    """
    _check_bxd(model, window_steps)
    prev_positions, prev_momenta = state.positions, state.momenta
    prev_forces, prev_energy = state.forces.clone(), state.energy.clone()
    # Calculator output buffers may be reused on the trial step.
    prev_extras = (
        {key: value.clone() for key, value in state.system_extras.items()},
        {key: value.clone() for key, value in state.atom_extras.items()},
    )

    # both Langevin helpers update the state in place and return it
    nvt_langevin_step(state, model, dt=dt, kT=kT, gamma=gamma)
    # The window maximum would otherwise retain an entire graph per step.
    _detach_md_state(state)
    reject, any_reject = _check_trial(state, prev_energy)
    state.trial_energy = state.energy.clone()
    state.rejected = reject
    if any_reject:
        atom_reject = reject[state.system_idx]
        state.positions = _restore(atom_reject, prev_positions, state.positions)
        state.forces = _restore(atom_reject, prev_forces, state.forces)
        state.energy = _restore(reject, prev_energy, state.energy)
        for extras, prev, mask in (
            (state.system_extras, prev_extras[0], reject),
            (state.atom_extras, prev_extras[1], atom_reject),
        ):
            # a key new in this step has no value to restore for the undone
            # systems, so it is dropped until the next model call writes it again
            for key in extras.keys() - prev.keys():
                del extras[key]
            for key, old in prev.items():
                extras[key] = _restore(mask, old, extras[key])
        accepted_momenta = state.momenta
        state.momenta = _restore(atom_reject, prev_momenta, state.momenta)
        # Apply the thermostat before reflecting along the constrained force.
        dt = torch.as_tensor(dt, device=state.device, dtype=state.dtype)
        kT = torch.as_tensor(kT, device=state.device, dtype=state.dtype)
        gamma = torch.as_tensor(
            1 / (100 * dt) if gamma is None else gamma,
            device=state.device,
            dtype=state.dtype,
        )
        _ou_step(state, dt, kT, gamma)
        direction = state.forces.clone() if state.constraints else state.forces
        for constraint in state.constraints:
            constraint.adjust_momenta(state, direction)
        reflected = velocity_inversion(
            state.momenta, direction, state.masses, state.system_idx, state.n_systems
        )
        state.momenta = _restore(atom_reject, reflected, accepted_momenta)

    accepted = ~reject
    state.n_rejected = state.n_rejected + reject
    state.window_len = state.window_len + accepted
    beats = accepted & (state.energy > state.window_max)
    place = beats & (state.window_len > window_steps)
    state.energy_floor = torch.where(place, state.window_max, state.energy_floor)
    state.n_floors = state.n_floors + place
    state.window_len = torch.where(place, 1, state.window_len)  # opens the next window
    state.window_max = torch.where(beats, state.energy, state.window_max)
    return state
