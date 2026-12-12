"""Boxed molecular dynamics in energy space (BXDE) as a Langevin integrator.

BXDE (Shannon et al., 10.1021/acs.jctc.8b00515) drives a system into
high-energy regions by ratcheting up a reflective lower bound on its potential
energy. :func:`bxd_langevin_step` runs one BAOAB Langevin step per system and
then, per system:

1. Tracks the window's maximum potential energy over accepted steps.
2. Once ``window_steps`` steps of the window are accepted (BXDE's ``i_samp``),
   the next step that beats that maximum places a new lower boundary (the
   *floor*) at it and opens a new window.
3. Undoes a step that would drop the energy below the floor: positions,
   forces, energy and model extras return to their values before the step,
   the restored momenta get a Langevin O-step (friction and noise, as in the
   middle of BAOAB) and then their component along the energy gradient is
   reversed. An energy equal to the floor is allowed.

The O-step on undone steps keeps the thermostat acting on a system pinned at
its floor. Without it, the restored momenta are rethermalized only through the
noise of further rejected trial steps: on stiff potentials, once the velocity
component along the gradient drops below the force's half-kick, both the
reflected and the unreflected momenta cross the floor again and a system can
stay frozen for thousands of steps.

As in the reference implementation (ChemDyME's BXD integrators), every undone
step reverses that component, also when the previous reversal already pointed
it uphill and the force or the noise carried the system across again.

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
    )
"""

from dataclasses import dataclass

import torch

from torch_sim.integrators.md import EnergyArg, InverseTimeArg, MDState, TimeArg
from torch_sim.integrators.nvt import _ou_step, nvt_langevin_init, nvt_langevin_step
from torch_sim.math import batched_vdot
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState


_BXD_FIELDS = ("energy_floor", "window_max", "window_len", "n_floors", "n_rejected")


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
    """

    energy_floor: torch.Tensor
    window_max: torch.Tensor
    window_len: torch.Tensor
    n_floors: torch.Tensor
    n_rejected: torch.Tensor

    _system_attributes = MDState._system_attributes | set(_BXD_FIELDS)  # noqa: SLF001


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
    inv_mass = 1 / masses.unsqueeze(-1)
    f_dot_v = batched_vdot(forces, momenta * inv_mass, system_idx, n_systems=n_systems)
    f_minv_f = batched_vdot(forces, forces * inv_mass, system_idx, n_systems=n_systems)
    scale = 2 * f_dot_v / f_minv_f.masked_fill(f_minv_f == 0, 1)
    return momenta - scale[system_idx].unsqueeze(-1) * forces


def _restore(mask: torch.Tensor, old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """Take ``old`` where the leading-dim ``mask`` is set, else ``new``."""
    return torch.where(mask.reshape(-1, *[1] * (old.ndim - 1)), old, new)


def _raise_nonfinite_energy(energy: torch.Tensor) -> None:
    """Identify invalid systems on initialization or after a trial step."""
    bad = torch.nonzero(~torch.isfinite(energy)).flatten().tolist()
    raise ValueError(
        f"system(s) {bad} reached the non-finite energies {energy[bad].tolist()}"
    )


def _raise_below_floor(below: torch.Tensor) -> None:
    """Identify invalid initial states, including after a model refresh."""
    raise ValueError(
        f"system(s) {torch.nonzero(below).flatten().tolist()} start below "
        "their energy floor. Was the model changed?"
    )


def bxd_langevin_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg | None = None,
) -> BoxedMDState:
    """Initialize a BXDE Langevin state.

    Like :func:`~torch_sim.integrators.nvt.nvt_langevin_init`: energy and
    forces come from ``model``, an :class:`MDState` keeps its momenta and other
    states get Maxwell-Boltzmann ones. A :class:`BoxedMDState` also keeps its
    boundaries and windows, so integrating it again continues its run; other
    states start without a boundary.

    To seed the RNG set ``state.rng = seed`` before calling.

    Args:
        state: State to initialize.
        model: Energy and force model.
        dt: Runner timestep. Only the step function uses it.
        kT: Temperature in energy units for the initial momenta, scalar or
            [n_systems].

    Returns:
        BoxedMDState: The initialized state.

    Raises:
        ValueError: If a continued system's energy is below its floor, e.g.
            because the model changed.
    """
    del dt  # supplied by integrate, the thermostat does not use it at init
    md_state = nvt_langevin_init(state, model, kT=kT)
    if not md_state.energy.isfinite().all():
        _raise_nonfinite_energy(md_state.energy)
    if isinstance(state, BoxedMDState):
        fields = {name: getattr(state, name).clone() for name in _BXD_FIELDS}
        if (below := md_state.energy < fields["energy_floor"]).any():
            _raise_below_floor(below)
    else:
        no_floor = torch.full_like(md_state.energy, -torch.inf)
        counts = torch.zeros_like(md_state.energy, dtype=torch.long)
        fields = {
            "energy_floor": no_floor,
            "window_max": no_floor.clone(),
            "window_len": counts,
            "n_floors": counts.clone(),
            "n_rejected": counts.clone(),
        }
    return BoxedMDState.from_state(md_state, **fields)


def bxd_langevin_step(
    state: BoxedMDState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    window_steps: int,
    gamma: InverseTimeArg | None = None,
) -> BoxedMDState:
    """Take one BXDE Langevin step for every system.

    Without a floor this is exactly
    :func:`~torch_sim.integrators.nvt.nvt_langevin_step`. Floors bound the
    model's total energy, bias included, so combine BXDE only with static biases
    such as :class:`~torch_sim.enhanced_sampling.metadynamics.LogFermiWallModel`:
    each deposit of a history-dependent bias such as
    :class:`~torch_sim.enhanced_sampling.metadynamics.RMSDBiasModel` lifts the
    energy, which ratchets the floors up and then undoes the very descents the
    bias drives. Every step calls ``model`` once, undone steps included. A step
    that undoes any system draws extra O-step noise from ``state.rng`` for every
    atom, so a system's later noise depends on its batch-mates' undone steps.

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
    if window_steps < 1:
        raise ValueError(f"{window_steps=} must be >= 1")
    device, dtype = model.device, model.dtype
    dt = torch.as_tensor(dt, device=device, dtype=dtype)
    kT = torch.as_tensor(kT, device=device, dtype=dtype)
    # resolved here, as nvt_langevin_step does, so undone steps use the same gamma
    gamma = torch.as_tensor(
        1 / (100 * dt) if gamma is None else gamma, device=device, dtype=dtype
    )
    prev_positions, prev_momenta = state.positions, state.momenta
    prev_forces, prev_energy = state.forces.clone(), state.energy.clone()
    # Calculator output buffers may be reused on the trial step.
    prev_extras = (
        {key: value.clone() for key, value in state.system_extras.items()},
        {key: value.clone() for key, value in state.atom_extras.items()},
    )

    # both Langevin helpers update the state in place and return it
    nvt_langevin_step(state, model, dt=dt, kT=kT, gamma=gamma)
    reject = state.energy < state.energy_floor
    # One host sync per step covers validation and rejection.
    # A runner can refresh the model on an existing state without reinitializing.
    below = prev_energy < state.energy_floor
    non_finite, any_reject, invalid_start = torch.stack(
        [~torch.isfinite(state.energy).all(), reject.any(), below.any()]
    ).tolist()
    if invalid_start:
        _raise_below_floor(below)
    if non_finite:
        _raise_nonfinite_energy(state.energy)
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
        # keep the thermostat on the restored momenta (noise is drawn for every
        # atom but used only for the undone systems), then reflect them along
        # the restored forces projected like a momentum onto the constraints
        # (e.g. zero on fixed atoms), so they stay constrained and F.v flips at
        # constant kinetic energy
        _ou_step(state, dt, kT, gamma)
        direction = state.forces.clone()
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
