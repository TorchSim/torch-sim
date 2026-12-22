"""Core molecular dynamics state and operations."""

from dataclasses import dataclass, replace
from typing import Annotated, Any, ClassVar

import torch

from torch_sim._duecredit import dcite
from torch_sim.constraints import FixSymmetry
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.quantities import calc_kinetic_energy, calc_kT
from torch_sim.state import DEFERRED, SimState
from torch_sim.typing import PER_SYSTEM, ScopeAnnotation, SystemExtras
from torch_sim.units import MetalUnits, UnitAnnotation


# The metadata is the factor that converts the kwarg to internal units
TemperatureArg = Annotated[float | torch.Tensor, UnitAnnotation(MetalUnits.temperature)]
EnergyArg = Annotated[float | torch.Tensor, UnitAnnotation(MetalUnits.energy)]
TimeArg = Annotated[float | torch.Tensor, UnitAnnotation(MetalUnits.time)]
InverseTimeArg = Annotated[float | torch.Tensor, UnitAnnotation(1 / MetalUnits.time)]
PressureArg = Annotated[float | torch.Tensor, UnitAnnotation(MetalUnits.pressure)]
InversePressureArg = Annotated[
    float | torch.Tensor, UnitAnnotation(1 / MetalUnits.pressure)
]
# a scalar for all systems or one value per system, which ts.integrate hands each batch
PerSystemTimeArg = Annotated[TimeArg, PER_SYSTEM]
PerSystemInverseTimeArg = Annotated[InverseTimeArg, PER_SYSTEM]
PerSystemPressureArg = Annotated[PressureArg, PER_SYSTEM]
PerSystemInversePressureArg = Annotated[InversePressureArg, PER_SYSTEM]
# a scalar pressure or (3, 3) stress, shared or one per system
PerSystemStressArg = Annotated[PressureArg, ScopeAnnotation("per-system", value_ndim=2)]


@dataclass(kw_only=True)
class MDState(SimState):
    """SimState with the momenta, potential energy and forces of an MD simulation.

    Stochastic integrators draw from ``state.rng``, so the random stream advances
    consistently across steps and can be serialised for reproducibility.

    Attributes:
        momenta (torch.Tensor): Particle momenta [n_particles, n_dim]
        energy (torch.Tensor): Potential energy of each system [n_systems]
        forces (torch.Tensor): Forces on particles [n_particles, n_dim]
    """

    momenta: torch.Tensor
    energy: torch.Tensor
    forces: torch.Tensor
    _model_stress: torch.Tensor = DEFERRED
    # Whether the model's forces can change each system's total momentum, which the
    # init functions take from ModelInterface.conserves_momentum. False by default.
    _external_forces: torch.Tensor = DEFERRED

    _atom_attributes: ClassVar[set[str]] = {"momenta", "forces"}
    _system_attributes: ClassVar[set[str]] = {
        "energy",
        "_model_stress",
        "_external_forces",
    }
    # Whether the integrator conserves each system's total momentum if the forces do, so
    # its momenta start without center-of-mass motion and temperatures skip those DOF
    # (see ``sample_momenta`` and ``conserved_com_dof``). False for Langevin, whose noise
    # thermalizes the center-of-mass motion.
    momentum_conserving: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Validate the state, taking unset forces to conserve momentum."""
        super().__post_init__()
        if self._external_forces is None:
            self._external_forces = torch.zeros(
                self.n_systems, dtype=torch.bool, device=self.device
            )

    def store_model_extras(self, model_output: dict[str, torch.Tensor]) -> None:
        """Retain stress for reporting when the integrator does not store it."""
        super().store_model_extras(model_output)
        # A state continued from NVT may have a cached stress even after a switch
        # to NPT, or to a model which no longer computes stress.
        self._model_stress = (
            DEFERRED
            if "stress" in self.__dataclass_fields__
            else model_output.get("stress", DEFERRED)
        )

    @property
    def velocities(self) -> torch.Tensor:
        """Velocities from momenta and masses with shape [n_particles, n_dimensions]."""
        return self.momenta / self.masses.unsqueeze(-1)

    def get_number_of_degrees_of_freedom(self) -> torch.Tensor:
        """Degrees of freedom per system, minus the COM DOF if momentum is conserved."""
        if self.momentum_conserving:
            return thermostat_dof(self, external_forces=self._external_forces)
        return super().get_number_of_degrees_of_freedom()

    def set_constrained_momenta(self, new_momenta: torch.Tensor) -> None:
        """Set new momenta, applying any constraints as needed."""
        for constraint in self.constraints:
            constraint.adjust_momenta(self, new_momenta)
        self.momenta = new_momenta

    def calc_temperature(
        self, units: MetalUnits = MetalUnits.temperature
    ) -> torch.Tensor:
        """Temperature per system in ``units`` from the momenta and masses."""
        return self.calc_kT() / units.temperature

    def calc_kT(self) -> torch.Tensor:  # noqa: N802
        """Thermal energy per system in energy units from the momenta and masses."""
        return calc_kT(
            masses=self.masses,
            momenta=self.momenta,
            system_idx=self.system_idx,
            dof_per_system=self.get_number_of_degrees_of_freedom(),
            n_systems=self.n_systems,
        )


def initialize_momenta(
    positions: torch.Tensor,
    masses: torch.Tensor,
    system_idx: torch.Tensor,
    kT: torch.Tensor,
    generator: torch.Generator | None = None,
    remove_com: torch.Tensor | None = None,
) -> torch.Tensor:
    """Initialize particle momenta based on temperature.

    Generates random momenta for particles following the Maxwell-Boltzmann
    distribution at the specified temperature. The center of mass motion
    is removed to prevent system drift, by default in every system with more
    than one atom.

    Args:
        positions (torch.Tensor): Particle positions [n_particles, n_dim]
        masses (torch.Tensor): Particle masses [n_particles]
        system_idx (torch.Tensor): System indices [n_particles]
        kT (torch.Tensor): Temperature in energy units [n_systems]
        generator: Optional ``torch.Generator`` for reproducibility.
        remove_com (torch.Tensor | None): Per-system bool mask of systems whose
            center-of-mass momentum is removed [n_systems]

    Returns:
        torch.Tensor: Initialized momenta [n_particles, n_dim]
    """
    if kT.ndim > 0:
        kT = kT[system_idx]
    momenta = torch.randn(
        positions.shape,
        device=positions.device,
        dtype=positions.dtype,
        generator=generator,
    ) * torch.sqrt(masses * kT).unsqueeze(-1)

    if remove_com is None:
        remove_com = torch.bincount(system_idx) > 1
    return remove_com_momentum(momenta, masses, system_idx, remove_com)


def remove_com_momentum(
    momenta: torch.Tensor,
    masses: torch.Tensor,
    system_idx: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Return momenta without the center-of-mass motion of the systems in ``mask``."""
    n_systems = mask.shape[0]
    total = _sum_per_system(momenta, system_idx, n_systems)
    system_mass = _sum_per_system(masses, system_idx, n_systems)
    com_velocity = torch.where(mask[:, None], total / system_mass[:, None], 0)
    return momenta - masses[:, None] * com_velocity[system_idx]


def sample_momenta(
    state: SimState,
    kT: torch.Tensor,
    state_cls: type[MDState],
    momenta: torch.Tensor | None = None,
    *,
    external_forces: bool = False,
) -> torch.Tensor:
    """Initial momenta of a ``state_cls`` state built from ``state``.

    Takes ``momenta``, else ``state.momenta`` (e.g. from a previous run), else samples
    them at ``kT`` from ``state.rng``. If ``state_cls`` conserves momentum, the
    center-of-mass momentum is removed in systems that conserve it (see
    ``conserved_com_dof``), so their temperature's 3N - 3 DOF carry all the kinetic
    energy, also when continuing from Langevin, which thermalizes it. The momenta
    then go through the state's constraints like any momentum update, so e.g. atoms
    fixed by ``FixAtoms`` start at rest while the mobile atoms keep their full
    Maxwell-Boltzmann sample.
    """
    # the base count, as states that override it subtract the conserved DOF
    dof = SimState.get_number_of_degrees_of_freedom(state)
    conserved = conserved_com_dof(state, dof, external_forces=external_forces) > 0
    remove_com = conserved & state_cls.momentum_conserving
    if momenta is None:
        momenta = getattr(state, "momenta", None)
    if momenta is None:
        momenta = initialize_momenta(
            state.positions, state.masses, state.system_idx, kT, state.rng, remove_com
        )
    else:
        momenta = remove_com_momentum(momenta, state.masses, state.system_idx, remove_com)
    for constraint in state.constraints:
        constraint.adjust_momenta(state, momenta)
    return momenta


def conserved_com_dof(
    state: SimState, dof: torch.Tensor, *, external_forces: torch.Tensor | bool
) -> torch.Tensor:
    """Center-of-mass DOF per system that momentum-conserving integrators leave at rest.

    Usually 3. ``FixSymmetry`` leaves only the directions that all operations of the
    crystal keep, as symmetric forces add up to zero along the others. None are conserved
    where another constraint removes DOF: ``FixCom`` removes these itself, and fixed atoms
    pin the frame. The same goes for external forces, and for systems that can only move
    as a whole, such as single atoms.

    Args:
        state: Systems to count for
        dof: DOF per system that the constraints leave
        external_forces: Whether the forces on a system may not add up to zero, shared or
            per system (see ``ModelInterface.conserves_momentum``)
    """
    com_dof = torch.full_like(dof, 3)
    for constraint in state.constraints:
        if isinstance(constraint, FixSymmetry):
            com_dof = torch.minimum(com_dof, constraint.com_dof(state))
        else:
            com_dof = torch.where(constraint.get_removed_dof(state) > 0, 0, com_dof)
    com_dof = com_dof * ~torch.as_tensor(external_forces, device=dof.device)
    return torch.where(dof > com_dof, com_dof, 0)


def thermostat_dof(
    state: SimState, *, external_forces: torch.Tensor | bool
) -> torch.Tensor:
    """DOF per system that a momentum-conserving thermostat controls."""
    dof = SimState.get_number_of_degrees_of_freedom(state)
    return dof - conserved_com_dof(state, dof, external_forces=external_forces)


def _randn_for_state(
    state: SimState, shape: torch.Size | tuple[int, ...]
) -> torch.Tensor:
    """Sample standard normal noise on the state's device/dtype using state RNG."""
    return torch.randn(shape, device=state.device, dtype=state.dtype, generator=state.rng)


def _kinetic_energy(state: SimState, momenta: torch.Tensor | None = None) -> torch.Tensor:
    """Kinetic energy per system of ``momenta``, by default ``state.momenta``."""
    return calc_kinetic_energy(
        masses=state.masses,
        momenta=state.momenta if momenta is None else momenta,
        system_idx=state.system_idx,
        n_systems=state.n_systems,
    )


def _per_atom(values: torch.Tensor, state: SimState) -> torch.Tensor:
    """Map per-system values to atoms, leaving shared ones (scalar or [1]) as they are."""
    if values.ndim == 0 or values.shape == (1,):
        return values.reshape(())
    return values[state.system_idx]


def _store_initial_extras(state: MDState, output: dict[str, torch.Tensor]) -> None:
    """Drop stale built-in bias data when switching models between runs."""
    for key in (
        SystemExtras.RMSD_BIAS_ENERGY,
        SystemExtras.RMSD_BIAS_N_REFS,
        SystemExtras.RMSD_BIAS_DEPOSITED,
        SystemExtras.LOG_FERMI_WALL_ENERGY,
        SystemExtras.LOXODYNAMICS_CV,
        SystemExtras.LOXODYNAMICS_WALL_ENERGY,
    ):
        state.system_extras.pop(key, None)
    state.store_model_extras(output)


def _md_output(
    state: SimState, model: ModelInterface, *, initial: bool
) -> dict[str, torch.Tensor]:
    """Advance MD history once per step, seeding missing biases on init or resume."""
    if not (biases := model.md_biases):
        return model(state)
    # Appending a reference replaces the history tensor. A shallow snapshot
    # therefore suffices to roll back a failed force evaluation.
    snapshots = [(bias, bias.get_extra_state()) for bias in biases]
    try:
        updates = [bias.advance(state, initial=initial) for bias in biases]
        output = model(state)
        for diagnostics in updates:
            if overlap := output.keys() & diagnostics.keys():
                raise ValueError(  # noqa: TRY301
                    f"Duplicate bias diagnostics {sorted(overlap)}. "
                    "Use distinct energy_label values."
                )
            output.update(diagnostics)
    except Exception:
        for bias, snapshot in snapshots:
            bias.set_extra_state(snapshot)
        raise
    return output


def _check_stress(state_cls: type[MDState], model: ModelInterface) -> None:
    """Fail before opening trajectories or seeding a bias without a virial."""
    if "stress" in state_cls.__dataclass_fields__ and not model.compute_stress:
        raise ValueError(f"{state_cls.__name__} requires a model that computes stress")


def _init_md_state[T: MDState](
    state_cls: type[T],
    state: SimState,
    model: ModelInterface,
    kT: EnergyArg,
    *,
    momenta: torch.Tensor | None = None,
    **fields: Any,
) -> T:
    """Build a ``state_cls`` from ``state`` with the model's output and momenta at kT.

    The model's stress is stored too if ``state_cls`` has a ``stress`` field.
    """
    _check_stress(state_cls, model)
    model_output = _md_output(state, model, initial=True)
    if "stress" in state_cls.__dataclass_fields__:
        fields["stress"] = model_output["stress"]
    kT = torch.as_tensor(kT, device=state.device, dtype=state.dtype)
    external_forces = not model.conserves_momentum
    md_state = state_cls.from_state(
        state,
        momenta=sample_momenta(
            state, kT, state_cls, momenta, external_forces=external_forces
        ),
        _external_forces=torch.full(
            (state.n_systems,), external_forces, device=state.device
        ),
        energy=model_output["energy"],
        forces=model_output["forces"],
        **fields,
    )
    _store_initial_extras(md_state, model_output)
    return md_state


def _update_from_model[T: MDState](
    state: T, model: ModelInterface, *, initial: bool = False
) -> T:
    """Evaluate ``model`` and store its energy, forces, stress (if any) and extras."""
    model_output = _md_output(state, model, initial=initial)
    state.energy = model_output["energy"]
    state.forces = model_output["forces"]
    if "stress" in state.__dataclass_fields__:
        state.stress = model_output["stress"]
    if initial:
        _store_initial_extras(state, model_output)
        _recount_dof(state, model)
    else:
        state.store_model_extras(model_output)
    return state


def _recount_dof(state: MDState, model: ModelInterface) -> None:
    """Follow a change of the model or the constraints since the state's last run.

    Leaves the state exactly as it is if there was none.
    """
    external_forces = torch.full_like(
        state._external_forces,  # noqa: SLF001
        not model.conserves_momentum,
    )
    if not torch.equal(external_forces, state._external_forces):  # noqa: SLF001
        state._external_forces = external_forces  # noqa: SLF001
        if state.momentum_conserving:  # no DOF for a center of mass that nothing moves
            dof = SimState.get_number_of_degrees_of_freedom(state)
            com_dof = conserved_com_dof(state, dof, external_forces=external_forces)
            state.momenta = remove_com_momentum(
                state.momenta, state.masses, state.system_idx, com_dof > 0
            )
    for name in {"chain", "thermostat"} & state.__dataclass_fields__.keys():
        dof = state.get_number_of_degrees_of_freedom().to(state.dtype)
        setattr(state, name, replace(getattr(state, name), degrees_of_freedom=dof))


def momentum_step[T: MDState](state: T, dt: TimeArg) -> T:
    """Velocity Verlet momentum update p += F·dt.

    Args:
        state: Current state with forces and momenta
        dt: Integration timestep, scalar or [n_systems]

    Returns:
        MDState: State with updated momenta
    """
    dt = torch.as_tensor(dt, device=state.device, dtype=state.dtype)
    dt_atoms = _per_atom(dt, state).unsqueeze(-1)
    state.set_constrained_momenta(state.momenta + state.forces * dt_atoms)
    return state


def position_step[T: MDState](state: T, dt: TimeArg) -> T:
    """Velocity Verlet position update r += v·dt.

    Args:
        state: Current state with positions and velocities
        dt: Integration timestep, scalar or [n_systems]

    Returns:
        MDState: State with updated positions
    """
    dt = torch.as_tensor(dt, device=state.device, dtype=state.dtype)
    dt_atoms = _per_atom(dt, state).unsqueeze(-1)
    state.set_constrained_positions(state.positions + state.velocities * dt_atoms)
    return state


def velocity_verlet_step[T: MDState](state: T, dt: TimeArg, model: ModelInterface) -> T:
    """One time-reversible, symplectic velocity Verlet step.

    Half momentum update, full position update, force update, half momentum update.

    Args:
        state: Current state with positions, momenta and forces
        dt: Integration timestep, scalar or [n_systems]
        model: Model that computes energies and forces

    Returns:
        MDState: Updated state with new positions, momenta, forces and energy
    """
    dt = torch.as_tensor(dt, device=state.device, dtype=state.dtype)
    state = momentum_step(state, dt / 2)
    state = position_step(state, dt)
    return momentum_step(_update_from_model(state, model), dt / 2)


@dataclass
class NoseHooverChain:
    """State information for a Nose-Hoover chain thermostat.

    The Nose-Hoover chain is a deterministic thermostat that maintains constant
    temperature by coupling the system to a chain of thermostats. Each thermostat
    in the chain has its own positions, momenta, and masses.

    Attributes:
        positions: Positions of the chain thermostats. Shape: [n_systems, chain_length]
        momenta: Momenta of the chain thermostats. Shape: [n_systems, chain_length]
        masses: Masses of the chain thermostats. Shape: [n_systems, chain_length]
        tau: Thermostat relaxation time. Longer values give better stability
            but worse temperature control. Shape: [n_systems]
        degrees_of_freedom: Number of degrees of freedom per system. Shape: [n_systems]

    With several chains per system, all shapes start with [n_systems, n_chains].
    """

    positions: torch.Tensor
    momenta: torch.Tensor
    masses: torch.Tensor
    tau: torch.Tensor
    degrees_of_freedom: torch.Tensor


def _chain_energy(
    chain: NoseHooverChain, kT: torch.Tensor, dof: torch.Tensor | int
) -> torch.Tensor:
    """Energy of a Nose-Hoover chain, whose first link couples to ``dof`` DOF."""
    energy = torch.square(chain.momenta[..., 0]) / (2 * chain.masses[..., 0])
    energy += dof * kT * chain.positions[..., 0]
    for idx in range(1, chain.positions.shape[-1]):
        kinetic = torch.square(chain.momenta[..., idx]) / (2 * chain.masses[..., idx])
        energy += kinetic + kT * chain.positions[..., idx]
    return energy


#: Suzuki-Yoshida composition weights for higher-order symplectic integrators.
#:
#: These coefficients are used to construct high-order operator-splitting
#: schemes (Suzuki-Yoshida compositions) in molecular dynamics and Hamiltonian
#: simulations.
#:
#: The coefficients define how lower-order symplectic integrators (e.g., leapfrog)
#: can be recursively composed to achieve higher-order accuracy while preserving
#: symplectic structure.
#:
#: References:
#:     - M. Suzuki, *General Decomposition Theory of Ordered Exponentials*,
#:       Proc. Japan Acad. 69, 161 (1993).
#:     - H. Yoshida, *Construction of higher order symplectic integrators*,
#:       Phys. Lett. A 150, 262-268 (1990).
#:     - M. Tuckerman, *Statistical Mechanics: Theory and Molecular Simulation*,
#:       Oxford University Press (2010). Section 4.11
#:
#: :type: dict[int, tuple[float, ...]]
SUZUKI_YOSHIDA_WEIGHTS = {  # Python floats: float32 tensors lost 1e-7 of each substep
    1: (1.0,),
    3: (1.3512071919596578, -1.7024143839193153, 1.3512071919596578),
    5: (
        0.4144907717943757,
        0.4144907717943757,
        -0.6579630871775028,
        0.4144907717943757,
        0.4144907717943757,
    ),
    7: (
        0.784513610477560,
        0.235573213359357,
        -1.17767998417887,
        1.31518632068391,
        -1.17767998417887,
        0.235573213359357,
        0.784513610477560,
    ),
}


def nose_hoover_chain_update_masses(
    chain: NoseHooverChain, kT: torch.Tensor | float
) -> NoseHooverChain:
    """Return the chain with masses Q_j = kT·tau² for a (new) target kT.

    Q_1 is also scaled by the degrees of freedom of the coupled system.
    """
    kT = torch.as_tensor(kT, device=chain.tau.device, dtype=chain.tau.dtype)
    Q = (kT * torch.square(chain.tau)).unsqueeze(-1).expand_as(chain.positions).clone()
    Q[..., 0] *= chain.degrees_of_freedom
    return replace(chain, masses=Q)


def nose_hoover_chain_init(
    degrees_of_freedom: torch.Tensor,
    kT: torch.Tensor,
    tau: torch.Tensor,
    chain_length: int,
) -> NoseHooverChain:
    """Initialize a chain at rest for per-system DOF, kT and tau.

    Args:
        degrees_of_freedom: DOF each chain couples to, [n_systems] or
            [n_systems, n_chains]
        kT: Target temperature, broadcast to ``degrees_of_freedom``
        tau: Temperature equilibration timescale, broadcast like ``kT``. Larger
            values give better stability but slower equilibration
        chain_length: Number of thermostats in the chain
    """
    dtype = kT.dtype
    shape = degrees_of_freedom.shape  # [n_systems], or [n_systems, n_chains]
    xi = torch.zeros((*shape, chain_length), device=kT.device, dtype=dtype)
    tau = torch.as_tensor(tau, device=xi.device, dtype=dtype).expand(shape).clone()
    dof = degrees_of_freedom.to(dtype)
    chain = NoseHooverChain(xi, torch.zeros_like(xi), torch.ones_like(xi), tau, dof)
    return nose_hoover_chain_update_masses(chain, kT)


def _continue_chain(chain: NoseHooverChain, previous: NoseHooverChain) -> NoseHooverChain:
    """``chain`` moving on from the positions and momenta of ``previous``.

    Its kT, tau and DOF stay those of ``chain``, i.e. of the run that starts now. A
    chain of another length cannot be continued and starts at rest.
    """
    if previous.positions.shape != chain.positions.shape:
        return chain
    return replace(
        chain, positions=previous.positions.clone(), momenta=previous.momenta.clone()
    )


def _nose_hoover_chain_substep(
    delta: torch.Tensor,
    KE: torch.Tensor,
    chain: NoseHooverChain,
    kT: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, NoseHooverChain]:
    """Update the chain over ``delta``: the factor on its momenta, their KE, the chain."""
    xi, Q, DOF = chain.positions, chain.masses, chain.degrees_of_freedom
    p_xi = chain.momenta.clone()

    delta_2 = delta / 2.0
    delta_4 = delta_2 / 2.0
    delta_8 = delta_4 / 2.0

    M = xi.shape[-1] - 1

    # Update chain momenta backwards
    if M > 0:
        G = torch.square(p_xi[..., M - 1]) / Q[..., M - 1] - kT
        p_xi[..., M] += delta_4 * G

    for m in range(M - 1, 0, -1):
        G = torch.square(p_xi[..., m - 1]) / Q[..., m - 1] - kT
        scale = torch.exp(-delta_8 * p_xi[..., m + 1] / Q[..., m + 1])
        p_xi[..., m] = scale * (scale * p_xi[..., m] + delta_4 * G)

    # Update system coupling
    G = 2.0 * KE - DOF * kT
    scale = torch.exp(-delta_8 * p_xi[..., 1] / Q[..., 1]) if M > 0 else 1.0
    p_xi[..., 0] = scale * (scale * p_xi[..., 0] + delta_4 * G)

    # Rescale system momenta
    momenta_scale = torch.exp(-delta_2 * p_xi[..., 0] / Q[..., 0])
    KE = KE * torch.square(momenta_scale)

    # Update positions
    xi = xi + delta_2.unsqueeze(-1) * p_xi / Q

    # Update chain momenta forwards
    G = 2.0 * KE - DOF * kT
    for m in range(M):
        scale = torch.exp(-delta_8 * p_xi[..., m + 1] / Q[..., m + 1])
        p_xi[..., m] = scale * (scale * p_xi[..., m] + delta_4 * G)
        G = torch.square(p_xi[..., m]) / Q[..., m] - kT
    p_xi[..., M] += delta_4 * G

    return momenta_scale, KE, replace(chain, positions=xi, momenta=p_xi)


@dcite("10.1063/1.463940")
@dcite("10.2183/pjab.69.161")
@dcite("10.1016/0375-9601(90)90092-3")
def nose_hoover_chain_half_step(
    kinetic_energy: torch.Tensor,
    chain: NoseHooverChain,
    kT: torch.Tensor,
    dt: torch.Tensor,
    *,
    chain_steps: int,
    sy_steps: int,
) -> tuple[torch.Tensor, NoseHooverChain]:
    """Evolve a Nose-Hoover chain over dt/2 and get the factor to scale its momenta by.

    Implements the direct translation method of Martyna et al. with a multi-timestep
    Suzuki-Yoshida (SY) splitting: the chain evolution is split into ``chain_steps``
    substeps, each split into ``sy_steps`` SY steps of length δi = Δt·wi/nc with SY
    weights wi.

    Args:
        kinetic_energy: Current kinetic energy of the momenta coupled to each chain
            [n_systems], or [n_systems, n_chains] for several chains per system
        chain: Chain state with [n_systems, chain_length] variables, or
            [n_systems, n_chains, chain_length]
        kT: Target temperature, broadcast to the shape of ``kinetic_energy``
        dt: Timestep of the enclosing integration step, broadcast like ``kT``
        chain_steps: Number of outer substeps for chain integration
        sy_steps: Number of Suzuki-Yoshida steps (1, 3, 5, or 7)

    Returns:
        The factor to multiply the momenta of each chain by, shaped like
        ``kinetic_energy``, and the updated chain

    Raises:
        ValueError: If ``chain_steps < 1`` or ``sy_steps`` is not 1, 3, 5 or 7

    References:
        Martyna et al. "Nose-Hoover chains: the canonical ensemble via continuous
        dynamics", J. Chem. Phys. 97, 2635 (1992)
    """
    if chain_steps < 1 or sy_steps not in SUZUKI_YOSHIDA_WEIGHTS:
        raise ValueError(
            f"Need chain_steps >= 1 and sy_steps in {set(SUZUKI_YOSHIDA_WEIGHTS)}, got "
            f"{chain_steps=}, {sy_steps=}"
        )
    delta = dt.expand(chain.positions.shape[:-1]) / chain_steps
    weights = SUZUKI_YOSHIDA_WEIGHTS[sy_steps]
    momenta_scale = torch.ones_like(chain.tau)
    for step in range(chain_steps * sy_steps):
        scale, kinetic_energy, chain = _nose_hoover_chain_substep(
            delta * weights[step % sy_steps], kinetic_energy, chain, kT
        )
        momenta_scale = momenta_scale * scale
    return momenta_scale, chain
