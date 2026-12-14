"""Implementations of NPT integrators."""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import ClassVar

import torch

import torch_sim as ts
import torch_sim.math as tsm
from torch_sim._duecredit import dcite
from torch_sim.integrators.md import (
    EnergyArg,
    InverseTimeArg,
    MDState,
    NoseHooverChain,
    PerSystemInversePressureArg,
    PerSystemInverseTimeArg,
    PerSystemPressureArg,
    PerSystemPressureVectorArg,
    PerSystemStressArg,
    PerSystemTimeArg,
    PressureArg,
    TimeArg,
    _chain_energy,
    _continue_chain,
    _init_md_state,
    _kinetic_energy,
    _per_atom,
    _randn_for_state,
    _update_from_model,
    momentum_conserving_dof,
    momentum_step,
    nose_hoover_chain_half_step,
    nose_hoover_chain_init,
    nose_hoover_chain_update_masses,
)
from torch_sim.integrators.nvt import _vrescale_update
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState
from torch_sim.typing import PerAtomArg
from torch_sim.units import MetalUnits


def _system_tensor(
    name: str, value: float | torch.Tensor, state: SimState
) -> torch.Tensor:
    """Convert a shared (scalar or [1]) or per-system parameter to shape [n_systems]."""
    tensor = torch.as_tensor(value, device=state.device, dtype=state.dtype)
    _check_system_shape(name, tensor, state.n_systems)
    return tensor.reshape(-1).expand(state.n_systems).clone()


def _check_system_shape(
    name: str, value: torch.Tensor, n_systems: int, value_ndim: int = 0
) -> None:
    """Check the shape of a shared or per-system setting before any write.

    One system's value has ``value_ndim`` dims of size 3: a scalar, an (x, y, z)
    pressure or a stress.
    """
    shapes = {()}
    # A vector always means (x, y, z) for anisotropic Langevin, even with 3 systems.
    if value_ndim != 1:
        shapes.update({(1,), (n_systems,)})
    if value_ndim:
        axes = (3,) * value_ndim
        shapes.update({axes, (1, *axes), (n_systems, *axes)})
    if value.shape not in shapes:
        raise ValueError(
            f"{name} must have one of the shapes {sorted(shapes)}, "
            f"got {tuple(value.shape)}"
        )


def _warn_if_constrained(state: SimState, integrator_name: str) -> None:
    """Warn about constraints in NPT, from public inits so ts.integrate's caller shows."""
    if state.constraints:
        msg = (
            "Constraints are present in the system. Make sure they are compatible "
            f"with {integrator_name} dynamics. We recommend not using constraints "
            "with NPT dynamics for now."
        )
        warnings.warn(msg, UserWarning, stacklevel=4)


@dataclass(kw_only=True)
class NPTState(MDState):
    """State information for an NPT system.

    Extends MDState with the stress tensor needed for constant-pressure simulations.
    Integrator-specific NPT states inherit from this class and add their own
    auxiliary variables.

    Attributes:
        stress (torch.Tensor): Stress tensor [n_systems, n_dim, n_dim]
    """

    stress: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {"stress"}


@dataclass(kw_only=True)
class _NPTLangevinState(NPTState):
    """Shared state of the GJF Langevin barostats, whose cell DOF are log strains.

    Attributes:
        reference_cell (torch.Tensor): Original cell [n_systems, d, d]
        cell_positions (torch.Tensor): Strain, [n_systems] (isotropic) or
            [n_systems, 3] (anisotropic)
        cell_velocities (torch.Tensor): Strain rate, same shape as cell_positions
        cell_masses (torch.Tensor): Mass of the strain DOF [n_systems]
        alpha (torch.Tensor): Particle friction [n_systems]
        cell_alpha (torch.Tensor): Cell friction [n_systems]
        b_tau (torch.Tensor): Barostat time constant [n_systems]
    """

    alpha: torch.Tensor
    cell_alpha: torch.Tensor
    b_tau: torch.Tensor

    reference_cell: torch.Tensor
    cell_positions: torch.Tensor
    cell_velocities: torch.Tensor
    cell_masses: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {
        "cell_positions",
        "cell_velocities",
        "cell_masses",
        "reference_cell",
        "alpha",
        "cell_alpha",
        "b_tau",
    }


@dataclass(kw_only=True)
class NPTLangevinAnisotropicState(_NPTLangevinState):
    """State for NPT Langevin dynamics with independent per-dimension cell lengths.

    Each spatial dimension has its own logarithmic strain coordinate
    εi = ln(Li/Li0) in ``cell_positions`` [n_systems, 3], driven by the corresponding
    diagonal pressure component P_ii. This is analogous to LAMMPS
    ``fix press/langevin`` with ``couple none``. With three identical target
    pressures the sum of forces equals the isotropic strain force, so the isotropic
    limit is recovered.
    """

    @property
    def current_cell(self) -> torch.Tensor:
        """Compute cell from per-dimension strain: cell[i,:] = exp(εi) · ref[i,:]."""
        return torch.exp(self.cell_positions).unsqueeze(-1) * self.reference_cell


@dataclass(kw_only=True)
class NPTLangevinIsotropicState(_NPTLangevinState):
    """State for NPT Langevin dynamics using a logarithmic strain coordinate.

    The cell degree of freedom is the isotropic logarithmic strain
    ε = (1/d)·ln(V/V₀) in ``cell_positions`` [n_systems], which is dimensionless.
    This guarantees V > 0 and gives the conjugate force F_ε = d·V·(P_avg - P_ext) in
    energy units, providing numerically well-scaled dynamics.
    """

    @property
    def current_cell(self) -> torch.Tensor:
        """Compute cell from strain: cell = exp(ε) · reference_cell."""
        return torch.exp(self.cell_positions)[:, None, None] * self.reference_cell

    @property
    def volume(self) -> torch.Tensor:
        """Current volume V = V₀ · exp(d·ε)."""
        dim = self.positions.shape[1]
        V_0 = ts.quantities.cell_volume(self.reference_cell)
        return V_0 * torch.exp(dim * self.cell_positions)


def _like_strain(values: torch.Tensor, state: _NPTLangevinState) -> torch.Tensor:
    """Reshape scalar or per-system values to broadcast against the strain."""
    if values.ndim == 0:
        return values
    return values.reshape(-1, *[1] * (state.cell_positions.ndim - 1))


def _langevin_cell_masses(
    state: SimState, kT: torch.Tensor, b_tau: torch.Tensor
) -> torch.Tensor:
    """Barostat mass (N + 1)·kT·τ_b² of the strain DOF."""
    return (state.n_atoms_per_system + 1) * kT * torch.square(b_tau)


def _npt_langevin_particle_beta(
    state: _NPTLangevinState, kT: torch.Tensor, dt: torch.Tensor
) -> torch.Tensor:
    """GJF noise β ~ N(0, 2·α·kT·dt) on the particles [n_particles, n_dim].

    Satisfies the fluctuation-dissipation theorem for the particle friction α.
    """
    noise = _randn_for_state(state, state.momenta.shape)
    alpha_atoms = state.alpha[state.system_idx]
    prefactor = torch.sqrt(2 * alpha_atoms * _per_atom(kT, state) * _per_atom(dt, state))
    return prefactor.unsqueeze(-1) * noise


def _npt_langevin_cell_beta(
    state: _NPTLangevinState, kT: torch.Tensor, dt: torch.Tensor
) -> torch.Tensor:
    """GJF noise β ~ N(0, 2·α_c·kT·dt) on the strain, shaped like cell_positions."""
    noise = _randn_for_state(state, state.cell_positions.shape)
    scaling = torch.sqrt(2.0 * state.cell_alpha * kT * dt)
    return _like_strain(scaling, state) * noise


def _npt_langevin_cell_position_step(
    state: _NPTLangevinState,
    dt: torch.Tensor,
    strain_force: torch.Tensor,
    cell_beta: torch.Tensor,
) -> None:
    """GJF position step of the strain ε.

    ε_{n+1} = ε_n + b·dt·dε/dt + b·dt²·F_ε/(2Q) + b·dt·β/(2Q)
    """
    Q_2 = _like_strain(2 * state.cell_masses, state)
    dt = _like_strain(dt, state)
    cell_b = 1 / (1 + (_like_strain(state.cell_alpha, state) * dt) / Q_2)

    c_1 = cell_b * dt * state.cell_velocities
    c_2 = cell_b * dt * dt * strain_force / Q_2
    c_3 = cell_b * dt * cell_beta / Q_2
    state.cell_positions = state.cell_positions + c_1 + c_2 + c_3


def _npt_langevin_cell_velocity_step(
    state: _NPTLangevinState,
    F_eps_n: torch.Tensor,
    dt: torch.Tensor,
    strain_force: torch.Tensor,
    cell_beta: torch.Tensor,
) -> None:
    """GJF velocity step of the strain rate, with the noise β of the position step.

    dε/dt_{n+1} = a·dε/dt_n + dt/(2Q)·(a·F_ε^n + F_ε^{n+1}) + b·β/Q
    """
    dt = _like_strain(dt, state)
    Q = _like_strain(state.cell_masses, state)
    alpha_c = _like_strain(state.cell_alpha, state)
    a = (1 - (alpha_c * dt) / (2 * Q)) / (1 + (alpha_c * dt) / (2 * Q))
    b = 1 / (1 + (alpha_c * dt) / (2 * Q))

    c_1 = a * state.cell_velocities
    c_2 = dt * ((a * F_eps_n) + strain_force) / (2 * Q)
    c_3 = b * cell_beta / Q
    state.cell_velocities = c_1 + c_2 + c_3


def _npt_langevin_position_step(
    state: _NPTLangevinState,
    eps_old: torch.Tensor,
    dt: torch.Tensor,
    particle_beta: torch.Tensor,
) -> None:
    """GJF position step of the particles, scaled by the strain change.

    Positions (per dimension, if the strain is) scale by s = exp(ε_new - ε_old) and
    the time step term by 2·s/(s+1). Call after updating ``state.cell_positions``.
    """
    M_2 = 2 * state.masses.unsqueeze(-1)  # (n_atoms, 1)
    scale = torch.exp(state.cell_positions - eps_old)[state.system_idx]
    scale = scale.reshape(state.n_atoms, -1)  # (n_atoms, 1) or (n_atoms, 3)

    alpha_atoms = state.alpha[state.system_idx]
    dt_atoms = _per_atom(dt, state)
    b = 1 / (1 + ((alpha_atoms * dt_atoms) / (2 * state.masses)))

    c_1 = scale * state.positions
    c_2 = (2 * scale / (scale + 1)) * b.unsqueeze(-1) * dt_atoms.unsqueeze(-1)
    c_3 = (
        state.velocities
        + dt_atoms.unsqueeze(-1) * state.forces / M_2
        + particle_beta / M_2
    )
    state.set_constrained_positions(c_1 + c_2 * c_3)


def _npt_langevin_particle_velocity_step(
    state: _NPTLangevinState,
    forces: torch.Tensor,
    dt: torch.Tensor,
    particle_beta: torch.Tensor,
) -> None:
    """GJF velocity step of the particles.

    Averages the ``forces`` from before the position step with the current ones
    and adds the noise ``particle_beta`` of the position step.
    """
    M_2 = 2 * state.masses
    alpha_atoms = state.alpha[state.system_idx]
    dt_atoms = _per_atom(dt, state)

    a = (1 - (alpha_atoms * dt_atoms) / M_2) / (1 + (alpha_atoms * dt_atoms) / M_2)
    a = a.unsqueeze(-1)
    b = 1 / (1 + (alpha_atoms * dt_atoms) / M_2).unsqueeze(-1)

    c_1 = a * state.velocities
    c_2 = dt_atoms.unsqueeze(-1) * ((a * forces) + state.forces) / M_2.unsqueeze(-1)
    c_3 = b * particle_beta / state.masses.unsqueeze(-1)
    state.set_constrained_momenta((c_1 + c_2 + c_3) * state.masses.unsqueeze(-1))


def _npt_langevin_anisotropic_compute_cell_force(
    state: NPTLangevinAnisotropicState,
    external_pressure: torch.Tensor,
    kT: torch.Tensor,
) -> torch.Tensor:
    """Per-dimension force F_εi = V·(P_ii - P_ext_i) on the strain in eV [n_systems, 3].

    P_ii = -σ_ii + N·kT/V is the diagonal pressure component at the target kT
    (scalar or [n_systems]). ``external_pressure`` has shape [n_systems, 3].
    """
    volumes = state.volume
    n_atoms = state.n_atoms_per_system.to(dtype=state.dtype)
    kinetic_pressure = n_atoms * kT / volumes
    P_diag = -torch.diagonal(state.stress, dim1=-2, dim2=-1) + kinetic_pressure.unsqueeze(
        -1
    )
    return volumes.unsqueeze(-1) * (P_diag - external_pressure)


def _compute_isotropic_cell_force(
    state: NPTLangevinIsotropicState,
    external_pressure: torch.Tensor,
    kT: torch.Tensor,
) -> torch.Tensor:
    """Force F_ε = d·V·(P_avg - P_ext) on the strain in eV [n_systems].

    P_avg = -(1/3)·Tr(σ) + N·kT/V and d·V is the Jacobian dV/dε.
    ``external_pressure`` and kT are scalars or per-system tensors.
    """
    dim = state.positions.shape[1]
    volumes = state.volume
    avg_virial_pressure = -torch.einsum("nii->n", state.stress) / 3
    n_atoms = state.n_atoms_per_system.to(dtype=state.dtype)
    kinetic_pressure = n_atoms * kT / volumes
    return dim * volumes * (avg_virial_pressure + kinetic_pressure - external_pressure)


def _npt_langevin_init[T: _NPTLangevinState](
    state_cls: type[T],
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    alpha: InverseTimeArg | None,
    cell_alpha: InverseTimeArg | None,
    b_tau: TimeArg | None,
    strain_shape: tuple[int, ...],
) -> T:
    """Initialize a GJF Langevin NPT state with zero strain of ``strain_shape``.

    A ``state`` that is already a ``state_cls`` keeps its strain, strain rate and
    reference cell, so a run continued from it goes on as if not interrupted.
    """
    if alpha is None:
        alpha = 1.0 / (5 * dt)
    if cell_alpha is None:
        cell_alpha = 1.0 / (30 * dt)
    if b_tau is None:
        b_tau = 300 * dt
    b_tau = _system_tensor("b_tau", b_tau, state)
    kT = torch.as_tensor(kT, device=state.device, dtype=state.dtype)
    cell_fields: dict[str, torch.Tensor] = {}
    if not isinstance(state, state_cls):  # else the state's own cell DOF carry over
        strain = torch.zeros(strain_shape, device=state.device, dtype=state.dtype)
        cell_fields = {
            "reference_cell": state.cell.clone(),
            "cell_positions": strain,
            "cell_velocities": torch.zeros_like(strain),
        }
    return _init_md_state(
        state_cls,
        state,
        model,
        kT,
        alpha=_system_tensor("alpha", alpha, state),
        cell_alpha=_system_tensor("cell_alpha", cell_alpha, state),
        b_tau=b_tau,
        cell_masses=_langevin_cell_masses(state, kT, b_tau),
        **cell_fields,
    )


def _npt_langevin_step[T: _NPTLangevinState](
    state: T,
    model: ModelInterface,
    *,
    dt: torch.Tensor,
    kT: torch.Tensor,
    external_pressure: torch.Tensor,
    cell_force_fn: Callable[[T, torch.Tensor, torch.Tensor], torch.Tensor],
) -> T:
    """One GJF Langevin NPT step, drawing the noise once for position and velocity."""
    state.cell_masses = _langevin_cell_masses(state, kT, state.b_tau)
    forces = state.forces
    eps_old = state.cell_positions  # the position step rebinds, not mutates, it
    F_eps_n = cell_force_fn(state, external_pressure, kT)

    cell_beta = _npt_langevin_cell_beta(state, kT, dt)
    particle_beta = _npt_langevin_particle_beta(state, kT, dt)

    _npt_langevin_cell_position_step(state, dt, F_eps_n, cell_beta)
    state.cell = state.current_cell
    _npt_langevin_position_step(state, eps_old, dt, particle_beta)

    state = _update_from_model(state, model)
    F_eps_new = cell_force_fn(state, external_pressure, kT)
    _npt_langevin_cell_velocity_step(state, F_eps_n, dt, F_eps_new, cell_beta)
    _npt_langevin_particle_velocity_step(state, forces, dt, particle_beta)
    return state


def npt_langevin_anisotropic_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    alpha: PerSystemInverseTimeArg | None = None,
    cell_alpha: PerSystemInverseTimeArg | None = None,
    b_tau: PerSystemTimeArg | None = None,
) -> NPTLangevinAnisotropicState:
    """Initialize NPT Langevin state with independent per-dimension cell lengths.

    Each spatial dimension gets its own strain DOF εi = ln(Li/Li0),
    driven by the corresponding diagonal pressure component.

    To seed the RNG set ``state.rng = seed`` before calling.

    Args:
        state: SimState containing positions, masses, cell, pbc
        model: Model computing energy, forces, stress
        kT: Target temperature in energy units
        dt: Integration timestep
        alpha: Particle friction. Defaults to 1/(5·dt).
        cell_alpha: Cell friction. Defaults to 1/(30·dt).
        b_tau: Barostat time constant. Defaults to 300·dt.

    Returns:
        NPTLangevinAnisotropicState with εi = 0 for all dimensions
    """
    _warn_if_constrained(state, "NPT Langevin")
    return _npt_langevin_init(
        NPTLangevinAnisotropicState,
        state,
        model,
        kT=kT,
        dt=dt,
        alpha=alpha,
        cell_alpha=cell_alpha,
        b_tau=b_tau,
        strain_shape=(state.n_systems, state.positions.shape[1]),
    )


@dcite("10.1063/1.4901303")
def npt_langevin_anisotropic_step(
    state: NPTLangevinAnisotropicState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemPressureVectorArg,
) -> NPTLangevinAnisotropicState:
    r"""Perform one NPT Langevin step with independent per-dimension cell lengths.

    Implements constant-pressure Langevin dynamics based on Gronbech-Jensen &
    Farago (2014) [4]_ and the LAMMPS ``fix press/langevin`` scheme [5]_.

    Each spatial dimension *i* has its own logarithmic strain
    :math:`\varepsilon_i = \ln(L_i/L_{i,0})` driven by the diagonal
    pressure component :math:`P_{ii}`.

    **Per-dimension strain force:**

    .. math::

        F_{\varepsilon_i} = V \cdot (P_{ii} - P_{\text{ext},i})

    where :math:`P_{ii} = -\sigma_{ii} + N k_B T / V`.

    With three identical target pressures the sum
    :math:`\sum_i F_{\varepsilon_i}` equals the isotropic strain force.

    **Cell reconstruction:**

    .. math::

        \mathbf{h}_i = e^{\varepsilon_i}\,\mathbf{h}_{i,0}

    **Particle scaling (per component):**

    .. math::

        r_{k,i} \to e^{\varepsilon_i^{n+1} - \varepsilon_i^n}\, r_{k,i}

    Args:
        state: Current NPT state
        model: Model computing energy, forces, stress
        dt: Integration timestep
        kT: Target temperature in energy units
        external_pressure: Target pressure: a scalar (same for all dims), an
            (x, y, z) pressure of shape [3] or [1, 3] shared by all systems, or one
            per system, of shape [n_systems, 3]

    Returns:
        NPTLangevinAnisotropicState: Updated state

    References:
        .. [4] Gronbech-Jensen, N. & Farago, O. "Constant pressure and temperature
           discrete-time Langevin molecular dynamics." J. Chem. Phys. 141(19) (2014).
        .. [5] LAMMPS fix press/langevin:
           https://docs.lammps.org/fix_press_langevin.html
    """
    external_pressure = torch.as_tensor(
        external_pressure, device=state.device, dtype=state.dtype
    )
    _check_system_shape("external_pressure", external_pressure, state.n_systems, 1)
    external_pressure = external_pressure.expand(state.n_systems, 3)
    return _npt_langevin_step(
        state,
        model,
        dt=torch.as_tensor(dt, device=state.device, dtype=state.dtype),
        kT=torch.as_tensor(kT, device=state.device, dtype=state.dtype),
        external_pressure=external_pressure,
        cell_force_fn=_npt_langevin_anisotropic_compute_cell_force,
    )


def npt_langevin_isotropic_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    alpha: PerSystemInverseTimeArg | None = None,
    cell_alpha: PerSystemInverseTimeArg | None = None,
    b_tau: PerSystemTimeArg | None = None,
) -> NPTLangevinIsotropicState:
    """Initialize an NPT Langevin state using logarithmic strain coordinate.

    The strain coordinate ε = (1/d)·ln(V/V₀) provides well-scaled dynamics
    where the conjugate force F_ε = d·V·(P_avg - P_ext) is in energy units.

    To seed the RNG set ``state.rng = seed`` before calling.

    Args:
        state: Initial SimState
        model: Model that computes energy, forces, stress
        kT: Target temperature in energy units
        dt: Integration timestep
        alpha: Particle friction coefficient. Defaults to 1/(5·dt).
        cell_alpha: Cell friction coefficient. Defaults to 1/(30·dt).
        b_tau: Barostat time constant. Defaults to 300·dt.

    Returns:
        NPTLangevinIsotropicState: Initialized state with ε = 0
    """
    _warn_if_constrained(state, "NPT Langevin")
    return _npt_langevin_init(
        NPTLangevinIsotropicState,
        state,
        model,
        kT=kT,
        dt=dt,
        alpha=alpha,
        cell_alpha=cell_alpha,
        b_tau=b_tau,
        strain_shape=(state.n_systems,),
    )


@dcite("10.1063/1.4901303")
def npt_langevin_isotropic_step(
    state: NPTLangevinIsotropicState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemPressureArg,
) -> NPTLangevinIsotropicState:
    r"""Perform one NPT Langevin step using logarithmic strain coordinate.

    Uses the same GJF integrator as :func:`npt_langevin_anisotropic_step` but with the
    cell degree of freedom being the isotropic logarithmic strain
    :math:`\varepsilon = \frac{1}{d}\ln(V/V_0)` instead of the raw volume.

    **Strain force:**

    .. math::

        F_\varepsilon = d \cdot V \cdot (P_{\text{avg}} - P_{\text{ext}})

    where the Jacobian :math:`dV/d\varepsilon = d \cdot V` naturally provides
    a volume factor that makes :math:`F_\varepsilon` an energy (eV), giving
    numerically well-scaled dynamics.

    **Cell reconstruction:**

    .. math::

        V = V_0 \exp(d\,\varepsilon), \quad
        \mathbf{h} = e^\varepsilon \, \mathbf{h}_0

    **Particle scaling:**

    .. math::

        \mathbf{r}_i \to e^{\varepsilon_{n+1} - \varepsilon_n} \, \mathbf{r}_i

    Args:
        state: Current strain-based NPT state
        model: Model computing energy, forces, stress
        dt: Integration timestep
        kT: Target temperature in energy units
        external_pressure: Target pressure

    Returns:
        NPTLangevinIsotropicState: Updated state
    """
    device, dtype = state.device, state.dtype
    external_pressure = torch.as_tensor(external_pressure, device=device, dtype=dtype)
    _check_system_shape("external_pressure", external_pressure, state.n_systems, 0)
    return _npt_langevin_step(
        state,
        model,
        dt=torch.as_tensor(dt, device=device, dtype=dtype),
        kT=torch.as_tensor(kT, device=device, dtype=dtype),
        external_pressure=external_pressure,
        cell_force_fn=_compute_isotropic_cell_force,
    )


@dataclass(kw_only=True)
class _NPTNoseHooverState(NPTState):
    """Shared state of the Nose-Hoover chain barostats.

    Attributes:
        cell_momentum (torch.Tensor): Momentum of the cell DOF
        cell_mass (torch.Tensor): Mass of the cell DOF [n_systems]
        barostat (NoseHooverChain): Chain thermostat coupled to the cell dynamics
        thermostat (NoseHooverChain): Chain thermostat coupled to the particles
    """

    cell_momentum: torch.Tensor
    cell_mass: torch.Tensor

    thermostat: NoseHooverChain
    barostat: NoseHooverChain

    _system_attributes: ClassVar[set[str]] = {
        "cell_momentum",
        "cell_mass",
        "thermostat",
        "barostat",
    }
    momentum_conserving: ClassVar[bool] = True


def _npt_nose_hoover_init[T: _NPTNoseHooverState](
    state_cls: type[T],
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    chain_length: int,
    t_tau: PerSystemTimeArg | None,
    b_tau: PerSystemTimeArg | None,
    momenta: PerAtomArg | None,
    barostat_init_fn: Callable[
        [SimState, torch.Tensor, torch.Tensor, int], NoseHooverChain
    ],
    cell_mass_fn: Callable[[SimState, torch.Tensor, torch.Tensor], torch.Tensor],
    cell_at_rest_fn: Callable[[SimState], dict[str, torch.Tensor]],
) -> T:
    """Initialize a Nose-Hoover NPT state with its chains and the cell at rest.

    A ``state`` that is already a ``state_cls`` keeps its cell DOF and the
    positions and momenta of both chains, so a run continued from it goes on as if
    not interrupted.
    """
    device, dtype = state.device, state.dtype
    dt_tensor = torch.as_tensor(dt, device=device, dtype=dtype)
    kT_tensor = torch.as_tensor(kT, device=device, dtype=dtype)
    t_tau_tensor = torch.as_tensor(
        10 * dt_tensor if t_tau is None else t_tau, device=device, dtype=dtype
    )
    b_tau_tensor = torch.as_tensor(
        100 * dt_tensor if b_tau is None else b_tau, device=device, dtype=dtype
    )
    barostat = barostat_init_fn(state, kT_tensor, b_tau_tensor, chain_length)
    thermostat = nose_hoover_chain_init(
        momentum_conserving_dof(state), kT_tensor, t_tau_tensor, chain_length
    )
    cell_fields: dict[str, torch.Tensor] = {}
    if isinstance(state, state_cls):
        # the state's own cell DOF carry over, as do its chains
        barostat = _continue_chain(barostat, state.barostat)
        thermostat = _continue_chain(thermostat, state.thermostat)
    else:
        cell_fields = cell_at_rest_fn(state)

    return _init_md_state(
        state_cls,
        state,
        model,
        kT_tensor,
        momenta=momenta,
        cell_mass=cell_mass_fn(state, kT_tensor, b_tau_tensor),
        barostat=barostat,
        thermostat=thermostat,
        **cell_fields,
    )


def _npt_nose_hoover_step[T: _NPTNoseHooverState](
    state: T,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemPressureArg,
    chain_steps: int,
    sy_steps: int,
    update_masses_fn: Callable[[T, torch.Tensor], None],
    barostat_half_step_fn: Callable[[T, torch.Tensor, torch.Tensor, dict], None],
    inner_step_fn: Callable[[T, ModelInterface, torch.Tensor, torch.Tensor], T],
) -> T:
    """One Nose-Hoover NPT step: chain half steps around the velocity Verlet step.

    ``update_masses_fn`` sets the barostat chain and cell masses for kT, and
    ``barostat_half_step_fn`` evolves the barostat chain over dt/2.
    """
    device, dtype = state.device, state.dtype
    dt = torch.as_tensor(dt, device=device, dtype=dtype)
    kT = torch.as_tensor(kT, device=device, dtype=dtype)
    external_pressure = torch.as_tensor(external_pressure, device=device, dtype=dtype)

    _check_system_shape("external_pressure", external_pressure, state.n_systems, 0)
    update_masses_fn(state, kT)
    state.thermostat = nose_hoover_chain_update_masses(state.thermostat, kT)
    steps = {"chain_steps": chain_steps, "sy_steps": sy_steps}

    # kinetic energies are computed fresh: a cached one goes stale when kT changes
    # the cell mass or anything changes the momenta between steps
    def thermostat_half_step() -> None:
        state.momenta, state.thermostat = nose_hoover_chain_half_step(
            state.momenta,
            _kinetic_energy(state),
            state.thermostat,
            kT,
            dt,
            state.system_idx,
            **steps,
        )

    barostat_half_step_fn(state, kT, dt, steps)
    thermostat_half_step()
    state = inner_step_fn(state, model, dt, external_pressure)
    thermostat_half_step()  # reverse order, so the step is time symmetric
    barostat_half_step_fn(state, kT, dt, steps)
    return state


@dataclass(kw_only=True)
class NPTNoseHooverIsotropicState(_NPTNoseHooverState):
    """State of NPT dynamics with Nose-Hoover chain thermostat and barostat.

    The cell dynamics use the logarithmic coordinate cell_position = (1/d)ln(V/V_0),
    with V the current volume, V_0 the reference volume, and d the spatial
    dimension. This ensures volume positivity and simplifies the equations of motion.
    The extended system conserves an extended Hamiltonian, see
    :func:`npt_nose_hoover_isotropic_invariant`.

    Attributes:
        reference_cell (torch.Tensor): Reference cell matrix [n_systems, d, d],
            used to measure relative volume changes
        cell_position (torch.Tensor): Logarithmic cell coordinate (1/d)ln(V/V_0)
            [n_systems]
        cell_momentum (torch.Tensor): Cell momentum conjugate to cell_position
            [n_systems, 1]
        cell_mass (torch.Tensor): Mass of the cell DOF [n_systems], controls the
            coupling between volume fluctuations and pressure
        barostat (NoseHooverChain): Chain thermostat coupled to the cell dynamics
        thermostat (NoseHooverChain): Chain thermostat coupled to the particles
    """

    reference_cell: torch.Tensor
    cell_position: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {"reference_cell", "cell_position"}

    @property
    def current_cell(self) -> torch.Tensor:
        """Cell (V/V_0)^(1/d) · reference_cell with V = V_0 · exp(d · cell_position)."""
        dim = self.positions.shape[1]
        V_0 = ts.quantities.cell_volume(self.reference_cell)
        V = V_0 * torch.exp(dim * self.cell_position)
        scale = (V / V_0) ** (1.0 / dim)
        return scale[:, None, None] * self.reference_cell


def _npt_nose_hoover_isotropic_cell_mass(
    state: SimState, kT: torch.Tensor, b_tau: torch.Tensor
) -> torch.Tensor:
    """Cell mass d·(N + 1)·kT·τ_b², setting how fast the volume can change."""
    dim = state.positions.shape[1]
    return dim * (state.n_atoms_per_system + 1) * kT * torch.square(b_tau)


def _npt_nose_hoover_isotropic_barostat_init(
    state: SimState, kT: torch.Tensor, b_tau: torch.Tensor, chain_length: int
) -> NoseHooverChain:
    """Barostat chain coupled to the single cell DOF."""
    barostat_dof = torch.ones(state.n_systems, device=state.device, dtype=state.dtype)
    return nose_hoover_chain_init(barostat_dof, kT, b_tau, chain_length)


def _npt_nose_hoover_isotropic_cell_at_rest(state: SimState) -> dict[str, torch.Tensor]:
    """Cell DOF at rest at the logarithmic coordinate 0 of the state's cell."""
    zeros = torch.zeros(state.n_systems, device=state.device, dtype=state.dtype)
    return {
        "reference_cell": state.cell.clone(),
        "cell_position": zeros,
        "cell_momentum": zeros.unsqueeze(-1).clone(),
    }


def _npt_nose_hoover_isotropic_update_masses(
    state: NPTNoseHooverIsotropicState, kT: torch.Tensor
) -> None:
    """Set the barostat chain and cell masses for kT."""
    state.barostat = nose_hoover_chain_update_masses(state.barostat, kT)
    state.cell_mass = _npt_nose_hoover_isotropic_cell_mass(state, kT, state.barostat.tau)


def _npt_nose_hoover_isotropic_barostat_half_step(
    state: NPTNoseHooverIsotropicState,
    kT: torch.Tensor,
    dt: torch.Tensor,
    steps: dict[str, int],
) -> None:
    """Evolve the barostat chain over dt/2, rescaling the cell momentum."""
    cell_system_idx = torch.arange(state.n_systems, device=state.device)
    cell_KE = torch.square(state.cell_momentum.squeeze(-1)) / (2 * state.cell_mass)
    state.cell_momentum, state.barostat = nose_hoover_chain_half_step(
        state.cell_momentum, cell_KE, state.barostat, kT, dt, cell_system_idx, **steps
    )


def _npt_nose_hoover_isotropic_sinhx_x(x: torch.Tensor) -> torch.Tensor:
    """Taylor series of sinh(x)/x to x¹⁰, accurate near x=0.

    Relative error < 1e-12 for |x| < 0.5, and no division by zero at x=0.
    """
    return (
        1
        + torch.pow(x, 2) / 6
        + torch.pow(x, 4) / 120
        + torch.pow(x, 6) / 5040
        + torch.pow(x, 8) / 362_880
        + torch.pow(x, 10) / 39_916_800
    )


def _npt_nose_hoover_isotropic_exp_iL1(  # noqa: N802
    state: NPTNoseHooverIsotropicState,
    velocities: torch.Tensor,
    cell_velocity: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    """Position update exp(iL1·dt), not wrapped into the cell.

    R_new = R + (exp(x) - 1)·R + dt·V·exp(x/2)·sinh(x/2)/(x/2) with x = V_b·dt
    for the per-system cell velocity V_b.
    """
    dt_atoms = _per_atom(dt, state).expand(state.n_atoms).unsqueeze(-1)
    x = cell_velocity[state.system_idx].unsqueeze(-1) * dt_atoms
    x_2 = x / 2
    return state.positions + (
        state.positions * (torch.exp(x) - 1)
        + dt_atoms * velocities * torch.exp(x_2) * _npt_nose_hoover_isotropic_sinhx_x(x_2)
    )


def _npt_nose_hoover_isotropic_exp_iL2(  # noqa: N802
    state: NPTNoseHooverIsotropicState,
    alpha: torch.Tensor,
    momenta: torch.Tensor,
    forces: torch.Tensor,
    cell_velocity: torch.Tensor,
    dt_2: torch.Tensor,
) -> torch.Tensor:
    """Momentum update exp(iL2·dt/2).

    P_new = P·exp(-x) + dt/2·F·exp(-x/2)·sinh(x/2)/(x/2) with x = α·V_b·dt/2
    for the per-system cell velocity V_b and α = 1 + d/N_f.
    """
    dt_2_atoms = _per_atom(dt_2, state).expand(state.n_atoms).unsqueeze(-1)
    x = (alpha * cell_velocity)[state.system_idx].unsqueeze(-1) * dt_2_atoms
    x_2 = x / 2
    sinh_term = _npt_nose_hoover_isotropic_sinhx_x(x_2)
    return momenta * torch.exp(-x) + dt_2_atoms * forces * sinh_term * torch.exp(-x_2)


def _npt_nose_hoover_isotropic_compute_cell_force(
    state: NPTNoseHooverIsotropicState,
    alpha: torch.Tensor,
    volume: torch.Tensor,
    momenta: torch.Tensor,
    stress: torch.Tensor,
    external_pressure: torch.Tensor,
) -> torch.Tensor:
    """Force α·2K - Tr(σ)·V - P_ext·V·d on the cell DOF [n_systems]."""
    dim = state.positions.shape[1]
    internal_pressure = torch.diagonal(stress, dim1=-2, dim2=-1).sum(dim=-1)
    return (
        (alpha * 2 * _kinetic_energy(state, momenta))
        - (internal_pressure * volume)
        - (external_pressure * volume * dim)
    )


def _npt_nose_hoover_isotropic_inner_step(
    state: NPTNoseHooverIsotropicState,
    model: ModelInterface,
    dt: torch.Tensor,
    external_pressure: torch.Tensor,
) -> NPTNoseHooverIsotropicState:
    """Velocity Verlet step of particles and cell between the chain half steps.

    Half step of cell and particle momenta, full step of positions and cell, force
    update, and half step of the momenta. ``dt`` is scalar or per-system.
    """
    dt_2 = dt / 2
    dt_2_col = dt_2.reshape(-1, 1)  # broadcasts with the [n_systems, 1] cell momentum
    dim = state.positions.shape[1]
    V_0 = ts.quantities.cell_volume(state.reference_cell)
    volume = V_0 * torch.exp(dim * state.cell_position)
    # alpha = 1 + dim / N_f, with N_f = 3 * n_atoms - 3 degrees of freedom
    alpha = 1 + 3 / state.get_number_of_degrees_of_freedom().to(state.dtype)

    # Reuse stress from previous step since positions and cell unchanged
    cell_force = _npt_nose_hoover_isotropic_compute_cell_force(
        state, alpha, volume, state.momenta, state.stress, external_pressure
    )
    cell_momentum = state.cell_momentum + dt_2_col * cell_force.unsqueeze(-1)
    cell_velocities = cell_momentum.squeeze(-1) / state.cell_mass
    momenta = _npt_nose_hoover_isotropic_exp_iL2(
        state, alpha, state.momenta, state.forces, cell_velocities, dt_2
    )

    state.cell_position = state.cell_position + cell_velocities * dt
    volume = V_0 * torch.exp(dim * state.cell_position)
    state.set_constrained_momenta(momenta)
    state.set_constrained_positions(
        _npt_nose_hoover_isotropic_exp_iL1(state, state.velocities, cell_velocities, dt)
    )
    state.cell = state.current_cell
    state = _update_from_model(state, model)

    momenta = _npt_nose_hoover_isotropic_exp_iL2(
        state, alpha, momenta, state.forces, cell_velocities, dt_2
    )
    cell_force = _npt_nose_hoover_isotropic_compute_cell_force(
        state, alpha, volume, momenta, state.stress, external_pressure
    )
    state.cell_momentum = cell_momentum + dt_2_col * cell_force.unsqueeze(-1)
    state.set_constrained_momenta(momenta)
    return state


def npt_nose_hoover_isotropic_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    chain_length: int = 3,
    t_tau: PerSystemTimeArg | None = None,
    b_tau: PerSystemTimeArg | None = None,
    momenta: PerAtomArg | None = None,
) -> NPTNoseHooverIsotropicState:
    """Initialize the NPT Nose-Hoover state.

    Sets up separate Nose-Hoover chains for temperature and pressure control, the
    logarithmic cell coordinate at zero with the cell at rest, and momenta drawn
    from the Maxwell-Boltzmann distribution unless passed in ``kwargs``.

    A ``state`` that is already an ``NPTNoseHooverIsotropicState``, e.g. the result
    of an earlier run, keeps its cell coordinate, cell momentum and reference cell
    and the positions and momenta of both chains, so the run continues as if it had
    not been interrupted. To seed the RNG set ``state.rng = seed`` before calling.

    Args:
        state: Initial system state as SimState containing positions, masses,
            cell, and PBC information
        model (ModelInterface): Model to compute forces and energies
        kT: Target temperature in energy units
        dt: Integration timestep
        chain_length: Length of Nose-Hoover chains. Defaults to 3.
        t_tau: Thermostat relaxation time. Controls how quickly temperature
            equilibrates. Defaults to 10*dt
        b_tau: Barostat relaxation time. Controls how quickly pressure equilibrates.
            Defaults to 100*dt
        momenta: Initial momenta, sampled from Maxwell-Boltzmann if None

    Returns:
        NPTNoseHooverIsotropicState: Initialized state
    """
    _warn_if_constrained(state, "NPT Nosé Hoover")
    return _npt_nose_hoover_init(
        NPTNoseHooverIsotropicState,
        state,
        model,
        kT=kT,
        dt=dt,
        chain_length=chain_length,
        t_tau=t_tau,
        b_tau=b_tau,
        momenta=momenta,
        barostat_init_fn=_npt_nose_hoover_isotropic_barostat_init,
        cell_mass_fn=_npt_nose_hoover_isotropic_cell_mass,
        cell_at_rest_fn=_npt_nose_hoover_isotropic_cell_at_rest,
    )


@dcite("10.1080/00268979600100761")
@dcite("10.1088/0305-4470/39/19/S18")
def npt_nose_hoover_isotropic_step(
    state: NPTNoseHooverIsotropicState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemPressureArg,
    chain_steps: int = 2,
    sy_steps: int = 3,
) -> NPTNoseHooverIsotropicState:
    r"""Perform a complete NPT integration step with Nose-Hoover chain thermostats.

    Implements the MTK (Martyna-Tobias-Klein) NPT scheme from Tuckerman et al.
    (2006) [10]_ with Nose-Hoover chains from Martyna et al. (1996) [3]_.

    **Equations of motion** (Tuckerman et al. 2006, Eqs. 1-6):

    .. math::

        \dot{\mathbf{r}}_i &= \frac{\mathbf{p}_i}{m_i}
            + \frac{p_\epsilon}{W}\,\mathbf{r}_i \\
        \dot{\mathbf{p}}_i &= \mathbf{F}_i
            - \alpha\,\frac{p_\epsilon}{W}\,\mathbf{p}_i \\
        \dot{\epsilon} &= \frac{p_\epsilon}{W} \\
        \dot{p}_\epsilon &= G_\epsilon
            = \alpha\,(2K) + \text{Tr}(\boldsymbol{\sigma}_{\text{int}})\,V
            - P_{\text{ext}}\,V\,d

    where :math:`\epsilon = (1/d)\ln(V/V_0)` is the logarithmic cell coordinate,
    :math:`\alpha = 1 + d/N_f`, :math:`d=3` is spatial dimension, and
    :math:`N_f = 3N - 3` the degrees of freedom.

    **Symmetric propagator** (Trotter factorization):

    .. math::

        e^{i\mathcal{L}\Delta t} =
          e^{i\mathcal{L}_{\text{NHC-baro}}\frac{\Delta t}{2}}
          \;e^{i\mathcal{L}_{\text{NHC-part}}\frac{\Delta t}{2}}
          \;e^{i\mathcal{L}_2\frac{\Delta t}{2}}
          \;e^{i\mathcal{L}_1\Delta t}
          \;e^{i\mathcal{L}_2\frac{\Delta t}{2}}
          \;e^{i\mathcal{L}_{\text{NHC-part}}\frac{\Delta t}{2}}
          \;e^{i\mathcal{L}_{\text{NHC-baro}}\frac{\Delta t}{2}}

    **Position update** :math:`e^{i\mathcal{L}_1\Delta t}`:

    .. math::

        \mathbf{r}_i \leftarrow \mathbf{r}_i
            + \bigl(e^{v_\epsilon\Delta t} - 1\bigr)\,\mathbf{r}_i
            + \Delta t\,\mathbf{v}_i\,e^{v_\epsilon\Delta t/2}
            \,\frac{\sinh(v_\epsilon\Delta t/2)}{v_\epsilon\Delta t/2}

    **Momentum update** :math:`e^{i\mathcal{L}_2\Delta t/2}`:

    .. math::

        \mathbf{p}_i \leftarrow \mathbf{p}_i\,e^{-\alpha v_\epsilon\Delta t/2}
            + \frac{\Delta t}{2}\,\mathbf{F}_i\,
            e^{-\alpha v_\epsilon\Delta t/4}
            \,\frac{\sinh(\alpha v_\epsilon\Delta t/4)}
            {\alpha v_\epsilon\Delta t/4}

    where :math:`v_\epsilon = p_\epsilon / W` is the cell velocity.

    **Variable mapping (equation -> code):**

    ============================================  ============================
    Equation symbol                               Code variable
    ============================================  ============================
    :math:`\mathbf{r}_i`  (positions)             ``state.positions``
    :math:`\mathbf{p}_i`  (momenta)               ``state.momenta``
    :math:`m_i`           (masses)                ``state.masses``
    :math:`\mathbf{F}_i`  (forces)                ``state.forces``
    :math:`\epsilon`      (log-cell coordinate)   ``state.cell_position``
    :math:`p_\epsilon`    (cell momentum)         ``state.cell_momentum``
    :math:`W`             (cell mass)             ``state.cell_mass``
    :math:`\alpha`        (1 + d/Nf)              ``alpha`` (local)
    :math:`v_\epsilon`    (cell velocity)         ``cell_velocities`` (local)
    :math:`V_0`           (reference volume)      ``det(state.reference_cell)``
    :math:`G_\epsilon`    (cell force)            ``cell_force``
    :math:`P_{\text{ext}}` (target pressure)      ``external_pressure``
    :math:`k_BT`          (thermal energy)        ``kT``
    :math:`\Delta t`      (timestep)              ``dt``
    ============================================  ============================

    If the center of mass motion is removed initially, it remains removed throughout
    the simulation, so the degrees of freedom decreases by 3.

    Args:
        model: Model to compute forces and energies
        state: Current system state
        dt: Integration timestep
        kT: Target temperature
        external_pressure: Target external pressure, scalar or [n_systems]
        chain_steps: Chain integration substeps per half step, for both chains.
            Defaults to 2.
        sy_steps: Suzuki-Yoshida steps per substep, 1, 3, 5 or 7. Defaults to 3.

    Returns:
        NPTNoseHooverIsotropicState: Updated state after complete integration step

    References:
        .. [10] Tuckerman, M. E., et al. "A Liouville-operator derived
           measure-preserving integrator for molecular dynamics simulations in
           the isothermal-isobaric ensemble." J. Phys. A 39(19), 5629-5651 (2006).
        .. [3] Martyna, G. J., et al. "Explicit reversible integrators for extended
           systems dynamics." Mol. Phys. 87(5), 1117-1157 (1996).
    """
    return _npt_nose_hoover_step(
        state,
        model,
        dt=dt,
        kT=kT,
        external_pressure=external_pressure,
        chain_steps=chain_steps,
        sy_steps=sy_steps,
        update_masses_fn=_npt_nose_hoover_isotropic_update_masses,
        barostat_half_step_fn=_npt_nose_hoover_isotropic_barostat_half_step,
        inner_step_fn=_npt_nose_hoover_isotropic_inner_step,
    )


def npt_nose_hoover_isotropic_invariant(
    state: NPTNoseHooverIsotropicState,
    kT: torch.Tensor,
    external_pressure: torch.Tensor,
) -> torch.Tensor:
    """Conserved energy of NPT Nose-Hoover dynamics, useful to validate a simulation.

    Sum of the potential and kinetic energy, the energy of the thermostat (DOF
    3N - 3) and barostat (DOF 1) chains, the PV work and the cell kinetic energy.

    Args:
        state: Current state of the NPT simulation system.
        kT: Target thermal energy (Boltzmann constant x temperature).
        external_pressure: Target external pressure of the system.

    Returns:
        torch.Tensor: The conserved quantity (extended Hamiltonian) per system
            [n_systems].
    """
    volume = ts.quantities.cell_volume(state.current_cell)
    dof_per_system = state.get_number_of_degrees_of_freedom()

    e_tot = state.energy + _kinetic_energy(state)
    e_tot += _chain_energy(state.thermostat, kT, dof_per_system)
    e_tot += _chain_energy(state.barostat, kT, torch.ones_like(dof_per_system))
    e_tot += external_pressure * volume
    e_tot += torch.square(state.cell_momentum.squeeze(-1)) / (2 * state.cell_mass)
    return e_tot


@dataclass(kw_only=True)
class NPTNoseHooverTriclinicState(_NPTNoseHooverState):
    """State of fully flexible NPT dynamics with Nose-Hoover chain thermostats.

    The cell matrix h (``cell``, column vectors) is the cell coordinate. It evolves as
    dh/dt = (p_g/W)·h with the symmetric cell momentum p_g, which changes the cell
    lengths and angles, d(d+1)/2 = 6 DOF in 3D. Each step deforms the cell by the
    symmetric exp(p_g·dt/W), which does not rotate it, but a product of such steps
    can, so e.g. an upper-triangular cell does not stay upper-triangular. The
    extended system conserves an extended Hamiltonian, see
    :func:`npt_nose_hoover_triclinic_invariant`.

    Attributes:
        cell_momentum (torch.Tensor): Symmetric cell momentum p_g [n_systems, d, d]
        cell_mass (torch.Tensor): Mass W of the cell DOF [n_systems]
        barostat (NoseHooverChain): One chain per independent component of the cell
            momentum, with variables [n_systems, d(d+1)/2, chain_length], DOF
            [n_systems, d(d+1)/2] and tau [n_systems]
        thermostat (NoseHooverChain): Chain thermostat coupled to the particles
    """


def _npt_nose_hoover_triclinic_cell_mass(
    state: SimState, kT: torch.Tensor, b_tau: torch.Tensor
) -> torch.Tensor:
    """Cell mass (N + 1)·kT·τ_b², the isotropic cell mass divided by d.

    With it a cell momentum p_g = (p_ε/d)·I moves the cell as the isotropic barostat
    with cell momentum p_ε does.
    """
    return (state.n_atoms_per_system + 1) * kT * torch.square(b_tau)


def _npt_nose_hoover_triclinic_components(
    cell_momentum: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent components of the symmetric p_g [n_systems, d(d+1)/2].

    The diagonal comes first, then the upper triangle. Also returns how often each
    component occurs in p_g, 1 on and 2 off the diagonal, so that the cell kinetic
    energy Tr(p_g^T·p_g)/(2W) is Σ_k count_k·c_k²/(2W).
    """
    dim = cell_momentum.shape[-1]
    upper = torch.triu_indices(dim, dim, 1, device=cell_momentum.device)
    components = torch.cat(
        [
            cell_momentum.diagonal(dim1=-2, dim2=-1),
            cell_momentum[:, upper[0], upper[1]],
        ],
        dim=-1,
    )
    counts = torch.ones_like(components[0])
    counts[dim:] = 2
    return components, counts


def _npt_nose_hoover_triclinic_from_components(
    components: torch.Tensor, dim: int
) -> torch.Tensor:
    """Symmetric p_g [n_systems, d, d] from its independent components."""
    upper = torch.triu_indices(dim, dim, 1, device=components.device)
    cell_momentum = torch.diag_embed(components[:, :dim])
    cell_momentum[:, upper[0], upper[1]] = components[:, dim:]
    cell_momentum[:, upper[1], upper[0]] = components[:, dim:]
    return cell_momentum


def _flatten_barostat(chain: NoseHooverChain) -> NoseHooverChain:
    """The per-component barostat chains as one chain row per cell component."""
    n_components = chain.positions.shape[1]
    return replace(
        chain,
        positions=chain.positions.flatten(0, 1),
        momenta=chain.momenta.flatten(0, 1),
        masses=chain.masses.flatten(0, 1),
        tau=chain.tau.repeat_interleave(n_components),
        degrees_of_freedom=chain.degrees_of_freedom.flatten(),
    )


def _unflatten_barostat(chain: NoseHooverChain, n_systems: int) -> NoseHooverChain:
    """Undo :func:`_flatten_barostat`, so the chains slice with their system."""
    return replace(
        chain,
        positions=chain.positions.unflatten(0, (n_systems, -1)),
        momenta=chain.momenta.unflatten(0, (n_systems, -1)),
        masses=chain.masses.unflatten(0, (n_systems, -1)),
        tau=chain.tau.unflatten(0, (n_systems, -1))[:, 0],
        degrees_of_freedom=chain.degrees_of_freedom.unflatten(0, (n_systems, -1)),
    )


def _npt_nose_hoover_triclinic_barostat_init(
    state: SimState, kT: torch.Tensor, b_tau: torch.Tensor, chain_length: int
) -> NoseHooverChain:
    """One chain of DOF 1 per independent component of the symmetric p_g."""
    dim = state.positions.shape[1]
    n_components = dim * (dim + 1) // 2
    return _unflatten_barostat(
        nose_hoover_chain_init(
            torch.ones(
                state.n_systems * n_components, device=state.device, dtype=state.dtype
            ),
            _system_tensor("kT", kT, state).repeat_interleave(n_components),
            _system_tensor("b_tau", b_tau, state).repeat_interleave(n_components),
            chain_length,
        ),
        state.n_systems,
    )


def _npt_nose_hoover_triclinic_cell_at_rest(state: SimState) -> dict[str, torch.Tensor]:
    """Cell momentum p_g = 0 [n_systems, d, d]."""
    dim = state.positions.shape[1]
    return {
        "cell_momentum": torch.zeros(
            state.n_systems, dim, dim, device=state.device, dtype=state.dtype
        )
    }


def _npt_nose_hoover_triclinic_update_masses(
    state: NPTNoseHooverTriclinicState, kT: torch.Tensor
) -> None:
    """Set the barostat chain and cell masses for kT."""
    n_components = state.barostat.positions.shape[1]
    component_kT = _system_tensor("kT", kT, state).repeat_interleave(n_components)
    state.barostat = _unflatten_barostat(
        nose_hoover_chain_update_masses(_flatten_barostat(state.barostat), component_kT),
        state.n_systems,
    )
    state.cell_mass = _npt_nose_hoover_triclinic_cell_mass(state, kT, state.barostat.tau)


def _npt_nose_hoover_triclinic_barostat_half_step(
    state: NPTNoseHooverTriclinicState,
    kT: torch.Tensor,
    dt: torch.Tensor,
    steps: dict[str, int],
) -> None:
    """Evolve each component's barostat chain over dt/2, rescaling that component."""
    n_systems, dim = state.n_systems, state.positions.shape[1]
    n_components = state.barostat.positions.shape[1]
    components, counts = _npt_nose_hoover_triclinic_components(state.cell_momentum)
    component_KE = counts * torch.square(components) / (2 * state.cell_mass[:, None])
    components, barostat = nose_hoover_chain_half_step(
        components.reshape(-1, 1),
        component_KE.flatten(),
        _flatten_barostat(state.barostat),
        _system_tensor("kT", kT, state).repeat_interleave(n_components),
        _system_tensor("dt", dt, state).repeat_interleave(n_components),
        torch.arange(n_systems * n_components, device=state.device),
        **steps,
    )
    state.barostat = _unflatten_barostat(barostat, n_systems)
    state.cell_momentum = _npt_nose_hoover_triclinic_from_components(
        components.reshape(n_systems, n_components), dim
    )


def _npt_nose_hoover_triclinic_compute_cell_force(
    state: NPTNoseHooverTriclinicState,
    n_dof: torch.Tensor,
    momenta: torch.Tensor,
    stress: torch.Tensor,
    external_pressure: torch.Tensor,
) -> torch.Tensor:
    """Force V·(P_int - P_ext·I) + (2K/N_f)·I on the cell momentum [n_systems, d, d].

    P_int = Σ_i p_i⊗p_i/(m_i·V) - σ is the internal pressure tensor with its kinetic
    part. The virial is symmetrized, so the cell momentum stays symmetric.
    """
    n_systems, dim = state.n_systems, state.positions.shape[1]
    kinetic = torch.zeros(n_systems, dim, dim, device=state.device, dtype=state.dtype)
    outer = momenta.unsqueeze(-1) * momenta.unsqueeze(-2)
    kinetic.index_add_(0, state.system_idx, outer / state.masses[:, None, None])
    volume = state.volume.reshape(-1, 1, 1)
    virial = -volume * (stress + stress.mT) / 2
    two_kinetic = torch.diagonal(kinetic, dim1=-2, dim2=-1).sum(dim=-1)
    isotropic = two_kinetic / n_dof - external_pressure * state.volume
    eye = torch.eye(dim, device=state.device, dtype=state.dtype)
    return kinetic + virial + isotropic.reshape(-1, 1, 1) * eye


def _npt_nose_hoover_triclinic_exp_iL1(  # noqa: N802
    state: NPTNoseHooverTriclinicState,
    velocities: torch.Tensor,
    eigvals: torch.Tensor,
    eigvecs: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    """Position update exp(iL1·dt), not wrapped into the cell.

    In the eigenbasis O of the cell velocity v_g = O·diag(λ)·O^T, with r' = O^T·r
    and v' = O^T·v, each component k moves as the isotropic update with λ_k:
    r'_k ← r'_k·exp(x_k) + dt·v'_k·exp(x_k/2)·sinh(x_k/2)/(x_k/2), x_k = λ_k·dt.
    """
    dt_atoms = _per_atom(dt, state).expand(state.n_atoms).unsqueeze(-1)
    x = eigvals[state.system_idx] * dt_atoms
    basis = eigvecs[state.system_idx]
    positions = torch.einsum("ni,nik->nk", state.positions, basis)
    velocities = torch.einsum("ni,nik->nk", velocities, basis)
    sinh_term = _npt_nose_hoover_isotropic_sinhx_x(x / 2)
    positions = positions * torch.exp(x) + (
        dt_atoms * velocities * torch.exp(x / 2) * sinh_term
    )
    return torch.einsum("nk,nik->ni", positions, basis)


def _npt_nose_hoover_triclinic_exp_iL2(  # noqa: N802
    state: NPTNoseHooverTriclinicState,
    kappa: torch.Tensor,
    eigvecs: torch.Tensor,
    momenta: torch.Tensor,
    forces: torch.Tensor,
    dt_2: torch.Tensor,
) -> torch.Tensor:
    """Momentum update exp(iL2·dt/2) for dp/dt = F - (v_g + Tr(v_g)/N_f·I)·p.

    In the eigenbasis O of v_g, with κ_k = λ_k + Tr(v_g)/N_f and x_k = κ_k·dt/2,
    p'_k ← p'_k·exp(-x_k) + dt/2·F'_k·exp(-x_k/2)·sinh(x_k/2)/(x_k/2).
    """
    dt_2_atoms = _per_atom(dt_2, state).expand(state.n_atoms).unsqueeze(-1)
    x = kappa[state.system_idx] * dt_2_atoms
    basis = eigvecs[state.system_idx]
    momenta = torch.einsum("ni,nik->nk", momenta, basis)
    forces = torch.einsum("ni,nik->nk", forces, basis)
    sinh_term = _npt_nose_hoover_isotropic_sinhx_x(x / 2)
    momenta = momenta * torch.exp(-x) + dt_2_atoms * forces * sinh_term * torch.exp(
        -x / 2
    )
    return torch.einsum("nk,nik->ni", momenta, basis)


def _npt_nose_hoover_triclinic_inner_step(
    state: NPTNoseHooverTriclinicState,
    model: ModelInterface,
    dt: torch.Tensor,
    external_pressure: torch.Tensor,
) -> NPTNoseHooverTriclinicState:
    """Velocity Verlet step of particles and cell between the chain half steps.

    Half step of cell and particle momenta, full step of positions and cell, force
    update, and half step of the momenta. ``dt`` is scalar or per-system.
    """
    dt_2 = dt / 2
    dt_2_mat = dt_2.reshape(-1, 1, 1)  # broadcasts with the [n_systems, d, d] p_g
    n_dof = state.get_number_of_degrees_of_freedom().to(state.dtype)

    # Reuse stress from previous step since positions and cell unchanged
    cell_force = _npt_nose_hoover_triclinic_compute_cell_force(
        state, n_dof, state.momenta, state.stress, external_pressure
    )
    cell_momentum = state.cell_momentum + dt_2_mat * cell_force
    cell_velocity = cell_momentum / state.cell_mass.reshape(-1, 1, 1)
    eigvals, eigvecs = torch.linalg.eigh(cell_velocity)
    kappa = eigvals + (eigvals.sum(dim=-1) / n_dof).unsqueeze(-1)
    momenta = _npt_nose_hoover_triclinic_exp_iL2(
        state, kappa, eigvecs, state.momenta, state.forces, dt_2
    )

    state.set_constrained_momenta(momenta)
    state.set_constrained_positions(
        _npt_nose_hoover_triclinic_exp_iL1(state, state.velocities, eigvals, eigvecs, dt)
    )
    # h ← exp(v_g·dt)·h = O·diag(exp(λ·dt))·O^T·h
    scale = torch.exp(eigvals * dt.reshape(-1, 1)).unsqueeze(-2)
    state.cell = (eigvecs * scale) @ eigvecs.mT @ state.cell
    state = _update_from_model(state, model)

    momenta = _npt_nose_hoover_triclinic_exp_iL2(
        state, kappa, eigvecs, momenta, state.forces, dt_2
    )
    cell_force = _npt_nose_hoover_triclinic_compute_cell_force(
        state, n_dof, momenta, state.stress, external_pressure
    )
    state.cell_momentum = cell_momentum + dt_2_mat * cell_force
    state.set_constrained_momenta(momenta)
    return state


def npt_nose_hoover_triclinic_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    chain_length: int = 3,
    t_tau: PerSystemTimeArg | None = None,
    b_tau: PerSystemTimeArg | None = None,
    momenta: PerAtomArg | None = None,
) -> NPTNoseHooverTriclinicState:
    """Initialize the fully flexible NPT Nose-Hoover state.

    Sets up separate Nose-Hoover chains for temperature and pressure control, the
    cell at rest, and momenta drawn from the Maxwell-Boltzmann distribution unless
    passed in.

    A ``state`` that is already an ``NPTNoseHooverTriclinicState``, e.g. the result
    of an earlier run, keeps its cell momentum and the positions and momenta of both
    chains, so the run continues as if it had not been interrupted. To seed the RNG
    set ``state.rng = seed`` before calling.

    Args:
        state: Initial system state as SimState containing positions, masses,
            cell, and PBC information
        model (ModelInterface): Model to compute forces and energies
        kT: Target temperature in energy units
        dt: Integration timestep
        chain_length: Length of Nose-Hoover chains. Defaults to 3.
        t_tau: Thermostat relaxation time. Controls how quickly temperature
            equilibrates. Defaults to 10*dt
        b_tau: Barostat relaxation time. Controls how quickly pressure equilibrates.
            Defaults to 100*dt. Much shorter times overstate the cell fluctuations,
            e.g. by about 10% at 20*dt for a 5 fs timestep
        momenta: Initial momenta, sampled from Maxwell-Boltzmann if None

    Returns:
        NPTNoseHooverTriclinicState: Initialized state
    """
    _warn_if_constrained(state, "NPT Nosé Hoover")
    return _npt_nose_hoover_init(
        NPTNoseHooverTriclinicState,
        state,
        model,
        kT=kT,
        dt=dt,
        chain_length=chain_length,
        t_tau=t_tau,
        b_tau=b_tau,
        momenta=momenta,
        barostat_init_fn=_npt_nose_hoover_triclinic_barostat_init,
        cell_mass_fn=_npt_nose_hoover_triclinic_cell_mass,
        cell_at_rest_fn=_npt_nose_hoover_triclinic_cell_at_rest,
    )


@dcite("10.1080/00268979600100761")
@dcite("10.1063/1.467468")
def npt_nose_hoover_triclinic_step(
    state: NPTNoseHooverTriclinicState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemPressureArg,
    chain_steps: int = 2,
    sy_steps: int = 3,
) -> NPTNoseHooverTriclinicState:
    r"""Perform an NPT step with a fully flexible cell and Nose-Hoover chains.

    Implements the MTK (Martyna-Tobias-Klein) equations of motion for fully flexible
    cells from Martyna et al. (1994) [11]_ with the explicit reversible integrator
    of Martyna et al. (1996) [3]_. Cell lengths and angles fluctuate under the
    hydrostatic ``external_pressure``, so the cell can change shape, e.g. in phase
    transitions.

    **Equations of motion** (the cell momentum :math:`\mathbf{p}_g` is symmetric, so
    no step rotates the cell, though rotations can build up over many steps):

    .. math::

        \dot{\mathbf{r}}_i &= \frac{\mathbf{p}_i}{m_i}
            + \frac{\mathbf{p}_g}{W}\,\mathbf{r}_i \\
        \dot{\mathbf{p}}_i &= \mathbf{F}_i
            - \frac{\mathbf{p}_g}{W}\,\mathbf{p}_i
            - \frac{1}{N_f}\frac{\text{Tr}(\mathbf{p}_g)}{W}\,\mathbf{p}_i \\
        \dot{\mathbf{h}} &= \frac{\mathbf{p}_g}{W}\,\mathbf{h} \\
        \dot{\mathbf{p}}_g &= V\,(\mathbf{P}_{\text{int}} - P_{\text{ext}}\mathbf{I})
            + \frac{1}{N_f}\sum_i \frac{\mathbf{p}_i^2}{m_i}\,\mathbf{I}

    where :math:`\mathbf{h}` is the cell with lattice vectors as columns,
    :math:`\mathbf{P}_{\text{int}} = \frac{1}{V}\sum_i
    \frac{\mathbf{p}_i\otimes\mathbf{p}_i}{m_i} - \boldsymbol{\sigma}` the internal
    pressure tensor, :math:`N_f = 3N - 3` the degrees of freedom and
    :math:`W = (N + 1)\,k_BT\,\tau_b^2` the cell mass. The Nose-Hoover chains act as
    in :func:`npt_nose_hoover_isotropic_step`, with one barostat chain for each of
    the :math:`d(d+1)/2 = 6` independent components of :math:`\mathbf{p}_g`.

    The positions, momenta and cell move as in :func:`npt_nose_hoover_isotropic_step`
    in the eigenbasis of the cell velocity :math:`\mathbf{p}_g/W`, one eigenvalue per
    direction. For :math:`\mathbf{p}_g = (p_\epsilon/d)\,\mathbf{I}` the force has
    trace :math:`G_\epsilon` and the step is the isotropic one.

    Conventions: :math:`N_f` excludes the 3 center-of-mass DOF as in
    :func:`npt_nose_hoover_isotropic_step`, where MTK count :math:`N_f = dN`. The
    general MTK cell momentum has :math:`d^2` components; here it is symmetric, with
    :math:`d(d+1)/2` independent components. MTK, and ASE's ``MTKNPT``, couple one
    barostat chain to the total cell kinetic energy. Here each component has its
    own chain (massive thermostatting), so each averages :math:`k_BT/2`: in a nearly
    harmonic solid the shear components barely exchange energy with the particles
    or the other components, and a single chain leaves them at their initial energy
    while overheating the others to hold the total.

    Only hydrostatic pressure is supported, as a scalar or per-system tensor.

    Args:
        model: Model to compute forces and energies
        state: Current system state
        dt: Integration timestep
        kT: Target temperature
        external_pressure: Target external pressure, scalar or [n_systems]
        chain_steps: Chain integration substeps per half step, for both chains.
            Defaults to 2.
        sy_steps: Suzuki-Yoshida steps per substep, 1, 3, 5 or 7. Defaults to 3.

    Returns:
        NPTNoseHooverTriclinicState: Updated state after complete integration step

    Raises:
        ValueError: If ``external_pressure`` is a stress tensor

    References:
        .. [11] Martyna, G. J., Tobias, D. J., & Klein, M. L. "Constant pressure
           molecular dynamics algorithms." J. Chem. Phys. 101(5), 4177-4189 (1994).
        .. [3] Martyna, G. J., et al. "Explicit reversible integrators for extended
           systems dynamics." Mol. Phys. 87(5), 1117-1157 (1996).
    """
    if torch.as_tensor(external_pressure).ndim > 1:
        shape = tuple(torch.as_tensor(external_pressure).shape)
        raise ValueError(
            "npt_nose_hoover_triclinic_step takes a hydrostatic external_pressure, "
            f"scalar or [n_systems], got shape {shape}"
        )
    return _npt_nose_hoover_step(
        state,
        model,
        dt=dt,
        kT=kT,
        external_pressure=external_pressure,
        chain_steps=chain_steps,
        sy_steps=sy_steps,
        update_masses_fn=_npt_nose_hoover_triclinic_update_masses,
        barostat_half_step_fn=_npt_nose_hoover_triclinic_barostat_half_step,
        inner_step_fn=_npt_nose_hoover_triclinic_inner_step,
    )


def npt_nose_hoover_triclinic_invariant(
    state: NPTNoseHooverTriclinicState,
    kT: torch.Tensor,
    external_pressure: torch.Tensor,
) -> torch.Tensor:
    """Conserved energy of fully flexible NPT Nose-Hoover dynamics.

    Sum of the potential and kinetic energy, the energy of the thermostat chain (DOF
    3N - 3) and of the barostat chains (DOF 1 each), the PV work and the cell
    kinetic energy Tr(p_g^T·p_g)/(2W).

    Args:
        state: Current state of the NPT simulation system.
        kT: Target thermal energy (Boltzmann constant x temperature).
        external_pressure: Target external pressure of the system.

    Returns:
        torch.Tensor: The conserved quantity (extended Hamiltonian) per system
            [n_systems].
    """
    cell_KE = torch.square(state.cell_momentum).sum(dim=(-2, -1)) / (2 * state.cell_mass)
    e_tot = state.energy + _kinetic_energy(state)
    e_tot += _chain_energy(state.thermostat, kT, state.get_number_of_degrees_of_freedom())
    n_components = state.barostat.positions.shape[1]
    barostat = _flatten_barostat(state.barostat)
    component_kT = _system_tensor("kT", kT, state).repeat_interleave(n_components)
    barostat_energy = _chain_energy(barostat, component_kT, barostat.degrees_of_freedom)
    e_tot += barostat_energy.unflatten(0, (state.n_systems, -1)).sum(dim=-1)
    e_tot += external_pressure * state.volume
    return e_tot + cell_KE


@dataclass(kw_only=True)
class NPTCRescaleState(NPTState):
    """State for NPT ensemble with a stochastic cell rescaling barostat.

    Attributes:
        isothermal_compressibility (torch.Tensor): Compressibility [n_systems]
        tau_p (torch.Tensor): Barostat relaxation time [n_systems]
        initial_cell (torch.Tensor): Reference cell [n_systems, 3, 3]
        initial_cell_inv (torch.Tensor): Inverse of the reference cell
            [n_systems, 3, 3]
        initial_volume (torch.Tensor): Volume of the reference cell [n_systems]
    """

    isothermal_compressibility: torch.Tensor
    tau_p: torch.Tensor
    initial_cell: torch.Tensor
    initial_cell_inv: torch.Tensor
    initial_volume: torch.Tensor

    _system_attributes: ClassVar[set[str]] = {
        "isothermal_compressibility",
        "tau_p",
        "initial_cell",
        "initial_cell_inv",
        "initial_volume",
    }

    momentum_conserving: ClassVar[bool] = True


def rotate_gram_schmidt(box: torch.Tensor) -> torch.Tensor:
    """Convert a batch of 3x3 box matrices into lower-triangular form.

    Args:
        box (torch.Tensor): shape [n_systems, 3, 3]

    Returns:
        torch.Tensor: shape [n_systems, 3, 3] lower-triangular boxes
    """
    out = torch.zeros_like(box)
    # Columns (a, b, c) correspond to box vectors in column form
    a, b, c = box[:, :, 0], box[:, :, 1], box[:, :, 2]

    out[:, 0, 0] = torch.norm(a, dim=1)
    out[:, 1, 0] = torch.sum(a * b, dim=1) / out[:, 0, 0]
    out[:, 1, 1] = torch.sqrt(torch.sum(b * b, dim=1) - out[:, 1, 0] ** 2)
    out[:, 2, 0] = torch.sum(a * c, dim=1) / out[:, 0, 0]
    out[:, 2, 1] = (torch.sum(b * c, dim=1) - out[:, 2, 0] * out[:, 1, 0]) / out[:, 1, 1]
    out[:, 2, 2] = torch.sqrt(
        torch.sum(c * c, dim=1) - out[:, 2, 0] ** 2 - out[:, 2, 1] ** 2
    )
    return out


def batch_matrix_vector(matrices: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Multiply matrices [n, d, d] with vectors [n, d], giving [n, d]."""
    return torch.matmul(matrices, vectors.unsqueeze(-1)).squeeze(-1)


def _compute_deviatoric_correction(
    cell: torch.Tensor,
    volume: torch.Tensor,
    initial_cell_inv: torch.Tensor,
    initial_volume: torch.Tensor,
    external_pressure_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute deviatoric pressure correction for non-hydrostatic external stress.

    Follows the algorithm from Bussi's crescale reference implementation:
    projects the deviatoric part of the external stress through the reference
    cell frame.

    Args:
        cell: Current cell matrix, shape [n_systems, 3, 3]
        volume: Current volume, shape [n_systems]
        initial_cell_inv: Inverse of initial cell, shape [n_systems, 3, 3]
        initial_volume: Initial volume, shape [n_systems]
        external_pressure_tensor: Full external pressure tensor [n_systems, 3, 3]

    Returns:
        pressure_hydro: Hydrostatic pressure scalar [n_systems]
        pressure_dev: Deviatoric pressure correction [n_systems, 3, 3]
        trace_pressure_dev: Trace of pressure_dev [n_systems]
    """
    pressure_hydro = torch.einsum("bii->b", external_pressure_tensor) / 3
    I = torch.eye(3, device=cell.device, dtype=cell.dtype)  # noqa: E741
    stress_dev = external_pressure_tensor - pressure_hydro[:, None, None] * I.expand_as(
        external_pressure_tensor
    )
    # Project to reference coordinates: sigma = V0 * h0_inv @ stress_dev @ h0_inv^T
    sigma = initial_volume[:, None, None] * (
        initial_cell_inv @ stress_dev @ initial_cell_inv.transpose(-2, -1)
    )
    # Symmetrize and project back: pressure_dev = h @ 0.5*(sigma+sigma^T) @ h^T / V
    sigma_sym = 0.5 * (sigma + sigma.transpose(-2, -1))
    pressure_dev = cell @ sigma_sym @ cell.transpose(-2, -1) / volume[:, None, None]
    trace_pressure_dev = torch.einsum("bii->b", pressure_dev)
    return pressure_hydro, pressure_dev, trace_pressure_dev


def _instantaneous_pressure(
    state: NPTCRescaleState, volume: torch.Tensor
) -> torch.Tensor:
    """Pressure tensor [n_systems, 3, 3] with the instantaneous kinetic energy."""
    return ts.quantities.compute_instantaneous_pressure_tensor(
        momenta=state.momenta,
        masses=state.masses,
        system_idx=state.system_idx,
        stress=state.stress,
        volumes=volume,
    )


def _crescale_sqrt_volume_half_step(
    state: NPTCRescaleState,
    volume: torch.Tensor,
    external_pressure: torch.Tensor,
    trace_P_int: torch.Tensor,
    kT: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    """Change of sqrt(V) over dt/2 from the C-Rescale volume SDE (Eq. 7 of [6])."""
    beta, tau_p = state.isothermal_compressibility, state.tau_p
    prefactor = beta * torch.sqrt(volume) / (2 * tau_p)
    prefactor_random = torch.sqrt(kT * beta * dt / (4 * tau_p))
    noise = _randn_for_state(state, volume.shape)
    drift = external_pressure - trace_P_int / 3 - kT / (2 * volume)
    return -prefactor * drift * dt / 2 + prefactor_random * noise


def _crescale_triclinic_scaling(
    state: NPTCRescaleState,
    volume: torch.Tensor,
    external_pressure: torch.Tensor,
    P_drive: torch.Tensor,
    trace_P_int: torch.Tensor,
    kT: torch.Tensor,
    dt: torch.Tensor,
) -> torch.Tensor:
    """Cell scaling matrix μ = μ_dev·(V'/V)^(1/3) of a triclinic C-Rescale step.

    Propagates sqrt(V) for dt/2, draws the volume-preserving deformation μ_dev
    driven by the traceless part of P_drive, then propagates sqrt(V) for dt/2.
    """
    sqrt_vol = torch.sqrt(volume)
    new_sqrt_volume = sqrt_vol + _crescale_sqrt_volume_half_step(
        state, volume, external_pressure, trace_P_int, kT, dt
    )
    beta, tau_p = state.isothermal_compressibility, state.tau_p
    I = torch.eye(3, device=state.device, dtype=state.dtype).expand_as(P_drive)  # noqa: E741
    trace_P_drive = torch.einsum("bii->b", P_drive)
    a_tilde = (beta / (3 * tau_p))[:, None, None] * (
        P_drive - trace_P_drive[:, None, None] / 3 * I
    )
    prefactor_random_matrix = (
        torch.sqrt(2 * beta * kT * dt / (3 * tau_p)) / new_sqrt_volume
    )
    random_matrix = _randn_for_state(state, (state.n_systems, 3, 3))
    random_matrix_tilde = (
        random_matrix - torch.einsum("bii->b", random_matrix)[:, None, None] / 3 * I
    )
    deformation_matrix = tsm.matrix_exp(
        a_tilde * dt.view(-1, 1, 1)
        + prefactor_random_matrix[:, None, None] * random_matrix_tilde
    )
    # rotate_gram_schmidt gives R^T of mu = QR; R keeps upper-triangular cells that way
    deformation_matrix = rotate_gram_schmidt(deformation_matrix).mT
    new_sqrt_volume = new_sqrt_volume + _crescale_sqrt_volume_half_step(
        state, volume, external_pressure, trace_P_int, kT, dt
    )
    return deformation_matrix * torch.pow(new_sqrt_volume / sqrt_vol, 2 / 3).view(
        -1, 1, 1
    )


def _crescale_triclinic_barostat_step(
    state: NPTCRescaleState,
    kT: torch.Tensor,
    dt: torch.Tensor,
    external_pressure: torch.Tensor,
) -> NPTCRescaleState:
    volume = state.volume
    P_int = _instantaneous_pressure(state, volume)
    trace_P_int = torch.einsum("bii->b", P_int)

    # Deviatoric correction for non-hydrostatic external stress
    effective_p_ext, P_drive = external_pressure, P_int
    if external_pressure.ndim >= 2:
        ext_p_tensor = external_pressure.expand(state.n_systems, 3, 3)
        pressure_hydro, pressure_dev, trace_pressure_dev = _compute_deviatoric_correction(
            cell=state.cell,
            volume=volume,
            initial_cell_inv=state.initial_cell_inv,
            initial_volume=state.initial_volume,
            external_pressure_tensor=ext_p_tensor,
        )
        effective_p_ext = pressure_hydro + trace_pressure_dev / 3
        # Driving force: traceless part of (P_int - pressure_dev)
        P_drive = P_int - pressure_dev

    rscaling = _crescale_triclinic_scaling(
        state, volume, effective_p_ext, P_drive, trace_P_int, kT, dt
    )
    vscaling = torch.inverse(rscaling).transpose(-2, -1)

    # Update positions and momenta (barostat + half momentum step)
    state.positions = batch_matrix_vector(
        rscaling[state.system_idx], state.positions
    ) + batch_matrix_vector(
        (vscaling + rscaling)[state.system_idx], state.momenta
    ) * _per_atom(dt, state).unsqueeze(-1) / (2 * state.masses.unsqueeze(-1))
    state.momenta = batch_matrix_vector(vscaling[state.system_idx], state.momenta)
    # Left multiply: rscaling @ cell preserves fractional coordinates
    state.cell = rscaling @ state.cell
    return state


def compute_average_pressure_tensor(
    *,
    degrees_of_freedom: torch.Tensor,
    kT: torch.Tensor,
    stress: torch.Tensor,
    volumes: torch.Tensor,
) -> torch.Tensor:
    """Internal pressure tensor with the equipartition kinetic energy [n_systems, 3, 3].

    Args:
        degrees_of_freedom (torch.Tensor): Degrees of freedom of
            the system, shape (n_systems,)
        kT (torch.Tensor): Thermal energy (k_B * T), shape (n_systems,)
        stress (torch.Tensor): Stress tensor of the system, shape (n_systems, 3, 3)
        volumes (torch.Tensor): Volumes of the systems, shape (n_systems,)
    """
    prefactor = degrees_of_freedom * kT / volumes
    identity = torch.eye(3, device=stress.device, dtype=stress.dtype)
    return prefactor[:, None, None] * identity.expand(stress.shape[0], 3, 3) - stress


def _crescale_triclinic_average_barostat_step(
    state: NPTCRescaleState,
    kT: torch.Tensor,
    dt: torch.Tensor,
    external_pressure: torch.Tensor,
) -> NPTCRescaleState:
    volume = state.volume
    P_int = compute_average_pressure_tensor(
        degrees_of_freedom=state.get_number_of_degrees_of_freedom().to(state.dtype) / 3,
        kT=kT,
        stress=state.stress,
        volumes=volume,
    )
    trace_P_int = torch.einsum("bii->b", P_int)
    rscaling = _crescale_triclinic_scaling(
        state, volume, external_pressure, P_int, trace_P_int, kT, dt
    )

    # Scale only positions (barostat + half momentum step)
    identity = torch.eye(3, device=state.device, dtype=state.dtype).expand_as(rscaling)
    state.positions = batch_matrix_vector(
        rscaling[state.system_idx], state.positions
    ) + batch_matrix_vector(
        (identity + rscaling)[state.system_idx], state.momenta
    ) * _per_atom(dt, state).unsqueeze(-1) / (2 * state.masses.unsqueeze(-1))
    # Left multiply: rscaling @ cell preserves fractional coordinates
    state.cell = rscaling @ state.cell
    return state


def _crescale_isotropic_barostat_step(
    state: NPTCRescaleState,
    kT: torch.Tensor,
    dt: torch.Tensor,
    external_pressure: torch.Tensor,
) -> NPTCRescaleState:
    volume = state.volume
    P_int = _instantaneous_pressure(state, volume)
    beta, tau_p = state.isothermal_compressibility, state.tau_p
    sqrt_vol = torch.sqrt(volume)
    trace_P_int = torch.einsum("bii->b", P_int)
    prefactor_random = torch.sqrt(kT * beta * dt / (4 * tau_p))
    prefactor = beta * sqrt_vol / (2 * tau_p)
    change_sqrt_vol = -prefactor * (
        external_pressure - trace_P_int / 3 - kT / (2 * volume)
    ) * dt + math.sqrt(2) * prefactor_random * _randn_for_state(state, sqrt_vol.shape)
    new_sqrt_volume = sqrt_vol + change_sqrt_vol

    # Update positions and momenta (barostat + half momentum step)
    # SI (S13ab): notice there is a typo in the SI where q_i(t)
    # should be scaled as well by rscaling
    rscaling = torch.pow((new_sqrt_volume / sqrt_vol), 2 / 3).unsqueeze(-1)
    state.positions = rscaling[state.system_idx] * state.positions + (
        rscaling + 1 / rscaling
    )[state.system_idx] * state.momenta * (0.5 * _per_atom(dt, state)).unsqueeze(-1) / (
        state.masses.unsqueeze(-1)
    )
    state.momenta = (1 / rscaling)[state.system_idx] * state.momenta
    state.cell = rscaling.unsqueeze(-1) * state.cell
    return state


def _crescale_step(
    state: NPTCRescaleState,
    model: ModelInterface,
    barostat_step: Callable[
        [NPTCRescaleState, torch.Tensor, torch.Tensor, torch.Tensor], NPTCRescaleState
    ],
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PressureArg,
    tau: TimeArg | None,
) -> NPTCRescaleState:
    """C-Rescale step with Trotter splitting, tau defaulting to dt.

    V-Rescale(dt/2) -> B(dt/2) -> Barostat(dt) -> Force eval -> B(dt/2) ->
    V-Rescale(dt/2)
    """
    device, dtype = state.device, state.dtype
    dt = torch.as_tensor(dt, device=device, dtype=dtype)
    kT = torch.as_tensor(kT, device=device, dtype=dtype)
    external_pressure = torch.as_tensor(external_pressure, device=device, dtype=dtype)
    tau = torch.as_tensor(dt if tau is None else tau, device=device, dtype=dtype)
    takes_stress = barostat_step is _crescale_triclinic_barostat_step
    _check_system_shape(
        "external_pressure", external_pressure, state.n_systems, 2 if takes_stress else 0
    )

    state = _vrescale_update(state, tau, kT, dt / 2)
    state = momentum_step(state, dt / 2)
    state = barostat_step(state, kT, dt, external_pressure)
    state = _update_from_model(state, model)
    state = momentum_step(state, dt / 2)
    return _vrescale_update(state, tau, kT, dt / 2)


@dcite("10.1063/5.0020514")
@dcite("10.3390/app12031139")
def npt_crescale_triclinic_step(
    state: NPTCRescaleState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemStressArg,
    tau: PerSystemTimeArg | None = None,
) -> NPTCRescaleState:
    r"""Perform one NPT integration step with anisotropic stochastic cell rescaling.

    Implements the anisotropic C-Rescale barostat from Del Tatto et al.
    (2022) [7]_ extending the isotropic scheme of Bernetti & Bussi (2020) [6]_.
    Cell lengths and angles can change independently. Uses instantaneous kinetic
    energy. Both positions and momenta are scaled.

    **Trotter splitting:**

    V-Rescale(dt/2) -> B(dt/2) -> Barostat(dt) -> Force eval -> B(dt/2) ->
    V-Rescale(dt/2)

    **Barostat sub-steps** (3-step volume + deformation update):

    Step 1 -- Propagate :math:`\sqrt{V}` for :math:`\Delta t/2` (same SDE as
    isotropic, Eq. 7 of [6]_):

    .. math::

        \Delta\lambda = -\frac{\beta_T\lambda}{2\tau_p}
            \left(P_0 - \frac{\text{Tr}(\mathbf{P}_{\text{int}})}{3}
            - \frac{k_BT}{2V}\right)\frac{\Delta t}{2}
            + \sqrt{\frac{k_BT\beta_T\Delta t}{4\tau_p}}\;R

    Step 2 -- Compute deviatoric deformation matrix:

    .. math::

        \tilde{\mathbf{A}} &= \frac{\beta_T}{3\tau_p}
            \left(\mathbf{P}_{\text{int}}
            - \frac{\text{Tr}(\mathbf{P}_{\text{int}})}{3}\,\mathbf{I}\right) \\
        \boldsymbol{\mu}_{\text{dev}} &= \exp\bigl(\tilde{\mathbf{A}}\,\Delta t
            + \sigma\,\tilde{\mathbf{R}}\bigr)

    where :math:`\sigma = \sqrt{2\beta_T k_BT\Delta t/(3\tau_p)}\;/\;\sqrt{V'}`
    and :math:`\tilde{\mathbf{R}}` is a traceless random matrix.

    Step 3 -- Propagate :math:`\sqrt{V}` for :math:`\Delta t/2` (same as step 1).

    **Total scaling and update:**

    .. math::

        \boldsymbol{\mu} &= \boldsymbol{\mu}_{\text{dev}}
            \cdot (V'/V)^{1/3} \\
        \mathbf{r}_i &\leftarrow \boldsymbol{\mu}\,\mathbf{r}_i
            + (\boldsymbol{\mu}^{-T} + \boldsymbol{\mu})\,
            \frac{\mathbf{p}_i}{2m_i}\,\Delta t \\
        \mathbf{p}_i &\leftarrow \boldsymbol{\mu}^{-T}\,\mathbf{p}_i \\
        \mathbf{h} &\leftarrow \boldsymbol{\mu}\,\mathbf{h}

    **Variable mapping (equation -> code):**

    ============================================  ================================
    Equation symbol                               Code variable
    ============================================  ================================
    :math:`V`             (volume)                ``volume``
    :math:`\lambda`       (:math:`\sqrt{V}`)      ``sqrt_vol``
    :math:`\beta_T`       (compressibility)       ``state.isothermal_compressibility``
    :math:`\tau_p`        (barostat relax. time)  ``state.tau_p``
    :math:`P_0`           (target pressure)       ``external_pressure``
    :math:`\mathbf{P}_{\text{int}}` (press. tensor) ``P_int``
    :math:`\tilde{\mathbf{A}}`  (deviator drive)  ``a_tilde``
    :math:`\boldsymbol{\mu}_{\text{dev}}`         ``deformation_matrix``
    :math:`\boldsymbol{\mu}`  (total scaling)     ``rscaling``
    :math:`\boldsymbol{\mu}^{-T}` (mom. scaling)  ``vscaling``
    :math:`\tilde{\mathbf{R}}`  (traceless noise)  ``random_matrix_tilde``
    :math:`\sigma`        (noise prefactor)       ``prefactor_random_matrix``
    :math:`k_BT`          (thermal energy)        ``kT``
    :math:`\Delta t`      (timestep)              ``dt``
    :math:`\tau`          (thermostat relax.)     ``tau`` (V-Rescale)
    ============================================  ================================

    Args:
        model: Model to compute forces and energies
        state: Current system state
        dt: Integration timestep
        kT: Target temperature
        external_pressure: Target external pressure, scalar or [n_systems] (so
            shape [3] is one pressure per system for 3 systems, unlike the (x, y, z)
            pressure of :func:`npt_langevin_anisotropic_step`), or a stress of shape
            [3, 3] or [1, 3, 3] (shared by all systems) or [n_systems, 3, 3]
        tau: V-Rescale thermostat relaxation time. If None, defaults to dt

    Returns:
        NPTCRescaleState: Updated state after one integration step

    References:
        .. [7] Del Tatto, V., et al. "Molecular dynamics of solids at constant
           pressure and stress using anisotropic stochastic cell rescaling."
           Applied Sciences 12(3), 1139 (2022).
        .. [6] Bernetti, M. & Bussi, G. "Pressure control using stochastic cell
           rescaling." J. Chem. Phys. 153, 114107 (2020).
    """
    return _crescale_step(
        state,
        model,
        _crescale_triclinic_barostat_step,
        dt=dt,
        kT=kT,
        external_pressure=external_pressure,
        tau=tau,
    )


@dcite("10.1063/5.0020514")
@dcite("10.3390/app12031139")
def npt_crescale_triclinic_average_step(
    state: NPTCRescaleState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemPressureArg,
    tau: PerSystemTimeArg | None = None,
) -> NPTCRescaleState:
    """Perform one NPT step with triclinic cell rescaling and average kinetic energy.

    Same Trotter splitting and arguments as :func:`npt_crescale_triclinic_step`, but
    the pressure uses the average kinetic energy from the equipartition theorem and
    only positions are scaled with the cell. Only isotropic external stress is
    allowed: ``external_pressure`` is a scalar or [n_systems], not a stress. Time
    reversible. Inspired by
    https://github.com/bussilab/crescale/blob/master/simplemd_anisotropic/simplemd.cpp
    """
    return _crescale_step(
        state,
        model,
        _crescale_triclinic_average_barostat_step,
        dt=dt,
        kT=kT,
        external_pressure=external_pressure,
        tau=tau,
    )


@dcite("10.1063/5.0020514")
def npt_crescale_isotropic_step(
    state: NPTCRescaleState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemPressureArg,
    tau: PerSystemTimeArg | None = None,
) -> NPTCRescaleState:
    r"""Perform one NPT integration step with isotropic stochastic cell rescaling.

    Implements isotropic C-Rescale from Bernetti & Bussi (2020) [6]_.
    Cell shape is preserved; cell lengths are scaled equally.

    **Trotter splitting:**

    V-Rescale(dt/2) -> B(dt/2) -> Barostat(dt) -> Force eval -> B(dt/2) ->
    V-Rescale(dt/2)

    **Isotropic volume SDE** (Eq. 7 of [6]_, using :math:`\lambda = \sqrt{V}`):

    .. math::

        d\lambda = -\frac{\beta_T\lambda}{2\tau_p}
            \left(P_0 - \frac{\text{Tr}(\mathbf{P}_{\text{int}})}{3}
            - \frac{k_BT}{2V}\right) dt
            + \sqrt{\frac{k_BT\,\beta_T}{2\tau_p}}\;dW

    where :math:`\beta_T` is the isothermal compressibility and
    :math:`\mathbf{P}_{\text{int}}` is the instantaneous pressure tensor
    (including the kinetic contribution).

    **Position and momentum scaling** (SI Eqs. S13a-b of [6]_, corrected):

    .. math::

        \mathbf{r}_i &\leftarrow \mu\,\mathbf{r}_i
            + (\mu + \mu^{-1})\,\frac{\mathbf{p}_i}{2m_i}\,\Delta t \\
        \mathbf{p}_i &\leftarrow \mu^{-1}\,\mathbf{p}_i \\
        \mathbf{h} &\leftarrow \mu\,\mathbf{h}

    where :math:`\mu = (V'/V)^{1/3}` is the isotropic scaling factor and
    :math:`\mathbf{h}` is the cell matrix.

    **Variable mapping (equation -> code):**

    ============================================  ================================
    Equation symbol                               Code variable
    ============================================  ================================
    :math:`V`             (volume)                ``volume``
    :math:`\lambda`       (:math:`\sqrt{V}`)      ``sqrt_vol``
    :math:`\beta_T`       (compressibility)       ``state.isothermal_compressibility``
    :math:`\tau_p`        (barostat relax. time)  ``state.tau_p``
    :math:`P_0`           (target pressure)       ``external_pressure``
    :math:`\mathbf{P}_{\text{int}}` (press. tensor) ``P_int``
    :math:`\text{Tr}(\mathbf{P}_{\text{int}})`   ``trace_P_int``
    :math:`\mu`           (scaling factor)        ``rscaling``
    :math:`k_BT`          (thermal energy)        ``kT``
    :math:`\Delta t`      (timestep)              ``dt``
    :math:`\tau`          (thermostat relax.)     ``tau`` (V-Rescale)
    ============================================  ================================

    Args:
        model: Model to compute forces and energies
        state: Current system state
        dt: Integration timestep
        kT: Target temperature
        external_pressure: Target external pressure, scalar or [n_systems]
        tau: V-Rescale thermostat relaxation time. If None, defaults to dt

    Returns:
        NPTCRescaleState: Updated state after one integration step

    References:
        .. [6] Bernetti, M. & Bussi, G. "Pressure control using stochastic cell
           rescaling." J. Chem. Phys. 153, 114107 (2020). Note: SI Eq. S13a has a
           typo (positions must also be scaled by mu).
    """
    return _crescale_step(
        state,
        model,
        _crescale_isotropic_barostat_step,
        dt=dt,
        kT=kT,
        external_pressure=external_pressure,
        tau=tau,
    )


def npt_crescale_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    tau_p: PerSystemTimeArg | None = None,
    isothermal_compressibility: PerSystemInversePressureArg | None = None,
) -> NPTCRescaleState:
    """Initialize the NPT cell rescaling state.

    Only allows isotropic external stress, but can run both isotropic and
    triclinic cell rescaling.

    A ``state`` that is already an ``NPTCRescaleState``, e.g. the result of an earlier
    run, keeps its reference cell. To seed the RNG set ``state.rng = seed`` before
    calling.

    Args:
        state: Initial system state as SimState containing positions, masses,
            cell, and PBC information
        model (ModelInterface): Model to compute forces and energies
        kT: Target temperature in energy units
        dt: Integration timestep
        tau_p: Barostat relaxation time. Controls how quickly pressure equilibrates.
            Defaults to 1000*dt.
        isothermal_compressibility: Isothermal compressibility of the system.
            Defaults to 1e-6 bar^-1, typical of metals.
    """
    dt = torch.as_tensor(dt, device=state.device, dtype=state.dtype)
    if tau_p is None:
        tau_p = 1000 * dt  # 1ps for dt=1fs
    if isothermal_compressibility is None:
        isothermal_compressibility = 1e-6 / MetalUnits.pressure
    cell_fields: dict[str, torch.Tensor] = {}
    if not isinstance(state, NPTCRescaleState):  # else its reference cell carries over
        initial_cell = state.cell.clone()
        cell_fields = {
            "initial_cell": initial_cell,
            "initial_cell_inv": torch.inverse(initial_cell),
            "initial_volume": state.volume,  # for the deviatoric correction
        }
    return _init_md_state(
        NPTCRescaleState,
        state,
        model,
        kT,
        tau_p=_system_tensor("tau_p", tau_p, state),
        isothermal_compressibility=_system_tensor(
            "isothermal_compressibility", isothermal_compressibility, state
        ),
        **cell_fields,
    )
