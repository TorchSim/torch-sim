"""Implementations of NPT integrators."""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Literal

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
        cell_positions (torch.Tensor): Strain, [n_systems] (isotropic),
            [n_systems, 3] (anisotropic) or [n_systems, 6] (triclinic)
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


@dataclass(kw_only=True)
class NPTLangevinTriclinicState(_NPTLangevinState):
    """State for NPT Langevin dynamics with independent cell lengths and angles.

    The cell is h = exp(ε)·h₀, with a symmetric logarithmic strain ε whose components
    in the orthonormal basis of :func:`_cell_basis` are ``cell_positions``
    [n_systems, 6]: xx, yy, zz, √2·xy, √2·yz and √2·zx. In this basis, equal noise on
    all six components favors no direction.
    """

    @property
    def current_cell(self) -> torch.Tensor:
        """Compute cell from strain: cell = exp(ε) · reference_cell."""
        return tsm.matrix_exp(self.log_strain(self.cell_positions)) @ self.reference_cell

    def log_strain(self, cell_positions: torch.Tensor) -> torch.Tensor:
        """Symmetric strain [n_systems, 3, 3] of the components [n_systems, 6]."""
        return torch.einsum("sk,kij->sij", cell_positions, _cell_basis(6, self))


def _like_strain(values: torch.Tensor, state: _NPTLangevinState) -> torch.Tensor:
    """Reshape scalar or per-system values to broadcast against the strain."""
    if values.ndim == 0:
        return values
    return values.reshape(-1, *[1] * (state.cell_positions.ndim - 1))


def _cell_mass(state: SimState, kT: torch.Tensor, b_tau: torch.Tensor) -> torch.Tensor:
    """Barostat mass (N + 1)·kT·τ_b², setting how fast the cell can change."""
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
    the time step term by 2·s/(s+1). For a triclinic cell, s is the matrix
    exp(ε_new)·exp(-ε_old), since successive strains need not commute. Call after
    updating ``state.cell_positions``.
    """
    M_2 = 2 * state.masses.unsqueeze(-1)  # (n_atoms, 1)
    alpha_atoms = state.alpha[state.system_idx]
    dt_atoms = _per_atom(dt, state)
    b = 1 / (1 + ((alpha_atoms * dt_atoms) / (2 * state.masses)))

    c_2 = b.unsqueeze(-1) * dt_atoms.unsqueeze(-1)
    c_3 = (
        state.velocities
        + dt_atoms.unsqueeze(-1) * state.forces / M_2
        + particle_beta / M_2
    )
    if isinstance(state, NPTLangevinTriclinicState):
        scale = tsm.matrix_exp(state.log_strain(state.cell_positions))
        scale = scale @ tsm.matrix_exp(-state.log_strain(eps_old))
        eye = torch.eye(3, device=state.device, dtype=state.dtype)
        drift = torch.linalg.solve(scale + eye, 2 * scale)
        positions = batch_matrix_vector(scale[state.system_idx], state.positions)
        positions = positions + batch_matrix_vector(drift[state.system_idx], c_2 * c_3)
    else:
        scale = torch.exp(state.cell_positions - eps_old)[state.system_idx]
        scale = scale.reshape(state.n_atoms, -1)  # (n_atoms, 1) or (n_atoms, 3)
        positions = scale * state.positions + (2 * scale / (scale + 1)) * c_2 * c_3
    state.set_constrained_positions(positions)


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


def _triclinic_cell_force(
    state: NPTLangevinTriclinicState,
    external_pressure: torch.Tensor,
    kT: torch.Tensor,
) -> torch.Tensor:
    """Force on the strain components in eV [n_systems, 6].

    A strain change δε stretches the cell by δU·U⁻¹ with U = exp(ε), and the pressure
    excess P does the work V·P:(δU·U⁻¹) on it. With δU = L(ε, δε), the Fréchet
    derivative of the exponential, the force is the symmetric part of V·L(ε, P)·U⁻¹,
    which is V·P at ε = 0.
    The kinetic pressure N·kT/V at the target kT (scalar or [n_systems]) only adds
    N·kT to the diagonal. ``external_pressure`` has shape [n_systems, 3, 3].
    """
    strain = state.log_strain(state.cell_positions)
    drive = -(state.stress + external_pressure)
    # BE and no finite check: no host sync, and a diverged system only affects itself
    _, work = tsm.expm_frechet(strain, drive, method="BE", check_finite=False)
    # multiplied by the volume last: a large drive costs matrix_exp precision
    work = state.volume[:, None, None] * (work @ tsm.matrix_exp(-strain))
    n_atoms = state.n_atoms_per_system.to(dtype=state.dtype)
    eye = torch.eye(3, device=state.device, dtype=state.dtype)
    force = work + (n_atoms * kT)[:, None, None] * eye
    # projecting on the symmetric basis takes the symmetric part
    return torch.einsum("sij,kij->sk", force, _cell_basis(6, state))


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
        cell_masses=_cell_mass(state, kT, b_tau),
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
    state.cell_masses = _cell_mass(state, kT, state.b_tau)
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


def npt_langevin_triclinic_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    alpha: PerSystemInverseTimeArg | None = None,
    cell_alpha: PerSystemInverseTimeArg | None = None,
    b_tau: PerSystemTimeArg | None = None,
) -> NPTLangevinTriclinicState:
    """Initialize NPT Langevin state with independent cell lengths and angles.

    Meant for solids: nothing restores the shape of a liquid's or gas's cell, which
    tilts without bound. To seed the RNG set ``state.rng = seed`` before calling.

    Args:
        state: SimState containing positions, masses, cell, pbc
        model: Model computing energy, forces, stress
        kT: Target temperature in energy units
        dt: Integration timestep
        alpha: Particle friction. Defaults to 1/(5·dt).
        cell_alpha: Cell friction. Defaults to 1/(30·dt).
        b_tau: Barostat time constant. Defaults to 300·dt.

    Returns:
        NPTLangevinTriclinicState with zero strain
    """
    _warn_if_constrained(state, "NPT Langevin")
    return _npt_langevin_init(
        NPTLangevinTriclinicState,
        state,
        model,
        kT=kT,
        dt=dt,
        alpha=alpha,
        cell_alpha=cell_alpha,
        b_tau=b_tau,
        strain_shape=(state.n_systems, 6),
    )


@dcite("10.1063/1.4901303")
def npt_langevin_triclinic_step(
    state: NPTLangevinTriclinicState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemStressArg,
) -> NPTLangevinTriclinicState:
    r"""Perform one NPT Langevin step with independent cell lengths and angles.

    Extends the scheme of :func:`npt_langevin_anisotropic_step` from three to six cell
    degrees of freedom, like the LAMMPS ``fix press/langevin`` [5]_ with a triclinic
    cell, but as components of a symmetric logarithmic strain
    :math:`\boldsymbol{\varepsilon}`, so the cell never rotates or inverts.

    **Cell reconstruction**, with lattice vectors as columns:

    .. math::

        \mathbf{h} = e^{\boldsymbol{\varepsilon}}\,\mathbf{h}_0

    **Strain force**, the symmetric part of

    .. math::

        \mathbf{F}_\varepsilon = V\,L\bigl(\boldsymbol{\varepsilon},
            -\boldsymbol{\sigma} - \mathbf{P}_{\text{ext}}\bigr)\,
            e^{-\boldsymbol{\varepsilon}} + N k_B T\,\mathbf{I}

    where :math:`L` is the Fréchet derivative of the matrix exponential. This is exact at
    any strain. At zero strain it is the force of the anisotropic step, plus its
    off-diagonal counterpart.

    **Particle scaling:**

    .. math::

        \mathbf{r}_k \to e^{\boldsymbol{\varepsilon}^{n+1}}
            e^{-\boldsymbol{\varepsilon}^n}\,\mathbf{r}_k

    Args:
        state: Current NPT state
        model: Model computing energy, forces, stress
        dt: Integration timestep
        kT: Target temperature in energy units
        external_pressure: Target pressure, scalar or [n_systems] (so shape [3] is one
            pressure per system for 3 systems, unlike the (x, y, z) pressure of
            :func:`npt_langevin_anisotropic_step`), or a symmetric stress of shape
            [3, 3] or [1, 3, 3] (shared by all systems) or [n_systems, 3, 3],
            positive under compression. It acts along fixed Cartesian directions, so
            under a non-hydrostatic one the work depends on the path of the strain
            and the sampled distribution is only approximate.

    Returns:
        NPTLangevinTriclinicState: Updated state

    References:
        .. [5] LAMMPS fix press/langevin:
           https://docs.lammps.org/fix_press_langevin.html
    """
    device, dtype = state.device, state.dtype
    external_pressure = torch.as_tensor(external_pressure, device=device, dtype=dtype)
    _check_system_shape("external_pressure", external_pressure, state.n_systems, 2)
    if external_pressure.ndim < 2:
        eye = torch.eye(3, device=device, dtype=dtype)
        external_pressure = external_pressure.reshape(-1, 1, 1) * eye
    return _npt_langevin_step(
        state,
        model,
        dt=torch.as_tensor(dt, device=device, dtype=dtype),
        kT=torch.as_tensor(kT, device=device, dtype=dtype),
        external_pressure=external_pressure,
        cell_force_fn=_triclinic_cell_force,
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
class NPTNoseHooverState(NPTState):
    """State of NPT dynamics with Nose-Hoover chain thermostat and barostat.

    The cell h (``cell``, column vectors) moves as dh/dt = (p_g/W)·h, with a symmetric
    momentum p_g whose components are ``cell_momentum``. No step rotates the cell, but
    a product of steps can, so an upper-triangular cell does not stay upper-triangular.

    Attributes:
        cell_momentum (torch.Tensor): Momentum of each cell DOF [n_systems, n_cell_dof],
            with 1, 3 or 6 DOF for an isotropic, anisotropic or triclinic cell
        cell_mass (torch.Tensor): Mass W of the cell DOF [n_systems]
        barostat (NoseHooverChain): One chain per cell DOF, with variables
            [n_systems, n_cell_dof, chain_length]. All share the first one's ``tau``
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


def _cell_basis(n_cell_dof: int, state: SimState) -> torch.Tensor:
    """Orthonormal symmetric matrix of each cell DOF [n_cell_dof, 3, 3]."""
    eye = torch.eye(3, device=state.device, dtype=state.dtype)
    if n_cell_dof == 1:
        return eye[None] / math.sqrt(3)
    stretch = torch.diag_embed(eye)
    shear = stretch.roll(1, dims=-1)  # xy, yz and zx
    return torch.cat([stretch, (shear + shear.mT) * math.sqrt(0.5)])[:n_cell_dof]


def _exp_phi1(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """exp(A) and φ1(A) = A⁻¹·(exp(A) - 1), finite at A = 0, of matrices [n, d, d].

    They solve dx/dt = A·x + b over unit time: x ← exp(A)·x + φ1(A)·b. The series of φ1
    is exact to float64 rounding up to a norm of 0.3, where runs have long diverged.
    """
    phi1 = eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    for order in range(12, 1, -1):  # Horner scheme
        phi1 = eye + matrix @ phi1 / order
    return eye + matrix @ phi1, phi1


def npt_nose_hoover_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    cell_dof: Literal["isotropic", "anisotropic", "triclinic"] | None = None,
    chain_length: int = 3,
    t_tau: PerSystemTimeArg | None = None,
    b_tau: PerSystemTimeArg | None = None,
    momenta: PerAtomArg | None = None,
) -> NPTNoseHooverState:
    """Initialize the NPT Nose-Hoover state.

    Sets up separate Nose-Hoover chains for temperature and pressure control, the
    cell at rest, and momenta drawn from the Maxwell-Boltzmann distribution unless
    passed in.

    A ``state`` that is already an ``NPTNoseHooverState``, e.g. the result of an
    earlier run, keeps its cell momentum and chains, so the run continues as if it had
    not been interrupted. Another ``cell_dof`` restarts the cell at rest. To change the
    settings of such a state in :func:`~torch_sim.runners.integrate`, pass
    ``integrator=(npt_nose_hoover_init, npt_nose_hoover_step)``. To seed the RNG set
    ``state.rng = seed`` before calling.

    Args:
        state: Initial system state as SimState containing positions, masses,
            cell, and PBC information
        model (ModelInterface): Model to compute forces and energies
        kT: Target temperature in energy units
        dt: Integration timestep
        cell_dof: How the cell can change, the same for all systems: ``"isotropic"``
            (volume only), ``"anisotropic"`` (stretching along x, y and z) or
            ``"triclinic"`` (lengths and angles). Defaults to that of an
            ``NPTNoseHooverState``, else to ``"isotropic"``, which liquids need, as
            nothing restores the shape of their cell. Non-periodic axes change too.
        chain_length: Length of Nose-Hoover chains. Defaults to 3.
        t_tau: Thermostat relaxation time. Controls how quickly temperature
            equilibrates. Defaults to 10*dt
        b_tau: Barostat relaxation time. Controls how quickly pressure equilibrates.
            Defaults to 100*dt. Solids need about 1000*dt: the volume oscillates with
            a period of 2π·b_tau·sqrt(kT/(3·B·v)) for a bulk modulus B and a volume v
            per atom, which should stay above 20*dt, and the run diverges below 3*dt
        momenta: Initial momenta, sampled from Maxwell-Boltzmann if None

    Returns:
        NPTNoseHooverState: Initialized state
    """
    _warn_if_constrained(state, "NPT Nosé Hoover")
    device, dtype = state.device, state.dtype
    dt_tensor = torch.as_tensor(dt, device=device, dtype=dtype)
    kT_tensor = _system_tensor("kT", kT, state)
    t_tau_tensor = _system_tensor(
        "t_tau", 10 * dt_tensor if t_tau is None else t_tau, state
    )
    b_tau_tensor = _system_tensor(
        "b_tau", 100 * dt_tensor if b_tau is None else b_tau, state
    )
    n_cell_dof = {"isotropic": 1, "anisotropic": 3, "triclinic": 6}[
        cell_dof or "isotropic"
    ]
    if cell_dof is None and isinstance(state, NPTNoseHooverState):
        n_cell_dof = state.cell_momentum.shape[1]
    cell_momentum = kT_tensor.new_zeros(state.n_systems, n_cell_dof)
    barostat = nose_hoover_chain_init(
        torch.ones_like(cell_momentum),
        kT_tensor[:, None],
        b_tau_tensor[:, None],
        chain_length,
    )
    thermostat = nose_hoover_chain_init(
        momentum_conserving_dof(state), kT_tensor, t_tau_tensor, chain_length
    )
    if isinstance(state, NPTNoseHooverState):
        thermostat = _continue_chain(thermostat, state.thermostat)
        if state.cell_momentum.shape == cell_momentum.shape:
            barostat = _continue_chain(barostat, state.barostat)
            cell_momentum = state.cell_momentum.clone()

    return _init_md_state(
        NPTNoseHooverState,
        state,
        model,
        kT_tensor,
        momenta=momenta,
        cell_momentum=cell_momentum,
        cell_mass=_cell_mass(state, kT_tensor, b_tau_tensor),
        barostat=barostat,
        thermostat=thermostat,
    )


@dcite("10.1080/00268979600100761")
@dcite("10.1063/1.467468")
@dcite("10.1088/0305-4470/39/19/S18")
def npt_nose_hoover_step(
    state: NPTNoseHooverState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    external_pressure: PerSystemPressureArg,
    chain_steps: int = 2,
    sy_steps: int = 3,
) -> NPTNoseHooverState:
    r"""Perform an NPT step with Nose-Hoover chains on the particles and the cell.

    Implements the MTK (Martyna-Tobias-Klein) equations of motion of Martyna et al.
    (1994) [12]_ with the explicit reversible integrator of Martyna et al. (1996)
    [3]_ and Tuckerman et al. (2006) [10]_, under the hydrostatic
    ``external_pressure``.

    **Equations of motion**, without the friction of the chains:

    .. math::

        \dot{\mathbf{r}}_i &= \frac{\mathbf{p}_i}{m_i}
            + \frac{\mathbf{p}_g}{W}\,\mathbf{r}_i \\
        \dot{\mathbf{p}}_i &= \mathbf{F}_i
            - \frac{\mathbf{p}_g}{W}\,\mathbf{p}_i
            - \frac{1}{N_f}\frac{\text{Tr}(\mathbf{p}_g)}{W}\,\mathbf{p}_i \\
        \dot{\mathbf{h}} &= \frac{\mathbf{p}_g}{W}\,\mathbf{h} \\
        \dot{\mathbf{p}}_g &= \mathcal{P}\Bigl[
            V\,(\mathbf{P}_{\text{int}} - P_{\text{ext}}\mathbf{I})
            + \frac{1}{N_f}\sum_i \frac{\mathbf{p}_i^2}{m_i}\,\mathbf{I}\Bigr]

    where :math:`\mathbf{h}` is the cell with lattice vectors as columns,
    :math:`\mathbf{P}_{\text{int}} = \frac{1}{V}\sum_i
    \frac{\mathbf{p}_i\otimes\mathbf{p}_i}{m_i} - \boldsymbol{\sigma}` the internal
    pressure tensor, :math:`N_f = 3N - 3` the degrees of freedom,
    :math:`W = (N + 1)\,k_BT\,\tau_b^2` the cell mass and :math:`\mathcal{P}` the
    projection onto the cell DOF. For an isotropic cell these are Eqs. 1-6 of Tuckerman
    et al. with :math:`W_\epsilon = d\,W`.

    Each step applies half steps of the barostat chains, the thermostat chain, the cell
    momentum and the momenta, then a full step of positions and cell, then the same
    half steps in reverse order.

    Unlike MTK, :math:`N_f` excludes the 3 center-of-mass DOF, and each cell DOF has its
    own barostat chain: in a nearly harmonic solid the shear components barely exchange
    energy with anything else, so a single chain on the total cell kinetic energy takes
    tens of ps to heat them. The cell DOF are components in the lab frame, so
    trajectories, though not averages, depend on how the crystal is oriented in it.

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
        NPTNoseHooverState: Updated state after complete integration step

    References:
        .. [12] Martyna, G. J., Tobias, D. J., & Klein, M. L. "Constant pressure
           molecular dynamics algorithms." J. Chem. Phys. 101(5), 4177-4189 (1994).
        .. [10] Tuckerman, M. E., et al. "A Liouville-operator derived
           measure-preserving integrator for molecular dynamics simulations in the
           isothermal-isobaric ensemble." J. Phys. A 39(19), 5629 (2006).
        .. [3] Martyna, G. J., et al. "Explicit reversible integrators for extended
           systems dynamics." Mol. Phys. 87(5), 1117-1157 (1996).
    """
    external_pressure = torch.as_tensor(
        external_pressure, device=state.device, dtype=state.dtype
    )
    _check_system_shape("external_pressure", external_pressure, state.n_systems, 0)
    dt = _system_tensor("dt", dt, state)
    kT = _system_tensor("kT", kT, state)
    state.barostat = nose_hoover_chain_update_masses(state.barostat, kT[:, None])
    state.thermostat = nose_hoover_chain_update_masses(state.thermostat, kT)
    state.cell_mass = _cell_mass(state, kT, state.barostat.tau[:, 0])
    steps = {"chain_steps": chain_steps, "sy_steps": sy_steps}
    basis, system_idx = _cell_basis(state.cell_momentum.shape[1], state), state.system_idx
    n_dof = state.get_number_of_degrees_of_freedom().to(state.dtype)
    eye = torch.eye(3, device=state.device, dtype=state.dtype)
    dt_2 = (dt / 2).reshape(-1, 1, 1)
    dt_2_atoms = dt_2[system_idx, 0]

    # kinetic energies are computed fresh: a cached one goes stale when kT changes
    # the cell mass or anything changes the momenta between steps
    def barostat_half_step() -> None:
        cell_ke = torch.square(state.cell_momentum) / (2 * state.cell_mass[:, None])
        scale, state.barostat = nose_hoover_chain_half_step(
            cell_ke, state.barostat, kT[:, None], dt[:, None], **steps
        )
        state.cell_momentum = state.cell_momentum * scale

    def thermostat_half_step() -> None:
        scale, state.thermostat = nose_hoover_chain_half_step(
            _kinetic_energy(state), state.thermostat, kT, dt, **steps
        )
        state.momenta = state.momenta * scale[system_idx, None]

    def cell_force(momenta: torch.Tensor) -> torch.Tensor:
        """V·(P_int - P_ext·I) + (2K/N_f)·I projected onto the cell DOF."""
        outer = momenta[:, :, None] * (momenta / state.masses[:, None])[:, None]
        force = (-state.volume[:, None, None] * state.stress).index_add(
            0, system_idx, outer
        )
        hydrostatic = 2 * _kinetic_energy(state, momenta) / n_dof
        hydrostatic = hydrostatic - external_pressure * state.volume
        force = force + hydrostatic[:, None, None] * eye
        return torch.einsum("sij,kij->sk", force, basis)

    def transform(matrices: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
        """Multiply the vector of each atom by the matrix of its system."""
        return torch.einsum("nij,nj->ni", matrices[system_idx], vectors)

    barostat_half_step()
    thermostat_half_step()

    # the stress of the previous step is reused: positions and cell are unchanged
    cell_momentum = state.cell_momentum + dt_2[:, 0] * cell_force(state.momenta)
    cell_velocity = cell_momentum / state.cell_mass[:, None]
    cell_velocity = torch.einsum("sk,kij->sij", cell_velocity, basis)
    trace = cell_velocity.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    # dp/dt = F - (v_g + Tr(v_g)/N_f)·p over dt/2 and dr/dt = p/m + v_g·r over dt
    drag, kick = _exp_phi1(-dt_2 * (cell_velocity + (trace / n_dof)[:, None, None] * eye))
    stretch, drift = _exp_phi1(2 * dt_2 * cell_velocity)

    def momentum_half_step(momenta: torch.Tensor) -> torch.Tensor:
        return transform(drag, momenta) + dt_2_atoms * transform(kick, state.forces)

    momenta = momentum_half_step(state.momenta)
    state.set_constrained_momenta(momenta)
    drifted = 2 * dt_2_atoms * transform(drift, state.velocities)
    state.set_constrained_positions(transform(stretch, state.positions) + drifted)
    state.cell = stretch @ state.cell
    state = _update_from_model(state, model)
    momenta = momentum_half_step(momenta)
    state.cell_momentum = cell_momentum + dt_2[:, 0] * cell_force(momenta)
    state.set_constrained_momenta(momenta)

    thermostat_half_step()
    barostat_half_step()
    return state


def npt_nose_hoover_invariant(
    state: NPTNoseHooverState,
    kT: torch.Tensor,
    external_pressure: torch.Tensor,
) -> torch.Tensor:
    """Conserved energy of NPT Nose-Hoover dynamics, useful to validate a simulation.

    Sum of the potential and kinetic energy, the energy of the thermostat chain (DOF
    3N - 3) and of the barostat chains (DOF 1 each), the PV work and the kinetic energy
    Tr(p_g²)/(2W) of the cell.

    Args:
        state: Current state of the NPT simulation system.
        kT: Target thermal energy (Boltzmann constant x temperature).
        external_pressure: Target external pressure of the system.

    Returns:
        torch.Tensor: The conserved quantity (extended Hamiltonian) per system
            [n_systems].
    """
    kT = _system_tensor("kT", kT, state)
    e_tot = state.energy + _kinetic_energy(state)
    e_tot += _chain_energy(state.thermostat, kT, state.get_number_of_degrees_of_freedom())
    e_tot += _chain_energy(state.barostat, kT[:, None], 1).sum(dim=-1)
    e_tot += external_pressure * state.volume
    return e_tot + torch.square(state.cell_momentum).sum(dim=-1) / (2 * state.cell_mass)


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
