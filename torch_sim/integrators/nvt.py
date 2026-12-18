"""Implementations of NVT integrators."""

from dataclasses import dataclass
from typing import ClassVar

import torch

from torch_sim._duecredit import dcite
from torch_sim.integrators.md import (
    EnergyArg,
    MDState,
    NoseHooverChain,
    PerSystemInverseTimeArg,
    PerSystemTimeArg,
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
    position_step,
    velocity_verlet_step,
)
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState
from torch_sim.typing import PerAtomArg


def _ou_step[T: MDState](
    state: T, dt: torch.Tensor, kT: torch.Tensor, gamma: torch.Tensor
) -> T:
    """Ornstein-Uhlenbeck ("O") step of BAOAB Langevin dynamics.

    Applies p <- c1·p + c2·sqrt(m)·N(0,1) with c1 = exp(-gamma·dt) and
    c2 = sqrt(kT·(1-c1²)), the fluctuation-dissipation noise amplitude. dt, kT and
    gamma are scalars or per-system tensors of shape [n_systems].
    """
    c1 = _per_atom(torch.exp(-gamma * dt), state)
    kT = _per_atom(kT, state)
    c2 = torch.sqrt(kT * (1 - torch.square(c1))).unsqueeze(-1)
    noise = _randn_for_state(state, state.momenta.shape)
    new_momenta = (
        c1.unsqueeze(-1) * state.momenta
        + c2 * torch.sqrt(state.masses).unsqueeze(-1) * noise
    )
    state.set_constrained_momenta(new_momenta)
    return state


def nvt_langevin_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
) -> MDState:
    """Initialize an NVT Langevin state with the model's energy and forces.

    Momenta are sampled from a Maxwell-Boltzmann distribution at ``kT`` unless
    ``state`` already has them. To seed the RNG set ``state.rng = seed`` before
    calling.

    Args:
        state: SimState with positions, masses, cell, pbc and other state variables
        model: Model that computes energies and forces
        kT: Temperature in energy units for the momenta, scalar or [n_systems]

    Returns:
        MDState: Initialized state with positions, momenta, forces and energy
    """
    return _init_md_state(MDState, state, model, kT)


@dcite("10.1098/rspa.2016.0138")
def nvt_langevin_step[T: MDState](
    state: T,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    gamma: PerSystemInverseTimeArg | None = None,
) -> T:
    r"""Perform one complete Langevin dynamics integration step using the BAOAB scheme.

    Implements the BAOAB splitting of the Langevin equation from
    Leimkuhler & Matthews (2013, 2016) [2]_. The Langevin SDE is:

    .. math::

        d\mathbf{q} &= M^{-1}\mathbf{p}\,dt \\
        d\mathbf{p} &= -\nabla U(\mathbf{q})\,dt
            - \gamma\,\mathbf{p}\,dt
            + \sigma M^{1/2}\,d\mathbf{W}

    where :math:`\sigma = \sqrt{2\gamma k_BT}` (fluctuation-dissipation relation).

    **BAOAB splitting** (B = kick, A = drift, O = Ornstein-Uhlenbeck):

    .. math::

        \text{B:}\quad \mathbf{p} &\leftarrow \mathbf{p}
            + \tfrac{\Delta t}{2}\,\mathbf{F}(\mathbf{q}) \\
        \text{A:}\quad \mathbf{q} &\leftarrow \mathbf{q}
            + \tfrac{\Delta t}{2}\,M^{-1}\mathbf{p} \\
        \text{O:}\quad \mathbf{p} &\leftarrow
            c_1\,\mathbf{p} + c_2\,M^{1/2}\mathbf{R},
            \quad \mathbf{R}\sim\mathcal{N}(0,I) \\
        \text{A:}\quad \mathbf{q} &\leftarrow \mathbf{q}
            + \tfrac{\Delta t}{2}\,M^{-1}\mathbf{p} \\
        \text{B:}\quad \mathbf{p} &\leftarrow \mathbf{p}
            + \tfrac{\Delta t}{2}\,\mathbf{F}(\mathbf{q})

    with :math:`c_1 = e^{-\gamma\Delta t}` and
    :math:`c_2 = \sqrt{k_BT\,(1-c_1^2)}`.

    **Variable mapping (equation -> code):**

    ============================================  ============================
    Equation symbol                               Code variable
    ============================================  ============================
    :math:`\mathbf{q}`  (positions)               ``state.positions``
    :math:`\mathbf{p}`  (momenta)                 ``state.momenta``
    :math:`M`           (mass matrix)             ``state.masses``
    :math:`\mathbf{F}`  (forces)                  ``state.forces``
    :math:`\gamma`      (friction coefficient)    ``gamma``
    :math:`k_BT`        (thermal energy)          ``kT``
    :math:`\Delta t`    (timestep)                ``dt``
    :math:`c_1`                                   ``c1`` in ``_ou_step``
    :math:`c_2`                                   ``c2`` in ``_ou_step``
    ============================================  ============================

    Args:
        state: Current system state containing positions, momenta, forces
        model: Neural network model that computes energies and forces.
            Must return a dict with 'energy' and 'forces' keys.
        dt: Integration timestep, either scalar or shape [n_systems]
        kT: Target temperature in energy units, either scalar or
            with shape [n_systems]
        gamma: Friction coefficient for Langevin thermostat,
            either scalar or with shape [n_systems]. Defaults to 1/(100*dt).

    Returns:
        MDState: Updated state after one complete Langevin step with new positions,
            momenta, forces, and energy

    References:
        .. [2] Leimkuhler B, Matthews C. "Efficient molecular dynamics using geodesic
           integration and solvent-solute splitting." Proc. R. Soc. A 472: 20160138
           (2016). Original BAOAB analysis in: Leimkuhler B, Matthews C. "Rational
           construction of stochastic numerical methods for molecular sampling."
           Appl. Math. Res. Express 2013(1), 34-56 (2013).
    """
    device, dtype = model.device, model.dtype
    dt = torch.as_tensor(dt, device=device, dtype=dtype)
    kT = torch.as_tensor(kT, device=device, dtype=dtype)
    gamma = torch.as_tensor(
        1 / (100 * dt) if gamma is None else gamma, device=device, dtype=dtype
    )

    state = momentum_step(state, dt / 2)
    state = position_step(state, dt / 2)
    state = _ou_step(state, dt, kT, gamma)
    state = position_step(state, dt / 2)
    return momentum_step(_update_from_model(state, model), dt / 2)


@dataclass(kw_only=True)
class NVTNoseHooverState(MDState):
    """State of NVT dynamics with a deterministic Nose-Hoover chain thermostat.

    Attributes:
        chain: State variables for the Nose-Hoover chain thermostat
    """

    chain: NoseHooverChain

    _system_attributes: ClassVar[set[str]] = {"chain"}

    momentum_conserving: ClassVar[bool] = True


def nvt_nose_hoover_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
    dt: TimeArg,
    tau: PerSystemTimeArg | None = None,
    chain_length: int = 3,
    momenta: PerAtomArg | None = None,
) -> NVTNoseHooverState:
    """Initialize the NVT Nose-Hoover state.

    This function sets up integration of an NVT system using a Nose-Hoover chain
    thermostat. The Nose-Hoover chain provides deterministic temperature control by
    coupling the system to a chain of thermostats. The integration scheme is
    time-reversible and conserves an extended energy quantity.

    A ``state`` that is already an ``NVTNoseHooverState``, e.g. the result of an
    earlier run, keeps the positions and momenta of its chain, so the run continues
    as if it had not been interrupted. To seed the RNG set ``state.rng = seed``
    before calling.

    Args:
        state: Initial system state as SimState
        model: Neural network model that computes energies and forces
        kT: Target temperature in energy units
        dt: Integration timestep
        tau: Thermostat relaxation time (defaults to 10*dt)
        chain_length: Number of thermostats in Nose-Hoover chain (default: 3)
        momenta: Initial momenta, sampled from Maxwell-Boltzmann if None

    Returns:
        Initialized NVTNoseHooverState with positions, momenta, forces,
        and thermostat chain variables
    """
    dt_tensor = torch.as_tensor(dt, device=state.device, dtype=state.dtype)
    kT_tensor = torch.as_tensor(kT, device=state.device, dtype=state.dtype)
    tau_tensor = torch.as_tensor(
        10.0 * dt_tensor if tau is None else tau, device=state.device, dtype=state.dtype
    )

    # 3N - 3 DOF without constraints, matching LAMMPS compute_temp
    chain = nose_hoover_chain_init(
        momentum_conserving_dof(state), kT_tensor, tau_tensor, chain_length
    )
    if isinstance(state, NVTNoseHooverState):
        chain = _continue_chain(chain, state.chain)
    return _init_md_state(
        NVTNoseHooverState, state, model, kT_tensor, momenta=momenta, chain=chain
    )


@dcite("10.1080/00268979600100761")
def nvt_nose_hoover_step(
    state: NVTNoseHooverState,
    model: ModelInterface,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    chain_steps: int = 3,
    sy_steps: int = 3,
) -> NVTNoseHooverState:
    r"""Perform one complete Nose-Hoover chain (NHC) integration step.

    Implements the NHC thermostat from Martyna et al. (1996) [3]_ with
    Suzuki-Yoshida integration of the chain variables.

    **Equations of motion** (Martyna et al. 1996, Eqs. 13-18):

    .. math::

        \dot{\mathbf{r}}_i &= \mathbf{p}_i / m_i \\
        \dot{\mathbf{p}}_i &= \mathbf{F}_i
            - \frac{p_{\xi_1}}{Q_1}\,\mathbf{p}_i \\
        \dot{\xi}_j &= p_{\xi_j} / Q_j \\
        \dot{p}_{\xi_1} &= \bigl(2K - N_f k_BT\bigr)
            - \frac{p_{\xi_2}}{Q_2}\,p_{\xi_1} \\
        \dot{p}_{\xi_j} &= \left(\frac{p_{\xi_{j-1}}^2}{Q_{j-1}}
            - k_BT\right) - \frac{p_{\xi_{j+1}}}{Q_{j+1}}\,p_{\xi_j}
            \quad (j = 2,\ldots,M{-}1) \\
        \dot{p}_{\xi_M} &= \frac{p_{\xi_{M-1}}^2}{Q_{M-1}} - k_BT

    where :math:`K = \sum_i p_i^2/(2m_i)` is the kinetic energy,
    :math:`N_f = 3N - 3` the degrees of freedom, and :math:`Q_j = k_BT\tau^2`
    (with :math:`Q_1 = N_f k_BT\tau^2`) are the chain masses.

    **Symmetric propagator** (Trotter factorization):

    .. math::

        e^{i\mathcal{L}\Delta t} = e^{i\mathcal{L}_{\text{NHC}}\Delta t/2}
        \;e^{i\mathcal{L}_{\text{VV}}\Delta t}
        \;e^{i\mathcal{L}_{\text{NHC}}\Delta t/2}

    where :math:`i\mathcal{L}_{\text{VV}}` is the velocity Verlet propagator
    and :math:`i\mathcal{L}_{\text{NHC}}` integrates the chain with
    :math:`n_c \times n_{\text{sy}}` sub-steps (Suzuki-Yoshida decomposition).

    **Variable mapping (equation -> code):**

    ============================================  ============================
    Equation symbol                               Code variable
    ============================================  ============================
    :math:`\mathbf{r}_i`  (positions)             ``state.positions``
    :math:`\mathbf{p}_i`  (momenta)               ``state.momenta``
    :math:`m_i`           (masses)                ``state.masses``
    :math:`\mathbf{F}_i`  (forces)                ``state.forces``
    :math:`\xi_j`         (chain positions)       ``state.chain.positions``
    :math:`p_{\xi_j}`     (chain momenta)         ``state.chain.momenta``
    :math:`Q_j`           (chain masses)           ``state.chain.masses``
    :math:`K`             (kinetic energy)         ``state.chain.kinetic_energy``
    :math:`N_f`           (degrees of freedom)    ``state.chain.degrees_of_freedom``
    :math:`\tau`          (relaxation time)        ``state.chain.tau``
    :math:`k_BT`          (thermal energy)        ``kT``
    :math:`\Delta t`      (timestep)              ``dt``
    :math:`M`             (chain length)          ``chain_length``
    :math:`n_c`           (chain substeps)        ``chain_steps``
    :math:`n_{\text{sy}}` (SY steps)              ``sy_steps``
    ============================================  ============================

    Args:
        state: Current system state containing positions, momenta, forces, and chain
        model: Neural network model that computes energies and forces
        dt: Integration timestep, scalar or [n_systems]
        kT: Target temperature in energy units, scalar or [n_systems]
        chain_steps: Number of chain integration substeps per half step (default: 3)
        sy_steps: Number of Suzuki-Yoshida steps, 1, 3, 5 or 7 (default: 3)

    Returns:
        Updated state after one complete Nose-Hoover step

    References:
        .. [3] Martyna, G. J., Tuckerman, M. E., Tobias, D. J. & Klein, M. L.
           "Explicit reversible integrators for extended systems dynamics."
           Molecular Physics 87(5), 1117-1157 (1996).
    """
    dt = torch.as_tensor(dt, device=state.device, dtype=state.dtype)
    kT = torch.as_tensor(kT, device=state.device, dtype=state.dtype)
    steps = {"chain_steps": chain_steps, "sy_steps": sy_steps}

    def chain_half_step(chain: NoseHooverChain) -> NoseHooverChain:
        scale, chain = nose_hoover_chain_half_step(
            _kinetic_energy(state), chain, kT, dt, **steps
        )
        state.set_constrained_momenta(state.momenta * scale[state.system_idx, None])
        return chain

    chain = chain_half_step(nose_hoover_chain_update_masses(state.chain, kT))
    state = velocity_verlet_step(state=state, dt=dt, model=model)
    state.chain = chain_half_step(chain)

    return state


def nvt_nose_hoover_invariant(
    state: NVTNoseHooverState,
    kT: torch.Tensor,
) -> torch.Tensor:
    """Conserved energy of NVT Nose-Hoover dynamics, useful to validate the thermostat.

    Sum of the potential and kinetic energy of each system and the kinetic and
    potential energy of its thermostat chain. Drift indicates numerical instability.

    Args:
        state: Current state of the system including chain variables
        kT: Target temperature in energy units

    Returns:
        torch.Tensor: The conserved Hamiltonian of the extended NVT dynamics
    """
    dof = state.get_number_of_degrees_of_freedom()
    return state.energy + _kinetic_energy(state) + _chain_energy(state.chain, kT, dof)


class NVTVRescaleState(MDState):
    """State of NVT dynamics with the stochastic velocity rescaling thermostat."""

    momentum_conserving: ClassVar[bool] = True


def _vrescale_update[T: MDState](
    state: T, tau: torch.Tensor, kT: torch.Tensor, dt: torch.Tensor
) -> T:
    """Rescale the momenta by the stochastic factor of Eq. A7 of Bussi et al.

    tau, kT and dt are scalar or per-system tensors.
    """
    dof = state.get_number_of_degrees_of_freedom()
    KE_old = dof * state.calc_kT() / 2
    KE_new = dof * kT / 2

    if state._rng_streams is None:  # noqa: SLF001
        r1 = _randn_for_state(state, (state.n_systems,))
        # Sample Gamma((dof - 1)/2, 1/2) via _standard_gamma so we can seed it
        r2 = torch._standard_gamma((dof - 1) / 2, generator=state.rng) * 2  # noqa: SLF001
    else:
        # Value 0 of each system's 3 N normals is r1, and the squares of values 1 to
        # dof - 1 sum to r2 ~ chi-square(dof - 1), as dof <= 3 N
        noise = _randn_for_state(state, state.momenta.shape)
        counts = state.n_atoms_per_system
        first_atom = counts.cumsum(0) - counts
        local = (
            torch.arange(state.n_atoms, device=state.device)
            - first_atom[state.system_idx]
        )
        value_idx = 3 * local[:, None] + torch.arange(3, device=state.device)
        used = (value_idx >= 1) & (value_idx < dof[state.system_idx, None])
        r1 = noise[first_atom, 0]
        r2 = _sum_per_system(
            torch.where(used, noise.square(), 0).sum(1), state.system_idx, state.n_systems
        )

    c1 = torch.exp(-dt / tau)
    c2 = (1 - c1) * KE_new / KE_old / dof
    scale = c1 + (c2 * (torch.square(r1) + r2)) + (2 * r1 * torch.sqrt(c1 * c2))
    state.momenta = state.momenta * torch.sqrt(scale)[state.system_idx].unsqueeze(-1)
    return state


def nvt_vrescale_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: EnergyArg,
) -> NVTVRescaleState:
    """Initialize an NVT state for canonical sampling through velocity rescaling.

    Momenta are sampled from a Maxwell-Boltzmann distribution at ``kT`` unless
    ``state`` already has them. To seed the RNG set ``state.rng = seed`` before
    calling.

    Args:
        state: SimState with positions, masses, cell, pbc and other state variables
        model: Model that computes energies and forces
        kT: Temperature in energy units for the momenta, scalar or [n_systems]

    Returns:
        NVTVRescaleState: Initialized state with positions, momenta, forces and energy
    """
    return _init_md_state(NVTVRescaleState, state, model, kT)


@dcite("10.1063/1.2408420")
def nvt_vrescale_step(
    model: ModelInterface,
    state: NVTVRescaleState,
    *,
    dt: TimeArg,
    kT: EnergyArg,
    tau: PerSystemTimeArg | None = None,
) -> NVTVRescaleState:
    r"""Perform one complete V-Rescale (CSVR) dynamics integration step.

    Implements canonical sampling through velocity rescaling from
    Bussi, Donadio & Parrinello (2007) [1]_.

    **Stochastic differential equation** for kinetic energy (Eq. 7 of [1]_):

    .. math::

        dK = \frac{\bar{K} - K}{\tau}\,dt
            + 2\sqrt{\frac{K\bar{K}}{N_f\tau}}\,dW

    where :math:`\bar{K} = N_f k_BT/2` is the target kinetic energy.

    **Discrete rescaling factor** :math:`\alpha^2 = K'/K` (Eq. 22 of [1]_):

    .. math::

        \alpha^2 = e^{-\Delta t/\tau}
            + \frac{\bar{K}}{N_f K}\bigl(1-e^{-\Delta t/\tau}\bigr)
              \Bigl(R_1^2 + \sum_{i=2}^{N_f} R_i^2\Bigr)
            + 2\,e^{-\Delta t/(2\tau)}
              \sqrt{\frac{\bar{K}}{N_f K}
              \bigl(1-e^{-\Delta t/\tau}\bigr)}\;R_1

    where :math:`R_1 \sim \mathcal{N}(0,1)` and
    :math:`\sum_{i=2}^{N_f} R_i^2 \sim \text{Gamma}\bigl((N_f-1)/2,\,2\bigr)`.
    Momenta are then rescaled as :math:`\mathbf{p} \leftarrow \alpha\,\mathbf{p}`.

    **Variable mapping (equation -> code):**

    ============================================  ============================
    Equation symbol                               Code variable
    ============================================  ============================
    :math:`K`             (kinetic energy)        ``KE_old``
    :math:`\bar{K}`       (target KE)            ``KE_new``
    :math:`N_f`           (degrees of freedom)   ``dof``
    :math:`\tau`          (relaxation time)       ``tau``
    :math:`k_BT`          (thermal energy)       ``kT``
    :math:`\Delta t`      (timestep)             ``dt``
    :math:`e^{-\Delta t/\tau}`                   ``c1``
    :math:`(1-c_1)\bar{K}/(N_f K)`              ``c2``
    :math:`R_1`                                  ``r1``
    :math:`\sum_{i=2}^{N_f} R_i^2`              ``r2``
    :math:`\alpha^2`      (scale factor)         ``scale``
    :math:`\alpha`        (velocity rescaling)   ``sqrt(scale)``
    ============================================  ============================

    Args:
        model: Neural network model that computes energies and forces.
            Must return a dict with 'energy' and 'forces' keys.
        state: Current system state containing positions, momenta, forces
        dt: Integration timestep, either scalar or shape [n_systems]
        kT: Target temperature in energy units, either scalar or
            with shape [n_systems]
        tau: Thermostat relaxation time controlling the coupling strength,
            either scalar or with shape [n_systems]. Defaults to 10*dt.

    Returns:
        MDState: Updated state after one complete V-Rescale step with new positions,
            momenta, forces, and energy

    References:
        .. [1] Bussi G, Donadio D, Parrinello M. "Canonical sampling through velocity
           rescaling." J. Chem. Phys. 126(1), 014101 (2007).
    """
    device, dtype = model.device, model.dtype

    tau = torch.as_tensor(10 * dt if tau is None else tau, device=device, dtype=dtype)
    dt = torch.as_tensor(dt, device=device, dtype=dtype)
    kT = torch.as_tensor(kT, device=device, dtype=dtype)
    state = _vrescale_update(state, tau, kT, dt)
    return velocity_verlet_step(state=state, dt=dt, model=model)
