"""Functions for computing physical quantities."""

from typing import TYPE_CHECKING

import torch

from torch_sim.math import _sum_per_system
from torch_sim.units import MetalUnits


if TYPE_CHECKING:
    from torch_sim.integrators.md import MDState
    from torch_sim.optimizers import OptimState


def cell_volume(cell: torch.Tensor) -> torch.Tensor:
    """Volume of one or more cells, positive for left- and right-handed cells.

    ``det(cell)`` is negative for left-handed cells, which would flip the sign of
    anything derived from it (pressure, barostat forces, scaled cells). Use this
    helper rather than calling ``torch.det`` on a cell directly.

    Args:
        cell: Cell matrices with shape ``[..., 3, 3]``.

    Returns:
        Volumes with shape ``[...]``.
    """
    return torch.linalg.det(cell).abs()


def inverse_volume(volume: torch.Tensor) -> torch.Tensor:
    """Inverse of one or more cell volumes, zero where the volume is zero.

    Zero-volume cells, such as molecules, get zero instead of ``inf``, so
    anything scaled by the inverse volume (stress, kinetic pressure) is zero for
    them. The gradient stays finite at zero volume.

    Args:
        volume: Cell volumes, a tensor of any shape.

    Returns:
        Inverse volumes with the same shape as ``volume``.
    """
    has_volume = volume > 0
    return has_volume.to(volume.dtype) / torch.where(has_volume, volume, 1)


def _mass_weighted_square(
    masses: torch.Tensor, momenta: torch.Tensor | None, velocities: torch.Tensor | None
) -> torch.Tensor:
    """Per-component m·v² from either momenta (p²/m) or velocities."""
    if momenta is not None and velocities is None:
        return torch.square(momenta) / masses.unsqueeze(-1)
    if velocities is not None and momenta is None:
        return torch.square(velocities) * masses.unsqueeze(-1)
    raise ValueError("Must pass either one of momenta or velocities")


def calc_kT(  # noqa: N802
    *,
    masses: torch.Tensor,
    momenta: torch.Tensor | None = None,
    velocities: torch.Tensor | None = None,
    system_idx: torch.Tensor | None = None,
    dof_per_system: torch.Tensor | None = None,
    n_systems: int | None = None,
) -> torch.Tensor:
    """Calculate temperature in energy units from momenta/velocities and masses.

    Args:
        momenta (torch.Tensor): Particle momenta, shape (n_particles, n_dim)
        masses (torch.Tensor): Particle masses, shape (n_particles,)
        velocities (torch.Tensor | None): Particle velocities, shape (n_particles, n_dim)
        system_idx (torch.Tensor | None): Optional tensor indicating system membership
            of each particle
        dof_per_system (torch.Tensor | None): Optional tensor indicating
            degrees of freedom per system
        n_systems (int | None): Number of systems. Passing it, e.g.
            ``state.n_systems``, avoids reading it from ``system_idx``, which
            synchronizes with the device. It must be at least
            ``system_idx.max() + 1``; this is not checked.

    Returns:
        torch.Tensor: Scalar temperature value
    """
    squared_term = _mass_weighted_square(masses, momenta, velocities)
    if system_idx is None:
        return torch.sum(squared_term) / squared_term.numel()
    if n_systems is None:
        n_systems = int(system_idx.max()) + 1
    system_sums = _sum_per_system(squared_term.sum(dim=-1), system_idx, n_systems)
    if dof_per_system is None:
        system_sizes = torch.bincount(system_idx, minlength=n_systems)
        dof_per_system = system_sizes * squared_term.shape[-1]
    return system_sums / dof_per_system


def calc_temperature(
    *,
    masses: torch.Tensor,
    momenta: torch.Tensor | None = None,
    velocities: torch.Tensor | None = None,
    system_idx: torch.Tensor | None = None,
    dof_per_system: torch.Tensor | None = None,
    n_systems: int | None = None,
    units: MetalUnits = MetalUnits.temperature,
) -> torch.Tensor:
    """Calculate temperature from momenta/velocities and masses.

    Args:
        momenta (torch.Tensor): Particle momenta, shape (n_particles, n_dim)
        masses (torch.Tensor): Particle masses, shape (n_particles,)
        velocities (torch.Tensor | None): Particle velocities, shape (n_particles, n_dim)
        system_idx (torch.Tensor | None): Optional tensor indicating system membership of
        each particle
        dof_per_system (torch.Tensor | None): Optional tensor indicating
        degrees of freedom per system
        n_systems (int | None): Number of systems, see :func:`calc_kinetic_energy`
        units (object): Units to return the temperature in

    Returns:
        torch.Tensor: Temperature value in specified units (default, K)
    """
    kT = calc_kT(
        masses=masses,
        momenta=momenta,
        velocities=velocities,
        system_idx=system_idx,
        dof_per_system=dof_per_system,
        n_systems=n_systems,
    )
    return kT / units


def calc_kinetic_energy(
    *,
    masses: torch.Tensor,
    momenta: torch.Tensor | None = None,
    velocities: torch.Tensor | None = None,
    system_idx: torch.Tensor | None = None,
    n_systems: int | None = None,
) -> torch.Tensor:
    """Computes the kinetic energy of a system.

    Args:
        momenta (torch.Tensor): Particle momenta, shape (n_particles, n_dim)
        masses (torch.Tensor): Particle masses, shape (n_particles,)
        velocities (torch.Tensor | None): Particle velocities, shape (n_particles, n_dim)
        system_idx (torch.Tensor | None): Optional tensor indicating system membership
            of each particle
        n_systems (int | None): Number of systems. Passing it, e.g.
            ``state.n_systems``, avoids reading it from ``system_idx``, which
            synchronizes with the device. It must be at least
            ``system_idx.max() + 1``; this is not checked.

    Returns:
        If system_idx is None: Scalar tensor containing the total kinetic energy
        If system_idx is provided: Tensor of kinetic energies per system
    """
    squared_term = _mass_weighted_square(masses, momenta, velocities)
    if system_idx is None:
        return 0.5 * torch.sum(squared_term)
    if n_systems is None:
        n_systems = int(system_idx.max()) + 1
    return 0.5 * _sum_per_system(squared_term.sum(dim=-1), system_idx, n_systems)


def calc_pressure(
    stress: torch.Tensor,
    kinetic_energy: float | torch.Tensor,
    volume: torch.Tensor,
    dim: int = 3,
) -> torch.Tensor:
    """Compute the pressure from the stress tensor.

    The stress tensor is defined as 1/volume * dU/de_ij
    So the pressure is -1/volume * trace(dU/de_ij)

    Systems with zero cell volume, such as molecules, get a zero kinetic term.
    This follows the convention of TorchSim's built-in models, which return zero
    stress for zero-volume cells.

    Args:
        stress: Stress tensor with shape ``[..., dim, dim]``.
        kinetic_energy: Kinetic energy, a float or a tensor with shape ``[...]``.
        volume: Cell volume, a tensor with shape ``[...]``.
        dim: Number of spatial dimensions. Defaults to 3.

    Returns:
        Pressure with shape ``[...]``.
    """
    kinetic_term = 2 * kinetic_energy * inverse_volume(volume)
    return 1 / dim * (kinetic_term - torch.einsum("...ii", stress))


def calc_instantaneous_pressure_tensor(
    *,
    momenta: torch.Tensor,
    masses: torch.Tensor,
    system_idx: torch.Tensor,
    stress: torch.Tensor,
    volume: torch.Tensor,
) -> torch.Tensor:
    """Instantaneous internal pressure tensor (2·K_ij - W_ij)/V of NPT dynamics.

    Args:
        momenta (torch.Tensor): Particle momenta, shape (n_particles, 3)
        masses (torch.Tensor): Particle masses, shape (n_particles,)
        system_idx (torch.Tensor): Tensor indicating system membership of each particle
        stress (torch.Tensor): Stress tensor of the system, shape (n_systems, 3, 3)
        volume (torch.Tensor): Volumes of the systems, shape (n_systems,).
            Zero-volume systems get no kinetic contribution.

    Returns:
        torch.Tensor: Instantaneous internal pressure tensor [n_systems, 3, 3]
    """
    per_atom = torch.einsum("bi,bj,b->bij", momenta, momenta, 1 / masses)
    twice_kinetic_energy = _sum_per_system(per_atom, system_idx, stress.shape[0])
    return twice_kinetic_energy * inverse_volume(volume).view(-1, 1, 1) - stress


def calc_heat_flux(
    *,
    masses: torch.Tensor,
    energies: torch.Tensor,
    stresses: torch.Tensor,
    momenta: torch.Tensor | None = None,
    velocities: torch.Tensor | None = None,
    system_idx: torch.Tensor | None = None,
    is_centroid_stress: bool = False,
    is_virial_only: bool = False,
) -> torch.Tensor:
    r"""Calculate the heat flux vector.

    Computes the microscopic heat flux, :math:`\mathbf{J}`
    defined as:

    .. math::
        \mathbf{J} = \mathbf{J}^c + \mathbf{J}^v

    where the convective part :math:`\mathbf{J}^c` and virial part
    :math:`\mathbf{J}^v` are:

    .. math::
        \mathbf{J}^c &= \sum_i \epsilon_i \mathbf{v}_i \\
        \mathbf{J}^v &= \sum_i \sum_j \mathbf{S}_{ij} \cdot \mathbf{v}_j

    where :math:`\epsilon_i` is the per-atom energy (p.e. + k.e.),
    :math:`\mathbf{v}_i` is velocity, and :math:`\mathbf{S}_{ij}` is the
    per-atom stress tensor.

    Args:
        momenta: Particle momenta, shape (n_particles, n_dim)
        masses: Particle masses, shape (n_particles,)
        velocities: Particle velocities, shape (n_particles, n_dim)
        energies: Per-atom energies (p.e. + k.e.), shape (n_particles,)
        stresses: Per-atom stress tensor components:
            - If is_centroid_stress=False: shape (n_particles, 6) for
              :math:`[\sigma_{xx}, \sigma_{yy}, \sigma_{zz},
              \sigma_{xy}, \sigma_{xz}, \sigma_{yz}]`
            - If is_centroid_stress=True: shape (n_particles, 9) for
              :math:`[\mathbf{r}_{ix}f_{ix}, \mathbf{r}_{iy}f_{iy},
              \mathbf{r}_{iz}f_{iz}, \mathbf{r}_{ix}f_{iy},
              \mathbf{r}_{ix}f_{iz}, \mathbf{r}_{iy}f_{iz},
              \mathbf{r}_{iy}f_{ix}, \mathbf{r}_{iz}f_{ix},
              \mathbf{r}_{iz}f_{iy}]`
        system_idx: Optional tensor indicating system membership of each particle
        is_centroid_stress: Whether stress uses centroid formulation
        is_virial_only: If True, returns only virial part :math:`\mathbf{J}^v`

    Returns:
        Heat flux vector of shape (3,) or (n_systems, 3)
    """
    if velocities is None:
        if momenta is None:
            raise ValueError("Must pass either momenta or velocities")
        velocities = momenta / masses.unsqueeze(-1)
    elif momenta is not None:
        raise ValueError("Must pass either momenta or velocities, not both")

    # Rows of the per-atom stress matrix contracted with v: the symmetric Voigt
    # components [xx, yy, zz, xy, xz, yz] or the 9 centroid components r_a·f_b
    if is_centroid_stress:
        stress_idx = [[0, 3, 4], [6, 1, 5], [7, 8, 2]]
    else:
        stress_idx = [[0, 3, 4], [3, 1, 5], [4, 5, 2]]
    # elementwise rather than einsum, so mixed float32/float64 inputs promote
    virial_flux = -torch.sum(stresses[:, stress_idx] * velocities.unsqueeze(-2), dim=-1)

    def total(flux: torch.Tensor) -> torch.Tensor:
        if system_idx is None:
            return torch.sum(flux, dim=0)
        return _sum_per_system(flux, system_idx, int(system_idx.max()) + 1)

    virial_sum = total(virial_flux)
    if is_virial_only:
        return virial_sum
    return total(energies.unsqueeze(-1) * velocities) + virial_sum


def system_wise_max_force[T: MDState | OptimState](state: T) -> torch.Tensor:
    """Compute the maximum force norm per system [n_systems]."""
    return state.forces.new_zeros(state.n_systems).scatter_reduce(
        dim=0, index=state.system_idx, src=state.forces.norm(dim=1), reduce="amax"
    )
