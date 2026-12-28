"""Electrostatics models: DSF, Ewald, and PME.

Wraps the ``nvalchemiops`` Warp-accelerated electrostatics implementations as
:class:`~torch_sim.models.interface.ModelInterface` subclasses, with full PBC,
stress (virial), and batched system support.  Per-atom partial charges are read
from ``state.partial_charges`` (a SimState atom extra).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from nvalchemiops.torch.interactions.electrostatics import (
    coulomb_energy_forces,
    dsf_coulomb,
    ewald_summation,
    particle_mesh_ewald,
)

from torch_sim import transforms
from torch_sim._duecredit import dcite
from torch_sim.models.interface import ModelInterface
from torch_sim.neighbors import NeighborListFn, torchsim_nl
from torch_sim.units import UnitConversion


if TYPE_CHECKING:
    from torch_sim.state import SimState


def _direct_coulomb_result(
    state: SimState,
    dtype: torch.dtype,
    *,
    compute_forces: bool,
    compute_stress: bool,
) -> dict[str, torch.Tensor]:
    """Return the bare Coulomb sum and zero stress for non-periodic states."""
    charges = state.partial_charges
    dev = state.positions.device
    # Every ordered pair of distinct atoms within one system
    n_atoms_per_system = state.n_atoms_per_system
    system_size = n_atoms_per_system[state.system_idx]
    system_start = (n_atoms_per_system.cumsum(0) - n_atoms_per_system)[state.system_idx]
    i = torch.repeat_interleave(torch.arange(state.n_atoms, device=dev), system_size)
    block_start = system_size.cumsum(0) - system_size
    j = system_start[i] + torch.arange(i.shape[0], device=dev) - block_start[i]
    mapping = torch.stack([i, j])[:, i != j]
    edge_index, neighbor_ptr, unit_shifts = transforms.build_csr_neighbor_list(
        mapping, mapping.new_zeros(mapping.shape[1], 3), state.n_atoms
    )
    per_atom_energy, forces = coulomb_energy_forces(
        positions=state.positions,
        charges=charges,
        cell=state.row_vector_cell.contiguous(),
        cutoff=math.inf,
        neighbor_list=edge_index,
        neighbor_ptr=neighbor_ptr,
        neighbor_shifts=unit_shifts,
        batch_idx=state.system_idx.to(torch.int32),
    )
    energy = torch.zeros(state.n_systems, dtype=per_atom_energy.dtype, device=dev)
    energy.scatter_add_(0, state.system_idx.long(), per_atom_energy)
    energy = energy * UnitConversion.e2_per_Ang_to_eV
    results: dict[str, torch.Tensor] = {"energy": energy.to(dtype).detach()}
    if compute_forces:
        forces = forces * UnitConversion.e2_per_Ang_to_eV
        results["forces"] = forces.to(dtype).detach()
    if compute_stress:
        results["stress"] = torch.zeros(state.n_systems, 3, 3, dtype=dtype, device=dev)
    return results


def _masked_forward(
    model: ModelInterface, state: SimState, has_pbc: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Evaluate systems with a periodic axis with the model, the rest directly.

    Systems without any periodic axis get the bare Coulomb sum, as when the whole
    batch is non-periodic.
    """
    periodic = model.forward(state[torch.where(has_pbc)[0]])
    isolated = _direct_coulomb_result(
        state[torch.where(~has_pbc)[0]],
        model.dtype,
        compute_forces=model.compute_forces,
        compute_stress=model.compute_stress,
    )
    atom_has_pbc = has_pbc[state.system_idx]
    results = {}
    for key, value in periodic.items():
        mask = atom_has_pbc if key == "forces" else has_pbc
        merged = value.new_empty((len(mask), *value.shape[1:]))
        merged[mask] = value
        merged[~mask] = isolated[key]
        results[key] = merged
    return results


def _aperiodic_result(
    model: ModelInterface, state: SimState
) -> dict[str, torch.Tensor] | None:
    """Ewald and PME results for states with non-periodic systems, else None.

    Systems without any periodic axis get the bare Coulomb sum. A non-periodic axis of
    a partially periodic system needs a non-zero cell vector, which sets the volume
    its stress refers to.
    """
    if not state.pbc.any():
        return _direct_coulomb_result(
            state,
            model.dtype,
            compute_forces=model.compute_forces,
            compute_stress=model.compute_stress,
        )
    if not (has_pbc := state.pbc.any(dim=1)).all():
        return _masked_forward(model, state, has_pbc)
    zero_vectors = (state.row_vector_cell == 0).all(dim=-1) & ~state.pbc
    if zero_vectors.any():
        raise ValueError(
            "Ewald and PME cannot compute valid values for a partially periodic "
            "state with a zero cell vector on a non-periodic axis."
        )
    return None


# Sums of z^-n over the non-zero Gaussian integers, which vanish unless 4 divides n
_SQUARE_LATTICE_SUMS = {
    4: 3.151212002153897,
    8: 4.255773035365187,
    12: 3.938849012827967,
    16: 4.015695033025020,
    20: 3.996096753176283,
    24: 4.000976805303832,
}
_NEUTRAL_RTOL = 1e-5  # net charge over summed absolute charges of a neutral system


class _Vacuum(NamedTuple):
    """Kernel cell of partially periodic systems and the correction for wires."""

    cell: torch.Tensor  # row vectors, with vacuum padded along non-periodic axes
    is_wire: torch.Tensor  # [n_systems], systems periodic along one axis
    wire_axis: torch.Tensor  # [n_systems, 3], unit vector along that axis
    wire_energy: torch.Tensor  # [n_systems], in eV, zero for non-wires
    wire_forces: torch.Tensor  # [n_atoms, 3], in eV / Angstrom


def _extent(state: SimState, direction: torch.Tensor) -> torch.Tensor:
    """Extent of each system's atoms along its row of ``direction``."""
    coords = (state.positions * direction[state.system_idx]).sum(dim=-1)
    low, high = (
        coords.new_zeros(state.n_systems).scatter_reduce(
            0, state.system_idx, coords, reduce, include_self=False
        )
        for reduce in ("amin", "amax")
    )
    return high - low


def _pad_vacuum(state: SimState, accuracy: float, cutoff: float) -> _Vacuum:
    """Make Ewald and PME exact for slabs and wires up to ``accuracy``.

    The kernels sum over a 3D lattice, so along a non-periodic axis a system
    interacts with its own images. :func:`_pad_slabs` and :func:`_isolate_wires`
    remove that interaction. The gap to the images must exceed ``cutoff``, as the
    neighbor list has no pairs across it to cancel the short-range part of the
    reciprocal sum. A padded length is rounded up to whole Angstrom, so
    the reciprocal-space grid only changes when the atoms' extent grows past the
    next one.
    """
    cell = state.row_vector_cell.clone()
    n_periodic = state.pbc.sum(dim=1)
    is_slab, is_wire = n_periodic == 2, n_periodic == 1
    charges, system_idx = state.partial_charges, state.system_idx
    net_charge = cell.new_zeros(state.n_systems).scatter_add(0, system_idx, charges)
    abs_charge = cell.new_zeros(state.n_systems).scatter_add(0, system_idx, charges.abs())
    is_charged = net_charge.abs() > _NEUTRAL_RTOL * abs_charge
    if (is_wire & is_charged).any():
        idx = int((is_wire & is_charged).nonzero()[0])
        raise ValueError(
            f"System {idx} is periodic along one axis and has a net charge of "
            f"{net_charge[idx]:.3g} e: the energy of a charged wire diverges."
        )
    # e^-(2 pi x / period) = accuracy at x = decay_length * period
    decay_length = -math.log(accuracy) / (2 * math.pi)
    if is_slab.any():
        _pad_slabs(state, cell, is_slab, is_charged, decay_length, cutoff)
    wire_axis = torch.zeros_like(cell[:, 0])
    wire_energy = cell.new_zeros(state.n_systems, dtype=torch.float64)
    wire_forces = torch.zeros_like(state.positions, dtype=torch.float64)
    if is_wire.any():
        wire_axis, wire_energy, wire_forces = _isolate_wires(
            state, cell, is_wire, decay_length, cutoff
        )
    return _Vacuum(cell, is_wire, wire_axis, wire_energy, wire_forces)


def _whole_angstrom(length: torch.Tensor) -> torch.Tensor:
    """Round a padded length up to whole Angstrom, less 64 units of round-off.

    The norm of a cell vector of that length is off by round-off either way, which
    would flip a mesh sized by ``ceil(norm / spacing)`` between two sizes under a
    tiny strain when the spacing divides the length. Just below it, the mesh only
    changes with the whole number.
    """
    return torch.ceil(length) * (1 - 64 * torch.finfo(length.dtype).eps)


def _shortest_lattice_vector(
    vector_1: torch.Tensor, vector_2: torch.Tensor
) -> torch.Tensor:
    """Length of the shortest vector of each 2D lattice spanned by a pair of vectors.

    Lagrange-Gauss reduction: subtract the multiple of the shorter vector that
    shortens the longer one most, until that multiple is zero. The shorter vector
    of the reduced pair is the shortest of the lattice, which for a skewed cell is
    none of the cell vectors, their sum or their difference.
    """
    for _ in range(64):  # the vectors shrink geometrically, so a few steps suffice
        swap = (vector_2.norm(dim=-1) < vector_1.norm(dim=-1))[:, None]
        vector_1, vector_2 = (
            torch.where(swap, vector_2, vector_1),
            torch.where(swap, vector_1, vector_2),
        )
        overlap = (vector_1 * vector_2).sum(dim=-1) / vector_1.pow(2).sum(dim=-1)
        if not (multiple := torch.round(overlap)).any():
            break
        vector_2 = vector_2 - multiple[:, None] * vector_1
    return vector_1.norm(dim=-1)


@dcite("10.1063/1.479595", "Yeh-Berkowitz slab correction")
def _pad_slabs(
    state: SimState,
    cell: torch.Tensor,
    is_slab: torch.Tensor,
    is_charged: torch.Tensor,
    decay_length: float,
    cutoff: float,
) -> None:
    """Give slabs in ``cell`` the vacuum the kernels' slab correction needs.

    The Yeh-Berkowitz correction removes the dipole coupling of a slab to its
    images. What remains decays like ``exp(-k * gap)`` with the vacuum gap and the
    shortest in-plane reciprocal vector ``k``, so a non-periodic vector spanning
    less than the atoms' extent plus ``decay_length * 2 pi / k``, or ``cutoff`` if
    that is longer, is replaced by one of that height along the plane normal.
    """
    systems = torch.arange(state.n_systems, device=state.device)
    axis = (~state.pbc).int().argmax(dim=1)  # the non-periodic one
    in_plane_1 = cell[systems, (axis + 1) % 3]
    in_plane_2 = cell[systems, (axis + 2) % 3]
    normal = torch.linalg.cross(in_plane_1, in_plane_2)
    area = normal.norm(dim=-1)
    normal = normal / area[:, None]
    # the shortest reciprocal vector has length 2 pi / area times that of the
    # shortest lattice vector
    shortest = torch.ones_like(area)
    shortest[is_slab] = _shortest_lattice_vector(in_plane_1[is_slab], in_plane_2[is_slab])
    gap = (decay_length * area / shortest).clamp_min(cutoff)
    height = _whole_angstrom(_extent(state, normal) + gap)
    too_thin = is_slab & ((cell[systems, axis] * normal).sum(dim=-1).abs() < height)
    if (too_thin & is_charged).any():
        idx = int((too_thin & is_charged).nonzero()[0])
        raise ValueError(
            f"System {idx} is a charged slab, whose energy depends on the cell "
            f"height: its non-periodic cell vector must span {height[idx]:.0f} A "
            "along the plane normal to keep the slab from its periodic images."
        )
    cell[systems[too_thin], axis[too_thin]] = (height[:, None] * normal)[too_thin]


def _isolate_wires(
    state: SimState,
    cell: torch.Tensor,
    is_wire: torch.Tensor,
    decay_length: float,
    cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Put wires in ``cell`` on a square lattice and correct for their images.

    The kernels have no correction for systems periodic along one axis, whose
    interaction with their images decays only like the inverse square of the
    vacuum. Each wire is put on a square lattice of image wires, perpendicular to
    its axis and wide enough for the fields that vary along the axis to decay, and
    for a gap of at least ``cutoff``.
    What remains is the interaction of 2D multipoles on that lattice, whose sum is
    known in closed form: the dipole term is the shape term of a cylindrical
    sample, ``pi / volume * dipole^2``, and order ``n`` adds the lattice sum of
    ``z^-n`` times the ``n``-th powers of the in-plane separations of the atoms,
    taken as complex numbers. The series converges like ``2^-n``, as the lattice
    is at least twice as wide as the wire.

    Returns:
        The unit vector along each wire, and the energy [n_systems] in eV and
        forces [n_atoms, 3] in eV / Angstrom to add to the kernel's.
    """
    systems = torch.arange(state.n_systems, device=state.device)
    system_idx = state.system_idx
    axis = state.pbc.int().argmax(dim=1)  # the periodic one
    period = cell[systems, axis].norm(dim=-1)
    wire_axis = cell[systems, axis] / period[:, None]
    # Orthonormal in-plane frame, from the Cartesian axis furthest from the wire's
    seed = torch.nn.functional.one_hot(wire_axis.abs().argmin(dim=1), 3).to(cell)
    frame_1 = seed - (seed * wire_axis).sum(dim=-1, keepdim=True) * wire_axis
    frame_1 = frame_1 / frame_1.norm(dim=-1, keepdim=True)
    frame_2 = torch.linalg.cross(wire_axis, frame_1)
    diameter = torch.hypot(_extent(state, frame_1), _extent(state, frame_2))
    gap = (decay_length * period).clamp_min(cutoff)
    side = _whole_angstrom(diameter + torch.maximum(diameter, gap))
    for frame, offset in ((frame_1, 1), (frame_2, 2)):
        row = (axis + offset) % 3
        cell[systems[is_wire], row[is_wire]] = (side[:, None] * frame)[is_wire]

    with torch.enable_grad():  # for the forces, also when called under no_grad
        # In-plane positions as complex numbers in units of the lattice spacing,
        # from each wire's center so their powers stay small
        positions = state.positions.detach().to(torch.float64).requires_grad_()
        frames = torch.stack([frame_1, frame_2]).to(torch.float64)[:, system_idx]
        coords = (positions * frames).sum(dim=-1)
        center = torch.zeros(2, state.n_systems, dtype=torch.float64, device=state.device)
        for reduce in ("amin", "amax"):
            center += 0.5 * torch.zeros_like(center).scatter_reduce(
                1, system_idx.expand(2, -1), coords.detach(), reduce, include_self=False
            )
        coords = (coords - center[:, system_idx]) / side[system_idx]
        orders = torch.arange(max(_SQUARE_LATTICE_SUMS) + 1, device=state.device)
        # powers by products, as the gradient of complex 0**0 is NaN
        factors = torch.complex(coords[0], coords[1])[:, None].expand(-1, len(orders) - 1)
        powers = torch.cat(
            [torch.ones_like(factors[:, :1]), factors.cumprod(dim=1)], dim=1
        )
        moments = torch.zeros(
            state.n_systems, len(orders), dtype=powers.dtype, device=state.device
        ).index_add(0, system_idx, powers * state.partial_charges[:, None])
        energy = math.pi * moments[:, 1].abs().pow(2)
        for order, lattice_sum in _SQUARE_LATTICE_SUMS.items():
            # sum over atom pairs of q_i q_j (z_i - z_j)^order by the binomial theorem
            binomial = torch.tensor(
                [math.comb(order, k) * (-1) ** (order - k) for k in range(order + 1)],
                dtype=torch.float64,
                device=state.device,
            )
            pair_sum = (
                binomial * moments[:, : order + 1] * moments[:, : order + 1].flip(1)
            )
            energy = energy - lattice_sum / order * pair_sum.sum(dim=1).real
        energy = torch.where(is_wire, energy / period, 0.0)
        energy = energy * UnitConversion.e2_per_Ang_to_eV
        forces = -torch.autograd.grad(energy.sum(), positions)[0]
    return wire_axis, energy.detach(), forces


def _csr_neighbor_list(
    model: DSFCoulombModel | EwaldModel | PMEModel, state: SimState
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The model's neighbor list in the CSR form the nvalchemiops kernels take."""
    edge_index, _, unit_shifts = model.neighbor_list_fn(
        state.positions, state.row_vector_cell, state.pbc, model.cutoff, state.system_idx
    )
    return transforms.build_csr_neighbor_list(edge_index, unit_shifts, state.n_atoms)


def _results(
    model: DSFCoulombModel | EwaldModel | PMEModel,
    state: SimState,
    out: torch.Tensor | tuple[torch.Tensor, ...],
    *,
    per_atom_energy: bool,
    vacuum: _Vacuum | None = None,
) -> dict[str, torch.Tensor]:
    """Detached results in eV units and the model dtype from nvalchemiops outputs.

    nvalchemiops returns the negative strain-gradient virial; TorchSim stress
    follows dE / dstrain / volume, matching ASE and other TorchSim models.
    """
    if not isinstance(out, tuple):
        out = (out,)
    energy = out[0] * UnitConversion.e2_per_Ang_to_eV
    if per_atom_energy:
        system_energy = torch.zeros(
            state.n_systems, dtype=torch.float64, device=state.device
        )
        energy = system_energy.scatter_add(0, state.system_idx.long(), energy)
    forces = out[1] * UnitConversion.e2_per_Ang_to_eV if len(out) > 1 else None
    virial = out[-1] * UnitConversion.e2_per_Ang_to_eV
    if vacuum is not None and vacuum.is_wire.any():
        energy = energy + vacuum.wire_energy
        if forces is not None:
            forces = forces + vacuum.wire_forces
        if model.compute_stress and forces is not None:
            virial = _wire_virial(state, vacuum, forces, virial)
    results = {"energy": energy}
    if model.compute_forces and forces is not None:
        results["forces"] = forces
    if model.compute_stress:
        results["stress"] = -virial / state.volume[:, None, None]
    return {key: val.to(model.dtype).detach() for key, val in results.items()}


def _wire_virial(
    state: SimState, vacuum: _Vacuum, forces: torch.Tensor, virial: torch.Tensor
) -> torch.Tensor:
    """Virial of wires from their forces, replacing the kernel's.

    The kernel's virial strains the padded lattice too, on which the energy of a
    wire doesn't depend. Only its component along the wire axis is the wire's, up
    to the correction energy, which scales like the inverse period. A strain
    across the axis only moves the atoms, so those components follow from the
    forces, as do the mixed ones by rotational invariance.
    """
    axis = vacuum.wire_axis.to(torch.float64)
    forces, positions = forces.to(torch.float64), state.positions.to(torch.float64)
    outer = positions[:, :, None] * forces[:, None, :]
    force_virial = torch.zeros(
        state.n_systems, 3, 3, dtype=torch.float64, device=state.device
    ).index_add(0, state.system_idx, outer)
    across = torch.eye(3, dtype=torch.float64, device=state.device) - (
        axis[:, :, None] * axis[:, None, :]
    )
    in_plane = across @ force_virial @ across
    mixed = (across @ force_virial @ axis[:, :, None]) * axis[:, None, :]
    along = torch.einsum("si,sij,sj->s", axis, virial.to(torch.float64), axis)
    along = (along + vacuum.wire_energy)[:, None, None] * (
        axis[:, :, None] * axis[:, None, :]
    )
    wire_virial = (in_plane + in_plane.mT) / 2 + mixed + mixed.mT + along
    return torch.where(vacuum.is_wire[:, None, None], wire_virial.to(virial), virial)


class DSFCoulombModel(ModelInterface):
    """Damped Shifted Force electrostatics as a :class:`ModelInterface`.

    Uses the ``nvalchemiops`` DSF kernel for O(N) electrostatic energy,
    forces, and (optionally) stress.  All user-facing quantities are in
    metal units (Angstrom / eV); the Coulomb constant ``ke`` is baked in.

    Per-atom partial charges are read from ``state.partial_charges``.

    Args:
        cutoff: Real-space cutoff in Angstrom.
        alpha: DSF damping parameter. 0.0 gives shifted-force bare Coulomb.
        device: Compute device. Defaults to CUDA if available, else CPU.
        dtype: Floating-point dtype. Defaults to ``torch.float64``.
        compute_forces: Whether to return forces. Defaults to True.
        compute_stress: Whether to return stress. Defaults to True.
        neighbor_list_fn: Neighbor-list constructor. Defaults to ``torchsim_nl``.
    """

    @dcite("10.1063/1.2206581", description="Fennell & Gezelter DSF method")
    def __init__(
        self,
        cutoff: float = 10.0,
        *,
        alpha: float = 0.2,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        compute_forces: bool = True,
        compute_stress: bool = True,
        neighbor_list_fn: NeighborListFn = torchsim_nl,
    ) -> None:
        """Initialize the DSF Coulomb model."""
        super().__init__()
        self._device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._dtype = dtype
        self._compute_forces = compute_forces
        self._compute_stress = compute_stress
        self._memory_scales_with = "n_atoms_x_density"
        self.neighbor_list_fn = neighbor_list_fn
        self.cutoff = cutoff
        self.alpha = alpha

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Compute DSF electrostatic energy, forces, and stress.

        Args:
            state: Simulation state with ``partial_charges`` set as an
                atom extra (shape ``[n_atoms]``).
            **_kwargs: Unused; accepted for interface compatibility.

        Returns:
            dict with ``"energy"`` [n_systems], ``"forces"`` [n_atoms, 3],
            and (if ``compute_stress``) ``"stress"`` [n_systems, 3, 3].
        """
        if not state.has_extras("partial_charges"):
            raise ValueError("Partial charges are required for DSF Coulomb summation.")

        edge_index, neighbor_ptr, unit_shifts = _csr_neighbor_list(self, state)
        out = dsf_coulomb(
            positions=state.positions,
            charges=state.partial_charges,
            cutoff=self.cutoff,
            alpha=self.alpha,
            neighbor_list=edge_index,
            neighbor_ptr=neighbor_ptr,
            unit_shifts=unit_shifts,
            cell=state.row_vector_cell.contiguous(),
            batch_idx=state.system_idx.to(torch.int32),
            # the kernel only returns the virial together with the forces
            compute_forces=self._compute_forces or self._compute_stress,
            compute_virial=self._compute_stress,
            num_systems=state.n_systems,
        )
        results = _results(self, state, out, per_atom_energy=False)
        if self._compute_stress:  # zero-volume (molecule) cells get zero stress
            has_volume = state.volume[:, None, None] > 0
            results["stress"] = torch.where(has_volume, results["stress"], 0)
        return results


class EwaldModel(ModelInterface):
    """Classical Ewald summation as a :class:`ModelInterface`.

    Uses the ``nvalchemiops`` Ewald kernel for exact periodic electrostatics.
    Returns per-atom energies that are aggregated to per-system.  All
    user-facing quantities are in metal units (Angstrom / eV).

    Per-atom partial charges are read from ``state.partial_charges``.

    Non-periodic states get the bare Coulomb sum over all atom pairs and zero stress.

    Slabs (two periodic axes) and wires (one) are isolated from their images along
    the non-periodic axes up to ``accuracy``, whatever vacuum the cell has: the
    cell vectors of those axes only set the volume the stress refers to. A wire
    must be charge neutral, and a charged slab needs a cell with enough vacuum,
    since its energy depends on the cell height.

    Args:
        cutoff: Real-space cutoff in Angstrom.
        accuracy: Target accuracy, which sets the Ewald splitting parameter and the
            reciprocal-space cutoff together with ``cutoff``.
        device: Compute device. Defaults to CUDA if available, else CPU.
        dtype: Floating-point dtype. Defaults to ``torch.float64``.
        compute_forces: Whether to return forces. Defaults to True.
        compute_stress: Whether to return stress. Defaults to True.
        neighbor_list_fn: Neighbor-list constructor. Defaults to ``torchsim_nl``.
    """

    @dcite("10.1002/andp.19213690304", description="Ewald summation method")
    def __init__(
        self,
        cutoff: float = 10.0,
        *,
        accuracy: float = 1e-6,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        compute_forces: bool = True,
        compute_stress: bool = True,
        neighbor_list_fn: NeighborListFn = torchsim_nl,
    ) -> None:
        """Initialize the Ewald model."""
        super().__init__()
        self._device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._dtype = dtype
        self._compute_forces = compute_forces
        self._compute_stress = compute_stress
        self._memory_scales_with = "n_atoms_x_density"
        self.neighbor_list_fn = neighbor_list_fn
        self.cutoff = cutoff
        self.accuracy = accuracy

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Compute Ewald electrostatic energy, forces, and stress.

        Args:
            state: Simulation state with ``partial_charges`` set as an
                atom extra (shape ``[n_atoms]``).
            **_kwargs: Unused; accepted for interface compatibility.

        Returns:
            dict with ``"energy"`` [n_systems], ``"forces"`` [n_atoms, 3],
            and (if ``compute_stress``) ``"stress"`` [n_systems, 3, 3].
        """
        if not state.has_extras("partial_charges"):
            raise ValueError("Partial charges are required for Ewald summation.")
        if (results := _aperiodic_result(self, state)) is not None:
            return results
        edge_index, neighbor_ptr, unit_shifts = _csr_neighbor_list(self, state)
        vacuum = _pad_vacuum(state, self.accuracy, self.cutoff)
        # The real-space cutoff is fixed, so alpha and k_cutoff follow from accuracy
        log_accuracy = math.log(self.accuracy)
        out = ewald_summation(
            positions=state.positions,
            charges=state.partial_charges,
            cell=vacuum.cell.contiguous(),
            alpha=math.sqrt(-log_accuracy) / self.cutoff,
            k_cutoff=-2.0 * log_accuracy / self.cutoff,
            neighbor_list=edge_index,
            neighbor_ptr=neighbor_ptr,
            neighbor_shifts=unit_shifts,
            batch_idx=state.system_idx.to(torch.int32),
            # the virial of a wire follows from its forces
            compute_forces=self._compute_forces
            or (self._compute_stress and bool(vacuum.is_wire.any())),
            compute_virial=self._compute_stress,
            accuracy=self.accuracy,
            pbc=state.pbc,
            slab_correction=not state.pbc.all(),
        )
        results = _results(self, state, out, per_atom_energy=True, vacuum=vacuum)
        # A batch shares one k-space grid, which can give a small cell a 0/0 virial
        if self._compute_stress and state.n_systems > 1:
            stress = results["stress"]
            non_finite = ~torch.isfinite(stress).all(dim=(1, 2))
            for sys_idx in non_finite.nonzero().flatten().tolist():
                stress[sys_idx] = self(state[sys_idx])["stress"][0]
        return results


class PMEModel(ModelInterface):
    """Particle Mesh Ewald electrostatics as a :class:`ModelInterface`.

    Uses the ``nvalchemiops`` PME kernel for O(N log N) periodic
    electrostatics.  Returns per-atom energies that are aggregated to
    per-system.  All user-facing quantities are in metal units
    (Angstrom / eV).

    Per-atom partial charges are read from ``state.partial_charges``.

    Non-periodic states get the bare Coulomb sum over all atom pairs and zero stress.

    Slabs (two periodic axes) and wires (one) are isolated from their images along
    the non-periodic axes up to ``accuracy``, whatever vacuum the cell has: the
    cell vectors of those axes only set the volume the stress refers to. A wire
    must be charge neutral, and a charged slab needs a cell with enough vacuum,
    since its energy depends on the cell height. Explicit ``mesh_dimensions`` grow
    with the vacuum that is added, keeping their spacing.

    Args:
        cutoff: Real-space cutoff in Angstrom.
        accuracy: Target accuracy, which sets the Ewald splitting parameter and the
            default mesh together with ``cutoff``.
        mesh_spacing: Optional mesh spacing (Angstrom) for automatic mesh sizing.
        mesh_dimensions: Explicit FFT mesh dimensions ``(nx, ny, nz)``.
        spline_order: B-spline interpolation order. Defaults to 4.
        device: Compute device. Defaults to CUDA if available, else CPU.
        dtype: Floating-point dtype. Defaults to ``torch.float64``.
        compute_forces: Whether to return forces. Defaults to True.
        compute_stress: Whether to return stress. Defaults to True.
        neighbor_list_fn: Neighbor-list constructor. Defaults to ``torchsim_nl``.
    """

    @dcite("10.1063/1.464397", description="Darden et al. PME method")
    @dcite("10.1063/1.470117", "Smooth PME with B-splines")
    def __init__(
        self,
        cutoff: float = 10.0,
        *,
        accuracy: float = 1e-6,
        mesh_spacing: float | None = None,
        mesh_dimensions: tuple[int, int, int] | None = None,
        spline_order: int = 4,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        compute_forces: bool = True,
        compute_stress: bool = True,
        neighbor_list_fn: NeighborListFn = torchsim_nl,
    ) -> None:
        """Initialize the PME model."""
        super().__init__()
        self._device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._dtype = dtype
        self._compute_forces = compute_forces
        self._compute_stress = compute_stress
        self._memory_scales_with = "n_atoms_x_density"
        self.neighbor_list_fn = neighbor_list_fn
        self.cutoff = cutoff
        self.accuracy = accuracy
        self.mesh_spacing = mesh_spacing
        self.mesh_dimensions = mesh_dimensions
        self.spline_order = spline_order

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Compute PME electrostatic energy, forces, and stress.

        Args:
            state: Simulation state with ``partial_charges`` set as an
                atom extra (shape ``[n_atoms]``).
            **_kwargs: Unused; accepted for interface compatibility.

        Returns:
            dict with ``"energy"`` [n_systems], ``"forces"`` [n_atoms, 3],
            and (if ``compute_stress``) ``"stress"`` [n_systems, 3, 3].
        """
        if not state.has_extras("partial_charges"):
            raise ValueError("Partial charges are required for PME summation.")
        if (results := _aperiodic_result(self, state)) is not None:
            return results
        edge_index, neighbor_ptr, unit_shifts = _csr_neighbor_list(self, state)
        vacuum = _pad_vacuum(state, self.accuracy, self.cutoff)
        batch_idx = state.system_idx.to(torch.int32) if state.n_systems > 1 else None
        pme_kwargs: dict[str, Any] = {
            "positions": state.positions,
            "charges": state.partial_charges,
            "cell": vacuum.cell.contiguous(),
            # The real-space cutoff is fixed, so alpha follows from accuracy
            "alpha": math.sqrt(-math.log(self.accuracy)) / self.cutoff,
            "neighbor_list": edge_index,
            "neighbor_ptr": neighbor_ptr,
            "neighbor_shifts": unit_shifts,
            "batch_idx": batch_idx,
            # the virial of a wire follows from its forces
            "compute_forces": self._compute_forces
            or (self._compute_stress and bool(vacuum.is_wire.any())),
            "compute_virial": self._compute_stress,
            "accuracy": self.accuracy,
            "spline_order": self.spline_order,
            "pbc": state.pbc,
            "slab_correction": not state.pbc.all(),
        }
        if self.mesh_spacing is not None:
            pme_kwargs["mesh_spacing"] = self.mesh_spacing
        if self.mesh_dimensions is not None:
            # keep the mesh spacing along cell vectors that were padded with vacuum
            growth = vacuum.cell.norm(dim=-1) / state.row_vector_cell.norm(dim=-1)
            growth = growth.max(dim=0).values.clamp(min=1).tolist()
            pme_kwargs["mesh_dimensions"] = tuple(
                math.ceil(n_points * ratio)
                for n_points, ratio in zip(self.mesh_dimensions, growth, strict=True)
            )
        out = particle_mesh_ewald(**pme_kwargs)
        return _results(self, state, out, per_atom_energy=True, vacuum=vacuum)
