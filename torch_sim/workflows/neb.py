"""Nudged Elastic Band (NEB) workflow.

Each band is stored as consecutive systems ``[initial, image_1, ..., image_n, final]``
that share one ``group_idx``, so FIRE couples all images of a band (power ``F · v``,
velocity mixing and step size) and batching keeps a band in one batch. Several
bands with different reactions, atom counts or cells can be optimized together: every
band adapts its own FIRE parameters and leaves the batch once it has converged.

The endpoints stay in the optimized state with zero NEB force, so the optimizers leave
them in place and every batch carries the energies the tangents need. That costs two
extra model evaluations per band and step.

Bands keep their cell fixed by default. Cell deformation can be enabled by setting
``cell_deformation=True``, which will use the generalized solid-state NEB (G-SSNEB).
"""

import functools
import math
from collections.abc import Callable
from itertools import starmap
from typing import Any

import torch

from torch_sim._duecredit import dcite
from torch_sim.constraints import FixAtoms, FixSymmetry
from torch_sim.math import _sum_per_system, batched_vdot
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers import OPTIM_REGISTRY, CellOptimState, Optimizer, OptimState
from torch_sim.optimizers.cell_filters import CellFilter
from torch_sim.runners import generate_force_convergence_fn, optimize
from torch_sim.state import (
    SimState,
    concatenate_states,
    initialize_state,
    require_full_pbc,
)
from torch_sim.typing import StateLike


def _minimum_image(
    dr: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor
) -> torch.Tensor:
    """Shortest periodic images of displacements, exact in any cell.

    Rounding fractional coordinates is only exact in reduced cells, so every lattice
    shift that could still shorten a displacement is tried.

    Args:
        dr (torch.Tensor): Displacements with shape ``(n, 3)``.
        cell (torch.Tensor): Cell with the lattice vectors as columns, ``(3, 3)``.
        pbc (torch.Tensor): Periodicity of each lattice vector, ``(3,)``.

    Returns:
        torch.Tensor: The displacements' shortest periodic images.
    """
    if not pbc.any() or len(dr) == 0:
        return dr
    inverse = torch.linalg.inv(cell)
    fractional = dr @ inverse.mT
    dr = dr - (torch.round(fractional) * pbc) @ cell.mT
    # A shorter image d + shift has |shift| <= 2 |d|, which bounds the shift's
    # fractional coordinates by 2 |d| times the norms of the inverse cell's rows
    max_length = torch.linalg.vector_norm(dr, dim=1).max()
    bounds = (2 * max_length * torch.linalg.vector_norm(inverse, dim=1)).ceil() * pbc
    shifts = torch.cartesian_prod(
        *(torch.arange(-int(bound), int(bound) + 1, device=dr.device) for bound in bounds)
    ).to(dr.dtype)
    images = dr[:, None] + (shifts @ cell.mT)[None]
    shortest = torch.linalg.vector_norm(images, dim=2).argmin(dim=1)
    return images[torch.arange(len(dr), device=dr.device), shortest]


def _validate_endpoints(  # noqa: C901
    initial: SimState, final: SimState, *, cell_deformation: bool
) -> None:
    """Check that two batches of endpoints define bands."""
    if not torch.equal(initial.system_idx, final.system_idx):
        raise ValueError("Initial and final states must have the same atoms per system.")
    if not torch.equal(initial.atomic_numbers, final.atomic_numbers):
        raise ValueError("Initial and final states must have the same atom types.")
    if not torch.equal(initial.pbc, final.pbc):
        raise ValueError("Initial and final states must have the same PBC setting.")
    if not cell_deformation and not torch.allclose(initial.cell, final.cell):
        raise ValueError(
            "NEB keeps the cell fixed, so the endpoint cells must match. Set "
            "cell_deformation=True to deform the cell along the band (G-SSNEB)."
        )
    if [type(con) for con in initial.constraints] != [
        type(con) for con in final.constraints
    ]:
        raise ValueError("Initial and final states must have matching constraints.")
    for con_init, con_final in zip(initial.constraints, final.constraints, strict=True):
        for index in ("atom_idx", "system_idx"):
            if hasattr(con_init, index) and not torch.equal(
                getattr(con_init, index).sort().values,
                getattr(con_final, index).sort().values,
            ):
                raise ValueError(
                    "Endpoint constraints must act on the same atoms and systems."
                )

    if cell_deformation:
        require_full_pbc(initial, "G-SSNEB")

        handedness = (initial.cell_handedness, final.cell_handedness)
        if not all(signs.all() for signs in handedness):
            raise ValueError("G-SSNEB requires cells with a nonzero volume.")

        handedness = [torch.linalg.det(state.cell).sign() for state in (initial, final)]
        if not torch.equal(*handedness):
            raise ValueError("Initial and final cells must have the same handedness.")

        if any(isinstance(con, FixSymmetry) for con in initial.constraints):
            raise ValueError(
                "FixSymmetry holds the symmetry of one cell, so it can't constrain a "
                "band with cell_deformation=True."
            )


def _to_cartesian(
    fractional: torch.Tensor, cell: torch.Tensor, system_idx: torch.Tensor
) -> torch.Tensor:
    """Cartesian vectors of every atom from fractional ones, in column-vector cells."""
    return torch.bmm(cell[system_idx], fractional.unsqueeze(2)).squeeze(2)


def _to_fractional(
    vectors: torch.Tensor, cell: torch.Tensor, system_idx: torch.Tensor
) -> torch.Tensor:
    """Fractional vectors of every atom from Cartesian ones, in column-vector cells."""
    return torch.bmm(torch.linalg.inv(cell)[system_idx], vectors.unsqueeze(2)).squeeze(2)


def _standard_cell(state: SimState) -> SimState:
    """Rotate every system to its right-handed upper triangular form."""
    rotation, cell = torch.linalg.qr(state.cell)
    # Positive diagonal elements make the form unique and right-handed
    signs = torch.diagonal(cell, dim1=1, dim2=2).sign()
    rotation, cell = rotation * signs[:, None], cell * signs[:, :, None]
    # This would mirror the atoms of left-handed cells, so invert them back
    rotation = rotation * state.cell_handedness[:, None, None]

    directional = sorted(
        key
        for key, value in (state.system_extras | state.atom_extras).items()
        if value.ndim > 1 and value.shape[-1] == 3
    )
    identity = torch.eye(3, device=state.device, dtype=state.dtype)
    if directional and not torch.allclose(rotation, identity.expand_as(rotation)):
        raise ValueError(
            "cell_deformation=True would rotate the systems but not their "
            f"{directional}. Give the endpoints ASE's Cell.standard_form, or remove "
            "these extras."
        )

    state = state.clone()
    state.positions = torch.bmm(
        state.positions.unsqueeze(1), rotation[state.system_idx]
    ).squeeze(1)
    state.cell = cell.triu()

    return state


def _shortest_displacement(
    start: torch.Tensor,
    end: torch.Tensor,
    cell: torch.Tensor,
    state: SimState,
    *,
    remove_translation: bool = False,
) -> torch.Tensor:
    """Shortest displacements between two sets of positions, without spurious parts.

    Moving an atom by a lattice vector, or all atoms of a periodic system together, does
    not change its energy, but would count as part of the path.

    Args:
        start (torch.Tensor): Initial positions, shape ``(n_atoms, 3)``.
        end (torch.Tensor): Final positions, shape ``(n_atoms, 3)``.
        cell (torch.Tensor): Cells that both positions refer to, with the lattice vectors
            as columns, shape ``(n_systems, 3, 3)``.
        state (SimState): Systems of the atoms, with their periodicity and constraints.
        remove_translation (bool): Whether to also remove the net displacement of every
            system without ``FixAtoms``. Needs fully periodic systems. Defaults to False.

    Returns:
        torch.Tensor: Displacements from ``start`` to the periodic images of ``end``
            closest to it, shape ``(n_atoms, 3)``.

    Raises:
        ValueError: If an atom under ``FixAtoms`` is displaced.
    """
    system_idx, n_systems = state.system_idx, state.n_systems
    fixed_atoms = [con.atom_idx for con in state.constraints if isinstance(con, FixAtoms)]
    can_translate = torch.ones(n_systems, 1, dtype=torch.bool, device=state.device)
    for atom_idx in fixed_atoms:
        can_translate[system_idx[atom_idx]] = False

    displacement = end - start
    if remove_translation:
        # The closest images depend on the translation, and its mean on the images. A
        # circular mean is the same for all images, so it comes first.
        angles = 2 * math.pi * _to_fractional(displacement, cell, system_idx)
        sine = _sum_per_system(angles.sin(), system_idx, n_systems)
        cosine = _sum_per_system(angles.cos(), system_idx, n_systems)
        translation = can_translate * torch.atan2(sine, cosine) / (2 * math.pi)
        displacement = displacement - _to_cartesian(
            translation[system_idx], cell, system_idx
        )

    per_system = displacement.split(state.n_atoms_per_system.tolist())
    images = starmap(_minimum_image, zip(per_system, cell, state.pbc, strict=True))
    displacement = torch.cat(list(images))
    for atom_idx in fixed_atoms:
        # compare positions, so tolerances scale like those of the endpoints
        if not torch.allclose(
            start[atom_idx] + displacement[atom_idx], start[atom_idx], atol=1e-4
        ):
            raise ValueError(
                "Fixed atoms must sit at the same positions, relative to the cell, in "
                "both ends."
            )

    if remove_translation:
        total = _sum_per_system(displacement, system_idx, n_systems)
        mean = can_translate * total / state.n_atoms_per_system[:, None]
        displacement = displacement - mean[system_idx]
    return displacement


def _align_endpoints(initial: SimState, final: SimState) -> tuple[SimState, SimState]:
    """Remove spurious rotations and translations between endpoints of different cells.

    What is left between them is the deformation of the cell and the shortest
    displacements of the atoms, measured as differences of fractional coordinates in the
    average cell.

    Args:
        initial (SimState): Initial endpoints, one system per band.
        final (SimState): Final endpoints, matching ``initial`` system by system.

    Returns:
        tuple[SimState, SimState]: Copies of both endpoints, rotated to standard cells,
            see :func:`_standard_cell`. The atoms of ``final`` are also translated to end
            the displacements of :func:`_shortest_displacement`.
    """
    initial, final = _standard_cell(initial), _standard_cell(final)
    system_idx, mean_cell = initial.system_idx, (initial.cell + final.cell) / 2
    start, end = (
        _to_fractional(state.positions, state.cell, system_idx)
        for state in (initial, final)
    )

    displacement = _shortest_displacement(
        _to_cartesian(start, mean_cell, system_idx),
        _to_cartesian(end, mean_cell, system_idx),
        mean_cell,
        initial,
        remove_translation=True,
    )

    end = start + _to_fractional(displacement, mean_cell, system_idx)
    final.positions = _to_cartesian(end, final.cell, system_idx)

    return initial, final


def interpolate_path(
    initial: SimState,
    final: SimState,
    n_images: int,
    *,
    cell_deformation: bool = False,
) -> SimState:
    """Linearly interpolate NEB bands between batched endpoints.

    Args:
        initial (SimState): Initial endpoints, one system per band. Only the
            :class:`SimState` attributes are kept, so the output of
            :func:`torch_sim.optimize` can be passed as is. Bands are unseeded.
        final (SimState): Final endpoints, matching ``initial`` system by system.
        n_images (int): Number of movable images per band.
        cell_deformation (bool): Whether the endpoints may have different cells, which
            are then interpolated along with the fractional coordinates of the atoms.
            The lattice vectors of both cells must correspond one by one. Defaults to
            False.

    Returns:
        SimState: Bands of ``n_images + 2`` consecutive systems each, one
            ``group_idx`` per band. Images follow the minimum-image displacement
            between the endpoints, so in periodic cells the final endpoint is stored
            as the periodic image of ``final`` closest to ``initial``.
            With ``cell_deformation``, all systems are rotated to their standard
            right-handed, upper triangular form. Periodic images are then the
            closest in the average cell of the endpoints, and ``final`` is shifted to
            remove the net translation of bands without ``FixAtoms``.
    """
    # Drop optimizer variables, forces and optimizer groups of relaxed endpoints, and
    # their random streams, which the images of a band would share
    initial = SimState.from_state(initial, group_idx=None)
    final = SimState.from_state(final, group_idx=None)
    initial.unseed()
    final.unseed()
    _validate_endpoints(initial, final, cell_deformation=cell_deformation)
    if isinstance(n_images, bool) or not isinstance(n_images, int) or n_images < 1:
        raise ValueError(f"n_images must be a positive integer, got {n_images!r}")

    # For G-SSNEB, we remove spurious rotations and translations
    # In both cases, we find the set of shortest displacements that maps atoms
    # from the initial to the final state
    if cell_deformation:
        initial, final = _align_endpoints(initial, final)
        system_idx = initial.system_idx
        start, end = (
            _to_fractional(state.positions, state.cell, system_idx)
            for state in (initial, final)
        )
    else:
        displacement = _shortest_displacement(
            initial.positions, final.positions, initial.cell, initial
        )
        raw_displacement = final.positions - initial.positions
        final.positions = final.positions + (displacement - raw_displacement)

    images = [initial.clone() for _ in range(n_images)]
    for image_idx, image in enumerate(images, start=1):
        fraction = image_idx / (n_images + 1)
        if cell_deformation:
            image.cell = initial.cell + fraction * (final.cell - initial.cell)
            fractional = start + fraction * (end - start)
            image.positions = _to_cartesian(fractional, image.cell, system_idx)
        else:
            image.positions = initial.positions + fraction * displacement

    # concatenate_states orders systems image by image, reorder them band by band
    n_bands, n_per_band = initial.n_systems, n_images + 2
    band_order = torch.arange(n_per_band * n_bands, device=initial.device)
    bands = concatenate_states([initial, *images, final])[
        band_order.view(n_per_band, n_bands).T.flatten()
    ]
    bands.group_idx = torch.arange(n_bands, device=initial.device).repeat_interleave(
        n_per_band
    )
    return bands


def neb_forces(
    state: SimState,
    energy: torch.Tensor,
    forces: torch.Tensor,
    *,
    spring_constant: float,
    climb: bool,
) -> torch.Tensor:
    """Compute NEB forces for every band in a state.

    Uses the improved tangent of Henkelman and Jónsson, J. Chem. Phys. 113, 9978
    (2000), springs of equal stiffness acting along the tangent only, and optionally
    the climbing image of Henkelman, Uberuaga and Jónsson, J. Chem. Phys. 113, 9901
    (2000), which is the highest-energy movable image of each band.

    Args:
        state (SimState): Bands as built by :func:`interpolate_path`: each group is
            one band of consecutive systems that start and end with an endpoint.
            Displacements between neighboring images are taken as is, without the
            minimum-image convention.
        energy (torch.Tensor): Energy of every system, shape ``(n_systems,)``.
        forces (torch.Tensor): True forces, shape ``(n_atoms, 3)``.
        spring_constant (float): Spring constant in eV/Å².
        climb (bool): Whether the highest-energy image of each band climbs.

    Returns:
        torch.Tensor: NEB forces with shape ``(n_atoms, 3)``, zero on the endpoints.
    """
    stride = _atom_stride(state)
    return _project_forces(
        state,
        energy,
        forces,
        _shift_images(state.positions, stride) - state.positions,
        system_idx=state.system_idx,
        stride=stride,
        spring_constant=spring_constant,
        climb=climb,
    )


def _project_forces(
    state: SimState,
    energy: torch.Tensor,
    forces: torch.Tensor,
    steps: torch.Tensor,
    *,
    system_idx: torch.Tensor,
    stride: torch.Tensor,
    spring_constant: float,
    climb: bool,
) -> torch.Tensor:
    """Nudge the forces along each band, see :func:`neb_forces`.

    Args:
        state (SimState): Bands as built by :func:`interpolate_path`.
        energy (torch.Tensor): Energy of every system, shape ``(n_systems,)``.
        forces (torch.Tensor): True forces on all degrees of freedom of the bands, one
            row of three per atom and per any other part, such as a lattice vector,
            shape ``(n_rows, 3)``.
        steps (torch.Tensor): Steps of the rows to the next image, ``(n_rows, 3)``.
        system_idx (torch.Tensor): System of every row, shape ``(n_rows,)``.
        stride (torch.Tensor): Rows between every row and its counterpart in the next
            image, shape ``(n_rows,)``.
        spring_constant (float): Spring constant in eV/Å².
        climb (bool): Whether the highest-energy image of each band climbs.

    Returns:
        torch.Tensor: NEB forces with shape ``(n_rows, 3)``, zero on the endpoints.
    """
    n_systems = state.n_systems
    dr_plus, dr_minus = steps, _shift_images(steps, -stride)

    tangent = _improved_tangent(energy, dr_minus, dr_plus, system_idx)
    force_along_tangent = batched_vdot(forces, tangent, system_idx, n_systems=n_systems)
    length_minus, length_plus = (
        batched_vdot(dr, dr, system_idx, n_systems=n_systems).sqrt()
        for dr in (dr_minus, dr_plus)
    )
    spring = spring_constant * (length_plus - length_minus)
    tangent_coeff = spring - force_along_tangent
    if climb:
        is_climber = _is_climber(state, energy)
        tangent_coeff = torch.where(is_climber, -2 * force_along_tangent, tangent_coeff)

    neb = forces + tangent_coeff[system_idx, None] * tangent
    return neb.masked_fill(_is_endpoint(state)[system_idx, None], 0)


@dcite("10.1063/1.3684549")
def cell_deformation_neb_forces(
    state: SimState,
    energy: torch.Tensor,
    forces: torch.Tensor,
    stress: torch.Tensor,
    *,
    spring_constant: float,
    climb: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute NEB forces and stresses for every band in a state.

    Implements the generalized solid-state NEB of Sheppard et al., J. Chem. Phys. 136,
    074103 (2012), without external stress. Tangents, springs and climbing images are
    those of :func:`neb_forces`, for bands in the joint space of the atoms and the
    strain. A length per system, see :func:`_strain_scale`, gives strains the units of
    displacements. Displacements are differences of fractional coordinates in the
    average cell of two images, so a homogeneous deformation moves no atoms.

    Args:
        state (SimState): Bands as built by :func:`interpolate_path` with
            ``cell_deformation=True``, i.e. with upper triangular cells.
        energy (torch.Tensor): Energy of every system, shape ``(n_systems,)``.
        forces (torch.Tensor): True forces, shape ``(n_atoms, 3)``.
        stress (torch.Tensor): True stress, shape ``(n_systems, 3, 3)``.
        spring_constant (float): Spring constant in eV/Å².
        climb (bool): Whether the highest-energy image of each band climbs.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: NEB forces with shape ``(n_atoms, 3)`` and NEB
            stresses with shape ``(n_systems, 3, 3)``, both zero on the endpoints. The
            stresses are upper triangular, so cells that follow them do not rotate.
    """
    n_systems, n_atoms = state.n_systems, state.n_atoms
    system_idx, cell, inverse = state.system_idx, state.cell, torch.linalg.inv(state.cell)
    atom_stride = _atom_stride(state)
    next_cell, next_inverse = _shift_images(cell, 1), _shift_images(inverse, 1)
    fractional = _to_fractional(state.positions, cell, system_idx)
    displacement = _to_cartesian(
        _shift_images(fractional, atom_stride) - fractional,
        (cell + next_cell) / 2,
        system_idx,
    )
    # Averaged over both reference cells, so reversing the band only flips the sign
    strain = ((next_cell - cell) @ (inverse + next_inverse) / 2).triu()

    scale = _strain_scale(state)[:, None, None]
    volume = state.volume[:, None, None]
    # The cell of every system adds three rows to those of its atoms
    cell_system_idx = torch.arange(n_systems, device=state.device).repeat_interleave(3)
    neb = _project_forces(
        state,
        energy,
        torch.cat([forces, (-volume * stress.triu() / scale).flatten(0, 1)]),
        torch.cat([displacement, (scale * strain).flatten(0, 1)]),
        system_idx=torch.cat([system_idx, cell_system_idx]),
        stride=torch.cat([atom_stride, torch.full_like(cell_system_idx, 3)]),
        spring_constant=spring_constant,
        climb=climb,
    )
    cell_neb = neb[n_atoms:].view(n_systems, 3, 3)
    return neb[:n_atoms], -scale * cell_neb / volume


def _strain_scale(state: SimState) -> torch.Tensor:
    """Convert the strains of every system to displacements.

    This is the Jacobian of G-SSNEB, ``V**(1/3) * n_atoms**(1/6)``: the mean distance
    between atoms, times ``sqrt(n_atoms)`` to grow with the system size as the
    displacements do.

    Args:
        state (SimState): Bands as built by :func:`interpolate_path`.

    Returns:
        torch.Tensor: The length in Å, equal in all images of a band, shape
            ``(n_systems,)``.
    """
    endpoint_volume = state.volume * _is_endpoint(state)
    mean_volume = _sum_per_system(endpoint_volume, state.group_idx, state.n_groups) / 2
    n_atoms = state.n_atoms_per_system.to(state.dtype)  # int ** float is float32
    return mean_volume[state.group_idx] ** (1 / 3) * n_atoms ** (1 / 6)


def _is_endpoint(state: SimState) -> torch.Tensor:
    """Find the first and last system of every band.

    Args:
        state (SimState): Bands as built by :func:`interpolate_path`.

    Returns:
        torch.Tensor: Mask that is True for endpoints, shape ``(n_systems,)``.
    """
    group_idx = state.group_idx
    is_endpoint = torch.ones(state.n_systems, dtype=torch.bool, device=state.device)
    is_endpoint[1:-1] = (group_idx[1:-1] != group_idx[:-2]) | (
        group_idx[1:-1] != group_idx[2:]
    )
    return is_endpoint


def _atom_stride(state: SimState) -> torch.Tensor:
    """Count the rows between every atom and the same atom in the next image.

    Args:
        state (SimState): Bands as built by :func:`interpolate_path`, whose images have
            equal atom counts.

    Returns:
        torch.Tensor: Atom count of every atom's system, shape ``(n_atoms,)``.
    """
    return state.n_atoms_per_system[state.system_idx]


def _shift_images(values: torch.Tensor, stride: torch.Tensor | int) -> torch.Tensor:
    """Replace every row by the one ``stride`` rows further along.

    Args:
        values (torch.Tensor): One row per atom or system, shape ``(n_rows, ...)``.
        stride (torch.Tensor | int): Rows to the same atom or system in the next image,
            so 1 for systems and :func:`_atom_stride` for atoms. Negative for the
            previous image.

    Returns:
        torch.Tensor: Values in the next or previous image, with the shape of ``values``.
            Those beyond the endpoints of a band are arbitrary.
    """
    rows = torch.arange(len(values), device=values.device)
    return values[(rows + stride).clamp(0, len(values) - 1)]


def _improved_tangent(
    energy: torch.Tensor,
    dr_minus: torch.Tensor,
    dr_plus: torch.Tensor,
    system_idx: torch.Tensor,
) -> torch.Tensor:
    """Unit tangent of the band at every image, see :func:`neb_forces`.

    On a slope, it follows the step between the image and its higher neighbor. At an
    extremum, it averages both steps, weighted by energy differences. It always points
    towards the final endpoint.

    Args:
        energy (torch.Tensor): Energy of every system, shape ``(n_systems,)``.
        dr_minus (torch.Tensor): Steps from the previous image, shape ``(n_rows, 3)``.
        dr_plus (torch.Tensor): Steps to the next image, shape ``(n_rows, 3)``.
        system_idx (torch.Tensor): System of every row, shape ``(n_rows,)``.

    Returns:
        torch.Tensor: Tangents with shape ``(n_rows, 3)``, normalized per system. Zero
            where images coincide, and arbitrary for endpoints.
    """
    de_minus = energy - _shift_images(energy, -1)
    de_plus = _shift_images(energy, 1) - energy
    de_max = torch.maximum(de_plus.abs(), de_minus.abs())
    de_min = torch.minimum(de_plus.abs(), de_minus.abs())

    rising = de_plus + de_minus > 0
    uphill = (de_plus > 0) & (de_minus > 0)
    downhill = (de_plus < 0) & (de_minus < 0)

    weight_plus = torch.where(rising, de_max, de_min)
    weight_plus = weight_plus.masked_fill(uphill, 1).masked_fill(downhill, 0)
    weight_minus = torch.where(rising, de_min, de_max)
    weight_minus = weight_minus.masked_fill(downhill, 1).masked_fill(uphill, 0)

    tangent = (
        weight_plus[system_idx, None] * dr_plus
        + weight_minus[system_idx, None] * dr_minus
    )
    norm = batched_vdot(tangent, tangent, system_idx, n_systems=len(energy)).sqrt()
    return tangent / norm.clamp(min=torch.finfo(norm.dtype).eps)[system_idx, None]


def _is_climber(state: SimState, energy: torch.Tensor) -> torch.Tensor:
    """Find the highest-energy movable image of every band.

    Args:
        state (SimState): Bands as built by :func:`interpolate_path`.
        energy (torch.Tensor): Energy of every system, shape ``(n_systems,)``.

    Returns:
        torch.Tensor: Mask that is True for one system per band, shape ``(n_systems,)``.
    """
    group_idx = state.group_idx
    system_range = torch.arange(state.n_systems, device=state.device)

    image_energy = energy.masked_fill(_is_endpoint(state), -torch.inf)
    band_max = torch.full(
        (state.n_groups,), -torch.inf, device=state.device, dtype=energy.dtype
    ).scatter_reduce(0, group_idx, image_energy, reduce="amax")

    # Of images tied for the highest energy, only the last climbs, as in ASE
    candidates = torch.where(image_energy == band_max[group_idx], system_range, -1)
    climber = torch.full_like(band_max, -1, dtype=torch.long).scatter_reduce(
        0, group_idx, candidates, reduce="amax"
    )

    return system_range == climber[group_idx]


class _NEBModel(ModelInterface):
    """Wrap a model to replace the true forces with NEB forces.

    Optimizers then work on NEB forces everywhere they use forces, including the
    model calls in the middle of a velocity Verlet FIRE step.
    """

    def __init__(
        self,
        model: ModelInterface,
        *,
        spring_constant: float,
        climb: bool,
        cell_deformation: bool = False,
    ) -> None:
        super().__init__()
        if not model.compute_forces:
            raise ValueError("NEB needs a model that computes forces.")
        self.model = self.probed_as = model
        self._device, self._dtype = model.device, model.dtype
        self._compute_forces, self._compute_stress = True, model.compute_stress
        self._memory_scales_with = model.memory_scales_with
        self.spring_constant, self.climb = spring_constant, climb
        self.cell_deformation = cell_deformation

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        output = self.model(state, **kwargs)

        if self.cell_deformation:
            forces, stress = cell_deformation_neb_forces(
                state,
                output["energy"],
                output["forces"],
                output["stress"],
                spring_constant=self.spring_constant,
                climb=self.climb,
            )
            return {**output, "forces": forces, "stress": stress}

        forces = neb_forces(
            state,
            output["energy"],
            output["forces"],
            spring_constant=self.spring_constant,
            climb=self.climb,
        )
        return {**output, "forces": forces}


def _cell_deformation_optimizer(
    optimizer: Optimizer,
) -> tuple[Callable[..., CellOptimState], Callable[..., CellOptimState]]:
    """Build init and step functions that move atoms and cells along G-SSNEB forces.

    G-SSNEB strains the current cell in every step. The unit cell filter takes that step
    if its reference cell is the current one, so it is moved along after every step.

    Args:
        optimizer (Optimizer): FIRE or gradient descent, which moves the atoms and cells.

    Returns:
        tuple[Callable[..., CellOptimState], Callable[..., CellOptimState]]: Functions to
            pass to :func:`torch_sim.optimize` as its optimizer.
    """
    init_fn, step_fn = OPTIM_REGISTRY[optimizer]

    @functools.wraps(init_fn)  # keeps the annotations that batch per-band settings
    def init(state: SimState, model: ModelInterface, **kwargs: Any) -> CellOptimState:
        return init_fn(
            state,
            model,
            cell_filter=CellFilter.unit,
            cell_factor=_strain_scale(state),
            **kwargs,
        )

    def step(state: CellOptimState, model: ModelInterface) -> CellOptimState:
        state = step_fn(state, model)
        identity = torch.eye(3, device=state.device, dtype=state.dtype)
        state.reference_cell = state.cell.clone()
        state.cell_positions = state.cell_factor * identity
        # The step computed these forces with the old reference cell. compute_cell_forces
        # would round them, and slowly rotate the triangular cells.
        state.cell_forces = (
            -state.volume[:, None, None] * state.stress / state.cell_factor
        )
        return state

    return init, step


def _validate_params(  # noqa: C901
    model: ModelInterface,
    *,
    spring_constant: float,
    cell_deformation: bool,
    fmax: float,
    optimizer: Optimizer,
    cell_filter: CellFilter | None,
    **optimize_kwargs: Any,
) -> None:
    """Check if the NEB parameters are valid."""
    if optimizer not in {Optimizer.fire, Optimizer.gradient_descent}:
        raise ValueError(f"NEB supports FIRE and gradient descent, got {optimizer!r}.")

    if cell_filter is not None:
        raise ValueError(
            "NEB does not support cell filters, use cell_deformation=True to deform the "
            "cell along the band."
        )

    if cell_deformation:
        # The cell moves with a unit cell filter that _cell_deformation_optimizer sets up,
        # so the settings of that filter can't be chosen
        for setting in (
            "cell_factor",
            "cell_strain",
            "scalar_pressure",
            "frechet_method",
        ):
            if setting in optimize_kwargs:
                raise ValueError(f"cell_deformation=True does not support {setting}.")

        # vv_fire computes cell forces in the middle of a step, when the reference cell of
        # that filter is still the one before the step
        if optimize_kwargs.get("fire_flavor") == "vv_fire":
            raise ValueError("cell_deformation=True needs the ase_fire flavor of FIRE.")

        if not model.compute_stress:
            raise ValueError("cell_deformation=True needs a model that computes stress.")

    if not (math.isfinite(spring_constant) and spring_constant >= 0):
        raise ValueError(
            f"spring_constant must be finite and >= 0, got {spring_constant}"
        )

    if not (math.isfinite(fmax) and fmax > 0):
        raise ValueError(f"fmax must be finite and positive, got {fmax}")

    if "convergence_fn" in optimize_kwargs:
        raise ValueError("NEB converges on the NEB forces, set fmax instead.")


def run_neb(
    initial: StateLike,
    final: StateLike,
    model: ModelInterface,
    *,
    n_images: int,
    spring_constant: float = 0.1,
    climb: bool = False,
    cell_deformation: bool = False,
    fmax: float = 0.05,
    optimizer: Optimizer = Optimizer.fire,
    **optimize_kwargs: Any,
) -> OptimState:
    """Optimize one or many NEB bands with :func:`torch_sim.optimize`.

    Args:
        initial (StateLike): Initial endpoints, one system per band.
        final (StateLike): Final endpoints, matching ``initial`` system by system.
        model (ModelInterface): Model for the true energies and forces.
        n_images (int): Number of movable images per band.
        spring_constant (float): Spring constant in eV/Å².
        climb (bool): Whether the highest-energy image of each band climbs to the
            saddle point.
        cell_deformation (bool): Whether the cells deform along the bands, following the
            G-SSNEB method at zero external stress. Requires fully periodic systems and
            a model that can compute stress. ``fmax`` then also applies to the cell
            forces. Defaults to False.
        fmax (float): A band converges once every atom's NEB force is below fmax.
        optimizer (Optimizer): FIRE or gradient descent. The quasi-Newton optimizers
            assume forces that are the gradient of the energy, which NEB forces are
            not. FIRE needs its default ``ase_fire`` flavor when ``cell_deformation``
            is ``True``.
        **optimize_kwargs: Passed to :func:`torch_sim.optimize`, e.g. ``max_steps``,
            ``batching``, optimizer settings, or a ``trajectory`` schedule with one
            file per image. ``steps_between_swaps`` defaults to 1, so converged bands
            stop moving right away. Cell filters and ``convergence_fn`` are not
            supported.

    Returns:
        OptimState: The optimized bands as built by :func:`interpolate_path`, still
            with one ``group_idx`` per band. Their ``energy`` is the true energy,
            while ``forces`` holds the NEB forces, which are zero on the endpoints. With
            ``cell_deformation``, ``cell_forces`` and ``stress`` hold the NEB forces on
            the cell too, and the systems are oriented as described by
            :func:`interpolate_path`.
    """
    _validate_params(
        model=model,
        spring_constant=spring_constant,
        cell_deformation=cell_deformation,
        fmax=fmax,
        optimizer=optimizer,
        cell_filter=optimize_kwargs.pop("cell_filter", None),
        **optimize_kwargs,
    )

    initial_state = initialize_state(initial, model.device, model.dtype)
    final_state = initialize_state(final, model.device, model.dtype)

    bands = interpolate_path(
        initial_state, final_state, n_images, cell_deformation=cell_deformation
    )
    neb_model = _NEBModel(
        model,
        spring_constant=spring_constant,
        climb=climb,
        cell_deformation=cell_deformation,
    )
    optimize_kwargs.setdefault("steps_between_swaps", 1)

    return optimize(
        bands,
        neb_model,
        optimizer=_cell_deformation_optimizer(optimizer)
        if cell_deformation
        else optimizer,
        convergence_fn=generate_force_convergence_fn(
            fmax, include_cell_forces=cell_deformation
        ),
        **optimize_kwargs,
    )
