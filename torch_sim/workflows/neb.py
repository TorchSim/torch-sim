"""Nudged Elastic Band (NEB) workflow.

Each band is stored as consecutive systems ``[initial, image_1, ..., image_n, final]``
that share one ``group_idx``, so FIRE couples all images of a band (power ``F · v``,
velocity mixing and step size) and batching keeps a band in one batch. Several
bands with different reactions, atom counts or cells can be optimized together: every
band adapts its own FIRE parameters and leaves the batch once it has converged.

The endpoints stay in the optimized state with zero NEB force, so the optimizers leave
them in place and every batch carries the energies the tangents need. The model only
evaluates them once, in the first call for a band.

Cells are fixed by default. With ``cell_deformation=True`` they deform along the band
together with the atoms, as in the generalized solid-state NEB (G-SSNEB).
"""

import math
import warnings
from itertools import starmap
from typing import Any, Literal

import torch

from torch_sim._duecredit import dcite
from torch_sim.autobatching import _split_on_oom
from torch_sim.constraints import FixAtoms, FixSymmetry
from torch_sim.math import _sum_per_system, batched_vdot
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers import CellOptimState, Optimizer, OptimState
from torch_sim.optimizers.cell_filters import CellFilter, CellStrain, _broadcast_param
from torch_sim.recording import Recording
from torch_sim.runners import generate_force_convergence_fn, optimize
from torch_sim.state import (
    SimState,
    concatenate_states,
    initialize_state,
    require_full_pbc,
)
from torch_sim.transforms import _mean_translation, _periodic_geometry
from torch_sim.typing import StateLike
from torch_sim.units import MetalUnits
from torch_sim.workflows._idpp import IDPPModel, coinciding_atoms


# Settings of ASE's idpp_interpolate
_IDPP_FMAX, _IDPP_MAX_STEPS, _IDPP_SPRING_CONSTANT = 0.1, 100, 0.1
# Most pairs of atoms relaxed together, about 1 GB in float64. Bands that don't fit
# together are relaxed one group after another, and a larger band alone.
_IDPP_MAX_PAIRS = 10_000_000


def _minimum_image(
    dr: torch.Tensor, cell: torch.Tensor, pbc: torch.Tensor
) -> torch.Tensor:
    """Shortest periodic images of displacements, exact in any cell.

    Args:
        dr (torch.Tensor): Displacements with shape ``(n, 3)``.
        cell (torch.Tensor): Cell with the lattice vectors as columns, ``(3, 3)``.
        pbc (torch.Tensor): Periodicity of each lattice vector, ``(3,)``.

    Returns:
        torch.Tensor: The displacements' shortest periodic images.
    """
    if not pbc.any() or len(dr) == 0:
        return dr
    basis, dual, _ = _periodic_geometry(cell[None], pbc[None])
    dr = dr - (dr @ dual[0].mT).round() @ basis[0].mT
    offsets = dr.new_tensor([-1, 0, 1])
    shifts = torch.cartesian_prod(offsets, offsets, offsets) @ basis[0].mT
    images = dr[:, None] + shifts
    # Atoms that move by half a lattice vector have equally short images. Choose one by
    # its direction, as noise would split groups of atoms that move together. The
    # tolerance of 1e-4 Å covers the noise of relaxed or rounded endpoints.
    lengths = torch.linalg.vector_norm(images, dim=2)
    is_shortest = lengths < lengths.amin(dim=1, keepdim=True) + 1e-4
    direction = images @ images.new_tensor([1.0, 0.9, 0.8])
    shortest = direction.masked_fill(~is_shortest, -torch.inf).argmax(dim=1)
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
    if cell_deformation:
        require_full_pbc(initial, "cell_deformation=True")
        if not (torch.linalg.det(initial.cell) * torch.linalg.det(final.cell) > 0).all():
            raise ValueError(
                "The cells of both ends must have a nonzero volume and the same "
                "handedness."
            )
        if any(isinstance(con, FixSymmetry) for con in initial.constraints):
            raise ValueError("FixSymmetry can't hold the symmetry of a deforming cell.")
    elif not torch.allclose(initial.cell, final.cell):
        raise ValueError(
            "NEB keeps the cell fixed, so the endpoint cells must match, unless "
            "cell_deformation=True."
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


def _validate_band_settings(n_images: int, interpolation: str) -> None:
    """Check the number of images and the interpolation of bands."""
    if isinstance(n_images, bool) or not isinstance(n_images, int) or n_images < 1:
        raise ValueError(f"n_images must be a positive integer, got {n_images!r}")
    if interpolation not in {"linear", "idpp"}:
        raise ValueError(
            f'interpolation must be "linear" or "idpp", got {interpolation!r}'
        )


def _bare_endpoint(state: SimState) -> SimState:
    """Copy endpoints without the results of earlier runs, which may differ between ends.

    Drops optimizer variables and groups, model predictions, the pressure of an earlier
    band, and random streams, which the images of a band would share.
    """
    state = SimState.from_state(state, group_idx=None)
    state.unseed()
    for name in (*state._model_output_keys, "external_pressure"):  # noqa: SLF001
        state.system_extras.pop(name, None)
        state.atom_extras.pop(name, None)
    return state


def _transform(
    matrices: torch.Tensor, vectors: torch.Tensor, system_idx: torch.Tensor
) -> torch.Tensor:
    """Multiply every atom's vector by the matrix of its system."""
    return torch.bmm(matrices[system_idx], vectors[:, :, None]).squeeze(2)


def _standard_orientation(state: SimState) -> SimState:
    """Rotate systems so that their cells are right-handed and upper triangular.

    Left-handed cells get inverted lattice vectors, which span the same lattice. A
    mirrored cell would turn chiral crystals into their mirror images.
    """
    rotation, cell = torch.linalg.qr(state.cell)
    signs = torch.diagonal(cell, dim1=1, dim2=2).sign()
    handedness = torch.linalg.det(state.cell).sign()
    rotation = rotation * signs[:, None] * handedness[:, None, None]
    cell = (cell * signs[:, :, None]).triu()

    directional = sorted(
        name
        for name, value in (state.system_extras | state.atom_extras).items()
        if value.ndim > 1 and value.shape[-1] == 3
    )
    if directional and not torch.allclose(state.cell, cell):
        raise ValueError(
            f"cell_deformation=True would rotate the systems but not their {directional}."
            " Give the endpoints ASE's Cell.standard_form, or remove these extras."
        )
    state.positions = _transform(rotation.mT, state.positions, state.system_idx)
    state.cell = cell
    return state


def interpolate_path(
    initial: SimState,
    final: SimState,
    n_images: int,
    *,
    cell_deformation: bool = False,
    interpolation: Literal["linear", "idpp"] = "linear",
    remove_translation: bool = False,
) -> SimState:
    """Interpolate NEB bands between batched endpoints.

    Args:
        initial (SimState): Initial endpoints, one system per band. Only the
            :class:`SimState` attributes are kept, so the output of
            :func:`torch_sim.optimize` can be passed as is. Bands are unseeded.
        final (SimState): Final endpoints, matching ``initial`` system by system.
        n_images (int): Number of movable images per band.
        cell_deformation (bool): Whether to also interpolate the cells, whose lattice
            vectors must correspond one by one. Atoms then follow straight lines in
            fractional coordinates. Defaults to False, which needs equal cells.
        interpolation ("linear" | "idpp"): How to place the images. "linear" spaces
            them evenly on straight lines. "idpp" then relaxes them with NEB forces on
            the image dependent pair potential of Smidstrup et al., J. Chem. Phys. 140,
            214106 (2014), whose target distances between all pairs of atoms are
            interpolated between those of the endpoints. That keeps atoms apart that
            straight lines would push together. The relaxation uses FIRE with the
            settings of ASE's idpp_interpolate: it stops once every NEB force is below
            0.1 eV/Å or after 100 steps. Cells and endpoints stay as they are.
            Defaults to "linear".
        remove_translation (bool): Whether to shift ``final`` to remove the net
            translation of the atoms, unless the system has ``FixAtoms``. It costs no
            energy but bends the path. ``cell_deformation`` always does. Defaults to
            False, as an external potential depends on it.

    Returns:
        SimState: Bands of ``n_images + 2`` consecutive systems each, one
            ``group_idx`` per band. Images follow the minimum-image displacement
            between the endpoints, so in periodic cells the final endpoint is stored
            as the periodic image of ``final`` closest to ``initial``. With
            ``cell_deformation``, that is the closest one in the average cell of both
            ends. All systems are then rotated to right-handed, upper triangular cells.
    """
    initial, final = _bare_endpoint(initial), _bare_endpoint(final)
    _validate_endpoints(initial, final, cell_deformation=cell_deformation)
    _validate_band_settings(n_images, interpolation)

    system_idx, n_bands = initial.system_idx, initial.n_systems
    fixed_atoms = [
        con.atom_idx for con in initial.constraints if isinstance(con, FixAtoms)
    ]
    can_translate = torch.full(
        (n_bands,), remove_translation or cell_deformation, device=initial.device
    )
    for atom_idx in fixed_atoms:
        can_translate[system_idx[atom_idx]] = False
    cell, start = initial.cell, initial.positions
    raw_displacement = final.positions - start
    if cell_deformation:
        initial, final = _standard_orientation(initial), _standard_orientation(final)
        cell = (initial.cell + final.cell) / 2
        start, end = (
            _transform(torch.linalg.inv(state.cell), state.positions, system_idx)
            for state in (initial, final)
        )
        basis, fractional = cell, end - start
        raw_displacement = _transform(basis, fractional, system_idx)
    else:
        basis, dual, _ = _periodic_geometry(cell, initial.pbc)
        fractional = _transform(dual, raw_displacement, system_idx)
    # Which images are closest depends on the net translation, and the mean of the
    # displacements on the images. Their circular mean does not, so it comes first.
    translation = _mean_translation(fractional, system_idx, n_bands)
    translation = translation * can_translate[:, None]
    displacement = raw_displacement - _transform(
        basis, translation[system_idx], system_idx
    )

    per_system_dr = displacement.split(initial.n_atoms_per_system.tolist())
    displacement = torch.cat(
        list(starmap(_minimum_image, zip(per_system_dr, cell, initial.pbc, strict=True)))
    )
    for atom_idx in fixed_atoms:
        fixed = displacement[atom_idx]
        if not torch.allclose(fixed, torch.zeros_like(fixed), atol=1e-4):
            raise ValueError(
                "Fixed atoms must sit at the same positions in both ends, relative to "
                "the cell if it deforms."
            )
        displacement[atom_idx] = 0
    mean = _sum_per_system(displacement, system_idx, n_bands)
    mean = mean * can_translate[:, None] / initial.n_atoms_per_system[:, None]
    displacement = displacement - mean[system_idx]
    if cell_deformation:
        displacement = _transform(torch.linalg.inv(cell), displacement, system_idx)
    else:
        final.positions = final.positions + (displacement - raw_displacement)

    images = [initial.clone() for _ in range(n_images)]
    moved = [*images, final] if cell_deformation else images
    for image_idx, image in enumerate(moved, start=1):
        fraction = image_idx / (n_images + 1)
        image.positions = start + fraction * displacement
        if cell_deformation:
            image.cell = initial.cell + fraction * (final.cell - initial.cell)
            image.positions = _transform(image.cell, image.positions, system_idx)

    # concatenate_states orders systems image by image, reorder them band by band
    n_per_band = n_images + 2
    band_order = torch.arange(n_per_band * n_bands, device=initial.device)
    bands = concatenate_states([initial, *images, final])[
        band_order.view(n_per_band, n_bands).T.flatten()
    ]
    bands.group_idx = torch.arange(n_bands, device=initial.device).repeat_interleave(
        n_per_band
    )
    if interpolation == "idpp":
        _relax_on_idpp(bands, cell_deformation=cell_deformation)
    return bands


def _relax_on_idpp(bands: SimState, *, cell_deformation: bool) -> None:
    """Move the images of linearly interpolated bands to a minimum of the IDPP band.

    Bands are relaxed in groups of at most ``_IDPP_MAX_PAIRS`` pairs of atoms, as the
    IDPP evaluates all of them.

    Args:
        bands (SimState): Bands as built by :func:`interpolate_path`, with equal numbers
            of images, updated in place.
        cell_deformation (bool): Whether the cells change along the bands, so that steps
            between images are measured in fractional coordinates.
    """
    n_per_band = bands.n_systems // bands.n_groups
    n_atoms = bands.n_atoms_per_system[::n_per_band].tolist()
    chunks: list[list[int]] = [[]]
    n_pairs = 0
    for band_idx, n_band_atoms in enumerate(n_atoms):
        band_pairs = n_per_band * n_band_atoms * (n_band_atoms - 1) // 2
        if chunks[-1] and n_pairs + band_pairs > _IDPP_MAX_PAIRS:
            chunks.append([])
            n_pairs = 0
        chunks[-1].append(band_idx)
        n_pairs += band_pairs
    positions = bands.positions.clone()
    for chunk in chunks:
        systems = (
            torch.tensor(chunk, device=bands.device)[:, None] * n_per_band
            + torch.arange(n_per_band, device=bands.device)
        ).flatten()
        is_in_chunk = torch.zeros(bands.n_systems, dtype=torch.bool, device=bands.device)
        is_in_chunk[systems] = True
        positions[is_in_chunk[bands.system_idx]] = _relaxed_on_idpp(
            bands[systems], chunk, cell_deformation=cell_deformation
        )
    bands.positions = positions


def _relaxed_on_idpp(
    bands: SimState, band_indices: list[int], *, cell_deformation: bool
) -> torch.Tensor:
    """Positions of bands relaxed together on the IDPP, see :func:`_relax_on_idpp`.

    Args:
        bands (SimState): Whole bands with equal numbers of images.
        band_indices (list[int]): Index of every band among all, for errors.
        cell_deformation (bool): Whether steps are measured in fractional coordinates.

    Returns:
        torch.Tensor: Relaxed positions, ``(n_atoms, 3)``.
    """
    n_per_band = bands.n_systems // bands.n_groups
    # The IDPP energy divides by distances, and atoms on top of each other have no
    # direction to move apart in
    if (pair := coinciding_atoms(bands)) is not None:
        system, first_atom, second_atom = pair
        raise ValueError(
            f"IDPP needs the atoms of the linear band apart, but atoms {first_atom} "
            f"and {second_atom} coincide in system {system % n_per_band} of band "
            f"{band_indices[system // n_per_band]}. Use an even number of images or "
            "perturb the endpoints."
        )
    index_in_band = torch.arange(bands.n_systems, device=bands.device) % n_per_band
    first = torch.arange(bands.n_systems, device=bands.device) - index_in_band
    last = first + n_per_band - 1
    # Images of a band have the same atoms, so an atom's copy in another image is
    # as many atom counts away as there are images in between
    n_atoms = bands.n_atoms_per_system[bands.system_idx]
    atom_range = torch.arange(bands.n_atoms, device=bands.device)
    atom_index_in_band = index_in_band[bands.system_idx]

    band = bands.clone()
    band.atom_extras["idpp_initial_positions"] = bands.positions[
        atom_range - atom_index_in_band * n_atoms
    ]
    band.atom_extras["idpp_final_positions"] = bands.positions[
        atom_range + (n_per_band - 1 - atom_index_in_band) * n_atoms
    ]
    band.system_extras["idpp_initial_cell"] = bands.cell[first]
    band.system_extras["idpp_final_cell"] = bands.cell[last]
    band.system_extras["idpp_fraction"] = index_in_band.to(bands.dtype) / (n_per_band - 1)

    with warnings.catch_warnings():
        # ASE also stops at the step limit, whether or not the band converged
        warnings.filterwarnings("ignore", message=".*maximum number of steps")
        # Diverged bands raise below
        warnings.filterwarnings("ignore", message=".*stopped early: 'diverged'")
        relaxed = optimize(
            band,
            _IDPPBandModel(bands.device, bands.dtype, cell_deformation=cell_deformation),
            optimizer=Optimizer.fire,
            convergence_fn=generate_force_convergence_fn(_IDPP_FMAX),
            max_steps=_IDPP_MAX_STEPS,
            steps_between_swaps=1,
        )
    positions = relaxed.positions.to(bands.device)
    is_finite = (positions.isfinite() & relaxed.forces.isfinite().to(bands.device)).all(
        dim=1
    )
    if not is_finite.all():
        system = int(bands.system_idx[~is_finite][0])
        raise ValueError(
            f"The IDPP relaxation of band {band_indices[system // n_per_band]} diverged. "
            "Atoms may be too close in the linear band; perturb the endpoints or use "
            "interpolation='linear'."
        )
    return positions


class _IDPPBandModel(ModelInterface):
    """NEB forces of bands on the image dependent pair potential, see :class:`IDPPModel`.

    The endpoints are cheap to evaluate, so unlike :class:`_NEBModel` it evaluates the
    whole band, and their extras give every image its target distances.
    """

    def __init__(
        self, device: torch.device, dtype: torch.dtype, *, cell_deformation: bool
    ) -> None:
        super().__init__()
        self.idpp = IDPPModel(device, dtype)
        self._device, self._dtype = device, dtype
        self._compute_forces, self._compute_stress = True, False
        self._memory_scales_with = self.idpp.memory_scales_with
        self.cell_deformation = cell_deformation

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        output = self.idpp(state, **kwargs)
        forces = _project_forces(
            state,
            output["energy"],
            output["forces"],
            _atom_steps(state, cell_deformation=self.cell_deformation),
            state.system_idx,
            state.n_atoms_per_system[state.system_idx],
            spring_constant=_IDPP_SPRING_CONSTANT,
            climb=False,
        )
        return {**output, "forces": forces}


def _atom_steps(state: SimState, *, cell_deformation: bool) -> torch.Tensor:
    """Steps of every atom to its copy in the next image of its band.

    With ``cell_deformation``, the change of its fractional coordinates in the average
    cell of both images, so a homogeneous deformation moves no atoms.
    """
    system_idx = state.system_idx
    stride = state.n_atoms_per_system[system_idx]
    if not cell_deformation:
        return _shift(state.positions, stride) - state.positions
    fractional = _transform(torch.linalg.inv(state.cell), state.positions, system_idx)
    return _transform(
        (state.cell + _shift(state.cell, 1)) / 2,
        _shift(fractional, stride) - fractional,
        system_idx,
    )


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
    return _project_forces(
        state,
        energy,
        forces,
        _atom_steps(state, cell_deformation=False),
        state.system_idx,
        state.n_atoms_per_system[state.system_idx],
        spring_constant=spring_constant,
        climb=climb,
    )


@dcite("10.1063/1.3684549", "Generalized solid-state NEB")
def cell_deformation_neb_forces(
    state: SimState,
    energy: torch.Tensor,
    forces: torch.Tensor,
    stress: torch.Tensor,
    *,
    spring_constant: float,
    climb: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the NEB forces and stresses of bands with deforming cells.

    Implements the G-SSNEB of Sheppard et al., J. Chem. Phys. 136, 074103 (2012):
    :func:`neb_forces` in the joint space of atoms and strain. The displacement of an
    atom is the change of its fractional coordinates in the average cell of two images,
    so a homogeneous deformation moves no atoms. Under a pressure ``p``, pass the
    enthalpy ``energy + p * volume`` and the stress plus ``p`` times the identity.

    Args:
        state (SimState): Bands as built by :func:`interpolate_path` with
            ``cell_deformation=True``, i.e. with upper triangular cells.
        energy (torch.Tensor): Energy of every system, shape ``(n_systems,)``.
        forces (torch.Tensor): True forces, shape ``(n_atoms, 3)``.
        stress (torch.Tensor): True stress, shape ``(n_systems, 3, 3)``.
        spring_constant (float): Spring constant in eV/Å².
        climb (bool): Whether the highest-energy image of each band climbs.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: NEB forces with shape ``(n_atoms, 3)`` and
            NEB stresses with shape ``(n_systems, 3, 3)``, both zero on the endpoints.
            The stresses are upper triangular, so cells that follow them don't rotate.
    """
    system_idx, cell, inverse = state.system_idx, state.cell, torch.linalg.inv(state.cell)
    stride = state.n_atoms_per_system[system_idx]
    next_cell, next_inverse = _shift(cell, 1), _shift(inverse, 1)
    atom_steps = _atom_steps(state, cell_deformation=True)
    # Averaged over both reference cells, so reversing the band only flips the sign
    strain = (next_cell - cell) @ (inverse + next_inverse) / 2

    scale = _strain_scale(state)[:, None, None]
    volume = state.volume[:, None, None]
    cell_forces = -volume * stress.triu() / scale
    # Every system adds the three rows of its cell to those of its atoms
    cell_idx = torch.arange(state.n_systems, device=state.device).repeat_interleave(3)
    neb = _project_forces(
        state,
        energy,
        torch.cat([forces, cell_forces.flatten(0, 1)]),
        torch.cat([atom_steps, (scale * strain).flatten(0, 1)]),
        torch.cat([system_idx, cell_idx]),
        torch.cat([stride, torch.full_like(cell_idx, 3)]),
        spring_constant=spring_constant,
        climb=climb,
    )
    return neb[: state.n_atoms], -scale * neb[state.n_atoms :].view_as(cell) / volume


def _shift(values: torch.Tensor, stride: torch.Tensor | int) -> torch.Tensor:
    """The rows ``stride`` further on, clamped to the first and last one."""
    rows = torch.arange(len(values), device=values.device) + stride
    return values[rows.clamp(0, len(values) - 1)]


def _is_endpoint(group_idx: torch.Tensor) -> torch.Tensor:
    """Mask of the first and last system of every band."""
    is_endpoint = torch.ones_like(group_idx, dtype=torch.bool)
    is_endpoint[1:-1] = (group_idx[1:-1] != group_idx[:-2]) | (
        group_idx[1:-1] != group_idx[2:]
    )
    return is_endpoint


def _strain_scale(state: SimState) -> torch.Tensor:
    """Length in Å that converts the strains of every system to displacements.

    The Jacobian of G-SSNEB: the mean distance between atoms, times ``sqrt(n_atoms)`` to
    grow with the system size as the norm of the displacements does.
    """
    endpoint_volume = state.volume * _is_endpoint(state.group_idx)
    volume = _sum_per_system(endpoint_volume, state.group_idx, state.n_groups) / 2
    n_atoms = state.n_atoms_per_system.to(state.dtype)
    return volume[state.group_idx] ** (1 / 3) * n_atoms ** (1 / 6)


@dcite("10.1063/1.1323224", "NEB with the improved tangent")
@dcite("10.1063/1.1329672", "Climbing image NEB")
def _project_forces(
    state: SimState,
    energy: torch.Tensor,
    forces: torch.Tensor,
    dr_plus: torch.Tensor,
    system_idx: torch.Tensor,
    stride: torch.Tensor,
    *,
    spring_constant: float,
    climb: bool,
) -> torch.Tensor:
    """Nudge forces along the bands, see :func:`neb_forces`.

    The rows of all tensors but ``energy`` are atoms, optionally followed by the rows of
    cells. ``dr_plus`` are their steps to the next image, ``system_idx`` the systems they
    belong to and ``stride`` how many rows further their next image is.
    """
    group_idx, n_systems = state.group_idx, state.n_systems
    is_endpoint = _is_endpoint(group_idx)
    dr_minus = _shift(dr_plus, -stride)
    de_plus = _shift(energy, 1) - energy
    de_minus = energy - _shift(energy, -1)

    # Improved tangent: the uphill neighbor at a slope, energy-weighted at extrema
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
    tangent_norm = batched_vdot(tangent, tangent, system_idx, n_systems=n_systems).sqrt()
    tangent_norm = tangent_norm.clamp(min=torch.finfo(state.dtype).eps)
    tangent = tangent / tangent_norm[system_idx, None]

    force_along_tangent = batched_vdot(forces, tangent, system_idx, n_systems=n_systems)
    length_minus, length_plus = (
        batched_vdot(dr, dr, system_idx, n_systems=n_systems).sqrt()
        for dr in (dr_minus, dr_plus)
    )
    spring = spring_constant * (length_plus - length_minus)
    tangent_coeff = spring - force_along_tangent
    if climb:
        system_range = torch.arange(n_systems, device=state.device)
        image_energy = energy.masked_fill(is_endpoint, -torch.inf)
        band_max = torch.full(
            (state.n_groups,), -torch.inf, device=state.device, dtype=energy.dtype
        ).scatter_reduce(0, group_idx, image_energy, reduce="amax")
        # Of images tied for the highest energy, only the last climbs, as in ASE
        candidates = torch.where(image_energy == band_max[group_idx], system_range, -1)
        climber = torch.full_like(band_max, -1, dtype=torch.long).scatter_reduce(
            0, group_idx, candidates, reduce="amax"
        )
        is_climber = system_range == climber[group_idx]
        tangent_coeff = torch.where(is_climber, -2 * force_along_tangent, tangent_coeff)

    neb = forces + tangent_coeff[system_idx, None] * tangent
    return neb.masked_fill(is_endpoint[system_idx, None], 0)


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
        cell_deformation: bool,
    ) -> None:
        super().__init__()
        if not model.compute_forces:
            raise ValueError("NEB needs a model that computes forces.")
        if model.requires_fixed_batch:
            raise ValueError(
                f"NEB evaluates parts of a batch, which {type(model).__name__} doesn't "
                "support as it depends on the original system order."
            )
        self.probed_as = model
        # Split only its calls, as chunks of a band's optimizer state would lack the
        # predictions of the endpoints and the reference cells
        self.model = _split_on_oom(model)
        self._device, self._dtype = model.device, model.dtype
        self._compute_forces, self._compute_stress = True, model.compute_stress
        self._memory_scales_with = model.memory_scales_with
        self.cell_deformation = cell_deformation
        self.settings: dict[str, Any] = {
            "spring_constant": spring_constant,
            "climb": climb,
        }

    def _true_output(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Evaluate the model, on the movable images only once the state has predictions.

        Endpoints don't move, so they keep theirs. Their forces and stresses, which may be
        NEB ones, have no effect on the band.
        """
        if not isinstance(state, OptimState):  # the first call for these bands
            return self.model(state, **kwargs)
        is_movable = ~_is_endpoint(state.group_idx)
        images = state[is_movable]
        output = {}
        for name, values in self.model(images, **kwargs).items():
            if name not in state._model_output_keys:  # noqa: SLF001
                continue
            per_atom = name == "forces" or name in state.atom_extras
            if len(values) != (images.n_atoms if per_atom else images.n_systems):
                # neither, but its size matched all images by chance
                (state.atom_extras if per_atom else state.system_extras).pop(name)
                continue
            mask = is_movable[state.system_idx] if per_atom else is_movable
            output[name] = getattr(state, name).clone()
            output[name][mask] = values
        return output

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        # Without the graphs that some models keep, which would grow with every step
        output = {
            name: values.detach()
            for name, values in self._true_output(state, **kwargs).items()
            if torch.is_tensor(values)
        }
        if self.cell_deformation:
            # An extra, as optimizers first call the model on a state without a target
            # pressure
            pressure = state.external_pressure
            external = pressure[:, None, None] * torch.eye(
                3, device=state.device, dtype=state.dtype
            )
            forces, stress = cell_deformation_neb_forces(
                state,
                output["energy"] + pressure * state.volume,
                output["forces"],
                output["stress"] + external,
                **self.settings,
            )
            stress = stress - external  # which the cell filter adds back
            if isinstance(state, CellOptimState):
                # G-SSNEB strains the current cell, so make it the filter's reference
                # before the optimizer computes its cell forces. Relative to any other
                # one, they would slowly rotate triangular cells.
                state.reference_cell = state.cell.clone()
                state.cell_positions = state.cell_factor * torch.eye(
                    3, device=state.device, dtype=state.dtype
                )
            return {**output, "forces": forces, "stress": stress}
        forces = neb_forces(state, output["energy"], output["forces"], **self.settings)
        return {**output, "forces": forces}


def run_neb(  # noqa: C901
    initial: StateLike,
    final: StateLike,
    model: ModelInterface,
    *,
    n_images: int,
    spring_constant: float = 0.1,
    climb: bool = False,
    cell_deformation: bool = False,
    external_pressure: float | torch.Tensor = 0.0,
    interpolation: Literal["linear", "idpp"] = "linear",
    force_tol: float = 0.05,
    optimizer: Optimizer = Optimizer.fire,
    **optimize_kwargs: Any,
) -> OptimState:
    """Optimize one or many NEB bands with :func:`torch_sim.optimize`.

    Args:
        initial (StateLike): Initial endpoints, one system per band.
        final (StateLike): Final endpoints, matching ``initial`` system by system. Their
            net translation is removed, unless atoms are fixed or
            ``model.conserves_momentum`` is False, as for an external potential.
        model (ModelInterface): Model for the true energies and forces.
        n_images (int): Number of movable images per band.
        spring_constant (float): Spring constant in eV/Å².
        climb (bool): Whether the highest image of each band, in enthalpy under
            pressure, climbs to the saddle point.
        cell_deformation (bool): Whether the cells deform along the bands, following
            G-SSNEB, see :func:`cell_deformation_neb_forces`. Needs fully periodic
            systems and a model that computes stress and has no external potential. Atoms
            under ``FixAtoms`` keep their fractional coordinates. Defaults to False.
        external_pressure (float | torch.Tensor): External pressure in bar, for all bands
            or one value per band, which needs ``cell_deformation``. Relax the endpoints
            at the same pressure. Defaults to 0.
        interpolation ("linear" | "idpp"): How to place the initial images, see
            :func:`interpolate_path`. Defaults to "linear".
        force_tol (float): A band converges once the NEB forces of all atoms are below
            it, and with ``cell_deformation`` all rows of the cell forces too.
        optimizer (Optimizer): FIRE or gradient descent. The quasi-Newton optimizers
            assume forces that are the gradient of the energy, which NEB forces are
            not.
        **optimize_kwargs: Passed to :func:`torch_sim.optimize`, e.g. ``max_steps``,
            ``batching``, optimizer settings, or a ``trajectory`` schedule with one
            file per image. ``steps_between_swaps`` defaults to 1, so converged bands
            stop moving right away. Cell filters and ``convergence_fn`` are not
            supported.

    Returns:
        OptimState: The optimized bands as built by :func:`interpolate_path`, still
            with one ``group_idx`` per band. Their ``energy`` is the true energy,
            while ``forces`` holds the NEB forces, which are zero on the endpoints. With
            ``cell_deformation``, so do ``cell_forces``, unless ``keep_optimizer_state``
            is False, and ``stress`` holds the NEB stress minus the external pressure.
            Barriers under pressure are differences of the enthalpy ``energy +
            external_pressure * volume``, with the pressure of every image stored as the
            system extra ``external_pressure`` in eV/Å³.
    """
    if optimizer not in {Optimizer.fire, Optimizer.gradient_descent}:
        raise ValueError(f"NEB supports FIRE and gradient descent, got {optimizer!r}.")
    if optimize_kwargs.pop("cell_filter", None) is not None:
        raise ValueError(
            "NEB does not support cell filters, set cell_deformation=True to deform the "
            "cells along the band."
        )
    if cell_deformation:
        filter_settings = {"cell_factor", "cell_strain", "frechet_method"}
        if unsupported := sorted(filter_settings & optimize_kwargs.keys()):
            raise ValueError(f"cell_deformation=True does not support {unsupported}.")
        if not model.compute_stress:
            raise ValueError("cell_deformation=True needs a model that computes stress.")
        if not model.conserves_momentum:
            raise ValueError(
                "cell_deformation=True moves atoms with the cell, so it doesn't support "
                "an external potential (model.conserves_momentum=False)."
            )
    trajectory = optimize_kwargs.get("trajectory")
    if isinstance(trajectory, Recording) and trajectory.mode == "a":
        raise ValueError(
            "run_neb starts from interpolated bands, so it can't continue the ones in a "
            'trajectory. Use mode="w".'
        )
    if not (math.isfinite(spring_constant) and spring_constant >= 0):
        raise ValueError(
            f"spring_constant must be finite and >= 0, got {spring_constant}"
        )
    if not (math.isfinite(force_tol) and force_tol > 0):
        raise ValueError(f"force_tol must be finite and positive, got {force_tol}")
    if "convergence_fn" in optimize_kwargs:
        raise ValueError("NEB converges on the NEB forces, set force_tol instead.")
    initial_state = initialize_state(initial, model.device, model.dtype)
    final_state = initialize_state(final, model.device, model.dtype)
    bands = interpolate_path(
        initial_state,
        final_state,
        n_images,
        cell_deformation=cell_deformation,
        interpolation=interpolation,
        remove_translation=model.conserves_momentum,
    )
    first, last = (
        bands[torch.arange(idx, bands.n_systems, n_images + 2)]
        for idx in (0, n_images + 1)
    )
    squared_distance = (last.cell - first.cell).pow(2).sum(dim=(1, 2))
    squared_distance += _sum_per_system(
        (last.positions - first.positions).pow(2).sum(dim=1),
        first.system_idx,
        first.n_systems,
    )
    if (same := squared_distance < 1e-8).any():
        # rounding would decide in which direction images climb
        raise ValueError(
            f"Both ends of bands {same.nonzero().flatten().tolist()} are the same "
            "structure, up to a translation if model.conserves_momentum."
        )
    pressure = _broadcast_param(
        external_pressure,
        bands.n_groups,
        device=bands.device,
        dtype=bands.dtype,
        name="external_pressure",
    )[bands.group_idx]
    if not pressure.isfinite().all():
        raise ValueError(f"external_pressure must be finite, got {external_pressure}")
    if pressure.any() and not cell_deformation:
        raise ValueError("external_pressure needs cell_deformation=True.")
    if cell_deformation:
        for end in (initial_state, final_state):
            if not isinstance(end, CellOptimState):
                continue
            relaxed_at = end.pressure[:, 0, 0] / MetalUnits.pressure
            differs = ~torch.isclose(relaxed_at, pressure[:: n_images + 2], atol=0.01)
            if (differs & (end.cell_strain == CellStrain.full)).any():
                raise ValueError(
                    f"The endpoints were relaxed at {relaxed_at.tolist()} bar, not at "
                    f"{external_pressure=}."
                )
        bands.system_extras["external_pressure"] = pressure * MetalUnits.pressure
        optimize_kwargs |= {
            "cell_filter": CellFilter.unit,
            "cell_factor": _strain_scale(bands),
            "external_pressure": pressure,
        }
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
        optimizer=optimizer,
        convergence_fn=generate_force_convergence_fn(force_tol),
        **optimize_kwargs,
    )
