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
from itertools import starmap
from typing import Any, Literal

import torch
from torch.nn.functional import normalize

from torch_sim._duecredit import dcite
from torch_sim.autobatching import _split_on_oom
from torch_sim.constraints import FixAtoms, FixSymmetry
from torch_sim.math import _sum_per_system, batched_vdot
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers import CellOptimState, Optimizer, OptimState
from torch_sim.optimizers.cell_filters import CellFilter, CellStrain, _broadcast_param
from torch_sim.optimizers.fire import fire_init, fire_step
from torch_sim.recording import Recording
from torch_sim.runners import generate_force_convergence_fn, optimize
from torch_sim.state import SimState, concatenate_states, require_full_pbc
from torch_sim.transforms import (
    _mean_translation,
    _periodic_geometry,
    _wrap_displacements,
)
from torch_sim.units import MetalUnits


# Settings of ASE's idpp_interpolate
_IDPP_FMAX, _IDPP_MAX_STEPS, _IDPP_SPRING_CONSTANT = 0.1, 100, 0.1
# Bands are relaxed together up to about this many pairs of atoms, which take about 1 GB.
# Finding the closest images in tilted cells takes 2 kB per pair, so goes slice by slice.
_IDPP_MAX_PAIRS, _IDPP_SLICE = 10_000_000, 200_000
# Atoms that would meet within 0.1 Å first move 0.4 Å sideways each. IDPP would keep them
# on their line. After smaller nudges, it throws them too far apart for NEB to converge.
_IDPP_MIN_DISTANCE, _IDPP_NUDGE = 0.1, 0.4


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
        _require_deformable(initial)
        if not (torch.linalg.det(initial.cell) * torch.linalg.det(final.cell) > 0).all():
            raise ValueError(
                "The cells of both ends must have a nonzero volume and the same "
                "handedness."
            )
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


def _require_deformable(state: SimState) -> None:
    require_full_pbc(state, "cell_deformation=True")
    if any(isinstance(con, FixSymmetry) for con in state.constraints):
        raise ValueError("FixSymmetry can't hold the symmetry of a deforming cell.")


def _validate_bands(bands: SimState, *, cell_deformation: bool) -> None:
    """Check that every group is a band of matching images without periodic jumps."""
    group_idx, system_idx = bands.group_idx, bands.system_idx
    if (too_short := torch.bincount(group_idx) < 3).any():
        raise ValueError(
            f"Bands {too_short.nonzero().flatten().tolist()} have no image between "
            "their ends. Build bands with interpolate_path, or give all images of a band "
            "the same group_idx."
        )
    has_next = group_idx == _shift(group_idx, 1)
    has_next[-1] = False
    n_atoms = bands.n_atoms_per_system
    matches = n_atoms == _shift(n_atoms, 1)
    if matches[has_next].all():
        atom_has_next, stride = has_next[system_idx], n_atoms[system_idx]
        numbers = bands.atomic_numbers
        same_number = numbers == _shift(numbers, stride)
        matches = same_number[atom_has_next]
    if not matches.all() or not (bands.pbc == _shift(bands.pbc, 1))[has_next].all():
        raise ValueError("All images of a band must have the same atoms and PBC setting.")
    if cell_deformation:
        _require_deformable(bands)
        diagonal = torch.diagonal(bands.cell, dim1=1, dim2=2)
        below = bands.cell.tril(-1).abs()  # round-off in bands of earlier runs
        if (below > 1e-5).any() or not (diagonal > 0).all():
            raise ValueError(
                "cell_deformation=True needs bands with right-handed, upper triangular "
                "cells, which interpolate_path(cell_deformation=True) returns."
            )
    elif not torch.allclose(bands.cell[has_next], _shift(bands.cell, 1)[has_next]):
        raise ValueError(
            "The images of a band have different cells, which needs "
            "cell_deformation=True."
        )
    steps = _atom_steps(bands, cell_deformation=cell_deformation)
    geometry = _periodic_geometry(bands.cell, bands.pbc)
    shortest = _wrap_displacements(steps, system_idx, *geometry).norm(dim=1)
    # Steps of interpolated bands are the shortest, up to the change of the cell
    if (jumps := atom_has_next & (shortest < 0.9 * steps.norm(dim=1))).any():
        raise ValueError(
            f"Atoms of bands {group_idx[system_idx][jumps].unique().tolist()} jump to "
            "another periodic image between neighboring images. Unwrap their positions."
        )


def _bare_state(state: SimState) -> SimState:
    """Copy a state without the results of earlier runs, which may differ between ends.

    Drops optimizer variables and groups, model predictions, the pressure of an earlier
    band, and random streams, which the images of a band would share.
    """
    state = SimState.from_state(state, group_idx=None)
    state.unseed()
    for name in (*state._model_output_keys, "external_pressure"):  # noqa: SLF001
        state.system_extras.pop(name, None)
        state.atom_extras.pop(name, None)
    return state


def _relaxation_pressure(initial: SimState, final: SimState) -> torch.Tensor | None:
    """External pressure in eV/Å³ at which cells of endpoints were relaxed, if known."""
    known = [
        end.pressure[:, 0, 0]
        for end in (initial, final)
        if isinstance(end, CellOptimState) and (end.cell_strain == CellStrain.full).all()
    ]
    if not known:
        return None
    if not torch.allclose(known[0], known[-1], atol=0.01 * MetalUnits.pressure):
        in_bar = [(pressure / MetalUnits.pressure).tolist() for pressure in known]
        raise ValueError(
            f"The endpoints were relaxed at different pressures, {in_bar[0]} and "
            f"{in_bar[1]} bar."
        )
    return known[0]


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


def interpolate_path(  # noqa: C901, PLR0915
    initial: SimState,
    final: SimState,
    n_images: int,
    *,
    cell_deformation: bool = False,
    remove_translation: bool = True,
    interpolation: Literal["linear", "idpp"] = "linear",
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
        remove_translation (bool): Whether to shift ``final`` to remove the net
            translation of the atoms, unless the system has ``FixAtoms``. It costs no
            energy but bends the path. Defaults to True. Set it to False if an external
            potential acts on the atoms (``model.conserves_momentum=False``), which
            ``cell_deformation`` doesn't support.
        interpolation ("linear" | "idpp"): "linear" spaces images evenly on straight
            lines, which can push atoms together. "idpp" then moves them apart with up to
            100 FIRE steps on the image dependent pair potential of Smidstrup et al., J.
            Chem. Phys. 140, 214106 (2014), as ASE's idpp_interpolate. It evaluates all
            pairs of atoms and keeps cells and endpoints. Atoms that would meet
            head-on, as when they trade places, first move 0.4 Å sideways. Defaults to
            "linear".

    Returns:
        SimState: Bands of ``n_images + 2`` consecutive systems each, one
            ``group_idx`` per band. Images follow the minimum-image displacement
            between the endpoints, so in periodic cells the final endpoint is stored
            as the periodic image of ``final`` closest to ``initial``. With
            ``cell_deformation``, that is the closest one in the average cell of both
            ends. All systems are then rotated to right-handed, upper triangular cells.
    """
    pressure = _relaxation_pressure(initial, final)
    initial, final = _bare_state(initial), _bare_state(final)
    _validate_endpoints(initial, final, cell_deformation=cell_deformation)
    if isinstance(n_images, bool) or not isinstance(n_images, int) or n_images < 1:
        raise ValueError(f"n_images must be a positive integer, got {n_images!r}")
    if interpolation not in {"linear", "idpp"}:
        raise ValueError(f"{interpolation=} must be 'linear' or 'idpp'")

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
    if pressure is not None:
        bands.system_extras["external_pressure"] = pressure[bands.group_idx]
    linear = interpolation == "linear"
    return bands if linear else _relax_on_idpp(bands, cell_deformation=cell_deformation)


def _relax_on_idpp(bands: SimState, *, cell_deformation: bool) -> SimState:
    """Relax the images of linear bands in place, as ASE's idpp_interpolate with FIRE."""
    n_atoms = bands.n_atoms_per_system
    n_pairs = (n_atoms * (n_atoms - 1) // 2).cumsum(0)
    n_per_band = bands.n_systems // bands.n_groups
    # Whole bands, whose last system decides
    chunk_idx = (n_pairs[n_per_band - 1 :: n_per_band] // _IDPP_MAX_PAIRS)[
        bands.group_idx
    ]
    positions = bands.positions.clone()
    for chunk in chunk_idx.unique():
        in_chunk = chunk_idx == chunk
        state = bands[in_chunk]
        model = _IDPPModel(state, cell_deformation=cell_deformation)
        is_end = _is_endpoint(state.group_idx)
        too_close = is_end & (model.shortest_distance < _IDPP_MIN_DISTANCE)
        if too_close.any():
            band_idx = bands.group_idx[in_chunk][too_close].unique().tolist()
            raise ValueError(
                f"Atoms at the ends of bands {band_idx} are closer than "
                f"{_IDPP_MIN_DISTANCE} Å"
            )
        model.separate_colliding_atoms(state)
        state = fire_init(state, model)
        relaxed, atom_band = state.positions, state.group_idx[state.system_idx]
        is_active = torch.ones(state.n_groups, dtype=torch.bool, device=state.device)
        for _ in range(_IDPP_MAX_STEPS):
            force_max = state.forces.new_zeros(state.n_groups).scatter_reduce(
                0, atom_band, state.forces.norm(dim=1), reduce="amax"
            )
            is_active &= ~(force_max < _IDPP_FMAX)  # NaN forces are not converged
            if not is_active.any():
                break
            state = fire_step(state, model)
            # Converged bands keep their positions, whatever they are batched with
            relaxed = torch.where(is_active[atom_band, None], state.positions, relaxed)
        positions[in_chunk[bands.system_idx]] = relaxed
    bands.positions = positions
    return bands


class _IDPPModel(ModelInterface):
    """NEB forces of a fixed batch of bands on the image dependent pair potential (IDPP).

    The energy of an image is ``sum((d - target)**2 / d**4)`` over the shortest periodic
    distances ``d`` between all pairs of its atoms, with targets interpolated between
    those of the endpoints.
    """

    def __init__(self, bands: SimState, *, cell_deformation: bool) -> None:
        super().__init__()
        self._device, self._dtype = bands.device, bands.dtype
        self._compute_forces, self._compute_stress = True, False
        self.cell_deformation = cell_deformation
        self.geometry = (
            _periodic_geometry(bands.cell, bands.pbc) if bands.pbc.any() else None
        )
        n_per_band = bands.n_systems // bands.n_groups
        fraction = torch.linspace(0, 1, n_per_band, device=self.device, dtype=self.dtype)
        n_atoms_per_system = bands.n_atoms_per_system
        offsets = n_atoms_per_system.cumsum(0) - n_atoms_per_system
        self.shortest_distance = bands.positions.new_full((bands.n_systems,), torch.inf)
        parts = []
        for n_atoms in n_atoms_per_system.unique().tolist():
            systems = (n_atoms_per_system == n_atoms).nonzero()
            # All pairs of atoms, (2, n_systems, n_pairs)
            pairs = torch.triu_indices(n_atoms, n_atoms, offset=1, device=self.device)
            pairs = offsets[systems] + pairs[:, None]
            system_idx = systems.expand(pairs.shape[1:])
            vectors = self._vectors(bands, *pairs.flatten(1), system_idx.flatten())
            distance = vectors.norm(dim=1).view(system_idx.shape)
            if n_atoms > 1:
                self.shortest_distance[systems[:, 0]] = distance.amin(dim=1)
            distance = distance.unflatten(0, (-1, n_per_band))
            target = torch.lerp(distance[:, :1], distance[:, -1:], fraction[:, None])
            # Endpoints are at the minimum of their energy, zero
            is_image = ~_is_endpoint(bands.group_idx)[systems[:, 0]]
            values = (*pairs, system_idx, target.flatten(0, 1))
            parts.append([value[is_image].flatten() for value in values])
        self.first, self.second, self.pair_system, self.target = map(
            torch.cat, zip(*parts, strict=True)
        )

    def _vectors(
        self,
        state: SimState,
        first: torch.Tensor,
        second: torch.Tensor,
        system_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Shortest vectors from the first to the second atoms of pairs."""
        vectors = state.positions[second] - state.positions[first]
        if self.geometry is None:
            return vectors
        slices = zip(
            vectors.split(_IDPP_SLICE), system_idx.split(_IDPP_SLICE), strict=True
        )
        return torch.cat([_wrap_displacements(*some, *self.geometry) for some in slices])

    def separate_colliding_atoms(self, state: SimState) -> None:
        """Move atoms sideways that would meet, in an image or between two.

        Those that trade places in a relaxed crystal do. Expects linear bands.
        """
        steps = _atom_steps(state, cell_deformation=self.cell_deformation)
        step = steps[self.second] - steps[self.first]
        vectors = self._vectors(state, self.first, self.second, self.pair_system)
        # Closest approach, at most one image before or after this one
        time = -(vectors * step).sum(1) / step.square().sum(1)
        approach = vectors + time.nan_to_num().clamp(-1, 1)[:, None] * step
        collide = approach.norm(dim=1) < _IDPP_MIN_DISTANCE
        # Any direction works that is the same in all images
        sideways = step[collide].cross(step.new_tensor([[0.3, 0.5, 0.8]]), dim=1)
        nudge = _IDPP_NUDGE * normalize(sideways)
        positions = state.positions.index_add(0, self.second[collide], nudge)
        positions.index_add_(0, self.first[collide], nudge, alpha=-1)
        state.set_constrained_positions(positions)

    def idpp(self, state: SimState) -> tuple[torch.Tensor, torch.Tensor]:
        """Energies of the systems and forces on their atoms."""
        vectors = self._vectors(state, self.first, self.second, self.pair_system)
        distance = vectors.norm(dim=1)
        excess = distance - self.target
        energy = _sum_per_system(
            excess**2 / distance**4, self.pair_system, state.n_systems
        )
        # -dE/dd / d, along the vector from the first to the second atom
        scale = 2 * excess * (2 * excess - distance) / distance**6
        pair_forces = scale[:, None] * vectors
        forces = torch.zeros_like(state.positions)
        forces.index_add_(0, self.second, pair_forces)
        forces.index_add_(0, self.first, pair_forces, alpha=-1)
        return energy, forces

    @dcite("10.1063/1.4878664", description="Image dependent pair potential")
    def forward(self, state: SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
        """Energies and NEB forces, which are zero on the endpoints."""
        energy, forces = self.idpp(state)
        forces = _project_forces(
            state,
            energy,
            forces,
            _atom_steps(state, cell_deformation=self.cell_deformation),
            state.system_idx,
            state.n_atoms_per_system[state.system_idx],
            spring_constant=_IDPP_SPRING_CONSTANT,
            climb=False,
        )
        return {"energy": energy, "forces": forces}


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
    bands: SimState,
    model: ModelInterface,
    *,
    spring_constant: float = 0.1,
    climb: bool = False,
    cell_deformation: bool = False,
    external_pressure: float | torch.Tensor = 0.0,
    force_tol: float = 0.05,
    optimizer: Optimizer = Optimizer.fire,
    **optimize_kwargs: Any,
) -> OptimState:
    """Optimize one or many NEB bands with :func:`torch_sim.optimize`.

    Args:
        bands (SimState): Bands from :func:`interpolate_path`, or from an earlier run,
            e.g. to let images climb once the band has settled. In bands of your own, all
            images of one share a ``group_idx``, and no atom jumps to another periodic
            image.
        model (ModelInterface): Model for the true energies and forces.
        spring_constant (float): Spring constant in eV/Å².
        climb (bool): Whether the highest image of each band, in enthalpy under
            pressure, climbs to the saddle point.
        cell_deformation (bool): Whether the cells deform along the bands, following
            G-SSNEB, see :func:`cell_deformation_neb_forces`. Needs fully periodic
            systems and a model that computes stress and has no external potential. Atoms
            under ``FixAtoms`` keep their fractional coordinates. Pass it to
            :func:`interpolate_path` too. Defaults to False.
        external_pressure (float | torch.Tensor): External pressure in bar, for all bands
            or one value per band, which needs ``cell_deformation``. Relax the endpoints
            at the same pressure. Defaults to 0.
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
        OptimState: The optimized bands, still with one ``group_idx`` per band. Their
            ``energy`` is the true energy, while ``forces`` holds the NEB forces, which
            are zero on the endpoints. With ``cell_deformation``, so do ``cell_forces``,
            unless ``keep_optimizer_state`` is False, and ``stress`` holds the NEB stress
            minus the external pressure. Barriers under pressure are differences of the
            enthalpy ``energy + external_pressure * volume``, with the pressure of every
            image stored as the system extra ``external_pressure`` in eV/Å³.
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
            "run_neb starts from the given bands, so it can't continue the ones in a "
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
    relaxed_at, group_idx = bands.system_extras.get("external_pressure"), bands.group_idx
    bands = _bare_state(bands)
    bands.group_idx = group_idx
    bands = bands.to(model.device, model.dtype)
    _validate_bands(bands, cell_deformation=cell_deformation)
    ends = bands[_is_endpoint(bands.group_idx)]
    first, last = (ends[torch.arange(idx, ends.n_systems, 2)] for idx in (0, 1))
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
            "structure. For an external potential, interpolate them with "
            "remove_translation=False."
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
        if relaxed_at is not None:
            relaxed_at = relaxed_at.to(pressure) / MetalUnits.pressure
            if not torch.allclose(relaxed_at, pressure, atol=0.01):
                per_band = relaxed_at[_is_endpoint(bands.group_idx)][::2].tolist()
                raise ValueError(
                    f"The endpoints were relaxed at {per_band} bar, not at "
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
