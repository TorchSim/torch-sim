"""Nudged Elastic Band (NEB) workflow.

Each band is stored as consecutive systems ``[initial, image_1, ..., image_n, final]``
that share one ``group_idx``, so FIRE couples all images of a band (power ``F · v``,
velocity mixing and step size) and the autobatchers keep a band in one batch. Several
bands with different reactions, atom counts or cells can be optimized together: every
band adapts its own FIRE parameters and leaves the batch once it has converged.

The endpoints stay in the optimized state with zero NEB force, so the optimizers leave
them in place and every batch carries the energies the tangents need. That costs two
extra model evaluations per band and step.
"""

import math
from itertools import starmap
from typing import Any

import torch

from torch_sim.constraints import AtomConstraint, FixAtoms
from torch_sim.models.interface import ModelInterface
from torch_sim.optimizers import Optimizer, OptimState
from torch_sim.runners import generate_force_convergence_fn, optimize
from torch_sim.state import SimState, concatenate_states, initialize_state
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


def _validate_endpoints(initial: SimState, final: SimState) -> None:
    """Check that two batches of endpoints define fixed-cell bands."""
    if not torch.equal(initial.system_idx, final.system_idx):
        raise ValueError("Initial and final states must have the same atoms per system.")
    if not torch.equal(initial.atomic_numbers, final.atomic_numbers):
        raise ValueError("Initial and final states must have the same atom types.")
    if not torch.equal(initial.pbc, final.pbc):
        raise ValueError("Initial and final states must have the same PBC setting.")
    if not torch.allclose(initial.cell, final.cell):
        raise ValueError("NEB keeps the cell fixed, so the endpoint cells must match.")
    if [type(con) for con in initial.constraints] != [
        type(con) for con in final.constraints
    ]:
        raise ValueError("Initial and final states must have matching constraints.")
    for con_init, con_final in zip(initial.constraints, final.constraints, strict=True):
        if (
            isinstance(con_init, AtomConstraint)
            and isinstance(con_final, AtomConstraint)
            and not torch.equal(
                con_init.atom_idx.sort().values, con_final.atom_idx.sort().values
            )
        ):
            raise ValueError("Endpoint constraints must act on the same atoms.")


def interpolate_path(initial: SimState, final: SimState, n_images: int) -> SimState:
    """Linearly interpolate NEB bands between batched endpoints.

    Args:
        initial (SimState): Initial endpoints, one system per band. Only the
            :class:`SimState` attributes are kept, so the output of
            :func:`torch_sim.optimize` can be passed as is.
        final (SimState): Final endpoints, matching ``initial`` system by system.
        n_images (int): Number of movable images per band.

    Returns:
        SimState: Bands of ``n_images + 2`` consecutive systems each, one
            ``group_idx`` per band. Images follow the minimum-image displacement
            between the endpoints, so in periodic cells the final endpoint is stored
            as the periodic image of ``final`` closest to ``initial``.
    """
    # Drop optimizer variables, forces and optimizer groups of relaxed endpoints
    initial = SimState.from_state(initial, group_idx=None)
    final = SimState.from_state(final, group_idx=None)
    _validate_endpoints(initial, final)
    if isinstance(n_images, bool) or not isinstance(n_images, int) or n_images < 1:
        raise ValueError(f"n_images must be a positive integer, got {n_images!r}")

    raw_displacement = final.positions - initial.positions
    per_system_dr = raw_displacement.split(initial.n_atoms_per_system.tolist())
    displacement = torch.cat(
        list(
            starmap(
                _minimum_image,
                zip(per_system_dr, initial.cell, initial.pbc, strict=True),
            )
        )
    )
    for con in initial.constraints:
        fixed = con.atom_idx if isinstance(con, FixAtoms) else None
        # compare positions, so tolerances scale like those of the endpoints
        if fixed is not None and not torch.allclose(
            initial.positions[fixed] + displacement[fixed], initial.positions[fixed]
        ):
            raise ValueError("Fixed atoms must sit at the same positions in both ends.")
    images = [initial.clone() for _ in range(n_images)]
    for image_idx, image in enumerate(images, start=1):
        fraction = image_idx / (n_images + 1)
        image.positions = initial.positions + fraction * displacement
    final = final.clone()
    final.positions = final.positions + (displacement - raw_displacement)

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
    system_idx, group_idx = state.system_idx, state.group_idx
    n_systems, n_atoms = state.n_systems, state.n_atoms
    system_range = torch.arange(n_systems, device=state.device)
    is_endpoint = torch.ones(n_systems, dtype=torch.bool, device=state.device)
    is_endpoint[1:-1] = (group_idx[1:-1] != group_idx[:-2]) | (
        group_idx[1:-1] != group_idx[2:]
    )

    # Images of a band have equal atom counts, so an atom's copy in the next image
    # sits one image's atom count further along
    stride = state.n_atoms_per_system[system_idx]
    atom_range = torch.arange(n_atoms, device=state.device)
    positions = state.positions
    dr_minus = positions - positions[(atom_range - stride).clamp(min=0)]
    dr_plus = positions[(atom_range + stride).clamp(max=n_atoms - 1)] - positions
    de_minus = energy - energy[(system_range - 1).clamp(min=0)]
    de_plus = energy[(system_range + 1).clamp(max=n_systems - 1)] - energy

    def system_sum(atom_values: torch.Tensor) -> torch.Tensor:
        return torch.zeros(n_systems, device=state.device, dtype=state.dtype).index_add(
            0, system_idx, atom_values.sum(dim=-1)
        )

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
    tangent_norm = system_sum(tangent**2).sqrt()
    tangent = (
        tangent / tangent_norm.clamp(min=torch.finfo(state.dtype).eps)[system_idx, None]
    )

    force_along_tangent = system_sum(forces * tangent)
    spring = spring_constant * (
        system_sum(dr_plus**2).sqrt() - system_sum(dr_minus**2).sqrt()
    )
    tangent_coeff = spring - force_along_tangent
    if climb:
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
        self, model: ModelInterface, *, spring_constant: float, climb: bool
    ) -> None:
        super().__init__()
        if not model.compute_forces:
            raise ValueError("NEB needs a model that computes forces.")
        self.model = model
        self._device, self._dtype = model.device, model.dtype
        self._compute_forces, self._compute_stress = True, model.compute_stress
        self._memory_scales_with = model.memory_scales_with
        self.spring_constant, self.climb = spring_constant, climb

    def forward(self, state: SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        output = self.model(state, **kwargs)
        forces = neb_forces(
            state,
            output["energy"],
            output["forces"],
            spring_constant=self.spring_constant,
            climb=self.climb,
        )
        return {**output, "forces": forces}


def run_neb(
    initial: StateLike,
    final: StateLike,
    model: ModelInterface,
    *,
    n_images: int,
    spring_constant: float = 0.1,
    climb: bool = False,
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
        fmax (float): A band converges once every atom's NEB force is below fmax.
        optimizer (Optimizer): FIRE or gradient descent. The quasi-Newton optimizers
            assume forces that are the gradient of the energy, which NEB forces are
            not.
        **optimize_kwargs: Passed to :func:`torch_sim.optimize`, e.g. ``max_steps``,
            ``autobatcher``, optimizer settings, or ``trajectory_reporter`` with one
            file per image. ``steps_between_swaps`` defaults to 1, so converged bands
            stop moving right away. Cell filters and ``convergence_fn`` are not
            supported.

    Returns:
        OptimState: The optimized bands as built by :func:`interpolate_path`, still
            with one ``group_idx`` per band. Their ``energy`` is the true energy,
            while ``forces`` holds the NEB forces, which are zero on the endpoints.
    """
    if optimizer not in {Optimizer.fire, Optimizer.gradient_descent}:
        raise ValueError(f"NEB supports FIRE and gradient descent, got {optimizer!r}.")
    if "cell_filter" in (optimize_kwargs.get("init_kwargs") or {}):
        raise ValueError("NEB keeps the cell fixed, so cell filters are not supported.")
    if not (math.isfinite(spring_constant) and spring_constant >= 0):
        raise ValueError(
            f"spring_constant must be finite and >= 0, got {spring_constant}"
        )
    if not (math.isfinite(fmax) and fmax > 0):
        raise ValueError(f"fmax must be finite and positive, got {fmax}")
    if "convergence_fn" in optimize_kwargs:
        raise ValueError("NEB converges on the NEB forces, set fmax instead.")
    for endpoints in (initial, final):
        items = endpoints if isinstance(endpoints, list | tuple) else [endpoints]
        # ASE constraints are not converted, use torch_sim constraints instead
        if any(
            getattr(item, "constraints", None)
            for item in items
            if not isinstance(item, SimState)
        ):
            raise ValueError(
                "Endpoint constraints are dropped when converting to a SimState. "
                "Convert the endpoints with ts.initialize_state and add "
                "torch_sim.constraints such as FixAtoms instead."
            )
    initial_state = initialize_state(initial, model.device, model.dtype)
    final_state = initialize_state(final, model.device, model.dtype)
    bands = interpolate_path(initial_state, final_state, n_images)
    neb_model = _NEBModel(model, spring_constant=spring_constant, climb=climb)
    optimize_kwargs.setdefault("steps_between_swaps", 1)
    return optimize(
        bands,
        neb_model,
        optimizer=optimizer,
        convergence_fn=generate_force_convergence_fn(fmax),
        **optimize_kwargs,
    )
