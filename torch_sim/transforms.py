"""Coordinate transformations and periodic boundary conditions.

This module provides functions for handling coordinate transformations and periodic
boundary conditions in molecular simulations, including matrix inversions and
general PBC wrapping.
"""

from collections.abc import Callable
from functools import wraps
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

from torch_sim.math import _sum_per_system


def get_fractional_coordinates(
    positions: torch.Tensor, cell: torch.Tensor
) -> torch.Tensor:
    """Convert Cartesian coordinates to fractional coordinates.

    Args:
        positions (torch.Tensor): Atomic positions in Cartesian coordinates.
            Shape: [..., 3] where ... represents optional system dimensions.
        cell (torch.Tensor): Unit cell matrix with lattice vectors as rows.
            Shape: [..., 3, 3] where ... matches positions' system dimensions.

    Returns:
        torch.Tensor: Atomic positions in fractional coordinates with same shape as input
            positions. Each component will be in range [0,1) for positions
            inside the cell.

    Example:
        >>> pos = torch.tensor([[1.0, 1.0, 1.0], [2.0, 0.0, 0.0]])
        >>> cell = torch.tensor([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
        >>> frac = get_fractional_coordinates(pos, cell)
        >>> print(frac)
        tensor([[0.2500, 0.2500, 0.2500],
                [0.5000, 0.0000, 0.0000]])
    """
    if cell.ndim == 3:
        # without system indices, atoms can't be assigned to one of several cells
        if cell.shape[0] != 1:
            raise NotImplementedError(
                f"Multiple system cell tensors with shape {cell.shape} are not yet "
                "supported in get_fractional_coordinates, call it once per system."
            )
        cell = cell.squeeze(0)
    return torch.linalg.solve(cell.mT, positions.mT).mT


def inverse_box(box: torch.Tensor) -> torch.Tensor:
    """Compute the inverse of an affine transformation.

    Args:
        box (torch.Tensor): A scalar (0-dim or 1-element tensor), a 1D tensor of
            scaling factors or a 2D linear transformation matrix.

    Returns:
        torch.Tensor: The element-wise reciprocal of a scalar or vector, or the
            matrix inverse of a matrix, with the same shape as the input.

    Raises:
        ValueError: If the input tensor has more than 2 dimensions.
        torch.linalg.LinAlgError: If matrix is singular (non-invertible).

    Examples:
        >>> # Scalar inverse
        >>> inverse_box(torch.tensor(2.0))
        tensor(0.5000)

        >>> # Vector inverse (element-wise)
        >>> inverse_box(torch.tensor([2.0, 4.0]))
        tensor([0.5000, 0.2500])

        >>> # Matrix inverse
        >>> mat = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
        >>> inverse_box(mat)
        tensor([[ 1., -2.],
                [ 0.,  1.]])
    """
    if box.ndim <= 1 or box.numel() == 1:
        return 1 / box
    if box.ndim == 2:
        return torch.linalg.inv(box)
    raise ValueError(f"Box must be either: a scalar, a vector, or a matrix. Found {box}.")


def check_pbc_shape(pbc: torch.Tensor, n_systems: int) -> None:
    """Raise unless pbc holds one (3,) row per system."""
    if pbc.shape != (n_systems, 3):
        raise ValueError(
            f"pbc must have shape ({n_systems}, 3), one row per system, "
            f"got {tuple(pbc.shape)}"
        )


def complete_cell(
    cell: torch.Tensor, pbc: torch.Tensor, *, like: torch.Tensor | None = None
) -> torch.Tensor:
    """Fill zero-length lattice vectors on non-periodic axes, like ASE's complete_cell.

    Slabs, wires and molecules built by ASE (e.g. ``graphene()``, ``nanotube()``,
    ``molecule()``) leave the vectors of their non-periodic axes at zero. These are
    replaced by unit vectors orthogonal to the others, keeping the cell right-handed.
    Image shifts along non-periodic axes are always zero, so the filled vectors never
    enter interatomic displacements.

    Args:
        cell: Row-vector cells [n_systems, 3, 3]
        pbc: Periodic boundary conditions [n_systems, 3]
        like: Completed cells to stay close to. The two vectors that complete a wire may
            point anywhere around its axis, and could otherwise jump as its cell changes.

    Returns:
        Cells [n_systems, 3, 3] with every non-periodic zero vector filled in.
    """
    missing = (cell == 0).all(dim=-1) & ~pbc.to(torch.bool)
    if not missing.any():
        return cell
    n_missing = missing.sum(dim=-1)[:, None, None]
    eye = torch.eye(3, dtype=cell.dtype, device=cell.device)

    # One missing vector: the unit normal of the other two
    normal = torch.linalg.cross(cell.roll(-1, dims=1), cell.roll(-2, dims=1), dim=-1)
    normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True).clamp_min(
        1e-30
    )

    # Two missing vectors: an orthonormal pair (u, v x u) orthogonal to the present v
    present = (cell * (~missing).unsqueeze(-1)).sum(dim=1)
    v = present / torch.linalg.vector_norm(present, dim=-1, keepdim=True).clamp_min(1e-30)
    present_idx = (~missing).to(torch.int64).argmax(dim=-1, keepdim=True)
    offset = (torch.arange(3, device=cell.device) - present_idx) % 3
    if like is None:
        helper = torch.where((v[:, 0].abs() > 0.9).unsqueeze(-1), eye[1], eye[0])
    else:
        helper = (like * (offset == 1).unsqueeze(-1)).sum(dim=1)
    u = helper - (helper * v).sum(dim=-1, keepdim=True) * v
    u = u / torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp_min(1e-30)
    w = torch.linalg.cross(v, u, dim=-1)
    pair = torch.where((offset == 1).unsqueeze(-1), u.unsqueeze(1), w.unsqueeze(1))

    filled = torch.where(n_missing == 1, normal, pair)
    filled = torch.where(n_missing == 3, eye.expand_as(cell), filled)
    return torch.where(missing.unsqueeze(-1), filled, cell)


def pbc_wrap_batched(
    positions: torch.Tensor,
    cell: torch.Tensor,
    system_idx: torch.Tensor,
    pbc: torch.Tensor,
) -> torch.Tensor:
    """Wrap the positions of batched systems into their periodic cells.

    Args:
        positions (torch.Tensor): Tensor of shape (n_atoms, 3) containing
            particle positions in real space.
        cell (torch.Tensor): Tensor of shape (n_systems, 3, 3) containing
            lattice vectors as column vectors.
        system_idx (torch.Tensor): Tensor of shape (n_atoms,) containing system
            indices for each atom.
        pbc (torch.Tensor): Boolean tensor of shape (n_systems, 3) indicating
            which axes of each system are periodic.

    Returns:
        torch.Tensor: Wrapped positions in real space with same shape as input positions.
    """
    if not torch.is_floating_point(positions) or not torch.is_floating_point(cell):
        raise TypeError("Positions and lattice vectors must be floating point tensors.")
    if positions.shape[-1] != cell.shape[-1]:
        raise ValueError("Position dimensionality must match lattice vectors.")
    uniq_systems = torch.unique(system_idx)
    n_systems = len(uniq_systems)
    if n_systems != cell.shape[0]:
        raise ValueError(
            f"Number of unique systems ({n_systems}) doesn't "
            f"match number of cells ({cell.shape[0]})"
        )
    check_pbc_shape(pbc, n_systems)
    wrapped, _ = pbc_wrap_batched_and_get_lattice_shifts(
        positions, cell.mT, system_idx, pbc
    )
    return wrapped


def pbc_wrap_batched_and_get_lattice_shifts(
    positions: torch.Tensor,
    cell: torch.Tensor,
    system_idx: torch.Tensor,
    pbc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wrap Cartesian positions into the primary cell and return the applied shifts.

    ``cell`` rows are lattice vectors (row-vector convention matching
    ``compute_cell_shifts`` and the batched neighbor-list APIs). Fractional coordinates
    use ``cell_col = cell[s].T`` so ``r = f @ cell[s]`` with ``f`` in ``[0, 1)`` on
    periodic axes. Atoms in non-periodic systems or systems with singular cells are
    left unchanged.

    Returns ``(wrapped_positions, lattice_shifts)`` where ``lattice_shifts[i]`` is the
    integer vector ``floor(frac_i)`` on periodic axes (zero elsewhere). The neighbor-list
    code uses these to correct ``shifts_idx`` so they remain valid for the original
    (unwrapped) input positions.
    """
    cell_T = complete_cell(cell, pbc).transpose(1, 2)
    dets = torch.linalg.det(cell_T)
    invertible = torch.isfinite(dets) & (dets.abs() > 1e-12)
    active = pbc.any(dim=1) & invertible

    if not active.any():
        return positions.clone(), torch.zeros_like(positions, dtype=cell.dtype)

    # Get the inverse cell for each atom based on its system index
    B = torch.zeros_like(cell)  # Shape: (n_systems, 3, 3)
    B[active] = torch.linalg.inv(cell_T[active])
    B_per_atom = B[system_idx]  # Shape: (n_atoms, 3, 3)

    # Transform to fractional coordinates: f = B·r
    # For each atom, multiply its position by its system's inverse cell matrix
    frac = torch.bmm(B_per_atom, positions.unsqueeze(2)).squeeze(2)

    pbc_per_atom = pbc[system_idx]
    active_per_atom = active[system_idx].unsqueeze(1)
    pbc_mask = pbc_per_atom & active_per_atom

    # Wrap to reference cell [0,1) using floor
    int_shifts = torch.where(pbc_mask, torch.floor(frac), torch.zeros_like(frac))
    wrapped_frac = frac - int_shifts

    # Transform back to real space: r = A·f
    # For each atom, multiply its wrapped fractional coords by its system's cell matrix
    cell_per_atom = cell_T[system_idx]  # Shape: (n_atoms, 3, 3)
    wrapped_pos = torch.bmm(cell_per_atom, wrapped_frac.unsqueeze(2)).squeeze(2)
    out = torch.where(active_per_atom, wrapped_pos, positions)
    shifts = torch.where(active_per_atom, int_shifts, torch.zeros_like(int_shifts))
    return out, shifts


def minimum_image_displacement(
    *,
    dr: torch.Tensor,
    cell: torch.Tensor | None = None,
    pbc: torch.Tensor | bool = True,
) -> torch.Tensor:
    """Shortest periodic images of displacement vectors, exact in any cell.

    Args:
        dr (torch.Tensor): Displacement vectors [N, 3] or [N, N, 3].
        cell (Optional[torch.Tensor]): Unit cell matrix [3, 3].
        pbc (Optional[torch.Tensor]): Boolean tensor of shape (3,) indicating
            periodic boundary conditions in each dimension, or (1, 3) as in the state
            of a single system.

    Returns:
        torch.Tensor: Minimum image displacement vectors with same shape as input.
    """
    if isinstance(pbc, bool):
        pbc = torch.tensor([pbc] * 3, dtype=torch.bool, device=dr.device)
    if cell is None or not pbc.any():
        return dr

    basis, dual, shifts = _periodic_geometry(cell[None], pbc.expand(1, 3))
    dr = dr - (dr @ dual[0].mT).round() @ basis[0].mT
    if shifts is None:  # rounding is exact for orthogonal cells
        return dr

    # Try the neighboring images one by one, as dr may hold all pairs of atoms
    mic_dr, min_dist = dr, torch.linalg.vector_norm(dr, dim=-1)
    for shift in shifts[0]:
        image = dr + shift
        dist = torch.linalg.vector_norm(image, dim=-1)
        closer = dist < min_dist
        mic_dr = torch.where(closer.unsqueeze(-1), image, mic_dr)
        min_dist = torch.where(closer, dist, min_dist)
    return mic_dr


def minimum_image_displacement_batched(
    dr: torch.Tensor,
    cell: torch.Tensor,
    system_idx: torch.Tensor,
    *,
    pbc: bool | torch.Tensor = True,
) -> torch.Tensor:
    """Shortest periodic images of displacement vectors for a batch of cells.

    Args:
        dr: Cartesian displacements [n_atoms, ..., 3].
        cell: Cell vectors as columns [n_systems, 3, 3]. Periodic columns
            must be independent.
        system_idx: System of each atom [n_atoms], covering every cell.
        pbc: Shared flag, three flags or a mask [n_systems, 3].

    Returns:
        Displacements with the same shape as the input. As in
        :func:`minimum_image_displacement`, ties favor the rounded image.
    """
    if not dr.is_floating_point() or not cell.is_floating_point():
        raise TypeError("Displacements and cells must be floating point")
    if cell.ndim != 3 or cell.shape[1:] != (3, 3) or dr.ndim < 2 or dr.shape[-1] != 3:
        raise ValueError("Expected dr [n_atoms, ..., 3] and cell [n_systems, 3, 3]")
    if (
        system_idx.dtype not in {torch.int32, torch.int64}
        or system_idx.device != dr.device
    ):
        raise TypeError("system_idx must contain integer indices on the dr device")
    if system_idx.shape != dr.shape[:1] or not torch.equal(
        torch.unique(system_idx), torch.arange(len(cell), device=dr.device)
    ):
        raise ValueError("system_idx must assign every atom and cover every cell")
    periodic = torch.as_tensor(pbc, device=dr.device)
    if periodic.dtype != torch.bool or periodic.shape not in {(), (3,), (len(cell), 3)}:
        raise ValueError("pbc must be a bool or a boolean mask [3] or [n_systems, 3]")
    periodic = periodic.expand(len(cell), 3)
    basis, dual, shifts = _periodic_geometry(cell.to(dr), periodic)
    return _wrap_displacements(dr, system_idx, basis, dual, shifts)


def _periodic_geometry(
    cell: torch.Tensor, periodic: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Reduced periodic columns, their duals and the neighboring lattice shifts.

    Rounding fractional coordinates and trying the neighboring images only finds the
    shortest image in a Minkowski-reduced basis. Shifts are None if every cell is
    orthogonal, where rounding is enough.
    """
    basis = cell * periodic[:, None, :]
    offsets = cell.new_tensor([0, -1, 1])
    grid = torch.cartesian_prod(offsets, offsets, offsets)
    while True:
        shifts = grid @ basis.mT
        # A basis is reduced if no combination of its vectors is shorter than a vector
        # it contains. Otherwise replace one vector per cell and try again.
        lengths = basis.square().sum(dim=-2, keepdim=True)
        savings = (lengths - shifts.square().sum(-1, keepdim=True)) * (grid != 0)
        saving, choice = (savings - 1e-5 * lengths).flatten(-2).max(dim=-1, keepdim=True)
        if not (saving > 0).any():
            break
        shorter = shifts.take_along_dim(choice[..., None] // 3, dim=-2).mT
        is_replaced = (torch.arange(3, device=cell.device) == choice % 3) & (saving > 0)
        basis = torch.where(is_replaced[..., None, :], shorter, basis)
    # Project onto the periodic subspace. An inactive column may be zero or
    # tilted, and must never affect how many images a displacement crosses.
    gram = basis.mT @ basis
    # Use the same inverse as the single-cell path for fully periodic boxes.
    # Forming normal equations can move a half-cell tie across the rounding boundary.
    full = periodic.all(dim=1)[:, None, None]
    identity = torch.eye(3, device=cell.device, dtype=cell.dtype)
    dual = torch.linalg.solve(
        torch.where(full, basis, gram + torch.diag_embed((~periodic).to(cell))),
        torch.where(full, identity, basis.mT),
    )
    diagonal = torch.diag_embed(gram.diagonal(dim1=-2, dim2=-1))
    if torch.equal(gram, diagonal):
        return basis, dual, None
    return basis, dual, shifts


def _wrap_displacements(
    dr: torch.Tensor,
    system_idx: torch.Tensor,
    basis: torch.Tensor,
    dual: torch.Tensor,
    shifts: torch.Tensor | None,
) -> torch.Tensor:
    """Apply one precomputed periodic geometry to each system."""
    flat = dr.reshape(len(dr), -1, 3)
    images = (flat @ dual.mT[system_idx]).round()
    wrapped = flat - images @ basis.mT[system_idx]
    if shifts is None:
        return wrapped.reshape_as(dr)
    candidates = wrapped[:, :, None] + shifts[system_idx, None]
    nearest = candidates.square().sum(-1).argmin(-1, keepdim=True)
    return candidates.gather(2, nearest[..., None].expand(-1, -1, -1, 3)).reshape_as(dr)


def get_pair_displacements(
    *,
    positions: torch.Tensor,
    cell: torch.Tensor | None = None,
    pbc: torch.Tensor | bool = True,
    pairs: tuple[torch.Tensor, torch.Tensor] | None = None,
    shifts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute displacement vectors and distances between atom pairs.

    Args:
        positions (torch.Tensor): Atomic positions [N, 3].
        cell (Optional[torch.Tensor]): Unit cell matrix [3, 3].
        pbc (Optional[torch.Tensor]): Boolean tensor of shape (3,) indicating
            periodic boundary conditions in each dimension.
        pairs (Optional[Tuple[torch.Tensor, torch.Tensor]]):
            (i, j) indices for specific pairs to compute.
        shifts (Optional[torch.Tensor]): Shift vectors for periodic images [n_pairs, 3].

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            - Displacement vectors ``r_j - r_i`` [n_pairs, 3], or [N, N, 3] for all
              pairs (i, j) if ``pairs`` is None.
            - Distances [n_pairs], or [N, N] with an infinite diagonal.
    """
    if isinstance(pbc, bool):
        pbc = torch.tensor([pbc] * 3, dtype=torch.bool, device=positions.device)
    if pairs is None:  # all pairs, with self-distances masked to inf
        dr = positions.unsqueeze(0) - positions.unsqueeze(1)  # dr[i, j] = r_j - r_i
        dr = minimum_image_displacement(dr=dr, cell=cell, pbc=pbc)
        self_mask = torch.eye(len(positions), dtype=torch.bool, device=positions.device)
        return dr, torch.norm(dr, dim=-1).masked_fill(self_mask, float("inf"))

    i, j = pairs
    dr = positions[j] - positions[i]  # [n_pairs, 3]
    if shifts is None:
        dr = minimum_image_displacement(dr=dr, cell=cell, pbc=pbc)
    elif cell is not None and pbc.any():
        dr = dr + torch.einsum("ij,kj->ki", cell, shifts)
    return dr, torch.norm(dr, dim=-1)


def translate_pretty(
    fractional: torch.Tensor, pbc: torch.Tensor | list[bool]
) -> torch.Tensor:
    """ASE pretty translation in pytorch.

    Translates atoms such that fractional positions are minimized.

    Args:
        fractional (torch.Tensor): Tensor of shape (n_atoms, 3)
            containing fractional coordinates.
        pbc (Union[torch.Tensor, list[bool]]): Boolean tensor or list of
            shape (3,) indicating periodic boundary conditions.

    Returns:
        torch.Tensor: Translated fractional coordinates of shape (n_atoms, 3).

    Example:
        >>> coords = torch.tensor([[0.1, 1.2, -0.3], [0.7, 0.8, 0.9]])
        >>> pbc = [True, True, True]
        >>> translate_pretty(coords, pbc)
        tensor([[0.4000, 0.4000, 0.0000],
                [0.0000, 0.0000, 0.2000]])
    """
    if not isinstance(pbc, torch.Tensor):
        pbc = torch.tensor(pbc, dtype=torch.bool, device=fractional.device)

    fractional = fractional.clone()
    for dim in range(3):
        if not pbc[dim]:
            continue

        # Sort positions along this dimension
        indices = torch.argsort(fractional[:, dim])
        sp = fractional[indices, dim]

        # Calculate wrapped differences between consecutive positions
        widths = (torch.roll(sp, 1) - sp) % 1.0

        # Find the position that minimizes the differences and subtract it
        min_idx = torch.argmin(widths)
        fractional[:, dim] -= sp[min_idx]
        fractional[:, dim] %= 1.0

    return fractional


def wrap_positions(
    positions: torch.Tensor,
    cell: torch.Tensor,
    *,
    pbc: bool | list[bool] | torch.Tensor = True,
    center: tuple[float, float, float] = (0.5, 0.5, 0.5),
    pretty_translation: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    """ASE wrap_positions in pytorch.

    Wrap atomic positions to unit cell.

    Args:
        positions (torch.Tensor): Atomic positions [N, 3].
        cell (torch.Tensor): Unit cell matrix [3, 3] with lattice vectors as rows. Open
            axes may have a zero vector.
        pbc (Union[bool, list[bool], torch.Tensor]): Whether to apply
            periodic boundary conditions.
        center (Tuple[float, float, float]): Center of the cell as
            (x,y,z) tuple, defaults to (0.5, 0.5, 0.5).
        pretty_translation (bool): Whether to minimize the spread of
            fractional coordinates.
        eps (float): Small number to handle edge cases in wrapping.

    Returns:
        torch.Tensor: Wrapped positions in Cartesian coordinates [N, 3].
    """
    center_tensor = torch.tensor(center, dtype=positions.dtype, device=positions.device)
    if isinstance(pbc, bool):
        pbc = [pbc] * 3
    pbc = torch.as_tensor(pbc, dtype=torch.bool, device=positions.device)
    cell = complete_cell(cell[None], pbc[None])[0]

    shift = torch.where(pbc, center_tensor - 0.5 - eps, 0.0)
    fractional = torch.linalg.solve(cell.T, positions.T).T - shift
    if pretty_translation:
        center_shift = torch.where(pbc, center_tensor - 0.5, 0.0)
        fractional = translate_pretty(fractional, pbc) + center_shift
    else:
        fractional = torch.where(pbc, (fractional % 1.0) + shift, fractional)
    return torch.matmul(fractional, cell)


def get_number_of_cell_repeats(
    cutoff: float, cell: torch.Tensor, pbc: torch.Tensor
) -> torch.Tensor:
    """Count the cell repeats per axis needed to find all neighbors within cutoff.

    Args:
        cutoff (float): The cutoff distance for interactions.
        cell (torch.Tensor): A tensor of shape (n_cells, 3, 3)
            representing the unit cell matrices.
        pbc (torch.Tensor): A tensor of shape (n_cells, 3)
            indicating whether periodic boundary conditions are
            applied in each dimension.

    Returns:
        torch.Tensor: A tensor of shape (n_cells, 3)
            containing the number of repeats for each dimension,
            where non-PBC dimensions are set to zero.
    """
    cell = cell.view((-1, 3, 3))
    pbc = pbc.view((-1, 3))

    has_pbc = pbc.any(dim=1)
    reciprocal_cell = torch.zeros_like(cell)
    reciprocal_cell[has_pbc, :, :] = torch.linalg.inv(cell[has_pbc, :, :]).transpose(2, 1)
    inv_distances = reciprocal_cell.norm(2, dim=-1)
    num_repeats = torch.ceil(cutoff * inv_distances).to(torch.long)
    return torch.where(pbc, num_repeats, torch.zeros_like(num_repeats))


def compute_distances_with_cell_shifts(
    pos: torch.Tensor,
    mapping: torch.Tensor,
    cell_shifts: torch.Tensor | None,
) -> torch.Tensor:
    """Compute distances between pairs of positions, optionally including cell shifts.

    Args:
        pos (torch.Tensor): A tensor of shape (n_atoms, 3)
            representing the positions of atoms.
        mapping (torch.Tensor): A tensor of shape (2, n_pairs) that
            specifies pairs of indices in `pos` for which to compute
            distances.
        cell_shifts (Optional[torch.Tensor]): A tensor of shape (n_pairs, 3)
            representing the shifts to apply to the distances for
            periodic boundary conditions. If None, no shifts are applied.

    Returns:
        torch.Tensor: A tensor of shape (n_pairs,) containing the
            computed distances for each pair.
    """
    if mapping.dim() != 2:
        raise ValueError(f"Mapping must be a 2D tensor, got {mapping.shape}")
    if mapping.shape[0] != 2:
        raise ValueError(f"Mapping must have 2 rows, got {mapping.shape[0]}")

    dr = pos[mapping[1]] - pos[mapping[0]]
    if cell_shifts is not None:
        dr = dr + cell_shifts
    return dr.norm(p=2, dim=1)


def compute_cell_shifts(
    cell: torch.Tensor, shifts_idx: torch.Tensor, system_mapping: torch.Tensor
) -> torch.Tensor:
    """Convert integer shift indices to Cartesian cell shifts.

    Args:
        cell (torch.Tensor): A tensor of shape (n_cells, 3, 3)
            representing the unit cell matrices.
        shifts_idx (torch.Tensor): A tensor of shape (n_shifts, 3)
            representing the indices for shifts.
        system_mapping (torch.Tensor): A tensor of shape (n_systems,)
            that maps the shifts to the corresponding cells.

    Returns:
        torch.Tensor: A tensor of shape (n_systems, 3) containing
            the computed cell shifts.
    """
    return torch.einsum("jn,jnm->jm", shifts_idx, cell.view(-1, 3, 3)[system_mapping])


def _calculate_n2_lattice_shifts(
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
) -> torch.Tensor:
    """Compute the superset of integer lattice shift vectors needed across all systems.

    Args:
        cell: Cell matrices [n_systems, 3, 3].
        pbc: PBC flags [n_systems, 3].
        cutoff: Cutoff radius.

    Returns:
        Integer lattice shift vectors [n_shifts, 3].
    """
    num_repeats = get_number_of_cell_repeats(cutoff, cell, pbc)  # (n_systems, 3)
    # take the max across all systems so a single shift set covers everything
    max_repeats = num_repeats.max(dim=0).values.tolist()
    return torch.cartesian_prod(
        *(torch.arange(-rep, rep + 1, device=cell.device) for rep in max_repeats)
    )  # (n_shifts, 3)


def _pad_batched_positions(
    positions: torch.Tensor,
    n_atoms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad flat per-system positions and return the atom mask and offsets."""
    device = positions.device
    offsets = n_atoms.cumsum(0) - n_atoms
    batch_positions = pad_sequence(positions.split(n_atoms.tolist()), batch_first=True)
    atom_mask = torch.arange(batch_positions.shape[1], device=device) < n_atoms[:, None]
    return batch_positions, atom_mask, offsets


def build_naive_neighborhood(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    n_atoms: torch.Tensor,
    *,
    self_interaction: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a vectorized O(N^2) neighborhood list for batched atomic systems.

    All systems are padded to a common size and processed simultaneously
    using batched tensor operations. Pairs within the cutoff are returned
    with global atom indices.

    NOTE: due to the use of `pad_sequence`, this function is best used when
    all the systems being batched have a similar number of atoms as this
    reduces the memory overhead of the padding.

    Args:
        positions (torch.Tensor): A tensor of shape (n_total_atoms, 3)
            representing the positions of atoms, wrapped into their cells along
            periodic axes.
        cell (torch.Tensor): A tensor of shape (n_systems, 3, 3)
            representing the unit cell matrices.
        pbc (torch.Tensor): A tensor of shape (n_systems, 3) indicating
            whether periodic boundary conditions are applied.
        cutoff (float): The cutoff distance beyond which atoms are not
            considered neighbors.
        n_atoms (torch.Tensor): A tensor containing the number of atoms
            in each structure.
        self_interaction (bool): A flag indicating whether to include
            self-interactions.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
            - mapping (torch.Tensor): A tensor of shape (2, n_pairs)
                representing the pairs of global indices for neighboring atoms.
            - system_mapping (torch.Tensor): A tensor of shape (n_pairs,)
                indicating the structure index for each pair.
            - shifts_idx (torch.Tensor): A tensor of shape (n_pairs, 3)
                representing the integer lattice shifts for each pair.

    References:
        - https://github.com/venkatkapil24/batch_nl: inspired the use of `pad_sequence`
          to vectorize a previous implementation that used a loop to iterate over systems.
    """
    device, dtype = positions.device, positions.dtype
    cell = cell.view(-1, 3, 3)
    pbc = pbc.view(-1, 3).to(torch.bool)
    batch_positions, batch_mask, offsets = _pad_batched_positions(positions, n_atoms)

    # --- lattice shifts that each system needs, one row per system and shift ---
    lattice_shifts = _calculate_n2_lattice_shifts(cell, pbc, cutoff)  # (n_shifts, 3)
    n_repeats = get_number_of_cell_repeats(cutoff, cell, pbc)  # 0 along open axes
    needed = (lattice_shifts.abs() <= n_repeats[:, None]).all(dim=-1)
    system_idx, shift_idx = needed.nonzero(as_tuple=True)  # sorted by system, then shift
    lattice_shifts = lattice_shifts[shift_idx]
    cart_shifts = torch.einsum("ri,rij->rj", lattice_shifts.to(dtype), cell[system_idx])
    row_positions = batch_positions[system_idx]  # (n_rows, n_max, 3)

    # pairwise distances: (n_rows, n_max, n_max)
    shifted = cart_shifts[:, None] + row_positions
    diff = row_positions[:, :, None] - shifted[:, None]
    dist = torch.sqrt((diff * diff).sum(dim=-1))

    # --- build criterion mask, without padded atoms ---
    row_mask = batch_mask[system_idx]
    criterion = (dist < cutoff) & row_mask[:, :, None] & row_mask[:, None]
    if not self_interaction:  # drop each atom's pairing with its own unshifted image
        zero_shift = (lattice_shifts == 0).all(dim=-1)[:, None, None]
        is_self = torch.eye(batch_positions.shape[1], dtype=torch.bool, device=device)
        criterion = criterion & ~(zero_shift & is_self)

    # --- extract edges, with local atom indices converted to global ones ---
    row_idx, atom_idx, neighbor_idx = criterion.nonzero(as_tuple=True)
    system_mapping = system_idx[row_idx]
    mapping = torch.stack([atom_idx, neighbor_idx]) + offsets[system_mapping]
    return mapping, system_mapping, lattice_shifts[row_idx].to(dtype)


def ravel_3d(idx_3d: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """Convert 3D indices into row-major linear indices for an array of given shape.

    Args:
        idx_3d (torch.Tensor): 3D indices of shape [..., 3].
        shape (torch.Tensor): Array dimensions of shape [3].

    Returns:
        torch.Tensor: Linear indices of shape [...].
    """
    return idx_3d[..., 2] + shape[2] * (idx_3d[..., 1] + shape[1] * idx_3d[..., 0])


def unravel_3d(idx_linear: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """Convert row-major linear indices back into 3D indices, the inverse of ravel_3d.

    Args:
        idx_linear (torch.Tensor): Linear indices of shape [...].
        shape (torch.Tensor): Array dimensions of shape [3].

    Returns:
        torch.Tensor: 3D indices of shape [..., 3].
    """
    z = torch.remainder(idx_linear, shape[2])
    y = torch.remainder(torch.div(idx_linear, shape[2], rounding_mode="floor"), shape[1])
    x = torch.div(idx_linear, shape[1] * shape[2], rounding_mode="floor")
    return torch.stack([x, y, z], dim=-1)


def _within_bin_position(sorted_bin: torch.Tensor) -> torch.Tensor:
    """Compute within-bin position for a sorted bin index tensor.

    Given (S, N) of sorted bin indices, returns (S, N) where each element
    is the 0-based position of that atom within its bin (0 for first atom
    in the bin, 1 for second, etc.).

    Uses a vectorized segment-cumsum: cumsum of ones, minus the cumulative
    count at each group boundary broadcast to the group.
    """
    S, N = sorted_bin.shape
    device = sorted_bin.device
    same = torch.ones(S, N, dtype=torch.long, device=device)
    same[:, 1:] = (sorted_bin[:, 1:] == sorted_bin[:, :-1]).long()
    cum = torch.cumsum(same, dim=1)  # (S, N) — running count within each row
    boundary = same == 0  # True at group starts (except position 0)
    boundary_val = torch.where(boundary, cum - 1, torch.zeros_like(cum))
    correction = torch.cummax(boundary_val, dim=1).values
    return cum - correction - 1


def _build_linked_cell_images(
    batch_pos: torch.Tensor,
    atom_mask: torch.Tensor,
    shifts_idx_unique: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the shifted images of every system and their validity mask."""
    n_structure, n_max = batch_pos.shape[:2]
    n_shifts = shifts_idx_unique.shape[0]
    cart_shifts = torch.matmul(
        shifts_idx_unique.to(batch_pos.dtype), cell
    )  # (n_systems, n_shifts, 3)
    shift_ok = ((shifts_idx_unique == 0).unsqueeze(0) | pbc.unsqueeze(1)).all(dim=-1)
    # `shift_ok` is (n_systems, n_shifts): valid shared lattice shifts per system.
    # Flatten the (shift, atom) grid into one image axis for later sorting/binning.
    images_flat = (batch_pos.unsqueeze(1) + cart_shifts.unsqueeze(2)).reshape(
        n_structure, n_shifts * n_max, 3
    )  # (n_systems, n_shifts * max_atoms, 3)
    image_valid = (
        (atom_mask.unsqueeze(1) & shift_ok.unsqueeze(-1))
        .expand(-1, n_shifts, -1)
        .reshape(n_structure, n_shifts * n_max)
    )  # (n_systems, n_shifts * max_atoms)
    return cart_shifts, images_flat, image_valid, shift_ok


def _bin_linked_cell_images(
    batch_pos: torch.Tensor,
    atom_mask: torch.Tensor,
    images_flat: torch.Tensor,
    image_valid: torch.Tensor,
    cart_shifts: torch.Tensor,
    shift_ok: torch.Tensor,
    cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign shifted images to bins and build the per-bin image lookup table."""
    device = batch_pos.device
    dtype = batch_pos.dtype
    n_structure = batch_pos.shape[0]
    n_img = images_flat.shape[1]
    # bounding box of the valid images, ignoring padded atoms and invalid shifts
    big_val = torch.finfo(dtype).max / 2
    padded, bad_shift = ~atom_mask.unsqueeze(-1), ~shift_ok.unsqueeze(-1)
    b_min = (
        batch_pos.masked_fill(padded, big_val).min(dim=1).values
        + cart_shifts.masked_fill(bad_shift, big_val).min(dim=1).values
    )
    b_max = (
        batch_pos.masked_fill(padded, -big_val).max(dim=1).values
        + cart_shifts.masked_fill(bad_shift, -big_val).max(dim=1).values
    )
    # cutoff-sized bins spanning each system's bounding box
    images_shifted = images_flat - b_min.unsqueeze(1) + 1e-5
    box_length = b_max - b_min + 1e-3
    n_bins_s_per_sys = torch.ceil(box_length / cutoff).clamp_min(1).long()  # (n_sys, 3)
    n_bins_s = n_bins_s_per_sys.max(dim=0).values  # (3,)
    n_bins = int(n_bins_s.prod().item())
    bin_3d = torch.minimum(torch.floor(images_shifted / cutoff).long(), n_bins_s - 1)
    bin_3d = bin_3d.clamp_min(0)
    bin_linear = ravel_3d(bin_3d, n_bins_s)  # (n_systems, n_shifts * max_atoms)
    # Sort-by-bin lets us scatter images into a dense (bin, slot) lookup table.
    safe_bin = torch.where(image_valid, bin_linear, torch.full_like(bin_linear, n_bins))
    sorted_bin, sorted_order = torch.sort(safe_bin, dim=1)
    sorted_valid = image_valid.gather(1, sorted_order)
    sorted_bin_clamped = torch.where(
        sorted_valid, sorted_bin, torch.zeros_like(sorted_bin)
    )
    within_pos = _within_bin_position(sorted_bin_clamped)
    within_pos = torch.where(sorted_valid, within_pos, torch.zeros_like(within_pos))
    counts = torch.zeros(n_structure, n_bins, device=device, dtype=torch.long)
    counts.scatter_add_(1, sorted_bin_clamped, sorted_valid.long())
    max_apb = max(int(counts.max().item()), 1)
    sentinel = n_img
    bin_id_j = torch.full(
        (n_structure, n_bins * max_apb + 1), sentinel, dtype=torch.long, device=device
    )
    flat_target = sorted_bin_clamped * max_apb + within_pos
    # invalid images go to a trash slot past the last bin
    safe_target = torch.where(sorted_valid, flat_target, n_bins * max_apb)
    src_vals = torch.where(sorted_valid, sorted_order, sentinel)
    bin_id_j.scatter_(1, safe_target, src_vals)
    bin_id_j = bin_id_j[:, : n_bins * max_apb].view(
        n_structure, n_bins, max_apb
    )  # (n_systems, n_bins, max_atoms_per_bin)
    return bin_linear, bin_id_j, n_bins_s


def _gather_linked_cell_candidates(
    bin_linear: torch.Tensor,
    bin_id_j: torch.Tensor,
    atom_mask: torch.Tensor,
    n_bins_s: torch.Tensor,
    shifts_idx_unique: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Gather per-atom candidate neighbor images from surrounding bins."""
    device = bin_linear.device
    n_structure, n_max = atom_mask.shape
    max_apb = bin_id_j.shape[2]
    sentinel = bin_linear.shape[1]
    zero_shift_idx = (shifts_idx_unique == 0).all(dim=1).nonzero(as_tuple=True)[0][0]
    orig_start = int(zero_shift_idx.item()) * n_max
    bin_index_i = bin_linear[:, orig_start : orig_start + n_max]
    dd = torch.tensor([0, 1, -1], device=device)
    bin_shifts_27 = torch.cartesian_prod(dd, dd, dd)  # the 27 neighboring bin offsets
    n_nb = bin_shifts_27.shape[0]
    # Each central atom only needs images from its own bin and the 26 adjacent bins.
    i_bins_3d = unravel_3d(bin_index_i, n_bins_s)
    neigh_bins_3d = i_bins_3d.unsqueeze(2) + bin_shifts_27.view(
        1, 1, n_nb, 3
    )  # (n_systems, max_atoms, 27, 3)
    neigh_ok = ((neigh_bins_3d >= 0) & (neigh_bins_3d < n_bins_s.view(1, 1, 1, 3))).all(
        dim=-1
    ) & atom_mask.unsqueeze(2)
    neigh_bins_lin = ravel_3d(
        neigh_bins_3d.clamp(
            min=torch.zeros(3, device=device, dtype=torch.long),
            max=(n_bins_s - 1),
        ),
        n_bins_s,
    )
    gather_idx = (
        neigh_bins_lin.reshape(n_structure, -1).unsqueeze(-1).expand(-1, -1, max_apb)
    )  # (n_systems, max_atoms * 27, max_atoms_per_bin)
    candidates = bin_id_j.gather(1, gather_idx).reshape(
        n_structure, n_max, n_nb, max_apb
    )  # (n_systems, max_atoms, 27, max_atoms_per_bin)
    candidate_valid = neigh_ok.unsqueeze(-1) & (
        candidates != sentinel
    )  # (n_systems, max_atoms, 27, max_atoms_per_bin)
    return (
        candidates.reshape(n_structure, n_max, n_nb * max_apb),
        candidate_valid.reshape(n_structure, n_max, n_nb * max_apb),
        orig_start,
    )


def _finalize_linked_cell_pairs(
    candidates: torch.Tensor,
    candidate_valid: torch.Tensor,
    offsets: torch.Tensor,
    shifts_idx_unique: torch.Tensor,
    orig_start: int,
    *,
    self_interaction: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert candidate image indices into the final neighbor list outputs."""
    device = candidates.device
    n_max = candidates.shape[1]
    pair_valid = candidate_valid
    if not self_interaction:
        local_image_idx = torch.arange(n_max, device=device).view(1, -1, 1) + orig_start
        pair_valid = pair_valid & (candidates != local_image_idx)
    # nonzero sorts (system, i, candidate-slot) lexicographically, so the global
    # central-atom index offsets[s] + i comes out already sorted
    s_flat, i_flat, k_flat = pair_valid.nonzero(as_tuple=True)
    j_flat = candidates[s_flat, i_flat, k_flat]
    offset = offsets[s_flat]
    mapping = torch.stack([i_flat + offset, j_flat % n_max + offset])
    return mapping, s_flat, shifts_idx_unique[j_flat // n_max]


def build_linked_cell_neighborhood(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    n_atoms: torch.Tensor,
    *,
    self_interaction: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Linked-cell neighbor list of all systems at once via padded tensors.

    Each system's periodic images are binned into cubes of side ``cutoff``, so each
    atom only checks candidates in its own and the 26 adjacent bins. Candidates are a
    superset of the pairs within ``cutoff``; filter them with a distance check.

    Args:
        positions: Flat atomic positions (N_total, 3), wrapped into their cells.
        cell: Row-vector cells, broadcastable to (n_systems, 3, 3).
        pbc: PBC flags, broadcastable to (n_systems, 3).
        cutoff: Neighbor cutoff distance.
        n_atoms: Number of atoms per system (n_systems,).
        self_interaction: Whether to include each atom as its own neighbor.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``mapping`` [2, n_pairs]
            of global atom indices sorted by central atom, ``system_mapping``
            [n_pairs] and integer lattice ``shifts_idx`` [n_pairs, 3] in the
            dtype of ``cell``.
    """
    shift_dtype = cell.dtype
    cell = cell.view(-1, 3, 3)
    pbc = pbc.view(-1, 3).to(torch.bool)
    shifts_idx_unique = _calculate_n2_lattice_shifts(cell, pbc, cutoff)
    batch_pos, atom_mask, offsets = _pad_batched_positions(positions, n_atoms)
    # stages: images -> bins -> candidates -> pairs
    cart_shifts, images_flat, image_valid, shift_ok = _build_linked_cell_images(
        batch_pos, atom_mask, shifts_idx_unique, cell, pbc
    )
    bin_linear, bin_id_j, n_bins_s = _bin_linked_cell_images(
        batch_pos, atom_mask, images_flat, image_valid, cart_shifts, shift_ok, cutoff
    )
    candidates, candidate_valid, orig_start = _gather_linked_cell_candidates(
        bin_linear, bin_id_j, atom_mask, n_bins_s, shifts_idx_unique
    )
    mapping, system_mapping, shift_out = _finalize_linked_cell_pairs(
        candidates,
        candidate_valid,
        offsets,
        shifts_idx_unique,
        orig_start,
        self_interaction=self_interaction,
    )
    return mapping, system_mapping, shift_out.to(shift_dtype)


def sort_neighbors_for_csr(
    mapping: torch.Tensor, shifts_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group neighbor-list entries by central atom, keeping each atom's pair order."""
    order = torch.argsort(mapping[0], stable=True)
    return mapping[:, order], shifts_idx[order]


def build_csr_neighbor_list(
    mapping: torch.Tensor, shifts_idx: torch.Tensor, n_atoms: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build CSR inputs for kernels that require neighbors grouped by center atom."""
    mapping, shifts_idx = sort_neighbors_for_csr(mapping, shifts_idx)
    neighbor_ptr = torch.zeros(n_atoms + 1, dtype=torch.int32, device=mapping.device)
    neighbor_ptr[1:] = (
        torch.bincount(mapping[0], minlength=n_atoms).cumsum(0).to(torch.int32)
    )
    return mapping.to(torch.int32), neighbor_ptr, shifts_idx.to(torch.int32)


def multiplicative_isotropic_cutoff(
    fn: Callable[..., torch.Tensor],
    r_onset: float | torch.Tensor,
    r_cutoff: float | torch.Tensor,
) -> Callable[..., torch.Tensor]:
    """Creates a smoothly truncated version of an isotropic function.

    Takes an isotropic function f(r) and constructs a new function f'(r) that smoothly
    transitions to zero between r_onset and r_cutoff. The resulting function is C¹
    continuous (continuous in both value and first derivative).

    The truncation is achieved by multiplying the original function by a smooth
    switching function S(r) where:
    - S(r) = 1 for r < r_onset
    - S(r) = 0 for r > r_cutoff
    - S(r) smoothly transitions between 1 and 0 for r_onset < r < r_cutoff

    The switching function follows the form used in HOOMD-blue:
    S(r) = (rc² - r²)² * (rc² + 2r² - 3ro²) / (rc² - ro²)³
    where rc = r_cutoff and ro = r_onset

    Args:
        fn: Function to be truncated. Should take a tensor of distances [n, m]
            as first argument, plus optional additional arguments.
        r_onset: Distance at which the function begins to be modified.
        r_cutoff: Distance at which the function becomes zero.

    Returns:
        A new function with the same signature as fn that smoothly goes to zero
        between r_onset and r_cutoff.

    References:
        HOOMD-blue documentation:
        https://hoomd-blue.readthedocs.io/en/latest/hoomd/md/module-pair.html
    """
    r_c, r_o = r_cutoff**2, r_onset**2  # floats keep the precision of dr

    def smooth_fn(dr: torch.Tensor) -> torch.Tensor:
        r = torch.square(dr)
        numerator = torch.square(r_c - r) * (r_c + 2 * r - 3 * r_o)
        denominator = (r_c - r_o) ** 3
        intermediate = torch.where(
            dr < r_cutoff, numerator / denominator, torch.zeros_like(dr)
        )
        return torch.where(dr < r_onset, torch.ones_like(dr), intermediate)

    @wraps(fn)
    def cutoff_fn(dr: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Apply the switching function to the original function."""
        return smooth_fn(dr) * fn(dr, *args, **kwargs)

    return cutoff_fn


def high_precision_sum(
    x: torch.Tensor,
    dim: int | tuple[int, ...] | list[int] | None = None,
    *,
    keepdim: bool = False,
) -> torch.Tensor:
    """Sum tensor elements at 64-bit precision, then cast back to the input dtype.

    Args:
        x: Input tensor to sum
        dim: Dimension(s) along which to sum. If None, sum over all dimensions
        keepdim: If True, retains reduced dimensions with length 1

    Returns:
        torch.Tensor: Sum of elements cast back to original dtype

    Example:
        >>> x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        >>> high_precision_sum(x)
        tensor(6.)
    """
    if torch.is_complex(x):
        high_precision_dtype = torch.complex128
    elif torch.is_floating_point(x):
        high_precision_dtype = torch.float64
    else:  # integer types
        high_precision_dtype = torch.int64

    x_high = x.to(high_precision_dtype)
    if dim is None:
        return torch.sum(x_high).to(x.dtype)
    return torch.sum(x_high, dim=dim, keepdim=keepdim).to(x.dtype)


def safe_mask(
    mask: torch.Tensor,
    fn: Callable[[torch.Tensor], torch.Tensor],
    operand: torch.Tensor,
    placeholder: float = 0.0,
) -> torch.Tensor:
    """Apply fn only where mask is True, so masked-out values can't produce NaNs.

    Args:
        mask: Boolean tensor indicating which elements to process (True) or mask (False)
        fn: Function to apply to the masked elements
        operand: Input tensor to apply the function to
        placeholder: Value to use for masked-out positions (default: 0.0)

    Returns:
        torch.Tensor: Result tensor where fn is applied to masked elements and
            placeholder value is used for masked-out elements

    Example:
        >>> x = torch.tensor([1.0, 2.0, -1.0])
        >>> mask = torch.tensor([True, True, False])
        >>> safe_mask(mask, torch.log, x)
        tensor([0.0000, 0.6931, 0.0000])
    """
    masked = torch.where(mask, operand, torch.zeros_like(operand))
    return torch.where(mask, fn(masked), torch.full_like(operand, placeholder))


def unwrap_positions(
    positions: torch.Tensor,
    cells: torch.Tensor,
    system_idx: torch.Tensor,
    *,
    pbc: torch.Tensor | bool = True,
) -> torch.Tensor:
    """Unwrap a trajectory by summing the minimum-image steps between its frames.

    Steps use the later frame's cell and leave out the motion of a variable cell, as if
    the atom's previous position had followed it. The TOR scheme (von Bülow et al.,
    J. Chem. Phys. 153, 021101, 2020) keeps that motion for the part of a position
    inside the cell. This hardly matters in liquids, but in solids that part jumps
    whenever an atom vibrates across a cell face, which adds up to a slow artificial
    diffusion. Save frames closely: each step neglects terms of the order of the cell
    change times the atom's own motion.

    Args:
        positions: Cartesian positions of all systems [T, n_atoms, 3]
        cells: Constant [n_systems, 3, 3] or per-frame [T, n_systems, 3, 3] cells
            with lattice vectors as columns, as in ``SimState.cell``
        system_idx: System index of each atom [n_atoms]
        pbc: Periodic axes [n_systems, 3], or whether all axes are periodic

    Returns:
        torch.Tensor: Unwrapped Cartesian positions [T, n_atoms, 3]
    """
    if cells.ndim not in {3, 4}:
        raise ValueError("box must have shape (n_systems,3,3) or (T,n_systems,3,3)")
    n_systems = cells.shape[-3]
    pbc = torch.as_tensor(pbc, device=cells.device, dtype=torch.bool).expand(n_systems, 3)
    cells = cells.reshape(-1, n_systems, 3, 3)  # one entry along time if constant

    def matvec(matrices: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
        return (matrices @ vectors.unsqueeze(-1)).squeeze(-1)

    steps = positions.diff(dim=0)
    if len(cells) > 1:
        # Subtract the motion of the previous position with the changing cell.
        rows = complete_cell(cells[:-1].mT.reshape(-1, 3, 3), pbc.repeat(len(steps), 1))
        inverses = torch.linalg.inv(rows.mT).reshape_as(cells[:-1])
        frac = matvec(inverses[:, system_idx], positions[:-1])
        steps = steps - matvec(cells.diff(dim=0)[:, system_idx], frac * pbc[system_idx])
        cells = cells[1:]

    basis, dual, shifts = _periodic_geometry(cells, pbc)
    images = matvec(dual[:, system_idx], steps).round()
    steps = steps - matvec(basis[:, system_idx], images)
    if shifts is not None:
        # Steps up to half the shortest lattice vector have no shorter image. Few MD
        # steps are longer, so only try the images of those.
        lengths = basis.square().sum(dim=-2)
        shortest = lengths.where(lengths > 0, torch.inf).amin(dim=-1)
        frame, atom = (steps.square().sum(-1) > shortest[:, system_idx] / 4).nonzero().T
        images = steps[frame, atom, None] + shifts[frame % len(shifts), system_idx[atom]]
        nearest = images.square().sum(-1).argmin(-1)[:, None, None]
        steps[frame, atom] = images.take_along_dim(nearest, dim=1)[:, 0]
    return torch.cat([positions[:1], positions[0] + steps.cumsum(dim=0)])


def get_centers_of_mass(
    positions: torch.Tensor,
    masses: torch.Tensor,
    system_idx: torch.Tensor,
    n_systems: int,
) -> torch.Tensor:
    """Compute the centers of mass for each structure in the simulation state.

    Args:
        positions (torch.Tensor): Atomic positions of shape (N, 3).
        masses (torch.Tensor): Atomic masses of shape (N,).
        system_idx (torch.Tensor): System indices for each atom of shape (N,).
        n_systems (int): Total number of systems.

    Returns:
        torch.Tensor: A tensor of shape (n_structures, 3) containing
            the center of mass coordinates for each structure.
    """
    weighted = _sum_per_system(masses.unsqueeze(-1) * positions, system_idx, n_systems)
    return weighted / _sum_per_system(masses, system_idx, n_systems).unsqueeze(-1)
