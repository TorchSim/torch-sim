"""Symmetry utilities for crystal structures using moyopy.

Functions operate on single (unbatched) systems. The ``n_ops`` dimension
refers to the number of symmetry operations of the space group.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from moyopy import MoyoDataset

    from torch_sim.state import SimState


def _moyo_dataset(
    cell: torch.Tensor,
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    symprec: float = 1e-4,
    angle_tolerance: float | None = None,
) -> MoyoDataset:
    """Get MoyoDataset from row-vector cell, Cartesian positions and atomic numbers."""
    from moyopy import Cell, MoyoDataset

    frac_pos = positions @ torch.linalg.inv(cell)
    moyo_cell = Cell(
        basis=cell.detach().cpu().tolist(),
        positions=frac_pos.detach().cpu().tolist(),
        numbers=atomic_numbers.detach().cpu().int().tolist(),
    )
    return MoyoDataset(moyo_cell, symprec=symprec, angle_tolerance=angle_tolerance)


def _symmetry_ops(
    cell: torch.Tensor,
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    symprec: float,
    angle_tolerance: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get (rotations, translations) with shapes (n_ops, 3, 3) and (n_ops, 3)."""
    dataset = _moyo_dataset(cell, positions, atomic_numbers, symprec, angle_tolerance)
    ops, dtype, device = dataset.operations, cell.dtype, cell.device
    rotations = torch.as_tensor(ops.rotations, dtype=dtype, device=device).round()
    translations = torch.as_tensor(ops.translations, dtype=dtype, device=device)
    return rotations, translations


def get_symmetry_datasets(
    state: SimState,
    symprec: float = 1e-4,
    angle_tolerance: float | None = None,
) -> list[MoyoDataset]:
    """Get MoyoDataset for each system in a SimState."""
    return [
        _moyo_dataset(
            single.row_vector_cell[0],
            single.positions,
            single.atomic_numbers,
            symprec,
            angle_tolerance,
        )
        for single in state.split()
    ]


# Max (n_ops * n_atoms^2) entries per chunk in build_symmetry_map, to avoid an
# O(n_ops * n_atoms^2) allocation that can OOM on supercells.
_SYMM_MAP_CHUNK_ELEMENTS = 2**22


def build_symmetry_map(
    rotations: torch.Tensor,
    translations: torch.Tensor,
    frac_pos: torch.Tensor,
) -> torch.Tensor:
    """Build atom mapping for each symmetry operation.

    For each (R, t), maps atom i to atom j where R @ frac_i + t ≈ frac_j (mod 1).

    Returns:
        Symmetry mapping tensor, shape (n_ops, n_atoms).
    """
    chunk_size = max(1, _SYMM_MAP_CHUNK_ELEMENTS // len(frac_pos) ** 2)
    maps = []
    for rots, trans in zip(
        rotations.split(chunk_size), translations.split(chunk_size), strict=True
    ):
        new_pos = torch.einsum("oij,nj->oni", rots, frac_pos) + trans[:, None]
        delta = frac_pos[None, None] - new_pos[:, :, None]
        delta -= delta.round()
        maps.append(torch.argmin(torch.linalg.norm(delta, dim=-1), dim=-1))
    return torch.cat(maps)


def _orbit_mean(values: torch.Tensor, symm_map: torch.Tensor) -> torch.Tensor:
    """Average (n_ops, n_atoms, 3) per-op values onto the atoms symm_map sends them to."""
    target = symm_map.reshape(-1, 1).expand(-1, 3)
    accum = torch.zeros(values.shape[1:], dtype=values.dtype, device=values.device)
    return accum.scatter_add_(0, target, values.reshape(-1, 3)) / len(symm_map)


def prep_symmetry(
    cell: torch.Tensor,
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    symprec: float = 1e-4,
    angle_tolerance: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get symmetry rotations and atom mappings for a structure.

    Returns:
        (rotations, symm_map) with shapes (n_ops, 3, 3) and (n_ops, n_atoms).
    """
    rotations, translations = _symmetry_ops(
        cell, positions, atomic_numbers, symprec, angle_tolerance
    )
    frac_pos = positions @ torch.linalg.inv(cell)
    return rotations, build_symmetry_map(rotations, translations, frac_pos)


def refine_and_prep_symmetry(
    cell: torch.Tensor,
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    symprec: float = 0.01,
    angle_tolerance: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetrize cell and positions, and get ops/mappings in a single moyopy call.

    Uses polar decomposition for the cell metric tensor and scatter-add
    averaging over symmetry orbits for atomic positions. Used by
    ``FixSymmetry.from_state``.

    Returns:
        (refined_cell, refined_positions, rotations, symm_map), cell and
        positions as row vectors.
    """
    rotations, translations = _symmetry_ops(
        cell, positions, atomic_numbers, symprec, angle_tolerance
    )

    # Symmetrize cell metric: g_sym = avg(R^T @ g @ R), then polar decomposition
    metric = cell @ cell.T
    metric_sym = torch.einsum("nji,jk,nkl->il", rotations, metric, rotations)
    metric_sym /= len(rotations)

    def _mat_sqrt(mat: torch.Tensor) -> torch.Tensor:
        evals, evecs = torch.linalg.eigh(mat)
        return evecs @ torch.diag(evals.clamp(min=0).sqrt()) @ evecs.T

    new_cell = _mat_sqrt(metric_sym) @ torch.linalg.solve(_mat_sqrt(metric), cell)

    # Symmetrize positions via displacement averaging over symmetry orbits
    new_frac = positions @ torch.linalg.inv(new_cell)
    symm_map = build_symmetry_map(rotations, translations, new_frac)
    transformed = torch.einsum("oij,nj->oni", rotations, new_frac) + translations[:, None]
    disp = transformed - new_frac[symm_map]
    disp -= disp.round()  # wrap into [-0.5, 0.5]
    new_positions = (new_frac + _orbit_mean(disp, symm_map)) @ new_cell

    # Build symm_map on the final refined fractional coordinates
    refined_frac = new_positions @ torch.linalg.inv(new_cell)
    symm_map = build_symmetry_map(rotations, translations, refined_frac)
    return new_cell, new_positions, rotations, symm_map


def symmetrize_rank1(
    lattice: torch.Tensor,
    vectors: torch.Tensor,
    rotations: torch.Tensor,
    symm_map: torch.Tensor,
) -> torch.Tensor:
    """Symmetrize a rank-1 per-atom tensor (forces, velocities, displacements).

    Works in fractional coordinates internally. Returns symmetrized Cartesian tensor.
    """
    scaled = vectors @ torch.linalg.inv(lattice)
    # Rotate each vector by each symmetry op: scaled @ R^T
    rotated = torch.einsum("ij,nkj->nik", scaled, rotations)
    return _orbit_mean(rotated, symm_map) @ lattice


def symmetrize_rank2(
    lattice: torch.Tensor,
    tensor: torch.Tensor,
    rotations: torch.Tensor,
) -> torch.Tensor:
    """Symmetrize a rank-2 tensor (stress, strain) over all symmetry operations."""
    inv_lat = torch.linalg.inv(lattice)
    scaled = lattice @ tensor @ lattice.T
    sym_scaled = torch.einsum("nji,jk,nkl->il", rotations, scaled, rotations)
    return inv_lat @ (sym_scaled / len(rotations)) @ inv_lat.T
