"""Utilities for neighbor list calculations."""

import torch

from torch_sim.transforms import check_pbc_shape, complete_cell


def normalize_inputs(
    cell: torch.Tensor, pbc: torch.Tensor, n_systems: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize cell and PBC tensors to standard batch format.

    Handles multiple input formats:
    - cell: [n_systems, 3, 3], lattice vectors as rows
    - pbc: [n_systems, 3], one row per system

    Zero-length cell vectors on non-periodic axes are filled in with
    :func:`complete_cell`.

    Returns:
        (cell, pbc) normalized to ([n_systems, 3, 3], [n_systems, 3])
        Both tensors are guaranteed to be contiguous.
    """
    if cell.shape != (n_systems, 3, 3):
        raise ValueError(
            f"cell must have shape ({n_systems}, 3, 3), one matrix per system, "
            f"got {tuple(cell.shape)}"
        )
    check_pbc_shape(pbc, n_systems)
    cell, pbc = cell.contiguous(), pbc.contiguous()
    return complete_cell(cell, pbc), pbc
