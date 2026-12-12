"""Utilities for neighbor list calculations."""

import torch

from torch_sim.transforms import check_pbc_shape, complete_cell


def normalize_inputs(
    cell: torch.Tensor, pbc: torch.Tensor, n_systems: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and normalize cell and pbc to contiguous batched tensors.

    Args:
        cell: Row-vector cells [n_systems, 3, 3]
        pbc: Periodic boundary conditions [n_systems, 3]
        n_systems: Number of systems

    Returns:
        (cell, pbc) of shapes ([n_systems, 3, 3], [n_systems, 3]), with zero-length
        cell vectors on non-periodic axes filled in by :func:`complete_cell`.
    """
    if cell.shape != (n_systems, 3, 3):
        raise ValueError(
            f"cell must have shape ({n_systems}, 3, 3), one matrix per system, "
            f"got {tuple(cell.shape)}"
        )
    check_pbc_shape(pbc, n_systems)
    cell, pbc = cell.contiguous(), pbc.contiguous()
    return complete_cell(cell, pbc), pbc


def _append_self_pairs(
    mapping: torch.Tensor,
    system_mapping: torch.Tensor,
    shifts_idx: torch.Tensor,
    system_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Append one zero-shift (i, i) pair per atom to a neighbor list."""
    self_pairs = torch.arange(len(system_idx), device=mapping.device)
    self_shifts = shifts_idx.new_zeros((len(system_idx), 3))
    return (
        torch.cat([mapping, torch.stack([self_pairs, self_pairs])], dim=1),
        torch.cat([system_mapping, system_idx]),
        torch.cat([shifts_idx, self_shifts]),
    )
