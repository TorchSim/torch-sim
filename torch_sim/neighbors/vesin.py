"""Vesin-based neighbor list implementations.

This module provides high-performance neighbor list calculations using the
Vesin library. It includes both TorchScript-compatible and standard implementations.

Vesin is available at: https://github.com/Luthaf/vesin
"""

from typing import Any

import torch

from torch_sim import transforms
from torch_sim.neighbors.utils import _append_self_pairs, normalize_inputs


try:
    from vesin import NeighborList as VesinNeighborList
except ImportError:
    VesinNeighborList = None


# vesin 0.6.0 renamed the TorchScript module from vesin.torch to vesin_torch
try:
    from vesin_torch import NeighborList as VesinNeighborListTorch
except ImportError:
    try:
        from vesin.torch import NeighborList as VesinNeighborListTorch  # ty: ignore[import-not-found]
    except ImportError:
        VesinNeighborListTorch = None

VESIN_AVAILABLE = VesinNeighborList is not None
VESIN_TORCHSCRIPT_AVAILABLE = VesinNeighborListTorch is not None


def _vesin_nl(
    neighbor_list: Any,
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    system_idx: torch.Tensor,
    *,
    self_interaction: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a Vesin neighbor list on each system and assemble the batched output."""
    device, dtype = positions.device, positions.dtype
    n_systems = int(system_idx.max().item()) + 1
    cell, pbc = normalize_inputs(cell, pbc, n_systems)
    wrapped, wrap_shifts = transforms.pbc_wrap_batched_and_get_lattice_shifts(
        positions, cell, system_idx, pbc
    )

    mapping = [torch.zeros((2, 0), dtype=torch.long, device=device)]
    system_mapping = [torch.zeros(0, dtype=torch.long, device=device)]
    shifts_idx = [torch.zeros((0, 3), dtype=dtype, device=device)]
    offset = 0
    # Vesin runs on CPU in float64
    n_atoms_per_system = system_idx.bincount(minlength=n_systems).tolist()
    points = wrapped.detach().cpu().to(torch.float64).split(n_atoms_per_system)
    boxes = cell.detach().cpu().to(torch.float64)
    periodic = pbc.detach().cpu().to(torch.bool)
    for sys_idx, n_atoms_in_system in enumerate(n_atoms_per_system):
        # vesin rejects positions that aren't finite, whose atoms have no neighbors
        if n_atoms_in_system == 0 or not points[sys_idx].isfinite().all():
            offset += n_atoms_in_system
            continue
        # vesin<0.6 returns numpy arrays, later tensors
        i, j, S = neighbor_list.compute(
            points=points[sys_idx],
            box=boxes[sys_idx],
            periodic=periodic[sys_idx],
            quantities="ijS",
        )
        edge_idx = offset + torch.stack(
            [torch.as_tensor(idx, dtype=torch.long, device=device) for idx in (i, j)]
        )
        shifts = torch.as_tensor(S, dtype=dtype, device=device)
        # make the shifts valid for the unwrapped input positions
        shifts = shifts + (wrap_shifts[edge_idx[0]] - wrap_shifts[edge_idx[1]]).to(dtype)
        mapping.append(edge_idx)
        shifts_idx.append(shifts)
        system_mapping.append(torch.full_like(edge_idx[0], sys_idx))
        offset += n_atoms_in_system

    mapping, system_mapping, shifts_idx = (
        torch.cat(mapping, dim=1),
        torch.cat(system_mapping),
        torch.cat(shifts_idx),
    )
    if self_interaction:
        return _append_self_pairs(mapping, system_mapping, shifts_idx, system_idx)
    return mapping, system_mapping, shifts_idx


def vesin_nl(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    system_idx: torch.Tensor,
    *,
    self_interaction: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute neighbor lists using the standard Vesin implementation.

    Args:
        positions: Atomic positions tensor [n_atoms, 3]
        cell: Row-vector cells [n_systems, 3, 3]
        pbc: Boolean tensor [n_systems, 3]
        cutoff: Maximum distance for considering atoms as neighbors
        system_idx: Tensor [n_atoms] indicating which system each atom belongs to
        self_interaction: If True, include self-pairs. Default: False

    Returns:
        tuple containing:
            - mapping: Tensor [2, num_neighbors] - pairs of atom indices
            - system_mapping: Tensor [num_neighbors] - system assignment for each pair
            - shifts_idx: Tensor [num_neighbors, 3] - periodic shift indices

    Notes:
        - Vesin computes on CPU in float64; outputs are returned on the input device
          with the input precision
        - For non-periodic systems, shifts will be zero vectors
        - The neighbor list includes both (i,j) and (j,i) pairs

    References:
        - https://github.com/Luthaf/vesin
    """
    if VesinNeighborList is None:
        raise ImportError("Vesin is not installed. Install it with: uv pip install vesin")
    # vesin>=0.6 makes cutoff keyword-only
    neighbor_list = VesinNeighborList(cutoff=float(cutoff), full_list=True, sorted=False)
    return _vesin_nl(
        neighbor_list, positions, cell, pbc, system_idx, self_interaction=self_interaction
    )


def vesin_nl_ts(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    system_idx: torch.Tensor,
    *,
    self_interaction: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute neighbor lists using TorchScript-compatible Vesin.

    Same as :func:`vesin_nl`, but uses the TorchScript-compatible
    ``vesin_torch.NeighborList``.

    References:
        - https://github.com/Luthaf/vesin
    """
    if VesinNeighborListTorch is None:
        raise ImportError("Vesin is not installed. Install it with: uv pip install vesin")
    neighbor_list = VesinNeighborListTorch(cutoff=cutoff, full_list=True)
    return _vesin_nl(
        neighbor_list, positions, cell, pbc, system_idx, self_interaction=self_interaction
    )
