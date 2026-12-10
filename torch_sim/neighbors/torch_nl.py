"""Batched neighbor list implementations for multiple systems.

This module provides neighbor list calculations optimized for batched processing
of multiple atomic systems simultaneously. These implementations are designed for
use with multiple systems that may have different numbers of atoms.

The API follows the batched convention used in MACE and other models:
- Requires system_idx to identify which system each atom belongs to
- Returns (mapping, system_mapping, shifts_idx) tuples
- mapping: [2, n_neighbors] - pairs of atom indices
- system_mapping: [n_neighbors] - which system each neighbor pair belongs to
- shifts_idx: [n_neighbors, 3] - periodic shift indices

References:
    - https://github.com/felixmusil/torch_nl
    - https://github.com/venkatkapil24/batch_nl
"""

from collections.abc import Callable

import torch

from torch_sim import transforms
from torch_sim.neighbors.utils import normalize_inputs


def strict_nl(
    cutoff: float,
    positions: torch.Tensor,
    cell: torch.Tensor,
    mapping: torch.Tensor,
    system_mapping: torch.Tensor,
    shifts_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep only the pairs of a neighbor list that lie strictly within ``cutoff``.

    Compares squared distances, including the periodic shifts, to ``cutoff**2``.

    Args:
        cutoff (float): Maximum distance between two neighbors.
        positions (torch.Tensor): Atomic positions [n_atoms, 3].
        cell (torch.Tensor | None): Row-vector cells [n_systems, 3, 3], or None to
            ignore the shifts.
        mapping (torch.Tensor): Atom index pairs [2, n_pairs].
        system_mapping (torch.Tensor): System index of each pair [n_pairs].
        shifts_idx (torch.Tensor): Integer lattice shift of each pair [n_pairs, 3].

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``mapping``,
            ``system_mapping`` and ``shifts_idx`` filtered to the pairs within
            ``cutoff``.

    References:
        - https://github.com/felixmusil/torch_nl
    """
    cell_shifts = transforms.compute_cell_shifts(cell, shifts_idx, system_mapping)
    dr = positions[mapping[0]] - positions[mapping[1]]
    if cell_shifts is not None:  # None for cell=None
        dr = dr - cell_shifts
    mask = dr.square().sum(dim=1) < cutoff * cutoff
    return mapping[:, mask], system_mapping[mask], shifts_idx[mask]


def _torch_nl(
    build_neighborhood: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    system_idx: torch.Tensor,
    *,
    self_interaction: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Search wrapped positions with ``build_neighborhood``, then apply ``cutoff``."""
    n_systems = int(system_idx.max().item()) + 1
    cell, pbc = normalize_inputs(cell, pbc, n_systems)
    wrapped, wrap_shifts = transforms.pbc_wrap_batched_and_get_lattice_shifts(
        positions, cell, system_idx, pbc
    )
    mapping, system_mapping, shifts_idx = build_neighborhood(
        wrapped,
        cell,
        pbc,
        cutoff,
        torch.bincount(system_idx),
        self_interaction=self_interaction,
    )
    mapping, system_mapping, shifts_idx = strict_nl(
        cutoff, wrapped, cell, mapping, system_mapping, shifts_idx
    )
    # make the shifts valid for the unwrapped input positions
    shifts_idx = shifts_idx + wrap_shifts[mapping[0]] - wrap_shifts[mapping[1]]
    return mapping, system_mapping, shifts_idx


def torch_nl_n2(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    system_idx: torch.Tensor,
    *,
    self_interaction: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute neighbor lists via a naive neighbor search, then apply a strict `cutoff`.

    This implementation uses a naive O(N²) neighbor search which can be slow for
    large systems but is simple and works reliably for small to medium systems.

    Positions are wrapped into the primary cell internally for the search; the
    returned ``shifts_idx`` are corrected so they remain valid for the **original**
    (unwrapped) input positions. The input tensor is never modified.

    Args:
        positions (torch.Tensor [n_atom, 3]): Cartesian positions (may be unwrapped).
        cell (torch.Tensor [n_systems, 3, 3]): Row-vector cells.
        pbc (torch.Tensor [n_systems, 3] bool): Periodic boundary conditions.
        cutoff (float): The cutoff radius used for the neighbor search.
        system_idx (torch.Tensor [n_atom,] torch.long): System index of each atom.
        self_interaction (bool, optional): Whether to keep each atom as its own
            neighbor. Default is False.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mapping (torch.Tensor [2, n_neighbors]):
                Pairs of atom indices; ``mapping[0]`` are central atoms,
                ``mapping[1]`` are neighbors.
            system_mapping (torch.Tensor [n_neighbors]):
                System assignment for each pair.
            shifts_idx (torch.Tensor [n_neighbors, 3]):
                Cell shift indices valid for the **original** input positions.

    References:
        - https://github.com/felixmusil/torch_nl
        - https://github.com/venkatkapil24/batch_nl
    """
    return _torch_nl(
        transforms.build_naive_neighborhood,
        positions,
        cell,
        pbc,
        cutoff,
        system_idx,
        self_interaction=self_interaction,
    )


def torch_nl_linked_cell(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    cutoff: float,
    system_idx: torch.Tensor,
    *,
    self_interaction: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute neighbor lists via the linked cell algorithm, then apply a strict `cutoff`.

    This is the recommended pure-PyTorch neighbor list: the linked cell algorithm
    scales as O(N) and performs well for systems of all sizes. Arguments and return
    values are the same as for :func:`torch_nl_n2`.

    References:
        - https://github.com/felixmusil/torch_nl
    """
    return _torch_nl(
        transforms.build_linked_cell_neighborhood,
        positions,
        cell,
        pbc,
        cutoff,
        system_idx,
        self_interaction=self_interaction,
    )
