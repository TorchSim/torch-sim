"""Alchemiops-based neighbor list implementations.

This module provides neighbor lists via nvalchemiops
(``nvalchemiops.torch.neighbors``). Supports naive N^2 and cell-list algorithms.

nvalchemiops is available at: https://github.com/NVIDIA/nvalchemiops
"""

from collections.abc import Callable
from typing import Any

import torch

from torch_sim.neighbors.utils import normalize_inputs


try:
    from nvalchemiops.neighbors import NeighborOverflowError, estimate_max_neighbors
    from nvalchemiops.torch.neighbors import batch_cell_list, batch_naive_neighbor_list
except (ImportError, RuntimeError):
    ALCHEMIOPS_AVAILABLE = False
else:
    ALCHEMIOPS_AVAILABLE = True

if ALCHEMIOPS_AVAILABLE:

    def _alchemiops_nl(
        nl_fn: Callable[..., tuple[torch.Tensor, ...]],
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        cutoff: float,
        system_idx: torch.Tensor,
        *,
        self_interaction: bool,
        max_neighbors: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run an nvalchemiops batched neighbor list and convert its output."""
        n_systems = int(system_idx.max().item()) + 1
        cell, pbc = normalize_inputs(cell, pbc, n_systems)

        def run(width: int | None) -> tuple[torch.Tensor, ...]:
            return nl_fn(
                positions=positions,
                cutoff=cutoff,
                batch_idx=system_idx.to(torch.int32),
                cell=cell,
                pbc=pbc.to(torch.bool),
                max_neighbors=width,
                return_neighbor_list=True,
            )

        if max_neighbors is not None:
            res = run(max_neighbors)
        else:
            # Size the neighbor matrix for the densest fully periodic system with
            # 1.5x headroom for density fluctuations in liquids and amorphous
            # solids, at least nvalchemiops' default of 0.2 atoms/A^3. Locally
            # denser systems (clusters, slabs, skewed cells) overflow it, and the
            # error reports the exact per-atom maximum to retry with.
            periodic = pbc.all(dim=1)
            n_per_system = torch.bincount(system_idx, minlength=n_systems)
            density = n_per_system / torch.linalg.det(cell).abs()
            max_density = torch.where(periodic, density, 0).max().item()
            width = estimate_max_neighbors(
                cutoff, atomic_density=max(1.5 * max_density, 0.2)
            )
            try:
                res = run(width)
            except NeighborOverflowError as err:
                res = run(err.num_neighbors)

        # Parse results: (neighbor_list, neighbor_ptr[, neighbor_list_shifts])
        mapping = res[0].to(dtype=torch.long)
        if len(res) == 3:
            # Convert shifts_idx to floating point to match cell dtype (for einsum)
            shifts_idx = res[2].to(dtype=cell.dtype)
        else:
            shifts_idx = torch.zeros(
                (mapping.shape[1], 3), dtype=cell.dtype, device=positions.device
            )
        system_mapping = system_idx[mapping[0]]

        # Alchemiops does NOT include self-interactions, so add them if requested
        if self_interaction:
            n_atoms = positions.shape[0]
            self_pairs = torch.arange(n_atoms, device=positions.device, dtype=torch.long)
            self_shifts = torch.zeros(
                (n_atoms, 3), dtype=cell.dtype, device=positions.device
            )
            mapping = torch.cat([mapping, torch.stack([self_pairs, self_pairs])], dim=1)
            shifts_idx = torch.cat([shifts_idx, self_shifts], dim=0)
            system_mapping = torch.cat([system_mapping, system_idx], dim=0)

        return mapping, system_mapping, shifts_idx

    def alchemiops_nl_n2(
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        cutoff: float,
        system_idx: torch.Tensor,
        *,
        self_interaction: bool = False,
        max_neighbors: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute neighbor lists using Alchemiops naive N^2 algorithm.

        Args:
            positions: Atomic positions tensor [n_atoms, 3]
            cell: Row-vector cells [n_systems, 3, 3]
            pbc: Boolean tensor [n_systems, 3]
            cutoff: Maximum distance
            system_idx: Tensor [n_atoms] indicating system assignment
            self_interaction: If True, include self-pairs
            max_neighbors: Width of the per-atom neighbor matrix. Must be an upper
                bound; an undersized width raises NeighborOverflowError. Defaults
                to an estimate from the densest periodic system (at least 0.2
                atoms/A^3), rerun with the exact maximum if that overflows.

        Returns:
            (mapping, system_mapping, shifts_idx)
        """
        return _alchemiops_nl(
            batch_naive_neighbor_list,
            positions,
            cell,
            pbc,
            cutoff,
            system_idx,
            self_interaction=self_interaction,
            max_neighbors=max_neighbors,
        )

    def alchemiops_nl_cell_list(
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
        cutoff: float,
        system_idx: torch.Tensor,
        *,
        self_interaction: bool = False,
        max_neighbors: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute neighbor lists using Alchemiops cell list algorithm.

        Args:
            positions: Atomic positions tensor [n_atoms, 3]
            cell: Row-vector cells [n_systems, 3, 3]
            pbc: Boolean tensor [n_systems, 3]
            cutoff: Maximum distance
            system_idx: Tensor [n_atoms] indicating system assignment
            self_interaction: If True, include self-pairs
            max_neighbors: Same as for :func:`alchemiops_nl_n2`.

        Returns:
            (mapping, system_mapping, shifts_idx)
        """
        return _alchemiops_nl(
            batch_cell_list,
            positions,
            cell,
            pbc,
            cutoff,
            system_idx,
            self_interaction=self_interaction,
            max_neighbors=max_neighbors,
        )

else:
    # Provide stub functions that raise informative errors
    def alchemiops_nl_n2(
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stub function when nvalchemiops is not available."""
        raise ImportError(
            "nvalchemiops is not installed. Install it with: uv pip install nvalchemiops"
        )

    def alchemiops_nl_cell_list(
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stub function when nvalchemiops is not available."""
        raise ImportError(
            "nvalchemiops is not installed. Install it with: uv pip install nvalchemiops"
        )
