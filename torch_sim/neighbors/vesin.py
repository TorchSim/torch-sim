"""Vesin-based neighbor list implementations.

This module provides high-performance neighbor list calculations using the
Vesin library. It includes both TorchScript-compatible and standard implementations.

Vesin is available at: https://github.com/Luthaf/vesin
"""

from typing import Any

import torch

from torch_sim import transforms
from torch_sim.neighbors.utils import normalize_inputs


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


if VESIN_AVAILABLE:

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

        This function provides an interface to the standard Vesin neighbor list
        algorithm using VesinNeighborList.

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

        Example:
            >>> # Single periodic system: two atoms 1 Å apart in a 3 Å cubic cell
            >>> positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            >>> cell = 3.0 * torch.eye(3).unsqueeze(0)
            >>> pbc = torch.ones(1, 3, dtype=torch.bool)
            >>> system_idx = torch.zeros(2, dtype=torch.long)
            >>> mapping, sys_map, shifts = vesin_nl(positions, cell, pbc, 1.5, system_idx)
            >>> mapping.shape
            torch.Size([2, 2])

        Notes:
            - Uses standard VesinNeighborList implementation
            - Requires CPU tensors in float64 precision internally
            - Returns tensors on the same device as input with original precision
            - For non-periodic systems, shifts will be zero vectors
            - The neighbor list includes both (i,j) and (j,i) pairs

        References:
            - https://github.com/Luthaf/vesin
        """
        if VesinNeighborList is None:
            raise RuntimeError(
                "vesin is not installed. Install it with: uv pip install vesin"
            )
        device = positions.device
        dtype = positions.dtype
        n_systems = int(system_idx.max().item()) + 1
        cell, pbc = normalize_inputs(cell, pbc, n_systems)
        wrapped, wrap_shifts = transforms.pbc_wrap_batched_and_get_lattice_shifts(
            positions, cell, system_idx, pbc
        )

        # Process each system's neighbor list separately
        edge_indices = []
        shifts_idx_list = []
        system_mapping_list = []
        offset = 0

        for sys_idx in range(n_systems):
            system_mask = system_idx == sys_idx
            n_atoms_in_system = system_mask.sum().item()

            if n_atoms_in_system == 0:
                continue

            # Get the cell for this system
            cell_sys = cell[sys_idx]

            # Calculate neighbor list for this system
            # vesin>=0.6 makes cutoff keyword-only
            neighbor_list_fn = VesinNeighborList(
                cutoff=float(cutoff), full_list=True, sorted=False
            )

            # Convert tensors to CPU and float64 without gradients
            positions_cpu = wrapped[system_mask].detach().cpu().to(dtype=torch.float64)
            cell_cpu = cell_sys.detach().cpu().to(dtype=torch.float64)
            periodic_cpu = pbc[sys_idx].detach().to(dtype=torch.bool).cpu()

            # Only works on CPU; returns tensors for tensor inputs (numpy before 0.6)
            i, j, S = neighbor_list_fn.compute(
                points=positions_cpu,
                box=cell_cpu,
                periodic=periodic_cpu,
                quantities="ijS",
            )
            i, j = (
                torch.as_tensor(i, dtype=torch.long, device=device),
                torch.as_tensor(j, dtype=torch.long, device=device),
            )
            edge_idx = torch.stack((i, j), dim=0)
            shifts = torch.as_tensor(S, dtype=dtype, device=device)

            # Adjust indices for the global atom indexing
            edge_idx = edge_idx + offset
            shifts = shifts + (wrap_shifts[edge_idx[0]] - wrap_shifts[edge_idx[1]]).to(
                dtype=dtype
            )

            edge_indices.append(edge_idx)
            shifts_idx_list.append(shifts)
            system_mapping_list.append(
                torch.full((edge_idx.shape[1],), sys_idx, dtype=torch.long, device=device)
            )

            offset += n_atoms_in_system

        # Combine all neighbor lists
        if len(edge_indices) == 0:
            # No neighbors found
            mapping = torch.zeros((2, 0), dtype=torch.long, device=device)
            system_mapping = torch.zeros(0, dtype=torch.long, device=device)
            shifts_idx = torch.zeros((0, 3), dtype=dtype, device=device)
        else:
            mapping = torch.cat(edge_indices, dim=1)
            shifts_idx = torch.cat(shifts_idx_list, dim=0)
            system_mapping = torch.cat(system_mapping_list, dim=0)

        # Add self-interactions if requested
        if self_interaction:
            n_atoms = positions.shape[0]
            self_pairs = torch.arange(n_atoms, device=device, dtype=torch.long)
            self_mapping = torch.stack([self_pairs, self_pairs], dim=0)
            self_shifts = torch.zeros((n_atoms, 3), dtype=dtype, device=device)
            self_sys_mapping = system_idx

            mapping = torch.cat([mapping, self_mapping], dim=1)
            shifts_idx = torch.cat([shifts_idx, self_shifts], dim=0)
            system_mapping = torch.cat([system_mapping, self_sys_mapping], dim=0)

        return mapping, system_mapping, shifts_idx

else:

    def vesin_nl(
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stub function when Vesin is not available."""
        raise ImportError("Vesin is not installed. Install it with: uv pip install vesin")


if VESIN_TORCHSCRIPT_AVAILABLE:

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

        This function provides a TorchScript-compatible interface to the Vesin
        neighbor list algorithm using VesinNeighborListTorch.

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

        Example:
            >>> # Single periodic system: two atoms 1 Å apart in a 3 Å cubic cell
            >>> positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            >>> cell = 3.0 * torch.eye(3).unsqueeze(0)
            >>> pbc = torch.ones(1, 3, dtype=torch.bool)
            >>> system_idx = torch.zeros(2, dtype=torch.long)
            >>> mapping, sys_map, shifts = vesin_nl_ts(
            ...     positions, cell, pbc, 1.5, system_idx
            ... )
            >>> mapping.shape
            torch.Size([2, 2])

        Notes:
            - Uses VesinNeighborListTorch for TorchScript compatibility
            - Requires CPU tensors in float64 precision internally
            - Returns tensors on the same device as input with original precision
            - For non-periodic systems, shifts will be zero vectors
            - The neighbor list includes both (i,j) and (j,i) pairs

        References:
              https://github.com/Luthaf/vesin
        """
        if VesinNeighborListTorch is None:
            raise RuntimeError("vesin[torch] package is not installed")
        device = positions.device
        dtype = positions.dtype
        n_systems = int(system_idx.max().item()) + 1
        cell, pbc = normalize_inputs(cell, pbc, n_systems)
        wrapped, wrap_shifts = transforms.pbc_wrap_batched_and_get_lattice_shifts(
            positions, cell, system_idx, pbc
        )

        # Process each system's neighbor list separately
        edge_indices = []
        shifts_idx_list = []
        system_mapping_list = []
        offset = 0

        for sys_idx in range(n_systems):
            system_mask = system_idx == sys_idx
            n_atoms_in_system = system_mask.sum().item()

            if n_atoms_in_system == 0:
                continue

            # Calculate neighbor list for this system
            neighbor_list_fn = VesinNeighborListTorch(cutoff=cutoff, full_list=True)

            # Get the cell for this system
            cell_sys = cell[sys_idx]

            # Convert tensors to CPU and float64 properly
            positions_cpu = wrapped[system_mask].cpu().to(dtype=torch.float64)
            cell_cpu = cell_sys.cpu().to(dtype=torch.float64)
            periodic_cpu = pbc[sys_idx].to(dtype=torch.bool).cpu()

            # Only works on CPU and requires float64
            i, j, S = neighbor_list_fn.compute(
                points=positions_cpu,
                box=cell_cpu,
                periodic=periodic_cpu,
                quantities="ijS",
            )

            edge_idx = torch.stack((i, j), dim=0).to(dtype=torch.long, device=device)
            shifts = S.to(dtype=dtype, device=device)

            # Adjust indices for the global atom indexing
            edge_idx = edge_idx + offset
            shifts = shifts + (wrap_shifts[edge_idx[0]] - wrap_shifts[edge_idx[1]]).to(
                dtype=dtype
            )

            edge_indices.append(edge_idx)
            shifts_idx_list.append(shifts)
            system_mapping_list.append(
                torch.full((edge_idx.shape[1],), sys_idx, dtype=torch.long, device=device)
            )

            offset += n_atoms_in_system

        # Combine all neighbor lists
        if len(edge_indices) == 0:
            # No neighbors found
            mapping = torch.zeros((2, 0), dtype=torch.long, device=device)
            system_mapping = torch.zeros(0, dtype=torch.long, device=device)
            shifts_idx = torch.zeros((0, 3), dtype=dtype, device=device)
        else:
            mapping = torch.cat(edge_indices, dim=1)
            shifts_idx = torch.cat(shifts_idx_list, dim=0)
            system_mapping = torch.cat(system_mapping_list, dim=0)

        # Add self-interactions if requested
        if self_interaction:
            n_atoms = positions.shape[0]
            self_pairs = torch.arange(n_atoms, device=device, dtype=torch.long)
            self_mapping = torch.stack([self_pairs, self_pairs], dim=0)
            self_shifts = torch.zeros((n_atoms, 3), dtype=dtype, device=device)
            self_sys_mapping = system_idx

            mapping = torch.cat([mapping, self_mapping], dim=1)
            shifts_idx = torch.cat([shifts_idx, self_shifts], dim=0)
            system_mapping = torch.cat([system_mapping, self_sys_mapping], dim=0)

        return mapping, system_mapping, shifts_idx
else:
    # Provide stub functions that raise informative errors
    def vesin_nl_ts(
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stub function when Vesin is not available."""
        raise ImportError("Vesin is not installed. Install it with: uv pip install vesin")
