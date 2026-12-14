"""Differentiable collective variables for single structures and trajectories.

All descriptors map Cartesian positions [..., n_atoms, 3] to [..., n_features].
Pass a fixed TorchSim cell (vectors as columns, [3, 3] or [1, 3, 3]) to use
minimum-image bonds. The default is periodic along all three cell vectors.
Pass a boolean ``pbc`` mask to select periodic directions. Reduce strongly
skewed cells first. Without a cell, positions are used as supplied.
"""

import math

import torch

from torch_sim.transforms import _periodic_geometry, _wrap_displacements


class Descriptor(torch.nn.Module):
    """A position descriptor that preserves arbitrary leading batch dimensions."""


class _BondDescriptor(Descriptor):
    _basis: torch.Tensor | None
    _dual: torch.Tensor
    _shifts: torch.Tensor | None
    _system_idx: torch.Tensor

    def __init__(self, cell: torch.Tensor | None, *, pbc: bool | torch.Tensor) -> None:
        super().__init__()
        periodic = torch.as_tensor(pbc, device=cell.device if cell is not None else None)
        if periodic.dtype != torch.bool or periodic.shape not in {(), (3,), (1, 3)}:
            raise ValueError("pbc must be a bool or a boolean mask of length 3")
        if cell is None or not periodic.any():
            self._basis = None
            return
        if (
            cell.shape not in {(3, 3), (1, 3, 3)}
            or not cell.is_floating_point()
            or not cell.isfinite().all()
        ):
            raise ValueError("Expected one finite floating-point cell with shape [3, 3]")
        # All frames share one fixed cell. Compute its dual and image shifts once.
        basis, dual, shifts = _periodic_geometry(
            cell.detach().reshape(1, 3, 3), periodic.expand(1, 3)
        )
        self.register_buffer("_basis", basis)
        self.register_buffer("_dual", dual)
        self.register_buffer("_shifts", shifts)
        self.register_buffer("_system_idx", cell.new_zeros(1, dtype=torch.long))

    def _wrap(self, bonds: torch.Tensor) -> torch.Tensor:
        if bonds.shape[-1] != 3 or not bonds.is_floating_point():
            raise ValueError("Expected floating-point positions [..., n_atoms, 3]")
        if self._basis is None:
            return bonds
        return _wrap_displacements(
            bonds.unsqueeze(0), self._system_idx, self._basis, self._dual, self._shifts
        )[0]

    def _indices(self, name: str, indices: torch.Tensor, width: int = 1) -> None:
        tail = () if width == 1 else (width,)
        if indices.ndim == 0 or len(indices) == 0 or indices.shape[1:] != tail:
            shape = f"[n_{name}, {width}]" if width > 1 else f"[n_{name}]"
            raise ValueError(
                f"Expected nonempty {name} with shape {shape}, got {indices.shape}"
            )
        if indices.dtype not in {torch.int32, torch.int64} or (indices < 0).any():
            raise ValueError(f"{name} must contain non-negative integer indices")
        if (indices.sort().values.diff() == 0).any():
            if width == 2:
                raise ValueError("pairs must join two different atoms")
            raise ValueError(f"{name} must contain distinct atoms")
        self.register_buffer(name, indices.to(dtype=torch.long, copy=True))


class PairDistanceDescriptor(_BondDescriptor):
    """Distances in Å between the atom pairs in ``pairs`` [n_pairs, 2]."""

    pairs: torch.Tensor

    def __init__(
        self,
        pairs: torch.Tensor,
        *,
        cell: torch.Tensor | None = None,
        pbc: bool | torch.Tensor = True,
    ) -> None:
        """Store the pair list."""
        super().__init__(cell, pbc=pbc)
        self._indices("pairs", pairs, 2)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Return one distance per pair."""
        diff = positions[..., self.pairs[:, 0], :] - positions[..., self.pairs[:, 1], :]
        return self._wrap(diff).norm(dim=-1)


class AngleDescriptor(_BondDescriptor):
    """Bond angles in [0, π] radians about the middle atom of each triplet."""

    triplets: torch.Tensor

    def __init__(
        self,
        triplets: torch.Tensor,
        *,
        cell: torch.Tensor | None = None,
        pbc: bool | torch.Tensor = True,
    ) -> None:
        """Store triples of atom indices [n_angles, 3]."""
        super().__init__(cell, pbc=pbc)
        self._indices("triplets", triplets, 3)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Return one angle per triplet, undefined for zero-length bonds."""
        left, right = self._wrap(positions[..., self.triplets, :].diff(dim=-2)).unbind(-2)
        sine = torch.linalg.cross(left, right).norm(dim=-1)
        cosine = -(left * right).sum(-1)
        return torch.atan2(sine, cosine).masked_fill(
            (sine == 0) & (cosine == 0), torch.nan
        )


class DihedralDescriptor(_BondDescriptor):
    """Signed torsions in [-π, π] radians about the second-to-third atom axis.

    Use sine and cosine features if the trajectory crosses the ±π branch cut.
    A collinear triple leaves the torsion undefined (NaN).
    """

    quadruplets: torch.Tensor

    def __init__(
        self,
        quadruplets: torch.Tensor,
        *,
        cell: torch.Tensor | None = None,
        pbc: bool | torch.Tensor = True,
    ) -> None:
        """Store quadruples of atom indices [n_dihedrals, 4]."""
        super().__init__(cell, pbc=pbc)
        self._indices("quadruplets", quadruplets, 4)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Return one torsion per quadruplet, undefined for collinear triples."""
        left, axis, right = self._wrap(
            positions[..., self.quadruplets, :].diff(dim=-2)
        ).unbind(-2)
        normal = torch.linalg.cross(left, axis)
        other = torch.linalg.cross(axis, right)
        length = axis.norm(dim=-1)
        sine = (normal * right).sum(-1) * length
        cosine = (normal * other).sum(-1)
        # A fused multiply-add can leave a residual even in cross(v, v).
        # Each component subtracts two products. Use a scale-free sine bound.
        bound = 4 * torch.finfo(positions.dtype).eps * length
        undefined = (normal.norm(dim=-1) <= bound * left.norm(dim=-1)) | (
            other.norm(dim=-1) <= bound * right.norm(dim=-1)
        )
        return torch.atan2(sine, cosine).masked_fill(undefined, torch.nan)


class CoordinationNumberDescriptor(_BondDescriptor):
    """Smooth coordination numbers for two one-dimensional lists of atom indices.

    Each center sums ``1 / (1 + (distance / r0)**6)`` over the supplied neighbors,
    excluding itself. A neighbor at distance ``r0`` (Å) contributes exactly 1/2.
    """

    centers: torch.Tensor
    neighbors: torch.Tensor
    _self_pairs: torch.Tensor

    def __init__(
        self,
        centers: torch.Tensor,
        neighbors: torch.Tensor,
        r0: float,
        *,
        cell: torch.Tensor | None = None,
        pbc: bool | torch.Tensor = True,
    ) -> None:
        """Store the two index sets and the half-occupancy distance."""
        super().__init__(cell, pbc=pbc)
        self._indices("centers", centers)
        self._indices("neighbors", neighbors)
        if not 0 < r0 < math.inf:
            raise ValueError("r0 must be finite and positive")
        self.r0 = r0
        self.register_buffer("_self_pairs", self.centers[:, None] == self.neighbors)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Return one coordination number per center."""
        bonds = (
            positions[..., self.centers, None, :]
            - positions[..., None, self.neighbors, :]
        )
        scaled_sq = self._wrap(bonds).square().sum(-1) / self.r0**2
        weights = (1 + scaled_sq.pow(3)).reciprocal()
        return weights.masked_fill(self._self_pairs, 0).sum(-1)


class ConcatenatedDescriptor(Descriptor):
    """Concatenate descriptors in argument order along the feature dimension."""

    def __init__(self, *descriptors: Descriptor) -> None:
        """Register all descriptors as child modules."""
        super().__init__()
        if not descriptors:
            raise ValueError("Expected at least one descriptor")
        self.descriptors = torch.nn.ModuleList(descriptors)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Evaluate every descriptor on the same positions."""
        return torch.cat(
            [descriptor(positions) for descriptor in self.descriptors], dim=-1
        )
