"""Symmetry utilities for crystal structures using moyopy.

Functions operate on single (unbatched) systems, :class:`SymmetryAverage` also on
several at once. The ``n_ops`` dimension
refers to the number of symmetry operations of the space group.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, ClassVar, Self

import torch

from torch_sim._duecredit import dcite


if TYPE_CHECKING:
    from collections.abc import Sequence

    from moyopy import MoyoDataset

    from torch_sim.state import SimState


@dcite("10.6084/m9.figshare.31081162.v1", "moyo symmetry finder")
def _moyo_dataset(
    cell: torch.Tensor,
    positions: torch.Tensor,
    atomic_numbers: torch.Tensor,
    symprec: float = 0.01,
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
    symprec: float = 0.01,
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
    symprec: float = 0.01,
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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SymmetryAverage:
    """The average over the symmetry operations of one or several systems.

    The operations of a system form a group. An average of vectors over them is thus
    known on all equivalent atoms once it is on one of them, which ``weights`` computes
    and ``carriers`` takes to the others. Time and memory grow with the number of atoms,
    not with atoms times operations. In fractional coordinates, which all of these
    refer to, the operations don't change with the cell.
    """

    n_atoms: torch.Tensor  # number of atoms in each system, (n_systems,)
    orbit: torch.Tensor  # first atom equivalent to each atom, (n_atoms,)
    weights: torch.Tensor  # weight of each atom in the average there, (n_atoms, 3, 3)
    carriers: torch.Tensor  # rotation from there to each atom, (n_atoms, 3, 3)
    orbit_dof: torch.Tensor  # DOF of all equivalent atoms, on the first one, (n_atoms,)
    rank2: torch.Tensor  # average of rank-2 tensors, (n_systems, 3, 3, 3, 3)
    com_dof: torch.Tensor  # directions of symmetric translations, (n_systems,)
    system: torch.Tensor  # system of each atom, (n_atoms,)
    local_idx: torch.Tensor  # index of each atom in its system, (n_atoms,)

    _system_fields: ClassVar[set[str]] = {"n_atoms", "rank2", "com_dof"}

    @classmethod
    def from_operations(cls, rotations: torch.Tensor, symm_map: torch.Tensor) -> Self:
        """Average over the operations of one system.

        Args:
            rotations: Rotations in fractional coordinates, shape (n_ops, 3, 3)
            symm_map: Atom that each operation maps each atom to, shape (n_ops, n_atoms)

        Raises:
            ValueError: If the operations don't form a group
        """
        n_ops, n_atoms = symm_map.shape
        dtype, atoms = rotations.dtype, torch.arange(n_atoms, device=symm_map.device)
        orbit = symm_map.amin(dim=0)
        weights = rotations.new_zeros(n_atoms, 3, 3)
        carriers, site_dof = weights.clone(), rotations.new_zeros(n_atoms)
        # vectors without symmetry, to compare with an average over all operations
        vectors = torch.arange(1, 3 * n_atoms + 1, device=atoms.device, dtype=dtype)
        vectors = vectors.sin().view(n_atoms, 3)
        expected = torch.zeros_like(vectors)
        chunk_size = max(1, _SYMM_MAP_CHUNK_ELEMENTS // (4 * n_atoms))
        for rots, maps in zip(
            rotations.split(chunk_size), symm_map.split(chunk_size), strict=True
        ):
            to_first = (maps == orbit).to(dtype)
            weights += torch.einsum("on,oij->nij", to_first, rots)
            from_first = maps[:, orbit] == atoms
            carrier = rots[from_first.int().argmax(dim=0)]
            carriers = torch.where(from_first.any(0)[:, None, None], carrier, carriers)
            traces = rots.diagonal(dim1=1, dim2=2).sum(1)
            site_dof += traces @ (maps == atoms).to(dtype)
            rotated = torch.einsum("oij,nj->oni", rots, vectors)
            expected.index_add_(0, maps.flatten(), rotated.reshape(-1, 3))
        rank2 = torch.einsum("oji,okl->iljk", rotations, rotations)[None] / n_ops
        com_dof = rotations.diagonal(dim1=1, dim2=2).sum() / n_ops
        # integers, as sums of many fractions lose whole DOF to round-off in float32
        orbit_dof = torch.zeros_like(site_dof).index_add_(0, orbit, site_dof / n_ops)
        average = cls(
            n_atoms=torch.tensor([n_atoms], device=atoms.device),
            orbit=orbit,
            weights=weights / n_ops,
            carriers=carriers,
            orbit_dof=orbit_dof.round().long(),
            rank2=rank2,
            com_dof=com_dof.round().long()[None],
            system=torch.zeros_like(atoms),
            local_idx=atoms,
        )
        expected /= n_ops
        # averaging once more changes nothing if the operations form a group
        given = torch.stack([vectors, expected])
        error = max((average.of_vectors(val) - expected).abs().max() for val in given)
        if not error <= 1e3 * torch.finfo(dtype).eps * rotations.abs().max():
            raise ValueError(
                f"The {n_ops} symmetry operations don't form a group on the atoms: "
                f"averages differ by up to {error:.2g} between equivalent atoms"
            )
        return average

    @classmethod
    def join(cls, averages: Sequence[Self]) -> Self:
        """One average for the atoms of several systems in a row."""
        if len(averages) == 1:
            return averages[0]
        joined = {
            field.name: torch.cat([getattr(average, field.name) for average in averages])
            for field in fields(cls)
        }
        # indices of atoms and systems count on from one average to the next
        sizes = [(len(average.orbit), len(average.n_atoms)) for average in averages]
        n_atoms, n_systems = torch.tensor(sizes, device=joined["orbit"].device).unbind(1)
        for name, counts in (("orbit", n_atoms), ("system", n_systems)):
            offsets = counts.cumsum(0) - counts
            joined[name] += offsets.repeat_interleave(n_atoms)
        return cls(**joined)

    def select(self, system_mask: torch.Tensor) -> Self:
        """The average of only some of the systems."""
        atom_mask, n_atoms = system_mask[self.system], self.n_atoms[system_mask]
        orbit = self.local_idx[self.orbit]  # counted within the system
        kept = {
            field.name: getattr(self, field.name)[
                system_mask if field.name in self._system_fields else atom_mask
            ]
            for field in fields(self)
        }
        kept["system"] = (system_mask.cumsum(0) - 1)[kept["system"]]
        kept["orbit"] = orbit[atom_mask] + (n_atoms.cumsum(0) - n_atoms)[kept["system"]]
        return type(self)(**kept)

    def split(self) -> list[Self]:
        """One average per system."""
        sizes = self.n_atoms.tolist()
        whole = replace(
            self,
            orbit=self.local_idx[self.orbit],
            system=torch.zeros_like(self.system),
        )
        columns = [
            getattr(whole, field.name).split(
                1 if field.name in self._system_fields else sizes
            )
            for field in fields(self)
        ]
        names = [field.name for field in fields(self)]
        # clone, else every system keeps the tensors of all systems alive
        return [
            type(self)(**{key: val.clone() for key, val in zip(names, row, strict=True)})
            for row in zip(*columns, strict=True)
        ]

    def to(
        self, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> Self:
        """This average with its tensors on ``device`` and its floats in ``dtype``."""
        if device in {None, self.orbit.device} and dtype in {None, self.weights.dtype}:
            return self
        return replace(
            self,
            **{
                field.name: value.to(device, dtype if value.is_floating_point() else None)
                for field in fields(self)
                if isinstance(value := getattr(self, field.name), torch.Tensor)
            },
        )

    def of_vectors(self, vectors: torch.Tensor) -> torch.Tensor:
        """Average of one vector per atom, (n_atoms, 3) in fractional coordinates."""
        averages = torch.zeros_like(vectors).index_add_(
            0, self.orbit, torch.einsum("nij,nj->ni", self.weights, vectors)
        )
        return torch.einsum("nij,nj->ni", self.carriers, averages[self.orbit])

    def of_tensors(self, tensors: torch.Tensor, lattices: torch.Tensor) -> torch.Tensor:
        """Average of one Cartesian tensor per system, such as stress or strain.

        Both arguments have shape (n_systems, 3, 3), lattices as row vectors.
        """
        scaled = lattices @ tensors @ lattices.mT
        inverse = torch.linalg.inv(lattices)
        average = torch.einsum("siljk,sjk->sil", self.rank2, scaled)
        return inverse @ average @ inverse.mT
