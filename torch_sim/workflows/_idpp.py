"""Image dependent pair potential (IDPP) for the initial paths of NEB bands.

Smidstrup, Pedersen, Stokbro and Jónsson, J. Chem. Phys. 140, 214106 (2014). Every
image of a band gets target distances between all pairs of its atoms, interpolated
between those of the endpoints, and an energy that grows as the distances move away
from them. Relaxing a band on this potential keeps atoms apart that a linear
interpolation would push together.
"""

from typing import Any

import torch

from torch_sim._duecredit import dcite
from torch_sim.math import _sum_per_system
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState
from torch_sim.transforms import _periodic_geometry, _wrap_displacements


# Extras that carry the endpoints of its band to every image
IDPP_EXTRAS = (
    "idpp_initial_positions",
    "idpp_final_positions",
    "idpp_initial_cell",
    "idpp_final_cell",
    "idpp_fraction",
)


def _all_pairs(
    n_atoms_per_system: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Index every pair of atoms within each system once.

    Args:
        n_atoms_per_system (torch.Tensor): Atom count of every system, ``(n_systems,)``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: First and second atom of every
            pair, and its system, each with shape ``(n_pairs,)``.
    """
    device = n_atoms_per_system.device
    offsets = torch.cumsum(n_atoms_per_system, dim=0) - n_atoms_per_system
    first, second, system = [], [], []
    # Systems of equal size share their pairs, and bands repeat one size per image
    for n_atoms in n_atoms_per_system.unique().tolist():
        systems = (n_atoms_per_system == n_atoms).nonzero().flatten()
        pairs = torch.triu_indices(n_atoms, n_atoms, offset=1, device=device)
        start = offsets[systems, None]
        first.append((start + pairs[0]).flatten())
        second.append((start + pairs[1]).flatten())
        system.append(systems.repeat_interleave(pairs.shape[1]))
    return torch.cat(first), torch.cat(second), torch.cat(system)


def _pair_vectors(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    pairs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Shortest periodic images of the vectors from the first to the second atoms.

    Args:
        positions (torch.Tensor): Positions of all atoms, ``(n_atoms, 3)``.
        cell (torch.Tensor): Cells with the lattice vectors as columns,
            ``(n_systems, 3, 3)``.
        pbc (torch.Tensor): Periodicity of every system, ``(n_systems, 3)``.
        pairs (tuple[torch.Tensor, torch.Tensor, torch.Tensor]): Pairs as returned by
            :func:`_all_pairs`.

    Returns:
        torch.Tensor: Pair vectors with shape ``(n_pairs, 3)``.
    """
    first, second, system = pairs
    vectors = positions[second] - positions[first]
    if not pbc.any() or len(vectors) == 0:
        return vectors
    basis, dual, shifts = _periodic_geometry(cell, pbc)
    return _wrap_displacements(vectors, system, basis, dual, shifts)


def coinciding_atoms(
    state: SimState, min_distance: float = 1e-4
) -> tuple[int, int, int] | None:
    """Find two atoms closer than ``min_distance``, which IDPP can't move apart.

    Args:
        state (SimState): Systems to check.
        min_distance (float): Shortest allowed distance in Å. Defaults to 1e-4.

    Returns:
        tuple[int, int, int] | None: The system and the indices within it of the first
            such pair, or None if all atoms are apart.
    """
    pairs = _all_pairs(state.n_atoms_per_system)
    distance = _pair_vectors(state.positions, state.cell, state.pbc, pairs).norm(dim=1)
    close = (distance < min_distance).nonzero().flatten()
    if len(close) == 0:
        return None
    first, second, system = (int(index[close[0]]) for index in pairs)
    offset = int(state.n_atoms_per_system[:system].sum())
    return system, first - offset, second - offset


class IDPPModel(ModelInterface):
    """Image dependent pair potential of the images of NEB bands.

    The energy of an image is ``sum((d - d_target)**2 / d**4)`` over all pairs of its
    atoms, with ``d`` their shortest periodic distance and ``d_target`` its value in the
    initial endpoint plus ``idpp_fraction`` times its change to the final one. Same as
    ASE's ``IDPP`` calculator with ``mic=True``, which sums over ordered pairs with a
    factor of 1/2.

    Every image needs the endpoints of its band as extras, see ``IDPP_EXTRAS``: their
    positions as atom extras, their cells and the image's fraction along the band as
    system extras. Extras follow every slice and concatenation of the state, so images
    keep their targets wherever they are batched.
    """

    def __init__(self, device: torch.device, dtype: torch.dtype) -> None:
        """Create the model.

        Args:
            device (torch.device): Device of the states it evaluates.
            dtype (torch.dtype): Data type of the states it evaluates.
        """
        super().__init__()
        self._device, self._dtype = device, dtype
        self._compute_forces, self._compute_stress = True, False
        # Every pair of atoms interacts
        self._memory_scales_with = "n_atoms"

    @dcite("10.1063/1.4878664", description="Image dependent pair potential")
    def forward(self, state: SimState, **_kwargs: Any) -> dict[str, torch.Tensor]:
        """Compute the IDPP energy of every image and the forces on its atoms.

        Args:
            state (SimState): Images with the extras in ``IDPP_EXTRAS``.

        Returns:
            dict[str, torch.Tensor]: ``energy`` with shape ``(n_systems,)`` and
                ``forces`` with shape ``(n_atoms, 3)``.
        """
        if missing := [name for name in IDPP_EXTRAS if not state.has_extras(name)]:
            raise ValueError(f"IDPPModel needs the extras {missing}.")
        pairs = _all_pairs(state.n_atoms_per_system)
        system = pairs[2]
        vectors = _pair_vectors(state.positions, state.cell, state.pbc, pairs)
        initial, final = (
            _pair_vectors(
                state.atom_extras[f"idpp_{end}_positions"],
                state.system_extras[f"idpp_{end}_cell"],
                state.pbc,
                pairs,
            ).norm(dim=1)
            for end in ("initial", "final")
        )
        target = initial + state.system_extras["idpp_fraction"][system] * (
            final - initial
        )

        distance = vectors.norm(dim=1)
        excess = distance - target
        energy = _sum_per_system(excess**2 / distance**4, system, state.n_systems)
        # The force on the second atom of a pair is -dE/dd along the pair vector, and
        # the first one gets the opposite
        slope = 2 * excess / distance**4 - 4 * excess**2 / distance**5
        pull = (slope / distance)[:, None] * vectors
        forces = torch.zeros_like(state.positions)
        forces.index_add_(0, pairs[0], pull).index_add_(0, pairs[1], -pull)
        return {"energy": energy, "forces": forces}
