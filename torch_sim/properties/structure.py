"""Radial distribution functions and static structure factors of batched states.

Both functions analyze each system of a state separately. Average them over a run by
recording them, which also works with an autobatcher::

    rdf = per_system(
        lambda state: radial_distribution_function(state, r_max=8, n_bins=200).g,
        name="rdf",
    )
    log = in_memory(every(10, rdf))
    ts.integrate(..., trajectory=log)
    g = log.results[0]["rdf"].values.mean(dim=(0, 1))  # of the first system

or analyze saved frames as the systems of one state::

    states = ts.concatenate_states([traj.get_state(idx) for idx in range(len(traj))])
    g = radial_distribution_function(states, r_max=8, n_bins=200).g.mean(dim=0)

Partials are indexed by ``species``, the sorted atomic numbers present in the state by
default. Pass it when recording partials of systems with different species, so that
their shape does not depend on the batch. Pairs of species a system lacks are NaN.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch

from torch_sim.neighbors import torchsim_nl
from torch_sim.state import SimState, require_full_pbc
from torch_sim.transforms import compute_cell_shifts


_PHASE_CHUNK_SIZE = 2**22  # elements per temporary when summing over q vectors


class RDF(NamedTuple):
    """Radial distribution functions of each system."""

    r: torch.Tensor  # bin centers in Å (n_bins,)
    g: torch.Tensor  # total (n_systems, n_bins)
    partial: torch.Tensor  # g_ab (n_systems, n_species, n_species, n_bins)
    species: torch.Tensor  # atomic numbers (n_species,)


class StructureFactor(NamedTuple):
    """Static structure factors of each system, NaN in bins without q vectors."""

    q: torch.Tensor  # bin centers in 1/Å (n_bins,)
    s: torch.Tensor  # total (n_systems, n_bins)
    partial: torch.Tensor  # S_ab (n_systems, n_species, n_species, n_bins)
    n_q: torch.Tensor  # q vectors per bin, counting q and -q (n_systems, n_bins)
    species: torch.Tensor  # atomic numbers (n_species,)


def _species_counts(
    state: SimState, species: Sequence[int] | torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sorted species, each atom's index among them and their counts per system."""
    numbers = state.atomic_numbers
    species = torch.as_tensor(
        numbers if species is None else species, device=state.device
    ).unique()
    if not torch.isin(numbers, species).all():
        raise ValueError(f"State has atomic numbers that are not in {species=}")
    species_idx = torch.searchsorted(species, numbers)
    counts = state.positions.new_zeros(state.n_systems, len(species))
    counts.index_put_(
        (state.system_idx, species_idx), counts.new_ones(()), accumulate=True
    )
    return species, species_idx, counts


def _bin_edges(x_max: float, n_bins: int, state: SimState) -> torch.Tensor:
    if x_max <= 0 or n_bins < 1:
        raise ValueError(f"Range and n_bins must be positive, got {x_max} and {n_bins}")
    return torch.linspace(0, x_max, n_bins + 1, device=state.device, dtype=state.dtype)


def _bin_idx(values: torch.Tensor, bin_width: float) -> torch.Tensor:
    # nudged up, as round-off would split a crystal's shell at a bin edge in two
    return (values / bin_width * (1 + 8 * torch.finfo(values.dtype).eps)).long()


def radial_distribution_function(
    state: SimState,
    *,
    r_max: float,
    n_bins: int,
    species: Sequence[int] | torch.Tensor | None = None,
) -> RDF:
    """Total and partial radial distribution functions of each system.

    Counts the ordered pairs of species a and b per distance bin relative to an ideal
    gas, ``g_ab(r) = n_ab(r) / (N_a N_b / V * 4/3 pi (r_hi^3 - r_lo^3))``. The total is
    ``g = sum_ab x_a x_b g_ab`` with atom fractions ``x_a``, as in ASE.

    Pairs include an atom's own periodic images, so every supercell of a structure has
    the same g(r) and ``r_max`` may exceed half the cell. Below the shortest image
    distance, uncorrelated atoms have ``g_aa = 1 - 1 / N_a``, not 1.

    Args:
        state: Fully periodic state
        r_max: End of the last bin in Å
        n_bins: Number of distance bins
        species: Atomic numbers indexing the partials. Defaults to those in the state.
    """
    require_full_pbc(state, "radial_distribution_function")
    edges = _bin_edges(r_max, n_bins, state)
    species, species_idx, n_atoms = _species_counts(state, species)
    cell = state.row_vector_cell
    pairs, pair_system, shifts = torchsim_nl(
        state.positions, cell, state.pbc, r_max, state.system_idx
    )
    vectors = state.positions[pairs[1]] - state.positions[pairs[0]]
    vectors = vectors + compute_cell_shifts(cell, shifts.to(cell.dtype), pair_system)
    bins = _bin_idx(vectors.norm(dim=1), r_max / n_bins)
    in_range = bins < n_bins
    shape = (state.n_systems, len(species), len(species), n_bins)
    counts = edges.new_zeros(shape).index_put_(
        tuple(idx[in_range] for idx in (pair_system, *species_idx[pairs], bins)),
        edges.new_ones(()),
        accumulate=True,
    )
    shells = 4 / 3 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal = shells / state.volume[:, None]  # (n_systems, n_bins), per pair of atoms
    n_pairs = n_atoms[:, :, None] * n_atoms[:, None]
    return RDF(
        r=(edges[1:] + edges[:-1]) / 2,
        g=counts.sum(dim=(1, 2)) / (n_pairs.sum(dim=(1, 2))[:, None] * ideal),
        partial=counts / (n_pairs[..., None] * ideal[:, None, None]),
        species=species,
    )


def static_structure_factor(
    state: SimState,
    *,
    q_max: float,
    n_bins: int,
    species: Sequence[int] | torch.Tensor | None = None,
) -> StructureFactor:
    """Total and partial static structure factors of each system.

    Averages ``S(q) = |sum_j exp(i q . r_j)|^2 / N`` over the reciprocal lattice
    vectors of the periodic cell in each bin of |q|, without q = 0. The partials are
    Ashcroft-Langreth's ``S_ab = Re[rho_a rho_b^*] / sqrt(N_a N_b)``, which give the
    total ``S = sum_ab sqrt(x_a x_b) S_ab`` with atom fractions ``x_a``.

    This direct sum has no truncation error, unlike a Fourier transform of g(r), but
    costs ``N V q_max^3``. If the cell varies, so do the q vectors of each bin: weight
    frames by ``n_q`` when averaging them.

    Args:
        state: Fully periodic state
        q_max: End of the last bin in 1/Å
        n_bins: Number of |q| bins
        species: Atomic numbers indexing the partials. Defaults to those in the state.
    """
    require_full_pbc(state, "static_structure_factor")
    edges = _bin_edges(q_max, n_bins, state)
    species, species_idx, n_atoms = _species_counts(state, species)
    n_systems, n_species = n_atoms.shape
    inv_cell = torch.linalg.inv(state.cell)  # rows are reciprocal vectors over 2 pi
    frac = torch.einsum("aij,aj->ai", inv_cell[state.system_idx], state.positions)
    frac = frac.frac()  # keeps phases accurate for atoms far from the origin
    # q = 2 pi m @ inv_cell for integers |m_i| <= |q| |a_i| / 2 pi
    m_max = q_max * state.cell.norm(dim=1).amax(dim=0) / (2 * math.pi)
    axes = [torch.arange(-int(m), int(m) + 1, device=state.device) for m in m_max]
    grid = torch.cartesian_prod(*axes).to(state.dtype)
    grid = grid[len(grid) // 2 + 1 :]  # S(q) = S(-q), so half of the q vectors suffice

    cross_sum = edges.new_zeros(n_systems, n_species, n_species, n_bins + 1)
    n_q = edges.new_zeros(n_systems, n_bins + 1)  # the extra bin holds |q| >= q_max
    group = state.system_idx * n_species + species_idx
    for m in grid.split(max(1, _PHASE_CHUNK_SIZE // (state.n_atoms * n_species))):
        bins = _bin_idx(2 * math.pi * (m @ inv_cell).norm(dim=-1), q_max / n_bins)
        keep = (bins < n_bins).any(dim=0)
        bins = bins[:, keep].clamp_max(n_bins)
        waves = torch.exp(2j * math.pi * (frac @ m[keep].T))  # (n_atoms, n_q)
        rho = waves.new_zeros(n_systems * n_species, waves.shape[1])
        rho = rho.index_add_(0, group, waves).reshape(n_systems, n_species, -1)
        cross = (rho[:, :, None] * rho[:, None].conj()).real
        cross_sum.scatter_add_(3, bins[:, None, None].expand_as(cross), cross)
        n_q.scatter_add_(1, bins, n_q.new_ones(bins.shape))
    cross_mean = (cross_sum / n_q[:, None, None])[..., :-1]
    norm = (n_atoms[:, :, None] * n_atoms[:, None]).sqrt()
    return StructureFactor(
        q=(edges[1:] + edges[:-1]) / 2,
        s=cross_mean.sum(dim=(1, 2)) / n_atoms.sum(dim=1, keepdim=True),
        partial=cross_mean / norm[..., None],
        n_q=2 * n_q[:, :-1],
        species=species,
    )
