"""Radial distribution functions and static structure factors of batched states.

Every function treats each system of a batched :class:`~torch_sim.state.SimState`
separately and returns one row per system, so a batch of independent simulations is
analyzed in one call. There are three ways to use them:

- :func:`radial_distribution_function` and :func:`static_structure_factor` analyze one
  frame of every system. Property calculators of a
  :class:`~torch_sim.trajectory.TrajectoryReporter` built from them, such as
  ``lambda state: radial_distribution_function(state, r_max=8, n_bins=200).g``,
  write each frame's result to every system's file, which also works with
  autobatching. Bins of S(q) hold different numbers of q vectors when the cell
  changes, so write ``n_q`` too and weight frames by it when averaging such files.
- :class:`RadialDistribution` and :class:`StaticStructureFactor` average over the
  frames of a running simulation in float64, without files.
- :func:`rdf_from_trajectory` and :func:`structure_factor_from_trajectory` average
  over the frames of a saved trajectory, batching frames on the GPU.

Partial quantities are indexed by ``species``, sorted atomic numbers that default to
those present in the batch. A species pair absent from a system is NaN for that
system. Pass ``species`` explicitly when writing partials to files, so that their
shape does not depend on which systems share a batch.

References:
    .. [1] J.-P. Hansen and I. R. McDonald, "Theory of Simple Liquids", 4th ed.,
       Academic Press, 2013, sections 2.5 and 2.6.
    .. [2] T. E. Faber and J. M. Ziman, "A theory of the electrical properties of
       liquid metals", Phil. Mag. 11, 153 (1965).
    .. [3] N. W. Ashcroft and D. C. Langreth, "Structure of binary liquid mixtures",
       Phys. Rev. 156, 685 (1967).
"""

import functools
import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch

from torch_sim.neighbors import torchsim_nl
from torch_sim.properties.correlations import check_same_systems
from torch_sim.state import SimState, require_full_pbc
from torch_sim.trajectory import TorchSimTrajectory
from torch_sim.transforms import compute_cell_shifts


# elements of the (n_atoms, k) phase and (n_systems, n_species^2, k) partial matrices
# per chunk of k q vectors
_PHASE_CHUNK_SIZE = 2**24
# atoms of all frames of a batched state read from a trajectory
_ATOMS_PER_BATCH = 2**15
# per-bin sums of total S, partial S and q vector counts, and the species
_Sums = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class RDF(NamedTuple):
    """Radial distribution functions of each system.

    Attributes:
        r: Bin centers in Å, shape ``(n_bins,)``
        g: Total g(r), shape ``(n_systems, n_bins)``
        partial: Partial g_ab(r), symmetric in a and b, shape
            ``(n_systems, n_species, n_species, n_bins)``
        species: Atomic numbers indexing the partials, shape ``(n_species,)``
    """

    r: torch.Tensor
    g: torch.Tensor
    partial: torch.Tensor
    species: torch.Tensor


class StructureFactor(NamedTuple):
    """Static structure factors of each system, averaged over shells of |q|.

    Attributes:
        q: Bin centers of |q| in 1/Å, shape ``(n_bins,)``
        s: Total S(q), NaN in bins without q vectors, shape ``(n_systems, n_bins)``
        partial: Ashcroft-Langreth partials S_ab(q), shape
            ``(n_systems, n_species, n_species, n_bins)``
        n_q: Number of q vectors per bin and frame, counting q and -q, shape
            ``(n_systems, n_bins)``
        species: Atomic numbers indexing the partials, shape ``(n_species,)``
    """

    q: torch.Tensor
    s: torch.Tensor
    partial: torch.Tensor
    n_q: torch.Tensor
    species: torch.Tensor


def species_index(
    atomic_numbers: torch.Tensor, species: Sequence[int] | torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sorted species and the index of each atom's species among them.

    Args:
        atomic_numbers: Atomic number of each atom, shape ``(n_atoms,)``
        species: Atomic numbers to index, or None for those in ``atomic_numbers``

    Returns:
        Sorted species ``(n_species,)`` and species indices ``(n_atoms,)``

    Raises:
        ValueError: If an atom's atomic number is not in ``species``
    """
    if species is None:
        return torch.unique(atomic_numbers, return_inverse=True)
    species = torch.as_tensor(species, device=atomic_numbers.device).unique()
    if missing := set(atomic_numbers.unique().tolist()) - set(species.tolist()):
        raise ValueError(f"Atomic numbers {sorted(missing)} are not in {species=}")
    return species, torch.searchsorted(species, atomic_numbers)


def _group_counts(
    state: SimState, species_idx: torch.Tensor, n_species: int
) -> torch.Tensor:
    """Number of atoms of each species in each system, ``(n_systems, n_species)``."""
    counts = torch.bincount(
        state.system_idx * n_species + species_idx,
        minlength=state.n_systems * n_species,
    )
    return counts.reshape(state.n_systems, n_species).to(state.dtype)


def _check_bins(name: str, x_max: float, n_bins: int) -> None:
    """Raise a ValueError unless the range ``x_max`` and ``n_bins`` are positive."""
    if not (x_max > 0 and n_bins > 0):
        raise ValueError(f"{name} and n_bins must be positive, got {x_max} and {n_bins}")


def _bin_centers(x_max: float, n_bins: int, like: torch.Tensor) -> torch.Tensor:
    """Centers of ``n_bins`` equal bins from 0 to ``x_max``."""
    edges = torch.linspace(0, x_max, n_bins + 1, device=like.device, dtype=like.dtype)
    return (edges[1:] + edges[:-1]) / 2


def radial_distribution_function(
    state: SimState,
    *,
    r_max: float,
    n_bins: int,
    species: Sequence[int] | torch.Tensor | None = None,
    neighbor_list_fn: Callable = torchsim_nl,
) -> RDF:
    """Total and partial radial distribution functions of each system.

    Counts ordered pairs (i, j) of atoms of species a and b at distance
    ``r_lo <= r < r_hi``, including pairs of an atom with its own periodic images, in
    bins of width ``r_max / n_bins``, and normalizes by the ideal-gas count:

    ``g_ab(r) = n_ab(r) / (N_a N_b / V * 4/3 pi (r_hi^3 - r_lo^3))``

    The total ``g(r) = sum_ab x_a x_b g_ab(r)`` with atom fractions ``x_a``, as in
    ``ase.geometry.rdf.get_rdf``. Counting periodic images makes ``g`` a property of
    the infinite periodic structure: any supercell of a structure gives the same
    ``g``, and ``r_max`` may exceed half the cell. The price is a finite-size offset
    below the shortest periodic image distance: for uncorrelated atoms, ``g_ab = 1``
    for unlike species but ``g_aa = 1 - 1 / N_a``, which matters for species with few
    atoms (codes that normalize by ``N_a (N_a - 1)``, like LAMMPS, give 1).

    Pairs come from a neighbor list, so memory scales with the number of pairs within
    ``r_max``, ``N rho 4/3 pi r_max^3``, rather than ``N^2``.

    Args:
        state: Fully periodic state with one or more systems
        r_max: Largest distance in Å, the end of the last bin
        n_bins: Number of distance bins
        species: Sorted atomic numbers indexing the partials. Defaults to those in
            the state.
        neighbor_list_fn: Neighbor list with the signature of
            :func:`~torch_sim.neighbors.torchsim_nl`

    Returns:
        RDF: Bin centers, total and partial RDFs of each system

    Raises:
        ValueError: If a system is not periodic along all three axes, an atomic
            number is missing from ``species``, or r_max or n_bins is not positive
    """
    require_full_pbc(state, "radial_distribution_function")
    _check_bins("r_max", r_max, n_bins)
    species, species_idx = species_index(state.atomic_numbers, species)
    n_species, n_systems = len(species), state.n_systems
    row_cell = state.row_vector_cell
    mapping, system_mapping, shifts = neighbor_list_fn(
        positions=state.positions,
        cell=row_cell,
        pbc=state.pbc,
        cutoff=r_max,
        system_idx=state.system_idx,
    )
    cell_shifts = compute_cell_shifts(row_cell, shifts.to(row_cell.dtype), system_mapping)
    pair_vectors = state.positions[mapping[1]] - state.positions[mapping[0]]
    dist = (pair_vectors + cell_shifts).norm(dim=1)
    # the cutoff may have been applied to other but equivalent images
    in_range = dist < r_max
    bins = (dist[in_range] * (n_bins / r_max)).long().clamp_max(n_bins - 1)
    pair_species = species_idx[mapping[:, in_range]]
    key = system_mapping[in_range] * n_species + pair_species[0]
    key = (key * n_species + pair_species[1]) * n_bins + bins
    counts = torch.bincount(key, minlength=n_systems * n_species**2 * n_bins)
    counts = counts.reshape(n_systems, n_species, n_species, n_bins).to(state.dtype)

    edges = torch.linspace(0, r_max, n_bins + 1, device=state.device, dtype=state.dtype)
    shell_volumes = 4 / 3 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    n_per_species = _group_counts(state, species_idx, n_species)
    pair_density = n_per_species[:, :, None] * n_per_species[:, None, :]
    pair_density = pair_density / state.volume[:, None, None]
    n_atoms = n_per_species.sum(dim=1)
    return RDF(
        r=_bin_centers(r_max, n_bins, state.positions),
        g=counts.sum(dim=(1, 2)) / ((n_atoms**2 / state.volume)[:, None] * shell_volumes),
        partial=counts / (pair_density[..., None] * shell_volumes),
        species=species,
    )


def _half_space_grid(m_max: torch.Tensor) -> torch.Tensor:
    """Integer vectors ``|m_i| <= m_max[i]`` whose first nonzero component is > 0."""
    axes = [torch.arange(-int(k), int(k) + 1, device=m_max.device) for k in m_max]
    grid = torch.cartesian_prod(*axes).reshape(-1, 3)
    first_nonzero = grid.gather(1, (grid != 0).long().argmax(dim=1, keepdim=True))
    return grid[first_nonzero.squeeze(1) > 0]


def _structure_factor_sums(
    state: SimState,
    *,
    q_max: float,
    n_bins: int,
    species: Sequence[int] | torch.Tensor | None,
) -> _Sums:
    """Per-bin sums of total and partial S over q vectors, the q counts and species.

    Returns:
        ``(s_sum (n_systems, n_bins), partial_sum (n_systems, S, S, n_bins),
        n_q (n_systems, n_bins), species)``, counting each half-space q vector twice,
        once for q and once for -q.
    """
    require_full_pbc(state, "static_structure_factor")
    _check_bins("q_max", q_max, n_bins)
    species, species_idx = species_index(state.atomic_numbers, species)
    n_species, n_systems = len(species), state.n_systems
    cell = state.cell  # lattice vectors as columns
    # q = 2 pi sum_i m_i b_i with b_i the rows of cell^-1, so q . r = 2 pi m . s for
    # fractional coordinates s, which are wrapped to keep the phases small
    recip = 2 * math.pi * torch.linalg.inv(cell)
    frac = torch.linalg.solve(cell[state.system_idx], state.positions.unsqueeze(-1))
    frac = frac.squeeze(-1).remainder(1)
    # keep vectors with |q| = q_max that rounding puts slightly above it
    q_cut = q_max * (1 + 1e-10)
    # |q . a_i| = 2 pi |m_i| bounds m_i for |q| <= q_max
    m_max = (q_cut * torch.linalg.vector_norm(cell, dim=1) / (2 * math.pi)).floor()
    grid = _half_space_grid(m_max.amax(dim=0).long()).to(state.dtype)

    group = state.system_idx * n_species + species_idx
    n_per_species = _group_counts(state, species_idx, n_species)
    norm = (n_per_species[:, :, None] * n_per_species[:, None, :]).sqrt()[..., None]
    n_atoms = n_per_species.sum(dim=1)[:, None]
    s_sum = frac.new_zeros(n_systems, n_bins + 1)  # extra bin for |q| > q_max
    partial_sum = frac.new_zeros(n_systems, n_species, n_species, n_bins + 1)
    n_q = torch.zeros_like(s_sum)
    chunk = _PHASE_CHUNK_SIZE // max(state.n_atoms, n_systems * n_species**2)
    chunk = max(1, chunk)
    for start in range(0, len(grid), chunk):
        m_vectors = grid[start : start + chunk]
        q_norm = torch.linalg.vector_norm(m_vectors @ recip, dim=-1)  # (n_systems, k)
        in_range = q_norm <= q_cut
        keep = in_range.any(dim=0)  # drop vectors outside every system's sphere
        m_vectors, q_norm, in_range = m_vectors[keep], q_norm[:, keep], in_range[:, keep]
        bins = (q_norm * (n_bins / q_max)).long().clamp_max(n_bins - 1)
        bins = torch.where(in_range, bins, n_bins)
        phase = 2 * math.pi * frac @ m_vectors.T  # (n_atoms, k)
        rho = [
            phase.new_zeros(n_systems * n_species, phase.shape[1])
            .index_add_(0, group, part)
            .reshape(n_systems, n_species, -1)
            for part in (phase.cos(), phase.sin())
        ]
        cross = sum(part[:, :, None] * part[:, None] for part in rho)
        total = sum(part.sum(dim=1) ** 2 for part in rho)
        s_sum.scatter_add_(1, bins, total / n_atoms)
        partial_sum.scatter_add_(3, bins[:, None, None].expand_as(cross), cross / norm)
        n_q.scatter_add_(1, bins, torch.ones_like(q_norm))
    return 2 * s_sum[:, :-1], 2 * partial_sum[..., :-1], 2 * n_q[:, :-1], species


def _structure_factor(
    s_sum: torch.Tensor,
    partial_sum: torch.Tensor,
    n_q: torch.Tensor,
    species: torch.Tensor,
    *,
    q_max: float,
    n_frames: int,
) -> StructureFactor:
    """Average per-bin sums of S over their q vectors."""
    return StructureFactor(
        q=_bin_centers(q_max, s_sum.shape[-1], s_sum),
        s=s_sum / n_q,
        partial=partial_sum / n_q[:, None, None],
        n_q=n_q / n_frames,
        species=species,
    )


def static_structure_factor(
    state: SimState,
    *,
    q_max: float,
    n_bins: int,
    species: Sequence[int] | torch.Tensor | None = None,
) -> StructureFactor:
    """Static structure factor of each system from a direct sum over q vectors.

    Evaluates ``S(q) = |sum_j exp(i q . r_j)|^2 / N`` at every wave vector of the
    periodic cell's reciprocal lattice, ``q = 2 pi (m_1 b_1 + m_2 b_2 + m_3 b_3)``
    with integers ``m_i`` and ``0 < |q| <= q_max``, the only wave vectors a periodic
    simulation cell supports, and averages S over the q vectors in each of ``n_bins``
    shells ``q_lo <= |q| < q_hi`` (the last bin includes ``q_max``). The partials are
    the Ashcroft-Langreth ``S_ab(q) = Re[rho_a(q) rho_b(q)^*] / sqrt(N_a N_b)``, which
    include the self term ``delta_ab`` and satisfy ``S = sum_ab sqrt(x_a x_b) S_ab``.
    Unlike a Fourier transform of ``g(r)``, the direct sum has no truncation error:
    a perfect crystal gives ``S = N`` at its reciprocal lattice vectors and 0 at other
    wave vectors.

    Since ``S(q) = S(-q)``, only the half space whose first nonzero ``m_i`` is
    positive is evaluated, about ``V q_max^3 / (12 pi^2)`` vectors per system. The
    cost is ``n_atoms`` times that, which grows as ``n_atoms^2`` at fixed density, so
    lower ``q_max`` or sample less often for large systems. Memory is bounded by
    processing the q vectors in chunks.

    Args:
        state: Fully periodic state with one or more systems
        q_max: Largest |q| in 1/Å, the end of the last bin
        n_bins: Number of |q| bins
        species: Sorted atomic numbers indexing the partials. Defaults to those in
            the state.

    Returns:
        StructureFactor: Bin centers, total and partial S(q) of each system and the
            number of q vectors per bin

    Raises:
        ValueError: If a system is not periodic along all three axes, an atomic
            number is missing from ``species``, or q_max or n_bins is not positive
    """
    sums = _structure_factor_sums(state, q_max=q_max, n_bins=n_bins, species=species)
    return _structure_factor(*sums, q_max=q_max, n_frames=1)


class RadialDistribution:
    """On-the-fly RDF of each system, averaged over the sampled frames.

    Each call computes :func:`radial_distribution_function` of the state, adds it to
    the running average and returns each system's instantaneous total g(r), which a
    :class:`~torch_sim.trajectory.TrajectoryReporter` writes to every system's file.
    The average weights frames equally, like ``ase.geometry.rdf.get_rdf`` of several
    images. The calculator must see the same systems at every call, so it does not
    work with autobatching (build a property calculator from
    :func:`radial_distribution_function` there), and its average is not restored
    when a run is resumed::

        rdf_calc = RadialDistribution(r_max=8.0, n_bins=200)
        reporter = TrajectoryReporter(
            "md.h5", state_frequency=100, prop_calculators={10: {"rdf": rdf_calc}}
        )
        ts.integrate(..., trajectory_reporter=reporter)
        rdf = rdf_calc.result

    Attributes:
        n_frames: Number of states sampled
    """

    def __init__(
        self,
        *,
        r_max: float,
        n_bins: int,
        species: Sequence[int] | torch.Tensor | None = None,
        neighbor_list_fn: Callable = torchsim_nl,
    ) -> None:
        """Initialize an empty RDF accumulator.

        Args:
            r_max: Largest distance in Å, the end of the last bin
            n_bins: Number of distance bins
            species: Sorted atomic numbers indexing the partials. Defaults to those
                of the first sampled state.
            neighbor_list_fn: Neighbor list with the signature of
                :func:`~torch_sim.neighbors.torchsim_nl`
        """
        self._analyze = functools.partial(
            radial_distribution_function,
            r_max=r_max,
            n_bins=n_bins,
            species=species,
            neighbor_list_fn=neighbor_list_fn,
        )
        self.n_frames = 0
        self._systems: tuple[torch.Tensor, ...] | None = None
        self._sum: RDF | None = None

    def __call__(self, state: SimState, _model: Any = None) -> torch.Tensor:
        """Add the RDF of a state to the average and return its total g(r).

        Args:
            state: Current simulation state, possibly with several systems
            _model: Unused model argument (property calculator interface)

        Returns:
            torch.Tensor: Instantaneous total g(r) of each system,
                shape ``(n_systems, n_bins)``

        Raises:
            ValueError: If the atoms per system or atomic numbers change between calls
        """
        self._systems = check_same_systems(self, self._systems, state)
        rdf = self._analyze(state)
        if self._sum is None:
            g, partial = (x.to(torch.float64, copy=True) for x in (rdf.g, rdf.partial))
            self._sum = rdf._replace(g=g, partial=partial)
        else:
            self._sum.g.add_(rdf.g)
            self._sum.partial.add_(rdf.partial)
        self.n_frames += 1
        return rdf.g

    @property
    def result(self) -> RDF:
        """Total and partial RDFs of each system averaged over the sampled frames.

        Raises:
            ValueError: If no state has been sampled
        """
        if self._sum is None:
            raise ValueError("No states sampled yet")
        g, partial = self._sum.g, self._sum.partial
        return self._sum._replace(g=g / self.n_frames, partial=partial / self.n_frames)


class StaticStructureFactor:
    """On-the-fly static structure factor of each system, averaged over frames.

    Each call computes :func:`static_structure_factor` of the state and returns each
    system's instantaneous total S(q) for a
    :class:`~torch_sim.trajectory.TrajectoryReporter`. The average weights every q
    vector of every frame equally, so frames whose cells, and with them their q
    vectors, differ (e.g. at constant pressure) are averaged per bin by their number
    of q vectors. As for :class:`RadialDistribution`, the systems must not change
    between calls and the average is not restored when a run is resumed::

        sq_calc = StaticStructureFactor(q_max=8.0, n_bins=100)
        reporter = TrajectoryReporter(
            "md.h5", state_frequency=100, prop_calculators={10: {"sq": sq_calc}}
        )
        ts.integrate(..., trajectory_reporter=reporter)
        sq = sq_calc.result

    Attributes:
        n_frames: Number of states sampled
    """

    def __init__(
        self,
        *,
        q_max: float,
        n_bins: int,
        species: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Initialize an empty structure factor accumulator.

        Args:
            q_max: Largest |q| in 1/Å, the end of the last bin
            n_bins: Number of |q| bins
            species: Sorted atomic numbers indexing the partials. Defaults to those
                of the first sampled state.
        """
        self.q_max, self.n_bins, self.species = q_max, n_bins, species
        self.n_frames = 0
        self._systems: tuple[torch.Tensor, ...] | None = None
        self._sums: list[torch.Tensor] = []

    def __call__(self, state: SimState, _model: Any = None) -> torch.Tensor:
        """Add the structure factor of a state to the average, return its total S(q).

        Args:
            state: Current simulation state, possibly with several systems
            _model: Unused model argument (property calculator interface)

        Returns:
            torch.Tensor: Instantaneous total S(q) of each system, NaN in bins
                without q vectors, shape ``(n_systems, n_bins)``

        Raises:
            ValueError: If the atoms per system or atomic numbers change between calls
        """
        self._systems = check_same_systems(self, self._systems, state)
        sums = _structure_factor_sums(
            state, q_max=self.q_max, n_bins=self.n_bins, species=self.species
        )
        if self._sums:
            for total, part in zip(self._sums[:3], sums[:3], strict=True):
                total.add_(part)
        else:
            self._sums = [part.to(torch.float64, copy=True) for part in sums[:3]]
            self._sums.append(sums[3])
        self.n_frames += 1
        return sums[0] / sums[2]

    @property
    def result(self) -> StructureFactor:
        """Total and partial S(q) of each system averaged over the sampled frames.

        Raises:
            ValueError: If no state has been sampled
        """
        if not self._sums:
            raise ValueError("No states sampled yet")
        return _structure_factor(*self._sums, q_max=self.q_max, n_frames=self.n_frames)


def _sum_frames(
    trajectory: TorchSimTrajectory,
    analyze: Callable[[SimState, torch.Tensor], Sequence[torch.Tensor]],
    species: Sequence[int] | torch.Tensor | None,
    frames: tuple[int | None, int | None, int],
    frames_per_batch: int | None,
    device: torch.device | None,
) -> tuple[list[torch.Tensor], torch.Tensor, int]:
    """Sums over the frames ``[start:stop:step]`` of a trajectory of per-frame results.

    Reads and analyzes up to ``frames_per_batch`` frames at a time as the systems of
    one state. ``analyze(states, species)`` returns tensors with one row per frame.

    Returns:
        The sums of the analysis' tensors, each with a leading axis of length 1, the
        species indexing the partials, by default those of all frames, and the
        number of frames
    """
    selected = range(len(trajectory))[slice(*frames)]
    if not selected:
        raise ValueError(f"No frames in [{slice(*frames)}] of {len(trajectory)}")
    atomic_numbers = torch.as_tensor(trajectory.get_array("atomic_numbers"))
    species = atomic_numbers.unique() if species is None else species
    n_atoms = atomic_numbers.shape[-1]
    frames_per_batch = frames_per_batch or max(1, _ATOMS_PER_BATCH // n_atoms)
    sums: list[torch.Tensor] = []
    for first in range(0, len(selected), frames_per_batch):
        batch = selected[first : first + frames_per_batch]
        states = trajectory.get_states(batch.start, batch.stop, batch.step, device=device)
        species = torch.as_tensor(species, device=states.device)
        batch_sums = [part.sum(0, keepdim=True) for part in analyze(states, species)]
        sums = (
            [a + b for a, b in zip(sums, batch_sums, strict=True)] if sums else batch_sums
        )
    return sums, torch.as_tensor(species), len(selected)


def rdf_from_trajectory(
    trajectory: TorchSimTrajectory,
    *,
    r_max: float,
    n_bins: int,
    species: Sequence[int] | torch.Tensor | None = None,
    start: int | None = None,
    stop: int | None = None,
    step: int = 1,
    frames_per_batch: int | None = None,
    neighbor_list_fn: Callable = torchsim_nl,
    device: torch.device | None = None,
) -> RDF:
    """RDF averaged over the frames ``[start:stop:step]`` of a saved trajectory.

    Equals the result of a :class:`RadialDistribution` that sampled the same frames.
    Frames are read and analyzed ``frames_per_batch`` at a time, as the systems of one
    batched state, on CUDA if available.

    Args:
        trajectory: Trajectory of a single system with saved states
        r_max: Largest distance in Å, the end of the last bin
        n_bins: Number of distance bins
        species: Sorted atomic numbers indexing the partials. Defaults to those in
            the trajectory.
        start: First frame
        stop: Frame to stop before
        step: Stride between frames
        frames_per_batch: Frames per batched state, bounding memory. Defaults to
            about 30,000 atoms per state.
        neighbor_list_fn: Neighbor list with the signature of
            :func:`~torch_sim.neighbors.torchsim_nl`
        device: Device of the analysis. Defaults to CUDA if available, else CPU.

    Returns:
        RDF: Average RDF with a leading system axis of length 1
    """

    def analyze(frames: SimState, frame_species: torch.Tensor) -> list[torch.Tensor]:
        rdf = radial_distribution_function(
            frames,
            r_max=r_max,
            n_bins=n_bins,
            species=frame_species,
            neighbor_list_fn=neighbor_list_fn,
        )
        return [rdf.g, rdf.partial]

    (g, partial), species, n_frames = _sum_frames(
        trajectory, analyze, species, (start, stop, step), frames_per_batch, device
    )
    return RDF(
        r=_bin_centers(r_max, n_bins, g),
        g=g / n_frames,
        partial=partial / n_frames,
        species=species.to(g.device),
    )


def structure_factor_from_trajectory(
    trajectory: TorchSimTrajectory,
    *,
    q_max: float,
    n_bins: int,
    species: Sequence[int] | torch.Tensor | None = None,
    start: int | None = None,
    stop: int | None = None,
    step: int = 1,
    frames_per_batch: int | None = None,
    device: torch.device | None = None,
) -> StructureFactor:
    """S(q) averaged over the frames ``[start:stop:step]`` of a saved trajectory.

    Equals the result of a :class:`StaticStructureFactor` that sampled the same
    frames, reading and analyzing ``frames_per_batch`` frames at a time.

    Args:
        trajectory: Trajectory of a single system with saved states
        q_max: Largest |q| in 1/Å, the end of the last bin
        n_bins: Number of |q| bins
        species: Sorted atomic numbers indexing the partials. Defaults to those in
            the trajectory.
        start: First frame
        stop: Frame to stop before
        step: Stride between frames
        frames_per_batch: Frames per batched state, bounding memory. Defaults to
            about 30,000 atoms per state.
        device: Device of the analysis. Defaults to CUDA if available, else CPU.

    Returns:
        StructureFactor: Average S(q) with a leading system axis of length 1
    """

    def analyze(frames: SimState, frame_species: torch.Tensor) -> Sequence[torch.Tensor]:
        return _structure_factor_sums(
            frames, q_max=q_max, n_bins=n_bins, species=frame_species
        )[:3]

    (s_sum, partial_sum, n_q), species, n_frames = _sum_frames(
        trajectory, analyze, species, (start, stop, step), frames_per_batch, device
    )
    return _structure_factor(
        s_sum, partial_sum, n_q, species.to(s_sum.device), q_max=q_max, n_frames=n_frames
    )
