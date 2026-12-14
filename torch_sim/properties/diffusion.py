"""Mean squared displacements and diffusion coefficients.

:class:`MeanSquaredDisplacement` accumulates the MSD of each system of a batched
state during a simulation, as a property calculator of a
:class:`~torch_sim.trajectory.TrajectoryReporter`. :func:`mean_squared_displacement`
computes it from position arrays and :func:`msd_from_trajectory` from a saved
trajectory. All average over every time origin and unwrap positions across periodic
boundaries with :func:`~torch_sim.transforms.unwrap_positions`, which is unbiased for
variable cells. :func:`diffusion_coefficient` fits the Einstein relation to the
result. Displacements are computed in float64 whatever the input dtype.

References:
    .. [1] D. Frenkel and B. Smit, "Understanding molecular simulation: From
       algorithms to applications", 2nd ed., Academic Press, 2002, section 4.4.
    .. [2] V. Calandrini et al., "nMoldyn - Interfacing spectroscopic experiments,
       molecular dynamics simulations and models for time correlation functions",
       École thématique de la Société Française de la Neutronique 12, 201 (2011).
"""

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import torch

from torch_sim.properties.correlations import (
    CircularBuffer,
    _correlate,
    check_same_systems,
)
from torch_sim.properties.structure import species_index
from torch_sim.state import SimState
from torch_sim.trajectory import TorchSimTrajectory
from torch_sim.transforms import unwrap_positions


# atom-frames analyzed at once: unwrapping and the FFT take a few hundred bytes each
_ATOM_FRAMES_PER_BATCH = 2**18


class MSD(NamedTuple):
    """Mean squared displacements of each system by lag, in Å².

    Attributes:
        msd: Mean over all atoms of each system, shape ``(n_systems, n_lags)``
        partial: Mean over the atoms of each species, shape
            ``(n_systems, n_species, n_lags)``, NaN for species a system lacks
        species: Atomic numbers indexing the partials, shape ``(n_species,)``
        sample_interval: Simulation steps between consecutive lags if read from a
            trajectory, else None
    """

    msd: torch.Tensor
    partial: torch.Tensor
    species: torch.Tensor
    sample_interval: int | None = None


class _SpeciesMean:
    """Means of per-atom rows over the atoms of each system and species."""

    def __init__(
        self,
        system_idx: torch.Tensor,
        atomic_numbers: torch.Tensor,
        n_systems: int,
        species: Sequence[int] | torch.Tensor | None,
    ) -> None:
        self.species, species_idx = species_index(atomic_numbers, species)
        self.n_systems = n_systems
        self.group = system_idx * len(self.species) + species_idx
        self.n_groups = n_systems * len(self.species)

    def sums(self, per_atom: torch.Tensor, atoms: slice = slice(None)) -> torch.Tensor:
        """Sum rows ``(n_atoms, n_lags)`` of the atoms in ``atoms`` per group."""
        sums = per_atom.new_zeros(self.n_groups, per_atom.shape[1])
        return sums.index_add_(0, self.group[atoms], per_atom)

    def __call__(self, sums: torch.Tensor) -> MSD:
        """Turn per-group sums ``(n_groups, n_lags)`` into per-system means."""
        counts = torch.bincount(self.group, minlength=self.n_groups).to(sums.dtype)
        sums = sums.reshape(self.n_systems, len(self.species), -1)
        counts = counts.reshape(self.n_systems, -1)
        return MSD(
            msd=sums.sum(dim=1) / counts.sum(dim=1, keepdim=True),
            partial=sums / counts[..., None],
            species=self.species,
        )


def _msd_sums(unwrapped: torch.Tensor, max_lag: int) -> torch.Tensor:
    """Per-atom MSD ``(n_atoms, max_lag + 1)`` of float64 paths ``(T, n_atoms, 3)``.

    ``MSD(m) = [sum_{t < T-m} |r(t+m)|^2 + |r(t)|^2] / (T - m) - 2 C(m)`` with the
    autocorrelation C from FFTs [2]_. Each path is centered first, so the two terms
    do not cancel large squared positions.
    """
    n_frames = len(unwrapped)
    centered = unwrapped - unwrapped.mean(dim=0)
    squared = centered.square().sum(dim=-1)  # (T, n_atoms)
    cumulative = torch.cat([squared.new_zeros(1, squared.shape[1]), squared.cumsum(0)])
    lags = torch.arange(max_lag + 1, device=unwrapped.device)
    squared_sums = cumulative[-1] - cumulative[lags] + cumulative[n_frames - lags]
    n_origins = (n_frames - lags).to(squared.dtype)[:, None]
    autocorrelation = _correlate(centered).sum(dim=-1)[: max_lag + 1]
    return (squared_sums / n_origins - 2 * autocorrelation).T


def mean_squared_displacement(
    positions: torch.Tensor,
    cells: torch.Tensor,
    system_idx: torch.Tensor,
    atomic_numbers: torch.Tensor,
    pbc: torch.Tensor,
    *,
    max_lag: int | None = None,
    species: Sequence[int] | torch.Tensor | None = None,
    atoms_per_batch: int | None = None,
) -> MSD:
    """MSD of each system from equally spaced frames, averaged over all time origins.

    ``MSD(m) = 1 / (T - m) sum_t |r(t + m) - r(t)|^2``, averaged over the atoms of
    each system and species, for every lag at once in ``O(T log T)`` [2]_. Positions
    are unwrapped with :func:`~torch_sim.transforms.unwrap_positions` first, so they
    may be wrapped, but must move less than half the cell's width between frames.
    Atoms are analyzed in batches, which bounds the memory beyond the positions.

    Args:
        positions: Positions of all systems, frames first, shape
            ``(n_frames, n_atoms, 3)``
        cells: Cells with lattice vectors as columns, constant
            ``(n_systems, 3, 3)`` or per frame ``(n_frames, n_systems, 3, 3)``
        system_idx: System of each atom, shape ``(n_atoms,)``
        atomic_numbers: Atomic number of each atom, shape ``(n_atoms,)``
        pbc: Periodic axes of each system, shape ``(n_systems, 3)``
        max_lag: Largest lag in frames. Defaults to the number of frames minus one.
            Lags close to the number of frames average few origins and are noisy.
        species: Sorted atomic numbers indexing the partials. Defaults to those in
            ``atomic_numbers``.
        atoms_per_batch: Atoms analyzed at once. Defaults to about 250,000
            atom-frames per batch, which take about 100 MB.

    Returns:
        MSD: MSDs of each system for lags ``0..max_lag``

    Raises:
        ValueError: If max_lag or atoms_per_batch is out of range
    """
    n_frames = len(positions)
    max_lag = n_frames - 1 if max_lag is None else max_lag
    if not 0 <= max_lag < n_frames:
        raise ValueError(f"max_lag must be in [0, {n_frames - 1}], got {max_lag}")
    means = _SpeciesMean(system_idx, atomic_numbers, len(pbc), species)
    cells = cells.double()
    if atoms_per_batch is not None and atoms_per_batch < 1:
        raise ValueError(f"atoms_per_batch must be >= 1, got {atoms_per_batch}")
    batch = atoms_per_batch or max(1, _ATOM_FRAMES_PER_BATCH // n_frames)
    sums = cells.new_zeros(means.n_groups, max_lag + 1)
    for first in range(0, len(system_idx), batch):
        atoms = slice(first, first + batch)
        path = positions[:, atoms].double()
        unwrapped = unwrap_positions(path, cells, system_idx[atoms], pbc=pbc)
        sums += means.sums(_msd_sums(unwrapped, max_lag), atoms)
    return means(sums)


def msd_from_trajectory(
    trajectory: TorchSimTrajectory,
    *,
    max_lag: int | None = None,
    species: Sequence[int] | torch.Tensor | None = None,
    start: int | None = None,
    stop: int | None = None,
    step: int = 1,
    atoms_per_batch: int | None = None,
    device: torch.device | None = None,
) -> MSD:
    """MSD of the system in a saved trajectory over the frames ``[start:stop:step]``.

    Reads positions and cells and computes the MSD with
    :func:`mean_squared_displacement`, holding the positions in memory.

    Args:
        trajectory: Trajectory of a single system with saved states
        max_lag: Largest lag in frames, as in :func:`mean_squared_displacement`
        species: Sorted atomic numbers indexing the partials. Defaults to those of
            the system.
        start: First frame
        stop: Frame to stop before
        step: Stride between frames
        atoms_per_batch: Atoms analyzed at once, as in
            :func:`mean_squared_displacement`
        device: Device of the analysis. Defaults to CUDA if available, else CPU.

    Returns:
        MSD: MSDs with a leading system axis of length 1 and the number of steps
            between frames as ``sample_interval``

    Raises:
        ValueError: If the selected frames are not equally spaced in steps, as when
            ``ts.integrate`` writes a final state off the reporting grid, if max_lag
            is out of range or step is not positive
    """
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    frames = range(len(trajectory))[start:stop:step]
    steps = trajectory.get_steps("positions")[start:stop:step]
    intervals = np.diff(steps)
    if uneven := np.flatnonzero(intervals != intervals[:1]).tolist():
        raise ValueError(
            f"Frames must be equally spaced in steps, but the frames at steps "
            f"{steps[1:][uneven].tolist()} follow intervals other than "
            f"{intervals[0]}. Select equally spaced frames with start, stop and step."
        )
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame_slice = (frames.start, frames.stop, frames.step)

    def read(name: str, *frame_slice: int) -> torch.Tensor:
        return torch.tensor(trajectory.get_array(name, *frame_slice), device=device)

    cells = read("cell")  # stored once for a fixed cell
    cells = cells[slice(*frame_slice), None] if len(cells) > 1 else cells
    atomic_numbers = read("atomic_numbers")[0]
    msd = mean_squared_displacement(
        read("positions", *frame_slice),
        cells,
        torch.zeros_like(atomic_numbers, dtype=torch.long),
        atomic_numbers,
        read("pbc").reshape(1, 3),
        max_lag=max_lag,
        species=species,
        atoms_per_batch=atoms_per_batch,
    )
    interval = int(intervals[0]) if len(intervals) else None
    return msd._replace(sample_interval=interval)


class MeanSquaredDisplacement:
    """On-the-fly MSD of each system, averaged over all time origins up to max_lag.

    Each call samples a state and adds ``|r(t) - r(t - m)|^2`` for every lag ``m`` up
    to ``max_lag`` to running sums, using every earlier sample within ``max_lag`` as a
    time origin. The result equals :func:`mean_squared_displacement` of the same
    samples. Positions are unwrapped between samples as in
    :func:`~torch_sim.transforms.unwrap_positions`, so atoms must move less than half
    the cell's width between samples. Costs ``max_lag * n_atoms`` operations and
    ``(max_lag + 1) * n_atoms * 3`` float64 numbers of memory per sample.

    Samples must be equally spaced, so a
    :class:`~torch_sim.trajectory.TrajectoryReporter` skips the calculator in forced
    reports off its reporting grid, such as the final state of ``ts.integrate`` when
    ``n_steps`` is not a multiple of the reporting frequency. The calculator must see
    the same systems at every call, so it does not work with autobatching, and its
    sums are not restored when a run is resumed::

        msd_calc = MeanSquaredDisplacement(max_lag=200)
        reporter = TrajectoryReporter(
            "md.h5", state_frequency=100, prop_calculators={10: {"msd": msd_calc}}
        )
        ts.integrate(..., n_steps=10_000, timestep=0.002, trajectory_reporter=reporter)
        D = diffusion_coefficient(msd_calc.result.partial, 10 * 0.002, fit_start=50)

    Attributes:
        max_lag: Largest lag in samples
        n_frames: Number of states sampled
    """

    sample_off_grid = False  # read by TrajectoryReporter

    def __init__(
        self, *, max_lag: int, species: Sequence[int] | torch.Tensor | None = None
    ) -> None:
        """Initialize an empty MSD accumulator.

        Args:
            max_lag: Largest lag in samples
            species: Sorted atomic numbers indexing the partials. Defaults to those
                of the first sampled state.
        """
        if max_lag < 0:
            raise ValueError(f"max_lag must be non-negative, got {max_lag}")
        self.max_lag = max_lag
        self.species = species
        self.n_frames = 0
        self._buffer = CircularBuffer(max_lag + 1)
        self._systems: tuple[torch.Tensor, ...] | None = None
        self._means: _SpeciesMean | None = None
        self._previous: tuple[torch.Tensor, torch.Tensor] | None = None
        self._unwrapped = torch.empty(0)
        self._origin = torch.empty(0)
        self._sums = torch.empty(0)  # (n_systems * n_species, max_lag + 1)

    def __call__(self, state: SimState, _model: Any = None) -> torch.Tensor:
        """Sample a state and add its displacements from every buffered origin.

        Args:
            state: Current simulation state, possibly with several systems
            _model: Unused model argument (property calculator interface)

        Returns:
            torch.Tensor: MSD of each system since the first sample, shape
                ``(n_systems,)``

        Raises:
            ValueError: If the atoms per system or atomic numbers change between calls
        """
        self._systems = check_same_systems(self, self._systems, state)
        # copies, so that in-place updates of the state do not change the samples
        current = (
            state.positions.to(torch.float64, copy=True),
            state.cell.to(torch.float64, copy=True),
        )
        if self._means is None or self._previous is None:  # the first sample
            self._means = _SpeciesMean(
                state.system_idx, state.atomic_numbers, state.n_systems, self.species
            )
            self._unwrapped = self._origin = current[0]
            self._sums = self._origin.new_zeros(self._means.n_groups, self.max_lag + 1)
        else:
            positions, cells = map(torch.stack, zip(self._previous, current, strict=True))
            path = unwrap_positions(positions, cells, state.system_idx, pbc=state.pbc)
            self._unwrapped = self._unwrapped + path[1] - path[0]
        self._previous = current

        self._buffer.append(self._unwrapped)
        filled = self._buffer.buffer[: self._buffer.count]  # ty: ignore[not-subscriptable]
        head = self._buffer.head
        chunk = max(1, _ATOM_FRAMES_PER_BATCH // state.n_atoms)  # bounds temporaries
        for first in range(0, len(filled), chunk):
            origins = filled[first : first + chunk]
            slots = torch.arange(first, first + len(origins), device=state.device)
            squared = (self._unwrapped - origins).square().sum(dim=-1)
            lags = (head - 1 - slots) % (self.max_lag + 1)
            self._sums.index_add_(1, lags, self._means.sums(squared.T))
        self.n_frames += 1

        squared = (self._unwrapped - self._origin).square().sum(dim=-1)
        return self._means(self._means.sums(squared[:, None])).msd[:, 0]

    @property
    def result(self) -> MSD:
        """MSD of each system for lags ``0..max_lag``, NaN for lags not yet sampled.

        Raises:
            ValueError: If no state has been sampled
        """
        if self._means is None:
            raise ValueError("No states sampled yet")
        lags = torch.arange(self.max_lag + 1, device=self._sums.device)
        return self._means(self._sums / (self.n_frames - lags).clamp(min=0))


def diffusion_coefficient(
    msd: torch.Tensor,
    lag_time: float,
    *,
    fit_start: int,
    fit_stop: int | None = None,
) -> torch.Tensor:
    """Self-diffusion coefficient from the Einstein relation ``MSD(t) ~ 6 D t``.

    Fits a line with intercept to ``msd[..., fit_start:fit_stop]`` against time by
    least squares and returns a sixth of its slope. Start the fit after the ballistic
    regime and stop it before lags that average few time origins.

    Args:
        msd: MSD in Å² with lags along the last axis, e.g. ``MSD.msd`` or
            ``MSD.partial``
        lag_time: Time between consecutive lags in ps: the sampling frequency in
            steps times the timestep in ps as passed to ``ts.integrate`` (for a
            timestep ``dt`` in internal units, ``frequency * dt / MetalUnits.time``).
            Trajectory files store steps but not the timestep.
        fit_start: First lag of the fit
        fit_stop: Lag to stop the fit before. Defaults to the last lag.

    Returns:
        torch.Tensor: Diffusion coefficients in Å²/ps (1 Å²/ps = 1e-8 m²/s), one per
            row of ``msd``

    Raises:
        ValueError: If the fit range holds fewer than two lags
    """
    lags = torch.arange(msd.shape[-1], device=msd.device)[fit_start:fit_stop]
    if len(lags) < 2:
        raise ValueError(
            f"Fit range [{fit_start}:{fit_stop}] of {msd.shape[-1]} lags must hold "
            "at least two lags"
        )
    times = lags.to(msd.dtype) * lag_time
    times_centered = times - times.mean()
    slope = (msd[..., lags] * times_centered).sum(dim=-1)
    return slope / times_centered.square().sum() / 6
