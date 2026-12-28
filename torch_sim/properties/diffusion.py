"""Mean squared displacements.

Diffusion coefficients follow from the Einstein relation ``MSD = 6 D t``, fitted after
the ballistic regime and before lags that average few time origins::

    with ts.TorchSimTrajectory("md.h5") as traj:  # frames every 10 steps of 0.002 ps
        msd = msd_from_trajectory(traj, max_lag=200).mean(dim=0)  # all atoms
    times = 10 * 0.002 * np.arange(201)
    diffusion = np.polyfit(times[50:], msd[50:], 1)[0] / 6  # Å²/ps
"""

import numpy as np
import torch

from torch_sim.properties.correlations import _correlate
from torch_sim.trajectory import TorchSimTrajectory
from torch_sim.transforms import unwrap_positions


_ATOM_FRAMES_PER_CHUNK = 2**18  # unwrapping takes a few hundred bytes for each


def mean_squared_displacement(
    positions: torch.Tensor, max_lag: int | None = None
) -> torch.Tensor:
    """Mean squared displacement of each atom, averaged over all time origins.

    ``MSD(m) = sum_t |r(t + m) - r(t)|^2 / (T - m)``, computed with FFTs.

    Args:
        positions: Positions in equally spaced frames, shape ``(n_frames, n_atoms, 3)``,
            unwrapped with :func:`~torch_sim.transforms.unwrap_positions`. Subtract the
            center of mass if the system drifts as a whole, as under Langevin dynamics.
        max_lag: Largest lag in frames. Defaults to all.

    Returns:
        torch.Tensor: MSDs in Å² in float64, shape ``(n_atoms, max_lag + 1)``, on the
            CPU for positions on MPS, which has no float64. Average the rows of a species
            or system for its MSD.
    """
    n_frames = len(positions)
    max_lag = n_frames - 1 if max_lag is None else max_lag
    if not 0 <= max_lag < n_frames:
        raise ValueError(f"max_lag must be in [0, {n_frames - 1}], got {max_lag}")
    # centering and float64 keep the sum of squares and the autocorrelation, which grow
    # with the length of the trajectory, from canceling
    if positions.device.type == "mps":
        positions = positions.cpu()
    positions = positions.to(torch.float64)
    centered = positions - positions.mean(dim=0)
    squared = centered.square().sum(dim=-1).cumsum(dim=0)
    squared = torch.cat([torch.zeros_like(squared[:1]), squared])
    lags = torch.arange(max_lag + 1, device=positions.device)
    n_origins = n_frames - lags
    squares = squared[-1] - squared[lags] + squared[n_origins]
    autocorrelation = _correlate(centered).sum(dim=-1)[: max_lag + 1]
    # round-off can leave the zero lag slightly negative
    return (squares / n_origins[:, None] - 2 * autocorrelation).clamp(min=0).T


def msd_from_trajectory(
    trajectory: TorchSimTrajectory,
    *,
    max_lag: int | None = None,
    frames: slice = slice(None),
) -> torch.Tensor:
    """Mean squared displacement of each atom in a saved trajectory, in float64.

    Positions are unwrapped along periodic axes, so atoms must move less than half the
    cell between frames. For larger steps in a fixed cell, pass the saved positions to
    :func:`mean_squared_displacement`, as TorchSim's integrators never wrap them.

    MSDs are relative to the center of mass, whose drift under Langevin dynamics is not
    diffusion, unless atoms are held fixed.

    Args:
        trajectory: Trajectory of one system
        max_lag: Largest lag in frames. Defaults to all.
        frames: Frames to analyze, e.g. ``slice(100, None)`` to skip equilibration

    Returns:
        torch.Tensor: MSDs in Å², shape ``(n_atoms, max_lag + 1)``
    """
    intervals = np.unique(np.diff(trajectory.get_steps("positions")[frames]))
    if len(intervals) > 1:
        raise ValueError(
            f"Frames must be equally spaced, got intervals of {intervals.tolist()} steps."
            " If the run's last step was saved off the grid, leave it out with "
            "frames=slice(None, -1)."
        )
    positions = torch.as_tensor(trajectory.get_array("positions")[frames])
    cells = trajectory.get_array("cell")  # stored once if constant
    cells = torch.as_tensor(cells[frames] if len(cells) > 1 else cells)
    cells = cells[:, None].double()
    pbc = torch.as_tensor(trajectory.get_array("pbc")).reshape(1, 3)
    chunk_size = _ATOM_FRAMES_PER_CHUNK // (len(positions) + 1) + 1
    parts = positions.split(chunk_size, dim=1)

    def unwrap(part: torch.Tensor) -> torch.Tensor:
        system_idx = torch.zeros(part.shape[1], dtype=torch.long)
        return unwrap_positions(part.double(), cells, system_idx, pbc=pbc)

    masses = trajectory.get_array("masses")
    # Per-frame weights would shift all atoms when a mass changes and none moves
    masses = torch.as_tensor(masses[frames][0] if len(masses) > 1 else masses[0]).double()
    center = torch.zeros(len(positions), 1, 3, dtype=torch.float64)
    weights = (masses / masses.sum()).split(chunk_size)
    for weight, part in zip(weights, parts, strict=True):
        path = unwrap(part)
        # an atom is fixed, or fixed relative to a varying cell
        moved = [(xyz - xyz[:1]).abs().amax(dim=(0, 2)) for xyz in (part, path)]
        if (torch.cat(moved) < 1e-4).any():
            center.zero_()
            break
        center += (weight @ path)[:, None]
    return torch.cat(
        [mean_squared_displacement(unwrap(part) - center, max_lag) for part in parts]
    )
