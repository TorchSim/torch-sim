"""Tests for mean squared displacements and diffusion coefficients."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.properties.diffusion import (
    MeanSquaredDisplacement,
    diffusion_coefficient,
    mean_squared_displacement,
    msd_from_trajectory,
)


# non-symmetric triclinic cell, lattice vectors as columns (SimState convention)
CELL = torch.tensor(
    [[8.0, 1.5, -0.7], [0.0, 7.5, 1.1], [0.0, 0.0, 9.0]], device=DEVICE, dtype=DTYPE
)
PBC = torch.ones(1, 3, dtype=torch.bool, device=DEVICE)


def wrap(positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Wrap positions (..., 3) into column-vector cells (..., 3, 3)."""
    frac = torch.linalg.solve(cell, positions.unsqueeze(-1)).squeeze(-1)
    return (cell @ frac.remainder(1).unsqueeze(-1)).squeeze(-1)


def brute_force_msd(unwrapped: torch.Tensor, max_lag: int) -> torch.Tensor:
    """Per-atom MSD (n_atoms, max_lag + 1) of paths (T, n_atoms, 3), all origins."""
    n_frames = len(unwrapped)
    return torch.stack(
        [
            (unwrapped[lag:] - unwrapped[: n_frames - lag]).square().sum(-1).mean(0)
            for lag in range(max_lag + 1)
        ],
        dim=1,
    )


def state_of(
    positions: torch.Tensor, cell: torch.Tensor, numbers: torch.Tensor
) -> ts.SimState:
    """Single-system state at ``positions`` in column-vector ``cell``."""
    return ts.SimState(
        positions=positions,
        masses=torch.ones(len(numbers), device=DEVICE, dtype=DTYPE),
        cell=cell[None],
        pbc=True,
        atomic_numbers=numbers,
    )


@pytest.mark.parametrize("cell_noise", [0.0, 0.03], ids=["fixed_cell", "npt_cell"])
def test_msd_of_wrapped_paths(cell_noise: float) -> None:
    """On-the-fly and post hoc MSDs match brute force on wrapped, unwrapped paths.

    Frames follow x(t + 1) = wrap(A_t x(t) + v dt) in a cell h(t + 1) = A_t h(t) with
    a random triclinic strain A_t, as a barostat scales positions with the cell. The
    unbiased unwrapped path moves by (A_t - I) x(t) + v dt in each step.
    """
    n_frames, n_atoms, dt, max_lag = 80, 10, 0.3, 30
    gen = torch.Generator().manual_seed(0)
    velocities = torch.randn(n_atoms, 3, generator=gen, dtype=DTYPE)
    wrapped = [torch.rand(n_atoms, 3, generator=gen, dtype=DTYPE) @ CELL.T]
    unwrapped, cells = [wrapped[0]], [CELL]
    for _ in range(n_frames - 1):
        strain = torch.eye(3, dtype=DTYPE)
        strain = strain + cell_noise * torch.randn(3, 3, generator=gen, dtype=DTYPE)
        cells.append(strain @ cells[-1])
        moved = wrapped[-1] @ strain.T + velocities * dt
        unwrapped.append(unwrapped[-1] + moved - wrapped[-1])
        wrapped.append(wrap(moved, cells[-1]))
    wrapped, unwrapped, cells = map(torch.stack, (wrapped, unwrapped, cells))
    assert (wrapped - unwrapped).abs().max() > 10  # atoms cross the cell
    expected = brute_force_msd(unwrapped, max_lag)
    if not cell_noise:  # fixed cell: exactly ballistic
        lags = torch.arange(max_lag + 1, dtype=DTYPE)
        exact = (velocities**2).sum(-1)[:, None] * (lags * dt) ** 2
        torch.testing.assert_close(expected, exact, rtol=1e-12, atol=1e-10)

    numbers = torch.tensor([1, 8] * (n_atoms // 2), device=DEVICE)
    post_hoc = mean_squared_displacement(
        wrapped,
        cells[:, None],
        torch.zeros(n_atoms, dtype=torch.long),
        numbers,
        PBC,
        max_lag=max_lag,
    )
    calc = MeanSquaredDisplacement(max_lag=max_lag)
    for positions, cell in zip(wrapped, cells, strict=True):
        since_start = calc(state_of(positions, cell, numbers))
    for result in (post_hoc, calc.result):
        assert result.species.tolist() == [1, 8]
        torch.testing.assert_close(result.msd[0], expected.mean(0), rtol=1e-10, atol=1e-9)
        for idx, number in enumerate((1, 8)):
            torch.testing.assert_close(
                result.partial[0, idx],
                expected[numbers == number].mean(0),
                rtol=1e-10,
                atol=1e-9,
            )
    torch.testing.assert_close(
        since_start,
        (unwrapped[-1] - unwrapped[0]).square().sum(-1).mean(0, keepdim=True),
        rtol=1e-10,
        atol=1e-9,
    )


def test_random_walk_diffusion_coefficient() -> None:
    """A Gaussian random walk has MSD = 3 sigma^2 lag and D = sigma^2 / (2 dt)."""
    n_frames, n_atoms, sigma, dt = 2000, 200, 0.1, 0.01
    gen = torch.Generator().manual_seed(1)
    steps = sigma * torch.randn(n_frames - 1, n_atoms, 3, generator=gen, dtype=DTYPE)
    unwrapped = torch.cat([torch.zeros(1, n_atoms, 3, dtype=DTYPE), steps.cumsum(0)])
    unwrapped = unwrapped + torch.rand(n_atoms, 3, generator=gen, dtype=DTYPE) @ CELL.T
    msd = mean_squared_displacement(
        wrap(unwrapped, CELL).float(),  # float32 input, analyzed in float64
        CELL[None],
        torch.zeros(n_atoms, dtype=torch.long),
        torch.full((n_atoms,), 18),
        PBC,
        max_lag=100,
    )
    assert msd.msd.dtype == torch.float64
    lags = torch.arange(101, dtype=DTYPE)
    # 200 atoms x 3 axes x ~2000 origins: relative noise ~1% at lag 100
    torch.testing.assert_close(msd.msd[0, 1:], 3 * sigma**2 * lags[1:], rtol=0.03, atol=0)
    diffusion = diffusion_coefficient(msd.msd, dt, fit_start=10)
    torch.testing.assert_close(
        diffusion, torch.tensor([sigma**2 / (2 * dt)], dtype=DTYPE), rtol=0.03, atol=0
    )


def test_batched_equals_single_systems() -> None:
    """MSDs of two different systems in one batch equal those of each alone."""
    n_frames, max_lag = 40, 14
    gen = torch.Generator().manual_seed(2)
    numbers = [torch.tensor([1, 8, 8, 1, 8, 8]), torch.tensor([8, 26, 26] * 3)]
    cells = [CELL, CELL.flip(0, 1).T * 1.3]  # different shapes and sizes
    paths = [
        (torch.randn(n_frames, len(nums), 3, generator=gen, dtype=DTYPE) * 0.3).cumsum(0)
        for nums in numbers
    ]
    states = [
        ts.concatenate_states(
            [
                state_of(wrap(path[idx], cell), cell, nums)
                for path, cell, nums in zip(paths, cells, numbers, strict=True)
            ]
        )
        for idx in range(n_frames)
    ]
    batched_calc = MeanSquaredDisplacement(max_lag=max_lag)
    for state in states:
        batched_calc(state)
    post_hoc = mean_squared_displacement(
        torch.stack([state.positions for state in states]),
        states[0].cell,
        states[0].system_idx,
        states[0].atomic_numbers,
        states[0].pbc,
        max_lag=max_lag,
    )
    for batched in (batched_calc.result, post_hoc):
        assert batched.species.tolist() == [1, 8, 26]
        for idx in range(2):
            single = mean_squared_displacement(
                wrap(paths[idx], cells[idx]),
                cells[idx][None],
                torch.zeros(len(numbers[idx]), dtype=torch.long),
                numbers[idx],
                PBC,
                max_lag=max_lag,
            )
            torch.testing.assert_close(
                batched.msd[idx], single.msd[0], rtol=1e-10, atol=1e-12
            )
            present = torch.isin(batched.species, single.species)
            torch.testing.assert_close(
                batched.partial[idx, present], single.partial[0], rtol=1e-10, atol=1e-12
            )
            assert torch.isnan(batched.partial[idx, ~present]).all()
    with pytest.raises(ValueError, match="must see the same systems"):
        batched_calc(states[0][0])


def test_unsampled_lags_are_nan() -> None:
    """Lags beyond the samples so far are NaN; in-place state updates are sampled."""
    calc = MeanSquaredDisplacement(max_lag=9)
    state = state_of(torch.rand(4, 3, dtype=DTYPE), CELL, torch.full((4,), 18))
    for idx in range(4):
        since_start = calc(state)
        torch.testing.assert_close(since_start, torch.tensor([3.0 * idx**2], dtype=DTYPE))
        state.positions += 1.0  # moves each atom by sqrt(3) per sample
    assert calc.n_frames == 4
    lags = torch.arange(4, dtype=DTYPE)
    torch.testing.assert_close(calc.result.msd[0, :4], 3 * lags**2, rtol=1e-12, atol=0)
    assert torch.isnan(calc.result.msd[0, 4:]).all()
    with pytest.raises(ValueError, match="No states sampled"):
        _ = MeanSquaredDisplacement(max_lag=3).result


def test_diffusion_coefficient_of_line() -> None:
    """An exactly linear MSD returns a sixth of its slope for every row."""
    lag_time = 0.05
    times = lag_time * torch.arange(20, dtype=DTYPE)
    msd = torch.stack([6 * 0.7 * times + 0.3, 6 * 2.0 * times])
    torch.testing.assert_close(
        diffusion_coefficient(msd, lag_time, fit_start=2, fit_stop=15),
        torch.tensor([0.7, 2.0], dtype=DTYPE),
        rtol=1e-12,
        atol=0,
    )
    with pytest.raises(ValueError, match="at least two lags"):
        diffusion_coefficient(msd, lag_time, fit_start=19)


def test_msd_from_trajectory(tmp_path: Path) -> None:
    """msd_from_trajectory matches the array analysis of the selected frames and cells."""
    numbers = torch.tensor([1, 1, 8, 8, 8])
    gen = torch.Generator().manual_seed(3)
    path = (torch.randn(12, 5, 3, generator=gen, dtype=DTYPE) * 0.6).cumsum(0)
    # a triclinic strain that grows from frame to frame, as at constant pressure
    strains = torch.eye(3, dtype=DTYPE) + 0.02 * torch.randn(12, 3, 3, generator=gen)
    cells = torch.stack([CELL] * 12)
    for idx in range(1, 12):
        cells[idx] = strains[idx] @ cells[idx - 1]
    wrapped = wrap(path, cells[:, None])
    assert (wrapped - path).abs().max() > 5  # atoms cross the cell
    steps = [*range(0, 22, 2), 23]  # a final frame off the grid, as ts.integrate writes
    filename = tmp_path / "msd.h5"
    with ts.TorchSimTrajectory(filename, mode="w", coerce_to_float32=False) as traj:
        for positions, cell, step in zip(wrapped, cells, steps, strict=True):
            traj.write_state(state_of(positions, cell, numbers), step)

    with ts.TorchSimTrajectory(filename) as traj:
        uneven = r"the frames at steps \[23\] follow intervals other than 2"
        with pytest.raises(ValueError, match=uneven):
            msd_from_trajectory(traj, max_lag=6)
        for frames, max_lag, interval in (
            (slice(None, -1), 6, 2),
            (slice(1, -1, 2), 3, 4),
        ):
            expected = mean_squared_displacement(
                wrapped[frames],
                cells[frames, None],
                torch.zeros(5, dtype=torch.long),
                numbers,
                PBC,
                max_lag=max_lag,
            )
            np.testing.assert_array_equal(expected.species, [1, 8])
            selection: dict[str, Any] = {
                "start": frames.start,
                "stop": frames.stop,
                "step": frames.step or 1,
            }
            for atoms_per_batch in (None, 2):
                result = msd_from_trajectory(
                    traj,
                    max_lag=max_lag,
                    atoms_per_batch=atoms_per_batch,
                    device=DEVICE,
                    **selection,
                )
                assert result.sample_interval == interval
                for actual, reference in zip(result[:2], expected[:2], strict=True):
                    torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
        with pytest.raises(ValueError, match="max_lag must be in"):
            msd_from_trajectory(traj, max_lag=11, stop=-1)
        with pytest.raises(ValueError, match="step must be >= 1"):
            msd_from_trajectory(traj, max_lag=2, step=-1)
        for atoms_per_batch in (0, -2):
            with pytest.raises(ValueError, match="atoms_per_batch must be >= 1"):
                msd_from_trajectory(
                    traj, max_lag=2, stop=-1, atoms_per_batch=atoms_per_batch
                )
