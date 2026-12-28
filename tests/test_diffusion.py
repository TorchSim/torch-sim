"""Tests for mean squared displacements."""

from pathlib import Path

import pytest
import torch

import torch_sim as ts
from tests.conftest import DTYPE
from torch_sim.properties import diffusion
from torch_sim.properties.diffusion import mean_squared_displacement, msd_from_trajectory


# non-symmetric triclinic cell, lattice vectors as columns (SimState convention)
CELL = torch.tensor([[8.0, 1.5, -0.7], [0.0, 7.5, 1.1], [0.0, 0.0, 9.0]], dtype=DTYPE)


@pytest.mark.parametrize(
    ("cell_noise", "pbc"),
    [(0.0, [True] * 3), (0.03, [True] * 3), (0.0, [True, True, False])],
    ids=["fixed_cell", "npt_cell", "slab"],
)
def test_msd_from_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell_noise: float, pbc: list[bool]
) -> None:
    """MSDs of wrapped frames match a direct sum over the origins of unwrapped paths.

    Each step strains the wrapped positions x and the cell by a random A, as a barostat
    does, and moves the atoms by v. The unwrapped path moves by v only, relative to the
    center of mass, whose weights are the masses in the first frame analyzed. The slab has
    no third lattice vector, as ASE builds them, and a fixed atom on a cell face that
    switches between images, so its center of mass moves by diffusion alone.
    """
    monkeypatch.setattr(diffusion, "_ATOM_FRAMES_PER_CHUNK", 200)  # a few atoms
    n_atoms, max_lag = 10, 30
    gen = torch.Generator().manual_seed(0)
    velocities = 0.3 * torch.randn(n_atoms, 3, generator=gen, dtype=DTYPE)
    masses = torch.arange(1, n_atoms + 1, dtype=DTYPE).repeat(80, 1)
    if cell_noise:
        masses[3:] = masses[3:].flip(1)
    if has_fixed_atom := not all(pbc):
        velocities[1] = 0
    cell, wrapped = CELL, torch.rand(n_atoms, 3, generator=gen, dtype=DTYPE) @ CELL.T
    if has_fixed_atom:
        wrapped[1] = 0
    path = [wrapped]
    filename = tmp_path / "msd.h5"
    with ts.TorchSimTrajectory(filename, mode="w", coerce_to_float32=False) as traj:
        for frame in range(80):
            state = ts.SimState(
                positions=wrapped,
                masses=masses[frame],
                cell=(cell * torch.tensor(pbc))[None],
                pbc=pbc,
                atomic_numbers=torch.ones(n_atoms, dtype=torch.int),
            )
            # a final frame off the grid, as ts.integrate writes
            step = 2 * frame - (frame == 79)
            varies = cell_noise > 0
            traj.write_state(state, step, variable_cell=varies, variable_masses=varies)
            noise = cell_noise * torch.randn(3, 3, generator=gen, dtype=DTYPE)
            strain = torch.eye(3, dtype=DTYPE) + noise
            displacement = velocities.clone()
            if frame == 0:
                # Shorter than half the shortest lattice vector, yet more than
                # half a cell along the second fractional coordinate.
                displacement[0] = torch.tensor([-0.5, 3.78, 0.0], dtype=DTYPE)
            moved = wrapped @ strain.T + displacement
            path.append(path[-1] + displacement)
            cell = strain @ cell
            images = torch.linalg.solve(cell, moved.T).floor().T * torch.tensor(pbc)
            wrapped = moved - images @ cell.T
            if has_fixed_atom:
                wrapped[1] = cell[:, 0] * (frame % 2)
    unwrapped = torch.stack(path[:-1])
    assert (unwrapped[-1] - unwrapped[0]).abs().max() > 10  # atoms cross the cell

    with ts.TorchSimTrajectory(filename) as traj:
        with pytest.raises(ValueError, match=r"got intervals of \[1, 2\] steps"):
            msd_from_trajectory(traj)
        with pytest.raises(ValueError, match=r"max_lag must be in \[0, 78\], got 79"):
            msd_from_trajectory(traj, max_lag=79, frames=slice(None, -1))
        # a varying cell is unwrapped frame by frame, so skipping frames changes the path
        for frames in (slice(None, -1), slice(5, -1, 1 if cell_noise else 2)):
            actual = msd_from_trajectory(traj, max_lag=max_lag, frames=frames)
            assert (actual >= 0).all()  # no round-off below zero at zero lag
            selected = unwrapped[frames]
            if not has_fixed_atom:
                weights = masses[frames][0] / masses[0].sum()
                selected = selected - (weights @ selected)[:, None]
            # positions far from the origin lose no accuracy
            far = mean_squared_displacement(selected + 1e4, max_lag)
            torch.testing.assert_close(far, actual, rtol=1e-10, atol=1e-9)
            for lag in range(max_lag + 1):
                steps = selected[lag:] - selected[: len(selected) - lag]
                expected = steps.square().sum(dim=-1).mean(dim=0)
                torch.testing.assert_close(
                    actual[:, lag], expected, rtol=1e-10, atol=1e-9
                )


def test_msd_of_atom_fixed_in_varying_cell(tmp_path: Path) -> None:
    """An atom that stays put while the cell grows keeps the center of mass in place."""
    with ts.TorchSimTrajectory(tmp_path / "msd.h5", mode="w") as traj:
        for step, (length, second) in enumerate([(10, 4), (11, 4.5)]):
            state = ts.SimState(
                positions=torch.tensor([[2, 0, 0], [second, 0, 0]], dtype=DTYPE),
                masses=torch.ones(2, dtype=DTYPE),
                cell=torch.diag(torch.tensor([length, 10, 10], dtype=DTYPE))[None],
                pbc=True,
                atomic_numbers=torch.ones(2, dtype=torch.int),
            )
            traj.write_state(state, step, variable_cell=True)
        msd = msd_from_trajectory(traj)[:, 1]
    # relative to the cell, whose growth would move the atoms by 0.2 and 0.4 Å
    torch.testing.assert_close(msd, msd.new_tensor([0.2**2, 0.1**2]), rtol=1e-5, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS not available"
            ),
        ),
    ],
)
def test_msd_of_long_float32_path(device: str) -> None:
    """Positions as saved in float32 give the MSD to the precision they are saved in,
    also on MPS, which has no float64."""
    gen = torch.Generator().manual_seed(0)
    path = torch.randn(50_000, 2, 3, generator=gen, dtype=DTYPE).cumsum(dim=0).float()
    msd = mean_squared_displacement(path.to(device), max_lag=2)
    for lag in (1, 2):  # 1e-2 off when summed in float32
        steps = path[lag:].double() - path[:-lag].double()
        expected = steps.square().sum(dim=-1).mean(dim=0)
        torch.testing.assert_close(msd[:, lag], expected, rtol=1e-7, atol=0)
