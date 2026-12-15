"""Tests for radial distribution functions and static structure factors."""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ase
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.geometry.rdf import get_rdf
from packaging.version import Version

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.properties import structure
from torch_sim.properties.diffusion import MeanSquaredDisplacement, msd_from_trajectory
from torch_sim.properties.structure import (
    RadialDistribution,
    StaticStructureFactor,
    radial_distribution_function,
    rdf_from_trajectory,
    static_structure_factor,
    structure_factor_from_trajectory,
)
from torch_sim.recording import every, frames, per_system, to_file


# non-symmetric triclinic cell, lattice vectors as rows (ASE convention)
TRICLINIC = np.array([[9.0, 0.0, 0.0], [1.7, 8.5, 0.0], [-0.9, 1.3, 10.0]])


def random_atoms(numbers: list[int], n_atoms: int, cell: np.ndarray, seed: int) -> Atoms:
    """Atoms at uniformly random positions, of species drawn from ``numbers``.

    The species depend only on ``numbers`` and ``n_atoms``, so atoms with different
    seeds are frames of the same system.
    """
    rng = np.random.default_rng(seed)
    return Atoms(
        numbers=np.random.default_rng(n_atoms).choice(numbers, size=n_atoms),
        scaled_positions=rng.random((n_atoms, 3)),
        cell=cell,
        pbc=True,
    )


def to_state(atoms: Atoms | list[Atoms]) -> ts.SimState:
    """Float64 CPU state of one or several Atoms."""
    return ts.io.atoms_to_state(atoms, device=DEVICE, dtype=DTYPE)


def test_rdf_matches_ase() -> None:
    """Total and every partial RDF match ase.geometry.rdf in a triclinic cell."""
    atoms = random_atoms([1, 8], 120, TRICLINIC * 1.2, seed=0)
    r_max, n_bins = 4.5, 45
    rdf = radial_distribution_function(to_state(atoms), r_max=r_max, n_bins=n_bins)
    g_ase, r_ase = get_rdf(atoms, r_max, n_bins)
    np.testing.assert_allclose(rdf.r, r_ase, rtol=0, atol=1e-14)
    np.testing.assert_allclose(rdf.g[0], g_ase, rtol=0, atol=1e-12)
    for idx_a, z_a in enumerate(rdf.species.tolist()):
        for idx_b, z_b in enumerate(rdf.species.tolist()):
            ref = get_rdf(atoms, r_max, n_bins, elements=(z_a, z_b), no_dists=True)
            if Version(ase.__version__) < Version("3.27"):
                # it divided by the number of all atoms rather than of species b
                ref = ref * len(atoms) / np.count_nonzero(atoms.numbers == z_b)
            np.testing.assert_allclose(
                rdf.partial[0, idx_a, idx_b], ref, rtol=0, atol=1e-12
            )


def test_rdf_crystal_is_supercell_invariant() -> None:
    """Primitive fcc cell and a supercell give the same RDF and fcc coordination."""
    lattice = 3.6
    primitive = bulk("Cu", "fcc", a=lattice)
    supercell = bulk("Cu", "fcc", a=lattice, cubic=True).repeat(2)
    r_max, n_bins = 6.5, 600  # beyond the primitive cell, no shell on a bin edge
    rdf = radial_distribution_function(
        to_state([primitive, supercell]), r_max=r_max, n_bins=n_bins
    )
    np.testing.assert_allclose(rdf.g[0], rdf.g[1], rtol=1e-12, atol=1e-12)
    # running coordination number 4 pi rho int r^2 g dr counts neighbors per atom
    density = 4 / lattice**3
    edges = torch.linspace(0, r_max, n_bins + 1, dtype=DTYPE)
    shells = 4 / 3 * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    coordination = (density * shells * rdf.g[0]).cumsum(0)
    shell_radii = lattice * np.sqrt([0.5, 1.0, 1.5, 2.0, 2.5])
    expected = [12, 18, 42, 54, 78]
    # first bin past each shell, which lie at least 0.4 Å apart
    past_shell = (torch.tensor(shell_radii) * n_bins / r_max).long() + 1
    np.testing.assert_allclose(coordination[past_shell], expected, rtol=1e-12)


def test_rdf_batched_equals_single() -> None:
    """A batch of different systems gives each system's RDF alone."""
    systems = [
        random_atoms([1, 8], 50, TRICLINIC, seed=1),
        random_atoms([8, 26], 70, TRICLINIC.T * 1.1, seed=2),
    ]
    kwargs: dict[str, Any] = {"r_max": 4.0, "n_bins": 40}
    batched = radial_distribution_function(to_state(systems), **kwargs)
    assert batched.species.tolist() == [1, 8, 26]
    for idx, atoms in enumerate(systems):
        single = radial_distribution_function(
            to_state(atoms), species=batched.species, **kwargs
        )
        torch.testing.assert_close(batched.g[idx], single.g[0], rtol=1e-14, atol=0)
        # species absent from a system have NaN partials in both
        torch.testing.assert_close(
            batched.partial[idx], single.partial[0], rtol=1e-14, atol=0, equal_nan=True
        )
        assert torch.isnan(single.partial[0]).any()
    with pytest.raises(ValueError, match=r"Atomic numbers \[1\] are not in"):
        radial_distribution_function(to_state(systems[0]), species=[8], **kwargs)


def test_rdf_ideal_gas() -> None:
    """Uncorrelated atoms have g = (N - 1) / N on average."""
    n_atoms, n_frames = 10, 2000  # few atoms, so that (N - 1) / N differs from 1
    frames = [
        random_atoms([18], n_atoms, np.eye(3) * 12.0, seed=seed)
        for seed in range(n_frames)
    ]
    calc = RadialDistribution(r_max=5.0, n_bins=5)
    calc(to_state(frames))  # frames as systems of one batch
    g = calc.result.g.mean(dim=0)
    # bins beyond 2 A hold > 10^4 pairs, so ~1% relative noise
    np.testing.assert_allclose(g[2:], (n_atoms - 1) / n_atoms, rtol=0.03)


def numpy_structure_factor(
    atoms: Atoms, species: list[int], q_max: float, n_bins: int, m_max: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin averages of total and partial S over the full reciprocal grid.

    Returns:
        Total S (n_bins,), Ashcroft-Langreth partials (n_species, n_species, n_bins)
        and q vectors per bin (n_bins,).
    """
    recip = 2 * np.pi * np.linalg.inv(atoms.cell.array).T  # rows b_i
    axis = np.arange(-m_max, m_max + 1)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    q_vectors = grid @ recip
    q_norm = np.linalg.norm(q_vectors, axis=1)
    keep = (q_norm > 0) & (q_norm <= q_max)
    phases = np.exp(1j * atoms.positions @ q_vectors[keep].T)  # (n_atoms, n_q)
    bins = np.minimum((q_norm[keep] / (q_max / n_bins)).astype(int), n_bins - 1)
    n_q = np.bincount(bins, minlength=n_bins)

    def bin_mean(values: np.ndarray) -> np.ndarray:
        """Mean of values per bin, NaN for empty bins."""
        return np.bincount(bins, weights=values, minlength=n_bins) / n_q

    rho = [phases[atoms.numbers == number].sum(axis=0) for number in species]
    counts = [(atoms.numbers == number).sum() for number in species]
    # empty bins and species without atoms divide 0 by 0, giving NaN
    with np.errstate(invalid="ignore"):
        total = bin_mean(np.abs(phases.sum(axis=0)) ** 2 / len(atoms))
        partial = np.array(
            [
                [
                    bin_mean((rho_a * rho_b.conj()).real / np.sqrt(n_a * n_b))
                    for rho_b, n_b in zip(rho, counts, strict=True)
                ]
                for rho_a, n_a in zip(rho, counts, strict=True)
            ]
        )
    return total, partial, n_q


def test_structure_factor_matches_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Batched total and partial S(q) match a dense NumPy sum over all q vectors."""
    # chunks of 10 q vectors, so that the q vectors span many chunks
    monkeypatch.setattr(structure, "_PHASE_CHUNK_SIZE", 1000)
    systems = [
        random_atoms([1, 8], 60, TRICLINIC, seed=3),
        random_atoms([8, 26], 40, TRICLINIC.T * 0.9, seed=4),
    ]
    q_max, n_bins = 5.0, 40
    sq = static_structure_factor(to_state(systems), q_max=q_max, n_bins=n_bins)
    assert sq.species.tolist() == [1, 8, 26]
    for idx, atoms in enumerate(systems):
        total, partial, n_q = numpy_structure_factor(
            atoms, sq.species.tolist(), q_max, n_bins, m_max=12
        )
        np.testing.assert_array_equal(sq.n_q[idx], n_q)
        np.testing.assert_allclose(sq.s[idx], total, rtol=0, atol=1e-12)
        # partials of a species the system lacks are NaN in both
        np.testing.assert_allclose(sq.partial[idx], partial, rtol=0, atol=1e-12)
        # total is the concentration-weighted sum of Ashcroft-Langreth partials
        fractions = np.array([(atoms.numbers == z).mean() for z in sq.species.tolist()])
        weights = np.sqrt(fractions[:, None] * fractions[None, :])[..., None]
        weighted = np.nansum(weights * partial, axis=(0, 1))
        np.testing.assert_allclose(weighted[n_q > 0], total[n_q > 0], atol=1e-12)


def test_structure_factor_of_crystal() -> None:
    """A perfect fcc crystal has S = N at reciprocal lattice vectors, else 0."""
    lattice, repeats = 3.6, 3
    atoms = bulk("Cu", "fcc", a=lattice, cubic=True).repeat(repeats)
    q_max = 7.0
    # one bin per shell |q|^2 = (2 pi / (repeats a))^2 * integer
    q_unit = 2 * np.pi / (repeats * lattice)
    n_bins = 2000
    sq = static_structure_factor(to_state(atoms), q_max=q_max, n_bins=n_bins)
    occupied = sq.n_q[0] > 0
    # expected per bin: fraction of q vectors that are fcc reflections, times N
    axis = np.arange(-30, 31)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    q_norm = q_unit * np.linalg.norm(grid, axis=1)
    keep = (q_norm > 0) & (q_norm <= q_max)
    grid, q_norm = grid[keep], q_norm[keep]
    hkl = grid / repeats
    is_reflection = (hkl == hkl.round()).all(axis=1) & (
        (hkl.round().astype(int) % 2).sum(axis=1) % 3 == 0
    )
    bins = np.minimum((q_norm / (q_max / n_bins)).astype(int), n_bins - 1)
    n_reflections = np.bincount(bins, weights=is_reflection, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        expected = len(atoms) * n_reflections / np.bincount(bins, minlength=n_bins)
    np.testing.assert_allclose(sq.s[0][occupied], expected[occupied.numpy()], atol=1e-9)


def test_structure_factor_ideal_gas() -> None:
    """Uncorrelated atoms have S(q) = 1 on average."""
    frames = [random_atoms([18], 64, np.eye(3) * 10.0, seed=seed) for seed in range(50)]
    calc = StaticStructureFactor(q_max=6.0, n_bins=6)
    calc(to_state(frames))
    result = calc.result
    # each bin averages >= 50 frames x ~100 q vectors of exponentially distributed S
    np.testing.assert_allclose(result.s[:, 1:].mean(dim=0), 1, rtol=0.05)


@pytest.mark.parametrize(
    "analysis",
    [
        lambda state, x_max, n_bins: radial_distribution_function(
            state, r_max=x_max, n_bins=n_bins
        ),
        lambda state, x_max, n_bins: static_structure_factor(
            state, q_max=x_max, n_bins=n_bins
        ),
    ],
    ids=["rdf", "sq"],
)
@pytest.mark.parametrize(
    ("pbc", "x_max", "n_bins", "match"),
    [
        ([True, True, False], 3.0, 5, "requires fully periodic systems"),
        ([True] * 3, 0.0, 5, "and n_bins must be positive"),
        ([True] * 3, -1.0, 5, "and n_bins must be positive"),
        ([True] * 3, 3.0, 0, "and n_bins must be positive"),
    ],
)
def test_invalid_inputs(
    analysis: Callable, pbc: list[bool], x_max: float, n_bins: int, match: str
) -> None:
    """RDF and S(q) reject systems with a non-periodic axis and empty bin ranges."""
    state = to_state(random_atoms([18], 10, np.eye(3) * 8.0, seed=0))
    state.pbc = torch.tensor(pbc)
    with pytest.raises(ValueError, match=match):
        analysis(state, x_max, n_bins)


@pytest.mark.parametrize(("side", "shell"), [(13.0, 1), (5.0, 11)])
def test_structure_factor_includes_q_max(side: float, shell: int) -> None:
    """Wave vectors with |q| exactly q_max, a shell of a cubic cell, are counted."""
    state = to_state(random_atoms([18], 4, np.eye(3) * side, seed=0))
    sq = static_structure_factor(state, q_max=2 * math.pi * shell / side, n_bins=1)
    axis = np.arange(-shell, shell + 1)
    norm2 = (np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3) ** 2).sum(1)
    assert sq.n_q[0, 0] == ((norm2 > 0) & (norm2 <= shell**2)).sum()


def test_accumulators_average_frames() -> None:
    """Accumulators return each frame's total and average frames of varying cells."""
    frames = [
        random_atoms([1, 8], 40, TRICLINIC * scale, seed=seed)
        for seed, scale in enumerate((0.95, 1.0, 1.04))
    ]
    rdf_kwargs: dict[str, Any] = {"r_max": 4.0, "n_bins": 20}
    sq_kwargs: dict[str, Any] = {"q_max": 4.0, "n_bins": 20}
    rdf_calc = RadialDistribution(**rdf_kwargs)
    sq_calc = StaticStructureFactor(**sq_kwargs)
    for idx, atoms in enumerate(frames):
        state = to_state(atoms)
        rdf_frame = radial_distribution_function(state, **rdf_kwargs)
        torch.testing.assert_close(rdf_calc(state), rdf_frame.g, rtol=0, atol=0)
        sq_frame = static_structure_factor(state, **sq_kwargs)
        torch.testing.assert_close(
            sq_calc(state), sq_frame.s, rtol=0, atol=0, equal_nan=True
        )
        assert rdf_calc.n_frames == sq_calc.n_frames == idx + 1
    batch = to_state(frames)
    rdf = radial_distribution_function(batch, **rdf_kwargs)
    torch.testing.assert_close(rdf_calc.result.g[0], rdf.g.mean(0), rtol=1e-14, atol=0)
    torch.testing.assert_close(
        rdf_calc.result.partial[0], rdf.partial.mean(0), rtol=1e-14, atol=0
    )
    # the cells differ, so the frames' q vectors fall into different bins and each
    # bin averages all q vectors of all frames
    sq = static_structure_factor(batch, **sq_kwargs)
    assert not torch.equal(sq.n_q[0], sq.n_q[2])
    expected = (sq.s * sq.n_q).nansum(0) / sq.n_q.sum(0)
    torch.testing.assert_close(
        sq_calc.result.s[0], expected, rtol=1e-13, atol=0, equal_nan=True
    )
    torch.testing.assert_close(sq_calc.result.n_q[0], sq.n_q.mean(0), rtol=0, atol=0)
    with pytest.raises(ValueError, match="must see the same systems"):
        rdf_calc(batch)
    with pytest.raises(ValueError, match="No states sampled"):
        _ = RadialDistribution(r_max=4.0, n_bins=20).result


def test_on_the_fly_matches_saved_trajectory(
    tmp_path: Path, lj_model: LennardJonesModel
) -> None:
    """Calculators sampled by ts.integrate match the analysis of the saved frames."""
    liquid = bulk("Ar", "fcc", a=5.4, cubic=True).repeat(2)
    alloy = liquid.copy()
    alloy.numbers[::3] = 36  # Kr
    system = to_state([liquid, alloy])
    species = [18, 36]  # fixed, so each file's arrays have the same shape
    rdf_kwargs: dict[str, Any] = {"r_max": 5.0, "n_bins": 25, "species": species}
    sq_kwargs: dict[str, Any] = {"q_max": 3.0, "n_bins": 15, "species": species}
    rdf_calc = RadialDistribution(**rdf_kwargs)
    sq_calc = StaticStructureFactor(**sq_kwargs)
    msd_calc = MeanSquaredDisplacement(max_lag=5, species=species)
    files = [str(tmp_path / f"system_{idx}.h5") for idx in range(2)]
    samples = every(
        2,
        per_system(rdf_calc, name="rdf", stateful=True),
        per_system(sq_calc, name="sq", stateful=True),
        per_system(msd_calc, name="msd", stateful=True),
        per_system(
            lambda state: static_structure_factor(state, **sq_kwargs).s, name="sq_frame"
        ),
    )
    plan = to_file(files, frames(every=2), samples, coerce_to_float32=False)
    ts.integrate(
        system=system,
        model=lj_model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=21,  # the final sample is off the grid, where stateful ones skip it
        temperature=2000.0,
        timestep=0.004,
        trajectory=plan,
    )
    assert rdf_calc.n_frames == sq_calc.n_frames == msd_calc.n_frames == 11
    for idx, filename in enumerate(files):
        with ts.TorchSimTrajectory(filename) as traj:
            np.testing.assert_array_equal(
                traj.get_steps("sq_frame"), [*range(0, 21, 2), 21]
            )
            for name in ("rdf", "sq", "msd"):
                np.testing.assert_array_equal(traj.get_steps(name), range(0, 21, 2))
            # the file holds each frame's total g(r), the calculator their average
            frame_states = traj.get_states(device=DEVICE, dtype=DTYPE)
            on_grid = frame_states[:-1]  # the last frame is the off-grid final step
            per_frame = radial_distribution_function(on_grid, **rdf_kwargs)
            np.testing.assert_allclose(
                traj.get_array("rdf")[:, 0], per_frame.g, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                traj.get_array("sq_frame")[:, 0],
                static_structure_factor(frame_states, **sq_kwargs).s,
                rtol=1e-12,
                atol=1e-12,
            )
            rdf = rdf_from_trajectory(traj, frames_per_batch=4, stop=-1, **rdf_kwargs)
            sq = structure_factor_from_trajectory(
                traj, frames_per_batch=4, stop=-1, **sq_kwargs
            )
            msd = msd_from_trajectory(
                traj, max_lag=5, species=species, stop=-1, device=DEVICE
            )
            # species default to those in the file, which leaves the total unchanged
            default = rdf_from_trajectory(traj, r_max=5.0, n_bins=25, stop=-1)
            assert default.species.tolist() == species[: idx + 1]
            torch.testing.assert_close(default.g, rdf.g, rtol=1e-12, atol=1e-12)
        assert msd.sample_interval == 2
        for on_the_fly, post_hoc in (
            (rdf_calc.result.partial, rdf.partial),
            (rdf_calc.result.g, rdf.g),
            (sq_calc.result.partial, sq.partial),
            (sq_calc.result.s, sq.s),
            (msd_calc.result.partial, msd.partial),
        ):
            torch.testing.assert_close(
                on_the_fly[idx], post_hoc[0], rtol=1e-10, atol=1e-12, equal_nan=True
            )
