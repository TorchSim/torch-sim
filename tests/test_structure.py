"""Tests for radial distribution functions and static structure factors."""

from collections.abc import Callable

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
from torch_sim.properties.structure import (
    radial_distribution_function,
    static_structure_factor,
)
from torch_sim.recording import every, in_memory, per_atom, per_system


# non-symmetric triclinic cell, lattice vectors as rows (ASE convention)
TRICLINIC = np.array([[9.0, 0.0, 0.0], [1.7, 8.5, 0.0], [-0.9, 1.3, 10.0]])


def random_systems() -> list[Atoms]:
    """Two systems that share one of their two species, some atoms outside the cell."""
    rng = np.random.default_rng(0)
    return [
        Atoms(
            numbers=rng.choice(numbers, size=n_atoms),
            scaled_positions=rng.uniform(-1, 2, (n_atoms, 3)),
            cell=cell,
            pbc=True,
        )
        for numbers, n_atoms, cell in (
            ([1, 8], 120, TRICLINIC * 1.1),
            ([8, 26], 70, TRICLINIC.T * 1.2),
        )
    ]


def to_state(atoms: Atoms | list[Atoms]) -> ts.SimState:
    """Float64 state of one or several Atoms."""
    return ts.io.atoms_to_state(atoms, device=DEVICE, dtype=DTYPE)


def test_rdf_matches_ase() -> None:
    """Total and partial RDFs of a batch match ASE's for each system."""
    systems, r_max, n_bins = random_systems(), 4.0, 40
    rdf = radial_distribution_function(to_state(systems), r_max=r_max, n_bins=n_bins)
    assert rdf.species.tolist() == [1, 8, 26]
    for idx, atoms in enumerate(systems):
        g_ase, r_ase = get_rdf(atoms, r_max, n_bins)
        np.testing.assert_allclose(rdf.r.cpu(), r_ase, rtol=0, atol=1e-14)
        np.testing.assert_allclose(rdf.g[idx].cpu(), g_ase, rtol=0, atol=1e-12)
        for idx_a, z_a in enumerate(rdf.species.tolist()):
            for idx_b, z_b in enumerate(rdf.species.tolist()):
                actual = rdf.partial[idx, idx_a, idx_b].cpu()
                if not {z_a, z_b} <= set(atoms.numbers):
                    assert actual.isnan().all()
                    continue
                ref = get_rdf(atoms, r_max, n_bins, elements=(z_a, z_b), no_dists=True)
                if Version(ase.__version__) < Version("3.27"):
                    # it divided by the number of all atoms rather than of species b
                    ref = ref * len(atoms) / np.count_nonzero(atoms.numbers == z_b)
                np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_crystal_shells_on_bin_edges(dtype: torch.dtype) -> None:
    """Shells on a bin edge stay in one bin, and supercells have the same RDF."""
    primitive = Atoms("Po", positions=[(0.3, 0.7, 1.1)], cell=[4, 4, 4], pbc=True)
    cells = [primitive, primitive.repeat(3)]
    state = ts.io.atoms_to_state(cells, device=DEVICE, dtype=dtype)
    rdf = radial_distribution_function(state, r_max=8, n_bins=80)
    # shells at 4 sqrt(n) Å for n = 1 to 3, the one at r_max = 8 Å is left out
    assert rdf.g[0].nonzero().flatten().tolist() == [40, 56, 69]
    torch.testing.assert_close(rdf.g[0], rdf.g[1], rtol=1e-6, atol=0)
    sq = static_structure_factor(state, q_max=2 * np.pi, n_bins=8)
    # |q| = pi / 2 sqrt(n) for n = 1 to 6 with 6, 12, 8, 6, 24 and 24 vectors
    assert sq.n_q[0, :5].tolist() == [0, 0, 18, 8, 54]


def test_structure_factor_matches_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Total and partial S(q) of a batch match sums over all q vectors per system."""
    monkeypatch.setattr(structure, "_PHASE_CHUNK_SIZE", 6000)  # 10 q vectors per chunk
    systems, q_max, n_bins = random_systems(), 4.0, 40
    sq = static_structure_factor(to_state(systems), q_max=q_max, n_bins=n_bins)
    axis = np.arange(-12, 13)
    grid = np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3)
    for idx, atoms in enumerate(systems):
        q_vectors = 2 * np.pi * grid @ np.linalg.inv(atoms.cell.array).T
        q_norm = np.linalg.norm(q_vectors, axis=1)
        keep = (q_norm > 0) & (q_norm < q_max)
        waves = np.exp(1j * atoms.positions @ q_vectors[keep].T)
        bins = (q_norm[keep] * n_bins / q_max).astype(int)
        n_q = np.bincount(bins, minlength=n_bins)
        np.testing.assert_array_equal(sq.n_q[idx].cpu(), n_q)
        is_species = atoms.numbers == sq.species.cpu().numpy()[:, None]
        rho, counts = is_species @ waves, is_species.sum(axis=1)
        # empty bins and species without atoms divide 0 by 0, giving NaN
        with np.errstate(invalid="ignore"):
            total = np.bincount(bins, np.abs(waves.sum(0)) ** 2, n_bins) / n_q
            np.testing.assert_allclose(sq.s[idx].cpu(), total / len(atoms), atol=1e-12)
            for idx_a, idx_b in np.ndindex(3, 3):
                cross = np.bincount(bins, (rho[idx_a] * rho[idx_b].conj()).real, n_bins)
                expected = cross / n_q / np.sqrt(counts[idx_a] * counts[idx_b])
                np.testing.assert_allclose(
                    sq.partial[idx, idx_a, idx_b].cpu(), expected, rtol=0, atol=1e-12
                )


@pytest.mark.parametrize(
    ("analyze", "x_max"),
    [(radial_distribution_function, "r_max"), (static_structure_factor, "q_max")],
)
def test_invalid_inputs(analyze: Callable, x_max: str) -> None:
    """Both functions reject empty ranges, missing species and non-periodic axes."""
    state = to_state(random_systems()[0])
    for value, n_bins in ((0, 5), (-1, 5), (3, 0)):
        with pytest.raises(ValueError, match="must be positive"):
            analyze(state, **{x_max: value}, n_bins=n_bins)
    with pytest.raises(ValueError, match="atomic numbers that are not in"):
        analyze(state, **{x_max: 3}, n_bins=5, species=[8])
    state.pbc = torch.tensor([True, True, False])
    with pytest.raises(ValueError, match="requires fully periodic systems"):
        analyze(state, **{x_max: 3}, n_bins=5)


def test_recorded_with_autobatcher(lj_model: LennardJonesModel) -> None:
    """Partials recorded in an autobatched run match those of the recorded frames."""
    argon = bulk("Ar", "fcc", a=5.4, cubic=True).repeat((2, 1, 1))
    alloy = argon.copy()
    alloy.numbers[::3] = 36
    states = to_state([argon, alloy])
    species = [18, 36]  # fixed, as each system runs in its own batch

    @per_system
    def rdf(state: ts.SimState) -> torch.Tensor:
        return radial_distribution_function(
            state, r_max=5, n_bins=25, species=species
        ).partial

    positions = per_atom(lambda state: state.positions, name="positions")
    log = in_memory(every(2, rdf, positions))
    ts.integrate(
        states,
        lj_model,
        integrator=ts.Integrator.nve,
        n_steps=6,
        temperature=500,
        timestep=0.004,
        trajectory=log,
        autobatcher=ts.BinningAutoBatcher(
            lj_model, memory_scales_with="n_atoms", max_memory_scaler=len(argon)
        ),
    )
    for state, result in zip(states.split(), log.results, strict=True):
        frames = ts.concatenate_states([state] * 4)
        frames.positions = result["positions"].values.reshape(-1, 3).to(DEVICE)
        expected = radial_distribution_function(
            frames, r_max=5, n_bins=25, species=species
        )
        torch.testing.assert_close(
            result["rdf"].values[:, 0],
            expected.partial.cpu(),
            rtol=1e-12,
            atol=0,
            equal_nan=True,
        )
