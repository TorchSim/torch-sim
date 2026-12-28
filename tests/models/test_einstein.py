"""Analytic oscillator tests including finite periodic domains."""

import math
from itertools import product

import pytest
import torch
from ase import Atoms
from torch.nn.functional import pad

import torch_sim as ts
from torch_sim.constraints import FixAtoms
from torch_sim.models.einstein import EinsteinModel
from torch_sim.units import MetalUnits


@pytest.fixture
def sites() -> ts.SimState:
    """Two unequal masses in a periodic cell."""
    atoms = Atoms(
        "HHe", positions=[[0.1, 0, 0], [1, 0, 0]], masses=[1, 2], cell=[10] * 3, pbc=True
    )
    return ts.initialize_state(atoms, dtype=torch.float64)


@pytest.mark.parametrize("batched", [False, True])
def test_einstein_oscillators(
    sites: ts.SimState, monkeypatch: pytest.MonkeyPatch, *, batched: bool
) -> None:
    """Compare energies and forces with explicit springs and the energy gradient."""
    state = ts.concatenate_states([sites, sites]) if batched else sites
    positions = state.positions
    frequencies = positions.new_tensor([1, 2]).repeat(state.n_systems)
    shifts = positions.new_tensor([1, -3])[: state.n_systems]
    model = EinsteinModel(state, frequencies.requires_grad_(), reference_energy=shifts)
    assert not any(buffer.requires_grad for buffer in model.buffers())
    # Dataclass models may be unhashable. Inspect the flag directly.
    monkeypatch.setattr(EinsteinModel, "__hash__", None)
    with pytest.raises(ValueError, match="original system order"):
        ts.optimize(
            state, model, optimizer=ts.Optimizer.fire, max_steps=0, batching=ts.Batching()
        )
    if batched:
        with pytest.raises(ValueError, match="original system order"):
            ts.integrate(
                state,
                model,
                integrator=ts.Integrator.nvt_langevin,
                n_steps=1,
                timestep=0.001,
                temperature=300,
                batching=ts.Batching(),
            )
    assert model.device == state.device
    assert model.dtype == state.dtype
    assert model.compute_forces
    assert not model.compute_stress
    assert torch.equal(model.reference_energy, shifts)
    assert torch.equal(model.frequencies, frequencies)
    positions[:2, 0] = positions.new_tensor([9.9, 1.5])
    if batched:
        positions[2, 1] = -1
    positions.requires_grad_()
    result = model(state)
    expected = positions.new_tensor([2.02, -2.5])[: state.n_systems]
    forces = positions.new_tensor([[0.2, 0, 0], [-4, 0, 0], [0, 1, 0], [0, 0, 0]])
    torch.testing.assert_close(result["energy"], expected, atol=2e-15, rtol=0)
    torch.testing.assert_close(
        result["forces"], forces[: state.n_atoms], atol=2e-15, rtol=0
    )
    (gradient,) = torch.autograd.grad(result["energy"].sum(), positions)
    assert torch.equal(result["forces"], -gradient)


@pytest.mark.parametrize("periodic", [False, True])
def test_einstein_free_energy_and_sampling(sites: ts.SimState, *, periodic: bool) -> None:
    """The sampler and partition function use the same truncated normal."""
    sites.cell *= 0.02
    sites.pbc[:] = periodic
    state = ts.concatenate_states([sites, sites])
    state.seed(42)
    model = EinsteinModel(state, 1.0, reference_energy=1.0, compute_forces=False)
    assert set(model(state)) == {"energy"}
    thermal = 300 * MetalUnits.temperature
    # ħ in eV ps using the constants of this project's metal units.
    hbar = 6.626070040e-34 / (2 * math.pi * 1.6021766208e-19 * 1e-12)
    expected = 1 + 6 * thermal * math.log(hbar * MetalUnits.time / thermal)
    if periodic:
        expected -= (
            3
            * thermal
            * sum(
                math.log(math.erf(0.1 * math.sqrt(mass / (2 * thermal))))
                for mass in (1, 2)
            )
        )
    value = model.free_energy(300)
    torch.testing.assert_close(
        value, state.positions.new_full((2,), expected), atol=1e-15, rtol=0
    )
    assert (model.free_energy(10000) < value).all()
    sample = model.sample(state, 300)
    assert isinstance(sample, ts.SimState)
    assert sample.positions.shape == state.positions.shape
    assert sample.device == state.device
    assert sample.dtype == state.dtype
    assert sample.positions.isfinite().all()
    assert not torch.equal(sample.positions, state.positions)
    # a sample leaves the streams of a seeded state in place, so the next one repeats it
    assert torch.equal(sample.positions, model.sample(state, 300).positions)
    # the two copies of the sites draw their own displacements
    assert not torch.equal(sample.positions[:2], sample.positions[2:])
    assert torch.equal(state.positions, model.sites)
    assert bool(((sample.positions - state.positions).abs() < 0.1).all()) == periodic


@pytest.mark.parametrize("skew", [0.0, 2.0])
def test_free_translation(sites: ts.SimState, skew: float) -> None:
    """Rigid drift and rewrapping cost nothing, and the volume enters the free energy."""
    sites.cell[0, 0, 1] = skew
    state = ts.concatenate_states([sites, sites])
    frequencies = state.positions.new_tensor([1, 2, 1, 2])
    model = EinsteinModel(state, frequencies, free_translation=True)
    assert model.conserves_momentum
    assert not EinsteinModel(state, frequencies).conserves_momentum
    # a relative displacement of 0.3 Å along y stretches springs of 1 and 8 in series
    state.positions[3, 1] += 0.3
    state.positions[2:] += state.positions.new_tensor([4.9, -7.0, 23.0])
    state.positions[2] += state.row_vector_cell[1, 1]
    state.positions.requires_grad_()
    result = model(state)
    expected = state.positions.new_tensor([0, 0.5 * 8 / 9 * 0.3**2])
    torch.testing.assert_close(result["energy"], expected, atol=1e-14, rtol=0)
    (gradient,) = torch.autograd.grad(result["energy"].sum(), state.positions)
    torch.testing.assert_close(result["forces"], -gradient, atol=1e-14, rtol=0)
    assert result["forces"].view(2, 2, 3).sum(1).abs().max() < 1e-14

    # Two atoms: free motion through the volume times one relative oscillator.
    thermal = 300 * MetalUnits.temperature
    hbar = 6.626070040e-34 / (2 * math.pi * 1.6021766208e-19 * 1e-12) * MetalUnits.time
    momenta = sum(1.5 * math.log(m * thermal / (2 * math.pi * hbar**2)) for m in (1, 2))
    relative = 1.5 * math.log(2 * math.pi * thermal / (8 / 9))
    exact = -thermal * (math.log(1000) + momenta + relative)
    torch.testing.assert_close(
        model.free_energy(300), state.positions.new_full((2,), exact), atol=1e-13, rtol=0
    )
    # samples are spread evenly over the cell
    batch = ts.concatenate_states([sites] * 2000)
    batch.seed(0)
    reference = EinsteinModel(batch, 1, free_translation=True)
    sample = reference.sample(batch, 300)
    shifts = (sample.positions - batch.positions)[::2] @ torch.linalg.inv(sites.cell[0]).T
    phases = torch.exp(2j * math.pi * shifts)
    assert phases.mean(dim=0).abs().max() < 0.1  # 1 if samples stayed at their sites
    with pytest.raises(ValueError, match="freely translating"):
        EinsteinModel(sites, 0.01, free_translation=True).free_energy(300)
    sites.pbc[0, 0] = False
    with pytest.raises(ValueError, match="fully periodic"):
        EinsteinModel(sites, 1, free_translation=True)


@pytest.mark.parametrize("skew", [0.0, 2.0])
@pytest.mark.parametrize(
    ("springs", "offsets"),
    [
        ((1, 1, 1), (0, 0, 1)),
        ((1, 4, 1), (0, 0, 2)),
        ((1, 5, 2), (2, 0, 4)),
        ((2,), (0,)),
    ],
    ids=str,
)
def test_translation_across_images(
    springs: tuple[int, ...], offsets: tuple[int, ...], skew: float
) -> None:
    """Energies are the lowest of all images as the first atom crosses the cell, unless
    several atoms are half a cell from the others at once."""
    n_atoms, cell = len(springs), 10 * torch.eye(3, dtype=torch.float64)
    cell[0, 1] = skew
    state = ts.SimState(
        positions=torch.zeros(n_atoms, 3, dtype=torch.float64),
        masses=torch.tensor(springs, dtype=torch.float64),
        cell=cell[None],
        pbc=True,
        atomic_numbers=torch.ones(n_atoms, dtype=torch.int),
    )
    batch = ts.concatenate_states([state] * 201)
    model = EinsteinModel(batch, 1, free_translation=True)
    shifts = torch.tensor([offsets, offsets[::-1], offsets], dtype=torch.float64).T
    shifts = shifts.repeat(201, 1, 1)
    # along the body diagonal, so the atom crosses all faces
    shifts[:, 0] += torch.linspace(0, 1, 201, dtype=torch.float64)[:, None] * cell.sum(1)
    generator = torch.Generator().manual_seed(0)
    vectors = torch.randint(-2, 3, shifts.shape, generator=generator).to(cell) @ cell.T
    batch.positions = (shifts + vectors).flatten(0, 1)
    # only images relative to the first atom matter
    images = torch.tensor(list(product((-1, 0, 1), repeat=3 * n_atoms - 3)))
    images = pad(images.reshape(len(images), n_atoms - 1, 3), (0, 0, 1, 0))
    relative = shifts[:, None] + images.to(cell) @ cell.T
    weights = state.masses / state.masses.sum()
    relative = relative - torch.einsum("a,bvac->bvc", weights, relative)[:, :, None]
    lowest = 0.5 * (relative.square().sum(-1) @ state.masses).amin(dim=1)
    torch.testing.assert_close(model(batch)["energy"], lowest, atol=1e-11, rtol=0)


@pytest.mark.parametrize("frequency", [0.0, -1.0, math.nan, math.inf, torch.ones(3)])
def test_invalid_frequencies(sites: ts.SimState, frequency: float | torch.Tensor) -> None:
    """Reject invalid or incorrectly sized spring inputs."""
    with pytest.raises(ValueError, match="frequencies"):
        EinsteinModel(sites, frequency)


def test_fixed_reference(sites: ts.SimState) -> None:
    """Reject layout changes and uncontrolled approximations in a skew box."""
    sites.cell[0, 0, 1] = 2
    model = EinsteinModel(sites, 0.01)
    with pytest.raises(ValueError, match="Skew"):
        model.free_energy(300)
    assert EinsteinModel(sites, 1).free_energy(300).isfinite().all()
    sites.pbc[0, 1:] = False
    partial = EinsteinModel(sites, 0.01).float()
    sample = partial.sample(sites.to(sites.device, torch.float32), 300)
    assert sample.dtype == partial.dtype == torch.float32
    assert (sample.positions[:, 0] - partial.sites[:, 0]).abs().max() < 5
    sites.masses[0] += 1
    with pytest.raises(ValueError, match="layout"):
        model(sites)
    unconstrained = EinsteinModel(sites, 1)
    sites.constraints = FixAtoms(atom_idx=[0])
    with pytest.raises(ValueError, match="unconstrained"):
        unconstrained.sample(sites, 300)
    with pytest.raises(ValueError, match="unconstrained"):
        EinsteinModel(sites, 1)
