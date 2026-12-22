"""Exact work, force and equilibrium checks for Einstein switching."""

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from ase import Atoms

import torch_sim as ts
from tests.conftest import DEVICE
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.models.einstein import EinsteinModel
from torch_sim.models.interface import SumModel
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.particle_life import ParticleLifeModel
from torch_sim.recording import every, frames, per_system, to_file
from torch_sim.steered_md import SteeredMDResult, run_steered_md, switching_path
from torch_sim.trajectory import TorchSimTrajectory
from torch_sim.units import MetalUnits
from torch_sim.workflows.free_energy_prediction import (
    _replicas,
    compute_einstein_frequencies_from_nvt,
    compute_free_energy_jarzynski,
    run_switching_from_einstein,
    run_thermodynamic_integration_from_einstein,
)


@pytest.fixture
def crystal() -> ts.SimState:
    """A reproducibly seeded crystal with two inequivalent sites."""
    state = ts.initialize_state(
        Atoms("NaCl", positions=[[0, 0, 0], [2, 2, 2]], cell=[5] * 3, pbc=True),
        dtype=torch.float64,
        device=DEVICE,
    )
    state.seed(123)
    return state


def unseeded(state: ts.SimState) -> ts.SimState:
    """A copy without random streams, which copies of one system may not share."""
    return ts.SimState.from_state(state, _rng_streams=None)


def test_jarzynski_total_work() -> None:
    """Average exponentials of total work, even far outside exp's numeric range."""
    thermal = 300 * MetalUnits.temperature
    work = torch.tensor(
        [[0, -1000], [2 * thermal * math.log(2), -1000]], dtype=torch.float64
    )
    expected = work.new_tensor([thermal * math.log(8 / 5), -1000])
    torch.testing.assert_close(
        compute_free_energy_jarzynski(work, 300), expected, atol=1e-17, rtol=3e-16
    )
    assert compute_free_energy_jarzynski(work.new_zeros(7), 300) == 0
    half = torch.full((70_000,), -2500, dtype=torch.float16)
    assert compute_free_energy_jarzynski(half, 300) == -2500
    with pytest.raises(ValueError, match="work"):
        compute_free_energy_jarzynski(work[:0], 300)
    with pytest.raises(ValueError, match="temperature"):
        compute_free_energy_jarzynski(work, 0)


@pytest.mark.parametrize(
    ("name", "midpoint"),
    [("linear", 0.5), ("quadratic", 0.75), ("cubic", 0.875), ("lammps", 0.5)],
)
def test_switching_path(name: str, midpoint: float) -> None:
    """Even a long float32 path stays monotone near the endpoints."""
    path = switching_path(10000, name, device=torch.device("cpu"), dtype=torch.float32)
    assert path[::5000].tolist() == [0, midpoint, 1]
    assert (path.diff() >= 0).all()


@pytest.mark.parametrize("reverse", [False, True])
def test_switching_step(
    crystal: ts.SimState,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reverse: bool,
) -> None:
    """Switch before both half-kicks and record the work at the old positions."""

    @dataclass(kw_only=True)
    class WithMomenta(ts.SimState):
        momenta: torch.Tensor
        _atom_attributes: ClassVar[set[str]] = {"momenta"}

    if reverse:
        crystal = WithMomenta.from_state(
            crystal, momenta=torch.ones_like(crystal.positions)
        )
    first, second = EinsteinModel(crystal, 1), EinsteinModel(crystal, 2)
    crystal.positions[0, 0] += 0.2
    path = crystal.positions.new_tensor([1, 0] if reverse else [0, 1])
    target = first if reverse else second
    thermal = 300 * MetalUnits.temperature
    expected = nvt_langevin_init(crystal.clone(), target, kT=thermal)
    expected = nvt_langevin_step(expected, target, dt=0.001 * MetalUnits.time, kT=thermal)

    # Capture the actual mixed model to probe a different geometry during recording.
    from torch_sim.steered_md import _MixedModel

    forward = _MixedModel.forward
    active_model: _MixedModel

    def track(model: _MixedModel, state: ts.SimState) -> dict[str, torch.Tensor]:
        nonlocal active_model
        active_model = model
        return forward(model, state)

    monkeypatch.setattr(_MixedModel, "forward", track)

    @per_system
    def probe(state: ts.SimState) -> torch.Tensor:
        other = state.clone()
        other.positions[0, 0] += 1
        return active_model(other)["energy"]

    @per_system
    def coupling(state: ts.SimState) -> torch.Tensor:
        return state.system_extras["lambda_"]

    filename = tmp_path / "switch.h5"
    plan = to_file(filename, frames(every=10), every(1, coupling, probe))
    result = run_steered_md(
        crystal,
        first,
        second,
        lambdas=path,
        temperature=300,
        trajectory=plan,
    )
    original = path.clone()
    path.zero_()
    assert torch.equal(result.lambdas[0], original)
    assert result.work.shape == (1,)
    assert result.work.item() == pytest.approx(
        ((-1 if reverse else 1) * 0.06 * crystal.masses[0]).item(), abs=1e-15, rel=0
    )
    for attr in ("positions", "momenta", "energy", "forces"):
        assert torch.equal(getattr(result.final_state, attr), getattr(expected, attr))
    with TorchSimTrajectory(filename, mode="r") as trajectory:
        assert trajectory.get_steps("positions").tolist() == [0, 1]
        assert trajectory.get_array("coupling").flatten().tolist() == original.tolist()


@pytest.mark.parametrize("reverse", [False, True])
def test_offset_switching(crystal: ts.SimState, *, reverse: bool) -> None:
    """A constant shift is recovered with either direction and a nonlinear schedule."""
    batch = ts.concatenate_states([unseeded(crystal)] * 3)
    frequencies = crystal.positions.new_tensor([0.3, 0.5])
    target = EinsteinModel(batch, frequencies.repeat(3), reference_energy=0.75)
    switch = partial(run_switching_from_einstein, crystal, target, 300, n_trajectories=3)
    with pytest.raises(ValueError, match="frequencies"):
        switch(frequencies=target.frequencies)
    result = switch(
        frequencies=frequencies,
        n_steps=5,
        schedule=lambda step, total: (step / total) ** 2,
        n_equilibration_steps=2 if reverse else None,
    )
    expected = target.free_energy(300)[0]
    torch.testing.assert_close(result.free_energy, expected, rtol=0, atol=5e-16)
    assert result.forward_work.shape == (3,)
    if reverse:
        assert result.reverse_work is not None
        torch.testing.assert_close(
            result.reverse_work, frequencies.new_full((3,), -0.75), rtol=0, atol=5e-16
        )
        for estimate in (result.reverse_free_energy, result.adiabatic_free_energy):
            torch.testing.assert_close(estimate, expected, rtol=0, atol=5e-16)
    else:
        assert result.reverse_work is None
        assert result.reverse_free_energy is result.adiabatic_free_energy is None


@pytest.mark.parametrize("parallel", [False, True])
def test_equilibrium_windows(crystal: ts.SimState, *, parallel: bool) -> None:
    """Unevenly spaced windows integrate a known constant derivative in eV."""
    grid = crystal.positions.new_tensor([0, 0.1, 0.45, 1])
    # the workflow's own copies, each with a child of the crystal's random stream
    batch, _ = _replicas(crystal, 0.4, len(grid) if parallel else 1)
    integrate = partial(
        run_thermodynamic_integration_from_einstein,
        crystal,
        temperature=300,
        frequencies=0.4,
        lambdas=grid,
        n_steps=4,
        n_equilibration_steps=2,
        run_parallel=parallel,
    )
    target = EinsteinModel(batch, 0.4, reference_energy=-1.25)
    result = integrate(target)
    torch.testing.assert_close(
        result.mean_energy_difference, torch.full_like(grid, -1.25), rtol=0, atol=3e-16
    )
    torch.testing.assert_close(
        result.free_energy, target.free_energy(300)[0], rtol=0, atol=5e-16
    )
    # A changing derivative catches accidentally averaging equilibration samples.
    reference, target = EinsteinModel(batch, 0.4), EinsteinModel(batch, 0.8)
    state = reference.sample(batch, 300)
    means = []
    for window in grid.split(batch.n_systems):
        path = window[:, None].expand(-1, 7)
        history = run_steered_md(state, reference, target, lambdas=path, temperature=300)
        state = history.final_state
        means.append(history.energy_difference[:, 3:].mean(-1))
    assert torch.equal(integrate(target).mean_energy_difference, torch.cat(means))
    with pytest.raises(ValueError, match="strictly increase"):
        integrate(target, lambdas=grid.flip(0))


def test_frequency_estimate(crystal: ts.SimState) -> None:
    """Match an offline variance calculation excluding equilibration and rigid drift."""
    target = EinsteinModel(crystal, 0.3)
    thermal = 300 * MetalUnits.temperature
    state = nvt_langevin_init(crystal.clone(), target, kT=thermal)
    samples = []
    for _ in range(12):
        state = nvt_langevin_step(state, target, dt=0.001 * MetalUnits.time, kT=thermal)
        samples.append(state.positions.clone())
    frames = torch.stack(samples[2:])
    center = (frames * state.masses[:, None]).sum(1, keepdim=True) / state.masses.sum()
    variance = (frames - center).var(0).sum(-1)
    expected = (3 * thermal / (variance * state.masses)).sqrt()
    actual = compute_einstein_frequencies_from_nvt(
        crystal, target, 300, n_steps=10, n_equilibration_steps=2
    )
    torch.testing.assert_close(actual, expected, rtol=2e-13, atol=0)


def test_replicas_of_seeded_crystal_draw_independently(crystal: ts.SimState) -> None:
    """Copies of a crystal with per-system streams sample reproducibly, each on its
    own stream, without advancing the crystal's.
    """
    crystal.seed(7)
    batch, model = _replicas(crystal, 1.0, 3)
    first, again = model.sample(batch, 300), model.sample(batch, 300)
    assert torch.equal(first.positions, again.positions)
    displaced = (first.positions - batch.positions).reshape(3, -1)
    assert torch.cdist(displaced, displaced).fill_diagonal_(1).min() > 1e-3
    assert batch._rng_streams is not None
    md = ts.integrate(
        batch,
        model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=2,
        temperature=300,
        timestep=0.001,
    )
    momenta = md.momenta.reshape(3, -1)
    assert torch.cdist(momenta, momenta).fill_diagonal_(1).min() > 1e-3
    reference = crystal.clone()
    reference.seed(7)
    assert torch.equal(crystal._rng_streams, reference._rng_streams)


def test_resume_single_site_window(crystal: ts.SimState) -> None:
    """A sliced replica must never reuse the previous window's energy difference."""
    atom = ts.initialize_state(
        Atoms("Na", cell=[5] * 3, pbc=True), dtype=crystal.dtype, device=DEVICE
    )
    batch = ts.concatenate_states([atom, unseeded(crystal)])
    batch.seed(42)

    def switch(state: ts.SimState, sites: ts.SimState, offset: float) -> SteeredMDResult:
        reference = EinsteinModel(sites, 1)
        shifted = EinsteinModel(sites, 1, reference_energy=offset)
        return run_steered_md(
            state, reference, shifted, lambdas=torch.tensor([0, 1]), temperature=300
        )

    first = switch(batch, batch, 1)
    second = switch(first.final_state[0], atom, 2)
    assert second.work.item() == pytest.approx(2, abs=1e-15, rel=0)
    assert "energy_difference" not in second.final_state.atom_extras


def test_retain_graph_and_invalid_protocol(crystal: ts.SimState, tmp_path: Path) -> None:
    """Detach retained graphs and close a supplied reporter on protocol failure."""
    target = LennardJonesModel(
        device=DEVICE, retain_graph=True, per_atom_energies=True, cutoff=4
    )
    reference = EinsteinModel(crystal, 1)
    crystal.positions.requires_grad_()
    steer = partial(run_steered_md, crystal, reference, target, temperature=300)
    result = steer(lambdas=torch.tensor([0, 1]))
    assert crystal.positions.requires_grad
    assert not result.final_state.positions.requires_grad
    assert not result.energy_difference.requires_grad
    assert torch.equal(result.final_state.clone().positions, result.final_state.positions)
    frequencies = compute_einstein_frequencies_from_nvt(
        crystal, target, 300, n_steps=3, n_equilibration_steps=1
    )
    assert not frequencies.requires_grad
    switched = run_switching_from_einstein(
        crystal,
        target,
        300,
        frequencies=0.3,
        n_steps=3,
        n_trajectories=2,
        n_equilibration_steps=2,
    )
    assert switched.reverse_work is not None
    assert not switched.reverse_work.requires_grad
    plan = to_file(tmp_path / "invalid.h5", frames(every=1))
    with pytest.raises(ValueError, match="lambdas"):
        steer(lambdas=torch.tensor([0, 2]), trajectory=plan)
    assert not (tmp_path / "invalid.h5").is_file()
    with pytest.raises(ValueError, match="finite and positive"):  # checked before opening
        steer(lambdas=torch.tensor([0, 1]), trajectory=plan, timestep=-1)
    assert not (tmp_path / "invalid.h5").is_file()
    with pytest.raises(ValueError, match="potential energy"):
        run_switching_from_einstein(
            crystal,
            SumModel(reference, ParticleLifeModel(sigma=4.5, device=DEVICE)),
            300,
            frequencies=1,
        )
    crystal.pbc[:] = False
    with pytest.raises(ValueError, match="fully periodic"):
        run_switching_from_einstein(crystal, target, 300, frequencies=1)
