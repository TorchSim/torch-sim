from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from ase.build import molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from tests.enhanced_sampling.conftest import (
    OTHER_DEVICE,
    HarmonicModel,
    RecordingReporter,
    fd_forces,
    needs_other_device,
)
from torch_sim.enhanced_sampling import loxodynamics
from torch_sim.enhanced_sampling.loxodynamics import (
    LoxodynamicsWallModel,
    PairDistanceDescriptor,
    run_loxodynamics,
)
from torch_sim.enhanced_sampling.skewencoder import (
    Skewencoder,
    SkewencoderConfig,
    SkewencoderTrainingReport,
    skewness,
)
from torch_sim.integrators.md import MDState
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.trajectory import TorchSimTrajectory, TrajectoryReporter


PAIRS = torch.tensor([[0, 1], [0, 2], [1, 2]], device=DEVICE)


def _config(**kwargs: Any) -> SkewencoderConfig:
    settings: dict[str, Any] = {
        "input_dim": 3,
        "hidden_dims": (8, 4),
        "max_epochs": 5,
        "batch_size": 16,
    }
    return SkewencoderConfig(**settings | kwargs)


def test_pair_distance_descriptor() -> None:
    """Distances and their gradients (unit vectors) are exact; bad pairs raise."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]],
        device=DEVICE,
        dtype=DTYPE,
        requires_grad=True,
    )
    dist = PairDistanceDescriptor(PAIRS)(positions)
    torch.testing.assert_close(dist, positions.new_tensor([3.0, 4.0, 5.0]))
    (grad,) = torch.autograd.grad(dist[2], positions)
    expected = positions.new_tensor([[0, 0, 0], [0.6, -0.8, 0], [-0.6, 0.8, 0]])
    torch.testing.assert_close(grad, expected)
    for bad in (torch.tensor([0, 1]), torch.zeros(0, 2), torch.zeros(2, 3)):
        with pytest.raises(ValueError, match="n_pairs"):
            PairDistanceDescriptor(bad)
    for bad in (torch.tensor([[0.2, 0.3]]), torch.tensor([[-1, 2]])):
        with pytest.raises(ValueError, match="non-negative integer"):
            PairDistanceDescriptor(bad)
    assert torch.equal(
        PairDistanceDescriptor(PAIRS)(positions.expand(2, -1, -1)), dist.expand(2, -1)
    )
    with pytest.raises(ValueError, match="two different atoms"):
        PairDistanceDescriptor(torch.tensor([[0, 1], [2, 2]]))


@pytest.fixture
def encoder() -> Skewencoder:
    torch.manual_seed(0)
    return Skewencoder(_config()).to(DEVICE, DTYPE)


@pytest.mark.parametrize(("skew_value", "offset"), [(1.0, 0.5), (-1.0, 0.5), (1.0, -50)])
def test_wall_energy_and_forces(
    encoder: Skewencoder, water_state: ts.SimState, skew_value: float, offset: float
) -> None:
    """Energy is kappa*relu(sigma + offset - sign*(s-mu))^2; forces are -dE/dx."""
    descriptor = PairDistanceDescriptor(PAIRS)
    with torch.no_grad():
        latent = encoder(descriptor(water_state.positions).unsqueeze(0)).item()
    mu, sigma, kappa = latent + 0.3, 0.2, 2.0
    params: dict[str, Any] = {
        "mu": mu,
        "sigma": sigma,
        "skewness": skew_value,
        "kappa": kappa,
        "offset": offset,
    }
    wall = LoxodynamicsWallModel(encoder, descriptor, **params, energy_label="PE_custom")
    with pytest.raises(ValueError, match="match the encoder"):
        LoxodynamicsWallModel(encoder, descriptor, **params, dtype=torch.float32)
    params["skewness"] = torch.nan
    with pytest.raises(ValueError, match="Wall parameters"):
        LoxodynamicsWallModel(encoder, descriptor, **params)
    out = wall(water_state)
    violation = max(sigma + offset - skew_value * (latent - mu), 0.0)
    assert out["energy"].item() == pytest.approx(kappa * violation**2, rel=1e-12)
    assert out["PE_custom"] is out["energy"]
    assert out["loxodynamics_cv"].item() == pytest.approx(latent, rel=1e-14)

    torch.testing.assert_close(
        out["forces"], fd_forces(wall, water_state, delta=1e-6), rtol=0, atol=1e-7
    )
    if violation == 0:
        assert out["forces"].abs().max() == 0
    assert wall.float().dtype == torch.float32


def test_wall_stays_bounded_as_sigma_vanishes(
    encoder: Skewencoder, water_state: ts.SimState
) -> None:
    """At s = mu the energy is kappa*(sigma + offset)^2; the force shrinks with sigma."""
    descriptor = PairDistanceDescriptor(PAIRS)
    with torch.no_grad():
        latent = encoder(descriptor(water_state.positions).unsqueeze(0)).item()
    max_forces = []
    for sigma in (1.0, 0.1, 1e-6, 0.0):
        wall = LoxodynamicsWallModel(
            encoder, descriptor, mu=latent, sigma=sigma, skewness=1.0, kappa=1.0, offset=2
        )
        out = wall(water_state)
        assert out["energy"].item() == pytest.approx((sigma + 2) ** 2, rel=1e-12)
        max_forces.append(out["forces"].abs().max().item())
    assert max_forces == sorted(max_forces, reverse=True)
    assert max_forces[-1] > 0
    two = ts.io.atoms_to_state([molecule("H2O")] * 2, DEVICE, DTYPE)
    with pytest.raises(ValueError, match="single system"):
        wall(two)


@pytest.mark.parametrize(
    ("omega_dt", "offset", "accepted"),
    [(1.98, 0, True), (2.02, 0, False), (2.02, -0.1, True)],
    ids=["below-limit", "above-limit", "wall-not-acting"],
)
def test_stiffness_check_at_the_stability_limit(
    encoder: Skewencoder,
    water_state: ts.SimState,
    omega_dt: float,
    offset: float,
    *,
    accepted: bool,
) -> None:
    """Only active frames with omega * dt >= 2 exceed the stability limit."""
    descriptor = PairDistanceDescriptor(PAIRS)
    positions = water_state.positions.flatten()
    with torch.no_grad():
        latent = encoder(descriptor(water_state.positions)[None]).item()

    def edge_energy(flat: torch.Tensor) -> torch.Tensor:
        """Wall energy per kappa on the wall's edge, where its Hessian is 2 g g^T."""
        return (encoder(descriptor(flat.reshape(-1, 3))[None]) - latent).pow(2).sum()

    hessian = torch.autograd.functional.hessian(edge_energy, positions)
    inv_sqrt_mass = water_state.masses.repeat_interleave(3).rsqrt()
    mass_weighted = inv_sqrt_mass[:, None] * hessian * inv_sqrt_mass
    omega_sq_per_kappa = torch.linalg.eigvalsh(mass_weighted).max()
    dt = positions.new_tensor(0.1)
    kappa = ((omega_dt / dt) ** 2 / omega_sq_per_kappa).item()
    wall = LoxodynamicsWallModel(
        encoder, descriptor, mu=latent, sigma=0, skewness=1, kappa=kappa, offset=offset
    )
    # a frame the wall has crossed (latent above mu, so depth < 0) comes first: a
    # check of the first frame only, or of the smallest frequency, would accept
    # the stiff wall that acts on the second frame
    with torch.enable_grad():
        moved = water_state.positions.detach().requires_grad_()
        (grad,) = torch.autograd.grad(encoder(descriptor(moved)[None]).sum(), moved)
    crossed = water_state.positions + 0.05 * grad / grad.norm()
    with torch.no_grad():
        assert encoder(descriptor(crossed)[None]).item() > latent
    frames = torch.stack([crossed, water_state.positions])
    if accepted:
        loxodynamics._check_stiffness(wall, frames, water_state.masses, dt)
    else:
        with pytest.raises(ValueError, match="stability limit"):
            loxodynamics._check_stiffness(wall, frames, water_state.masses, dt)


@pytest.fixture
def training_sets(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """Record the global and local sample counts for every fitted wall."""
    sizes: list[tuple[int, int]] = []
    real_fit = Skewencoder.fit

    def spy_fit(
        self: Skewencoder, global_x: torch.Tensor, local_x: torch.Tensor, **kwargs: Any
    ) -> SkewencoderTrainingReport:
        sizes.append((len(global_x), len(local_x)))
        return real_fit(self, global_x, local_x, **kwargs)

    monkeypatch.setattr(Skewencoder, "fit", spy_fit)
    return sizes


@pytest.mark.parametrize(
    ("sample_stride", "capacity", "n_local", "n_global"),
    [(1, 1000, 50, [50, 100, 150]), (2, 60, 25, [25, 50, 60])],
)
def test_run_loxodynamics(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    water_state: ts.SimState,
    reporter: RecordingReporter,
    sample_stride: int,
    capacity: int,
    n_local: int,
    n_global: list[int],
    training_sets: list[tuple[int, int]],
) -> None:
    """Segments, sampling, buffer cap, training sets, wall wiring and reporting."""
    model = HarmonicModel(water_state.positions.clone(), k=2.0)
    # every step must start from the energy and forces of the model it runs
    stale: list[float] = []
    real_step = loxodynamics.nvt_langevin_step

    def checked_step(
        state: MDState, step_model: ModelInterface, **kwargs: Any
    ) -> MDState:
        out = step_model(state)
        stale.append((state.forces - out["forces"]).abs().max().item())
        stale.append((state.energy - out["energy"]).abs().max().item())
        return real_step(state, step_model, **kwargs)

    monkeypatch.setattr(loxodynamics, "nvt_langevin_step", checked_step)
    # every new wall is checked against the stability limit
    n_checks = []
    real_check = loxodynamics._check_stiffness

    def counting_check(*args: Any) -> None:
        n_checks.append(1)
        real_check(*args)

    monkeypatch.setattr(loxodynamics, "_check_stiffness", counting_check)
    kappa, offset = 0.1, 0.5
    settings: dict[str, Any] = {
        "n_steps": 200,
        "segment_steps": 50,
        "timestep": 0.0005,
        "temperature": 300.0,
        "kappa": kappa,
        "wall_offset": offset,
        "sample_stride": sample_stride,
        "global_buffer_capacity": capacity,
        "skewencoder_config": _config(),
    }
    descriptor = PairDistanceDescriptor(PAIRS)
    water_state.rng = 0
    result = run_loxodynamics(
        water_state, model, descriptor, trajectory_reporter=reporter, **settings
    )
    # 4 segments of 50 steps; a wall is built after each segment but the last
    assert reporter.steps == list(range(201))
    # properties computed from the reporter's model exclude the wall
    assert all(reported is model for reported in reporter.models)
    # the base model runs once at init and once per step (plus once per step in
    # the checker): swapping walls re-evaluates only the walls
    assert model.n_calls == 1 + 200 + 200
    assert len(stale) == 400
    assert max(stale) < 1e-12
    assert training_sets == [(size, n_local) for size in n_global]
    assert len(result.iterations) == len(n_checks) == 3
    n_samples = min(4 * n_local, capacity)
    assert result.global_descriptors.shape == (n_samples, 3)
    descriptors = torch.stack(
        [descriptor(state.positions) for state in reporter.states[1:]]
    )
    assert descriptors.max() < 2.5  # water is pushed but stays bound
    # samples are taken every sample_stride steps within each 50-step segment
    sampled = [idx for idx in range(200) if (idx % 50 + 1) % sample_stride == 0]
    torch.testing.assert_close(
        result.global_descriptors, descriptors[sampled][-n_samples:], rtol=0, atol=0
    )
    # the last wall's statistics describe the final encoder's latent over the
    # samples of the segment before it (steps 101-150)
    last = result.iterations[-1]
    with torch.no_grad():
        latent = result.skewencoder(
            descriptors[[idx for idx in sampled if idx >= 100][:n_local]]
        )
    assert last.local_mean == pytest.approx(latent.mean().item(), rel=1e-12)
    assert last.local_std == pytest.approx(latent.std(unbiased=False).item(), rel=1e-12)
    # the skewness, whose sign orients the wall, is that of the same latent
    assert last.local_skewness == pytest.approx(skewness(latent).item(), rel=1e-12)
    # the wall's extras are NaN until the first wall is up
    for state in reporter.states[:51]:
        assert state.loxodynamics_cv.isnan().all()
        assert state.loxodynamics_wall_energy.isnan().all()
    # every biased step feels the wall placed by its segment's statistics
    wall_energies = []
    for step, state in enumerate(reporter.states[51:], start=51):
        it = result.iterations[(step - 1) // 50 - 1]
        sign = 1.0 if it.local_skewness >= 0 else -1.0
        depth = (
            it.local_std + offset - sign * (state.loxodynamics_cv.item() - it.local_mean)
        )
        wall_energies.append(state.loxodynamics_wall_energy.item())
        assert wall_energies[-1] == pytest.approx(
            kappa * max(depth, 0) ** 2, rel=1e-12, abs=1e-15
        )
    assert max(wall_energies) > 1e-3
    # the last segment ran under the wall built from the final encoder
    final = result.final_state
    with torch.no_grad():
        latent = result.skewencoder(descriptor(final.positions)[None])
    torch.testing.assert_close(final.loxodynamics_cv, latent.reshape(1))
    wall = LoxodynamicsWallModel(
        result.skewencoder,
        descriptor,
        mu=last.local_mean,
        sigma=last.local_std,
        skewness=last.local_skewness,
        kappa=kappa,
        offset=offset,
    )
    torch.testing.assert_close(
        final.forces - model(final)["forces"], wall(final)["forces"]
    )


@pytest.mark.parametrize("as_dict", [False, True], ids=["reporter", "dict"])
@pytest.mark.parametrize("single_atom", [False, True])
def test_run_loxodynamics_reports_like_integrate(
    water_state: ts.SimState, tmp_path: Path, *, as_dict: bool, single_atom: bool
) -> None:
    """Frames land on the cadence plus the last step; extras are readable at step 0."""
    filename = tmp_path / "lox.h5"
    reporter_kwargs: dict[str, Any] = {
        "filenames": filename,
        "state_frequency": 10,
        # wall extras exist from step 0 on, NaN before the first wall
        "prop_calculators": {
            1: {"cv": lambda state: state.system_extras["loxodynamics_cv"]}
        },
    }
    trajectory_reporter = (
        reporter_kwargs if as_dict else TrajectoryReporter(**reporter_kwargs)
    )
    state = (
        ts.io.atoms_to_state([molecule("H")], DEVICE, DTYPE)
        if single_atom
        else water_state
    )
    state.rng = 0
    buffer = state.positions.new_empty(3)

    def coordinates(positions: torch.Tensor) -> torch.Tensor:
        return positions[0] if positions.requires_grad else buffer.copy_(positions[0])

    result = run_loxodynamics(
        state,
        HarmonicModel(state.positions.clone(), k=2.0)
        if single_atom
        else LennardJonesModel(
            sigma=0.5,
            epsilon=0.01,
            cutoff=4,
            retain_graph=True,
            device=DEVICE,
            dtype=DTYPE,
        ),
        coordinates if single_atom else PairDistanceDescriptor(PAIRS),
        n_steps=25,
        initial_unbiased_steps=23 if single_atom else 10,
        segment_steps=2 if single_atom else 10,
        timestep=0.0005,
        temperature=300.0,
        kappa=1e-3,
        skewencoder_config=_config(),
        trajectory_reporter=trajectory_reporter,
    )
    if isinstance(trajectory_reporter, TrajectoryReporter):
        assert not trajectory_reporter.trajectories[0].is_open
    with TorchSimTrajectory(filename, mode="r") as traj:
        assert traj.get_steps("positions").tolist() == [0, 10, 20, 25]
        assert traj.get_steps("cv").tolist() == list(range(26))
        cv = traj.get_array("cv").flatten()
    first = 24 if single_atom else 11
    assert np.isnan(cv[:first]).all()
    assert np.isfinite(cv[first:]).all()
    final = result.final_state
    assert cv.dtype == np.float32
    assert cv[-1] == np.float32(final.loxodynamics_cv.item())
    for key in ("loxodynamics_cv", "loxodynamics_wall_energy"):
        assert key not in final.atom_extras
        assert final.system_extras[key].isfinite().all()
    assert not final.positions.requires_grad
    assert not final.energy.requires_grad


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"segment_steps": 2}, "segment yields only 2"),
        ({"segment_steps": 2, "initial_unbiased_steps": 10}, "segment yields only 2"),
        ({"initial_unbiased_steps": 2}, "segment yields only 2"),
        ({"global_buffer_capacity": 0}, "global_buffer_capacity"),
        ({"global_buffer_capacity": 1}, "must hold at least"),
        ({"n_steps": 4}, "shorter than the unbiased segment"),
        ({"skewencoder_config": _config(input_dim=4)}, "input_dim"),
        ({"state": "two"}, "single system"),
        ({"atomic": True}, "per-atom energies"),
        ({"wall_offset": torch.inf}, "wall_offset"),
        ({"temperature": -1}, "temperature"),
        ({"timestep": 0}, "timestep"),
        ({"gamma": -1}, "gamma"),
        ({"kappa": 1e4}, "beyond the integrator's stability limit"),
        ({"kappa": -1.0}, "kappa=-1.0 must be positive"),
        ({"kappa": float("nan")}, "kappa=nan must be positive"),
    ],
)
def test_run_loxodynamics_rejects_bad_input(
    water_state: ts.SimState, kwargs: dict, match: str, tmp_path: Path
) -> None:
    """Invalid budgets, buffers, configs and batches fail; so does a too stiff wall."""
    state = water_state
    if kwargs.pop("state", None):
        state = ts.io.atoms_to_state([molecule("H2O")] * 2, DEVICE, DTYPE)
    model = (
        LennardJonesModel(device=DEVICE, dtype=DTYPE, per_atom_energies=True)
        if kwargs.pop("atomic", False)
        else HarmonicModel(state.positions.clone())
    )
    reporter = (
        TrajectoryReporter(filenames=tmp_path / "failed.h5", state_frequency=1)
        if "kappa" in kwargs
        else None
    )
    settings: dict[str, Any] = {
        "n_steps": 20,
        "segment_steps": 5,
        "timestep": 0.0005,
        "temperature": 300.0,
        "kappa": 1.0,
        "skewencoder_config": _config(),
    }
    with pytest.raises(ValueError, match=match):
        run_loxodynamics(
            state,
            model,
            PairDistanceDescriptor(PAIRS),
            trajectory_reporter=reporter,
            **settings | kwargs,
        )
    if reporter is not None:
        assert not reporter.trajectories[0].is_open


def test_run_loxodynamics_float32_is_reproducible(
    training_sets: list[tuple[int, int]],
) -> None:
    """A float32 run depends on state.rng alone and preserves the global RNG."""
    # an indexed device, which SumModel tells apart from the unindexed one
    device = torch.device("cpu:0")
    state = ts.io.atoms_to_state([molecule("H2O")], device, torch.float32)
    model = HarmonicModel(state.positions.clone(), device=device, dtype=torch.float32)
    results = []
    for global_seed in (1, 2):
        torch.manual_seed(global_seed)
        global_rng = torch.get_rng_state()
        state.rng = 0
        results.append(
            run_loxodynamics(
                state,
                model,
                PairDistanceDescriptor(PAIRS.to(device)),
                n_steps=20,
                segment_steps=5,
                initial_unbiased_steps=10,
                timestep=0.0005,
                temperature=300.0,
                kappa=1e-3,
                skewencoder_config=_config(),
            )
        )
        assert torch.equal(torch.get_rng_state(), global_rng)
    result, replay = results
    assert torch.equal(result.final_state.positions, replay.final_state.positions)
    for key, value in result.skewencoder.state_dict().items():
        assert torch.equal(replay.skewencoder.state_dict()[key], value), key
    # a 10-step unbiased segment, then 5-step segments, in both runs
    assert len(result.iterations) == 2
    assert training_sets == [(10, 10), (15, 5)] * 2
    assert result.global_descriptors.dtype == torch.float32
    assert result.final_state.positions.dtype == torch.float32
    assert next(result.skewencoder.parameters()).dtype == torch.float32


@needs_other_device
def test_run_loxodynamics_moves_the_state_to_the_model() -> None:
    """A state on another device than the model and descriptor runs on theirs."""
    state = ts.io.atoms_to_state([molecule("H2O")], DEVICE, torch.float32)
    assert OTHER_DEVICE is not None
    model = HarmonicModel(state.positions, device=OTHER_DEVICE, dtype=torch.float32)
    result = run_loxodynamics(
        state,
        model,
        PairDistanceDescriptor(PAIRS.to(OTHER_DEVICE)),
        n_steps=10,
        segment_steps=5,
        timestep=0.0005,
        temperature=300.0,
        kappa=1e-3,
        skewencoder_config=_config(),
    )
    assert result.final_state.device.type == OTHER_DEVICE.type
    assert len(result.iterations) == 1
