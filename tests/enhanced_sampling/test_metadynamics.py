import io
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from ase.build import molecule
from scipy.spatial.transform import Rotation
from torch.testing import assert_close

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, assert_same
from tests.enhanced_sampling.conftest import OTHER_DEVICE, needs_other_device
from tests.models.conftest import finite_difference_forces
from torch_sim.enhanced_sampling.metadynamics import LogFermiWallModel, RMSDBiasModel
from torch_sim.integrators.md import _md_output
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.recording import every, frames, in_memory, per_system, to_file


_bias = partial(RMSDBiasModel, k_push=0.1, alpha=1.0, update_interval=1, device=DEVICE)
_wall = partial(LogFermiWallModel, radius=1.0, k_wall=0.3, beta=4.0, device=DEVICE)
_nvt = partial(
    ts.integrate, integrator=ts.Integrator.nvt_langevin, timestep=0.001, temperature=300
)


def _states(*names: str) -> ts.SimState:
    return ts.io.atoms_to_state([molecule(name) for name in names], DEVICE, DTYPE)


def _perturbed(state: ts.SimState, seed: int, scale: float = 0.15) -> ts.SimState:
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(state.positions.shape, generator=gen, dtype=DTYPE).to(DEVICE)
    out = state.clone()
    out.positions = out.positions + scale * noise
    return out


@pytest.mark.parametrize(
    ("center", "radius", "k_wall", "beta"),
    [
        (None, [1.2], [0.4], [5.0]),
        ([0.2, 0.1, -0.3], [1.2], [0.4], [5.0]),
        ([[0.2, 0.1, -0.3], [1.0, 0.0, 0.5]], [1.2, 0.9], [0.4, 0.2], [5.0, 3.0]),
    ],
    ids=["origin", "shared", "per-system"],
)
def test_wall_energy_and_forces(
    center: list | None, radius: list, k_wall: list, beta: list
) -> None:
    """Wall energy follows the log-Fermi formula and forces are its gradient."""
    state = _states("CH3CH2OH", "H2O")
    state.positions += state.positions.new_tensor([1.0, -0.5, 0.3])
    radii = state.positions.new_tensor(radius)
    wall = _wall(radius=radii, k_wall=k_wall, beta=beta, center=center)
    radii.zero_()  # validated parameters are snapshots
    out = wall.forward(state)

    positions = state.positions.clone().requires_grad_()
    center_t = state.positions.new_tensor(center or [0.0, 0.0, 0.0]).reshape(-1, 3)
    dist = (positions - center_t.expand(2, 3)[state.system_idx]).norm(dim=-1)
    radius_t, k_wall_t, beta_t = (
        state.positions.new_tensor(param).expand(2)[state.system_idx]
        for param in (radius, k_wall, beta)
    )
    atom_energy = k_wall_t * torch.log1p(torch.exp(beta_t * (dist - radius_t)))
    expected = torch.stack([atom_energy[state.system_idx == idx].sum() for idx in (0, 1)])
    (grad,) = torch.autograd.grad(expected.sum(), positions)
    assert_close(out["energy"], expected, rtol=1e-13, atol=0)
    assert_close(out["forces"], -grad, rtol=1e-12, atol=1e-14)
    assert out["log_fermi_wall_energy"] is out["energy"]


def test_wall_limits(ethanol_state: ts.SimState) -> None:
    """Probe the center, interior, saturated force and softplus switch."""
    wall = _wall(radius=10, k_wall=0.5, beta=20)
    atom = _states("H")
    output = wall.forward(atom)
    atom.store_model_extras(output)
    assert atom.system_extras["log_fermi_wall_energy"] is output["energy"]
    inside = wall(ethanol_state)
    # beta * (r - radius) <= -150 for every atom, so exp(-150) bounds the energy
    assert inside["energy"].item() < 1e-60
    assert inside["forces"].abs().max() < 1e-60

    ethanol_state.positions[:, 0] += 20
    outside = wall(ethanol_state)["forces"]
    r_hat = torch.nn.functional.normalize(ethanol_state.positions)
    assert_close(outside, -0.5 * 20.0 * r_hat, rtol=1e-12, atol=0)

    # methane's carbon sits on the center, where the force is zero, not NaN
    methane = _states("CH4")
    assert not methane.positions[0].any()
    forces = _wall(radius=0.5, k_wall=0.5, beta=20)(methane)["forces"]
    assert not forces[0].any()
    assert forces[1:].norm(dim=-1).min() > 1

    # exact on both sides of beta * (r - radius) = 20, where softplus turns linear
    h2 = _states("H2")
    wall = _wall(k_wall=1, beta=10)
    for dist in (3 - 1e-9, 3 + 1e-9):
        h2.positions = h2.positions.new_tensor([[dist, 0.0, 0.0], [0.0, 0.0, 0.0]])
        arg = h2.positions.new_tensor([10.0 * (dist - 1.0), -10.0])
        exact = (arg.clamp_min(0) + torch.log1p(torch.exp(-arg.abs()))).sum()
        assert_close(wall(h2)["energy"][0], exact, rtol=1e-15, atol=0)


def _rmsd_oracle(
    current: torch.Tensor, refs: list[torch.Tensor], k_push: float, alpha: float
) -> float:
    """Bias energy of one system via scipy's proper-rotation alignment."""
    energy = 0.0
    cur = (current - current.mean(dim=0)).cpu().numpy()
    for ref in refs:
        ref_c = (ref - ref.mean(dim=0)).cpu().numpy()
        if len(cur) == 2:  # the optimal rotation is nonunique, the distance is unique
            rssd = abs(np.linalg.norm(cur) - np.linalg.norm(ref_c))
        else:
            rssd = Rotation.align_vectors(ref_c, cur)[1]
        energy += k_push * np.exp(-alpha * rssd**2 / len(cur))
    return energy


def test_rmsd_energy_matches_independent_alignment() -> None:
    """Energy matches a scipy Kabsch oracle, incl. mirror images, masks and batches."""
    base = _states("CH3CH2OH", "H2O")
    mask = torch.ones(base.n_atoms, dtype=torch.bool, device=DEVICE)
    mask[[0, 2, 9]] = False
    k_push, alpha = [0.3, 0.1], [1.3, 0.5]
    bias = _bias(
        k_push=k_push, alpha=alpha, n_refs=5, update_interval=None, atom_mask=mask
    )
    seq = [_perturbed(base, seed) for seed in range(3)]
    # A proper rotation cannot superimpose mirrored ethanol.
    mirrored = _perturbed(base, 3)
    mirrored.positions[:, 0] *= -1
    for state in seq:
        bias.push_reference(state)
    out = bias(mirrored)

    for sys_idx in range(2):
        selected = mask & (base.system_idx == sys_idx)
        expected = _rmsd_oracle(
            mirrored.positions[selected],
            [ref.positions[selected] for ref in seq],
            k_push[sys_idx],
            alpha[sys_idx],
        )
        assert out["energy"][sys_idx].item() == pytest.approx(expected, rel=1e-12)
    assert out["energy"][0] < k_push[0] * 0.9  # mirror image is not superimposable


@pytest.mark.parametrize(
    ("names", "mask_first"),
    [(("CH3CH2OH", "H2O"), True), (("CO2",), False)],
    ids=["batch-masked", "bent-CO2"],
)
def test_rmsd_forces_match_finite_differences(
    names: tuple[str, ...], *, mask_first: bool
) -> None:
    """Forces are -dE/dx on a bent molecule and zero on masked atoms."""
    # An exactly linear CO2 has an RMSD kink. Keep all three atoms and bend it.
    base = _states(*names)
    mask = torch.ones(base.n_atoms, dtype=torch.bool, device=DEVICE)
    mask[0] = not mask_first
    k_push = [0.3, 0.1][: base.n_systems]
    bias = _bias(k_push=k_push, n_refs=3, update_interval=None, atom_mask=mask)
    bias.push_reference(base)
    bias.push_reference(_perturbed(base, 1))
    state = _perturbed(base, 2, scale=0.1)
    with torch.inference_mode():
        forces = bias(state)["forces"]
    if mask_first:
        assert forces[0].abs().max() == 0  # masked atom feels no bias
    else:  # all three CO2 atoms carry a bias force
        assert (forces.norm(dim=1) > 0).all()
    # central differences with delta=1e-5 carry ~1e-10 truncation error
    assert_close(
        forces, finite_difference_forces(bias, state, step=1e-5), atol=1e-9, rtol=0
    )


def test_rmsd_full_bias_and_invariance_at_reference() -> None:
    """At a reference (moved rigidly) each system feels exactly its own k_push."""
    state = _states("CH3CH2OH", "H2O")
    bias = _bias(k_push=[0.3, 0.1], alpha=2, update_interval=None)
    bias.advance(state)
    rot = state.positions.new_tensor(
        Rotation.from_euler("xyz", [0.3, -1.2, 2.0]).as_matrix()
    )
    moved = state.clone()
    moved.positions = moved.positions @ rot.T + state.positions.new_tensor([1, -2, 3])
    out = bias(moved)
    expected = state.positions.new_tensor([0.3, 0.1])
    assert_close(out["energy"], expected, rtol=0, atol=1e-15)
    # RMSD = 0 is a stationary point of the bias
    assert out["forces"].abs().max() < 1e-12


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rmsd_stationary_system(dtype: torch.dtype) -> None:
    """No force at repeated references, even when only a neighboring system moves."""
    state = _states("CH3CH2OH", "H2O").to(dtype=dtype)
    bias = _bias(k_push=0.5, alpha=16, dtype=dtype)
    for _ in range(2):
        bias.advance(state)
    state.positions[-1, 0] += 0.1
    forces = bias(state)["forces"]
    assert torch.count_nonzero(forces[state.system_idx == 0]) == 0
    assert torch.count_nonzero(forces[state.system_idx == 1]) > 0
    state = state[0]
    state.seed(7)
    bias.reset()
    final = ts.integrate(
        state,
        bias,
        n_steps=12,
        temperature=0,
        timestep=0.001,
        integrator=ts.Integrator.nve,
    )
    assert torch.equal(final.positions, state.positions)
    assert torch.count_nonzero(final.forces) == 0


@pytest.mark.parametrize(
    ("n_refs", "update_interval", "n_steps", "deposit_steps"),
    [
        (10, 1, 4, [0, 1, 2, 3]),
        (2, 1, 4, [2, 3]),  # oldest references drop out first
        (10, 3, 7, [0, 3, 6]),  # the seed at step 0 does not count toward the phase
        (10, 3, 6, [0, 3]),
        (2, 2, 7, [4, 6]),
        (1, 1, 3, [2]),
        (10, None, 4, [0]),  # a static bias keeps only the seeding reference
    ],
)
def test_rmsd_deposition_schedule(
    ethanol_state: ts.SimState,
    n_refs: int,
    update_interval: int | None,
    n_steps: int,
    deposit_steps: list[int],
) -> None:
    """References are deposited on the documented steps, capped at n_refs and saved."""
    make_bias = partial(_bias, n_refs=n_refs, update_interval=update_interval)
    bias = make_bias()
    states = [_perturbed(ethanol_state, seed) for seed in range(n_steps)]
    with pytest.raises(ValueError, match="push_reference"):
        bias(ethanol_state)
    assert bias.refs is None
    for state in states:
        bias.advance(state)
    assert bias.refs is not None
    expected = torch.stack([states[idx].positions for idx in deposit_steps])
    assert_close(
        bias.refs, expected - expected.mean(dim=1, keepdim=True), rtol=0, atol=1e-15
    )
    # A repeat evaluation, even with a full history, must see the same potential.
    saved_steps = bias.n_steps
    repeat = bias(states[-1])
    assert bias.n_steps == saved_steps
    if n_refs == 1 and update_interval == 1:
        assert torch.count_nonzero(repeat["forces"]) == 0
    restored = make_bias()
    restored.load_state_dict(bias.state_dict())
    assert_close(restored(states[-1]), repeat, rtol=0, atol=0)
    assert restored.n_steps == saved_steps
    for idx in range(update_interval or 1):
        probe = _perturbed(ethanol_state, 100 + idx)
        restored.advance(probe)
        bias.advance(probe)
        assert_close(restored(probe), bias(probe), rtol=0, atol=0)
    assert restored.n_steps == bias.n_steps
    assert restored.refs is not None
    assert torch.equal(restored.refs, bias.refs)
    # a model keeping fewer references loads only the newest
    newest = _bias(n_refs=1)
    newest.load_state_dict(bias.state_dict())
    assert newest.refs is not None
    assert torch.equal(newest.refs, bias.refs[-1:])
    newest.advance(_perturbed(ethanol_state, 201))
    assert newest.n_steps == bias.n_steps + 1


@needs_other_device
def test_rmsd_restart_on_another_device() -> None:
    """References saved on one device continue the bias on the model's device."""
    dtype, base = torch.float32, _states("CH3CH2OH").to(dtype=torch.float32)
    bias = _bias(dtype=dtype)
    for seed in range(3):
        bias.advance(_perturbed(base, seed).to(dtype=dtype))
    buffer = io.BytesIO()
    torch.save(bias.state_dict(), buffer)
    buffer.seek(0)
    restored = _bias(dtype=dtype)
    # weights_only is passed, as torch.load warns if an import has set its override
    saved = torch.load(buffer, map_location=OTHER_DEVICE, weights_only=True)
    restored.load_state_dict(saved)
    probe = _perturbed(base, 9).to(dtype=dtype)
    assert_close(restored(probe), bias(probe), rtol=0, atol=0)


def test_rmsd_masks_and_layout(water_state: ts.SimState) -> None:
    """Reject invalid selections and require reset for a new batch."""
    state = _states("CH3CH2OH", "H2O")
    with pytest.raises(TypeError, match="atom_mask must be a boolean tensor"):
        _bias(atom_mask=torch.ones(3, dtype=torch.long))
    with pytest.raises(ValueError, match="atom_mask must have shape"):
        _bias(atom_mask=torch.ones(3, dtype=torch.bool)).push_reference(state)
    for n_water_atoms in (0, 1):
        mask = state.system_idx == 0
        mask[9 : 9 + n_water_atoms] = True
        with pytest.raises(ValueError, match=r"fewer than 2 .* system\(s\) \[1\]"):
            _bias(atom_mask=mask).push_reference(state)

    bias = _bias(update_interval=2)
    bias.advance(state)
    state.positions[0, 0] += 0.1
    bias.advance(state)
    with pytest.raises(ValueError, match="call reset"):
        bias.advance(water_state)
    assert bias.n_steps == 1
    assert bias.advance(state)["rmsd_bias_deposited"].all()
    assert bias(state)["energy"][1].item() == pytest.approx(0.2, rel=0, abs=1e-15)
    for names in (("H2O",), ("C2H4", "C2H4"), ("H2O", "CH3CH2OH"), ("CH3CH2OH", "CO2")):
        with pytest.raises(ValueError, match="call reset"):
            bias(_states(*names))
    bias.reset()
    assert (bias.refs, bias.n_steps) == (None, 0)
    fresh = _bias()
    moved = _perturbed(water_state, 0)
    for model in (bias, fresh):
        model.push_reference(water_state)
        assert model(water_state)["energy"].item() == pytest.approx(0.1, abs=1e-12)
    assert_close(bias(moved), fresh(moved), rtol=0, atol=0)

    mask = torch.tensor([False, True, True, False, False], device=DEVICE)
    original, changed = [
        _bias(k_push=1, atom_mask=selection) for selection in (mask, mask.roll(1))
    ]
    original.push_reference(_states("CH4"))
    with pytest.raises(ValueError, match="atom_mask"):
        changed.load_state_dict(original.state_dict())
    # An unselected new system can leave all selected indices and elements intact.
    split = _states("H2", "H2")
    masked = _bias(k_push=1, update_interval=2, atom_mask=split.system_idx == 0)
    masked.push_reference(
        ts.io.atoms_to_state([molecule("H2") + molecule("H2")], DEVICE, DTYPE)
    )
    with pytest.raises(ValueError, match="call reset"):
        _md_output(split, masked, initial=False)
    assert masked.n_steps == 0


def test_deposition_settings() -> None:
    """Require a positive integer capacity and an explicit, valid interval."""
    for capacity, interval in ((0, 1), (10, 0), (1.5, 1), (1, float("nan"))):
        with pytest.raises(ValueError, match="must be >= 1"):
            _bias(n_refs=capacity, update_interval=interval)
    with pytest.raises(TypeError, match="update_interval"):
        RMSDBiasModel(0.1, 1.0)  # ty: ignore[missing-argument]


@pytest.mark.parametrize(
    "label",
    [
        "forces",
        "positions",
        "momenta",
        "_rng_streams",
        "energy_floor",
        "rmsd_bias_n_refs",
        "trial_energy",
        "charge",
        "partial_charges",
        "loxodynamics_cv",
        "loxodynamics_wall_energy",
    ],
)
def test_reserved_bias_label(label: str) -> None:
    """A bias energy cannot overwrite state, model inputs or integrated quantities."""
    with pytest.raises(ValueError, match="energy_label"):
        RMSDBiasModel(1, 1, update_interval=None, energy_label=label)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"k_push": torch.ones(1, 2)}, "one-dimensional"),
        ({"alpha": -1}, "alpha must be positive"),
        ({"k_push": -0.1}, "k_push must be positive"),
        ({"k_push": [0.1, torch.nan]}, "k_push must be positive"),
        ({"k_push": [0.1, 0.2]}, "k_push has 2 values"),
    ],
)
def test_invalid_bias(kwargs: dict, match: str) -> None:
    """Require one positive, finite Gaussian height and width per system."""
    with pytest.raises(ValueError, match=match):
        _bias(**kwargs).push_reference(_states("H2O"))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"energy_label": "stress"}, "energy_label"),
        ({"k_wall": torch.inf}, "k_wall"),
        ({"k_wall": -0.3}, "k_wall must be"),
        ({"beta": [4, 0]}, "beta must be"),
        ({"radius": 0}, "radius must be"),
        ({"center": [0, torch.nan, 0]}, "center must be finite"),
        ({"radius": [1, 2]}, "radius has 2 values for 1 systems"),
        *[
            ({"center": center}, r"center must have shape \[3\] or \[n_systems, 3\]")
            for center in ([0, 0, 0, 9, 9, 9], torch.zeros(1, 2, 3))
        ],
    ],
)
def test_invalid_wall(kwargs: dict, match: str) -> None:
    """Each system needs a single center, strength, steepness and radius."""
    with pytest.raises(ValueError, match=match):
        _wall(**kwargs)(_states("H2O"))


@pytest.mark.parametrize(
    "make_model",
    [_wall, partial(_bias, k_push=[0.2, 0.1, 0.3], alpha=[1.5, 0.7, 1.0])],
    ids=["wall", "rmsd"],
)
def test_batched_matches_single_systems(make_model: Callable[[], ModelInterface]) -> None:
    """Energies and forces follow the state dtype and are independent across systems."""
    batch = _states("CH3CH2OH", "H2O", "CO2")
    moves = [_perturbed(batch, seed) for seed in range(3)]
    model = make_model()
    first = moves[0].to(dtype=torch.float32)
    if isinstance(model, RMSDBiasModel):
        model.push_reference(first)
    out = model(first)
    assert out["energy"].dtype == out["forces"].dtype == torch.float32
    if isinstance(model, RMSDBiasModel):
        assert torch.count_nonzero(out["forces"]) == 0

    def last_output(idx: int | None = None) -> dict[str, torch.Tensor]:
        model = make_model()
        if idx is not None and isinstance(model, RMSDBiasModel):
            model.k_push = model.k_push[idx : idx + 1]
            model.alpha = model.alpha[idx : idx + 1]
        for moved in moves:
            current = moved if idx is None else moved[idx]
            if isinstance(model, RMSDBiasModel):
                model.advance(current)
            out = model(current)
        return out

    batched = last_output()
    for idx in range(batch.n_systems):
        single = last_output(idx)
        # Single-system matmul and batched index_add reduce in different orders.
        energies = batched["energy"][idx : idx + 1]
        forces = batched["forces"][batch.system_idx == idx]
        assert_close(single["energy"], energies, rtol=0, atol=1e-13)
        assert_close(single["forces"], forces, rtol=0, atol=1e-13)


def test_rmsd_diagnostic_collision(ethanol_state: ts.SimState) -> None:
    """Fail atomically if a diagnostic would overwrite another component's output."""
    bias = _bias(update_interval=2, energy_label="cv")
    wall = _wall(k_wall=0.1, beta=2, energy_label="cv_n_refs")
    with pytest.raises(ValueError, match="cv_n_refs"):
        _md_output(ethanol_state, SumModel(bias, wall), initial=True)
    assert bias.refs is None
    bias.push_reference(ethanol_state)
    wrong = _bias(alpha=[1, 2], update_interval=2)
    wrong.load_state_dict(bias.state_dict())
    with pytest.raises(ValueError, match="alpha has 2 values"):
        wrong(ethanol_state)


@pytest.mark.parametrize(
    "integrator", [kind for kind in ts.Integrator if kind.startswith("npt_")]
)
def test_npt_rejects_bias_before_seeding(
    integrator: ts.Integrator, si_sim_state: ts.SimState, tmp_path: Path
) -> None:
    """Reject a stress-free bias before mutating its history or opening files."""
    bias = _bias()
    filename = tmp_path / "existing.h5"
    filename.write_bytes(b"earlier run")
    with pytest.raises(ValueError, match="stress"):
        ts.integrate(
            si_sim_state,
            bias,
            integrator=integrator,
            external_pressure=0.0,
            n_steps=0,
            temperature=300,
            timestep=0.001,
            trajectory=to_file(filename, frames(every=100)),
        )
    assert bias.refs is None
    assert filename.read_bytes() == b"earlier run"


def test_nvt_with_wall_and_rmsd_bias(ethanol_state: ts.SimState) -> None:
    """Under SumModel the state energy is the sum of the labelled bias energies."""
    lj_model = LennardJonesModel(sigma=2.0, epsilon=0.01, cutoff=5.0, device=DEVICE)
    wall = _wall(radius=1.5, beta=10)
    bias = _bias(alpha=1.5, update_interval=2)
    ethanol_state.seed(0)
    model = SumModel(lj_model, wall, bias)
    final = _nvt(ethanol_state, model, n_steps=10)
    # Seed, then deposits at steps 2, 4, ..., 10.
    assert bias.refs is not None
    assert len(bias.refs) == 6
    assert final.rmsd_bias_energy.item() > 0
    assert torch.equal(final.log_fermi_wall_energy, wall(final)["energy"])
    expected = lj_model(final)["energy"] + final.log_fermi_wall_energy
    assert torch.equal(final.energy, expected + final.rmsd_bias_energy)
    # Neither a resume nor a displaced recording probe may advance the history.
    events = []

    def probe(state: ts.SimState) -> torch.Tensor:
        events.append((state.rmsd_bias_n_refs.item(), state.rmsd_bias_deposited.item()))
        return model(_perturbed(state, 11))["energy"]

    bias.reset()
    resumed = ethanol_state
    for _ in range(2):
        recording = in_memory(every(1, per_system(probe)))
        resumed = _nvt(resumed, model, n_steps=5, trajectory=recording)
    assert events == [
        (1 + step // 2, step % 2 == 0) for step in [*range(6), *range(5, 11)]
    ]
    assert bias.n_steps == 10
    # The wall takes up momentum, which the molecule and its bias would conserve.
    for forces, conserved in ((model, 0), (SumModel(lj_model, bias), 3)):
        n_dof = 3 * final.n_atoms - conserved
        vrescale = ts.nvt_vrescale_init(final, forces, kT=0.026)
        assert vrescale.get_number_of_degrees_of_freedom().item() == n_dof
        nose_hoover = ts.nvt_nose_hoover_init(final, forces, kT=0.026, dt=0.01)
        assert nose_hoover.get_number_of_degrees_of_freedom().item() == n_dof
        assert nose_hoover.chain.degrees_of_freedom.item() == n_dof
    for name in ("positions", "momenta", "energy", "forces"):
        assert_same(getattr(resumed, name), getattr(final, name), name)


@pytest.mark.parametrize("history", [False, True])
def test_bias_requires_original_batch(
    monkeypatch: pytest.MonkeyPatch, *, history: bool
) -> None:
    """Autobatching must never apply a different system's wall or references."""
    wall = _wall(radius=1.0 if history else [0.4, 1.8], k_wall=0.1)
    model = (
        SumModel(wall, _bias(k_push=0.4, alpha=2, update_interval=2)) if history else wall
    )
    # Dataclass models can be unhashable. The guard must not traverse modules().
    monkeypatch.setattr(type(model), "__hash__", None)
    batcher = ts.Batching(max_atoms=25)
    batch = _states("H2O", "CH3CH2OH")
    with pytest.raises(ValueError, match="autobatch"):
        _nvt(batch, model, n_steps=0, batching=batcher)
    for state, autobatch in ((batch, None), (_states("H2O"), ts.Batching())):
        with pytest.raises(ValueError, match="original system order"):
            ts.optimize(
                state,
                model,
                optimizer=ts.Optimizer.fire,
                max_steps=0,
                batching=autobatch,
            )
