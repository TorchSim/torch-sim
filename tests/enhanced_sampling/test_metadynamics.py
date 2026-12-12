import io
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from ase.build import molecule
from scipy.spatial.transform import Rotation

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from tests.enhanced_sampling.conftest import OTHER_DEVICE, fd_forces, needs_other_device
from torch_sim.enhanced_sampling.metadynamics import LogFermiWallModel, RMSDBiasModel
from torch_sim.integrators.md import _md_output
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.trajectory import TrajectoryReporter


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
    state.positions = state.positions + state.positions.new_tensor([1.0, -0.5, 0.3])
    radii = state.positions.new_tensor(radius)
    wall = LogFermiWallModel(
        radius=radii, k_wall=k_wall, beta=beta, center=center, device=DEVICE
    )
    radii.zero_()  # validated parameters are snapshots
    out = wall(state)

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
    # analytic and autograd paths share the formula, so only round-off separates them
    torch.testing.assert_close(out["energy"], expected, rtol=1e-13, atol=0)
    torch.testing.assert_close(out["forces"], -grad, rtol=1e-12, atol=1e-14)
    assert out["log_fermi_wall_energy"] is out["energy"]


def test_wall_negligible_inside_and_restoring_outside() -> None:
    """Atoms well inside feel nothing; atoms outside are pulled back to the center."""
    state = _states("CH3CH2OH")
    wall = LogFermiWallModel(radius=10.0, k_wall=0.5, beta=20.0, device=DEVICE)
    atom = _states("H")
    output = wall(atom)
    atom.store_model_extras(output)
    assert atom.system_extras["log_fermi_wall_energy"] is output["energy"]
    inside = wall(state)
    # beta * (r - radius) <= -150 for every atom, so exp(-150) bounds the energy
    assert inside["energy"].item() < 1e-60
    assert inside["forces"].abs().max() < 1e-60

    state.positions = state.positions + state.positions.new_tensor([20.0, 0.0, 0.0])
    outside = wall(state)["forces"]
    # deep outside the force saturates at k_wall * beta along -r_hat
    r_hat = state.positions / state.positions.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(outside, -0.5 * 20.0 * r_hat, rtol=1e-12, atol=0)

    # methane's carbon sits on the center, where the force is zero, not NaN
    methane = _states("CH4")
    assert not methane.positions[0].any()
    forces = LogFermiWallModel(radius=0.5, k_wall=0.5, beta=20.0, device=DEVICE)(methane)[
        "forces"
    ]
    assert not forces[0].any()
    assert forces[1:].norm(dim=-1).min() > 1

    # exact on both sides of beta * (r - radius) = 20, where softplus turns linear
    h2 = _states("H2")
    wall = LogFermiWallModel(radius=1.0, k_wall=1.0, beta=10.0, device=DEVICE)
    for dist in (3 - 1e-9, 3 + 1e-9):
        h2.positions = h2.positions.new_tensor([[dist, 0.0, 0.0], [0.0, 0.0, 0.0]])
        arg = h2.positions.new_tensor([10.0 * (dist - 1.0), -10.0])
        exact = (arg.clamp_min(0) + torch.log1p(torch.exp(-arg.abs()))).sum()
        torch.testing.assert_close(wall(h2)["energy"][0], exact, rtol=1e-15, atol=0)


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
    bias = RMSDBiasModel(
        k_push, alpha, n_refs=5, update_interval=None, atom_mask=mask, device=DEVICE
    )
    seq = [_perturbed(base, seed) for seed in range(3)]
    # the mirror image of ethanol cannot be rotated onto it: an alignment that
    # allowed reflections would report RMSD 0 and the full k_push
    mirrored = _perturbed(base, 3)
    mirrored.positions[:, 0] *= -1
    for state in seq:
        bias.push_reference(state)
    out = bias(mirrored)

    refs = [state.positions[mask] for state in seq]
    idx = base.system_idx[mask]
    for sys_idx in range(2):
        expected = _rmsd_oracle(
            mirrored.positions[mask][idx == sys_idx],
            [ref[idx == sys_idx] for ref in refs],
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
    # a static bias: no deposits during the FD sweep
    bias = RMSDBiasModel(
        k_push, 1.0, n_refs=3, update_interval=None, atom_mask=mask, device=DEVICE
    )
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
    torch.testing.assert_close(forces, fd_forces(bias, state), atol=1e-9, rtol=0)


def test_rmsd_full_bias_and_invariance_at_reference() -> None:
    """At a reference (moved rigidly) each system feels exactly its own k_push."""
    state = _states("CH3CH2OH", "H2O")
    bias = RMSDBiasModel([0.3, 0.1], 2.0, update_interval=None, device=DEVICE)
    bias.advance(state)
    rot = state.positions.new_tensor(
        Rotation.from_euler("xyz", [0.3, -1.2, 2.0]).as_matrix()
    )
    moved = state.clone()
    moved.positions = moved.positions @ rot.T + state.positions.new_tensor(
        [1.0, -2.0, 3.0]
    )
    out = bias(moved)
    torch.testing.assert_close(out["energy"], state.positions.new_tensor([0.3, 0.1]))
    # RMSD = 0 is a stationary point of the bias
    assert out["forces"].abs().max() < 1e-12


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rmsd_stationary_system(dtype: torch.dtype) -> None:
    """No force at repeated references, even when only a neighboring system moves."""
    state = _states("CH3CH2OH", "H2O").to(dtype=dtype)
    bias = RMSDBiasModel(0.5, 16, update_interval=1, device=DEVICE, dtype=dtype)
    for _ in range(2):
        bias.advance(state)
    state.positions[-1, 0] += 0.1
    forces = bias(state)["forces"]
    assert torch.count_nonzero(forces[state.system_idx == 0]) == 0
    assert torch.count_nonzero(forces[state.system_idx == 1]) > 0
    state = state[0]
    state.rng = 7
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
    n_refs: int, update_interval: int | None, n_steps: int, deposit_steps: list[int]
) -> None:
    """References are deposited on the documented steps, capped at n_refs and saved."""
    base = _states("CH3CH2OH")
    bias = RMSDBiasModel(
        0.1, 1.0, n_refs=n_refs, update_interval=update_interval, device=DEVICE
    )
    states = [_perturbed(base, seed) for seed in range(n_steps)]
    with pytest.raises(ValueError, match="push_reference"):
        bias(base)
    assert bias.refs is None
    for state in states:
        bias.advance(state)
    assert bias.refs is not None
    expected = torch.stack(
        [
            states[idx].positions - states[idx].positions.mean(dim=0)
            for idx in deposit_steps
        ]
    )
    torch.testing.assert_close(bias.refs, expected, rtol=0, atol=1e-15)
    # A repeat evaluation, even with a full history, must see the same potential.
    saved_steps = bias.n_steps
    repeat = bias(states[-1])
    assert bias.n_steps == saved_steps
    if n_refs == 1 and update_interval == 1:
        torch.testing.assert_close(
            repeat["forces"], torch.zeros_like(repeat["forces"]), atol=1e-14, rtol=0
        )
    # state_dict carries the references and the deposition phase
    restored = RMSDBiasModel(
        0.1, 1.0, n_refs=n_refs, update_interval=update_interval, device=DEVICE
    )
    restored.load_state_dict(bias.state_dict())
    torch.testing.assert_close(restored(states[-1]), repeat, rtol=0, atol=0)
    assert restored.n_steps == saved_steps
    for probe in (_perturbed(base, 100 + idx) for idx in range(update_interval or 1)):
        restored.advance(probe)
        bias.advance(probe)
        torch.testing.assert_close(restored(probe), bias(probe), rtol=0, atol=0)
    assert restored.n_steps == bias.n_steps
    assert restored.refs is not None
    assert torch.equal(restored.refs, bias.refs)
    # a model keeping fewer references loads only the newest
    newest = RMSDBiasModel(0.1, 1.0, n_refs=1, update_interval=1, device=DEVICE)
    newest.load_state_dict(bias.state_dict())
    assert newest.refs is not None
    assert torch.equal(newest.refs, bias.refs[-1:])
    newest.advance(_perturbed(base, 201))
    assert newest.n_steps == bias.n_steps + 1


@needs_other_device
def test_rmsd_restart_on_another_device() -> None:
    """References saved on one device continue the bias on the model's device."""
    dtype, base = torch.float32, _states("CH3CH2OH").to(dtype=torch.float32)
    bias = RMSDBiasModel(0.1, 1.0, update_interval=1, device=DEVICE, dtype=dtype)
    for seed in range(3):
        bias.advance(_perturbed(base, seed).to(dtype=dtype))
    buffer = io.BytesIO()
    torch.save(bias.state_dict(), buffer)
    buffer.seek(0)
    restored = RMSDBiasModel(0.1, 1.0, update_interval=1, device=DEVICE, dtype=dtype)
    restored.load_state_dict(torch.load(buffer, map_location=OTHER_DEVICE))
    probe = _perturbed(base, 9).to(dtype=dtype)
    torch.testing.assert_close(restored(probe), bias(probe), rtol=0, atol=0)


def test_rmsd_rejects_bad_masks_batches_and_settings() -> None:
    """Reject invalid selections, changed layouts and invalid deposition counts."""
    state = _states("CH3CH2OH", "H2O")
    with pytest.raises(TypeError, match="atom_mask must be a boolean tensor"):
        RMSDBiasModel(
            0.1, 1.0, update_interval=1, atom_mask=torch.ones(3, dtype=torch.long)
        )
    with pytest.raises(ValueError, match="atom_mask must have shape"):
        RMSDBiasModel(
            0.1, 1, update_interval=1, atom_mask=torch.ones(3, dtype=torch.bool)
        ).push_reference(state)
    for n_water_atoms in (0, 1):
        mask = state.system_idx == 0
        mask[9 : 9 + n_water_atoms] = True  # ethanol has 9 atoms
        with pytest.raises(ValueError, match=r"fewer than 2 .* system\(s\) \[1\]"):
            RMSDBiasModel(
                0.1, 1.0, update_interval=1, atom_mask=mask, device=DEVICE
            ).push_reference(state)

    bias = RMSDBiasModel(0.1, 1.0, update_interval=1, device=DEVICE)
    bias.advance(state)
    state.positions[0, 0] += 0.1
    bias.advance(state)
    assert bias(state)["energy"][1].item() == pytest.approx(0.2, rel=0, abs=1e-15)
    # fewer atoms, the same 12 atoms split 6 + 6, the systems swapped and
    # another molecule of water's size
    for names in (
        ("H2O",),
        ("C2H4", "C2H4"),
        ("H2O", "CH3CH2OH"),
        ("CH3CH2OH", "CO2"),
    ):
        with pytest.raises(ValueError, match="call reset"):
            bias(_states(*names))
    bias.reset()
    assert (bias.refs, bias.n_steps) == (None, 0)
    fresh = RMSDBiasModel(0.1, 1.0, update_interval=1, device=DEVICE)
    moved = _perturbed(_states("H2O"), 0)
    for model in (bias, fresh):
        model.push_reference(_states("H2O"))
        assert model(_states("H2O"))["energy"].item() == pytest.approx(0.1, abs=1e-12)
    torch.testing.assert_close(bias(moved), fresh(moved), rtol=0, atol=0)

    mask = torch.tensor([False, True, True, False, False], device=DEVICE)
    original, changed = [
        RMSDBiasModel(1, 1, update_interval=1, atom_mask=selection, device=DEVICE)
        for selection in (mask, mask.roll(1))
    ]
    original.push_reference(_states("CH4"))
    with pytest.raises(ValueError, match="atom_mask"):
        changed.load_state_dict(original.state_dict())
    # An unselected new system can leave all selected indices and elements intact.
    split = _states("H2", "H2")
    masked = RMSDBiasModel(
        1, 1, update_interval=2, atom_mask=split.system_idx == 0, device=DEVICE
    )
    masked.push_reference(
        ts.io.atoms_to_state([molecule("H2") + molecule("H2")], DEVICE, DTYPE)
    )
    with pytest.raises(ValueError, match="call reset"):
        _md_output(split, masked, initial=False)
    assert masked.n_steps == 0
    for n_refs, interval in ((0, 1), (10, 0), (1.5, 1), (1, float("nan"))):
        with pytest.raises(ValueError, match="must be >= 1"):
            RMSDBiasModel(0.1, 1.0, n_refs=n_refs, update_interval=interval)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="update_interval"):
        RMSDBiasModel(0.1, 1.0)  # ty: ignore[missing-argument]


@pytest.mark.parametrize(
    "label",
    [
        "forces",
        "positions",
        "momenta",
        "_rng",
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
    """Gaussian heights and widths must be positive finite scalars per system."""
    settings: dict[str, Any] = {
        "k_push": 0.1,
        "alpha": 1.0,
        "update_interval": 1,
        "device": DEVICE,
    }
    with pytest.raises(ValueError, match=match):
        RMSDBiasModel(**settings | kwargs).push_reference(_states("H2O"))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"energy_label": "stress"}, "energy_label"),
        ({"k_wall": torch.inf}, "k_wall"),
        ({"k_wall": -0.3}, "k_wall must be"),
        ({"beta": [4, 0]}, "beta must be"),
        ({"radius": 0}, "radius must be"),
        ({"radius": [1, 2]}, "radius has 2 values for 1 systems"),
        *[
            ({"center": center}, r"center must have shape \[3\] or \[n_systems, 3\]")
            for center in ([0, 0, 0, 9, 9, 9], torch.zeros(1, 2, 3))
        ],
    ],
)
def test_invalid_wall(kwargs: dict, match: str) -> None:
    """Each system needs a single center, strength, steepness and radius."""
    settings: dict[str, Any] = {"radius": 1, "k_wall": 0.3, "beta": 4, "device": DEVICE}
    with pytest.raises(ValueError, match=match):
        LogFermiWallModel(**settings | kwargs)(_states("H2O"))


@pytest.mark.parametrize(
    "make_model",
    [
        lambda: LogFermiWallModel(radius=1.0, k_wall=0.3, beta=4.0, device=DEVICE),
        lambda: RMSDBiasModel(
            [0.2, 0.1, 0.3], [1.5, 0.7, 1.0], update_interval=1, device=DEVICE
        ),
    ],
    ids=["wall", "rmsd"],
)
def test_batched_matches_single_systems(make_model: Callable[[], ModelInterface]) -> None:
    """A batch gives each system the energy and forces it gets on its own, in the
    state's dtype."""
    moves = [_perturbed(_states("CH3CH2OH", "H2O", "CO2"), seed) for seed in range(3)]
    # the float64 parameters follow a float32 state, also on the seeding call
    model = make_model()
    first = moves[0].to(dtype=torch.float32)
    if isinstance(model, RMSDBiasModel):
        model.push_reference(first)
    out = model(first)
    assert out["energy"].dtype == out["forces"].dtype == torch.float32
    if isinstance(model, RMSDBiasModel):
        assert torch.count_nonzero(out["forces"]) == 0

    def last_output(model: ModelInterface, idx: int | None) -> dict[str, torch.Tensor]:
        for moved in moves:
            current = moved if idx is None else moved[idx]
            if isinstance(model, RMSDBiasModel):
                model.advance(current)
            out = model(current)
        return out

    batched = last_output(make_model(), None)
    for idx in range(3):
        model = make_model()
        if isinstance(model, RMSDBiasModel):  # keep each system's own parameters
            model.k_push = model.k_push[idx : idx + 1]
            model.alpha = model.alpha[idx : idx + 1]
        single = last_output(model, idx)
        atoms = moves[0].system_idx == idx
        torch.testing.assert_close(single["energy"], batched["energy"][idx : idx + 1])
        torch.testing.assert_close(single["forces"], batched["forces"][atoms])


def test_rmsd_diagnostic_collision(ethanol_state: ts.SimState) -> None:
    """Fail atomically if a diagnostic would overwrite another component's output."""
    bias = RMSDBiasModel(0.1, 1, update_interval=2, device=DEVICE, energy_label="cv")
    wall = LogFermiWallModel(
        1, k_wall=0.1, beta=2, energy_label="cv_n_refs", device=DEVICE
    )
    with pytest.raises(ValueError, match="cv_n_refs"):
        _md_output(ethanol_state, SumModel(bias, wall), initial=True)
    assert bias.refs is None
    bias.push_reference(ethanol_state)
    wrong = RMSDBiasModel(0.1, [1, 2], update_interval=2, device=DEVICE)
    wrong.load_state_dict(bias.state_dict())
    with pytest.raises(ValueError, match="alpha has 2 values"):
        wrong(ethanol_state)


def test_nvt_with_wall_and_rmsd_bias(ethanol_state: ts.SimState) -> None:
    """Under SumModel the state energy is the sum of the labelled bias energies."""
    lj_model = LennardJonesModel(sigma=2.0, epsilon=0.01, cutoff=5.0, device=DEVICE)
    wall = LogFermiWallModel(radius=1.5, k_wall=0.3, beta=10.0, device=DEVICE)
    bias = RMSDBiasModel(0.1, 1.5, update_interval=2, device=DEVICE)
    ethanol_state.rng = 0
    model = SumModel(lj_model, wall, bias)
    final = ts.integrate(
        system=ethanol_state,
        model=model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=10,
        timestep=0.001,
        temperature=300,
    )
    # Seed, then deposits at steps 2, 4, ..., 10.
    assert bias.refs is not None
    assert len(bias.refs) == 6
    assert final.rmsd_bias_energy.item() > 0
    torch.testing.assert_close(final.log_fermi_wall_energy, wall(final)["energy"])
    torch.testing.assert_close(
        final.energy,
        lj_model(final)["energy"] + final.log_fermi_wall_energy + final.rmsd_bias_energy,
    )
    # Neither a resume nor a displaced reporter probe may advance the history.
    events = []

    def probe(state: ts.SimState, model: ModelInterface) -> torch.Tensor:
        events.append((state.rmsd_bias_n_refs.item(), state.rmsd_bias_deposited.item()))
        return model(_perturbed(state, 11))["energy"]

    bias.reset()
    resumed = ethanol_state
    for _ in range(2):
        resumed = ts.integrate(
            resumed,
            model,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=5,
            timestep=0.001,
            temperature=300,
            trajectory_reporter=TrajectoryReporter(
                None, prop_calculators={1: {"probe": probe}}
            ),
        )
    assert events == [
        (1 + step // 2, step % 2 == 0) for step in [*range(6), *range(5, 11)]
    ]
    assert bias.n_steps == 10
    for name in ("positions", "momenta", "energy", "forces"):
        assert torch.equal(getattr(resumed, name), getattr(final, name)), name


@pytest.mark.parametrize("history", [False, True])
def test_bias_requires_original_batch(
    monkeypatch: pytest.MonkeyPatch, *, history: bool
) -> None:
    """Autobatching must never apply a different system's wall or references."""
    wall = LogFermiWallModel(
        1.0 if history else [0.4, 1.8], k_wall=0.1, beta=4, device=DEVICE
    )
    model = (
        SumModel(wall, RMSDBiasModel(0.4, 2.0, update_interval=2, device=DEVICE))
        if history
        else wall
    )
    # Dataclass models can be unhashable. The guard must not traverse modules().
    monkeypatch.setattr(type(model), "__hash__", None)
    batcher = ts.BinningAutoBatcher(
        model, memory_scales_with="n_atoms", max_memory_scaler=25
    )
    with pytest.raises(ValueError, match="autobatch"):
        ts.integrate(
            _states("H2O", "CH3CH2OH"),
            model,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=0,
            timestep=0.001,
            temperature=300,
            autobatcher=batcher,
        )
    for state, autobatch in ((_states("H2O", "CH3CH2OH"), False), (_states("H2O"), True)):
        with pytest.raises(ValueError, match="original system order"):
            ts.optimize(
                state,
                model,
                optimizer=ts.Optimizer.fire,
                max_steps=0,
                autobatcher=autobatch,
            )
