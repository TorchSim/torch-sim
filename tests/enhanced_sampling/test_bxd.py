from itertools import groupby, pairwise
from pathlib import Path
from typing import Any

import pytest
import torch
from ase.build import bulk, molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from tests.enhanced_sampling.conftest import HarmonicModel, StateLog
from torch_sim.constraints import Constraint, FixAtoms, FixCom
from torch_sim.enhanced_sampling import LogFermiWallModel, RMSDBiasModel
from torch_sim.integrators import bxd
from torch_sim.integrators.bxd import (
    BoxedMDState,
    bxd_langevin_init,
    bxd_langevin_step,
    velocity_inversion,
)
from torch_sim.integrators.md import MDState
from torch_sim.integrators.nvt import nvt_langevin_init
from torch_sim.models.interface import ModelInterface, SerialSumModel, SumModel
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.recording import every, frames, in_memory, per_system, to_file
from torch_sim.trajectory import TorchSimTrajectory


SETTINGS = {"timestep": 0.001, "temperature": 300}
NVT: dict[str, Any] = SETTINGS | {"integrator": ts.Integrator.nvt_langevin}
BXD: dict[str, Any] = SETTINGS | {
    "integrator": ts.Integrator.bxd_langevin,
    "window_steps": 2,
}


def _bxd(state: ts.SimState, model: ModelInterface, **kwargs: Any) -> BoxedMDState:
    return ts.integrate(state, model, **BXD | kwargs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_velocity_inversion_is_an_elastic_reflection(dtype: torch.dtype) -> None:
    """Per system: flips F.v, keeps kinetic energy, is an involution, no-op for F=0."""
    gen = torch.Generator().manual_seed(0)
    momenta, forces = torch.randn(2, 9, 3, generator=gen, dtype=dtype)
    forces[4:6] *= 1e-25  # the force direction is independent of its scale
    forces[6:] = 0  # the third system feels no force
    masses = torch.rand(9, generator=gen, dtype=dtype) + 0.5
    system_idx = torch.tensor([0] * 4 + [1] * 2 + [2] * 3)
    inv_mass = 1 / masses.unsqueeze(-1)
    reflected = velocity_inversion(momenta, forces, masses, system_idx, 3)

    def per_system(values: torch.Tensor) -> torch.Tensor:
        return torch.zeros(3, dtype=dtype).index_add(0, system_idx, values.sum(-1))

    def f_dot_v(mom: torch.Tensor) -> torch.Tensor:
        return per_system(forces * mom * inv_mass)

    tol = 32 * torch.finfo(dtype).eps
    torch.testing.assert_close(f_dot_v(reflected), -f_dot_v(momenta), rtol=tol, atol=0)
    kinetic = per_system(momenta.pow(2) * inv_mass)
    torch.testing.assert_close(
        per_system(reflected.pow(2) * inv_mass), kinetic, rtol=tol, atol=0
    )
    torch.testing.assert_close(
        velocity_inversion(reflected, forces, masses, system_idx, 3),
        momenta,
        rtol=tol,
        atol=tol,
    )
    assert torch.equal(reflected[6:], momenta[6:])


@pytest.mark.parametrize(
    ("window_steps", "shift", "match"),
    [
        (0, 0, "window_steps=0 must be >= 1"),
        (1.5, 0, "window_steps=1.5 must be >= 1"),
        (True, 0, "window_steps=True must be >= 1"),
        (2, torch.nan, r"system\(s\) \[0\] reached the non-finite .* \[nan\]"),
        (2, 1e200, r"system\(s\) \[0\] reached the non-finite .* \[inf\]"),
    ],
)
def test_bxd_rejects_bad_input(
    ethanol_state: ts.SimState, window_steps: float, shift: float, match: str
) -> None:
    """Require a positive integer window and finite energies."""
    model = HarmonicModel(ethanol_state.positions + shift)
    with pytest.raises(ValueError, match=match):
        _bxd(ethanol_state, model, n_steps=3, window_steps=window_steps)


@pytest.mark.parametrize("window_steps", [1, 3])
def test_bxd_ratchets_the_floor(
    harmonic_model: HarmonicModel,
    ethanol_state: ts.SimState,
    state_log: StateLog,
    window_steps: int,
) -> None:
    """Real dynamics place rising floors that the energy never drops below."""
    ethanol_state.rng = 2
    final = _bxd(
        ethanol_state,
        harmonic_model,
        n_steps=300,
        window_steps=window_steps,
        temperature=500,
        trajectory=state_log.recording,
    )
    assert state_log.steps == list(range(301))
    # an undone step reports the restored positions, which thus repeat
    n_repeats = sum(
        torch.equal(prev.positions, cur.positions)
        for prev, cur in pairwise(state_log.states)
    )
    assert final.n_rejected.item() == n_repeats >= 1
    floors = torch.cat([state.energy_floor for state in state_log.states]).unique()
    floors = floors[torch.isfinite(floors)]  # sorted, the -inf before the first dropped
    assert final.n_floors.item() == len(floors) >= 5
    assert final.energy_floor.item() == floors[-1].item()
    energies = torch.cat([state.energy for state in state_log.states])
    for floor in floors:
        # each floor is a visited energy (a window maximum), placed by the next
        # step that beats it and never undercut afterwards
        visit = int(torch.nonzero(energies == floor)[0])
        placed = visit + int(torch.nonzero(energies[visit:] > floor)[0])
        assert (energies[placed:] >= floor).all()
    # integrating the state again continues its run under the same floor
    resumed = bxd_langevin_init(final, harmonic_model, kT=0.03)
    for name in bxd._BXD_FIELDS:
        actual, expected = getattr(resumed, name), getattr(final, name)
        assert torch.equal(actual, expected), name
        assert actual.data_ptr() != expected.data_ptr(), name
    final.rng = 3
    more = _bxd(final, harmonic_model, n_steps=20, window_steps=window_steps)
    for key in ("energy_floor", "n_floors", "n_rejected"):
        assert getattr(more, key).item() >= getattr(final, key).item(), key
    for key, value in (
        ("energy", final.energy_floor.item() - 1),
        ("energy", torch.nan),
        ("energy_floor", torch.nan),
    ):
        invalid = final.clone()
        getattr(invalid, key).fill_(value)
        with pytest.raises(ValueError, match="start below"):
            bxd_langevin_step(
                invalid, harmonic_model, dt=0.01, kT=0.03, window_steps=window_steps
            )
    shallower = HarmonicModel(harmonic_model.centers, k=0.1)
    with pytest.raises(ValueError, match=r"system\(s\) \[0\] start below"):
        _bxd(final, shallower, n_steps=1, window_steps=window_steps)


def test_bxd_requires_static_bias(
    ethanol_state: ts.SimState, harmonic_model: HarmonicModel
) -> None:
    """Reject dynamic potentials before even seeding a nested history, also on resume."""
    static = RMSDBiasModel(0.1, 1, update_interval=None, device=DEVICE)
    dynamic = RMSDBiasModel(0.1, 1, update_interval=2, device=DEVICE)
    model = SumModel(harmonic_model, static)
    nested = SerialSumModel(model, dynamic)
    ethanol_state.rng = 2
    boxed = _bxd(ethanol_state, model, n_steps=3, window_steps=1)
    assert boxed.rmsd_bias_n_refs.item() == 1
    for start in (ethanol_state, boxed):
        with pytest.raises(ValueError, match="static potential"):
            _bxd(start, nested, n_steps=0)
    with pytest.raises(ValueError, match="static potential"):
        bxd_langevin_step(boxed, nested, dt=0.01, kT=0.03, window_steps=1)
    assert dynamic.refs is None
    boxed.system_extras["tag"] = torch.ones_like(boxed.energy)
    released = ts.integrate(boxed, harmonic_model, n_steps=1, **NVT)
    assert set(released.system_extras) == {"tag"}

    boxed.cell = torch.eye(3, device=DEVICE, dtype=DTYPE)[None] * 15
    boxed.pbc[:] = True
    pressure: dict[str, Any] = SETTINGS | {"external_pressure": 0.0, "n_steps": 0}
    npt = ts.Integrator.npt_nose_hoover
    lj = LennardJonesModel(device=DEVICE, dtype=DTYPE, compute_stress=True, cutoff=5)
    released = ts.integrate(boxed, lj, integrator=npt, **pressure)
    assert set(released.system_extras) == {"tag"}


def test_bxd_stop_and_release(
    ethanol_state: ts.SimState, harmonic_model: HarmonicModel, tmp_path: Path
) -> None:
    """Stop off cadence, resume at the threshold and release the floor without a kick."""
    ethanol_state.rng = 2
    filename = tmp_path / "boxed.h5"
    boxed = _bxd(
        ethanol_state,
        harmonic_model,
        n_steps=10,
        stop_when=lambda state: bool((state.n_floors >= 1).any()),
        trajectory=to_file(filename, frames(every=10)),
    )
    assert boxed.n_floors.item() == 1
    with TorchSimTrajectory(filename, mode="r") as trajectory:
        assert list(trajectory.get_steps("positions")) == [0, 3]
    with pytest.raises(ValueError, match="start below"):
        _bxd(boxed, HarmonicModel(harmonic_model.centers, k=0.1), n_steps=0)
    with pytest.raises(ValueError, match="window_steps"):
        _bxd(boxed, harmonic_model, n_steps=0, window_steps=0)
    resumed = _bxd(
        boxed,
        harmonic_model,
        n_steps=10,
        stop_when=lambda state: bool((state.energy_floor >= boxed.energy_floor).all()),
    )
    assert torch.equal(resumed.positions, boxed.positions)
    released = ts.integrate(resumed, harmonic_model, n_steps=0, **NVT)
    assert type(released) is MDState
    assert torch.equal(released.momenta, boxed.momenta)
    assert torch.equal(released.rng.get_state(), boxed.rng.get_state())
    with pytest.raises(ValueError, match="autobatcher=False"):
        _bxd(
            boxed, harmonic_model, n_steps=10, stop_when=lambda _: True, autobatcher=True
        )


def test_bxd_keeps_moving_at_a_floor() -> None:
    """The thermostat prevents long rejection streaks at a stiff floor."""
    state = ts.io.atoms_to_state([molecule("CH3CH2OH")] * 3, DEVICE, DTYPE)
    model = HarmonicModel(state.positions, k=2.0)

    def positions(current: MDState) -> torch.Tensor:
        return current.positions.reshape(current.n_systems, -1)

    state.rng = 0
    recording = in_memory(every(1, per_system(positions)))
    final = _bxd(state, model, n_steps=1500, window_steps=10, trajectory=recording)
    path = torch.cat([system["positions"].values for system in recording.results], dim=1)
    assert path.shape == (1501, 3, 27)  # steps, systems, coordinates
    repeated = (path[1:] == path[:-1]).all(dim=-1)
    for column in repeated.T.tolist():
        assert max(sum(group) for _, group in groupby(column)) < 100
    assert (final.n_floors >= 30).all()


@pytest.mark.parametrize(
    "constraint", [FixCom([0]), FixAtoms(atom_idx=[0, 4])], ids=["fix-com", "fix-atoms"]
)
def test_bxd_places_floors_and_rolls_back(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    harmonic_model: ModelInterface,
    ethanol_state: ts.SimState,
    constraint: Constraint,
) -> None:
    """Scripted energies pin down floor placement and the full rollback snapshot."""
    ethanol_state.positions = ethanol_state.positions + 0.3  # nonzero net force
    ethanol_state.rng = 0
    md_state = nvt_langevin_init(ethanol_state, harmonic_model, kT=0.03)
    md_state.constraints = [constraint]
    md_state.set_constrained_momenta(md_state.momenta)
    md_state.system_extras["tag"] = md_state.positions.new_zeros(1)
    md_state.atom_extras["flag"] = md_state.positions.new_zeros(md_state.n_atoms)
    # Steps 3 and 5 raise the floor. Step 6 crosses it, step 8 lands exactly on it.
    energies = [1, 2, 3, 3.5, 4, 1, 4.5, 3.5]
    noise: list[float] = []

    def scripted_step(state: MDState, _model: object, **_kwargs: object) -> MDState:
        noise.append(torch.rand(1, generator=state.rng, device=state.device).item())
        state.positions = state.positions + 1.0
        state.momenta = state.momenta * 2.0
        state.forces.mul_(3.0)
        state.energy.fill_(energies[len(noise) - 1])
        state.energy = state.energy.detach().requires_grad_() * 1.0
        state.system_extras["tag"].add_(1)
        state.atom_extras["flag"] = state.atom_extras["flag"] + 1
        if len(noise) == 6:  # keys first written by the undone step
            state.system_extras["late"] = state.energy.clone()
            state.atom_extras["late_atom"] = state.positions[:, 0].clone()
        return state

    thermostatted: list[tuple[torch.Tensor, list[float]]] = []
    real_ou_step = bxd._ou_step

    def spy_ou_step(state: MDState, *args: torch.Tensor) -> MDState:
        state = real_ou_step(state, *args)
        thermostatted.append((state.momenta.clone(), [float(arg) for arg in args]))
        return state

    monkeypatch.setattr(bxd, "nvt_langevin_step", scripted_step)
    monkeypatch.setattr(bxd, "_ou_step", spy_ou_step)
    state = bxd_langevin_init(md_state, harmonic_model, kT=0.03)
    states = [state.clone()]
    for _ in energies:
        state = bxd_langevin_step(state, harmonic_model, dt=0.1, kT=0.03, window_steps=2)
        states.append(state.clone())
    for snapshot in states:
        for name in ("energy", "trial_energy", "energy_floor", "window_max"):
            assert not getattr(snapshot, name).requires_grad
    assert torch.equal(states[0].trial_energy, states[0].energy)
    for key, expected in {
        "energy_floor": [-torch.inf] * 3 + [2] * 2 + [3.5] * 4,
        "window_max": [-torch.inf, 1, 2, 3, 3.5, 4, 4, 4.5, 4.5],
        "window_len": [0, 1, 2, 1, 2, 1, 1, 2, 3],
        "n_floors": [0, 0, 0, 1, 1, 2, 2, 2, 2],
        "n_rejected": [0] * 6 + [1] * 3,
        "rejected": [False] * 6 + [True, False, False],
        "trial_energy": [states[0].energy.item(), *energies],
    }.items():
        assert torch.cat([getattr(st, key) for st in states]).tolist() == expected, key
    before, rolled = states[5], states[6]
    for attr in ("positions", "forces", "energy"):
        assert torch.equal(getattr(rolled, attr), getattr(before, attr))
    assert torch.equal(rolled.system_extras["tag"], before.system_extras["tag"])
    assert torch.equal(rolled.atom_extras["flag"], before.atom_extras["flag"])
    assert "late" not in rolled.system_extras
    assert "late_atom" not in rolled.atom_extras
    # the thermostat acts once, on the restored momenta, which the reflection
    # then flips within the constraints: F.v changes sign, the kinetic energy is
    # kept and the constrained momenta stay constrained
    ((bath, ou_args),) = thermostatted
    assert ou_args == pytest.approx([0.1, 0.03, 1 / (100 * 0.1)])  # dt, kT, gamma
    assert not torch.equal(bath, before.momenta)
    inv_mass = 1 / before.masses.unsqueeze(-1)
    f_dot_v = [(before.forces * mom * inv_mass).sum() for mom in (bath, rolled.momenta)]
    assert f_dot_v[0].abs() > 0.1
    torch.testing.assert_close(f_dot_v[1], -f_dot_v[0], rtol=1e-12, atol=0)
    kinetic = [(mom.pow(2) * inv_mass).sum() for mom in (bath, rolled.momenta)]
    torch.testing.assert_close(kinetic[1], kinetic[0], rtol=1e-12, atol=0)
    projected = rolled.momenta.clone()
    constraint.adjust_momenta(rolled, projected)
    torch.testing.assert_close(projected, rolled.momenta, rtol=0, atol=1e-14)
    # the retry draws fresh noise rather than replaying the undone step's
    assert len(set(noise)) == len(noise)
    energies.append(5)  # finite accepted energy with a broken force
    state.forces[0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite forces"):
        bxd_langevin_step(state, harmonic_model, dt=0.1, kT=0.03, window_steps=2)


def test_bxd_rejection_restores_model_outputs() -> None:
    """Rejected trials restore the predictions recordings read, stress included."""
    model = LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        dtype=DTYPE,
        compute_stress=True,
        cutoff=8.5,
        device=DEVICE,
    )
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat(2)
    atoms.rattle(0.3, seed=1)
    state = ts.initialize_state([atoms, atoms.copy()], DEVICE, DTYPE)
    kT = torch.tensor(1e-6, dtype=DTYPE)
    state = bxd_langevin_init(state, model, kT=kT)
    state.energy_floor = state.energy.clone()  # the downhill trial falls below it
    dt = torch.tensor(0.002 * ts.units.MetalUnits.time, dtype=DTYPE)
    state = bxd_langevin_step(state, model, dt=dt, kT=kT, window_steps=1)
    assert state.rejected.all()
    fresh = model(state)
    for key in ("energy", "forces", "stress"):
        torch.testing.assert_close(
            state.model_outputs[key], fresh[key], rtol=1e-12, atol=1e-14
        )


def test_bxd_batched_matches_single_systems() -> None:
    """Each system of a batch gets the floors, rejections and path it gets alone."""
    names = ("CH3CH2OH", "H2O", "CH4")
    batch = ts.io.atoms_to_state([molecule(name) for name in names], DEVICE, DTYPE)
    batch.rng = 0
    model = HarmonicModel(batch.positions, k=2.0)
    # start at the energy minimum with fast momenta: the energy rises through
    # several floors, then the friction pins each system at its own floor
    batch = nvt_langevin_init(batch, model, kT=0.2)
    # at zero temperature the thermostat is pure friction, so a batch and its
    # systems run alone draw different noise but follow the same paths
    settings: dict[str, Any] = {"n_steps": 200, "temperature": 0}
    batched = _bxd(batch, model, **settings)
    assert (batched.n_rejected > 0).all()
    assert len(set(batched.n_rejected.tolist())) > 1  # undone at different steps
    for idx, single in enumerate(batch.split()):
        alone = _bxd(single, HarmonicModel(single.positions, k=2.0), **settings)
        atoms = batch.system_idx == idx
        for attr in ("positions", "momenta", "forces"):
            torch.testing.assert_close(
                getattr(alone, attr), getattr(batched, attr)[atoms], rtol=0, atol=1e-14
            )
        for attr in ("energy", "energy_floor", "window_max"):
            torch.testing.assert_close(
                getattr(alone, attr), getattr(batched, attr)[[idx]], rtol=1e-14, atol=0
            )
        for attr in ("window_len", "n_floors", "n_rejected"):
            assert getattr(alone, attr).item() == getattr(batched, attr)[idx].item()

    # No thermal noise at 0 K. Only the friction differs between systems.
    wall = LogFermiWallModel(100, k_wall=0.1, beta=10, device=DEVICE)
    batcher = ts.BinningAutoBatcher(
        wall, memory_scales_with="n_atoms", max_memory_scaler=9
    )
    settings.update(n_steps=1, gamma=batch.positions.new_tensor([0, 100, 5]))
    expected = _bxd(batch, wall, **settings)
    actual = _bxd(batch, wall, autobatcher=batcher, **settings)
    assert torch.equal(actual.momenta, expected.momenta)
