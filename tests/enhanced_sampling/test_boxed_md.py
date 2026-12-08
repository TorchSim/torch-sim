import pytest
import torch
from ase.build import molecule

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from tests.enhanced_sampling.conftest import HarmonicModel, RecordingReporter
from torch_sim.constraints import Constraint, FixAtoms, FixCom
from torch_sim.enhanced_sampling import boxed_md
from torch_sim.enhanced_sampling.boxed_md import run_boxed_md, velocity_inversion
from torch_sim.integrators.md import MDState
from torch_sim.integrators.nvt import nvt_langevin_init
from torch_sim.models.interface import ModelInterface


def test_velocity_inversion_is_an_elastic_reflection() -> None:
    """Flips F.v, conserves kinetic energy, is an involution, and is a no-op for F=0."""
    gen = torch.Generator().manual_seed(0)
    momenta, forces = torch.randn(2, 6, 3, generator=gen, dtype=DTYPE)
    masses = torch.rand(6, generator=gen, dtype=DTYPE) + 0.5
    inv_mass = 1 / masses.unsqueeze(-1)
    reflected = velocity_inversion(momenta, forces, masses)

    def f_dot_v(mom: torch.Tensor) -> torch.Tensor:
        return (forces * mom * inv_mass).sum()

    torch.testing.assert_close(f_dot_v(reflected), -f_dot_v(momenta))
    kinetic = (momenta.pow(2) * inv_mass).sum()
    torch.testing.assert_close((reflected.pow(2) * inv_mass).sum(), kinetic)
    torch.testing.assert_close(velocity_inversion(reflected, forces, masses), momenta)
    zero_forces = torch.zeros_like(forces)
    assert torch.equal(velocity_inversion(momenta, zero_forces, masses), momenta)


@pytest.mark.parametrize(
    ("names", "kwargs", "match"),
    [
        (("CH3CH2OH", "H2O"), {}, "single system"),
        (("CH3CH2OH",), {"n_steps": -1}, "n_steps"),
        (("CH3CH2OH",), {"i_samp": 0}, "i_samp"),
        (("CH3CH2OH",), {"shift": float("nan")}, "step 1 gave the non-finite energy nan"),
        (("CH3CH2OH",), {"shift": 1e200}, "step 1 gave the non-finite energy inf"),
    ],
)
def test_run_boxed_md_rejects_bad_input(names: tuple, kwargs: dict, match: str) -> None:
    """Batches, a negative step budget, i_samp < 1 and non-finite energies raise."""
    state = ts.io.atoms_to_state([molecule(name) for name in names], DEVICE, DTYPE)
    model = HarmonicModel(state.positions.clone() + kwargs.pop("shift", 0.0))
    settings = {"n_steps": 10, "i_samp": 2, "timestep": 0.001, "temperature": 300}
    with pytest.raises(ValueError, match=match):
        run_boxed_md(state, model, **settings | kwargs)


@pytest.mark.parametrize("i_samp", [1, 3])
def test_run_boxed_md_ratchets_the_floor(
    harmonic_model: ModelInterface,
    ethanol_state: ts.SimState,
    reporter: RecordingReporter,
    i_samp: int,
) -> None:
    """Real dynamics place rising finite floors that the energy never drops below."""
    result = run_boxed_md(
        ethanol_state,
        harmonic_model,
        n_steps=300,
        i_samp=i_samp,
        timestep=0.001,
        temperature=500,
        seed=2,
        trajectory_reporter=reporter,
    )
    final, floors = result.final_state, result.floors
    assert reporter.steps == list(range(301))
    # a rejected step reports the restored state, so its positions repeat
    n_rejected = sum(
        torch.equal(prev.positions, cur.positions)
        for prev, cur in zip(reporter.states, reporter.states[1:], strict=False)
    )
    assert n_rejected >= 1
    assert floors.shape == (len(floors),)
    assert len(floors) >= 5
    assert torch.isfinite(floors).all()
    assert (floors[1:] >= floors[:-1]).all()
    energies = torch.cat([state.energy for state in reporter.states])
    for floor in floors:
        # each floor is a visited energy (a window maximum), placed by the next
        # step that beats it and never undercut afterwards
        visit = int(torch.nonzero(energies == floor)[0])
        placed = visit + int(torch.nonzero(energies[visit:] > floor)[0])
        assert (energies[placed:] >= floor).all()
    assert final.energy.item() >= floors[-1].item()


@pytest.mark.parametrize(
    "constraint", [FixCom([0]), FixAtoms(atom_idx=[0, 4])], ids=["fix-com", "fix-atoms"]
)
def test_run_boxed_md_places_floors_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
    harmonic_model: ModelInterface,
    ethanol_state: ts.SimState,
    reporter: RecordingReporter,
    constraint: Constraint,
) -> None:
    """Scripted energies pin down floor placement and the full rollback snapshot."""
    ethanol_state.positions = ethanol_state.positions + 0.3  # nonzero net force
    ethanol_state.rng = 0
    state = nvt_langevin_init(ethanol_state, harmonic_model, kT=0.03)
    state.constraints = [constraint]
    state.set_constrained_momenta(state.momenta)
    state.system_extras["tag"] = state.positions.new_zeros(1)
    state.atom_extras["flag"] = state.positions.new_zeros(state.n_atoms)
    # with i_samp=2 a window must accept 2 steps, the step that placed the last
    # floor included, before a new maximum places a floor at the window maximum:
    # steps 3 and 5 place floors 2.0 and 3.5, step 6 (energy 1.0) crosses 3.5
    # and is undone, step 7 only opens the next window and step 8 lands exactly
    # on the floor 3.5, which is allowed
    energies = iter([1.0, 2.0, 3.0, 3.5, 4.0, 1.0, 4.5, 3.5])
    noise: list[float] = []

    def scripted_step(state: MDState, _model: object, **_kwargs: object) -> MDState:
        noise.append(torch.rand(1, generator=state.rng, device=state.device).item())
        state.positions = state.positions + 1.0
        state.momenta = state.momenta * 2.0
        state.forces = state.forces * 3.0
        state.energy = state.positions.new_tensor([next(energies)])
        state.system_extras["tag"] = state.system_extras["tag"] + 1
        state.atom_extras["flag"] = state.atom_extras["flag"] + 1
        return state

    monkeypatch.setattr(boxed_md, "nvt_langevin_step", scripted_step)
    result = run_boxed_md(
        state,
        harmonic_model,
        n_steps=8,
        i_samp=2,
        timestep=0.001,
        temperature=300,
        trajectory_reporter=reporter,
    )
    final, floors = result.final_state, result.floors
    assert floors.tolist() == [2.0, 3.5]
    assert final.energy.item() == 3.5
    before, rolled = reporter.states[5], reporter.states[6]
    for attr in ("positions", "forces", "energy"):
        assert torch.equal(getattr(rolled, attr), getattr(before, attr))
    assert torch.equal(rolled.system_extras["tag"], before.system_extras["tag"])
    assert torch.equal(rolled.atom_extras["flag"], before.atom_extras["flag"])
    # an elastic reflection within the constraints: F.v flips, the kinetic
    # energy is kept and the constrained momenta stay constrained
    inv_mass = 1 / before.masses.unsqueeze(-1)
    f_dot_v = [(before.forces * st.momenta * inv_mass).sum() for st in (before, rolled)]
    assert f_dot_v[0].abs() > 0.1
    torch.testing.assert_close(f_dot_v[1], -f_dot_v[0], rtol=1e-12, atol=0)
    kinetic = [(st.momenta.pow(2) * inv_mass).sum() for st in (before, rolled)]
    torch.testing.assert_close(kinetic[1], kinetic[0], rtol=1e-12, atol=0)
    projected = rolled.momenta.clone()
    constraint.adjust_momenta(rolled, projected)
    torch.testing.assert_close(projected, rolled.momenta, rtol=0, atol=1e-14)
    # the retry draws fresh noise rather than replaying the rejected step's
    assert len(set(noise)) == len(noise)
