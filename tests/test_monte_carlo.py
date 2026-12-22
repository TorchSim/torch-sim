import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest
import torch
from pymatgen.core import Structure

import torch_sim as ts
from tests.conftest import DEVICE
from torch_sim.constraints import Constraint, FixAtoms, FixCom, FixSymmetry
from torch_sim.integrators import MDState
from torch_sim.models.interface import ModelInterface
from torch_sim.monte_carlo import (
    SwapMCState,
    _pick,
    generate_swaps,
    metropolis_criterion,
    swap_mc_init,
    swap_mc_step,
)


@pytest.fixture
def batched_diverse_state() -> ts.SimState:
    """Create a batched state with diverse atomic species for testing."""
    lattice = [[5.43, 0, 0], [0, 5.43, 0], [0, 0, 5.43]]
    species = ["H", "He", "Li", "Be", "B", "C", "N", "O"]
    coords = [
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
        [0.0, 0.5, 0.5],
        [0.25, 0.75, 0.75],
        [0.5, 0.0, 0.5],
        [0.75, 0.25, 0.75],
        [0.5, 0.5, 0.0],
        [0.75, 0.75, 0.25],
    ]
    structure = Structure(lattice, species, coords)
    return ts.io.structures_to_state([structure] * 2, device=DEVICE, dtype=torch.float64)


@pytest.fixture
def ragged_state() -> ts.SimState:
    """Systems of 2 and 5 atoms: with wrong per-system offsets, picks go out of bounds."""
    s1 = Structure(np.eye(3), ["H", "He"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s2 = Structure(
        np.eye(3),
        ["Li", "Be", "B", "C", "N"],
        [[0, 0, 0], [0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3], [0.4, 0.4, 0.4]],
    )
    return ts.io.structures_to_state([s1, s2], device=DEVICE, dtype=torch.float64)


def seed_state(state: ts.SimState, *, seeded: bool) -> None:
    """Seed the state's streams, or torch's global generator for an unseeded state."""
    if seeded:
        state.seed(42)
    else:
        torch.manual_seed(42)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pick_is_uniform_over_the_mask(dtype: torch.dtype) -> None:
    """Each True entry of a row is equally likely, also at the ends of [0, 1)."""
    row = torch.tensor([False, True, True, False, False, True, True, False])
    n_rows = 60_000
    generator = torch.Generator().manual_seed(0)
    uniform = torch.rand(n_rows, dtype=dtype, generator=generator)
    picks = _pick(row.expand(n_rows, -1), uniform)
    assert picks.shape == (n_rows, 1)
    counts = picks.flatten().bincount(minlength=len(row))
    assert not counts[~row].any()
    # binomial with p = 1/4: standard deviation 106, so 5 sigma
    assert (counts[row] - n_rows / 4).abs().max() < 530
    # the ends of [0, 1) pick the first and the last entry of masks of any length
    below_one = torch.nextafter(torch.ones(1, dtype=dtype), torch.zeros(1, dtype=dtype))
    for n_true in (1, 2, 3, 5, 7, 1000, 4096, 100_003):
        mask = torch.ones(2, n_true + 2, dtype=torch.bool)
        mask[:, [0, -1]] = False
        ends = torch.cat([torch.zeros(1, dtype=dtype), below_one])
        assert _pick(mask, ends).flatten().tolist() == [1, n_true]


@pytest.mark.parametrize("state_name", ["batched_diverse_state", "ragged_state"])
@pytest.mark.parametrize("seeded", [True, False])
@pytest.mark.parametrize("fixed_atoms", [[], [2, 5]])
def test_generate_swaps(
    state_name: str,
    request: pytest.FixtureRequest,
    *,
    seeded: bool,
    fixed_atoms: list[int],
) -> None:
    """Swaps pair different movable species within a system, by the state's seed, or
    by torch's global generator for an unseeded state.
    """
    state = request.getfixturevalue(state_name)
    state.constraints = [FixAtoms(fixed_atoms)]
    system_idx, atomic_numbers = state.system_idx, state.atomic_numbers
    torch.manual_seed(0)
    seed_state(state, seeded=seeded)
    all_swaps = [generate_swaps(state) for _ in range(100)]
    stacked = torch.stack(all_swaps)
    # 100 swaps leave out an atom of the largest system with p = 3e-13
    movable = set(range(state.n_atoms)) - set(fixed_atoms)
    assert set(torch.cat(all_swaps).flatten().tolist()) == movable
    for swaps in all_swaps:
        assert swaps.shape == (state.n_systems, 2)
        assert torch.all((swaps >= 0) & (swaps < state.n_atoms))
        assert torch.all(system_idx[swaps[:, 0]] == system_idx[swaps[:, 1]])
        assert torch.all(atomic_numbers[swaps[:, 0]] != atomic_numbers[swaps[:, 1]])

    # a seeded state decides its swaps, whatever torch's global generator holds
    torch.manual_seed(1)
    seed_state(state, seeded=seeded)
    assert torch.equal(torch.stack([generate_swaps(state) for _ in range(100)]), stacked)
    assert not torch.equal(stacked[:50], stacked[50:])
    if not seeded:
        torch.manual_seed(1)
        other = torch.stack([generate_swaps(state) for _ in range(100)])
        assert not torch.equal(other, stacked)


def test_swap_picks_follow_their_own_numbers(ragged_state: ts.SimState) -> None:
    """The first number alone picks the first atom, the second its partner among all
    atoms of another species.
    """
    state = ragged_state
    numbers, systems = state.atomic_numbers, state.system_idx
    grid = torch.linspace(0, 0.999, 200, dtype=state.dtype, device=DEVICE)

    def swaps_for(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        uniform = torch.stack((first, second)).expand(state.n_systems, 2)
        return generate_swaps(state, uniform)

    for fixed in grid[[0, 77, 199]]:
        partners = torch.stack([swaps_for(fixed, number) for number in grid])
        assert (partners[:, :, 0] == partners[0, :, 0]).all()
        firsts = torch.stack([swaps_for(number, fixed) for number in grid])
        for system in range(state.n_systems):
            first = int(partners[0, system, 0])
            others = (systems == system) & (numbers != numbers[first])
            assert set(partners[:, system, 1].tolist()) == set(
                others.nonzero().flatten().tolist()
            )
            in_system = (systems == system).nonzero().flatten().tolist()
            assert set(firsts[:, system, 0].tolist()) == set(in_system)


@pytest.mark.parametrize(
    ("constraint", "match"),
    [
        (FixAtoms([2, 3, 4, 5]), r"swap in systems \[1\]"),  # one movable atom left
        (FixAtoms([2, 3, 6]), r"swap in systems \[1\]"),  # one movable species left
        (FixAtoms([0, 1]), r"swap in systems \[0\]"),  # no movable atom left
        (
            FixSymmetry([torch.eye(3)[None]], [torch.arange(2)[None]]),
            "cannot satisfy FixSymmetry",
        ),
    ],
)
def test_generate_swaps_impossible(
    ragged_state: ts.SimState, constraint: Constraint, match: str
) -> None:
    """Constraints that rule out every swap or that swaps would break raise."""
    ragged_state.atomic_numbers[4:6] = 5
    ragged_state.constraints = [constraint]
    with pytest.raises(ValueError, match=match):
        generate_swaps(ragged_state)


@pytest.mark.parametrize(
    ("energy_old", "energy_new", "kT", "expected_rate"),
    [
        ([10.0, 20.0], [5.0, 15.0], 1.0, 1.0),  # Energy decreases
        ([5.0, 15.0], [25.0, 35.0], 0.1, 0.0),  # Energy increases significantly
        ([10.0, 20.0], [10.0, 20.0], 1.0, 1.0),  # Energy stays same
        ([10.0, 20.0], [15.0, 25.0], 1000.0, 1.0),  # Very high temperature
        ([10.0, 20.0], [15.0, 25.0], 0.001, 0.0),  # Very low temperature
        ([10.0, 20.0], [5.0, 1e3], 1.0, 0.5),  # Each system decides on its own energy
    ],
)
def test_metropolis_criterion(
    *,
    energy_old: list[float],
    energy_new: list[float],
    kT: float,
    expected_rate: float,
) -> None:
    """Acceptance is certain downhill or at high T and vanishes far uphill at low T."""
    accepted = metropolis_criterion(
        torch.tensor(energy_new, device=DEVICE),
        torch.tensor(energy_old, device=DEVICE),
        kT,
        torch.tensor([0.0, 0.99], device=DEVICE),  # exp(-5/1000) = 0.995
    )
    assert accepted.float().mean().item() == expected_rate


def test_metropolis_criterion_statistics() -> None:
    """Uphill moves are accepted where the uniform number is below exp(-dE/kT)."""
    energy_old = torch.zeros(20_000, device=DEVICE)
    energy_new = torch.ones(20_000, device=DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(42)
    uniform = torch.rand(20_000, device=DEVICE, generator=generator)
    accepted = metropolis_criterion(energy_new, energy_old, 2.0, uniform)
    assert torch.equal(accepted, uniform < math.exp(-0.5))
    # exp(-1/2) = 0.6065 with a standard error of 0.0035
    assert accepted.float().mean().item() == pytest.approx(math.exp(-0.5), abs=0.012)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_metropolis_criterion_takes_one_temperature_per_system(device: str) -> None:
    """Each system uses its own kT, given on the CPU whatever the energies' device."""
    if device != "cpu" and not getattr(torch, device).is_available():
        pytest.skip(f"{device} not available")
    energy_old = torch.zeros(200, device=device)
    kT = torch.tensor([1e-3, 1e9]).repeat(100)
    uniform = torch.rand(200, device=device)
    accepted = metropolis_criterion(energy_old + 1, energy_old, kT, uniform)
    # exp(-1000) is zero in float32, exp(-1e-9) rounds to one
    assert accepted.tolist() == [False, True] * 100


class _SpeciesFieldModel(ModelInterface):
    """Energy sum_i Z_i * x_i^2 per system, so swaps change the energy by a known amount.

    A species-blind model like single-species LJ makes every swap a free move that is
    always accepted. Forces and stress depend on the positions, so a swap changes them.
    """

    def __init__(self) -> None:
        super().__init__()
        self._device, self._dtype = DEVICE, torch.float64
        self._compute_forces, self._compute_stress = True, True

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        x_coords = state.positions[:, 0]
        site_energies = state.atomic_numbers * x_coords**2
        energy = torch.zeros(state.n_systems, device=DEVICE, dtype=torch.float64)
        energy = energy.index_add(0, state.system_idx, site_energies)
        forces = torch.zeros_like(state.positions)
        forces[:, 0] = -2 * state.atomic_numbers * x_coords
        virial = torch.zeros(state.n_systems, 3, 3, device=DEVICE, dtype=torch.float64)
        virial = virial.index_add(
            0, state.system_idx, torch.einsum("ai,aj->aij", state.positions, forces)
        )
        stress = -virial / state.volume.view(-1, 1, 1)
        return {
            "energy": energy,
            "forces": forces,
            "stress": stress,
            "energies": site_energies,
        }


@dataclass(kw_only=True)
class _SwapNVTState(SwapMCState, MDState):
    """Hybrid state with stress only available through model predictions."""


@dataclass(kw_only=True)
class _SwapMDState(_SwapNVTState):
    """Swap MC state that also stores forces and stress, as hybrid MD/MC runs do."""

    stress: torch.Tensor
    _system_attributes: ClassVar[set[str]] = {"stress"}


@pytest.mark.parametrize("hybrid", [None, _SwapNVTState, _SwapMDState])
@pytest.mark.parametrize(
    ("kT", "accept_all", "reject_any"), [(1e-9, False, True), (1e9, True, False)]
)
def test_monte_carlo_integration(
    batched_diverse_state: ts.SimState,
    *,
    kT: float,
    accept_all: bool,
    reject_any: bool,
    hybrid: type[_SwapNVTState] | None,
) -> None:
    """Swap MC permutes positions within systems and tracks the outputs it accepts."""
    model = _SpeciesFieldModel()
    batched_diverse_state.seed(42)
    mc_state = swap_mc_init(state=batched_diverse_state, model=model)
    assert isinstance(mc_state, SwapMCState)
    if hybrid:
        initial = model(mc_state)
        mc_state = hybrid.from_state(
            mc_state,
            momenta=torch.zeros_like(mc_state.positions),
            forces=initial["forces"],
            **({"stress": initial["stress"]} if hybrid is _SwapMDState else {}),
        )
        mc_state.store_model_extras(initial)
    n_atoms, system_idx = mc_state.n_atoms, mc_state.system_idx
    identity = torch.arange(n_atoms, device=DEVICE)
    assert torch.equal(mc_state.last_permutation, identity)
    torch.testing.assert_close(mc_state.energy, model(batched_diverse_state)["energy"])

    n_accepted = torch.zeros(mc_state.n_systems, dtype=torch.long, device=DEVICE)
    n_steps = 20
    for _step in range(n_steps):
        old_positions, old_energy = mc_state.positions.clone(), mc_state.energy.clone()
        mc_state = swap_mc_step(state=mc_state, model=model, kT=kT)
        permutation = mc_state.last_permutation
        assert torch.equal(permutation.sort().values, identity)
        assert torch.equal(system_idx[permutation], system_idx)
        # accepted systems hold swapped positions, rejected ones their old positions,
        # and the stored outputs are those of the positions kept: the same operations
        # on the same positions, so they agree to a few ulp of values up to ~100
        assert torch.equal(mc_state.positions, old_positions[permutation])
        fresh = model(mc_state)
        keys = ["energy", "energies"]
        if hybrid:
            keys.append("forces")
            torch.testing.assert_close(
                mc_state.model_outputs["stress"], fresh["stress"], rtol=1e-12, atol=1e-12
            )
        if hybrid is _SwapMDState:
            keys.append("stress")
        for key in keys:
            torch.testing.assert_close(
                getattr(mc_state, key), fresh[key], rtol=1e-12, atol=1e-12, msg=key
            )
        assert hasattr(mc_state, "forces") == bool(hybrid)
        accepted = ts.math._sum_per_system(
            (permutation != identity).long(), system_idx, mc_state.n_systems
        )
        assert set(accepted.tolist()) <= {0, 2}  # one pair swapped or none
        if kT < 1:  # cold: only downhill (or level) swaps are accepted
            assert torch.all(mc_state.energy[accepted == 2] <= old_energy[accepted == 2])
            assert torch.equal(mc_state.energy[accepted == 0], old_energy[accepted == 0])
        n_accepted += accepted // 2

    assert torch.all(n_accepted == n_steps) == accept_all
    assert torch.any(n_accepted < n_steps) == reject_any
    assert torch.all(n_accepted > 0)
    assert torch.equal(mc_state.atomic_numbers, batched_diverse_state.atomic_numbers)


@pytest.mark.parametrize("fixed", [[], [0, 1, 10]])
@pytest.mark.parametrize("fix_com", [False, True])
def test_swap_mc_respects_constraints(
    batched_diverse_state: ts.SimState, *, fixed: list[int], fix_com: bool
) -> None:
    """Swaps move neither fixed atoms nor the center of mass that FixCom holds."""
    state, model = batched_diverse_state, _SpeciesFieldModel()
    state.constraints = [FixAtoms(fixed)] + [FixCom([1])] * fix_com
    start, masses = state.positions.clone(), state.masses
    system_1 = state.system_idx == 1
    shiftable = fix_com & system_1
    shiftable[fixed] = False
    state.seed(42)
    mc_state = swap_mc_init(state=state, model=model)
    for _step in range(20):
        old_positions = mc_state.positions
        mc_state = swap_mc_step(state=mc_state, model=model, kT=1e9)
        # FixCom moves the movable atoms back by one common shift, others just swap
        shift = mc_state.positions - old_positions[mc_state.last_permutation]
        assert not shift[~shiftable].any()
        common_shift = shift[-1].expand_as(shift[shiftable])
        torch.testing.assert_close(shift[shiftable], common_shift, rtol=0, atol=1e-14)
        torch.testing.assert_close(mc_state.energy, model(mc_state)["energy"])

    displacements = mc_state.positions - start
    assert not displacements[fixed].any()
    com_drift = masses[system_1] @ displacements[system_1] / masses[system_1].sum()
    assert (com_drift.abs().max() < 1e-13) == fix_com


def run_swaps(state: ts.SimState, n_steps: int = 30) -> torch.Tensor:
    """Positions after ``n_steps`` swap steps of a copy of ``state``."""
    model = _SpeciesFieldModel()
    mc_state = swap_mc_init(state.clone(), model)
    for _step in range(n_steps):
        # some swaps are accepted and some rejected at this temperature
        mc_state = swap_mc_step(mc_state, model, kT=20.0)
    return mc_state.positions


@pytest.mark.parametrize("seeded", [True, False])
def test_swap_mc_draws_from_the_state(
    batched_diverse_state: ts.SimState, *, seeded: bool
) -> None:
    """A seeded state fixes a swap run and leaves the global generator of its device
    alone. An unseeded one follows that generator.
    """
    get_rng_state = (torch.cuda if DEVICE.type == "cuda" else torch).get_rng_state
    state = batched_diverse_state
    if seeded:
        state.seed(42)
    torch.manual_seed(0)
    global_state = get_rng_state()
    positions = run_swaps(state)
    assert not torch.equal(positions, state.positions)
    assert torch.equal(get_rng_state(), global_state) == seeded
    torch.manual_seed(0)
    assert torch.equal(run_swaps(state), positions)
    torch.manual_seed(1)
    assert torch.equal(run_swaps(state), positions) == seeded


def test_swap_mc_step_gives_each_decision_its_own_number(
    batched_diverse_state: ts.SimState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Columns 0 and 1 of a step's draw pick the atoms, column 2 alone accepts."""
    model, kT = _SpeciesFieldModel(), 20.0
    state = batched_diverse_state
    # heavier atoms sit at larger x: mix them, for swaps that raise and lower the energy
    order = torch.tensor([4, 1, 6, 3, 0, 5, 2, 7], device=DEVICE)
    state.positions = state.positions[torch.cat([order, order + 8])]
    initial = swap_mc_init(state, model)
    generator = torch.Generator().manual_seed(0)
    n_trials, n_accepted = 40, 0
    for _trial in range(n_trials):
        uniform = torch.rand(
            initial.n_systems, 3, dtype=torch.float64, generator=generator
        ).to(DEVICE)
        monkeypatch.setattr(
            ts.SimState, "rand", lambda _self, _shape, drawn=uniform: drawn
        )
        swaps = generate_swaps(initial, uniform[:, :2])
        proposal = initial.clone()
        proposal.positions[swaps] = initial.positions[swaps.flip(1)]
        delta = model(proposal)["energy"] - initial.energy
        accepted = uniform[:, 2] < torch.exp(-delta / kT)
        n_accepted += int(accepted.sum())
        expected = torch.where(
            accepted[initial.system_idx, None], proposal.positions, initial.positions
        )
        stepped = swap_mc_step(initial.clone(), model, kT=kT)
        assert torch.equal(stepped.positions, expected)
    assert 50 < n_accepted < 75  # of 80, so both outcomes occur often


def test_swap_mc_with_system_streams_ignores_the_batch(ragged_state: ts.SimState) -> None:
    """Once seeded, each system makes the same moves alone as in a batch."""
    ragged_state.seed([7, 11])

    def swapped(state: ts.SimState) -> torch.Tensor:
        model = _SpeciesFieldModel()
        mc_state = swap_mc_init(state.clone(), model)
        for _step in range(30):
            mc_state = swap_mc_step(mc_state, model, kT=0.2)
        return mc_state.positions

    together = swapped(ragged_state)
    assert not torch.equal(together, ragged_state.positions)
    alone = torch.cat([swapped(ragged_state[idx]) for idx in (0, 1)])
    assert torch.equal(alone, together)
    reordered = swapped(ragged_state[[1, 0]])
    assert torch.equal(reordered, torch.cat([together[2:], together[:2]]))


@pytest.mark.parametrize("kT", [1e-9, float("inf")])
def test_swap_mc_omits_unknown_outputs_of_rejected_systems(
    batched_diverse_state: ts.SimState, kT: float
) -> None:
    """Outputs without a previous value are only stored if every swap is accepted."""
    state, model = batched_diverse_state, _SpeciesFieldModel()
    # energies far below any reachable one reject every cold swap, while
    # infinite kT accepts every swap with probability 1
    energy = torch.full((2,), -1e3, dtype=torch.float64, device=DEVICE)
    mc_state = SwapMCState.from_state(state, energy=energy)
    mc_state = swap_mc_step(mc_state, model, kT=kT)
    assert ("energies" in mc_state.atom_extras) == (kT == float("inf"))


def test_swap_mc_init_keeps_extras(batched_diverse_state: ts.SimState) -> None:
    """Models still see inputs such as the charge, and permutations start afresh."""
    state, model = batched_diverse_state, _SpeciesFieldModel()
    state._system_extras["charge"] = torch.tensor([1.0, -2.0], device=DEVICE)
    mc_state = swap_mc_step(swap_mc_init(state, model), model, kT=float("inf"))
    assert mc_state.last_permutation.tolist() != list(range(state.n_atoms))
    mc_state = swap_mc_init(mc_state, model)
    assert mc_state.charge.tolist() == [1, -2]
    assert mc_state.last_permutation.tolist() == list(range(state.n_atoms))


def test_swap_mc_state_attributes() -> None:
    """SwapMCState extends the SimState attribute scopes with its own fields."""
    assert issubclass(SwapMCState, ts.SimState)
    assert "last_permutation" in SwapMCState._atom_attributes
    assert "energy" in SwapMCState._system_attributes
    assert SwapMCState._atom_attributes >= ts.SimState._atom_attributes
    assert SwapMCState._system_attributes >= ts.SimState._system_attributes
