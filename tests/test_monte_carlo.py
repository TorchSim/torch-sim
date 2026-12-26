from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest
import torch
from pymatgen.core import Structure

import torch_sim as ts
from tests.conftest import DEVICE, reuse_outputs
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pick_is_uniform_over_the_mask(dtype: torch.dtype) -> None:
    """Each True entry of a row is equally likely, also at the ends of [0, 1)."""
    row = torch.tensor([False, True, True, False, False, True, True, False])
    grid = (torch.arange(400, dtype=dtype) + 0.5) / 400
    picks = _pick(row.expand(400, -1), grid)
    assert picks.flatten().bincount(minlength=8).tolist() == (100 * row).tolist()
    # the ends of [0, 1) pick the first and the last entry of masks of any length
    zero, one = torch.zeros(1, dtype=dtype), torch.ones(1, dtype=dtype)
    ends = torch.cat([zero, torch.nextafter(one, zero)])
    for n_true in (1, 2, 3, 5, 7, 1000, 4096, 100_003):
        mask = torch.ones(2, n_true + 2, dtype=torch.bool)
        mask[:, [0, -1]] = False
        assert _pick(mask, ends).flatten().tolist() == [1, n_true]


@pytest.mark.parametrize("state_name", ["batched_diverse_state", "ragged_state"])
@pytest.mark.parametrize("fixed_atoms", [[], [2, 5]])
def test_generate_swaps(
    state_name: str, request: pytest.FixtureRequest, fixed_atoms: list[int]
) -> None:
    """Swaps cover all pairs of movable atoms of different species within a system."""
    state = request.getfixturevalue(state_name)
    state.atomic_numbers[-2:] = state.atomic_numbers[-1]
    state.constraints = [FixAtoms(fixed_atoms)]
    state.seed(42)
    assert torch.equal(generate_swaps(state.clone()), generate_swaps(state))
    # 600 swaps leave out one of the 56 pairs of the largest system with p = 1e-3
    swaps = torch.stack([generate_swaps(state) for _ in range(600)])
    assert swaps.shape == (600, state.n_systems, 2)
    systems, numbers = state.system_idx, state.atomic_numbers
    allowed = (systems[:, None] == systems) & (numbers[:, None] != numbers)
    allowed[fixed_atoms] = allowed[:, fixed_atoms] = False
    assert torch.equal(swaps.view(-1, 2).unique(dim=0), allowed.nonzero())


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


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_metropolis_criterion(device: str) -> None:
    """Moves are accepted where the uniform number is below exp(-dE/kT)."""
    if device != "cpu" and not getattr(torch, device).is_available():
        pytest.skip(f"{device} not available")
    cases = [  # energy change, kT, uniform number, accepted
        (-5.0, 1.0, 0.99, True),  # downhill
        (0.0, 1.0, 0.99, True),  # level
        (5.0, 1e3, 0.99, True),  # hot: exp(-0.005) = 0.995
        (5.0, 1e-3, 0.0, False),  # cold: exp(-5000) = 0 in float32
        (1.0, 2.0, 0.606, True),  # exp(-0.5) = 0.6065
        (1.0, 2.0, 0.607, False),
    ]
    delta, kT, uniform = torch.tensor([case[:3] for case in cases]).T
    energy_old = torch.full_like(delta, 10, device=device)
    energy_new, uniform = energy_old + delta.to(device), uniform.to(device)
    # one kT per system may be on the CPU, whatever the energies' device
    accepted = metropolis_criterion(energy_new, energy_old, kT, uniform)
    assert accepted.tolist() == [case[3] for case in cases]
    accepted = metropolis_criterion(energy_new, energy_old, 2.0, uniform)
    assert accepted.tolist() == [True, True, False, True, True, False]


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
@pytest.mark.parametrize("kT", [1e-9, 20.0, 1e9])
def test_monte_carlo_integration(
    batched_diverse_state: ts.SimState,
    *,
    kT: float,
    hybrid: type[_SwapNVTState] | None,
) -> None:
    """Each system takes the swap its numbers pick, or keeps its positions, by a number
    of its own, and stores the outputs of the positions it ends up with.
    """
    model = _SpeciesFieldModel()
    reuse_outputs(model)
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
    identity = torch.arange(mc_state.n_atoms, device=DEVICE)
    assert torch.equal(mc_state.last_permutation, identity)
    torch.testing.assert_close(mc_state.energy, model(batched_diverse_state)["energy"])

    n_accepted = torch.zeros(mc_state.n_systems, dtype=torch.long, device=DEVICE)
    n_steps = 20
    for _step in range(n_steps):
        uniform = mc_state.clone().rand((mc_state.n_systems, 3))  # what the step draws
        swaps = generate_swaps(mc_state, uniform[:, :2])
        proposal = mc_state.clone()
        proposal.positions[swaps] = mc_state.positions[swaps.flip(1)]
        delta = model(proposal)["energy"] - mc_state.energy
        accepted = uniform[:, 2] < torch.exp(-delta / kT)
        n_accepted += accepted
        permutation = identity.clone()
        permutation[swaps[accepted]] = swaps[accepted].flip(1)
        old_positions = mc_state.positions.clone()
        mc_state = swap_mc_step(state=mc_state, model=model, kT=kT)
        assert torch.equal(mc_state.last_permutation, permutation)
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
        mc_state.store_model_extras(fresh)  # as an MD step before the next swap does

    assert torch.all(n_accepted > 0)
    assert torch.all(n_accepted == n_steps) == (kT > 1e3)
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

    # Replaying the last move must work after the runner joins its batches.
    joined = ts.integrate(
        ragged_state,
        _SpeciesFieldModel(),
        integrator=(swap_mc_init, swap_mc_step),
        n_steps=1,
        temperature=300,
        timestep=0.001,
        batching=ts.Batching(max_atoms=5),
    )
    assert torch.equal(ragged_state.positions[joined.last_permutation], joined.positions)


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
    for idx, system in enumerate(mc_state.split()):
        assert torch.equal(mc_state[idx].last_permutation, system.last_permutation)
        assert torch.equal(
            state[idx].positions[system.last_permutation], system.positions
        )
    mc_state = swap_mc_init(mc_state, model)
    assert mc_state.charge.tolist() == [1, -2]
    assert mc_state.last_permutation.tolist() == list(range(state.n_atoms))
