import copy
import math
import pickle  # noqa: S403
import typing
import weakref
from collections.abc import Callable
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from ase import Atoms
from ase.build import bulk, graphene
from ase.neighborlist import neighbor_list

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, SimulatedGpu, ar_state, assert_same
from torch_sim.autobatching import (
    _Budget,
    _cuts,
    _determine_max_batch_size,
    _InFlightBatches,
    _is_oom,
    _margin,
    _n_edges_scalers,
    _pack_bins,
    _RunningBatch,
    _split_on_oom,
    calculate_memory_scalers,
    estimate_max_memory_scaler,
)
from torch_sim.constraints import FixAtoms
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.state import detach_state_graph
from torch_sim.typing import MemoryScaling


def ar_supercells(sizes: list[int]) -> ts.SimState:
    """Argon cells of the given numbers of conventional cells along x (4 atoms each)."""
    return ar_state([(size, 1, 1) for size in sizes])


@pytest.mark.parametrize(
    ("costs", "cap"),
    [
        *(([0.1, 0.3, 0.2, 0, 1, 2, 4, 5] * 15, cap) for cap in (0.6, 3, 32)),
        ([0.1] * 31, 0.3),
        ([], 1),
    ],
)
def test_pack_bins_matches_exhaustive_search(costs: list[float], cap: float) -> None:
    """Heaviest first, each into the fullest bin with room, ties in input order."""
    bins: list[list[int]] = []
    filled: list[float] = []
    for idx in sorted(range(len(costs)), key=costs.__getitem__, reverse=True):
        candidates = [
            pos for pos, total in enumerate(filled) if total + costs[idx] <= cap
        ]
        if candidates:
            pos = max(candidates, key=filled.__getitem__)
        else:
            pos = len(bins)
            bins.append([])
            filled.append(0.0)
        bins[pos].append(idx)
        filled[pos] += costs[idx]
    assert _pack_bins(costs, cap) == bins


def expected_density_scalers(state: ts.SimState) -> list[float]:
    """n_atoms^2 per nm^3 of the cell, cut to the atoms + 2 A along open axes."""
    expected = []
    for system in state.split():
        periodic = system.row_vector_cell[0][system.pbc[0]]
        # area or length of the periodic cell vectors, times the size across them
        volume = torch.linalg.det(periodic @ periodic.mT).sqrt().item()
        across = torch.linalg.svd(periodic).Vh[len(periodic) :]
        if len(across) == 3:
            across = torch.eye(3, dtype=across.dtype, device=across.device)
        coords = system.positions @ across.mT
        volume *= (coords.amax(0) - coords.amin(0) + 2).prod().item()
        expected.append(system.n_atoms**2 / (volume / 1000))
    return expected


@pytest.mark.parametrize(
    "make_state",
    [
        lambda si, _benzene: si,
        lambda _si, benzene: benzene,
        lambda si, _benzene: ts.SimState.from_state(
            ts.concatenate_states([si, si]), pbc=[True, False, True]
        ),
        lambda si, benzene: ts.concatenate_states(
            [si, ts.SimState.from_state(si, pbc=[True, False, True]), benzene]
        ),
        # flat along a periodic axis, with a zero cell vector along the open one
        lambda _si, _benzene: ts.io.atoms_to_state(
            [graphene(), graphene(size=(2, 1, 1))], DEVICE, DTYPE
        ),
    ],
    ids=["periodic", "molecule", "partial-pbc-batch", "mixed-pbc-batch", "graphene"],
)
def test_calculate_memory_scalers(
    si_sim_state: ts.SimState,
    benzene_sim_state: ts.SimState,
    make_state: Callable[[ts.SimState, ts.SimState], ts.SimState],
) -> None:
    """Full-pbc, partial-pbc and molecule systems each use the right volume."""
    state = make_state(si_sim_state, benzene_sim_state)
    n_atoms = calculate_memory_scalers(state, "n_atoms")
    assert n_atoms == state.n_atoms_per_system.tolist()
    density = calculate_memory_scalers(state, "n_atoms_x_density")
    assert density == pytest.approx(expected_density_scalers(state), rel=1e-5)

    with pytest.raises(ValueError, match="Invalid metric"):
        calculate_memory_scalers(state, "invalid_metric")  # ty: ignore[invalid-argument-type]


def test_costs_default_to_the_metric_of_the_model(lj_model: LennardJonesModel) -> None:
    """Without a metric the model's own counts, and edges up to 6 Å."""
    state = ar_supercells([1, 2])
    for metric in typing.get_args(MemoryScaling):
        lj_model._memory_scales_with = metric
        costs = ts.Batching(limit=1e6)._budget(state, [lj_model]).costs
        assert costs == calculate_memory_scalers(state, metric, 6.0)


@pytest.mark.parametrize(
    "settings",
    [
        {"max_atoms": 4, "metric": "n_atoms"},
        {"max_atoms": 4, "limit": 4},
        {"limit": math.nan},
        {"padding": 0},
        {"padding": 1.1},
        {"scale_factor": 1},
        {"max_probe_atoms": 0},
    ],
)
def test_invalid_settings(settings: dict[str, Any]) -> None:
    """Settings that conflict or make no sense raise at once."""
    with pytest.raises(ValueError, match=r"alone|finite and positive|Invalid probe"):
        ts.Batching(**settings)


def test_edge_costs_match_ase(lj_model: LennardJonesModel, benzene_atoms: Atoms) -> None:
    """Edges are those of ASE for hcp, whose cell catches row/column mixups, and a
    molecule. Budgets charge an isolated atom as well."""
    systems = [
        bulk("Mg", "hcp", a=3.2, c=5.2).repeat((3, 3, 2)),
        benzene_atoms,
        Atoms("Ar", cell=[20] * 3, pbc=True),
    ]
    state = ts.io.atoms_to_state(systems, DEVICE, DTYPE)
    expected = [len(neighbor_list("i", atoms, 5.0)) for atoms in systems]
    assert calculate_memory_scalers(state, "n_edges", 5.0) == expected
    policy = ts.Batching(metric="n_edges", limit=1e6, cutoff=5.0)
    assert policy._budget(state, [lj_model]).costs == [*expected[:2], 1]


@pytest.mark.parametrize("max_atoms_per_chunk", [1, 16, 40, 10_000])
def test_n_edges_scalers_chunked(
    ar_supercell_sim_state: ts.SimState,
    si_sim_state: ts.SimState,
    max_atoms_per_chunk: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passes hold whole systems, exceed the bound only alone, and match a single pass."""
    state = ts.concatenate_states(
        [ar_supercell_sim_state, si_sim_state, si_sim_state, ar_supercell_sim_state]
    )
    single = _n_edges_scalers(state, cutoff=5.0, max_atoms_per_chunk=state.n_atoms)
    passes: list[tuple[int, int]] = []
    real_nl = ts.autobatching.torchsim_nl

    def recording_nl(**kwargs: Any) -> Any:
        passes.append((int(kwargs["system_idx"].max()) + 1, kwargs["positions"].shape[0]))
        return real_nl(**kwargs)

    monkeypatch.setattr(ts.autobatching, "torchsim_nl", recording_nl)
    chunked = _n_edges_scalers(state, cutoff=5.0, max_atoms_per_chunk=max_atoms_per_chunk)

    assert chunked == single
    assert sum(n_sys for n_sys, _ in passes) == state.n_systems
    assert sum(n_at for _, n_at in passes) == state.n_atoms
    assert all(n_at <= max_atoms_per_chunk or n_sys == 1 for n_sys, n_at in passes)


@pytest.mark.parametrize(
    ("group_idx", "limit", "batches"),
    [
        ([0, 1, 2], 20, [[2, 0], [1]]),  # the largest leads, one small system waits
        ([0, 0, 1], 20, [[1], [0]]),  # a group never spans batches
        ([0, 0, 1], 24, [[0, 1]]),  # but shares one when both fit
    ],
)
def test_plans_batch_whole_groups(
    lj_model: LennardJonesModel,
    group_idx: list[int],
    limit: int,
    batches: list[list[int]],
) -> None:
    """Batches hold as many whole groups as fit, in the order of their plan."""
    state = ar_supercells([1, 1, 4])
    state.group_idx = torch.tensor(group_idx)
    plan = ts.Batching(max_atoms=limit).plan(state, lj_model)
    assert plan.batches == tuple(map(tuple, batches))
    for (batch, system_indices), groups in zip(plan.split(state), batches, strict=True):
        assert [group_idx[idx] for idx in system_indices] == [
            group for group in groups for _ in range(group_idx.count(group))
        ]
        assert batch.n_groups == len(groups)
        assert torch.equal(batch.positions, state[system_indices].positions)


def test_plan_outlives_a_shrinking_cell(lj_model: LennardJonesModel) -> None:
    """A plan made for one chunk of an NPT run holds for the next, whose systems may cost
    more than the limit."""
    state = ar_supercells([1, 1])
    (cost, _) = calculate_memory_scalers(state, "n_atoms_x_density")
    policy = ts.Batching(metric="n_atoms_x_density", limit=1.01 * cost)
    plan = policy.plan(state, lj_model)
    state.set_cell(state.cell * 0.98, scale_atoms=True)
    with pytest.raises(ValueError, match="group 0 exceeds the limit"):
        policy.plan(state, lj_model)
    assert [indices for _, indices in plan.split(state)] == [[0], [1]]


def test_plans_of_your_own_batches(
    lj_model: LennardJonesModel, simulated_gpu: SimulatedGpu
) -> None:
    """Your own batches are probed at the size of the largest and checked when planned,
    and on every use for the layout of the groups."""
    state = ar_supercells([1] * 16)
    policy = ts.Batching(metric="n_atoms")
    batches = [list(range(14)), [15, 14]]
    plan = policy.plan(state, lj_model, batches=batches)
    assert simulated_gpu.tried == [64]
    assert plan.batches == tuple(map(tuple, batches))
    expected = ts.static(state, lj_model)
    for props, ref in zip(
        ts.static(state, lj_model, batching=plan), expected, strict=True
    ):
        torch.testing.assert_close(props["forces"], ref["forces"], rtol=0, atol=1e-12)

    for wrong in ([[0, 16]], [range(16), [0]], [range(16), []], [[0]]):
        with pytest.raises(ValueError, match=r"in plan|Plan must include"):
            policy.plan(state, lj_model, batches=wrong)
    with pytest.raises(ValueError, match="batch exceeds the limit: 56"):
        ts.Batching(max_atoms=55).plan(state, lj_model, batches=batches)
    with pytest.raises(ValueError, match="layout has changed"):
        ts.static(state[:3], lj_model, batching=plan)


def test_custom_metric(lj_model: LennardJonesModel) -> None:
    """A custom metric gives one finite nonnegative cost per group, which add up to the
    limit in packing and in dispatch alike."""
    state = ar_supercells([1] * 18)
    policy = ts.Batching(metric=lambda batch: [0.1] * batch.n_groups, limit=0.6)
    plan = policy.plan(state, lj_model)  # while sum([0.1] * 6) > 0.6
    assert list(map(len, plan.batches)) == [6, 6, 6]
    costs = torch.ones(18)
    for wrong in (costs[:, None], costs[:3], [-1, *costs[1:]], costs * math.inf):
        with pytest.raises(ValueError, match="cost"):
            replace(policy, metric=lambda _, wrong=wrong: wrong).plan(state, lj_model)
    with pytest.raises(ValueError, match="requires an explicit limit"):
        replace(policy, limit=None)


@pytest.mark.parametrize("limit", [4, 5, 8])
def test_in_flight_batches_restore_whole_groups(
    lj_model: LennardJonesModel, limit: int
) -> None:
    """Groups retire once all their systems converge, and come back in input order with
    their constraints however the batch fills and drains."""
    group_sizes = [3, 1, 1, 1, 4, 2]
    atoms = [Atoms("Ar", [(idx, 0, 0)], cell=[1] * 3) for idx in range(12)]
    state = ts.io.atoms_to_state(atoms, DEVICE, DTYPE)
    state.group_idx = torch.arange(6, device=DEVICE).repeat_interleave(
        torch.tensor(group_sizes, device=DEVICE)
    )
    state.constraints = [FixAtoms([0, 2, 4, 7, 10])]
    state.system_extras["energy"] = torch.ones(12, device=DEVICE, requires_grad=True)
    with pytest.raises(ValueError, match="Optimizer group 4 exceeds the limit 3"):
        ts.Batching(max_atoms=3)._budget(state, [lj_model])
    budget = ts.Batching(max_atoms=limit)._budget(state, [lj_model])
    batcher = _InFlightBatches(state, budget)
    generator = torch.Generator().manual_seed(0)

    batch, completed = batcher.start(), []
    with pytest.raises(TypeError, match=r"must be boolean, got torch.int64"):
        batcher.retire(batch, torch.ones(batch.n_systems, dtype=torch.long))
    while batch is not None:
        group_ids = batcher.current_idx
        groups = batch.group_idx.tolist()
        assert groups == sorted(groups)
        assert [groups.count(pos) for pos in range(len(group_ids))] == [
            group_sizes[idx] for idx in group_ids
        ]
        converged = torch.rand(batch.n_systems, generator=generator) < 0.5
        done = [
            idx
            for pos, idx in enumerate(group_ids)
            if converged[batch.group_idx.cpu() == pos].all()
        ]
        remaining, retired = batcher.retire(batch, converged)
        if retired is not None:
            assert not retired.energy.requires_grad  # or it keeps its graph in memory
            completed += retired.split_groups()
        assert batcher.retired_idx[len(batcher.retired_idx) - len(done) :] == done
        assert len(batcher.retired_idx) == len(completed)
        batch = batcher.refill(remaining)

    restored = ts.concatenate_states(batcher.restore_original_order(completed))
    assert torch.equal(restored.positions, state.positions)
    assert torch.equal(restored.group_idx, state.group_idx)
    (fix_atoms,) = restored.constraints
    assert isinstance(fix_atoms, FixAtoms)
    assert fix_atoms.atom_idx.tolist() == [0, 2, 4, 7, 10]


def test_replicas_share_pending_groups(lj_model: LennardJonesModel) -> None:
    """Replicas start with the groups given to them, admit the others from one queue,
    track their own batches and draw noise of their own for every system."""
    state = ar_supercells([1] * 8)
    state.seed(123)
    budget = ts.Batching(max_atoms=8)._budget(state, [lj_model] * 2)
    replicas = _InFlightBatches(state, budget)._replicas([[0, 5], [1, 2]])
    draws = []
    for replica, admitted in zip(replicas, ([3, 4], [6, 7]), strict=True):
        running, started = _RunningBatch(replica), replica.current_idx
        first = running.start()
        assert running.current_idx == started
        running.retire(first, torch.ones(2, dtype=torch.bool))
        running.admitted, running.pending = replica._admit_for([])
        second = running.start()
        assert running.current_idx == admitted
        assert replica.retired_idx == running.retired_idx == started
        assert running.pending == (replica is replicas[0])
        draws += [batch.rand((batch.n_systems, 8)) for batch in (first, second)]
    assert torch.cat(draws).unique(dim=0).shape[0] == state.n_systems


def test_detach_state_graph_drops_grad_but_keeps_values(
    si_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """detach_state_graph detaches grad tensors, extras and thermostat chains in place
    (UMA leak), keeping values."""
    # models can return extra outputs that carry a graph as well
    weight = torch.ones((), dtype=DTYPE, device=DEVICE, requires_grad=True)
    si_sim_state.store_model_extras(
        {
            "node_feats": weight.expand(si_sim_state.n_atoms),
            "uncertainty": weight.expand(si_sim_state.n_systems),
        }
    )
    # Give one tensor attribute an autograd graph, as UMA's energy would carry.
    grad_positions = (si_sim_state.positions.detach().clone().requires_grad_()) * 2
    values_before = grad_positions.detach().clone()
    si_sim_state.positions = grad_positions
    masses_before = si_sim_state.masses  # a plain, non-grad tensor
    assert si_sim_state.positions.requires_grad

    returned = detach_state_graph(si_sim_state)

    assert returned is si_sim_state  # detaches in place
    assert not si_sim_state.positions.requires_grad
    assert si_sim_state.positions.grad_fn is None
    assert torch.allclose(si_sim_state.positions, values_before)  # values unchanged
    assert si_sim_state.masses is masses_before  # non-grad tensors left as-is
    for extra in (
        si_sim_state.atom_extras["node_feats"],
        si_sim_state.system_extras["uncertainty"],
    ):
        assert not extra.requires_grad
        assert (extra == 1).all()

    # a chain picks up the graph of forces that carry one, and grows it every step
    nvt = ts.nvt_nose_hoover_init(si_sim_state, lj_model, kT=0.01, dt=0.001)
    nvt.chain = replace(nvt.chain, momenta=weight.expand_as(nvt.chain.momenta))
    chain = detach_state_graph(nvt).chain
    assert not chain.momenta.requires_grad
    assert (chain.momenta == 1).all()


def test_is_oom() -> None:
    """Out-of-memory errors of PyTorch, Warp and cuequivariance are told from others."""
    for error in (
        torch.cuda.OutOfMemoryError("20 MiB"),
        RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        # Warp / nvalchemiops allocator (used by ORB v3 neighbor lists)
        RuntimeError("Failed to allocate 2556 bytes on device 'cuda:0'"),
        RuntimeError("Reason=cudaErrorMemoryAllocation:out of memory"),
        RuntimeError("RESOURCE_EXHAUSTED: Out of memory while trying to allocate"),
    ):
        assert _is_oom(error)
    assert not _is_oom(RuntimeError("shape mismatch in einsum"))


@pytest.mark.parametrize(
    ("sizes", "settings", "capacity", "tried", "batches"),
    [
        # the largest size that fits is the fastest, 54 copies, padded to 48.6
        (
            [1] * 400,
            {},
            99,
            [445, 1, 2, 3, 5, 8, 13, 21, 34, 54, 86, 138],
            [48] * 8 + [16],
        ),
        # 8 fails, 5 fits: two steps below the failure, padded
        ([1] * 10, {}, 5, [12, 1, 2, 3, 5, 8], [2] * 5),
        # 13 would cost more than the 12 that failed, so it fails untried
        ([1] * 10, {}, 9, [12, 1, 2, 3, 5, 8], [4, 4, 2]),
        ([1] * 10, {}, math.inf, [12], [10]),  # all fit with room to spare
        ([1] * 2, {}, 1, [3, 1, 2], [1, 1]),  # not padded below a group
        ([1], {}, 0, [], [1]),  # nothing to find out if no batch can be smaller
        # sizes grow by one when rounding stalls, up to the ceiling
        (
            [1] * 9,
            {"scale_factor": 1.1, "max_probe_atoms": 20},
            math.inf,
            [1, 2, 3, 4, 5],
            [4, 4, 1],
        ),
        ([1] * 9, {"scale_factor": 2, "padding": 1}, 7, [9, 1, 2, 4, 8], [2] * 4 + [1]),
        # 6 cells fit, tried with a margin of one more small system
        ([3, 1, 1, 1], {}, 7, [7], [4]),
        # the largest system alone fits, and the others with each other
        ([4, 1, 1, 1], {}, 5, [8, 4, 1, 2, 3, 5], [1, 3]),
        # two replicas try their halves, then run in rounds of one batch each
        ([2, 2, 1, 2], {"n_replicas": 2}, 6, [6, 6], [2, 2]),
        (
            [1] * 10,
            {"n_replicas": 2},
            5,
            [6, 6, *[1, 2, 3, 5] * 2],
            [1, 2, 2, 1, 2, 2],
        ),
    ],
)
def test_probed_plans(
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
    sizes: list[int],
    settings: dict[str, Any],
    capacity: float,
    tried: list[int],
    batches: list[int],
) -> None:
    """Without a limit, the whole input is tried and then copies of its cheapest and
    costliest system. Sizes and the capacity are in cells of 4 atoms."""
    simulated_gpu.capacity = 4 * capacity
    state = ar_supercells(sizes)
    state.seed(0)  # so that copies need streams of their own
    n_replicas = settings.pop("n_replicas", 1)
    models = [lj_model] + [copy.deepcopy(lj_model) for _ in range(n_replicas - 1)]
    policy = ts.Batching(metric="n_atoms", **settings)
    assert list(map(len, policy._budget(state, models).pack())) == batches
    assert simulated_gpu.tried == [4 * size for size in tried]
    policy._budget(state[: len(sizes) - 1 or 1], models)  # later inputs share the result
    assert simulated_gpu.tried == [4 * size for size in tried]


def test_probed_batches_stop_where_speed_saturates(
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batches are as small as is nearly as fast, except for a larger system."""
    simulated_gpu.capacity = 20
    monkeypatch.setattr(  # as many atoms per second from 8 atoms on
        ts.autobatching, "_forward_seconds", lambda sample, _: max(sample.n_atoms, 8)
    )
    state, policy = ar_supercells([1, 1, 1, 1, 3]), ts.Batching(metric="n_atoms")
    assert policy.plan(state, lj_model).batches == ((4,), (0, 1), (2, 3))
    in_flight = _InFlightBatches(state, policy._budget(state, [lj_model]))
    assert in_flight.start().n_atoms == 8


def test_group_above_the_target_joins_a_batch() -> None:
    """It doesn't hold up those behind it until a batch is empty, unless the limit
    leaves no room."""
    for limit, current in ((16, [1, 2]), (15, [1])):
        budget = _Budget([4, 4, 12, 4], limit, target=8, n_workers=1)
        batcher = _InFlightBatches(ar_supercells([1, 1, 3, 1]), budget)
        remaining, _retired = batcher.retire(batcher.start(), torch.tensor([True, False]))
        batcher.refill(remaining)
        assert batcher.current_idx == current


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (torch.cuda.OutOfMemoryError("CUDA out of memory"), "does not fit on the device"),
        (RuntimeError("shape mismatch"), "shape mismatch"),
    ],
)
def test_probe_errors(
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    match: str,
) -> None:
    """A single system that doesn't fit is reported, and other errors propagate."""
    assert not simulated_gpu.tried
    measure = Mock(side_effect=error)
    monkeypatch.setattr(ts.autobatching, "_measure_model_memory_forward", measure)
    with pytest.raises(RuntimeError, match=match):
        ts.Batching().plan(ar_supercells([1, 1]), lj_model)


def test_probes_hold_for_inputs_that_are_no_sparser(
    lj_model: LennardJonesModel, simulated_gpu: SimulatedGpu
) -> None:
    """Atoms take memory that the density metric doesn't count, so neither a batch that
    ran nor a sweep says how many atoms of a sparser input fit."""
    simulated_gpu.capacity = 40
    policy = ts.Batching(metric="n_atoms_x_density")
    for scale, n_systems, probes in (
        (1, 8, True),
        (2, 20, True),
        (2.02, 20, False),  # the padding covers systems that expanded a little
        (3, 30, True),
        (1, 8, False),
    ):
        state = ar_supercells([1] * n_systems)
        state.set_cell(state.cell * scale, scale_atoms=True)
        simulated_gpu.tried.clear()
        batches = policy.plan(state, lj_model).batches
        assert max(map(len, batches)) * 4 <= simulated_gpu.capacity
        # one that ran whole does again, also after another one didn't
        assert (len(batches) == 1) == (n_systems == 8)
        assert bool(simulated_gpu.tried) == probes
    # pickles without its probe results
    assert pickle.loads(pickle.dumps(policy)) == policy  # noqa: S301


@pytest.mark.parametrize(
    ("costs", "room", "expected"),
    [
        ([4.0] * 14, 56 / 0.9 - 56, [0, 13]),  # rounds up, to 16 of 14 / 0.9 = 15.6
        ([4.0] * 9, 36 / 0.9 - 36, [0]),  # 9 / 0.9 = 10, however it rounds
        ([1.0, 5.0, 2.0, 100.0], 7.5, [1, 2, 0]),
        # a dilute gas can't fill the margin with millions of copies
        ([1000.0, 1e-6], 111.0, [1]),
    ],
)
def test_probe_margin(costs: list[float], room: float, expected: list[int]) -> None:
    """The margin of a probed batch holds different groups of the batch."""
    assert _margin(range(len(costs)), costs, room) == expected


def test_estimate_max_memory_scaler(
    lj_model: LennardJonesModel, simulated_gpu: SimulatedGpu
) -> None:
    """Copies of the cheapest and of the costliest group bound the metric, in float64."""
    state = ar_supercells([2, 2, 3, 3, 5, 5])  # 4 atoms per cell
    state.group_idx = torch.tensor([0, 0, 1, 1, 2, 2])
    simulated_gpu.capacity = 80
    costliest = 399.74264818149237  # rounded down by float32
    metrics = [300, 350, costliest]
    assert estimate_max_memory_scaler(state, lj_model, metrics) == costliest
    assert simulated_gpu.tried == [16, 32, 48, 80, 128, 40, 80, 120]
    with pytest.raises(ValueError, match=r"one metric value per optimizer group \(3\)"):
        estimate_max_memory_scaler(state, lj_model, [1.0] * 6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("probe_ooms", [True, False])
def test_determine_max_batch_size_releases_cached_memory(
    *,
    si_sim_state: ts.SimState,
    monkeypatch: pytest.MonkeyPatch,
    probe_ooms: bool,
) -> None:
    """The probe runs on the model's GPU and releases its cache on every exit path."""
    caller = torch.cuda.current_device()
    device = torch.device("cuda", (caller + 1) % torch.cuda.device_count())
    model = LennardJonesModel(device=device)
    state = si_sim_state.to(device)
    n_calls = 0

    def forward(batch: ts.SimState) -> dict[str, torch.Tensor]:
        nonlocal n_calls
        n_calls += 1
        assert batch.device == device
        assert torch.cuda.current_device() == device.index
        # Reserve a chunk and release it, so it lands in PyTorch's cache the
        # way a real probe's activations do.
        buffer = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")
        del buffer
        # A single system must fit, so the OOM comes from the second probe on
        if probe_ooms and n_calls > 1:
            raise RuntimeError("CUDA out of memory")
        return {}

    monkeypatch.setattr(model, "forward", forward)
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_reserved(device)

    _determine_max_batch_size(state, model, max_atoms=10_000)

    assert n_calls >= 2
    assert torch.cuda.current_device() == caller
    assert torch.cuda.memory_reserved(device) <= baseline


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
@pytest.mark.parametrize("group_idx", [None, [0, 0, 1]])
def test_states_split_and_batch_on_mps(
    lj_model: LennardJonesModel, group_idx: list[int] | None
) -> None:
    """MPS has no float64, so splitting and batching must not need it."""
    device = torch.device("mps")
    state = ts.SimState(
        positions=torch.rand(5, 3, device=device),
        masses=torch.ones(5, device=device),
        cell=torch.eye(3, device=device).repeat(3, 1, 1),
        pbc=False,
        atomic_numbers=torch.ones(5, dtype=torch.long, device=device),
        system_idx=torch.tensor([0, 0, 1, 2, 2], device=device),
    )
    if group_idx is not None:
        state.group_idx = torch.tensor(group_idx, device=device)

    assert [system.n_atoms for system in state.split()] == [2, 1, 2]
    assert sum(group.n_atoms for group in state.split_groups()) == 5
    assert len(state.clone().pop(0)) == 1
    policy = ts.Batching(max_atoms=3)
    plan = policy.plan(state, lj_model)
    assert [batch.n_atoms for batch, _ in plan.split(state)] == [3, 2]
    batcher = _InFlightBatches(state, policy._budget(state, [lj_model]))
    assert batcher.start().n_atoms == 3


@pytest.mark.parametrize("seeded", [True, False])
def test_batches_draw_noise_of_their_own(
    lj_model: LennardJonesModel, *, seeded: bool
) -> None:
    """Noise comes from the systems' streams, whatever their batch, or from torch's
    generator in turn for an unseeded state."""

    def run(global_seed: int, max_atoms: int = 4) -> torch.Tensor:
        state = ar_state([(1, 1, 1)] * 2)
        state.positions[4:] = state.positions[:4]
        if seeded:
            state.seed(731)
        torch.manual_seed(global_seed)
        before = torch.get_rng_state()
        final = ts.integrate(
            state,
            lj_model,
            n_steps=1,
            integrator=ts.Integrator.nvt_langevin,
            temperature=80,
            timestep=0.001,
            batching=ts.Batching(max_atoms=max_atoms),
        )
        assert torch.equal(before, torch.get_rng_state()) == seeded
        assert (final._rng_streams is not None) == seeded
        return final.momenta

    momenta = run(5)
    assert_same(run(5), momenta)
    assert torch.allclose(run(6), momenta) == seeded
    if seeded:
        assert_same(run(5, max_atoms=8), momenta, atol=1e-12)
    # equal systems don't repeat each other's noise
    first, second = momenta.view(2, -1)
    assert not torch.allclose(first, second)


class CrampedLJ(LennardJonesModel):
    """LJ that runs out of memory above a number of atoms and adds outputs of all kinds.

    It reuses its output buffers.
    """

    def __init__(self, capacity: float) -> None:
        super().__init__(
            sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, compute_stress=True
        )
        self.capacity = capacity
        self.error: Exception = torch.cuda.OutOfMemoryError("CUDA out of memory")
        self.bias = torch.nn.Parameter(torch.zeros((), dtype=DTYPE))
        self.served: list[list[int]] = []  # the groups of every call that fit
        self.failed: list[weakref.ref] = []  # the memory of every call that didn't
        self.returned: list[torch.Tensor] = []

    def forward(self, state: ts.SimState, **kwargs: Any) -> dict[str, Any]:
        """Fail above the capacity, else return LJ outputs and others to join or drop."""
        assert not any(ref() is not None for ref in self.failed), "a failed call leaks"
        scratch = torch.zeros(state.n_atoms)
        if state.n_atoms > self.capacity:
            self.failed.append(weakref.ref(scratch))
            raise type(self.error)(*self.error.args)
        self.served.append(state.group_idx.tolist())
        for buffer in self.returned:  # as a model that reuses its output buffers
            buffer.detach().zero_()
        output = super().forward(state)
        output |= {
            "energy": output["energy"] + self.bias,  # carries a graph
            "shift": 2 * state.system_extras["shift"],
            "tag": state.atom_extras["tag"] + kwargs.get("offset", 1),
            "weight": state.masses * state.atomic_numbers,
            "total": output["energy"].sum(),
            "pair": torch.arange(2),  # as long as a chunk of two systems
        }
        self.returned = list(output.values())
        return output | {"note": "not a tensor"}


def tagged(state: ts.SimState) -> ts.SimState:
    """The state with extras that differ between all systems and atoms."""
    state.system_extras["shift"] = torch.arange(state.n_systems, dtype=DTYPE)
    state.atom_extras["tag"] = torch.arange(state.n_atoms, dtype=DTYPE)
    return state


def test_split_calls_match_whole_ones() -> None:
    """A model call that runs out of memory is repeated in chunks of whole groups."""
    cubic, primitive = bulk("Ar", "fcc", a=5.26, cubic=True), bulk("Ar", "fcc", a=5.26)
    cluster = cubic.copy()
    cluster.pbc = False
    # a triclinic cell and a cluster among groups of 5, 12 and 16 atoms
    systems = [primitive, cubic, cubic * (2, 1, 1), cluster, cubic * (2, 2, 1)]
    for seed, atoms in enumerate(systems):
        atoms.rattle(0.05, seed=seed)
    state = tagged(ts.io.atoms_to_state(systems, torch.device("cpu"), DTYPE))
    state.group_idx = torch.tensor([0, 0, 1, 1, 2])
    state.masses = 1 + state.atom_extras["tag"]  # LJ reads neither
    state.atomic_numbers = 1 + torch.arange(state.n_atoms).flip(0)
    expected = CrampedLJ(math.inf)(state)

    model: Any = CrampedLJ(16)
    model._memory_scales_with = "n_edges"  # which are slow to count, so not used
    splitter: Any = _split_on_oom(model)
    assert isinstance(splitter, CrampedLJ)  # step functions check the type
    output = splitter(state)
    # all 33 atoms fail, then the 17 of the first two groups
    assert model.served == [[0, 0], [0, 0], [0]]
    assert len(model.failed) == splitter.n_failed == 2
    # Joined: one entry per atom or system. Dropped: what describes a single chunk,
    # which only some chunks may mistake for per-system values.
    assert output.keys() == {"energy", "forces", "stress", "shift", "tag", "weight"}
    for key, value in output.items():
        assert not value.requires_grad
        torch.testing.assert_close(value, expected[key].detach(), rtol=0, atol=1e-12)
    # which arguments hold a value per system isn't known, so the caller sees the error
    with pytest.raises(torch.cuda.OutOfMemoryError):
        splitter(state, offset=torch.arange(state.n_atoms))
    weakref.ref(splitter)  # as for the probes of a batched run within a step
    splitter.retain_graph = True  # set on the model
    assert model.retain_graph
    assert splitter(state)["energy"].requires_grad

    model.requires_fixed_batch = True
    assert _split_on_oom(model) is model


@pytest.mark.parametrize(
    ("capacity", "calls", "served", "n_failed"),
    [
        # every half fails once, its other half is split up front
        (1, [8], [[1] * 8], 3),
        # Nine fail and run as five and four. Ten stay in fives, as halfway to the nine
        # takes two chunks too. Fourteen and sixteen are cut halfway from the cost that
        # ran to the one that failed, which saves a chunk.
        (8, [9, 10, 14, 16], [[5, 4], [5, 5], [7, 7], [8, 8]], 1),
        # Halfway, at seven, fails once. Later calls don't reach for it.
        (6, [9, 14, 14], [[5, 4], [5, 2, 5, 2], [5, 5, 4]], 2),
    ],
)
def test_split_finds_the_largest_chunks_that_fit(
    capacity: int, calls: list[int], served: list[list[int]], n_failed: int
) -> None:
    """Later calls are split up front, into as few chunks as are known to fit or may."""
    model = CrampedLJ(capacity)
    splitter: Any = _split_on_oom(model)
    for n_groups, expected in zip(calls, served, strict=True):
        model.served.clear()
        state = ts.io.atoms_to_state(
            [bulk("Ar", "fcc", a=5.26)] * n_groups, torch.device("cpu"), DTYPE
        )
        splitter(tagged(state))
        assert list(map(len, model.served)) == expected
    assert splitter.n_failed == n_failed
    # memory may have been short for a moment only
    model.capacity = math.inf
    for _ in range(1200):
        splitter(state)
    model.served.clear()
    splitter(state)
    assert list(map(len, model.served)) == [calls[-1]]
    assert _cuts([0.3, 0.1, 0.2], ceiling=0.3) == [0, 1, 3]  # although 0.1 + 0.2 > 0.3


def test_split_of_sparse_systems_leaves_dense_ones_whole() -> None:
    """Memory grows with atoms too, so a failed call of molecules, which have few
    neighbors, doesn't split later calls of crystals that take as much memory."""
    box, crystal = Atoms("Ar", cell=[20] * 3, pbc=True), bulk("Ar", "fcc", a=5.26)
    device = torch.device("cpu")
    model = CrampedLJ(16)
    splitter: Any = _split_on_oom(model)
    splitter(tagged(ts.io.atoms_to_state([box] * 24, device, DTYPE)))
    model.served.clear()
    splitter(tagged(ts.io.atoms_to_state([crystal] * 12, device, DTYPE)))
    assert max(map(len, model.served)) >= 6


@pytest.mark.parametrize(
    ("error", "device", "n_tries"),
    [
        (torch.cuda.OutOfMemoryError("CUDA out of memory"), "cuda:0", 2),
        (RuntimeError("Failed to allocate 64 bytes"), "cpu", 1),
    ],
)
def test_split_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception, device: str, n_tries: int
) -> None:
    """One group can't be split, only tried again on a GPU once its cache is emptied."""
    # the model claims to run on the device, where memory is released
    monkeypatch.setattr(CrampedLJ, "device", torch.device(device))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    release = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", release)
    model = CrampedLJ(3)
    model.error = error
    splitter: Any = _split_on_oom(model)
    state = tagged(ar_supercells([1, 1]))
    with pytest.raises(type(error), match=str(error)):
        splitter(state[[0]])
    assert len(model.failed) == n_tries == 1 + release.call_count
    if device == "cuda:0":  # which may be all the room it needed
        release.side_effect = lambda: setattr(model, "capacity", 4)
        assert splitter(state[[0]])["forces"].shape == (4, 3)
    model.capacity, model.error = 3, ValueError("broken")
    with pytest.raises(ValueError, match="broken"):
        splitter(state)
    assert splitter.n_failed == 0
