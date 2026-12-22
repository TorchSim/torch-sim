import contextlib
import copy
import math
import random
import threading
import weakref
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import pytest
import torch
from ase import Atoms
from ase.build import bulk, graphene
from ase.neighborlist import neighbor_list

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, SimulatedGpu, assert_same
from torch_sim.autobatching import (
    _Budget,
    _cuts,
    _determine_max_batch_size,
    _FixedBatches,
    _forget_split,
    _InFlightBatches,
    _margin,
    _n_edges_scalers,
    _pack_bins,
    _split_on_oom,
    calculate_memory_scalers,
    estimate_max_memory_scaler,
)
from torch_sim.constraints import FixAtoms
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.state import detach_state_graph
from torch_sim.typing import MemoryScaling


@pytest.mark.parametrize(
    ("weights", "max_volume", "expected"),
    [
        pytest.param([1, 2, 1], 2, [[1], [0, 2]], id="exact-fit"),
        pytest.param([42, 24], 20, [[0], [1]], id="no-fit"),
        pytest.param([3, 1, 2, 2], 4, [[0, 1], [2, 3]], id="fullest-bin-first"),
        pytest.param([], 1.0, [], id="empty"),
    ],
)
def test_pack_bins(
    weights: list[float], max_volume: float, expected: list[list[int]]
) -> None:
    """Indices are packed heaviest first, each into the fullest bin with room."""
    assert _pack_bins(weights, max_volume) == expected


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


@pytest.mark.parametrize(
    "state_name", ["si_sim_state", "benzene_sim_state", "ar_double_sim_state"]
)
def test_n_edges_scalers_shape(request: pytest.FixtureRequest, state_name: str) -> None:
    """n_edges scalers of periodic, molecular and batched states: a float per system."""
    state = request.getfixturevalue(state_name)
    result = _n_edges_scalers(state, cutoff=5.0)
    assert isinstance(result, list)
    assert len(result) == state.n_systems
    assert all(isinstance(v, float) for v in result)
    assert all(v >= 0 for v in result)


def test_n_edges_scalers_match_ase() -> None:
    """Edge counts match ASE for hcp, whose cell catches row/column mixups."""
    hcp = bulk("Mg", "hcp", a=3.2, c=5.2).repeat((3, 3, 2))
    hcp_state = ts.io.atoms_to_state(hcp, device=DEVICE, dtype=DTYPE)
    assert _n_edges_scalers(hcp_state, cutoff=5.0) == [
        float(len(neighbor_list("i", hcp, 5.0)))
    ]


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


def budget_for(
    state: ts.SimState,
    model: LennardJonesModel,
    limit: float | None,
    metric: MemoryScaling = "n_atoms",
    cutoff: float = 6.0,
) -> Any:
    """The budget of a metric limit on one device."""
    policy = ts.Batching(metric=metric, limit=limit, cutoff=cutoff)
    return policy._budget(state, [model])


def fixed_batches(
    states: ts.SimState | list[ts.SimState],
    model: LennardJonesModel,
    limit: float | None,
    metric: MemoryScaling = "n_atoms",
    cutoff: float = 6.0,
) -> _FixedBatches:
    """Pack the states' groups into fixed batches within a metric limit."""
    state = ts.concatenate_states(states) if isinstance(states, list) else states
    policy = ts.Batching(metric=metric, limit=limit, cutoff=cutoff)
    return _FixedBatches(state, *policy._plan(state, [model]))


def in_flight(
    states: ts.SimState | list[ts.SimState],
    model: LennardJonesModel,
    limit: float,
    n_devices: int = 1,
    **kwargs: Any,
) -> _InFlightBatches:
    """Admit the first batch of the states' groups within a metric limit."""
    state = ts.concatenate_states(states) if isinstance(states, list) else states
    budget = budget_for(state, model, limit, **kwargs)
    return _InFlightBatches(state, budget, n_devices=n_devices)


def swap(
    batcher: _InFlightBatches,
    state: ts.SimState,
    converged: torch.Tensor,
    initialize: Callable[[ts.SimState, list[int]], ts.SimState] | None = None,
) -> tuple[ts.SimState | None, list[ts.SimState]]:
    """Retire converged groups and refill the batch, as optimize does each swap."""
    remaining, retired = batcher.retire(state, converged)
    completed = [] if retired is None else retired.split_groups()
    return batcher.refill(remaining, initialize=initialize), completed


def assert_binned_in_original_order(
    batcher: _FixedBatches, states: list[ts.SimState]
) -> None:
    """Iterate the batcher's bins and check that restoring them gives back states."""
    batches_with_indices = list(batcher)
    assert [indices for _, indices in batches_with_indices] == batcher.batches
    restored = batcher.restore_original_order(
        [batch for batch, _ in batches_with_indices]
    )
    assert len(restored) == len(states)
    for restored_state, state in zip(restored, states, strict=True):
        assert restored_state.n_atoms == state.n_atoms
        assert torch.equal(restored_state.atomic_numbers, state.atomic_numbers)


@pytest.mark.parametrize(
    ("memory_scales_with", "max_memory_scaler"),
    [("n_atoms", 260.0), ("n_atoms", None), ("n_edges", 1e6)],
)
def test_fixed_batches(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
    memory_scales_with: MemoryScaling,
    max_memory_scaler: float | None,
) -> None:
    """Bins by each state's metric under a given or estimated limit, restoring order."""
    simulated_gpu.capacity = 260  # one state at a time
    states = [si_sim_state, fe_supercell_sim_state]
    batcher = fixed_batches(
        states, lj_model, max_memory_scaler, metric=memory_scales_with, cutoff=5.0
    )

    assert batcher.costs == [
        calculate_memory_scalers(state, memory_scales_with, cutoff=5.0)[0]
        for state in states
    ]
    assert_binned_in_original_order(batcher, states)
    assert len(batcher.batches) == (1 if memory_scales_with == "n_edges" else 2)
    assert bool(simulated_gpu.tried) == (max_memory_scaler is None)


@pytest.mark.parametrize(
    ("group_idx", "limit", "batch_layouts"),
    [
        ([0, 0, 1], "sum", [(3, 2)]),  # groups share a batch when they fit together
        ([0, 0, 1], "max", [(2, 1), (1, 1)]),  # but a group never spans batches
        ([0, 0, 0], "sum", [(3, 1)]),
    ],
)
@pytest.mark.parametrize("batcher_kind", ["binning", "in_flight"])
def test_batches_pack_whole_groups(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    batcher_kind: str,
    group_idx: list[int],
    limit: str,
    batch_layouts: list[tuple[int, int]],
) -> None:
    """Batches hold as many whole groups as fit, and results come back per group."""
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, fe_supercell_sim_state])
    grouped.group_idx = torch.tensor(group_idx, device=grouped.device)
    group_sizes = torch.bincount(grouped.group_idx, weights=grouped.n_atoms_per_system)
    max_memory_scaler = {"sum": group_sizes.sum(), "max": group_sizes.max()}[limit]
    make = fixed_batches if batcher_kind == "binning" else in_flight
    batcher = make(grouped, lj_model, float(max_memory_scaler))

    if isinstance(batcher, _FixedBatches):
        results = [batch for batch, _ in batcher]
        layouts = [(batch.n_systems, batch.n_groups) for batch in results]
    else:
        batch, results, layouts = batcher.start(), [], []
        while batch is not None:
            layouts.append((batch.n_systems, batch.n_groups))
            converged = torch.ones(batch.n_systems, dtype=torch.bool)
            batch, completed = swap(batcher, batch, converged)
            results.extend(completed)
    assert sorted(layouts) == sorted(batch_layouts)
    assert batcher.costs == group_sizes.tolist()

    restored = batcher.restore_original_order(results)
    expected_sizes = torch.bincount(grouped.group_idx).tolist()
    assert [state.n_systems for state in restored] == expected_sizes
    assert torch.equal(ts.concatenate_states(restored).positions, grouped.positions)


@pytest.mark.parametrize("group_idx", [None, [0, 0, 1]])
def test_fixed_batches_keeps_the_order_of_each_bin(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    group_idx: list[int] | None,
) -> None:
    """Batches hold their bin's groups in bin order, and restore."""
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, fe_supercell_sim_state])
    if group_idx is not None:
        grouped.group_idx = torch.tensor(group_idx, device=grouped.device)
    # one silicon system has to wait for the second batch
    limit = float(grouped.n_atoms - si_sim_state.n_atoms)
    batcher = fixed_batches(grouped, lj_model, limit)
    # bins list their largest group first, so here the iron group leads
    expected_bins = [[1], [0]] if group_idx else [[2, 0], [1]]
    assert batcher.batches == expected_bins

    batches = list(batcher)
    assert [indices for _, indices in batches] == (
        [[2], [0, 1]] if group_idx else expected_bins
    )
    for (batch, system_indices), expected_bin in zip(batches, expected_bins, strict=True):
        assert torch.equal(batch.positions, grouped[system_indices].positions)
        assert batch.n_groups == len(expected_bin)
    restored = ts.concatenate_states(
        batcher.restore_original_order([batch for batch, _ in batches])
    )
    assert torch.equal(restored.positions, grouped.positions)
    assert torch.equal(restored.group_idx, grouped.group_idx)
    # a plan yields the same batches for a computation outside the runners
    policy = ts.Batching(metric="n_atoms", limit=limit)
    plan = policy.plan(grouped, lj_model)
    assert plan.batches == tuple(map(tuple, expected_bins))
    for (batch, system_indices), (expected, expected_indices) in zip(
        plan.split(grouped), batches, strict=True
    ):
        assert system_indices == expected_indices
        assert torch.equal(batch.positions, expected.positions)
    with pytest.raises(ValueError, match="Group layout has changed"):
        list(plan.split(grouped[[0]]))
    with pytest.raises(
        ValueError,
        match=f"Optimizer group {expected_bins[0][0]} exceeds the limit",
    ):
        fixed_batches(grouped, lj_model, 1.0)


def test_in_flight_batches_restore_order_with_grouped_state(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """A group retires only once all its systems converge, and restores whole."""
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, fe_supercell_sim_state])
    grouped.group_idx = torch.tensor([0, 0, 1], device=grouped.device, dtype=torch.long)
    batcher = in_flight(grouped, lj_model, float(grouped.n_atoms))
    state = batcher.start()
    assert torch.equal(state.positions, grouped.positions)
    assert state.group_idx.tolist() == [0, 0, 1]

    # group 0 has only one of its two systems converged, so it keeps running
    convergence = torch.tensor([True, False, True], dtype=torch.bool)
    state, completed_states = swap(batcher, state, convergence)
    all_completed = [*completed_states]
    assert state is not None
    assert state.n_systems == 2

    state, completed_states = swap(
        batcher, state, torch.ones(state.n_systems, dtype=torch.bool)
    )
    assert state is None
    all_completed.extend(completed_states)

    restored = batcher.restore_original_order(all_completed)
    assert len(restored) == 2
    assert restored[0].n_systems == 2
    assert restored[1].n_systems == 1


def test_in_flight_batches(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Converged states swap out, one at a time when one fits, and restore in order."""
    states = [si_sim_state, fe_supercell_sim_state]
    batcher = in_flight(states, lj_model, 260)

    first_batch = batcher.start()
    assert isinstance(first_batch, ts.SimState)
    assert not hasattr(batcher, "_first_batch")  # the run holds the only reference

    # flags are rejected unless boolean: ~1 == -2 would never complete a group
    for dtype in (torch.long, torch.float32):
        with pytest.raises(TypeError, match=f"must be boolean, got {dtype}"):
            batcher.retire(first_batch, torch.zeros(1, dtype=dtype))

    convergence = torch.tensor([True])
    next_batch, completed = swap(batcher, first_batch, convergence)
    assert isinstance(next_batch, ts.SimState)
    assert isinstance(completed, list)
    assert isinstance(completed[0], ts.SimState)
    # the converged state was swapped out
    assert len(batcher.current_costs) == 1
    assert len(batcher.current_idx) == 1
    assert len(batcher.retired_idx) == 1

    assert next_batch is not None
    final_batch, newly_completed = swap(batcher, next_batch, convergence)
    assert final_batch is None
    assert len(batcher.retired_idx) == 2

    restored = batcher.restore_original_order([*completed, *newly_completed])
    assert len(restored) == 2
    for restored_state, state in zip(restored, states, strict=True):
        assert restored_state.n_atoms == state.n_atoms
        assert torch.equal(restored_state.atomic_numbers, state.atomic_numbers)

    # groups that fit no batch are reported instead of missing from the result
    state = ts.concatenate_states([si_sim_state] * 3)
    stuck = _InFlightBatches(state, _Budget([8, 16, 8], 8, None, "n_atoms", 1))
    remaining, retired = swap(stuck, stuck.start(), convergence)
    assert remaining is None
    with pytest.raises(RuntimeError, match=r"2 optimizer group\(s\) fit no batch"):
        stuck.restore_original_order(retired)

    # a group over the limit is rejected up front, not when its turn comes mid-run
    with pytest.raises(ValueError, match="Optimizer group 2 exceeds the limit"):
        in_flight([si_sim_state, si_sim_state, fe_supercell_sim_state], lj_model, 12)


@pytest.mark.parametrize(("scale_factor", "expected"), [(1.1, 10), (1.4, 8), (1.6, 8)])
def test_determine_max_batch_size_without_oom(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    scale_factor: float,
    expected: int,
) -> None:
    """The largest probed size within max_atoms, growing by 1 when rounding stalls."""
    monkeypatch.setattr(
        "torch_sim.autobatching._measure_model_memory_forward", lambda *_a, **_k: 0.1
    )
    # si_sim_state has 8 atoms: sizes 1, 2, 3, ... (1.1), 1, 2, 3, 4, 6, 8 (1.4) and
    # 1, 2, 3, 5, 8 (1.6) up to 80 atoms
    max_size = _determine_max_batch_size(
        si_sim_state, lj_model, max_atoms=80, scale_factor=scale_factor
    )
    assert max_size == expected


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


@pytest.mark.parametrize(
    "oom_error",
    [
        RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        # Warp / nvalchemiops allocator (used by ORB v3 neighbor lists) phrases
        # OOM differently and must still be recognised by the default matcher.
        RuntimeError("Failed to allocate 2556 bytes on device 'cuda:0'"),
        # cuequivariance OOM error message.
        RuntimeError(
            "CUDA error encountered at: "
            "call='cudaMallocAsync(&sort_permutation, ...)', "
            "Reason=cudaErrorMemoryAllocation:out of memory"
        ),
    ],
)
def test_determine_max_batch_size_recognises_oom_variants(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    oom_error: RuntimeError,
) -> None:
    """The OOM messages match PyTorch, Warp and cuequivariance OOMs."""
    call_count = {"n": 0}

    def mock_measure(*_args: Any, **_kwargs: Any) -> float:
        call_count["n"] += 1
        if call_count["n"] >= 3:  # OOM once the batch grows past a couple probes
            raise oom_error
        return 0.1

    monkeypatch.setattr(
        "torch_sim.autobatching._measure_model_memory_forward", mock_measure
    )

    # Should degrade to a safe
    # batch size instead of propagating the OOM RuntimeError.
    max_size = _determine_max_batch_size(si_sim_state, lj_model, max_atoms=10_000)
    assert max_size >= 1


@pytest.mark.parametrize(
    ("max_groups", "expected", "size"),
    [(10, [1, 2, 3, 5, 8], 8), (20, [1, 2, 3, 5, 8], 5), (4, [1, 2, 3], 3)],
)
def test_sweep_ends_below_a_known_failure(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
    max_groups: int,
    expected: list[int],
    size: int,
) -> None:
    """Sizes that cost as much as a failed batch fail untried, which returns the size
    two steps below, and the atom ceiling holds.
    """
    timings: list[tuple[float, float]] = []
    found = _determine_max_batch_size(
        si_sim_state,
        lj_model,
        max_atoms=max_groups * si_sim_state.n_atoms,
        failed_cost=9 * 4,
        timings=timings,
        group_cost=4,
    )
    assert simulated_gpu.tried == [count * si_sim_state.n_atoms for count in expected]
    assert found == size
    assert timings == [(4 * count, 400 * count) for count in expected]


@pytest.mark.parametrize(
    ("n_systems", "n_replicas", "capacity", "tried", "batches"),
    [
        # fastest at the capacity of 54, padded to 48.6 copies
        (400, 1, 99, [445, 1, 2, 3, 5, 8, 13, 21, 34, 54, 86, 138], [48] * 8 + [16]),
        # 6 fails on both, 5 fits: two steps below the failure, padded, in rounds of
        # one batch per replica
        (10, 2, 5, [6, 6, 1, 2, 3, 5], [1, 2, 2, 1, 2, 2]),
        (10, 1, math.inf, [12], [10]),  # the whole input fits with room to spare
    ],
)
def test_probed_plans_use_batches_as_large_as_fit(
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
    n_systems: int,
    n_replicas: int,
    capacity: float,
    tried: list[int],
    batches: list[int],
) -> None:
    """Plans of equal systems take the fastest probed size up to the padded limit."""
    simulated_gpu.capacity = 4 * capacity
    state = ts.io.atoms_to_state(
        [bulk("Ar", "fcc", a=5.26, cubic=True)] * n_systems, DEVICE, DTYPE
    )
    replicas = [lj_model] + [copy.deepcopy(lj_model) for _ in range(n_replicas - 1)]
    plan, _ = ts.Batching(metric="n_atoms")._plan(state, replicas)
    assert simulated_gpu.tried == [4 * n_copies for n_copies in tried]
    assert [len(batch) for batch in plan.batches] == batches


@pytest.mark.parametrize(
    ("n_replicas", "capacity", "tried", "batches"),
    [
        # 24 atoms fit, tried with a margin of one more small system
        (1, 28, [28], [[0, 1, 2, 3]]),
        (2, 24, [24, 24], [[0, 3], [1, 2]]),
        # the 16-atom system alone fits, and the others with each other
        (1, 20, [32, 16, 4, 8, 12, 20], [[0], [1, 2, 3]]),
    ],
)
def test_probe_tries_the_batch_about_to_run(
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
    n_replicas: int,
    capacity: int,
    tried: list[int],
    batches: list[list[int]],
) -> None:
    """Unequal systems that fit in one batch per replica run in one, without a sweep
    for the limit, whose result later inputs share."""
    sizes = [3, 1, 1, 1] if n_replicas == 1 else [2, 2, 1, 2]
    if capacity == 20:
        sizes = [4, 1, 1, 1]
    state = ar_supercells(sizes)
    simulated_gpu.capacity = capacity
    models = [lj_model] + [copy.deepcopy(lj_model) for _ in range(n_replicas - 1)]
    policy = ts.Batching(metric="n_atoms")
    plan, _ = policy._plan(state, models)
    assert simulated_gpu.tried == tried
    assert sorted(map(sorted, plan.batches)) == batches
    policy._plan(state[:3], models)  # no larger than what is known to fit
    assert simulated_gpu.tried == tried


def test_probes_hold_for_inputs_that_are_no_sparser(
    lj_model: LennardJonesModel, simulated_gpu: SimulatedGpu
) -> None:
    """Atoms take memory that the density metric doesn't count, so neither a batch that
    ran nor a sweep says how many atoms of a sparser input fit."""
    simulated_gpu.capacity = 40
    policy = ts.Batching(metric="n_atoms_x_density")
    n_probes = []
    for scale, n_systems in ((1, 8), (2, 20), (3, 30), (1, 8), (2.02, 20)):
        state = ar_supercells([1] * n_systems)
        state.set_cell(state.cell * scale, scale_atoms=True)
        batches = policy.plan(state, lj_model).batches
        assert max(map(len, batches)) * 4 <= simulated_gpu.capacity
        # one that ran whole does again, also after another one didn't
        assert (len(batches) == 1) == (n_systems == 8)
        n_probes.append(len(simulated_gpu.tried))
        simulated_gpu.tried.clear()
    assert n_probes[0] == 1
    assert min(n_probes[1:3]) > 1
    assert n_probes[3:] == [0, 0]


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


def test_packing_leaves_no_replica_idle() -> None:
    """Each replica gets a batch if there are enough groups, and none is over the
    limit, for random costs, limits and zero-cost groups."""
    generator = random.Random(0)  # noqa: S311
    for _ in range(3000):
        n_groups, n_workers = generator.randint(1, 14), generator.randint(1, 6)
        costs = [
            generator.choice([0.0, 1.0, generator.random(), 3 * generator.random()])
            for _ in range(n_groups)
        ]
        limit = max(*costs, 0.1) * generator.choice([1, 1.3, 2, 10])
        target = generator.choice([None, limit * generator.random()])
        bins = _Budget(costs, limit, target, "n_atoms", n_workers).pack()
        assert len(bins) >= min(n_groups, n_workers)
        assert sorted(idx for batch in bins for idx in batch) == list(range(n_groups))
        assert all(
            sum(costs[idx] for idx in batch) <= limit * (1 + 1e-12) for batch in bins
        )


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


OPTIMIZERS: dict[str, tuple[Callable[..., Any], Callable[..., Any]]] = {
    "fire": (ts.fire_init, ts.fire_step),
    "bfgs": (ts.bfgs_init, ts.bfgs_step),
    "lbfgs": (ts.lbfgs_init, ts.lbfgs_step),
}


def make_rattled_optimizer_states(
    optimizer: str, states: list[ts.SimState], model: LennardJonesModel
) -> list[ts.SimState]:
    """Init each state with the optimizer, then rattle 5 copies of each."""
    init_fn, _ = OPTIMIZERS[optimizer]
    opt_states = [
        init_fn(state, model, cell_filter=ts.CellFilter.unit) for state in states
    ]
    opt_states = [state.clone() for state in opt_states * 5]
    for state in opt_states:
        state.positions += torch.randn_like(state.positions) * 0.01
    return opt_states


def run_optimizer_steps(
    optimizer: str, state: ts.SimState, model: LennardJonesModel, n_steps: int
) -> ts.SimState:
    """Take n_steps steps of the optimizer."""
    _, step_fn = OPTIMIZERS[optimizer]
    for _ in range(n_steps):
        state = step_fn(state=state, model=model)
    return state


# At 5 steps, not every state converges before the next batch, which tests the
# merging of partially converged states with new states (a past bug). At 10 steps,
# all states converge before the next batch.
@pytest.mark.parametrize("num_steps_per_batch", [5, 10])
@pytest.mark.parametrize(
    ("optimizer", "max_memory_scaler"), [("fire", 600), ("bfgs", 6000), ("lbfgs", 6000)]
)
def test_in_flight_with_optimizer(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    num_steps_per_batch: int,
    optimizer: str,
    max_memory_scaler: int,
) -> None:
    """In-flight batches run every optimizer state to completion."""
    opt_states = make_rattled_optimizer_states(
        optimizer, [si_sim_state, fe_supercell_sim_state], lj_model
    )
    batcher = in_flight(opt_states, lj_model, max_memory_scaler)
    convergence_fn = ts.generate_force_convergence_fn(force_tol=5e-1)

    state, all_completed_states = batcher.start(), []
    while state is not None:
        state = run_optimizer_steps(optimizer, state, lj_model, num_steps_per_batch)
        state, completed_states = swap(batcher, state, convergence_fn(state))
        all_completed_states.extend(completed_states)

    assert len(all_completed_states) == len(opt_states)


@pytest.mark.parametrize(
    ("optimizer", "max_memory_scaler"), [("fire", 400), ("bfgs", 6000), ("lbfgs", 6000)]
)
def test_fixed_batches_with_optimizer(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    optimizer: str,
    max_memory_scaler: int,
) -> None:
    """Fixed batches pack optimizer states into the optimal number of bins and
    restore their order after stepping."""
    opt_states = make_rattled_optimizer_states(
        optimizer, [si_sim_state, fe_supercell_sim_state], lj_model
    )
    batcher = fixed_batches(opt_states, lj_model, max_memory_scaler)

    batches = [run_optimizer_steps(optimizer, batch, lj_model, 5) for batch, _ in batcher]
    finished_states = [state for batch in batches for state in batch.split()]

    restored_states = batcher.restore_original_order(finished_states)
    assert len(restored_states) == len(opt_states)
    for restored, original in zip(restored_states, opt_states, strict=True):
        assert torch.all(restored.atomic_numbers == original.atomic_numbers)
    # analytically determined to be optimal
    n_atoms = [state.n_atoms for state in opt_states]
    assert len(batches) == len(_pack_bins(n_atoms, max_memory_scaler))


@pytest.mark.parametrize("max_memory_scaler", [4, 5, 8])
def test_in_flight_restores_mixed_groups_with_random_convergence(
    lj_model: LennardJonesModel, max_memory_scaler: int
) -> None:
    """Multi-system groups and single systems come back in their original order
    with their constraints however the batch fills and drains."""
    group_sizes = [3, 1, 1, 1, 4, 2]
    fixed = [[0, 2], [1], [], [1], [0]]  # one atom per system
    items = []
    for item_idx, n_systems in enumerate([3, 2, 1, 4, 2]):
        positions = [
            [float(item_idx), float(sys_idx), 0.0] for sys_idx in range(n_systems)
        ]
        item = ts.SimState(
            positions=torch.tensor(positions, device=DEVICE, dtype=DTYPE),
            masses=torch.ones(n_systems, device=DEVICE, dtype=DTYPE),
            cell=torch.eye(3, device=DEVICE, dtype=DTYPE).repeat(n_systems, 1, 1),
            pbc=False,
            atomic_numbers=torch.full((n_systems,), 18, device=DEVICE),
            system_idx=torch.arange(n_systems, device=DEVICE),
        )
        if item_idx in {0, 3, 4}:  # one group of all systems, else one per system
            item.group_idx = torch.zeros(n_systems, dtype=torch.long, device=DEVICE)
        item.constraints = [FixAtoms(fixed[item_idx])] if fixed[item_idx] else []
        items.append(item)
    loaded = ts.concatenate_states(items)
    assert torch.bincount(loaded.group_idx).tolist() == group_sizes
    batcher = in_flight(loaded, lj_model, max_memory_scaler)
    generator = torch.Generator().manual_seed(0)

    batch, completed = batcher.start(), []
    while batch is not None:
        # each batch lists its groups in the order of current_idx
        group_ids = batcher.current_idx
        assert batch.n_groups == len(group_ids)
        assert torch.bincount(batch.group_idx).tolist() == [
            group_sizes[group_id] for group_id in group_ids
        ]
        converged = torch.rand(batch.n_systems, generator=generator) < 0.5
        flags = converged.clone()
        batch, newly_completed = swap(batcher, batch, converged)
        assert torch.equal(converged, flags)  # the caller's flags are only read
        completed.extend(newly_completed)

    assert batcher.system_indices([4, 0]) == [6, 7, 8, 9, 0, 1, 2]
    restored = ts.concatenate_states(batcher.restore_original_order(completed))
    assert torch.equal(restored.positions, loaded.positions)
    assert torch.equal(restored.group_idx, loaded.group_idx)
    (fix_atoms,) = restored.constraints
    assert isinstance(fix_atoms, FixAtoms)
    assert fix_atoms.atom_idx.tolist() == [0, 2, 4, 7, 10]


def test_estimate_max_memory_scaler_probes_whole_groups(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metrics are per group, and each probe holds a whole group."""
    grouped = ts.concatenate_states(
        [si_sim_state, si_sim_state, fe_supercell_sim_state, fe_supercell_sim_state],
    )
    grouped.group_idx = torch.tensor([0, 0, 1, 1], device=grouped.device)
    per_system_metrics = calculate_memory_scalers(grouped, memory_scales_with="n_atoms")
    with pytest.raises(ValueError, match=r"one metric value per optimizer group \(2\)"):
        estimate_max_memory_scaler(grouped, lj_model, per_system_metrics)
    per_group_metrics = [2 * si_sim_state.n_atoms, 2 * fe_supercell_sim_state.n_atoms]

    seen_states: list[ts.SimState] = []

    def fake_determine_max_batch_size(
        state: ts.SimState, _model: Any, **_kwargs: Any
    ) -> int:
        seen_states.append(state)
        return 2

    monkeypatch.setattr(
        "torch_sim.autobatching._determine_max_batch_size",
        fake_determine_max_batch_size,
    )

    max_scaler = estimate_max_memory_scaler(grouped, lj_model, per_group_metrics)
    assert [
        (state.n_systems, state.n_groups, state.n_atoms) for state in seen_states
    ] == [
        (2, 1, 2 * si_sim_state.n_atoms),
        (2, 1, 2 * fe_supercell_sim_state.n_atoms),
    ]
    assert max_scaler == pytest.approx(2 * 2 * si_sim_state.n_atoms)


@pytest.mark.parametrize("split_by", ["batch", "group", "system"])
def test_fixed_batches_restore_original_order_with_multi_system_groups(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    split_by: str,
) -> None:
    """Bins pack several multi-system groups and restore them whole, or reject
    results split by system."""
    pairs = [
        (si_sim_state, si_sim_state),
        (fe_supercell_sim_state, si_sim_state),
        (si_sim_state, fe_supercell_sim_state),
    ]
    originals = []
    for pair in pairs:
        group = ts.concatenate_states(list(pair))
        group.group_idx = torch.zeros(2, device=group.device, dtype=torch.long)
        originals.append(group)
    limit = originals[1].n_atoms + originals[0].n_atoms
    batcher = fixed_batches(originals, lj_model, limit)

    batches = [batch for batch, _ in batcher]
    # groups are packed up to the memory limit, not one group per batch
    assert [batch.n_groups for batch in batches] == [2, 1]
    assert [batch.n_systems for batch in batches] == [4, 2]
    results = {
        "batch": batches,
        "group": [group for batch in batches for group in batch.split_groups()],
        "system": [system for batch in batches for system in batch.split()],
    }[split_by]

    if split_by == "system":
        with pytest.raises(ValueError, match=r"zip\(\) argument 2 is longer"):
            batcher.restore_original_order(results)
        return
    restored = batcher.restore_original_order(results)
    assert len(restored) == 3
    for orig, rest in zip(originals, restored, strict=True):
        assert rest.n_systems == orig.n_systems
        assert rest.n_groups == orig.n_groups
        assert torch.equal(rest.positions, orig.positions)


@pytest.fixture
def probed_n_atoms(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the number of atoms of each system whose batch size is probed."""
    probed: list[int] = []

    def recording_probe(state: ts.SimState, *_args: Any, **_kwargs: Any) -> int:
        probed.append(state.n_atoms)
        return 200

    monkeypatch.setattr(ts.autobatching, "_determine_max_batch_size", recording_probe)
    return probed


@pytest.mark.parametrize(("identical", "expected"), [(True, [8]), (False, [8, 256])])
def test_estimate_max_memory_scaler_probes_the_smallest_and_largest_systems(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    probed_n_atoms: list[int],
    *,
    identical: bool,
    expected: list[int],
) -> None:
    """Identical systems are probed once, different ones the smallest and largest."""
    second = si_sim_state if identical else fe_supercell_sim_state
    states = ts.concatenate_states([si_sim_state, second])
    metrics = calculate_memory_scalers(states, "n_atoms")

    estimate_max_memory_scaler(states, lj_model, metrics)

    assert probed_n_atoms == expected


def test_batching_pads_the_probed_limit(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    probed_n_atoms: list[int],
    simulated_gpu: SimulatedGpu,
) -> None:
    """If the input doesn't fit, the smallest and the largest group are probed and the
    limit is padded."""
    simulated_gpu.capacity = 256
    state = ts.concatenate_states([si_sim_state, fe_supercell_sim_state])
    policy = ts.Batching(metric="n_atoms", padding=0.8)

    budget = policy._budget(state, [lj_model])

    assert probed_n_atoms == [8, 256]
    # 200 copies of the 8-atom system fit, padded down to 80%
    assert budget.limit == pytest.approx(0.8 * 200 * 8)


@pytest.mark.parametrize(("identical", "expected"), [(True, [96]), (False, [320])])
def test_optimize_reuses_the_memory_estimate_of_the_init(
    ar_supercell_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
    *,
    identical: bool,
    expected: list[int],
) -> None:
    """optimize probes once, for the init and the steps."""
    second = ar_supercell_sim_state if identical else fe_supercell_sim_state
    state = ts.initialize_state(
        [ar_supercell_sim_state, second], lj_model.device, lj_model.dtype
    )

    ts.optimize(
        system=state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=5,
        batching=ts.Batching(),
    )

    assert simulated_gpu.tried == expected


def test_optimize_estimates_the_init_with_the_settings_of_the_autobatcher(
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    simulated_gpu: SimulatedGpu,
) -> None:
    """The limit estimated for the init uses the autobatcher's cutoff and growth."""
    n_atoms = ar_supercell_sim_state.n_atoms
    simulated_gpu.capacity = 9 * n_atoms
    # First neighbors only (3.7 A), where the default of 6.0 also counts the second
    cutoff = 4.0
    policy = ts.Batching(metric="n_edges", cutoff=cutoff, scale_factor=2.0, padding=1)
    measured = []
    original = ts.Batching._budget

    def capture(policy: ts.Batching, state: ts.SimState, models: list) -> Any:
        budget = original(policy, state, models)
        measured.append(budget.limit)
        return budget

    monkeypatch.setattr(ts.Batching, "_budget", capture)

    ts.optimize(
        system=[ar_supercell_sim_state] * 20,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=5,
        batching=policy,
    )

    metrics = calculate_memory_scalers(ar_supercell_sim_state, "n_edges", cutoff)
    # all 20 fail, then copies double up to 16, which is two steps above the limit
    assert simulated_gpu.tried == [
        n_copies * n_atoms for n_copies in (20, 1, 2, 4, 8, 16)
    ]
    assert measured == [pytest.approx(4 * metrics[0])]


@pytest.fixture
def one_system_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the probe return a batch size of 1, whatever the back-off does."""
    monkeypatch.setattr(
        "torch_sim.autobatching._determine_max_batch_size", lambda *_a, **_k: 1
    )


@pytest.mark.parametrize(
    ("error_msg", "match"),
    [
        # a clear error, instead of a batch size of 1 that does not fit either
        ("CUDA out of memory", "does not fit on the device"),
        # a genuine (non-OOM) error is propagated, not swallowed
        ("shape mismatch in einsum", "shape mismatch in einsum"),
    ],
    ids=["oom-on-one-system", "non-oom"],
)
def test_determine_max_batch_size_raises_on_first_probe_error(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    error_msg: str,
    match: str,
) -> None:
    """An error on the first probe raises a clear error."""

    def mock_measure(*_args: Any, **_kwargs: Any) -> float:
        raise RuntimeError(error_msg)

    monkeypatch.setattr(
        "torch_sim.autobatching._measure_model_memory_forward", mock_measure
    )

    with pytest.raises(RuntimeError, match=match):
        _determine_max_batch_size(si_sim_state, lj_model, max_atoms=10_000)


@pytest.mark.usefixtures("one_system_fits")
def test_estimate_max_memory_scaler_keeps_the_metrics_in_float64(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """With 1 copy, the limit is the metric itself, not its float32 rounding."""
    metric = 399.74264818149237  # rounded down by float32

    max_metric = estimate_max_memory_scaler(si_sim_state, lj_model, [metric])

    assert max_metric == metric


def test_batching_does_not_pad_below_a_group(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    simulated_gpu: SimulatedGpu,
) -> None:
    """Only one copy fits: the padding must not bring the limit below a group."""
    simulated_gpu.capacity = si_sim_state.n_atoms
    state = ts.concatenate_states([si_sim_state, si_sim_state])
    policy = ts.Batching(metric="n_atoms", padding=0.9)

    assert policy._budget(state, [lj_model]).limit == si_sim_state.n_atoms
    n_tried = len(simulated_gpu.tried)
    # nothing to find out if no batch can be smaller
    plan = ts.Batching().plan(si_sim_state, lj_model)
    assert len(simulated_gpu.tried) == n_tried
    # the plan can be used again after the system has shrunk a little
    si_sim_state.set_cell(si_sim_state.cell * 0.98, scale_atoms=True)
    assert len(list(plan.split(si_sim_state))) == 1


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
    assert [batch.n_atoms for batch, _ in fixed_batches(state, lj_model, 3)] == [3, 2]
    assert in_flight(state, lj_model, 3).start().n_atoms == 3


def ar_supercells(sizes: list[int]) -> ts.SimState:
    """Argon cells of the given numbers of conventional cells along x (4 atoms each)."""
    atoms = [bulk("Ar", "fcc", a=5.26, cubic=True).repeat((n, 1, 1)) for n in sizes]
    return ts.io.atoms_to_state(atoms, DEVICE, DTYPE)


def test_in_flight_batches_replicas_share_pending_groups(
    lj_model: LennardJonesModel,
) -> None:
    """Replicas admit a share each from one queue and track their own batches."""
    state = ar_supercells([3, 1, 1, 1, 2])  # scalers 12, 4, 4, 4, 8: share 16
    batcher = in_flight(state, lj_model, 32, n_devices=2)
    replica = batcher._replica(1)
    # the batch overshoots its share by the group that reaches it
    assert (batcher.current_idx, replica.current_idx) == ([0, 1], [2, 3, 4])
    assert not batcher._pending
    for attr in ("_pending", "_batched", "costs", "_group_offsets", "_lock"):
        assert getattr(replica, attr) is getattr(batcher, attr)
    for attr in ("current_idx", "current_costs", "retired_idx"):
        assert getattr(replica, attr) is not getattr(batcher, attr)

    completed: dict[int, ts.SimState] = {}
    for shared in (batcher, replica):
        first = shared.start()
        done = torch.ones(first.n_systems, dtype=torch.bool)
        remaining, retired = swap(shared, first, done)
        assert remaining is None
        completed |= dict(zip(shared.retired_idx, retired, strict=True))
    assert sorted(completed) == list(range(state.n_systems))
    for idx, system in completed.items():
        torch.testing.assert_close(system.positions, state[idx].positions)


@pytest.mark.parametrize(
    ("sizes", "n_devices", "expected"),
    [
        ([5, 5, 5], 2, [0, 1]),  # 20 + 20 / 2 reaches the share of 30 exactly: rounds up
        ([5, 6, 4], 2, [0]),  # 20 + 24 / 2 exceeds it: rounds down
        ([10, 1, 1], 3, [0]),  # a group above the share still gets a batch
        ([1, 1, 10], 3, [0]),  # leave work for both remaining devices
    ],
)
def test_in_flight_batches_rounds_its_share_to_the_nearest_group(
    lj_model: LennardJonesModel, sizes: list[int], n_devices: int, expected: list[int]
) -> None:
    """A batch takes groups until one overshoots the share by more than half of itself."""
    batcher = in_flight(ar_supercells(sizes), lj_model, 1000, n_devices=n_devices)
    assert batcher.current_idx == expected


def test_in_flight_zero_edge_groups_and_streams(lj_model: LennardJonesModel) -> None:
    """Isolated systems share devices evenly and every system draws its own noise."""
    state = ar_supercells([1] * 8)
    state.seed(123)
    batcher = in_flight(state, lj_model, 100, n_devices=4, metric="n_edges", cutoff=1)
    workers = [batcher, *(batcher._replica(left) for left in (3, 2, 1))]
    assert [worker.current_idx for worker in workers] == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
    ]

    batcher = in_flight(state, lj_model, 8, n_devices=2)
    replica = batcher._replica(1)
    draws = []
    for worker in (batcher, replica):
        first = worker.start()
        draws.append(first.rand((first.n_systems, 8)))
        second, _ = swap(worker, first, torch.ones(2, dtype=torch.bool))
        assert second is not None
        draws.append(second.rand((second.n_systems, 8)))
    assert torch.cat(draws).unique(dim=0).shape[0] == state.n_systems


def test_in_flight_batches_replicas_admit_one_at_a_time(
    lj_model: LennardJonesModel,
) -> None:
    """Replicas whose batches retire at once admit disjoint groups from their queue."""
    batcher = in_flight(ar_supercells([1] * 8), lj_model, 8, n_devices=2)
    replica = batcher._replica(1)
    assert (batcher.current_idx, replica.current_idx) == ([0, 1], [2, 3])
    # threads that peek the queue together would meet here, between peek and pop
    meet = threading.Barrier(2, timeout=0.1)

    class MeetingQueue(deque):
        def popleft(self) -> int:
            with contextlib.suppress(threading.BrokenBarrierError):
                meet.wait()
            return super().popleft()

    batcher._pending = replica._pending = MeetingQueue(batcher._pending)

    def retire_all(shared: _InFlightBatches) -> None:
        first = shared.start()
        second, _ = swap(shared, first, torch.ones(first.n_systems, dtype=torch.bool))
        assert second is not None
        assert second.n_systems == 2

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(retire_all, (batcher, replica)))
    assert sorted(batcher.current_idx + replica.current_idx) == [4, 5, 6, 7]


@pytest.mark.parametrize(
    ("weight", "cap"), [(0.0, 0.0), (0.1, 0.3), (2.0, 13.0), (8.0, 8.0)]
)
def test_uniform_packing_preserves_order(weight: float, cap: float) -> None:
    """Equal weights retain input order and repeated-addition boundaries."""
    expected: list[list[int]] = []
    filled = float("inf")
    for idx in range(31):
        if filled + weight > cap:
            expected.append([])
            filled = 0.0
        expected[-1].append(idx)
        filled += weight
    assert _pack_bins([weight] * 31, cap) == expected


@pytest.mark.parametrize("dimers", [0, 2])
def test_edge_probe_bounds_isolated_atoms(
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    simulated_gpu: SimulatedGpu,
    dimers: int,
) -> None:
    """An edge budget still accounts for the atoms that have no neighbors."""
    single = Atoms("Ar", cell=[10] * 3)
    pair = Atoms("Ar2", positions=[[0, 0, 0], [1, 0, 0]], cell=[10] * 3)
    state = ts.io.atoms_to_state([single] * 24 + [pair] * dimers, DEVICE, DTYPE)
    probes = []

    def capacity(sample: ts.SimState, *_args: Any, **_kwargs: Any) -> int:
        probes.append(sample.n_atoms)
        return 4 // sample.n_atoms

    simulated_gpu.capacity = 4
    monkeypatch.setattr(ts.autobatching, "_determine_max_batch_size", capacity)
    plan = ts.Batching(metric="n_edges", cutoff=2, padding=1).plan(state, lj_model)
    assert probes == ([1, 2] if dimers else [1])
    assert max(batch.n_atoms for batch, _ in plan.split(state)) == 4


def test_manual_plan_probe_uses_requested_width(
    lj_model: LennardJonesModel, simulated_gpu: SimulatedGpu
) -> None:
    """Manual partitions probe their largest requested batch with padding."""
    state = ar_supercells([1] * 16)
    batches = [list(range(14)), [14, 15]]
    plan = ts.Batching(metric="n_atoms").plan(state, lj_model, batches=batches)
    assert simulated_gpu.tried == [64]
    assert list(map(len, plan.batches)) == [14, 2]
    # a mistake is reported before anything runs
    for wrong in ([[0, 16]], [[0], [0]], [[0], []], [[0]]):
        with pytest.raises(ValueError, match=r"in plan|Plan must include"):
            ts.Batching(metric="n_atoms").plan(state, lj_model, batches=wrong)
    assert simulated_gpu.tried == [64]


def test_batch_cost_inputs(lj_model: LennardJonesModel) -> None:
    """Keep tensor metrics immutable and use consistent sums for implicit limits."""
    state = ar_supercells([1] * 8)
    values = state.n_atoms_per_system
    original = values.clone()
    policy = ts.Batching(metric=lambda _: values, limit=16)
    budget = policy._budget(state, [lj_model, lj_model])
    assert list(map(len, budget.pack())) == [4, 4]
    assert torch.equal(values, original)
    with pytest.raises(ValueError, match="1D"):
        replace(policy, metric=lambda _: values[:, None]).plan(state, lj_model)

    state = state[:6].to(torch.device("cpu"))
    state.cell *= 1.1
    plan = ts.Batching(metric="n_atoms_x_density").plan(
        state, lj_model, batches=[list(range(6))]
    )
    assert plan.batches == (tuple(range(6)),)


@pytest.mark.parametrize("limit", [4, 8])
def test_system_streams_leave_global_rng_untouched(
    lj_model: LennardJonesModel, limit: int
) -> None:
    """Explicit per-system seeds never require an extra global batch seed."""
    state = ar_supercells([1, 1])
    state.seed(731)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(38)
        before = torch.get_rng_state()
        ts.integrate(
            state,
            lj_model,
            n_steps=1,
            integrator=ts.Integrator.nvt_langevin,
            temperature=80,
            timestep=0.001,
            batching=ts.Batching(max_atoms=limit),
        )
        assert torch.equal(before, torch.get_rng_state())


def test_unseeded_batches_draw_from_the_global_generator(
    lj_model: LennardJonesModel,
) -> None:
    """Batches of an unseeded state take their noise from torch's generator in turn."""
    state = ar_supercells([1, 1])
    momenta = []
    for seed in (5, 5, 6):
        torch.manual_seed(seed)
        final = ts.integrate(
            state,
            lj_model,
            n_steps=1,
            integrator=ts.Integrator.nvt_langevin,
            temperature=80,
            timestep=0.001,
            batching=ts.Batching(max_atoms=4),
        )
        assert final._rng_streams is None
        momenta.append(final.momenta)
    assert_same(momenta[0], momenta[1])
    assert not torch.equal(momenta[0], momenta[2])
    # equal systems in different batches don't repeat each other's noise
    first, second = momenta[0].view(2, -1)
    assert not torch.equal(first, second)


@pytest.mark.parametrize("cap", [0.6, 3.0, 32.0])
def test_mixed_best_fit_matches_exhaustive_search(cap: float) -> None:
    """Preserve closest fit, insertion-order ties and exact fractional boundaries."""
    costs = [0.1, 0.3, 0.2, 0.0, 1.0, 2.0, 4.0, 5.0] * 15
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


class CrampedLJ(LennardJonesModel):
    """LJ that runs out of memory above a number of atoms and adds outputs of all kinds.

    It reuses its output buffers.
    """

    def __init__(self, capacity: float, error: Callable[[], Exception]) -> None:
        super().__init__(
            sigma=3.405, epsilon=0.0104, cutoff=2.5 * 3.405, compute_stress=True
        )
        self.capacity, self.error = capacity, error
        self.bias = torch.nn.Parameter(torch.zeros((), dtype=DTYPE))
        self.served: list[list[int]] = []  # the groups of every call that fit
        self.failed: list[weakref.ref] = []  # the memory of every call that didn't
        self.leaked = False
        self.returned: list[torch.Tensor] = []

    def forward(self, state: ts.SimState, **kwargs: Any) -> dict[str, Any]:
        """Fail above the capacity, else return LJ outputs and others to join or drop."""
        self.leaked |= any(scratch() is not None for scratch in self.failed)
        scratch = torch.zeros(state.n_atoms)
        if state.n_atoms > self.capacity:
            self.failed.append(weakref.ref(scratch))
            raise self.error()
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


@pytest.mark.parametrize(
    ("error", "device"),
    [
        (lambda: torch.cuda.OutOfMemoryError("CUDA out of memory"), "cuda:0"),
        (lambda: RuntimeError("Failed to allocate 64 bytes"), "cpu"),  # by its message
    ],
)
def test_split_on_oom(  # noqa: PLR0915
    error: Callable[[], Exception], device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model call that runs out of memory is repeated in chunks of whole groups."""
    cubic, primitive = bulk("Ar", "fcc", a=5.26, cubic=True), bulk("Ar", "fcc", a=5.26)
    cluster = cubic.copy()
    cluster.pbc = False
    # 1 to 16 atoms, a triclinic cell and a cluster, in groups of 5, 12, 16, 5 and 8
    systems = [primitive, cubic, cubic * (2, 1, 1), cluster, cubic * (2, 2, 1)]
    systems += [primitive.copy(), cubic.copy(), cubic * (2, 1, 1)]
    for seed, atoms in enumerate(systems):
        atoms.rattle(0.05, seed=seed)
    state = ts.io.atoms_to_state(systems, torch.device("cpu"), DTYPE)
    state.group_idx = torch.tensor([0, 0, 1, 1, 2, 3, 3, 4])
    state.system_extras["shift"] = torch.arange(state.n_systems, dtype=DTYPE)
    state.atom_extras["tag"] = torch.arange(state.n_atoms, dtype=DTYPE)
    state.masses = 1 + state.atom_extras["tag"]  # LJ reads neither
    state.atomic_numbers = 1 + torch.arange(state.n_atoms).flip(0)
    synced, released = [], []
    monkeypatch.setattr(torch.cuda, "synchronize", synced.append)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(1))

    # the model claims to run on the device, where memory is released
    monkeypatch.setattr(CrampedLJ, "device", torch.device(device))
    model = CrampedLJ(capacity=25, error=error)
    expected = CrampedLJ(capacity=torch.inf, error=error)(state, offset=3)
    splitter: Any = _split_on_oom(model)
    assert isinstance(splitter, CrampedLJ)
    assert splitter.cutoff == copy.copy(splitter).cutoff == model.cutoff
    # All 46 atoms fail, then the 29 of the last three groups, so the 16 that ran alone
    # set the ceiling. It would take four chunks, so the next call reaches halfway to
    # the 29, where three will do. Their 21 atoms fit and become the ceiling, which
    # reaches no further as that would save no chunk.
    in_three = [[0, 0, 1, 1], [0, 1, 1], [0]]
    for served in ([[0, 0, 1, 1], [0], [0, 0, 1]], in_three, in_three):
        n_served = len(model.served)
        output = splitter(state, offset=3)
        assert model.served[n_served:] == served
        assert len(model.failed) == splitter.n_failed == 2
    assert synced == [model.device] * len(released)
    assert len(released) == (2 if device == "cuda:0" else 0)
    # Joined: one entry per atom or system. Dropped: what describes a single chunk,
    # which only some chunks may mistake for per-system values.
    assert output.keys() == {"energy", "forces", "stress", "shift", "tag", "weight"}
    for key, value in output.items():
        assert not value.requires_grad
        torch.testing.assert_close(value, expected[key].detach(), rtol=0, atol=1e-12)
    splitter.retain_graph = True  # set on the model
    assert model.retain_graph
    assert splitter(state, offset=3)["energy"].requires_grad

    # the last two groups cost less than the ceiling but have 13 atoms
    ceiling, model.capacity = splitter.ceiling, 12
    splitter(state[[5, 6, 7]])
    assert splitter.ceiling < ceiling < torch.inf
    assert splitter.n_failed == 3
    n_tries = 1 + (device == "cuda:0")  # one group is tried again on an emptied cache
    n_calls = len(model.failed)
    with pytest.raises(type(error()), match=r"allocate|out of memory"):
        splitter(state)  # 16 atoms in one group can't be split
    assert len(model.failed) == n_calls + n_tries
    with monkeypatch.context() as patch:  # which may be all the room it needed
        patch.setattr(torch.cuda, "empty_cache", lambda: setattr(model, "capacity", 16))
        if device == "cuda:0":
            assert splitter(state[[4]])["forces"].shape == (16, 3)
        assert model.capacity == (16 if device == "cuda:0" else 12)
    assert len(model.failed) == n_calls + n_tries + (device == "cuda:0")
    model.capacity, model.error = 4, lambda: ValueError("broken")
    with pytest.raises(ValueError, match="broken"):
        splitter(state)
    assert splitter.n_failed == 3
    assert not model.leaked

    # every half of eight equal groups fails once, its other half is split up front
    model.capacity, model.error, n_served = 1, error, len(model.served)
    halving: Any = _split_on_oom(model)
    halving(ts.concatenate_states([state[[0]]] * 8))
    assert halving.n_failed == 3
    assert model.served[n_served:] == [[0]] * 8
    # Nine atoms with room for eight fail and run as five and four. Ten stay in fives,
    # as halfway to the nine takes two chunks too. Fourteen and sixteen are cut halfway
    # from the cost that ran to the one that failed, which saves a chunk.
    model.capacity, n_served = 8, len(model.served)
    halfway: Any = _split_on_oom(model)
    for n_groups in (9, 10, 14, 16):
        halfway(ts.concatenate_states([state[[0]]] * n_groups))
    n_atoms = [len(groups) for groups in model.served[n_served:]]
    assert n_atoms == [5, 4, 5, 5, 7, 7, 8, 8]
    assert halfway.n_failed == 1
    # With room for 20 atoms the chunk of 21 fails when reached for, once. The 17 atoms
    # that ran are the ceiling then, and halfway to the 21 saves no chunk.
    model.capacity, n_served = 20, len(model.served)
    reaching: Any = _split_on_oom(model)
    for n_failed in (2, 3, 3):
        reaching(state)
        assert reaching.n_failed == n_failed
    evenly = [[0, 0, 1, 1], [0], [0, 0, 1]]
    assert model.served[n_served:] == [*evenly, [0, 0, 1, 1], [0], [0, 0], [0], *evenly]
    assert reaching.ceiling < reaching.failed_cost < torch.inf
    # A chunk's cost is summed anew and can exceed the ceiling it was cut at by
    # rounding. It is split as a call at the ceiling is.
    half, above = reaching.ceiling / 2, math.nextafter(reaching.ceiling, math.inf)
    assert reaching._cuts_of_failed([half, above - half]) == [0, 1, 2]
    assert reaching.ceiling == above - half
    _forget_split(reaching)  # as an MD run does for each batch
    assert reaching.ceiling == reaching.failed_cost == torch.inf
    assert _cuts([0.3, 0.1, 0.2], ceiling=0.3) == [0, 1, 3]  # 0.1 + 0.2 > 0.3

    # edges are costed by density, and a collapsed cell has no finite cost to cut at
    monkeypatch.setattr(model, "_memory_scales_with", "n_edges", raising=False)
    model.capacity = 20
    by_density: Any = _split_on_oom(model)
    forces = by_density(state)["forces"]
    torch.testing.assert_close(forces, expected["forces"], rtol=0, atol=1e-12)
    assert by_density.n_failed > 0
    collapsed = state[[0, 5]]
    collapsed.cell[0] *= 1e-104  # a volume of 4e-311 A^3
    model.capacity = 1
    with pytest.raises(RuntimeError, match="can't be split"):
        _split_on_oom(model)(collapsed)

    model.requires_fixed_batch = True
    assert _split_on_oom(model) is model
