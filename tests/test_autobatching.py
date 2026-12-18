import contextlib
import itertools
import operator
import threading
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
from tests.conftest import DEVICE, DTYPE
from torch_sim.autobatching import (
    BinningAutoBatcher,
    InFlightAutoBatcher,
    _n_edges_scalers,
    _WorkQueue,
    calculate_memory_scalers,
    determine_max_batch_size,
    estimate_max_memory_scaler,
    to_constant_volume_bins,
)
from torch_sim.constraints import FixAtoms
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.state import detach_state_graph
from torch_sim.typing import MemoryScaling


BOUNDS_ITEMS = [
    ("a", 10, "foo"),
    ("b", 10, "log"),
    ("c", 11),
    ("d", 1, "bar"),
    ("e", 2, "bommel"),
    ("f", 7, "floggo"),
]


@pytest.mark.parametrize(
    ("items", "max_volume", "kwargs", "expected"),
    [
        pytest.param([1, 2, 1], 2, {}, [[2], [1, 1]], id="exact-fit"),
        pytest.param([42, 24], 20, {}, [[42], [24]], id="no-fit"),
        pytest.param([], 1.0, {}, [], id="empty-list"),
        # dict input is part of the public API and used by BinningAutoBatcher
        pytest.param({}, 1.0, {}, [], id="empty-dict"),
        pytest.param(
            [[1, "x"], [2, "y"], [1, "z"]],
            2,
            {"weight_pos": 0},
            [[[2, "y"]], [[1, "x"], [1, "z"]]],
            id="weight-pos",
        ),
        pytest.param(
            [{"x": "a", "y": 1}, {"x": "b", "y": 5}, {"x": "b", "y": 3}],
            2,
            {"key": operator.itemgetter("y")},
            [[{"x": "b", "y": 5}], [{"x": "b", "y": 3}], [{"x": "a", "y": 1}]],
            id="key-func",
        ),
        pytest.param(
            BOUNDS_ITEMS,
            11,
            {"weight_pos": 1, "upper_bound": 11},
            [
                [("a", 10, "foo"), ("d", 1, "bar")],
                [("b", 10, "log")],
                [("f", 7, "floggo"), ("e", 2, "bommel")],
            ],
            id="upper-bound",
        ),
        pytest.param(
            BOUNDS_ITEMS,
            11,
            {"weight_pos": 1, "lower_bound": 1},
            [
                [("c", 11)],
                [("a", 10, "foo")],
                [("b", 10, "log")],
                [("f", 7, "floggo"), ("e", 2, "bommel")],
            ],
            id="lower-bound",
        ),
        pytest.param(
            BOUNDS_ITEMS,
            11,
            {"weight_pos": 1, "lower_bound": 1, "upper_bound": 11},
            [
                [("a", 10, "foo")],
                [("b", 10, "log")],
                [("f", 7, "floggo"), ("e", 2, "bommel")],
            ],
            id="both-bounds",
        ),
    ],
)
def test_to_constant_volume_bins(
    items: list[Any], max_volume: int, kwargs: dict[str, Any], expected: list[Any]
) -> None:
    """Items are packed whole, heaviest first, dropping those outside the bounds."""
    assert to_constant_volume_bins(items, max_volume, **kwargs) == expected


@pytest.mark.parametrize(
    ("items", "lower_bound", "upper_bound"), [([1, 2], 11, 1), ([1, 2], 5, 5), ([], 5, 5)]
)
def test_to_constant_volume_bins_invalid_bounds(
    items: list[int], lower_bound: int, upper_bound: int
) -> None:
    """Inverted or empty bounds raise instead of silently applying only lower_bound."""
    with pytest.raises(ValueError, match="lower_bound is greater or equal"):
        to_constant_volume_bins(
            items, 5, lower_bound=lower_bound, upper_bound=upper_bound
        )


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


def assert_binned_in_original_order(
    batcher: BinningAutoBatcher, states: list[ts.SimState]
) -> None:
    """Iterate the batcher's bins and check that restoring them gives back states."""
    batches_with_indices = list(batcher)
    assert [indices for _, indices in batches_with_indices] == batcher.index_bins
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
def test_binning_auto_batcher(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    memory_scales_with: MemoryScaling,
    max_memory_scaler: float | None,
) -> None:
    """Bins by each state's metric under a given or estimated limit, restoring order."""
    if max_memory_scaler is None:
        monkeypatch.setattr(
            "torch_sim.autobatching.determine_max_batch_size", lambda *_a, **_k: 50
        )
    states = [si_sim_state, fe_supercell_sim_state]
    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with=memory_scales_with,
        cutoff=5.0,
        max_memory_scaler=max_memory_scaler,
    )
    batcher.load_states(states)

    assert batcher.memory_scalers == [
        calculate_memory_scalers(state, memory_scales_with, cutoff=5.0)[0]
        for state in states
    ]
    assert_binned_in_original_order(batcher, states)


@pytest.mark.parametrize(
    ("group_idx", "limit", "batch_layouts"),
    [
        ([0, 0, 1], "sum", [(3, 2)]),  # groups share a batch when they fit together
        ([0, 0, 1], "max", [(2, 1), (1, 1)]),  # but a group never spans batches
        ([0, 0, 0], "sum", [(3, 1)]),
    ],
)
@pytest.mark.parametrize("batcher_kind", ["binning", "in_flight", "in_flight_streamed"])
def test_auto_batchers_pack_whole_groups(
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
    batcher_cls = BinningAutoBatcher if batcher_kind == "binning" else InFlightAutoBatcher
    batcher = batcher_cls(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=float(max_memory_scaler),
    )
    batcher.load_states(iter([grouped]) if batcher_kind.endswith("streamed") else grouped)

    if isinstance(batcher, BinningAutoBatcher):
        results = [batch for batch, _ in batcher]
        layouts = [(batch.n_systems, batch.n_groups) for batch in results]
    else:
        batch, results = batcher.next_batch(None, None)
        layouts = []
        while batch is not None:
            layouts.append((batch.n_systems, batch.n_groups))
            converged = torch.ones(batch.n_systems, dtype=torch.bool)
            batch, completed = batcher.next_batch(batch, converged)
            results.extend(completed)
    assert sorted(layouts) == sorted(batch_layouts)
    assert batcher.memory_scalers == group_sizes.tolist()

    restored = batcher.restore_original_order(results)
    expected_sizes = torch.bincount(grouped.group_idx).tolist()
    assert [state.n_systems for state in restored] == expected_sizes
    assert torch.equal(ts.concatenate_states(restored).positions, grouped.positions)


@pytest.mark.parametrize("group_idx", [None, [0, 0, 1]])
def test_binning_auto_batcher_keeps_the_order_of_each_bin(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    group_idx: list[int] | None,
) -> None:
    """Batches hold their bin's groups in bin order, and restore."""
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, fe_supercell_sim_state])
    if group_idx is not None:
        grouped.group_idx = torch.tensor(group_idx, device=grouped.device)
    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        # one silicon system has to wait for the second batch
        max_memory_scaler=float(grouped.n_atoms - si_sim_state.n_atoms),
    )
    batcher.load_states(grouped)
    # bins list their largest group first, so here the iron group leads
    expected_bins = [[1], [0]] if group_idx else [[2, 0], [1]]
    assert batcher.index_bins == expected_bins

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
    too_small = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=1.0
    )
    with pytest.raises(
        ValueError, match=f"optimizer group with index {expected_bins[0][0]}"
    ):
        too_small.load_states(grouped)


def test_in_flight_auto_batcher_restore_order_with_grouped_state(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """A group retires only once all its systems converge, and restores whole."""
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, fe_supercell_sim_state])
    grouped.group_idx = torch.tensor([0, 0, 1], device=grouped.device, dtype=torch.long)
    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=float(grouped.n_atoms),
    )
    batcher.load_states(grouped)
    state, [] = batcher.next_batch(None, None)
    assert state is not None
    assert torch.equal(state.positions, grouped.positions)
    assert state.group_idx.tolist() == [0, 0, 1]

    # group 0 has only one of its two systems converged, so it keeps running
    convergence = torch.tensor([True, False, True], dtype=torch.bool)
    state, completed_states = batcher.next_batch(state, convergence)
    all_completed = [*completed_states]
    assert state is not None
    assert state.n_systems == 2

    state, completed_states = batcher.next_batch(
        state, torch.ones(state.n_systems, dtype=torch.bool)
    )
    assert state is None
    all_completed.extend(completed_states)

    restored = batcher.restore_original_order(all_completed)
    assert len(restored) == 2
    assert restored[0].n_systems == 2
    assert restored[1].n_systems == 1


def test_in_flight_auto_batcher(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Converged states swap out, one at a time when one fits, and restore in order."""
    states = [si_sim_state, fe_supercell_sim_state]
    batcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=260
    )
    batcher.load_states(states)

    first_batch, [] = batcher.next_batch(states, None)
    assert isinstance(first_batch, ts.SimState)

    convergence = torch.tensor([True])
    next_batch, completed = batcher.next_batch(first_batch, convergence)
    assert isinstance(next_batch, ts.SimState)
    assert isinstance(completed, list)
    assert isinstance(completed[0], ts.SimState)
    # the converged state was swapped out
    assert len(batcher.current_scalers) == 1
    assert len(batcher.current_idx) == 1
    assert len(batcher.completed_idx_og_order) == 1

    final_batch, newly_completed = batcher.next_batch(next_batch, convergence)
    assert final_batch is None
    assert len(batcher.completed_idx_og_order) == 2

    restored = batcher.restore_original_order([*completed, *newly_completed])
    assert len(restored) == 2
    for restored_state, state in zip(restored, states, strict=True):
        assert restored_state.n_atoms == state.n_atoms
        assert torch.equal(restored_state.atomic_numbers, state.atomic_numbers)

    # a group over the limit is rejected at load, not when its turn comes mid-run
    too_small = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=12
    )
    with pytest.raises(ValueError, match="scaler=256 is greater than max_metric 12"):
        too_small.load_states([si_sim_state, si_sim_state, fe_supercell_sim_state])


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
        "torch_sim.autobatching.measure_model_memory_forward", lambda *_a, **_k: 0.1
    )
    # si_sim_state has 8 atoms: sizes 1, 2, 3, ... (1.1), 1, 2, 3, 4, 6, 8 (1.4) and
    # 1, 2, 3, 5, 8 (1.6) up to 80 atoms
    max_size = determine_max_batch_size(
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
    """The default oom_error_message matches PyTorch, Warp and cuequivariance OOMs."""
    call_count = {"n": 0}

    def mock_measure(*_args: Any, **_kwargs: Any) -> float:
        call_count["n"] += 1
        if call_count["n"] >= 3:  # OOM once the batch grows past a couple probes
            raise oom_error
        return 0.1

    monkeypatch.setattr(
        "torch_sim.autobatching.measure_model_memory_forward", mock_measure
    )

    # Uses the (broadened) default oom_error_message. Should degrade to a safe
    # batch size instead of propagating the OOM RuntimeError.
    max_size = determine_max_batch_size(si_sim_state, lj_model, max_atoms=10_000)
    assert max_size >= 1


@pytest.mark.parametrize(("max_groups", "expected"), [(10, [9, 1, 2, 3]), (4, [1, 2, 3])])
def test_preferred_size_respects_probe_limit_and_oom(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    max_groups: int,
    expected: list[int],
) -> None:
    """A failed balanced probe searches sizes two steps below it, like a failed
    sweep, and honors the atom ceiling.
    """
    attempts = []

    def measure(state: ts.SimState, _model: Any) -> float:
        attempts.append(state.n_atoms // si_sim_state.n_atoms)
        if attempts[-1] >= 9:
            raise torch.cuda.OutOfMemoryError
        return 0.1

    monkeypatch.setattr(ts.autobatching, "measure_model_memory_forward", measure)
    monkeypatch.setattr(ts.autobatching, "_forward_seconds", lambda *_args: 0.5)
    timings: list[tuple[float, float]] = []
    size = determine_max_batch_size(
        si_sim_state,
        lj_model,
        max_atoms=max_groups * si_sim_state.n_atoms,
        preferred_size=9,
        timings=timings,
        group_cost=4,
    )
    assert attempts == expected
    assert size == expected[-1]
    assert timings == [(4 * count, 8 * count) for count in expected if count < 9]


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

    determine_max_batch_size(state, model, max_atoms=10_000)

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
    """InFlightAutoBatcher runs every optimizer state to completion."""
    opt_states = make_rattled_optimizer_states(
        optimizer, [si_sim_state, fe_supercell_sim_state], lj_model
    )
    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=max_memory_scaler,
    )
    batcher.load_states(opt_states)
    convergence_fn = ts.generate_force_convergence_fn(force_tol=5e-1)

    state, convergence_tensor, all_completed_states = None, None, []
    while True:
        state, completed_states = batcher.next_batch(state, convergence_tensor)
        all_completed_states.extend(completed_states)
        if state is None:
            break
        state = run_optimizer_steps(optimizer, state, lj_model, num_steps_per_batch)
        convergence_tensor = convergence_fn(state)

    assert len(all_completed_states) == len(opt_states)


@pytest.mark.parametrize(
    ("optimizer", "max_memory_scaler"), [("fire", 400), ("bfgs", 6000), ("lbfgs", 6000)]
)
def test_binning_auto_batcher_with_optimizer(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    optimizer: str,
    max_memory_scaler: int,
) -> None:
    """BinningAutoBatcher packs optimizer states into the optimal number of bins and
    restores their order after stepping."""
    opt_states = make_rattled_optimizer_states(
        optimizer, [si_sim_state, fe_supercell_sim_state], lj_model
    )
    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=max_memory_scaler,
    )
    batcher.load_states(opt_states)

    batches = [run_optimizer_steps(optimizer, batch, lj_model, 5) for batch, _ in batcher]
    finished_states = [state for batch in batches for state in batch.split()]

    restored_states = batcher.restore_original_order(finished_states)
    assert len(restored_states) == len(opt_states)
    for restored, original in zip(restored_states, opt_states, strict=True):
        assert torch.all(restored.atomic_numbers == original.atomic_numbers)
    # analytically determined to be optimal
    n_atoms = [state.n_atoms for state in opt_states]
    assert len(batches) == len(to_constant_volume_bins(n_atoms, max_memory_scaler))


def test_in_flight_max_iterations(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Unconverged states retire after max_iterations."""
    states = [si_sim_state.clone(), fe_supercell_sim_state.clone()]
    max_iterations = 3
    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=800.0,
        max_iterations=max_iterations,
    )
    batcher.load_states(states)

    state, [] = batcher.next_batch(None, None)
    assert state is not None

    # flags are rejected unless boolean: ~1 == -2 would never complete a group
    for dtype in (torch.long, torch.float32):
        with pytest.raises(TypeError, match=f"must be boolean, got {dtype}"):
            batcher.next_batch(state, torch.zeros(state.n_systems, dtype=dtype))

    convergence_tensor = torch.zeros(state.n_systems, dtype=torch.bool)  # never converges
    all_completed_states = []
    iteration_count = 0
    while state is not None:
        iteration_count += 1
        state, completed_states = batcher.next_batch(state, convergence_tensor)
        all_completed_states.extend(completed_states)
        # retiring groups at max_iterations leaves the caller's flags as they are
        assert not convergence_tensor.any()
        if state is not None:
            convergence_tensor = torch.zeros(state.n_systems, dtype=torch.bool)

        if iteration_count > max_iterations + 4:
            raise ValueError("Should have terminated by now")

    assert len(all_completed_states) == len(states)
    assert iteration_count == max_iterations  # the first call doesn't count
    assert batcher.iteration_count == [max_iterations] * len(states)


def test_in_flight_max_iterations_counts_each_group(
    si_sim_state: ts.SimState, lj_model: LennardJonesModel
) -> None:
    """Groups that join a batch later get their own iteration count, so with room for
    two groups each unconverged group stops after max_iterations of its own."""
    states = []
    for idx in range(4):
        state = si_sim_state.clone()
        state.positions = state.positions + 0.01 * idx
        states.append(state)
    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=2 * si_sim_state.n_atoms,
        max_iterations=3,
    )
    batcher.load_states(states)

    batch, completed = batcher.next_batch(None, None)
    batches = []
    while batch is not None and len(batches) < 10:  # max_iterations must end it
        batches.append(list(batcher.current_idx))
        converged = torch.zeros(batch.n_systems, dtype=torch.bool)
        converged[0] = len(batches) == 1  # only group 0 converges, after 1 iteration
        batch, newly_completed = batcher.next_batch(batch, converged)
        completed.extend(newly_completed)

    assert batch is None
    assert batches == [[0, 1], [1, 2], [1, 2], [2, 3], [3], [3]]
    assert batcher.iteration_count == [1, 3, 3, 3]
    assert batcher.completed_idx_og_order == [0, 1, 2, 3]
    restored = batcher.restore_original_order(completed)
    for state, expected in zip(restored, states, strict=True):
        assert torch.equal(state.positions, expected.positions)


@pytest.mark.parametrize("source", ["iterator", "list", "batched"])
@pytest.mark.parametrize("max_memory_scaler", [4, 5, 8])
def test_in_flight_restores_mixed_groups_with_random_convergence(
    lj_model: LennardJonesModel, source: str, max_memory_scaler: int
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
    batcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=max_memory_scaler
    )
    batcher.load_states(
        {"iterator": iter(items), "list": items, "batched": loaded}[source]
    )
    generator = torch.Generator().manual_seed(0)

    batch, completed = batcher.next_batch(None, None)
    while batch is not None:
        # each batch lists its groups in the order of current_idx
        group_ids = batcher.current_idx
        assert batch.n_groups == len(group_ids)
        assert torch.bincount(batch.group_idx).tolist() == [
            group_sizes[group_id] for group_id in group_ids
        ]
        converged = torch.rand(batch.n_systems, generator=generator) < 0.5
        batch, newly_completed = batcher.next_batch(batch, converged)
        completed.extend(newly_completed)

    restored = ts.concatenate_states(batcher.restore_original_order(completed))
    assert torch.equal(restored.positions, loaded.positions)
    assert torch.equal(restored.group_idx, loaded.group_idx)
    (fix_atoms,) = restored.constraints
    assert isinstance(fix_atoms, FixAtoms)
    assert fix_atoms.atom_idx.tolist() == [0, 2, 4, 7, 10]


def test_in_flight_auto_batcher_streams_iterator_lazily(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """An iterator is pulled only as far as the batch fills."""
    pulled: list[int] = []

    def two_system_groups() -> Any:
        for idx in range(10):
            pulled.append(idx)
            group = ts.concatenate_states([si_sim_state, si_sim_state])
            group.positions = group.positions + idx * 0.01
            group.group_idx = torch.zeros(2, dtype=torch.long, device=group.device)
            yield group

    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=si_sim_state.n_atoms * 4,
    )
    batcher.load_states(two_system_groups())
    # Must stop after filling the first batch + at most one lookahead item
    assert len(pulled) <= 3

    def initialize(group: ts.SimState, indices: list[int]) -> ts.SimState:
        assert group.n_systems == len(indices) == 4
        return group

    finished: list[ts.SimState] = []
    batch, _ = batcher.next_batch(None, None, initialize=initialize)
    while batch is not None:
        assert (batch.n_systems, batch.n_groups) == (4, 2)
        converged = torch.ones(batch.n_systems, dtype=torch.bool, device=batch.device)
        batch, just_finished = batcher.next_batch(batch, converged, initialize=initialize)
        finished.extend(just_finished)

    assert len(pulled) == 10
    assert batcher.system_indices([9, 0]) == [18, 19, 0, 1]
    restored = batcher.restore_original_order(finished)
    assert len(restored) == 10
    for idx, restored_state in enumerate(restored):
        assert restored_state.n_systems == 2
        expected = si_sim_state.positions.repeat(2, 1) + idx * 0.01
        assert torch.allclose(restored_state.positions, expected)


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
        "torch_sim.autobatching.determine_max_batch_size",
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
def test_binning_restore_original_order_with_multi_system_groups(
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
    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=originals[1].n_atoms + originals[0].n_atoms,
    )
    batcher.load_states(originals)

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
        with pytest.raises(ValueError, match="Split results by optimizer group"):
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
    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _model: True)
    probed: list[int] = []

    def recording_probe(state: ts.SimState, *_args: Any, **_kwargs: Any) -> int:
        probed.append(state.n_atoms)
        return 200

    monkeypatch.setattr(ts.autobatching, "determine_max_batch_size", recording_probe)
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


@pytest.mark.parametrize(
    ("make_states", "expected"),
    [
        (list, [8, 256]),  # all the states are known: the smallest and the largest
        (ts.concatenate_states, [8, 256]),
        (iter, [8, 8, 256]),  # lazy: a bootstrap probe of the first state first
    ],
)
def test_in_flight_auto_batcher_probes_known_states_without_bootstrap(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    probed_n_atoms: list[int],
    make_states: Any,
    expected: list[int],
) -> None:
    """Known states are probed at their extremes, lazy ones after a bootstrap probe."""
    batcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_padding=0.8
    )

    batcher.load_states(make_states([si_sim_state, fe_supercell_sim_state]))

    assert probed_n_atoms == expected
    # 200 copies of the 8-atom system fit, padded down to 80%
    assert batcher.max_memory_scaler == pytest.approx(0.8 * 200 * 8)


@pytest.mark.parametrize(("identical", "expected"), [(True, [32]), (False, [32, 256])])
def test_optimize_reuses_the_memory_estimate_of_the_init(
    ar_supercell_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    probed_n_atoms: list[int],
    *,
    identical: bool,
    expected: list[int],
) -> None:
    """The in-flight autobatcher takes the limit estimated for the init."""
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

    assert probed_n_atoms == expected


def test_optimize_estimates_the_init_with_the_settings_of_the_autobatcher(
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit estimated for the init uses the autobatcher's cutoff and growth."""
    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _model: True)
    scale_factors: list[float] = []

    def recording_probe(*_args: Any, scale_factor: float, **_kwargs: Any) -> int:
        scale_factors.append(scale_factor)
        return 200

    monkeypatch.setattr(ts.autobatching, "determine_max_batch_size", recording_probe)
    # First neighbors only (3.7 A), where the default of 6.0 also counts the second
    cutoff = 4.0
    policy = ts.Batching(metric="n_edges", cutoff=cutoff, scale_factor=2.0, padding=1)
    measured = []
    original = ts.Batching._budget

    def capture(policy: ts.Batching, state: ts.SimState, models: list) -> Any:
        budget = original(policy, state, models)
        measured.append(budget.limits[0])
        return budget

    monkeypatch.setattr(ts.Batching, "_budget", capture)

    ts.optimize(
        system=ar_supercell_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=5,
        batching=policy,
    )

    metrics = calculate_memory_scalers(ar_supercell_sim_state, "n_edges", cutoff)
    assert measured == [pytest.approx(200 * metrics[0])]
    assert scale_factors == [2.0]


def test_in_flight_auto_batcher_counts_lazy_states_at_its_cutoff(
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    probed_n_atoms: list[int],
) -> None:
    """The first state of a lazy iterator counts edges at the autobatcher's cutoff."""
    # First neighbors only (3.7 A), where the default of 6.0 also counts the second
    cutoff = 4.0
    batcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_edges", cutoff=cutoff
    )

    batcher.load_states(iter([ar_supercell_sim_state]))

    metrics = calculate_memory_scalers(ar_supercell_sim_state, "n_edges", cutoff)
    assert probed_n_atoms == [32, 32]
    assert batcher.max_memory_scaler == pytest.approx(200 * metrics[0])


@pytest.fixture
def one_system_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the probe return a batch size of 1, whatever the back-off does."""
    monkeypatch.setattr(
        "torch_sim.autobatching.determine_max_batch_size", lambda *_a, **_k: 1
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
        "torch_sim.autobatching.measure_model_memory_forward", mock_measure
    )

    with pytest.raises(RuntimeError, match=match):
        determine_max_batch_size(si_sim_state, lj_model, max_atoms=10_000)


@pytest.mark.usefixtures("one_system_fits")
def test_estimate_max_memory_scaler_keeps_the_metrics_in_float64(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """With 1 copy, the limit is the metric itself, not its float32 rounding."""
    metric = 399.74264818149237  # rounded down by float32

    max_metric = estimate_max_memory_scaler(si_sim_state, lj_model, [metric])

    assert max_metric == metric


@pytest.mark.usefixtures("one_system_fits")
@pytest.mark.parametrize(
    ("batcher_cls", "make_states"),
    [
        *itertools.product(
            [BinningAutoBatcher, InFlightAutoBatcher], [list, ts.concatenate_states]
        ),
        (InFlightAutoBatcher, iter),  # lazy: bootstrapped from the first state
    ],
)
def test_auto_batcher_load_states_does_not_pad_below_a_system(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    batcher_cls: type[BinningAutoBatcher | InFlightAutoBatcher],
    make_states: Any,
) -> None:
    """Only one copy fits: the padding must not bring the limit below a system."""
    batcher = batcher_cls(
        model=lj_model, memory_scales_with="n_atoms", max_memory_padding=0.9
    )

    batcher.load_states(make_states([si_sim_state, si_sim_state]))

    assert batcher.max_memory_scaler == si_sim_state.n_atoms
    if isinstance(batcher, InFlightAutoBatcher) and make_states is iter:
        first_batch, _ = batcher.next_batch(None, None)
        assert type(first_batch) is ts.SimState
        assert first_batch.n_systems == 1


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
    for batcher_cls in (BinningAutoBatcher, InFlightAutoBatcher):
        batcher = batcher_cls(
            model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=5
        )
        assert batcher.load_states(state) == 5


def ar_supercells(sizes: list[int]) -> ts.SimState:
    """Argon cells of the given numbers of conventional cells along x (4 atoms each)."""
    atoms = [bulk("Ar", "fcc", a=5.26, cubic=True).repeat((n, 1, 1)) for n in sizes]
    return ts.io.atoms_to_state(atoms, DEVICE, DTYPE)


def test_in_flight_auto_batcher_replicas_share_pending_groups(
    lj_model: LennardJonesModel,
) -> None:
    """Replicas admit a share each from one queue and track their own batches."""
    state = ar_supercells([3, 1, 1, 1, 2])  # scalers 12, 4, 4, 4, 8: share 16
    batcher = InFlightAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=32
    )
    batcher.load_states(state, n_devices=2)
    replica = batcher._replica(DEVICE)
    assert replica is not None
    # the batch overshoots its share by the group that reaches it
    assert (batcher.current_idx, replica.current_idx) == ([0, 1], [2, 3, 4])
    assert batcher._replica(DEVICE) is None  # no groups left
    for attr in ("_pending", "_batched", "memory_scalers", "_group_offsets", "_lock"):
        assert getattr(replica, attr) is getattr(batcher, attr)
    for attr in ("current_idx", "current_scalers", "completed_idx_og_order"):
        assert getattr(replica, attr) is not getattr(batcher, attr)

    completed: dict[int, ts.SimState] = {}
    for shared in (batcher, replica):
        first, _ = shared.next_batch(None, None)
        assert first is not None
        done = torch.ones(first.n_systems, dtype=torch.bool)
        remaining, retired = shared.next_batch(first, done)
        assert remaining is None
        completed |= dict(zip(shared.completed_idx_og_order, retired, strict=True))
    assert sorted(completed) == list(range(state.n_systems))
    for idx, system in completed.items():
        torch.testing.assert_close(system.positions, state[idx].positions)

    with pytest.raises(ValueError, match="needs a list or state"):
        batcher.load_states(iter([state]), n_devices=2)


@pytest.mark.parametrize(
    ("sizes", "n_devices", "expected"),
    [
        ([5, 5, 5], 2, [0, 1]),  # 20 + 20 / 2 reaches the share of 30 exactly: rounds up
        ([5, 6, 4], 2, [0]),  # 20 + 24 / 2 exceeds it: rounds down
        ([10, 1, 1], 3, [0]),  # a group above the share still gets a batch
        ([1, 1, 10], 3, [0]),  # leave work for both remaining devices
    ],
)
def test_in_flight_auto_batcher_rounds_its_share_to_the_nearest_group(
    lj_model: LennardJonesModel, sizes: list[int], n_devices: int, expected: list[int]
) -> None:
    """A batch takes groups until one overshoots the share by more than half of itself."""
    batcher = InFlightAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=1000
    )
    batcher.load_states(ar_supercells(sizes), n_devices=n_devices)
    assert batcher.current_idx == expected


def test_in_flight_zero_edge_groups_and_rng(lj_model: LennardJonesModel) -> None:
    """Isolated systems share devices evenly and refills never replay the first draw."""
    state = ar_supercells([1] * 8)
    state.rng = 123
    batcher = InFlightAutoBatcher(
        lj_model, memory_scales_with="n_edges", cutoff=1, max_memory_scaler=100
    )
    batcher.load_states(state, n_devices=4)
    workers = [batcher, *(batcher._replica(DEVICE, left) for left in (3, 2, 1))]
    assert [worker.current_idx for worker in workers if worker] == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
    ]

    batcher = InFlightAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=8
    )
    batcher.load_states(state, n_devices=2)
    replica = batcher._replica(DEVICE)
    assert replica is not None
    draws = []
    for worker in (batcher, replica):
        first, _ = worker.next_batch(None, None)
        assert first is not None
        draws.append(torch.rand(8, generator=first.rng, device=DEVICE))
        second, _ = worker.next_batch(first, torch.ones(2, dtype=torch.bool))
        assert second is not None
        draws.append(torch.rand(8, generator=second.rng, device=DEVICE))
    assert torch.stack(draws).unique(dim=0).shape[0] == 4


def test_in_flight_auto_batcher_replicas_admit_one_at_a_time(
    lj_model: LennardJonesModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replicas whose batches retire at once admit disjoint groups from their queue."""
    batcher = InFlightAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=8
    )
    batcher.load_states(ar_supercells([1] * 8), n_devices=2)
    replica = batcher._replica(DEVICE)
    assert replica is not None
    assert (batcher.current_idx, replica.current_idx) == ([0, 1], [2, 3])
    # threads that peek the queue together would meet here, between peek and pop
    meet = threading.Barrier(2, timeout=0.1)
    check_fits = InFlightAutoBatcher._check_fits

    def check_fits_together(self: InFlightAutoBatcher, scaler: float) -> float:
        with contextlib.suppress(threading.BrokenBarrierError):
            meet.wait()
        return check_fits(self, scaler)

    monkeypatch.setattr(InFlightAutoBatcher, "_check_fits", check_fits_together)

    def retire_all(shared: InFlightAutoBatcher) -> None:
        first, _ = shared.next_batch(None, None)
        assert first is not None
        second, _ = shared.next_batch(
            first, torch.ones(first.n_systems, dtype=torch.bool)
        )
        assert second is not None
        assert second.n_systems == 2

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(retire_all, (batcher, replica)))
    assert sorted(batcher.current_idx + replica.current_idx) == [4, 5, 6, 7]
    assert batcher.iteration_count == [1] * 4 + [0] * 4


@pytest.mark.parametrize(
    ("weight", "cap"), [(0.0, 0.0), (0.1, 0.3), (2.0, 13.0), (8.0, 8.0)]
)
def test_uniform_packing_preserves_order(weight: float, cap: float) -> None:
    """Equal weights retain input order and repeated-addition boundaries."""
    items = dict.fromkeys(reversed(range(31)), weight)
    actual = to_constant_volume_bins(items, cap)
    expected = to_constant_volume_bins(list(items.items()), cap, weight_pos=1)
    assert [list(batch.items()) for batch in actual] == expected


@pytest.mark.parametrize("dimers", [0, 2])
def test_edge_probe_bounds_isolated_atoms(
    lj_model: LennardJonesModel, monkeypatch: pytest.MonkeyPatch, dimers: int
) -> None:
    """An edge budget still accounts for the atoms that have no neighbors."""
    single = Atoms("Ar", cell=[10] * 3)
    pair = Atoms("Ar2", positions=[[0, 0, 0], [1, 0, 0]], cell=[10] * 3)
    state = ts.io.atoms_to_state([single] * 24 + [pair] * dimers, DEVICE, DTYPE)
    probes = []

    def capacity(sample: ts.SimState, *_args: Any, **_kwargs: Any) -> int:
        probes.append(sample.n_atoms)
        return 4 // sample.n_atoms

    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _: True)
    monkeypatch.setattr(ts.autobatching, "determine_max_batch_size", capacity)
    plan = ts.Batching(metric="n_edges", cutoff=2, padding=1).plan(state, lj_model)
    assert probes == ([1, 2] if dimers else [1])
    batcher = BinningAutoBatcher(lj_model)
    batcher.load_states(state, plan=plan)
    assert max(batch.n_atoms for batch, _ in batcher) == 4


def test_manual_plan_probe_uses_requested_width(
    lj_model: LennardJonesModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manual partitions probe their largest requested batch with padding."""
    probes = []

    def measure(sample: ts.SimState, _model: Any) -> float:
        probes.append(sample.n_atoms)
        return 0.1

    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _: True)
    monkeypatch.setattr(ts.autobatching, "measure_model_memory_forward", measure)
    state = ar_supercells([1] * 16)
    batches = [list(range(14)), [14, 15]]
    plan = ts.Batching(metric="n_atoms").plan(state, lj_model, batches=batches)
    assert probes == [64]
    assert list(map(len, plan.batches)) == [14, 2]


def test_batch_cost_inputs(lj_model: LennardJonesModel) -> None:
    """Keep tensor metrics immutable and use consistent sums for implicit limits."""
    state = ar_supercells([1] * 8)
    values = state.n_atoms_per_system
    original = values.clone()
    policy = ts.Batching(metric=lambda _: values, limit=(12, 20))
    budget = policy._budget(state, [lj_model, lj_model])
    assert list(map(len, budget.pack())) == [3, 5]
    assert torch.equal(values, original)
    with pytest.raises(ValueError, match="1D"):
        replace(policy, metric=lambda _: values[:, None]).plan(state, lj_model)

    state = state[:6].to(torch.device("cpu"))
    state.cell *= 1.1
    plan = ts.Batching(metric="n_atoms_x_density").plan(
        state, lj_model, batches=[list(range(6))]
    )
    assert plan.batches == (tuple(range(6)),)


def test_batch_streams_avoid_cpu_collisions(lj_model: LennardJonesModel) -> None:
    """Generated CPU keys are unique even when different seeds share low bits."""
    base = ar_supercells([1]).to(torch.device("cpu"))
    state = ts.concatenate_states([base] * 525)
    state.rng = 731
    batcher = BinningAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=4
    )
    batcher.load_states(state)
    assert len({seed % 2**32 for seed in [731, *batcher._bin_seeds]}) == 525
    samples = [
        torch.randn(1000, generator=batcher._batch_at(idx)[0].rng, dtype=torch.float64)
        for idx in (245, 524)
    ]
    assert not torch.equal(*samples)


@pytest.mark.parametrize("limit", [4, 8])
def test_system_streams_leave_global_rng_untouched(
    lj_model: LennardJonesModel, limit: int
) -> None:
    """Explicit per-system seeds never require an extra global batch seed."""
    state = ar_supercells([1, 1])
    state.seed_systems(731)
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


@pytest.mark.parametrize("partial", [False, True])
def test_initializer_continues_worker_stream(
    lj_model: LennardJonesModel, *, partial: bool
) -> None:
    """Both partial and complete refills keep draws made inside the initializer."""
    state = ar_supercells([1] * 6)
    state.rng = 123
    draws = []

    def initialize(batch: ts.SimState, _indices: list[int]) -> ts.SimState:
        draws.append(torch.rand(12, generator=batch.rng, device=DEVICE))
        return batch

    batcher = InFlightAutoBatcher(
        lj_model, memory_scales_with="n_atoms", max_memory_scaler=8
    )
    batcher.load_states(state)
    batch, _ = batcher.next_batch(None, None, initialize=initialize)
    for _ in range(2):
        assert batch is not None
        batch, _ = batcher.next_batch(
            batch, torch.tensor([True, not partial]), initialize=initialize
        )
    expected = torch.Generator(device=DEVICE).manual_seed(123)
    for draw in draws:
        assert torch.equal(draw, torch.rand(12, generator=expected, device=DEVICE))
    assert len(draws) == 3


def test_worker_stream_when_second_worker_gets_group_zero(
    lj_model: LennardJonesModel,
) -> None:
    """Worker seed offsets are independent of which group fits first."""
    state = ar_supercells([2, 1])
    state.rng = 123
    budget = ts.Batching(max_atoms=(4, 8))._budget(state, [lj_model, lj_model])
    first = InFlightAutoBatcher(lj_model)
    first.load_states(state, n_devices=2, budget=budget)
    other = first._replica(DEVICE)
    assert other is not None
    assert (first.current_idx, other.current_idx) == ([1], [0])
    draws = [
        torch.rand(12, generator=worker._first_batch.rng, device=DEVICE)
        for worker in (first, other)
    ]
    assert not torch.equal(*draws)


def test_work_queue_eligibility() -> None:
    """Large groups can wait without blocking any smaller eligible jobs."""
    queue = _WorkQueue([8, 4, 8, 2, 4, 8], [8, 2, 4, 4], range(6))
    assert [queue.pop(limit) for limit in (4, 2, 2, 8, 4, 4, 8, 8)] == [
        1,
        3,
        None,
        0,
        4,
        None,
        2,
        5,
    ]
    assert not queue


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
    actual = to_constant_volume_bins(dict(enumerate(costs)), cap)
    assert [list(batch) for batch in actual] == bins
