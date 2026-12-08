from typing import Any

import pytest
import torch
from ase.build import bulk
from ase.neighborlist import neighbor_list

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.autobatching import (
    BinningAutoBatcher,
    InFlightAutoBatcher,
    _n_edges_scalers,
    calculate_memory_scalers,
    determine_max_batch_size,
    estimate_max_memory_scaler,
    to_constant_volume_bins,
)
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.state import detach_state_graph


def test_exact_fit():
    values = [1, 2, 1]
    bins = to_constant_volume_bins(values, 2)
    assert len(bins) == 2


def test_weight_pos():
    values = [[1, "x"], [2, "y"], [1, "z"]]
    bins = to_constant_volume_bins(values, 2, weight_pos=0)
    for vol_bin in bins:
        for item in vol_bin:
            assert isinstance(item, list)
            assert isinstance(item[0], int)
            assert isinstance(item[1], str)


def test_key_func():
    values = [{"x": "a", "y": 1}, {"x": "b", "y": 5}, {"x": "b", "y": 3}]
    bins = to_constant_volume_bins(values, 2, key=lambda x: x["y"])

    for vol_bin in bins:
        for item in vol_bin:
            assert isinstance(item, dict)
            assert "x" in item
            assert "y" in item


def test_no_fit():
    values = [42, 24]
    bins = to_constant_volume_bins(values, 20)
    assert bins == [[42], [24]]


def test_bounds_and_tuples():
    c = [
        ("a", 10, "foo"),
        ("b", 10, "log"),
        ("c", 11),
        ("d", 1, "bar"),
        ("e", 2, "bommel"),
        ("f", 7, "floggo"),
    ]
    V_max = 11

    bins = to_constant_volume_bins(c, V_max, weight_pos=1, upper_bound=11)
    bins = [sorted(_bin, key=lambda x: x[0]) for _bin in bins]
    assert bins == [
        [("a", 10, "foo"), ("d", 1, "bar")],
        [("b", 10, "log")],
        [
            ("e", 2, "bommel"),
            ("f", 7, "floggo"),
        ],
    ]

    bins = to_constant_volume_bins(c, V_max, weight_pos=1, lower_bound=1)
    bins = [sorted(_bin, key=lambda x: x[0]) for _bin in bins]
    assert bins == [
        [("c", 11)],
        [("a", 10, "foo")],
        [("b", 10, "log")],
        [
            ("e", 2, "bommel"),
            ("f", 7, "floggo"),
        ],
    ]

    bins = to_constant_volume_bins(c, V_max, weight_pos=1, lower_bound=1, upper_bound=11)
    bins = [sorted(_bin, key=lambda x: x[0]) for _bin in bins]
    assert bins == [
        [("a", 10, "foo")],
        [("b", 10, "log")],
        [("e", 2, "bommel"), ("f", 7, "floggo")],
    ]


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


def test_calculate_scaling_metric(si_sim_state: ts.SimState) -> None:
    """Test calculation of scaling metrics for a state."""
    # Test n_atoms metric
    n_atoms_metric = calculate_memory_scalers(si_sim_state, "n_atoms")
    assert n_atoms_metric == [si_sim_state.n_atoms]

    # Test n_atoms_x_density metric
    density_metric = calculate_memory_scalers(si_sim_state, "n_atoms_x_density")
    volume = ts.quantities.cell_volume(si_sim_state.cell[0]) / 1000
    expected = si_sim_state.n_atoms * (si_sim_state.n_atoms / volume.item())
    assert pytest.approx(density_metric[0], rel=1e-5) == expected

    # Test invalid metric (intentionally pass invalid value to test error handling)
    with pytest.raises(ValueError, match="Invalid metric"):
        calculate_memory_scalers(si_sim_state, "invalid_metric")


def test_calculate_scaling_metric_non_periodic(benzene_sim_state: ts.SimState) -> None:
    """Test calculation of scaling metrics for a non-periodic state."""
    n_atoms_metric = calculate_memory_scalers(benzene_sim_state, "n_atoms")
    assert n_atoms_metric == [benzene_sim_state.n_atoms]

    n_atoms_x_density_metric = calculate_memory_scalers(
        benzene_sim_state, "n_atoms_x_density"
    )
    assert n_atoms_x_density_metric[0] > 0
    bbox = (
        benzene_sim_state.positions.max(dim=0).values
        - benzene_sim_state.positions.min(dim=0).values
    ).clone()
    pbc_tensor = benzene_sim_state.pbc.reshape(-1)
    for idx, p in enumerate(pbc_tensor):
        if not p:
            bbox[idx] += 2.0
    assert pytest.approx(n_atoms_x_density_metric[0], rel=1e-5) == (
        benzene_sim_state.n_atoms**2 / (bbox.prod().item() / 1000)
    )


def test_calculate_scaling_metric_mixed_pbc_uses_per_system_path(
    si_double_sim_state: ts.SimState,
) -> None:
    """Mixed PBC in list form should not use vectorized periodic volume path."""
    mixed_pbc_state = ts.SimState.from_state(si_double_sim_state, pbc=[True, False, True])
    metric_values = calculate_memory_scalers(mixed_pbc_state, "n_atoms_x_density")
    expected_values: list[float] = []
    for split_state in mixed_pbc_state.split():
        bbox = (
            split_state.positions.max(dim=0).values
            - split_state.positions.min(dim=0).values
        ).clone()
        split_state_pbc = split_state.pbc.reshape(-1).tolist()
        for axis_idx, is_periodic in enumerate(split_state_pbc):
            if not is_periodic:
                bbox[axis_idx] += 2.0
        volume = bbox.prod() / 1000
        expected_values.append(
            split_state.n_atoms * (split_state.n_atoms / volume.item())
        )
    assert metric_values == pytest.approx(expected_values, rel=1e-5)


def test_calculate_scaling_metric_mixed_pbc_batch(
    si_sim_state: ts.SimState, benzene_sim_state: ts.SimState
) -> None:
    """Full-pbc, partial-pbc, and molecule systems each use the right volume."""
    partial = ts.SimState.from_state(si_sim_state, pbc=[True, False, True])
    state = ts.concatenate_states([si_sim_state, partial, benzene_sim_state])

    metric_values = calculate_memory_scalers(state, "n_atoms_x_density")
    expected_values: list[float] = []
    for split_state in state.split():
        if split_state.pbc.all():
            volume = torch.abs(torch.linalg.det(split_state.cell[0])) / 1000
        else:
            bbox = (
                split_state.positions.max(dim=0).values
                - split_state.positions.min(dim=0).values
            ).clone()
            for axis_idx, is_periodic in enumerate(split_state.pbc.reshape(-1).tolist()):
                if not is_periodic:
                    bbox[axis_idx] += 2.0
            volume = bbox.prod() / 1000
        expected_values.append(
            split_state.n_atoms * (split_state.n_atoms / volume.item())
        )
    assert metric_values == pytest.approx(expected_values, rel=1e-5)


def test_n_edges_scalers_periodic(si_sim_state: ts.SimState) -> None:
    """n_edges scalers for a single periodic system have correct shape and type."""
    result = _n_edges_scalers(si_sim_state, cutoff=5.0)
    assert isinstance(result, list)
    assert len(result) == si_sim_state.n_systems
    assert all(isinstance(v, float) for v in result)
    assert all(v >= 0 for v in result)

    # hcp has a non-symmetric cell, so mixing up row and column cells changes the count
    hcp = bulk("Mg", "hcp", a=3.2, c=5.2).repeat((3, 3, 2))
    hcp_state = ts.io.atoms_to_state(hcp, device=DEVICE, dtype=DTYPE)
    assert _n_edges_scalers(hcp_state, cutoff=5.0) == [
        float(len(neighbor_list("i", hcp, 5.0)))
    ]


def test_n_edges_scalers_non_periodic(benzene_sim_state: ts.SimState) -> None:
    """n_edges scalers for a non-periodic (molecular) system have correct shape/type."""
    result = _n_edges_scalers(benzene_sim_state, cutoff=5.0)
    assert isinstance(result, list)
    assert len(result) == benzene_sim_state.n_systems
    assert all(isinstance(v, float) for v in result)
    assert all(v >= 0 for v in result)


def test_n_edges_scalers_batched(ar_double_sim_state: ts.SimState) -> None:
    """n_edges scalers for a batched state return one value per system."""
    result = _n_edges_scalers(ar_double_sim_state, cutoff=5.0)
    assert isinstance(result, list)
    assert len(result) == ar_double_sim_state.n_systems
    assert all(isinstance(v, float) for v in result)
    assert all(v >= 0 for v in result)


@pytest.fixture
def mixed_many_sim_state(
    ar_supercell_sim_state: ts.SimState, si_sim_state: ts.SimState
) -> ts.SimState:
    """Batched state of alternating large and small periodic systems."""
    return ts.concatenate_states(
        [ar_supercell_sim_state, si_sim_state, si_sim_state, ar_supercell_sim_state],
        device=si_sim_state.device,
    )


@pytest.mark.parametrize("max_atoms_per_chunk", [1, 16, 40, 10_000])
def test_n_edges_scalers_chunked_matches_single_pass(
    mixed_many_sim_state: ts.SimState, max_atoms_per_chunk: int
) -> None:
    """Splitting the neighbor-list pass leaves every per-system edge count unchanged."""
    state = mixed_many_sim_state
    single = _n_edges_scalers(state, cutoff=5.0, max_atoms_per_chunk=state.n_atoms)
    chunked = _n_edges_scalers(state, cutoff=5.0, max_atoms_per_chunk=max_atoms_per_chunk)
    assert chunked == single


@pytest.mark.parametrize("max_atoms_per_chunk", [1, 16, 40, 10_000])
def test_n_edges_scalers_chunk_bounds(
    mixed_many_sim_state: ts.SimState,
    max_atoms_per_chunk: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each pass holds whole systems and exceeds the bound only for a lone system."""
    passes: list[tuple[int, int]] = []
    real_nl = ts.autobatching.torchsim_nl

    def recording_nl(**kwargs: Any) -> Any:
        passes.append((int(kwargs["system_idx"].max()) + 1, kwargs["positions"].shape[0]))
        return real_nl(**kwargs)

    monkeypatch.setattr(ts.autobatching, "torchsim_nl", recording_nl)
    state = mixed_many_sim_state
    _n_edges_scalers(state, cutoff=5.0, max_atoms_per_chunk=max_atoms_per_chunk)

    assert sum(n_sys for n_sys, _ in passes) == state.n_systems
    assert sum(n_at for _, n_at in passes) == state.n_atoms
    assert all(n_at <= max_atoms_per_chunk or n_sys == 1 for n_sys, n_at in passes)


@pytest.mark.parametrize("items", [[], {}])
def test_to_constant_volume_bins_empty_input(
    items: list[Any] | dict[int, float],
) -> None:
    """to_constant_volume_bins returns empty bins for empty list/dict input."""
    # Dict input is part of the public API and used by BinningAutoBatcher.
    bins = to_constant_volume_bins(items, max_volume=1.0)
    assert bins == []


def test_split_state(si_double_sim_state: ts.SimState) -> None:
    """Test splitting a batched state into individual states."""
    split_states = si_double_sim_state.split()

    # Check we get the right number of states
    assert len(split_states) == 2

    # Check each state has the correct properties
    for split_state in split_states:
        assert split_state.n_systems == 1
        assert split_state.system_idx is not None
        assert torch.all(
            split_state.system_idx == 0
        )  # Each split state should have system indices reset to 0
        assert split_state.n_atoms == si_double_sim_state.n_atoms // 2
        assert split_state.positions.shape[0] == si_double_sim_state.n_atoms // 2
        assert split_state.cell.shape[0] == 1


def test_binning_auto_batcher(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test BinningAutoBatcher with different states."""
    # Create a list of states with different sizes
    states = [si_sim_state, fe_supercell_sim_state]

    # Initialize the batcher with a fixed max_metric to avoid GPU memory testing
    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=260.0,  # Set a small value to force multiple batches
    )
    batcher.load_states(states)

    # Check that the batcher correctly identified the metrics
    assert len(batcher.memory_scalers) == 2
    assert batcher.memory_scalers[0] == si_sim_state.n_atoms
    assert batcher.memory_scalers[1] == fe_supercell_sim_state.n_atoms

    # Get batches until None is returned
    batches = [batch for batch, _ in batcher]

    # Check we got the expected number of systems
    assert len(batches) == len(batcher.index_bins)

    # Test restore_original_order
    restored_states = batcher.restore_original_order(batches)
    assert len(restored_states) == len(states)

    # Check that the restored states match the original states in order
    assert restored_states[0].n_atoms == states[0].n_atoms
    assert restored_states[1].n_atoms == states[1].n_atoms

    # Check atomic numbers to verify the correct order
    assert torch.all(restored_states[0].atomic_numbers == states[0].atomic_numbers)
    assert torch.all(restored_states[1].atomic_numbers == states[1].atomic_numbers)


def test_binning_auto_batcher_n_edges(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test BinningAutoBatcher with n_edges memory metric."""
    states = [si_sim_state, fe_supercell_sim_state]
    cutoff = 5.0

    # Pre-compute scalers to set a meaningful max_memory_scaler
    scalers = [_n_edges_scalers(s, cutoff)[0] for s in states]

    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_edges",
        cutoff=cutoff,
        max_memory_scaler=sum(scalers) + 1,
    )
    batcher.load_states(states)

    assert len(batcher.memory_scalers) == len(states)
    assert all(isinstance(v, float) for v in batcher.memory_scalers)
    assert batcher.memory_scalers == scalers

    batches = [batch for batch, _ in batcher]
    restored_states = batcher.restore_original_order(batches)

    assert len(restored_states) == len(states)
    assert torch.all(restored_states[0].atomic_numbers == states[0].atomic_numbers)
    assert torch.all(restored_states[1].atomic_numbers == states[1].atomic_numbers)


def test_binning_auto_batcher_auto_metric(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test BinningAutoBatcher with different states."""
    # monkeypatch determine max memory scaler
    monkeypatch.setattr(
        "torch_sim.autobatching.determine_max_batch_size",
        lambda *args, **kwargs: 50,  # noqa: ARG005
    )

    # Create a list of states with different sizes
    states = [si_sim_state, fe_supercell_sim_state]

    # Initialize the batcher with a fixed max_metric to avoid GPU memory testing
    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
    )
    batcher.load_states(states)

    # Check that the batcher correctly identified the metrics
    assert len(batcher.memory_scalers) == 2
    assert batcher.memory_scalers[0] == si_sim_state.n_atoms
    assert batcher.memory_scalers[1] == fe_supercell_sim_state.n_atoms

    # Get batches until None is returned
    batches = [batch for batch, _ in batcher]

    # Check we got the expected number of batches
    assert len(batches) == len(batcher.index_bins)

    # Test restore_original_order
    restored_states = batcher.restore_original_order(batches)
    assert len(restored_states) == len(states)

    # Check that the restored states match the original states in order
    assert restored_states[0].n_atoms == states[0].n_atoms
    assert restored_states[1].n_atoms == states[1].n_atoms

    # Check atomic numbers to verify the correct order
    assert torch.all(restored_states[0].atomic_numbers == states[0].atomic_numbers)
    assert torch.all(restored_states[1].atomic_numbers == states[1].atomic_numbers)


def test_binning_auto_batcher_with_indices(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test BinningAutoBatcher with indices tracking."""
    states = [si_sim_state, fe_supercell_sim_state]

    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=260.0,
    )
    batcher.load_states(states)

    # Get batches and track indices manually
    batches_with_indices = []
    for batch, indices in batcher:
        batches_with_indices.append((batch, indices))

    # Check we got the expected number of batches
    assert len(batches_with_indices) == len(batcher.index_bins)

    # Check that the indices match the expected bin indices
    for idx, (_, indices) in enumerate(batches_with_indices):
        assert indices == batcher.index_bins[idx]


def test_binning_auto_batcher_restore_order_with_split_states(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test BinningAutoBatcher's restore_original_order method with split states."""
    # Create a list of states with different sizes
    states = [si_sim_state, fe_supercell_sim_state]

    # Initialize the batcher with a fixed max_metric to avoid GPU memory testing
    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=260.0,  # Set a small value to force multiple batches
    )
    batcher.load_states(states)

    # loop through all batches to test we're restore order correctly
    batches = []
    for batch, _indices in batcher:
        batches.append(batch)

    # Test restore_original_order with split states
    # This tests the chain.from_iterable functionality
    restored_states = batcher.restore_original_order(batches)

    # Check we got the right number of states back
    assert len(restored_states) == len(states)

    # Check that the restored states match the original states in order
    assert restored_states[0].n_atoms == states[0].n_atoms
    assert restored_states[1].n_atoms == states[1].n_atoms

    # Check atomic numbers to verify the correct order
    assert torch.all(restored_states[0].atomic_numbers == states[0].atomic_numbers)
    assert torch.all(restored_states[1].atomic_numbers == states[1].atomic_numbers)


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
    """Batches hold their bin's groups in bin order, as on main, and restore."""
    grouped = ts.concatenate_states([si_sim_state, si_sim_state, fe_supercell_sim_state])
    if group_idx is not None:
        grouped.group_idx = torch.tensor(group_idx, device=grouped.device)
    batcher = BinningAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=float(grouped.n_atoms),
    )
    batcher.load_states(grouped)
    # bins list their largest group first, so here the iron group leads
    expected_bin = [1, 0] if group_idx else [2, 0, 1]
    assert batcher.index_bins == [expected_bin]

    [(batch, system_indices)] = list(batcher)
    assert system_indices == [2, 0, 1]
    assert torch.equal(batch.positions, grouped[system_indices].positions)
    assert batch.n_groups == len(expected_bin)
    restored = ts.concatenate_states(batcher.restore_original_order([batch]))
    assert torch.equal(restored.positions, grouped.positions)
    assert torch.equal(restored.group_idx, grouped.group_idx)
    too_small = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=1.0
    )
    with pytest.raises(ValueError, match=f"optimizer group with index {expected_bin[0]}"):
        too_small.load_states(grouped)


def test_in_flight_auto_batcher_restore_order_with_grouped_state(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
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


def test_in_flight_max_metric_too_small(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test InFlightAutoBatcher with different states."""
    # Create a list of states
    states = [si_sim_state, fe_supercell_sim_state]

    # Initialize the batcher with a fixed max_metric
    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=1.0,  # Set a small value to force multiple batches
    )
    # Get the first batch
    with pytest.raises(ValueError, match="is greater than max_metric"):
        batcher.load_states(states)


def test_in_flight_auto_batcher(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test InFlightAutoBatcher with different states."""
    # Create a list of states
    states = [si_sim_state, fe_supercell_sim_state]

    # Initialize the batcher with a fixed max_metric
    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=260,  # Set a small value to force multiple batches
    )
    batcher.load_states(states)

    # Get the first batch
    first_batch, [] = batcher.next_batch(states, None)
    assert isinstance(first_batch, ts.SimState)

    # Create a convergence tensor where the first state has converged
    convergence = torch.tensor([True])

    # Get the next batch
    next_batch, popped_batch = batcher.next_batch(first_batch, convergence)
    assert isinstance(next_batch, ts.SimState)
    assert isinstance(popped_batch, list)
    assert isinstance(popped_batch[0], ts.SimState)

    # Check that the converged state was removed
    assert len(batcher.current_scalers) == 1
    assert len(batcher.current_idx) == 1
    assert len(batcher.completed_idx_og_order) == 1

    # Create a convergence tensor where the remaining state has converged
    convergence = torch.tensor([True])

    # Get the next batch, which should be None since all states have converged
    final_batch, popped_batch = batcher.next_batch(next_batch, convergence)
    assert final_batch is None

    # Check that all states are marked as completed
    assert len(batcher.completed_idx_og_order) == 2


def test_determine_max_batch_size_fibonacci(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that determine_max_batch_size uses Fibonacci sequence correctly."""

    # Mock measure_model_memory_forward to avoid actual GPU memory testing
    def mock_measure(*_args: Any, **_kwargs: Any) -> float:
        return 0.1  # Return a small constant memory usage

    monkeypatch.setattr(
        "torch_sim.autobatching.measure_model_memory_forward", mock_measure
    )

    # Test with a small max_atoms value to limit the sequence
    max_size = determine_max_batch_size(si_sim_state, lj_model, max_atoms=16)
    # The Fibonacci sequence up to 10 is [1, 2, 3, 5, 8, 13]
    # Since we're not triggering OOM errors with our mock, it should return the
    # largest value that fits within max_atoms (simstate has 8 atoms, so 2 batches)
    assert max_size == 2


def test_detach_state_graph_drops_grad_but_keeps_values(
    si_sim_state: ts.SimState,
) -> None:
    """`detach_state_graph` strips grad graphs (the UMA leak) but preserves data.

    Models such as UMA return a graph-carrying ``energy`` (``requires_grad=True``)
    while their forces are detached; accumulating those graph-carrying states for
    the whole run is the memory leak. The helper must detach grad-carrying tensors
    in place, leave non-grad tensors untouched, and not change any values.
    """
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
    """OOM is detected for both PyTorch and Warp-style allocator messages.

    Regression test: the default ``oom_error_message`` must cover the Warp
    allocator wording, and a non-matching first entry in the message list must
    not short-circuit the check before later entries are compared.
    """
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("probe_ooms", [True, False])
def test_determine_max_batch_size_releases_cached_memory(
    *,
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    probe_ooms: bool,
) -> None:
    """The probe must hand the device back on every exit path.

    Regression test: probing deliberately grows batches until the GPU runs out
    of memory. If PyTorch's caching allocator keeps holding that memory after
    the probe returns, a separate allocator - such as the Warp/cudaMallocAsync
    pool behind the alchemiops neighbor lists - can fail to allocate even a few
    bytes on the very next call.
    """

    n_calls = 0

    def mock_measure(*_args: Any, **_kwargs: Any) -> float:
        nonlocal n_calls
        n_calls += 1
        # Reserve a chunk and release it, so it lands in PyTorch's cache the
        # way a real probe's activations do.
        buffer = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")
        del buffer
        # A single system must fit, so the OOM comes from the second probe on
        if probe_ooms and n_calls > 1:
            raise RuntimeError("CUDA out of memory")
        return 0.1

    monkeypatch.setattr(
        "torch_sim.autobatching.measure_model_memory_forward", mock_measure
    )

    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_reserved()

    determine_max_batch_size(si_sim_state, lj_model, max_atoms=10_000)

    assert torch.cuda.memory_reserved() <= baseline


def test_determine_max_batch_size_reraises_non_oom_error(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A genuine (non-OOM) error is still propagated, not swallowed."""

    def mock_measure(*_args: Any, **_kwargs: Any) -> float:
        raise RuntimeError("shape mismatch in einsum")

    monkeypatch.setattr(
        "torch_sim.autobatching.measure_model_memory_forward", mock_measure
    )

    with pytest.raises(RuntimeError, match="shape mismatch"):
        determine_max_batch_size(si_sim_state, lj_model, max_atoms=10_000)


@pytest.mark.parametrize("scale_factor", [1.1, 1.4])
def test_determine_max_batch_size_small_scale_factor_no_infinite_loop(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
    scale_factor: float,
) -> None:
    """Test determine_max_batch_size doesn't infinite loop with small scale factors."""
    monkeypatch.setattr(
        "torch_sim.autobatching.measure_model_memory_forward", lambda *_: 0.1
    )

    max_size = determine_max_batch_size(
        si_sim_state, lj_model, max_atoms=20, scale_factor=scale_factor
    )
    assert 0 < max_size <= 20

    # Verify sequence is strictly increasing (prevents infinite loop)
    sizes = [1]
    while (
        next_size := max(round(sizes[-1] * scale_factor), sizes[-1] + 1)
    ) * si_sim_state.n_atoms <= 20:
        sizes.append(next_size)

    assert all(sizes[idx] > sizes[idx - 1] for idx in range(1, len(sizes)))
    assert max_size == sizes[-1]


def test_in_flight_auto_batcher_restore_order(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test InFlightAutoBatcher's restore_original_order method."""
    states = [si_sim_state, fe_supercell_sim_state]

    batcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=260.0
    )
    batcher.load_states(states)

    # Get the first batch
    first_batch, [] = batcher.next_batch(states, None)

    # Simulate convergence of all states
    completed_states_list = []
    convergence = torch.tensor([True])
    next_batch, completed_states = batcher.next_batch(first_batch, convergence)
    completed_states_list.extend(completed_states)

    # sample batch a second time
    # sample batch a second time
    next_batch, completed_states = batcher.next_batch(next_batch, convergence)
    completed_states_list.extend(completed_states)

    # Test restore_original_order
    restored_states = batcher.restore_original_order(completed_states_list)
    assert len(restored_states) == 2

    # Check that the restored states match the original states in order
    assert restored_states[0].n_atoms == states[0].n_atoms
    assert restored_states[1].n_atoms == states[1].n_atoms

    # Check atomic numbers to verify the correct order
    assert torch.all(restored_states[0].atomic_numbers == states[0].atomic_numbers)
    assert torch.all(restored_states[1].atomic_numbers == states[1].atomic_numbers)

    # # Test error when number of states doesn't match
    # with pytest.raises(
    #     ValueError, match="Number of completed states .* does not match"
    # ):
    #     batcher.restore_original_order([si_sim_state])


@pytest.mark.parametrize(
    "num_steps_per_batch",
    [
        5,  # At 5 steps, not every state will converge before the next batch.
        # This tests the merging of partially converged states with new states
        # which has been a bug in the past.
        10,  # At 10 steps, all states will converge before the next batch
    ],
)
def test_in_flight_with_fire(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    num_steps_per_batch: int,
) -> None:
    si_fire_state = ts.fire_init(si_sim_state, lj_model, cell_filter=ts.CellFilter.unit)
    fe_fire_state = ts.fire_init(
        fe_supercell_sim_state, lj_model, cell_filter=ts.CellFilter.unit
    )

    fire_states = [si_fire_state, fe_fire_state] * 5
    fire_states = [state.clone() for state in fire_states]
    for state in fire_states:
        state.positions += torch.randn_like(state.positions) * 0.01

    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        # max_metric=400_000,
        max_memory_scaler=600,
    )
    batcher.load_states(fire_states)

    def convergence_fn(state: ts.FireState) -> torch.Tensor:
        assert state.system_idx is not None
        system_wise_max_force = torch.zeros(
            state.n_systems, device=state.device, dtype=torch.float64
        )
        max_forces = state.forces.norm(dim=1)
        system_wise_max_force = system_wise_max_force.scatter_reduce(
            dim=0, index=state.system_idx, src=max_forces, reduce="amax"
        )
        return system_wise_max_force < 5e-1

    all_completed_states, convergence_tensor = [], None
    while True:
        state, completed_states = batcher.next_batch(state, convergence_tensor)

        all_completed_states.extend(completed_states)
        if state is None:
            break

        for _ in range(num_steps_per_batch):
            state = ts.fire_step(state=state, model=lj_model)
        convergence_tensor = convergence_fn(state)

    assert len(all_completed_states) == len(fire_states)


def test_binning_auto_batcher_with_fire(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    si_fire_state = ts.fire_init(si_sim_state, lj_model, cell_filter=ts.CellFilter.unit)
    fe_fire_state = ts.fire_init(
        fe_supercell_sim_state, lj_model, cell_filter=ts.CellFilter.unit
    )

    fire_states = [si_fire_state, fe_fire_state] * 5
    fire_states = [state.clone() for state in fire_states]
    for state in fire_states:
        state.positions += torch.randn_like(state.positions) * 0.01

    batch_lengths = [state.n_atoms for state in fire_states]
    optimal_batches = to_constant_volume_bins(batch_lengths, 400)
    optimal_n_systems = len(optimal_batches)

    batcher = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=400
    )
    batcher.load_states(fire_states)

    finished_states = []
    n_systems = 0
    for batch, _ in batcher:
        n_systems += 1
        for _ in range(5):
            batch = ts.fire_step(state=batch, model=lj_model)

        finished_states.extend(batch.split())

    restored_states = batcher.restore_original_order(finished_states)
    assert len(restored_states) == len(fire_states)
    for restored, original in zip(restored_states, fire_states, strict=True):
        assert torch.all(restored.atomic_numbers == original.atomic_numbers)
    # analytically determined to be optimal
    assert n_systems == optimal_n_systems


def test_in_flight_max_iterations(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test InFlightAutoBatcher with max_iterations limit."""
    # Create states that won't naturally converge
    states = [si_sim_state.clone(), fe_supercell_sim_state.clone()]

    # Set max_iterations to a small value to ensure quick termination
    max_iterations = 3
    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=800.0,
        max_iterations=max_iterations,
    )
    batcher.load_states(states)

    # Get the first batch
    state, [] = batcher.next_batch(None, None)
    assert state is not None

    # flags are rejected unless boolean: ~1 == -2 would never complete a group
    for dtype in (torch.long, torch.float32):
        with pytest.raises(TypeError, match=f"must be boolean, got {dtype}"):
            batcher.next_batch(state, torch.zeros(state.n_systems, dtype=dtype))

    # Create a convergence tensor that never converges
    convergence_tensor = torch.zeros(state.n_systems, dtype=torch.bool)

    all_completed_states = []
    iteration_count = 0

    # Process batches until complete
    while state is not None:
        iteration_count += 1
        state, completed_states = batcher.next_batch(state, convergence_tensor)
        all_completed_states.extend(completed_states)
        # retiring groups at max_iterations leaves the caller's flags as they are
        assert not convergence_tensor.any()

        # Update convergence tensor for next iteration (still all False)
        if state is not None:
            convergence_tensor = torch.zeros(state.n_systems, dtype=torch.bool)

        if iteration_count > max_iterations + 4:
            raise ValueError("Should have terminated by now")

    # Verify all states were processed
    assert len(all_completed_states) == len(states)

    # Verify we didn't exceed max_iterations + 1 iterations (first call doesn't count)
    assert iteration_count == 3

    # Verify iteration_count tracking
    for idx in range(len(states)):
        assert batcher.iteration_count[idx] == max_iterations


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
    however the batch fills and drains."""
    group_sizes = [3, 1, 1, 1, 4, 2]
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
        if item_idx in (0, 3, 4):  # one group of all systems, else one per system
            item.group_idx = torch.zeros(n_systems, dtype=torch.long, device=DEVICE)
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


@pytest.mark.parametrize(
    "num_steps_per_batch",
    [
        5,  # At 5 steps, not every state will converge before the next batch.
        10,  # At 10 steps, all states will converge before the next batch
    ],
)
def test_in_flight_with_bfgs(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    num_steps_per_batch: int,
) -> None:
    """Test InFlightAutoBatcher with BFGS optimizer."""
    si_bfgs_state = ts.bfgs_init(si_sim_state, lj_model, cell_filter=ts.CellFilter.unit)
    fe_bfgs_state = ts.bfgs_init(
        fe_supercell_sim_state, lj_model, cell_filter=ts.CellFilter.unit
    )

    bfgs_states = [si_bfgs_state, fe_bfgs_state] * 5
    bfgs_states = [state.clone() for state in bfgs_states]
    for state in bfgs_states:
        state.positions += torch.randn_like(state.positions) * 0.01

    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=6000,
    )
    batcher.load_states(bfgs_states)

    def convergence_fn(state: ts.BFGSState) -> torch.Tensor:
        assert state.system_idx is not None
        system_wise_max_force = torch.zeros(
            state.n_systems, device=state.device, dtype=torch.float64
        )
        max_forces = state.forces.norm(dim=1)
        system_wise_max_force = system_wise_max_force.scatter_reduce(
            dim=0, index=state.system_idx, src=max_forces, reduce="amax"
        )
        return system_wise_max_force < 5e-1

    all_completed_states, convergence_tensor = [], None
    while True:
        state, completed_states = batcher.next_batch(state, convergence_tensor)

        all_completed_states.extend(completed_states)
        if state is None:
            break

        for _ in range(num_steps_per_batch):
            state = ts.bfgs_step(state=state, model=lj_model)
        convergence_tensor = convergence_fn(state)

    assert len(all_completed_states) == len(bfgs_states)


def test_binning_auto_batcher_with_bfgs(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test BinningAutoBatcher with BFGS optimizer."""
    si_bfgs_state = ts.bfgs_init(si_sim_state, lj_model, cell_filter=ts.CellFilter.unit)
    fe_bfgs_state = ts.bfgs_init(
        fe_supercell_sim_state, lj_model, cell_filter=ts.CellFilter.unit
    )

    bfgs_states = [si_bfgs_state, fe_bfgs_state] * 5
    bfgs_states = [state.clone() for state in bfgs_states]
    for state in bfgs_states:
        state.positions += torch.randn_like(state.positions) * 0.01

    batcher = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=6000
    )
    batcher.load_states(bfgs_states)

    all_finished_states: list[ts.SimState] = []
    total_batches = 0
    for batch, _ in batcher:
        total_batches += 1  # noqa: SIM113
        for _ in range(5):
            batch = ts.bfgs_step(state=batch, model=lj_model)
        all_finished_states.extend(batch.split())

    assert len(all_finished_states) == len(bfgs_states)


@pytest.mark.parametrize(
    "num_steps_per_batch",
    [
        5,  # At 5 steps, not every state will converge before the next batch.
        10,  # At 10 steps, all states will converge before the next batch
    ],
)
def test_in_flight_with_lbfgs(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    num_steps_per_batch: int,
) -> None:
    """Test InFlightAutoBatcher with L-BFGS optimizer."""
    si_lbfgs_state = ts.lbfgs_init(si_sim_state, lj_model, cell_filter=ts.CellFilter.unit)
    fe_lbfgs_state = ts.lbfgs_init(
        fe_supercell_sim_state, lj_model, cell_filter=ts.CellFilter.unit
    )

    lbfgs_states = [si_lbfgs_state, fe_lbfgs_state] * 5
    lbfgs_states = [state.clone() for state in lbfgs_states]
    for state in lbfgs_states:
        state.positions += torch.randn_like(state.positions) * 0.01

    batcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_atoms",
        max_memory_scaler=6000,
    )
    batcher.load_states(lbfgs_states)

    def convergence_fn(state: ts.LBFGSState) -> torch.Tensor:
        assert state.system_idx is not None
        system_wise_max_force = torch.zeros(
            state.n_systems, device=state.device, dtype=torch.float64
        )
        max_forces = state.forces.norm(dim=1)
        system_wise_max_force = system_wise_max_force.scatter_reduce(
            dim=0, index=state.system_idx, src=max_forces, reduce="amax"
        )
        return system_wise_max_force < 5e-1

    all_completed_states, convergence_tensor = [], None
    while True:
        state, completed_states = batcher.next_batch(state, convergence_tensor)

        all_completed_states.extend(completed_states)
        if state is None:
            break

        for _ in range(num_steps_per_batch):
            state = ts.lbfgs_step(state=state, model=lj_model)
        convergence_tensor = convergence_fn(state)

    assert len(all_completed_states) == len(lbfgs_states)


def test_binning_auto_batcher_with_lbfgs(
    si_sim_state: ts.SimState,
    fe_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Test BinningAutoBatcher with L-BFGS optimizer."""
    si_lbfgs_state = ts.lbfgs_init(si_sim_state, lj_model, cell_filter=ts.CellFilter.unit)
    fe_lbfgs_state = ts.lbfgs_init(
        fe_supercell_sim_state, lj_model, cell_filter=ts.CellFilter.unit
    )

    lbfgs_states = [si_lbfgs_state, fe_lbfgs_state] * 5
    lbfgs_states = [state.clone() for state in lbfgs_states]
    for state in lbfgs_states:
        state.positions += torch.randn_like(state.positions) * 0.01

    batcher = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_scaler=6000
    )
    batcher.load_states(lbfgs_states)

    all_finished_states: list[ts.SimState] = []
    total_batches = 0
    for batch, _ in batcher:
        total_batches += 1  # noqa: SIM113
        for _ in range(5):
            batch = ts.lbfgs_step(state=batch, model=lj_model)
        all_finished_states.extend(batch.split())

    assert len(all_finished_states) == len(lbfgs_states)


def test_in_flight_auto_batcher_streams_iterator_lazily(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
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

    finished: list[ts.SimState] = []
    batch, _ = batcher.next_batch(None, None)
    while batch is not None:
        assert (batch.n_systems, batch.n_groups) == (4, 2)
        converged = torch.ones(batch.n_systems, dtype=torch.bool, device=batch.device)
        batch, just_finished = batcher.next_batch(batch, converged)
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
    assert len(seen_states) == 2
    assert seen_states[0].n_systems == 2
    assert seen_states[0].n_groups == 1
    assert seen_states[0].n_atoms == 2 * si_sim_state.n_atoms
    assert seen_states[1].n_systems == 2
    assert seen_states[1].n_groups == 1
    assert seen_states[1].n_atoms == 2 * fe_supercell_sim_state.n_atoms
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
    batcher = InFlightAutoBatcher(model=lj_model, memory_scales_with="n_atoms")

    batcher.load_states(make_states([si_sim_state, fe_supercell_sim_state]))

    assert probed_n_atoms == expected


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
        autobatcher=True,
    )

    assert probed_n_atoms == expected


def test_optimize_estimates_the_init_with_the_settings_of_the_autobatcher(
    ar_supercell_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limit estimated for the init uses the autobatcher's cutoff and growth."""
    scale_factors: list[float] = []

    def recording_probe(*_args: Any, scale_factor: float, **_kwargs: Any) -> int:
        scale_factors.append(scale_factor)
        return 200

    monkeypatch.setattr(ts.autobatching, "determine_max_batch_size", recording_probe)
    # First neighbors only (3.7 A), where the default of 6.0 also counts the second
    cutoff = 4.0
    autobatcher = InFlightAutoBatcher(
        model=lj_model,
        memory_scales_with="n_edges",
        cutoff=cutoff,
        memory_scaling_factor=2.0,
    )

    ts.optimize(
        system=ar_supercell_sim_state,
        model=lj_model,
        optimizer=ts.Optimizer.fire,
        max_steps=5,
        autobatcher=autobatcher,
    )

    metrics = calculate_memory_scalers(ar_supercell_sim_state, "n_edges", cutoff)
    assert autobatcher.max_memory_scaler == pytest.approx(200 * metrics[0])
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


def test_determine_max_batch_size_raises_when_one_system_does_not_fit(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clear error, instead of a batch size of 1 that does not fit either."""

    def mock_measure(*_args: Any, **_kwargs: Any) -> float:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(
        "torch_sim.autobatching.measure_model_memory_forward", mock_measure
    )

    with pytest.raises(RuntimeError, match="does not fit on the device"):
        determine_max_batch_size(si_sim_state, lj_model)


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
def test_binning_auto_batcher_load_states_does_not_pad_below_a_system(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """Only one copy fits: the padding must not bring the limit below a system."""
    batcher = BinningAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_padding=0.9
    )

    batcher.load_states(ts.concatenate_states([si_sim_state, si_sim_state]))

    assert batcher.max_memory_scaler == si_sim_state.n_atoms


@pytest.mark.usefixtures("one_system_fits")
@pytest.mark.parametrize("make_states", [list, ts.concatenate_states])
def test_in_flight_auto_batcher_load_states_does_not_pad_below_a_system(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
    make_states: Any,
) -> None:
    """The limit estimated over all the known states is not padded below a system."""
    batcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_padding=0.9
    )

    batcher.load_states(make_states([si_sim_state, si_sim_state]))

    assert batcher.max_memory_scaler == si_sim_state.n_atoms


@pytest.mark.usefixtures("one_system_fits")
def test_in_flight_auto_batcher_lazy_states_accept_a_first_state_that_fits_once(
    si_sim_state: ts.SimState,
    lj_model: LennardJonesModel,
) -> None:
    """With a lazy iterator, the bootstrap limit still holds the first state."""
    batcher = InFlightAutoBatcher(
        model=lj_model, memory_scales_with="n_atoms", max_memory_padding=0.9
    )

    batcher.load_states(iter([si_sim_state, si_sim_state]))
    first_batch, _ = batcher.next_batch(None, None)

    assert isinstance(first_batch, ts.SimState)
    assert first_batch.n_systems == 1
    assert batcher.max_memory_scaler == si_sim_state.n_atoms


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
