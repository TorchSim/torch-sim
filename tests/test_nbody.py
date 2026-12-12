"""Tests for n-body interaction index builders."""

from collections.abc import Callable

import pytest
import torch

from torch_sim.neighbors.nbody import (
    _inner_idx,
    build_mixed_triplets,
    build_quadruplets,
    build_triplets,
)


@pytest.mark.parametrize(
    ("idx", "dim_size", "expected"),
    [
        ([0, 0, 0, 1, 1, 2, 2, 2, 2], 3, [0, 1, 2, 0, 1, 0, 1, 2, 3]),
        ([0, 0, 0], 1, [0, 1, 2]),
        ([], 0, []),
        ([0, 0, 2, 2, 2], 3, [0, 1, 0, 1, 2]),  # gaps
    ],
)
def test_inner_idx(idx: list[int], dim_size: int, expected: list[int]) -> None:
    """_inner_idx enumerates entries within sorted contiguous segments."""
    result = _inner_idx(torch.tensor(idx, dtype=torch.long), dim_size=dim_size)
    torch.testing.assert_close(result, torch.tensor(expected, dtype=torch.long))


def test_build_triplets_empty() -> None:
    """A linear chain 0-1-2 has no atom with two incoming edges, so no triplets."""
    result = build_triplets(torch.tensor([[0, 1], [1, 2]]), n_atoms=3)
    for key in ("trip_in", "trip_out", "center_atom", "trip_out_agg"):
        assert len(result[key]) == 0, key


@pytest.mark.parametrize("n_edges", [2, 3, 4])
def test_build_triplets_star(n_edges: int) -> None:
    """A star of n edges into one atom gives all n*(n-1) ordered edge pairs."""
    center = n_edges
    edge_index = torch.stack([torch.arange(n_edges), torch.full((n_edges,), center)])
    result = build_triplets(edge_index, n_atoms=n_edges + 1)

    pairs = list(
        zip(result["trip_in"].tolist(), result["trip_out"].tolist(), strict=True)
    )
    expected = {(b, c) for b in range(n_edges) for c in range(n_edges) if b != c}
    assert len(pairs) == len(expected)  # no duplicates
    assert set(pairs) == expected
    assert (result["center_atom"] == center).all()
    # trip_out_agg enumerates the triplets sharing each trip_out edge as 0, 1, ...
    for out_edge in result["trip_out"].unique():
        aggs = result["trip_out_agg"][result["trip_out"] == out_edge].tolist()
        assert sorted(aggs) == list(range(len(aggs))), f"{out_edge=}"


def test_build_triplets_two_centers() -> None:
    """Two independent star centers (atoms 4 and 5) produce independent triplet sets."""
    edge_index = torch.tensor([[0, 1, 2, 3], [4, 4, 5, 5]])
    result = build_triplets(edge_index, n_atoms=6)

    assert len(result["trip_in"]) == 4
    pairs = set(zip(result["trip_in"].tolist(), result["trip_out"].tolist(), strict=True))
    assert pairs == {(0, 1), (1, 0), (2, 3), (3, 2)}
    for key in ("trip_in", "trip_out"):
        assert torch.equal(edge_index[1, result[key]], result["center_atom"]), key


@pytest.mark.parametrize(
    ("in_edges", "to_outedge", "expected"),
    [
        # out-edge targets 4, 5 are matched to in-edges e0, e1 -> 4 and e2 -> 5
        ([[0, 1, 3], [4, 4, 5]], False, {(0, 0), (1, 0), (2, 1)}),
        # both out-edges start at 2, all in-edges end at 2; src_in never equals tgt_out
        (
            [[0, 1, 3], [2, 2, 2]],
            True,
            {(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)},
        ),
    ],
    ids=["to_outedge_false", "to_outedge_true"],
)
def test_build_mixed_triplets_exact_values(
    in_edges: list[list[int]], *, to_outedge: bool, expected: set[tuple[int, int]]
) -> None:
    """Hand-verified (in-edge, out-edge) triplets for out-edges 2->4 and 2->5."""
    result = build_mixed_triplets(
        torch.tensor(in_edges),
        torch.tensor([[2, 2], [4, 5]]),
        n_atoms=6,
        to_outedge=to_outedge,
    )
    pairs = list(
        zip(result["trip_in"].tolist(), result["trip_out"].tolist(), strict=True)
    )
    assert len(pairs) == len(expected)
    assert set(pairs) == expected


def test_build_mixed_triplets_cell_offset_self_loop() -> None:
    """Self-loop distinguished only by cell offset is kept; same-cell is dropped."""
    # in-edges e0 = 1→2 at offset 0 and its image e1 at [1, 0, 0], out-edge f0 = 1→2
    edge_index_in = torch.tensor([[1, 1], [2, 2]])  # e0, e1
    edge_index_out = torch.tensor([[1], [2]])  # f0
    n_atoms = 3
    offsets_in = torch.tensor([[0, 0, 0], [1, 0, 0]], dtype=torch.float)
    offsets_out = torch.tensor([[0, 0, 0]], dtype=torch.float)

    result_no_off = build_mixed_triplets(
        edge_index_in, edge_index_out, n_atoms, to_outedge=False
    )
    # Without offsets: src_in=1, src_out=1 → both filtered (same source)
    assert len(result_no_off["trip_in"]) == 0

    result_with_off = build_mixed_triplets(
        edge_index_in,
        edge_index_out,
        n_atoms,
        to_outedge=False,
        cell_offsets_in=offsets_in,
        cell_offsets_out=offsets_out,
    )
    # e0 still filtered (same atom, cell_sum=[0,0,0]-[0,0,0]=[0,0,0])
    # e1 kept (same atom, but cell_sum=[0,0,0]-[1,0,0]=[-1,0,0] ≠ 0)
    assert len(result_with_off["trip_in"]) == 1
    assert result_with_off["trip_in"][0].item() == 1  # e1


def test_build_quadruplets_exact_torsion() -> None:
    """The torsion 0-1-2-3 around qint edge 1→2 gives exactly one quadruplet."""
    # Input triplets d→1: only e0 = 0→1 ends at 1. Output triplets c→2: e1 = 1→2 and
    # e5 = 3→2 end at 2, but e1 starts at b = 1 and is dropped. So d = 0, c = 3.
    main = torch.tensor([[0, 1, 2, 1, 2, 3], [1, 2, 3, 0, 1, 2]])  # e0..e5
    qint = torch.tensor([[1], [2]])
    n_atoms = 4
    main_cell = torch.zeros(6, 3)
    qint_cell = torch.zeros(1, 3)

    result = build_quadruplets(main, qint, n_atoms, main_cell, qint_cell)

    assert len(result["quad_c_to_a_edge"]) == 1
    # The single c→a edge is e5 (index 5), arriving at atom 2
    assert result["quad_c_to_a_edge"][0].item() == 5
    assert main[1, 5].item() == 2  # sanity: e5 targets atom 2
    # trip_in_to_quad[0] points into triplet_in["trip_in"]; d→b edge must target atom 1
    ti = build_mixed_triplets(
        main,
        qint,
        n_atoms,
        to_outedge=True,
        cell_offsets_in=main_cell,
        cell_offsets_out=qint_cell,
    )
    d_to_b = ti["trip_in"][int(result["quad_d_to_b_trip_idx"][0])]
    assert main[1, d_to_b].item() == 1


def test_build_quadruplets_multi_input_triplets() -> None:
    """Two input triplets sharing one qint edge both pair with its output triplet."""
    # main: e0=0→1, e1=2→1, e2=5→4, e3=1→4; qint: q0=1→4
    main = torch.tensor([[0, 2, 5, 1], [1, 1, 4, 4]])
    qint = torch.tensor([[1], [4]])
    n_atoms = 6
    main_cell = torch.zeros(4, 3)
    qint_cell = torch.zeros(1, 3)

    # Input triplets (d→b=1): e0,e1 arrive at 1; self-loop: src vs tgt(q0)=4 → 0,2≠4 ✓
    # Output triplets (c→4): e2(5→4),e3(1→4) arrive at 4.
    #   Self-loop: src_in[q0]=1 vs src_out: e3 src=1 → filtered; e2 src=5≠1 ✓.
    # Cross product: 2 input x 1 output = 2.
    # c≠d filter: c=src(e2)=5; d=src(e0)=0 → 5≠0 ✓; d=src(e1)=2 → 5≠2 ✓. All 2 survive.
    result = build_quadruplets(main, qint, n_atoms, main_cell, qint_cell)

    assert len(result["quad_c_to_a_edge"]) == 2
    assert (main[1][result["quad_c_to_a_edge"]] == 4).all()
    ti = build_mixed_triplets(
        main,
        qint,
        n_atoms,
        to_outedge=True,
        cell_offsets_in=main_cell,
        cell_offsets_out=qint_cell,
    )
    d_to_b = ti["trip_in"][result["quad_d_to_b_trip_idx"]]
    assert (main[1][d_to_b] == 1).all()


def test_build_quadruplets_two_internal_edges() -> None:
    """Each quadruplet pairs d→b and c→a edges around the same internal edge."""
    # q0 = 1→2 with d = 0, c = 5; q1 = 3→4 with d in {6, 8}, c = 7
    main = torch.tensor([[0, 5, 6, 7, 8], [1, 2, 3, 4, 3]])
    qint = torch.tensor([[1, 3], [2, 4]])
    result = build_quadruplets(main, qint, 9, torch.zeros(5, 3), torch.zeros(2, 3))
    d_to_b = result["d_to_b_edge"][result["quad_d_to_b_trip_idx"]]
    central = result["b_to_a_edge"][result["quad_d_to_b_trip_idx"]]
    quads = zip(
        d_to_b.tolist(),
        central.tolist(),
        result["quad_c_to_a_edge"].tolist(),
        strict=True,
    )
    # (d→b edge, internal edge, c→a edge)
    assert set(quads) == {(0, 0, 1), (2, 1, 3), (4, 1, 3)}


def test_build_quadruplets_empty() -> None:
    """Disconnected main and qint graphs produce zero quadruplets."""
    main_edge_index = torch.tensor([[0], [1]])
    internal_edge_index = torch.tensor([[2], [3]])
    n_atoms = 4
    result = build_quadruplets(
        main_edge_index,
        internal_edge_index,
        n_atoms,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
    )
    assert len(result["quad_c_to_a_edge"]) == 0
    assert len(result["quad_d_to_b_trip_idx"]) == 0
    assert len(result["quad_c_to_a_trip_idx"]) == 0


def test_build_quadruplets_cd_same_atom_different_cell() -> None:
    """c == d in another cell image is kept, c == d in the same image is dropped."""
    # main: e0 = 0→1, its image e1 = 0→1 at [1, 0, 0], e2 = 0→3; qint: q0 = 1→3.
    # c = d = 0 for both input triplets, but only e1 has a nonzero c-d cell offset.
    main = torch.tensor([[0, 0, 0], [1, 1, 3]])  # e0,e1,e2
    qint = torch.tensor([[1], [3]])
    n_atoms = 4
    main_cell = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.float)
    qint_cell = torch.zeros(1, 3)

    result = build_quadruplets(main, qint, n_atoms, main_cell, qint_cell)
    assert len(result["quad_c_to_a_edge"]) == 1


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_nbody_outputs_on_input_device(device: str) -> None:
    """build_triplets and build_quadruplets return tensors on the input device."""
    main_edge_index = torch.tensor([[0, 1, 1], [1, 2, 3]], device=device)
    internal_edge_index = torch.tensor([[1], [2]], device=device)
    triplets = build_triplets(main_edge_index, 4)
    quadruplets = build_quadruplets(
        main_edge_index,
        internal_edge_index,
        4,
        torch.zeros(3, 3, device=device),
        torch.zeros(1, 3, device=device),
    )
    for key, val in (triplets | quadruplets).items():
        assert val.device.type == torch.device(device).type, key


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (build_triplets, (torch.tensor([[1, 2, 3], [0, 0, 0]]), 4)),
        (
            build_mixed_triplets,
            (torch.tensor([[0, 1, 3], [4, 4, 5]]), torch.tensor([[2, 2], [4, 5]]), 6),
        ),
        (
            build_quadruplets,
            (
                torch.tensor([[0, 2, 1, 1], [1, 1, 3, 4]]),
                torch.tensor([[1], [3]]),
                5,
                torch.zeros(4, 3),
                torch.zeros(1, 3),
            ),
        ),
    ],
    ids=["triplets", "mixed_triplets", "quadruplets"],
)
def test_nbody_jit_script(
    fn: Callable[..., dict[str, torch.Tensor]], args: tuple
) -> None:
    """The n-body builders compile with torch.jit.script and match eager results."""
    result_compiled = torch.jit.script(fn)(*args)
    result_original = fn(*args)
    assert result_compiled.keys() == result_original.keys()
    for key, val in result_original.items():
        torch.testing.assert_close(result_compiled[key], val, msg=key)
