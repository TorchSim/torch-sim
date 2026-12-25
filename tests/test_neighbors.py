import importlib
import math
import re
from collections.abc import Callable
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, fcc111, graphene, molecule, nanotube
from ase.neighborlist import neighbor_list

from tests.conftest import DEVICE, DTYPE
from torch_sim import neighbors, transforms


def ase_to_torch_batch(
    atoms_list: list[Atoms], device: torch.device, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positions, row-vector cells (n_systems, 3, 3), pbc (n_systems, 3) and system_idx.

    Cells stay row vectors (not SimState's column vectors) since the neighbor list
    functions take row-vector cells.
    """
    pos = torch.cat([torch.from_numpy(atoms.get_positions()) for atoms in atoms_list])
    cell = torch.stack([torch.from_numpy(atoms.get_cell().array) for atoms in atoms_list])
    pbc = torch.stack([torch.from_numpy(atoms.get_pbc()) for atoms in atoms_list])
    n_atoms = torch.tensor([len(atoms) for atoms in atoms_list])
    system_idx = torch.repeat_interleave(torch.arange(len(atoms_list)), n_atoms)
    return (
        pos.to(dtype=dtype, device=device),
        cell.to(dtype=dtype, device=device),
        pbc.to(device=device),
        system_idx.to(device=device),
    )


def _make_triclinic_atoms() -> Atoms:
    """CaCrP2O7 (mvc-11955) triclinic structure.

    Adapted from https://github.com/felixmusil/torch_nl/blob/main/torch_nl/test_nl.py
    """
    return Atoms(
        positions=[
            [3.68954016, 5.03568186, 4.64369552],
            [5.12301681, 2.13482791, 2.66220405],
            [1.99411973, 0.94691001, 1.25068234],
            [6.81843724, 6.22359976, 6.05521724],
            [2.63005662, 4.16863452, 0.86090529],
            [6.18250036, 3.00187525, 6.44499428],
            [2.11497733, 1.98032773, 4.53610884],
            [6.69757964, 5.19018203, 2.76979073],
            [1.39215545, 2.94386142, 5.60917746],
            [7.42040152, 4.22664834, 1.69672212],
            [2.43224207, 5.4571615, 6.70305327],
            [6.3803149, 1.71334827, 0.6028463],
            [1.11265639, 1.50166318, 3.48760997],
            [7.69990058, 5.66884659, 3.8182896],
            [3.56971588, 5.20836551, 1.43673437],
            [5.2428411, 1.96214426, 5.8691652],
            [3.12282634, 2.72812741, 1.05450432],
            [5.68973063, 4.44238236, 6.25139525],
            [3.24868468, 2.83997522, 3.99842386],
            [5.56387229, 4.33053455, 3.30747571],
            [2.60835346, 0.74421609, 5.3236629],
            [6.20420351, 6.42629368, 1.98223667],
        ],
        cell=[
            [6.19330899, 0.0, 0.0],
            [2.4074486111396207, 6.149627748674982, 0.0],
            [0.2117993724186579, 1.0208820183960539, 7.305899571570074],
        ],
        numbers=[*[20] * 2, *[24] * 2, *[15] * 4, *[8] * 14],
        pbc=[True, True, True],
    )


def _make_very_skewed_atoms() -> Atoms:
    """Bi rhombohedral α=10° — extremely skewed, overflows nvalchemiops' default width."""
    return bulk("Bi", "rhombohedral", a=6, alpha=10)


@pytest.fixture
def periodic_atoms_unwrap_subset() -> list[Atoms]:
    """Fully periodic crystals used to test invariance under lattice translations."""
    return [
        bulk("Si", "diamond", a=6, cubic=True),
        bulk("Cu", "fcc", a=3.6),
        bulk("Si", "diamond", a=6),
        _make_triclinic_atoms(),
    ]


@pytest.fixture
def periodic_atoms_set() -> list[Atoms]:
    return [
        bulk("Si", "diamond", a=6, cubic=True),
        bulk("Si", "diamond", a=6),
        bulk("Cu", "fcc", a=3.6),
        bulk("Si", "bct", a=6, c=3),
        bulk("Ti", "hcp", a=2.94, c=4.64, orthorhombic=False),
        bulk("Bi", "rhombohedral", a=6, alpha=20),
        bulk("SiCu", "rocksalt", a=6),
        bulk("SiFCu", "fluorite", a=6),
        _make_triclinic_atoms(),
        _make_very_skewed_atoms(),
    ]


@pytest.fixture
def molecule_atoms_set() -> list:
    """Non-periodic molecules, each duplicated with a dummy cell set.

    A dummy cell arises e.g. from ase.Atoms.get_cell(complete=True).
    """
    molecules = [
        *map(molecule, ("CH3CH2NH2", "H2O", "methylenecyclopropane", "OCHCHO", "C3H9C")),
    ]
    dummy_cell_molecules = [atoms.copy() for atoms in molecules]
    for atoms in dummy_cell_molecules:
        atoms.set_cell([1.0, 1.0, 1.0])
    return molecules + dummy_cell_molecules


@pytest.fixture
def partial_pbc_atoms_set() -> list[Atoms]:
    """Slab structures to test partially periodic systems.

    To increase coverage, they include atoms drifted across the cell boundary
    along the non-periodic axis, and ASE's 2D and 1D builders, which leave the
    non-periodic cell vectors at zero.
    """
    cu111 = fcc111("Cu", size=(2, 2, 3), a=3.6, vacuum=10.0)
    cu111.translate([0.0, 0.0, -cu111.cell[2, 2] / 2])
    cu_slab = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    cu_slab.set_pbc([True, True, False])
    cu_slab.translate([0.0, 0.0, -3.6])
    return [cu111, cu_slab, graphene(), nanotube(3, 3)]


def _sorted_mic_distances(
    positions: torch.Tensor,
    row_vector_cell: torch.Tensor,
    mapping: torch.Tensor,
    mapping_system: torch.Tensor,
    shifts_idx: torch.Tensor,
) -> np.ndarray:
    cell_shifts = transforms.compute_cell_shifts(
        row_vector_cell, shifts_idx, mapping_system
    )
    d = transforms.compute_distances_with_cell_shifts(positions, mapping, cell_shifts)
    return np.sort(d.detach().cpu().numpy())


def _integer_lattice_shift_positions(
    positions: torch.Tensor,
    cell_batched: torch.Tensor,
    system_idx: torch.Tensor,
    integers: torch.Tensor,
) -> torch.Tensor:
    cell_per_atom = cell_batched[system_idx.to(cell_batched.device)]
    delta = (integers.to(cell_per_atom.dtype).unsqueeze(-1) * cell_per_atom).sum(dim=1)
    return positions + delta


def _all_nl_backends() -> list[Any]:
    """All NL backends as pytest.params with skipif marks for optional deps."""
    skip_vesin = pytest.mark.skipif(
        not neighbors.VESIN_AVAILABLE, reason="Vesin is not installed"
    )
    skip_vesin_ts = pytest.mark.skipif(
        not neighbors.VESIN_TORCHSCRIPT_AVAILABLE, reason="Vesin is not installed"
    )

    skip_alchemiops = pytest.mark.skipif(
        not neighbors.ALCHEMIOPS_AVAILABLE, reason="nvalchemiops is not installed"
    )
    return [
        pytest.param(neighbors.torch_nl_n2, id="torch_nl_n2"),
        pytest.param(neighbors.torch_nl_linked_cell, id="torch_nl_linked_cell"),
        pytest.param(neighbors.vesin_nl, id="vesin_nl", marks=skip_vesin),
        pytest.param(neighbors.vesin_nl_ts, id="vesin_nl_ts", marks=skip_vesin_ts),
        pytest.param(
            neighbors.alchemiops_nl_n2,
            id="alchemiops_nl_n2",
            marks=skip_alchemiops,
        ),
        pytest.param(
            neighbors.alchemiops_nl_cell_list,
            id="alchemiops_nl_cell_list",
            marks=skip_alchemiops,
        ),
    ]


@pytest.mark.parametrize("cutoff", [2.0, 5.0, 7.0])
@pytest.mark.parametrize("self_interaction", [True, False])
@pytest.mark.parametrize("shift_mode", ["uniform", "per_atom"])
@pytest.mark.parametrize("nl_implementation", _all_nl_backends())
def test_neighbor_list_invariant_under_lattice_image_shifts(
    *,
    cutoff: float,
    self_interaction: bool,
    shift_mode: str,
    nl_implementation: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    periodic_atoms_unwrap_subset: list[Atoms],
) -> None:
    """Same sorted MIC distances and pair count after lattice-image shifts (#423)."""
    atoms_list = periodic_atoms_unwrap_subset
    pos_wrapped, cell_b, pbc_b, batch = ase_to_torch_batch(
        atoms_list, device=DEVICE, dtype=DTYPE
    )
    n_sys = len(atoms_list)
    pbc_on_atom = pbc_b[batch]
    if shift_mode == "uniform":  # one integer triplet per system, a rigid image
        triplets = torch.tensor(
            [[2, -1, 1], [-3, 0, 2], [1, 1, -2], [2, 2, -3]],
            dtype=torch.long,
            device=DEVICE,
        )
        per_system = triplets[torch.arange(n_sys, device=DEVICE) % triplets.shape[0]]
        ints = per_system[batch] * pbc_on_atom.long()
    else:  # an independent triplet per atom, the same structure mod PBC
        ar = torch.arange(pos_wrapped.shape[0], device=DEVICE, dtype=torch.long)
        ints = torch.stack([(ar % 3) - 1, (ar % 5) - 2, (ar % 4) - 2], dim=1)
        ints = ints * pbc_on_atom.long()
    pos_shifted = _integer_lattice_shift_positions(pos_wrapped, cell_b, batch, ints)
    assert not torch.allclose(pos_shifted, pos_wrapped, rtol=0.0, atol=1e-12), (
        "expected non-trivial lattice shifts along periodic axes"
    )
    map_w, sys_w, sh_w = nl_implementation(
        pos_wrapped, cell_b, pbc_b, cutoff, batch, self_interaction=self_interaction
    )
    map_s, sys_s, sh_s = nl_implementation(
        pos_shifted, cell_b, pbc_b, cutoff, batch, self_interaction=self_interaction
    )
    d_w = _sorted_mic_distances(pos_wrapped, cell_b, map_w, sys_w, sh_w)
    d_s = _sorted_mic_distances(pos_shifted, cell_b, map_s, sys_s, sh_s)
    np.testing.assert_allclose(d_w, d_s, rtol=1e-5, atol=1e-5)
    assert map_w.shape[1] == map_s.shape[1]
    assert torch.equal(batch[map_w[0]], batch[map_w[1]])
    assert torch.equal(batch[map_s[0]], batch[map_s[1]])


@pytest.mark.parametrize("cutoff", [1, 3, 5, 7])
@pytest.mark.parametrize("nl_implementation", _all_nl_backends())
@pytest.mark.parametrize("self_interaction", [True, False])
def test_neighbor_list_implementations(
    *,
    nl_implementation: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    cutoff: float,
    self_interaction: bool,
    molecule_atoms_set: list[Atoms],
    periodic_atoms_set: list[Atoms],
    partial_pbc_atoms_set: list[Atoms],
) -> None:
    """Batched mixed periodic, slab and molecule neighbor lists match ASE distances."""
    atoms_list = molecule_atoms_set + periodic_atoms_set + partial_pbc_atoms_set
    pos, row_vector_cell, pbc, batch = ase_to_torch_batch(
        atoms_list, device=DEVICE, dtype=DTYPE
    )
    mapping, mapping_system, shifts_idx = nl_implementation(
        pos, row_vector_cell, pbc, cutoff, batch, self_interaction=self_interaction
    )
    dds = _sorted_mic_distances(pos, row_vector_cell, mapping, mapping_system, shifts_idx)
    dds_ref = np.sort(
        np.concatenate(
            [
                neighbor_list(
                    "d", atoms, cutoff, self_interaction=self_interaction, max_nbins=1e6
                )
                for atoms in atoms_list
            ]
        )
    )
    np.testing.assert_allclose(dds_ref, dds)
    assert mapping.shape[1] == len(dds_ref), (
        f"Pair count mismatch: got {mapping.shape[1]}, expected {len(dds_ref)}"
    )
    # the same (i, j, shift) pairs as ASE, not just the same distances
    offsets = np.cumsum([0, *map(len, atoms_list)])
    ref_pairs = set()
    for offset, atoms in zip(offsets, atoms_list, strict=False):
        idx_i, idx_j, shifts = neighbor_list(
            "ijS", atoms, cutoff, self_interaction=self_interaction, max_nbins=1e6
        )
        ref_pairs |= set(zip(idx_i + offset, idx_j + offset, *shifts.T, strict=True))
    assert (
        set(zip(*mapping.tolist(), *shifts_idx.T.long().tolist(), strict=True))
        == ref_pairs
    )
    if nl_implementation is neighbors.torch_nl_linked_cell:
        assert (mapping[0].diff() >= 0).all()  # documented: sorted by central atom
    # pairs stay within one system, which system_mapping reports
    assert torch.equal(batch[mapping[0]], batch[mapping[1]])
    assert torch.equal(batch[mapping[0]], mapping_system)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("self_interaction", [True, False])
@pytest.mark.parametrize("pbc_val", [True, False])
@pytest.mark.parametrize("nl_implementation", _all_nl_backends())
def test_nl_pbc_edge_cases(
    *,
    pbc_val: bool,
    self_interaction: bool,
    nl_implementation: Callable[..., Any],
    dtype: torch.dtype,
) -> None:
    """Backends find the one close pair with and without pbc and self pairs."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], device=DEVICE, dtype=dtype)
    cell = torch.eye(3, device=DEVICE, dtype=dtype).unsqueeze(0) * 2.0
    cutoff = 1.5
    pbc = torch.tensor([[pbc_val, pbc_val, pbc_val]], device=DEVICE)
    system_idx = torch.zeros(2, dtype=torch.long, device=DEVICE)

    mapping, sys_map, shifts = nl_implementation(
        positions=pos,
        cell=cell,
        pbc=pbc,
        cutoff=cutoff,
        system_idx=system_idx,
        self_interaction=self_interaction,
    )
    # the 0.87 A pair in both directions; periodic images are over 1.5 A away
    expected = [(0, 1), (1, 0)] + [(0, 0), (1, 1)] * self_interaction
    assert sorted(zip(*mapping.tolist(), strict=True)) == sorted(expected)
    assert sys_map.tolist() == [0] * len(expected)
    assert shifts.dtype == dtype
    assert not shifts.any()


@pytest.mark.parametrize(
    ("cell_shape", "pbc_shape", "match"),
    [
        ((2, 3, 3), (3,), r"pbc must have shape \(2, 3\)"),
        ((2, 3, 3), (6,), r"pbc must have shape \(2, 3\)"),
        ((2, 3, 3), (1, 3), r"pbc must have shape \(2, 3\)"),
        ((3, 3), (2, 3), r"cell must have shape \(2, 3, 3\)"),
        ((6, 3), (2, 3), r"cell must have shape \(2, 3, 3\)"),
        ((1, 3, 3), (2, 3), r"cell must have shape \(2, 3, 3\)"),
    ],
)
@pytest.mark.parametrize("nl_implementation", _all_nl_backends())
def test_nl_rejects_unbatched_cell_and_pbc(
    cell_shape: tuple[int, ...],
    pbc_shape: tuple[int, ...],
    match: str,
    nl_implementation: Callable[..., Any],
) -> None:
    """Every backend requires one cell matrix and one pbc row per system."""
    with pytest.raises(ValueError, match=match):
        nl_implementation(
            positions=torch.rand(4, 3, device=DEVICE, dtype=DTYPE),
            cell=torch.eye(3, device=DEVICE, dtype=DTYPE)
            .repeat(math.prod(cell_shape) // 9, 1)
            .reshape(cell_shape),
            pbc=torch.ones(pbc_shape, dtype=torch.bool, device=DEVICE),
            cutoff=1.0,
            system_idx=torch.tensor([0, 0, 1, 1], device=DEVICE),
        )


@pytest.mark.parametrize(
    ("module_name", "unavailable", "fn_names", "message"),
    [
        (
            "vesin",
            ("VesinNeighborList", "VesinNeighborListTorch"),
            ("vesin_nl", "vesin_nl_ts"),
            "Vesin is not installed. Install it with: uv pip install vesin",
        ),
        (
            "alchemiops",
            ("batch_naive_neighbor_list", "batch_cell_list"),
            ("alchemiops_nl_n2", "alchemiops_nl_cell_list"),
            "nvalchemiops is not installed. Install it with: uv pip install nvalchemiops",
        ),
    ],
)
def test_neighbor_list_raises_import_error_without_backend(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    unavailable: tuple[str, ...],
    fn_names: tuple[str, ...],
    message: str,
) -> None:
    """Optional backends raise a documented ImportError when their package is missing."""
    module = importlib.import_module(f"torch_sim.neighbors.{module_name}")
    for attr in unavailable:
        monkeypatch.setattr(module, attr, None)
    positions = torch.zeros((1, 3), dtype=torch.float32, device=DEVICE)
    cell = torch.eye(3, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    pbc = torch.zeros((1, 3), dtype=torch.bool, device=DEVICE)
    system_idx = torch.zeros(1, dtype=torch.long, device=DEVICE)
    for fn_name in fn_names:
        with pytest.raises(ImportError, match=re.escape(message)):
            getattr(module, fn_name)(positions, cell, pbc, 1.0, system_idx)


@pytest.mark.skipif(
    not neighbors.ALCHEMIOPS_AVAILABLE, reason="nvalchemiops is not installed"
)
@pytest.mark.parametrize(
    "nl_fn", [neighbors.alchemiops_nl_n2, neighbors.alchemiops_nl_cell_list]
)
@pytest.mark.parametrize("systems", ["periodic", "cluster", "mixed"])
def test_alchemiops_dense_systems_get_exact_neighbor_lists(
    nl_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
    systems: str,
) -> None:
    """Systems denser than 0.2 atoms/A^3 don't overflow the default width."""
    from torch_sim.neighbors import alchemiops

    spies = {
        name: Mock(wraps=getattr(alchemiops, name))
        for name in ("batch_naive_neighbor_list", "batch_cell_list")
    }
    for name, spy in spies.items():
        monkeypatch.setattr(alchemiops, name, spy)

    # fcc at reduced density 1 with a 2.5 sigma cutoff has 54 neighbors per atom.
    # Periodic: sized from the densest cell, also next to a dilute one. Cluster: rerun
    # with the exact count.
    dense = bulk("Ar", "fcc", a=2 ** (2 / 3), cubic=True).repeat(3)
    dilute = bulk("Ar", "fcc", a=1.5 * 2 ** (2 / 3), cubic=True).repeat(3)
    cluster = dense.copy()
    cluster.pbc = False
    batch_atoms = {"periodic": [dense], "cluster": [cluster], "mixed": [dilute, dense]}
    pos, cell, pbc, batch = ase_to_torch_batch(
        batch_atoms[systems], device=DEVICE, dtype=DTYPE
    )
    args = (pos, cell, pbc, 2.5, batch)
    mapping, _, shifts = nl_fn(*args)
    n_calls = sum(spy.call_count for spy in spies.values())
    assert n_calls == (2 if systems == "cluster" else 1)  # periodic widths fit
    ref_mapping, _, ref_shifts = neighbors.torch_nl_n2(*args)

    def pairs(mapping: torch.Tensor, shifts: torch.Tensor) -> list[tuple]:
        shift_rows = map(tuple, shifts.round().long().tolist())
        return sorted(zip(*mapping.tolist(), shift_rows, strict=True))

    assert pairs(mapping, shifts) == pairs(ref_mapping, ref_shifts)
    max_per_atom = torch.bincount(ref_mapping[0]).max().item()
    assert max_per_atom > 16 if systems == "cluster" else max_per_atom == 54
    from nvalchemiops.neighbors import NeighborOverflowError

    with pytest.raises(NeighborOverflowError, match="> 16"):
        nl_fn(*args, max_neighbors=16)  # an explicit width is a hard bound


@pytest.mark.parametrize(
    "disabled_flags",
    [
        ("ALCHEMIOPS_AVAILABLE",),
        ("ALCHEMIOPS_AVAILABLE", "VESIN_TORCHSCRIPT_AVAILABLE", "VESIN_AVAILABLE"),
    ],
)
def test_torchsim_nl_fallback(
    monkeypatch: pytest.MonkeyPatch, disabled_flags: tuple[str, ...]
) -> None:
    """torchsim_nl falls back to vesin or torch_nl_linked_cell with the same pairs."""
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    )
    cell = torch.eye(3).unsqueeze(0) * 3.0
    pbc = torch.tensor([[False, False, False]])
    system_idx = torch.zeros(4, dtype=torch.long)
    for flag in disabled_flags:
        monkeypatch.setattr(neighbors, flag, False)

    def sorted_pairs(nl_result: tuple[torch.Tensor, ...]) -> list[tuple]:
        mapping, sys_map, shifts = nl_result
        return sorted(
            zip(*mapping.tolist(), sys_map.tolist(), shifts.tolist(), strict=True)
        )

    args = (positions, cell, pbc, 1.5, system_idx)
    fallback_pairs = sorted_pairs(neighbors.torchsim_nl(*args))
    assert len(fallback_pairs) == 12  # all ordered pairs, diagonal sqrt(2) < 1.5
    assert fallback_pairs == sorted_pairs(neighbors.torch_nl_linked_cell(*args))
    assert fallback_pairs == sorted_pairs(neighbors.default_batched_nl(*args))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available for testing")
def test_torchsim_nl_gpu() -> None:
    """torchsim_nl returns CUDA tensors for CUDA inputs, whichever backend runs."""
    device = torch.device("cuda")
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], device=device)
    cell = torch.eye(3, device=device).unsqueeze(0) * 3.0
    pbc = torch.ones(1, 3, dtype=torch.bool, device=device)
    system_idx = torch.zeros(2, dtype=torch.long, device=device)
    mapping, sys_map, shifts = neighbors.torchsim_nl(
        positions, cell, pbc, 1.5, system_idx
    )
    assert mapping.shape[0] == 2
    for tensor in (mapping, sys_map, shifts):
        assert tensor.device.type == "cuda"


@pytest.mark.parametrize("bad_value", [math.nan, math.inf])
@pytest.mark.parametrize("nl_implementation", _all_nl_backends())
def test_diverged_system_leaves_other_neighbor_lists_alone(
    nl_implementation: Callable[..., Any], bad_value: float
) -> None:
    """A system with a cell and positions that aren't finite must not affect others."""
    atoms = bulk("Ar", "fcc", a=5.4, cubic=True)
    alone = ase_to_torch_batch([atoms], DEVICE, DTYPE)
    pos, cell, pbc, system_idx = ase_to_torch_batch([atoms, atoms, atoms], DEVICE, DTYPE)
    pos[system_idx == 1] = cell[1] = bad_value
    mapping, system_mapping, shifts = nl_implementation(pos, cell, pbc, 6.0, system_idx)
    expected, _, expected_shifts = nl_implementation(*alone[:3], 6.0, alone[3])
    for sys_idx in (0, 2):
        mask = system_mapping == sys_idx
        actual = torch.cat([mapping[:, mask] - sys_idx * len(atoms), shifts[mask].mT])
        pairs = torch.cat([expected, expected_shifts.mT])
        assert set(map(tuple, actual.mT.tolist())) == set(map(tuple, pairs.mT.tolist()))
        assert actual.shape == pairs.shape


@pytest.mark.parametrize("nl_implementation", _all_nl_backends())
def test_neighbor_list_empty_when_all_pairs_beyond_cutoff(
    nl_implementation: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    """Every backend returns a valid empty neighbor list when no pair is within cutoff."""
    # two atoms 17 Å apart in a non-periodic box
    positions = torch.tensor([[0.0] * 3, [10.0] * 3], device=DEVICE, dtype=DTYPE)
    cell = torch.eye(3, device=DEVICE, dtype=DTYPE).unsqueeze(0) * 20.0
    pbc = torch.zeros(1, 3, dtype=torch.bool, device=DEVICE)
    system_idx = torch.zeros(2, dtype=torch.long, device=DEVICE)
    mapping, sys_map, shifts = nl_implementation(positions, cell, pbc, 1.0, system_idx)
    assert mapping.shape == (2, 0)
    assert sys_map.numel() == 0
    assert shifts.shape == (0, 3)


@pytest.mark.parametrize("self_interaction", [True, False])
@pytest.mark.parametrize("nl_implementation", _all_nl_backends()[:2])
def test_torch_nl_keeps_coincident_atoms(
    *, nl_implementation: Callable[..., Any], self_interaction: bool
) -> None:
    """Two atoms at the same position are neighbors, only (i, i) pairs are self pairs."""
    positions = torch.zeros(2, 3, device=DEVICE, dtype=DTYPE)
    cell = torch.eye(3, device=DEVICE, dtype=DTYPE).unsqueeze(0) * 10.0
    pbc = torch.ones(1, 3, dtype=torch.bool, device=DEVICE)
    mapping, _, shifts = nl_implementation(
        positions,
        cell,
        pbc,
        1.0,
        torch.zeros(2, dtype=torch.long, device=DEVICE),
        self_interaction=self_interaction,
    )
    expected = [(0, 1), (1, 0)] + [(0, 0), (1, 1)] * self_interaction
    assert sorted(zip(*mapping.tolist(), strict=True)) == sorted(expected)
    assert not shifts.any()


@pytest.mark.parametrize(
    ("mapping", "system_mapping", "shifts", "kept"),
    [
        ([[0], [1]], [0], [[0, 0, 0]], [True]),
        ([[0, 1], [1, 0]], [0, 1], [[0, 0, 0]] * 2, [True, True]),  # across systems
        # |dr| = 0.87 A, or 2.60 A through the +x image and 1.66 A through the -x one
        ([[0] * 3, [1] * 3], [0] * 3, [[0, 0, 0], [1, 0, 0], [-1, 0, 0]], [True, 0, 1]),
    ],
)
def test_strict_nl_edge_cases(
    mapping: list[list[int]],
    system_mapping: list[int],
    shifts: list[list[int]],
    kept: list[bool],
) -> None:
    """strict_nl keeps exactly the pairs whose shifted distance is within cutoff."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], device=DEVICE, dtype=DTYPE)
    cell = torch.eye(3, device=DEVICE, dtype=DTYPE).repeat(2, 1, 1) * 2
    mapping_t = torch.tensor(mapping, device=DEVICE)
    system_mapping_t = torch.tensor(system_mapping, device=DEVICE)
    shifts_t = torch.tensor(shifts, device=DEVICE, dtype=DTYPE)
    keep = torch.tensor(kept, device=DEVICE, dtype=torch.bool)
    new_mapping, new_system_mapping, new_shifts = neighbors.strict_nl(
        cutoff=1.7,
        positions=pos,
        cell=cell,
        mapping=mapping_t,
        system_mapping=system_mapping_t,
        shifts_idx=shifts_t,
    )
    assert torch.equal(new_mapping, mapping_t[:, keep])
    assert torch.equal(new_system_mapping, system_mapping_t[keep])
    assert torch.equal(new_shifts, shifts_t[keep])
