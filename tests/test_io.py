import itertools
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule
from pymatgen.core import Lattice, Structure

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE
from torch_sim.state import SimState


def test_single_atoms_to_state(si_atoms: Atoms) -> None:
    """Test basic shape/dtype/device properties of atoms_to_state."""
    state = ts.io.atoms_to_state(si_atoms, DEVICE, torch.float64)
    assert isinstance(state, SimState)
    assert state.positions.shape == (8, 3)
    assert state.masses.shape == (8,)
    assert state.cell.shape == (1, 3, 3)
    assert torch.all(state.pbc)
    assert state.atomic_numbers.shape == (8,)
    assert state.system_idx is not None
    assert torch.all(state.system_idx == 0)
    assert all(
        t.device.type == DEVICE.type for t in (state.positions, state.masses, state.cell)
    )
    assert all(
        t.dtype == torch.float64 for t in (state.positions, state.masses, state.cell)
    )
    assert state.atomic_numbers.dtype == torch.int


def test_atoms_to_state_mixed_pbc(si_atoms: Atoms, benzene_atoms: Atoms) -> None:
    """Atoms with different pbc convert to per-system pbc and round-trip."""
    slab_atoms = si_atoms.copy()
    slab_atoms.set_pbc([True, True, False])
    atoms_list = [si_atoms, slab_atoms, benzene_atoms]
    state = ts.io.atoms_to_state(atoms_list, DEVICE, DTYPE)
    assert state.pbc.tolist() == [
        [True, True, True],
        [True, True, False],
        [False, False, False],
    ]

    round_trip = state.to_atoms()
    for converted, original in zip(round_trip, atoms_list, strict=True):
        np.testing.assert_array_equal(converted.pbc, original.pbc)


def test_structures_to_state_mixed_pbc(si_structure: Any) -> None:
    """Structures with different pbc convert to per-system pbc and round-trip."""
    from pymatgen.core import Lattice, Structure

    slab = Structure(
        Lattice(si_structure.lattice.matrix, pbc=(True, True, False)),
        [site.specie for site in si_structure],
        si_structure.frac_coords,
    )
    state = ts.io.structures_to_state([si_structure, slab], DEVICE, DTYPE)
    assert state.pbc.tolist() == [[True, True, True], [True, True, False]]

    round_trip = state.to_structures()
    assert round_trip[0].lattice.pbc == (True, True, True)
    assert round_trip[1].lattice.pbc == (True, True, False)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(
    ("to_backend", "from_backend", "get_masses"),
    [
        (ts.io.state_to_atoms, ts.io.atoms_to_state, Atoms.get_masses),
        (ts.io.state_to_phonopy, ts.io.phonopy_to_state, lambda atoms: atoms.masses),
    ],
    ids=["ase", "phonopy"],
)
def test_state_export_preserves_custom_masses(
    *,
    batched: bool,
    to_backend: Callable[[SimState], list[Any]],
    from_backend: Callable[..., SimState],
    get_masses: Callable[[Any], np.ndarray],
) -> None:
    """Explicit isotope masses survive ASE/phonopy export of single and batched states."""
    box = {"cell": 5 * np.eye(3), "pbc": True}  # phonopy needs a cell
    atoms_list = [
        Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], masses=[2.014, 3.016], **box)
    ]
    expected_masses = [[2.014, 3.016]]
    if batched:
        atoms_list.append(Atoms("He", positions=[[0, 0, 0]], masses=[4.5], **box))
        expected_masses.append([4.5])

    state = ts.io.atoms_to_state(atoms_list if batched else atoms_list[0], DEVICE, DTYPE)
    if to_backend is ts.io.state_to_phonopy:
        pytest.importorskip("phonopy")
    exported_atoms = to_backend(state)

    assert len(exported_atoms) == len(expected_masses)
    for atoms, masses in zip(exported_atoms, expected_masses, strict=True):
        np.testing.assert_allclose(get_masses(atoms), masses)
    round_trip_state = from_backend(exported_atoms, DEVICE, DTYPE)
    torch.testing.assert_close(round_trip_state.masses, state.masses)


@pytest.mark.parametrize(
    ("system_extras_map", "atom_extras_map", "expected_sys", "expected_atom"),
    [
        pytest.param(None, None, {}, {}, id="no-extras-by-default"),
        pytest.param(
            {"charge": "charge", "spin": "spin"},
            None,
            {"charge": 3.0, "spin": 2.0},
            {},
            id="system-extras-identity-map",
        ),
        pytest.param(
            {"total_charge": "charge"},
            None,
            {"total_charge": 3.0},
            {},
            id="system-extras-rename",
        ),
        pytest.param(
            None,
            {"site_tags": "my_tags"},
            {},
            {"site_tags": [1.0, 2.0, 3.0]},
            id="atom-extras-rename",
        ),
    ],
)
def test_extras_map_import(
    system_extras_map: dict[str, str] | None,
    atom_extras_map: dict[str, str] | None,
    expected_sys: dict[str, float],
    expected_atom: dict[str, list[float]],
) -> None:
    """test how system_extras_map and atom_extras_map control which keys are
    read and how they are renamed on import.
    """
    mol = molecule("H2O")
    mol.info["charge"] = 3.0
    mol.info["spin"] = 2.0
    mol.arrays["my_tags"] = np.array([1.0, 2.0, 3.0])
    state = ts.io.atoms_to_state(
        [mol],
        DEVICE,
        DTYPE,
        system_extras_map=system_extras_map,
        atom_extras_map=atom_extras_map,
    )
    if not expected_sys and not expected_atom:
        assert not state.system_extras
        assert not state.atom_extras
    for key, val in expected_sys.items():
        assert getattr(state, key)[0].item() == val
    for key, vals in expected_atom.items():
        assert getattr(state, key).shape == (len(vals),)


def test_extras_map_missing_key_skipped() -> None:
    """Missing ASE keys are silently skipped rather than defaulting to zero."""
    mol = molecule("H2O")
    state = ts.io.atoms_to_state(
        [mol], DEVICE, DTYPE, system_extras_map={"charge": "charge"}
    )
    assert not state.system_extras


def test_extras_map_multi_system() -> None:
    """System extras work across multiple systems with correct per-system values."""
    mol1, mol2 = molecule("H2O"), molecule("CH4")
    mol1.info["charge"] = 1.0
    mol2.info["charge"] = -1.0
    state = ts.io.atoms_to_state(
        [mol1, mol2], DEVICE, DTYPE, system_extras_map={"charge": "charge"}
    )
    assert state.charge.shape == (2,)
    assert state.charge[0].item() == 1.0
    assert state.charge[1].item() == -1.0


def test_extras_map_export_roundtrip() -> None:
    """System and atom extras round-trip through state_to_atoms with rename."""
    mol = molecule("H2O")
    mol.info["charge"] = 5.0
    mol.arrays["my_tags"] = np.array([1.0, 2.0, 3.0])
    sys_map = {"total_charge": "charge"}
    atom_map = {"site_tags": "my_tags"}
    state = ts.io.atoms_to_state(
        [mol], DEVICE, DTYPE, system_extras_map=sys_map, atom_extras_map=atom_map
    )
    atoms = ts.io.state_to_atoms(
        state, system_extras_map=sys_map, atom_extras_map=atom_map
    )
    assert atoms[0].info["charge"] == 5.0
    np.testing.assert_allclose(atoms[0].arrays["my_tags"], [1.0, 2.0, 3.0])
    atoms_no_map = ts.io.state_to_atoms(state)
    assert "charge" not in atoms_no_map[0].info


@pytest.mark.parametrize(
    ("sim_state_name", "conversion_functions"),
    list(
        itertools.product(
            [
                "ar_supercell_sim_state",
                "si_sim_state",
                "ti_sim_state",
                "sio2_sim_state",
                "fe_supercell_sim_state",
                "cu_sim_state",
                "ar_double_sim_state",
                "mixed_double_sim_state",
            ],
            [
                (ts.io.state_to_atoms, ts.io.atoms_to_state),
                (ts.io.state_to_structures, ts.io.structures_to_state),
                (ts.io.state_to_phonopy, ts.io.phonopy_to_state),
            ],
        )
    ),
)
def test_state_round_trip(
    sim_state_name: str, conversion_functions: tuple, request: pytest.FixtureRequest
) -> None:
    """Test round-trip conversion from SimState through various formats and back."""
    sim_state: SimState = request.getfixturevalue(sim_state_name)
    to_format_fn, from_format_fn = conversion_functions
    assert sim_state.system_idx is not None
    uniq_systems = torch.unique(sim_state.system_idx)
    intermediate_format = to_format_fn(sim_state)
    assert len(intermediate_format) == len(uniq_systems)
    round_trip_state: SimState = from_format_fn(intermediate_format, DEVICE, DTYPE)
    assert round_trip_state.system_idx is not None
    assert torch.allclose(sim_state.positions, round_trip_state.positions)
    assert torch.allclose(sim_state.cell, round_trip_state.cell)
    assert torch.all(sim_state.atomic_numbers == round_trip_state.atomic_numbers)
    assert torch.all(sim_state.system_idx == round_trip_state.system_idx)
    assert torch.equal(sim_state.pbc, round_trip_state.pbc)
    if isinstance(intermediate_format[0], Atoms):
        assert torch.allclose(sim_state.masses, round_trip_state.masses)


@pytest.mark.parametrize(
    ("system_extras_map", "atom_extras_map", "expected_sys", "expected_atom"),
    [
        pytest.param(None, None, {}, {}, id="no-extras-by-default"),
        pytest.param(
            {"charge": "charge", "spin": "spin"},
            None,
            {"charge": 3.0, "spin": 2.0},
            {},
            id="system-extras-identity-map",
        ),
        pytest.param(
            {"total_charge": "charge"},
            None,
            {"total_charge": 3.0},
            {},
            id="system-extras-rename",
        ),
        pytest.param(
            None,
            {"site_tags": "my_tags"},
            {},
            {"site_tags": [1.0, 2.0]},
            id="atom-extras-rename",
        ),
    ],
)
def test_extras_map_import_pymatgen(
    system_extras_map: dict[str, str] | None,
    atom_extras_map: dict[str, str] | None,
    expected_sys: dict[str, float],
    expected_atom: dict[str, list[float]],
) -> None:
    """test how system_extras_map and atom_extras_map control which keys are
    read and how they are renamed on import from pymatgen Structures.
    """
    struct = Structure(Lattice.cubic(3.0), ["Si", "Si"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    struct.properties["charge"] = 3.0
    struct.properties["spin"] = 2.0
    struct.add_site_property("my_tags", [1.0, 2.0])
    state = ts.io.structures_to_state(
        [struct],
        DEVICE,
        DTYPE,
        system_extras_map=system_extras_map,
        atom_extras_map=atom_extras_map,
    )
    if not expected_sys and not expected_atom:
        assert not state.system_extras
        assert not state.atom_extras
    for key, val in expected_sys.items():
        assert getattr(state, key)[0].item() == val
    for key, vals in expected_atom.items():
        assert getattr(state, key).shape == (len(vals),)


def test_extras_map_missing_key_skipped_pymatgen() -> None:
    """Missing pymatgen keys are silently skipped rather than defaulting to zero."""
    struct = Structure(Lattice.cubic(3.0), ["Si"], [[0, 0, 0]])
    state = ts.io.structures_to_state(
        [struct], DEVICE, DTYPE, system_extras_map={"charge": "charge"}
    )
    assert not state.system_extras


def test_extras_map_multi_system_pymatgen() -> None:
    """System extras work across multiple structures with correct per-system values."""
    struct1 = Structure(Lattice.cubic(3.0), ["Si"], [[0, 0, 0]])
    struct2 = Structure(Lattice.cubic(4.0), ["Fe"], [[0, 0, 0]])
    struct1.properties["charge"] = 1.0
    struct2.properties["charge"] = -1.0
    state = ts.io.structures_to_state(
        [struct1, struct2],
        DEVICE,
        DTYPE,
        system_extras_map={"charge": "charge"},
    )
    assert state.charge.shape == (2,)
    assert state.charge[0].item() == 1.0
    assert state.charge[1].item() == -1.0


def test_extras_map_export_roundtrip_pymatgen() -> None:
    """System and atom extras round-trip through state_to_structures with rename."""
    struct = Structure(Lattice.cubic(3.0), ["Si", "Si"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    struct.properties["charge"] = 5.0
    struct.add_site_property("my_tags", [1.0, 2.0])
    sys_map = {"total_charge": "charge"}
    atom_map = {"site_tags": "my_tags"}
    state = ts.io.structures_to_state(
        [struct], DEVICE, DTYPE, system_extras_map=sys_map, atom_extras_map=atom_map
    )
    structures = ts.io.state_to_structures(
        state, system_extras_map=sys_map, atom_extras_map=atom_map
    )
    assert structures[0].properties["charge"] == 5.0
    np.testing.assert_allclose(structures[0].site_properties["my_tags"], [1.0, 2.0])
    structures_no_map = ts.io.state_to_structures(state)
    assert "charge" not in structures_no_map[0].properties


def test_structures_to_state_disordered() -> None:
    """structures_to_state rejects disordered (partial occupancy) structures."""
    # Site with partial occupancy (Cu/Au solid solution) -> disordered
    disordered = Structure(
        Lattice.cubic(3.6),
        [{"Cu": 0.5, "Au": 0.5}],
        [[0.0, 0.0, 0.0]],
    )
    assert not disordered.is_ordered
    with pytest.raises(ValueError, match="Disordered structures are not supported"):
        ts.io.structures_to_state(disordered, DEVICE, DTYPE)


@pytest.mark.parametrize(
    ("monkeypatch_modules", "func", "args", "match"),
    [
        (
            ["ase", "ase.data"],
            ts.io.state_to_atoms,
            (None,),
            "ASE is required for state_to_atoms",
        ),
        (
            ["ase", "ase.data"],
            ts.io.atoms_to_state,
            (None, None, None),
            "ASE is required for atoms_to_state",
        ),
        (
            ["phonopy", "phonopy.structure", "phonopy.structure.atoms"],
            ts.io.state_to_phonopy,
            (None,),
            "Phonopy is required for state_to_phonopy",
        ),
        (
            ["phonopy", "phonopy.structure", "phonopy.structure.atoms"],
            ts.io.phonopy_to_state,
            (None, None, None),
            "Phonopy is required for phonopy_to_state",
        ),
        (
            ["pymatgen", "pymatgen.core", "pymatgen.core.structure"],
            ts.io.state_to_structures,
            (None,),
            "Pymatgen is required for state_to_structures",
        ),
        (
            ["pymatgen", "pymatgen.core", "pymatgen.core.structure"],
            ts.io.structures_to_state,
            (None, None, None),
            "Pymatgen is required for structures_to_state",
        ),
    ],
)
def test_import_errors(
    monkeypatch: pytest.MonkeyPatch,
    monkeypatch_modules: list[str],
    func: Any,
    args: tuple,
    match: str,
) -> None:
    """All IO functions raise ImportError when their backend is unavailable."""
    for mod in monkeypatch_modules:
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(ImportError, match=match):
        func(*args)
