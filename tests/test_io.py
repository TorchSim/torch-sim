import sys
from collections.abc import Callable
from types import FunctionType
from typing import Any

import numpy as np
import pytest
import torch
from ase import Atoms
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


def test_structures_to_state_mixed_pbc(si_structure: Structure) -> None:
    """Structures with different pbc convert to per-system pbc and round-trip."""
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
    exported_atoms = to_backend(state)

    assert len(exported_atoms) == len(expected_masses)
    for atoms, masses in zip(exported_atoms, expected_masses, strict=True):
        np.testing.assert_allclose(get_masses(atoms), masses)
    round_trip_state = from_backend(exported_atoms, DEVICE, DTYPE)
    torch.testing.assert_close(round_trip_state.masses, state.masses)


# (to_state, from_state) converters of each backend that supports extras maps
EXTRAS_BACKENDS: dict[str, tuple[Callable[..., SimState], Callable[..., list]]] = {
    "ase": (ts.io.atoms_to_state, ts.io.state_to_atoms),
    "pymatgen": (ts.io.structures_to_state, ts.io.state_to_structures),
}


def make_system(backend: str, species: list[str], **props: float) -> Atoms | Structure:
    """ASE Atoms or pymatgen Structure with system props and site tags 1, 2, ..."""
    tags = np.arange(1.0, len(species) + 1)
    frac_coords = np.outer(tags, [0.2, 0, 0])
    if backend == "ase":
        atoms = Atoms(
            species,
            scaled_positions=frac_coords,
            cell=3 * np.eye(3),
            pbc=True,
            info=props,
        )
        atoms.arrays["my_tags"] = tags
        return atoms
    return Structure(
        Lattice.cubic(3.0),
        species,
        frac_coords,
        site_properties={"my_tags": tags.tolist()},
        properties=props,
    )


def get_extras(system: Atoms | Structure) -> tuple[dict, dict]:
    """System and site properties of an ASE Atoms or pymatgen Structure."""
    if isinstance(system, Atoms):
        return system.info, system.arrays
    return system.properties, system.site_properties


@pytest.mark.parametrize("backend", EXTRAS_BACKENDS)
@pytest.mark.parametrize(
    ("system_extras_map", "atom_extras_map", "expected_sys", "expected_atom"),
    [
        pytest.param(None, None, {}, {}, id="no-extras-by-default"),
        pytest.param(
            {"charge": "charge", "spin": "spin"},
            None,
            {"charge": [3.0, -1.0], "spin": [2.0, 0.5]},
            {},
            id="system-extras-identity-map",
        ),
        pytest.param(
            {"total_charge": "charge"},
            None,
            {"total_charge": [3.0, -1.0]},
            {},
            id="system-extras-rename",
        ),
        pytest.param(
            None,
            {"site_tags": "my_tags"},
            {},
            {"site_tags": [1.0, 2.0, 3.0, 1.0]},
            id="atom-extras-rename",
        ),
        pytest.param(
            {"charge": "missing"}, {"tags": "missing"}, {}, {}, id="missing-key-skipped"
        ),
    ],
)
def test_extras_map_import(
    backend: str,
    system_extras_map: dict[str, str] | None,
    atom_extras_map: dict[str, str] | None,
    expected_sys: dict[str, list[float]],
    expected_atom: dict[str, list[float]],
) -> None:
    """Extras maps select and rename the per-system values of ASE/pymatgen keys;
    missing keys are skipped rather than defaulting to zero.
    """
    to_state, _ = EXTRAS_BACKENDS[backend]
    systems = [
        make_system(backend, ["O", "H", "H"], charge=3.0, spin=2.0),
        make_system(backend, ["Fe"], charge=-1.0, spin=0.5),
    ]
    state = to_state(
        systems,
        DEVICE,
        DTYPE,
        system_extras_map=system_extras_map,
        atom_extras_map=atom_extras_map,
    )
    assert state.system_extras.keys() == expected_sys.keys()
    assert state.atom_extras.keys() == expected_atom.keys()
    for key, vals in (expected_sys | expected_atom).items():
        assert getattr(state, key).tolist() == vals


@pytest.mark.parametrize("backend", EXTRAS_BACKENDS)
def test_extras_map_export_roundtrip(backend: str) -> None:
    """System and atom extras round-trip through export with rename."""
    to_state, from_state = EXTRAS_BACKENDS[backend]
    sys_map = {"total_charge": "charge"}
    atom_map = {"site_tags": "my_tags"}
    systems = [
        make_system(backend, ["O", "H", "H"], charge=5.0),
        make_system(backend, ["Fe", "Fe"], charge=-2.0),
    ]
    state = to_state(
        systems, DEVICE, DTYPE, system_extras_map=sys_map, atom_extras_map=atom_map
    )
    exported = from_state(state, system_extras_map=sys_map, atom_extras_map=atom_map)
    for system, charge, tags in zip(
        exported, [5.0, -2.0], [[1.0, 2.0, 3.0], [1.0, 2.0]], strict=True
    ):
        system_props, site_props = get_extras(system)
        assert system_props["charge"] == charge
        np.testing.assert_allclose(site_props["my_tags"], tags)
    system_props_no_map, _ = get_extras(from_state(state)[0])
    assert "charge" not in system_props_no_map

    # an extra that only some of the systems hold is skipped on import
    del get_extras(systems[1])[0]["charge"]
    partial = to_state(systems, DEVICE, DTYPE, system_extras_map=sys_map)
    assert partial.system_extras == {}


@pytest.mark.parametrize(
    "sim_state_name",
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
)
@pytest.mark.parametrize(
    ("to_format_fn", "from_format_fn"),
    [
        (ts.io.state_to_atoms, ts.io.atoms_to_state),
        (ts.io.state_to_structures, ts.io.structures_to_state),
        (ts.io.state_to_phonopy, ts.io.phonopy_to_state),
    ],
    ids=["ase", "pymatgen", "phonopy"],
)
def test_state_round_trip(
    sim_state_name: str,
    to_format_fn: Callable[[SimState], list[Any]],
    from_format_fn: Callable[..., SimState],
    request: pytest.FixtureRequest,
) -> None:
    """Test round-trip conversion from SimState through various formats and back."""
    sim_state: SimState = request.getfixturevalue(sim_state_name)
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
    # pymatgen structures carry no masses, and its standard masses differ from ASE's
    # by up to 2.5e-5 (relative, for O) among these elements
    rtol = 1e-4 if isinstance(intermediate_format[0], Structure) else 1e-12
    torch.testing.assert_close(
        round_trip_state.masses, sim_state.masses, rtol=rtol, atol=0
    )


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
    ("modules", "package", "to_backend", "from_backend"),
    [
        (["ase", "ase.data"], "ASE", ts.io.state_to_atoms, ts.io.atoms_to_state),
        (
            ["phonopy", "phonopy.structure", "phonopy.structure.atoms"],
            "Phonopy",
            ts.io.state_to_phonopy,
            ts.io.phonopy_to_state,
        ),
        (
            ["pymatgen", "pymatgen.core", "pymatgen.core.structure"],
            "Pymatgen",
            ts.io.state_to_structures,
            ts.io.structures_to_state,
        ),
    ],
    ids=["ase", "phonopy", "pymatgen"],
)
def test_import_errors(
    monkeypatch: pytest.MonkeyPatch,
    modules: list[str],
    package: str,
    to_backend: FunctionType,
    from_backend: FunctionType,
) -> None:
    """All IO functions raise ImportError when their backend is unavailable."""
    for mod in modules:
        monkeypatch.setitem(sys.modules, mod, None)
    for func, args in ((to_backend, (None,)), (from_backend, (None, None, None))):
        with pytest.raises(
            ImportError, match=f"{package} is required for {func.__name__}"
        ):
            func(*args)
