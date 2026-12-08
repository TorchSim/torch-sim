import contextlib
import warnings
from collections.abc import Callable, Generator
from typing import Any

import pytest
import torch
from ase import Atoms
from ase.build import bulk, molecule
from phonopy.structure.atoms import PhonopyAtoms
from pymatgen.core import Structure

import torch_sim as ts
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.testing import SIMSTATE_GENERATORS


torch.set_num_threads(4)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--validation-plots",
        action="store_true",
        default=False,
        help="Save physical validation plots to tests/physical_validation_data/plots/",
    )
    parser.addoption(
        "--clean-validation-data",
        action="store_true",
        default=False,
        help="Delete saved physical validation data before running tests",
    )


DEVICE = torch.device("cpu")
DTYPE = torch.float64

# mace sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD on import, so torch.load warns about it
MACE_WARNINGS = ("Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD",)


@contextlib.contextmanager
def ignore_import_warnings(*messages: str) -> Generator[list[pytest.MarkDecorator]]:
    """Ignore a model package's warnings while importing it and in the module's tests.

    Imports run during collection, where pytestmark doesn't apply, so the filters are
    set here for the import and yielded as marks to add to the module's pytestmark.
    """
    with warnings.catch_warnings():
        for message in messages:
            warnings.filterwarnings("ignore", message=message)
        yield [pytest.mark.filterwarnings(f"ignore:{message}") for message in messages]


def _make_simstate_fixture(name: str) -> Callable[[], ts.SimState]:
    """Create a pytest fixture for a sim_state generator."""

    @pytest.fixture(name=name)
    def _fixture() -> ts.SimState:
        return SIMSTATE_GENERATORS[name](DEVICE, DTYPE)

    return _fixture


# Programmatically generate fixtures for all sim_state generators
for _name in SIMSTATE_GENERATORS:
    globals()[_name] = _make_simstate_fixture(_name)


@pytest.fixture
def lj_model() -> LennardJonesModel:
    """Create a Lennard-Jones model with reasonable parameters for Ar."""
    return LennardJonesModel(
        sigma=3.405,
        epsilon=0.0104,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=True,
        cutoff=2.5 * 3.405,
    )


@pytest.fixture
def ar_atoms() -> Atoms:
    """Create a face-centered cubic (FCC) Argon structure."""
    return bulk("Ar", "fcc", a=5.26, cubic=True)


@pytest.fixture
def fe_atoms() -> Atoms:
    """Create crystalline iron using ASE."""
    return bulk("Fe", "fcc", a=5.26, cubic=True)


@pytest.fixture
def si_atoms() -> Atoms:
    """Create crystalline silicon using ASE."""
    return bulk("Si", "diamond", a=5.43, cubic=True)


@pytest.fixture
def benzene_atoms() -> Atoms:
    """Create benzene using ASE."""
    return molecule("C6H6")


@pytest.fixture
def si_structure() -> Structure:
    """Create crystalline silicon using pymatgen."""
    lattice = [[5.43, 0, 0], [0, 5.43, 0], [0, 0, 5.43]]
    species = ["Si"] * 8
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
    return Structure(lattice, species, coords)


@pytest.fixture
def si_phonopy_atoms() -> Any:
    """Create crystalline silicon using PhonopyAtoms."""
    lattice = [[5.43, 0, 0], [0, 5.43, 0], [0, 0, 5.43]]
    species = ["Si"] * 8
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
    return PhonopyAtoms(
        cell=lattice,
        scaled_positions=coords,
        symbols=species,
    )


@pytest.fixture(autouse=True)
def _seed_torch() -> None:
    """Seed torch per test, so unseeded states don't depend on test order."""
    torch.manual_seed(0)


@pytest.fixture
def cu_supercell_sim_state() -> ts.SimState:
    """Create a 4x4x4 FCC Copper supercell with small random displacements."""
    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat([4, 4, 4])
    state = ts.io.atoms_to_state(atoms, DEVICE, DTYPE)
    torch.manual_seed(42)
    state.positions = state.positions + 0.1 * torch.randn_like(state.positions)
    return state


@pytest.fixture
def ar_double_sim_state(ar_supercell_sim_state: ts.SimState) -> ts.SimState:
    """Create a batched state from ar_fcc_sim_state."""
    return ts.concatenate_states(
        [ar_supercell_sim_state, ar_supercell_sim_state],
        device=ar_supercell_sim_state.device,
    )


@pytest.fixture
def si_double_sim_state(si_sim_state: ts.SimState) -> ts.SimState:
    """Create a basic state from si_structure."""
    return ts.concatenate_states(
        [si_sim_state, si_sim_state],
        device=si_sim_state.device,
    )


@pytest.fixture
def mixed_double_sim_state(
    ar_supercell_sim_state: ts.SimState, si_sim_state: ts.SimState
) -> ts.SimState:
    """Create a batched state from ar_fcc_sim_state."""
    return ts.concatenate_states(
        [ar_supercell_sim_state, si_sim_state],
        device=ar_supercell_sim_state.device,
    )


def make_left_handed(state: ts.SimState) -> ts.SimState:
    """Describe the same crystal with a left-handed cell.

    Negating the third lattice vector leaves Cartesian positions, the lattice and the
    order of the a and b vectors untouched (some algorithms depend on that order) but
    flips the sign of det(cell). `state.cell` stores lattice vectors as columns.
    """
    left = state.clone()
    cell = state.cell.clone()
    cell[:, :, 2] *= -1
    left.cell = cell
    return left
