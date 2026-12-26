import contextlib
import inspect
import math
import os
import warnings
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import torch
from ase import Atoms
from ase.build import bulk, molecule
from phonopy.structure.atoms import PhonopyAtoms
from pymatgen.core import Structure

import torch_sim as ts
from torch_sim.models.interface import ModelInterface
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.testing import SIMSTATE_GENERATORS
from torch_sim.trajectory import TorchSimTrajectory


# one torch thread per pytest-xdist worker (CI runs 4 on 4 vCPUs), else 4
torch.set_num_threads(1 if "PYTEST_XDIST_WORKER" in os.environ else 4)


OPTIMIZERS: dict[str, tuple[Callable, dict[str, Any], Callable]] = {
    # each optimizer maps to its init_fn, init kwargs and step_fn
    "gradient_descent": (
        ts.gradient_descent_init,
        {"pos_lr": 0.01},
        ts.gradient_descent_step,
    ),
    "vv_fire": (
        ts.fire_init,
        {"dt_start": 0.1, "dt_max": 0.3, "fire_flavor": "vv_fire"},
        ts.fire_step,
    ),
    "ase_fire": (
        ts.fire_init,
        {"dt_start": 0.1, "dt_max": 0.3, "fire_flavor": "ase_fire"},
        ts.fire_step,
    ),
    "bfgs": (ts.bfgs_init, {}, ts.bfgs_step),
    "lbfgs": (ts.lbfgs_init, {}, ts.lbfgs_step),
}


@dataclass
class SimulatedGpu:
    """A GPU whose memory fits ``capacity`` atoms, for probing models on the CPU."""

    capacity: float = math.inf
    tried: list[int] = field(default_factory=list)  # atoms of each probed batch


@pytest.fixture
def simulated_gpu(monkeypatch: pytest.MonkeyPatch) -> SimulatedGpu:
    """Probe the memory of CPU models as if each was on a GPU of its own."""
    gpu = SimulatedGpu()

    def measure(sample: ts.SimState, _model: ModelInterface) -> float:
        gpu.tried.append(sample.n_atoms)
        if sample.n_atoms > gpu.capacity:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return 0.0

    monkeypatch.setattr(ts.autobatching, "_can_probe", lambda _model: True)
    monkeypatch.setattr(ts.autobatching, "_measure_model_memory_forward", measure)
    return gpu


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


# e.g. TORCH_SIM_TEST_DEVICE=cuda:0 runs the tests on a GPU
DEVICE = torch.device(os.getenv("TORCH_SIM_TEST_DEVICE", "cpu"))
DTYPE = torch.float64
GPU_ROUND_OFF = 256  # allowed by assert_same, in units of the dtype's machine epsilon


def assert_same(
    actual: Any, expected: Any, name: str | None = None, *, atol: float = 0
) -> None:
    """Assert that two computations gave the same tensor or array, NaNs included.

    Exact on the CPU. On a GPU, the neighbor list returns the same pairs in another
    order on each call, so sums over pairs differ by round-off, also between two
    identical calls. ``atol`` is allowed on every device.
    """
    actual, expected = torch.as_tensor(actual), torch.as_tensor(expected)
    tol = 0.0
    if DEVICE.type != "cpu" and actual.is_floating_point():
        tol = GPU_ROUND_OFF * torch.finfo(actual.dtype).eps
    msg = None if name is None else lambda default: f"{name}: {default}"
    torch.testing.assert_close(
        actual, expected, rtol=tol, atol=max(tol, atol), equal_nan=True, msg=msg
    )


class IdealGas(ModelInterface):
    """Non-interacting atoms with zero forces and virial stress."""

    def __init__(self, dtype: torch.dtype = DTYPE) -> None:
        super().__init__()
        self._device, self._dtype = DEVICE, dtype
        self._compute_forces = self._compute_stress = True

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return zeros."""
        return {
            "energy": state.positions.new_zeros(state.n_systems),
            "forces": torch.zeros_like(state.positions),
            "stress": torch.zeros_like(state.cell),
        }


# mace sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD on import, so torch.load warns about it
MACE_WARNINGS = ("Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD",)

# conventional diamond-cubic silicon cell shared by the pymatgen and phonopy fixtures
SI_LATTICE = [[5.43, 0, 0], [0, 5.43, 0], [0, 0, 5.43]]
SI_FRAC_COORDS = [
    [0.0, 0.0, 0.0],
    [0.25, 0.25, 0.25],
    [0.0, 0.5, 0.5],
    [0.25, 0.75, 0.75],
    [0.5, 0.0, 0.5],
    [0.75, 0.25, 0.75],
    [0.5, 0.5, 0.0],
    [0.75, 0.75, 0.25],
]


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


def ar_state(
    repeats: list[tuple[int, int, int]], dtype: torch.dtype = DTYPE
) -> ts.SimState:
    """Rattled argon supercells, rattled more for later systems."""
    atoms = []
    for idx, repeat in enumerate(repeats):
        system = bulk("Ar", "fcc", a=5.26, cubic=True).repeat(repeat)
        system.rattle(0.02 * (1 + idx % 4), seed=idx)
        atoms.append(system)
    return ts.io.atoms_to_state(atoms, torch.device("cpu"), dtype)


def open_trajectories(files: list[Path] | Path) -> list[TorchSimTrajectory]:
    """The trajectories of all systems, in a file each or in one that they share."""
    if isinstance(files, Path):
        with ts.BatchTrajectory(files) as batch:
            return [*batch]
    return [TorchSimTrajectory(filename) for filename in files]


def assert_same_files(
    files: list[Path] | Path, expected: list[Path] | Path, atol: float
) -> None:
    """Every system has the arrays, steps and metadata of its expected counterpart."""
    pairs = zip(open_trajectories(files), open_trajectories(expected), strict=True)
    for trajectory, reference in pairs:
        with trajectory as traj, reference as ref:
            assert traj.array_registry == ref.array_registry
            assert traj.metadata == ref.metadata
            assert traj.completed_step == ref.completed_step
            for name in ref.array_registry:
                assert traj.get_steps(name).tolist() == ref.get_steps(name).tolist()
                torch.testing.assert_close(
                    torch.as_tensor(traj.get_array(name)),
                    torch.as_tensor(ref.get_array(name)),
                    rtol=0,
                    atol=atol,
                )


def assert_same_states(state: ts.SimState, expected: ts.SimState, atol: float) -> None:
    """Two states hold the same tensors, in the same system order."""
    for name in ("positions", "momenta", "cell", "energy", "forces", "stress"):
        if hasattr(expected, name):
            actual, ref = getattr(state, name), getattr(expected, name)
            torch.testing.assert_close(
                actual,
                ref,
                rtol=0,
                atol=atol,
                msg=lambda msg, name=name: f"{name}: {msg}",
            )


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
    return Structure(SI_LATTICE, ["Si"] * 8, SI_FRAC_COORDS)


@pytest.fixture
def si_phonopy_atoms() -> Any:
    """Create crystalline silicon using PhonopyAtoms."""
    return PhonopyAtoms(
        cell=SI_LATTICE, scaled_positions=SI_FRAC_COORDS, symbols=["Si"] * 8
    )


@pytest.fixture(autouse=True)
def _seed_torch() -> None:
    """Seed torch per test, so unseeded states don't depend on test order."""
    torch.manual_seed(0)


@pytest.fixture
def ar_double_sim_state(ar_supercell_sim_state: ts.SimState) -> ts.SimState:
    """Create a batched state from ar_fcc_sim_state."""
    return ts.concatenate_states([ar_supercell_sim_state, ar_supercell_sim_state])


@pytest.fixture
def si_double_sim_state(si_sim_state: ts.SimState) -> ts.SimState:
    """Create a batched state of two Si cells."""
    return ts.concatenate_states([si_sim_state, si_sim_state])


@pytest.fixture
def mixed_double_sim_state(
    ar_supercell_sim_state: ts.SimState, si_sim_state: ts.SimState
) -> ts.SimState:
    """Create a batched state of the Ar supercell and Si."""
    return ts.concatenate_states([ar_supercell_sim_state, si_sim_state])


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


def reuse_outputs(model: ModelInterface) -> None:
    """Make ``model`` return the same tensors on every call, as compiled ones may."""
    forward, buffers = model.forward, {}

    def reusing(state: ts.SimState, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {
            key: buffers.setdefault(key, val.new_empty(1000, *val.shape[1:]))[
                : len(val)
            ].copy_(val)
            for key, val in forward(state, **kwargs).items()
        }

    model.forward = reusing


def md_init(init_fn: Callable[..., Any], **kwargs: Any) -> Any:
    """Call an integrator init, leaving out dt where it takes none (e.g. nve_init)."""
    if "dt" not in inspect.signature(init_fn).parameters:
        kwargs.pop("dt", None)
    return init_fn(**kwargs)
