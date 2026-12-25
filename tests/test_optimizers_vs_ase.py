import traceback
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from ase.filters import FrechetCellFilter, UnitCellFilter
from ase.optimize import BFGS as ASE_BFGS
from ase.optimize import FIRE
from ase.optimize import LBFGS as ASE_LBFGS
from pymatgen.core.structure_matcher import StructureMatcher

import torch_sim as ts
from tests.conftest import DEVICE, DTYPE, MACE_WARNINGS, ignore_import_warnings


with ignore_import_warnings(*MACE_WARNINGS) as warning_marks:
    try:
        from mace.calculators.foundations_models import mace_mp

        from torch_sim.models.mace import MaceModel
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
        pytest.skip(
            f"MACE not installed: {traceback.format_exc()}", allow_module_level=True
        )


if TYPE_CHECKING:
    from mace.calculators import MACECalculator

# runs step to fixed checkpoints to compare trajectories, not to convergence
pytestmark = [
    pytest.mark.filterwarnings("ignore:.*reached the maximum number of steps"),
    *warning_marks,
]


@pytest.fixture
def ts_mace_mpa() -> MaceModel:
    """MACE-MP small in float64 for tight optimizer comparisons."""
    raw_mace = mace_mp(
        model="small", return_raw_model=True, device="cpu", default_dtype="float64"
    )
    return MaceModel(
        model=raw_mace,
        device=DEVICE,
        dtype=torch.float64,
        compute_forces=True,
        compute_stress=True,
    )


@pytest.fixture
def ase_mace_mpa() -> "MACECalculator":
    """ASE calculator of the same float64 MACE-MP small model."""
    return mace_mp(model="small", device=str(DEVICE), default_dtype="float64")


def _compare_ase_and_ts_states(
    state: ts.SimState,
    filtered_ase_atoms: FrechetCellFilter | UnitCellFilter,
    tolerances: dict[str, float],
    test_id: str,
    *,
    compare_structure: bool = True,
) -> None:
    ts_energy = state.energy.item()
    ts_force_max = torch.norm(state.forces, dim=-1).max().item()
    ase_atoms = filtered_ase_atoms.atoms
    ase_energy = ase_atoms.get_potential_energy()
    ase_force_max = np.linalg.norm(ase_atoms.get_forces(), axis=-1).max()

    energy_diff = abs(ts_energy - ase_energy)
    assert energy_diff < tolerances["energy"], (
        f"{test_id}: Final energies differ significantly: torch-sim={ts_energy:.6f}, "
        f"ASE={ase_energy:.6f}, Diff={energy_diff:.2e}"
    )
    force_max_diff = abs(ts_force_max - ase_force_max)
    assert force_max_diff < tolerances["force_max"], (
        f"{test_id}: Max forces differ significantly: torch-sim={ts_force_max:.4f}, "
        f"ASE={ase_force_max:.4f}, Diff={force_max_diff:.2e}"
    )

    if compare_structure:
        structure_matcher = StructureMatcher(
            ltol=tolerances["lattice_tol"],
            stol=tolerances["site_tol"],
            angle_tol=tolerances["angle_tol"],
            scale=False,
        )
        ts_structure = ts.io.state_to_structures(state)[0]
        ase_state = ts.io.atoms_to_state(
            ase_atoms, device=state.device, dtype=state.dtype
        )
        ase_structure = ts.io.state_to_structures(ase_state)[0]
        assert structure_matcher.fit(ts_structure, ase_structure), (
            f"{test_id}: Structures do not match according to StructureMatcher\n"
            f"{ts_structure=}\n{ase_structure=}"
        )


# Cell filter: matching ASE filter
ASE_FILTERS = {
    ts.CellFilter.frechet: FrechetCellFilter,
    ts.CellFilter.unit: UnitCellFilter,
}
# Optimizer: (ASE optimizer, its kwargs, ts optimizer kwargs)
ASE_OPTIMIZERS: dict[ts.Optimizer, tuple[type, dict, dict[str, Any]]] = {
    ts.Optimizer.fire: (FIRE, {}, {"fire_flavor": "ase_fire"}),
    ts.Optimizer.bfgs: (ASE_BFGS, {"alpha": 70.0}, {}),
    ts.Optimizer.lbfgs: (
        ASE_LBFGS,
        {"alpha": 70.0, "damping": 1.0},
        {"alpha": 70.0, "step_size": 1.0, "max_step": 0.2},
    ),
}
TOLERANCES = {
    "energy": 1e-2,
    "force_max": 5e-2,
    "lattice_tol": 3e-2,
    "site_tol": 3e-2,
    "angle_tol": 1e-1,
}
# Structure fixture: (checkpoints, force_tol, tolerances)
STRUCTURES = {
    "rattled_sio2_sim_state": ([1, 33, 66, 100], 0.02, TOLERANCES),
    "osn2_sim_state": ([1, 16, 33, 50], 0.02, TOLERANCES),
    "distorted_fcc_al_conventional_sim_state": (
        [1, 33, 66, 100],
        0.01,
        TOLERANCES | {"angle_tol": 5e-1},
    ),
}


@pytest.mark.parametrize("cell_filter", ASE_FILTERS, ids=["frechet", "unit"])
@pytest.mark.parametrize("sim_state_fixture_name", STRUCTURES)
@pytest.mark.parametrize("optimizer", ASE_OPTIMIZERS, ids=["fire", "bfgs", "lbfgs"])
def test_optimizer_vs_ase(
    optimizer: ts.Optimizer,
    sim_state_fixture_name: str,
    cell_filter: ts.CellFilter,
    ts_mace_mpa: MaceModel,
    ase_mace_mpa: "MACECalculator",
    request: pytest.FixtureRequest,
) -> None:
    """torch-sim optimizers with cell filters match ASE at multiple checkpoints."""
    checkpoints, force_tol, tolerances = STRUCTURES[sim_state_fixture_name]
    is_fire = optimizer == ts.Optimizer.fire
    if is_fire and sim_state_fixture_name == "rattled_sio2_sim_state":
        # FIRE + cell filter trajectories diverge transiently at mid checkpoints, with
        # larger force deviations while energy and structure still match
        tolerances = tolerances | {"energy": 2e-2, "force_max": 2.5e-1}
    ase_optimizer_cls, ase_kwargs, optimizer_kwargs = ASE_OPTIMIZERS[optimizer]
    test_id = request.node.callspec.id
    state = request.getfixturevalue(sim_state_fixture_name).clone()

    ase_atoms = ts.io.state_to_atoms(
        state.clone().to(dtype=DTYPE, device=ts_mace_mpa.device)
    )[0]
    ase_atoms.calc = ase_mace_mpa
    filtered_ase_atoms = ASE_FILTERS[cell_filter](ase_atoms)
    ase_optimizer = ase_optimizer_cls(filtered_ase_atoms, logfile=None, **ase_kwargs)
    convergence_fn = ts.generate_force_convergence_fn(
        force_tol=force_tol, include_cell_forces=True
    )

    results = ts_mace_mpa(state)
    ts_initial = state.clone()
    ts_initial.atom_extras["forces"] = results["forces"]
    ts_initial.system_extras["energy"] = results["energy"]
    ase_mace_mpa.calculate(ase_atoms)
    _compare_ase_and_ts_states(
        ts_initial, filtered_ase_atoms, tolerances, f"{test_id} (Initial)"
    )

    last_step = 0
    settings: dict[str, Any] = {"cell_filter": cell_filter, **optimizer_kwargs}
    for checkpoint in checkpoints:
        steps = checkpoint - last_step
        state = ts.optimize(
            system=state,
            model=ts_mace_mpa,
            optimizer=optimizer,
            max_steps=steps,
            convergence_fn=convergence_fn,
            steps_between_swaps=1,
            **(settings if last_step == 0 else {}),  # later chunks resume the state
        )
        ase_optimizer.run(fmax=force_tol, steps=steps)

        # FIRE structures can diverge transiently, so only its final one is compared
        _compare_ase_and_ts_states(
            state,
            filtered_ase_atoms,
            tolerances,
            f"{test_id} (Step {checkpoint})",
            compare_structure=not is_fire or checkpoint == checkpoints[-1],
        )
        last_step = checkpoint


@pytest.mark.parametrize(
    ("steps", "position_atol", "cell_atol"),
    [(5, 1e-10, 1e-11), (10, 1e-10, 5e-11)],
    ids=["5-steps", "past-first-alpha-decay"],
)
def test_fire_frechet_matches_ase_strict(
    steps: int,
    position_atol: float,
    cell_atol: float,
    ts_mace_mpa: MaceModel,
    ase_mace_mpa: "MACECalculator",
    rattled_ar_supercell_stretched_sim_state: ts.SimState,
) -> None:
    """The first FIRE steps on a stretched, rattled Ar supercell match ASE tightly."""
    initial_sim_state = rattled_ar_supercell_stretched_sim_state
    state = ts.fire_init(
        initial_sim_state.clone(), ts_mace_mpa, cell_filter=ts.CellFilter.frechet
    )

    ase_atoms = ts.io.state_to_atoms(
        initial_sim_state.clone().to(dtype=DTYPE, device=ts_mace_mpa.device)
    )[0]
    ase_atoms.calc = ase_mace_mpa
    filtered_ase_atoms = FrechetCellFilter(ase_atoms)
    ase_optimizer = FIRE(filtered_ase_atoms, logfile=None)

    for step in range(1, steps + 1):
        state = ts.fire_step(state, ts_mace_mpa)
        ase_optimizer.run(fmax=0.02, steps=1)

        ase_positions = torch.as_tensor(
            filtered_ase_atoms.atoms.get_positions(),
            device=state.device,
            dtype=state.dtype,
        )
        ase_cell = torch.as_tensor(
            filtered_ase_atoms.atoms.get_cell().array,
            device=state.device,
            dtype=state.dtype,
        )
        torch.testing.assert_close(
            state.positions,
            ase_positions,
            rtol=0.0,
            atol=position_atol,
            msg=f"position trajectories diverged at FIRE step {step}",
        )
        torch.testing.assert_close(
            state.cell[0].mT,
            ase_cell,
            rtol=0.0,
            atol=cell_atol,
            msg=f"cell trajectories diverged at FIRE step {step}",
        )
