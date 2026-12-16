"""Physical validation tests for torch-sim MD integrators.

Uses the physical_validation library (https://github.com/shirtsgroup/physical_validation)
to verify that integrators produce physically correct results. These tests require CUDA
and are long-running. Run with:

    uv run pytest -m physical_validation -v

Options:
    --validation-plots          Save plots to tests/physical_validation_data/plots/
    --clean-validation-data     Delete saved validation data before running

Run a specific integrator:

    uv run pytest -m physical_validation -v -k "nvt_langevin"

Tested integrators:

    NVT:
        - nvt_langevin
        - nvt_nose_hoover
        - nvt_vrescale

    NPT:
        - npt_langevin_anisotropic (independent per-dimension strain,
          like LAMMPS couple=none)
        - npt_langevin_isotropic (isotropic logarithmic strain)
        - npt_langevin_triclinic (lengths and angles)
        - npt_nose_hoover with cell_dof isotropic and triclinic
        - npt_crescale_isotropic
        - npt_crescale_triclinic

Clean up saved data programmatically:

    from tests.test_physical_validation import clean_validation_data
    clean_validation_data()
"""

import shutil
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from ase.build import bulk
from numpy.typing import NDArray

import torch_sim as ts
from torch_sim.integrators.npt import npt_crescale_triclinic_average_step
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.units import MetalUnits


physical_validation = pytest.importorskip("physical_validation")

if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

# ---------------------------------------------------------------------------
# Device & dtype — CUDA required
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda")
DTYPE = torch.float64

# ---------------------------------------------------------------------------
# LJ Argon parameters
# ---------------------------------------------------------------------------
SIGMA = 3.405
EPSILON = 0.0104
CUTOFF = 2.5 * SIGMA

# ---------------------------------------------------------------------------
# Simulation parameters (matched to fast_integrator_tests_batch)
# ---------------------------------------------------------------------------
TIMESTEP_PS = 0.005
N_STEPS_NVT = 10_000
N_STEPS_NPT = 10_000
N_EQUILIBRATION_NVT = 4_000
N_EQUILIBRATION_NPT = 5_000
LOG_EVERY = 5

# Ensemble check temperatures and pressures (matched to fast_integrator_tests_batch)
TEMPERATURES = [58.3, 60.0]
EXTERNAL_PRESSURE = 0.0
PRESSURE_SWEEP_TEMP = 60.0
PRESSURE_SWEEP_BAR = 90.0
PRESSURE_SWEEP_EVA3 = PRESSURE_SWEEP_BAR * float(MetalUnits.pressure)

# Physical validation thresholds (in sigma units)
KE_SIGMA_WARNING = 2.0
KE_SIGMA_THRESHOLD = 3.0
ENSEMBLE_SIGMA_WARNING = 2.0
ENSEMBLE_SIGMA_THRESHOLD = 3.0

NVT_INTEGRATORS = ["nvt_langevin", "nvt_nose_hoover", "nvt_vrescale"]
NPT_INTEGRATORS = [
    "npt_langevin_anisotropic",
    "npt_langevin_isotropic",
    "npt_langevin_triclinic",
    "npt_nose_hoover_isotropic",
    "npt_nose_hoover_triclinic",
    "npt_crescale_isotropic",
    "npt_crescale_triclinic",
]

# Data & plot directories
DATA_DIR = Path(__file__).parent / "physical_validation_data"
PLOTS_DIR = DATA_DIR / "plots"

RunData = dict[str, NDArray[np.floating] | float | int | str]

torch.set_num_threads(4)


# ---------------------------------------------------------------------------
# Cleanup utility
# ---------------------------------------------------------------------------
def clean_validation_data() -> None:
    """Delete all saved physical validation data and plots."""
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
        print(f"Removed {DATA_DIR}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _to_kt(temperature_K: float) -> float:
    return temperature_K * float(MetalUnits.temperature)


def _to_dt(timestep_ps: float) -> float:
    return timestep_ps * float(MetalUnits.time)


def _save_run_data(data: RunData, label: str) -> Path:
    """Save run data to a .npz file and return the path."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{label}.npz"
    # ty matches **data against savez(allow_pickle=), which no RunData key is named
    np.savez(path, **data)  # ty: ignore[invalid-argument-type]
    return path


def _get_plot_path(request: pytest.FixtureRequest, name: str) -> str | None:
    """Return plot file path if --validation-plots is enabled, else None."""
    if not request.config.getoption("--validation-plots", default=False):
        return None
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    return str(PLOTS_DIR / f"{name}.png")


def _pressure_to_bar(p_eva3: float) -> float:
    """Convert eV/Ang^3 to bar."""
    return p_eva3 / float(MetalUnits.pressure)


# ---------------------------------------------------------------------------
# Helpers: unit data, model, structure
# ---------------------------------------------------------------------------
def _make_unit_data() -> physical_validation.data.UnitData:
    """Create UnitData for torch-sim's MetalUnits system."""
    return physical_validation.data.UnitData(
        kb=float(MetalUnits.temperature),  # k_B in eV/K = 8.617e-5
        energy_str="eV",
        energy_conversion=96.485,  # Convert to kJ/mol
        length_str="Ang",
        length_conversion=1e-1,  # Convert to nm
        volume_str="Ang^3",
        volume_conversion=1e-3,  # Convert to nm^3
        temperature_str="K",
        temperature_conversion=1.0,
        pressure_str="bar",
        pressure_conversion=1.0,
        time_str="ps",
        time_conversion=1.0,
    )


def _make_lj_model(*, compute_stress: bool = False) -> LennardJonesModel:
    """Create a Lennard-Jones model for Argon."""
    return LennardJonesModel(
        sigma=SIGMA,
        epsilon=EPSILON,
        device=DEVICE,
        dtype=DTYPE,
        compute_forces=True,
        compute_stress=compute_stress,
        cutoff=CUTOFF,
    )


def _make_ar_supercell(
    repeat: tuple[int, int, int] = (8, 8, 8),
) -> ts.SimState:
    """Create an FCC Argon supercell SimState."""
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat(repeat)
    return ts.io.atoms_to_state(atoms, DEVICE, DTYPE)


# ---------------------------------------------------------------------------
# Integrators (params matched to fast_integrator_tests_batch)
# ---------------------------------------------------------------------------
StepFn = Callable[..., ts.SimState]


def _nvt_integrator(
    integrator_name: str, model: LennardJonesModel, kT: float, dt: float
) -> tuple[StepFn, StepFn]:
    """Return the (init, step) functions of an NVT integrator."""
    if integrator_name == "nvt_langevin":
        return (
            partial(ts.nvt_langevin_init, model=model, kT=kT),
            partial(ts.nvt_langevin_step, model=model, dt=dt, kT=kT, gamma=1 / (50 * dt)),
        )
    if integrator_name == "nvt_nose_hoover":
        return (
            partial(ts.nvt_nose_hoover_init, model=model, kT=kT, dt=dt, tau=10 * dt),
            partial(ts.nvt_nose_hoover_step, model=model, dt=dt, kT=kT),
        )
    if integrator_name == "nvt_vrescale":
        return (
            partial(ts.nvt_vrescale_init, model=model, kT=kT),
            partial(ts.nvt_vrescale_step, model=model, dt=dt, kT=kT, tau=10 * dt),
        )
    raise ValueError(f"Unknown NVT integrator: {integrator_name}")


def _npt_integrator(
    integrator_name: str,
    model: LennardJonesModel,
    kT: float,
    dt: torch.Tensor,
    external_pressure: torch.Tensor,
) -> tuple[StepFn, StepFn]:
    """Return the (init, step) functions of an NPT integrator."""
    step_kwargs = {
        "model": model,
        "dt": dt,
        "kT": kT,
        "external_pressure": external_pressure,
    }
    langevin_kwargs = {
        "alpha": 1 / (5 * dt),
        "cell_alpha": 1 / (30 * dt),
        "b_tau": 300 * dt,
    }
    if integrator_name == "npt_langevin_anisotropic":
        return (
            partial(
                ts.npt_langevin_anisotropic_init,
                model=model,
                kT=kT,
                dt=dt,
                **langevin_kwargs,
            ),
            partial(ts.npt_langevin_anisotropic_step, **step_kwargs),
        )
    if integrator_name == "npt_langevin_isotropic":
        return (
            partial(
                ts.npt_langevin_isotropic_init,
                model=model,
                kT=kT,
                dt=dt,
                **langevin_kwargs,
            ),
            partial(ts.npt_langevin_isotropic_step, **step_kwargs),
        )
    if integrator_name == "npt_langevin_triclinic":
        return (
            partial(
                ts.npt_langevin_triclinic_init,
                model=model,
                kT=kT,
                dt=dt,
                **langevin_kwargs,
            ),
            partial(ts.npt_langevin_triclinic_step, **step_kwargs),
        )
    if integrator_name.startswith("npt_nose_hoover"):
        cell_dof: Any = integrator_name.removeprefix("npt_nose_hoover_")
        return (
            partial(
                ts.npt_nose_hoover_init,
                model=model,
                kT=kT,
                dt=dt,
                cell_dof=cell_dof,
                t_tau=10 * dt,
                b_tau=100 * dt,
            ),
            partial(ts.npt_nose_hoover_step, **step_kwargs),
        )
    crescale_steps = {
        "npt_crescale_isotropic": ts.npt_crescale_isotropic_step,
        "npt_crescale_triclinic": npt_crescale_triclinic_average_step,
    }
    if integrator_name in crescale_steps:
        return (
            partial(
                ts.npt_crescale_init,
                model=model,
                kT=kT,
                dt=dt,
                tau_p=3 * dt,
                isothermal_compressibility=1e-6 / MetalUnits.pressure,
            ),
            partial(crescale_steps[integrator_name], **step_kwargs, tau=1 * dt),
        )
    raise ValueError(f"Unknown NPT integrator: {integrator_name}")


def _sample(
    state: ts.SimState,
    step_fn: StepFn,
    n_steps: int,
    n_equilibration: int,
    log_every: int,
) -> dict[str, NDArray[np.floating]]:
    """Equilibrate, then log energies and volume every log_every production steps."""
    for _ in range(n_equilibration):
        state = step_fn(state=state)

    samples: dict[str, list[float]] = {
        "kinetic_energy": [],
        "potential_energy": [],
        "total_energy": [],
        "volumes": [],
    }
    for idx in range(n_steps):
        state = step_fn(state=state)
        if (idx + 1) % log_every == 0:
            ke = float(ts.calc_kinetic_energy(masses=state.masses, momenta=state.momenta))
            pe = float(state.energy.sum())
            cell = state.cell[0].detach().cpu().numpy()
            samples["kinetic_energy"].append(ke)
            samples["potential_energy"].append(pe)
            samples["total_energy"].append(ke + pe)
            samples["volumes"].append(float(np.abs(np.linalg.det(cell))))
    return {key: np.array(values) for key, values in samples.items()}


def _run_nvt(
    integrator_name: str,
    sim_state: ts.SimState,
    model: LennardJonesModel,
    temperature: float,
    timestep_ps: float = TIMESTEP_PS,
    n_steps: int = N_STEPS_NVT,
    n_equilibration: int = N_EQUILIBRATION_NVT,
    log_every: int = LOG_EVERY,
    seed: int = 42,
) -> RunData:
    """Run an NVT simulation with the specified integrator."""
    dt = _to_dt(timestep_ps)
    init_fn, step_fn = _nvt_integrator(integrator_name, model, _to_kt(temperature), dt)
    sim_state = sim_state.clone()
    sim_state.rng = seed
    samples = _sample(
        init_fn(state=sim_state), step_fn, n_steps, n_equilibration, log_every
    )
    del samples["volumes"]  # constant, taken from the initial cell
    cell = sim_state.cell[0].detach().cpu().numpy()
    return {
        **samples,
        "volume": float(np.abs(np.linalg.det(cell))),
        "masses": sim_state.masses.detach().cpu().numpy(),
        "dt_internal": dt,
        "natoms": sim_state.n_atoms,
        "target_temperature": temperature,
        "timestep_ps": timestep_ps,
        "integrator": integrator_name,
    }


def _run_npt(
    integrator_name: str,
    sim_state: ts.SimState,
    model: LennardJonesModel,
    temperature: float,
    external_pressure: float = EXTERNAL_PRESSURE,
    timestep_ps: float = TIMESTEP_PS,
    n_steps: int = N_STEPS_NPT,
    n_equilibration: int = N_EQUILIBRATION_NPT,
    log_every: int = LOG_EVERY,
    seed: int = 42,
) -> RunData:
    """Run an NPT simulation with the specified integrator."""
    dt = torch.tensor(_to_dt(timestep_ps), device=DEVICE, dtype=DTYPE)
    ext_p = torch.tensor(external_pressure, device=DEVICE, dtype=DTYPE)
    init_fn, step_fn = _npt_integrator(
        integrator_name, model, _to_kt(temperature), dt, ext_p
    )
    sim_state = sim_state.clone()
    sim_state.rng = seed
    samples = _sample(
        init_fn(state=sim_state), step_fn, n_steps, n_equilibration, log_every
    )
    return {
        **samples,
        "masses": sim_state.masses.detach().cpu().numpy(),
        "dt_internal": float(dt),
        "natoms": sim_state.n_atoms,
        "target_temperature": temperature,
        "external_pressure": external_pressure,
        "timestep_ps": timestep_ps,
        "integrator": integrator_name,
    }


def _run(
    integrator_name: str,
    temperature: float,
    seed: int,
    external_pressure: float = EXTERNAL_PRESSURE,
) -> RunData:
    """Run an NVT or NPT integrator on the 8x8x8 Ar supercell."""
    sim_state = _make_ar_supercell(repeat=(8, 8, 8))
    if integrator_name in NVT_INTEGRATORS:
        return _run_nvt(
            integrator_name, sim_state, _make_lj_model(), temperature, seed=seed
        )
    return _run_npt(
        integrator_name,
        sim_state,
        _make_lj_model(compute_stress=True),
        temperature=temperature,
        external_pressure=external_pressure,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# SimulationData builder
# ---------------------------------------------------------------------------
def _build_simulation_data(
    run_data: RunData, temperature: float, pressure: float | None = None
) -> physical_validation.data.SimulationData:
    """Build physical_validation SimulationData of an NVT run, or NPT if pressure.

    ``pressure`` is in eV/Ang^3, like the integrators' ``external_pressure``.
    """
    system = physical_validation.data.SystemData(
        natoms=run_data["natoms"],
        nconstraints=0,
        ndof_reduction_tra=3,
        ndof_reduction_rot=0,
        mass=run_data["masses"],
    )
    energies = {
        key: run_data[key]
        for key in ("kinetic_energy", "potential_energy", "total_energy")
    }
    if pressure is None:
        ensemble_data = physical_validation.data.EnsembleData(
            ensemble="NVT",
            natoms=run_data["natoms"],
            volume=run_data["volume"],
            temperature=temperature,
        )
        observables = physical_validation.data.ObservableData(**energies)
    else:
        ensemble_data = physical_validation.data.EnsembleData(
            ensemble="NPT",
            natoms=run_data["natoms"],
            pressure=_pressure_to_bar(pressure),
            temperature=temperature,
        )
        observables = physical_validation.data.ObservableData(
            **energies, volume=run_data["volumes"]
        )
    return physical_validation.data.SimulationData(
        units=_make_unit_data(),
        dt=run_data["timestep_ps"],
        system=system,
        ensemble=ensemble_data,
        observables=observables,
    )


def _check_sigmas(
    label: str, sigmas: dict[str, float], warn_at: float, fail_at: float
) -> None:
    """Warn on deviations above warn_at sigma and fail above fail_at sigma."""
    for name, sigma in sigmas.items():
        if abs(sigma) > warn_at:
            warnings.warn(
                f"[{label}] {name} = {sigma:.2f} sigma exceeds {warn_at} sigma "
                "warning threshold",
                stacklevel=2,
            )
        assert abs(sigma) < fail_at, f"[{label}] {name} = {sigma:.2f} sigma"


def _check_ensemble(
    integrator_name: str,
    data_low: physical_validation.data.SimulationData,
    data_high: physical_validation.data.SimulationData,
    plot_path: str | None,
    label: str = "Ensemble",
) -> None:
    """Check the Boltzmann weight ratio of two state points within threshold sigma."""
    kwargs = {"filename": plot_path} if plot_path else {}
    quantiles = physical_validation.ensemble.check(
        data_low,
        data_high,
        total_energy=True,
        data_is_uncorrelated=True,
        verbosity=0,
        **kwargs,
    )
    _check_sigmas(
        integrator_name,
        {f"{label} quantile {idx}": quant for idx, quant in enumerate(quantiles)},
        ENSEMBLE_SIGMA_WARNING,
        ENSEMBLE_SIGMA_THRESHOLD,
    )


# ===========================================================================
# Session fixture: cleanup saved data
# ===========================================================================
@pytest.fixture(autouse=True, scope="session")
def _manage_validation_data(request: pytest.FixtureRequest) -> None:
    """Clean data directory if --clean-validation-data is set."""
    if request.config.getoption("--clean-validation-data", default=False):
        clean_validation_data()


# ===========================================================================
# Tests
# ===========================================================================
@pytest.mark.physical_validation
@pytest.mark.parametrize("integrator_name", NVT_INTEGRATORS + NPT_INTEGRATORS)
def test_ke_distribution(integrator_name: str, request: pytest.FixtureRequest) -> None:
    """KE follows the Maxwell-Boltzmann distribution."""
    temperature = TEMPERATURES[1]
    run_data = _run(integrator_name, temperature, seed=42)
    _save_run_data(run_data, f"{integrator_name}_T{temperature:.1f}K_ke")

    ensemble = "npt" if integrator_name in NPT_INTEGRATORS else "nvt"
    if ensemble == "npt":  # KE check uses the NVT builder at the mean volume
        volumes = run_data["volumes"]
        assert isinstance(volumes, np.ndarray)
        run_data = {**run_data, "volume": float(np.mean(volumes))}
    data = _build_simulation_data(run_data, temperature)
    plot_path = _get_plot_path(request, f"{integrator_name}_{ensemble}_ke")

    kwargs = {"filename": plot_path} if plot_path else {}
    d_mean, d_width = physical_validation.kinetic_energy.distribution(
        data, strict=False, verbosity=0, **kwargs
    )
    _check_sigmas(
        integrator_name,
        {"KE mean deviation": d_mean, "KE width deviation": d_width},
        KE_SIGMA_WARNING,
        KE_SIGMA_THRESHOLD,
    )


@pytest.mark.physical_validation
@pytest.mark.parametrize("integrator_name", NVT_INTEGRATORS + NPT_INTEGRATORS)
def test_ensemble_check(integrator_name: str, request: pytest.FixtureRequest) -> None:
    """Ensemble is valid at two temperatures, both in the solid phase."""
    # Both temperatures sit below the LJ Ar melting point (~84 K): the solid-liquid
    # transition gives non-overlapping NPT energy distributions
    temp_low, temp_high = TEMPERATURES
    run_low = _run(integrator_name, temp_low, seed=42)
    run_high = _run(integrator_name, temp_high, seed=123)
    _save_run_data(run_low, f"{integrator_name}_T{temp_low:.1f}K_ens")
    _save_run_data(run_high, f"{integrator_name}_T{temp_high:.1f}K_ens")

    is_npt = integrator_name in NPT_INTEGRATORS
    pressure = EXTERNAL_PRESSURE if is_npt else None
    plot_name = "npt_ens_temp" if is_npt else "nvt_ens"
    _check_ensemble(
        integrator_name,
        _build_simulation_data(run_low, temp_low, pressure),
        _build_simulation_data(run_high, temp_high, pressure),
        _get_plot_path(request, f"{integrator_name}_{plot_name}"),
    )


@pytest.mark.physical_validation
@pytest.mark.parametrize("integrator_name", NPT_INTEGRATORS)
def test_npt_pressure_ensemble_check(
    integrator_name: str, request: pytest.FixtureRequest
) -> None:
    """NPT ensemble is valid at two pressures at fixed temperature."""
    temp = PRESSURE_SWEEP_TEMP
    p_low, p_high = EXTERNAL_PRESSURE, PRESSURE_SWEEP_EVA3
    run_low = _run(integrator_name, temp, seed=42, external_pressure=p_low)
    run_high = _run(integrator_name, temp, seed=123, external_pressure=p_high)
    _save_run_data(run_low, f"{integrator_name}_T{temp:.1f}K_P0bar")
    _save_run_data(
        run_high, f"{integrator_name}_T{temp:.1f}K_P{PRESSURE_SWEEP_BAR:.0f}bar"
    )

    _check_ensemble(
        integrator_name,
        _build_simulation_data(run_low, temp, p_low),
        _build_simulation_data(run_high, temp, p_high),
        _get_plot_path(request, f"{integrator_name}_npt_ens_press"),
        label="Pressure ensemble",
    )
