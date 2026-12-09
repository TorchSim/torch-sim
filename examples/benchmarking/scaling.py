# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ase",
#   "pymatgen",
# ]
# ///
"""Scaling benchmarks for static, relax, NVE, and NVT.

Example:
    uv run --with ".[mace]" examples/benchmarking/scaling.py
"""

# %%

import os
import time
from collections.abc import Callable
from typing import Any

import torch
from ase.build import bulk
from mace.calculators.foundations_models import mace_mp
from pymatgen.io.ase import AseAtomsAdaptor

import torch_sim as ts
from torch_sim.models.mace import MaceModel
from torch_sim.telemetry import configure_logging, get_logger


configure_logging(log_file="8_benchmarking.log")
log = get_logger(name="8_benchmarking")

SMOKE_TEST = os.getenv("CI") is not None

device = torch.device(
    "cpu" if SMOKE_TEST else ("cuda" if torch.cuda.is_available() else "cpu")
)

# Shared constants
if SMOKE_TEST:
    N_STRUCTURES_STATIC = [1, 1, 1, 1, 10, 100]
    N_STRUCTURES_RELAX = [1, 10]
    N_STRUCTURES_NVE = [1, 10]
    N_STRUCTURES_NVT = [1, 10]
else:
    N_STRUCTURES_STATIC = [1, 1, 1, 1, 10, 100, 500, 1000, 2500, 5000]
    N_STRUCTURES_RELAX = [1, 10, 100, 500]
    N_STRUCTURES_NVE = [1, 10, 100, 500]
    N_STRUCTURES_NVT = [1, 10, 100, 500]

RELAX_STEPS = 10
MD_STEPS = 10
MAX_MEMORY_SCALER = 400_000
MEMORY_SCALES_WITH = "n_atoms_x_density"


def load_mace_model(device: torch.device) -> MaceModel:
    """Load MACE model for benchmarking."""
    loaded_model = mace_mp(
        model="medium-mpa-0",
        return_raw_model=True,
        default_dtype="float64",
        device=str(device),
    )
    return MaceModel(
        model=loaded_model,
        device=device,
        compute_forces=True,
        compute_stress=True,
        dtype=torch.float64,
        enable_cueq=False,
    )


def time_runs(
    label: str, n_structures_list: list[int], run: Callable[[list[Any]], object]
) -> list[float]:
    """Time run() on n copies of the base structure for each n; return timings."""
    times: list[float] = []
    for n in n_structures_list:
        structures = [base_structure] * n
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run(structures)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        log.info(f"  n={n} {label}_time={elapsed:.6f}s")
    return times


def md_run(integrator: ts.Integrator) -> Callable[[list[Any]], object]:
    """MD_STEPS of MD with a fresh binning autobatcher per call."""
    return lambda structures: ts.integrate(
        system=structures,
        model=model,
        integrator=integrator,
        n_steps=MD_STEPS,
        temperature=300.0,
        timestep=0.002,
        autobatcher=ts.BinningAutoBatcher(**batcher_kwargs),
    )


# Setup
mgo_ase = bulk(name="MgO", crystalstructure="rocksalt", a=4.21, cubic=True)
base_structure = AseAtomsAdaptor.get_structure(atoms=mgo_ase)

# Load model once
model = load_mace_model(device)
batcher_kwargs: dict[str, Any] = {
    "model": model,
    "max_memory_scaler": MAX_MEMORY_SCALER,
    "memory_scales_with": MEMORY_SCALES_WITH,
}

# Run all benchmarks
log.info("=== Static benchmark ===")
static_batcher = ts.BinningAutoBatcher(**batcher_kwargs)
static_times = time_runs(
    "static",
    N_STRUCTURES_STATIC,
    lambda structures: ts.static(structures, model, autobatcher=static_batcher),
)

log.info("=== Relax benchmark ===")
relax_batcher = ts.InFlightAutoBatcher(**batcher_kwargs)
relax_times = time_runs(
    f"relax_{RELAX_STEPS}",
    N_STRUCTURES_RELAX,
    lambda structures: ts.optimize(
        system=structures,
        model=model,
        optimizer=ts.optimizers.Optimizer.fire,
        init_kwargs={
            "cell_filter": ts.optimizers.cell_filters.CellFilter.frechet,
            "constant_volume": False,
            "hydrostatic_strain": True,
        },
        max_steps=RELAX_STEPS,
        convergence_fn=ts.runners.generate_force_convergence_fn(
            force_tol=1e-3,
            include_cell_forces=True,
        ),
        autobatcher=relax_batcher,
    ),
)

log.info("=== NVE benchmark ===")
nve_times = time_runs("nve", N_STRUCTURES_NVE, md_run(ts.Integrator.nve))

log.info("=== NVT benchmark ===")
nvt_times = time_runs("nvt", N_STRUCTURES_NVT, md_run(ts.Integrator.nvt_nose_hoover))
