# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "ase",
# ]
# ///
"""Scaling benchmarks for static, relax, NVE, and NVT.

Example:
    uv run --with-editable ".[mace]" examples/benchmarking/scaling.py
"""

import os
import time
from collections.abc import Callable
from typing import Any

import torch
from ase.build import bulk
from mace.calculators.foundations_models import mace_mp

import torch_sim as ts
from torch_sim.models.mace import MaceModel
from torch_sim.telemetry import configure_logging, get_logger


configure_logging(log_file="scaling.log")
log = get_logger(name="scaling")

SMOKE_TEST = os.getenv("CI") is not None
device = torch.device("cuda" if torch.cuda.is_available() and not SMOKE_TEST else "cpu")

if SMOKE_TEST:
    N_STRUCTURES_STATIC = [1, 1, 1, 1, 10, 100]
    N_STRUCTURES_DYNAMIC = [1, 10]  # relax, NVE and NVT
else:
    N_STRUCTURES_STATIC = [1, 1, 1, 1, 10, 100, 500, 1000, 2500, 5000]
    N_STRUCTURES_DYNAMIC = [1, 10, 100, 500]
RELAX_STEPS = 10
MD_STEPS = 10


def time_runs(
    label: str, n_structures_list: list[int], run: Callable[[list[Any]], object]
) -> None:
    """Time run() on n copies of the base structure for each n and log the timings."""
    for n_structures in n_structures_list:
        structures = [mgo_atoms] * n_structures
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run(structures)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        log.info(f"  n={n_structures} {label}_time={elapsed:.6f}s")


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


mgo_atoms = bulk(name="MgO", crystalstructure="rocksalt", a=4.21, cubic=True)
model = MaceModel(
    model=mace_mp(
        model="medium-mpa-0",
        return_raw_model=True,
        default_dtype="float64",
        device=str(device),
    ),
    device=device,
    compute_forces=True,
    compute_stress=True,
    dtype=torch.float64,
    enable_cueq=False,
)
batcher_kwargs: dict[str, Any] = {
    "model": model,
    "max_memory_scaler": 400_000,
    "memory_scales_with": "n_atoms_x_density",
}

log.info("=== Static benchmark ===")
static_batcher = ts.BinningAutoBatcher(**batcher_kwargs)
time_runs(
    "static",
    N_STRUCTURES_STATIC,
    lambda structures: ts.static(structures, model, autobatcher=static_batcher),
)

log.info("=== Relax benchmark ===")
relax_batcher = ts.InFlightAutoBatcher(**batcher_kwargs)
time_runs(
    f"relax_{RELAX_STEPS}",
    N_STRUCTURES_DYNAMIC,
    lambda structures: ts.optimize(
        system=structures,
        model=model,
        optimizer=ts.Optimizer.fire,
        cell_filter=ts.CellFilter.frechet,
        cell_strain=ts.CellStrain.hydrostatic,
        max_steps=RELAX_STEPS,
        convergence_fn=ts.generate_force_convergence_fn(
            force_tol=1e-3, include_cell_forces=True
        ),
        autobatcher=relax_batcher,
    ),
)

log.info("=== NVE benchmark ===")
time_runs("nve", N_STRUCTURES_DYNAMIC, md_run(ts.Integrator.nve))

log.info("=== NVT benchmark ===")
time_runs("nvt", N_STRUCTURES_DYNAMIC, md_run(ts.Integrator.nvt_nose_hoover))
