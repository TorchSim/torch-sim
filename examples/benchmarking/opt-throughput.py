# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "ase",
#   "matbench-discovery",
#   "numpy",
#   "pandas",
#   "torch",
# ]
# ///
"""Optimization throughput benchmark on WBM initial structures.

Relaxes a random sample of WBM structures using torch-sim's LBFGS or FIRE
optimizer with a batched MACE model and reports throughput
in structures per minute.

Results are saved to benchmark_results/opt-mace-<optimizer>_<timestamp>.csv.

Example:
    uv run --with-editable ".[mace]" examples/benchmarking/opt-throughput.py \
        --optimizer lbfgs --n-structures 50
"""

import argparse
import gc
import json
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from ase import Atoms
from ase.filters import FrechetCellFilter, UnitCellFilter
from ase.optimize import FIRE, LBFGS

import torch_sim as ts


MODEL_NAME = "mace"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Optimization throughput benchmark on WBM structures.",
    )
    parser.add_argument(
        "--model-path",
        help="Path to model checkpoint. Downloads MACE-MP-0b small if omitted.",
    )
    parser.add_argument(
        "--optimizer",
        choices=["lbfgs", "fire"],
        default="lbfgs",
        help="Optimizer to benchmark.",
    )
    parser.add_argument(
        "--n-structures",
        type=int,
        default=100,
        help="Number of WBM structures to relax.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for WBM sampling."
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="Maximum optimizer steps per structure.",
    )
    parser.add_argument(
        "--f-max",
        type=float,
        default=0.05,
        help="Force convergence threshold (eV/Å).",
    )
    parser.add_argument(
        "--cell-filter",
        choices=["frechet", "unit", "none"],
        default="frechet",
        help="Cell filter for variable-cell relaxation. Use 'none' for fixed cell.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help='Torch device, e.g. "cuda" or "cpu".',
    )
    parser.add_argument(
        "--dtype", choices=["float32", "float64"], default="float64", help="Torch dtype."
    )
    parser.add_argument(
        "--max-atoms", type=int, default=5000, help="Max atoms per batch."
    )
    parser.add_argument(
        "--skip-ase", action="store_true", help="Skip the sequential ASE baseline."
    )
    parser.add_argument(
        "--ase-n-structures",
        type=int,
        default=10,
        help="Number of structures to relax with ASE (subset, since it is slow).",
    )
    return parser.parse_args()


def clear_gpu_memory() -> None:
    """Empty CUDA cache and run Python GC."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.synchronize()


def _sample_wbm_structures(n_structures: int, seed: int) -> list[Atoms]:
    """Fetch random WBM initial structures."""
    from matbench_discovery.data import DataFiles, ase_atoms_from_zip

    all_atoms = ase_atoms_from_zip(DataFiles.wbm_initial_atoms.path)
    np_rng = np.random.default_rng(seed=seed)
    indices = np_rng.choice(len(all_atoms), size=n_structures, replace=False)
    return [all_atoms[idx] for idx in indices.tolist()]


def _throughput_metrics(n_relaxed: int, n_converged: int, elapsed: float) -> dict:
    """Convergence and timing metrics shared by the ASE and torch-sim runs."""
    return {
        "n_relaxed": n_relaxed,
        "n_converged": n_converged,
        "converged_pct": round(100 * n_converged / n_relaxed, 1) if n_relaxed else 0,
        "total_s": round(elapsed, 3),
        "s_per_structure": round(elapsed / n_relaxed, 4) if n_relaxed else 0,
        "structures_per_min": round(n_relaxed / elapsed * 60, 2),
    }


def run_ase_optimization(
    structures: list[Atoms], calculator: Any, args: argparse.Namespace
) -> dict[str, Any]:
    """Run sequential ASE relaxation. Returns timing + convergence metrics."""
    optimizer_cls = {"lbfgs": LBFGS, "fire": FIRE}[args.optimizer]
    cell_filter_cls = {
        "frechet": FrechetCellFilter,
        "unit": UnitCellFilter,
        "none": None,
    }[args.cell_filter]

    n_converged = 0
    t0 = time.perf_counter()
    for initial_atoms in structures:
        atoms = initial_atoms.copy()
        atoms.calc = calculator
        system: Any = cell_filter_cls(atoms) if cell_filter_cls else atoms
        opt = optimizer_cls(system, logfile=os.devnull)
        n_converged += bool(opt.run(fmax=args.f_max, steps=args.max_steps))
    return _throughput_metrics(len(structures), n_converged, time.perf_counter() - t0)


def load_model(
    model_path: str | None, device: torch.device, dtype: torch.dtype
) -> tuple[Any, Any]:
    """Return (torchsim_model, ase_calculator)."""
    from mace.calculators.foundations_models import download_mace_mp_checkpoint, mace_mp

    from torch_sim.models.mace import MaceModel

    local_path = model_path or download_mace_mp_checkpoint("small-0b")  # MACE-MP-0b small
    model = MaceModel(model=local_path, device=device, dtype=dtype, enable_cueq=False)
    calculator = mace_mp(
        model=local_path,
        device=str(device),
        default_dtype=str(dtype).removeprefix("torch."),
        dispersion=False,
    )
    return model, calculator


def run_torchsim_optimization(
    sim_state: ts.SimState, model: Any, args: argparse.Namespace
) -> dict[str, Any]:
    """Run batched optimization and return timing + convergence metrics."""
    autobatcher = ts.InFlightAutoBatcher(
        model=model, memory_scales_with="n_atoms", max_memory_scaler=args.max_atoms
    )
    relax_cell = args.cell_filter != "none"
    init_kwargs: dict[str, Any] = (
        {"cell_filter": ts.CellFilter[args.cell_filter]} if relax_cell else {}
    )
    step_kwargs: dict[str, Any] = {}
    if args.optimizer == "lbfgs":  # ASE's LBFGS: fixed initial Hessian, memory of 100
        init_kwargs["alpha"] = 70.0
        step_kwargs["max_history"] = 100
    # Like ASE's cell filters, also converge the cell forces. ASE tests the atomic
    # forces times the deformation gradient, torch-sim the forces themselves, which
    # moves the last step of about 1 in 10 relaxations.
    convergence_fn = ts.generate_force_convergence_fn(
        force_tol=args.f_max, include_cell_forces=relax_cell
    )

    t0 = time.perf_counter()
    final_state = ts.optimize(
        system=sim_state,
        model=model,
        optimizer=ts.Optimizer[args.optimizer],
        max_steps=args.max_steps,
        convergence_fn=convergence_fn,
        steps_between_swaps=1,  # like ASE, test convergence after every step
        autobatcher=autobatcher,
        init_kwargs=init_kwargs,
        **step_kwargs,
    )
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    n_converged = int(convergence_fn(final_state).sum())
    return _throughput_metrics(final_state.n_systems, n_converged, elapsed)


def main() -> None:
    """Entry point."""
    args = parse_args()
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)

    print(
        f"Optimization throughput: {MODEL_NAME} / {args.optimizer} "
        f"on {args.n_structures} WBM structures ({device}, {args.dtype})"
    )

    print("Loading WBM structures...")
    t0 = time.perf_counter()
    structures = _sample_wbm_structures(args.n_structures, args.seed)
    load_s = time.perf_counter() - t0
    print(f"  Loaded {len(structures)} structures in {load_s:.2f}s")

    n_atoms_list = [len(atoms) for atoms in structures]
    print(
        f"  Atom count: min={min(n_atoms_list)}, "
        f"max={max(n_atoms_list)}, mean={np.mean(n_atoms_list):.1f}"
    )

    sim_state = ts.io.atoms_to_state(structures, device=device, dtype=dtype)
    print(f"Loading {MODEL_NAME} model...")
    model, calculator = load_model(args.model_path, device, dtype)

    ase_metrics: dict[str, Any] = {}
    if not args.skip_ase:
        n_ase = min(args.ase_n_structures, len(structures))
        print(
            f"Running ASE {args.optimizer.upper()} on {n_ase} structures "
            f"(cell_filter={args.cell_filter})..."
        )
        ase_metrics = run_ase_optimization(structures[:n_ase], calculator, args)
        print(
            f"  ASE: {ase_metrics['n_converged']}/{ase_metrics['n_relaxed']} converged "
            f"— {ase_metrics['structures_per_min']} structures/min"
        )
        clear_gpu_memory()

    print(
        f"Running torch-sim {args.optimizer.upper()} (max_steps={args.max_steps}, "
        f"f_max={args.f_max}, cell_filter={args.cell_filter})..."
    )
    ts_metrics = run_torchsim_optimization(sim_state, model, args)
    print(
        f"  torch-sim: {ts_metrics['n_converged']}/{ts_metrics['n_relaxed']} converged "
        f"— {ts_metrics['structures_per_min']} structures/min"
    )

    speedup = None
    if ase_metrics and ase_metrics["s_per_structure"] > 0:
        speedup = round(ase_metrics["s_per_structure"] / ts_metrics["s_per_structure"], 2)
        print(
            f"  Speedup vs ASE: {speedup}x per structure (ASE relaxed the first "
            f"{ase_metrics['n_relaxed']} of the {ts_metrics['n_relaxed']})"
        )

    row = {
        "model": MODEL_NAME,
        "optimizer": args.optimizer,
        "cell_filter": args.cell_filter,
        "dtype": args.dtype,
        "device": str(device),
        "n_structures_requested": args.n_structures,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "f_max": args.f_max,
        "load_s": round(load_s, 3),
        "n_atoms_mean": round(float(np.mean(n_atoms_list)), 1),
        "n_atoms_max": max(n_atoms_list),
        **{f"ts_{key}": val for key, val in ts_metrics.items()},
        **{f"ase_{key}": val for key, val in ase_metrics.items()},
        "speedup_vs_ase": speedup,
    }
    results_df = pd.DataFrame([row])
    os.makedirs("benchmark_results", exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    csv_path = f"benchmark_results/opt-{MODEL_NAME}-{args.optimizer}_{timestamp}.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    print(results_df.to_string(index=False))
    print(json.dumps([row], indent=2))


if __name__ == "__main__":
    main()
