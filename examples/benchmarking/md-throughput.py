# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "ase",
#   "numpy",
#   "pandas",
#   "torch",
# ]
# ///
"""Throughput benchmark: ASE Langevin vs torch-sim NVT-Langevin MD.

Benchmarks three approaches on FCC copper systems of varying size:
  1. ASE Langevin dynamics (single system, sequential)
  2. torch-sim integrate (batched, GPU-accelerated)
  3. Direct model forward passes (raw throughput)

Results are saved to benchmark_results/mace_<timestamp>.csv.

Example:
    uv run --with-editable ".[mace]" examples/benchmarking/md-throughput.py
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
from ase import units
from ase.lattice.cubic import FaceCenteredCubic
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

import torch_sim as ts


TEMPERATURE = 300.0
TIMESTEP = 0.001
MODEL_NAME = "mace"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark ASE vs torch-sim MD", allow_abbrev=False
    )
    parser.add_argument(
        "--model-path",
        help="Path to model checkpoint. Downloads MACE-MP-0b small if omitted.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help='Torch device, e.g. "cuda" or "cpu".',
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(range(2, 8)),
        help="FCC supercell sizes to benchmark (repeats along each axis).",
    )
    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=["float32", "float64"],
        default=["float32", "float64"],
        help="Precisions to benchmark.",
    )
    parser.add_argument(
        "--n-steps", type=int, default=100, help="MD steps per benchmark."
    )
    parser.add_argument(
        "--n-forward-calls",
        type=int,
        default=100,
        help="Forward-pass repetitions for raw throughput benchmark.",
    )
    parser.add_argument(
        "--max-atoms", type=int, default=7000, help="Max atoms per batch."
    )
    parser.add_argument(
        "--skip-ase", action="store_true", help="Skip the sequential ASE baseline."
    )
    return parser.parse_args()


def clear_gpu_memory() -> None:
    """Run the Python GC and empty the CUDA cache."""
    if torch.cuda.is_available():
        gc.collect()  # first, so the cache can release what it frees
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def report_gpu_memory(label: str) -> None:
    """Print current CUDA memory allocation."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        print(f"  GPU ({label}): {allocated:.1f}MB alloc, {reserved:.1f}MB reserved")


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


def run_ase_md(atoms: Any, calculator: Any, n_steps: int) -> float:
    """Run ASE Langevin dynamics. Returns wall time in seconds."""
    atoms = atoms.copy()
    atoms.calc = calculator
    # start and couple like torch-sim's nvt_langevin: momenta at the target temperature
    # and a friction of 1 / (100 dt)
    MaxwellBoltzmannDistribution(atoms, temperature_K=TEMPERATURE)
    dt = TIMESTEP * 1000 * units.fs
    dyn = Langevin(atoms, dt, temperature_K=TEMPERATURE, friction=1 / (100 * dt))
    t0 = time.perf_counter()
    dyn.run(n_steps)
    return time.perf_counter() - t0


def run_torchsim_md(atoms: Any, model: Any, n_steps: int, batch_size: int) -> float:
    """Run torch-sim batched NVT-Langevin. Returns wall time per system in seconds."""
    t0 = time.perf_counter()
    ts.integrate(
        system=[atoms] * batch_size,
        model=model,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=n_steps,
        temperature=TEMPERATURE,
        timestep=TIMESTEP,
    )
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / batch_size


def run_forward_passes(atoms: Any, model: Any, n_calls: int, batch_size: int) -> float:
    """Time raw model forward passes. Returns median wall time per system in seconds."""
    state = ts.io.atoms_to_state(
        [atoms] * batch_size, device=model.device, dtype=model.dtype
    )
    timings = []
    for _ in range(n_calls + 1):
        t0 = time.perf_counter()
        model(state)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - t0)
    return float(np.median(timings[1:])) / batch_size  # the first call is a warm-up


def _benchmark_size(
    args: argparse.Namespace, model: Any, calculator: Any, dtype_str: str, size: int
) -> dict[str, Any]:
    """Run all benchmarks for one (dtype, size) combination."""
    atoms = FaceCenteredCubic(symbol="Cu", size=(size, size, size), pbc=True)
    n_atoms = len(atoms)
    batch_size = max(1, args.max_atoms // n_atoms)
    print(f"\n  {size}x{size}x{size} FCC Cu — {n_atoms} atoms")
    print(f"  batch_size={batch_size} ({batch_size * n_atoms} total atoms)")

    row: dict[str, Any] = {
        "model": MODEL_NAME,
        "dtype": dtype_str,
        "size": size,
        "n_atoms": n_atoms,
        "n_steps": args.n_steps,
    }

    if args.skip_ase:
        row["ase_total_s"] = row["ase_s_per_step"] = None
    else:
        print("  ASE Langevin...")
        ase_time = run_ase_md(atoms, calculator, args.n_steps)
        row["ase_total_s"] = round(ase_time, 4)
        row["ase_s_per_step"] = round(ase_time / args.n_steps, 6)
        print(f"    {ase_time:.3f}s total, {ase_time / args.n_steps:.5f}s/step")

    clear_gpu_memory()
    report_gpu_memory("pre-torchsim")

    print("  torch-sim NVT-Langevin...")
    ts_time = run_torchsim_md(atoms, model, args.n_steps, batch_size)
    row["ts_s_per_system"] = round(ts_time, 6)
    row["ts_s_per_step"] = round(ts_time / args.n_steps, 8)
    print(f"    {ts_time:.4f}s/system, {ts_time / args.n_steps:.6f}s/step")

    clear_gpu_memory()
    report_gpu_memory("pre-forward")

    print(f"  Direct forward ({args.n_forward_calls} calls)...")
    fwd_time = run_forward_passes(atoms, model, args.n_forward_calls, batch_size)
    row["fwd_median_s_per_system"] = round(fwd_time, 8)
    print(f"    {fwd_time * 1000:.3f}ms/system (median)")

    row["ts_speedup_vs_ase"] = (
        None if row["ase_total_s"] is None else round(row["ase_total_s"] / ts_time, 2)
    )
    return row


def main() -> None:
    """Entry point."""
    args = parse_args()
    device = torch.device(args.device)

    print(f"Benchmarking {MODEL_NAME} on {device}")
    print(f"Sizes: {args.sizes}, dtypes: {args.dtypes}, steps: {args.n_steps}")
    report_gpu_memory("start")

    all_results: list[dict[str, Any]] = []
    for dtype_str in args.dtypes:
        print(f"\n=== dtype={dtype_str} ===")
        print(f"Loading {MODEL_NAME}...")
        model, calculator = load_model(args.model_path, device, getattr(torch, dtype_str))
        report_gpu_memory("model loaded")
        # untimed first calls, which carry one-off costs on both sides
        warmup_atoms = FaceCenteredCubic(symbol="Cu", pbc=True)
        if not args.skip_ase:
            run_ase_md(warmup_atoms, calculator, 1)
        run_torchsim_md(warmup_atoms, model, 1, 1)

        for size in args.sizes:
            all_results.append(_benchmark_size(args, model, calculator, dtype_str, size))
            clear_gpu_memory()

        del model, calculator
        clear_gpu_memory()

    results_df = pd.DataFrame(all_results)
    os.makedirs("benchmark_results", exist_ok=True)
    csv_path = f"benchmark_results/{MODEL_NAME}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    summary_df = results_df.drop(columns=["n_steps", "ase_total_s", "ts_s_per_system"])
    print("\nSummary:")
    print(summary_df.to_string(index=False))
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
