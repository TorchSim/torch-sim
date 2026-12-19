# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]",
#     "matbench-discovery>=1.3.1",
# ]
# ///


# %% [markdown]
"""
# Batched Relaxation and Elastic Constants

This tutorial combines TorchSim's low-level building blocks into two common workflows:

1. Relaxing many structures at once with in-flight autobatching, where converged
   systems leave the batch and new ones take their place.
2. Computing the elastic tensor and derived moduli of a relaxed crystal.

Both use a MACE foundation model. When the `CI` environment variable is set, the
tutorial runs a reduced smoke test on CPU with tiny structures.
"""

# %%
import os
import time

import numpy as np
import torch
from ase.build import bulk
from mace.calculators.foundations_models import mace_mp

import torch_sim as ts
from torch_sim.models.mace import MaceModel


SMOKE_TEST = os.getenv("CI") is not None
device = torch.device(
    "cpu" if SMOKE_TEST else ("cuda" if torch.cuda.is_available() else "cpu")
)
dtype = torch.float32
print(f"Running on {device}")


# %% [markdown]
"""
## In-Flight Batching

When relaxing a large set of structures, some converge in a handful of steps while
others take hundreds. `ts.optimize` keeps the GPU full by swapping converged systems
out of the batch and pulling in new ones, with the batch size bounded by a memory
estimate (for MACE proportional to number of atoms times density).
"""

# %%
mace = mace_mp(model="medium-mpa-0", return_raw_model=True)
mace_model = MaceModel(model=mace, device=device, dtype=dtype, compute_forces=True)

fmax = 0.05  # force convergence threshold in eV/Å
prng = np.random.Generator(np.random.PCG64(seed=42))


def rattled(atoms):
    atoms.positions += 0.1 * prng.normal(size=atoms.positions.shape)
    return atoms


# %% [markdown]
"""
Outside of CI we relax 100 initial structures from the WBM dataset (via
`matbench-discovery`). The smoke test uses one rattled Al cell and one rattled Fe
supercell.
"""

# %%
if SMOKE_TEST:
    ase_atoms_list = [
        rattled(bulk("Al", "fcc", a=4.05)),
        rattled(bulk("Fe", "bcc", a=2.86).repeat((2, 2, 2))),
    ]
else:
    from matbench_discovery.data import DataFiles, ase_atoms_from_zip

    ase_atoms_list = ase_atoms_from_zip(DataFiles.wbm_initial_atoms.path, limit=100)

print(f"Relaxing {len(ase_atoms_list):,} structures")

# %% [markdown]
"""
We relax all structures with FIRE and a Frechet cell filter. `ts.Batching()` lets
TorchSim estimate the batch limit from available GPU memory. A CPU has no such limit
to probe, so there we allow batches four times the size of the largest structure.
Since the cell relaxes too, the convergence check includes the cell forces: a
symmetric crystal at the wrong volume has zero atomic forces. Convergence is checked
every 10 FIRE steps, and a structure is given up on after 1000.
"""

# %%
state = ts.io.atoms_to_state(atoms=ase_atoms_list, device=device, dtype=dtype)
if device.type == "cuda":
    batching = ts.Batching()
else:
    batching = ts.Batching(max_atoms=4 * int(state.n_atoms_per_system.max()))
converge_max_force = ts.generate_force_convergence_fn(
    force_tol=fmax, include_cell_forces=True
)

start_time = time.perf_counter()
relaxed = ts.optimize(
    state,
    mace_model,
    optimizer=ts.Optimizer.fire,
    cell_filter=ts.CellFilter.frechet,
    convergence_fn=converge_max_force,
    steps_between_swaps=10,
    max_steps=1000,
    batching=batching,
)
total_time = time.perf_counter() - start_time
print(f"Relaxed {relaxed.n_systems} structures in {total_time:.2f} s")
print(f"Average time per structure: {total_time / relaxed.n_systems:.2f} s")


# %% [markdown]
"""
## Elastic Constants

Elastic constants are second derivatives of the energy with respect to strain, so they
are sensitive to residual forces and stresses. We therefore switch to float64 and
relax FCC copper tightly (forces below 1e-3 eV/Å and pressure below 0.01 GPa) before
computing the elastic tensor.
"""

# %%
dtype_elastic = torch.float64

loaded_model = mace_mp(
    model="medium-mpa-0",
    enable_cueq=False,
    device=str(device),
    default_dtype=str(dtype_elastic).removeprefix("torch."),
    return_raw_model=True,
)
model = MaceModel(
    model=loaded_model,
    device=device,
    compute_forces=True,
    compute_stress=True,
    dtype=dtype_elastic,
    enable_cueq=False,
)

struct = bulk("Cu", "fcc", a=3.58, cubic=True).repeat(1 if SMOKE_TEST else 2)

# %%
fmax = 1e-3
state = ts.io.atoms_to_state(atoms=struct, device=device, dtype=dtype_elastic)
state = ts.fire_init(state=state, model=model, cell_filter=ts.CellFilter.frechet)

unit_conv = ts.units.UnitConversion
for step in range(300):
    pressure = -torch.trace(state.stress.squeeze()) / 3 * unit_conv.eV_per_Ang3_to_GPa
    current_fmax = torch.max(torch.abs(state.forces.squeeze()))

    if step % 50 == 0:
        print(
            f"Step {step}, Energy: {state.energy.item():.4f} eV, "
            f"Pressure: {pressure.item():.4f} GPa, "
            f"Fmax: {current_fmax.item():.4f} eV/Å"
        )

    if current_fmax < fmax and abs(pressure) < 1e-2:
        print(f"Converged at step {step}")
        break

    state = ts.fire_step(state=state, model=model)

# %% [markdown]
"""
`get_bravais_type` detects the lattice symmetry, which determines how many independent
strain patterns `calculate_elastic_tensor` has to apply. It returns one 6x6 tensor in
Voigt notation per system of the state, converted here from eV/Å³ to GPa.
"""

# %%
bravais_type = ts.elastic.get_bravais_type(state)
print(f"Bravais lattice type: {bravais_type}")

elastic_tensors = ts.elastic.calculate_elastic_tensor(
    state=state, model=model, bravais_type=bravais_type
)
elastic_tensor = elastic_tensors[0] * unit_conv.eV_per_Ang3_to_GPa

print("Elastic tensor (GPa):")
print(
    "\n".join("  ".join(f"{val:10.4f}" for val in row) for row in elastic_tensor.tolist())
)

# %% [markdown]
"""
From the elastic tensor we derive the bulk modulus K, shear modulus G, Poisson's ratio
and Pugh's ratio K/G. A Pugh's ratio above 1.75 indicates ductile behavior, as
expected for copper.
"""

# %%
bulk_modulus, shear_modulus, poisson_ratio, pugh_ratio = (
    ts.elastic.calculate_elastic_moduli(elastic_tensor)
)
material_type = "ductile" if pugh_ratio > 1.75 else "brittle"

print(f"Bulk modulus: {bulk_modulus:.4f} GPa")
print(f"Shear modulus: {shear_modulus:.4f} GPa")
print(f"Poisson's ratio: {poisson_ratio:.4f}")
print(f"Pugh's ratio (K/G): {pugh_ratio:.4f} ({material_type})")
