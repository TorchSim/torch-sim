# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]"
# ]
# ///


# %% [markdown]
"""
# Structural Optimization

This tutorial shows how to relax atomic structures with TorchSim's low-level optimizer
API. Every optimizer is a pair of functions: `<name>_init` builds an optimizer state from
a `SimState` and a model, and `<name>_step` advances it by one step. All of them operate
on batches of systems, so several structures relax in parallel in a single loop.

We cover FIRE, gradient descent, L-BFGS and BFGS, first relaxing only atomic positions
and then also the unit cell via cell filters. For a one-call interface with automatic
convergence checks, see `ts.optimize` in the
[high-level tutorial](./high_level_tutorial.ipynb).
"""

# %%
import itertools
import os
from typing import Any

import numpy as np
import torch
from ase.build import bulk
from mace.calculators.foundations_models import mace_mp

import torch_sim as ts
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.mace import MaceModel
from torch_sim.units import UnitConversion


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32

# Keep CI runs short
SMOKE_TEST = os.getenv("CI") is not None
n_steps = 10 if SMOKE_TEST else 500


# %% [markdown]
"""
## FIRE with a Lennard-Jones Potential

We start with a perturbed 4x4x4 supercell of FCC argon described by a Lennard-Jones
potential. Instead of converting from ASE, we build the `SimState` directly from
tensors. FIRE (Fast Inertial Relaxation Engine) is a damped-dynamics minimizer that
adapts its timestep as the relaxation proceeds.
"""

# %%
generator = torch.Generator(device=device)
generator.manual_seed(42)

a_len = 5.26  # Lattice constant of argon in Å
fcc_basis = torch.tensor(
    [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    device=device,
    dtype=dtype,
)
cell_offsets = torch.tensor(
    list(itertools.product(range(4), repeat=3)), device=device, dtype=dtype
)
positions = (cell_offsets[:, None, :] + fcc_basis[None]).reshape(-1, 3) * a_len
# Perturb the positions to start away from equilibrium
positions += 0.2 * torch.randn(
    positions.shape, generator=generator, device=device, dtype=dtype
)
n_atoms = len(positions)

ar_state = ts.SimState(
    positions=positions,
    masses=torch.full((n_atoms,), 39.948, device=device, dtype=dtype),
    cell=(4 * a_len * torch.eye(3, device=device, dtype=dtype)).unsqueeze(0),
    atomic_numbers=torch.full((n_atoms,), 18, device=device, dtype=torch.int),
    pbc=True,
)

lj_model = LennardJonesModel(
    sigma=3.405,
    epsilon=0.0104,
    cutoff=2.5 * 3.405,
    device=device,
    dtype=dtype,
    compute_forces=True,
    compute_stress=False,
)

initial_results = lj_model(ar_state)

state = ts.fire_init(state=ar_state, model=lj_model, dt_start=0.005, dt_max=0.01)
for _step in range(n_steps):
    state = ts.fire_step(state=state, model=lj_model)

print(f"Energy: {initial_results['energy'][0]:.4f} -> {state.energy[0]:.4f} eV")
initial_max_force = initial_results["forces"].abs().max()
print(f"Max force: {initial_max_force:.4f} -> {state.forces.abs().max():.4f} eV/Å")


# %% [markdown]
"""
## Batched FIRE with MACE

Next we switch to the MACE-MPA-0 foundation model and relax three perturbed crystals
(silicon, copper and iron) at once. A small helper creates fresh perturbed copies of
these structures so each optimizer below starts from a comparable point. We also define
helpers to print per-system energies and pressures.
"""

# %%
raw_mace = mace_mp(
    model="medium-mpa-0",
    return_raw_model=True,
    default_dtype=str(dtype).removeprefix("torch."),
    device=str(device),
)
model = MaceModel(
    model=raw_mace,
    device=device,
    dtype=dtype,
    compute_forces=True,
    compute_stress=True,
    enable_cueq=False,
)


def perturbed_state(noise: float = 0.2) -> ts.SimState:
    """Batch perturbed 2x2x2 supercells of diamond Si, FCC Cu and BCC Fe.

    The fixed seed gives every optimizer the same starting structures.
    """
    rng = np.random.default_rng(seed=0)
    atoms_list = [
        bulk("Si", "diamond", a=5.21, cubic=True).repeat((2, 2, 2)),
        bulk("Cu", "fcc", a=3.85).repeat((2, 2, 2)),
        bulk("Fe", "bcc", a=2.95).repeat((2, 2, 2)),
    ]
    for atoms in atoms_list:
        atoms.positions += noise * rng.standard_normal(atoms.positions.shape)
    return ts.io.atoms_to_state(atoms_list, device=device, dtype=dtype)


def energies(energy: torch.Tensor) -> list[float]:
    """Per-system energies in eV, rounded for printing."""
    return [round(val, 4) for val in energy.tolist()]


def pressures(stress: torch.Tensor) -> list[float]:
    """Per-system pressures in GPa from a stack of 3x3 stress tensors."""
    pressure = -torch.diagonal(stress, dim1=-2, dim2=-1).sum(dim=-1) / 3
    return [
        round(val, 4) for val in (pressure * UnitConversion.eV_per_Ang3_to_GPa).tolist()
    ]


# %%
state = perturbed_state()
print(f"Atoms per system: {state.n_atoms_per_system.tolist()}")
initial_results = model(state)

state = ts.fire_init(state=state, model=model, dt_start=0.005, dt_max=0.01)
for step in range(n_steps):
    if step % 100 == 0:
        print(f"Step {step}: energies {energies(state.energy)} eV")
    state = ts.fire_step(state=state, model=model)

print(f"Initial energies: {energies(initial_results['energy'])} eV")
print(f"Final energies: {energies(state.energy)} eV")


# %% [markdown]
"""
## Gradient Descent

Gradient descent moves atoms along the forces with a fixed learning rate `pos_lr`. It is
simple and robust but usually needs more steps than FIRE or the quasi-Newton methods.
"""

# %%
state = perturbed_state()
initial_results = model(state)

state = ts.gradient_descent_init(state=state, model=model, pos_lr=0.01)
for step in range(n_steps):
    if step % 100 == 0:
        print(f"Step {step}: energies {energies(state.energy)} eV")
    state = ts.gradient_descent_step(state=state, model=model)

print(f"Initial energies: {energies(initial_results['energy'])} eV")
print(f"Final energies: {energies(state.energy)} eV")


# %% [markdown]
"""
## Relaxing the Unit Cell

So far only positions moved. Passing a `cell_filter` to an optimizer's init function
also relaxes the cell against the stress until the target `scalar_pressure` is reached.
`ts.CellFilter.unit` treats the deformation gradient as extra degrees of freedom scaled
by `cell_factor` (default: number of atoms per system). `cell_strain` picks which
deformations the cell may undergo: `"full"` (default), `"hydrostatic"` (isotropic
scaling only), `"constant_volume"` or `"fixed"`. Like `cell_filter`, it can take one
value per system. With gradient descent, the cell gets its own learning rate `cell_lr`.
"""

# %%
cell_filter_kwargs: dict[str, Any] = dict(
    cell_factor=None,  # defaults to the number of atoms per system
    cell_strain=ts.CellStrain.full,
    scalar_pressure=0.0,
)

state = perturbed_state()
initial_results = model(state)

state = ts.gradient_descent_init(
    state=state,
    model=model,
    pos_lr=0.01,
    cell_lr=0.1,
    cell_filter=ts.CellFilter.unit,
    **cell_filter_kwargs,
)
for step in range(n_steps):
    if step % 100 == 0:
        print(f"Step {step}: pressures {pressures(state.stress)} GPa")
    state = ts.gradient_descent_step(state=state, model=model)

print(f"Energies: {energies(initial_results['energy'])} -> {energies(state.energy)} eV")
print(
    f"Pressures: {pressures(initial_results['stress'])} -> {pressures(state.stress)} GPa"
)


# %% [markdown]
"""
The same unit cell filter works with FIRE:
"""

# %%
state = perturbed_state()
initial_results = model(state)

state = ts.fire_init(
    state=state, model=model, cell_filter=ts.CellFilter.unit, **cell_filter_kwargs
)
for step in range(n_steps):
    if step % 100 == 0:
        print(f"Step {step}: pressures {pressures(state.stress)} GPa")
    state = ts.fire_step(state=state, model=model)

print(f"Energies: {energies(initial_results['energy'])} -> {energies(state.energy)} eV")
print(
    f"Pressures: {pressures(initial_results['stress'])} -> {pressures(state.stress)} GPa"
)


# %% [markdown]
"""
## Frechet Cell Filter

`ts.CellFilter.frechet` parametrizes the cell through the matrix logarithm of the
deformation gradient, matching ASE's `FrechetCellFilter`. It handles large cell
deformations well, which makes it the usual choice for full cell relaxations.
"""

# %%
state = perturbed_state()
initial_results = model(state)

state = ts.fire_init(
    state=state, model=model, cell_filter=ts.CellFilter.frechet, **cell_filter_kwargs
)
for step in range(n_steps):
    if step % 100 == 0:
        print(f"Step {step}: pressures {pressures(state.stress)} GPa")
    state = ts.fire_step(state=state, model=model)

print(f"Energies: {energies(initial_results['energy'])} -> {energies(state.energy)} eV")
print(
    f"Pressures: {pressures(initial_results['stress'])} -> {pressures(state.stress)} GPa"
)


# %% [markdown]
"""
## L-BFGS

L-BFGS is a quasi-Newton method that approximates the inverse Hessian from the last
`max_history` steps. Setting `alpha=70.0` and `step_size=1.0` fixes the initial inverse
Hessian guess to `1/alpha`, matching ASE's `LBFGS(alpha=70.0, damping=1.0)`.
"""

# %%
state = perturbed_state()
initial_results = model(state)

state = ts.lbfgs_init(
    state=state, model=model, alpha=70.0, step_size=1.0, max_history=100
)
for step in range(n_steps):
    if step % 100 == 0:
        print(f"Step {step}: energies {energies(state.energy)} eV")
    state = ts.lbfgs_step(state=state, model=model)

print(f"Initial energies: {energies(initial_results['energy'])} eV")
print(f"Final energies: {energies(state.energy)} eV")


# %% [markdown]
"""
## BFGS

BFGS keeps a full (3N x 3N) Hessian approximation per system instead of a short step
history. That costs more memory than L-BFGS but can converge in fewer steps for small
systems. `alpha` sets the initial Hessian stiffness in eV/Å^2.
"""

# %%
state = perturbed_state()
initial_results = model(state)

state = ts.bfgs_init(state=state, model=model, alpha=70.0)
for step in range(n_steps):
    if step % 100 == 0:
        print(f"Step {step}: energies {energies(state.energy)} eV")
    state = ts.bfgs_step(state=state, model=model)

print(f"Initial energies: {energies(initial_results['energy'])} eV")
print(f"Final energies: {energies(state.energy)} eV")
