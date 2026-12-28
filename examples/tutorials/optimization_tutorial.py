# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io, symmetry]",
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python",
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
and then also the unit cell via cell filters. The last section holds atoms or symmetries
fixed with constraints. For a one-call interface with automatic convergence checks, see
`ts.optimize` in the [high-level tutorial](./high_level_tutorial.ipynb).
"""

# %%
import itertools

import matterviz as mv
import numpy as np
import torch
from ase.build import bulk, fcc111
from mace.calculators.foundations_models import mace_mp

import torch_sim as ts
from torch_sim.constraints import FixAtoms, FixCom, FixSymmetry
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.models.mace import MaceModel
from torch_sim.symmetrize import get_symmetry_datasets
from torch_sim.units import UnitConversion


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
n_steps = 100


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
    cutoff=7.9,  # Å, between two neighbor shells
    device=device,
    dtype=dtype,
    compute_forces=True,
    compute_stress=False,
)

initial_results = lj_model(ar_state)

state = ts.fire_init(state=ar_state, model=lj_model)
for _step in range(n_steps):
    state = ts.fire_step(state=state, model=lj_model)

print(f"Energy: {initial_results['energy'][0]:.4f} -> {state.energy[0]:.4f} eV")
initial_max_force = initial_results["forces"].abs().max()
print(f"Max force: {initial_max_force:.4f} -> {state.forces.abs().max():.4f} eV/Å")


# %% [markdown]
"""
## Batched FIRE with MACE

Next we switch to the MACE-MPA-0 foundation model and relax three perturbed crystals
(silicon, copper and iron) at once. The fixed seed gives every optimizer below the same
starting structures. Their lattice constants are off equilibrium, which only matters once
the cell relaxes too.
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
    """Batch perturbed 8-atom cells of diamond Si, FCC Cu and BCC Fe."""
    rng = np.random.default_rng(seed=0)
    atoms_list = [
        bulk("Si", "diamond", a=5.21, cubic=True),
        bulk("Cu", "fcc", a=3.85).repeat(2),
        bulk("Fe", "bcc", a=2.95).repeat(2),
    ]
    for atoms in atoms_list:
        atoms.positions += noise * rng.standard_normal(atoms.positions.shape)
    return ts.io.atoms_to_state(atoms_list, device=device, dtype=dtype)


def relax(init_fn, step_fn, **init_kwargs) -> list[ts.OptimState]:
    """Relax the perturbed crystals and return the states of all steps."""
    state = init_fn(state=perturbed_state(), model=model, **init_kwargs)
    history = [state.clone()]
    for _step in range(n_steps):
        state = step_fn(state=state, model=model)
        history.append(state.clone())
    return history


def pressures(state: ts.SimState) -> torch.Tensor:
    """Pressure of each system in GPa."""
    trace = state.stress.diagonal(dim1=1, dim2=2).sum(dim=1)
    return -trace / 3 * UnitConversion.eV_per_Ang3_to_GPa


fire = relax(ts.fire_init, ts.fire_step)
print("Energies (eV)")
for step in (0, 10, 20, 50, n_steps):
    print(f"Step {step:3}: {np.round(fire[step].energy.tolist(), 3)}")


# %% [markdown]
"""
## Gradient Descent

Gradient descent moves atoms along the forces with a fixed learning rate `pos_lr`. It is
simple and robust but usually needs more steps than FIRE or the quasi-Newton methods.
"""

# %%
gradient_descent = relax(ts.gradient_descent_init, ts.gradient_descent_step, pos_lr=0.01)


# %% [markdown]
"""
## L-BFGS

L-BFGS is a quasi-Newton method that approximates the inverse Hessian from the last
`max_history` steps. Setting `alpha=70.0` and `step_size=1.0` fixes the initial inverse
Hessian guess to `1/alpha`, matching ASE's `LBFGS(alpha=70.0, damping=1.0)`.
"""

# %%
lbfgs = relax(ts.lbfgs_init, ts.lbfgs_step, alpha=70.0, step_size=1.0, max_history=100)


# %% [markdown]
"""
## BFGS

BFGS keeps a full (3N x 3N) Hessian approximation per system instead of a short step
history. That costs more memory than L-BFGS but can converge in fewer steps for small
systems. `alpha` sets the initial Hessian stiffness in eV/Å^2.
"""

# %%
bfgs = relax(ts.bfgs_init, ts.bfgs_step, alpha=70.0)


# %% [markdown]
"""
The largest force on any silicon atom shows how fast each optimizer converges:
"""


# %%
def plot_steps(curves, y_label: str, **y_axis):
    """Plot values recorded at every step."""
    series = [
        {
            "x": list(range(len(values))),
            "y": values,
            "label": label,
            "markers": "line",
        }
        for label, values in curves.items()
    ]
    return mv.scatter_plot(
        series, x_axis={"label": "Step"}, y_axis={"label": y_label, **y_axis}
    )


histories = {
    "FIRE": fire,
    "Gradient descent": gradient_descent,
    "L-BFGS": lbfgs,
    "BFGS": bfgs,
}
max_forces = {
    name: [ts.system_wise_max_force(state)[0].item() for state in history]
    for name, history in histories.items()
}
plot_steps(max_forces, "Largest force (eV/Å)", scale_type="log")


# %% [markdown]
"""
## Relaxing the Unit Cell

So far only positions moved. Passing a `cell_filter` to an optimizer's init function
also relaxes the cell against the stress until the target `external_pressure` (default 0)
is reached. `ts.CellFilter.unit` treats the deformation gradient as extra degrees of
freedom scaled by `cell_factor` (default: number of atoms per system).
`cell_strain` picks which deformations the cell may undergo: `"full"` (default),
`"hydrostatic"` (isotropic scaling only), `"constant_volume"` or `"fixed"`. Like
`cell_filter`, it can take one value per system. With gradient descent, the cell gets
its own learning rate `cell_lr`.

`ts.CellFilter.frechet` parametrizes the cell through the matrix logarithm of the
deformation gradient, matching ASE's `FrechetCellFilter`. It handles large cell
deformations well, which makes it the usual choice for full cell relaxations.
"""

# %%
gradient_descent_cell = relax(
    ts.gradient_descent_init,
    ts.gradient_descent_step,
    pos_lr=0.01,
    cell_lr=0.1,
    cell_filter=ts.CellFilter.unit,
)
fire_cell = relax(ts.fire_init, ts.fire_step, cell_filter=ts.CellFilter.unit)
fire_frechet = relax(ts.fire_init, ts.fire_step, cell_filter=ts.CellFilter.frechet)

histories = {
    "FIRE, fixed cell": fire,
    "FIRE, unit cell filter": fire_cell,
    "FIRE, Frechet cell filter": fire_frechet,
    "Gradient descent, unit cell filter": gradient_descent_cell,
}
silicon_pressures = {
    name: [pressures(state)[0].item() for state in history]
    for name, history in histories.items()
}
plot_steps(silicon_pressures, "Pressure of silicon (GPa)")


# %% [markdown]
"""
Play the relaxation to watch the perturbed silicon crystal order and expand:
"""

# %%
frames = [
    {"structure": state[0].to_atoms()[0], "energy": state.energy[0].item()}
    for state in fire_frechet
]
mv.trajectory(frames)


# %% [markdown]
"""
## Constraints

Constraints take degrees of freedom out of a simulation. Assign one or a list of them to
`state.constraints` before calling the init function of an optimizer or integrator. They
stay with their systems when a batch is split or concatenated, and `ts.io.atoms_to_state`
converts the `FixAtoms` and `FixCom` constraints of ASE structures.

`FixAtoms` keeps atoms in place. Here it holds the bottom two layers of a copper slab at
their bulk positions while the two layers above relax. It takes a boolean mask as below
or a list of indices with `FixAtoms(atom_idx=[0, 1])`. Both count through all atoms of a
batch.
"""

# %%
slab = fcc111("Cu", size=(2, 2, 4), a=3.62, vacuum=8)
state = ts.io.atoms_to_state(slab, device=device, dtype=dtype)
layer = torch.tensor(slab.get_tags(), device=device)  # 1 is the top layer
state.constraints = FixAtoms(atom_mask=layer > 2)
initial_positions = state.positions.clone()

state = ts.fire_init(state=state, model=model)
for _step in range(n_steps):
    state = ts.fire_step(state=state, model=model)

displacements = (state.positions - initial_positions).norm(dim=-1)
for idx in range(1, 5):
    print(f"Layer {idx}: moved by up to {displacements[layer == idx].max():.4f} Å")


# %% [markdown]
"""
`FixSymmetry` preserves the space group of each crystal, also when the cell relaxes. This
keeps a high-symmetry phase that would otherwise collapse, such as titanium in the bcc
structure, which is only stable at high temperature. `FixSymmetry.from_state` finds the
symmetry within a tolerance `symprec` (in Å) and by default first moves the atoms and cell
of the given state to their ideal positions. We relax two copies of a slightly perturbed
crystal in one batch and constrain only the second.
"""

# %%
titanium = bulk("Ti", "bcc", a=3.25, cubic=True).repeat(2)
titanium.rattle(0.01, seed=0)
free, symmetric = ts.io.atoms_to_state([titanium] * 2, device=device, dtype=dtype).split()
symmetric.constraints = FixSymmetry.from_state(symmetric, symprec=0.1)
state = ts.concatenate_states([free, symmetric])

state = ts.fire_init(state=state, model=model, cell_filter=ts.CellFilter.frechet)
for _step in range(n_steps):
    state = ts.fire_step(state=state, model=model)

for name, data, energy in zip(
    ("Free", "Symmetric"),
    get_symmetry_datasets(state, symprec=1e-3),
    state.energy.tolist(),
    strict=True,
):
    print(f"{name}: space group {data.number}, energy {energy:.4f} eV")


# %% [markdown]
"""
`FixCom` keeps the center of mass of the given systems in place. Each constraint lowers
the number of degrees of freedom of its systems, which molecular dynamics uses to compute
their temperatures.
"""

# %%
state = perturbed_state()
print(f"Unconstrained: {state.get_number_of_degrees_of_freedom().tolist()}")
state.constraints = FixCom(system_idx=[0, 1, 2])
print(f"Fixed center of mass: {state.get_number_of_degrees_of_freedom().tolist()}")
state.constraints = FixAtoms(atom_idx=[0, 1])  # both are in the first system
print(f"Two fixed atoms: {state.get_number_of_degrees_of_freedom().tolist()}")
