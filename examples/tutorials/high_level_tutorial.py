# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]",
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python"
# ]
# ///


# %% [markdown]
"""
# Introduction to TorchSim

This tutorial introduces TorchSim's high-level API for molecular dynamics simulations
and geometry optimizations. The high-level API provides simple, powerful interfaces
that abstract away the complexities of setting up atomistic simulations while still
allowing for customization.

## Introduction

TorchSim's high-level API consists of three primary functions:

1. `integrate` - For running molecular dynamics simulations
2. `optimize` - For geometry optimization
3. `static` - For one-time energy/force calculations on a diversity set of systems

These functions handle:
* Automatic state initialization from various input formats
* Memory-efficient GPU operations via autobatching
* Trajectory recording and property calculation
* Custom convergence criteria

Over the course of the tutorial, we will fully explain the example in the README
by steadily adding functionality.
"""

# %% [markdown]
"""
## Basic Molecular Dynamics

We'll start with a simple example: simulating a copper crystal using a Lennard-Jones
potential. First, let's set up our model and create an atomic structure:
"""

# %%
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import matterviz as mv
import torch_sim as ts
import torch
from ase.build import bulk
from torch_sim.models.lennard_jones import LennardJonesModel

torch.manual_seed(0)  # for reproducible thermal noise

# Create a Lennard-Jones model with parameters for Cu (Halicioglu and Pound, 1975)
lj_model = LennardJonesModel(
    sigma=2.338,  # Å
    epsilon=0.4093,  # eV
    cutoff=6.0,  # Å, between the fifth and sixth neighbor shells
    device=torch.device("cpu"),
    dtype=torch.float64,
)

# Create an FCC copper structure using ASE
cu_atoms = bulk("Cu", "fcc", a=3.61, cubic=True)


# %% [markdown]
"""
Now we can run a molecular dynamics simulation using the `integrate` function. This
function takes care of initializing the state, setting up the integrator, and running
the simulation:
"""

# %% Run NVT simulation at 2000K
final_state = ts.integrate(
    system=cu_atoms,  # Input atomic system
    model=lj_model,  # Energy/force model
    integrator=ts.Integrator.nvt_langevin,  # Integrator to use
    n_steps=200,  # Number of MD steps
    temperature=2000,  # Target temperature (K)
    timestep=0.002,  # Integration timestep (ps)
)


# %% [markdown]
"""
## Trajectory recording

Use `frames` to save a structure every ten simulation steps. The runner opens the file after setup and closes it when the run finishes.
"""

# %%
from torch_sim.recording import every, frames, in_memory, quantities as qty, to_file

# %% The remaining examples reuse the NVT settings from above
nvt_kwargs: dict[str, Any] = dict(
    integrator=ts.Integrator.nvt_langevin,
    n_steps=200,
    temperature=2000,
    timestep=0.002,
)
final_state = ts.integrate(
    system=cu_atoms,
    model=lj_model,
    trajectory=to_file("lj_trajectory.h5", frames(every=10)),
    **nvt_kwargs,
)


# %% [markdown]
"""
Use `every` to sample quantities at different step intervals. The [recording tutorial](./reporting_tutorial.ipynb) covers custom functions and model predictions.
"""

# %%
trajectory_file = "lj_trajectory.h5"
cu_crystal = cu_atoms.repeat(3)
samples = (
    frames(every=10),
    every(10, qty.potential_energy),
    every(20, qty.kinetic_energy),
)

final_state = ts.integrate(
    system=cu_crystal,
    model=lj_model,
    trajectory=to_file(trajectory_file, *samples),
    **nvt_kwargs,
)


# %% [markdown]
"""
After the simulation is complete, we can analyze the trajectory using the
`TorchSimTrajectory` class. This class provides a simple interface for analyzing the
trajectory data.
"""

# %% Open the trajectory file and extract data
with ts.TorchSimTrajectory(trajectory_file) as traj:
    # Read energy arrays
    kinetic_energies = traj.get_array(qty.kinetic_energy.name)
    potential_energies = traj.get_array(qty.potential_energy.name)
    final_energy = potential_energies[-1].item()

    # Get the atomic configurations
    all_atoms = [traj.get_atoms(idx) for idx in range(len(traj))]

print(f"Final potential energy: {final_energy:.6f} eV")
print(f"Shape of kinetic energy array: {kinetic_energies.shape}")

# Play the trajectory next to its potential energy
mv.trajectory(
    [
        {"structure": atoms, "energy": energy.item()}
        for atoms, energy in zip(all_atoms, potential_energies, strict=True)
    ],
    show_bonds="never",
)


# %% [markdown]
"""
## Using Machine Learning Potentials

TorchSim isn't limited to classical potentials. It also supports machine learning
potentials like MACE for more accurate simulations. Let's run a similar simulation
using MACE:
"""

# %%
from mace.calculators.foundations_models import mace_mp
from torch_sim.models.mace import MaceModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the MACE "small" foundation model
mace = mace_mp(model="small", return_raw_model=True)
mace_model = MaceModel(
    model=mace, device=device, dtype=torch.float64, compute_forces=True
)

# Run the simulation with MACE
final_state = ts.integrate(system=cu_atoms, model=mace_model, **nvt_kwargs)


# %% [markdown]
"""
## Batch Processing Multiple Systems

One of the most powerful features of TorchSim is the ability to simulate multiple
systems in parallel. This is especially useful when working with machine learning
potentials that benefit from GPU acceleration:
"""

# %% Create multiple systems to simulate
fe_atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
fe_atoms_supercell = fe_atoms.repeat((2, 1, 1))
cu_atoms_supercell = cu_atoms.repeat((2, 1, 1))

# Pack them into a list
systems = [cu_atoms, fe_atoms, cu_atoms_supercell, fe_atoms_supercell]


# %% [markdown]
"""
We can simulate all these systems in a single call to `integrate`:
"""

# %% Run batch simulation
final_state = ts.integrate(
    system=systems,  # List of systems to simulate
    model=mace_model,  # Single model for all systems
    **nvt_kwargs,
)

# Convert the final state back to a list of ASE atoms, one per system
final_atoms = final_state.to_atoms()
print(f"Number of systems simulated: {len(final_atoms)}")
print(f"Number of atoms in last system: {len(final_atoms[3])}")


# %% [markdown]
"""
### Batch Trajectory Reporting

When simulating multiple systems, we can save them all to one trajectory file:
"""

# %% Run the simulation with batch reporting
final_state = ts.integrate(
    system=systems,
    model=mace_model,
    trajectory=to_file("tmp/batch_trajectory.h5", *samples),
    **nvt_kwargs,
)


# %% [markdown]
"""
We can analyze each trajectory individually:
"""

# %% Calculate final energy per atom for each system
with ts.BatchTrajectory("tmp/batch_trajectory.h5") as trajectories:
    for sys_idx, traj in enumerate(trajectories):
        final_energy = traj.get_array(qty.potential_energy.name)[-1].item()
        n_atoms = len(traj.get_atoms(-1))
        print(
            f"System {sys_idx}: {final_energy:.6f} eV, {final_energy / n_atoms:.6f} eV/atom"
        )


# %% [markdown]
"""
## Autobatching

Pass `batching=ts.Batching()` to enable batching. On CUDA, the batch size is found by probing the memory. A single CPU model takes the whole input unless you supply a limit such as `ts.Batching(max_atoms=1024)`.
"""


# %% Run the simulation with autobatching
final_state = ts.integrate(
    system=systems,
    model=mace_model,
    batching=ts.Batching(),
    **nvt_kwargs,
)

# %% [markdown]
"""
Otherwise, everything else is the same! The `integrate` function will still report out
trajectory data, calculate properties, and return a final state with the correct
ordering.

## Geometry Optimization

In addition to molecular dynamics, TorchSim provides a high-level API for geometry
optimization. The `optimize` function is similar to `integrate` in that it takes a list
of systems and a model and supports recording and autobatching. The key difference is
that instead of taking `n_steps` and `temperature`, `optimize` takes a `convergence_fn`
that determines when the optimization is converged. By default, the `convergence_fn` will
wait until the energy difference between steps is less than 1 meV.

Note that `optimize` returns the final state even if `max_steps` is reached before
convergence, and warns about it.

Let's use the `optimize` function with the FIRE algorithm to relax our structures:
"""

# %% Optimize multiple systems
final_state = ts.optimize(
    system=systems,
    model=mace_model,
    optimizer=ts.Optimizer.fire,
    max_steps=500,
    cell_filter=ts.CellFilter.unit,
)


# %% [markdown]
"""
### Custom Convergence Criteria

The `optimize` function allows us to specify custom convergence criteria. A convergence
function takes the current state, whose `last_energy` holds the energies before the last
step, and returns a boolean tensor of length `n_systems`.

This is how we'd manually define the default `convergence_fn`:
"""


# %% Define a convergence function based on energy differences
def default_energy_convergence(state):
    # Consider converged when energy change is less than 1 meV
    return torch.abs(state.energy - state.last_energy) < 1e-3


print(f"Converged systems: {default_energy_convergence(final_state).tolist()}")


# %% [markdown]
"""
Any callable with this signature can be passed to `optimize` as `convergence_fn`.
`max_steps` caps the number of optimizer steps per system: systems that haven't
converged by then are returned as they are, and `optimize` warns about them.
"""

# %%
final_state = ts.optimize(
    system=systems,
    model=mace_model,
    optimizer=ts.Optimizer.fire,
    convergence_fn=default_energy_convergence,
    max_steps=100,
    cell_filter=ts.CellFilter.unit,
)

print(f"Final energies: {[round(e, 4) for e in final_state.energy.tolist()]} eV")


# %% [markdown]
"""
For convenience TorchSim provides constructors for common convergence functions:
`ts.generate_energy_convergence_fn` and `ts.generate_force_convergence_fn`. With a cell
filter, the latter also requires the forces on the cell to be below `force_tol`.
Otherwise a crystal at the wrong volume, whose atomic forces vanish by symmetry, would
count as converged right away.
"""

# %% we use metal units for these functions
force_convergence_fn = ts.generate_force_convergence_fn(force_tol=1e-3)

# Run optimization with custom convergence
final_state = ts.optimize(
    system=systems,
    model=mace_model,
    optimizer=ts.Optimizer.fire,
    convergence_fn=force_convergence_fn,  # Custom convergence function
    max_steps=500,
    cell_filter=ts.CellFilter.unit,
)

# Check per-system convergence on the returned state
convergence_tensor = force_convergence_fn(final_state)
print(f"Converged systems: {convergence_tensor.tolist()}")


# %% [markdown]
"""
### Stopping Single Systems and Saving Finished Ones

In a large batch, a cell may collapse until its neighbor list fills the GPU memory and ends the whole run. `stop_when` names conditions that stop only the systems they hold for, while the others go on. Each condition gets the batched state and returns one boolean per system.

`on_finish` receives systems as soon as they leave the batch, with their final state, their last step and the reason they finished: `"converged"`, `"max_steps"`, `"diverged"` for non-finite positions or forces, or the name of a condition. Save them there, and a long job that dies loses only the systems that were still running.
"""


# %%
def thin_cell(state):
    # sheared cells can get thin, and need many periodic images, at constant volume
    heights = 1 / torch.linalg.inv_ex(state.cell).inverse.norm(dim=2)
    return heights.amin(dim=1) < 1.5  # Å


def save(done):
    # stands for inserting the batch into a database
    for idx, step, reason in zip(done.system_indices, done.steps, done.reasons):
        print(f"System {idx} finished at step {step}: {reason}")


with ThreadPoolExecutor(max_workers=1) as pool:
    writes = []
    final_state = ts.optimize(
        system=systems,
        model=mace_model,
        optimizer=ts.Optimizer.fire,
        max_steps=500,
        cell_filter=ts.CellFilter.unit,
        stop_when={
            "collapsed": lambda state: state.volume / state.n_atoms_per_system < 5,
            "thin cell": thin_cell,
        },
        on_finish=lambda done: writes.append(pool.submit(save, done)),
    )
for write in writes:
    write.result()  # raises if it failed


# %% [markdown]
"""
The run waits for `on_finish`, so hand slow writes to a thread as above. Writes still waiting in a thread are lost if the job dies, so write directly if each system must be safe before the run goes on. Without one, `on_finish=finished.append` collects everything in a list. Conditions are checked along with convergence, every `steps_between_swaps` steps, so choose limits well above a collapse, or check more often.

`integrate` takes both arguments too. It checks conditions on every step. With models in processes of their own (`ProcessModel`), conditions must be module-level functions, while `on_finish` can be any function as it runs in your process.

To change a simulation while it runs, wrap a step function. This one limits the timestep of systems with large forces:
"""


# %%
@functools.wraps(ts.fire_step)
def careful_fire_step(state, model, **kwargs):
    state = ts.fire_step(state, model, **kwargs)
    limit = torch.where(ts.system_wise_max_force(state) > 1, 0.05, 1.0)
    state.dt = torch.minimum(state.dt, limit.to(state.dt))
    return state


final_state = ts.optimize(
    system=systems,
    model=mace_model,
    optimizer=(ts.fire_init, careful_fire_step),
    max_steps=500,
)


# %% [markdown]
"""
`integrate` takes such pairs as `integrator`. Keep `functools.wraps` there, as it reads the units of settings like `gamma` from the wrapped function.
"""


# %% [markdown]
"""
## Static Calculations

TorchSim also supports static calculations, which are useful for calculating properties
across a diverse set of systems without any system evolution. This is a great way to compute
elastic properties or run a benchmark against DFT energies.

`static` returns one dictionary per structure. Choose the quantities to compute at step zero with `in_memory`, or omit `trajectory` to get the model's default outputs.
"""

# %%
final_results = ts.static(
    system=systems,
    model=mace_model,
    trajectory=in_memory(every(1, qty.potential_energy, qty.model.stress)),
)

assert len(final_results) == len(systems)
print(f"Static returns {len(final_results)} results, one for each system")

cu_energy = final_results[0]["potential_energy"][-1].item()
print(f"The Cu system has a final energy of {cu_energy:.4f} eV")


# %% [markdown]
"""
## Working with PyMatGen Structures

TorchSim supports PyMatGen Structure objects in addition to ASE Atoms objects:
"""

# %%
from pymatgen.core import Lattice, Structure

# Define a conventional fcc copper cell (4 atoms) using PyMatGen
structure = Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.61), ["Cu"], [[0, 0, 0]])

# Run a simulation starting from the PyMatGen structure
final_state = ts.integrate(system=structure, model=lj_model, **nvt_kwargs)

# Convert the final state back to a PyMatGen structure
final_structure = final_state.to_structures()


# %% [markdown]
"""
## Logging

The runners log their progress through Python's `logging` module. `configure_logging`
prints INFO messages to the console and writes DEBUG and up to a JSON-lines file
(`~/.torchsim/torch_sim.log` unless `log_file` is given). `get_logger` returns a logger
for your own messages that goes to the same handlers.
"""

# %%
from torch_sim.telemetry import configure_logging, get_logger

configure_logging(log_level="INFO", log_file="tutorial.log")
log = get_logger(name="tutorial")

log.info("Running a short NVT simulation")
final_state = ts.integrate(system=cu_atoms, model=lj_model, **nvt_kwargs)


# %% [markdown]
"""
## Conclusion

TorchSim's high-level API provides a simple yet powerful interface for running
molecular simulations:

1. The `integrate` function makes it easy to run MD simulations
2. The `optimize` function handles geometry optimization with custom convergence
3. The `static` function handles static calculations with batching and reporting
4. Built-in support for batch processing multiple systems
5. Seamless integration with trajectory recording
6. Compatible with both ASE and PyMatGen structures

By handling the complexity behind the scenes, these high-level functions let you focus
on the scientific questions rather than simulation details.

For more advanced use cases, you can still access the lower-level components
(integrators, optimizers, etc.) directly, as shown in other tutorials.
"""
