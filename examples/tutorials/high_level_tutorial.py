# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]"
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
* Trajectory reporting and property calculation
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
import os
from typing import Any

import torch_sim as ts
import torch
from ase.build import bulk
from torch_sim.models.lennard_jones import LennardJonesModel

# Create a Lennard-Jones model with parameters for Cu (Halicioglu and Pound, 1975)
lj_model = LennardJonesModel(
    sigma=2.338,  # Å
    epsilon=0.4093,  # eV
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
SMOKE_TEST = os.getenv("CI") is not None  # shortens runs in CI
n_steps = 20 if SMOKE_TEST else 50
final_state = ts.integrate(
    system=cu_atoms,  # Input atomic system
    model=lj_model,  # Energy/force model
    integrator=ts.Integrator.nvt_langevin,  # Integrator to use
    n_steps=n_steps,  # Number of MD steps
    temperature=2000,  # Target temperature (K)
    timestep=0.002,  # Integration timestep (ps)
)


# %% [markdown]
"""
## Trajectory Reporting

While running simulations, we often want to save trajectory data and calculate
properties. The easiest way to do this is to simply specify the `filenames`
argument in the `integrate` function. This will assume some reasonable default
settings for the trajectory reporter and write to the specified files.
"""

# %% The remaining examples reuse the NVT settings from above
nvt_kwargs: dict[str, Any] = dict(
    integrator=ts.Integrator.nvt_langevin,
    n_steps=n_steps,
    temperature=2000,
    timestep=0.002,
)
final_state = ts.integrate(
    system=cu_atoms,
    model=lj_model,
    trajectory_reporter={"filenames": "lj_trajectory.h5"},
    **nvt_kwargs,
)


# %% [markdown]
"""
Behind the scenes, the `dict` is used to instantiate a `TrajectoryReporter` object,
which then handles the reporting. If you need more control over the trajectory
reporter, you can instantiate it manually and pass it to the `integrate` function.

This makes it easier to customize the trajectory reporter to your needs. Below,
we show how to periodically report additional quantities and manually specify the
frequency that the state is saved.

For more detail, see the [trajectory reporter tutorial](./reporting_tutorial.ipynb).
"""

# %% Define the output trajectory file
trajectory_file = "lj_trajectory.h5"

# Define property calculators to track energies
# - Calculate potential energy every 10 steps
# - Calculate kinetic energy every 20 steps
prop_calculators = {
    10: {"potential_energy": lambda state: state.energy},
    20: {
        "kinetic_energy": lambda state: ts.calc_kinetic_energy(
            momenta=state.momenta, masses=state.masses, system_idx=state.system_idx
        )
    },
}

# Create a reporter that saves the state every 10 steps
reporter = ts.TrajectoryReporter(
    trajectory_file,
    state_frequency=10,  # Save the state every 10 steps
    prop_calculators=prop_calculators,
)


# %% [markdown]
"""
Now we can run the simulation with trajectory reporting:
"""

# %% Run the simulation with trajectory reporting
final_state = ts.integrate(
    system=cu_atoms,
    model=lj_model,
    trajectory_reporter=reporter,  # Add the reporter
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
    kinetic_energies = traj.get_array("kinetic_energy")
    potential_energies = traj.get_array("potential_energy")
    final_energy = potential_energies[-1].item()

    # Get the final atomic configuration
    final_atoms = traj.get_atoms(-1)

print(f"Final potential energy: {final_energy:.6f} eV")
print(f"Shape of kinetic energy array: {kinetic_energies.shape}")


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
    model=mace,
    device=device,
    dtype=torch.float64,
    compute_forces=True,
)

# Run the simulation with MACE
final_state = ts.integrate(
    system=cu_atoms,
    model=mace_model,
    **nvt_kwargs,
)


# %% [markdown]
"""
## Batch Processing Multiple Systems

One of the most powerful features of TorchSim is the ability to simulate multiple
systems in parallel. This is especially useful when working with machine learning
potentials that benefit from GPU acceleration:
"""

# %% Create multiple systems to simulate
fe_atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
supercell = [2, 1, 1] if SMOKE_TEST else [2, 2, 2]  # smaller supercells in CI
fe_atoms_supercell = fe_atoms.repeat(supercell)
cu_atoms_supercell = cu_atoms.repeat(supercell)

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

When simulating multiple systems, we can save each to its own trajectory file:
"""

# %% Create individual filenames for each system
filenames = [f"tmp/batch_traj_{i}.h5" for i in range(len(systems))]

# Create a reporter that handles multiple trajectories
batch_reporter = ts.TrajectoryReporter(
    filenames,
    state_frequency=10,
    prop_calculators=prop_calculators,
)

# Run the simulation with batch reporting
final_state = ts.integrate(
    system=systems,
    model=mace_model,
    trajectory_reporter=batch_reporter,
    **nvt_kwargs,
)


# %% [markdown]
"""
We can analyze each trajectory individually:
"""

# %% Calculate final energy per atom for each system
for sys_idx, filename in enumerate(filenames):
    with ts.TorchSimTrajectory(filename) as traj:
        final_energy = traj.get_array("potential_energy")[-1].item()
        n_atoms = len(traj.get_atoms(-1))
        print(
            f"System {sys_idx}: {final_energy:.6f} eV, {final_energy / n_atoms:.6f} eV/atom"
        )


# %% [markdown]
"""
## Autobatching

The `integrate` function also supports autobatching, which automatically determines
the maximum number of systems that can fit in memory and splits up the systems to make
optimal use of the GPU. This abstracts away the complexity of managing memory when
running more systems than can fit on the GPU.

Ignore the following cell, it just exists so that the example runs on CPU.
"""


# %%
# skip the GPU memory probe so the tutorial runs on CPU
ts.autobatching.determine_max_batch_size = lambda *args, **kwargs: 10  # ty: ignore[invalid-assignment]


# %% [markdown]
"""
We enable autobatching by simply setting the `autobatcher` argument to `True`.
"""

# %% Run the simulation with autobatching
final_state = ts.integrate(
    system=systems,
    model=mace_model,
    autobatcher=True,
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
of systems and a model and support reporting and autobatching. The key difference is
that instead of taking `n_steps` and `temperature`, `optimize` takes a `convergence_fn`
that determines when the optimization is converged. By default, the `convergence_fn` will
wait until the energy difference between steps is less than 1 meV.

Note that `optimize` returns the final state even if `max_steps` is reached before
convergence. To check per-system convergence afterwards, evaluate
`convergence_fn(final_state)` on the returned state.

Let's use the `optimize` function with the FIRE algorithm to relax our structures:
"""

# %% Optimize multiple systems
final_state = ts.optimize(
    system=systems,
    model=mace_model,
    optimizer=ts.Optimizer.fire,
    max_steps=20 if SMOKE_TEST else 10_000,
    init_kwargs=dict(cell_filter=ts.CellFilter.unit),
)


# %% [markdown]
"""
### Custom Convergence Criteria

The `optimize` function allows us to specify custom convergence criteria. The inputs to the
convergence function are `state` and `last_energy`. The `state` is a `SimState` object
that contains the current state of the system and the `last_energy` is the energy of the
previous step. The convergence function should return a boolean tensor of length
`n_systems`.

This is how we'd manually define the default `convergence_fn`:
"""


# %% Define a convergence function based on energy differences
def default_energy_convergence(state, last_energy):
    # Consider converged when energy change is less than 1 meV
    if last_energy is None:
        return False
    energy_diff = torch.abs(last_energy - state.energy)
    return energy_diff < 1e-3


# we arbitrarily add energy so nothing is converged
convergence_tensor = default_energy_convergence(final_state, final_state.energy + 1)
print(f"Any converged? {torch.any(convergence_tensor).item()}")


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
    max_steps=20 if SMOKE_TEST else 100,
    init_kwargs=dict(cell_filter=ts.CellFilter.unit),
)

print(f"Final energies: {[round(e, 4) for e in final_state.energy.tolist()]} eV")


# %% [markdown]
"""
For convenience TorchSim provides constructors for common convergence functions:
`ts.generate_energy_convergence_fn` and `ts.generate_force_convergence_fn`. Since the
cell filter relaxes the cell too, we pass `include_cell_forces=True`. Otherwise a
crystal at the wrong volume, whose atomic forces vanish by symmetry, would count as
converged right away.
"""

# %% we use metal units for these functions
force_convergence_fn = ts.generate_force_convergence_fn(
    force_tol=1e-3, include_cell_forces=True
)

# Run optimization with custom convergence
final_state = ts.optimize(
    system=systems,
    model=mace_model,
    optimizer=ts.Optimizer.fire,
    convergence_fn=force_convergence_fn,  # Custom convergence function
    max_steps=40 if SMOKE_TEST else 10_000,
    init_kwargs=dict(cell_filter=ts.CellFilter.unit),
)

# Check per-system convergence on the returned state
convergence_tensor = force_convergence_fn(final_state)
print(f"Converged systems: {convergence_tensor.tolist()}")


# %% [markdown]
"""
## Static Calculations

TorchSim also supports static calculations, which are useful for calculating properties
across a diverse set of systems without any system evolution. This is a great way to compute
elastic properties or run a benchmark against DFT energies.

The `static` function is similar to `integrate` and `optimize` in that it takes a list of structures
and a model while supporting batching and reporting. The key difference is that `static` does not
return a final state, but rather a list of dictionaries containing the outputs of any `prop_calculators`
specified in the `TrajectoryReporter`.
"""

# %% static will report all of the properties for each system, regardless of frequency
prop_calculators = {
    10: {"potential_energy": lambda state: state.energy},
    20: {"stress": lambda state: state.stress},
}

final_results = ts.static(
    system=systems,
    model=mace_model,
    # we don't want to save any trajectories this time, just get the properties
    trajectory_reporter={"filenames": None, "prop_calculators": prop_calculators},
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
final_state = ts.integrate(
    system=structure,
    model=lj_model,
    **nvt_kwargs,
)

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
final_state = ts.integrate(
    system=cu_atoms,
    model=lj_model,
    integrator=ts.Integrator.nvt_langevin,
    n_steps=10,
    temperature=2000,
    timestep=0.002,
)


# %% [markdown]
"""
## Conclusion

TorchSim's high-level API provides a simple yet powerful interface for running
molecular simulations:

1. The `integrate` function makes it easy to run MD simulations
2. The `optimize` function handles geometry optimization with custom convergence
3. The `static` function handles static calculations with batching and reporting
4. Built-in support for batch processing multiple systems
5. Seamless integration with trajectory reporting
6. Compatible with both ASE and PyMatGen structures

By handling the complexity behind the scenes, these high-level functions let you focus
on the scientific questions rather than simulation details.

For more advanced use cases, you can still access the lower-level components
(integrators, optimizers, etc.) directly, as shown in other tutorials.
"""
