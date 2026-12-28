# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]",
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python",
# ]
# ///


# %% [markdown]
"""
# Recording trajectories

Use `torch_sim.recording` to choose which quantities to record, when to sample each one, and where to store the results. Use `TorchSimTrajectory` for direct access to an HDF5 file.

## TorchSimTrajectory: Low-Level Interface

The TorchSimTrajectory does not aim to be a new trajectory standard, but rather
a simple interface for storing and retrieving trajectory data from HDF5 files.
Through the power of HDF5, the TorchSimTrajectory supports:
* Saving arbitrary arrays from the user in a natural way
* First class support for `ts.SimState` objects
* Binary encoding + compression for minimal file sizes
* Easy interoperability with ASE and pymatgen

### Basic Usage

Let's start with the basics usage of the TorchSimTrajectory, writing and reading
arrays of data. This is the operation that all other functionality is built on.
"""

# %%
import ase.io
import matterviz as mv
import torch
import torch_sim as ts

# Open a trajectory file for writing
trajectory = ts.TorchSimTrajectory(
    "basic_traj.h5",
    mode="w",  # 'w' for write, 'r' for read, 'a' for append
    compress_data=True,  # Enable compression
    coerce_to_float32=True,  # Convert float64 to float32 to save space
)

# Write some custom arrays
data = {
    "positions": torch.randn(10, 3),  # [n_atoms, 3] array
    "velocities": torch.randn(10, 3),
}
# save the data at simulation step 1, 2, 3, 4, 5
for step in range(5):
    trajectory.write_arrays(data, steps=step + 1)

# print a summary of the trajectory
print(trajectory)

# we can read back out the positions and the steps they were saved at
positions = trajectory.get_array("positions")
steps = trajectory.get_steps("positions")

trajectory.close()


# %% [markdown]
"""
### Writing SimState Objects

While you can write individual arrays, TorchSimTrajectory provides a convenient method
to write entire SimState objects:
"""

# %%
from ase.build import bulk

# Create a bulk Si diamond structure
state = ts.initialize_state(
    bulk("Si", "diamond", a=5.43), device=torch.device("cpu"), dtype=torch.float64
)

# Open a new trajectory file in a context manager
with ts.TorchSimTrajectory("random_state.h5", mode="w") as traj:
    # Write the state with additional options
    for step in range(5):
        traj.write_state(
            state,
            steps=step + 1,
            save_velocities=False,  # our basic state doesn't have velocities
            save_forces=False,  # our basic state doesn't have forces
            variable_cell=False,  # True for an NPT simulation, where the cell changes
            variable_masses=False,  # True if the masses change between frames
        )
    print(traj)


# %% [markdown]
"""
### Reading Trajectory Data

Once we've written a trajectory, we can get the raw arrays, or read any frame as a
SimState, an ASE Atoms object or a pymatgen Structure.
"""

# %% Open for reading
with ts.TorchSimTrajectory("random_state.h5", mode="r") as traj:
    # Get raw arrays
    positions = traj.get_array("positions")
    steps = traj.get_steps("positions")

    # Get a SimState object from the first frame
    state = traj.get_state(0)

    # Get ase atoms from the third frame
    atoms = traj.get_atoms(2)

    # Get a pymatgen structure from the last frame
    structure = traj.get_state(-1).to_structures()[0]

    # Write an ASE trajectory, with momenta from any saved velocities
    ase.io.write("random_state.traj", [traj.get_atoms(idx) for idx in range(len(traj))])


# %% [markdown]
"""
## Recording structures and quantities

A recording plan describes a run without opening its files. The runners `integrate`, `optimize` and `static` accept a plan through `trajectory=`. For multiple systems, pass one filename for all of them or a list with one per system, in input order.
"""

# %%
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.recording import at, every, frames, in_memory, per_atom, per_system
from torch_sim.recording import quantities as qty
from torch_sim.recording import to_file


lj_model = LennardJonesModel(device=state.device, dtype=state.dtype)
state.seed(42)
thermo = every(10, qty.temperature, qty.kinetic_energy, qty.potential_energy)
structures = frames(every=20, velocities=True)
plan = to_file("md.h5", structures, thermo, metadata={"temperature_K": 300})

final = ts.integrate(
    state,
    lj_model,
    integrator=ts.Integrator.nvt_langevin,
    temperature=300,
    timestep=0.001,
    n_steps=25,
    trajectory=plan,
)
with ts.TorchSimTrajectory("md.h5") as traj:
    print(traj.get_steps("positions"))  # [0, 20, 25]
    print(traj.get_steps(qty.temperature.name))  # [0, 10, 20, 25]

# %% [markdown]
"""
### Many systems in one file

With one filename for several systems, all of them share a file, which is over a hundred times faster to write for a thousand systems than a file for each. `BatchTrajectory` reads it: `get_series` returns the steps and values of an array for every system, and an index gives the `TorchSimTrajectory` of one system, held in memory. `export_system` writes that to a file of its own.
"""

# %%
argon_model = LennardJonesModel(
    sigma=3.405, epsilon=0.0104, cutoff=7.9, device=state.device, dtype=state.dtype
)
argon = bulk("Ar", "fcc", a=5.8, cubic=True).repeat(2)
batch_state = ts.initialize_state([argon] * 3, state.device, state.dtype)
batch_state.seed(42)
target_temperatures = [10, 60, 200]  # K
ts.integrate(
    batch_state,
    argon_model,
    integrator=ts.Integrator.nvt_langevin,
    temperature=target_temperatures,
    timestep=0.004,
    n_steps=1000,
    trajectory=to_file("all.h5", frames(every=25), every(250, qty.temperature)),
)
with ts.BatchTrajectory("all.h5") as batch:
    for steps, values in batch.get_series(qty.temperature.name):
        print(steps.tolist(), values.flatten().tolist())
    print(batch[2])
    trajectories = [
        [batch[idx].get_atoms(frame) for frame in range(len(batch[idx]))]
        for idx in range(3)
    ]

# %% [markdown]
"""
Play the three systems side by side:
"""

# %%
viewers = {
    f"{temperature} K": mv.trajectory(atoms_list, show_bonds="never")
    for temperature, atoms_list in zip(target_temperatures, trajectories, strict=True)
}
mv.widget_grid(viewers)

# %% [markdown]
"""
`every` uses absolute step numbers starting at zero. The runners also save the final sample even when it falls between intervals; pass `include_final=False` to `every` or `frames` for a strict grid. Quantities marked `stateful=True`, such as a correlation function, always stay on their grid. Use `at([0, 10, 25], qty.volume)` to select exact steps or `when(predicate, qty.volume)` for a custom rule. Both sample only the steps they select; pass `include_final=True` to always add the last step of the run.

To continue from a saved simulation state, pass `mode="a"` to `to_file`. The [restart tutorial](./reproducible_restart_tutorial.ipynb) shows how to preserve the random number generator as well.

## Custom quantities and raw predictions

Type `qty.` in your editor to discover built-in quantities. They are also callable directly. `qty.model.forces` reads the model's original prediction, before constraints or cell filters project it. Model quantities reuse the current evaluation and raise if the model did not return the requested tensor.

Custom functions run once on the batch. Specify the leading dimension with `per_system` or `per_atom`. The function name becomes the dataset name. Use `per_system(calculator, name="vacf", stateful=True)` for a calculator that accumulates across calls. Runners reject stateful quantities when they would split, reorder or resume the batch, and a plan holding one keeps accumulating across runs, so create a fresh calculator for each run.
"""


# %%
@per_system
def volume_per_atom(batch: ts.SimState) -> torch.Tensor:
    """Volume per atom in Å³."""
    return batch.volume / batch.n_atoms_per_system


@per_atom
def speed(batch: ts.MDState) -> torch.Tensor:
    """Speed of each atom in internal units."""
    return batch.velocities.norm(dim=-1)


print(qty.center_of_mass(final))
print(volume_per_atom(final))

# %% [markdown]
"""
## Results in memory

`in_memory` takes the same schedules except `frames` and keeps the samples on the CPU instead of writing files. After the run, `results` holds one dictionary per system, in input order also with batching or several replicas. Each entry has the sampled `steps` and their `values`. Running the same plan again replaces them.
"""

# %%
log = in_memory(every(5, qty.temperature))
final = ts.integrate(
    final,
    lj_model,
    integrator=ts.Integrator.nve,
    n_steps=10,
    temperature=300,
    timestep=0.001,
    trajectory=log,
)
steps, temperatures = log.results[0]["temperature"]
print(steps.tolist(), temperatures.flatten().tolist())

# %% [markdown]
"""
## Custom loops

Use `plan.open()` to record in your own loop. The callable returns one dictionary per system, containing only the quantities sampled on this step.
"""

# %%
samples = every(5, speed, volume_per_atom)
predictions = at([0, 10], qty.model.forces)
with to_file("custom.h5", structures, samples, predictions).open() as record:
    dt = torch.tensor(
        0.001 * ts.units.MetalUnits.time, device=final.device, dtype=final.dtype
    )
    for step in range(11):
        if step:
            final = ts.nve_step(state=final, model=lj_model, dt=dt)
        values = record(final, step, final=step == 10)
        print(step, list(values[0]))

# %% [markdown]
"""
For manually evaluated states, supply predictions explicitly. Use `qty.model.per_atom(key)` or `qty.model.per_system(key)` for additional outputs specific to a model.
"""

# %%
outputs = lj_model(state)
with in_memory(predictions).open() as record:
    values = record(state, 0, model_outputs=outputs)
    print(values[0][qty.model.forces.name].shape)
