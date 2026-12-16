# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]"
# ]
# ///


# %% [markdown]
"""
# Understanding Autobatching

This tutorial provides a detailed guide to using TorchSim's autobatching features,
which help you efficiently process large collections of simulation states on GPUs
without running out of memory.

This is an intermediate tutorial. Autobatching is automatically handled by the
`integrate`, `optimize`, and `static` functions, you don't need to worry about it
unless:
- you want to manually optimize the batch size for your model
- you want to develop advanced or custom workflows

## Introduction

Simulating many molecular systems on GPUs can be challenging when the total number of
atoms exceeds available GPU memory. The `ts.autobatching` module solves this by:

1. Automatically determining optimal batch sizes based on GPU memory constraints
2. Providing two complementary strategies: binning and in-flight
3. Efficiently managing memory resources during large-scale simulations

Let's explore how to use these powerful features!


This next cell can be ignored, it only exists to allow the tutorial to run
in CI on a CPU. Using the AutoBatcher is generally not supported on CPUs.
"""

# %%
import torch_sim as ts


# skip the GPU memory probe so the tutorial runs on CPU
ts.autobatching.determine_max_batch_size = lambda *args, **kwargs: 3  # ty: ignore[invalid-assignment]


# %% [markdown]
"""
## Understanding Memory Requirements

Before diving into autobatching, let's understand how memory usage is estimated:
"""

# %%
import torch
from torch_sim.autobatching import calculate_memory_scalers
from ase.build import bulk
from torch_sim.units import MetalUnits


torch.manual_seed(0)  # for reproducible random displacements and momenta

# batch five 16-atom fcc Cu supercells, we choose a small number for fast testing but
# this can be as large as you want
cu_atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 1))
many_cu_atoms = [cu_atoms] * 5

# Can be replaced with any SimState object
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
state = ts.initialize_state(many_cu_atoms, device=device, dtype=torch.float64)

# Calculate memory scaling factor based on atom count
atom_metric = calculate_memory_scalers(state, memory_scales_with="n_atoms")

# Calculate memory scaling based on atom count and density
density_metric = calculate_memory_scalers(state, memory_scales_with="n_atoms_x_density")

print(f"Atom-based memory metric: {atom_metric}")
print(f"Density-based memory metric: {[f'{m:.2f}' for m in density_metric]}")


# %% [markdown]
"""
Different simulation models have different memory scaling characteristics:

- For models with a fixed cutoff radius (like MACE), density matters, so use
  `"n_atoms_x_density"`
- For models with fixed neighbor counts, or models that regularly hit their max neighbor
  count (like most FairChem models), use `"n_atoms"`

All systems in this tutorial have the same density, so both metrics order them the same
way and we use the simpler `"n_atoms"`.

The autobatchers will use the memory scaler to determine the maximum batch size for
your model. Generally this max memory metric is roughly fixed for a given model and
hardware, assuming you choose the right scaling metric.
"""

# %%
from torch_sim.autobatching import estimate_max_memory_scaler
from mace.calculators.foundations_models import mace_mp
from torch_sim.models.mace import MaceModel

# Initialize your model
mace = mace_mp(model="small", return_raw_model=True)
mace_model = MaceModel(model=mace, device=device)

max_memory_metric = estimate_max_memory_scaler(
    state, mace_model, metric_values=atom_metric
)
print(f"Max memory metric: {max_memory_metric}")


# %% [markdown]
"""
This is a verbose way to determine the max memory metric, we'll see a simpler way
shortly.

## BinningAutoBatcher: Fixed Batching Strategy

Now on to the exciting part, autobatching! The `BinningAutoBatcher` groups states into
batches with a binpacking algorithm, ensuring that we minimize the total number of
batches while maximizing the GPU utilization of each batch. This approach is ideal for
scenarios where all states need to be processed the same number of times, such as
batched integration.

### Basic Usage
"""

# %% Initialize the batcher, the max memory scaler will be computed automatically
batcher = ts.BinningAutoBatcher(model=mace_model, memory_scales_with="n_atoms")

# Load a single batched state or a list of states, it returns the max memory scaler
max_memory_scaler = batcher.load_states(state)
print(f"Max memory scaler: {max_memory_scaler}")


# we define a simple function to process the batch, this could be
# any integrator or optimizer
def process_batch(batch):
    batch.positions += torch.randn_like(batch.positions) * 0.01
    return batch


processed_batches = [process_batch(batch) for batch, _indices in batcher]

# Restore original order of states
final_states = batcher.restore_original_order(processed_batches)


# %% [markdown]
"""
If you don't specify `max_memory_scaler`, the batcher will automatically estimate the
maximum safe batch size through test runs on your GPU. However, the max memory scaler
is typically fixed for a given model and simulation setup. To avoid calculating it
every time, which is a bit slow, you can calculate it once and then include it in the
`BinningAutoBatcher` constructor, as the next example does.

### Example: NVT Langevin Dynamics

Here's a real example running a few steps of NVT dynamics at 300 K on each batch. The
low-level integrator functions take `kT` and `dt` in internal units, hence the
`MetalUnits` factors:
"""

# %% Initialize nvt langevin integrator
kT = 300 * MetalUnits.temperature
nvt_state = ts.nvt_langevin_init(state, mace_model, kT=kT)

# Initialize the batcher, reusing the max memory scaler computed above
batcher = ts.BinningAutoBatcher(
    model=mace_model,
    memory_scales_with="n_atoms",
    max_memory_scaler=max_memory_scaler,
)
batcher.load_states(nvt_state)

print(f"There are {len(batcher.index_bins)} bins")
print(f"The indices of the states in each bin are: {batcher.index_bins}")

finished_states = []
for batch, _indices in batcher:
    for _ in range(5):
        batch = ts.nvt_langevin_step(batch, mace_model, dt=0.001 * MetalUnits.time, kT=kT)
    finished_states.append(batch)

# Restore original order
restored_states = batcher.restore_original_order(finished_states)


# %% [markdown]
"""
## InFlightAutoBatcher: Dynamic Batching Strategy

The `InFlightAutoBatcher` optimizes GPU utilization by dynamically removing
converged states and adding new ones. This is ideal for processes like geometry
optimization where different states may converge at different rates.

The `InFlightAutoBatcher` is more complex than the `BinningAutoBatcher` because
it requires the batch to be dynamically updated. The swapping logic is handled internally,
but the user must regularly provide a convergence tensor indicating which systems in
the state have converged.

### Usage
"""

# %%
# add some random displacements to each system so there is something to relax
state.positions = state.positions + torch.randn_like(state.positions) * 0.05
fire_state = ts.fire_init(
    state=state, model=mace_model, cell_filter=ts.CellFilter.frechet
)

batcher = ts.InFlightAutoBatcher(
    model=mace_model,
    memory_scales_with="n_atoms",
    max_memory_scaler=40,  # two of the 16-atom systems at a time
    max_iterations=100,  # Optional: maximum convergence attempts per state
)
batcher.load_states(fire_state)

# Define a convergence function that checks that the force on each atom and, since the
# cell relaxes too, the cell forces are less than 5e-1
convergence_fn = ts.generate_force_convergence_fn(5e-1, include_cell_forces=True)

# Process states until all are complete
all_converged_states, convergence_tensor = [], None
while True:
    # swap converged states for new ones and collect them
    fire_state, converged_states = batcher.next_batch(fire_state, convergence_tensor)
    all_converged_states.extend(converged_states)
    if fire_state is None:
        break

    # optimize the batch, we stagger the steps to avoid state processing overhead
    for _ in range(10):
        fire_state = ts.fire_step(state=fire_state, model=mace_model)

    # Check which states have converged
    convergence_tensor = convergence_fn(fire_state, None)
    print(f"Systems in current batch: {batcher.current_idx}")

# Restore original order
final_states = batcher.restore_original_order(all_converged_states)
assert len(final_states) == state.n_systems  # all states were processed


# %% [markdown]
"""
## Tracking Original Indices

Both batchers can return the original indices of states, which is useful for
tracking the progress of individual states. This is especially critical when
recording trajectories, as each system keeps its own output file.
"""

# %% Initialize batcher
batcher = ts.BinningAutoBatcher(
    model=mace_model, memory_scales_with="n_atoms", max_memory_scaler=40
)
batcher.load_states(state)

for _batch, indices in batcher:
    print(f"Processing states with original indices: {indices}")


# %% [markdown]
"""
## Multiple Devices

`integrate`, `optimize` and `static` spread their batches over several devices when
they get a list of model replicas, one per device. A worker thread per device takes
the next batch whenever it finishes one, so faster devices take more, and in
`optimize` all devices share the queue of systems still to relax. The batches are
those a single device would run, so a run needs at least as many batches as devices
to keep them all busy. The results come back in input order on the first replica's
device, equal to a single-device run, and each batch keeps its random seed and
per-system settings wherever it runs.

Build every replica with its own copy of the weights: `MaceModel` moves the module
it gets to its device in place, so replicas built from one module would share it.
This cell uses all GPUs if there are several and lets the CPU stand in for two
devices otherwise.
"""

# %%
import copy
import os

SMOKE_TEST = os.getenv("CI") is not None  # shortens the runs in CI
n_gpus = torch.cuda.device_count()
devices = (
    [torch.device("cuda", idx) for idx in range(n_gpus)]
    if n_gpus > 1
    else [torch.device("cpu")] * 2
)
replicas = [MaceModel(model=copy.deepcopy(mace), device=device) for device in devices]

md_state = ts.integrate(
    state,
    replicas,
    integrator=ts.Integrator.nvt_langevin,
    n_steps=5 if SMOKE_TEST else 100,
    temperature=300,
    timestep=0.002,
    autobatcher=True,
)
relaxed_state = ts.optimize(
    state,
    replicas,
    optimizer=ts.Optimizer.fire,
    max_steps=10 if SMOKE_TEST else 1_000,
    autobatcher=True,
)
print(f"Relaxed {relaxed_state.n_systems} systems on {len(devices)} devices")


# %% [markdown]
"""
Each device runs its own thread, and PyTorch releases Python's global interpreter
lock while it runs operations, so the devices work at the same time when the batches
are large enough for the GPU work to outweigh the Python code driving it. A
recording passed as `trajectory` works as on one device, with one file per system.
Quantities declared `stateful` and `stop_when` need one fixed batch, so they run on a
single model only. To use several nodes, give each node its share of the systems, e.g.
`state[rank::world_size]`.

## Conclusion

TorchSim's autobatching provides powerful tools for GPU-efficient simulation of
multiple systems:

1. Use `BinningAutoBatcher` for simpler workflows with fixed iteration counts
2. Use `InFlightAutoBatcher` for optimization problems with varying convergence
   rates
3. Let the library handle memory management automatically, or specify limits manually
4. Pass a list of model replicas to spread the batches over several GPUs

By leveraging these tools, you can efficiently process thousands of states on a single
GPU without running out of memory!
"""
