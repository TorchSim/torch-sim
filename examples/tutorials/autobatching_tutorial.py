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

The memory probe requires CUDA. On CPU this tutorial sets an explicit atom budget for each batch.

## Understanding Memory Requirements

Before diving into autobatching, let's understand how memory usage is estimated:
"""

# %%
import copy
import os

import torch
import torch_sim as ts
from torch_sim.autobatching import calculate_memory_scalers
from ase.build import bulk
from torch_sim.units import MetalUnits


torch.manual_seed(0)  # for reproducible random displacements and momenta
SMOKE_TEST = os.getenv("CI") is not None

# batch five 16-atom fcc Cu supercells, we choose a small number for fast testing but
# this can be as large as you want
cu_atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 1))
many_cu_atoms = [cu_atoms] * 5

# Can be replaced with any SimState object
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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

# Keep the original weights on CPU for the multi-device example below.
mace = mace_mp(model="small", device="cpu", return_raw_model=True)
mace_model = MaceModel(model=copy.deepcopy(mace), device=device)

probe_memory = device.type == "cuda" and not SMOKE_TEST
if probe_memory:
    max_memory_metric = estimate_max_memory_scaler(
        state, mace_model, metric_values=atom_metric
    )
    print(f"Max memory metric: {max_memory_metric}")


# %% [markdown]
"""
On CUDA the batcher can also run the probe automatically.

## BinningAutoBatcher: Fixed Batching Strategy

Now on to the exciting part, autobatching! The `BinningAutoBatcher` groups states into
batches with a binpacking algorithm, ensuring that we minimize the total number of
batches while maximizing the GPU utilization of each batch. This approach is ideal for
scenarios where all states need to be processed the same number of times, such as
batched integration.

### Basic Usage
"""

# %% Initialize the batcher
batcher = ts.BinningAutoBatcher(
    model=mace_model,
    memory_scales_with="n_atoms",
    max_memory_scaler=None if probe_memory else 32,
)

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

Pass a list of identical model replicas to distribute work across devices. In `integrate` and `static`, each worker takes another batch as soon as it finishes one. A device needs at least one batch to do useful work. In `optimize`, each device draws new optimizer groups from a shared queue as groups converge.

Results return in input order on the first device. Integration seeds follow the batches, so changing the batch size can change the noise. Different device types can also draw different random numbers from the same seed. Optimizer batch composition depends on which systems converge first.

`MaceModel` moves its module in place. Reuse the first replica and copy the CPU weights for each additional GPU. Without CUDA, two CPU replicas exercise the same scheduling code. Here each batch holds one of the five 16-atom systems so even a small example can use several workers.
"""

# %%
devices = [torch.device("cuda", idx) for idx in range(torch.cuda.device_count())]
if not devices:
    devices = [torch.device("cpu")] * 2
replicas = [mace_model]
for extra_device in devices[1 : state.n_systems]:
    replicas.append(MaceModel(model=copy.deepcopy(mace), device=extra_device))

md_state = ts.integrate(
    state,
    replicas,
    integrator=ts.Integrator.nvt_langevin,
    n_steps=5 if SMOKE_TEST else 100,
    temperature=300,
    timestep=0.002,
    autobatcher=ts.BinningAutoBatcher(
        mace_model, memory_scales_with="n_atoms", max_memory_scaler=16
    ),
)
relaxed_state = ts.optimize(
    state,
    replicas,
    optimizer=ts.Optimizer.fire,
    max_steps=10 if SMOKE_TEST else 1_000,
    autobatcher=ts.InFlightAutoBatcher(
        mace_model, memory_scales_with="n_atoms", max_memory_scaler=16
    ),
)
print(f"Relaxed {relaxed_state.n_systems} systems with {len(replicas)} replicas")


# %% [markdown]
"""
For larger runs, increase the batch limit to keep each GPU busy. A recording passed as `trajectory` uses one file per system. Quantities declared `stateful` and `stop_when` need one fixed batch on a single model. Custom callbacks must be safe to run concurrently. Run one multi-device pool at a time per process because PyTorch's compiler settings are process-wide.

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
