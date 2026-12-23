# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]"
# ]
# ///


# %% [markdown]
"""
# Understanding Autobatching

Use the same batching settings for `integrate`, `optimize` and `static`. TorchSim enables batching by default for a list of model replicas. With one model, pass `batching=ts.Batching()` to opt in.

Static calculations and MD keep groups together in fixed batches. Optimization can replace converged groups during the run. The automatic memory probe requires CUDA, so the examples below also show how to set an explicit budget.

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

The runners use the memory scaler to determine the maximum batch size for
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
## One policy for all runners

When you supply replicas, TorchSim splits independent optimizer groups across devices automatically. With one model, pass `batching=ts.Batching()` to enable automatic batching. On CUDA, each GPU first tries a model call on the largest batch the run would need if every GPU got just one, plus a margin. If that fits, the run uses those batches. Otherwise TorchSim searches for the largest batch that fits, measures warmed throughput on the way and targets the smallest tested size within 5% of the best observed rate. Only the active batch is on a GPU, while waiting and finished systems are in CPU memory. The estimate covers model forwards. Leave room for optimizer state, especially dense BFGS Hessians. If you only need the final structures and predictions, pass `keep_optimizer_state=False` to `ts.optimize` to release history as groups finish and avoid padding all Hessians to the largest system. This discards the history required to resume the optimizer.

An explicit limit skips probing. The same policy works for static prediction, MD and optimization. Use `max_atoms` for atom counts or `metric="n_edges", edge_cutoff=6, max_cost=...` for a neighbor budget. Automatic edge calibration charges at least one unit per atom to account for isolated atoms. A callable metric receives a state and returns a sequence or 1D tensor with one nonnegative cost per optimizer group. The runners call it with a state on the CPU.

No metric predicts memory exactly, so a batch within the limit can still be too large for the device. When a model call runs out of memory, the runners evaluate that batch in chunks and split later calls up front. They then try somewhat larger chunks when that would take fewer calls, so a few more calls may fail before the chunk size settles. The run continues and ends with a warning, since each failed call costs time and smaller batches avoid it. Results change only as far as the model's outputs depend on which systems share a batch, typically in the last digits. A single optimizer group that doesn't fit still raises, and so does a model whose memory doesn't shrink with the batch, such as one compiled to pad every call to the largest batch it has seen. On CUDA, a system that only just fits can also fail because the memory PyTorch keeps cached is fragmented, which setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the environment before the first CUDA call usually avoids.
"""

# %%
policy = ts.Batching(max_atoms=32)
plan = policy.plan(state, mace_model)
print(f"Groups per batch: {plan.batches}")
properties = ts.static(state, mace_model, batching=plan)
assert len(properties) == state.n_systems

# %% [markdown]
"""
## Reusing a plan

For `static` and `integrate`, pass a fixed plan to keep batch membership and order. The plan stores group indices and checks on each use that the group layout is the same. It doesn't check costs again, so it stays valid when cells and positions change during MD. You can also choose the groups explicitly. Each group ID must appear exactly once.
"""

# %%
custom = policy.plan(state, mace_model, batches=[[4, 0], [1, 3], [2]])
state.seed(42)
md_state = ts.integrate(
    state,
    mace_model,
    integrator=ts.Integrator.nvt_langevin,
    temperature=300,
    n_steps=5,
    timestep=0.001,
    batching=custom,
)
assert md_state.n_systems == state.n_systems

# %% [markdown]
"""
## Optimization

Optimization replaces converged groups during the run, so it takes a policy instead of a fixed plan. Each worker initializes new groups on its own device. A custom optimizer should keep its settings and convergence decisions independent across groups.
"""

# %%
relaxed = ts.optimize(
    state,
    mace_model,
    optimizer=ts.Optimizer.fire,
    batching=policy,
    max_steps=10 if SMOKE_TEST else 100,
)
assert relaxed.n_systems == state.n_systems

# %% [markdown]
"""
## Datasets larger than memory

The runners take a loaded state or a list of structures. To work through a dataset that does not fit in memory, load it in chunks and pass each chunk to the runner with the same `ts.Batching` object. That object remembers what it measured and probes again only for a chunk with larger or sparser batches than it has tried. A call finishes its last groups without taking new ones from the next chunk, so make a chunk tens of batches large. Structures that only exist once earlier ones have finished have to wait for the next call.
"""

# %%
from itertools import batched

# stands in for structures read lazily from disk
structures = (cu_atoms.repeat((1, 1, 1 + idx % 2)) for idx in range(6))
n_relaxed = 0
for chunk in batched(structures, 3):
    relaxed_chunk = ts.optimize(
        list(chunk),
        mace_model,
        optimizer=ts.Optimizer.fire,
        batching=policy,
        max_steps=10 if SMOKE_TEST else 100,
    )
    n_relaxed += relaxed_chunk.n_systems  # save this chunk's results here
assert n_relaxed == 6

# %% [markdown]
"""
## Custom loops

The runners also drive algorithms of your own. `ts.integrate` and `ts.optimize` accept an `(init, step)` pair of functions in place of a built-in integrator or optimizer, so a step can do more than one kind of move, for example a Monte Carlo swap every few MD steps. `ts.optimize` retires a group once `convergence_fn` is true for all of its systems, so your own criterion decides when a group leaves the batch. It calls the step as `step(state=state, model=model)` and reads `state.energy`. Returned states that are not optimizer states need the default `keep_optimizer_state=True`.

For a computation that is not a simulation, plan the batches and split the state yourself. Each batch comes with the indices of its systems in the input.
"""

# %%
volumes = torch.empty(state.n_systems, dtype=state.dtype, device=state.device)
for batch, system_indices in plan.split(state):
    volumes[system_indices] = torch.linalg.det(batch.cell).abs()
print(f"Cell volumes: {volumes.tolist()}")

# %% [markdown]
"""
## Multiple Devices

Give each device a `ProcessModel`, which builds its model in a process of its own, so that the GPUs don't take turns holding one interpreter's GIL. Its argument builds the model there and must pickle, here a `functools.partial` of `MaceModel` with the CPU weights. Replicas take whole batches from a shared queue as they finish, and optimizer groups as their own converge, so faster devices take more of the work. One limit applies to every replica. Without CUDA, two CPU replicas exercise the same scheduling code. Results return in input order on the first device.

Processes are spawned, which imports the calling script, so in a script create the replicas under `if __name__ == "__main__":`. What runs in them has to pickle as well: pass module-level functions or classes as custom integrators, convergence functions or quantities, not lambdas.

By default, stochastic integrators draw each batch's noise from PyTorch's global generator. Call `state.seed(42)` before partitioning to keep independent random streams through regrouping and restarts. Each system then draws the same numbers in any batch and on any device. Identical noise does not guarantee identical model outputs or trajectories. Replicas in processes of their own seed a copy of an unseeded state from the global generator.
"""


# %%
import functools

from torch_sim.models.process import ProcessModel

devices = [torch.device("cuda", idx) for idx in range(torch.cuda.device_count())]
if not devices:
    devices = [torch.device("cpu")] * 2
replicas = [
    ProcessModel(functools.partial(MaceModel, model=mace, device=replica_device))
    for replica_device in devices[: state.n_systems]
]

md_state = ts.integrate(
    state,
    replicas,
    integrator=ts.Integrator.nvt_langevin,
    n_steps=5 if SMOKE_TEST else 100,
    temperature=300,
    timestep=0.002,
    batching=policy,
)
relaxed_state = ts.optimize(
    state,
    replicas,
    optimizer=ts.Optimizer.fire,
    max_steps=10 if SMOKE_TEST else 1_000,
    batching=policy,
)
print(f"Relaxed {relaxed_state.n_systems} systems with {len(replicas)} replicas")


# %% [markdown]
"""
A recording passed as `trajectory` uses one file per system, which each replica's process writes. Quantities declared `stateful` and `stop_when` need one fixed batch on a single model. A replica's process lives until `close()` or the end of the script.
"""

# %%
for replica in replicas:
    replica.close()
