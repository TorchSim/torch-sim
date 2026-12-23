# Reproducibility

Molecular dynamics trajectories are often not exactly reproducible across runs, even when starting from the same initial structure and parameters.

Two common sources are:

- **Non-deterministic GPU operations**, where floating-point reductions may execute
  in different orders
- **Stochastic integrators** such as Langevin, which add random forces

For many MD tasks this is acceptable because sampling and ensemble statistics matter more than matching a step-by-step trajectory. If you need repeatable trajectories, use deterministic settings.

## Global Deterministic setup in PyTorch

Enable deterministic algorithms and seed random number generators:

```python
import os
import random

import numpy as np
import torch

# Required by CUDA/cuBLAS for some deterministic GEMM paths.
# Set this before any CUDA operations.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

torch.use_deterministic_algorithms(True)
```

If deterministic mode raises a CuBLAS error, ensure `CUBLAS_WORKSPACE_CONFIG` is set before running your script.

One of the main reasons for seeding the global states is to control the determinism of any `ModelInterface` being used to make predictions. It should be noted that models may implement their own PRNG solutions that do not draw from global seeds. As such, setting the global seeds doesn't necessarily ensure deterministic behavior. Please check each model being used on a case-by-case basis if determinism is critical to your workflow.

## Seeding TorchSim SimStates

TorchSim draws all its algorithmic randomness through the state: initial momenta, thermostat and barostat noise, replica exchange, Monte Carlo swaps and Einstein crystal samples call `state.randn` or `state.rand`. A state is either unseeded or seeded:

- An **unseeded** state draws from PyTorch's global generator, like `torch.randn`. After `torch.manual_seed()` a fixed script is reproducible, but its numbers shift whenever other code draws from the global generator first, for example a model initializing its weights, and they depend on how the systems are batched.
- A **seeded** state gives each system a random stream of its own that is stored on the state. A system then draws the same numbers in any batch, on any device and after a restart, whatever else uses the global generator.

**Seed your SimStates explicitly when you need repeatable trajectories**.

```python
sim_state = ts.initialize_state(atoms, device, dtype)
sim_state.seed(42)
```

An integer seeds the systems in their current order. One distinct integer per system, as in `sim_state.seed([3, 1, 4])`, gives each system a stream that doesn't depend on that order. Methods you write yourself are covered by the same seed if they draw with `state.randn(shape)` and `state.rand(shape)`, where `shape[0]` is the number of atoms or of systems. `state.unseed()` drops the streams, which copies of a system can't share.

### Deterministic vs stochastic integrators in TorchSim

- `ts.Integrator.nvt_langevin` and `ts.Integrator.npt_langevin` include stochastic terms by design. The seed controls **both** the initial momenta sampling **and** all per-step stochastic noise (Langevin OU noise, V-Rescale draws, C-Rescale barostat noise, etc.). The streams are stored on the state and advance on every step, so running the same seed twice produces identical trajectories.
- `ts.Integrator.nvt_nose_hoover` and `ts.Integrator.nve` are deterministic at the
  algorithmic level, but they still draw their starting momenta from the state.

For the simplest path to reproducibility, seed the state and use a deterministic integrator such as Nosé-Hoover:

```python
import torch_sim as ts

state = ts.initialize_state(atoms, device, dtype)
state.seed(42)
state = ts.integrate(
    system=state,
    model=model,
    n_steps=500,
    timestep=0.001,
    temperature=300,
    integrator=ts.Integrator.nvt_nose_hoover,
)
```

In practice, exact reproducibility also depends on hardware, driver/library versions, and precision choices.

### Batching, devices and reproducibility

Batches of an unseeded state take their noise from the global generator one after another, so changing batch membership or order changes the draws. Devices can't share that generator reproducibly, and after `torch.manual_seed()` all GPUs hold the same generator state, so `ts.integrate` on several devices, and `ts.optimize` with your own `(init, step)` pair, run an unseeded state on streams seeded from the global generator. Your state and the one it returns stay unseeded.

A seeded state holds one Philox4x32-10 stream per system, a key and a counter stored as integers. The streams follow their systems through slicing, reordering, batching, restarts and device changes, so a system draws the same numbers in any batch and on any device, up to float32 rounding of a few ulp between devices. Copies of a seeded system would draw identical noise, so combining them raises: seed the combined state instead.

Streams cost more per draw than the global generator. One normal number per coordinate took about 0.2 ms for up to a few hundred atoms and 1.6 ms for 16,000 atoms on a CPU, against 0.002 ms and 0.4 ms from the global generator, and 0.6 to 1 ms on an Apple GPU, against about 0.01 ms. On an A100 a draw took 1.4 to 1.5 ms for 32 to 16,000 atoms, against 0.01 ms, which added 37% to a Lennard-Jones Langevin step of 64 systems of 32 atoms and nothing measurable to a MACE step. The cost only shows for cheap classical potentials, where an unseeded state after `torch.manual_seed()` is the faster way to a repeatable single-device script.

Identical random numbers give identical trajectories only if the model's results don't depend on the batch. Model reductions, hardware differences and user-defined callbacks can still change numerical results.

### Serialising state for reproducible restarts

To resume a simulation and ensure determinism you need to persist and reload the complete state. A seeded state stores its random streams as tensors, so they are saved with it. The simplest approach is to pickle the whole state with `torch.save()`, which keeps its class and the fields specific to its integrator, such as the Nosé-Hoover `chain`:

```python
# save
torch.save(state, "checkpoint.pt")

# restore (weights_only=False needed to unpickle the state)
restored = torch.load("checkpoint.pt", weights_only=False)
```

This captures positions, momenta, forces, energy, cell, thermostat variables and the random streams in a single file. An unseeded state can't continue its noise after a restart, as the global generator is not part of it.

Resuming `ts.integrate` with the same integrator preserves positions, momenta, Nosé-Hoover chains, barostat variables and init settings such as `tau_p`.

`temperature`, `timestep` and step settings such as `external_pressure` come from the new call. Passing init settings on resume raises an error. To change one, update the stored value in internal units, such as `state.tau_p` or `state.chain.tau`. Defaults derived from the timestep, such as `tau_p`, keep the first call's timestep.

> **Pickle caveat**: The pickled state requires `weights_only=False` and may not unpickle across PyTorch or TorchSim versions.

See the [reproducible restart tutorial](../tutorials/reproducible_restart_tutorial.ipynb) for a complete worked example.
