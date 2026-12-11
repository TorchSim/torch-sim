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

In PyTorch, `torch.manual_seed()` only seeds the default global generator, i.e. the generator used in `torch.rand(..., generator=None)` if the generator isn't specified. TorchSim internally uses a `torch.Generator()` in the form of `SimState.rng` for all algorithmic randomness in core code. An unseeded state seeds it from the global generator when `rng` is first used. After `torch.manual_seed()` a fixed script is therefore reproducible, but its random streams shift whenever other code draws from the global generator first, for example a model initializing its weights. **You must explicitly seed your SimStates to ensure determinism**.

```python
sim_state = ts.initialize_state(atoms, device, dtype)
sim_state.rng = 42  # fixes the stream, whatever else uses the global generator
```

### Deterministic vs stochastic integrators in TorchSim

- `ts.Integrator.nvt_langevin` and `ts.Integrator.npt_langevin_anisotropic` include stochastic terms by design. The `rng` generator controls **both** the initial momenta sampling **and** all per-step stochastic noise (Langevin OU noise, V-Rescale draws, C-Rescale barostat noise, etc.). It is stored on the state and automatically advances on every step, so running the same seed twice produces identical trajectories.
- `ts.Integrator.nvt_nose_hoover` and `ts.Integrator.nve` are deterministic at the
  algorithmic level, but they still draw their starting momenta from `state.rng`.

For the simplest path to reproducibility, seed the state and use a deterministic integrator such as Nosé-Hoover:

```python
import torch_sim as ts

state = ts.initialize_state(atoms, device, dtype)
state.rng = 42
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

### Batching and reproducibility

Because TorchSim runs batched simulations, all systems in a batch share a single `torch.Generator`. Random numbers are drawn in a fixed order each step, so **identical batch composition** is required for exact reproducibility. Changing which systems are in a batch (or their order) will consume random numbers differently and cause trajectories to diverge.

A `BinningAutoBatcher` gives each batch after the first its own seed drawn from the state's generator, so replicas in different batches get independent noise.

### Serialising state for reproducible restarts

To resume a simulation and ensure determinism you need to persist and reload the complete state, including the `torch.Generator` RNG state. The simplest approach is to pickle the whole state with `torch.save()`, which keeps its class and the fields specific to its integrator, such as the Nosé-Hoover `chain`:

```python
# save
torch.save(state, "checkpoint.pt")

# restore (weights_only=False needed to unpickle the state and its torch.Generator)
restored = torch.load("checkpoint.pt", weights_only=False)
```

This captures positions, momenta, forces, energy, cell, thermostat variables and the `torch.Generator` in a single file.

`ts.integrate` initializes its integrator on every call. That keeps the positions, momenta and generator of a restored state but restarts the integrator's own variables: the Nosé-Hoover chains and, for every NPT integrator, the state of the barostat. A Nosé-Hoover or NPT run continued with a second `ts.integrate` call is therefore not the run it would have been without the restart. NVT Langevin runs continue bit-identically, NVE and V-Rescale runs to floating-point round-off. To continue any run exactly, step the restored state with the integrator's step function, e.g. `ts.nvt_nose_hoover_step`. The step functions take `dt` and `kT` in internal units, so multiply the picoseconds and kelvin that `ts.integrate` takes by `ts.units.MetalUnits.time` and `ts.units.MetalUnits.temperature`.

> **Pickle caveat**: The pickled state requires `weights_only=False` and may not unpickle across PyTorch or TorchSim versions. For portable checkpoints, save the tensors normally and extract the RNG state as a plain `uint8` tensor via `get_state()` — this loads with `weights_only=True` and is version-safe:

```python
# save RNG state as a plain uint8 tensor (no pickle needed)
rng_state = state.rng.get_state()
torch.save(rng_state, "rng_state.pt")

# restore
gen = torch.Generator(device=state.device)
gen.set_state(torch.load("rng_state.pt", weights_only=True))
state.rng = gen
```

See the [reproducible restart tutorial](../tutorials/reproducible_restart_tutorial.ipynb) for a complete worked example.
