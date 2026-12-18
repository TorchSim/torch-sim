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

- `ts.Integrator.nvt_langevin` and `ts.Integrator.npt_langevin` include stochastic terms by design. The `rng` generator controls **both** the initial momenta sampling **and** all per-step stochastic noise (Langevin OU noise, V-Rescale draws, C-Rescale barostat noise, etc.). It is stored on the state and automatically advances on every step, so running the same seed twice produces identical trajectories.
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

By default each batch uses one `torch.Generator`. Changing batch membership or order changes the draws, and batches after the first receive new seeds on each call. A fixed `Batching.plan` preserves membership but does not store generator state.

Call `state.seed_systems(42)` once before batching to make built-in MD draws follow each system through slicing, reordering and restarts. Alternatively, supply one distinct integer seed per system to assign stable identities before changing input order. The opt-in mode makes separate draws per system, including initial momenta, Langevin noise, velocity rescaling and replica exchange. Save the complete state to continue the streams. Assigning `state.rng` switches back to batch draws.

Use the same device type for the entire run. Model reductions, hardware differences and user-defined callbacks can still change numerical results.

### Serialising state for reproducible restarts

To resume a simulation and ensure determinism you need to persist and reload the complete state, including the `torch.Generator` RNG state. The simplest approach is to pickle the whole state with `torch.save()`, which keeps its class and the fields specific to its integrator, such as the Nosé-Hoover `chain`:

```python
# save
torch.save(state, "checkpoint.pt")

# restore (weights_only=False needed to unpickle the state and its torch.Generator)
restored = torch.load("checkpoint.pt", weights_only=False)
```

This captures positions, momenta, forces, energy, cell, thermostat variables and the `torch.Generator` in a single file.

`ts.integrate` continues the run of a state returned by the same integrator without initializing it again: positions, momenta, the generator, Nosé-Hoover chains, barostat variables and init settings such as `tau_p` carry over, so two calls of n steps end bit-identically where one call of 2n steps does. `temperature`, `timestep` and step settings such as `external_pressure` come from the new call, while init settings raise; change a stored one by writing it where the state keeps it (e.g. `state.tau_p` or `state.chain.tau`), in internal units. Defaults derived from the timestep, such as `tau_p`, keep the first call's timestep. With batching, use `seed_systems` for a stochastic restart.

> **Pickle caveat**: The pickled state requires `weights_only=False` and may not unpickle across PyTorch or TorchSim versions. For the default batch generator only, save the RNG state as a plain `uint8` tensor. The example below omits per-system streams. Save the complete state when using `seed_systems`.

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
