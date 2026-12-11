# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[io]"
# ]
# ///


# %% [markdown]
"""
# Reproducible Restarts from Stopped Simulations

This tutorial demonstrates how to save and restore simulation state to enable
reproducible restarts. We run 50 steps of MD, save the state (including RNG state),
resume for another 50 steps, and verify the result is identical to 100 uninterrupted
steps.

For stochastic integrators like Langevin dynamics, you must save the random number
generator (RNG) state alongside positions, momenta, and other state variables.
Without it, the stochastic noise will differ on restart and the trajectory will diverge.
"""

# %% [markdown]
"""
## Setup
"""

# %%
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_sim as ts
from ase.build import bulk
from torch_sim.models.lennard_jones import LennardJonesModel

# All generated files go in this directory
restart_dir = Path("restart_files")
restart_dir.mkdir(exist_ok=True)

seed = 42

lj_model = LennardJonesModel(
    sigma=2.0,
    epsilon=0.1,
    device=torch.device("cpu"),
    dtype=torch.float64,
)

si_atoms = bulk("Si", "diamond", a=5.43, cubic=True)

initial_state = ts.initialize_state(
    si_atoms, device=torch.device("cpu"), dtype=torch.float64
)
initial_state.rng = seed  # seed the SimState RNG for reproducibility

print(f"Initial state: {initial_state.n_atoms} atoms")

# Every run below uses the same NVT Langevin settings and saves frames with velocities
nvt_kwargs: dict[str, Any] = dict(
    model=lj_model, integrator=ts.Integrator.nvt_langevin, temperature=300, timestep=0.001
)


def make_reporter(filename: str, **kwargs) -> ts.TrajectoryReporter:
    return ts.TrajectoryReporter(
        filenames=filename,
        state_frequency=10,
        state_kwargs={"save_velocities": True},
        **kwargs,
    )


# %% [markdown]
"""
## Part 1: Run 50 Steps, Save State, Resume for 50 More

We save the complete state with `torch.save()`. It pickles the state object, so its
class, its integrator-specific fields and its `torch.Generator` (RNG) are included — no
need to save them separately.

**PyTorch 2.6+**: You must pass `weights_only=False` to `torch.load()` to unpickle a
state and its `torch.Generator`.
"""

# %%
# Run first 50 steps
trajectory_file_restart = str(restart_dir / "restart_trajectory.h5")
reporter_restart = make_reporter(trajectory_file_restart)

state_after_50 = ts.integrate(
    system=initial_state.clone(),
    n_steps=50,
    trajectory_reporter=reporter_restart,
    **nvt_kwargs,
)
reporter_restart.close()

# Save the complete state (including RNG) in one file
checkpoint_file = str(restart_dir / "checkpoint.pt")
torch.save(state_after_50, checkpoint_file)
print(f"Saved checkpoint after 50 steps to {checkpoint_file}")

# %% [markdown]
"""
Now restore the state and continue for another 50 steps:
"""

# %%
# Load checkpoint (weights_only=False needed to unpickle the state in PyTorch 2.6+)
restored_state = torch.load(checkpoint_file, weights_only=False)

# Verify RNG was restored
assert torch.equal(restored_state.rng.get_state(), state_after_50.rng.get_state())
print(f"Restored state: {restored_state.n_atoms} atoms, RNG matches ✓")

# Continue for another 50 steps (append to existing trajectory)
reporter_restart_continued = make_reporter(
    trajectory_file_restart, trajectory_kwargs={"mode": "a"}
)

state_after_100_restart = ts.integrate(
    system=restored_state,
    n_steps=50,
    trajectory_reporter=reporter_restart_continued,
    **nvt_kwargs,
)
reporter_restart_continued.close()
print("Completed restart simulation: 50 + 50 = 100 steps")

# %% [markdown]
"""
## Part 2: Run 100 Steps Continuously for Comparison
"""

# %%
trajectory_file_continuous = str(restart_dir / "continuous_trajectory.h5")
reporter_continuous = make_reporter(trajectory_file_continuous)

state_after_100_continuous = ts.integrate(
    system=initial_state.clone(),  # same atoms and RNG seed as the restarted run
    n_steps=100,
    trajectory_reporter=reporter_continuous,
    **nvt_kwargs,
)
reporter_continuous.close()
print("Completed continuous simulation: 100 steps")

# %% [markdown]
"""
## Part 3: Compare Trajectories

Both runs started from the same initial state and seed. The restarted run saved and
restored the RNG state at step 50. If everything is correct, the trajectories should
match exactly:
"""

# %%
assert torch.equal(
    state_after_100_restart.rng.get_state(),
    state_after_100_continuous.rng.get_state(),
)
print("Final RNG states match")


def read_frames(filename: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with ts.TorchSimTrajectory(filename, mode="r") as traj:
        steps = traj.get_steps("positions")
        return steps, traj.get_array("positions"), traj.get_array("velocities")


steps_restart, positions_restart, velocities_restart = read_frames(
    trajectory_file_restart
)
steps_continuous, positions_continuous, velocities_continuous = read_frames(
    trajectory_file_continuous
)
print(f"Comparing {len(steps_restart)} frames at steps: {steps_restart.tolist()}")

# Frames must be bit-identical, not merely close
np.testing.assert_array_equal(steps_restart, steps_continuous)
np.testing.assert_array_equal(positions_restart, positions_continuous)
np.testing.assert_array_equal(velocities_restart, velocities_continuous)
print("Restarted and continuous trajectories match exactly.")

# %% [markdown]
"""
## Key Takeaways

1. **Save with `torch.save(state, ...)`**: This captures everything — positions,
   momenta, forces, energy, cell, and the `torch.Generator` RNG state — in a single
   checkpoint file.

2. **Restore with `torch.load(..., weights_only=False)`**: The state comes back as the
   class it was saved as, with its RNG state, without any extra steps.

3. **Use append mode** (`trajectory_kwargs={"mode": "a"}`) in `TrajectoryReporter`
   to continue an existing trajectory file.

4. **Pickle caveats**: The pickled state requires `weights_only=False` and may not
   load across PyTorch or TorchSim versions. For portable
   checkpoints, save tensors normally and use `state.rng.get_state()` to extract the
   RNG state as a plain `uint8` tensor that works with `weights_only=True`.

5. **Verify**: Always compare restarted trajectories to continuous runs.
"""

# %%
# Cleanup
import shutil

shutil.rmtree(restart_dir)
print(f"Cleaned up {restart_dir}/")
