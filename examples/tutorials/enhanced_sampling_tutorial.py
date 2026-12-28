# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[io]",
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python",
# ]
# ///


# %% [markdown]
"""
# Exploring a double well with enhanced sampling

Two carbon-mass sites prefer separations of 1 and 2 Å. Starting in the shorter well, can a trajectory pass the saddle at 1.5 Å and reach the longer well? Compare ordinary Langevin dynamics with RMSD metadynamics, parallel tempering and boxed MD in energy space (BXDE). Then learn a coordinate with Loxodynamics and restart its training.

This is an exploration test. A biased first-passage time cannot be interpreted as a physical rate.
"""

# %%
import io
from typing import Any

import matterviz as mv
import torch
import torch_sim as ts
from ase import Atoms

from torch_sim.enhanced_sampling import (
    LoxodynamicsResult,
    PairDistanceDescriptor,
    RMSDBiasModel,
    SkewencoderConfig,
    demux_walkers,
    exchange_acceptance,
    parallel_tempering,
    replica_ladder,
    run_loxodynamics,
)
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.recording import every, in_memory, per_system


N_SYSTEMS = 128
N_STEPS = 2000
BARRIER = 0.18  # eV


class DoubleWell(ModelInterface):
    """Two-site potential with a barrier at 1.5 Å."""

    _device = torch.device("cpu")
    _dtype = torch.float64
    _compute_forces = True
    _compute_stress = False

    def forward(self, state: ts.SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Evaluate the quartic potential and its radial force."""
        displacement = state.positions[1::2] - state.positions[::2]
        distance = displacement.norm(dim=1)
        reduced = (distance - 1.5) / 0.5
        energy = BARRIER * (reduced.square() - 1).square()
        derivative = 8 * BARRIER * reduced * (reduced.square() - 1)
        force = displacement * (derivative / distance)[:, None]
        return {
            "energy": energy,
            "forces": torch.stack((force, -force), dim=1).flatten(0, 1),
        }


potential = DoubleWell()
atoms = Atoms("CC", positions=[[0, 0, 0], [1, 0, 0]])
initial = ts.initialize_state([atoms] * N_SYSTEMS, potential.device, potential.dtype)
initial.seed(581)

# %% [markdown]
"""
## Track both the saddle and the product well

Run the same starting batch with the same seed in each experiment. An in-memory recording samples distances after the integrator has accepted or undone each move. Record the first frame too so that two runs can be joined at a shared configuration.
"""


# %%
def distance(state: ts.SimState) -> torch.Tensor:
    """Separation of each pair."""
    return (state.positions[1::2] - state.positions[::2]).norm(dim=1)


def sample(
    state: ts.SimState, model: ModelInterface, steps: int, *, boxed: bool = False
) -> tuple[torch.Tensor, ts.SimState]:
    """Record the distance of each pair throughout a 300 K run with 1 fs steps."""
    recording = in_memory(every(1, per_system(distance)))
    settings: dict[str, Any] = {"window_steps": 10} if boxed else {}
    final = ts.integrate(
        state,
        model,
        temperature=300,
        timestep=0.001,
        n_steps=steps,
        integrator=ts.Integrator.bxd_langevin if boxed else ts.Integrator.nvt_langevin,
        trajectory=recording,
        **settings,
    )
    return torch.cat([pair["distance"].values for pair in recording.results], 1), final


ordinary, _ = sample(initial, potential, N_STEPS)

# %% [markdown]
"""
## Fill the starting basin with RMSD hills

For this dimer the aligned RMSD is half the change in separation. With `alpha=16` Å⁻² a hill falls to 1/e of its height after a 0.5 Å change in separation. Deposit a 0.05 eV hill every 100 steps and keep the latest ten. Use a fresh history for a new experiment, or save `bias.state_dict()` alongside the MD state to continue.

MD seeds the first reference. Standalone evaluation needs an explicit `bias.push_reference(initial)`. Extra energy and force evaluations leave the history untouched. A recording can also sample `state.rmsd_bias_energy`, `state.rmsd_bias_n_refs` and `state.rmsd_bias_deposited`.
"""

# %%
bias = RMSDBiasModel(0.05, 16.0, update_interval=100)
biased, final = sample(initial, SumModel(potential, bias), N_STEPS)
print("Retained references per system", final.rmsd_bias_n_refs[0].item())

# %% [markdown]
"""
## Let hotter replicas carry the dimer across

Parallel tempering runs replicas of each dimer at a ladder of temperatures in one batch. Every 50 steps neighboring replicas try to swap configurations with the Metropolis criterion, so a configuration that crossed the barrier at 1560 K can descend to 300 K. Each replica keeps its temperature and trajectory file, while `state.replica_walker` records which starting replica's configuration it holds. Unlike the biased runs, the 300 K replicas sample the unbiased Boltzmann distribution.

To demultiplex trajectories by walker, record `state.replica_walker` at the same steps as the frames and pass both to `demux_walkers`. Trajectory frames don't store it, so record it with a `per_system` quantity. In the table below, the PT row counts ladders whose 300 K replica held a stretched configuration at some frame, possibly brought down by a swap, rather than the furthest point of one continuous trajectory.
"""

# %%
ladder, ladder_temps = replica_ladder(initial, [300, 520, 900, 1560])
walker = per_system(lambda state: state.replica_walker, name="walker")
recording = in_memory(every(1, per_system(distance), walker))
tempered_state = ts.integrate(
    ladder,
    potential,
    integrator=parallel_tempering(ts.Integrator.nvt_langevin, exchange_interval=50),
    temperature=ladder_temps,
    timestep=0.001,
    n_steps=N_STEPS,
    trajectory=recording,
)
# (n_frames, 4 * N_SYSTEMS), one column per replica
replica_distances, walkers = (
    torch.cat([replica[name].values for replica in recording.results], dim=1)
    for name in ("distance", "walker")
)
tempered = replica_distances[:, ::4]  # the 300 K replica of each ladder
acceptance = exchange_acceptance(tempered_state).view(N_SYSTEMS, 4)[:, :3]
print("Swap acceptance of neighboring temperatures", acceptance.mean(dim=0).tolist())
# the separation of the configuration that started at 300 K in the first ladder
walker_distances = demux_walkers(replica_distances[:, :4], walkers[:, :4])
print("Furthest separation of the first walker", walker_distances[:, 0].max().item())

# %% [markdown]
"""
## Raise the energy floor, then release it

BXDE rejects moves below a rising potential-energy floor. A floor that helps reach the saddle can also block the descent into the product well. Compare keeping the floor with switching to plain Langevin dynamics for the last quarter of the run. Both continuations start with the same momenta and random stream.

For a stopping rule based on the number of boundaries, pass `stop_when={"five floors": lambda state: state.n_floors >= 5}` to `ts.integrate`. For an energy target, compare `state.energy_floor` with that energy in eV. Each system stops on its own. Record `state.trial_energy` and `state.rejected` to see which moves were undone. BXDE needs a static potential, so disable deposition with `update_interval=None` when using a fixed RMSD restraint.
"""

# %%
tail_steps = N_STEPS // 4
prefix, boxed_state = sample(initial, potential, N_STEPS - tail_steps, boxed=True)
print("Mean rejected trials", boxed_state.n_rejected.double().mean().item())
paths = {"NVT": ordinary, "RMSD": biased, "PT (300 K)": tempered}
for name, keep_floor in (("BXDE", True), ("BXDE then NVT", False)):
    tail, _ = sample(boxed_state, potential, tail_steps, boxed=keep_floor)
    paths[name] = torch.cat((prefix, tail[1:]))

print(f"Systems reaching each distance out of {N_SYSTEMS}")
print("Method          1.5 Å   1.9 Å")
for name, distances in paths.items():
    furthest = distances.amax(dim=0)
    print(f"{name:15} {(furthest >= 1.5).sum():5}   {(furthest >= 1.9).sum():5}")

times = torch.arange(0, N_STEPS + 1, 10) / 1000  # ps
curves = [
    {
        "x": times.tolist(),
        "y": (100 * (path.cummax(dim=0).values >= 1.9).double().mean(dim=1))[
            ::10
        ].tolist(),
        "label": name,
        "markers": "line",
    }
    for name, path in paths.items()
]
mv.scatter_plot(
    curves,
    x_axis={"label": "Time (ps)"},
    y_axis={"label": "Systems that reached the longer well (%)"},
)

# %% [markdown]
"""
## Restart a learned wall

Loxodynamics fits a skewencoder between segments of a single trajectory. Here a pair distance suffices. For larger molecules combine pair distances, angles, signed dihedrals or smooth coordination numbers with `ConcatenatedDescriptor`. If a torsion crosses the ±π cut, encode its sine and cosine in a custom descriptor to keep the inputs continuous. For a periodic trajectory pass the fixed column-vector cell and its periodicity mask to each descriptor.

The short training schedule below demonstrates checkpointing. Use `on_segment` to save a result at a segment boundary or return `True` to stop there. A checkpoint also works partway through a biased segment. Resume with the same model and descriptor. If the base model has its own history, save and restore that separately. Set `save_walls=True` to replay earlier walls at the cost of retaining their weights.
"""

# %%
single = initial[0]
single.seed(581)
descriptor = PairDistanceDescriptor(torch.tensor([[0, 1]]))
result = run_loxodynamics(
    single,
    potential,
    descriptor,
    n_steps=75,
    segment_steps=50,
    timestep=0.0005,
    temperature=300,
    kappa=0.001,
    skewencoder_config=SkewencoderConfig(input_dim=1, hidden_dims=(8,), max_epochs=5),
    save_walls=True,
)
checkpoint = io.BytesIO()
torch.save(result.state_dict(), checkpoint)
checkpoint.seek(0)
restored = LoxodynamicsResult.from_state_dict(torch.load(checkpoint, weights_only=True))
continued = restored.resume(potential, descriptor, n_steps=75)
first_wall = continued.wall(0, descriptor)
print("Steps and walls", continued.step, len(continued.iterations))
print(
    "First wall at the final geometry (eV)",
    first_wall(continued.final_state)["energy"].item(),
)
