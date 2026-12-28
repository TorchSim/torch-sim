# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[io]",
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python",
# ]
# ///


# %% [markdown]
"""
# Nudged Elastic Band

The nudged elastic band (NEB) method finds the minimum-energy path between two
endpoints and, with a climbing image, the saddle point and barrier along it. TorchSim
optimizes many bands together: every band is one optimizer group (`group_idx`) of a
batched `SimState`, so all images share each model call, FIRE adapts its step size per
band and a band leaves the batch once it has converged.

This tutorial computes the barrier for a vacancy to hop in solid argon at three
lattice constants, with a Lennard-Jones potential that keeps it fast on a CPU. In a
real workflow, the model would be a machine learning interatomic potential and the
bands different defects, reactions or starting guesses.

For transitions between crystal structures, where the cell changes too, see the
[solid-state NEB tutorial](./solid_state_neb_tutorial.ipynb).
"""

# %%
import matterviz as mv
import numpy as np
import torch
from ase.build import bulk

import torch_sim as ts
from torch_sim.constraints import FixAtoms
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.workflows.neb import interpolate_path, run_neb


# the cutoff lies between the fifth and sixth neighbor shells of all three lattices
model = LennardJonesModel(sigma=3.405, epsilon=0.0104, cutoff=8.8, dtype=torch.float64)

# %% [markdown]
"""
## Endpoints

Each endpoint pair is a 2x2x2 supercell of fcc argon with one atom removed. In the
final state, a nearest neighbor has hopped into the vacancy. We pick the neighbor
across the cell boundary: `interpolate_path` works with the minimum-image convention, so
the hop goes through the boundary instead of across the whole cell.

Bands can shift as a whole in a periodic cell, so we fix the atom farthest from the
hop to pin them. Constraints such as `FixAtoms` must match on both endpoints and are
copied to every image.
"""


# %%
def vacancy_hop(lattice_constant: float) -> tuple[ts.SimState, ts.SimState]:
    """Endpoints of a vacancy hop in an fcc argon supercell."""
    crystal = bulk("Ar", "fcc", a=lattice_constant, cubic=True).repeat((2, 2, 2))
    distances = crystal.get_distances(0, range(len(crystal)), mic=True)
    raw_distances = np.linalg.norm(crystal.positions - crystal.positions[0], axis=1)
    neighbors = np.flatnonzero(np.isclose(distances, distances[1:].min()))
    hopper = neighbors[np.argmax(raw_distances[neighbors])]
    farthest = int(np.argmax(distances))

    final = crystal.copy()
    final.positions[hopper] = crystal.positions[0]
    endpoints = []
    for atoms in (crystal, final):
        state = ts.initialize_state(atoms[1:], model.device, model.dtype)
        # atom indices shift by one after removing atom 0
        state.constraints = [FixAtoms(atom_idx=[farthest - 1])]
        endpoints.append(state)
    return endpoints[0], endpoints[1]


lattice_constants = [5.2, 5.26, 5.4]
initial, final = (
    ts.concatenate_states(states)
    for states in zip(*map(vacancy_hop, lattice_constants), strict=True)
)

# %% [markdown]
"""
NEB needs relaxed endpoints. We relax them at fixed cell, since NEB keeps the cell fixed.
The output of `ts.optimize` goes into `interpolate_path` as is.
"""

# %%
initial, final = (
    ts.optimize(
        endpoints,
        model,
        optimizer=ts.Optimizer.fire,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-3),
    )
    for endpoints in (initial, final)
)

# %% [markdown]
"""
## Running the bands

`interpolate_path` builds one band per pair of endpoints. Each holds `n_images + 2`
systems, the endpoints included, which stay fixed. If straight lines between the endpoints
push atoms together, pass `interpolation="idpp"` to start from bands that keep them apart.

`run_neb` optimizes the bands with `ts.optimize`, which gets all further keyword arguments.
Here, a batch limit with room for two bands shows the batching: the third band starts when
the first one has converged. `run_neb` also takes its own results, for example to continue
with a tighter `force_tol`.
"""

# %%
n_images = 5
n_atoms_per_band = initial.n_atoms // initial.n_systems * (n_images + 2)
batching = ts.Batching(max_atoms=2 * n_atoms_per_band)
bands = interpolate_path(initial, final, n_images)
bands = run_neb(bands, model, climb=True, force_tol=0.01, batching=batching)

# %% [markdown]
"""
The result holds the bands one after another, each band's images in order. Its
`energy` is the true energy of every image, while `forces` holds the NEB forces, which
are below `force_tol` once a band has converged.
"""

# %%
energies = bands.energy.view(len(lattice_constants), n_images + 2)
profiles = 1000 * (energies - energies[:, :1])  # meV
barriers = profiles.max(dim=1).values
max_force = ts.system_wise_max_force(bands).max()
print(f"Largest NEB force: {max_force:.4f} eV/Å")

mv.scatter_plot(
    [
        {
            "x": list(range(n_images + 2)),
            "y": profile.tolist(),
            "label": f"a = {lattice_constant} Å, barrier {barrier:.0f} meV",
            "markers": "line+points",
        }
        for lattice_constant, barrier, profile in zip(
            lattice_constants, barriers, profiles, strict=True
        )
    ],
    x_axis={"label": "Image"},
    y_axis={"label": "Energy (meV)"},
)

# %% [markdown]
"""
The barrier grows as the lattice shrinks, since the hopping atom squeezes between its
neighbors at the saddle point. Play the images of the first band to watch it hop:
"""

# %%
first_band = bands[: n_images + 2]
frames = [
    {"structure": atoms, "energy": energy}
    for atoms, energy in zip(
        first_band.to_atoms(), first_band.energy.tolist(), strict=True
    )
]
mv.trajectory(frames, show_bonds="never", fps=3)

# %%
assert (barriers.diff() < 0).all()
assert max_force < 0.01
