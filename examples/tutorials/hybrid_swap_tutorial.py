# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]",
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python"
# ]
# ///


# %% [markdown]
"""
# Implementing New Methods

This tutorial demonstrates how to combine different TorchSim components to implement new
simulation methods. We'll implement a hybrid Monte Carlo method that alternates between:
- Molecular dynamics (MD) for local exploration
- Swap Monte Carlo for exchanging atoms of different species between sites

This is an advanced tutorial that will cover:
- Creating custom state objects
- Combining different TorchSim integrators
- Implementing hybrid simulation methods
"""

# %% [markdown]
"""
## Setting up the Environment

First, let's set up our simulation environment and load a model. We'll use MACE
for this example, but any TorchSim compatible model would work.
"""

# %%
import random

import matterviz as mv
import torch
import torch_sim as ts
from ase.neighborlist import neighbor_list
from mace.calculators.foundations_models import mace_mp
from torch_sim.integrators.md import MDState
from torch_sim.models.mace import MaceModel
from torch_sim.monte_carlo import SwapMCState

# Initialize the mace model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mace = mace_mp(model="small", return_raw_model=True)
mace_model = MaceModel(model=mace, device=device)


# %% [markdown]
"""
## Creating the Initial Structure

For this example, we'll create a binary Cu-Zr alloy structure. We use pymatgen's
Structure class to define our system, but you could also use ASE or other formats.
"""

# %%
from pymatgen.core import Lattice, Structure

# Create a 2x2x2 supercell of B2 (CsCl-type) CuZr, 16 atoms
structure = Structure.from_spacegroup(
    "Pm-3m", Lattice.cubic(3.26), ["Cu", "Zr"], [[0, 0, 0], [0.5, 0.5, 0.5]]
)
structure.make_supercell(2)
# Shuffle the species over the sites: the ordered crystal would reject every swap
species = [site.specie for site in structure]
random.Random(0).shuffle(species)
structure = Structure(structure.lattice, species, structure.frac_coords)

# Convert to TorchSim state
state = ts.initialize_state([structure], device=device, dtype=torch.float64)


# %% [markdown]
"""
## Implementing the Hybrid Method

Our hybrid method requires a custom state object that combines properties from both
MD and Monte Carlo states. In TorchSim, we can create this by inheriting from the
MDState class and adding our Monte Carlo-specific attributes.

The key components we'll combine are:
1. NVT Langevin dynamics for local structure exploration
2. Swap Monte Carlo for jumps in configurational space
"""

# %%
from dataclasses import dataclass


@dataclass(kw_only=True)
class HybridSwapMCState(SwapMCState, MDState):
    """State for hybrid MD-Monte Carlo simulations.

    This state class extends the standard MDState with:
    - last_permutation: The atom permutation applied by the last MC move

    All other MD attributes (positions, momenta, forces, etc.) are inherited
    from MDState.
    """


# %% [markdown]
"""
## Setting up the Simulation

Now we'll initialize both the MD and Monte Carlo components. We:
1. Initialize the NVT Langevin integrator
2. Initialize the swap Monte Carlo mover
3. Create our hybrid state that can handle both types of moves
"""

# %%
from torch_sim.units import MetalUnits

kT = 1000 * MetalUnits.temperature

# Seed the state: the MD noise and the swap moves both draw from it
state.seed(42)
# Initialize NVT Langevin dynamics state
md_state = ts.nvt_langevin_init(state=state, model=mace_model, kT=kT)

# Create hybrid state from MD state
hybrid_state = HybridSwapMCState(**md_state.attributes)


# %% [markdown]
"""
## Running the Hybrid Simulation

We'll run our hybrid simulation by alternating between MD and MC moves:
- Every 10 steps, we attempt a swap Monte Carlo move
- All other steps, we perform standard NVT dynamics

This creates a simulation that can both:
- Explore local energy minima through MD
- Make larger jumps in configurational space through swap moves
"""

# %%
initial_atoms = hybrid_state.to_atoms()[0]
unswapped = torch.arange(hybrid_state.n_atoms, device=hybrid_state.device)
accepted_steps = []
energies = []
for step in range(1000):
    if step % 10 == 0:  # Attempt swap Monte Carlo move
        hybrid_state = ts.swap_mc_step(state=hybrid_state, model=mace_model, kT=kT)
        if (hybrid_state.last_permutation != unswapped).any():
            accepted_steps.append(step)
    else:  # Perform MD step
        hybrid_state = ts.nvt_langevin_step(
            state=hybrid_state, model=mace_model, dt=0.002 * MetalUnits.time, kT=kT
        )

    energies.append(hybrid_state.energy.item())

print(f"Accepted {len(accepted_steps)} of 100 swaps")
mv.scatter_plot(
    [
        {"x": list(range(1000)), "y": energies, "label": "MD", "markers": "line"},
        {
            "x": accepted_steps,
            "y": [energies[step] for step in accepted_steps],
            "label": "Accepted swap",
            "markers": "points",
        },
    ],
    x_axis={"label": "Step"},
    y_axis={"label": "Potential energy (eV)"},
)

# %% [markdown]
"""
Each atom in the fully ordered crystal has 8 nearest neighbors of the other element. In a
random alloy, about half of the neighbors are. The accepted swaps increase this fraction:
"""


# %%
def unlike_fraction(atoms):
    """Fraction of nearest neighbor pairs that are of different elements."""
    first, second = neighbor_list("ij", atoms, 3.1)
    return (atoms.numbers[first] != atoms.numbers[second]).mean()


final_atoms = hybrid_state.to_atoms()[0]
structures = {
    f"{name}: {unlike_fraction(atoms):.0%} unlike neighbors": mv.structure(atoms)
    for name, atoms in {"Before": initial_atoms, "After": final_atoms}.items()
}
mv.widget_grid(structures, n_cols=2)


# %% [markdown]
"""
This tutorial demonstrated how to combine different TorchSim components to create
new simulation methods. Key takeaways:

1. TorchSim's components (integrators, MC movers, etc.) are designed to be modular
2. Custom state objects can combine features from different simulation types
3. Complex simulation workflows can be built by mixing and matching components
"""
