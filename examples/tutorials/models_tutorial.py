# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]",
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python",
# ]
# ///


# %% [markdown]
"""
# Evaluating Models and Neighbor Lists

This tutorial shows how to evaluate TorchSim models directly on a `SimState`: a
classical Lennard-Jones potential on a hand-built Argon crystal, and the MACE
machine-learning potential on a batch of Silicon structures. It closes with the batched
neighbor-list functions that models use under the hood.
"""

# %% [markdown]
"""
## Lennard-Jones Model

A `SimState` only needs positions, masses, cell, atomic numbers and periodic boundary
conditions. Here we build a 4x4x4 supercell of face-centered cubic (FCC) Argon by hand
from the four-atom conventional cell, with a lattice constant of 5.26 Å.
"""

# %%
import itertools

import matterviz as mv
import numpy as np
import torch
from ase.build import bulk

import torch_sim as ts
from torch_sim.models.lennard_jones import LennardJonesModel


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32

a_len = 5.26  # FCC Argon lattice constant in Å

# corner and face-center positions of the FCC unit cell in fractional coordinates
base_positions = torch.tensor(
    [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
    device=device,
    dtype=dtype,
)

# offset the unit cell into a 4x4x4 supercell, then scale by the lattice constant
cell_offsets = torch.tensor(
    list(itertools.product(range(4), repeat=3)), device=device, dtype=dtype
)
positions = (cell_offsets[:, None] + base_positions).reshape(-1, 3) * a_len

cell = 4 * a_len * torch.eye(3, device=device, dtype=dtype)
atomic_numbers = torch.full((positions.shape[0],), 18, device=device, dtype=torch.int)
masses = torch.full((positions.shape[0],), 39.948, device=device, dtype=dtype)

state = ts.SimState(
    positions=positions,
    masses=masses,
    cell=cell.unsqueeze(0),
    atomic_numbers=atomic_numbers,
    pbc=True,
)
print(f"{state.n_atoms} atoms in {state.n_systems} system")

# %% [markdown]
"""
`sigma` is the distance at which the pair potential crosses zero (3.405 Å for Ar),
`epsilon` the well depth (0.0104 eV) and `cutoff` the range beyond which interactions
are ignored, typically 2.5 sigma. Flags select which properties the model returns,
including per-atom energies and stresses.
"""

# %%
lj_model = LennardJonesModel(
    cutoff=2.5 * 3.405,
    sigma=3.405,
    epsilon=0.0104,
    device=device,
    dtype=dtype,
    compute_forces=True,
    compute_stress=True,
    per_atom_energies=True,
    per_atom_stresses=True,
)

results = lj_model(state)

print(f"Energy: {results['energy']}")
print(f"Forces shape: {results['forces'].shape}")
print(f"Stress shape: {results['stress'].shape}")
print(f"Per-atom energies shape: {results['energies'].shape}")
print(f"Per-atom stresses shape: {results['stresses'].shape}")

# %% [markdown]
"""
## Batched MACE Model

All TorchSim models evaluate many systems in one call. A batched `SimState` concatenates
the atoms of every system and tags each atom with a `system_idx`, while the cell gains a
leading batch dimension. Below we batch two 64-atom Silicon supercells of the same
crystal, the second rotated by 30 degrees about z, and evaluate them with the MACE-MPA-0
foundation model.
"""

# %%
from mace.calculators.foundations_models import mace_mp

from torch_sim.models.mace import MaceModel


loaded_model = mace_mp(
    model="medium-mpa-0",
    return_raw_model=True,
    default_dtype=str(dtype).removeprefix("torch."),
    device=str(device),
)

batched_model = MaceModel(
    model=loaded_model,
    device=device,
    compute_forces=True,
    compute_stress=True,
    dtype=dtype,
    enable_cueq=False,
)

si_dc = bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, 2))
si_rotated = si_dc.copy()
si_rotated.rotate(30, "z", rotate_cell=True)  # cell matrix is no longer symmetric
atoms_list = [si_dc, si_rotated]

# positions and atomic numbers are concatenated: (128, 3) and (128,)
positions = torch.tensor(
    np.concatenate([atoms.positions for atoms in atoms_list]), device=device, dtype=dtype
)
atomic_numbers = torch.tensor(
    np.concatenate([atoms.get_atomic_numbers() for atoms in atoms_list]),
    device=device,
    dtype=torch.int,
)
# cells are stacked along a batch dimension: (2, 3, 3). TorchSim stores cell vectors as
# columns, so ASE's row-vector cells are transposed
cell = torch.tensor(
    np.stack([atoms.cell.array.T for atoms in atoms_list]), device=device, dtype=dtype
)
# system_idx is 0 for the first 64 atoms and 1 for the last 64
atoms_per_system = torch.tensor(
    [len(atoms) for atoms in atoms_list], device=device, dtype=torch.int
)
system_idx = torch.repeat_interleave(
    torch.arange(len(atoms_per_system), device=device), atoms_per_system
)
masses_si = torch.full((positions.shape[0],), 28.085, device=device, dtype=dtype)

print(f"Positions: {positions.shape}")
print(f"Cell: {cell.shape}")
print(f"Atomic numbers: {atomic_numbers.shape}")
print(f"System indices: {system_idx.shape}")

# %% [markdown]
"""
Per-system properties come back with a leading `n_systems` dimension, per-atom ones with
`n_atoms`. Energies don't change under rotation, and forces vanish by symmetry in a
perfect crystal, so both systems should give the same energy and near-zero forces to
within float32 precision.
"""

# %%
state = ts.SimState(
    positions=positions,
    masses=masses_si,
    cell=cell,
    atomic_numbers=atomic_numbers,
    system_idx=system_idx,
    pbc=True,
)
results = batched_model(state)

print(f"Energy shape: {results['energy'].shape}")  # (n_systems,)
print(f"Forces shape: {results['forces'].shape}")  # (n_atoms, 3)
print(f"Stress shape: {results['stress'].shape}")  # (n_systems, 3, 3)

energy_diff = torch.abs(results["energy"][0] - results["energy"][1])
max_force = torch.max(torch.abs(results["forces"]))

print(f"Energies: {[round(e, 4) for e in results['energy'].tolist()]} eV")
print(f"Energy difference: {energy_diff.item():.2e} eV")
print(f"Max force component: {max_force.item():.2e} eV/A")

# %% [markdown]
"""
Forgetting to transpose ASE's row-vector cells only shows up for cells whose matrix is
not symmetric: here the cubic system is unaffected, but the rotated one becomes a
different, strained crystal with a different energy.
"""

# %%
wrong_state = state.clone()
wrong_state.cell = wrong_state.cell.mT  # row vectors where TorchSim expects columns
wrong_energy = batched_model(wrong_state)["energy"]
print(
    f"Energies without the transpose: {[round(e, 4) for e in wrong_energy.tolist()]} eV"
)

# %% [markdown]
"""
With the wrong cell, the crystal no longer fits together across the cell's faces, where
atoms lose neighbors or come too close:
"""

# %%
viewers = {
    "Correct cell": mv.structure(state[1].to_atoms()[0]),
    "Without the transpose": mv.structure(wrong_state[1].to_atoms()[0]),
}
mv.widget_grid(viewers, n_cols=2)

# %% [markdown]
"""
## Batched Neighbor Lists

Neighbor lists find all atom pairs within a cutoff across periodic images, for every
system in a batch at once. `torch_nl_linked_cell` bins atoms into cells and scales well
to large systems, while `torch_nl_n2` checks all pairs and is simpler but quadratic.
Both return the pair `mapping`, the system of each pair and the periodic image shifts,
from which `transforms` computes cell shifts and pair distances.
"""

# %%
from torch_sim import transforms
from torch_sim.neighbors import torch_nl_linked_cell, torch_nl_n2


atoms_list = [
    bulk("Si", "diamond", a=5.43),
    bulk("Ge", "diamond", a=5.65),
    bulk("Cu", "fcc", a=3.61),
]
state = ts.io.atoms_to_state(atoms_list, device=device, dtype=dtype)
pos, cell, pbc = state.positions, state.row_vector_cell, state.pbc
cutoff = 4.0

print(f"Batched system with {state.n_systems} structures:")
for idx, atoms in enumerate(atoms_list):
    print(f"  Structure {idx}: {atoms.get_chemical_formula()} ({len(atoms)} atoms)")

mapping, mapping_system, shifts_idx = torch_nl_linked_cell(
    pos, cell, pbc, cutoff, state.system_idx, self_interaction=False
)
cell_shifts = transforms.compute_cell_shifts(cell, shifts_idx, mapping_system)
distances = transforms.compute_distances_with_cell_shifts(pos, mapping, cell_shifts)

print("Linked cell results:")
print(f"  Mapping shape: {mapping.shape}")
print(f"  Mapping system shape: {mapping_system.shape}")
print(f"  Shifts idx shape: {shifts_idx.shape}")
print(f"  Cell shifts shape: {cell_shifts.shape}")
print(f"  Distances shape: {distances.shape}")

# %%
mapping_n2, _, _ = torch_nl_n2(
    pos, cell, pbc, cutoff, state.system_idx, self_interaction=False
)
print(f"Neighbor pairs: {mapping.shape[1]} (linked cell), {mapping_n2.shape[1]} (N^2)")
