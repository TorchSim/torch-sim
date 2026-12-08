# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]",
#     "pymatviz>=0.17.1",
#     "plotly>=6.3.0",
#     "seekpath",
# ]
# ///


# %% [markdown]
"""
# Phonons

This tutorial computes the phonon density of states (DOS) and band structure of
diamond silicon with a MACE model and [Phonopy](https://phonopy.github.io/phonopy).
Phonopy generates finite-displacement supercells; TorchSim evaluates the forces on all
of them in a single batched model call and hands them back to Phonopy to build the
force constants.

The band structure needs `seekpath` and the plots need `pymatviz`. When the `CI`
environment variable is set, the relaxation is shortened and plotting is skipped.
"""

# %%
import os

import numpy as np
import torch
from ase.build import bulk
from mace.calculators.foundations_models import mace_mp
from phonopy import Phonopy
from phonopy.phonon.mesh import Mesh

import torch_sim as ts
from torch_sim.models.mace import MaceModel


SMOKE_TEST = os.getenv("CI") is not None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32


# %% [markdown]
"""
## Structure Relaxation

Phonon frequencies are only meaningful at a stationary point of the model's potential
energy surface. In ideal diamond silicon the forces vanish by symmetry, but the
experimental lattice constant is not the model's equilibrium one, so we relax the cell
with FIRE. The Frechet cell filter with `hydrostatic_strain` scales the cell uniformly,
keeping its cubic shape.
"""

# %%
loaded_model = mace_mp(
    model="medium-mpa-0",
    return_raw_model=True,
    default_dtype=str(dtype).removeprefix("torch."),
    device=str(device),
)
model = MaceModel(
    model=loaded_model,
    device=device,
    compute_forces=True,
    compute_stress=True,
    dtype=dtype,
    enable_cueq=False,
)

struct = bulk("Si", "diamond", a=5.431, cubic=True)
supercell_matrix = 2 * np.eye(3)  # 2x2x2 supercell for phonons
mesh = [20, 20, 20]  # q-point mesh for the DOS
max_steps = 10 if SMOKE_TEST else 300
displ = 0.01  # atomic displacement for finite differences (Å)

final_state = ts.optimize(
    system=struct,
    model=model,
    optimizer=ts.Optimizer.fire,
    max_steps=max_steps,
    init_kwargs={
        "cell_filter": ts.CellFilter.frechet,
        "hydrostatic_strain": True,
    },
)
lattice_constant = final_state.row_vector_cell[0, 0, 0].item()
print(f"Relaxed lattice constant: {lattice_constant:.4f} A (start: 5.4310 A)")
print(f"Final energy: {final_state.energy.item():.4f} eV")


# %% [markdown]
"""
## Phonon DOS

`ts.io.state_to_phonopy` converts the relaxed state into `PhonopyAtoms`. Phonopy then
generates symmetry-reduced displaced supercells, which `ts.io.phonopy_to_state` packs
into one batched `SimState` so a single model call returns the forces on every
supercell.
"""

# %%
atoms = ts.io.state_to_phonopy(final_state)[0]
# "F": face-centered primitive cell of the conventional cubic diamond cell
ph = Phonopy(atoms, supercell_matrix, primitive_matrix="F")

ph.generate_displacements(distance=displ)
supercells = ph.supercells_with_displacements
if supercells is None:
    raise ValueError("No supercells generated - check Phonopy settings")
print(f"Number of displaced supercells: {len(supercells)}")

state = ts.io.phonopy_to_state(supercells, device, dtype)
results = model(state)

# %% [markdown]
"""
The batched forces are concatenated over all atoms, so we split them back into one
array per supercell before passing them to Phonopy to produce the force constants and
integrate the DOS on a Gamma-centered 20x20x20 q-point mesh.
"""

# %%
force_sets = []
start_idx = 0
for cell in supercells:
    end_idx = start_idx + len(cell)
    force_sets.append(results["forces"][start_idx:end_idx].detach().cpu().numpy())
    start_idx = end_idx

ph.forces = force_sets
ph.produce_force_constants()

ph.run_mesh(mesh, is_gamma_center=True)
ph.run_total_dos()

dos = ph.total_dos
if dos is None or dos.frequency_points is None or dos.dos is None:
    raise RuntimeError("Phonopy total DOS not computed")
freq_points, dos_values = dos.frequency_points, dos.dos

print(f"DOS sampled from {freq_points.min():.3f} to {freq_points.max():.3f} THz")
print(f"DOS values range: {dos_values.min():.6f} to {dos_values.max():.6f}")

# negative mode frequencies signal imaginary modes, i.e. a dynamically unstable
# structure. Check the modes on the mesh, not the DOS grid, which phonopy pads below
# the lowest mode
if not isinstance(ph.mesh, Mesh):
    raise TypeError(f"expected a phonopy Mesh, got {type(ph.mesh).__name__}")
mode_freqs = ph.mesh.frequencies
print(f"Mode frequencies: {mode_freqs.min():.3f} to {mode_freqs.max():.3f} THz")
if mode_freqs.min() < -0.1:
    print("WARNING: Imaginary modes detected (freq < -0.1 THz)")
else:
    print("No imaginary modes detected (all frequencies > -0.1 THz)")


# %% [markdown]
"""
## Phonon Band Structure

For the band structure we need a path through high-symmetry points of the Brillouin
zone. `seekpath` provides one, and Phonopy interpolates 51 q-points per segment and
diagonalizes the dynamical matrix at each.
"""

# %%
try:
    import seekpath
    from ase import Atoms
    from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections

    ase_atoms = Atoms(
        symbols=atoms.symbols, positions=atoms.positions, cell=atoms.cell, pbc=True
    )
    seekpath_data = seekpath.get_path(
        (ase_atoms.cell, ase_atoms.get_scaled_positions(), ase_atoms.numbers)
    )

    points = seekpath_data["point_coords"]
    path = [[points[start], points[end]] for start, end in seekpath_data["path"]]

    q_pts, connections = get_band_qpoints_and_path_connections(path, npoints=51)
    if q_pts is None:
        raise ValueError("phonopy returned no band q-points for the seekpath path")

    ph.run_band_structure(q_pts, path_connections=connections)
    if ph.band_structure is None:
        raise ValueError("phonopy returned no band structure")
    frequencies = ph.band_structure.frequencies
    print(f"Number of paths: {len(frequencies)}")
    print(f"Number of bands: {len(frequencies[0][0])}")
except ImportError as exc:
    print(f"Skipping band structure calculation ({exc}). Install seekpath to run it.")


# %% [markdown]
"""
## Visualization

When run locally (the docs build skips this cell to keep CI fast), we plot the DOS and
band structure with `pymatviz`. The band plot uses Phonopy's `auto_band_structure`,
which picks its own high-symmetry path (also via `seekpath`).
"""

# %%
if not SMOKE_TEST:
    import pymatviz as pmv

    fig_dos = pmv.phonon_dos(dos)
    fig_dos.update_traces(line_width=3)
    fig_dos.update_layout(
        xaxis_title="Frequency (THz)",
        yaxis_title="DOS",
        font={"size": 18},
        width=800,
        height=600,
    )
    fig_dos.show()

    ph.auto_band_structure(plot=False)
    if ph.band_structure is None:
        raise RuntimeError("Phonopy band_structure not available for plotting")
    fig_bands = pmv.phonon_bands(ph.band_structure, line_kwargs={"width": 3})
    fig_bands.update_layout(
        xaxis_title="Wave Vector",
        yaxis_title="Frequency (THz)",
        font={"size": 18},
        width=800,
        height=600,
    )
    fig_bands.show()


# %% [markdown]
"""
## Summary

We relaxed diamond silicon, computed forces for all displaced 2x2x2 supercells in one
batched TorchSim call, and used Phonopy to obtain the force constants, phonon DOS and
band structure. The same pattern scales to many materials at once by concatenating
the displaced supercells of several structures into a single batch.
"""
