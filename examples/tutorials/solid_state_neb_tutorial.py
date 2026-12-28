# %%
# /// script
# dependencies = [
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python",
#     "torch_sim_atomistic[mace, io]",
# ]
# ///


# %% [markdown]
"""
# Solid-State Nudged Elastic Band

When one crystal structure turns into another, atoms and cell change together. With
`cell_deformation=True`, `run_neb` finds the minimum-energy path of such a transition
with the [generalized solid-state NEB method](https://doi.org/10.1063/1.3684549). For
atoms that move in a fixed cell, see the [NEB tutorial](./nudged_elastic_band_tutorial.ipynb).

Here, we turn rock salt (NaCl) into the CsCl structure, which it takes on under high
pressure. We compute the barrier at three pressures in one batch.
"""

# %%
import matterviz as mv
import torch
from ase.build import bulk
from mace.calculators.foundations_models import mace_mp

import torch_sim as ts
from torch_sim.models.mace import MaceModel
from torch_sim.workflows.neb import interpolate_path, run_neb


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float64
mace = mace_mp(
    model="small", return_raw_model=True, default_dtype="float64", device=str(device)
)
model = MaceModel(model=mace, device=device, dtype=dtype, compute_stress=True)

# %% [markdown]
"""
## Endpoints

Both endpoints need the same atoms in the same order. Their cell vectors must also match
one to one, as the path turns each vector of the first cell into the same vector of the
second one. The primitive cells of our two structures do: along the path, the angles
between the vectors open from 60° to 90°.

Relax the atoms and cells of both endpoints at the pressure of the band, which `optimize`
and `run_neb` take in bar.
"""

# %%
pressures_gpa = [10, 15, 20]
pressures = 10_000 * torch.tensor(pressures_gpa, device=device, dtype=dtype)

rock_salt, cscl = (
    ts.optimize(
        [atoms] * len(pressures),
        model,
        optimizer=ts.Optimizer.fire,
        cell_filter=ts.CellFilter.frechet,
        external_pressure=pressures,
        convergence_fn=ts.generate_force_convergence_fn(force_tol=1e-4),
    )
    for atoms in (
        bulk("NaCl", "rocksalt", a=5.4),
        bulk("NaCl", "cesiumchloride", a=3.3),
    )
)

# %% [markdown]
"""
## Running the bands

`external_pressure` takes one value for all bands or one per band. `force_tol`
applies to the forces on atoms and cells.
"""

# %%
n_images = 5
bands = interpolate_path(rock_salt, cscl, n_images, cell_deformation=True)
bands = run_neb(
    bands,
    model,
    climb=True,
    cell_deformation=True,
    external_pressure=pressures,
    force_tol=1e-3,
)

# %% [markdown]
"""
## Barriers

Under pressure, barriers are differences of the enthalpy $H = E + PV$ instead of the
energy. `bands.energy` holds $E$, and `bands.external_pressure` the pressure of every image
in eV/Å³.
"""

# %%
enthalpies = bands.energy + bands.external_pressure * bands.volume
enthalpies = enthalpies.view(len(pressures), n_images + 2)
profiles = (enthalpies - enthalpies[:, :1]).cpu()
barriers = profiles.max(dim=1).values

mv.scatter_plot(
    [
        {
            "x": list(range(n_images + 2)),
            "y": profile.tolist(),
            "label": f"{pressure} GPa, barrier {barrier:.3f} eV",
            "markers": "line+points",
        }
        for pressure, barrier, profile in zip(
            pressures_gpa, barriers, profiles, strict=True
        )
    ],
    x_axis={"label": "Image (rock salt to CsCl structure)"},
    y_axis={"label": "Enthalpy (eV per NaCl)"},
)

# %% [markdown]
"""
Pressure favors the denser CsCl structure. It lowers the enthalpy of that structure and
the barrier to reach it. With this model, both structures are about equally stable at
15 GPa. Play the images of the band at this pressure to watch the cell transform:
"""

# %%
start = n_images + 2
band = bands[start : 2 * start]
frames = [
    {"structure": atoms.repeat(3), "enthalpy": enthalpy}
    for atoms, enthalpy in zip(band.to_atoms(), profiles[1].tolist(), strict=True)
]
mv.trajectory(frames, fps=3)

# %% [markdown]
"""
Two things to keep in mind:

* **The cells decide the path.** Other choices of cell vectors can describe a different
  mechanism with another barrier. In a small cell, all unit cells also transform at once,
  whereas real crystals often start from a small nucleus.
* **Only hydrostatic pressure is supported**, not uniaxial or shear stress.
"""

# %%
assert (barriers.diff() < 0).all()
assert (profiles[0, -1] > 0) and (profiles[-1, -1] < 0)
