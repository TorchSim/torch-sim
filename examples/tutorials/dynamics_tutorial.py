# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]",
#     "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python",
# ]
# ///


# %% [markdown]
"""
# Molecular Dynamics Ensembles

This tutorial runs molecular dynamics (MD) with TorchSim's low-level integrator API.
Each integrator comes as an `*_init` function that builds an integrator-specific state
(adding momenta, thermostat or barostat variables) and a `*_step` function that advances
it by one timestep. We cover the microcanonical (NVE), canonical (NVT, Langevin and
Nosé-Hoover) and isothermal-isobaric (NPT, Nosé-Hoover) ensembles with Lennard-Jones and
MACE models, then compute a velocity autocorrelation function during an NVE run.
"""

# %% [markdown]
"""
## Setup

TorchSim works in metal units (Å, eV, amu), so temperatures and timesteps are converted
with `MetalUnits`.
"""

# %%
import time

import matterviz as mv
import numpy as np
import torch
from ase.build import bulk

import torch_sim as ts
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.units import MetalUnits as Units
from torch_sim.units import UnitConversion


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32

torch.manual_seed(42)


def kinetic_energy(state):
    return ts.calc_kinetic_energy(
        masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
    )


def plot_over_time(curves, y_label, timestep):
    """Plot quantities recorded on every step against the time in ps."""
    series = [
        {
            "x": timestep * np.arange(len(values)),
            "y": values,
            "label": label,
            "markers": "line",
        }
        for label, values in curves.items()
    ]
    return mv.scatter_plot(
        series, x_axis={"label": "Time (ps)"}, y_axis={"label": y_label}
    )


def run_nve(state, model, dt, n_steps):
    """Run NVE dynamics and return the changes in potential and total energy in meV."""
    energies = []
    for _step in range(n_steps):
        potential = state.energy.item()
        energies.append((potential, potential + kinetic_energy(state).item()))
        state = ts.nve_step(state=state, model=model, dt=dt)
    potential, total = 1000 * (np.array(energies) - energies[0]).T
    return {"Potential energy": potential, "Total energy": total}


# %% [markdown]
"""
## Lennard-Jones NVE

NVE dynamics conserves the total energy, which makes it a good check of the integrator
and timestep. `nve_init` draws initial momenta from a Maxwell-Boltzmann distribution at
`kT`, seeded by `state.seed`. Here we start solid FCC Argon at 80 K with a 1 fs timestep.
Since the atoms start on their lattice sites, half the kinetic energy flows into
potential energy and the system settles near 40 K. The Lennard-Jones cutoff sits between
the fourth and fifth neighbor shells (7.44 and 8.32 Å), so few pairs cross it. Each
crossing shifts the energy by 0.27 meV, which adds up to a drift of a few meV; a cutoff
just past a shell would be crossed far more often.
"""

# %%
ar_atoms = bulk("Ar", "fcc", a=5.26, cubic=True).repeat((4, 4, 4))
state = ts.io.atoms_to_state(ar_atoms, device=device, dtype=dtype)

lj_model = LennardJonesModel(
    sigma=3.405,
    epsilon=0.0104,
    cutoff=7.9,
    device=device,
    dtype=dtype,
    compute_forces=True,
    compute_stress=False,
)

kT = torch.tensor(80 * Units.temperature, device=device, dtype=dtype)
dt = torch.tensor(0.001 * Units.time, device=device, dtype=dtype)

state.seed(1)
state = ts.nve_init(state=state, model=lj_model, kT=kT)
energy_changes = run_nve(state, lj_model, dt, n_steps=2_000)
plot_over_time(energy_changes, "Energy change (meV)", timestep=0.001)

# %% [markdown]
"""
## MACE NVE

Swapping in a machine-learning potential only changes the model. We start 8 atoms of
diamond Silicon with momenta drawn at 1000 K and a 2 fs timestep, using MACE-MPA-0
without stress, since constant-volume dynamics only needs forces. So few atoms keep the
runs short on a CPU, but their temperature and pressure fluctuate strongly. Use a larger
cell, e.g. `bulk(...).repeat(3)`, for real work.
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

mace_model = MaceModel(
    model=loaded_model,
    device=device,
    compute_forces=True,
    compute_stress=False,
    dtype=dtype,
    enable_cueq=False,
)

si_dc = bulk("Si", "diamond", a=5.43, cubic=True)
state = ts.io.atoms_to_state(si_dc, device=device, dtype=dtype)

kT = torch.tensor(1000 * Units.temperature, device=device, dtype=dtype)  # 1000 K
dt = torch.tensor(0.002 * Units.time, device=device, dtype=dtype)  # 2 fs
n_steps = 300  # 0.6 ps

state.seed(1)
state = ts.nve_init(state=state, model=mace_model, kT=kT)
start_time = time.perf_counter()
energy_changes = run_nve(state, mace_model, dt, n_steps)
print(f"Time per step: {(time.perf_counter() - start_time) / n_steps:.4f} s")
plot_over_time(energy_changes, "Energy change (meV)", timestep=0.002)

# %% [markdown]
"""
## MACE NVT Langevin

The Langevin thermostat adds friction and random kicks to hold the system at the target
temperature. `gamma` sets the friction coefficient, i.e. how strongly the system couples
to the heat bath. `state.calc_temperature()` returns the instantaneous temperature in K.
"""

# %%
state = ts.io.atoms_to_state(si_dc, device=device, dtype=dtype)
gamma = torch.tensor(10 / Units.time, device=device, dtype=dtype)  # 10 ps^-1

state.seed(1)
state = ts.nvt_langevin_init(model=mace_model, state=state, kT=kT)

temperatures = {"Langevin": [], "Nosé-Hoover": []}
for _step in range(n_steps):
    temperatures["Langevin"].append(state.calc_temperature().item())
    state = ts.nvt_langevin_step(state=state, model=mace_model, dt=dt, kT=kT, gamma=gamma)

# %% [markdown]
"""
## MACE NVT Nosé-Hoover

The Nosé-Hoover chain thermostat is deterministic: it couples the atoms to extra
thermostat degrees of freedom. Their combined energy is a conserved quantity, returned
by `nvt_nose_hoover_invariant`, that should stay flat during a well-behaved run.
"""

# %%
state = ts.io.atoms_to_state(si_dc, device=device, dtype=dtype)
state.seed(1)
state = ts.nvt_nose_hoover_init(state=state, model=mace_model, kT=kT, dt=dt)

invariants = []
for _step in range(n_steps):
    temperatures["Nosé-Hoover"].append(state.calc_temperature().item())
    invariants.append(ts.nvt_nose_hoover_invariant(state, kT=kT).item())
    state = ts.nvt_nose_hoover_step(state=state, model=mace_model, dt=dt, kT=kT)

for name, values in temperatures.items():
    print(f"{name}: mean temperature {np.mean(values[100:]):.0f} K")
print(f"Largest change of the invariant: {1000 * np.ptp(invariants):.1f} meV")
plot_over_time(temperatures, "Temperature (K)", timestep=0.002)

# %% [markdown]
"""
## MACE NPT Nosé-Hoover

Constant-pressure dynamics lets the cell fluctuate, so the model must also compute
stress. By default the Nosé-Hoover barostat scales the cell uniformly to reach the target
pressure, while `cell_dof="triclinic"` lets its lengths and angles change independently.
We start at a compressed lattice constant and monitor pressure and cell while the crystal
expands and oscillates around its equilibrium size.
"""

# %%
mace_model_stress = MaceModel(
    model=loaded_model,
    device=device,
    compute_forces=True,
    compute_stress=True,
    dtype=dtype,
    enable_cueq=False,
)

state = ts.io.atoms_to_state(si_dc, device=device, dtype=dtype)

to_gpa = UnitConversion.eV_per_Ang3_to_GPa
dt = torch.tensor(0.001 * Units.time, device=device, dtype=dtype)  # 1 fs
kT = torch.tensor(300 * Units.temperature, device=device, dtype=dtype)  # 300 K
target_pressure = torch.tensor(0.0 * Units.pressure, device=device, dtype=dtype)

state.seed(1)
state = ts.npt_nose_hoover_init(state=state, model=mace_model_stress, kT=kT, dt=dt)

pressures, lattice_constants = [], []
for _step in range(500):
    pressure = ts.calc_pressure(state.stress, kinetic_energy(state), state.volume)
    pressures.append(to_gpa * pressure.item())
    lattice_constants.append(state.cell[0, 0, 0].item())
    state = ts.npt_nose_hoover_step(
        state, mace_model_stress, dt=dt, kT=kT, external_pressure=target_pressure
    )

print(f"Mean pressure in the second half: {np.mean(pressures[250:]):.2f} GPa")
plots = {
    "Pressure": plot_over_time({"P": pressures}, "P (GPa)", timestep=0.001),
    "Lattice constant": plot_over_time({"a": lattice_constants}, "a (Å)", timestep=0.001),
}
mv.widget_grid(plots, n_cols=2)

# %% [markdown]
"""
## Velocity Autocorrelation Function

The velocity autocorrelation function (VACF) measures how long atoms remember their
velocity; its Fourier transform is the vibrational density of states. The recording schedule samples `VelocityAutoCorrelation` every `correlation_dt` steps and the calculator averages over consecutive windows. We run
NVE dynamics of solid Argon in float64, with momenta initialized at 50 K. As in the first
section, the atoms start on their lattice sites, so the temperature settles at roughly
half of that (near 30 K), and the Lennard-Jones cutoff sits between two neighbor shells.
"""

# %%
from torch_sim.properties.correlations import VelocityAutoCorrelation
from torch_sim.recording import every, frames, per_system, to_file


vacf_dtype = torch.float64
temperature = 50.0  # K, of the initial momenta

atoms = bulk("Ar", crystalstructure="fcc", a=5.256, cubic=True).repeat((3, 3, 3))
state = ts.io.atoms_to_state(atoms, device=device, dtype=vacf_dtype)

vacf_lj_model = LennardJonesModel(
    sigma=3.405,
    epsilon=0.0104,
    cutoff=7.9,
    device=device,
    dtype=vacf_dtype,
    compute_forces=True,
)

timestep = 0.001  # ps
dt = torch.tensor(timestep * Units.time, device=device, dtype=vacf_dtype)
kT = torch.tensor(temperature * Units.temperature, device=device, dtype=vacf_dtype)
state = ts.nve_init(state=state, model=vacf_lj_model, kT=kT)

window_size = 150  # samples per correlation window
correlation_dt = 10  # steps between correlation samples
vacf_calc = VelocityAutoCorrelation(
    window_size=window_size,
    device=device,
    use_running_average=True,
    normalize=True,
)
samples = every(correlation_dt, per_system(vacf_calc, name="vacf", stateful=True))
with to_file("vacf_example.h5", frames(every=100), samples).open() as record:
    for step in range(7_500):
        state = ts.nve_step(state=state, model=vacf_lj_model, dt=dt)
        record(state, step)

# %% [markdown]
"""
`window_count` is the number of completed windows averaged into the running VACF. The
normalized VACF starts at 1 and decays as collisions randomize the velocities.
"""

# %%
time_fs = np.arange(window_size) * correlation_dt * timestep * 1000
vacf_data = vacf_calc.vacf.detach().cpu().numpy()
print(f"Number of windows averaged: {vacf_calc.window_count}")

mv.scatter_plot(
    [{"x": time_fs, "y": vacf_data, "markers": "line"}],
    title=f"VACF of argon initialized at {temperature} K",
    x_axis={"label": "Time (fs)"},
    y_axis={"label": "VACF (normalized)"},
)

# %% [markdown]
"""
## Structure and Diffusion of Liquid Argon

Melt argon at liquid density and 150 K, then save a frame every 10 steps of an NVE run, as a thermostat's friction would slow diffusion. `include_final=False` keeps the frames equally spaced, which the mean squared displacement (MSD) needs.
"""

# %%
from torch_sim.properties.diffusion import msd_from_trajectory
from torch_sim.properties.structure import (
    radial_distribution_function,
    static_structure_factor,
)


liquid = ts.io.atoms_to_state(
    bulk("Ar", "fcc", a=5.8, cubic=True).repeat(3), device=device, dtype=vacf_dtype
)
save_melting = to_file("melting_ar.h5", frames(every=30))
save_frames = to_file("liquid_ar.h5", frames(every=10, include_final=False))
for integrator, n_steps, trajectory in (
    (ts.Integrator.nvt_langevin, 1_500, save_melting),
    (ts.Integrator.nve, 3_000, save_frames),
):
    liquid = ts.integrate(
        liquid,
        vacf_lj_model,
        integrator=integrator,
        n_steps=n_steps,
        temperature=150,
        timestep=0.004,  # ps
        trajectory=trajectory,
    )

# %% [markdown]
"""
Play the first run to watch the crystal melt:
"""

# %%
with ts.TorchSimTrajectory("melting_ar.h5") as traj:
    melting = [traj.get_atoms(idx) for idx in range(len(traj))]
mv.trajectory(melting, show_bonds="never")

# %% [markdown]
"""
The radial distribution function g(r) and static structure factor S(q) treat each frame as one system of a batch, so averaging over systems averages over time. The diffusion coefficient is a sixth of the MSD's slope after the ballistic regime.
"""

# %%
with ts.TorchSimTrajectory("liquid_ar.h5") as traj:
    n_frames = len(traj)
    max_lag = min(100, n_frames - 1)
    msd = msd_from_trajectory(traj, max_lag=max_lag).mean(dim=0)  # over atoms
    states = [traj.get_state(idx, device=device) for idx in range(n_frames)]
batch = ts.concatenate_states(states)
rdf = radial_distribution_function(batch, r_max=8, n_bins=80)
sq = static_structure_factor(batch, q_max=4, n_bins=40)

times = 10 * 0.004 * np.arange(max_lag + 1)  # ps
fit = slice(max_lag // 2, None)
diffusion = np.polyfit(times[fit], msd[fit], 1)[0] / 6
print(f"First peak of g(r) at {rdf.r[rdf.g.mean(dim=0).argmax()]:.2f} Å")
print(f"Diffusion coefficient: {diffusion * 1e-4:.2e} cm²/s")

has_q_vectors = sq.s.isfinite().all(dim=0)  # narrow bins can be empty
curves = {
    "Radial distribution": (rdf.r, rdf.g.mean(dim=0), "r (Å)", "g(r)"),
    "Structure factor": (
        sq.q[has_q_vectors],
        sq.s.mean(dim=0)[has_q_vectors],
        "q (1/Å)",
        "S(q)",
    ),
    "Mean squared displacement": (times, msd, "t (ps)", "MSD (Å²)"),
}
plots = {
    title: mv.scatter_plot(
        [{"x": x_vals.tolist(), "y": y_vals.tolist(), "markers": "line"}],
        x_axis={"label": x_label},
        y_axis={"label": y_label},
    )
    for title, (x_vals, y_vals, x_label, y_label) in curves.items()
}
mv.widget_grid(plots)
