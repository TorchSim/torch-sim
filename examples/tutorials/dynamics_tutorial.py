# %%
# /// script
# dependencies = [
#     "torch_sim_atomistic[mace, io]",
#     "matplotlib",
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
with `MetalUnits`. `SMOKE_TEST` shortens all runs when executed in CI.
"""

# %%
import os
import time

import torch
from ase.build import bulk

import torch_sim as ts
from torch_sim.models.lennard_jones import LennardJonesModel
from torch_sim.units import MetalUnits as Units
from torch_sim.units import UnitConversion


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32

SMOKE_TEST = os.getenv("CI") is not None
N_steps = 20 if SMOKE_TEST else 2_000

torch.manual_seed(42)


def kinetic_energy(state):
    return ts.calc_kinetic_energy(
        masses=state.masses, momenta=state.momenta, system_idx=state.system_idx
    )


# %% [markdown]
"""
## Lennard-Jones NVE

NVE dynamics conserves the total energy, which makes it a good check of the integrator
and timestep. `nve_init` draws initial momenta from a Maxwell-Boltzmann distribution at
`kT`, seeded by `state.rng`. Here we start solid FCC Argon at 80 K with a 1 fs timestep.
Since the atoms start on their lattice sites, half the kinetic energy flows into
potential energy and the system settles near 40 K. The Lennard-Jones cutoff sits between
the fourth and fifth neighbor shells (7.44 and 8.32 A), so few pairs cross it. Each
crossing shifts the energy by 0.27 meV, which is the drift of a few meV below; a cutoff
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

state.rng = 1
state = ts.nve_init(state=state, model=lj_model, kT=kT)

for step in range(N_steps):
    if step % 100 == 0:
        total_energy = state.energy + kinetic_energy(state)
        print(f"Step {step}: Total energy: {total_energy.item():.4f} eV")
    state = ts.nve_step(state=state, model=lj_model, dt=dt)

final_total_energy = state.energy + kinetic_energy(state)
print(f"Final total energy: {final_total_energy.item():.4f} eV")

# %% [markdown]
"""
## MACE NVE

Swapping in a machine-learning potential only changes the model. We start a 64-atom
diamond Silicon supercell (a single 8-atom cell in CI) with momenta drawn at 1000 K and
a 2 fs timestep, using MACE-MPA-0 without stress, since constant-volume dynamics only
needs forces.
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

si_dc = bulk("Si", "diamond", a=5.43, cubic=True).repeat(1 if SMOKE_TEST else 2)
state = ts.io.atoms_to_state(si_dc, device=device, dtype=dtype)

kT = torch.tensor(1000 * Units.temperature, device=device, dtype=dtype)  # 1000 K
dt = torch.tensor(0.002 * Units.time, device=device, dtype=dtype)  # 2 fs

state.rng = 1
state = ts.nve_init(state=state, model=mace_model, kT=kT)

start_time = time.perf_counter()
for step in range(N_steps):
    if step % 100 == 0:
        total_energy = state.energy + kinetic_energy(state)
        print(f"Step {step}: Total energy: {total_energy.item():.4f} eV")
    state = ts.nve_step(state=state, model=mace_model, dt=dt)
elapsed = time.perf_counter() - start_time

final_total_energy = state.energy + kinetic_energy(state)
print(f"Final total energy: {final_total_energy.item():.4f} eV")
print(f"Time taken: {elapsed:.2f} s, per step: {elapsed / N_steps:.4f} s")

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

state.rng = 1
state = ts.nvt_langevin_init(model=mace_model, state=state, kT=kT)

for step in range(N_steps):
    if step % 100 == 0:
        temp = state.calc_temperature()
        print(f"Step {step}: Temperature: {temp.item():.4f} K")
    state = ts.nvt_langevin_step(state=state, model=mace_model, dt=dt, kT=kT, gamma=gamma)

final_temp = state.calc_temperature()
print(f"Final temperature: {final_temp.item():.4f} K")

# %% [markdown]
"""
## MACE NVT Nosé-Hoover

The Nosé-Hoover chain thermostat is deterministic: it couples the atoms to extra
thermostat degrees of freedom. Their combined energy is a conserved quantity, returned
by `nvt_nose_hoover_invariant`, that should stay flat during a well-behaved run.
"""

# %%
state = ts.io.atoms_to_state(si_dc, device=device, dtype=dtype)
state = ts.nvt_nose_hoover_init(state=state, model=mace_model, kT=kT, dt=dt)

for step in range(N_steps):
    if step % 100 == 0:
        temp = state.calc_temperature()
        invariant = float(ts.nvt_nose_hoover_invariant(state, kT=kT))
        print(
            f"Step {step}: Temperature: {temp.item():.4f} K, Invariant: {invariant:.4f}"
        )
    state = ts.nvt_nose_hoover_step(state=state, model=mace_model, dt=dt, kT=kT)

final_temp = state.calc_temperature()
print(f"Final temperature: {final_temp.item():.4f} K")

# %% [markdown]
"""
## MACE NPT Nosé-Hoover

Constant-pressure dynamics lets the cell fluctuate, so the model must also compute
stress. The isotropic Nosé-Hoover barostat scales the cell uniformly to reach the target
pressure. We first equilibrate for a while, then keep stepping the same state and
monitor temperature, pressure and cell lengths during the production run.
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

N_steps_npt = 20 if SMOKE_TEST else 1_000  # for equilibration and again for production
to_gpa = UnitConversion.eV_per_Ang3_to_GPa
dt = torch.tensor(0.001 * Units.time, device=device, dtype=dtype)  # 1 fs
kT = torch.tensor(300 * Units.temperature, device=device, dtype=dtype)  # 300 K
target_pressure = torch.tensor(0.0 * Units.pressure, device=device, dtype=dtype)

state = ts.npt_nose_hoover_isotropic_init(
    state=state, model=mace_model_stress, kT=kT, dt=dt
)

for step in range(N_steps_npt):
    if step % 100 == 0:
        temp = state.calc_temperature()
        invariant = ts.npt_nose_hoover_isotropic_invariant(
            state, kT=kT, external_pressure=target_pressure
        ).item()
        print(
            f"Step {step}: Temperature: {temp.item():.4f} K, Invariant: {invariant:.4f}"
        )
    state = ts.npt_nose_hoover_isotropic_step(
        state, mace_model_stress, dt=dt, kT=kT, external_pressure=target_pressure
    )

# %%
# production run: keep stepping the equilibrated state
for step in range(N_steps_npt):
    if step % 100 == 0:
        temp = state.calc_temperature()
        invariant = ts.npt_nose_hoover_isotropic_invariant(
            state, kT=kT, external_pressure=target_pressure
        ).item()
        pressure = to_gpa * ts.get_pressure(
            state.stress, kinetic_energy(state), state.volume
        )
        xx, yy, zz = torch.diag(state.current_cell[0])
        print(
            f"Step {step}: Temperature: {temp.item():.4f} K, Invariant: {invariant:.4f}, "
            f"Pressure: {pressure.item():.3f} GPa, "
            f"Cell: [{xx.item():.4f}, {yy.item():.4f}, {zz.item():.4f}]"
        )
    state = ts.npt_nose_hoover_isotropic_step(
        state, mace_model_stress, dt=dt, kT=kT, external_pressure=target_pressure
    )

final_temp = state.calc_temperature()
final_pressure = to_gpa * ts.get_pressure(
    state.stress, kinetic_energy(state), state.volume
)
print(f"Final temperature: {final_temp.item():.4f} K")
print(f"Final pressure: {final_pressure.item():.3f} GPa")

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
import matplotlib.pyplot as plt
import numpy as np

from torch_sim.properties.correlations import VelocityAutoCorrelation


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

window_size = 150 if not SMOKE_TEST else 5  # samples per correlation window
correlation_dt = 10  # steps between correlation samples
vacf_calc = VelocityAutoCorrelation(
    window_size=window_size,
    device=device,
    use_running_average=True,
    normalize=True,
)
from torch_sim.recording import every, frames, per_system, to_file


samples = every(correlation_dt, per_system(vacf_calc, name="vacf", stateful=True))
num_steps = 100 if SMOKE_TEST else 15_000
with to_file("vacf_example.h5", frames(every=100), samples).open() as record:
    for step in range(num_steps):
        state = ts.nve_step(state=state, model=vacf_lj_model, dt=dt)
        record(state, step)
        if step % 1000 == 0 and not SMOKE_TEST:
            total_energy = state.energy + kinetic_energy(state)
            print(f"Step {step}: Total energy: {total_energy.item():.4f} eV")


# %% [markdown]
"""
`window_count` is the number of completed windows averaged into the running VACF. The
normalized VACF starts at 1 and decays as collisions randomize the velocities.
"""

# %%
time_fs = np.arange(window_size) * correlation_dt * timestep * 1000
vacf_data = vacf_calc.vacf.detach().cpu().numpy()
print(f"Number of windows averaged: {vacf_calc.window_count}")
print(f"VACF at t=0: {vacf_data[0]:.4f}")
print(f"VACF at t_max: {vacf_data[-1]:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(time_fs, vacf_data, "b-", linewidth=2)
plt.xlabel("Time (fs)", fontsize=12)
plt.ylabel("VACF (normalized)", fontsize=12)
plt.title(f"VACF of Argon initialized at {temperature} K", fontsize=14)
plt.axhline(y=0, color="k", linestyle="--", alpha=0.3)
plt.grid(visible=True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
"""
## Structure and Diffusion of Liquid Argon

`torch_sim.properties.structure` and `torch_sim.properties.diffusion` analyze every
system of a batch separately, either on the fly as recording quantities or afterwards
from a saved trajectory. Here we melt Argon at liquid density and 150 K with Langevin
dynamics and sample, every 10 steps:

- `RadialDistribution`: the radial distribution function g(r), total and per species
  pair, averaged over the sampled frames
- `StaticStructureFactor`: S(q) from a direct sum over the wave vectors of the periodic
  cell, averaged over shells of |q|
- `MeanSquaredDisplacement`: the MSD over all time origins, from which
  `diffusion_coefficient` fits the Einstein relation MSD = 6 D t

Each calculator returns the current frame's g(r), S(q) or MSD, which the recording
writes to the trajectory file. A first run without recording melts the crystal, so the
averages exclude the melting. The calculators accumulate across calls, so they are
`stateful=True` quantities: the recording never samples them off their interval, which
keeps the MSD samples equally spaced.
"""

# %%
from torch_sim.properties.diffusion import (
    MeanSquaredDisplacement,
    diffusion_coefficient,
    msd_from_trajectory,
)
from torch_sim.properties.structure import (
    RadialDistribution,
    StaticStructureFactor,
    rdf_from_trajectory,
)


liquid = bulk("Ar", crystalstructure="fcc", a=5.8, cubic=True).repeat((3, 3, 3))
liquid_state = ts.io.atoms_to_state(liquid, device=device, dtype=vacf_dtype)

report_every = 10  # steps between samples
liquid_timestep = 0.004  # ps
liquid_state = ts.integrate(
    system=liquid_state,
    model=vacf_lj_model,
    integrator=ts.Integrator.nvt_langevin,
    n_steps=50 if SMOKE_TEST else 2_500,
    temperature=150.0,
    timestep=liquid_timestep,
)

max_lag = 4 if SMOKE_TEST else 100  # in samples
rdf_calc = RadialDistribution(r_max=8.0, n_bins=80)
sq_calc = StaticStructureFactor(q_max=4.0, n_bins=40)
msd_calc = MeanSquaredDisplacement(max_lag=max_lag)
liquid_samples = every(
    report_every,
    per_system(rdf_calc, name="rdf", stateful=True),
    per_system(sq_calc, name="sq", stateful=True),
    per_system(msd_calc, name="msd", stateful=True),
)
liquid_state = ts.integrate(
    system=liquid_state,
    model=vacf_lj_model,
    integrator=ts.Integrator.nvt_langevin,
    n_steps=100 if SMOKE_TEST else 5_000,
    temperature=150.0,
    timestep=liquid_timestep,
    trajectory=to_file("liquid_ar.h5", frames(every=report_every), liquid_samples),
)

# %% [markdown]
"""
The fit of the MSD starts after the ballistic regime at short lags. `lag_time` is the
time between samples in ps, the reporting interval times the timestep passed to
`ts.integrate`. The same analysis runs on the saved frames with `rdf_from_trajectory`,
`structure_factor_from_trajectory` and `msd_from_trajectory`, batching frames on the
GPU, and gives the same results up to the float32 precision of the file.
"""

# %%
rdf, sq, msd = rdf_calc.result, sq_calc.result, msd_calc.result
lag_time = report_every * liquid_timestep  # ps
diffusion = diffusion_coefficient(msd.msd, lag_time, fit_start=max_lag // 2)
print(f"Frames sampled: {rdf_calc.n_frames}")
print(f"First peak of g(r) at {rdf.r[rdf.g[0].argmax()].item():.2f} Å")
print(f"Diffusion coefficient: {diffusion.item() * 1e-4:.2e} cm²/s")

with ts.TorchSimTrajectory("liquid_ar.h5") as traj:
    saved_rdf = rdf_from_trajectory(traj, r_max=8.0, n_bins=80)
    saved_msd = msd_from_trajectory(traj, max_lag=max_lag)
print(f"Max |g(r) from file - on the fly|: {(saved_rdf.g - rdf.g).abs().max():.1e}")
print(f"Steps between saved frames: {saved_msd.sample_interval}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(rdf.r.cpu(), rdf.g[0].cpu())
axes[0].set(xlabel="r (Å)", ylabel="g(r)")
axes[1].plot(sq.q.cpu(), sq.s[0].cpu(), "o-")
axes[1].set(xlabel="q (1/Å)", ylabel="S(q)")
axes[2].plot(lag_time * np.arange(max_lag + 1), msd.msd[0].cpu())
axes[2].set(xlabel="t (ps)", ylabel="MSD (Å²)")
plt.tight_layout()
plt.show()
