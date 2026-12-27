# Core Concepts

## Runners

Three "runner" functions cover most simulations: `integrate` for molecular dynamics, `optimize` for relaxation and `static` for single-point evaluation. They take the same systems, models, batching and trajectory settings, for all integrators and optimizers. `stop_when` stops single systems that misbehave, and `on_finish` hands over systems as they finish. Systems of an optimizer group stop together, as does the whole batch if the model or a recorded quantity needs it to stay the same. Settings use the [metal unit system](https://docs.lammps.org/units.html): Å, eV, ps, K and bar. Only FIRE's timesteps are in ASE's unit of about 10.2 fs.

Learn more in [Introduction to TorchSim](../tutorials/high_level_tutorial.ipynb)

## State

`SimState` holds the atoms, atomic numbers, cell and everything else a simulation needs, like the pymatgen `Structure`, the ASE `Atoms` or the OpenMM `System`. Unlike those, its attributes are PyTorch tensors and it can hold many systems at once. Integrators, optimizers and models all act on the whole batch, which makes efficient use of GPUs. Each kind of simulation, from NVT Langevin to FIRE with a cell filter, has its own subclass of `SimState`, with a function that initializes it and one that takes a step.

Learn more in [Understanding State](../tutorials/state_tutorial.ipynb)

## Autobatching

How many systems fit in GPU memory depends on the model. With a radial cutoff, as in MACE, memory grows with the number of atoms times their density. With a fixed number of neighbors, as in some Fairchem models, it grows with the number of atoms. TorchSim measures the memory that a model needs and packs the systems into batches that fit. `integrate` runs one batch after another, while `optimize` replaces systems as they converge.

Learn more in [Understanding Autobatching](../tutorials/autobatching_tutorial.ipynb)

## Reporting

A `TorchSimTrajectory` is an [HDF5](https://docs.h5py.org/en/stable/) file that stores states and any other arrays, such as temperatures, per-atom energies or electric fields, with the same binary encoding and compression. A `BatchTrajectory` holds many systems in one file and writes them all at once.

Learn more in [Understanding Reporting](../tutorials/reporting_tutorial.ipynb)

## Reproducibility

MD trajectories can differ from run to run because of stochastic integrators and non-deterministic GPU operations. See [Reproducibility](reproducibility.md) for how to avoid that.

## High-level vs Low-Level

The runners are built from an `init` and a `step` function per integrator or optimizer, which you can also call yourself. `init` turns a `SimState` into the state of the method, with e.g. the `momenta` of NVT or the timestep of FIRE, and `step` updates it. These functions take internal units, e.g. eV/Å³ for pressure instead of the runners' bar.

Learn more in [Fundamentals of TorchSim](../tutorials/low_level_tutorial.ipynb) and [Implementing New Methods](../tutorials/hybrid_swap_tutorial.ipynb)
