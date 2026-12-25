<!-- markdownlint-disable -->
# Changelog

## Unreleased

### 💥 Breaking Changes
* Remove `TorchSimTrajectory.get_structure` and `write_ase_trajectory`. Use `traj.get_state(frame).to_structures()[0]` and `ase.io.write(path, [traj.get_atoms(idx) for idx in range(len(traj))])` instead. (@janosh in [#689](https://github.com/TorchSim/torch-sim/pull/689))

### 🐛 Bug Fixes
* `state.to_atoms()` and `ts.io.state_to_atoms` keep the momenta of MD states, so ASE no longer reports zero kinetic energy by @jstaveteig in [#689](https://github.com/TorchSim/torch-sim/pull/689)
* `TorchSimTrajectory.get_atoms` sets the momenta of frames saved with velocities by @janosh in [#689](https://github.com/TorchSim/torch-sim/pull/689)

### 🚀 Performance
* `matrix_log_33` takes the logarithm of matrices near the identity with a series instead of an eigendecomposition, so the Fréchet cell filter's matrix logs on GPU no longer slow down with batch size. Relaxations with MACE on an A100 are 14% faster, and the logs are more accurate. (@jstaveteig in [#690](https://github.com/TorchSim/torch-sim/pull/690))

## v0.8.0

This release removes the PyTables dependency and with it the critical vulnerability CVE-2026-134019. It adds typed trajectory recording, parallel tempering, metadynamics, crystal free energies, structure and diffusion analysis, and Nosé-Hoover NPT for anisotropic and triclinic cells. It also contains many breaking changes: `TrajectoryReporter` is replaced by recording plans, optimizer settings move to the init functions, and `integrate` and `optimize` no longer take `init_kwargs`. See Breaking Changes below for migration notes.

### 🔒 Security Fixes
* Replace PyTables with `h5py` in `TorchSimTrajectory`, which resolves CVE-2026-134019 (code execution when opening a crafted HDF5 file). Existing trajectory files can still be read and appended to. Pickled metadata in them is returned as raw `bytes` and never unpickled, and new metadata is stored as JSON. (@NeelayS in [#663](https://github.com/TorchSim/torch-sim/pull/663))

### 💥 Breaking Changes
* Replace `TrajectoryReporter` with recording plans: pass `trajectory=to_file("md.h5", frames(every=100), every(10, per_system(fn, name="pe")))` from `torch_sim.recording` to `integrate`, `optimize` and `static` instead of `trajectory_reporter=` by @janosh in [#672](https://github.com/TorchSim/torch-sim/pull/672)
* `integrate` and `optimize` take all settings as keyword arguments instead of `init_kwargs`, and raise on unknown ones by @janosh in [#669](https://github.com/TorchSim/torch-sim/pull/669)
* Optimizer settings such as `max_step`, `dt_max`, `fire_flavor`, `pos_lr` and `cell_lr` are arguments of `*_init` and stored on the state. `*_step` only takes the state and the model. (@janosh in [#669](https://github.com/TorchSim/torch-sim/pull/669))
* `integrate` and `optimize` continue a state of their own integrator or optimizer with its stored settings, and raise if init settings are passed along. Start over with `SimState.from_state(state)`. (@janosh in [#669](https://github.com/TorchSim/torch-sim/pull/669))
* Cell filters are a per-system setting: `CellFilter` is an `IntEnum`, and `cell_strain="hydrostatic"`, `"constant_volume"` or `"fixed"` replaces `hydrostatic_strain` and `constant_volume`. `get_cell_filter`, `CELL_FILTER_REGISTRY` and `(init_fn, step_fn)` cell filters are gone. (@janosh in [#669](https://github.com/TorchSim/torch-sim/pull/669))
* `calculate_elastic_tensor` returns shape `(n_systems, 6, 6)` and `calculate_elastic_moduli` an `ElasticModuli` named tuple by @janosh in [#669](https://github.com/TorchSim/torch-sim/pull/669)
* The public `*_symmetry` wrappers and `symmetrize.refine_symmetry` are gone by @janosh in [#667](https://github.com/TorchSim/torch-sim/pull/667)
* `npt_nose_hoover_isotropic_{init,step,invariant}`, `NPTNoseHooverIsotropicState` and `Integrator.npt_nose_hoover_isotropic` lose the `_isotropic`/`Isotropic` part of their names. The state drops `reference_cell`, `cell_position` and `current_cell` (use `cell`). (@giovanni-br in [#673](https://github.com/TorchSim/torch-sim/pull/673))
* Nosé-Hoover chains are plain functions (`nose_hoover_chain_init`, `nose_hoover_chain_update_masses`, `nose_hoover_chain_half_step`) instead of `construct_nose_hoover_chain`. `chain_steps` and `sy_steps` are arguments of the step functions. (@janosh in [#666](https://github.com/TorchSim/torch-sim/pull/666))
* Remove `npt_crescale_anisotropic_step` (use the triclinic step) and `swap_mc_step(seed=)` (pass `rng=`) by @janosh in [#666](https://github.com/TorchSim/torch-sim/pull/666)
* ASE and pymatgen constraints are kept on conversion, so runs on constrained structures change. Constraints without a TorchSim equivalent, such as fixed bond lengths, raise. `state.to_atoms()` returns constrained `Atoms`. (@janosh in [#677](https://github.com/TorchSim/torch-sim/pull/677))
* Swap Monte Carlo raises for constraints other than `FixAtoms` and `FixCom` by @janosh in [#677](https://github.com/TorchSim/torch-sim/pull/677)
* Custom constraints implement `split(n_atoms_per_system)` instead of `select_sub_constraint`. `state.constraints` holds copies, so change constraints by assigning them. Negative constraint indices raise. (@janosh in [#678](https://github.com/TorchSim/torch-sim/pull/678))
* The `n_atoms_x_density` memory estimate of slabs and wires changes, so determine a hand-set `max_memory_scaler` for them again by @janosh in [#678](https://github.com/TorchSim/torch-sim/pull/678)
* Pair functions such as `lennard_jones_pair` take every parameter after `dr, zi, zj` by keyword. `UnbatchedLennardJonesModel` and the soft-sphere `DEFAULT_*` constants are gone. (@janosh in [#670](https://github.com/TorchSim/torch-sim/pull/670))
* Ewald and PME raise for charged wires, and for charged slabs with too little vacuum by @janosh in [#670](https://github.com/TorchSim/torch-sim/pull/670)
* `build_linked_cell_neighborhood_batched` is renamed to `build_linked_cell_neighborhood`, and the serial version and its helpers are gone. `build_csr_neighbor_list` and `sort_neighbors_for_csr` drop `system_mapping`. `get_pair_displacements` returns `r_j - r_i`. Use `torch.div` and `%` instead of `math.torch_divmod`. (@janosh in [#664](https://github.com/TorchSim/torch-sim/pull/664))
* Remove `torch_sim.models.orb.OrbModel` and the `orb` extra. Install `orb-models` and use its `OrbTorchSimModel` from `orb_models.forcefield.inference.orb_torchsim`, which takes the same arguments. With `orb-models` 0.6.2, states need `charge` and `spin`, which `OrbModel` filled with zeros when missing. For a state with neither, use `SimState.from_state(state, charge=zeros, spin=zeros)` with `zeros = torch.zeros(state.n_systems, device=state.device)`. If it has one of them, pass only the other, since passing both overwrites it. (@janosh in [#680](https://github.com/TorchSim/torch-sim/pull/680))

### 🎉 New Features
* Typed recording plans: `to_file` and `in_memory` record frames and quantities on the schedules `every`, `at` and `when`. `SimState.model_outputs` records model predictions such as stress without calling the model again. (@janosh in [#672](https://github.com/TorchSim/torch-sim/pull/672))
* Parallel tempering for batched MD with `replica_ladder` and `parallel_tempering`, at several temperatures or pressures by @janosh in [#674](https://github.com/TorchSim/torch-sim/pull/674)
* RMSD metadynamics (`RMSDBiasModel`), boxed MD in energy space (`Integrator.bxd_langevin`) and Loxodynamics (`run_loxodynamics`), plus `stop_when` in `integrate` by @amateurcat in [#581](https://github.com/TorchSim/torch-sim/pull/581)
* Helmholtz free energies of crystals by switching from an Einstein crystal or by thermodynamic integration, and steered MD with `run_steered_md` by @thomasloux in [#263](https://github.com/TorchSim/torch-sim/pull/263)
* Nosé-Hoover NPT for anisotropic and triclinic cells with `cell_dof` by @giovanni-br in [#673](https://github.com/TorchSim/torch-sim/pull/673)
* Batched radial distribution functions, static structure factors and mean squared displacements by @janosh in [#675](https://github.com/TorchSim/torch-sim/pull/675)
* Read and write `FixAtoms` and `FixCom` from and to ASE, and `selective_dynamics` from and to pymatgen. `run_neb` takes constrained endpoints. (@janosh in [#677](https://github.com/TorchSim/torch-sim/pull/677))
* Mix cell filters, cell strains and pressures in one batch, and pass per-system optimizer and integrator settings that follow their systems through autobatching by @janosh in [#669](https://github.com/TorchSim/torch-sim/pull/669)
* `swap_mc_step` takes one `kT` per system by @janosh in [#678](https://github.com/TorchSim/torch-sim/pull/678)

### 🚀 Performance
* Splitting states with constraints, memory estimates of non-periodic systems, exports and Vesin neighbor lists no longer slow down per system as the batch grows. Splitting 5,000 systems with `FixAtoms` takes 0.2 s instead of 3.6 s. (@janosh in [#678](https://github.com/TorchSim/torch-sim/pull/678))
* Clones of split states no longer copy the extras and Nosé-Hoover chains of the whole batch by @janosh in [#678](https://github.com/TorchSim/torch-sim/pull/678)
* 5.5x faster Frechet cell forces and up to 5.7x faster elastic tensors by @janosh in [#669](https://github.com/TorchSim/torch-sim/pull/669)
* 8–33% faster linked-cell neighbor lists by @janosh in [#664](https://github.com/TorchSim/torch-sim/pull/664)

### 🐛 Bug Fixes
* Fix slicing, splitting and concatenating GPU states whose constraints were built on the CPU by @janosh in [#678](https://github.com/TorchSim/torch-sim/pull/678)
* `detach_state_graph` also detaches extras and Nosé-Hoover chains, so finished systems no longer keep autograd graphs alive by @janosh in [#678](https://github.com/TorchSim/torch-sim/pull/678)
* `FixAtoms` and `FixCom` on the same system both hold exactly, and swap Monte Carlo respects them by @janosh in [#677](https://github.com/TorchSim/torch-sim/pull/677)
* `unwrap_positions` no longer moves atoms with the cell fluctuations of NPT runs by @janosh in [#675](https://github.com/TorchSim/torch-sim/pull/675)
* Normalized correlations of small signals, such as shear stress in large cells, are no longer returned unnormalized by @yezhengli-Mr9 in [#681](https://github.com/TorchSim/torch-sim/pull/681)
* Continuing an MD run with a second `integrate` call keeps the thermostat and barostat variables by @janosh in [#671](https://github.com/TorchSim/torch-sim/pull/671)
* `swap_mc_step` updates forces and stress after accepted swaps by @janosh in [#671](https://github.com/TorchSim/torch-sim/pull/671)
* Rejected swaps keep the previous model extras by @janosh in [#666](https://github.com/TorchSim/torch-sim/pull/666)
* Ewald and PME are exact for slabs and wires whatever the vacuum by @janosh in [#670](https://github.com/TorchSim/torch-sim/pull/670)
* Fix NaN forces for coincident atoms in `lennard_jones_pair`, parameter gradients in `PairPotentialModel(retain_graph=True)`, unknown species in `SoftSphereMultiModel` and `compute_forces=False` in the DSF and D3 models by @janosh in [#670](https://github.com/TorchSim/torch-sim/pull/670)
* `optimize` never steps a system past `max_steps`, and no longer rounds it down to a multiple of `steps_between_swaps` by @janosh in [#668](https://github.com/TorchSim/torch-sim/pull/668)
* `integrate` always records the final step and accepts `n_steps=0` by @janosh in [#668](https://github.com/TorchSim/torch-sim/pull/668)
* `import torch_sim` no longer creates `~/.torchsim` by @janosh in [#668](https://github.com/TorchSim/torch-sim/pull/668)
* L-BFGS and the unit cell filter match ASE, and gradient descent moves atoms with the cell by @janosh in [#667](https://github.com/TorchSim/torch-sim/pull/667)
* Elastic tensors work when the state's dtype or device differs from the model's by @janosh in [#667](https://github.com/TorchSim/torch-sim/pull/667)
* Fix per-system `dt` in Langevin NPT, C-rescale and Nosé-Hoover, per-system `tau` in C-rescale, and NaNs in Nosé-Hoover NPT initialized at `kT=0` by @janosh in [#666](https://github.com/TorchSim/torch-sim/pull/666)
* Nosé-Hoover chains no longer drift from float32 Suzuki-Yoshida weights, and their states can be pickled by @janosh in [#666](https://github.com/TorchSim/torch-sim/pull/666)
* Out-of-range system indices raise a clear `IndexError`, `pop` accepts indices in any order, and `SimState.to` moves random generators between devices by @janosh in [#664](https://github.com/TorchSim/torch-sim/pull/664)

### 📦 Dependencies
* Drop `tables` by @NeelayS in [#663](https://github.com/TorchSim/torch-sim/pull/663)
* Require `moyopy>=0.22.3` for the `symmetry` extra by @janosh in [#664](https://github.com/TorchSim/torch-sim/pull/664)

### 📖 Documentation
* Fix tutorials and benchmark scripts that ran with wrong parameters or stopped before converging by @janosh in [#671](https://github.com/TorchSim/torch-sim/pull/671)

### 🧹 House-Keeping
* Trim about 13,000 lines across the code base by @janosh in [#664](https://github.com/TorchSim/torch-sim/pull/664), [#666](https://github.com/TorchSim/torch-sim/pull/666), [#667](https://github.com/TorchSim/torch-sim/pull/667), [#668](https://github.com/TorchSim/torch-sim/pull/668), [#670](https://github.com/TorchSim/torch-sim/pull/670), [#671](https://github.com/TorchSim/torch-sim/pull/671)
* Run only the CI jobs a PR can affect by @janosh in [#665](https://github.com/TorchSim/torch-sim/pull/665)
* Run core tests in parallel, and build the docs in 6 instead of 18 minutes by @janosh in [#664](https://github.com/TorchSim/torch-sim/pull/664)

### 🆕 New Contributors
* @NeelayS made their first contribution in [#663](https://github.com/TorchSim/torch-sim/pull/663)
* @amateurcat made their first contribution in [#581](https://github.com/TorchSim/torch-sim/pull/581)
* @giovanni-br made their first contribution in [#673](https://github.com/TorchSim/torch-sim/pull/673)

## v0.7.0

This release makes periodic boundary conditions per-system, adds batched climbing-image NEB, and fixes a large set of correctness bugs across MD, optimizers, cell filters, correlations, electrostatics and neighbor lists. It contains breaking changes: `SimState.pbc` now has shape `(n_systems, 3)`, `nve_init` returns an `NVEState`, `optimize` re-initializes optimizer states whose settings changed, and several functions take keyword-only flags or raise on inputs they used to ignore. See Breaking Changes below for migration notes.

### 💥 Breaking Changes
* Make `SimState.pbc` per-system with shape `(n_systems, 3)`, required by `torchsim_nl`, the other neighbor lists and `pbc_wrap_batched` (which also need `(n_systems, 3, 3)` cells); `SoftSphereMultiModel(pbc=...)` is removed. bool, `list[bool]` and `(3,)` inputs to `SimState` are still broadcast. by @lil-lon in [#594](https://github.com/TorchSim/torch-sim/pull/594)
* Remove `InFlightAutoBatcher.iterator_idx`; `next_batch` no longer mutates the state passed in and requires boolean convergence flags; `optimize` warns when any optimizer group stops at `max_steps` unconverged by @CompRhys in [#473](https://github.com/TorchSim/torch-sim/pull/473)
* Make boolean flags keyword-only (`self_interaction`, `scale_atoms`, a2c `verbose`, `expm_frechet(check_finite=)`, `matrix_log_33(fallback_warning=)`), drop the ignored `use_neighbor_list` from soft-sphere models, and raise on matrices without a real logarithm in `matrix_log_scipy` and `matrix_log_33` by @janosh in [#659](https://github.com/TorchSim/torch-sim/pull/659)
* `CorrelationCalculator` no longer mean-centers each window, so properties must have zero mean, and divides lag k by its N - k overlapping samples (unbiased estimator). Correlations are computed when requested rather than on every `update`, and the `correlations` and `cross_correlations` attributes are gone: use `get_auto_correlations()` and `get_cross_correlations()`. Normalized cross-correlations divide by `sqrt(C_aa(0) * C_bb(0))`. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `HeatFluxAutoCorrelation` raises unless its model outputs per-atom `energies` and `stresses` (e.g. built with `compute_stress=True`, `per_atom_energies=True` and `per_atom_stresses=True`, or a `SumModel` of such models) instead of switching them on in the user's model. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `fire_init` no longer takes `fire_flavor`, which it validated but never used: pass the flavor to `fire_step` (or as an `optimize` step kwarg). (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Optimizer inits raise `TypeError` on keyword arguments they would ignore: extra kwargs without a `cell_filter`, and unknown cell filter options such as a misspelled `hydrostatic_strain`. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `integrate` converts the units of annotated kwargs for `(init, step)` tuples too, as it already did for `Integrator` members: callers who pre-converted `tau`, `gamma`, `external_pressure` etc. for the tuple form must pass them in user units. `INTEGRATOR_KWARG_UNITS` and `IntegratorKwargUnits` are removed. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `optimize` re-initializes an optimizer state unless it is the state this optimizer's init would build from `init_kwargs` (state type, cell filter and its stored settings: `scalar_pressure`, `hydrostatic_strain`, `constant_volume`, `cell_factor`, `frechet_method`), so switching optimizers or adding or changing a cell filter or pressure between calls now takes effect. Other init kwargs (e.g. FIRE's `dt_start`, BFGS's `max_step`, L-BFGS's `step_size`) keep the state's values when continuing: pass `SimState.from_state(state)` to re-initialize with new ones. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `SimState` indexing and `pop` treat boolean lists and tensors as system masks: `state[[True, False]]` now selects system 0 instead of systems 1 and 0. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `nve_init` returns an `NVEState`, whose temperature counts 3N - 3 degrees of freedom like the Nosé-Hoover, V-rescale and C-rescale states, since NVE keeps the total momentum at zero. These momentum-conserving inits also remove the center-of-mass momentum from momenta they continue from, e.g. after Langevin, which thermalizes it. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `concatenate_states` requires states of exactly the same type, so e.g. an `NVEState` and an `MDState`, which count degrees of freedom differently, no longer merge into one of them. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `VelocityAutoCorrelation` and `HeatFluxAutoCorrelation` raise `ValueError` when the atoms per system or atomic numbers change between samples, e.g. when one calculator is shared across autobatched runs, instead of mixing them. Swaps between systems of equal size and composition go undetected. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Trajectory property calculators run once per report on the whole batch and must return one row per system or per atom (any shape for a single system); other shapes raise `ValueError`. `report_final_frame` requires a single-system state. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `SumModel` and `SerialSumModel` sum per-atom `energies` and `stresses`, and raise when only some children produce an additive output instead of returning a partial sum. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `particle_life_pair_force` repels at short range and scales the hump by `sigma`; `ParticleLifeModel` defaults `cutoff` to `sigma` and rejects unknown kwargs. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))

### 🎉 New Features
* Batched climbing-image NEB on optimizer groups by @CompRhys in [#473](https://github.com/TorchSim/torch-sim/pull/473)
* Optional mass weighting in `VelocityAutoCorrelation` by @jwjeffr in [#598](https://github.com/TorchSim/torch-sim/pull/598)

### 🚀 Performance
* Remove host-device syncs from the MD integrators by @steffen-wedig in [#650](https://github.com/TorchSim/torch-sim/pull/650)
* Remove GPU-CPU synchronization in FIRE by @curtischong in [#609](https://github.com/TorchSim/torch-sim/pull/609)
* Derive `n_systems` from the cell shape to avoid a GPU-CPU sync by @lil-lon in [#621](https://github.com/TorchSim/torch-sim/pull/621)
* Reduce the number of memory probes in the autobatcher by @akwarii in [#642](https://github.com/TorchSim/torch-sim/pull/642)
* Compute `n_edges` memory scalers in atom-bounded chunks by @avnoordenne in [#612](https://github.com/TorchSim/torch-sim/pull/612)

### 🐛 Bug Fixes
* Remove the center-of-mass velocity when initializing momenta for momentum-conserving integrators (NVE, Nosé-Hoover, V-rescale, C-rescale) by @lil-lon in [#651](https://github.com/TorchSim/torch-sim/pull/651)
* Fix the heat current in `HeatFluxAutoCorrelation`: include kinetic energy, use the Voigt order `calc_heat_flux` expects, and convert per-atom stresses to energy units. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `VelocityAutoCorrelation` and `HeatFluxAutoCorrelation` average over atoms, components and windows before normalizing, removing a downward bias from per-component normalization. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Fix the ambient-pressure sign in `get_elastic_coeffs`, which gave wrong elastic constants for one-sided strains of pre-stressed crystals. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Fix the inverted energy check in `a2c.valid_subcell`. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Nosé-Hoover, V-rescale and C-rescale count the center-of-mass degrees of freedom once: no longer twice when re-initialized from a thermostat state, and not on top of `FixCom` or `FixAtoms`. Single-atom systems keep all 3. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Momenta sampled by MD inits go through the state's constraints, so atoms fixed by `FixAtoms` start at rest. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* L-BFGS skips history pairs without positive curvature, which could make it step uphill. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Cell filters with `hydrostatic_strain` or `constant_volume` work when torch's default dtype differs from the model's. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `initialize_state` honors `device` and `dtype` for a list of states. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `state_to_phonopy` keeps per-atom masses. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `charge` and `spin` stay system extras for single-atom systems. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `optimize` reopens the right trajectory files when resuming with a partial in-flight batch. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `integrate`, `optimize` and `static` accept a `TrajectoryReporter` without files. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Stateful property calculators such as `VelocityAutoCorrelation` no longer mix systems when each system has its own trajectory file, nor sample the last step twice when the final frame is forced, and the default `kinetic_energy` property is per system. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `matrix_log_33` treats nearly equal eigenvalues as repeated, fixing errors up to 1e-4 that stalled cell relaxations with `FixSymmetry`. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* The default alchemiops neighbor list sizes its buffer from the system density, with headroom for liquids, and retries with the reported count instead of overflowing at high density. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* `build_triplets` returns correct `trip_out_agg` indices. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Pair potentials with an asymmetric `pair_fn` and a full neighbor list give conservative forces. (@janosh in [#660](https://github.com/TorchSim/torch-sim/pull/660))
* Fix triclinic minimum image and the Ewald/PME real-space cutoff by @abhijeetgangan in [#622](https://github.com/TorchSim/torch-sim/pull/622)
* Fix neighbor lists and DSF/D3 stress for zero-volume cells by @abhijeetgangan in [#623](https://github.com/TorchSim/torch-sim/pull/623)
* Fix bugs in MD, cell optimizers, Ewald stress and elastic tensors by @abhijeetgangan in [#626](https://github.com/TorchSim/torch-sim/pull/626)
* Fix `ase_fire` parity with ASE and temperature/pressure shape handling by @abhijeetgangan in [#624](https://github.com/TorchSim/torch-sim/pull/624)
* Apply the slab correction in Ewald and PME by @lil-lon in [#614](https://github.com/TorchSim/torch-sim/pull/614)
* Fix the volume and virial sign for left-handed cells by @akwarii in [#618](https://github.com/TorchSim/torch-sim/pull/618)
* Handle zero-volume cells in pair potential and Ewald/PME models by @lil-lon in [#630](https://github.com/TorchSim/torch-sim/pull/630)
* Zero the kinetic pressure for zero-volume cells by @ved1j in [#654](https://github.com/TorchSim/torch-sim/pull/654)
* Fix `unwrap_positions` for triclinic cells by @lance-lii in [#632](https://github.com/TorchSim/torch-sim/pull/632)
* Apply the pressure correction to the right elastic constants for non-cubic Bravais types by @lance-lii in [#653](https://github.com/TorchSim/torch-sim/pull/653)
* Keep batched systems separate in `VelocityAutoCorrelation` by @lance-lii in [#628](https://github.com/TorchSim/torch-sim/pull/628)
* Keep batched heat-flux systems separate by @yezhengli-Mr9 in [#656](https://github.com/TorchSim/torch-sim/pull/656)
* Fix autocorrelation for singleton-shaped properties by @bingdongni in [#639](https://github.com/TorchSim/torch-sim/pull/639)
* Count full-list direct forces once in `PairForcesModel` by @Brean0 in [#634](https://github.com/TorchSim/torch-sim/pull/634)
* Split weighted pair energies equally between pair endpoints by @Brean0 in [#635](https://github.com/TorchSim/torch-sim/pull/635)
* Keep fractional soft-sphere forces finite outside pair support by @Brean0 in [#636](https://github.com/TorchSim/torch-sim/pull/636)
* Apply vector timesteps by system in MD updates by @Brean0 in [#637](https://github.com/TorchSim/torch-sim/pull/637)
* Preserve explicit masses when exporting `SimState` to ASE by @Brean0 in [#638](https://github.com/TorchSim/torch-sim/pull/638)
* Respect property cadence during in-memory trajectory reporting by @ZenAlexa in [#646](https://github.com/TorchSim/torch-sim/pull/646)
* Merge `state_kwargs` and write forces once in `static` with a dict reporter by @lil-lon in [#648](https://github.com/TorchSim/torch-sim/pull/648)
* Don't refuse systems that fit on the device in the autobatcher by @akwarii in [#643](https://github.com/TorchSim/torch-sim/pull/643)
* Recognise torch and cuequivariance OOM errors in the batch-size probe by @lil-lon in [#631](https://github.com/TorchSim/torch-sim/pull/631)
* Size the D3 neighbor matrix to the largest system for non-periodic states by @avnoordenne in [#610](https://github.com/TorchSim/torch-sim/pull/610)

### 📦 Dependencies
* Pin `openequivariance` to 0.8.0 on macOS for the `nequix` extra by @lil-lon in [#645](https://github.com/TorchSim/torch-sim/pull/645)
* Bump the `upet` lower bound to 0.3.0 for the `metatomic` extra by @lil-lon in [#619](https://github.com/TorchSim/torch-sim/pull/619)

### 📖 Documentation
* Render the numbered example scripts as executed tutorials (models and neighbor lists, optimization, MD ensembles, batched relaxation and elastic constants, phonons) and list every tutorial in the docs by @janosh in [#661](https://github.com/TorchSim/torch-sim/pull/661)
* Add `AGENTS.md` with testing and pull request guidelines by @lil-lon in [#647](https://github.com/TorchSim/torch-sim/pull/647)
* Update the Steering Committee description in the governance docs by @CompRhys in [`9167a3a`](https://github.com/TorchSim/torch-sim/commit/9167a3a)

### 🧹 House-Keeping
* Publish releases to PyPI from GitHub Actions with trusted publishing by @janosh in [#661](https://github.com/TorchSim/torch-sim/pull/661)
* Treat test warnings as errors and type-check tests by @janosh in [#659](https://github.com/TorchSim/torch-sim/pull/659)
* Enable ruff preview rules and drop cheap ignores by @janosh in [#658](https://github.com/TorchSim/torch-sim/pull/658)
* Move hooks into `pyproject.toml`, bump them, add `ty` 1.3, typos and rumdl by @janosh in [#657](https://github.com/TorchSim/torch-sim/pull/657)
* Bump CI actions and lint hooks, plus small correctness fixes by @abhijeetgangan in [#625](https://github.com/TorchSim/torch-sim/pull/625)
* Move macOS test jobs from the retired macos-14 runner to macos-15 by @lil-lon in [#633](https://github.com/TorchSim/torch-sim/pull/633)

### 🆕 New Contributors
* @lance-lii made their first contribution in [#628](https://github.com/TorchSim/torch-sim/pull/628)
* @Brean0 made their first contribution in [#638](https://github.com/TorchSim/torch-sim/pull/638)
* @bingdongni made their first contribution in [#639](https://github.com/TorchSim/torch-sim/pull/639)
* @steffen-wedig made their first contribution in [#650](https://github.com/TorchSim/torch-sim/pull/650)
* @ved1j made their first contribution in [#654](https://github.com/TorchSim/torch-sim/pull/654)
* @ZenAlexa made their first contribution in [#646](https://github.com/TorchSim/torch-sim/pull/646)
* @yezhengli-Mr9 made their first contribution in [#656](https://github.com/TorchSim/torch-sim/pull/656)
* @jwjeffr made their first contribution in [#598](https://github.com/TorchSim/torch-sim/pull/598)

## v0.6.2

This patch release adds a C-rescale barostat, improves trajectory reporting and Pymatgen IO support, and fixes optimizer, autobatching, and ASE FIRE deformation behavior.

### New Features
* Add a C-rescale barostat for temperature control during NPT simulations by @PascalSalzbrenner in [#601](https://github.com/TorchSim/torch-sim/pull/601)
* Support system and atom extras in Pymatgen IO functions by @akwarii in [#605](https://github.com/TorchSim/torch-sim/pull/605)
* Improve trajectory reporter functionality and coverage by @PascalSalzbrenner in [#599](https://github.com/TorchSim/torch-sim/pull/599)

### Enhancements
* Free cached memory during batch-size probing to reduce peak memory use by @avnoordenne in [#596](https://github.com/TorchSim/torch-sim/pull/596)
* Restore tutorial examples to MACE-MPA-0 to match their docstrings by @lil-lon in [#607](https://github.com/TorchSim/torch-sim/pull/607)

### Bug Fixes
* Fix forces from ASE FIRE optimization with deformable cells by @curtischong in [#602](https://github.com/TorchSim/torch-sim/pull/602)
* Improve optimizer and cell-filter handling across FIRE, BFGS, and L-BFGS workflows by @curtischong in [#602](https://github.com/TorchSim/torch-sim/pull/602)

## v0.6.1

This patch release upstreams the MACE and FairChem model integrations into their respective packages and delivers a focused set of correctness fixes across the neighbor-list, dispersion/electrostatics, optimizer, and IO layers.

### 🎉 New Features
* Upstream MACE model to use `mace-torch` integration by @CompRhys in [#524](https://github.com/TorchSim/torch-sim/pull/524)
* Use upstreamed FairChem model by @CompRhys in [#499](https://github.com/TorchSim/torch-sim/pull/499)
* Upstream MatterSim model integration by @CompRhys in [#565](https://github.com/TorchSim/torch-sim/pull/565)
* Check for disordered structure and raise informative error by @thomasloux in [#578](https://github.com/TorchSim/torch-sim/pull/578)

### 🛠 Enhancements
* Convert all kwargs to metal units in high-level `integrate` API by @curtischong in [#587](https://github.com/TorchSim/torch-sim/pull/587)
* Simplify `to_constant_volume_bins` by @curtischong in [#562](https://github.com/TorchSim/torch-sim/pull/562)
* Change `validate_model_outputs` kwarg default `check_detached` to `True` by @CompRhys in [#568](https://github.com/TorchSim/torch-sim/pull/568)
* Document post-hoc convergence check by @lil-lon in [#561](https://github.com/TorchSim/torch-sim/pull/561)
* Add more molecule test cases for consistency checking by @CompRhys in [#567](https://github.com/TorchSim/torch-sim/pull/567)
* Bump default L-BFGS `step_size` and detach optimizer-state buffers in L-BFGS / BFGS step by @niklashoelter in [#559](https://github.com/TorchSim/torch-sim/pull/559)

### 🐛 Bug Fixes
* Fix bugs with constrained geometry optimization and `FixSymmetry` by @PascalSalzbrenner in [#552](https://github.com/TorchSim/torch-sim/pull/552)
* Fix `get_atoms_from_traj` not returning row-vector cell to ASE `Atoms` by @CompRhys in [#555](https://github.com/TorchSim/torch-sim/pull/555)
* Fix D3, Ewald, PME, DSF stress sign by @teddykoker in [#571](https://github.com/TorchSim/torch-sim/pull/571)
* Fix alchemiops dispersion/electrostatics neighbor-list issue by @CompRhys in [#560](https://github.com/TorchSim/torch-sim/pull/560)
* Fix zero dummy cell for non-periodic systems in alchemiops naive NL by @lil-lon in [#576](https://github.com/TorchSim/torch-sim/pull/576)
* Fix missing device in `FixCom` and `get_centers_of_mass()` by @sklenard in [#583](https://github.com/TorchSim/torch-sim/pull/583)
* Pull in alchemiops partial PBC fixes by @lil-lon in [#591](https://github.com/TorchSim/torch-sim/pull/591)
* Detach states in autobatchers by @niklashoelter in [#590](https://github.com/TorchSim/torch-sim/pull/590)
* Recognise Warp OOM in memory estimation and free cache before the real run by @niklashoelter in [#589](https://github.com/TorchSim/torch-sim/pull/589)
* Fix wrong default value in doc-string by @t-reents in [#572](https://github.com/TorchSim/torch-sim/pull/572)

### 🧹 House-Keeping
* Use `ty` pre-commit hook by @CompRhys in [#574](https://github.com/TorchSim/torch-sim/pull/574)
* Better `ty` dep setup in prek for CI vs local, bump MatterSim version for molecule support by @CompRhys in [#570](https://github.com/TorchSim/torch-sim/pull/570)
* Pin `phono3py>=4.0.0` in mattersim extra by @lil-lon in [#577](https://github.com/TorchSim/torch-sim/pull/577)
* Restore code coverage badge by @CompRhys in [#558](https://github.com/TorchSim/torch-sim/pull/558)
* Make CI badge reflect required test status by @CompRhys in [#557](https://github.com/TorchSim/torch-sim/pull/557)
* Update ASE wiki URL to fix lint in CI by @curtischong in [#588](https://github.com/TorchSim/torch-sim/pull/588)

### 🆕 New Contributors
* @PascalSalzbrenner made their first contribution in [#552](https://github.com/TorchSim/torch-sim/pull/552)
* @sklenard made their first contribution in [#583](https://github.com/TorchSim/torch-sim/pull/583)
* @lil-lon made their first contribution in [#561](https://github.com/TorchSim/torch-sim/pull/561)

## v0.6.0

This release is shaped by three major pushes:

1. **External model posture.** Model integrations are increasingly maintained in the model's own package rather than in-tree. Orb (#456), SevenNet (#467), and Metatomic (#523) are migrated to upstream-maintained torch-sim interfaces, Nequix lands as a new model via the same pattern (#511), and testing utilities for this external-model posture are added (#433, released in v0.5.2).
2. **Extensible extras framework.** A new scheme for attaching extra atom/system properties to `SimState` (#464) unlocks long-range physics on top of a common base: Electrostatics (#532), D3 Dispersion (#531), and a `SumModel` interface for composing force fields (#530, #537).
3. **Physical validation.** A major effort from @thomasloux introduced an integration-test suite that checks physical observables across the integrators (#521). This surfaced and drove fixes for a string of long-standing bugs in the NPT Nose-Hoover and NPT Langevin integrators (#498, #504, #505, #520, #528), materially improving MD correctness.

Other highlights include a native PyTorch batched cell list, a general pair-potential framework, a first-class PRNG on `SimState` with reproducibility docs, basic logging configuration, and `duecredit` support.

### 🎉 New Features
* Introduce more extensible scheme for extra properties by @CompRhys in [#464](https://github.com/TorchSim/torch-sim/pull/464)
* Add Electrostatics using extensible extras by @CompRhys in [#532](https://github.com/TorchSim/torch-sim/pull/532)
* Add D3 Dispersion Model by @CompRhys in [#531](https://github.com/TorchSim/torch-sim/pull/531)
* Add SumModel interface by @CompRhys in [#530](https://github.com/TorchSim/torch-sim/pull/530)
* Compose models for allegro-pol simulation by @CompRhys in [#537](https://github.com/TorchSim/torch-sim/pull/537)
* Migrate Metatomic model to use upstream `metatomic-torchsim` integration by @CompRhys in [#523](https://github.com/TorchSim/torch-sim/pull/523)
* Add Nequix model via upstream `nequix` integration by @teddykoker in [#511](https://github.com/TorchSim/torch-sim/pull/511)
* Migrate Orb model to use upstream `orb-models` integration by @CompRhys in [#456](https://github.com/TorchSim/torch-sim/pull/456)
* Migrate SevenNet model to use upstream `sevenn` integration by @CompRhys in [#467](https://github.com/TorchSim/torch-sim/pull/467)
* Implement general pair-potential and pair-force by @CompRhys in [#483](https://github.com/TorchSim/torch-sim/pull/483)
* Add batched Lennard-Jones model by @abhijeetgangan in [#474](https://github.com/TorchSim/torch-sim/pull/474)
* Add `NPTState` that carries a stress variable by @thomasloux in [#505](https://github.com/TorchSim/torch-sim/pull/505)
* Introduce PRNG to `SimState` and add reproducibility docs by @CompRhys in [#460](https://github.com/TorchSim/torch-sim/pull/460)
* Configure basic logging by @CompRhys in [#484](https://github.com/TorchSim/torch-sim/pull/484)
* Implement first pass at `duecredit` by @CompRhys in [#459](https://github.com/TorchSim/torch-sim/pull/459)

### 🚀 Performance
* Batch the torch cell list by @CompRhys in [#534](https://github.com/TorchSim/torch-sim/pull/534)
* Eliminate for-loop in `build_naive_neighborhood` by @CompRhys in [#470](https://github.com/TorchSim/torch-sim/pull/470)
* Reduce thread count to prevent overhead slowdown for LJ on CPU by @thomasloux in [#506](https://github.com/TorchSim/torch-sim/pull/506)
* Remove unnecessary stress evaluation in `NPTLangevin` by @thomasloux in [#528](https://github.com/TorchSim/torch-sim/pull/528)

### 🛠 Enhancements
* Add `pbc_wrap_batched_and_get_lattice_shifts` to handle unwrapped positions in neighbor lists by @CompRhys in [#519](https://github.com/TorchSim/torch-sim/pull/519)
* Expose `angle_tolerance` in symmetry pipeline by @danielzuegner in [#527](https://github.com/TorchSim/torch-sim/pull/527)
* Forward `max_memory_padding` to `_chunked_apply` in `optimize()` by @niklashoelter in [#513](https://github.com/TorchSim/torch-sim/pull/513)
* Enforce compatible constraints in DOF helper by @janosh in [#480](https://github.com/TorchSim/torch-sim/pull/480)
* Check that models return detached tensors by @CompRhys in [#494](https://github.com/TorchSim/torch-sim/pull/494)
* Add log line clarifying `BinningAutoBatcher` is initialization-only in `optimize` by @orionarcher in [#489](https://github.com/TorchSim/torch-sim/pull/489)
* Add `n_edges` memory metric to auto-batching by @orionarcher in [#481](https://github.com/TorchSim/torch-sim/pull/481)
* Standardize parameter typing to `float | torch.Tensor` where appropriate by @CompRhys in [#466](https://github.com/TorchSim/torch-sim/pull/466)
* Remove `StateDict` type and `ensure_sim_state` helper by @orionarcher in [#487](https://github.com/TorchSim/torch-sim/pull/487)
* Add single-atom motif edge case to the validate function by @CompRhys in [#518](https://github.com/TorchSim/torch-sim/pull/518)
* Use sequential split instead of iterative `__getitem__` for slicing by @thomasloux in [#546](https://github.com/TorchSim/torch-sim/pull/546)

### 🐛 Bug Fixes
* Fix `state.to()` not propagating dtype/device to constraints by @danielzuegner in [#527](https://github.com/TorchSim/torch-sim/pull/527)
* Fix `FixSymmetry` constraint `system_idx` remapping on reordered state slicing by @danielzuegner in [#509](https://github.com/TorchSim/torch-sim/pull/509)
* Fix NPT Nose-Hoover integrator by @alphalm4 in [#520](https://github.com/TorchSim/torch-sim/pull/520)
* Update momenta before integration in NPT Nose-Hoover by @alphalm4 in [#498](https://github.com/TorchSim/torch-sim/pull/498)
* Update sources for NPT Nose-Hoover by @thomasloux in [#504](https://github.com/TorchSim/torch-sim/pull/504)
* Clamp Frechet log-space deformation gradient to prevent NaN from `matrix_exp` overflow by @janosh in [#450](https://github.com/TorchSim/torch-sim/pull/450)
* Fix FIRE NaN velocity sentinel corrupting retained systems during autobatcher swaps by @janosh in [#490](https://github.com/TorchSim/torch-sim/pull/490)
* Fix GPU memory leak from missing `.detach()` in model wrappers by @reillyosadchey in [#491](https://github.com/TorchSim/torch-sim/pull/491)
* Adjust test tolerances to resolve false positive test failures by @CompRhys in [#507](https://github.com/TorchSim/torch-sim/pull/507)
* Update Phonopy test fixture after removal of dummy `pbc` kwarg in 3.2.0 by @CompRhys in [#515](https://github.com/TorchSim/torch-sim/pull/515)
* Hotfix: max pin on `tables` due to broken 3.11 PyTables release by @CompRhys in [#461](https://github.com/TorchSim/torch-sim/pull/461)

### 🧹 House-Keeping
* Remove `graph-pes` model integration by @craigxchen in [#538](https://github.com/TorchSim/torch-sim/pull/538)
* General maintenance & reap FairChem v1 by @CompRhys in [#522](https://github.com/TorchSim/torch-sim/pull/522)
* Add integration tests checking physical observables across integrators by @thomasloux in [#521](https://github.com/TorchSim/torch-sim/pull/521)
* Add example benchmarking scripts by @CompRhys in [#516](https://github.com/TorchSim/torch-sim/pull/516)
* Maintenance to restore CI to all passing by @CompRhys in [#533](https://github.com/TorchSim/torch-sim/pull/533)
* Nits rollup by @CompRhys in [#501](https://github.com/TorchSim/torch-sim/pull/501)
* Batched pair-function cleanup by @CompRhys in [#488](https://github.com/TorchSim/torch-sim/pull/488)
* Pin `orb<0.6` by @CompRhys in [#493](https://github.com/TorchSim/torch-sim/pull/493)
* Consolidate branch protection rules by @CompRhys in [#492](https://github.com/TorchSim/torch-sim/pull/492)
* Bump `tables` version and use py3.14 for highest tests by @CompRhys in [#486](https://github.com/TorchSim/torch-sim/pull/486)
* Run `ty` in lint CI by @janosh in [#339](https://github.com/TorchSim/torch-sim/pull/339)
* Restore non-conflicting changes from #339 (ty linting setup) by @CompRhys in [#476](https://github.com/TorchSim/torch-sim/pull/476)
* Restore #460 seed-removal semantics after #339 by @janosh in [#477](https://github.com/TorchSim/torch-sim/pull/477)
* Set root path in link check action by @CompRhys in [#468](https://github.com/TorchSim/torch-sim/pull/468)

## v0.5.2

This release adds batched L-BFGS and BFGS optimizers, a FixSymmetry constraint, performance improvements to `ts.static` and `ts.optimize` through improved batching, and an MD progress bar. It also includes several bug fixes and quality-of-life improvements.

### 🎉 New Features
* Implement batched L-BFGS and BFGS optimizers by @abhijeetgangan in [#365](https://github.com/TorchSim/torch-sim/pull/365)
* Add FixSymmetry constraint by @danielzuegner in [#438](https://github.com/TorchSim/torch-sim/pull/438)
* Enable MD progress bar by @danielzuegner in [#448](https://github.com/TorchSim/torch-sim/pull/448)
* Implement `SimState.wrap_positions` using `pbc_wrap_batched` by @Praagnya in [#350](https://github.com/TorchSim/torch-sim/pull/350)

### 🚀 Performance
* Accelerated `ts.static` + added scaling scripts by @falletta in [#427](https://github.com/TorchSim/torch-sim/pull/427)
* Accelerated `ts.optimize` by batching Frechet Cell Filter by @falletta in [#439](https://github.com/TorchSim/torch-sim/pull/439)
* Accelerated `TrajectoryReporter` when trajectory output is disabled by @falletta in [#441](https://github.com/TorchSim/torch-sim/pull/441)
* Vectorize atom index computation in L-BFGS optimizer by @falletta in [#444](https://github.com/TorchSim/torch-sim/pull/444)

### 🛠 Enhancements
* Add cumulative strain guard to FixSymmetry by @janosh in [#447](https://github.com/TorchSim/torch-sim/pull/447)
* Move SPS to a helper method and add documentation by @CompRhys in [#455](https://github.com/TorchSim/torch-sim/pull/455)
* Testing utils for external model posture by @CompRhys in [#433](https://github.com/TorchSim/torch-sim/pull/433)

### 🐛 Bug Fixes
* Fix constraint `atom_idx` not remapped on reordered slice by @falletta in [#457](https://github.com/TorchSim/torch-sim/pull/457)
* Fix L-BFGS history consistency for state updates by @falletta in [#443](https://github.com/TorchSim/torch-sim/pull/443)
* Handle wrapping correctly for default neighborlist by @abhijeetgangan in [#436](https://github.com/TorchSim/torch-sim/pull/436)

### 🧹 House-Keeping
* Bump pre-commit hooks and fix ruff lint errors by @janosh in [#442](https://github.com/TorchSim/torch-sim/pull/442)
* Make GraphPES tests less flaky by @CompRhys in [#446](https://github.com/TorchSim/torch-sim/pull/446)

## v0.5.1

This release adds several new features including constraints support for molecular dynamics and optimization, trajectory appending capabilities, and a batch cell list implementation. It also includes improvements to integrator initialization, temperature handling, and numerous bug fixes.

### 🎉 New Features
* Constraints support for molecular dynamics and optimization by @thomasloux in [#294](https://github.com/TorchSim/torch-sim/pull/294)
  - Added `FixAtoms` constraint to fix specific atoms in place
  - Added `FixCom` constraint to prevent center of mass drift
  - Constraints automatically adjust degrees of freedom for accurate temperature calculations
  - Full support across all integrators (NVE, NVT, NPT) and optimizers (FIRE, Gradient Descent)
  - Constraints preserved during state manipulation (slicing, splitting, concatenation)
* Scale atoms when changing cell by @thomasloux in [#344](https://github.com/TorchSim/torch-sim/pull/344)
* Allow different temperatures in `ts.integrate` by @thomasloux in [#367](https://github.com/TorchSim/torch-sim/pull/367)
* Add batch cell list by @abhijeetgangan in [#388](https://github.com/TorchSim/torch-sim/pull/388)
* Enable appending to trajectory when using `ts.optimize`/`ts.integrate` by @danielzuegner in [#361](https://github.com/TorchSim/torch-sim/pull/361)
* Enable user to save initial state of trajectory by @danielzuegner in [#415](https://github.com/TorchSim/torch-sim/pull/415)

### 🛠 Enhancements
* Better default force convergence function by @orionarcher in [#404](https://github.com/TorchSim/torch-sim/pull/404)
* Add systemwise `max_force` as a default property for reporter_dict by @orionarcher in [#410](https://github.com/TorchSim/torch-sim/pull/410)
* Add charge and spin to common_args dicts by @orionarcher in [#413](https://github.com/TorchSim/torch-sim/pull/413)
* Replace manual initialization with `from_state` across integrators and optimizers by @orionarcher in [#420](https://github.com/TorchSim/torch-sim/pull/420)
* Update energy description to 'Potential energy' by @danielzuegner in [#408](https://github.com/TorchSim/torch-sim/pull/408)
* Use upstream NequipTorchSimModel by @CompRhys in [#400](https://github.com/TorchSim/torch-sim/pull/400)

### 🐛 Bug Fixes
* Fix cuequivariance MACE by @thomasloux in [#391](https://github.com/TorchSim/torch-sim/pull/391)
* Fix SevenNet tests by @YutackPark in [#393](https://github.com/TorchSim/torch-sim/pull/393)
* Fix tutorials dependencies by @thomasloux in [#396](https://github.com/TorchSim/torch-sim/pull/396)
* Fix offsets in merge_constraints by @falletta in [#402](https://github.com/TorchSim/torch-sim/pull/402)
* Fix memory scaling calculation for non-periodic boundary conditions by @orionarcher in [#412](https://github.com/TorchSim/torch-sim/pull/412)
* Download NequIP model from Zenodo instead of nequip.net by @orionarcher in [#418](https://github.com/TorchSim/torch-sim/pull/418)

### 📖 Documentation
* Update metatrain version in metatomic tutorial by @Luthaf in [#395](https://github.com/TorchSim/torch-sim/pull/395)

### 🧹 House-Keeping
* Add close stale bot by @CompRhys in [#411](https://github.com/TorchSim/torch-sim/pull/411)
* Significantly consolidate scripts to speed up testing by @orionarcher in [#385](https://github.com/TorchSim/torch-sim/pull/385)
* Use validate_model_outputs in testing by @CompRhys in [#401](https://github.com/TorchSim/torch-sim/pull/401)
* Reduce test wall time by @CompRhys in [#403](https://github.com/TorchSim/torch-sim/pull/403)
* Pin scipy for fairchem tests by @CompRhys in [#405](https://github.com/TorchSim/torch-sim/pull/405)
* Disable NequIP tests for Python 3.13 by @curtischong in [#421](https://github.com/TorchSim/torch-sim/pull/421)

## v0.5.0

This release focuses on improving batch processing capabilities across TorchSim. The neighbor list module has been completely refactored to support batched calculations with multiple backend implementations, elastic tensor calculations now leverage batched operations for improved performance, and a bug fix ensures Monte Carlo swaps work correctly with ragged (different-sized) systems.

### 🎉 New Features
* Refactor neighbor list module with batched support and multiple backends by @abhijeetgangan in [#348](https://github.com/TorchSim/torch-sim/pull/348)
  - New unified `torchsim_nl` function with automatic backend selection
  - Multiple implementations: Alchemiops (NVIDIA CUDA), Vesin, torch_nl, and pure PyTorch fallback
  - Support for both single-system and batched (multi-system) calculations
  - Automatic selection of best available implementation based on installed packages

### 🛠 Enhancements
* Batch elastic operations by @orionarcher in [#384](https://github.com/TorchSim/torch-sim/pull/384)
  - `calculate_elastic_tensor` now uses `ts.static` runner for batched calculations
  - Added `autobatcher` parameter for memory-efficient processing of deformations
  - Added `pbar` parameter for progress bar support

### 🐛 Bug Fixes
* Fix Monte Carlo swap for ragged systems by @curtischong in [#380](https://github.com/TorchSim/torch-sim/pull/380)
  - Fixed `generate_swaps` calculation of system start indices for systems with different atom counts

## v0.4.2

Thank you to everyone who contributed to this release! This release includes important bug fixes and new features. @thomasloux, @orionarcher, @WillEngler, @RishikeshMagar, @nh-univie, @andrewrm98, @danielzuegner, and others made valuable contributions. 🚀

### 🎉 New Features
* Add CSVR / V-Rescale thermostat and anisotropic C rescale barostat by @thomasloux in [#326](https://github.com/TorchSim/torch-sim/pull/326)
* Support for electrostatics by @orionarcher in [#373](https://github.com/TorchSim/torch-sim/pull/373)
* Add support for AMD GPUs (consumer/datacenter) by @amacbride in [#347](https://github.com/TorchSim/torch-sim/pull/347)

### 🐛 Bug Fixes
* Fix: add init_kwargs to ts.integrate by @danielzuegner in [#360](https://github.com/TorchSim/torch-sim/pull/360)
* Fix PBC extraction to CPU fairchem model by @nh-univie in [#368](https://github.com/TorchSim/torch-sim/pull/368)
* Handle tensor PBC input in FairChemV1Model by @WillEngler in [#372](https://github.com/TorchSim/torch-sim/pull/372)
* Fix Comments Issue#309 by @RishikeshMagar in [#378](https://github.com/TorchSim/torch-sim/pull/378)
* Fix fairchem-legacy tests by removing explicit Hugging Face login by @WillEngler in [#369](https://github.com/TorchSim/torch-sim/pull/369)

### 🛠 Enhancements
* Consolidate model and model_name args in FairchemModel by @orionarcher in [#377](https://github.com/TorchSim/torch-sim/pull/377)

## New Contributors
* @amacbride made their first contribution in [#347](https://github.com/TorchSim/torch-sim/pull/347)
* @danielzuegner made their first contribution in [#360](https://github.com/TorchSim/torch-sim/pull/360)
* @RishikeshMagar made their first contribution in [#378](https://github.com/TorchSim/torch-sim/pull/378)

## v0.4.1

Thank you to everyone who contributed to this release! This release includes important bug fixes, new features, and API improvements. @thomasloux, @curtischong, @CompRhys, @orionarcher, @WillEngler, @samanvya10, @hn-yu, @wendymak8, @chuin-wei, @pragnya17, and many others made valuable contributions. 🚀

### 💥 Breaking Changes
* Standardize argument order to (state, model) by @pragnya17 in [#341](https://github.com/TorchSim/torch-sim/pull/341)
* Deprecate pbc_wrap_general by @curtischong in [#305](https://github.com/TorchSim/torch-sim/pull/305)

### 🎉 New Features
* Mixed PBC Support by @curtischong in [#320](https://github.com/TorchSim/torch-sim/pull/320)
* Feature: Batched NVT Nose-Hoover by @thomasloux in [#265](https://github.com/TorchSim/torch-sim/pull/265)
* Add degrees of freedom (dof) in state and temperature computation by @thomasloux in [#328](https://github.com/TorchSim/torch-sim/pull/328)
* Add sources npt langevin by @thomasloux in [#298](https://github.com/TorchSim/torch-sim/pull/298)

### 🐛 Bug Fixes
* MACE: transfer atomic numbers to CPU before converting to numpy by @t-reents in [#289](https://github.com/TorchSim/torch-sim/pull/289)
* Fixed max atoms memory estimation by @nh-univie in [#279](https://github.com/TorchSim/torch-sim/pull/279)
* Fixing model loading logic (names and cache dir) for fairchem models by @nh-univie in [#278](https://github.com/TorchSim/torch-sim/pull/278)
* Fix fairchem and neighbors tests by @WillEngler in [#317](https://github.com/TorchSim/torch-sim/pull/317)
* Fix #293: State to device side effects by @samanvya10 in [#297](https://github.com/TorchSim/torch-sim/pull/297)
* Fix graph-pes key issue by @jla-gardner in [#303](https://github.com/TorchSim/torch-sim/pull/303)
* Fix calculate static state after relax by @curtischong in [#338](https://github.com/TorchSim/torch-sim/pull/338)
* Misc fixes by @orionarcher in [#336](https://github.com/TorchSim/torch-sim/pull/336)
* Fix cell to cellpar by @thomasloux in [#342](https://github.com/TorchSim/torch-sim/pull/342)
* Fix failing Docs build by @CompRhys in [#296](https://github.com/TorchSim/torch-sim/pull/296)
* Fix: correct speedup plot image path in README by @Joaqland in [#333](https://github.com/TorchSim/torch-sim/pull/333)

### 🛠 Enhancements
* Put SimState Init logic into __post_init__ (and enforce kw_args=true for SimState children) by @curtischong in [#335](https://github.com/TorchSim/torch-sim/pull/335)
* Replace vars(state) with state.attributes by @orionarcher in [#329](https://github.com/TorchSim/torch-sim/pull/329)
* Rename and reorder some variables by @orionarcher in [#316](https://github.com/TorchSim/torch-sim/pull/316)
* Add SevenNet path, str types for model arg by @YutackPark in [#322](https://github.com/TorchSim/torch-sim/pull/322)
* Add version attribute by @thomasloux in [#311](https://github.com/TorchSim/torch-sim/pull/311)
* Convert cell_to_cellpar from ase's numpy implementation to pytorch by @wendymak8 in [#306](https://github.com/TorchSim/torch-sim/pull/306)
* Autobatch OOM handling by @chuin-wei in [#337](https://github.com/TorchSim/torch-sim/pull/337)
* Allow Mace to be loaded from a model path by @orionarcher in [#349](https://github.com/TorchSim/torch-sim/pull/349)
* NPTLangevinState inherits from MDState by @hn-yu in [#299](https://github.com/TorchSim/torch-sim/pull/299)

### 📖 Documentation
* Add integrators in docs by @thomasloux in [#290](https://github.com/TorchSim/torch-sim/pull/290)

### 🏷️ Type Hints
* Create py.typed by @arosen93 in [#287](https://github.com/TorchSim/torch-sim/pull/287)

### 🧹 House-Keeping
* Remove unused imports orb and updates class type check by @thomasloux in [#292](https://github.com/TorchSim/torch-sim/pull/292)
* Skip FairChem tests on forks due to HF secret by @CompRhys in [#295](https://github.com/TorchSim/torch-sim/pull/295)

### 📦 Dependencies
* Loosen numpy dependency by @chuin-wei in [#321](https://github.com/TorchSim/torch-sim/pull/321)

## New Contributors
* @arosen93 made their first contribution in [#287](https://github.com/TorchSim/torch-sim/pull/287)
* @nh-univie made their first contribution in [#278](https://github.com/TorchSim/torch-sim/pull/278)
* @samanvya10 made their first contribution in [#297](https://github.com/TorchSim/torch-sim/pull/297)
* @wendymak8 made their first contribution in [#306](https://github.com/TorchSim/torch-sim/pull/306)
* @pragnya17 made their first contribution in [#341](https://github.com/TorchSim/torch-sim/pull/341)
* @chuin-wei made their first contribution in [#321](https://github.com/TorchSim/torch-sim/pull/321)
* @hn-yu made their first contribution in [#299](https://github.com/TorchSim/torch-sim/pull/299)
* @Joaqland made their first contribution in [#333](https://github.com/TorchSim/torch-sim/pull/333)

## v0.4.0

Thank you to everyone who contributed to this release! This release includes significant API improvements and breaking changes. @janosh led a major API redesign to improve usability. @stefanbringuier added heat flux calculations. @curtischong continued improving type safety across the codebase. @CompRhys, @orionarcher, @WillEngler, and @thomasloux all made valuable contributions. 🚀

## What's Changed

### 💥 Breaking Changes
* Fairchem v2 support by @janosh, @CompRhys, @abhijeetgangan, @orionarcher in [#211](https://github.com/TorchSim/torch-sim/pull/211)
* Big breaking API redesign by @janosh in [#264](https://github.com/TorchSim/torch-sim/pull/264)
* Rename Flavors to more descriptive names by @orionarcher in [#282](https://github.com/TorchSim/torch-sim/pull/282)

### 🎉 New Features
* Enhancement: Heat Flux Function by @stefanbringuier in [#127](https://github.com/TorchSim/torch-sim/pull/127)

### 🐛 Bug Fixes
* Fix: orb squeeze provides incorrect shape for energy tensor by @thomasloux in [#257](https://github.com/TorchSim/torch-sim/pull/257)
* Fix docs build by @WillEngler in [#271](https://github.com/TorchSim/torch-sim/pull/271)

### 🛠 Enhancements
* Fairchem legacy support by @CompRhys in [#270](https://github.com/TorchSim/torch-sim/pull/270)

### 📖 Documentation
* Update citation in README.md by @orionarcher in [#240](https://github.com/TorchSim/torch-sim/pull/240)
* Add GOVERNANCE.md and remove Contributor's Certification checkbox and language by @WillEngler in [#272](https://github.com/TorchSim/torch-sim/pull/272)
* Remove Contributor License Agreement (CLA) in favor of certification in contributing.md by @WillEngler in [#267](https://github.com/TorchSim/torch-sim/pull/267)
* Small update to README and CHANGELOG by @orionarcher in [#283](https://github.com/TorchSim/torch-sim/pull/283)

### 🏷️ Type Hints
* mypy type math.py and test_math.py by @curtischong in [#242](https://github.com/TorchSim/torch-sim/pull/242)
* Type test_io, neighbors, and transforms by @curtischong in [#243](https://github.com/TorchSim/torch-sim/pull/243)
* Type trajectory by @curtischong in [#244](https://github.com/TorchSim/torch-sim/pull/244)

### 🧹 House-Keeping
* MAINT: update pins in MACE phonons example. Remove misleading ty from PR template by @CompRhys in [#239](https://github.com/TorchSim/torch-sim/pull/239)

## New Contributors
* @thomasloux made their first contribution in [#257](https://github.com/TorchSim/torch-sim/pull/257)
* @WillEngler made their first contribution in [#267](https://github.com/TorchSim/torch-sim/pull/267)

**Full Changelog**: https://github.com/TorchSim/torch-sim/compare/v0.3.0...v0.4.0

## v0.3.0

Thank you to everyone who contributed to this release! @t-reents, @curtischong, and @CompRhys did great work squashing an issue with `SimState` concatenation. @curtischong continued his crusade to type and improve the TorchSim API. @orionarcher, @kianpu34593, and @janosh all made contributions that continue to improve package quality and usability. 🚀

## What's Changed

### 🛠 Enhancements
* Define attribute scopes in `SimStates` by @curtischong, @CompRhys, @orionarcher in [#228](https://github.com/TorchSim/torch-sim/pull/228)
* Improve typing of `ModelInterface` by @curtischong, @CompRhys in [#215](https://github.com/TorchSim/torch-sim/pull/215)
* Make `system_idx` non-optional in `SimState` by @curtischong in [#231](https://github.com/TorchSim/torch-sim/pull/231)
* Add new states when the `max_memory_scaler` is updated by @kianpu34593 in [#222](https://github.com/TorchSim/torch-sim/pull/222)
* Rename `batch` to `system` by @curtischong in [#217](https://github.com/TorchSim/torch-sim/pull/217), [#233](https://github.com/TorchSim/torch-sim/pull/233)

### 🐛 Bug Fixes
* Initial fix for concatenation of states in `InFlightAutoBatcher` by @t-reents in [#219](https://github.com/TorchSim/torch-sim/pull/219)
* Finish fix for `SimState` concatenation by @t-reents and @curtischong in [#232](https://github.com/TorchSim/torch-sim/pull/232)
* Fix broken code block in low-level tutorial by @CompRhys in [#226](https://github.com/TorchSim/torch-sim/pull/226)
* Update metatomic checkpoint to fix tests by @curtischong in [#223](https://github.com/TorchSim/torch-sim/pull/223)
* Fix memory scaling in `determine_max_batch_size` by @t-reents, @janosh in [#212](https://github.com/TorchSim/torch-sim/pull/212)

### 📖 Documentation
* Update README plot with more models by @orionarcher in [#236](https://github.com/TorchSim/torch-sim/pull/236), [#237](https://github.com/TorchSim/torch-sim/pull/237)
* Update `citation.cff` by @CompRhys in [#225](https://github.com/TorchSim/torch-sim/pull/225)

**Full Changelog**: https://github.com/TorchSim/torch-sim/compare/v0.2.2...v0.3.0

## v0.2.2

## What's Changed
### 💥 Breaking Changes
* Remove higher level model imports by @CompRhys in https://github.com/TorchSim/torch-sim/pull/179
### 🛠 Enhancements
* Add per atom energies and stresses for batched LJ by @abhijeetgangan in https://github.com/TorchSim/torch-sim/pull/144
* throw error if autobatcher type is wrong by @orionarcher in https://github.com/TorchSim/torch-sim/pull/167
### 🐛 Bug Fixes
* Mattersim fix tensors on wrong device (CPU->GPU) by @orionarcher in https://github.com/TorchSim/torch-sim/pull/154
* fix `npt_langevin` by @jla-gardner in https://github.com/TorchSim/torch-sim/pull/153
* Make sure to move data to CPU before calling vesin by @Luthaf in https://github.com/TorchSim/torch-sim/pull/156
* Fix virial calculations in `optimizers` and `integrators` by @janosh in https://github.com/TorchSim/torch-sim/pull/163
* Pad memory estimation by @orionarcher in https://github.com/TorchSim/torch-sim/pull/160
* Refactor sevennet model by @YutackPark in https://github.com/TorchSim/torch-sim/pull/172
* `io` optional dependencies in `pyproject.toml` by @curtischong in https://github.com/TorchSim/torch-sim/pull/185
* Fix column->row cell vector mismatch in integrators by @CompRhys in https://github.com/TorchSim/torch-sim/pull/175
### 📖 Documentation
* (tiny) add graph-pes to README by @jla-gardner in https://github.com/TorchSim/torch-sim/pull/149
* Better module fig by @janosh in https://github.com/TorchSim/torch-sim/pull/168
### 🚀 Performance
* More efficient Orb `state_to_atoms_graph` calculation by @AdeeshKolluru in https://github.com/TorchSim/torch-sim/pull/165
### 🚧 CI
* Refactor `test_math.py` and `test_transforms.py` by @janosh in https://github.com/TorchSim/torch-sim/pull/151
### 🏥 Package Health
* Try out hatchling for build vs setuptools by @CompRhys in https://github.com/TorchSim/torch-sim/pull/177
### 📦 Dependencies
* Bump `mace-torch` to v0.3.12 by @janosh in https://github.com/TorchSim/torch-sim/pull/170
* Update metatrain dependency by @Luthaf in https://github.com/TorchSim/torch-sim/pull/186
### 🏷️ Type Hints
* Add `torch_sim/typing.py` by @janosh in https://github.com/TorchSim/torch-sim/pull/157

## New Contributors
* @Luthaf made their first contribution in https://github.com/TorchSim/torch-sim/pull/156
* @YutackPark made their first contribution in https://github.com/TorchSim/torch-sim/pull/172
* @curtischong made their first contribution in https://github.com/TorchSim/torch-sim/pull/185

**Full Changelog**: https://github.com/TorchSim/torch-sim/compare/v0.2.0...v0.2.1

## v0.2.1

## What's Changed

### 💥 Breaking Changes

* Remove higher level model imports by @CompRhys in [#179](https://github.com/TorchSim/torch-sim/pull/179)

### 🛠 Enhancements

* Add per atom energies and stresses for batched LJ by @abhijeetgangan in [#144](https://github.com/TorchSim/torch-sim/pull/144)
* throw error if autobatcher type is wrong by @orionarcher in [#167](https://github.com/TorchSim/torch-sim/pull/167)

### 🐛 Bug Fixes

* Fix column->row cell vector mismatch in integrators by @CompRhys in [#175](https://github.com/TorchSim/torch-sim/pull/175)
* Mattersim fix tensors on wrong device (CPU->GPU) by @orionarcher in [#154](https://github.com/TorchSim/torch-sim/pull/154)
* fix `npt_langevin` by @jla-gardner in [#153](https://github.com/TorchSim/torch-sim/pull/153)
* Make sure to move data to CPU before calling vesin by @Luthaf in [#156](https://github.com/TorchSim/torch-sim/pull/156)
* Fix virial calculations in `optimizers` and `integrators` by @janosh in [#163](https://github.com/TorchSim/torch-sim/pull/163)
* Pad memory estimation by @orionarcher in [#160](https://github.com/TorchSim/torch-sim/pull/160)
* Refactor sevennet model by @YutackPark in [#172](https://github.com/TorchSim/torch-sim/pull/172)
* `io` optional dependencies in `pyproject.toml` by @curtischong in [#185](https://github.com/TorchSim/torch-sim/pull/185)

### 📖 Documentation

* (tiny) add graph-pes to README by @jla-gardner in [#149](https://github.com/TorchSim/torch-sim/pull/149)
* Better module fig by @janosh in [#168](https://github.com/TorchSim/torch-sim/pull/168)

### 🚀 Performance

* More efficient Orb `state_to_atoms_graph` calculation by @AdeeshKolluru in [#165](https://github.com/TorchSim/torch-sim/pull/165)

### 🚧 CI

* Refactor `test_math.py` and `test_transforms.py` by @janosh in [#151](https://github.com/TorchSim/torch-sim/pull/151)

### 🏥 Package Health

* Try out hatchling for build vs setuptools by @CompRhys in [#177](https://github.com/TorchSim/torch-sim/pull/177)

### 🏷️ Type Hints

* Add `torch-sim/typing.py` by @janosh in [#157](https://github.com/TorchSim/torch-sim/pull/157)

### 📦 Dependencies

* Bump `mace-torch` to v0.3.12 by @janosh in [#170](https://github.com/TorchSim/torch-sim/pull/170)
* Update metatrain dependency by @Luthaf in [#186](https://github.com/TorchSim/torch-sim/pull/186)

## New Contributors

* @Luthaf made their first contribution in [#156](https://github.com/TorchSim/torch-sim/pull/156)
* @YutackPark made their first contribution in [#172](https://github.com/TorchSim/torch-sim/pull/172)
* @curtischong made their first contribution in [#185](https://github.com/TorchSim/torch-sim/pull/185)

**Full Changelog**: https://github.com/torchsim/torch-sim/compare/v0.2.0...v0.2.1

## v0.2.0

### Bug Fixes 🐛

* Fix integrate reporting kwarg to arg error, [#113](https://github.com/TorchSim/torch-sim/pull/113) (raised by @hn-yu)
* Allow runners to take large initial batches, [#128](https://github.com/TorchSim/torch-sim/pull/128) (raised by @YutackPark)
* Add Fairchem model support for PBC, [#111](https://github.com/TorchSim/torch-sim/pull/111) (raised by @ryanliu30)

### Enhancements 🛠

* **breaking** Rename `HotSwappingAutobatcher` to `InFlightAutobatcher` and `ChunkingAutoBatcher` to `BinningAutoBatcher`, [#143](https://github.com/TorchSim/torch-sim/pull/143) @orionarcher
* Support for Orbv3, [#140](https://github.com/TorchSim/torch-sim/pull/140), @AdeeshKolluru
* Support metatensor models, [#141](https://github.com/TorchSim/torch-sim/pull/141), @frostedoyter @Luthaf
* Support for graph-pes models, [#118](https://github.com/TorchSim/torch-sim/pull/118) @jla-gardner
* Support MatterSim and fix ASE cell convention issues, [#112](https://github.com/TorchSim/torch-sim/pull/112) @CompRhys
* Implement positions only FIRE optimization, [#139](https://github.com/TorchSim/torch-sim/pull/139) @abhijeetgangan
* Allow different temperatures in batches, [#123](https://github.com/TorchSim/torch-sim/pull/123) @orionarcher
* FairChem model updates: PBC handling, test on OMat24 e-trained model, [#126](https://github.com/TorchSim/torch-sim/pull/126) @AdeeshKolluru
* FairChem model from_data_list support, [#138](https://github.com/TorchSim/torch-sim/pull/138) @ryanliu30
* New correlation function module, [#115](https://github.com/TorchSim/torch-sim/pull/115) @stefanbringuier

### Documentation 📖

* Improved model documentation, [#121](https://github.com/TorchSim/torch-sim/pull/121) @orionarcher
* Plot of TorchSim module graph in docs, [#132](https://github.com/TorchSim/torch-sim/pull/132) @janosh

### House-Keeping 🧹

* Only install HF for fairchem tests, [#134](https://github.com/TorchSim/torch-sim/pull/134) @CompRhys
* Don't download MBD in CI, [#135](https://github.com/TorchSim/torch-sim/pull/135) @orionarcher
* Tighten graph-pes test bounds, [#143](https://github.com/TorchSim/torch-sim/pull/143) @orionarcher

## v0.1.0

Initial release.
