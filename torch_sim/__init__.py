"""TorchSim package base module."""

import os
from importlib.metadata import version
from pathlib import Path

import torch_sim._duecredit  # registers citations on import
from torch_sim import (
    autobatching,
    constraints,
    elastic,
    enhanced_sampling,
    io,
    math,
    models,
    monte_carlo,
    neighbors,
    optimizers,
    quantities,
    recording,
    runners,
    state,
    trajectory,
    transforms,
    units,
)
from torch_sim.autobatching import BinningAutoBatcher, InFlightAutoBatcher
from torch_sim.integrators import (
    INTEGRATOR_REGISTRY,
    Integrator,
    NVEState,
    NVTNoseHooverState,
    nve_init,
    nve_step,
    nvt_langevin_init,
    nvt_langevin_step,
    nvt_nose_hoover_init,
    nvt_nose_hoover_invariant,
    nvt_nose_hoover_step,
    nvt_vrescale_init,
    nvt_vrescale_step,
)
from torch_sim.integrators.md import MDState
from torch_sim.integrators.npt import (
    NPTLangevinAnisotropicState,
    NPTLangevinIsotropicState,
    NPTLangevinTriclinicState,
    NPTNoseHooverState,
    npt_crescale_init,
    npt_crescale_isotropic_step,
    npt_crescale_triclinic_step,
    npt_langevin_anisotropic_init,
    npt_langevin_anisotropic_step,
    npt_langevin_isotropic_init,
    npt_langevin_isotropic_step,
    npt_langevin_triclinic_init,
    npt_langevin_triclinic_step,
    npt_nose_hoover_init,
    npt_nose_hoover_invariant,
    npt_nose_hoover_step,
)
from torch_sim.monte_carlo import SwapMCState, swap_mc_init, swap_mc_step
from torch_sim.optimizers import (
    OPTIM_REGISTRY,
    BFGSState,
    FireState,
    GradientDescentState,
    LBFGSState,
    Optimizer,
    OptimState,
    bfgs_init,
    bfgs_step,
    fire_init,
    fire_step,
    gradient_descent_init,
    gradient_descent_step,
    lbfgs_init,
    lbfgs_step,
)
from torch_sim.optimizers.cell_filters import (
    CellBFGSState,
    CellFilter,
    CellFireState,
    CellGradientDescentState,
    CellLBFGSState,
    CellOptimState,
    CellStrain,
)
from torch_sim.properties.correlations import CorrelationCalculator
from torch_sim.quantities import (
    calc_kinetic_energy,
    calc_kT,
    calc_temperature,
    get_pressure,
    system_wise_max_force,
)
from torch_sim.runners import (
    generate_energy_convergence_fn,
    generate_force_convergence_fn,
    integrate,
    optimize,
    static,
)
from torch_sim.state import (
    SimState,
    concatenate_states,
    detach_state_graph,
    initialize_state,
    require_full_pbc,
)
from torch_sim.trajectory import TorchSimTrajectory


PKG_DIR = os.path.dirname(__file__)
ROOT = os.path.dirname(PKG_DIR)
SCRIPTS_DIR = f"{ROOT}/examples"
TORCH_SIM_CONFIG_DIR = Path.home() / ".torchsim"

__version__ = version("torch-sim-atomistic")

import torch_sim._citations  # noqa: E402
