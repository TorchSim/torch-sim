"""Integrators for molecular dynamics simulations.

This module provides a collection of integrators for molecular dynamics simulations,
supporting NVE (microcanonical), NVT (canonical), and NPT (isothermal-isobaric) ensembles.
Each integrator handles batched simulations efficiently using PyTorch tensors and
supports periodic boundary conditions.

NVE:
    - Velocity Verlet integrator for constant energy simulations :func:`nve.nve_step`
NVT:
    - Velocity Rescaling thermostat integrator
        :func:`nvt.nvt_vrescale_step` [1]
    - Langevin thermostat integrator :func:`nvt.nvt_langevin_step`
        using BAOAB scheme [2]
    - Nosé-Hoover thermostat integrator :func:`nvt.nvt_nose_hoover_step` from [3]
    - Langevin thermostat with boxed MD in energy space (BXDE)
        :func:`bxd.bxd_langevin_step` from [11]
NPT:
    - Isotropic Langevin barostat :func:`npt.npt_langevin_isotropic_step` [4, 5]
    - Anisotropic Langevin barostat (independent cell lengths)
        :func:`npt.npt_langevin_anisotropic_step` [4, 5]
    - Isotropic Nosé-Hoover barostat :func:`npt.npt_nose_hoover_isotropic_step` from [10]
    - Triclinic Nosé-Hoover barostat (cell lengths and angles)
        :func:`npt.npt_nose_hoover_triclinic_step` from [3, 12]
    - Isotropic C-Rescale barostat :func:`npt.npt_crescale_isotropic_step`
        from [6, 8, 9]
    - Triclinic C-Rescale barostat (cell lengths and angles)
        :func:`npt.npt_crescale_triclinic_step` from [7, 8, 9]

References:
    [1] Bussi G, Donadio D, Parrinello M. "Canonical sampling through velocity rescaling."
        The Journal of chemical physics, 126(1), 014101 (2007).

    [2] Leimkuhler B, Matthews C.2016 Efficient molecular dynamics using geodesic
        integration and solvent-solute splitting. Proc. R. Soc. A 472: 20160138

    [3] Martyna, G. J., Tuckerman, M. E., Tobias, D. J., & Klein, M. L. (1996).
        Explicit reversible integrators for extended systems dynamics.
        Molecular Physics, 87(5), 1117-1157.

    [4] Grønbech-Jensen, N., & Farago, O. (2014).
        Constant pressure and temperature discrete-time Langevin molecular dynamics.
        The Journal of chemical physics, 141(19).

    [5] LAMMPS: https://docs.lammps.org/fix_press_langevin.html

    [6] Bernetti, Mattia, and Giovanni Bussi.
        "Pressure control using stochastic cell rescaling."
        The Journal of Chemical Physics 153.11 (2020).

    [7] Del Tatto, Vittorio, et al. "Molecular dynamics of solids at
        constant pressure and stress using anisotropic stochastic cell rescaling."
        Applied Sciences 12.3 (2022): 1139.

    [8] Bussi Anisotropic C-Rescale SimpleMD implementation:
        https://github.com/bussilab/crescale/blob/master/simplemd_anisotropic/simplemd.cpp

    [9] Supplementary Information for [6].

    [10]Tuckerman, Mark E., et al. "A Liouville-operator derived measure-preserving
        integrator for molecular dynamics simulations in the isothermal-isobaric
        ensemble." Journal of Physics A: Mathematical and General 39.19 (2006): 5629-5651.

    [11]Shannon, Robin J., et al. "Adaptively accelerating reactive molecular dynamics
        using boxed molecular dynamics in energy space." J. Chem. Theory Comput.
        14.9 (2018): 4541-4552. https://doi.org/10.1021/acs.jctc.8b00515

    [12] Martyna, G. J., Tobias, D. J., & Klein, M. L. (1994).
        Constant pressure molecular dynamics algorithms.
        The Journal of Chemical Physics, 101(5), 4177-4189.


Example::

    import torch_sim as ts
    from torch_sim.units import MetalUnits as units

    state = ts.nvt_langevin_init(initial_state, model, kT=300.0 * units.temperature)
    for _ in range(1000):
        state = ts.nvt_langevin_step(
            state, model, dt=1e-3 * units.time, kT=300.0 * units.temperature
        )

"""

# ruff: noqa: F401
from collections.abc import Callable
from enum import StrEnum
from typing import Any, Final

from .bxd import BoxedMDState, bxd_langevin_init, bxd_langevin_step
from .md import (
    InversePressureArg,
    InverseTimeArg,
    MDState,
    PressureArg,
    TimeArg,
    initialize_momenta,
    momentum_step,
    position_step,
    velocity_verlet_step,
)
from .npt import (
    NPTLangevinAnisotropicState,
    NPTLangevinIsotropicState,
    NPTNoseHooverIsotropicState,
    NPTNoseHooverTriclinicState,
    npt_crescale_init,
    npt_crescale_isotropic_step,
    npt_crescale_triclinic_step,
    npt_langevin_anisotropic_init,
    npt_langevin_anisotropic_step,
    npt_langevin_isotropic_init,
    npt_langevin_isotropic_step,
    npt_nose_hoover_isotropic_init,
    npt_nose_hoover_isotropic_invariant,
    npt_nose_hoover_isotropic_step,
    npt_nose_hoover_triclinic_init,
    npt_nose_hoover_triclinic_invariant,
    npt_nose_hoover_triclinic_step,
)
from .nve import NVEState, nve_init, nve_step
from .nvt import (
    NVTNoseHooverState,
    nvt_langevin_init,
    nvt_langevin_step,
    nvt_nose_hoover_init,
    nvt_nose_hoover_invariant,
    nvt_nose_hoover_step,
    nvt_vrescale_init,
    nvt_vrescale_step,
)


class Integrator(StrEnum):
    """Enumeration of available molecular dynamics (MD) integrators.

    Keys of :data:`INTEGRATOR_REGISTRY`, which maps them to init and step functions:

        - ``nve``: Constant energy (microcanonical) ensemble.
        - ``nvt_vrescale``: Velocity rescaling thermostat for constant temperature.
        - ``nvt_langevin``: Langevin thermostat for constant temperature.
        - ``nvt_nose_hoover``: Nosé-Hoover thermostat for constant temperature.
        - ``bxd_langevin``: Langevin thermostat under a rising lower bound on
            the potential energy (boxed MD in energy space).
        - ``npt_langevin_isotropic``: Isotropic Langevin barostat
            (uniform volume scaling).
        - ``npt_langevin_anisotropic``: Anisotropic Langevin barostat
                (independent cell lengths).
        - ``npt_nose_hoover_isotropic``: Isotropic Nosé-Hoover barostat
                (uniform volume scaling).
        - ``npt_nose_hoover_triclinic``: Triclinic Nosé-Hoover barostat
                (full cell flexibility, lengths and angles).
        - ``npt_crescale_isotropic``: Isotropic C-Rescale barostat
                (uniform volume scaling, fixed cell shape).
        - ``npt_crescale_triclinic``: Triclinic C-Rescale barostat
                (full cell flexibility, lengths and angles).
    """

    nve = "nve"
    nvt_vrescale = "nvt_vrescale"
    nvt_langevin = "nvt_langevin"
    nvt_nose_hoover = "nvt_nose_hoover"
    bxd_langevin = "bxd_langevin"
    npt_langevin_anisotropic = "npt_langevin_anisotropic"
    npt_langevin_isotropic = "npt_langevin_isotropic"
    npt_nose_hoover_isotropic = "npt_nose_hoover_isotropic"
    npt_nose_hoover_triclinic = "npt_nose_hoover_triclinic"
    npt_crescale_isotropic = "npt_crescale_isotropic"
    npt_crescale_triclinic = "npt_crescale_triclinic"


#: Maps each :class:`Integrator` to its ``(init_fn, step_fn)`` pair::
#:
#:     init_fn, step_fn = INTEGRATOR_REGISTRY[Integrator.nvt_langevin]
INTEGRATOR_REGISTRY: Final[
    dict[Integrator, tuple[Callable[..., Any], Callable[..., Any]]]
] = {
    Integrator.nve: (nve_init, nve_step),
    Integrator.nvt_vrescale: (nvt_vrescale_init, nvt_vrescale_step),
    Integrator.nvt_langevin: (nvt_langevin_init, nvt_langevin_step),
    Integrator.nvt_nose_hoover: (nvt_nose_hoover_init, nvt_nose_hoover_step),
    Integrator.bxd_langevin: (bxd_langevin_init, bxd_langevin_step),
    Integrator.npt_langevin_anisotropic: (
        npt_langevin_anisotropic_init,
        npt_langevin_anisotropic_step,
    ),
    Integrator.npt_langevin_isotropic: (
        npt_langevin_isotropic_init,
        npt_langevin_isotropic_step,
    ),
    Integrator.npt_nose_hoover_isotropic: (
        npt_nose_hoover_isotropic_init,
        npt_nose_hoover_isotropic_step,
    ),
    Integrator.npt_nose_hoover_triclinic: (
        npt_nose_hoover_triclinic_init,
        npt_nose_hoover_triclinic_step,
    ),
    Integrator.npt_crescale_isotropic: (npt_crescale_init, npt_crescale_isotropic_step),
    Integrator.npt_crescale_triclinic: (
        npt_crescale_init,
        npt_crescale_triclinic_step,
    ),
}
