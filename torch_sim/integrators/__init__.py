"""Integrators for molecular dynamics, whose steps cite the papers they implement.

NVE:
    - Velocity Verlet :func:`nve.nve_step`
NVT:
    - Velocity rescaling thermostat :func:`nvt.nvt_vrescale_step`
    - Langevin thermostat with the BAOAB scheme :func:`nvt.nvt_langevin_step`
    - Nosé-Hoover chain thermostat :func:`nvt.nvt_nose_hoover_step`
    - Boxed MD in energy space (BXDE) with a Langevin thermostat
      :func:`bxd.bxd_langevin_step`
NPT:
    - Langevin barostat (isotropic, anisotropic or triclinic cell)
      :func:`npt.npt_langevin_step`
    - Nosé-Hoover barostat (isotropic, anisotropic or triclinic cell)
      :func:`npt.npt_nose_hoover_step`
    - Isotropic C-Rescale barostat :func:`npt.npt_crescale_isotropic_step`
    - Triclinic C-Rescale barostat :func:`npt.npt_crescale_triclinic_step`

Example::

    import torch_sim as ts
    from torch_sim.units import MetalUnits as units

    state = ts.nvt_langevin_init(initial_state, model, kT=300.0 * units.temperature)
    for _ in range(1000):
        state = ts.nvt_langevin_step(
            state, model, dt=1e-3 * units.time, kT=300.0 * units.temperature
        )

"""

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
    momentum_step,
    position_step,
    velocity_verlet_step,
)
from .npt import (
    NPTCRescaleState,
    NPTLangevinState,
    NPTNoseHooverState,
    npt_crescale_init,
    npt_crescale_isotropic_step,
    npt_crescale_triclinic_step,
    npt_langevin_init,
    npt_langevin_step,
    npt_nose_hoover_init,
    npt_nose_hoover_invariant,
    npt_nose_hoover_step,
)
from .nve import NVEState, nve_init, nve_step
from .nvt import (
    NVTNoseHooverState,
    NVTVRescaleState,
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
        - ``npt_langevin``: Langevin barostat, isotropic unless ``cell_dof`` says
                otherwise.
        - ``npt_nose_hoover``: Nosé-Hoover barostat, isotropic unless
                ``cell_dof`` says otherwise.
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
    npt_langevin = "npt_langevin"
    npt_nose_hoover = "npt_nose_hoover"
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
    Integrator.npt_langevin: (npt_langevin_init, npt_langevin_step),
    Integrator.npt_nose_hoover: (npt_nose_hoover_init, npt_nose_hoover_step),
    Integrator.npt_crescale_isotropic: (npt_crescale_init, npt_crescale_isotropic_step),
    Integrator.npt_crescale_triclinic: (
        npt_crescale_init,
        npt_crescale_triclinic_step,
    ),
}
