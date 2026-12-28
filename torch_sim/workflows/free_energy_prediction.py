"""Classical, fixed-volume free energies relative to labeled Einstein sites.

A short argon example. Increase sampling times before making predictions::

    from ase.build import bulk
    import torch_sim as ts
    from torch_sim.models.lennard_jones import LennardJonesModel
    from torch_sim.workflows import free_energy_prediction as free_energy

    model = LennardJonesModel(sigma=3.405, epsilon=0.0104, cutoff=8.5)
    atoms = bulk("Ar", "fcc", a=5.26, cubic=True)
    crystal = ts.initialize_state(atoms, dtype=model.dtype)
    crystal.seed(42)
    omega = free_energy.calc_einstein_frequencies_from_nvt(
        crystal, model, temperature=30, n_equilibration_steps=100, n_steps=200
    )
    result = free_energy.run_switching_from_einstein(
        crystal,
        model,
        temperature=30,
        frequencies=omega,
        n_steps=200,
        n_trajectories=4,
    )
    per_atom = result.free_energy / crystal.n_atoms

Normalize total eV only after estimation. Check convergence in switching
time, replica count, window spacing and sampling time. The crystal must stay
in its solid basin but may drift as a whole. The free energy covers translation
through the full cell with labeled atoms. No indistinguishability or finite-size
corrections are applied.
"""

import math
from dataclasses import dataclass
from functools import partial

import torch

from torch_sim._duecredit import dcite
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.models.einstein import EinsteinModel, thermal_energy
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState, _copies, require_full_pbc
from torch_sim.steered_md import (
    Schedule,
    _check_finite,
    _langevin_units,
    _MixedModel,
    _sampling_state,
    _SamplingModel,
    run_steered_md,
    switching_path,
)


@dcite("10.1103/PhysRevLett.78.2690", "Jarzynski equality")
def calc_free_energy_jarzynski(work: torch.Tensor, temperature: float) -> torch.Tensor:
    """Estimate ΔF in eV from total work, averaging over trajectories on axis 0."""
    thermal = thermal_energy(temperature)
    if (
        work.ndim == 0
        or not work.numel()
        or not work.is_floating_point()
        or not work.isfinite().all()
    ):
        raise ValueError(
            "work must contain finite floating-point values for at least one trajectory"
        )
    # Shift before scaling so large negative absolute work cannot overflow.
    if work.dtype in {torch.float16, torch.bfloat16}:
        work = work.float()  # even a sum of ones can overflow float16
    minimum = work.amin(dim=0)
    log_sum = torch.logsumexp((minimum - work) / thermal, dim=0)
    return minimum - thermal * (log_sum - math.log(len(work)))


def _crystal(system: SimState, model: ModelInterface) -> SimState:
    """Validate the fixed system before constructing independent replicas."""
    if system.n_systems != 1 or system.constraints:
        raise ValueError("Expected one unconstrained crystal")
    require_full_pbc(system, "Einstein crystal free energy")
    return _sampling_state(system, model)


def calc_einstein_frequencies_from_nvt(
    system: SimState,
    model: ModelInterface,
    *,
    temperature: float,
    n_steps: int = 1000,
    n_equilibration_steps: int = 500,
    timestep: float = 0.001,
) -> torch.Tensor:
    """Estimate per-site angular frequencies in inverse internal time units.

    Accumulate the variance of unwrapped positions online after subtracting
    mass-weighted translation in each frame. Discard n_equilibration_steps before
    sampling n_steps at the requested temperature in K and timestep in ps.
    """
    if n_steps < 2 or n_equilibration_steps < 0 or system.n_atoms < 2:
        raise ValueError(
            "Require at least two atoms, n_steps >= 2 and n_equilibration_steps >= 0"
        )
    crystal = _crystal(system, model)
    dt, thermal = _langevin_units(crystal, temperature, timestep)
    target = _SamplingModel(model)
    state = nvt_langevin_init(crystal, target, kT=thermal)
    weights = state.masses / state.masses.sum()
    mean = torch.zeros_like(state.positions)
    variance_sum = torch.zeros_like(mean)
    for count in range(1 - n_equilibration_steps, n_steps + 1):
        state = nvt_langevin_step(state, target, dt=dt, kT=thermal)
        if count > 0:
            relative = state.positions - weights @ state.positions
            delta = relative - mean
            mean += delta / count
            variance_sum += delta * (relative - mean)
    msd = variance_sum.sum(-1) / (n_steps - 1)
    if not (torch.isfinite(msd) & (msd > 0)).all():
        raise ValueError("Every site must have finite, positive displacement variance")
    return (3 * thermal / (state.masses * msd)).sqrt()


def _replicas(
    system: SimState, frequencies: float | torch.Tensor, count: int
) -> tuple[SimState, EinsteinModel]:
    """Repeat one reference and its site frequencies in the same order."""
    if count > 1:
        omega = torch.as_tensor(frequencies, dtype=system.dtype, device=system.device)
        if omega.shape == (system.n_atoms,):
            frequencies = omega.repeat(count)
        elif omega.shape not in {(), (1,)}:
            raise ValueError("frequencies must be scalar or one per site of one crystal")
        system = _copies(system, count)
    # Real crystals drift at no cost, so springs that resist drift never converge.
    return system, EinsteinModel(system, frequencies, free_translation=True)


@dataclass(frozen=True)
class SwitchingResult:
    """Work samples and absolute free energies, all in eV for one crystal."""

    reference_free_energy: torch.Tensor
    forward_work: torch.Tensor
    reverse_work: torch.Tensor | None
    temperature: float

    @property
    def free_energy(self) -> torch.Tensor:
        """Forward Jarzynski estimate."""
        return self.reference_free_energy + calc_free_energy_jarzynski(
            self.forward_work, self.temperature
        )

    @property
    def reverse_free_energy(self) -> torch.Tensor | None:
        """Reverse Jarzynski estimate, assuming equilibration at the target."""
        if self.reverse_work is None:
            return None
        return self.reference_free_energy - calc_free_energy_jarzynski(
            self.reverse_work, self.temperature
        )

    @property
    def adiabatic_free_energy(self) -> torch.Tensor | None:
        """Bidirectional estimate assuming equal dissipation in the two directions."""
        if self.reverse_work is None:
            return None
        work_difference = self.forward_work.mean() - self.reverse_work.mean()
        return self.reference_free_energy + work_difference / 2


@dcite("10.1063/1.448024", "Frenkel-Ladd free energies from an Einstein crystal")
def run_switching_from_einstein(
    system: SimState,
    model: ModelInterface,
    *,
    temperature: float,
    frequencies: float | torch.Tensor,
    n_trajectories: int = 10,
    n_steps: int = 1000,
    timestep: float = 0.001,
    schedule: Schedule = "linear",
    n_equilibration_steps: int | None = None,
) -> SwitchingResult:
    """Switch from the Einstein reference to the target, optionally back again.

    Supply angular frequencies in inverse internal time units for one crystal.
    Draw independent equilibrium positions and velocities at temperature in K.
    The timestep is in ps. With n_equilibration_steps set, equilibrate for that many
    extra target steps before following the exact reversed coupling sequence.
    """
    if n_trajectories < 1 or (
        n_equilibration_steps is not None and n_equilibration_steps < 1
    ):
        raise ValueError(
            "n_trajectories and any requested n_equilibration_steps must be positive"
        )
    crystal = _crystal(system, model)
    path = switching_path(n_steps, schedule, device=model.device, dtype=model.dtype)
    batch, reference = _replicas(crystal, frequencies, n_trajectories)
    switch = partial(run_steered_md, temperature=temperature, timestep=timestep)
    forward = switch(reference.sample(batch, temperature), reference, model, lambdas=path)
    reverse_work = None
    if n_equilibration_steps is not None:
        state = forward.final_state
        dt, thermal = _langevin_units(crystal, temperature, timestep)
        target = _SamplingModel(model)
        for _ in range(n_equilibration_steps):
            state = nvt_langevin_step(state, target, dt=dt, kT=thermal)
        reverse_work = switch(state, reference, model, lambdas=path.flip(0)).work
    return SwitchingResult(
        reference.free_energy(temperature)[0], forward.work, reverse_work, temperature
    )


@dataclass(frozen=True)
class ThermodynamicIntegrationResult:
    """Equilibrium estimates in eV, with one mean derivative per coupling."""

    reference_free_energy: torch.Tensor
    lambdas: torch.Tensor
    mean_energy_difference: torch.Tensor

    @property
    def free_energy(self) -> torch.Tensor:
        """Integrate the equilibrium means over the supplied coupling grid."""
        return self.reference_free_energy + torch.trapezoid(
            self.mean_energy_difference, self.lambdas
        )


@dcite("10.1063/1.448024", "Frenkel-Ladd free energies from an Einstein crystal")
def run_thermodynamic_integration_from_einstein(
    system: SimState,
    model: ModelInterface,
    *,
    temperature: float,
    frequencies: float | torch.Tensor,
    lambdas: torch.Tensor,
    n_steps: int = 1000,
    n_equilibration_steps: int = 500,
    timestep: float = 0.001,
    run_parallel: bool = False,
) -> ThermodynamicIntegrationResult:
    """Integrate equilibrium averages of U_target - U_reference at fixed lambdas.

    Run one crystal per coupling in a single batch if run_parallel, otherwise
    warm-start each window from the previous one. Discard the initial frame
    and n_equilibration_steps in each window before averaging n_steps. Temperature is
    in K, timestep in ps and frequencies in inverse internal time units.
    """
    crystal = _crystal(system, model)
    grid = lambdas.detach().to(crystal.positions, copy=True)
    if (
        grid.ndim != 1
        or grid.numel() < 2
        or grid[0] != 0
        or grid[-1] != 1
        or not (grid.diff() > 0).all()
    ):
        raise ValueError("lambdas must strictly increase from 0 to 1")
    if n_steps < 1 or n_equilibration_steps < 0:
        raise ValueError("Require n_steps >= 1 and n_equilibration_steps >= 0")
    count = len(grid) if run_parallel else 1
    batch, reference = _replicas(crystal, frequencies, count)
    dt, thermal = _langevin_units(crystal, temperature, timestep)
    state = reference.sample(batch, temperature)
    # Fixed windows only need the production samples for the mean. Reuse this
    # storage across serial windows and never expand the grid along time.
    samples = grid.new_empty(count, n_steps)
    means = []
    mixed = _MixedModel(reference, model, grid[:count])
    for window in grid.split(count):
        mixed.coupling = window
        state = nvt_langevin_init(state, mixed, kT=thermal)
        warmup = mixed.difference.isfinite()
        for step in range(-n_equilibration_steps, n_steps):
            state = nvt_langevin_step(state, mixed, dt=dt, kT=thermal)
            if step < 0:
                warmup &= mixed.difference.isfinite()
            else:
                samples[:, step] = mixed.difference
        _check_finite(state, warmup.all() & samples.isfinite().all())
        means.append(samples.mean(-1))
    return ThermodynamicIntegrationResult(
        reference.free_energy(temperature)[0], grid, torch.cat(means)
    )
