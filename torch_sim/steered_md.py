"""Fixed-volume Langevin dynamics along a prescribed Hamiltonian path."""

import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from torch_sim.integrators.md import MDState
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.models.interface import ModelInterface
from torch_sim.runners import _determine_initial_step_for_integrate, _write_initial_state
from torch_sim.state import SimState, initialize_state
from torch_sim.trajectory import TrajectoryReporter
from torch_sim.units import MetalUnits


type Schedule = str | Callable[[int, int], float]


def _langevin_units(
    state: SimState, temperature: float, timestep: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ps and K once, using the same operation order as integrate."""
    if not 0 < temperature < math.inf or not 0 < timestep < math.inf:
        raise ValueError("temperature and timestep must be finite and positive")
    dt = state.positions.new_tensor(timestep * MetalUnits.time)
    thermal = state.positions.new_tensor(temperature) * MetalUnits.temperature
    return dt, thermal


class _SamplingModel(ModelInterface):
    """Retain only energy and forces, leaving autograd available inside the model."""

    def __init__(self, model: ModelInterface) -> None:
        super().__init__()
        if not model.compute_forces:
            raise ValueError("Sampling requires a model that computes forces")
        self.model = model
        self._device, self._dtype = (
            torch.empty(0, device=model.device).device,
            model.dtype,
        )
        self._compute_forces, self._compute_stress = True, False

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Drop graphs and unrelated extras after evaluating one endpoint."""
        output = self.model(state)
        return {key: output[key].detach() for key in ("energy", "forces")}


def switching_path(
    n_steps: int,
    schedule: Schedule = "linear",
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return n_steps + 1 increasing coupling values including 0 and 1.

    A callable takes (step, n_steps). The LAMMPS polynomial has four zero
    derivatives at both endpoints. Evaluate in float64 before rounding the
    schedule to the simulation dtype to avoid cancellation near one.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if not dtype.is_floating_point:
        raise TypeError("dtype must be floating point")
    time = torch.linspace(0, 1, n_steps + 1, dtype=torch.float64)
    if callable(schedule):
        values = torch.tensor(
            [schedule(step, n_steps) for step in range(n_steps + 1)], dtype=torch.float64
        )
    elif schedule == "linear":
        values = time
    elif schedule in {"quadratic", "cubic"}:
        values = 1 - (1 - time).pow(2 if schedule == "quadratic" else 3)
    elif schedule == "lammps":
        half = torch.minimum(time, 1 - time)
        ramp = half.pow(5) * (
            126 + half * (-420 + half * (540 + half * (-315 + 70 * half)))
        )
        values = torch.where(time <= 0.5, ramp, 1 - ramp)
    else:
        raise ValueError(f"Unknown lambda schedule {schedule!r}")
    if (
        values.shape != time.shape
        or values[0] != 0
        or values[-1] != 1
        or not (values.diff() >= 0).all()
    ):
        raise ValueError("schedule must increase from 0 to 1")
    return values.to(device=device, dtype=dtype)


class _MixedModel(ModelInterface):
    """Blend two fixed Hamiltonians and retain their current forces for switching."""

    def __init__(
        self, model_a: ModelInterface, model_b: ModelInterface, coupling: torch.Tensor
    ) -> None:
        super().__init__()
        self.model_a, self.model_b = _SamplingModel(model_a), _SamplingModel(model_b)
        self._device, self._dtype = self.model_a.device, self.model_a.dtype
        if self.device != self.model_b.device or self.dtype != self.model_b.dtype:
            raise ValueError("Both models must share device and dtype")
        self._compute_forces, self._compute_stress = True, False
        self.coupling = coupling

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Evaluate both endpoints once and expose their difference in eV."""
        first, second = self.model_a(state), self.model_b(state)
        self.energy_a, self.energy_b = first["energy"], second["energy"]
        self.force_a, self.force_b = first["forces"], second["forces"]
        energy, forces = self.interpolate(state, self.coupling)
        return {"energy": energy, "forces": forces}

    def interpolate(
        self, state: SimState, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reweight existing endpoint outputs without another model evaluation."""
        atom_weight = weight[state.system_idx, None]
        return torch.lerp(self.energy_a, self.energy_b, weight), torch.lerp(
            self.force_a, self.force_b, atom_weight
        )


@dataclass(frozen=True)
class SteeredMDResult:
    """Final state and total energies in eV for each replica, time on the last axis."""

    final_state: MDState
    lambdas: torch.Tensor
    energy_difference: torch.Tensor

    @property
    def work(self) -> torch.Tensor:
        """Total work [n_systems], evaluated at each pre-switch configuration."""
        return (self.energy_difference[:, :-1] * self.lambdas.diff()).sum(-1)


def _coupling_grid(initial: SimState, lambdas: torch.Tensor) -> torch.Tensor:
    """Snapshot the caller's path and validate one row per replica."""
    path = lambdas.detach().to(initial.positions, copy=True)
    if path.ndim == 1:
        path = path.expand(initial.n_systems, -1)
    if path.ndim != 2 or len(path) != initial.n_systems or path.shape[-1] < 2:
        raise ValueError("lambdas must include at least two couplings per system")
    if not ((path >= 0) & (path <= 1)).all():
        raise ValueError("lambdas must lie in [0, 1]")
    return path


def run_steered_md(
    system: SimState,
    model_a: ModelInterface,
    model_b: ModelInterface,
    *,
    lambdas: torch.Tensor,
    temperature: float,
    timestep: float = 0.001,
    gamma: float | None = None,
    trajectory_reporter: TrajectoryReporter | None = None,
) -> SteeredMDResult:
    """Run a switching protocol or independent fixed-coupling Langevin windows.

    Args:
        system: A batch in the order expected by both endpoint models.
        model_a: Fixed potential at lambda zero.
        model_b: Fixed potential at lambda one.
        lambdas: Couplings [n_steps + 1] shared across replicas, or
            [n_systems, n_steps + 1]. Each column after the initial one
            switches the potential at fixed positions before one full MD step.
        temperature: Bath temperature in K.
        timestep: Timestep in ps.
        gamma: Friction in 1/ps. Defaults to the NVT Langevin setting.
        trajectory_reporter: Optional reporter, closed on exit. The state
            exposes lambda_ and energy_difference for property calculators.

    Returns:
        The final state, coupling path and U_b - U_a for each configuration.
        A path with constant rows samples equilibrium at those couplings.
        Endpoint outputs are detached after evaluation. The trajectory is
        intended for sampling and does not retain an autograd graph.
    """
    with (
        trajectory_reporter
        if trajectory_reporter is not None
        else nullcontext() as reporter
    ):
        if gamma is not None and not 0 <= gamma < math.inf:
            raise ValueError("gamma must be nonnegative and finite")
        device = torch.empty(0, device=model_a.device).device
        initial = initialize_state(system, device, model_a.dtype)
        path = _coupling_grid(initial, lambdas)
        first_step = _determine_initial_step_for_integrate(reporter)
        dt, thermal = _langevin_units(initial, temperature, timestep)
        friction = None if gamma is None else dt.new_tensor(gamma / MetalUnits.time)
        model = _MixedModel(model_a, model_b, path[:, 0])
        state = nvt_langevin_init(initial, model, kT=thermal)
        differences = torch.empty_like(path)
        # A constant row expanded along time is an equilibrium window.
        fixed = lambdas.stride(-1) == 0
        for step in range(path.shape[-1]):
            differences[:, step] = model.energy_b - model.energy_a
            state.system_extras["lambda_"] = model.coupling
            state.system_extras["energy_difference"] = differences[:, step]
            final = step == path.shape[-1] - 1
            # Snapshot before reporting. A calculator may call the model on
            # another geometry and overwrite both endpoint output buffers.
            if not final and not fixed:
                energy, forces = model.interpolate(state, path[:, step + 1])
            if step == 0:
                _write_initial_state(reporter, state, model)
            elif reporter is not None:
                reporter.report(state, first_step + step - 1, model, force=final)
            if final:
                break
            if not fixed:
                model.coupling = path[:, step + 1]
                state.energy, state.forces = energy, forces
            state = nvt_langevin_step(state, model, dt=dt, kT=thermal, gamma=friction)
        if not torch.stack(
            [
                value.isfinite().all()
                for value in (
                    differences,
                    state.energy,
                    state.momenta,
                    state.forces,
                    state.positions,
                )
            ]
        ).all():
            raise ValueError(
                "Non-finite energy difference or final state during switching"
            )
        # Avoid keeping the entire time history alive via a final-state view.
        state.system_extras["lambda_"] = model.coupling.clone()
        state.system_extras["energy_difference"] = differences[:, -1].clone()
        return SteeredMDResult(state, path, differences)
