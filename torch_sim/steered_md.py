"""Fixed-volume Langevin dynamics along a prescribed Hamiltonian path."""

import math
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from torch_sim.integrators.md import MDState
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.models.pair_potential import PairForcesModel
from torch_sim.optimizers.state import OptimState
from torch_sim.recording import Recording
from torch_sim.runners import (
    _check_stateful_resume,
    _determine_initial_step_for_integrate,
    _write_initial_state,
)
from torch_sim.state import SimState, detach_state_graph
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


def _sampling_state(system: SimState, model: ModelInterface) -> SimState:
    """Copy the coordinates, RNG and any MD momenta, dropping optimizer history."""
    cls = SimState if isinstance(system, OptimState) else type(system)
    state = cls.from_state(system).to(
        torch.empty(0, device=model.device).device, model.dtype
    )
    return detach_state_graph(state)


def _require_energy(model: ModelInterface) -> None:
    """Direct pair forces supply placeholder zero energies, even inside sums."""
    if isinstance(model, PairForcesModel) or not model.compute_forces:
        raise ValueError("Sampling requires a potential energy and its forces")
    if isinstance(model, SumModel):
        for child in model._children():  # noqa: SLF001
            _require_energy(child)


class _SamplingModel(ModelInterface):
    """Retain only energy and forces, leaving autograd available inside the model."""

    _compute_forces, _compute_stress = True, False

    def __init__(self, model: ModelInterface) -> None:
        super().__init__()
        _require_energy(model)
        self.model = model
        self.requires_fixed_batch = model.requires_fixed_batch
        self._device = torch.empty(0, device=model.device).device
        self._dtype = model.dtype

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


class _MixedModel(SumModel):
    """Blend two fixed Hamiltonians and retain their current forces for switching."""

    def __init__(
        self, model_a: ModelInterface, model_b: ModelInterface, coupling: torch.Tensor
    ) -> None:
        super().__init__(_SamplingModel(model_a), _SamplingModel(model_b))
        self.coupling = coupling

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Evaluate both endpoints once and expose their difference in eV."""
        first, second = self.models[0](state), self.models[1](state)
        self.difference = second["energy"] - first["energy"]
        self.force_a, self.force_b = first["forces"], second["forces"]
        return {
            "energy": torch.lerp(first["energy"], second["energy"], self.coupling),
            "forces": self.forces_at(state, self.coupling),
        }

    def forces_at(self, state: SimState, coupling: torch.Tensor) -> torch.Tensor:
        """Reweight the next opening kick without reevaluating either endpoint."""
        return torch.lerp(self.force_a, self.force_b, coupling[state.system_idx, None])


def _check_finite(state: MDState, valid: torch.Tensor) -> None:
    """Check the trajectory with one device synchronization."""
    values = (state.energy, state.momenta, state.forces, state.positions)
    if not (valid & torch.stack([value.isfinite().all() for value in values]).all()):
        raise ValueError("Non-finite energy difference or final state during sampling")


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
    trajectory: Recording[MDState] | None = None,
) -> SteeredMDResult:
    """Run a switching protocol or independent fixed-coupling Langevin windows.

    Both models must return total energies and their conservative forces in
    the batch's system order. Supply ``lambdas`` as a shared path [n_steps + 1]
    or one row per system. Each new column switches the potential at fixed
    positions before a full step. Constant rows sample equilibrium windows.

    Temperature is in K, timestep in ps and optional friction ``gamma`` in 1/ps.
    The recording sees ``lambda_`` and ``energy_difference`` (U_b - U_a, eV)
    on each state and closes on exit. The result retains the path and energy
    differences without an autograd graph.
    """
    if gamma is not None and not 0 <= gamma < math.inf:
        raise ValueError("gamma must be nonnegative and finite")
    initial = _sampling_state(system, model_a)
    path = _coupling_grid(initial, lambdas)
    # validate before opening, so invalid input leaves existing files untouched
    dt, thermal = _langevin_units(initial, temperature, timestep)
    with trajectory.open(initial.n_systems) if trajectory else nullcontext() as record:
        if record is not None:
            record.check_resumable()
        first_step = _determine_initial_step_for_integrate(record)
        _check_stateful_resume(trajectory, first_step)
        friction = None if gamma is None else dt.new_tensor(gamma / MetalUnits.time)
        model = _MixedModel(model_a, model_b, path[:, 0])
        state = nvt_langevin_init(initial, model, kT=thermal)
        differences = torch.empty_like(path)
        last = path.shape[1] - 1
        for step in range(last + 1):
            differences[:, step] = model.difference
            if record is not None or step == last:
                # The final state owns its extras independently of the full history.
                state.system_extras["lambda_"] = model.coupling.clone()
                state.system_extras["energy_difference"] = model.difference
            # A quantity may evaluate another geometry and overwrite both force buffers.
            if step < last:
                next_coupling = path[:, step + 1]
                next_forces = model.forces_at(state, next_coupling)
            if step == 0:
                _write_initial_state(record, state)
            elif record is not None:
                record(state, first_step + step - 1, final=step == last)
            if step < last:
                model.coupling, state.forces = next_coupling, next_forces
                state = nvt_langevin_step(state, model, dt=dt, kT=thermal, gamma=friction)
        _check_finite(state, differences.isfinite().all())
        return SteeredMDResult(state, path, differences)
