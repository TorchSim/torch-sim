"""Loxodynamics: skewness-guided enhanced sampling in a learned latent space.

Loxodynamics (10.1038/s41467-026-69586-8) explores reactions without a
predefined product or reaction coordinate. After each MD segment it retrains a
:class:`~torch_sim.enhanced_sampling.skewencoder.Skewencoder` (warm-started) on
the descriptors sampled so far, reads the skewness of the latent over the last
segment to find the side of the basin with the low-barrier exit, and runs the
next segment under a half-harmonic wall in latent space that pushes the system
that way. This implementation covers the iterative biasing loop for a single
system. A run can stop at segment boundaries or resume from a checkpoint.
"""

from __future__ import annotations

import math
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import torch

import torch_sim as ts
from torch_sim.enhanced_sampling.descriptors import Descriptor
from torch_sim.enhanced_sampling.metadynamics import _BiasModel
from torch_sim.enhanced_sampling.skewencoder import (
    MIN_SKEWNESS_SAMPLES,
    Skewencoder,
    SkewencoderConfig,
    SkewencoderTrainingReport,
)
from torch_sim.integrators.md import MDState, _detach_md_state
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.runners import (
    _configure_reporter,
    _determine_initial_step_for_integrate,
    _unit_kwargs,
    _write_initial_state,
)
from torch_sim.trajectory import TrajectoryReporter
from torch_sim.typing import SystemExtras
from torch_sim.units import UnitSystem


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_sim.state import SimState
    from torch_sim.typing import StateLike


class LoxodynamicsWallModel(_BiasModel):
    """Half-harmonic wall on the latent collective variable.

    Given the scaled latent ``s`` and the skewness sign (positive at zero),
    the energy is ``kappa * relu(sigma + offset - sign * (s - mu))^2``.
    This places the PLUMED-style wall one standard deviation plus ``offset``
    toward the skewed tail. The force stays bounded as ``sigma`` approaches
    zero. The state exposes the wall energy under ``energy_label`` and the
    latent under ``loxodynamics_cv``.

    Args:
        skewencoder: Trained Skewencoder.
        descriptor: Maps positions [n_atoms, 3] to descriptors [input_dim].
        mu: Mean of the local latent.
        sigma: Standard deviation of the local latent.
        skewness: Skewness of the local latent, whose sign orients the wall.
        kappa: Force constant in eV.
        offset: Distance of the wall beyond ``mu + sign * sigma``, in latent
            units.
        device: Device reported to SumModel, which requires it to equal the
            other models' (``cpu`` and ``cpu:0`` differ). Defaults to the
            encoder's.
        dtype: Dtype reported to SumModel. Defaults to the encoder's.
        energy_label: Extra output key that also carries the wall energy.
            Defaults to "loxodynamics_wall_energy".
    """

    _default_label = SystemExtras.LOXODYNAMICS_WALL_ENERGY.value

    def __init__(
        self,
        skewencoder: Skewencoder,
        descriptor: Callable[[torch.Tensor], torch.Tensor],
        *,
        mu: float,
        sigma: float,
        skewness: float,
        kappa: float,
        offset: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        energy_label: str = _default_label,
    ) -> None:
        """Build the wall from a trained encoder and latent statistics."""
        param = next(skewencoder.parameters())
        super().__init__(energy_label, device or param.device, dtype or param.dtype)
        if (
            not all(map(math.isfinite, (mu, sigma, skewness, kappa, offset)))
            or sigma < 0
            or kappa <= 0
        ):
            raise ValueError(
                "Wall parameters must be finite with sigma >= 0 and kappa > 0"
            )
        if (
            self._dtype != param.dtype
            or torch.empty(0, device=self._device).device != param.device
        ):
            raise ValueError("Wall device and dtype must match the encoder")
        self._encoder_device = param.device
        self.skewencoder = skewencoder
        self.descriptor = descriptor
        self.mu = mu
        self.sigma = sigma
        self.sign = 1.0 if skewness >= 0 else -1.0
        self.kappa = kappa
        self.offset = offset

    @ModelInterface.dtype.getter
    def dtype(self) -> torch.dtype:
        """Track the encoder when the wall changes precision."""
        return self.skewencoder.mean.dtype

    @ModelInterface.device.getter
    def device(self) -> torch.device:
        """Preserve the caller's device alias until the encoder moves."""
        current = self.skewencoder.mean.device
        return self._device if current == self._encoder_device else current

    def depth(self, latent: torch.Tensor) -> torch.Tensor:
        """Signed penetration of the half-harmonic wall."""
        return self.sigma + self.offset - self.sign * (latent - self.mu)

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return the wall energy [1], forces [n_atoms, 3] and latent CV [1]."""
        if state.n_systems != 1:
            raise ValueError(f"needs a single system, got {state.n_systems}")
        with torch.enable_grad():
            positions = state.positions.detach().requires_grad_()
            latent = self.skewencoder(self.descriptor(positions).unsqueeze(0))
            latent = latent.reshape(1)
            energy = self.kappa * self.depth(latent).relu().square()
            (grad,) = torch.autograd.grad(energy.sum(), positions)
        energy, latent = energy.detach(), latent.detach()
        return {
            "energy": energy,
            "forces": -grad,
            self.energy_label: energy,
            SystemExtras.LOXODYNAMICS_CV.value: latent,
        }


@dataclass(frozen=True)
class _Protocol:
    """Fixed settings for the lifetime of a trajectory, in user units."""

    initial_unbiased_steps: int
    segment_steps: int
    sample_stride: int
    global_buffer_capacity: int
    timestep: float
    temperature: float
    gamma: float | None
    kappa: float
    wall_offset: float

    def validate(self, n_steps: int) -> None:
        """Check the budgets of segments that will be used to fit a wall."""
        for key in (
            "initial_unbiased_steps",
            "segment_steps",
            "sample_stride",
            "global_buffer_capacity",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        n_initial = self.initial_unbiased_steps
        if n_steps < n_initial:
            raise ValueError(
                f"{n_steps=} is shorter than the unbiased segment ({n_initial})"
            )
        if n_steps == n_initial:
            return  # No wall to train.
        if self.global_buffer_capacity < MIN_SKEWNESS_SAMPLES:
            raise ValueError(f"Buffer must hold at least {MIN_SKEWNESS_SAMPLES} samples")
        shortest = n_initial
        if n_steps > n_initial + self.segment_steps:
            shortest = min(shortest, self.segment_steps)
        n_samples = shortest // self.sample_stride
        if n_samples < MIN_SKEWNESS_SAMPLES:
            raise ValueError(
                f"a segment yields only {n_samples} samples (steps // sample_stride) but "
                f"needs {MIN_SKEWNESS_SAMPLES} to define a skewness"
            )

    def wall(
        self,
        encoder: Skewencoder,
        descriptor: Callable[[torch.Tensor], torch.Tensor],
        stats: SkewencoderTrainingReport,
        device: torch.device | None = None,
    ) -> LoxodynamicsWallModel:
        """Build the same wall for dynamics, resumption and replay."""
        return LoxodynamicsWallModel(
            encoder,
            descriptor,
            mu=stats.local_mean,
            sigma=stats.local_std,
            skewness=stats.local_skewness,
            kappa=self.kappa,
            offset=self.wall_offset,
            device=device,
        )


def _restore_encoder(
    config: SkewencoderConfig, weights: dict[str, torch.Tensor]
) -> Skewencoder:
    """Rebuild from owned weights without drawing random numbers or moving data."""
    with torch.device("meta"):
        encoder = Skewencoder(config)
    encoder.load_state_dict(weights, assign=True)
    return encoder


@dataclass
class LoxodynamicsResult:
    """Outcome of :func:`run_loxodynamics` and starting point for continuation.

    Attributes:
        final_state: State after the last step.
        iterations: One training report per wall, including the local latent statistics.
        global_descriptors: Retained descriptor samples [n_samples, input_dim].
        skewencoder: The encoder after its last training, or its untrained
            initialization if the run ended with the unbiased segment.
        step: Total number of completed MD steps across all calls.
        wall_states: Encoder parameters and scalings per wall when requested.
        local_descriptors: The latest segment's samples, including any evicted
            from the global buffer.
        local_positions: Sampled positions used by the wall stability check.
        shuffle_rng_state: Minibatch generator state for the next fit.
    """

    final_state: MDState
    iterations: list[SkewencoderTrainingReport]
    global_descriptors: torch.Tensor
    skewencoder: Skewencoder
    step: int
    wall_states: list[dict[str, torch.Tensor]] | None = field(repr=False)
    _protocol: _Protocol = field(repr=False)
    shuffle_rng_state: torch.Tensor = field(repr=False)
    local_descriptors: torch.Tensor = field(repr=False)
    local_positions: torch.Tensor = field(repr=False)

    def wall(
        self, index: int, descriptor: Callable[[torch.Tensor], torch.Tensor]
    ) -> LoxodynamicsWallModel:
        """Rebuild the wall at zero-based `iterations[index]` for CV or force replay."""
        if self.wall_states is None:
            raise ValueError("Replaying a wall requires save_walls=True")
        encoder = _restore_encoder(
            self.skewencoder.config, deepcopy(self.wall_states[index])
        )
        return self._protocol.wall(encoder, descriptor, self.iterations[index])

    def state_dict(self) -> dict[str, Any]:
        """Snapshot tensors and primitive values for `torch.save`.

        Save the base model separately if it has history. Custom constraints
        cannot be encoded as tensors, so constrained runs resume in memory only.
        """
        state = self.final_state
        if state.constraints:
            raise ValueError("Serializing a constrained trajectory is unsupported")
        attrs = state.attributes
        attrs["_rng"] = state.rng.get_state()
        # AtomExtras and SystemExtras are enums, which weights-only loading rejects.
        for key in ("_atom_extras", "_system_extras"):
            attrs[key] = {str(name): val for name, val in attrs[key].items()}
        return deepcopy(
            {
                "step": self.step,
                "final_state": attrs,
                "global_descriptors": self.global_descriptors,
                "local_descriptors": self.local_descriptors,
                "local_positions": self.local_positions,
                "shuffle_rng_state": self.shuffle_rng_state,
                "wall_states": self.wall_states,
                "_protocol": asdict(self._protocol),
                "iterations": [asdict(report) for report in self.iterations],
                "config": asdict(self.skewencoder.config),
                "skewencoder": self.skewencoder.state_dict(),
            }
        )

    @classmethod
    def from_state_dict(cls, checkpoint: dict[str, Any]) -> LoxodynamicsResult:
        """Restore a checkpoint from `torch.load(path, weights_only=True)`."""
        data = deepcopy(checkpoint)
        attrs = data["final_state"]
        attrs["_rng"] = torch.Generator(device=attrs["positions"].device).set_state(
            attrs["_rng"]
        )
        data["final_state"] = MDState(**attrs)
        data["_protocol"] = _Protocol(**data["_protocol"])
        data["iterations"] = [
            SkewencoderTrainingReport(**report) for report in data["iterations"]
        ]
        data["skewencoder"] = _restore_encoder(
            SkewencoderConfig(**data.pop("config")), data["skewencoder"]
        )
        result = cls(**data)
        settings = result._protocol
        settings.validate(result.step)
        n_walls = len(result.iterations)
        end = settings.initial_unbiased_steps + n_walls * settings.segment_steps
        start = end - settings.segment_steps if n_walls else 0
        count = (result.step - start) // settings.sample_stride
        if (
            not start < result.step <= end
            or len(result.local_descriptors) != count
            or len(result.local_positions) != count
            or (result.wall_states is not None and len(result.wall_states) != n_walls)
        ):
            raise ValueError("Inconsistent checkpoint step, samples or wall count")
        return result

    def resume(
        self,
        model: ModelInterface,
        descriptor: Callable[[torch.Tensor], torch.Tensor],
        *,
        n_steps: int,
        on_segment: Callable[[LoxodynamicsResult], bool | None] | None = None,
        trajectory_reporter: TrajectoryReporter | dict | None = None,
    ) -> LoxodynamicsResult:
        """Run `n_steps` additional steps without changing this checkpoint.

        Supply the same descriptor and base model, including any model history.
        The stored energy and forces seed the first half-kick without another
        model call. The original segment boundaries and sampling cadence apply.
        A reporter dict defaults to append mode when resuming.
        """
        return _run(
            self,
            model,
            descriptor,
            self._protocol,
            n_steps,
            self.skewencoder.config,
            on_segment,
            trajectory_reporter,
            save_walls=self.wall_states is not None,
        )


def _seeded_skewencoder(
    config: SkewencoderConfig,
    rng: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Skewencoder, torch.Generator]:
    """Build an encoder and a shuffling generator from one seed drawn from rng."""
    seed = int(torch.randint(2**62, (1,), generator=rng, device=rng.device))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        skewencoder = Skewencoder(config)
    shuffle_rng = torch.Generator(device=device).manual_seed(seed)
    return skewencoder.to(device, dtype), shuffle_rng


def _sample_buffer(previous: torch.Tensor, count: int) -> torch.Tensor:
    """Reserve one contiguous segment, keeping samples from a mid-segment split."""
    values = previous.new_empty((count, *previous.shape[1:]))
    values[: len(previous)] = previous
    return values


def _init_langevin(
    system: StateLike | LoxodynamicsResult,
    model: ModelInterface,
    protocol: _Protocol,
) -> tuple[MDState, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Convert units once, preserving both the cached forces and RNG on resume."""
    timestep, temperature, gamma = protocol.timestep, protocol.temperature, protocol.gamma
    kappa = protocol.kappa
    if not 0 < kappa < math.inf:
        raise ValueError(f"{kappa=} must be positive and finite")
    if not math.isfinite(protocol.wall_offset):
        raise ValueError("wall_offset must be finite")
    if not 0 < timestep < math.inf or not 0 <= temperature < math.inf:
        raise ValueError("Require finite timestep > 0 and temperature >= 0")
    if gamma is not None and not 0 <= gamma < math.inf:
        raise ValueError("gamma must be non-negative and finite")
    initial = (
        system.final_state
        if isinstance(system, LoxodynamicsResult)
        else ts.initialize_state(system, model.device, model.dtype)
    )
    if initial.n_systems != 1:
        raise ValueError(f"needs a single system, got {initial.n_systems}")
    friction = None
    if gamma is not None:
        friction = (
            initial.positions.new_tensor(gamma) * _unit_kwargs(nvt_langevin_step)["gamma"]
        )
    dt = initial.positions.new_tensor(timestep) * UnitSystem.metal.time
    thermal = initial.positions.new_tensor(temperature) * UnitSystem.metal.temperature
    if isinstance(system, LoxodynamicsResult):
        if (
            initial.dtype != model.dtype
            or initial.device != torch.empty(0, device=model.device).device
        ):
            raise ValueError("Checkpoint and model must share device and dtype")
        state = system.final_state
    else:
        state = nvt_langevin_init(initial, model, kT=thermal)
        _detach_md_state(state)
        for key in (SystemExtras.LOXODYNAMICS_WALL_ENERGY, SystemExtras.LOXODYNAMICS_CV):
            state.system_extras[key.value] = torch.full_like(state.energy, torch.nan)
    return state, dt, thermal, friction


def _check_stiffness(
    wall: LoxodynamicsWallModel,
    positions: torch.Tensor,
    masses: torch.Tensor,
    dt: torch.Tensor,
) -> None:
    """Raise if the wall is too stiff for the timestep where it acts on ``positions``.

    Where the wall acts (depth >= 0), its Hessian is ``2 kappa g g^T`` plus a term
    proportional to the depth, where ``g`` is the gradient of the latent with
    respect to the positions. The first term's mass-weighted frequency,
    ``omega = sqrt(2 kappa sum_i |g_i|^2 / m_i)``, estimates the wall's, and
    Verlet-type splittings such as BAOAB are unstable for ``omega * dt >= 2``.
    The largest estimate over the frames [n_frames, n_atoms, 3] is checked, so a
    wall that the current state is already past still counts where it acts.
    """
    # Bound temporary image and gradient tensors even for long segments.
    maximum = dt.new_zeros(())
    for chunk in positions.split(32):
        with torch.enable_grad():
            frames = chunk.detach().requires_grad_()
            descriptors = (
                wall.descriptor(frames)
                if isinstance(wall.descriptor, Descriptor)
                else torch.stack([wall.descriptor(frame) for frame in frames])
            )
            latent = wall.skewencoder(descriptors).flatten()
            (grad,) = torch.autograd.grad(latent.sum(), frames)
        depth = wall.depth(latent.detach())
        omega_sq = 2 * wall.kappa * (grad.square().sum(dim=-1) / masses).sum(dim=-1)
        active = torch.where(depth < 0, 0, omega_sq)
        maximum = torch.maximum(
            maximum, active.masked_fill(~depth.isfinite(), torch.nan).max()
        )
    omega_dt = (maximum.sqrt() * dt).item()
    if not math.isfinite(omega_dt):
        raise ValueError("Non-finite collective variable or wall gradient")
    if not omega_dt < 2:
        raise ValueError(
            f"the new wall's frequency times the timestep is {omega_dt:.3g} >= 2, "
            "beyond the integrator's stability limit. Lengthen the training "
            "segments, lower kappa or shorten the timestep."
        )


def run_loxodynamics(
    system: StateLike,
    model: ModelInterface,
    descriptor: Callable[[torch.Tensor], torch.Tensor],
    *,
    n_steps: int,
    segment_steps: int,
    timestep: float,
    temperature: float,
    kappa: float,
    wall_offset: float = 1.0,
    initial_unbiased_steps: int | None = None,
    sample_stride: int = 1,
    global_buffer_capacity: int = 50_000,
    gamma: float | None = None,
    skewencoder_config: SkewencoderConfig | None = None,
    trajectory_reporter: TrajectoryReporter | dict | None = None,
    on_segment: Callable[[LoxodynamicsResult], bool | None] | None = None,
    save_walls: bool = False,
) -> LoxodynamicsResult:
    """Run Loxodynamics Langevin dynamics on a single system.

    An unbiased segment comes first. Between segments the Skewencoder trains
    on the retained descriptors and places a new :class:`LoxodynamicsWallModel`.
    As in :func:`torch_sim.integrate`, setting ``state.rng`` makes the run
    reproducible. Training draws its seed from a copy of that generator after
    the unbiased segment. MD steps do not retain an autograd graph.

    Args:
        system: Initial single system in any form ``ts.integrate`` accepts. A
            state is copied, not modified; one without momenta gets
            Maxwell-Boltzmann momenta at ``temperature``.
        model: Energy and force model. The Skewencoder follows its device and
            dtype.
        descriptor: Maps positions [n_atoms, 3] to descriptors [input_dim],
            for example a pair-distance descriptor.
        n_steps: Total number of MD steps.
        segment_steps: Steps per biased segment.
        timestep: Timestep in ps.
        temperature: Temperature in K.
        kappa: Wall force constant in eV. The wall stiffens as the sampled
            descriptor range shrinks. Each new wall is checked against the
            timestep on sampled frames and the segment's final configuration.
        wall_offset: Wall distance beyond one local standard deviation, in
            units of the latent scaled to [-1, 1]. The reference uses 1.
        initial_unbiased_steps: Steps of the first, unbiased segment. Defaults
            to ``segment_steps``.
        sample_stride: Record descriptors every this many steps. Every segment
            used to train a wall must yield at least three samples.
        global_buffer_capacity: Newest descriptor samples kept for training.
        gamma: Langevin friction in 1/ps. Defaults to the integrator's
            ``1/(100 dt)``.
        skewencoder_config: Skewencoder settings. Defaults to the reference
            architecture for the descriptor's size.
        trajectory_reporter: Reporter or configuration dict, closed on exit.
            Records step zero, its cadence and the last step. Calculators get
            the unbiased model. State energy and forces include the wall.
            ``loxodynamics_wall_energy`` and ``loxodynamics_cv`` are NaN
            until the first biased step.
        on_segment: Called with an independent result at each complete segment
            before training the next wall. Return True to stop, or save
            `result.state_dict()` and continue. A partial last segment can be
            continued via :meth:`LoxodynamicsResult.resume`.
        save_walls: Keep one encoder snapshot per wall for later replay with
            :meth:`LoxodynamicsResult.wall`.

    Returns:
        The final state, per-wall records, retained descriptors and encoder.
    """
    protocol = _Protocol(
        initial_unbiased_steps=(
            segment_steps if initial_unbiased_steps is None else initial_unbiased_steps
        ),
        segment_steps=segment_steps,
        sample_stride=sample_stride,
        global_buffer_capacity=global_buffer_capacity,
        temperature=temperature,
        timestep=timestep,
        gamma=gamma,
        kappa=kappa,
        wall_offset=wall_offset,
    )
    return _run(
        system,
        model,
        descriptor,
        protocol,
        n_steps,
        skewencoder_config,
        on_segment,
        trajectory_reporter,
        save_walls=save_walls,
    )


def _run(  # noqa: C901, PLR0915
    system: StateLike | LoxodynamicsResult,
    model: ModelInterface,
    descriptor: Callable[[torch.Tensor], torch.Tensor],
    protocol: _Protocol,
    n_steps: int,
    config: SkewencoderConfig | None,
    on_segment: Callable[[LoxodynamicsResult], bool | None] | None,
    trajectory_reporter: TrajectoryReporter | dict | None,
    *,
    save_walls: bool,
) -> LoxodynamicsResult:
    """Advance a fresh trajectory or a private copy of a previous result."""
    with ExitStack() as stack:
        reporter = (
            stack.enter_context(trajectory_reporter)
            if isinstance(trajectory_reporter, TrajectoryReporter)
            else None
        )
        if type(n_steps) is not int or n_steps < 1:
            raise ValueError("n_steps must be a positive integer")
        previous = deepcopy(system) if isinstance(system, LoxodynamicsResult) else None
        step = previous.step if previous else 0
        target = step + n_steps
        n_initial, stride = protocol.initial_unbiased_steps, protocol.sample_stride
        capacity = protocol.global_buffer_capacity
        protocol.validate(target)
        state, dt, thermal, friction = _init_langevin(previous or system, model, protocol)
        if state.atom_extras.keys() & {"energies", "stresses"} and target > n_initial:
            raise ValueError(
                "Disable per-atom energies and stresses for a collective wall"
            )
        sample = descriptor(state.positions).detach()
        if sample.ndim != 1 or not sample.numel():
            raise ValueError("descriptor must return a non-empty vector")
        if sample.device != state.device or sample.dtype != state.dtype:
            raise ValueError("Descriptor and state must share device and dtype")
        n_desc = sample.numel()
        config = config or SkewencoderConfig(input_dim=n_desc)
        if config.input_dim != n_desc:
            raise ValueError(
                f"skewencoder_config.input_dim={config.input_dim} != {n_desc} descriptors"
            )
        if isinstance(trajectory_reporter, dict):
            if previous is not None:
                trajectory_reporter = trajectory_reporter | {
                    "trajectory_kwargs": {
                        "mode": "a",
                        **(trajectory_reporter.get("trajectory_kwargs") or {}),
                    }
                }
            reporter = stack.enter_context(
                _configure_reporter(
                    trajectory_reporter,
                    properties=["kinetic_energy", "potential_energy", "temperature"],
                )
            )
        first_step = _determine_initial_step_for_integrate(reporter)
        if previous is None:
            if reporter is not None and any(
                step is not None for step in reporter.last_written_steps
            ):
                raise ValueError("Nonempty trajectory. Use result.resume() to append.")
            _write_initial_state(reporter, state, model)
        elif reporter is not None:
            if first_step > step + 1:
                raise ValueError("Trajectory extends beyond the checkpoint")
            if first_step <= step:
                reporter.report(state, step, model, force=True)

        iterations = previous.iterations if previous else []
        history = previous.wall_states if previous else ([] if save_walls else None)
        samples = (
            previous.global_descriptors if previous else sample.new_empty((0, n_desc))
        )
        local = previous.local_descriptors if previous else samples
        positions = (
            previous.local_positions
            if previous
            else state.positions.new_empty((0, *state.positions.shape))
        )
        encoder = previous.skewencoder if previous else None
        wall = None
        biased_model = model
        if previous is not None:
            shuffle_rng = torch.Generator(device=state.device).set_state(
                previous.shuffle_rng_state
            )
            if iterations:
                wall = protocol.wall(
                    previous.skewencoder, descriptor, iterations[-1], model.device
                )
                biased_model = SumModel(model, wall)

        while True:
            # At a checkpoint exactly on a boundary no MD is due before fitting.
            end = n_initial + len(iterations) * protocol.segment_steps
            start = end - protocol.segment_steps if iterations else 0
            stop = min(end, target)
            # Allocate each segment once. Resume a partial sample window at its
            # original stride, even if the global buffer no longer holds it.
            recorded, count = len(local), (stop - start) // stride
            if count > recorded:
                local = _sample_buffer(local, count)
                positions = _sample_buffer(positions, count)
            for next_step in range(step + 1, stop + 1):
                state = nvt_langevin_step(
                    state, biased_model, dt=dt, kT=thermal, gamma=friction
                )
                _detach_md_state(state)
                if (next_step - start) % stride == 0:
                    index = (next_step - start) // stride - 1
                    value = descriptor(state.positions).detach()
                    if value.shape != sample.shape:
                        raise ValueError("Descriptor shape changed during sampling")
                    local[index] = value
                    positions[index] = state.positions
                if reporter is not None and next_step != stop:
                    reporter.report(state, next_step, model)
            # Check once per segment to avoid a device synchronization on every step.
            if not (
                state.energy.isfinite().all()
                & state.forces.isfinite().all()
                & local.isfinite().all()
            ):
                raise ValueError(
                    "Non-finite energy, forces or descriptors in Loxodynamics"
                )
            if count > recorded:
                chunk = local[recorded:][-capacity:]
                skip = max(0, len(samples) + len(chunk) - capacity)
                samples = torch.cat((samples[skip:], chunk))
            if encoder is None:
                encoder, shuffle_rng = _seeded_skewencoder(
                    config, state.rng.clone_state(), model.device, model.dtype
                )
            final = stop == target
            if final or (on_segment is not None and stop > step):
                result = LoxodynamicsResult(
                    final_state=state,
                    iterations=iterations,
                    global_descriptors=samples,
                    skewencoder=encoder,
                    step=stop,
                    wall_states=history,
                    _protocol=protocol,
                    shuffle_rng_state=shuffle_rng.get_state(),
                    local_descriptors=local,
                    local_positions=positions,
                )
                if (
                    stop == end
                    and on_segment is not None
                    and on_segment(deepcopy(result))
                ):
                    final = True
            if reporter is not None and stop > step:
                reporter.report(state, stop, model, force=final)
            if final:
                return result

            # Capture the outgoing bias before fitting updates the shared encoder.
            old = wall(state) if wall is not None else None
            stats = encoder.fit(samples, local, generator=shuffle_rng)
            iterations.append(stats)
            if history is not None:
                history.append(deepcopy(encoder.state_dict()))
            wall = protocol.wall(encoder, descriptor, stats, model.device)
            if (end - start) % stride:
                positions = torch.cat((positions, state.positions[None]))
            _check_stiffness(wall, positions, state.masses, dt)
            # Keep the base forces and replace only the wall contribution.
            new = wall(state)
            state.energy = state.energy + new["energy"]
            state.forces = state.forces + new["forces"]
            if old is not None:
                state.energy -= old["energy"]
                state.forces -= old["forces"]
            biased_model = SumModel(model, wall)
            step = stop
            local = sample.new_empty((0, n_desc))
            positions = state.positions.new_empty((0, *state.positions.shape))
