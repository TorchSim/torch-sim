"""Loxodynamics: skewness-guided enhanced sampling in a learned latent space.

Loxodynamics (10.1038/s41467-026-69586-8) explores reactions without a
predefined product or reaction coordinate. Between MD segments, it warm-starts
a :class:`~torch_sim.enhanced_sampling.skewencoder.Skewencoder` on retained
descriptors. The latest segment's latent skewness points to a likely exit from
the basin. A half-harmonic wall pushes the system toward it. Single trajectories
can stop at segment boundaries or resume from checkpoints.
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
from torch_sim.integrators.md import MDState
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.runners import _determine_initial_step_for_integrate, _unit_kwargs
from torch_sim.state import _SystemStreams, detach_state_graph
from torch_sim.typing import SystemExtras
from torch_sim.units import UnitSystem


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_sim.recording import Recording
    from torch_sim.state import SimState
    from torch_sim.typing import StateLike


class LoxodynamicsWallModel(_BiasModel):
    """Half-harmonic wall on the latent collective variable.

    The energy is ``kappa * relu(sigma + offset - sign * (s - mu))^2`` for
    scaled latent ``s`` and the sign of the local skewness (+1 at zero). The
    PLUMED-style wall pushes toward the skewed tail without a divergence as
    sigma vanishes. The state exposes the latent under ``loxodynamics_cv``.

    Args:
        skewencoder: Trained encoder.
        descriptor: Maps positions [n_atoms, 3] to descriptors [input_dim].
        mu: Local latent mean.
        sigma: Local latent standard deviation.
        skewness: Local latent skewness.
        kappa: Force constant in eV.
        offset: Distance beyond ``mu + sign * sigma``, in latent units.
        device: Encoder device, optionally spelled as required by SumModel
            (which distinguishes ``cpu`` and ``cpu:0``).
        dtype: Must match the encoder. Defaults to its dtype.
        energy_label: Wall energy key, default ``loxodynamics_wall_energy``.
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
        param = skewencoder.mean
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
        self.mu, self.sigma = mu, sigma
        self.sign = 1.0 if skewness >= 0 else -1.0
        self.kappa, self.offset = kappa, offset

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
            latent = self.skewencoder(self.descriptor(positions)[None]).reshape(1)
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

    def bounds(self, n_walls: int) -> tuple[int, int]:
        """Exclusive start and inclusive end of the current segment."""
        end = self.initial_unbiased_steps + n_walls * self.segment_steps
        return (end - self.segment_steps if n_walls else 0), end

    def validate(self, n_steps: int) -> None:
        """Check physical parameters and budgets of segments used to fit a wall."""
        kappa = self.kappa
        if not 0 < kappa < math.inf:
            raise ValueError(f"{kappa=} must be positive and finite")
        if not math.isfinite(self.wall_offset):
            raise ValueError("wall_offset must be finite")
        if not 0 < self.timestep < math.inf or not 0 <= self.temperature < math.inf:
            raise ValueError("Require finite timestep > 0 and temperature >= 0")
        if self.gamma is not None and not 0 <= self.gamma < math.inf:
            raise ValueError("gamma must be non-negative and finite")
        self._validate_sampling(n_steps)

    def _validate_sampling(self, n_steps: int) -> None:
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
        if streams := attrs["_streams"]:  # weights-only loading rejects the class
            attrs["_streams"] = [
                gen.get_state()
                for gen in streams._generators  # noqa: SLF001
            ]
        # Weights-only loading rejects sets and enums like AtomExtras and SystemExtras.
        attrs["_model_output_keys"] = sorted(attrs["_model_output_keys"])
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
        if streams := attrs["_streams"]:
            attrs["_streams"] = _SystemStreams(
                [torch.Generator(device=gen.device).set_state(gen) for gen in streams],
                torch.bincount(attrs["system_idx"]).tolist(),
            )
        attrs["_model_output_keys"] = frozenset(attrs["_model_output_keys"])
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
        start, end = settings.bounds(n_walls)
        count = (result.step - start) // settings.sample_stride
        if (
            not start < result.step <= end
            or not len(result.local_descriptors) == len(result.local_positions) == count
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
        trajectory: Recording[MDState] | None = None,
    ) -> LoxodynamicsResult:
        """Run `n_steps` additional steps without changing this checkpoint.

        Supply the same descriptor and base model, including any model history.
        The stored energy and forces seed the first half-kick without another
        model call. The original segment boundaries and sampling cadence apply.
        Pass a recording with ``mode="a"`` to append to the original files.
        """
        return _run(
            self,
            model,
            descriptor,
            self._protocol,
            n_steps,
            on_segment,
            trajectory,
            config=self.skewencoder.config,
        )


def _seeded_skewencoder(
    config: SkewencoderConfig,
    state: MDState,
) -> tuple[Skewencoder, torch.Generator]:
    """Draw a common training seed without advancing the thermostat RNG."""
    rng = state.rng.clone_state()
    seed = int(torch.randint(2**62, (1,), generator=rng, device=rng.device))
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        encoder = Skewencoder(config)
    shuffle_rng = torch.Generator(device=state.device).manual_seed(seed)
    return encoder.to(state.device, state.dtype), shuffle_rng


def _sample_buffer(previous: torch.Tensor, count: int) -> torch.Tensor:
    """Reserve one contiguous segment, keeping samples from a mid-segment split."""
    values = previous.new_empty((count, *previous.shape[1:]))
    values[: len(previous)] = previous
    return values


def _prepare_langevin(
    system: StateLike | LoxodynamicsResult,
    model: ModelInterface,
    protocol: _Protocol,
) -> tuple[SimState, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Prepare inputs without evaluating the potential or seeding its history."""
    initial = (
        system.final_state
        if isinstance(system, LoxodynamicsResult)
        else ts.initialize_state(system, model.device, model.dtype)
    )
    if initial.n_systems != 1:
        raise ValueError(f"needs a single system, got {initial.n_systems}")
    new_tensor = initial.positions.new_tensor
    dt = new_tensor(protocol.timestep) * UnitSystem.metal.time
    thermal = new_tensor(protocol.temperature) * UnitSystem.metal.temperature
    friction = None
    if protocol.gamma is not None:
        friction = new_tensor(protocol.gamma) * _unit_kwargs(nvt_langevin_step)["gamma"]
    if isinstance(system, LoxodynamicsResult) and (
        initial.dtype != model.dtype
        or initial.device != torch.empty(0, device=model.device).device
    ):
        raise ValueError("Checkpoint and model must share device and dtype")
    return initial, dt, thermal, friction


def _check_stiffness(
    wall: LoxodynamicsWallModel,
    positions: torch.Tensor,
    masses: torch.Tensor,
    dt: torch.Tensor,
) -> None:
    """Estimate the largest active wall frequency on sampled frames.

    For latent gradient g, the wall Hessian is 2 kappa g g^T plus a term
    proportional to penetration. The first term gives the mass-weighted
    estimate omega^2 = 2 kappa sum_i |g_i|^2 / m_i. Verlet-type splittings
    such as BAOAB are unstable for omega * dt >= 2. Check all active frames
    since the final configuration alone may already be past the wall.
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
    trajectory: Recording[MDState] | None = None,
    on_segment: Callable[[LoxodynamicsResult], bool | None] | None = None,
    save_walls: bool = False,
) -> LoxodynamicsResult:
    """Run Loxodynamics Langevin dynamics on a single system.

    The first segment is unbiased. Later segments use a new wall trained on
    retained samples. Set ``state.rng`` for reproducible MD and training. A
    copy of that generator seeds training after the first segment. MD steps
    retain no autograd graph.

    Args:
        system: One system as in `ts.integrate`. A state is copied and missing
            momenta are drawn from the Maxwell-Boltzmann distribution.
        model: Base energy and force model. Sets encoder device and dtype.
        descriptor: Maps positions [n_atoms, 3] to descriptors [input_dim].
        n_steps: Total number of MD steps.
        segment_steps: Steps per biased segment.
        timestep: Timestep in ps.
        temperature: Temperature in K.
        kappa: Wall force constant in eV. Narrower sampled ranges stiffen the
            wall. Stability is checked on sampled frames and the segment end.
        wall_offset: Distance past one local standard deviation in latent
            units (scaled to [-1, 1]). Defaults to the reference value of 1.
        initial_unbiased_steps: First segment length. Defaults to `segment_steps`.
        sample_stride: Steps between samples. Each training segment needs at
            least three samples.
        global_buffer_capacity: Number of newest descriptors kept for training.
        gamma: Friction in 1/ps, default `1/(100 dt)`.
        skewencoder_config: Defaults to the reference architecture for the input size.
        trajectory: Recording from `ts.recording.to_file` or `in_memory`, closed
            on exit. Records step zero, its schedules and the last step.
            State energies and forces include the wall. `loxodynamics_wall_energy`
            and `loxodynamics_cv` are NaN until the first biased step.
        on_segment: Receives an independent result at each complete segment
            before training the next wall. Return True to stop or save
            `result.state_dict()` and continue.
        save_walls: Keep encoder snapshots for :meth:`LoxodynamicsResult.wall`.

    Returns:
        State, training reports, samples and encoder. Use
        :meth:`LoxodynamicsResult.resume` even after a partial biased segment.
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
        on_segment,
        trajectory,
        config=skewencoder_config,
        save_walls=save_walls,
    )


def _run(  # noqa: C901, PLR0915
    system: StateLike | LoxodynamicsResult,
    model: ModelInterface,
    descriptor: Callable[[torch.Tensor], torch.Tensor],
    protocol: _Protocol,
    n_steps: int,
    on_segment: Callable[[LoxodynamicsResult], bool | None] | None,
    trajectory: Recording[MDState] | None,
    *,
    config: SkewencoderConfig | None,
    save_walls: bool = False,
) -> LoxodynamicsResult:
    """Advance a fresh trajectory or a private copy of a previous result."""
    with ExitStack() as stack:
        if type(n_steps) is not int or n_steps < 1:
            raise ValueError("n_steps must be a positive integer")
        previous = deepcopy(system) if isinstance(system, LoxodynamicsResult) else None
        if previous and trajectory and trajectory.stateful:
            raise ValueError(
                "Stateful quantities can't resume: they would sample the checkpoint twice"
            )
        step = previous.step if previous else 0
        target = step + n_steps
        stride, capacity = protocol.sample_stride, protocol.global_buffer_capacity
        protocol.validate(target)
        initial, dt, thermal, friction = _prepare_langevin(
            previous or system, model, protocol
        )
        sample = descriptor(initial.positions).detach()
        if sample.ndim != 1 or not sample.numel():
            raise ValueError("descriptor must return a non-empty vector")
        if sample.device != initial.device or sample.dtype != initial.dtype:
            raise ValueError("Descriptor and state must share device and dtype")
        n_desc = sample.numel()
        config = config or SkewencoderConfig(input_dim=n_desc)
        if config.input_dim != n_desc:
            raise ValueError(
                f"skewencoder_config.input_dim={config.input_dim} != {n_desc} descriptors"
            )
        wall = None
        if previous is None:
            state = nvt_langevin_init(initial, model, kT=thermal)
            detach_state_graph(state)
            for key in (
                SystemExtras.LOXODYNAMICS_WALL_ENERGY,
                SystemExtras.LOXODYNAMICS_CV,
            ):
                state.system_extras[key.value] = torch.full_like(state.energy, torch.nan)
            iterations, history = [], [] if save_walls else None
            samples = local = sample.new_empty((0, n_desc))
            positions = state.positions.new_empty((0, *state.positions.shape))
            encoder = None
        else:
            state = previous.final_state
            iterations, history = previous.iterations, previous.wall_states
            samples, local = previous.global_descriptors, previous.local_descriptors
            positions, encoder = previous.local_positions, previous.skewencoder
            shuffle_rng = torch.Generator(device=state.device).set_state(
                previous.shuffle_rng_state
            )
            if iterations:
                wall = protocol.wall(encoder, descriptor, iterations[-1], model.device)

        atomic_outputs = state.atom_extras.keys() & {"energies", "stresses"}
        if atomic_outputs and target > protocol.initial_unbiased_steps:
            raise ValueError(
                "Disable per-atom energies and stresses for a collective wall"
            )
        # Open files only after validation, so invalid input leaves them untouched.
        record = (
            stack.enter_context(trajectory.open(state.n_systems)) if trajectory else None
        )
        if record is not None:
            first_step = _determine_initial_step_for_integrate(record)
            if previous is None and any(
                last is not None for last in record.steps_at_open
            ):
                raise ValueError("Nonempty trajectory. Use result.resume() to append.")
            if first_step > step + 1:
                raise ValueError("Trajectory extends beyond the checkpoint")
            if previous is None or first_step <= step:
                record(state, step, final=True)

        while True:
            # At a checkpoint exactly on a boundary no MD is due before fitting.
            start, end = protocol.bounds(len(iterations))
            biased_model = SumModel(model, wall) if wall is not None else model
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
                detach_state_graph(state)
                if (next_step - start) % stride == 0:
                    index = (next_step - start) // stride - 1
                    value = descriptor(state.positions).detach()
                    if value.shape != sample.shape:
                        raise ValueError("Descriptor shape changed during sampling")
                    local[index] = value
                    positions[index] = state.positions
                if record is not None and next_step != stop:
                    record(state, next_step)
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
                encoder, shuffle_rng = _seeded_skewencoder(config, state)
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
                if stop == end and on_segment is not None:
                    final = bool(on_segment(deepcopy(result))) or final
            if record is not None and stop > step:
                record(state, stop, final=final)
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
            step = stop
            local = sample.new_empty((0, n_desc))
            positions = state.positions.new_empty((0, *state.positions.shape))
