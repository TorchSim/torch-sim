"""Loxodynamics: skewness-guided enhanced sampling in a learned latent space.

Loxodynamics (10.1038/s41467-026-69586-8) explores reactions without a
predefined product or reaction coordinate. After each MD segment it retrains a
:class:`~torch_sim.enhanced_sampling.skewencoder.Skewencoder` (warm-started) on
the descriptors sampled so far, reads the skewness of the latent over the last
segment to find the side of the basin with the low-barrier exit, and runs the
next segment under a half-harmonic wall in latent space that pushes the system
that way. This implementation covers the iterative biasing loop for a single
system; product detection, restarts, BXD boundaries, PMF reconstruction and
multiple walkers are not included.
"""

from __future__ import annotations

import math
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

import torch_sim as ts
from torch_sim.enhanced_sampling.metadynamics import _BiasModel
from torch_sim.enhanced_sampling.skewencoder import (
    MIN_SKEWNESS_SAMPLES,
    Skewencoder,
    SkewencoderConfig,
    SkewencoderTrainingReport,
)
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.models.interface import ModelInterface, SumModel
from torch_sim.runners import (
    _configure_reporter,
    _determine_initial_step_for_integrate,
    _unit_kwargs,
    _write_initial_state,
)
from torch_sim.state import detach_state_graph
from torch_sim.trajectory import TrajectoryReporter
from torch_sim.typing import SystemExtras
from torch_sim.units import UnitSystem


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_sim.integrators.md import MDState
    from torch_sim.state import SimState
    from torch_sim.typing import StateLike


class PairDistanceDescriptor(torch.nn.Module):
    """Interatomic distances of selected atom pairs, ignoring periodic images.

    Args:
        pairs: Atom index pairs [n_pairs, 2].
    """

    pairs: torch.Tensor

    def __init__(self, pairs: torch.Tensor) -> None:
        """Store the pair list."""
        super().__init__()
        if pairs.ndim != 2 or pairs.shape[1] != 2 or len(pairs) == 0:
            raise ValueError(
                f"pairs must have shape [n_pairs >= 1, 2], got {pairs.shape}"
            )
        # an atom's distance to itself is a constant zero
        if pairs.dtype not in {torch.int32, torch.int64} or (pairs < 0).any():
            raise ValueError("pairs must contain non-negative integer indices")
        if (pairs[:, 0] == pairs[:, 1]).any():
            raise ValueError("pairs must join two different atoms")
        self.register_buffer("pairs", pairs.long().clone())

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Return the pair distances [n_pairs] for positions [n_atoms, 3]."""
        diff = positions[..., self.pairs[:, 0], :] - positions[..., self.pairs[:, 1], :]
        return diff.norm(dim=-1)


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


@dataclass
class LoxodynamicsResult:
    """Outcome of :func:`run_loxodynamics`.

    Attributes:
        final_state: State after the last step.
        iterations: One training report per wall, including the local latent statistics.
        global_descriptors: Retained descriptor samples [n_samples, input_dim].
        skewencoder: The encoder after its last training, or its untrained
            initialization if the run ended with the unbiased segment.
    """

    final_state: MDState
    iterations: list[SkewencoderTrainingReport]
    global_descriptors: torch.Tensor
    skewencoder: Skewencoder


def _seeded_skewencoder(
    config: SkewencoderConfig,
    rng: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Skewencoder, torch.Generator]:
    """Build an encoder and a shuffling generator from one seed drawn from rng."""
    seed = int(torch.randint(2**62, (1,), generator=rng, device=rng.device))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        skewencoder = Skewencoder(config)
    shuffle_rng = torch.Generator(device=device).manual_seed(seed)
    return skewencoder.to(device, dtype), shuffle_rng


def _check_budget(**counts: int) -> None:
    """Validate the step and sample counts of :func:`run_loxodynamics`."""
    if bad := {key: val for key, val in counts.items() if val < 1}:
        raise ValueError(f"must be >= 1: {bad}")
    n_steps, n_initial = counts["n_steps"], counts["initial_unbiased_steps"]
    if n_steps < n_initial:
        raise ValueError(f"{n_steps=} is shorter than the unbiased segment ({n_initial})")
    if n_steps == n_initial:
        return  # No wall to train.
    if counts["global_buffer_capacity"] < MIN_SKEWNESS_SAMPLES:
        raise ValueError(
            f"global_buffer_capacity={counts['global_buffer_capacity']} must hold at "
            f"least {MIN_SKEWNESS_SAMPLES} samples"
        )
    segment = counts["segment_steps"]
    shortest = min(n_initial, segment) if n_steps > n_initial + segment else n_initial
    n_samples = shortest // counts["sample_stride"]
    if n_samples < MIN_SKEWNESS_SAMPLES:
        raise ValueError(
            f"a segment yields only {n_samples} samples (steps // sample_stride) but "
            f"needs {MIN_SKEWNESS_SAMPLES} to define a skewness"
        )


def _init_langevin(
    system: StateLike,
    model: ModelInterface,
    temperature: float,
    timestep: float,
    gamma: float | None,
) -> tuple[MDState, torch.Tensor, torch.Tensor, float | None]:
    """Prepare a copy and convert units in the same order as integrate."""
    if not 0 < timestep < math.inf or not 0 <= temperature < math.inf:
        raise ValueError("Require finite timestep > 0 and temperature >= 0")
    if gamma is not None and not 0 <= gamma < math.inf:
        raise ValueError("gamma must be non-negative and finite")
    state = ts.initialize_state(system, model.device, model.dtype)
    if state.n_systems != 1:
        raise ValueError(f"needs a single system, got {state.n_systems}")
    if gamma is not None:
        gamma *= _unit_kwargs(nvt_langevin_step)["gamma"]
    dt = state.positions.new_tensor(timestep * UnitSystem.metal.time)
    thermal = state.positions.new_tensor(temperature) * UnitSystem.metal.temperature
    initial = nvt_langevin_init(state, model, kT=thermal)
    return detach_state_graph(initial), dt, thermal, gamma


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
    with torch.enable_grad():
        positions = positions.detach().requires_grad_()
        descriptors = (
            wall.descriptor(positions)
            if isinstance(wall.descriptor, PairDistanceDescriptor)
            else torch.stack([wall.descriptor(frame) for frame in positions])
        )
        latent = wall.skewencoder(descriptors).flatten()
        (grad,) = torch.autograd.grad(latent.sum(), positions)
    depth = wall.depth(latent.detach())
    omega_sq = 2 * wall.kappa * (grad.pow(2).sum(dim=-1) / masses).sum(dim=-1)
    omega_sq = torch.where(depth >= 0, omega_sq, 0)
    omega_dt = (omega_sq.max().sqrt() * dt).item()
    if not omega_dt < 2:
        raise ValueError(
            f"the new wall's frequency times the timestep is {omega_dt:.3g} >= 2, "
            "beyond the integrator's stability limit. Lengthen the training "
            "segments, lower kappa or shorten the timestep."
        )


def run_loxodynamics(  # noqa: C901, PLR0915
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
            e.g. a :class:`PairDistanceDescriptor`.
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

    Returns:
        The final state, per-wall records, retained descriptors and encoder.
    """
    with ExitStack() as stack:
        reporter = (
            stack.enter_context(trajectory_reporter)
            if isinstance(trajectory_reporter, TrajectoryReporter)
            else None
        )
        n_initial = (
            segment_steps if initial_unbiased_steps is None else initial_unbiased_steps
        )
        _check_budget(
            n_steps=n_steps,
            segment_steps=segment_steps,
            initial_unbiased_steps=n_initial,
            sample_stride=sample_stride,
            global_buffer_capacity=global_buffer_capacity,
        )
        if not 0 < kappa < float("inf"):
            raise ValueError(f"{kappa=} must be positive and finite")
        if not math.isfinite(wall_offset):
            raise ValueError("wall_offset must be finite")
        state, dt, thermal, gamma = _init_langevin(
            system, model, temperature, timestep, gamma
        )
        if "energies" in state.atom_extras and n_steps > n_initial:
            raise ValueError(
                "Disable per-atom energies: a collective wall has no atomic decomposition"
            )
        sample = descriptor(state.positions).detach()
        if sample.ndim != 1 or not sample.numel():
            raise ValueError("descriptor must return a non-empty vector")
        n_desc = sample.numel()
        skewencoder_config = skewencoder_config or SkewencoderConfig(input_dim=n_desc)
        if skewencoder_config.input_dim != n_desc:
            raise ValueError(f"{skewencoder_config.input_dim=} != {n_desc} descriptors")
        # reporters can read the wall's extras from step 0 on; NaN marks "no wall yet"
        for key in (SystemExtras.LOXODYNAMICS_WALL_ENERGY, SystemExtras.LOXODYNAMICS_CV):
            state.system_extras[key.value] = torch.full_like(state.energy, torch.nan)
        if isinstance(trajectory_reporter, dict):
            reporter = stack.enter_context(
                _configure_reporter(
                    trajectory_reporter,
                    properties=["kinetic_energy", "potential_energy", "temperature"],
                )
            )
        first_step = _determine_initial_step_for_integrate(reporter)
        _write_initial_state(reporter, state, model)
        global_samples: deque[torch.Tensor] = deque(maxlen=global_buffer_capacity)
        iterations: list[SkewencoderTrainingReport] = []
        biased_model, step = model, 0
        skewencoder: Skewencoder | None = None
        wall: LoxodynamicsWallModel | None = None
        while True:
            local: list[torch.Tensor] = []
            local_positions: list[torch.Tensor] = []
            n_segment = min(segment_steps if step else n_initial, n_steps - step)
            final_segment = step + n_segment == n_steps
            for seg_step in range(1, n_segment + 1):
                state = nvt_langevin_step(
                    state, biased_model, dt=dt, kT=thermal, gamma=gamma
                )
                detach_state_graph(state)
                if seg_step % sample_stride == 0:
                    local.append(descriptor(state.positions).detach().clone())
                    if not final_segment:
                        local_positions.append(state.positions.detach())
                if reporter is not None:
                    reporter.report(
                        state,
                        first_step - 1 + step + seg_step,
                        model,
                        force=step + seg_step == n_steps,
                    )
            step += n_segment
            global_samples.extend(local)
            if skewencoder is None:
                # seeded from state.rng after the unbiased segment, whose thermostat
                # noise thus matches integrate's
                skewencoder, shuffle_rng = _seeded_skewencoder(
                    skewencoder_config, state.rng.clone_state(), model.device, model.dtype
                )
            if final_segment:
                break

            # Measure the outgoing wall before training changes the shared encoder.
            old_wall_output = None if wall is None else wall(state)
            stats = skewencoder.fit(
                torch.stack(list(global_samples)),
                torch.stack(local),
                generator=shuffle_rng,
            )
            iterations.append(stats)
            wall = LoxodynamicsWallModel(
                skewencoder,
                descriptor,
                mu=stats.local_mean,
                sigma=stats.local_std,
                skewness=stats.local_skewness,
                kappa=kappa,
                offset=wall_offset,
                device=model.device,
            )
            if n_segment % sample_stride:
                local_positions.append(state.positions.detach())
            frames = torch.stack(local_positions)
            _check_stiffness(wall, frames, state.masses, dt)
            # Re-evaluating the base model here could deposit an extra RMSD hill.
            new = wall(state)
            state.energy = state.energy + new["energy"]
            state.forces = state.forces + new["forces"]
            if old_wall_output is not None:
                state.energy -= old_wall_output["energy"]
                state.forces -= old_wall_output["forces"]
            biased_model = SumModel(model, wall)

    return LoxodynamicsResult(
        final_state=state,
        iterations=iterations,
        global_descriptors=(
            torch.stack(list(global_samples))
            if global_samples
            else sample.new_empty((0, n_desc))
        ),
        skewencoder=skewencoder,
    )
