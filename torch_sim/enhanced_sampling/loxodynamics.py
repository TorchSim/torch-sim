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
from typing import TYPE_CHECKING, Any

import torch

import torch_sim as ts
from torch_sim.enhanced_sampling.metadynamics import _check_energy_label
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
from torch_sim.trajectory import TrajectoryReporter
from torch_sim.units import UnitSystem


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_sim.integrators.md import MDState
    from torch_sim.state import SimState
    from torch_sim.typing import StateLike

_WALL_ENERGY_LABEL = "loxodynamics_wall_energy"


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


class LoxodynamicsWallModel(ModelInterface):
    """Half-harmonic wall on the latent collective variable.

    With latent ``s = skewencoder(descriptor(positions))``, which
    :meth:`Skewencoder.fit` scales to [-1, 1] over the global samples, the
    wall energy is ``kappa * relu(sigma + offset - sign * (s - mu))^2``, where
    ``sign`` is the sign of the latent skewness (+1 for zero). This is the
    reference implementation's PLUMED ``LOWER_WALLS`` (positive skew) or
    ``UPPER_WALLS`` (negative skew) at ``mu + sign * (sigma + offset)`` with
    ``EXP=2``: the wall sits one standard deviation plus ``offset`` past the
    local mean on the side of the skewed tail, so the system starts inside it
    and is pushed toward the tail. Since the latent is scaled to [-1, 1], the
    wall energy stays below ``kappa * (2 + sigma + offset)^2`` over the
    sampled region and its force stays bounded as ``sigma`` shrinks.

    The outputs carry the wall energy also under ``energy_label`` and the
    latent as ``loxodynamics_cv``, which SumModel passes through to the state.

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
        energy_label: str = _WALL_ENERGY_LABEL,
    ) -> None:
        """Build the wall from a trained encoder and latent statistics."""
        super().__init__()
        if (
            not all(map(math.isfinite, (mu, sigma, skewness, kappa, offset)))
            or sigma < 0
            or kappa <= 0
        ):
            raise ValueError(
                "Wall parameters must be finite with sigma >= 0 and kappa > 0"
            )
        param = next(skewencoder.parameters())
        self._device = param.device if device is None else device
        self._dtype = param.dtype if dtype is None else dtype
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = "n_atoms"
        self.skewencoder = skewencoder
        self.descriptor = descriptor
        self.mu = mu
        self.sigma = sigma
        self.sign = 1.0 if skewness >= 0 else -1.0
        self.kappa = kappa
        self.offset = offset
        _check_energy_label(energy_label)
        if energy_label == "loxodynamics_cv":
            raise ValueError("Reserved energy_label 'loxodynamics_cv'")
        self.energy_label = energy_label

    def forward(self, state: SimState, **_kwargs: object) -> dict[str, torch.Tensor]:
        """Return the wall energy [1], forces [n_atoms, 3] and latent CV [1]."""
        if state.n_systems != 1:
            raise ValueError(f"needs a single system, got {state.n_systems}")
        with torch.enable_grad():
            positions = state.positions.detach().requires_grad_()
            latent = self.skewencoder(self.descriptor(positions).unsqueeze(0))
            latent = latent.reshape(1)
            depth = self.sigma + self.offset - self.sign * (latent - self.mu)
            energy = self.kappa * torch.relu(depth).pow(2)
            (grad,) = torch.autograd.grad(energy.sum(), positions)
        energy, latent = energy.detach(), latent.detach()
        return {
            "energy": energy,
            "forces": -grad,
            self.energy_label: energy,
            "loxodynamics_cv": latent,
        }


@dataclass
class LoxodynamicsIteration:
    """Latent statistics that placed one wall, and the training that preceded it."""

    mu: float
    sigma: float
    skewness: float
    training: SkewencoderTrainingReport


@dataclass
class LoxodynamicsResult:
    """Outcome of :func:`run_loxodynamics`.

    Attributes:
        final_state: State after the last step.
        iterations: One entry per wall, in order.
        global_descriptors: Retained descriptor samples [n_samples, input_dim].
        skewencoder: The encoder after its last training, or its untrained
            initialization if the run ended with the unbiased segment.
    """

    final_state: MDState
    iterations: list[LoxodynamicsIteration]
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
    if counts["global_buffer_capacity"] < MIN_SKEWNESS_SAMPLES:
        raise ValueError(
            f"global_buffer_capacity={counts['global_buffer_capacity']} must hold at "
            f"least {MIN_SKEWNESS_SAMPLES} samples"
        )
    if n_steps < n_initial:
        raise ValueError(f"{n_steps=} is shorter than the unbiased segment ({n_initial})")
    n_samples = min(n_initial, counts["segment_steps"]) // counts["sample_stride"]
    if n_samples < MIN_SKEWNESS_SAMPLES:
        raise ValueError(
            f"a segment yields only {n_samples} samples (steps // sample_stride) but "
            f"needs {MIN_SKEWNESS_SAMPLES} to define a skewness"
        )


def _init_langevin(
    system: StateLike,
    model: ModelInterface,
    *,
    temperature: float,
    timestep: float,
    gamma: float | None,
) -> tuple[MDState, dict[str, Any]]:
    """Copy one system and prepare Langevin steps with ``ts.integrate``'s units.

    Args:
        system: A single system in any form ``ts.integrate`` accepts; a state
            is copied, never modified.
        model: Model whose device and dtype the copy adopts.
        temperature: Temperature in K.
        timestep: Timestep in ps.
        gamma: Langevin friction in 1/ps, or None for the integrator default.

    Returns:
        The copy as an :class:`MDState` with fresh energy and forces from
        ``model`` (an MDState input keeps its momenta, other inputs get
        Maxwell-Boltzmann ones from ``state.rng``), and the ``nvt_langevin_step``
        keyword arguments in internal units.
    """
    if not 0 < timestep < math.inf or not 0 <= temperature < math.inf:
        raise ValueError("Require finite timestep > 0 and temperature >= 0")
    if gamma is not None and not 0 <= gamma < math.inf:
        raise ValueError("gamma must be non-negative and finite")
    state = ts.initialize_state(system, model.device, model.dtype)
    if state.n_systems != 1:
        raise ValueError(f"needs a single system, got {state.n_systems}")
    # converted in the same order as integrate, so float32 runs match it bitwise
    step_kwargs: dict[str, Any] = {}
    if gamma is not None:
        step_kwargs["gamma"] = gamma * _unit_kwargs(nvt_langevin_step)["gamma"]
    metal = UnitSystem.metal
    step_kwargs["dt"] = torch.as_tensor(
        timestep * metal.time, device=state.device, dtype=state.dtype
    )
    step_kwargs["kT"] = (
        torch.as_tensor(temperature, device=state.device, dtype=state.dtype)
        * metal.temperature
    )
    return nvt_langevin_init(state, model, kT=step_kwargs["kT"]), step_kwargs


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
    depth = wall.sigma + wall.offset - wall.sign * (latent.detach() - wall.mu)
    omega_sq = 2 * wall.kappa * (grad.pow(2).sum(dim=-1) / masses).sum(dim=-1)
    omega_sq = torch.where(depth >= 0, omega_sq, 0)
    omega_dt = (omega_sq.max().sqrt() * dt).item()
    if not omega_dt < 2:
        raise ValueError(
            f"the new wall's frequency times the timestep is {omega_dt:.3g} >= 2, "
            "beyond the integrator's stability limit. Raise initial_unbiased_steps "
            "(and segment_steps): the latent spans [-1, 1] over the explored "
            "descriptors, so the first walls, trained on the fewest samples, are the "
            "steepest. Otherwise lower kappa (the frequency grows like sqrt(kappa)) "
            "or shorten the timestep"
        )


def _swap_wall(
    state: MDState,
    old: dict[str, torch.Tensor] | None,
    new: dict[str, torch.Tensor],
) -> None:
    """Replace the old wall's share of the state's energy and forces by the new's.

    Only the walls are evaluated, so the base model, which may carry history
    such as an RMSDBiasModel, is called exactly once per MD step. The wall's
    extras on the state are left for the next step to refresh.
    """
    energy, forces = state.energy + new["energy"], state.forces + new["forces"]
    if old is not None:
        energy, forces = energy - old["energy"], forces - old["forces"]
    state.energy, state.forces = energy, forces


def _fit_wall(
    skewencoder: Skewencoder,
    descriptor: Callable[[torch.Tensor], torch.Tensor],
    model: ModelInterface,
    global_x: torch.Tensor,
    local_x: torch.Tensor,
    shuffle_rng: torch.Generator,
    *,
    kappa: float,
    wall_offset: float,
) -> tuple[LoxodynamicsWallModel, LoxodynamicsIteration]:
    """Fit the latent coordinate and use its local statistics for the next wall."""
    training = skewencoder.fit(global_x, local_x, generator=shuffle_rng)
    with torch.no_grad():
        latent = skewencoder(local_x).flatten()
    iteration = LoxodynamicsIteration(
        mu=latent.mean().item(),
        sigma=latent.std(unbiased=False).item(),
        skewness=training.local_skewness,
        training=training,
    )
    wall = LoxodynamicsWallModel(
        skewencoder,
        descriptor,
        mu=iteration.mu,
        sigma=iteration.sigma,
        skewness=iteration.skewness,
        kappa=kappa,
        offset=wall_offset,
        device=model.device,
        dtype=model.dtype,
    )
    return wall, iteration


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

    An unbiased segment comes first; after every segment that does not exhaust
    ``n_steps``, the Skewencoder is retrained and the next segment runs under a
    new :class:`LoxodynamicsWallModel` added to ``model``. Units follow
    :func:`torch_sim.integrate` with :class:`~torch_sim.integrators.Integrator`
    ``nvt_langevin``: ps, K and 1/ps, so the unbiased segment matches
    ``integrate`` with the same ``state.rng`` step for step. The encoder's
    initial weights and minibatch order come from a seed drawn from a copy of
    ``state.rng`` after that segment, so setting ``state.rng`` (as for
    ``integrate``) makes a run reproducible.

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
        kappa: Wall force constant in eV. As the latent spans [-1, 1] over the
            sampled descriptors, the wall's stiffness in Cartesian space grows
            like ``kappa / range^2`` for a descriptor range ``range`` explored
            so far: short or sparsely sampled segments call for a smaller
            ``kappa`` or ``timestep``. Each new wall is checked against the
            integrator's stability limit at the state where it starts acting.
        wall_offset: Wall distance beyond one local standard deviation, in
            units of the latent scaled to [-1, 1]. The reference uses 1.
        initial_unbiased_steps: Steps of the first, unbiased segment. Defaults
            to ``segment_steps``.
        sample_stride: Record descriptors every this many steps. Every segment
            must yield at least 3 samples (the skewness of two is always zero).
        global_buffer_capacity: Newest descriptor samples kept for training.
        gamma: Langevin friction in 1/ps. Defaults to the integrator's
            ``1/(100 dt)``.
        skewencoder_config: Skewencoder settings. Defaults to the reference
            architecture for the descriptor's size.
        trajectory_reporter: Reporter, or a dict of ``TrajectoryReporter``
            arguments, handled as by ``ts.integrate``: it gets the initial state
            (step 0), every step on its cadence and the final step, then
            ``finish()``. Its model argument is the unbiased ``model``, so
            properties computed from it exclude the wall, but ``state.energy``
            and ``state.forces`` include it. The state carries the wall's
            energy (``loxodynamics_wall_energy``) and latent
            (``loxodynamics_cv``), both NaN until the first wall is up.

    Returns:
        The final state, per-wall records, retained descriptors and encoder.

    Raises:
        ValueError: Before any step, for a batch of several systems,
            non-positive counts, ``n_steps`` shorter than the unbiased segment,
            segments yielding fewer than 3 samples, a buffer holding fewer, or
            a config whose ``input_dim`` differs from the descriptor size.
            During the run, if the global samples' latent collapses to a point
            or a new wall is too stiff for the timestep (see ``kappa``).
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
        state, step_kwargs = _init_langevin(
            system, model, temperature=temperature, timestep=timestep, gamma=gamma
        )
        if "energies" in state.atom_extras and n_steps > n_initial:
            raise ValueError(
                "Disable per-atom energies: a collective wall has no atomic decomposition"
            )
        sample = descriptor(state.positions)
        if sample.ndim != 1 or not sample.numel():
            raise ValueError("descriptor must return a non-empty vector")
        n_desc = sample.numel()
        skewencoder_config = skewencoder_config or SkewencoderConfig(input_dim=n_desc)
        if skewencoder_config.input_dim != n_desc:
            raise ValueError(f"{skewencoder_config.input_dim=} != {n_desc} descriptors")
        # reporters can read the wall's extras from step 0 on; NaN marks "no wall yet"
        for key in (_WALL_ENERGY_LABEL, "loxodynamics_cv"):
            state.system_extras[key] = torch.full_like(state.energy, torch.nan)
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
        iterations: list[LoxodynamicsIteration] = []
        biased_model, step = model, 0
        skewencoder: Skewencoder | None = None
        wall: LoxodynamicsWallModel | None = None
        while True:
            local: list[torch.Tensor] = []
            local_positions: list[torch.Tensor] = []
            n_segment = min(segment_steps if iterations else n_initial, n_steps - step)
            for seg_step in range(1, n_segment + 1):
                state = nvt_langevin_step(state, biased_model, **step_kwargs)
                if seg_step % sample_stride == 0:
                    local.append(descriptor(state.positions).detach())
                    if step + n_segment < n_steps:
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
            if step >= n_steps:
                break

            local_x, global_x = torch.stack(local), torch.stack(list(global_samples))
            # the outgoing wall's share of the current energy and forces, taken
            # before training changes the encoder it shares with the next wall
            old_wall_output = None if wall is None else wall(state)
            wall, iteration = _fit_wall(
                skewencoder,
                descriptor,
                model,
                global_x,
                local_x,
                shuffle_rng,
                kappa=kappa,
                wall_offset=wall_offset,
            )
            iterations.append(iteration)
            if n_segment % sample_stride:
                local_positions.append(state.positions.detach())
            frames = torch.stack(local_positions)
            _check_stiffness(wall, frames, state.masses, step_kwargs["dt"])
            # the next step starts from the current forces, which must include the wall
            _swap_wall(state, old_wall_output, wall(state))
            biased_model = SumModel(model, wall)

    return LoxodynamicsResult(
        final_state=state,
        iterations=iterations,
        global_descriptors=torch.stack(list(global_samples)),
        skewencoder=skewencoder,
    )
