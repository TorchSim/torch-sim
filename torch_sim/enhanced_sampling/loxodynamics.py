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

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from torch_sim.enhanced_sampling._langevin import init_langevin
from torch_sim.enhanced_sampling.skewencoder import (
    Skewencoder,
    SkewencoderConfig,
    SkewencoderTrainingReport,
    skewness,
)
from torch_sim.integrators.nvt import nvt_langevin_step
from torch_sim.models.interface import ModelInterface, SumModel


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch_sim.integrators.md import MDState
    from torch_sim.state import SimState
    from torch_sim.trajectory import TrajectoryReporter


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
        self.register_buffer("pairs", pairs.long())

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Return the pair distances [n_pairs] for positions [n_atoms, 3]."""
        diff = positions[self.pairs[:, 0]] - positions[self.pairs[:, 1]]
        # the epsilon keeps the gradient finite for coinciding atoms
        return (diff.pow(2).sum(dim=-1) + 1e-12).sqrt()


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

    The outputs carry the wall energy also as ``PE_LoxodynamicsWall`` and the
    raw latent as ``loxo_cv``, which SumModel passes through to the state.

    Args:
        skewencoder: Trained Skewencoder; its parameters set device and dtype.
        descriptor: Maps positions [n_atoms, 3] to descriptors [input_dim].
        mu: Mean of the local latent.
        sigma: Standard deviation of the local latent.
        skewness: Skewness of the local latent, whose sign orients the wall.
        kappa: Force constant in eV.
        offset: Distance of the wall beyond ``mu + sign * sigma``, in latent
            units.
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
    ) -> None:
        """Build the wall from a trained encoder and latent statistics."""
        super().__init__()
        param = next(skewencoder.parameters())
        self._device = param.device
        self._dtype = param.dtype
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

    def forward(self, state: SimState, **_kwargs) -> dict[str, torch.Tensor]:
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
            "PE_LoxodynamicsWall": energy,
            "loxo_cv": latent,
        }


@dataclass
class LoxodynamicsIteration:
    """Latent statistics that placed one wall, and the training that preceded it."""

    mu: float
    sigma: float
    skewness: float
    n_local_samples: int
    n_global_samples: int
    training: SkewencoderTrainingReport


@dataclass
class LoxodynamicsResult:
    """Outcome of :func:`run_loxodynamics`.

    Attributes:
        final_state: State after the last step.
        iterations: One entry per wall, in order.
        global_descriptors: Retained descriptor samples [n_samples, input_dim].
        skewencoder: The encoder after its last training.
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


def run_loxodynamics(  # noqa: C901
    state: SimState,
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
    min_local_samples: int = 10,
    gamma: float | None = None,
    seed: int | None = None,
    skewencoder_config: SkewencoderConfig | None = None,
    trajectory_reporter: TrajectoryReporter | None = None,
    checkpoint_dir: str | Path | None = None,
) -> LoxodynamicsResult:
    """Run Loxodynamics Langevin dynamics on a single system.

    An unbiased segment comes first; after every segment that does not exhaust
    ``n_steps``, the Skewencoder is retrained and the next segment runs under a
    new :class:`LoxodynamicsWallModel` added to ``model``. Units follow
    :func:`torch_sim.integrate` with :class:`~torch_sim.integrators.Integrator`
    ``nvt_langevin``: ps, K and 1/ps, so the unbiased segment matches
    ``integrate`` with the same ``state.rng`` step for step. The encoder's
    initial weights and minibatch order come from a seed drawn from
    ``state.rng`` after that segment, so ``seed`` makes a run reproducible.

    Args:
        state: Initial state of one system, which is copied, not modified. A
            plain :class:`SimState` gets Maxwell-Boltzmann momenta at
            ``temperature``.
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
            ``kappa`` or ``timestep``.
        wall_offset: Wall distance beyond one local standard deviation, in
            units of the latent scaled to [-1, 1]. The reference uses 1.
        initial_unbiased_steps: Steps of the first, unbiased segment. Defaults
            to ``segment_steps``.
        sample_stride: Record descriptors every this many steps.
        global_buffer_capacity: Newest descriptor samples kept for training.
        min_local_samples: Fewest samples a segment must yield for training.
        gamma: Langevin friction in 1/ps. Defaults to the integrator's
            ``1/(100 dt)``.
        seed: Seed for ``state.rng``, which drives the initial momenta, the
            thermostat noise and the encoder's initialization and shuffling.
        skewencoder_config: Skewencoder settings. Defaults to the reference
            architecture for the descriptor's size.
        trajectory_reporter: Reporter called on the initial state (step 0) and
            after every step with the unbiased ``model`` as its model argument.
            Properties it computes from that model exclude the wall, but
            ``state.energy`` and ``state.forces`` include it, and the state
            carries the wall's ``PE_LoxodynamicsWall`` and ``loxo_cv`` extras
            once the first wall is up.
        checkpoint_dir: If set, save the encoder's ``state_dict``, its config
            and the iteration record to ``skewencoder_iter<N>.pt`` after each
            training.

    Returns:
        The final state, per-wall records, retained descriptors and encoder.

    Raises:
        ValueError: For a batch of several systems, non-positive counts,
            ``n_steps`` shorter than the unbiased segment, segments too short to
            yield ``min_local_samples`` samples, or a config whose ``input_dim``
            differs from the descriptor size.
    """
    n_initial = (
        segment_steps if initial_unbiased_steps is None else initial_unbiased_steps
    )
    counts = dict(
        n_steps=n_steps,
        segment_steps=segment_steps,
        initial_unbiased_steps=n_initial,
        sample_stride=sample_stride,
        global_buffer_capacity=global_buffer_capacity,
        min_local_samples=min_local_samples,
    )
    if bad := {key: val for key, val in counts.items() if val < 1}:
        raise ValueError(f"must be >= 1: {bad}")
    if n_steps < n_initial:
        raise ValueError(f"{n_steps=} is shorter than the unbiased segment ({n_initial})")
    if min(n_initial, segment_steps) // sample_stride < min_local_samples:
        raise ValueError(
            f"a segment yields only {min(n_initial, segment_steps) // sample_stride} "
            f"samples (steps // sample_stride) but {min_local_samples=}"
        )

    n_desc = descriptor(state.positions).numel()
    skewencoder_config = skewencoder_config or SkewencoderConfig(input_dim=n_desc)
    if skewencoder_config.input_dim != n_desc:
        raise ValueError(f"{skewencoder_config.input_dim=} != {n_desc} descriptors")
    state, step_kwargs = init_langevin(
        state, model, temperature=temperature, timestep=timestep, gamma=gamma, seed=seed
    )
    if trajectory_reporter is not None:
        trajectory_reporter.report(state, 0, model)

    global_samples: list[torch.Tensor] = []
    iterations: list[LoxodynamicsIteration] = []
    biased_model, step = model, 0
    skewencoder: Skewencoder | None = None
    while True:
        local: list[torch.Tensor] = []
        n_segment = min(segment_steps if iterations else n_initial, n_steps - step)
        for seg_step in range(1, n_segment + 1):
            state = nvt_langevin_step(state, biased_model, **step_kwargs)
            if seg_step % sample_stride == 0:
                local.append(descriptor(state.positions).detach())
            if trajectory_reporter is not None:
                trajectory_reporter.report(state, step + seg_step, model)
        step += n_segment
        global_samples = (global_samples + local)[-global_buffer_capacity:]
        if skewencoder is None:
            # seeded from state.rng after the unbiased segment, whose thermostat
            # noise thus matches integrate's
            skewencoder, shuffle_rng = _seeded_skewencoder(
                skewencoder_config, state.rng, model.device, model.dtype
            )
        if step >= n_steps:
            break

        local_x, global_x = torch.stack(local), torch.stack(global_samples)
        training = skewencoder.fit(global_x, local_x, generator=shuffle_rng)
        with torch.no_grad():
            latent = skewencoder(local_x).flatten()
        iteration = LoxodynamicsIteration(
            mu=latent.mean().item(),
            sigma=latent.std(unbiased=False).item(),
            skewness=skewness(latent).item(),
            n_local_samples=len(local),
            n_global_samples=len(global_samples),
            training=training,
        )
        if checkpoint_dir is not None:
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": skewencoder.state_dict(),
                    "config": asdict(skewencoder_config),
                    "iteration": asdict(iteration),
                },
                Path(checkpoint_dir) / f"skewencoder_iter{len(iterations)}.pt",
            )
        iterations.append(iteration)
        wall = LoxodynamicsWallModel(
            skewencoder,
            descriptor,
            mu=iteration.mu,
            sigma=iteration.sigma,
            skewness=iteration.skewness,
            kappa=kappa,
            offset=wall_offset,
        )
        biased_model = SumModel(model, wall)
        # the next step starts from the current forces, which must include the wall
        output = biased_model(state)
        state.energy, state.forces = output["energy"], output["forces"]

    return LoxodynamicsResult(
        final_state=state,
        iterations=iterations,
        global_descriptors=torch.stack(global_samples),
        skewencoder=skewencoder,
    )
