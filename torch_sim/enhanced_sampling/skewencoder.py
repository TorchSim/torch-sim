"""Skewencoder: an autoencoder with a 1-D latent and a skewness loss.

The Skewencoder learns a one-dimensional latent collective variable from
structural descriptors. Its loss adds to the reconstruction error on all
descriptors seen so far (the *global* set) a term rewarding a large skewness of
the latent over the most recent segment (the *local* set); Loxodynamics reads
that skewness to pick a biasing direction. A pure-PyTorch adaptation of the
reference ``skewencoder`` package (MIT), keeping its architecture and the
``log(1 + exp(-skew^2))`` loss.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch
from torch import nn


# fewest samples with a nonzero skewness: that of one or two samples is always zero
MIN_SKEWNESS_SAMPLES = 3
# The wall must give identical forces on repeated evaluations of a configuration.
_ELEMENTWISE_ACTIVATIONS = {
    "CELU",
    "ELU",
    "GELU",
    "LeakyReLU",
    "Mish",
    "ReLU",
    "SELU",
    "SiLU",
    "Sigmoid",
    "Softplus",
    "Softsign",
    "Tanh",
}


@dataclass(frozen=True)
class SkewencoderConfig:
    """Architecture and training settings of a :class:`Skewencoder`.

    Attributes:
        input_dim: Number of input descriptors.
        hidden_dims: Encoder hidden widths; the decoder mirrors them. The
            default ``(90, 40, 20, 5)`` follows the reference architecture.
        activation: Name of a ``torch.nn`` activation module. Defaults to
            ``"Softplus"``; the reference's shifted softplus differs only by a
            constant that the next layer's bias absorbs.
        alpha: Weight of the skewness loss.
        weight_decay: Adam L2 weight decay.
        learning_rate: Adam learning rate.
        batch_size: Minibatch size of the reconstruction term; each training
            step pairs it with a random minibatch of up to this many local
            samples for the skewness term. At least 3, since the skewness of
            one or two samples is zero and gives the skewness loss no gradient.
        max_epochs: Maximum epochs per :meth:`Skewencoder.fit` call.
        patience: Epochs without a loss decrease of more than ``min_delta``
            before training stops.
        min_delta: Smallest loss decrease that counts as progress.
    """

    input_dim: int
    hidden_dims: tuple[int, ...] = (90, 40, 20, 5)
    activation: str = "Softplus"
    alpha: float = 0.1
    weight_decay: float = 2.0e-5
    learning_rate: float = 1.0e-3
    batch_size: int = 128
    max_epochs: int = 200
    patience: int = 10
    min_delta: float = 1.0e-6

    def __post_init__(self) -> None:
        """Validate the activation name and the counts."""
        if self.activation not in _ELEMENTWISE_ACTIVATIONS:
            raise ValueError(
                f"{self.activation=} is not an elementwise torch.nn activation"
            )
        for name in ("input_dim", "max_epochs", "patience", "batch_size"):
            value = getattr(self, name)
            minimum = MIN_SKEWNESS_SAMPLES if name == "batch_size" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name}={value} must be >= {minimum} and an integer")
        if any(type(width) is not int or width < 1 for width in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive widths")
        if not 0 < self.learning_rate < math.inf:
            raise ValueError("learning_rate must be finite and positive")
        for name in ("alpha", "weight_decay", "min_delta"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and nonnegative")


def _mlp(dims: list[int], activation: str) -> nn.Sequential:
    """Linear layers over ``dims`` with ``activation`` between them, not after."""
    layers: list[nn.Module] = []
    for idx, (d_in, d_out) in enumerate(itertools.pairwise(dims)):
        if idx:
            layers.append(getattr(nn, activation)())
        layers.append(nn.Linear(d_in, d_out))
    return nn.Sequential(*layers)


def skewness(values: torch.Tensor) -> torch.Tensor:
    """Differentiable (biased) sample skewness ``mean(c^3) / mean(c^2)^1.5``.

    Args:
        values: Samples of any shape, flattened.

    Returns:
        Scalar skewness; ``c`` are the values minus their mean.
    """
    # Shift first so a constant float32 input centers exactly to zero.
    values = values.flatten()
    shifted = values - values[0]
    centered = shifted - shifted.mean()
    scale = centered.abs().amax().detach()
    normalized = centered / scale.masked_fill(scale == 0, 1)
    variance = normalized.square().mean()
    return normalized.pow(3).mean() / variance.masked_fill(variance == 0, 1).pow(1.5)


@dataclass
class SkewencoderTrainingReport:
    """Outcome of one :meth:`Skewencoder.fit` call (losses after the last epoch)."""

    n_epochs: int
    stopped_early: bool
    loss: float
    reconstruction_loss: float
    skew_loss: float
    local_mean: float
    local_std: float
    local_skewness: float


class Skewencoder(nn.Module):
    """Autoencoder with a one-dimensional bottleneck and built-in scalings.

    :meth:`fit` sets two scalings from the global descriptors, stored as
    buffers so they travel with ``state_dict``: the per-descriptor ``mean`` and
    ``std`` that standardize the input, and the ``latent_center`` and
    ``latent_half_range`` that map the latent of those descriptors onto
    [-1, 1], as in the reference implementation. The forward pass takes raw
    descriptors and returns that scaled latent, which anchors the otherwise
    arbitrary scale of the bottleneck between retrainings.

    Args:
        config: The :class:`SkewencoderConfig`.
    """

    mean: torch.Tensor
    std: torch.Tensor
    latent_center: torch.Tensor
    latent_half_range: torch.Tensor

    def __init__(self, config: SkewencoderConfig) -> None:
        """Build the encoder and the mirrored decoder."""
        super().__init__()
        self.config = config
        dims = [config.input_dim, *config.hidden_dims, 1]
        self.encoder = _mlp(dims, config.activation)
        self.decoder = _mlp(dims[::-1], config.activation)
        self.register_buffer("mean", torch.zeros(config.input_dim))
        self.register_buffer("std", torch.ones(config.input_dim))
        self.register_buffer("latent_center", torch.zeros(()))
        self.register_buffer("latent_half_range", torch.ones(()))

    def standardize(self, x: torch.Tensor) -> torch.Tensor:
        """Standardize raw descriptors [..., input_dim]."""
        if x.shape[-1:] != self.mean.shape:
            raise ValueError(
                f"Expected {self.config.input_dim} features, got shape {tuple(x.shape)}"
            )
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map raw descriptors [n_samples, input_dim] to scaled latents [n_samples, 1]."""
        latent = self.encoder(self.standardize(x))
        return (latent - self.latent_center) / self.latent_half_range

    def loss(
        self, global_x: torch.Tensor, local_x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the total, reconstruction and skewness losses.

        ``loss = MSE(decoder(encoder(x)), x) + alpha * skew_loss`` on the standardized
        global descriptors ``x``, with
        ``skew_loss = log(1 + exp(-skewness(self(local_x))^2))``, all in
        standardized descriptor space. Weight decay is applied by the optimizer.
        """
        target = self.standardize(global_x)
        reconstruction = nn.functional.mse_loss(
            self.decoder(self.encoder(target)), target
        )
        return self._loss_terms(reconstruction, skewness(self(local_x)))

    def _loss_terms(
        self, reconstruction: torch.Tensor, skew: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Combine reconstruction error and the local skewness penalty."""
        skew_loss = nn.functional.softplus(-skew.square())
        return reconstruction + self.config.alpha * skew_loss, reconstruction, skew_loss

    @torch.enable_grad()
    def fit(
        self,
        global_x: torch.Tensor,
        local_x: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> SkewencoderTrainingReport:
        """Train with Adam, warm-starting the weights, and refit both scalings.

        Each epoch walks the shuffled global samples in minibatches of
        ``batch_size`` and pairs every one with ``min(batch_size, n_local)``
        local samples drawn without replacement, as in the reference. Early
        stopping and the returned losses use the full global and local sets.

        Args:
            global_x: Raw global descriptors [n_global, input_dim] for the
                reconstruction loss and the scalings.
            local_x: Raw local descriptors [n_local, input_dim] for the
                skewness loss.
            generator: Generator on ``global_x``'s device for the minibatch
                shuffling and the local minibatch draws. Defaults to the global
                generator.

        Returns:
            Training summary.

        Raises:
            ValueError: If there are fewer than 3 local samples, or if the
                trained encoder maps all global samples to one
                latent value (to round-off), which leaves no range to scale.
        """
        # Training samples are observations, even if a descriptor used autograd.
        global_x, local_x = global_x.detach(), local_x.detach()
        cfg = self.config
        for name, samples in (("global_x", global_x), ("local_x", local_x)):
            if (
                samples.ndim != 2
                or samples.shape[-1] != cfg.input_dim
                or not samples.numel()
            ):
                raise ValueError(
                    f"{name} must have shape (n_samples >= 1, {cfg.input_dim})"
                )
            if not torch.isfinite(samples).all():
                raise ValueError(f"{name} must be finite")
        n_global, n_local = len(global_x), len(local_x)
        if n_local < MIN_SKEWNESS_SAMPLES:
            raise ValueError(f"{n_local=} must be >= {MIN_SKEWNESS_SAMPLES}")
        mean = global_x.mean(dim=0)
        # a descriptor that never changes has a std of pure round-off: floor it
        # well above that so the noise is not blown up to unit variance
        noise_floor = torch.finfo(global_x.dtype).eps ** 0.5 * (1 + mean.abs())
        self.mean.copy_(mean)
        self.std.copy_(global_x.std(dim=0, unbiased=False).clamp_min(noise_floor))
        optimizer = torch.optim.Adam(
            self.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        device = global_x.device
        best_loss, n_stale, n_epochs = math.inf, 0, 0
        while n_epochs < cfg.max_epochs and n_stale < cfg.patience:
            n_epochs += 1
            perm = torch.randperm(n_global, device=device, generator=generator)
            for batch in perm.split(cfg.batch_size):
                local_idx = torch.randperm(n_local, device=device, generator=generator)
                loss, _, _ = self.loss(
                    global_x[batch],
                    local_x[local_idx[: cfg.batch_size]],
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                loss, reconstruction, _ = self.loss(global_x, local_x)
                epoch_loss = loss.item()
            if not math.isfinite(epoch_loss):
                raise ValueError("Non-finite skewencoder loss")
            if best_loss - epoch_loss > cfg.min_delta:
                best_loss, n_stale = epoch_loss, 0
            else:
                n_stale += 1
        with torch.no_grad():
            latent = self.encoder(self.standardize(global_x))
            low, high = torch.aminmax(latent)
            center, half_range = (high + low) / 2, (high - low) / 2
            # the raw latent is O(1), so extremes that agree to within the
            # round-off of an O(1) number carry no direction to scale up
            if half_range <= torch.finfo(latent.dtype).eps ** 0.5 * (1 + center.abs()):
                raise ValueError(
                    f"the encoder maps all {len(global_x)} global samples to the "
                    f"latent {center.item():.6g} (half range {half_range.item():.3g})"
                )
            self.latent_center.copy_(center)
            self.latent_half_range.copy_(half_range)
            # Rescaling the latent leaves the last epoch's reconstruction unchanged.
            local = self(local_x).flatten()
            skew = skewness(local)
            loss, reconstruction, skew_loss = self._loss_terms(reconstruction, skew)
        return SkewencoderTrainingReport(
            n_epochs=n_epochs,
            stopped_early=n_stale >= cfg.patience,
            loss=loss.item(),
            reconstruction_loss=reconstruction.item(),
            skew_loss=skew_loss.item(),
            local_mean=local.mean().item(),
            local_std=local.std(unbiased=False).item(),
            local_skewness=skew.item(),
        )
