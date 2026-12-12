from typing import Any

import pytest
import torch
from scipy.stats import skew

from tests.conftest import DTYPE
from torch_sim.enhanced_sampling.skewencoder import (
    Skewencoder,
    SkewencoderConfig,
    skewness,
)


def _encoder(**kwargs: Any) -> Skewencoder:
    config = SkewencoderConfig(input_dim=4, hidden_dims=(8, 4), batch_size=16, **kwargs)
    return Skewencoder(config).to(DTYPE)


def _data() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(3)
    scale = torch.tensor([1.0, 2.0, 0.5, 3.0], dtype=DTYPE)
    global_x = torch.randn(64, 4, generator=gen, dtype=DTYPE) * scale + 4
    local_x = torch.randn(20, 4, generator=gen, dtype=DTYPE).pow(2) + 4
    return global_x, local_x


@pytest.mark.parametrize(
    "values",
    [[-2.0, -1.0, 0.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0, 10.0], [-1.0, -1, -1, -10, 2]],
    ids=["symmetric", "right-tail", "left-tail"],
)
def test_skewness_matches_scipy(values: list[float]) -> None:
    """Sample skewness equals scipy's biased estimator and is differentiable."""
    tensor = torch.tensor(values, dtype=DTYPE, requires_grad=True)
    assert skewness(tensor).item() == pytest.approx(skew(values, bias=True), abs=1e-14)
    torch.testing.assert_close(
        skewness(tensor * 1e-8), skewness(tensor), rtol=0, atol=1e-14
    )
    assert torch.autograd.gradcheck(skewness, (tensor,))


def test_constant_skewness() -> None:
    """A constant batch with an inexact mean has no skew or gradient."""
    values = torch.full((7,), 0.1, dtype=torch.float32, requires_grad=True)
    result = skewness(values)
    assert result == 0
    assert torch.equal(torch.autograd.grad(result, values)[0], torch.zeros_like(values))


def test_config_and_activation_validation() -> None:
    """Reject invalid optimization settings, counts, samples and activations."""
    for name in ("alpha", "learning_rate", "weight_decay", "min_delta"):
        with pytest.raises(ValueError, match=name):
            _encoder(**{name: torch.nan})
    with pytest.raises(ValueError, match="hidden_dims"):
        SkewencoderConfig(input_dim=4, hidden_dims=(4, 0))
    for name in ("input_dim", "max_epochs", "patience", "batch_size"):
        minimum = 3 if name == "batch_size" else 1
        for invalid_count in (0, 3.5, torch.nan):
            settings: dict[str, Any] = {"input_dim": 4, name: invalid_count}
            with pytest.raises(ValueError, match=f"{name}=.* must be >= {minimum}"):
                SkewencoderConfig(**settings)
    with pytest.raises(ValueError, match=r"batch_size=2 must be >= 3"):
        SkewencoderConfig(input_dim=4, batch_size=2)
    global_x, local_x = _data()
    encoder = _encoder()
    with pytest.raises(ValueError, match=r"n_local=2 must be >= 3"):
        encoder.fit(global_x, local_x[:2])
    assert encoder.std.eq(1).all()  # rejected before the scalings change
    for invalid in (global_x[:0], global_x[:, :1], global_x * torch.nan):
        with pytest.raises(ValueError, match="global_x"):
            encoder.fit(invalid, local_x)
    assert encoder.std.eq(1).all()
    with torch.no_grad():
        next(encoder.parameters()).fill_(torch.nan)
    with pytest.raises(ValueError, match="Non-finite skewencoder loss"):
        encoder.fit(global_x, local_x)
    for activation in ("RReLU", "ShiftedSoftplus", "Linear", "MultiheadAttention", "GLU"):
        with pytest.raises(ValueError, match=r"not an elementwise torch\.nn activation"):
            SkewencoderConfig(input_dim=4, activation=activation)


def test_loss_terms() -> None:
    """The loss is reconstruction MSE plus alpha times softplus(-skew^2)."""
    model = _encoder(alpha=0.7)
    global_x, local_x = _data()
    model.mean.fill_(4.0)
    model.std.fill_(2.0)
    model.latent_center.fill_(0.3)
    model.latent_half_range.fill_(0.5)
    total, reconstruction, skew_loss = model.loss(global_x, local_x)
    target = (global_x - 4.0) / 2.0
    expected_recon = (model.decoder(model.encoder(target)) - target).pow(2).mean()
    latent = model.encoder((local_x - 4.0) / 2.0)
    # skewness is shift and scale invariant, but rescaling the latent changes its
    # rounding by up to ~2e-14 relative, so take it of the scaled latent loss() uses
    expected_skew = torch.log1p(torch.exp(-skewness((latent - 0.3) / 0.5).pow(2)))
    torch.testing.assert_close(reconstruction, expected_recon, rtol=1e-14, atol=0)
    # log1p(exp(x)) and softplus(x) agree to within one ulp here
    torch.testing.assert_close(skew_loss, expected_skew, rtol=1e-15, atol=0)
    torch.testing.assert_close(total, reconstruction + 0.7 * skew_loss)
    # the forward pass standardizes raw descriptors and scales the latent
    torch.testing.assert_close(model(local_x), (latent - 0.3) / 0.5)
    assert model(local_x).shape == (20, 1)


@pytest.mark.parametrize(
    ("patience", "min_delta", "n_epochs", "stopped_early"),
    [(100, 1e-6, 12, False), (2, 1e9, 3, True)],  # first epoch always improves
    ids=["max-epochs", "early-stop"],
)
def test_fit(
    monkeypatch: pytest.MonkeyPatch,
    patience: int,
    min_delta: float,
    n_epochs: int,
    *,
    stopped_early: bool,
) -> None:
    """fit sets both scalings, lowers the loss and reports its final state."""
    torch.manual_seed(0)
    settings: dict[str, Any] = {"learning_rate": 0.01, "weight_decay": 0.02}
    model = _encoder(max_epochs=12, patience=patience, min_delta=min_delta, **settings)
    initial = {key: val.clone() for key, val in model.state_dict().items()}
    global_x, local_x = _data()
    adam_kwargs: list[dict] = []
    adam = torch.optim.Adam

    def spy_adam(params: Any, **kwargs: Any) -> torch.optim.Adam:
        adam_kwargs.append(kwargs)
        return adam(params, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", spy_adam)
    loss_sizes: list[tuple[int, int]] = []
    real_loss = Skewencoder.loss

    def spy_loss(
        self: Skewencoder, global_x: torch.Tensor, local_x: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        loss_sizes.append((len(global_x), len(local_x)))
        return real_loss(self, global_x, local_x)

    monkeypatch.setattr(Skewencoder, "loss", spy_loss)
    # Non-leaf inputs may have a graph that cannot be replayed across minibatches.
    samples = global_x.requires_grad_() * 1.0
    report = model.fit(
        samples, local_x.requires_grad_(), generator=torch.Generator().manual_seed(1)
    )
    assert global_x.grad is local_x.grad is None
    assert not any(buffer.requires_grad for buffer in model.buffers())
    assert adam_kwargs == [{"lr": 0.01, "weight_decay": 0.02}]
    # Adam updates every weight, the decoder's included
    for key, value in model.named_parameters():
        assert not torch.equal(value, initial[key]), key
    # each epoch: 4 steps on 16 global and 16 local samples, then the full sets
    # for early stopping and the report
    assert loss_sizes == ([(16, 16)] * 4 + [(64, 20)]) * n_epochs

    torch.testing.assert_close(model.mean, global_x.mean(dim=0), rtol=0, atol=0)
    torch.testing.assert_close(model.std, global_x.std(dim=0, unbiased=False))
    with torch.no_grad():
        latent = model(global_x)
    # the latent of the global samples spans exactly [-1, 1]
    torch.testing.assert_close(latent.min(), torch.tensor(-1.0, dtype=DTYPE))
    torch.testing.assert_close(latent.max(), torch.tensor(1.0, dtype=DTYPE))
    # the generator alone fixes the minibatch order
    torch.manual_seed(5)
    replay = _encoder(max_epochs=12, patience=patience, min_delta=min_delta, **settings)
    replay.load_state_dict(initial)
    replay.fit(global_x, local_x, generator=torch.Generator().manual_seed(1))
    for key, value in model.state_dict().items():
        assert torch.equal(replay.state_dict()[key], value), key
    assert (report.n_epochs, report.stopped_early) == (n_epochs, stopped_early)
    with torch.no_grad():
        loss, recon, skew_loss = model.loss(global_x, local_x)
        assert report.loss == loss.item()
        assert (report.reconstruction_loss, report.skew_loss) == (
            recon.item(),
            skew_loss.item(),
        )
        local = model(local_x)
        assert report.local_mean == local.mean().item()
        assert report.local_std == local.std(unbiased=False).item()
        assert report.local_skewness == skewness(local).item()
    if n_epochs == 12:
        # an untrained encoder with the same standardization reconstructs worse
        torch.manual_seed(0)
        untrained = _encoder()
        untrained.mean.copy_(model.mean)
        untrained.std.copy_(model.std)
        with torch.no_grad():
            assert report.loss < untrained.loss(global_x, local_x)[0].item()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@torch.no_grad()
def test_fit_constant_descriptor_is_not_amplified(dtype: torch.dtype) -> None:
    """A descriptor fixed to round-off stays near zero; all fixed collapse the latent."""
    global_x, _ = _data()
    global_x = global_x.to(dtype)
    one_ulp = torch.nextafter(
        torch.tensor(1.5, dtype=dtype), torch.tensor(2.0, dtype=dtype)
    )
    global_x[:, 1] = torch.where(torch.arange(64) % 2 == 0, 1.5, one_ulp)
    model = _encoder(max_epochs=2).to(dtype)
    report = model.fit(global_x, global_x[-20:])
    noise_floor = torch.finfo(dtype).eps ** 0.5 * 2.5
    assert model.std[1].item() == pytest.approx(noise_floor, rel=1e-6)
    assert model.standardize(global_x)[:, 1].abs().max() < 1e-3
    assert all(torch.isfinite(param).all() for param in model.parameters())
    assert torch.isfinite(torch.tensor(report.loss))
    # with every descriptor fixed the latent has no range to scale up
    global_x[:] = global_x[0]
    with pytest.raises(ValueError, match="maps all 64 global samples to the latent"):
        model.fit(global_x, global_x[-20:])
