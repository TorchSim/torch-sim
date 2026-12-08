import pytest
import torch

import torch_sim as ts
from tests.conftest import DEVICE
from tests.enhanced_sampling.conftest import HarmonicModel, RecordingReporter
from torch_sim.enhanced_sampling.boxed_md import run_boxed_md
from torch_sim.enhanced_sampling.loxodynamics import (
    PairDistanceDescriptor,
    run_loxodynamics,
)
from torch_sim.enhanced_sampling.skewencoder import SkewencoderConfig
from torch_sim.integrators.nvt import nvt_langevin_init


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("stale_md_state", [False, True])
@pytest.mark.parametrize("runner", ["boxed_md", "loxodynamics"])
def test_unbiased_steps_match_integrate(
    water_state: ts.SimState,
    reporter: RecordingReporter,
    runner: str,
    dtype: torch.dtype,
    *,
    stale_md_state: bool,
) -> None:
    """Without a boundary or wall, both runners step exactly like integrate."""
    water_state = water_state.to(dtype=dtype)
    model = HarmonicModel(water_state.positions.clone() + 0.2, k=2.0, dtype=dtype)
    # values whose unit conversions round differently in float32 if reordered
    settings = {"timestep": 0.003, "temperature": 123.4, "gamma": 20.0, "seed": 3}
    if stale_md_state:
        # momenta to keep, but energy and forces as if from another model
        water_state.rng = 0
        water_state = nvt_langevin_init(water_state, model, kT=0.03)
        water_state.forces = torch.zeros_like(water_state.forces)
        water_state.energy = torch.zeros_like(water_state.energy)
    input_state = water_state.clone()
    if runner == "boxed_md":
        # with i_samp > n_steps no window ever closes, so no floor is placed
        run_boxed_md(
            water_state,
            model,
            n_steps=12,
            i_samp=13,
            trajectory_reporter=reporter,
            **settings,
        )
    else:
        run_loxodynamics(
            water_state,
            model,
            PairDistanceDescriptor(torch.tensor([[0, 1], [0, 2], [1, 2]], device=DEVICE)),
            n_steps=12,
            segment_steps=12,
            kappa=1.0,
            min_local_samples=3,
            skewencoder_config=SkewencoderConfig(input_dim=3, hidden_dims=(4,)),
            trajectory_reporter=reporter,
            **settings,
        )
    # the caller's state is copied, not advanced or reseeded
    assert torch.equal(water_state.positions, input_state.positions)
    rng, input_rng = water_state._rng, input_state._rng  # noqa: SLF001
    if input_rng is None:
        assert rng is None
    else:
        assert torch.equal(rng.get_state(), input_rng.get_state())

    water_state.rng = settings.pop("seed")
    expected = ts.integrate(
        water_state, model, integrator=ts.Integrator.nvt_langevin, n_steps=12, **settings
    )
    energy = reporter.states[0].energy.item()
    assert energy == pytest.approx(0.36, rel=10 * torch.finfo(dtype).eps)
    final = reporter.states[-1]
    for attr in ("positions", "momenta", "forces", "energy"):
        assert torch.equal(getattr(final, attr), getattr(expected, attr)), attr
