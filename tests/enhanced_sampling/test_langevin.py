import pytest
import torch

import torch_sim as ts
from tests.enhanced_sampling.conftest import HarmonicModel, RecordingReporter
from torch_sim.enhanced_sampling.boxed_md import run_boxed_md
from torch_sim.enhanced_sampling.loxodynamics import (
    PairDistanceDescriptor,
    run_loxodynamics,
)
from torch_sim.enhanced_sampling.skewencoder import SkewencoderConfig


@pytest.mark.parametrize("runner", ["boxed_md", "loxodynamics"])
def test_unbiased_steps_match_integrate(
    water_state: ts.SimState, reporter: RecordingReporter, runner: str
) -> None:
    """Without a boundary or wall, both runners step exactly like integrate."""
    model = HarmonicModel(water_state.positions.clone(), k=2.0)
    settings = {"timestep": 0.002, "temperature": 500.0, "gamma": 20.0, "seed": 3}
    input_positions = water_state.positions.clone()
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
            PairDistanceDescriptor(torch.tensor([[0, 1], [0, 2], [1, 2]])),
            n_steps=12,
            segment_steps=12,
            kappa=1.0,
            min_local_samples=2,
            skewencoder_config=SkewencoderConfig(input_dim=3, hidden_dims=(4,)),
            trajectory_reporter=reporter,
            **settings,
        )
    # the caller's state is copied, not advanced or reseeded
    assert torch.equal(water_state.positions, input_positions)
    assert water_state._rng is None  # noqa: SLF001

    water_state.rng = settings.pop("seed")
    expected = ts.integrate(
        water_state, model, integrator=ts.Integrator.nvt_langevin, n_steps=12, **settings
    )
    final = reporter.states[-1]
    for attr in ("positions", "momenta", "forces", "energy"):
        assert torch.equal(getattr(final, attr), getattr(expected, attr)), attr
