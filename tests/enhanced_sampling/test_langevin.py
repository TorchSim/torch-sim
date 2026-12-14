from typing import Any

import pytest
import torch
from ase.build import molecule

import torch_sim as ts
from tests.conftest import DEVICE
from tests.enhanced_sampling.conftest import PAIRS, HarmonicModel, RecordingReporter
from torch_sim.enhanced_sampling import PairDistanceDescriptor, run_loxodynamics
from torch_sim.enhanced_sampling.skewencoder import SkewencoderConfig
from torch_sim.integrators.nvt import nvt_langevin_init


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("start", ["sim_state", "stale_md_state", "ase_atoms"])
@pytest.mark.parametrize(
    ("runner", "stride"),
    [("bxd_langevin", 1), ("loxodynamics", 1), ("loxodynamics", 6), ("loxodynamics", 13)],
)
def test_unbiased_steps_match_integrate(
    water_state: ts.SimState,
    reporter: RecordingReporter,
    runner: str,
    stride: int,
    dtype: torch.dtype,
    start: str,
) -> None:
    """Without a floor or wall, BXDE and Loxodynamics step exactly like nvt_langevin."""
    water_state = water_state.to(dtype=dtype)
    model = HarmonicModel(water_state.positions + 0.2, k=2.0, dtype=dtype)
    # values whose unit conversions round differently in float32 if reordered
    settings: dict[str, Any] = {"timestep": 0.003, "temperature": 123.4, "gamma": 20.0}
    if start == "stale_md_state":
        # momenta to keep, but energy and forces as if from another model
        water_state.rng = 0
        water_state = nvt_langevin_init(water_state, model, kT=0.03)
        water_state.forces = torch.zeros_like(water_state.forces)
        water_state.energy = torch.zeros_like(water_state.energy)
    water_state.rng = torch.Generator(DEVICE).manual_seed(3)
    input_state = water_state.clone()
    # an ASE input carries no generator: both runs draw their seed from torch's
    system = molecule("H2O") if start == "ase_atoms" else water_state
    torch.manual_seed(0)
    run: dict[str, Any] = {**settings, "trajectory_reporter": reporter, "n_steps": 12}
    if runner == "bxd_langevin":
        # with window_steps > n_steps no window ever closes, so no floor is placed
        returned = ts.integrate(
            system, model, integrator=ts.Integrator.bxd_langevin, window_steps=13, **run
        )
    else:
        returned = run_loxodynamics(
            system,
            model,
            PairDistanceDescriptor(PAIRS),
            segment_steps=12,
            sample_stride=stride,
            global_buffer_capacity=max(1, 12 // stride),
            kappa=1.0,
            skewencoder_config=SkewencoderConfig(input_dim=3, hidden_dims=(4,)),
            **run,
        )
        assert not returned.iterations
        assert returned.global_descriptors.shape == (12 // stride, 3)
        returned = returned.final_state
    # the caller's state is copied, not advanced or reseeded
    assert torch.equal(water_state.positions, input_state.positions)
    assert torch.equal(water_state.rng.get_state(), input_state.rng.get_state())

    torch.manual_seed(0)
    expected = ts.integrate(
        system, model, integrator=ts.Integrator.nvt_langevin, n_steps=12, **settings
    )
    assert torch.equal(returned.rng.get_state(), expected.rng.get_state())
    energy = reporter.states[0].energy.item()
    assert energy == pytest.approx(0.36, rel=10 * torch.finfo(dtype).eps)
    assert reporter.steps == list(range(13))
    for attr in ("positions", "momenta", "forces", "energy"):
        for final in (returned, reporter.states[-1]):
            assert torch.equal(getattr(final, attr), getattr(expected, attr)), attr
