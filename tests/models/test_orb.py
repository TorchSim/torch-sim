from __future__ import annotations

import traceback

import pytest

from tests.conftest import DEVICE, ignore_import_warnings
from tests.models.conftest import (
    make_model_calculator_consistency_test,
    make_validate_model_outputs_test,
)
from torch_sim.testing import SIMSTATE_GENERATORS, ModelTolerance


with ignore_import_warnings(
    "The 'safety_factor' argument to estimate_max_neighbors",
    "Setting global torch default dtype",  # pretrained loaders
) as warning_marks:
    try:
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator

        from torch_sim.models.orb import OrbModel

        _IMPORT_ERROR: str | None = None
    except ImportError:
        _IMPORT_ERROR = traceback.format_exc()

pytestmark = [
    pytest.mark.skipif(
        _IMPORT_ERROR is not None, reason=f"ORB not installed: {_IMPORT_ERROR}"
    ),
    *warning_marks,
]


@pytest.fixture
def orbv3_conservative_inf_omat_model() -> OrbModel:
    orb_ff, atoms_adapter = pretrained.orb_v3_conservative_inf_omat(
        device=DEVICE, precision="float32-high"
    )
    return OrbModel(orb_ff, atoms_adapter, device=DEVICE)


@pytest.fixture
def orbv3_direct_20_omat_model() -> OrbModel:
    orb_ff, atoms_adapter = pretrained.orb_v3_direct_20_omat(
        device=DEVICE, precision="float32-high"
    )
    return OrbModel(orb_ff, atoms_adapter, device=DEVICE)


@pytest.fixture
def orbv3_conservative_inf_omat_calculator() -> ORBCalculator:
    """Create an ORBCalculator for the pretrained model."""
    orb_ff, atoms_adapter = pretrained.orb_v3_conservative_inf_omat(
        device=DEVICE, precision="float32-high"
    )
    return ORBCalculator(model=orb_ff, atoms_adapter=atoms_adapter, device=DEVICE)


@pytest.fixture
def orbv3_direct_20_omat_calculator() -> ORBCalculator:
    """Create an ORBCalculator for the pretrained model."""
    orb_ff, atoms_adapter = pretrained.orb_v3_direct_20_omat(
        device=DEVICE, precision="float32-high"
    )
    return ORBCalculator(model=orb_ff, atoms_adapter=atoms_adapter, device=DEVICE)


test_orb_conservative_consistency = make_model_calculator_consistency_test(
    test_name="orbv3_conservative_inf_omat",
    model_fixture_name="orbv3_conservative_inf_omat_model",
    calculator_fixture_name="orbv3_conservative_inf_omat_calculator",
    sim_state_names=tuple(SIMSTATE_GENERATORS.keys()),
    energy_rtol=ModelTolerance.LOOSE,
    energy_atol=ModelTolerance.LOOSE,
)

test_orb_direct_consistency = make_model_calculator_consistency_test(
    test_name="orbv3_direct_20_omat",
    model_fixture_name="orbv3_direct_20_omat_model",
    calculator_fixture_name="orbv3_direct_20_omat_calculator",
    sim_state_names=tuple(SIMSTATE_GENERATORS.keys()),
    energy_rtol=ModelTolerance.LOOSE,
    energy_atol=ModelTolerance.LOOSE,
)

# Remove once orb-models ships per-system pbc and the extra requires that release
_needs_upstream_pbc = pytest.mark.xfail(
    raises=RuntimeError,
    strict=True,
    reason="orb-models reads state.pbc as one (3,) row, fixed in https://github.com/orbital-materials/orb-models/pull/183",
)


test_validate_conservative_model_outputs = _needs_upstream_pbc(
    make_validate_model_outputs_test(
        model_fixture_name="orbv3_conservative_inf_omat_model",
    )
)


test_validate_direct_model_outputs = pytest.mark.xfail(
    reason=(
        "Upstream ORB direct model shows batch-dependent leakage; "
        "see https://github.com/orbital-materials/orb-models/issues/159"
    ),
    strict=False,
)(make_validate_model_outputs_test(model_fixture_name="orbv3_direct_20_omat_model"))
