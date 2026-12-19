from __future__ import annotations

import traceback
from importlib.metadata import version

import pytest
from packaging.version import Version

from tests.conftest import DEVICE, ignore_import_warnings
from tests.models.conftest import make_validate_model_outputs_test


with ignore_import_warnings(
    "The opentelemetry._logs module is deprecated",
    "pkg_resources is deprecated as an API",  # torchtnt
    # ray 2.61, resolved at the fairchem-core 2.20 floor
    "Using extra keyword arguments on `Field` is deprecated",
) as warning_marks:
    try:
        from huggingface_hub.utils._auth import get_token

        from torch_sim.models.fairchem import FairChemModel

        fairchem_version = Version(version("fairchem-core"))
        _IMPORT_ERROR: str | None = None
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
        _IMPORT_ERROR = traceback.format_exc()

pytestmark = [
    pytest.mark.skipif(
        _IMPORT_ERROR is not None, reason=f"FairChem not installed: {_IMPORT_ERROR}"
    ),
    *warning_marks,
]


@pytest.fixture
def eqv2_uma_model_pbc() -> FairChemModel:
    """UMA model for periodic boundary condition systems."""
    return FairChemModel(model="uma-s-1p1", task_name="omat", device=DEVICE)


# Remove when the minimum supported fairchem-core reaches 2.27.
test_fairchem_uma_model_outputs = pytest.mark.xfail(
    _IMPORT_ERROR is None and fairchem_version < Version("2.27"),
    raises=RuntimeError,
    strict=True,
    reason="fairchem-core < 2.27 reads state.pbc as one (3,) row, fixed in "
    "https://github.com/facebookresearch/fairchem/pull/2421",
)(
    pytest.mark.skipif(
        _IMPORT_ERROR is not None or get_token() is None,
        reason="Requires HuggingFace authentication for UMA model access",
    )(make_validate_model_outputs_test(model_fixture_name="eqv2_uma_model_pbc"))
)
