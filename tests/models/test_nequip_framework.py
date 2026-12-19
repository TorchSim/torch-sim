from __future__ import annotations

import traceback
import urllib.request
from pathlib import Path

import pytest

from tests.conftest import DEVICE
from tests.models.conftest import (
    download_with_retry,
    make_model_calculator_consistency_test,
    make_validate_model_outputs_test,
)
from torch_sim.testing import SIMSTATE_BULK_GENERATORS, ModelTolerance


try:
    from nequip.integrations.ase import NequIPCalculator
    from nequip.scripts.compile import main

    from torch_sim.models.nequip_framework import NequIPFrameworkModel

    _IMPORT_ERROR: str | None = None
except ImportError:
    _IMPORT_ERROR = traceback.format_exc()

pytestmark = pytest.mark.skipif(
    _IMPORT_ERROR is not None, reason=f"nequip not installed: {_IMPORT_ERROR}"
)


# Cache directory for compiled models (under tests/ for easy cleanup)
NEQUIP_CACHE_DIR = Path(__file__).parent.parent / ".cache" / "nequip_compiled_models"

# Zenodo URL for NequIP-OAM-S model (more reliable than nequip.net for CI)
NEQUIP_OAM_S_ZENODO_URL = (
    "https://zenodo.org/records/18775904/files/NequIP-OAM-S-0.1.nequip.zip?download=1"
)
NEQUIP_OAM_S_ZIP_NAME = "NequIP-OAM-S-0.1.nequip.zip"


def _compile_nequip_model(target: str) -> Path:
    """Compile the NequIP-OAM-S model for ``target``, caching download and output."""
    NEQUIP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = (
        NEQUIP_CACHE_DIR
        / f"mir-group__NequIP-OAM-S__0.1__{DEVICE.type}_{target}.nequip.pt2"
    )
    if not output_path.exists():
        zip_path = NEQUIP_CACHE_DIR / NEQUIP_OAM_S_ZIP_NAME
        if not zip_path.exists():
            download_with_retry(
                urllib.request.urlretrieve,  # noqa: S310 - fixed Zenodo HTTPS URL
                url=NEQUIP_OAM_S_ZENODO_URL,
                filename=zip_path,
            )
        main(
            args=[
                str(zip_path),
                str(output_path),
                "--mode",
                "aotinductor",
                "--device",
                DEVICE.type,
                "--target",
                target,
            ]
        )
    return output_path


@pytest.fixture(scope="session")
def nequip_model() -> NequIPFrameworkModel:
    """Create an NequIPModel wrapper for the pretrained model."""
    return NequIPFrameworkModel.from_compiled_model(
        _compile_nequip_model("batch"),
        device=DEVICE,
        chemical_species_to_atom_type_map=True,  # Use identity mapping without warning
    )


@pytest.fixture(scope="session")
def nequip_calculator() -> NequIPCalculator:
    """Create an NequIPCalculator for the pretrained model."""
    return NequIPCalculator.from_compiled_model(
        str(_compile_nequip_model("ase")),
        device=DEVICE,
        chemical_species_to_atom_type_map=True,  # Use identity mapping without warning
    )


# Remove once nequip ships per-system pbc and the extra requires that release
_needs_upstream_pbc = pytest.mark.xfail(
    raises=RuntimeError,
    strict=True,
    reason="nequip reads state.pbc as one (3,) row, fixed in https://github.com/mir-group/nequip/pull/624",
)


# NOTE: skip molecule sim states as stress in NequIP gave inf.
test_nequip_consistency = _needs_upstream_pbc(
    make_model_calculator_consistency_test(
        test_name="nequip",
        model_fixture_name="nequip_model",
        calculator_fixture_name="nequip_calculator",
        sim_state_names=tuple(SIMSTATE_BULK_GENERATORS.keys()),
        energy_atol=ModelTolerance.LOOSE,
    )
)

test_nequip_model_outputs = _needs_upstream_pbc(
    make_validate_model_outputs_test(model_fixture_name="nequip_model")
)
