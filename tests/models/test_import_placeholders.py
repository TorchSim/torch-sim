import importlib
import inspect
import warnings

import pytest


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("fairchem", "FairChemModel"),
        ("mace", "MaceModel"),
        ("mattersim", "MatterSimModel"),
        ("metatomic", "MetatomicModel"),
        ("nequip_framework", "NequIPFrameworkModel"),
        ("nequix", "NequixModel"),
        ("orb", "OrbModel"),
        ("sevennet", "SevenNetModel"),
    ],
)
def test_placeholder_raises_import_error(module_name: str, class_name: str) -> None:
    """Placeholders for missing extras raise the import error for any call signature."""
    with warnings.catch_warnings():  # the module warns when its extra is missing
        warnings.simplefilter("ignore", UserWarning)
        module = importlib.import_module(f"torch_sim.models.{module_name}")
    model_cls = getattr(module, class_name)
    # only placeholders take the import error as a keyword
    if "_err" not in inspect.signature(model_cls.__init__).parameters:
        pytest.skip(f"{module_name} extra is installed")
    for args in [(), ("model-name",), ("model-name", "cpu")]:
        with pytest.raises(ImportError):
            model_cls(*args)
