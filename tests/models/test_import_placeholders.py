import importlib
import warnings

import pytest

from torch_sim.models.interface import _ImportFailedModel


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
    """Missing extras warn on import and their placeholders raise the import error."""
    with warnings.catch_warnings():  # the module warns when its extra is missing
        warnings.simplefilter("ignore", UserWarning)
        module = importlib.import_module(f"torch_sim.models.{module_name}")
    if not issubclass(getattr(module, class_name), _ImportFailedModel):
        pytest.skip(f"{module_name} extra is installed")
    with pytest.warns(UserWarning, match="import failed: Traceback"):
        module = importlib.reload(module)
    model_cls = getattr(module, class_name)
    assert isinstance(model_cls.import_error, ImportError)
    for args, kwargs in [((), {}), (("model-name", "cpu"), {}), ((), {"model": "x"})]:
        with pytest.raises(ImportError) as exc_info:
            model_cls(*args, **kwargs)
        assert exc_info.value is model_cls.import_error
    with pytest.raises(ImportError) as exc_info:
        model_cls.from_compiled_model("model.pt2")
    assert exc_info.value is model_cls.import_error
