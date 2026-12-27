"""The FairChem model, which lives in https://github.com/facebookresearch/fairchem."""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from fairchem.core.calculate.torchsim_interface import FairChemModel
except ImportError as exc:
    _warn_import_failure("FairChem")

    class FairChemModel(_ImportFailedModel):
        """Placeholder that raises the FairChem ImportError when used."""

        import_error = exc
