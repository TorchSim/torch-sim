"""The MACE model, which lives in https://github.com/ACEsuit/mace."""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from mace.calculators.mace_torchsim import MaceTorchSimModel as MaceModel
except ImportError as exc:
    _warn_import_failure("MACE")

    class MaceModel(_ImportFailedModel):
        """Placeholder that raises the MACE ImportError when used."""

        import_error = exc
