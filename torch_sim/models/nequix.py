"""The Nequix model, which lives in https://github.com/atomicarchitects/nequix."""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from nequix.torch_sim import NequixTorchSimModel as NequixModel
except ImportError as exc:
    _warn_import_failure("Nequix")

    class NequixModel(_ImportFailedModel):
        """Placeholder that raises the Nequix ImportError when used."""

        import_error = exc
