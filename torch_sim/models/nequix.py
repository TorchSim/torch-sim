"""Wrapper for Nequix models in TorchSim.

This module re-exports the nequix model's torch-sim integration for convenient
importing. The actual implementation is maintained in the nequix package.

References:
    - nequix Package: https://github.com/atomicarchitects/nequix

"""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from nequix.torch_sim import NequixTorchSimModel
except ImportError as exc:
    _warn_import_failure("Nequix")

    class NequixModel(_ImportFailedModel):
        """Placeholder that raises the Nequix ImportError when used."""

        import_error = exc
else:
    # Re-export with backward-compatible name
    class NequixModel(NequixTorchSimModel):
        """Nequix model wrapper for torch-sim."""
