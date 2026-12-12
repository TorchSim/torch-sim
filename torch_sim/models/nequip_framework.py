"""Wrapper for NequIP-Allegro models in TorchSim.

This module re-exports the NequIP framework's torch-sim integration for convenient
importing. The actual implementation is maintained in the NequIP package.

References:
    - NequIP Package: https://github.com/mir-group/nequip
"""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from nequip.integrations.torchsim import NequIPTorchSimCalc
except ImportError as exc:
    _warn_import_failure("NequIP")

    class NequIPFrameworkModel(_ImportFailedModel):
        """Placeholder that raises the NequIP ImportError when used."""

        import_error = exc
else:
    # Re-export with backward-compatible name
    class NequIPFrameworkModel(NequIPTorchSimCalc):
        """NequIP model framework wrapper for torch-sim.

        NOTE: NequIPFrameworkModel.dtype is always set to torch.float64.
        The AOTInductor may actually contain a different dtype but the
        model will cast to the correct dtype internally.
        """
