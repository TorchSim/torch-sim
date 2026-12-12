"""Wrapper for SevenNet models in TorchSim.

This module re-exports the SevenNet package's torch-sim integration for convenient
importing. The actual implementation is maintained in the `sevenn` package.

References:
    - SevenNet Models Package: https://github.com/MDIL-SNU/SevenNet
"""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from sevenn.torchsim import SevenNetModel
except ImportError as exc:
    _warn_import_failure("SevenNet")

    class SevenNetModel(_ImportFailedModel):
        """Placeholder that raises the SevenNet ImportError when used."""

        import_error = exc


__all__ = ["SevenNetModel"]
