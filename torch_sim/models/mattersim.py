"""Wrapper for MatterSim models in TorchSim.

This module re-exports the MatterSim package's torch-sim integration for
convenient importing. The actual implementation is maintained in the
``mattersim`` package (``mattersim.torchsim``).

References:
    - MatterSim: https://github.com/microsoft/mattersim
"""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from mattersim.torchsim import TorchSimWrapper as MatterSimModel
except ImportError as exc:
    _warn_import_failure("MatterSim")

    class MatterSimModel(_ImportFailedModel):
        """Placeholder that raises the MatterSim ImportError when used."""

        import_error = exc


__all__ = ["MatterSimModel"]
