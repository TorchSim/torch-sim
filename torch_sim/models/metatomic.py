"""Wrapper for metatomic-based models in TorchSim.

Re-exports the metatomic-torchsim package's TorchSim integration.
"""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from metatomic_torchsim import MetatomicModel
except ImportError as exc:
    _warn_import_failure("metatomic-torchsim")

    class MetatomicModel(_ImportFailedModel):
        """Placeholder that raises the metatomic-torchsim ImportError when used."""

        import_error = exc


__all__ = ["MetatomicModel"]
