"""Wrapper for FairChem models in TorchSim.

This module re-exports the FairChem package's torch-sim integration for convenient
importing. The actual implementation is maintained in the `fairchem-core` package.

References:
    - FairChem Models Package: https://github.com/facebookresearch/fairchem
"""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from fairchem.core.calculate.torchsim_interface import FairChemModel
except ImportError as exc:
    _warn_import_failure("FairChem")

    class FairChemModel(_ImportFailedModel):
        """Placeholder that raises the FairChem ImportError when used."""

        import_error = exc


__all__ = ["FairChemModel"]
