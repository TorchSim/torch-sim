"""Wrapper for MACE model in TorchSim.

This module re-exports the MACE package's torch-sim integration for convenient
importing. The actual implementation is maintained in the `mace` package.

References:
    - MACE Package: https://github.com/ACEsuit/mace
"""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from mace.calculators.mace_torchsim import MaceTorchSimModel
except ImportError as exc:
    _warn_import_failure("MACE")

    class MaceModel(_ImportFailedModel):
        """Placeholder that raises the MACE ImportError when used."""

        import_error = exc
else:
    # Create a backwards-compatible wrapper around MaceTorchSimModel
    class MaceModel(MaceTorchSimModel):
        """Computes energies for multiple systems using a MACE model.

        This class wraps the MACE first-party TorchSim interface, providing
        backwards compatibility with the previous torch-sim implementation.

        This class wraps a MACE model to compute energies, forces, and stresses for
        atomic systems within the TorchSim framework. It supports batched calculations
        for multiple systems and handles the necessary transformations between
        TorchSim's data structures and MACE's expected inputs.
        """


__all__ = ["MaceModel"]
