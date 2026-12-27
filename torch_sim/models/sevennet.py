"""The SevenNet model, which lives in https://github.com/MDIL-SNU/SevenNet."""

from torch_sim.models.interface import _ImportFailedModel, _warn_import_failure


try:
    from sevenn.torchsim import SevenNetModel
except ImportError as exc:
    _warn_import_failure("SevenNet")

    class SevenNetModel(_ImportFailedModel):
        """Placeholder that raises the SevenNet ImportError when used."""

        import_error = exc
