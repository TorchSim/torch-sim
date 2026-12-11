# Adding New Models

## How to add a new model to TorchSim

We welcome the addition of new models to `torch_sim`. We want
easy batched simulations to be available to the whole community
of MLIP developers and users.

1. Open a PR or an issue to get feedback. We are happy to take a look,
even if you haven't finished your implementation yet.

1. Create a new model file in `torch_sim/models`. It should inherit
from `torch_sim.models.interface.ModelInterface`.

1. Add `make_validate_model_outputs_test` and
`make_model_calculator_consistency_test` from `tests/models/conftest.py` as
model tests. See any of the other model tests for examples.

1. Add the model's package as an extra to `[project.optional-dependencies]` in
`pyproject.toml`.

1. Add the model's test files to `MODEL_TESTS` and its wrapper to `MODEL_SOURCES` in
`.github/workflows/select_jobs.py`, both under the extra's name, so CI installs
`.[test,<extra>]` and runs them, and to the `exclude` list in `test.yml` for any
Python version the model doesn't support.

1. If the model needs an optional package, import it in a `try`/`except ImportError`
that calls `_warn_import_failure` and defines an `_ImportFailedModel` placeholder
(see `torch_sim/models/mace.py`), and add the model to
`tests/models/test_import_placeholders.py`.

1. Update `docs/conf.py` to include model in `autodoc_mock_imports = [...]`

## Optional

1. Write a tutorial or example showing off your model.

1. Update the `.github/workflows/docs.yml` to ensure your model
is being correctly included in the documentation.

We are also happy for developers to implement model interfaces in their
own codebases. To ensure the model is compatible with the rest of TorchSim,
it should still inherit from `ModelInterface` (step 2) and pass
`torch_sim.models.interface.validate_model_outputs` and
`torch_sim.testing.assert_model_calculator_consistency`, the importable
functions behind the test factories of step 3.
