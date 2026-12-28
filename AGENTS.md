# Agent guide

## Conventions

- `SimState.cell` stores cell vectors as columns, shape `(n_systems, 3, 3)`. ASE and pymatgen store them as rows, so transpose (`.mT`) or use `state.row_vector_cell`. A missing transpose goes unnoticed with cubic or other symmetric cells, so test cell handling with a non-symmetric one.
- `SimState.pbc` has shape `(n_systems, 3)`. A bool or a list of three bools is broadcast to every system.
- Batched systems are concatenated along the atom axis, and `system_idx` maps each atom to its system.
- All quantities use metal units: Å, eV, ps, amu and K. Stress is in eV/Å^3; convert it with `ts.units.UnitConversion`.

## Commands

- Install with `uv pip install -e ".[test]"`, adding a model's extra (e.g. `".[test,mace]"`) to run its tests.
- Run tests with `uv run pytest tests/<path>`. Model tests live in `tests/models/test_<model>.py` and are built from the helpers in `tests/models/conftest.py`.
- Lint, format and type-check with `prek run --all-files` (ruff, ty, typos, rumdl).
- Tutorials in `examples/tutorials/` are percent-format scripts that the docs build executes. The pages show their real results, so choose systems and run lengths that take at most two minutes on one CPU core instead of shortening runs in CI.

## Tests

- For a bug fix, add a test that fails without the fix and passes with it, asserting the fixed behavior directly.
- If an existing test of the same code path missed the bug, strengthen it rather than adding a separate regression test.
- Never weaken, skip or delete existing tests to make them pass.

## Pull requests

Fill in `.github/PULL_REQUEST_TEMPLATE.md`. Keep the summary short: what changed, why (link the issue), a minimal reproduction for bug fixes, and what the new tests check.
