# Developer Installation

You can install TorchSim from PyPI or from source, using [uv](https://docs.astral.sh/uv).

## Install from PyPI

```bash
uv pip install torch-sim-atomistic
```

## Install from source

To install TorchSim from source, clone the repository from [github](https://github.com/torchsim/torch-sim)

```bash
git clone https://github.com/torchsim/torch-sim
cd torch-sim
uv sync
```

`uv sync` installs TorchSim in editable mode with the developer dependency groups,
which include the test and docs requirements.

### Installing prek

If you're planning on contributing to the torch-sim source, also install the git hooks:

```bash
uv run prek install
uv run prek run --all-files
```

The hooks (configured under `[tool.prek]` in `pyproject.toml`) check that changes match
the TorchSim style guidelines by running the `ruff` linter and formatter and the `ty`
type checker with each commit. If they report differences from CI, a stale local
`uv.lock` is the most likely cause: `uv sync -U` upgrades the unpinned dependencies to
their latest versions, as CI uses.

## Running unit tests

Unit tests can be run from the source folder using `pytest`:

```bash
uv run pytest
```

## Building the documentation

The TorchSim documentation is built with sphinx to the `docs_build` directory:

```bash
uv run sphinx-build docs docs_build
```

And launched with:

```bash
uv run python -m http.server -d docs_build
```

To locally generate the tutorials, they must be copied to the docs folder,
converted to `.ipynb` files, and executed. Then the .py files and any generated
trajectory files must be cleaned up. Running them also needs MACE, seekpath and matterviz.

```bash
uv pip install -e ".[docs,mace]" seekpath \
  "matterviz @ git+https://github.com/janosh/matterviz#subdirectory=extensions/python" && \
cp -r examples/tutorials docs/ && \
uv run jupytext --set-formats "py:percent,ipynb" docs/tutorials/*.py && \
uv run jupytext --set-kernel python3 docs/tutorials/*.py && \
uv run jupytext --to notebook --execute docs/tutorials/*.py && \
rm docs/tutorials/*.py && \
rm docs/tutorials/*.h5* && \
rm docs/tutorials/*.traj*
```

Documentation structure based on Alex Ganose (@utf) exceptional
[atomate2](https://materialsproject.github.io/atomate2/) package.
