# Developer Installation

You can install TorchSim with `pip` or from source.

## Install using pip

You can install the basic functionality of TorchSim using pip:

```bash
pip install torch-sim-atomistic
```

## Install from source

To install TorchSim from source, clone the repository from [github](https://github.com/torchsim/torch-sim)

```bash
git clone https://github.com/torchsim/torch-sim
cd torch-sim
pip install -e .
```

### Installing prek

If you're planning on contributing to the torch-sim source, install the developer
dependency groups and the git hooks with [uv](https://docs.astral.sh/uv):

```bash
uv sync
uv run prek install
uv run prek run --all-files
```

The hooks (configured under `[tool.prek]` in `pyproject.toml`) check that changes match
the TorchSim style guidelines by running the `ruff` linter and formatter and the `ty`
type checker with each commit. If they report differences from CI, a stale local
`uv.lock` is the most likely cause: `uv sync -U` upgrades the unpinned dependencies to
their latest versions, as CI uses.

## Running unit tests

Unit tests can be run from the source folder using `pytest`. First, the requirements
to run tests must be installed:

```bash
pip install .[test]
```

And the tests run using:

```bash
pytest
```

## Building the documentation

The TorchSim documentation can be built using the sphinx package. First, install the requirements:

```bash
pip install .[docs]
```

Next, the docs can be built to the `docs_build` directory:

```bash
sphinx-build docs docs_build
```

And launched with:

```bash
python -m http.server -d docs_build
```

To locally generate the tutorials, they must be copied to the docs folder,
converted to `.ipynb` files, and executed. Then the .py files and any generated
trajectory files must be cleaned up.

```bash
cp -r examples/tutorials docs/ && \
jupytext --set-formats "py:percent,ipynb" docs/tutorials/*.py && \
jupytext --set-kernel python3 docs/tutorials/*.py && \
jupytext --to notebook --execute docs/tutorials/*.py && \
rm docs/tutorials/*.py && \
rm docs/tutorials/*.h5* && \
rm docs/tutorials/*.traj*
```

Documentation structure based on Alex Ganose (@utf) exceptional
[atomate2](https://materialsproject.github.io/atomate2/) package.
