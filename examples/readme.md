## Examples

Tutorials are intended to provide pedagogical walkthroughs of TorchSim's core functionality

## Tutorial Formatting

All tutorials are built for the documentation and must follow some formatting rules:

1. They must follow the [jupytext percent format](https://jupytext.readthedocs.io/en/latest/formats-scripts.html#the-percent-format)
where code blocks are annotated with `# %%` and markdown blocks
are annotated with `# %% [markdown]`.
2. They declare their dependencies in a PEP 723 block inside a `# %%` code block
at the top, and their first markdown block has a top level header (e.g. #),
which must be the only top level header in the file.
This is to ensure documentation builds correctly.
3. Cells should return sensible values or None as they are executed
when docs are built.

Tutorials are converted to `.ipynb` files and executed when the docs are built. Every
tutorial in this folder appears in the docs; list a new one in
[/docs/tutorials/index.rst](/docs/tutorials/index.rst) to choose its position, otherwise
it is appended at the end.

## Example Execution

Tutorials are tested in CI, which keeps the documentation up to date and helps catch
edge cases. Each tutorial declares its dependencies at the top. With the `CI`
environment variable set, longer tutorials run fewer steps.

To run a tutorial locally:

```sh
# if uv is not yet installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# pick any of the tutorials
uv run --with-editable . examples/tutorials/high_level_tutorial.py
uv run --with-editable . examples/tutorials/optimization_tutorial.py
CI=1 uv run --with-editable . examples/tutorials/dynamics_tutorial.py  # fewer steps
```

## Benchmarking Scripts

The `examples/benchmarking/` folder contains standalone benchmark scripts. They
declare their own dependencies via [PEP 723 inline script metadata](https://peps.python.org/pep-0723/)
and run in an isolated environment, so install the local `torch-sim` package into it
with `--with-editable .` (`--with-editable ".[mace]"` for the scripts that need MACE).
Plain `--with .` installs a cached build that uv does not refresh when the source
changes:

```sh
# Neighbor-list backend benchmark on WBM or MP structures
uv run --with-editable . examples/benchmarking/neighborlists.py \
    --source wbm --n-structures 100 --device cpu

# Scaling benchmark: static, relax, NVE, NVT
uv run --with-editable ".[mace]" examples/benchmarking/scaling.py

# MD throughput: ASE Langevin vs torch-sim batched NVT-Langevin
uv run --with-editable ".[mace]" examples/benchmarking/md-throughput.py

# Optimization throughput: ASE vs torch-sim LBFGS/FIRE on WBM structures
uv run --with-editable ".[mace]" examples/benchmarking/opt-throughput.py \
    --optimizer lbfgs --n-structures 50
```
