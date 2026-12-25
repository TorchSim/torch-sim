"""Run the tests on a GPU at Modal.

From the repo root: ``uvx modal run .github/workflows/modal_gpu_tests.py``. Tests of
models other than MACE skip, as their dependencies conflict with each other.
"""

import subprocess  # noqa: S404

import modal


# the image only depends on these files, so it's rebuilt when the dependencies change
image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("git", "g++")
    .uv_pip_install("uv")
)
for name in ("pyproject.toml", "README.md", "LICENSE"):
    image = image.add_local_file(name, f"/deps/{name}", copy=True)
image = (
    image.run_commands(
        "mkdir /deps/torch_sim && touch /deps/torch_sim/__init__.py",
        "uv pip install --system -e '/deps[test,mace]'",
    )
    .env({"PYTHONPATH": "/repo", "TORCH_SIM_TEST_DEVICE": "cuda:0"})
    .workdir("/repo")
    .add_local_file("pyproject.toml", "/repo/pyproject.toml")
    .add_local_dir("torch_sim", "/repo/torch_sim", ignore=["**/__pycache__"])
    .add_local_dir("tests", "/repo/tests", ignore=["**/__pycache__"])
)
app = modal.App("torch-sim-gpu-tests", image=image)


@app.function(gpu="L4", cpu=4, memory=16384, timeout=3600)
def run_tests(pytest_args: str) -> None:
    """Run pytest, raising if a test fails."""
    command = ["pytest", "-ra", "--durations=20", *pytest_args.split()]
    subprocess.run(command, check=True)  # noqa: S603


@app.local_entrypoint()
def main(pytest_args: str = "tests") -> None:
    """Run the tests selected by ``--pytest-args``, all by default."""
    run_tests.remote(pytest_args)
