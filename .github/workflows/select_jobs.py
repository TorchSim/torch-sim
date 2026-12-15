"""Pick which test jobs a pull request needs from the files it changes.

Prints GitHub Actions outputs: ``core`` (``true``/``false``) and ``models`` (JSON list
of model test entries for the test-model matrix). Reads changed paths NUL-separated
from stdin (``git diff -z --name-only``), or pass ``--all`` to run everything (pushes
to main, manual runs).
"""

import json
import re
import sys


# test-model matrix entries: (extra name in pyproject, test file); test.yml excludes
# some by these exact values
MODEL_TESTS = (
    ("fairchem", "tests/models/test_fairchem.py"),
    ("mace", "tests/models/test_mace.py"),
    ("mace", "tests/test_elastic.py"),
    ("mace", "tests/test_optimizers_vs_ase.py"),
    ("mattersim", "tests/models/test_mattersim.py"),
    ("metatomic", "tests/models/test_metatomic.py"),
    ("nequip", "tests/models/test_nequip_framework.py"),
    ("nequix", "tests/models/test_nequix.py"),
    ("orb", "tests/models/test_orb.py"),
    ("sevenn", "tests/models/test_sevennet.py"),
)
# wrapper module of each model extra
MODEL_SOURCES = {
    "fairchem": "torch_sim/models/fairchem.py",
    "mace": "torch_sim/models/mace.py",
    "mattersim": "torch_sim/models/mattersim.py",
    "metatomic": "torch_sim/models/metatomic.py",
    "nequip": "torch_sim/models/nequip_framework.py",
    "nequix": "torch_sim/models/nequix.py",
    "orb": "torch_sim/models/orb.py",
    "sevenn": "torch_sim/models/sevennet.py",
}
# files no test job reads: prose, docs and tutorials (built and run by the docs
# workflow), repo metadata and CI workflows other than this one
NO_TESTS = re.compile(
    r"\.md$|^docs/|^examples/|^(LICENSE|citation\.cff|codecov\.yml|\.gitignore)$"
    r"|^\.github/(?!workflows/(test\.yml|select_jobs\.py)$)"
)


def select_jobs(paths: list[str] | None) -> tuple[bool, list[dict[str, str]]]:
    """Return whether core tests run and which model test entries run.

    ``paths=None`` selects every job.
    """
    if paths is None:
        return True, [{"name": name, "test_path": path} for name, path in MODEL_TESTS]
    tested = {path for path in paths if not NO_TESTS.search(path)}
    model_files = set(MODEL_SOURCES.values()) | {path for _, path in MODEL_TESTS}
    # a change outside the model wrappers and model tests can affect every model
    all_models = bool(tested - model_files)
    models = [
        {"name": name, "test_path": test_path}
        for name, test_path in MODEL_TESTS
        if all_models or {MODEL_SOURCES[name], test_path} & tested
    ]
    return bool(tested), models


if __name__ == "__main__":
    run_all = sys.argv[1:] == ["--all"]
    core, models = select_jobs(None if run_all else sys.stdin.read().split("\0")[:-1])
    print(f"core={str(core).lower()}")
    print(f"models={json.dumps(models)}")
