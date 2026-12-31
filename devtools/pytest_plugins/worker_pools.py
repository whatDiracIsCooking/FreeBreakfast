"""Every pytest process's thread pools at one (docs/testing.md, "The
generator reruns"): each of tests/pytest/rerun.py's POOLS, OpenMP's,
OpenBLAS's and MKL's, set to 1 in this process's environment when pytest
loads this plugin, whatever the caller's.

pyproject.toml's addopts loads it (`-p worker_pools`, this directory on
its `pythonpath`), so it runs however pytest is launched: CI's job, the
nightly, a by-hand `-n 8` or no xdist at all. pytest imports a `-p`
plugin before any conftest or test module, so before the first numpy or
PySCF import, and a pool reads its variable once, when its library
loads. Under xdist the controller sets it before it starts its workers,
which inherit it and load this plugin again.

The workers are the suite's parallelism: a case running PySCF in its
worker at every core a pool took over 100 s against under one alone.
A generator rerun's child sets its own, rerun.py's THREADS.
Standard library only.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_RERUN = Path(__file__).resolve().parents[2] / "tests" / "pytest" / "rerun.py"


def _pools() -> tuple[str, ...]:
    """rerun.py's POOLS, the one list of the variables a pool reads. Its
    directory is on sys.path while it loads, for the module it imports."""
    spec = importlib.util.spec_from_file_location("fbf_rerun_pools", _RERUN)
    rerun = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(_RERUN.parent))
    try:
        spec.loader.exec_module(rerun)
    finally:
        sys.path.remove(str(_RERUN.parent))
    return rerun.POOLS


os.environ.update(dict.fromkeys(_pools(), "1"))
