"""Every pytest process runs at one thread a pool, however pytest is
launched (devtools/pytest_plugins/worker_pools.py; docs/testing.md, "The
generator reruns"; #3916), and a generator rerun's child keeps
tests/pytest/rerun.py's THREADS.

Each case runs a pytest of its own over a planted case, from this tree's
pyproject.toml, with every pool at 24 in the caller's environment. The
planted case reads its environment and, where numpy is installed, the
thread count of the OpenBLAS numpy loaded: a pool reads its variable once,
when its library loads, so a cap set after the first numpy import would
leave the environment at one and OpenBLAS at every core."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rerun = _load("rerun_for_worker_pools", _ROOT / "tests" / "pytest" / "rerun.py")

_PLANTED = """\
import ctypes
import importlib.util
import os

POOLS = {pools!r}


def openblas_threads():
    # numpy's OpenBLAS, by its own getter, in whichever library numpy
    # loaded (the scipy-openblas wheel's names, or a plain build's).
    import numpy

    numpy.ones(1) @ numpy.ones(1)
    paths = {{
        line.split()[-1]
        for line in open("/proc/self/maps")
        if "openblas" in line.rsplit("/", 1)[-1].lower()
    }}
    for path in sorted(paths):
        lib = ctypes.CDLL(path)
        for name in (
            "scipy_openblas_get_num_threads64_",
            "scipy_openblas_get_num_threads",
            "openblas_get_num_threads64_",
            "openblas_get_num_threads",
        ):
            if hasattr(lib, name):
                return getattr(lib, name)()
    raise AssertionError(f"no OpenBLAS getter in {{sorted(paths)}}")


def test_the_pools():
    assert {{p: os.environ.get(p) for p in POOLS}} == dict.fromkeys(POOLS, "1")
    if importlib.util.find_spec("numpy") is not None:
        assert openblas_threads() == 1
        # A worker's stdout is not the caller's: the line goes to a file.
        with open(os.environ["FB_WORKER_POOLS_REPORT"], "w") as f:
            f.write("openblas threads checked")
"""


@pytest.mark.parametrize("launch", [[], ["-n", "2"]], ids=["no-xdist", "xdist"])
def test_every_worker_runs_at_one_thread_a_pool(tmp_path: Path, launch: list[str]):
    """With and without xdist, a planted case sees each of rerun.py's
    POOLS at one, and numpy's OpenBLAS at one thread: set before numpy
    loaded. Fails with the plugin gone from pyproject.toml's addopts."""
    if launch and importlib.util.find_spec("xdist") is None:
        pytest.skip("pytest-xdist is not installed")
    planted = tmp_path / "test_planted.py"
    planted.write_text(_PLANTED.format(pools=rerun.POOLS))
    # The caller's pools uncapped, and none of this run's pytest or xdist
    # variables, so the inner run is a launch of its own.
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env.update(dict.fromkeys(rerun.POOLS, "24"))
    report = tmp_path / "report"
    env["FB_WORKER_POOLS_REPORT"] = str(report)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(_ROOT / "pyproject.toml"),
            "--rootdir",
            str(_ROOT),
            "-p",
            "no:cacheprovider",
            "-rs",
            *launch,
            str(planted),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "1 passed" in out, out
    if importlib.util.find_spec("numpy") is not None:
        assert report.read_text() == "openblas threads checked", out


def test_a_reruns_child_keeps_its_threads() -> None:
    """In a worker capped at one, a rerun's child still gets THREADS."""
    assert all(os.environ[p] == "1" for p in rerun.POOLS)
    assert rerun.env() == {
        **os.environ,
        **dict.fromkeys(rerun.POOLS, str(rerun.THREADS)),
    }
    assert rerun.THREADS > 1
