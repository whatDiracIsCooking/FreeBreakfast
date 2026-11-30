"""devtools/cross-backend-check.sh: CROSS_CHECK_BACKEND decides the backend,
and rust/'s preset of that name builds it (#1528, #2075).

`--plan` prints what a run would use and exits before any cmake, so no
toolchain, docker or GPU is needed. A backend that is neither CUDA nor HIP
exits 2, with a message.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "devtools" / "cross-backend-check.sh"


def _plan(**env: str) -> subprocess.CompletedProcess[str]:
    # Without the caller's CROSS_CHECK_* (they are the input under test), or
    # its GIT_*: lib.sh runs git at source time, and a pre-push hook exports
    # GIT_DIR (#694).
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GIT_", "PRE_COMMIT", "CROSS_CHECK_"))
    }
    clean.update(env)
    return subprocess.run(
        [str(_SCRIPT), "--plan"],
        cwd=_ROOT,
        env=clean,
        capture_output=True,
        text=True,
        check=False,
    )


def _fields(proc: subprocess.CompletedProcess[str]) -> dict[str, str]:
    assert proc.returncode == 0, proc.stderr
    return dict(line.split("=", 1) for line in proc.stdout.splitlines())


@pytest.mark.parametrize(
    ("env", "backend", "probe"),
    [
        # config.sh's default: HIP.
        ({}, "HIP", "hipconfig"),
        ({"CROSS_CHECK_BACKEND": "CUDA"}, "CUDA", "nvcc"),
        ({"CROSS_CHECK_BACKEND": "cuda"}, "CUDA", "nvcc"),
        ({"CROSS_CHECK_BACKEND": "hip"}, "HIP", "hipconfig"),
    ],
)
def test_the_backend_picks_rusts_preset(
    env: dict[str, str], backend: str, probe: str
) -> None:
    plan = _fields(_plan(**env))
    assert plan["backend"] == backend
    assert plan["rust_preset"] == backend.lower()
    assert plan["probe"] == probe
    assert plan["image"].endswith(f":{backend.lower()}")
    # The two backends never share a cache.
    assert plan["build_dir"].endswith("-cuda") == (backend == "CUDA")


def test_an_unknown_backend_is_refused() -> None:
    proc = _plan(CROSS_CHECK_BACKEND="SYCL")
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "neither CUDA nor HIP" in proc.stderr


def test_the_root_trees_options_are_gone() -> None:
    proc = subprocess.run(
        [str(_SCRIPT), "--device-only", "--plan"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "unknown argument '--device-only'" in proc.stderr


def test_explicit_overrides_are_kept() -> None:
    plan = _fields(
        _plan(
            CROSS_CHECK_BACKEND="CUDA",
            CROSS_CHECK_TOOL="my-nvcc",
            CROSS_CHECK_IMAGE="img:tag",
            CROSS_CHECK_BUILD_DIR="build-mine",
        )
    )
    assert (plan["probe"], plan["image"], plan["build_dir"]) == (
        "my-nvcc",
        "img:tag",
        "build-mine",
    )
