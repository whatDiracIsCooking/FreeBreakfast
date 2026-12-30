"""lib.sh's card locks take one spelling of the backend: every lock
path is formed from gpu_backend_name's lower-case name, so `with_gpu_card
CUDA` and `with_gpu_card cuda` hold the same files, and a name that is no
backend is refused rather than given a lock of its own.

Before, each path took its argument as given, and two runs spelling the
backend differently shared the 3080. No GPU: the locks are plain flock(2)
files in a temporary directory.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_LIB = _ROOT / "devtools" / "lib.sh"

pytestmark = pytest.mark.skipif(shutil.which("flock") is None, reason="needs flock(1)")

_CARD_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_LOCK_DIR",
    "GPU_LOCK_PATH",
)


def _env(tmp_path: Path) -> dict[str, str]:
    # Without the caller's GIT_* (lib.sh runs git at source time, and a
    # pre-push hook exports GIT_DIR) or card selection; the locks in
    # tmp_path, never the real GPU_LOCK_DIR other runs hold.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GIT_", "PRE_COMMIT")) and k not in _CARD_ENV
    }
    env.update(
        GPU_LOCK_DIR=str(tmp_path / "locks"),
        GPU_LOCK_PATH=str(tmp_path / "fj-{backend}.{index}.lock"),
        GPU_POLL_SECONDS="0.1",
        GPU_FOREIGN_VRAM_PCT="101",
    )
    return env


def _lib(snippet: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f'. "{_LIB}" && {snippet}'],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _with_card(backend: str, command: str, env: dict[str, str]) -> subprocess.Popen:
    return subprocess.Popen(
        ["bash", "-c", f'. "{_LIB}" && with_gpu_card {backend} {command}'],
        cwd=_ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


@pytest.mark.parametrize(("spelled", "name"), [("CUDA", "cuda"), ("Hip", "hip")])
def test_backend_name_is_lower_case(spelled: str, name: str, tmp_path: Path) -> None:
    proc = _lib(f"gpu_backend_name {spelled}", _env(tmp_path))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == name


def test_cuda_and_CUDA_contend_for_one_lock(tmp_path: Path) -> None:
    env = _env(tmp_path)
    # The first holds the card until its stdin closes.
    first = _with_card("CUDA", "bash -c 'echo held; read -r _ || :'", env)
    try:
        assert first.stdout.readline().strip() == "held"
        assert _lib("gpu_card_held cuda", env).returncode == 0

        second = _with_card("cuda", "echo ran", env)
        time.sleep(1.0)
        assert second.poll() is None, "took the card while CUDA held it"
    finally:
        first.stdin.close()
    first.wait(timeout=30)
    assert first.returncode == 0
    out, err = second.communicate(timeout=30)
    assert second.returncode == 0, err
    assert out.strip() == "ran"
    assert "waiting for the cuda card -- another run holds it" in err

    # One set of files and one queue, spelled lower case, and the shared
    # lock with them.
    locks = sorted(p.name for p in (tmp_path / "locks").iterdir())
    assert locks == ["cuda.0.lock", "cuda.1.lock", "cuda.queue"]
    assert (tmp_path / "fj-cuda.0.lock").exists()
    assert not (tmp_path / "fj-CUDA.0.lock").exists()


@pytest.mark.parametrize(
    "snippet",
    [
        "gpu_backend_name nvidia",
        "gpu_shared_lock nvidia",
        "gpu_card_held nvidia",
        "gpu_take_card nvidia",
        "with_gpu_card nvidia echo ran",
    ],
)
def test_an_unknown_backend_is_refused(snippet: str, tmp_path: Path) -> None:
    proc = _lib(snippet, _env(tmp_path))
    assert proc.returncode == 2, proc.stderr
    assert "ran" not in proc.stdout
    assert "unknown GPU backend 'nvidia' -- known: cuda, hip" in proc.stderr
    assert not (tmp_path / "locks").exists() or not any((tmp_path / "locks").iterdir())
