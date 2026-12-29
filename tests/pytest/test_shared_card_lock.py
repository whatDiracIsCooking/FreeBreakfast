"""The card lock shared with FelizJueves (#2342): GPU_LOCK_PATH, FJ's own
`/tmp/fj-gpu-{backend}.{index}.lock`, taken by lib.sh's with_gpu_card and
test.py's Card beside GPU_LOCK_DIR's files.

A FelizJueves `pytest -m gpu` takes that file with fcntl.flock (its
test/conftest.py's take_card_lock) and waits while anything else holds it, so
holding it here is what makes the two projects wait for each other. No GPU:
the locks are plain flock(2) files in a temporary directory.
"""

from __future__ import annotations

import fcntl
import importlib.util
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_LIB = _ROOT / "devtools" / "lib.sh"
_spec = importlib.util.spec_from_file_location(
    "devtools_test_py_shared_lock", _ROOT / "devtools" / "test.py"
)
gates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gates)

pytestmark = pytest.mark.skipif(shutil.which("flock") is None, reason="needs flock(1)")

_CARD_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_LOCK_PATH",
)


def _env(**extra: str) -> dict[str, str]:
    # Without the caller's GIT_* (a pre-push hook exports GIT_DIR, #694) or
    # card selection, which would move {index}.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GIT_", "PRE_COMMIT")) and k not in _CARD_ENV
    }
    env.update(extra)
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


@pytest.mark.parametrize(
    ("backend", "card", "path"),
    [
        ("cuda", {}, "/tmp/fj-gpu-cuda.0.lock"),
        ("cuda", {"CUDA_VISIBLE_DEVICES": "2,3"}, "/tmp/fj-gpu-cuda.2.lock"),
        ("hip", {}, "/tmp/fj-gpu-hip.0.lock"),
        (
            "hip",
            {"HIP_VISIBLE_DEVICES": "1", "ROCR_VISIBLE_DEVICES": "4,5"},
            "/tmp/fj-gpu-hip.5.lock",
        ),
    ],
)
def test_shared_lock_is_felizjueves_path(
    backend: str, card: dict[str, str], path: str
) -> None:
    # The cases of FJ's test/test_card_lock.py: the same card, the same file.
    proc = _lib(f"gpu_shared_lock {backend}", _env(**card))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == path


def _setup(tmp_path: Path) -> tuple[dict[str, str], Path]:
    shared = tmp_path / "fj-cuda.0.lock"
    env = _env(
        GPU_LOCK_DIR=str(tmp_path / "locks"),
        GPU_LOCK_PATH=str(tmp_path / "fj-{backend}.{index}.lock"),
        GPU_POLL_SECONDS="0.1",
        GPU_FOREIGN_VRAM_PCT="101",
    )
    return env, shared


def _fj_take(path: Path) -> int | None:
    """FJ's take_card_lock, non-blocking: the descriptor, or None when held."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def test_a_felizjueves_run_keeps_tier4_off_the_card(tmp_path: Path) -> None:
    env, shared = _setup(tmp_path)
    fd = _fj_take(shared)
    assert fd is not None
    try:
        # test.py's Card (tier 4) and lib.sh both see the card held.
        cfg = gates.read_config(env)
        card = gates.Card("cuda", cfg)
        assert card.shared == shared
        assert not card._take()
        assert _lib("gpu_card_held cuda", env).returncode == 0
        assert _lib("gpu_take_card cuda", env).returncode == 1

        # with_gpu_card waits, naming the shared lock, until FJ lets go.
        waiter = subprocess.Popen(
            ["bash", "-c", f'. "{_LIB}" && with_gpu_card cuda echo ran'],
            cwd=_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(1.0)
        assert waiter.poll() is None, "took the card while FJ held it"
    finally:
        os.close(fd)
    out, err = waiter.communicate(timeout=30)
    assert waiter.returncode == 0, err
    assert out.strip() == "ran"
    assert "waiting for the cuda card -- another run holds it" in err
    assert str(shared) in err
    assert not card.files


def test_tier4_keeps_a_felizjueves_run_off_the_card(tmp_path: Path) -> None:
    env, shared = _setup(tmp_path)
    card = gates.Card("cuda", gates.read_config(env))
    card.vram = lambda: "?"
    with card:
        assert _fj_take(shared) is None
    fd = _fj_take(shared)
    assert fd is not None
    os.close(fd)

    # And the shell tools' hold, the same way.
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'. "{_LIB}" && gpu_take_card cuda && python3 -c "$1" "$2"',
            "_",
            _PROBE,
            str(shared),
        ],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "held"


# FJ's non-blocking take, in a process of its own.
_PROBE = """
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDWR)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("free")
except BlockingIOError:
    print("held")
"""
