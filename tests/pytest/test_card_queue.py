"""The card's queue and its foreign-memory wait: lib.sh's with_gpu_card and
test.py's Card admit the runs waiting for a card in the order they asked
(a ticket each under `<GPU_LOCK_DIR>/<backend>.queue/`), skip a waiter that
died, still exclude a run that takes the lock files with no ticket, and do
not wait forever on an idle card whose reading sits over
GPU_FOREIGN_VRAM_PCT.

No GPU: the locks are plain flock(2) files in a temporary directory and the
card's reading is a stub.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_LIB = _ROOT / "devtools" / "lib.sh"
_spec = importlib.util.spec_from_file_location(
    "devtools_test_py_card_queue", _ROOT / "devtools" / "test.py"
)
gates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gates)

pytestmark = pytest.mark.skipif(shutil.which("flock") is None, reason="needs flock(1)")

_CARD_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_LOCK_DIR",
    "GPU_LOCK_PATH",
)

# The card's reading, from a file the case rewrites: `<utilization>,<VRAM>`.
_STUB = 'gpu_card_util_mem() { cat "$CARD_READING"; }'


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    # Without the caller's GIT_* (lib.sh runs git at source time, and a
    # pre-push hook exports GIT_DIR) or card selection; the locks in
    # tmp_path, never the real GPU_LOCK_DIR other runs hold.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GIT_", "PRE_COMMIT")) and k not in _CARD_ENV
    }
    reading = tmp_path / "reading"
    if not reading.exists():
        reading.write_text("0,0\n")
    env.update(
        GPU_LOCK_DIR=str(tmp_path / "locks"),
        GPU_LOCK_PATH=str(tmp_path / "fj-{backend}.{index}.lock"),
        GPU_POLL_SECONDS="0.1",
        GPU_FOREIGN_VRAM_PCT="20",
        GPU_WAIT_REPORT_SECONDS="1",
        CARD_READING=str(reading),
    )
    env.update(extra)
    return env


def _bash(snippet: str, env: dict[str, str]) -> subprocess.Popen:
    return subprocess.Popen(
        ["bash", "-c", f'. "{_LIB}" && {_STUB} && {snippet}'],
        cwd=_ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _holder(env: dict[str, str], take: str = "with_gpu_card cuda") -> subprocess.Popen:
    """A run holding the card until its stdin closes."""
    proc = _bash(f"{take} bash -c 'echo held; read -r _ || :'", env)
    assert proc.stdout.readline().strip() == "held"
    return proc


def _tickets(tmp_path: Path) -> list[Path]:
    queue = tmp_path / "locks" / "cuda.queue"
    if not queue.is_dir():
        return []
    return sorted(p for p in queue.iterdir() if not p.name.startswith("."))


def _until(what: str, done) -> None:
    end = time.monotonic() + 30
    while not done():
        assert time.monotonic() < end, f"timed out waiting for {what}"
        time.sleep(0.02)


def _queued(tmp_path: Path, n: int) -> None:
    _until(f"{n} ticket(s)", lambda: len(_tickets(tmp_path)) == n)


def test_waiters_take_the_card_in_the_order_they_asked(tmp_path: Path) -> None:
    env = _env(tmp_path)
    order = tmp_path / "order"
    holder = _holder(env)
    waiters = []
    try:
        # A holder keeps no ticket; each waiter is queued before the next starts.
        assert _tickets(tmp_path) == []
        for k, name in enumerate(("first", "second", "third"), start=1):
            waiters.append(
                _bash(f"with_gpu_card cuda bash -c 'echo {name} >> $0' {order}", env)
            )
            _queued(tmp_path, k)
    finally:
        holder.stdin.close()
    holder.wait(timeout=30)
    errs = []
    for w in waiters:
        _, err = w.communicate(timeout=60)
        assert w.returncode == 0, err
        errs.append(err)
    assert order.read_text().split() == ["first", "second", "third"]
    # Each said how many runs were before it when it started to wait.
    for k, err in enumerate(errs):
        assert f"waiting for the cuda card -- another run holds it, {k} ahead" in err
    assert _tickets(tmp_path) == []


def test_a_waiter_that_died_is_skipped(tmp_path: Path) -> None:
    env = _env(tmp_path)
    holder = _holder(env)
    try:
        dead = _bash("with_gpu_card cuda echo dead", env)
        _queued(tmp_path, 1)
        dead.send_signal(signal.SIGKILL)
        dead.wait(timeout=30)
        (stale,) = _tickets(tmp_path)  # a killed waiter leaves its file
        live = _bash("with_gpu_card cuda echo ran", env)
        # The live waiter removes the dead one's ticket as it first looks, so
        # the two are not both there for long enough to count: wait for the
        # live one's own, which stays while the holder holds, then for the
        # dead one's to go.
        _until("the live ticket", lambda: any(t != stale for t in _tickets(tmp_path)))
        _until("the dead ticket's removal", lambda: stale not in _tickets(tmp_path))
        assert len(_tickets(tmp_path)) == 1
        assert live.poll() is None, "took the card while the holder held it"
    finally:
        holder.stdin.close()
    out, err = live.communicate(timeout=60)
    assert live.returncode == 0, err
    assert out.strip() == "ran"
    assert _tickets(tmp_path) == [], "the dead waiter's ticket is removed"


def test_a_run_with_no_ticket_still_holds_the_card(tmp_path: Path) -> None:
    # A tree whose lib.sh has no queue takes the lock files alone.
    env = _env(tmp_path)
    old = _holder(env, take="gpu_take_card cuda &&")
    try:
        assert _tickets(tmp_path) == []
        new = _bash("with_gpu_card cuda echo ran", env)
        _queued(tmp_path, 1)
        time.sleep(0.5)
        assert new.poll() is None, "took the card while a ticketless run held it"
    finally:
        old.stdin.close()
    old.wait(timeout=30)
    out, err = new.communicate(timeout=60)
    assert new.returncode == 0, err
    assert out.strip() == "ran"
    assert "another run holds it, 0 ahead in the queue" in err


def test_test_py_and_the_shell_tools_share_one_queue(tmp_path: Path) -> None:
    env = _env(tmp_path)
    holder = _holder(env)
    card = gates.Card("cuda", gates.read_config(env))
    try:
        shell = _bash("with_gpu_card cuda echo ran", env)
        _queued(tmp_path, 1)
        card._join()
        assert card.ticket is not None and card.ticket in _tickets(tmp_path)
        assert card._ahead() == 1
        # A shell waiter arriving now counts both.
        count = _bash("gpu_queue_join cuda && gpu_queue_ahead && echo $GPU_AHEAD", env)
        out, err = count.communicate(timeout=30)
        assert out.strip() == "2", err
    finally:
        card._leave()
        holder.stdin.close()
    assert shell.wait(timeout=60) == 0
    shell.communicate()


def test_test_py_waits_its_turn(tmp_path: Path) -> None:
    env = _env(tmp_path)
    order = tmp_path / "order"
    holder = _holder(env)
    try:
        shell = _bash(f"with_gpu_card cuda bash -c 'echo shell >> $0' {order}", env)
        _queued(tmp_path, 1)
        card = gates.Card("cuda", gates.read_config(env))
        card.reading = lambda: ("0", "0")
        waiter = _released_after(holder, lambda: len(_tickets(tmp_path)) == 2)
        with card, order.open("a") as f:
            f.write("card\n")
        waiter.join()
    finally:
        if not holder.stdin.closed:
            holder.stdin.close()
    assert shell.wait(timeout=60) == 0
    shell.communicate()
    assert order.read_text().split() == ["shell", "card"]


def _released_after(holder: subprocess.Popen, ready):
    """Close the holder's stdin, from a thread, once `ready()` holds."""
    import threading

    def run() -> None:
        _until("the card's ticket", ready)
        holder.stdin.close()

    t = threading.Thread(target=run)
    t.start()
    return t


def test_an_idle_cards_steady_reading_does_not_block(tmp_path: Path) -> None:
    # 25% >= 20% with the card computing nothing: its own reading.
    env = _env(tmp_path)
    Path(env["CARD_READING"]).write_text("0,25\n")
    proc = _bash("with_gpu_card cuda echo ran", env)
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err
    assert out.strip() == "ran"
    assert "waiting -- cuda VRAM 25% >= 20% held by a job outside these locks" in err
    assert "the card sat idle for" in err and "taking the card" in err
    assert "set GPU_FOREIGN_VRAM_PCT above the card's idle reading" in err


@pytest.mark.parametrize(
    "busy",
    ["90,25", "?,25"],
    ids=["computing", "utilization unreadable"],
)
def test_a_foreign_job_is_waited_out_and_the_line_repeats(
    busy: str, tmp_path: Path
) -> None:
    env = _env(tmp_path)
    reading = Path(env["CARD_READING"])
    reading.write_text(busy.replace("?", "") + "\n")
    proc = _bash("with_gpu_card cuda echo ran", env)
    lines = []
    try:
        # Three lines: two whole intervals in which it could have given way.
        while len(lines) < 3:
            line = proc.stderr.readline()
            assert line, "ended while the foreign job held the memory"
            if "waiting -- cuda VRAM 25% >= 20%" in line:
                lines.append(line)
        assert proc.poll() is None
    finally:
        reading.write_text("0,5\n")
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err
    assert out.strip() == "ran"
    assert "sat idle" not in err
    assert "cuda card held (VRAM 5%)" in err


def test_memory_that_moves_is_not_an_idle_card(tmp_path: Path) -> None:
    # No utilization, but the reading swings: something is allocating.
    env = _env(tmp_path)
    flip = 'gpu_card_util_mem() { echo "0,$((25 + (SECONDS / 1) % 2 * 10))"; }'
    proc = subprocess.Popen(
        ["bash", "-c", f'. "{_LIB}" && {flip} && with_gpu_card cuda echo ran'],
        cwd=_ROOT,
        env=env | {"GPU_WAIT_REPORT_SECONDS": "2"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    seen = 0
    try:
        while seen < 3:
            line = proc.stderr.readline()
            assert line, "ended on a reading that was not steady"
            assert "sat idle" not in line
            seen += "waiting -- cuda VRAM" in line
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.communicate()


def test_test_py_gives_way_on_an_idle_card_and_waits_out_a_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _env(tmp_path)
    cfg = gates.read_config(env)
    card = gates.Card("cuda", cfg)
    card.reading = lambda: ("0", "25")
    with card:
        pass
    err = capsys.readouterr().err
    assert "waiting -- cuda VRAM 25% >= 20% held by a job outside these locks" in err
    assert "the card sat idle for" in err and "taking the card" in err

    # A job computing for two intervals, then gone.
    start = time.monotonic()
    card = gates.Card("cuda", cfg)
    card.reading = lambda: (
        ("90", "25") if time.monotonic() - start < 2.5 else ("0", "5")
    )
    with card:
        pass
    err = capsys.readouterr().err
    assert err.count("waiting -- cuda VRAM 25% >= 20%") >= 2
    assert "sat idle" not in err
    assert "cuda card held (VRAM 5%)" in err
    assert time.monotonic() - start >= 2.5
