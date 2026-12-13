"""tests/pytest/rerun.py, the generator reruns' runner (docs/testing.md,
"The generator reruns"): its thread count, its timeout, and that every
PySCF test reruns its generator through it. Nothing here imports PySCF."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import rerun

HERE = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def own_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lock of the case's own, so no real rerun holds it up."""
    monkeypatch.setattr(rerun, "LOCK", tmp_path / "lock")


def test_the_child_gets_each_pool_bounded(tmp_path: Path) -> None:
    out = tmp_path / "threads"
    script = tmp_path / "child.py"
    script.write_text(
        "import json, os, sys\n"
        "pools = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')\n"
        "open(sys.argv[1], 'w').write(json.dumps([os.environ[p] for p in pools]))\n"
    )
    rerun.rerun(script, out, seconds=60)
    assert json.loads(out.read_text()) == [str(rerun.THREADS)] * 3


def test_reruns_take_turns(tmp_path: Path) -> None:
    """Two reruns started together (as two xdist workers would) run one
    after the other: neither child starts before the other ends."""
    script = tmp_path / "child.py"
    script.write_text(
        "import sys, time\n"
        "start = time.time(); time.sleep(1)\n"
        "open(sys.argv[1], 'w').write(f'{start} {time.time()}')\n"
    )
    spans = [tmp_path / "a", tmp_path / "b"]
    threads = [
        threading.Thread(target=rerun.rerun, args=(script, s), kwargs={"seconds": 60})
        for s in spans
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (a0, a1), (b0, b1) = (map(float, s.read_text().split()) for s in spans)
    assert a1 <= b0 or b1 <= a0


def test_a_child_past_its_seconds_is_killed_and_fails_the_case(
    tmp_path: Path,
) -> None:
    """A hung generator fails its case at its timeout, naming the command,
    and leaves no process behind."""
    pid_file = tmp_path / "pid"
    script = tmp_path / "hang.py"
    script.write_text(
        "import os, sys, time\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "time.sleep(600)\n"
    )
    began = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        rerun.rerun(script, pid_file, seconds=2)
    assert time.monotonic() - began < 30
    assert str(script) in str(caught.value)
    pid = int(pid_file.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_a_failing_child_fails_the_case(tmp_path: Path) -> None:
    script = tmp_path / "fail.py"
    script.write_text("raise SystemExit(3)\n")
    with pytest.raises(subprocess.CalledProcessError):
        rerun.rerun(script, seconds=60)


def test_every_pyscf_test_reruns_its_generator_through_the_runner() -> None:
    """A test module that needs PySCF starts no child process of its own:
    its generator runs through rerun(), bounded and timed (#3900)."""
    offenders = []
    for path in sorted(HERE.glob("test_*.py")):
        text = path.read_text()
        if path.name == "test_rerun.py" or 'importorskip("pyscf"' not in text:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if re.search(r"\bsubprocess\.(run|Popen|call|check_\w+)\(", line):
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert not offenders, offenders
    # The scan reads the real family.
    users = [
        p
        for p in HERE.glob("test_*.py")
        if p.name != "test_rerun.py" and "rerun(" in p.read_text()
    ]
    assert len(users) >= 10, users


@pytest.mark.timeout(3)
def test_the_case_clock_stops_while_the_rerun_waits_its_turn(tmp_path: Path) -> None:
    """The case's own timeout (3 s here) does not run while another rerun
    holds the lock (5 s): the wait is not the case's time."""
    ready = tmp_path / "ready"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, sys, time\n"
            "f = open(sys.argv[1], 'a'); fcntl.flock(f, fcntl.LOCK_EX)\n"
            "open(sys.argv[2], 'w').close(); time.sleep(5)\n",
            str(rerun.LOCK),
            str(ready),
        ]
    )
    try:
        while not ready.exists():
            time.sleep(0.01)
        script = tmp_path / "quick.py"
        script.write_text("pass\n")
        began = time.monotonic()
        rerun.rerun(script, seconds=60)
        assert time.monotonic() - began > 3
    finally:
        holder.kill()
        holder.wait()


@pytest.mark.timeout(2)
def test_the_case_clock_covers_the_childs_seconds(tmp_path: Path) -> None:
    """Once it has the lock, the case's clock runs at least the child's own
    timeout: a child of 4 s under `seconds=30` passes a case of 2 s."""
    script = tmp_path / "child.py"
    script.write_text("import time\ntime.sleep(4)\n")
    rerun.rerun(script, seconds=30)
