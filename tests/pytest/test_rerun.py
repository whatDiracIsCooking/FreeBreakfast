"""tests/pytest/rerun.py, the generator reruns' runner (docs/testing.md,
"The generator reruns"): its thread count, its timeout, its wait
recorded apart from its work, and that every PySCF test reruns its
generator through it. Nothing here imports PySCF."""

from __future__ import annotations

import importlib.util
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
_ROOT = HERE.parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_rerun", _ROOT / "devtools" / "test.py")
metrics = gates.load_metrics()

# A process that takes the lock (argv 1), says so (argv 2) and holds it
# for argv 3 seconds.
HOLDER = (
    "import fcntl, sys, time\n"
    "f = open(sys.argv[1], 'a'); fcntl.flock(f, fcntl.LOCK_EX)\n"
    "open(sys.argv[2], 'w').close(); time.sleep(float(sys.argv[3]))\n"
)
# A planted suite: a case whose rerun waits a second on a held lock, and
# one that runs no rerun.
PLANTED = f"""\
import subprocess, sys, time
from pathlib import Path

import rerun

HERE = Path(__file__).parent


def test_waits():
    rerun.LOCK = HERE / "lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", {HOLDER!r}, rerun.LOCK, HERE / "ready", "1"]
    )
    while not (HERE / "ready").exists():
        time.sleep(0.01)
    (HERE / "child.py").write_text("pass\\n")
    rerun.rerun(HERE / "child.py", seconds=60)
    holder.wait()


def test_no_rerun():
    pass
"""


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
    after the other: neither child starts before the other ends. Each
    holds its turn 0.3 s, ten times a child's start-up and more, so two
    started together with no lock between them would overlap."""
    script = tmp_path / "child.py"
    script.write_text(
        "import sys, time\n"
        "start = time.time(); time.sleep(0.3)\n"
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
        # A second: the child writes its pid as it starts, some hundredths in.
        rerun.rerun(script, pid_file, seconds=1)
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
    its generator runs through rerun(), bounded and timed."""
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


@pytest.mark.timeout(1)
def test_the_case_clock_stops_while_the_rerun_waits_its_turn(tmp_path: Path) -> None:
    """The case's own timeout (1 s here) does not run while another rerun
    holds the lock (2 s from its `ready`): the wait is not the case's time.
    The second is the case's margin for what its clock does count, the
    holder's start-up before the wait (some hundredths)."""
    ready = tmp_path / "ready"
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(rerun.LOCK), str(ready), "2"]
    )
    try:
        while not ready.exists():
            time.sleep(0.01)
        script = tmp_path / "quick.py"
        script.write_text("pass\n")
        began = time.monotonic()
        rerun.rerun(script, seconds=60)
        assert time.monotonic() - began > 1
    finally:
        holder.kill()
        holder.wait()


@pytest.mark.timeout(1)
def test_the_case_clock_covers_the_childs_seconds(tmp_path: Path) -> None:
    """Once it has the lock, the case's clock runs at least the child's own
    timeout: a child of 2 s under `seconds=30` passes a case of 1 s, which
    is the second the case has to reach its rerun (it takes hundredths)."""
    script = tmp_path / "child.py"
    script.write_text("import time\ntime.sleep(2)\n")
    rerun.rerun(script, seconds=30)


def test_a_reruns_wait_is_recorded_apart_from_its_work(tmp_path: Path) -> None:
    """A rerun that waits on a held lock (1.5 s from its `ready`) records
    the wait, the holder's less the half second to see it ready, and a work
    time that is its child's own 0.2 s and its start-up's margin, 0.8 s:
    under the wait, so the sum is not what is read."""
    ready = tmp_path / "ready"
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(rerun.LOCK), str(ready), "1.5"]
    )
    try:
        while not ready.exists():
            time.sleep(0.01)
        script = tmp_path / "child.py"
        script.write_text("import time\ntime.sleep(0.2)\n")
        rerun.TIMES.clear()
        rerun.rerun(script, seconds=60)
    finally:
        holder.kill()
        holder.wait()
    [times] = rerun.TIMES
    assert times.wait >= 1.0
    assert 0.2 <= times.work < 1.0


def test_a_failed_rerun_is_timed_too(tmp_path: Path) -> None:
    script = tmp_path / "fail.py"
    script.write_text("raise SystemExit(3)\n")
    rerun.TIMES.clear()
    with pytest.raises(subprocess.CalledProcessError):
        rerun.rerun(script, seconds=60)
    assert len(rerun.TIMES) == 1


def test_a_cases_wait_reaches_its_record_and_its_line(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """A pytest run as the nightly's (xdist, case_lines, a JUnit report)
    over a planted case whose rerun waits 1 s: the record's case has the
    wait in `wait` (the holder's second less the half to see it ready) and
    out of `seconds` (under the second a case that counted its wait takes),
    from the report and the lines alike, and a case with no rerun has no
    `wait`. The hook is conftest.py's here, so every run of this suite has it."""
    plugins = request.config.pluginmanager.get_plugins()
    assert any(
        getattr(p, "pytest_runtest_call", None) is rerun.pytest_runtest_call
        and getattr(p, "__name__", "") == "conftest"
        for p in plugins
    )
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "pytest.ini").write_text("[pytest]\n")
    (suite / "test_plant.py").write_text(PLANTED)
    log, junit = tmp_path / "log", tmp_path / "pytest.xml"
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([str(gates.PYTEST_PLUGINS), str(HERE)])
    )
    cmd = [str(Path(sys.executable).parent / "pytest"), "-n", "2", "-q"]
    cmd += ["-p", "no:cacheprovider", "-p", "case_lines", "-p", "rerun"]
    cmd += [f"--junitxml={junit}", "-o", "junit_family=xunit1"]
    cmd += ["--rootdir", str(suite), str(suite)]
    with log.open("w") as out:
        subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    waits, quick = "test_plant.py::test_waits", "test_plant.py::test_no_rerun"
    for cases in (metrics.junit_cases(junit), gates.pytest_lines(log).cases()):
        by_name = {c["name"]: c for c in cases}
        assert sorted(by_name) == [quick, waits]
        assert by_name[waits]["wait"] >= 0.5, log.read_text()
        assert by_name[waits]["seconds"] < 1.0
        assert "wait" not in by_name[quick]


def test_a_record_with_no_wait_still_reads(tmp_path: Path) -> None:
    """A schema-4 night, whose pytest case has no `wait` (its seconds hold
    the wait), beside a schema-5 one with it: the series holds both, the
    timing page renders them, and the slow-case bar reads the two alike."""
    testing_md = "# t\n\n## Slow cases\n\n- `slow_case`, a slow one.\n\n## After\n"

    def night(schema: int, day: int, case: dict) -> dict:
        cargo = {"name": "fb-a tests/one.rs::mid", "binary": "cargo fb-a tests/one.rs"}
        return {
            "schema": schema,
            "kind": "nightly",
            "started": f"2026-12-{day}T03:00:00Z",
            "host": "box",
            "commit": f"{day}" * 20,
            "preset": "default",
            "cases": [
                {**cargo, "status": "pass", "seconds": 3.0},
                {"name": "t.py::x", "binary": "pytest", "status": "pass", **case},
            ],
        }

    old = night(4, 28, {"seconds": 9.0})
    new = night(5, 30, {"seconds": 2.0, "wait": 7.0})
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "2026-12.jsonl").write_text(f"{json.dumps(old)}\n{json.dumps(new)}\n")
    records = metrics.timing_records(tmp_path, "box")
    assert records == [old, new]
    pages = metrics.timing_pages(records, testing_md, "box")
    assert new["commit"][:12] in pages["index.html"]
    assert metrics.timing_moves(old, new, {"slow_case"})["total"] == (3.0, 3.0)
    assert [c["name"] for c in metrics.over_bar(old, testing_md)] == [
        c["name"] for c in metrics.over_bar(new, testing_md)
    ]
    assert metrics.latest_record(tmp_path, "box") == new
