"""A hung pytest case fails the night by name (docs/testing.md, "The
nightly"; #3900): each case's own timeout, its started and finished lines
(devtools/pytest_plugins/case_lines.py), and the phase's deadline, after
which the night still writes its summary line, its record and its issue,
naming the cases in flight. Each night here is nightly_run over a planted
suite of seconds-long cases, the cargo half and the rest stood in for;
the cargo half's own, case_runner.py's per-binary deadline, over a
stand-in libtest binary."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_nightly_hang", _ROOT / "devtools" / "test.py")
_metrics = gates.load_metrics()
PYTEST = str(Path(sys.executable).parent / "pytest")

# A planted suite: a pass, a failure, a skip, and a case that hangs on a
# child process (its pid written down, so a case can check it was killed).
PLANTED = """\
import subprocess, sys, time
from pathlib import Path

import pytest


def test_ok():
    pass


def test_fails():
    assert 0


@pytest.mark.skip(reason="planted")
def test_skipped():
    pass


def test_hangs():
    child = subprocess.Popen(["sleep", "600"])
    Path(__file__).with_name("child.pid").write_text(str(child.pid))
    child.wait()
"""
# The same, its hang killing its own pytest from outside a second in: a
# SIGKILL from another process, as the unit's backstop or a hand would.
KILLER = """

def test_hangs_and_is_killed():
    import os
    subprocess.Popen(["sh", "-c", f"sleep 1; kill -9 {os.getpid()}"])
    time.sleep(600)
"""
HANG = "test_plant.py::test_hangs"


def _plant(root: Path, timeout: int, killer: bool = False) -> Path:
    root.mkdir()
    (root / "pytest.ini").write_text(f"[pytest]\ntimeout = {timeout}\n")
    (root / "test_plant.py").write_text(
        PLANTED.replace("def test_hangs", "def _no_hang") + KILLER
        if killer
        else PLANTED
    )
    return root


class _Metrics:
    """metrics.py stood in for: the record kept, nothing appended."""

    MetricsError = _metrics.MetricsError
    BADGE_BRANCH = "badges"

    def __init__(self, kept: dict) -> None:
        self.kept = kept

    def host_name(self, _override: str = "") -> str:
        return "box"

    def probe(self, *_a):
        return None, {}

    def make_record(self, **kw) -> dict:
        record = {"commit": "0" * 40, **kw}
        self.kept["record"] = record
        return record

    def append(self, record: dict, *_a):
        return "a" * 40, Path("runs/2026-12.jsonl")

    def junit_cases(self, path: Path) -> list[dict]:
        return _metrics.junit_cases(path)


def _night(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    suite: Path | None,
    jobs: str = "",
    cargo=None,
) -> tuple[int, dict]:
    """nightly_run with its real pytest phase over `suite` (JOBS `jobs`;
    none when `suite` is None) and its cargo half `cargo`, called as
    nightly_cargo is (a pass of nothing when None), the rest stood in for;
    its exit status, and what it wrote: the summary line, the issue's
    body, the record and the log."""
    kept: dict = {}

    def file_issue(title, passed, night, body, log, tag) -> str:
        kept["summary"] = night["summary"]
        kept["body"] = body()
        return "issue=#2976" if not passed else ""

    if suite is None:
        monkeypatch.setattr(gates, "python_half", lambda *a, **k: 0)
    else:
        monkeypatch.chdir(suite)
    monkeypatch.setattr(gates, "find_pytest", lambda cfg: PYTEST)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc123", ""))
    monkeypatch.setattr(gates, "load_metrics", lambda: _Metrics(kept))
    monkeypatch.setattr(gates, "_git", lambda *a: "0" * 40)
    monkeypatch.setattr(
        gates,
        "nightly_cargo",
        cargo or (lambda *a: SimpleNamespace(rc=0, cases=[], stats={})),
    )
    monkeypatch.setattr(gates, "cargo_summary", lambda *a: "  cargo=1/0/0")
    monkeypatch.setattr(
        gates,
        "nightly_cross_backend",
        lambda *a: (0, "  cross-backend=HIP:pass", {"status": "pass"}),
    )
    monkeypatch.setattr(
        gates, "nightly_coverage", lambda *a: (0, "  coverage=none", [])
    )
    monkeypatch.setattr(
        gates,
        "Peaks",
        lambda *a: SimpleNamespace(rss=lambda: None, device=lambda: None),
    )
    monkeypatch.setattr(gates, "report_peaks", lambda *a: None)
    monkeypatch.setattr(gates, "slow_report", lambda *a: 0)
    monkeypatch.setattr(gates, "file_issue", file_issue)
    monkeypatch.setattr(gates, "nightly_timing", lambda *a: None)
    args = SimpleNamespace(
        preset="default",
        jobs="8",
        report=str(tmp_path / "reports"),
        rev="origin/main",
        issue_title="Nightly fails on origin/main",
        only=None,
    )
    cfg = {
        "GPU_HIP_PRESETS": "hip",
        "BUILD_JOBS": "8",
        "JOBS": jobs,
        "SLOW_TIER_REPORTS": str(tmp_path / "reports"),
        "METRICS_HOST": "",
        "PRIMARY_ROOT": str(tmp_path),
        "METRICS_WORKTREE": "m",
    }
    rc = gates.nightly_run(args, cfg)
    (log,) = (tmp_path / "reports").glob("nightly-*.log")
    kept["log"] = log.read_text()
    return rc, kept


def _status(record: dict) -> dict[str, str]:
    return {c["name"]: c["status"] for c in record["cases"] if "name" in c}


def test_each_case_has_its_started_and_finished_line(tmp_path: Path) -> None:
    """The plugin's lines, read back: every case started and finished, the
    hang's outcome `timeout`, nothing left in flight."""
    suite = _plant(tmp_path / "suite", timeout=2)
    log = tmp_path / "log"
    env = dict(os.environ, PYTHONPATH=str(gates.PYTEST_PLUGINS))
    gates.run_phase(
        "pytest",
        [PYTEST, "-n", "2", "-q", "-p", "no:cacheprovider", "-p", "case_lines"]
        + ["-p", "timeout", "--rootdir", str(suite), str(suite)],
        log,
        env=env,
    )
    lines = gates.pytest_lines(log)
    assert {n: o for n, (o, _) in lines.finished.items()} == {
        "test_plant.py::test_ok": "passed",
        "test_plant.py::test_fails": "failed",
        "test_plant.py::test_skipped": "skipped",
        HANG: "timeout",
    }
    assert lines.unfinished == []
    assert 2.0 <= lines.finished[HANG][1] < 30
    os.kill(int((suite / "child.pid").read_text()), signal.SIGKILL)


def test_a_hung_case_fails_at_its_timeout_and_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance 3 of #3900: the hang fails at its own timeout, an
    ordinary failure in the record, and is named on the summary line and
    in the issue's body; its child process goes with it."""
    suite = _plant(tmp_path / "suite", timeout=2)
    rc, kept = _night(monkeypatch, tmp_path, suite, jobs="2")
    assert rc == 1
    assert "test.py nightly FAIL(rc=1)" in kept["summary"]
    assert f"pytest-timeout={HANG}" in kept["summary"]
    assert "pytest-unfinished" not in kept["summary"]
    assert f"pytest: {HANG} timed out" in kept["body"]
    assert f"`{HANG}` (pytest)" in kept["body"]
    assert _status(kept["record"])[HANG] == "fail"
    # The case's own child outlives a case's timeout (a rerun's does not:
    # subprocess.run kills it as the timeout's exception passes).
    os.kill(int((suite / "child.pid").read_text()), signal.SIGKILL)


def test_a_phase_past_its_deadline_names_the_cases_in_flight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance 4 of #3900, by the deadline: the case's own timeout is a
    minute, the phase's three seconds. The phase is killed, its process
    group with it, and the night still writes its summary line, its record
    (from the lines, since pytest wrote no report) and its issue, naming
    the case from its started line."""
    suite = _plant(tmp_path / "suite", timeout=60)
    monkeypatch.setattr(gates, "PYTEST_DEADLINE", 3.0)
    began = time.monotonic()
    rc, kept = _night(monkeypatch, tmp_path, suite, jobs="2")
    assert time.monotonic() - began < 40
    assert rc == gates.DEADLINE_RC
    assert f"pytest-unfinished={HANG}" in kept["summary"]
    assert "metrics=aaaaaaaaaaaa" in kept["summary"]
    assert "past its deadline of 3 s, killed" in kept["log"]
    assert f"pytest: {HANG} started and never finished" in kept["body"]
    assert "killed at its 3 s deadline" in kept["body"]
    status = _status(kept["record"])
    assert status[HANG] == "fail"
    assert status["test_plant.py::test_ok"] == "pass"
    # The group's SIGKILL is sent, but the grandchild's exit and its reap
    # by whoever inherits it are its own; give them a bounded while (#4356).
    assert _gone(int((suite / "child.pid").read_text()), within=10.0)


def test_a_phase_killed_from_outside_names_the_case_in_flight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance 4 of #3900, by a SIGKILL from another process before the
    case's own timeout (a minute): the night goes on and names the case
    from its started line."""
    suite = _plant(tmp_path / "suite", timeout=60, killer=True)
    killed = "test_plant.py::test_hangs_and_is_killed"
    rc, kept = _night(monkeypatch, tmp_path, suite, jobs="")
    assert rc == 128 + signal.SIGKILL
    assert f"pytest-unfinished={killed}" in kept["summary"]
    assert f"pytest: {killed} started and never finished" in kept["body"]
    assert _status(kept["record"])[killed] == "fail"


def _gone(pid: int, within: float) -> bool:
    """Whether the process ends within `within` seconds: reaped, or a
    zombie that waits only to be reaped."""
    until = time.monotonic() + within
    while True:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            return True
        # The state follows the command name's closing parenthesis.
        if stat.rsplit(")", 1)[1].split()[0] in ("Z", "X"):
            return True
        if time.monotonic() >= until:
            return False
        time.sleep(0.05)


def test_the_dry_run_names_the_deadline() -> None:
    plan = gates.nightly_plan(
        SimpleNamespace(rev="origin/main", preset="default", only=None),
        {
            "NIGHTLY_WORKTREE": "w",
            "GPU_HIP_PRESETS": "hip",
            "SLOW_TIER_REPORTS": "r",
        },
    )
    assert any(f"{gates.PYTEST_DEADLINE:g} s deadline" in p for p in plan)


def test_the_lines_are_read_to_pytests_own_sections(tmp_path: Path) -> None:
    """A node id with spaces is read whole, and a line quoted in a failure's
    captured output (after `= FAILURES =`) is none of the run's."""
    log = tmp_path / "log"
    log.write_text(
        "nightly: before the phase\n"
        "pytest: started t.py::test_a[x y]\n"
        "..\n"
        "pytest: finished passed 0.25s t.py::test_a[x y]\n"
        "pytest: started t.py::test_b\n"
        "pytest: finished failed 1.00s t.py::test_b\n"
        f"{'=' * 35} FAILURES {'=' * 35}\n"
        "pytest: started planted.py::test_quoted\n"
    )
    lines = gates.pytest_lines(log)
    assert lines.finished == {
        "t.py::test_a[x y]": ("passed", 0.25),
        "t.py::test_b": ("failed", 1.0),
    }
    assert lines.unfinished == []


# --- the cargo half: case_runner.py's per-binary deadline ---------------------

# A stand-in libtest binary: `--list` lists its two cases; a run prints the
# first's line, then, as libtest does with one test thread, the second's
# name before it runs, and hangs on a child process (its pid written down).
# With `--test-threads=4` it prints no name before the hang, as libtest's
# parallel run does not.
_LIBTEST = """
import os, subprocess, sys, time
from pathlib import Path
if "--list" in sys.argv:
    print("tests::quick: test")
    print("tests::hangs: test")
    print()
    print("2 tests, 0 benchmarks")
    sys.exit(0)
print()
print("running 2 tests")
print("test tests::quick ... ok <0.001s>", flush=True)
if "--test-threads=1" in sys.argv:
    print("test tests::hangs ... ", end="", flush=True)
child = subprocess.Popen(["sleep", "600"])
Path(sys.argv[0]).with_name("child.pid").write_text(str(child.pid))
child.wait()
"""
_EXE = "target/debug/deps/plant-0123456789abcdef"


def _libtest(root: Path) -> Path:
    exe = root / _EXE
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text(f"#!{sys.executable}\n{_LIBTEST}")
    exe.chmod(0o755)
    return exe


def _runner(exe: Path, threads: int, log: Path) -> subprocess.CompletedProcess:
    """case_runner.py over `exe`, its deadline two seconds."""
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(_ROOT / 'devtools')!r})\n"
        "import case_runner\n"
        "case_runner.DEADLINE = 2.0\n"
        "sys.exit(case_runner.main(sys.argv[1:]))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script, str(exe), f"--test-threads={threads}"],
        env=dict(os.environ, FB_CASE_RUNNER_LOG=str(log)),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize("threads", [1, 4])
def test_a_hung_binary_is_killed_at_its_deadline_naming_the_case(
    tmp_path: Path, threads: int
) -> None:
    """The runner kills a binary past its deadline, its child with it, and
    names the case still running: from its unfinished line with one test
    thread, from the binary's list less the cases that ended with more. The
    case is a libtest failure, its peak RSS still logged."""
    exe = _libtest(tmp_path)
    rss = tmp_path / "rss.jsonl"
    began = time.monotonic()
    run = _runner(exe, threads, rss)
    assert time.monotonic() - began < 30
    assert run.returncode == 124
    out = run.stdout.splitlines()
    assert "test tests::quick ... ok <0.001s>" in out
    assert "test tests::hangs ... FAILED" in out
    named = [m for x in out if (m := gates.CARGO_UNFINISHED.match(x))]
    assert [(m["binary"], m["case"]) for m in named] == [("plant", "tests::hangs")]
    assert gates.TEST_OUTCOME.match("test tests::hangs ... FAILED")
    assert [json.loads(x)["binary"] for x in rss.read_text().splitlines()] == ["plant"]
    assert _gone(int((exe.parent / "child.pid").read_text()), within=10.0)


def test_a_hung_case_past_uncaptured_output_is_the_one_named(
    tmp_path: Path,
) -> None:
    """#4076: a case whose outcome came on a later line, past output
    libtest does not capture, ended; the case hung after its own logged
    name is the one still running, not every case the list names."""
    exe = tmp_path / _EXE
    exe.parent.mkdir(parents=True, exist_ok=True)
    body = _LIBTEST.replace(
        'print("test tests::quick ... ok <0.001s>", flush=True)',
        'print("test tests::quick ... [info] a step logs", flush=True)\n'
        'print("ok <0.001s>", flush=True)',
    ).replace(
        'print("test tests::hangs ... ", end="", flush=True)',
        'print("test tests::hangs ... [info] it logs too", flush=True)',
    )
    exe.write_text(f"#!{sys.executable}\n{body}")
    exe.chmod(0o755)
    run = _runner(exe, 1, tmp_path / "rss.jsonl")
    assert run.returncode == 124
    out = run.stdout.splitlines()
    named = [m for x in out if (m := gates.CARGO_UNFINISHED.match(x))]
    assert [(m["binary"], m["case"]) for m in named] == [("plant", "tests::hangs")]
    cases = gates.cargo_cases(["     Running unittests src/lib.rs (/t/x)", *out])
    assert [(c["name"].rsplit("::", 1)[-1], c["status"]) for c in cases] == [
        ("quick", "pass"),
        ("hangs", "fail"),
    ]


def test_a_hung_cargo_case_is_named_by_the_night(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance 5 of #3900: the cargo half's hung case, its binary killed
    at its deadline by the runner, is named on the summary line and in the
    issue, and is a `fail` case of the record."""
    exe = _libtest(tmp_path)

    def cargo(tag, cfg, preset, jobs, log, peaks, link_free=True):
        run = _runner(exe, 1, tmp_path / "rss.jsonl")
        text = f"     Running unittests src/lib.rs ({exe})\n" + run.stdout
        with log.open("a") as f:
            f.write(text)
        return SimpleNamespace(
            rc=101, cases=gates.cargo_cases(text.splitlines()), stats={}
        )

    rc, kept = _night(monkeypatch, tmp_path, None, cargo=cargo)
    assert rc == 101
    assert "cargo-unfinished=plant::tests::hangs" in kept["summary"]
    assert (
        "cargo: plant::tests::hangs still running at its binary's 2 s deadline"
        in (kept["body"])
    )
    assert _status(kept["record"])["? src/lib.rs::tests::hangs"] == "fail"
    assert "`? src/lib.rs::tests::hangs`" in kept["body"]
