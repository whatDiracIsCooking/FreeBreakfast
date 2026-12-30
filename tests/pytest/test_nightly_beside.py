"""The nightly's legs beside its cargo half (docs/testing.md, "Beside the
cargo half"): the cores cut in two and each side pinned, pytest and the
cross-backend compile overlapping the cargo half over fake phases, each
leg's log, summary fields and record cases, what a failed, killed or
broken leg leaves, and the real legs' processes on their side's cores with
no card taken. Nothing here builds or needs a GPU."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_nightly_beside", _ROOT / "devtools" / "test.py")
metrics = _load(
    "devtools_metrics_for_nightly_beside", _ROOT / "devtools" / "metrics.py"
)
stale = _load(
    "devtools_nightly_stale_for_nightly_beside", _ROOT / "devtools" / "nightly_stale.py"
)


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_*.
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)


def _cfg(tmp_path: Path) -> dict[str, str]:
    return {
        "GPU_HIP_PRESETS": "hip hip-asan ci-hip",
        "BUILD_JOBS": "8",
        "JOBS": "8",
        "SLOW_TIER_REPORTS": str(tmp_path / "reports"),
        "METRICS_HOST": "",
        "PRIMARY_ROOT": str(tmp_path),
        "METRICS_WORKTREE": "m",
        "NIGHTLY_WORKTREE": ".claude/worktrees/nightly",
    }


# --- the legs beside the cargo half ---------------------------------------------


def test_the_cores_split_by_whole_physical_cores() -> None:
    # Eight CPUs, two threads a core, numbered as an x86 box numbers them:
    # CPU n and n + 4 are one core's.
    cores = gates.split_cores(range(8), core=lambda cpu: cpu % 4)
    assert cores.cargo == {0, 4, 1, 5} and cores.beside == {2, 6, 3, 7}
    # An odd count: the larger half is the cargo half's.
    odd = gates.split_cores([0, 1, 2, 5, 9], core=lambda cpu: cpu)
    assert odd.cargo == {0, 1, 2} and odd.beside == {5, 9}
    # One core cannot be split, however many threads it has.
    assert gates.split_cores([3, 7], core=lambda cpu: 0) is None
    assert gates.split_cores([], core=lambda cpu: cpu) is None
    # This box's own, by sysfs: two sides, no CPU on both, none lost.
    mine = os.sched_getaffinity(0)
    real = gates.split_cores(mine)
    if real is not None:
        assert not real.cargo & real.beside and real.cargo | real.beside == mine
        assert not {gates.core_of(c) for c in real.cargo} & {
            gates.core_of(c) for c in real.beside
        }


def test_each_sides_jobs_are_held_to_its_cores() -> None:
    assert gates.capped("12", 8) == "8" and gates.capped("4", 8) == "4"
    assert gates.capped("", 8) == "8"
    assert gates.cpu_list({0, 1, 2, 3, 8, 10, 11}) == "0-3,8,10-11"
    cores = gates.NightCores(frozenset(range(12)), frozenset(range(12, 24)))
    # Half the side's cores the workers', half the one rerun's pools'.
    assert gates.pytest_workers({"JOBS": "8"}, cores) == "6"
    assert gates.pytest_workers({"JOBS": "4"}, cores) == "4"
    one = gates.NightCores(frozenset({0}), frozenset({1}))
    assert gates.pytest_workers({"JOBS": "8"}, one) == "1"
    # Alone, JOBS as given; no xdist stays none.
    assert gates.pytest_workers({"JOBS": "8"}, None) == "8"
    assert gates.pytest_workers({"JOBS": ""}, cores) == ""


_AFFINITY = "import os; print(sorted(os.sched_getaffinity(0)))"


def test_a_pinned_threads_processes_are_held_to_its_cores(tmp_path: Path) -> None:
    """pin holds the thread that calls it and each process that thread
    starts, and no other thread of the night."""
    mine = os.sched_getaffinity(0)
    if len(mine) < 2:
        pytest.skip("one CPU in this process's affinity: no second to pin apart")
    one = max(mine)
    seen: dict = {}

    def beside() -> None:
        gates.pin({one}, tmp_path / "log")
        seen["child"] = subprocess.run(
            [sys.executable, "-c", _AFFINITY],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    thread = threading.Thread(target=beside)
    thread.start()
    thread.join()
    assert seen["child"] == str([one])
    assert os.sched_getaffinity(0) == mine
    assert not (tmp_path / "log").exists()


def test_a_thread_that_cannot_be_pinned_says_so_and_runs_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(pid, cpus):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(gates.os, "sched_setaffinity", refuse)
    gates.pin({0, 1, 5}, tmp_path / "log")
    assert "cores: not pinned to 0-1,5:" in (tmp_path / "log").read_text()


@pytest.mark.parametrize(
    ("argv", "split"),
    [
        (["nightly"], True),
        (["nightly", "--only", "cargo,pytest"], True),
        (["nightly", "--only", "cargo,cross-backend,coverage"], True),
        (["nightly", "--only", "pytest,cross-backend"], False),
        (["nightly", "--only", "cargo,coverage"], False),
        (["nightly", "--preset", "hip"], False),
    ],
)
def test_one_side_alone_keeps_every_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, argv: list[str], split: bool
) -> None:
    monkeypatch.setattr(gates.os, "sched_getaffinity", lambda pid: set(range(8)))
    monkeypatch.setattr(gates, "core_of", lambda cpu: cpu)
    args = gates.parse(argv)
    cfg = _cfg(tmp_path)
    preset = args.preset or "default"
    log = tmp_path / "n.log"
    night = gates.Night(
        cfg, preset, gates.backend_of_preset(preset, cfg), "12", log, args.only
    )
    cores = gates.night_cores(night)
    if not split:
        assert cores is None and not log.exists()
        return
    assert cores == (frozenset(range(4)), frozenset(range(4, 8)))
    # The budget is split, not doubled: each side's jobs within its cores.
    assert log.read_text() == (
        "nightly: cores: the cargo half on 0-3 (-j 4); beside it, on 4-7,"
        " pytest (-n 2) and then the cross-backend compile (-j 4)\n"
    )


class _BesideMetrics:
    """metrics.py stood in for: the record kept, nothing appended."""

    MetricsError = RuntimeError
    Where = metrics.Where
    Extras = metrics.Extras

    def __init__(self, kept: dict) -> None:
        self.kept = kept

    def probe(self, *a):
        return {}, {}

    def host_name(self, *a):
        return "box"

    def make_record(self, *, where, extras, **k):
        self.kept["record"] = {**where._asdict(), **extras._asdict(), **k}
        return {"commit": "0" * 40, "cases": k["cases"], "host": "box"}

    def append(self, *a):
        return "1" * 40, "metrics"

    def junit_cases(self, path: Path) -> list[dict]:
        return metrics.junit_cases(path)


def _stand_in(monkeypatch: pytest.MonkeyPatch, kept: dict) -> None:
    """What a night here never runs for real: the tree's revision, the
    record's store, the peaks, the slow-case check and the timing page."""
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc123", ""))
    monkeypatch.setattr(gates, "load_metrics", lambda: _BesideMetrics(kept))
    monkeypatch.setattr(gates, "_git", lambda *a: "0" * 40)
    monkeypatch.setattr(gates, "nightly_timing", lambda *a: None)
    monkeypatch.setattr(
        gates,
        "Peaks",
        lambda *a: SimpleNamespace(rss=lambda: None, device=lambda: None),
    )
    monkeypatch.setattr(gates, "report_peaks", lambda *a: None)
    monkeypatch.setattr(gates, "slow_report", lambda *a: 0)


_CROSS_CASE = {
    "name": "devtools/cross-backend-check.sh::HIP",
    "binary": "devtools/cross-backend-check.sh",
    "status": "pass",
    "seconds": 1.0,
}


_ENDS = ("the cargo half ends first", "the legs beside end first")


@pytest.fixture(params=_ENDS)
def ends(request: pytest.FixtureRequest) -> str:
    """Which side of the night ends first: the night fixes no order
    between them, so each case over a faked night holds in both."""
    return request.param


class _Sides:
    """The faked night's two sides, each waiting (up to ten seconds, never
    a sleep) on the other: to have started, so the sides overlap, and, the
    side that is to end last, for the other to have ended. What happened
    goes into `kept`, its `order` the events in the order they came."""

    def __init__(self, kept: dict, *, cargo_first: bool) -> None:
        self.kept = kept
        self.cargo_first = cargo_first
        self.started = {"pytest": threading.Event(), "cargo": threading.Event()}
        self.ended = {"cargo": threading.Event(), "beside": threading.Event()}

    def enter(self, name: str, other: str) -> None:
        self.kept["order"].append(f"{name} starts")
        self.kept[f"{name}_thread"] = threading.current_thread().name
        self.started[name].set()
        self.kept[f"{name}_saw_{other}"] = self.started[other].wait(10)

    def _ends(self, name: str, other: str, *, first: bool) -> None:
        if not first:
            self.kept["waited"] = self.ended[other].wait(10)
        self.kept["order"].append(f"{name} ends")
        self.ended[name].set()

    def cargo_ends(self) -> None:
        self._ends("cargo", "beside", first=self.cargo_first)

    def beside_ends(self) -> None:
        self._ends("beside", "cargo", first=not self.cargo_first)

    def ended_as_forced(self) -> bool:
        """Whether the side that was to end last saw the other end, and
        the two ended in that order."""
        order = self.kept["order"]
        return self.kept.get("waited") is True and self.cargo_first == (
            order.index("cargo ends") < order.index("beside ends")
        )


def _beside_night(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ends: str,
    *,
    pytest_rc: int = 0,
    pytest_lines: tuple[str, ...] = ("pytest: finished passed 0.01s t.py::test_a",),
    pytest_raises: bool = False,
    cargo_rc: int = 0,
) -> tuple[int | None, dict]:
    """nightly_run on eight one-thread cores with every phase faked: pytest
    and the cargo half each wait, up to ten seconds, for the other to have
    started, so `overlapped` says they ran at once without a sleep, and
    the side `ends` names last waits for the other to have ended, so the
    two sides end in that order (`ended_as_forced`). Its
    status (None when the night raised) and what it left: each phase's
    thread, cores, jobs and log, the summary, the record, the issue's
    failures and the night's log."""
    kept: dict = {"order": [], "pins": {}, "raised": None}
    sides = _Sides(kept, cargo_first=ends == _ENDS[0])
    enter, beside_ends = sides.enter, sides.beside_ends

    def pin(cpus, log) -> None:
        kept["pins"].setdefault(threading.current_thread().name, []).append(set(cpus))

    def python_half(tag, cfg, log, junit) -> int:
        enter("pytest", "cargo")
        kept.update(pytest_jobs=cfg["JOBS"], pytest_log=log)
        with log.open("a") as f:
            f.write("".join(line + "\n" for line in pytest_lines))
        kept["order"].append("pytest ends")
        if pytest_raises:
            # The legs beside end here, no cross-backend leg run.
            beside_ends()
            raise RuntimeError("the pytest leg broke")
        return pytest_rc

    def cargo(tag, cfg, preset, jobs, log, peaks, *, link_free=True):
        enter("cargo", "pytest")
        kept.update(cargo_jobs=jobs, cargo_log=log)
        gates.say("cargo: its own line", log=log)
        sides.cargo_ends()
        case = {"name": "a::b", "binary": "a", "status": "pass", "seconds": 2.0}
        return gates.CargoNight(cargo_rc, gates.Counts(1, 0, 0), [case], [], {})

    def cross(tag, backend, jobs, log):
        kept["order"].append("cross-backend")
        kept.update(
            cross_jobs=jobs, cross_log=log, cross_thread=threading.current_thread().name
        )
        gates.say("nightly: cross-backend HIP: pass (1.0 s)", log=log)
        beside_ends()
        return 0, "  cross-backend=HIP:pass  kernel-tidy=pass", dict(_CROSS_CASE)

    def coverage(*a):
        kept["order"].append("coverage")
        kept["coverage_thread"] = threading.current_thread().name
        return 0, "  coverage=96.0%", []

    def file_issue(title, night, body, log, tag, *, passed) -> str:
        kept.update(summary=night["summary"], passed=passed)
        if not passed:
            body()
        return ""

    def issue_body(night, failed, record, log) -> str:
        kept["failed"] = list(failed)
        return ""

    monkeypatch.setattr(gates.os, "sched_getaffinity", lambda pid: set(range(8)))
    monkeypatch.setattr(gates, "core_of", lambda cpu: cpu)
    monkeypatch.setattr(gates, "pin", pin)
    _stand_in(monkeypatch, kept)
    monkeypatch.setattr(gates, "python_half", python_half)
    monkeypatch.setattr(gates, "nightly_cargo", cargo)
    monkeypatch.setattr(gates, "nightly_cross_backend", cross)
    monkeypatch.setattr(gates, "nightly_coverage", coverage)
    monkeypatch.setattr(gates, "file_issue", file_issue)
    monkeypatch.setattr(gates, "nightly_issue_body", issue_body)
    report = tmp_path / "reports"
    args = gates.parse(["nightly", "--report", str(report), "--jobs", "12"])
    args.issue_title = "Nightly fails on origin/main"
    rc = None
    try:
        rc = gates.nightly_run(args, _cfg(tmp_path))
    except RuntimeError as e:
        kept["raised"] = str(e)
    (log,) = report.glob("nightly-*-abc123-default.log")
    kept.update(log=log, text=log.read_text())
    kept["overlapped"] = kept.get("pytest_saw_cargo") and kept.get("cargo_saw_pytest")
    kept["ended_as_forced"] = sides.ended_as_forced()
    return rc, kept


def _as_promised(order: list[str]) -> bool:
    """What the night promises of a whole night's order, and no more:
    within the legs beside, pytest ends before the cross-backend compile
    starts; coverage comes last, after both sides have ended. Between the
    cargo half and the legs beside it, nothing."""
    return (
        order.index("pytest ends") < order.index("cross-backend")
        and order[-1] == "coverage"
        and {"cargo ends", "beside ends"} <= set(order[:-1])
    )


def test_pytest_and_the_cargo_half_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    rc, kept = _beside_night(tmp_path, monkeypatch, ends)
    assert rc == 0
    # Each started before the other ended, in threads apart; the cross-backend
    # compile follows pytest on its thread, and coverage, which takes the
    # card, waits for both sides.
    assert kept["overlapped"]
    assert kept["cargo_thread"] == "MainThread" == kept["coverage_thread"]
    assert kept["pytest_thread"] == kept["cross_thread"] != "MainThread"
    assert kept["pytest_thread"].startswith("nightly-beside")
    assert kept["ended_as_forced"] and _as_promised(kept["order"])


def test_the_two_sides_take_cores_apart_and_split_the_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    _, kept = _beside_night(tmp_path, monkeypatch, ends)
    cargo, beside = set(range(4)), set(range(4, 8))
    # The cargo half's thread is pinned for the half and given back every
    # core after it, for coverage; the legs' thread keeps its own.
    assert kept["pins"] == {
        "MainThread": [cargo, cargo | beside],
        kept["pytest_thread"]: [beside],
    }
    # --jobs 12 and JOBS=8 over four cores a side: 4 + 4 compile jobs, never
    # both at once on one side, and two pytest workers.
    assert (kept["cargo_jobs"], kept["cross_jobs"], kept["pytest_jobs"]) == (
        "4",
        "4",
        "2",
    )
    assert (
        "nightly: cores: the cargo half on 0-3 (-j 4); beside it, on 4-7"
        in (kept["text"])
    )


def test_each_leg_beside_has_a_log_of_its_own_appended_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    _, kept = _beside_night(tmp_path, monkeypatch, ends)
    results = kept["log"].with_suffix(".results")
    assert kept["cargo_log"] == kept["log"]
    assert kept["pytest_log"] == results / "pytest.log"
    assert kept["cross_log"] == results / "cross-backend.log"
    assert "t.py::test_a" in kept["pytest_log"].read_text()
    # The night's log: the cargo half's lines as they came, then each
    # beside log whole under its line, then the summary.
    lines = kept["text"].splitlines()
    at = [
        lines.index("cargo: its own line"),
        lines.index("--- nightly: pytest.log, run beside the cargo half ---"),
        lines.index("pytest: finished passed 0.01s t.py::test_a"),
        lines.index("--- nightly: cross-backend.log, run beside the cargo half ---"),
        lines.index("nightly: cross-backend HIP: pass (1.0 s)"),
    ]
    assert at == sorted(at)
    assert lines[-1].startswith("test.py nightly PASS")


def test_each_legs_result_reaches_the_summary_and_the_record_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    rc, kept = _beside_night(tmp_path, monkeypatch, ends)
    assert rc == 0 and kept["passed"] is True
    (line,) = (tmp_path / "reports" / "summary.log").read_text().splitlines()
    assert line.startswith(
        "test.py nightly PASS  rev=abc123  preset=default  mode=nightly  stamp="
    )
    # The fields in the night's order, whatever order the legs ended in.
    assert line.endswith(
        "  cargo=1/0/0  cargo-skipped=0  cross-backend=HIP:pass  kernel-tidy=pass"
        "  coverage=96.0%  metrics=111111111111"
    )
    night = stale.parse(line)
    assert night is not None and night.timer
    names = [c["name"] for c in kept["record"]["cases"]]
    assert names == ["t.py::test_a", "a::b", "devtools/cross-backend-check.sh::HIP"]
    assert kept["record"]["result"] == "pass"


def test_a_failed_pytest_phase_still_fails_the_night(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    lines = (
        "pytest: started t.py::test_a",
        "pytest: finished failed 0.01s t.py::test_a",
    )
    rc, kept = _beside_night(
        tmp_path, monkeypatch, ends, pytest_rc=1, pytest_lines=lines
    )
    assert rc == 1 and kept["passed"] is False
    assert kept["summary"].startswith("test.py nightly FAIL(rc=1)  rev=abc123")
    assert kept["failed"] == ["pytest (rc=1)"]
    # The cargo half passed beside it, whole, and every later leg ran.
    assert kept["overlapped"] and "cargo=1/0/0" in kept["summary"]
    assert kept["ended_as_forced"] and _as_promised(kept["order"])
    status = {c["name"]: c["status"] for c in kept["record"]["cases"]}
    assert status["t.py::test_a"] == "fail" and status["a::b"] == "pass"
    assert kept["record"]["result"] == "fail"


def test_a_pytest_phase_killed_beside_the_cargo_half_names_its_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    lines = (
        "pytest: started t.py::test_a",
        "pytest: finished passed 0.01s t.py::test_a",
        "pytest: started t.py::test_hangs",
    )
    rc, kept = _beside_night(
        tmp_path, monkeypatch, ends, pytest_rc=gates.DEADLINE_RC, pytest_lines=lines
    )
    assert rc == gates.DEADLINE_RC
    assert "  pytest-unfinished=t.py::test_hangs  cargo=1/0/0" in kept["summary"]
    assert kept["failed"] == [
        f"pytest (rc=124, killed at its {gates.PYTEST_DEADLINE:g} s deadline)",
        "pytest: t.py::test_hangs started and never finished",
    ]
    status = {c["name"]: c["status"] for c in kept["record"]["cases"]}
    assert status == {
        "t.py::test_a": "pass",
        "t.py::test_hangs": "fail",
        "a::b": "pass",
        "devtools/cross-backend-check.sh::HIP": "pass",
    }
    assert kept["ended_as_forced"] and _as_promised(kept["order"])


def test_a_failed_cargo_half_leaves_the_legs_beside_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    rc, kept = _beside_night(tmp_path, monkeypatch, ends, cargo_rc=101)
    assert rc == 101 and kept["failed"] == ["cargo half (rc=101)"]
    assert "cross-backend=HIP:pass" in kept["summary"]
    assert "t.py::test_a" in [c["name"] for c in kept["record"]["cases"]]


def test_a_leg_beside_that_raises_is_the_nights_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """An error in the beside thread is not lost with the thread: the night
    raises it as it did when pytest ran in the night's own, once the cargo
    half has ended, whichever side ended first, the leg's log kept in the
    night's."""
    rc, kept = _beside_night(tmp_path, monkeypatch, ends, pytest_raises=True)
    assert rc is None and kept["raised"] == "the pytest leg broke"
    assert kept["ended_as_forced"]
    assert "cargo ends" in kept["order"] and "coverage" not in kept["order"]
    assert "--- nightly: pytest.log, run beside the cargo half ---" in kept["text"]
    assert not (tmp_path / "reports" / "summary.log").exists()
    # The night's thread has its cores back.
    assert kept["pins"]["MainThread"][-1] == set(range(8))


_PLANTED = """\
import os
from pathlib import Path


def test_where_it_runs():
    Path(__file__).with_name("cores").write_text(str(sorted(os.sched_getaffinity(0))))
"""
_CROSS_STUB = f"""\
#!{sys.executable}
import os, sys
from pathlib import Path

Path(__file__).with_name("cores").write_text(str(sorted(os.sched_getaffinity(0))))
print("cross-backend-check: cannot run -- a stub with no toolchain")
sys.exit(2)
"""


def test_the_real_legs_beside_take_no_card_and_keep_to_their_cores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """nightly_run with its real pytest phase over a planted suite and its
    real cross-backend leg over a stub script that cannot run: neither takes
    the card's lock, which the cargo half alone does, and each one's
    process is on the beside cores while the cargo half's is on its own.
    The script's exit 2 is the night's named skip."""
    mine = os.sched_getaffinity(0)
    cores = gates.split_cores(mine)
    if cores is None:
        pytest.skip("one core in this process's affinity: nothing to split")
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "pytest.ini").write_text("[pytest]\ntimeout = 60\n")
    (suite / "test_plant.py").write_text(_PLANTED)
    stub = tmp_path / "cross" / "cross-backend-check.sh"
    stub.parent.mkdir()
    stub.write_text(_CROSS_STUB)
    stub.chmod(0o755)
    kept: dict = {"cards": []}

    class Card:
        def __init__(self, backend, cfg) -> None:
            kept["cards"].append((backend, threading.current_thread().name))

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            return None

    def cargo(tag, cfg, preset, jobs, log, peaks, *, link_free=True):
        with gates.Card("cuda", cfg):
            kept["cargo"] = subprocess.run(
                [sys.executable, "-c", _AFFINITY],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        return gates.CargoNight(0, gates.Counts(1, 0, 0), [], [], {})

    monkeypatch.chdir(suite)
    pytest_bin = str(Path(sys.executable).parent / "pytest")
    monkeypatch.setattr(gates, "find_pytest", lambda cfg: pytest_bin)
    monkeypatch.setattr(gates, "CROSS_BACKEND", stub)
    monkeypatch.setattr(gates, "Card", Card)
    _stand_in(monkeypatch, kept)
    monkeypatch.setattr(gates, "nightly_cargo", cargo)
    report = tmp_path / "reports"
    args = gates.parse(
        ["nightly", "--only", "pytest,cargo,cross-backend", "--report", str(report)]
    )
    rc = gates.nightly_run(args, {**_cfg(tmp_path), "JOBS": ""})
    (line,) = (report / "summary.log").read_text().splitlines()
    assert rc == 0, line
    assert kept["cards"] == [("cuda", "MainThread")]
    assert kept["cargo"] == str(sorted(cores.cargo))
    assert (suite / "cores").read_text() == str(sorted(cores.beside))
    assert (stub.parent / "cores").read_text() == str(sorted(cores.beside))
    assert os.sched_getaffinity(0) == mine
    assert "cross-backend=HIP:skip  kernel-tidy=skip" in line
    (log,) = report.glob("nightly-*-abc123-default.log")
    text = log.read_text()
    assert (
        "nightly: cross-backend HIP: SKIPPED, could not run: cross-backend-check:"
        " cannot run -- a stub with no toolchain" in text
    )
    assert "pytest: finished passed" in text
