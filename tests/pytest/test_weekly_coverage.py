"""The coverage run's one recorded home (docs/testing.md, "Coverage", "The
weekly run"): the weekly's coverage leg, its place among the legs, its
deadline, its record, floors and badge, what fails the week and what a cut
leg leaves; and the night, which runs none and says so. Every run and
every other leg is stood in for. Nothing here runs cargo-llvm-cov, builds,
needs a GPU, or files a real issue."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_UNITS = _ROOT / "devtools" / "systemd"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_weekly_coverage", _ROOT / "devtools" / "test.py")


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_*.
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)


class _Metrics:
    """metrics.py stood in for: each record and each badge kept."""

    MetricsError = gates.load_metrics().MetricsError
    Where = gates.load_metrics().Where
    Extras = gates.load_metrics().Extras
    COVERAGE_SCHEMA = 2
    BADGE_BRANCH = "badges"

    def __init__(self) -> None:
        self.coverage: list[dict] = []
        self.badges: list[dict] = []

    def host_name(self, _override: str = "") -> str:
        return "box"

    def probe(self, *_a):
        return None, {}

    def make_record(self, *, where, extras, **kw) -> dict:
        return {"commit": "0" * 40, "cases": [], **where._asdict(), **kw}

    def append(self, record: dict, *_a):
        return "a" * 40, Path("runs/2026-12.jsonl")

    def append_coverage(self, record: dict, *_a):
        self.coverage.append(record)
        return "c" * 40, Path("coverage/2026-12.jsonl")

    def publish_badge(self, record: dict, *_a, **_k) -> str:
        self.badges.append(record)
        return "b" * 40


def _cfg(tmp_path: Path) -> dict[str, str]:
    return {
        "GPU_HIP_PRESETS": "hip",
        "BUILD_JOBS": "8",
        "SLOW_TIER_REPORTS": str(tmp_path / "reports"),
        "METRICS_HOST": "",
        "PRIMARY_ROOT": str(tmp_path),
        "METRICS_WORKTREE": "m",
    }


def _args(tmp_path: Path, title: str) -> SimpleNamespace:
    return SimpleNamespace(
        preset="default",
        jobs="8",
        report=str(tmp_path / "reports"),
        rev="origin/main",
        issue_title=title,
        only=None,
    )


def _never(name: str):
    def f(*a, **k):
        raise AssertionError(f"{name} was called")

    return f


_GOOD = {"fb-a": {"count": 1000, "covered": 960}}
_FLOORS = "[total]\nfloor = 95.0\n[crates]\nfb-a = { floor = 95.0 }\n"


def _week(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    coverage_run,
    floor_text: str = _FLOORS,
) -> SimpleNamespace:
    """weekly_run with its real coverage leg over `coverage_run`, every
    other leg a result that names itself in `order`, the record and the
    issue stood in for. What the week left: its exit status, summary line,
    log, the order its legs ran in, the deadline each ran under, the
    coverage records and badges, and the failures and coverage cases of
    its issue."""
    floors = tmp_path / "coverage_floor.toml"
    floors.write_text(floor_text)
    recorder = _Metrics()
    kept = SimpleNamespace(order=[], deadlines={}, metrics=recorder, passed=None)

    def leg(name: str, got):
        def run(*a):
            kept.order.append(name)
            return got

        return run

    def run_coverage(*a):
        kept.order.append("coverage")
        under = gates.testpy.shared._LEG
        kept.deadlines["coverage"] = (under.leg, under.seconds)
        return coverage_run(*a)

    def file_issue(title, week, body, log, tag, *, passed) -> str:
        kept.passed, kept.summary, kept.title = passed, week["summary"], title
        body()
        return "issue=#1" if not passed else ""

    def failure_body(week, failed, cases, excerpt) -> str:
        kept.failed = list(failed)
        kept.cases = [c["name"] for c in cases if c["binary"] == "coverage"]
        return ""

    zero = [0, 0, 0]
    for name, got in {
        "weekly_heavy": gates.HeavyLeg(0, zero, [], []),
        "weekly_memcheck": gates.WeeklyLeg(0, zero, [], [], []),
        "weekly_asan": gates.AsanLeg(0, zero, [], []),
        "weekly_props": gates.PropsLeg(0, zero, []),
        "weekly_miri": gates.MiriLeg(0, zero, [], []),
        "weekly_generators": gates.GeneratorsLeg(0, 40, 24, []),
        "weekly_mutants": gates.MutantsLeg(0, [0, 0, 0, 0], [], None),
    }.items():
        monkeypatch.setattr(gates, name, leg(name.removeprefix("weekly_"), got))
    monkeypatch.setattr(gates, "COVERAGE_FLOOR", floors)
    monkeypatch.setattr(gates, "coverage_run", run_coverage)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc123", ""))
    monkeypatch.setattr(gates, "load_metrics", lambda: recorder)
    monkeypatch.setattr(gates, "_git", lambda *a: "0" * 40)
    monkeypatch.setattr(gates, "file_issue", file_issue)
    # The issue's body, and the badge's Pages trigger, which must not reach
    # the real repository.
    monkeypatch.setattr(
        gates,
        "load_nightly_issue",
        lambda: SimpleNamespace(
            gh_runner=lambda cwd: lambda args, stdin: "",
            IssueError=Exception,
            failure_body=failure_body,
            excerpt=lambda text: "",
        ),
    )
    kept.rc = gates.weekly_run(_args(tmp_path, gates.WEEKLY_TITLE), _cfg(tmp_path))
    (log,) = (tmp_path / "reports").glob("weekly-*-abc123-default.log")
    kept.log = log.read_text() if log.is_file() else ""
    return kept


def _ran(crates: dict, rc: int = 0):
    return lambda *a: gates.CoverageRun(rc, ["fb-a"], crates, [], None)


# --- the weekly's leg ---------------------------------------------------------------


def test_the_week_runs_its_coverage_leg_after_asan_and_records_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    week = _week(monkeypatch, tmp_path, _ran(_GOOD))
    assert week.rc == 0 and week.passed is True
    # The card's legs in turn, coverage the last of them, then the legs
    # that need none.
    assert week.order == [
        "heavy",
        "memcheck",
        "asan",
        "coverage",
        "props",
        "miri",
        "generators",
        "mutants",
    ]
    assert week.deadlines == {"coverage": ("coverage", 7 * 3600.0)}
    assert "test.py weekly PASS " in week.summary
    assert (
        "  asan-unrun=0  coverage=96.0%  coverage-floor=pass"
        "  coverage-metrics=cccccccccccc  props=0/0/0" in week.summary
    )
    # One `coverage` record, the run's table, and the badge is its.
    (record,) = week.metrics.coverage
    assert record["kind"] == "coverage" and record["result"] == "pass"
    assert record["crates"] == _GOOD and record["preset"] == "default"
    assert week.metrics.badges == [record]
    assert "weekly: coverage: 1 crate(s) -> " in week.log


def test_a_number_under_the_least_fails_the_week_and_is_named_in_its_issue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    week = _week(monkeypatch, tmp_path, _ran({"fb-a": {"count": 1000, "covered": 949}}))
    assert week.rc == 1 and week.passed is False
    assert week.title == "Weekly fails on origin/main"
    assert "test.py weekly FAIL(rc=1)" in week.summary
    assert "coverage=94.9%  coverage-floor=FAIL(2)" in week.summary
    assert week.failed == ["coverage (rc=1)"]
    assert week.cases == [
        "floor: total 94.9% (949/1000) is under 95.0%, the least (its mark 95.0%)",
        "floor: fb-a 94.9% (949/1000) is under 95.0%, the least (its mark 95.0%)",
    ]
    # The number is the series' all the same, and every later leg ran.
    assert len(week.metrics.coverage) == 1
    assert week.order[-4:] == ["props", "miri", "generators", "mutants"]


def test_a_number_under_its_mark_alone_warns_and_the_week_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    floors = "[total]\nfloor = 97.0\n[crates]\nfb-a = { floor = 97.0 }\n"
    week = _week(monkeypatch, tmp_path, _ran(_GOOD), floors)
    assert week.rc == 0 and week.passed is True
    assert "coverage-floor=pass warn(2)" in week.summary
    assert week.failed == [] and week.cases == []


def test_a_failing_case_fails_the_week_with_its_number_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    week = _week(monkeypatch, tmp_path, _ran(_GOOD, rc=1))
    assert week.rc == 1 and week.failed == ["coverage (rc=1)"]
    assert "coverage=96.0%  coverage-floor=pass" in week.summary
    (record,) = week.metrics.coverage
    assert record["result"] == "fail"


def test_a_run_with_no_report_fails_the_week_and_records_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # No cargo-llvm-cov: the run's exit 2, could not run, is no pass.
    week = _week(monkeypatch, tmp_path, _ran({}, rc=2))
    assert week.rc == 2 and week.failed == ["coverage (rc=2)"]
    assert "  coverage=none  props=" in week.summary
    assert week.metrics.coverage == [] and week.metrics.badges == []


def test_a_record_that_cannot_be_written_fails_the_week(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def refuse(self, record: dict, *_a):
        raise _Metrics.MetricsError("git push: no route")

    monkeypatch.setattr(_Metrics, "append_coverage", refuse)
    week = _week(monkeypatch, tmp_path, _ran(_GOOD))
    assert week.rc == 1
    assert "coverage-floor=pass  coverage-metrics=FAILED" in week.summary
    assert week.metrics.badges == []


def test_a_coverage_leg_cut_at_its_deadline_is_named_and_records_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def hangs(tag, cfg, preset, only, jobs, log):
        # The instrumented test run, still going at the leg's deadline; a
        # run cut there exports no report (coverage_export).
        cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
        rc, _ = gates.run_captured(cmd, None, log)
        assert rc == gates.DEADLINE_RC
        assert gates.run_captured(cmd, None, log) == (gates.DEADLINE_RC, [])
        return gates.CoverageRun(1, ["fb-a"], {}, [], None)

    monkeypatch.setitem(gates.WEEKLY_DEADLINES, "coverage", 0.3)
    week = _week(monkeypatch, tmp_path, hangs)
    assert week.rc == gates.DEADLINE_RC
    assert "test.py weekly FAIL(rc=124)" in week.summary
    assert "coverage=none" in week.summary and "deadline=coverage" in week.summary
    (failed,) = week.failed
    assert failed.startswith("coverage (rc=124: past its deadline of 0.3 s, still")
    assert week.metrics.coverage == [] and week.metrics.badges == []
    # The next leg runs as usual.
    assert week.order[-4:] == ["props", "miri", "generators", "mutants"]


def test_the_plan_names_the_coverage_leg_and_its_deadline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert gates.main(["weekly", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "3. asan: " in out and "5. properties: " in out
    assert "4. coverage: cargo llvm-cov over tiers 1 to 3 and every crate's" in out
    assert "the heavy ones with them (FREE_BREAKFAST_HEAVY_TESTS=1)" in out
    assert "a number under 95 % fails the week, one under its mark warns" in out
    assert "coverage 25200 s" in out and "9. the week's issue" in out


def _clock(unit: str) -> tuple[str, float]:
    """A timer's OnCalendar weekdays and its hour of the day."""
    text = (_UNITS / unit).read_text()
    (when,) = [ln for ln in text.splitlines() if ln.startswith("OnCalendar=")]
    days, _, clock = when.removeprefix("OnCalendar=").split()
    hours, minutes, _ = clock.split(":")
    return days, int(hours) + int(minutes) / 60


def test_the_weeks_backstop_ends_before_mondays_night_starts() -> None:
    days, start = _clock("free-breakfast-weekly@.timer")
    nights, night = _clock("free-breakfast-nightly@.timer")
    assert days == "Sun" and "Mon" in nights.split(",")
    unit = (_UNITS / "free-breakfast-weekly@.service").read_text()
    backstop = int(unit.split("TimeoutStartSec=", 1)[1].split("h", 1)[0])
    assert start + backstop <= 24 + night
    # The week's own deadline is an hour inside it, and holds every leg's.
    assert backstop * 3600 - 3600 >= gates.WEEK_DEADLINE
    assert sum(gates.WEEKLY_DEADLINES.values()) <= gates.WEEK_DEADLINE


# --- the night ----------------------------------------------------------------------


def test_a_green_night_runs_no_coverage_and_says_so_on_its_summary_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    filed: dict = {}

    def file_issue(title, night, body, log, tag, *, passed) -> str:
        filed.update(passed=passed, summary=night["summary"])
        return ""

    monkeypatch.setattr(gates, "coverage_run", _never("coverage_run"))
    monkeypatch.setattr(gates, "weekly_coverage", _never("weekly_coverage"))
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc123", ""))
    monkeypatch.setattr(gates, "load_metrics", _Metrics)
    monkeypatch.setattr(gates, "_git", lambda *a: "0" * 40)
    monkeypatch.setattr(gates, "python_half", lambda *a, **k: 0)
    monkeypatch.setattr(
        gates,
        "nightly_cargo",
        lambda *a, **k: SimpleNamespace(rc=0, cases=[], stats={}),
    )
    monkeypatch.setattr(gates, "cargo_summary", lambda *a: "  cargo=1/0/0")
    monkeypatch.setattr(
        gates,
        "nightly_cross_backend",
        lambda *a: (0, "  cross-backend=HIP:pass", {"status": "pass"}),
    )
    monkeypatch.setattr(
        gates,
        "Peaks",
        lambda *a: SimpleNamespace(rss=lambda: None, device=lambda: None),
    )
    monkeypatch.setattr(gates, "run_cases", lambda *a: [])
    monkeypatch.setattr(gates, "report_peaks", lambda *a: None)
    monkeypatch.setattr(gates, "slow_report", lambda *a: 0)
    monkeypatch.setattr(gates, "file_issue", file_issue)
    monkeypatch.setattr(gates, "nightly_timing", lambda *a: None)
    args = _args(tmp_path, "Nightly fails on origin/main")
    assert gates.nightly_run(args, _cfg(tmp_path)) == 0
    assert filed["passed"] is True
    (line,) = (tmp_path / "reports" / "summary.log").read_text().splitlines()
    assert line.startswith("test.py nightly PASS  rev=abc123  preset=default")
    assert line.endswith(
        "  cross-backend=HIP:pass  coverage=weekly  metrics=aaaaaaaaaaaa"
    )
    assert "coverage-floor=" not in line and "coverage-metrics=" not in line


def test_the_nights_plan_and_phases_leave_coverage_to_the_weekly(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "coverage" not in gates.NIGHT_PHASES
    assert gates.main(["nightly", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "coverage: not run by the night; the weekly's coverage leg" in out
    assert "cargo llvm-cov" not in out
    with pytest.raises(SystemExit) as e:
        gates.parse(["nightly", "--only", "coverage,timing"])
    assert e.value.code == 2
    assert "coverage is the weekly's leg" in capsys.readouterr().err
