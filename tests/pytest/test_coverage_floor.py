"""The coverage floors (docs/testing.md, "Coverage"): devtools/coverage_floor.toml
read and checked, a run's table held to it, the weekly failing and filing
a number under the least (95) and warning of one under its floor,
its high-water mark, and a floor lowered without a stated reason
refused against the file's last version, and no floor under the least, a
crate with no line to count exempt instead. Nothing here runs
cargo-llvm-cov, builds, or needs a GPU."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_FLOOR = "devtools/coverage_floor.toml"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_coverage_floor", _ROOT / "devtools" / "test.py")


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_*.
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)


def _floors(total: float, **crates: float | str | tuple[float, str]) -> str:
    """A floors file: a crate given text is exempt with that text."""
    lines = [f"[total]\nfloor = {total}\n[crates]"]
    for name, v in crates.items():
        key = f'"{name.replace("_", "-")}"'
        if isinstance(v, str):
            lines.append(f'{key} = {{ exempt = "{v}" }}')
            continue
        floor, reason = v if isinstance(v, tuple) else (v, None)
        tail = f', reason = "{reason}"' if reason else ""
        lines.append(f"{key} = {{ floor = {floor}{tail} }}")
    return "\n".join(lines) + "\n"


# --- the committed file -----------------------------------------------------------


def _members() -> list[str]:
    """Every workspace member's package name, from the manifests."""
    root = tomllib.loads((_ROOT / "Cargo.toml").read_text())
    return sorted(
        tomllib.loads((_ROOT / m / "Cargo.toml").read_text())["package"]["name"]
        for m in root["workspace"]["members"]
    )


def test_the_committed_floors_name_every_member_and_nothing_else() -> None:
    """A crate added without its floor (or a floor left behind by a crate
    removed) fails here, at the PR, not first at the night; and every
    floor is the least or more, the read refusing one under it."""
    floors = gates.coverage_floors((_ROOT / _FLOOR).read_text())
    assert sorted(floors["crates"]) == _members()
    assert gates.LEAST_FLOOR == 95.0
    for entry in [floors["total"], *floors["crates"].values()]:
        assert "exempt" in entry or gates.LEAST_FLOOR <= entry["floor"] <= 100


def _previous(root: Path = _ROOT) -> tuple[str, str] | None:
    """The floors file's last version, and what it is: the branch's base
    on origin/main when the file differs from it; else the version before
    the last commit that changed it. None when this checkout holds neither
    (a shallow clone, or the file's first version)."""

    def git(*args: str) -> str | None:
        proc = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
        return proc.stdout if proc.returncode == 0 else None

    now = (root / _FLOOR).read_text()
    base = (git("merge-base", "HEAD", "origin/main") or "").strip()
    if base and (old := git("show", f"{base}:{_FLOOR}")) not in (None, now):
        return old, f"the branch's base {base[:12]}"
    last = (git("log", "-1", "--format=%H", "--", _FLOOR) or "").strip()
    if last and (old := git("show", f"{last}^:{_FLOOR}")) not in (None, now):
        return old, f"the version before {last[:12]}"
    return None


def test_no_floor_is_lowered_without_a_reason() -> None:
    """The ratchet: against the file's last version, every floor that falls
    carries a reason new with the change."""
    prev = _previous()
    if prev is None:
        pytest.skip(f"no earlier version of {_FLOOR} in this checkout to compare")
    old, what = prev
    lowered = gates.floor_lowerings(
        gates.coverage_floors(old, f"{_FLOOR} at {what}", least=0.0),
        gates.coverage_floors((_ROOT / _FLOOR).read_text()),
    )
    assert not lowered, f"lowered from {what}: {lowered}"


def test_the_last_version_is_the_bases_then_the_last_changes_parent(
    tmp_path: Path,
) -> None:
    """In a throwaway clone: a branch's lowering is seen against its base
    on origin/main, and on main itself against the version before the
    last commit that changed the file, so a later commit giving the
    reason clears it."""

    def git(repo: Path, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    def commit(repo: Path, text: str, msg: str) -> None:
        (repo / _FLOOR).write_text(text)
        git(repo, "add", _FLOOR)
        git(repo, "commit", "-q", "-m", msg)

    def lowered(repo: Path) -> list[str]:
        prev = _previous(repo)
        assert prev is not None
        return gates.floor_lowerings(
            gates.coverage_floors(prev[0], least=0.0),
            gates.coverage_floors((repo / _FLOOR).read_text()),
        )

    origin = tmp_path / "origin"
    (origin / "devtools").mkdir(parents=True)
    git(origin, "init", "-q", "-b", "main")
    git(origin, "config", "user.email", "t@example.com")
    git(origin, "config", "user.name", "t")
    commit(origin, _floors(97.0, fb_a=97.0), "floors")
    assert _previous(origin) is None  # the file's first version
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    git(clone, "config", "user.email", "t@example.com")
    git(clone, "config", "user.name", "t")
    git(clone, "checkout", "-q", "-b", "topic")
    commit(clone, _floors(97.0, fb_a=96.0), "lower")
    (clone / "x").write_text("x")
    git(clone, "add", "x")
    git(clone, "commit", "-q", "-m", "later, elsewhere")
    assert lowered(clone) == ["fb-a: floor 97.0 -> 96.0 with no new reason"]
    # Merged as it was, then a reason given by the next change.
    git(origin, "pull", "-q", "--ff-only", str(clone), "topic")
    assert lowered(origin) == ["fb-a: floor 97.0 -> 96.0 with no new reason"]
    commit(origin, _floors(97.0, fb_a=(96.0, "moved to fb-b")), "why")
    assert lowered(origin) == []


# --- the file read ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("[crates]\n", "a \\[total\\]"),
        ("[total]\nfloor = 96.0\n[crates]\n[other]\n", "nothing else"),
        ("[total]\nfloor = 96.05\n[crates]\n", "one decimal"),
        ("[total]\nfloor = 101\n[crates]\n", "0 to 100"),
        ("[total]\nfloor = true\n[crates]\n", "0 to 100"),
        ('[total]\nfloor = 96\n[crates]\na = { floor = 96, reason = " " }\n', "empty"),
        ("[total]\nfloor = 96\n[crates]\na = { floor = 96, why = 'x' }\n", "reason"),
        # Under the least: the total, and a crate, at 94.9 and at 0.
        ("[total]\nfloor = 94.9\n[crates]\n", "under 95.0, the least"),
        ("[total]\nfloor = 96\n[crates]\na = { floor = 0.0 }\n", "under 95.0"),
        # Exempt: a crate's alone, with its reason and nothing else.
        ("[total]\nexempt = 'x'\n[crates]\n", "not a floor"),
        ("[total]\nfloor = 96\n[crates]\na = { exempt = ' ' }\n", "empty exempt"),
        (
            "[total]\nfloor = 96\n[crates]\na = { exempt = 'x', floor = 96 }\n",
            "its reason alone",
        ),
        ("[total]\nfloor = \n", "coverage_floor"),
    ],
)
def test_a_malformed_floor_file_is_refused(text: str, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        gates.coverage_floors(text)


# --- a table against the floors ----------------------------------------------------


def test_a_number_is_held_to_its_floor_exactly() -> None:
    # 89.4 % of 2941 lines is 2629.25: 2629 is under, 2630 is not.
    assert gates.under_floor({"count": 2941, "covered": 2629}, 89.4)
    assert not gates.under_floor({"count": 2941, "covered": 2630}, 89.4)
    assert not gates.under_floor({"count": 5, "covered": 5}, 100.0)
    assert gates.under_floor({"count": 5, "covered": 4}, 100.0)
    # No line to count: under no floor.
    assert not gates.under_floor({"count": 0, "covered": 0}, 100.0)
    # Under a mark is 0.1 % or more under it: 97.9 % is, 97.95 % and the
    # mark itself are not.
    assert gates.under_mark({"count": 1000, "covered": 979}, 98.0)
    assert not gates.under_mark({"count": 2000, "covered": 1959}, 98.0)
    assert not gates.under_mark({"count": 1000, "covered": 980}, 98.0)
    assert not gates.under_mark({"count": 0, "covered": 0}, 98.0)
    # The floor a run sets is its number rounded down.
    assert gates.floor_of({"count": 2941, "covered": 2632}) == 89.4
    assert gates.floor_of({"count": 3, "covered": 2}) == 66.6


def test_the_check_names_each_failure_each_warning_and_each_floor_to_raise() -> None:
    floors = gates.coverage_floors(
        _floors(
            95.0,
            fb_a=97.0,
            fb_b=95.0,
            fb_low=96.0,
            fb_gone=96.0,
            fb_empty="no line",
            fb_grown="no line",
        )
    )
    crates = {
        "fb-a": {"count": 100, "covered": 96},
        "fb-b": {"count": 100, "covered": 99},
        "fb-low": {"count": 1000, "covered": 949},
        "fb-new": {"count": 10, "covered": 10},
        "fb-empty": {"count": 0, "covered": 0},
        "fb-grown": {"count": 4, "covered": 4},
    }
    under, warn, raise_ = gates.coverage_floor_check(crates, floors)
    assert under == [
        "fb-new has no floor (100.0% measured)",
        "fb-gone has a floor and was not measured: no such crate",
        "fb-low 94.9% (949/1000) is under 95.0%, the least (its mark 96.0%)",
        "fb-grown is exempt (no line) but has 4 lines (100.0% (4/4)):"
        " give it a floor of 95.0% or more",
    ]
    assert warn == ["fb-a 96.0% (96/100) is under its mark 97.0%"]
    assert raise_ == [
        "total 95.4% (1158/1214): its floor 95.0% can rise to 95.3%",
        "fb-b 99.0% (99/100): its floor 95.0% can rise to 99.0%",
    ]


# A night's numbers: five under their marks, none under the least. The
# four crates have 1000 lines each, and fb-other, at its mark of 100 %,
# brings the total to 97.2 % against its mark of 98.0.
_TODAY = {
    "fb-core-gpu": (957, 96.3),
    "fb-mcscf": (971, 97.4),
    "fb-recipes": (961, 98.9),
    "fb-steps": (953, 97.9),
}


def _today() -> tuple[dict, str]:
    crates = {n: {"count": 1000, "covered": c} for n, (c, _) in _TODAY.items()}
    # (3842 + 1643) / (4000 + 1643) is 97.2 %.
    crates["fb-other"] = {"count": 1643, "covered": 1643}
    marks = {n.replace("-", "_"): m for n, (_, m) in _TODAY.items()}
    return crates, _floors(98.0, fb_other=100.0, **marks)


def test_todays_numbers_pass_with_five_warnings() -> None:
    crates, text = _today()
    under, warn, raise_ = gates.coverage_floor_check(
        crates, gates.coverage_floors(text)
    )
    assert under == [] and raise_ == []
    assert warn == [
        "total 97.2% (5485/5643) is under its mark 98.0%",
        "fb-core-gpu 95.7% (957/1000) is under its mark 96.3%",
        "fb-mcscf 97.1% (971/1000) is under its mark 97.4%",
        "fb-recipes 96.1% (961/1000) is under its mark 98.9%",
        "fb-steps 95.3% (953/1000) is under its mark 97.9%",
    ]


def test_a_number_at_its_mark_neither_warns_nor_fails() -> None:
    floors = gates.coverage_floors(_floors(97.4, fb_a=97.4))
    under, warn, raise_ = gates.coverage_floor_check(
        {"fb-a": {"count": 1000, "covered": 974}}, floors
    )
    assert (under, warn, raise_) == ([], [], [])


# --- the weekly, and the night's slow cases ---------------------------------------


class _Metrics:
    """metrics.py stood in for: a record and a coverage record taken."""

    MetricsError = gates.load_metrics().MetricsError
    Where = gates.load_metrics().Where
    Extras = gates.load_metrics().Extras
    COVERAGE_SCHEMA = 2

    def host_name(self, _override: str = "") -> str:
        return "box"

    def probe(self, *_a):
        return None, {}

    def make_record(self, *, where, extras, **kw) -> dict:
        fields = {**where._asdict(), **extras._asdict(), **kw}
        return {"commit": "0" * 40, "cases": [], **fields}

    def append(self, record: dict, *_a):
        return "a" * 40, Path("runs/2026-12.jsonl")

    def append_coverage(self, record: dict, *_a):
        return "c" * 40, Path("coverage/2026-12.jsonl")

    BADGE_BRANCH = "badges"

    def publish_badge(self, record: dict, *_a, **_k) -> str:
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


def _week(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, crates: dict, floor_text: str
) -> tuple[int, dict]:
    """weekly_run with every other leg and the record stood in for, the
    coverage leg's run returning `crates`, held to `floor_text`. Its exit
    status and the issue it filed: whether the week passed, and the
    failures and the cases its body lists."""
    floors = tmp_path / "coverage_floor.toml"
    floors.write_text(floor_text)
    run = gates.CoverageRun(0, ["fb-a"], crates, [], None)
    filed: dict = {}

    def file_issue(title, week, body, log, tag, *, passed) -> str:
        filed["passed"] = passed
        filed["summary"] = week["summary"]
        body()
        return "issue=#1" if not passed else ""

    def failure_body(week, failed, cases, excerpt) -> str:
        filed["failed"] = list(failed)
        filed["cases"] = [c["name"] for c in cases if c["binary"] == "coverage"]
        return ""

    monkeypatch.setattr(gates, "COVERAGE_FLOOR", floors)
    monkeypatch.setattr(gates, "coverage_run", lambda *a: run)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc123", ""))
    monkeypatch.setattr(gates, "load_metrics", _Metrics)
    monkeypatch.setattr(gates, "_git", lambda *a: "0" * 40)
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
        monkeypatch.setattr(gates, name, lambda *a, got=got: got)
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
    args = _args(tmp_path, "Weekly fails on origin/main")
    return gates.weekly_run(args, _cfg(tmp_path)), filed


def test_a_record_under_the_least_fails_the_week_and_files_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    rc, filed = _week(
        monkeypatch,
        tmp_path,
        {
            "fb-a": {"count": 1000, "covered": 949},
            "fb-b": {"count": 1000, "covered": 1000},
        },
        _floors(95.0, fb_a=95.4, fb_b=100.0),
    )
    assert rc == 1 and filed["passed"] is False
    assert filed["failed"] == ["coverage (rc=1)"]
    assert filed["cases"] == [
        "floor: fb-a 94.9% (949/1000) is under 95.0%, the least (its mark 95.4%)"
    ]
    assert "coverage-floor=FAIL(1)  " in filed["summary"]
    assert "test.py weekly FAIL(rc=1)" in filed["summary"]
    assert "UNDER fb-a 94.9% (949/1000) is under 95.0%, the least" in (
        capsys.readouterr().err
    )


def test_todays_week_passes_warning_of_each_number_under_its_mark(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The week at `_today`'s numbers passes,
    files nothing, and names the five as warnings, none as UNDER."""
    crates, text = _today()
    rc, filed = _week(monkeypatch, tmp_path, crates, text)
    assert rc == 0 and filed["passed"] is True
    assert filed["failed"] == [] and filed["cases"] == []
    assert "test.py weekly PASS " in filed["summary"]
    assert "coverage-floor=pass warn(5)  " in filed["summary"]
    out = capsys.readouterr()
    assert "UNDER" not in out.err and "UNDER" not in out.out
    for name in ("total", "fb-core-gpu", "fb-mcscf", "fb-recipes", "fb-steps"):
        assert f"WARNING {name} " in out.out
    assert "fb-other" not in out.out.split("coverage floor:")[1]


def test_a_record_at_its_floors_passes_the_week(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    rc, filed = _week(
        monkeypatch,
        tmp_path,
        {"fb-a": {"count": 1000, "covered": 954}},
        _floors(95.0, fb_a=95.4),
    )
    assert rc == 0 and filed["passed"] is True
    assert "coverage-floor=pass" in filed["summary"]
    # The total sits above its floor: printed, failing nothing.
    assert "raise total 95.4% (954/1000): its floor 95.0% can rise to 95.4%" in (
        capsys.readouterr().out
    )


def test_an_unreadable_floor_file_fails_the_week(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rc, filed = _week(
        monkeypatch, tmp_path, {"fb-a": {"count": 10, "covered": 10}}, "[total]\n"
    )
    assert rc == 1 and filed["failed"] == ["coverage (rc=1)"]
    assert len(filed["cases"]) == 1 and filed["cases"][0].startswith("floor: ")


def test_a_slow_case_fails_the_night_and_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A gate-set case over the bar, or a binary over its budget, fails the
    night, the record written first: nightly_run with the suites and the
    record stood in for and the slow-case check naming two cases."""
    filed: dict = {}

    def file_issue(title, night, body, log, tag, *, passed) -> str:
        filed["passed"] = passed
        filed["summary"] = night["summary"]
        body()
        return "issue=#1" if not passed else ""

    def issue_body(night, failed, record, log) -> str:
        filed["failed"] = list(failed)
        return ""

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
    monkeypatch.setattr(gates, "slow_report", lambda *a: 2)
    monkeypatch.setattr(gates, "file_issue", file_issue)
    monkeypatch.setattr(gates, "nightly_issue_body", issue_body)
    # The timing page, which reads the real records and pushes (its own
    # cases are test_timing.py's).
    monkeypatch.setattr(gates, "nightly_timing", lambda *a: None)
    args = _args(tmp_path, "Nightly fails on origin/main")
    rc = gates.nightly_run(args, _cfg(tmp_path))
    assert rc == 1 and filed["passed"] is False
    assert filed["failed"] == [
        "slow cases: 2 gate-set case(s) over the bar or binary(ies) over the budget"
    ]
    assert "test.py nightly FAIL(rc=1)" in filed["summary"]
    assert "metrics=aaaaaaaaaaaa" in filed["summary"]


# --- the ratchet ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new", "lowered"),
    [
        # Raised, kept, added or removed: no lowering.
        (_floors(96.0, fb_a=96.0), _floors(96.1, fb_a=99.0), []),
        (_floors(96.0, fb_a=96.0), _floors(96.0, fb_a=96.0, fb_b=95.0), []),
        (_floors(96.0, fb_a=96.0, fb_b=95.0), _floors(96.0, fb_a=96.0), []),
        # Made or unmade exempt: no lowering (the weekly fails an exempt
        # crate with a line).
        (_floors(96.0, fb_a=96.0), _floors(96.0, fb_a="no line"), []),
        (_floors(96.0, fb_a="no line"), _floors(96.0, fb_a=95.0), []),
        # Lowered with no reason: refused, the total too.
        (
            _floors(97.0, fb_a=97.0),
            _floors(96.9, fb_a=96.0),
            [
                "total: floor 97.0 -> 96.9 with no new reason",
                "fb-a: floor 97.0 -> 96.0 with no new reason",
            ],
        ),
        # Lowered with its reason: taken.
        (_floors(97.0, fb_a=97.0), _floors(97.0, fb_a=(96.0, "moved to fb-b")), []),
        # Lowered again under the reason it already had: refused.
        (
            _floors(97.0, fb_a=(96.0, "moved to fb-b")),
            _floors(97.0, fb_a=(95.0, "moved to fb-b")),
            ["fb-a: floor 96.0 -> 95.0 with no new reason"],
        ),
    ],
)
def test_a_floor_is_lowered_only_with_a_new_reason(
    old: str, new: str, lowered: list[str]
) -> None:
    assert (
        gates.floor_lowerings(gates.coverage_floors(old), gates.coverage_floors(new))
        == lowered
    )
