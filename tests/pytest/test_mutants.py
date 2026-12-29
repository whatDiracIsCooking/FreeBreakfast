"""devtools/mutants.py and the weekly's mutant round: a cargo test log read
into its cases, a cargo mutants output read into a crate's kill matrix, the
matrix appended to `metrics` in a throwaway repository, and the documented
record. Nothing here runs cargo mutants, builds, or needs a GPU."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_MUTANTS_PY = _ROOT / "devtools" / "mutants.py"
_SHA = "0123456789abcdef0123456789abcdef01234567"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mutants = _load("devtools_mutants", _MUTANTS_PY)
metrics = _load("devtools_metrics_for_mutants", _ROOT / "devtools" / "metrics.py")
gates = _load("devtools_test_py_for_mutants", _ROOT / "devtools" / "test.py")


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_* (#694).
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)


def test_imports_only_the_standard_library() -> None:
    tree = ast.parse(_MUTANTS_PY.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    assert names - {"__future__"} <= sys.stdlib_module_names, names


# --- the round's command and environment ----------------------------------------


def test_the_round_is_eight_threads_wide_and_attributes_every_kill() -> None:
    cmd = mutants.round_command("fb-core", Path("/out/fb-core"))
    assert cmd[:4] == ["cargo", "mutants", "-p", "fb-core"]
    # Every test binary runs to its end, so each failing case is named.
    assert "--cargo-test-arg=--no-fail-fast" in cmd
    assert "--cargo-arg=--locked" in cmd
    jobs = int(cmd[cmd.index("--jobs") + 1])
    env = mutants.round_env({"CARGO_TARGET_DIR": "/shared", "PATH": "/bin"})
    assert jobs * int(env["CARGO_BUILD_JOBS"]) <= 8
    assert jobs * int(env["RUST_TEST_THREADS"]) <= 8
    assert env["FREE_BREAKFAST_FAST_TESTS"] == "1"
    # Each mutant's copy of the tree builds in its own target directory.
    assert "CARGO_TARGET_DIR" not in env


# --- one log --------------------------------------------------------------------

_TARGETS = {"fb_core": "src/lib.rs", "plan": "tests/plan.rs"}
_LOG = """\
     Running `/opt/rust/bin/rustc --crate-name fb_core core/host/src/lib.rs`
    Finished `test` profile [unoptimized + debuginfo] target(s) in 1.0s
     Running `/tmp/cm.tmp/target/debug/deps/fb_core-0123456789abcdef`

running 3 tests
test tests::kept ... ok
test tests::broken ... FAILED
test tests::slow ... ignored, slow
[critical] thread 'other' panicked: Pre-condition of g violated: an expected panic

failures:

---- tests::broken stdout ----

thread 'tests::broken' (1) panicked at core/host/src/lib.rs:10:5:
Pre-condition of f violated: n is in data: le! (n, d.len()) [n = 5, d.len() = 4]

test result: FAILED. 1 passed; 1 failed; 1 ignored; 0 measured; 0 filtered out
     Running `/tmp/cm.tmp/target/debug/deps/plan-fedcba9876543210`

running 2 tests
test whole_plan ... ok
     Running `/tmp/cm.tmp/target/debug/deps/fb_core-0123456789abcdef`
   Doc-tests fb_core
     Running `/opt/rust/bin/rustdoc --edition=2024 --test core/host/src/lib.rs`

running 3 tests
test core/host/src/lib.rs - Arena (line 12) ... ok
test core/host/src/lib.rs - Arena (line 40) ... FAILED
test core/host/src/lib.rs - log (line 7) - compile fail ... ok

test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out
"""


def test_a_log_names_each_case_by_its_source_and_each_binary_that_died() -> None:
    read = mutants.read_log(_LOG.splitlines(), _TARGETS)
    assert read["cases"] == {
        "src/lib.rs::tests::kept": "ok",
        "src/lib.rs::tests::broken": "FAILED",
        "src/lib.rs::tests::slow": "ignored",
        "tests/plan.rs::whole_plan": "ok",
        # Without (line N): a mutant that shortens a body moves them.
        "doc-tests::core/host/src/lib.rs - Arena": "ok",
        "doc-tests::core/host/src/lib.rs - Arena #2": "FAILED",
        "doc-tests::core/host/src/lib.rs - log - compile fail": "ok",
    }
    # plan's binary printed no result line before the next started.
    assert read["died"] == ["tests/plan.rs", "src/lib.rs"]
    # A contract's panic in a failed case's output is named, its values
    # left out; the hook's uncaptured line of an expected panic is not.
    assert read["contracts"] == ["Pre-condition of f violated: n is in data"]


# --- one crate's round ------------------------------------------------------------


def _scenario(line: int, replacement: str) -> dict:
    return {
        "Mutant": {
            "name": f"core/host/src/lib.rs:{line}:5: replace f with {replacement}",
            "package": "fb-core",
            "file": "core/host/src/lib.rs",
            "function": {"function_name": "f"},
            "span": {"start": {"line": line, "column": 5}},
            "replacement": replacement,
            "genre": "FnValue",
        }
    }


def _round(tmp_path: Path, baseline: str = "Success") -> Path:
    """A cargo mutants output of one crate: a baseline, a caught, a missed,
    a timed-out and an unviable mutant."""
    out = tmp_path / "fb-core"
    mo = out / "mutants.out"
    (mo / "log").mkdir(parents=True)
    passing = _LOG.replace("FAILED", "ok")
    (mo / "log" / "baseline.log").write_text(passing)
    (mo / "log" / "caught.log").write_text(_LOG)
    (mo / "log" / "missed.log").write_text(passing)
    rows = [("CaughtMutant", 1), ("MissedMutant", 2), ("Timeout", 3), ("Unviable", 4)]
    outcomes = [
        {"scenario": "Baseline", "summary": baseline, "log_path": "log/baseline.log"}
    ] + [
        {
            "scenario": _scenario(line, summary),
            "summary": summary,
            "log_path": f"log/{summary.removesuffix('Mutant').lower()}.log",
        }
        for summary, line in rows
    ]
    (mo / "outcomes.json").write_text(
        json.dumps(
            {
                "outcomes": outcomes,
                "total_mutants": 4,
                "cargo_mutants_version": "27.1.0",
            }
        )
    )
    (mo / "mutants.json").write_text(
        json.dumps([o["scenario"]["Mutant"] for o in outcomes[1:]])
    )
    return out


def _matrix(out: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setattr(mutants, "_targets", lambda package, root: _TARGETS)
    return mutants.matrix(
        out,
        commit=_SHA,
        host="box",
        started="2026-12-03T08:00:00Z",
        finished="2026-12-03T09:00:00Z",
    )


def test_a_round_reads_into_the_documented_kill_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _matrix(_round(tmp_path), monkeypatch)
    assert list(record) == list(metrics.MUTANT_FIELDS)
    assert record["crate"] == "fb-core" and record["result"] == "complete"
    assert record["tool"] == "cargo-mutants 27.1.0"
    assert record["counts"] == {"caught": 1, "missed": 1, "timeout": 1, "unviable": 1}
    # Every case the unmutated tree ran, ignored ones too.
    assert "src/lib.rs::tests::slow" in record["tests"]
    caught, missed, timeout, unviable = record["mutants"]
    assert [record["tests"][i] for i in caught["killed_by"]] == [
        "doc-tests::core/host/src/lib.rs - Arena #2",
        "src/lib.rs::tests::broken",
    ]
    assert caught["contracts"] == ["Pre-condition of f violated: n is in data"]
    assert caught["line"] == 1 and caught["function"] == "f"
    for row in (missed, timeout, unviable):
        assert row["killed_by"] == [] and row["contracts"] == []
    assert mutants.survivors(record) == [missed["name"]]
    # A timeout survives: no case failed.
    assert mutants.kill_rate(record) == pytest.approx(1 / 3)


def test_a_failed_baseline_records_no_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _matrix(_round(tmp_path, baseline="Failure"), monkeypatch)
    assert record["result"] == "baseline-failed"
    assert record["tests"] == []


def test_pruning_keeps_the_baseline_log_alone(tmp_path: Path) -> None:
    out = _round(tmp_path)
    mutants.prune(out)
    assert [p.name for p in (out / "mutants.out" / "log").iterdir()] == ["baseline.log"]


# --- the record on `metrics` --------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout


def test_a_matrix_is_appended_to_its_own_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "main"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "main")
    record = _matrix(_round(tmp_path), monkeypatch)
    wt = repo / ".claude" / "worktrees" / "metrics"
    sha, where = metrics.append_mutants(record, repo, wt)
    assert where == wt / "mutants" / "2026-12.jsonl"
    assert [json.loads(line) for line in where.read_text().splitlines()] == [record]
    assert _git(repo, "log", "-1", "--format=%s", sha).strip() == (
        f"metrics: mutants {_SHA[:12]} fb-core complete"
    )
    with pytest.raises(metrics.MetricsError, match="fields"):
        metrics.append_mutants({**record, "extra": 1}, repo, wt)


def test_fields_are_the_documented_ones() -> None:
    text = (_ROOT / "docs" / "testing.md").read_text()
    table = text.split("A mutants record, schema version 1:", 1)[1].split("\n\n", 2)[1]
    fields = []
    for row in table.splitlines()[2:]:
        fields += re.findall(r"`([a-z_]+)`", row.split("|")[1])
    assert fields == list(metrics.MUTANT_FIELDS)


# --- the weekly ---------------------------------------------------------------------


def test_the_weekly_plan_names_the_round(capsys: pytest.CaptureFixture[str]) -> None:
    assert gates.main(["weekly", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "mutants: cargo mutants" in out
    assert "--cargo-test-arg=--no-fail-fast" in out
    assert "mutants/YYYY-MM.jsonl" in out


class _Metrics:
    """metrics.py's append, recorded."""

    MetricsError = metrics.MetricsError

    def __init__(self) -> None:
        self.records: list[dict] = []

    def host_name(self, _override: str) -> str:
        return "box"

    def append_mutants(self, record: dict, repo: Path, worktree: Path):
        self.records.append(record)
        return "f" * 40, worktree / "mutants" / "2026-12.jsonl"


def test_the_leg_records_each_link_free_crate_and_fails_on_a_broken_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rounds = {"fb-core": "Success", "fb-io": "Failure"}
    ran: list[list[str]] = []

    def run_logged(cmd: list[str], env: dict, log: Path) -> int:
        # The weekly runs the round's command itself, under its deadline.
        crate, out = cmd[3], Path(cmd[cmd.index("-o") + 1])
        assert cmd == mutants.round_command(crate, out)
        ran.append(cmd)
        made = _round(tmp_path / "made" / crate, baseline=rounds[crate])
        out.parent.mkdir(parents=True, exist_ok=True)
        made.rename(out)
        return 2 if rounds[crate] == "Success" else 4

    recorder = _Metrics()
    monkeypatch.setattr(gates.shutil, "which", lambda _t: "/bin/cargo-mutants")
    monkeypatch.setattr(gates, "link_free_crates", lambda: list(rounds))
    monkeypatch.setattr(gates, "load_metrics", lambda: recorder)
    monkeypatch.setattr(gates, "load_mutants", lambda: mutants)
    monkeypatch.setattr(gates, "run_logged", run_logged)
    monkeypatch.setattr(mutants, "_targets", lambda package, root: _TARGETS)
    cfg = {"PRIMARY_ROOT": str(tmp_path), "METRICS_WORKTREE": "m", "METRICS_HOST": ""}
    got = gates.weekly_mutants("weekly", cfg, tmp_path / "weekly.log")
    # One round per crate, each in its own directory beside the log.
    assert [c[3] for c in ran] == ["fb-core", "fb-io"]
    assert ran[0][ran[0].index("-o") + 1] == str(
        tmp_path / "weekly.mutants" / "fb-core"
    )
    # Both recorded; the broken baseline fails the leg, the survivor does not.
    assert [r["result"] for r in recorder.records] == ["complete", "baseline-failed"]
    assert got.rc == 1
    assert got.counts == [2, 2, 2, 2]
    assert got.sha == "f" * 40
    # The per-mutant logs are gone once recorded.
    logs = tmp_path / "weekly.mutants" / "fb-core" / "mutants.out" / "log"
    assert [p.name for p in logs.iterdir()] == ["baseline.log"]


def _leg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, crates, run_logged):
    recorder = _Metrics()
    monkeypatch.setattr(gates.shutil, "which", lambda _t: "/bin/cargo-mutants")
    monkeypatch.setattr(gates, "link_free_crates", lambda: list(crates))
    monkeypatch.setattr(gates, "load_metrics", lambda: recorder)
    monkeypatch.setattr(gates, "load_mutants", lambda: mutants)
    monkeypatch.setattr(gates, "run_logged", run_logged)
    monkeypatch.setattr(mutants, "_targets", lambda package, root: _TARGETS)
    cfg = {"PRIMARY_ROOT": str(tmp_path), "METRICS_WORKTREE": "m", "METRICS_HOST": ""}
    log = tmp_path / "weekly.log"
    return gates.weekly_mutants("weekly", cfg, log), recorder, log


def _no_mutants(out: Path) -> None:
    """What `cargo mutants` 27.1 leaves for a crate it finds no mutant in
    (fb-device-check, the weeks of 2026-12-13 and 12-27): an empty list
    and no outcomes.json, at exit 0."""
    mo = out / "mutants.out"
    (mo / "log").mkdir(parents=True)
    (mo / "mutants.json").write_text("[]")
    (mo / "caught.txt").write_text("")


def test_a_round_with_no_mutants_is_told_from_one_that_wrote_nothing(
    tmp_path: Path,
) -> None:
    _no_mutants(tmp_path / "none")
    assert mutants.no_mutants(tmp_path / "none")
    # A round with mutants, and a directory cargo mutants never wrote.
    assert not mutants.no_mutants(_round(tmp_path))
    (tmp_path / "empty").mkdir()
    assert not mutants.no_mutants(tmp_path / "empty")
    # Mutants listed and no outcomes: a round that died, which is a failure.
    died = _round(tmp_path / "died")
    (died / "mutants.out" / "outcomes.json").unlink()
    assert not mutants.no_mutants(died)


def test_a_crate_with_no_mutants_is_said_so_and_does_not_fail_the_leg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def run_logged(cmd: list[str], env: dict, log: Path) -> int:
        _no_mutants(Path(cmd[cmd.index("-o") + 1]))
        return 0

    got, recorder, log = _leg(monkeypatch, tmp_path, ["fb-device-check"], run_logged)
    assert got.rc == 0 and got.counts == [0, 0, 0, 0] and recorder.records == []
    row = "fb-device-check: no mutants (cargo mutants found none to test)"
    assert got.rows == [row]
    assert f"weekly:   mutants {row}" in log.read_text()
    assert "FAILED" not in log.read_text() + capsys.readouterr().err
    # By hand too (`mutants.py record`): said, not failed.
    out = str(tmp_path / "weekly.mutants" / "fb-device-check")
    assert mutants.main(["record", out]) == 0
    assert "no mutants" in capsys.readouterr().out


def test_a_round_that_wrote_nothing_still_fails_to_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    got, recorder, log = _leg(monkeypatch, tmp_path, ["fb-io"], lambda *a: 1)
    assert got.rc == 1 and recorder.records == []
    assert "weekly: mutants: fb-io: FAILED to record" in log.read_text()


def test_past_the_legs_deadline_the_crate_under_way_is_partial_and_the_rest_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ran: list[str] = []

    def run_logged(cmd: list[str], env: dict, log: Path) -> int:
        # run_captured's kill at the deadline, as the leg sees it: the
        # round's outcomes so far on disk, four of nine.
        crate, out = cmd[3], Path(cmd[cmd.index("-o") + 1])
        ran.append(crate)
        made = _round(tmp_path / "made" / crate)
        doc = made / "mutants.out" / "outcomes.json"
        doc.write_text(json.dumps(json.loads(doc.read_text()) | {"total_mutants": 9}))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.rmdir()
        made.rename(out)
        leg = gates._LEG
        leg.spent = leg.seconds
        leg.running = "`cargo mutants -p fb-core`, its last line: MISSED x"
        return gates.DEADLINE_RC

    with gates.leg_deadline("mutants", 5.0):
        got, recorder, log = _leg(
            monkeypatch, tmp_path, ["fb-core", "fb-io", "fb-stamps"], run_logged
        )
    # Only the crate under way ran, and what it got through is recorded.
    assert ran == ["fb-core"]
    assert [r["result"] for r in recorder.records] == ["partial"]
    assert got.rc == 1 and got.counts == [1, 1, 1, 1]
    text = log.read_text()
    assert "weekly: mutants: fb-core: cargo mutants exited 124, partial" in text
    assert (
        "weekly: mutants: not run, the leg past its deadline of 5 s: fb-io fb-stamps"
        in text
    )
    # A crate never started is not a record that failed.
    assert "FAILED to record" not in text
