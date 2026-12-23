"""The push gate's slow-case check (#5505, docs/testing.md "Slow cases"):
which of a push's cases are new and over the push's threshold
(metrics.new_over), the re-time that confirms one, the verdict and the
binary budget's warning, the `tier4` status's count, a missing nightly
record degrading to a line, and the nightly's line naming the commits a
case came between. Nothing here builds or needs a GPU."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_push_slow", _ROOT / "devtools" / "test.py")
metrics = _load("devtools_metrics_for_push_slow", _ROOT / "devtools" / "metrics.py")

_DOC = (_ROOT / "docs" / "testing.md").read_text()
_SLOW, _REPS = metrics.slow_case_list(_DOC)
_REP = sorted(_REPS - _SLOW)[0]
_NIGHT_ONLY = sorted(_SLOW)[0]
_BIN = "cargo fb-mcscf tests/device/main.rs"


def _case(fn: str, seconds: float | None, binary: str = _BIN) -> dict:
    return {
        "name": f"{binary.removeprefix('cargo ')}::caspt2::{fn}",
        "binary": binary,
        "status": "pass",
        "seconds": seconds,
    }


def _night(*cases: dict) -> dict:
    return {
        "schema": 4,
        "kind": "nightly",
        "host": "box",
        "preset": "default",
        "started": "2026-12-23T08:40:00Z",
        "commit": "a" * 40,
        "cases": [_case("an_old_case", 0.2), *cases],
    }


def _names(found: list[dict]) -> list[str]:
    return [c["name"].rsplit("::", 1)[-1] for c in found]


def test_a_new_case_over_twice_the_bar_is_judged_and_an_old_one_is_not() -> None:
    night = _night(
        _case("old_and_slow", 4.0),
        _case("was_fast", 0.5),
        _case("was_at_the_bar", 1.5),
    )
    push = [
        _case("brand_new", 3.5),
        _case("old_and_slow", 9.0),
        _case("was_fast", 3.2),
        _case("was_at_the_bar", 3.1),
        _case("new_but_under_the_threshold", 2.9),
        _case("an_old_case", 0.3),
    ]
    found = metrics.new_over(push, night, _DOC)
    assert _names(found) == ["brand_new", "was_fast", "was_at_the_bar"]
    assert found[0]["threshold"] == 2 * metrics.SLOW_BAR == 3.0
    assert found[0]["before"] is None
    assert found[1]["before"] == 0.5


def test_a_representative_takes_twice_its_cap_and_a_slow_case_none() -> None:
    night = _night()
    push = [_case(_REP, 9.5), _case(_NIGHT_ONLY, 60.0)]
    assert metrics.new_over(push, night, _DOC) == []
    found = metrics.new_over([_case(_REP, 10.5)], night, _DOC)
    assert _names(found) == [_REP]
    assert found[0]["threshold"] == 2 * metrics.REPRESENTATIVE_CAP == 10.0
    # A representative under its cap at night is new when it passes 10 s.
    found = metrics.new_over([_case(_REP, 10.5)], _night(_case(_REP, 4.0)), _DOC)
    assert _names(found) == [_REP]
    assert metrics.new_over([_case(_REP, 12.0)], _night(_case(_REP, 6.0)), _DOC) == []


def test_no_record_or_a_binary_the_night_did_not_run_judges_nothing() -> None:
    push = [_case("brand_new", 30.0)]
    assert metrics.new_over(push, None, _DOC) == []
    other = [_case("brand_new", 30.0, "cargo fb-steps tests/device/main.rs")]
    assert metrics.new_over(other, _night(), _DOC) == []
    # A case with no time (a doc-test's) is never judged.
    assert metrics.new_over([_case("untimed", None)], _night(), _DOC) == []


def _artifact(exe: str, kind: str, name: str, package: str) -> str:
    return json.dumps(
        {
            "reason": "compiler-artifact",
            "package_id": f"path+file:///x/{package}#{package}@0.1.0",
            "target": {"kind": [kind], "name": name},
            "executable": exe,
        }
    )


def test_each_binary_is_selected_by_its_target() -> None:
    lines = [
        _artifact("/t/debug/deps/main-0123456789abcdef", "test", "main", "fb-mcscf"),
        _artifact("/t/debug/deps/fb_ci-0123456789abcdef", "lib", "fb_ci", "fb-ci"),
        "     Running tests/device/main.rs (/t/debug/deps/main-0123456789abcdef)",
        "     Running unittests src/lib.rs (/t/debug/deps/fb_ci-0123456789abcdef)",
    ]
    assert gates.binary_targets(lines) == {
        _BIN: ["--test", "main"],
        "cargo fb-ci src/lib.rs": ["--lib"],
    }


def test_the_judge_names_each_new_slow_case_with_its_rerun() -> None:
    lines = [
        _artifact("/t/debug/deps/main-0123456789abcdef", "test", "main", "fb-mcscf"),
        "     Running tests/device/main.rs (/t/debug/deps/main-0123456789abcdef)",
        "test caspt2::an_old_case ... ok <0.300s>",
        "test caspt2::brand_new ... ok <4.000s>",
        "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured",
    ]
    judged = gates.slow_judge(_night(), ["cargo", "test", "-p", "fb-mcscf"])(lines)
    assert [(c["case"], c["rerun"]) for c in judged] == [
        ("caspt2::brand_new", ["cargo", "test", "-p", "fb-mcscf", "--test", "main"])
    ]


def test_the_retime_reads_the_cases_time_from_its_own_run(tmp_path: Path) -> None:
    stand_in = tmp_path / "cargo.py"
    stand_in.write_text(
        "import sys\n"
        "assert sys.argv[1:4] == ['--', '--exact', 'caspt2::brand_new'], sys.argv\n"
        "print('running 1 test')\n"
        "print('test caspt2::brand_new ... ok <3.250s>')\n"
    )
    case = {"case": "caspt2::brand_new", "rerun": [sys.executable, str(stand_in)]}
    log = tmp_path / "push.log"
    assert gates.retime(case, 1, {}, log) == 3.25
    assert "--include-ignored" in log.read_text()
    stand_in.write_text("print('running 0 tests')\n")
    assert gates.retime(case, 0, {}, log) is None


def _run(*retimed: dict) -> gates.Tier4Run:
    return gates.Tier4Run(0, [], [], "seen", 0, 10.0, 1, tuple(retimed))


def _retimed(again: float | None) -> dict:
    return {**_case("brand_new", 4.0), "threshold": 3.0, "before": None, "again": again}


def test_a_case_over_again_fails_the_push_and_one_under_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(gates, "load_metrics", lambda: metrics)
    log = tmp_path / "push.log"
    stats: dict = {}
    assert gates.slow_verdict("push", _run(_retimed(3.6)), [], log, stats) == 1
    err = capsys.readouterr().err
    assert "slow case FAILED: 4.00s, again 3.60s, over 3 s, the night untimed" in err
    assert "tier 4 FAILED: 1 new gate-set case(s) over 2 times the bar" in err
    assert stats["slow"]["cases"] == [_case("brand_new", 0)["name"]]
    stats = {}
    assert gates.slow_verdict("push", _run(_retimed(2.0)), [], log, stats) == 0
    out = capsys.readouterr().out
    assert "slow case under it on its re-time: 4.00s, again 2.00s" in out
    assert "slow cases: no new case over the push's threshold" in out
    assert stats["slow"] == {"cases": [], "binaries": []}


def test_a_binary_over_its_budget_is_a_warning_not_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(gates, "load_metrics", lambda: metrics)
    lines = [
        _artifact("/t/debug/deps/main-0123456789abcdef", "test", "main", "fb-mcscf"),
        "     Running tests/device/main.rs (/t/debug/deps/main-0123456789abcdef)",
        *[f"test caspt2::case_{i} ... ok <2.100s>" for i in range(100)],
    ]
    stats: dict = {}
    assert gates.slow_verdict("push", _run(), lines, tmp_path / "log", stats) == 0
    err = capsys.readouterr().err
    assert f"WARNING tier 4: {_BIN}'s gate-set cases took 210s, over its 200 s" in err
    assert stats["slow"]["binaries"] == [_BIN]


def test_the_status_counts_the_slow_cases_and_the_binaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        metrics,
        "probe",
        lambda build, backend: ({"name": "AMD Radeon", "driver": "6"}, {}),
    )
    monkeypatch.setattr(gates, "load_metrics", lambda: metrics)
    cfg = {"METRICS_HOST": "box", "GPU_HIP_PRESETS": "hip"}
    stats = {
        "tier4": {
            "crates": ["fb-mcscf"],
            "path": "mcscf/gpu/src/lib.rs",
            "seconds": 120.0,
            "binaries": [],
            "skipped": [],
            "cached": [],
        },
        "slow": {"cases": ["a", "b"], "binaries": [_BIN]},
    }
    state, text = gates.gate_status(
        cfg, "hip", "f" * 40, "2026-12-23T10:00:00Z", ["mcscf/gpu/src/lib.rs"], 1,
        stats, [10, 0, 0],
    )  # fmt: skip
    assert state == "failure"
    assert text == (
        "AMD Radeon hip: fb-mcscf: 10 passed, 0 failed, 0 ignored, 120s run;"
        " 2 new slow case(s); 1 binary(ies) over budget"
    )


def test_a_missing_or_broken_nightly_record_is_a_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(gates, "load_metrics", lambda: metrics)
    cfg = {
        "PRIMARY_ROOT": str(tmp_path),
        "METRICS_HOST": "box",
        "METRICS_WORKTREE": "metrics",
    }
    assert gates.push_baseline(cfg, "hip", "push") is None
    assert "no case is judged new" in capsys.readouterr().out
    runs = tmp_path / "metrics" / "runs"
    runs.mkdir(parents=True)
    (runs / "2026-12.jsonl").write_text("not json\n" + json.dumps(_night()) + "\n")
    gates.push_baseline(cfg, "hip", "push")
    assert "against the 2026-12-23T08:40:00Z night of aaaaaaaaaaaa (default)" in (
        capsys.readouterr().out
    )
    record = gates.push_baseline(cfg, "hip", "push")
    assert record is not None and record["preset"] == "default"
    capsys.readouterr()
    # The newer of the push's leg and the CUDA leg's.
    older = {**_night(), "preset": "hip", "started": "2026-12-22T10:30:00Z"}
    newer = {**older, "started": "2026-12-24T10:30:00Z"}
    with (runs / "2026-12.jsonl").open("a") as f:
        f.write(json.dumps(older) + "\n")
    assert gates.push_baseline(cfg, "hip", "push")["preset"] == "default"
    with (runs / "2026-12.jsonl").open("a") as f:
        f.write(json.dumps(newer) + "\n")
    assert gates.push_baseline(cfg, "hip", "push")["started"] == newer["started"]
    monkeypatch.setattr(gates, "load_metrics", lambda: 1 / 0)
    assert gates.push_baseline(cfg, "hip", "push") is None
    assert "cannot be read (ZeroDivisionError" in capsys.readouterr().out


def test_the_nightly_names_the_commits_a_slow_case_came_between(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fn = sorted(gates.tree_functions() - _SLOW - _REPS)[0]
    nights = [
        {**_night(), "commit": "1" * 40},
        {**_night(_case(fn, 2.5)), "commit": "2" * 40},
        {**_night(_case(fn, 2.6)), "commit": "3" * 40},
    ]
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "2026-12.jsonl").write_text("".join(json.dumps(n) + "\n" for n in nights))
    lines = gates.slow_lines(nights[-1], metrics.SLOW_BAR, tmp_path)
    assert lines == [
        f"    2.60s  {_case(fn, 0)['name']}  (came in 111111111111..222222222222)"
    ]
    assert gates.slow_lines(nights[-1], metrics.SLOW_BAR) == [
        f"    2.60s  {_case(fn, 0)['name']}"
    ]


_ADDED = (frozenset({"brand_new", "use", "fn"}), frozenset({"new_module"}))


def test_a_case_is_the_pushs_own_only_if_its_range_adds_it() -> None:
    assert metrics.added_by(_case("brand_new", 1.0)["name"], _ADDED)
    assert not metrics.added_by(_case("merged_today", 1.0)["name"], _ADDED)
    # A case of a module whose file the range adds, its name written by a
    # macro there.
    in_new_file = f"{_BIN.removeprefix('cargo ')}::new_module::generated_case"
    assert metrics.added_by(in_new_file, _ADDED)
    # A module's name on an added line (a `use`) adds none of its cases.
    use = (frozenset({"caspt2"}), frozenset())
    assert not metrics.added_by(_case("merged_today", 1.0)["name"], use)
    night = _night()
    push = [_case("brand_new", 4.0), _case("merged_today", 7.8)]
    found = metrics.new_over(push, night, _DOC, added=_ADDED)
    assert [(n, c["own"]) for n, c in zip(_names(found), found, strict=True)] == [
        ("merged_today", False),
        ("brand_new", True),
    ]
    # With no range readable, no case is the push's.
    assert not any(c["own"] for c in metrics.new_over(push, night, _DOC))


def _git(repo: Path, *args: str) -> str:
    # Without the caller's GIT_* (the pre-push hook exports GIT_DIR, #694).
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def test_the_range_adds_its_added_lines_names_and_its_added_files(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    tests = repo / "mcscf" / "tests" / "device"
    tests.mkdir(parents=True)
    (tests / "caspt2.rs").write_text("#[test]\nfn merged_today() {}\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (tests / "caspt2.rs").write_text(
        "#[test]\nfn merged_today() { let x = 1; }\n#[test]\nfn brand_new() {}\n"
    )
    (tests / "fresh").mkdir()
    (tests / "fresh" / "mod.rs").write_text("cases!(generated);\n")
    (tests / "added.rs").write_text("// a file\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "push")
    head = _git(repo, "rev-parse", "HEAD")
    hooked = {"PRE_COMMIT": "1", "PRE_COMMIT_FROM_REF": base}
    words, modules = gates.range_additions(
        hooked | {"PRE_COMMIT_TO_REF": head, "GIT_DIR": "/nowhere"}, repo
    )
    assert "brand_new" in words and "cases" in words
    # An edited line names its function, but the push adds no case by it.
    assert "merged_today" in words
    assert modules == {"fresh", "added"}
    # Its parent adds nothing of the push's.
    words, _ = gates.range_additions(hooked | {"PRE_COMMIT_TO_REF": base}, repo)
    assert words == frozenset()
    # A range git cannot read, or a whole history, makes no case the push's.
    bad = hooked | {"PRE_COMMIT_TO_REF": "f" * 40}
    assert gates.range_additions(bad, repo) is None
    assert gates.range_additions({"PRE_COMMIT": "1"}, repo) is None


def test_a_rebased_force_push_adds_only_its_commits_not_on_origin_main(
    tmp_path: Path,
) -> None:
    # #5724: the pushed range of a rebase's force-push holds main's commits;
    # the cases they add are not the push's. origin/main is fetched first.
    origin, work, other = tmp_path / "origin.git", tmp_path / "work", tmp_path / "o"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    _git(tmp_path, "clone", "-q", str(origin), str(work))
    tests = work / "steps" / "tests"
    tests.mkdir(parents=True)
    (tests / "device.rs").write_text("#[test]\nfn old_case() {}\n")
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "base")
    _git(work, "push", "-q", "origin", "HEAD:main")
    _git(work, "checkout", "-q", "-b", "topic")
    (work / "lib.rs").write_text("// branch_comment\n")
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "topic")
    old_head = _git(work, "rev-parse", "HEAD")
    # Another session merges a slow case; work's origin/main is stale.
    _git(tmp_path, "clone", "-q", str(origin), str(other))
    (other / "steps" / "tests" / "device.rs").write_text(
        "#[test]\nfn old_case() {}\n#[test]\nfn merged_slow() {}\n"
    )
    (other / "steps" / "tests" / "merged.rs").write_text("// a file\n")
    _git(other, "commit", "-q", "-am", "main gains a case")
    _git(other, "add", ".")
    _git(other, "commit", "-q", "-m", "main gains a file")
    _git(other, "push", "-q", "origin", "HEAD:main")
    _git(work, "fetch", "-q", "origin", "main")
    _git(work, "rebase", "-q", "origin/main")
    new_head = _git(work, "rev-parse", "HEAD")
    _git(work, "update-ref", "refs/remotes/origin/main", old_head + "~1")
    env = {
        "PRE_COMMIT": "1",
        "PRE_COMMIT_FROM_REF": old_head,
        "PRE_COMMIT_TO_REF": new_head,
        "GIT_DIR": "/nowhere",
    }
    # The tested range holds main's commits beside the branch's own.
    assert "steps/tests/merged.rs" in gates.changed_files(env, work)
    words, modules = gates.range_additions(env, work)
    assert "branch_comment" in words
    assert "merged_slow" not in words and modules == {"lib"}
    # With no origin/main to read, the pushed range is judged, with a line.
    _git(work, "remote", "remove", "origin")
    words, modules = gates.range_additions(env, work)
    assert "merged_slow" in words and modules == {"lib", "merged"}


def test_a_case_the_push_does_not_add_is_a_warning_not_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(gates, "load_metrics", lambda: metrics)
    theirs = {**_retimed(None), "own": False}
    stats: dict = {}
    assert gates.slow_verdict("push", _run(theirs), [], tmp_path / "log", stats) == 0
    err = capsys.readouterr().err
    assert "WARNING slow case not this push's: 4.00s, over 3 s, the night" in err
    assert theirs["name"] in err
    assert stats["slow"]["cases"] == []
    mine = {**_retimed(3.6), "own": True}
    assert gates.slow_verdict("push", _run(theirs, mine), [], tmp_path / "log", {}) == 1
