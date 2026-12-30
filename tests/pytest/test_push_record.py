"""The push gate's record (docs/testing.md "Metrics"): its fields
from a canned tier-4 log, its append to `metrics` in a throwaway repository,
and a record that cannot be written leaving the gate's verdict alone.
Nothing here builds, needs a GPU, or touches this checkout's history."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_push_record", _ROOT / "devtools" / "test.py")
metrics = _load("devtools_metrics_for_push_record", _ROOT / "devtools" / "metrics.py")

_CFG = {
    "SLOW_TIER_REPORTS": "",
    "BUILD_JOBS": "4",
    "CMAKE_PRESET": "default",
    "GPU_HIP_PRESETS": "hip",
    "METRICS_HOST": "box",
    "METRICS_WORKTREE": ".claude/worktrees/metrics",
    "PRIMARY_ROOT": "",
}


def _artifact(pkg: str, fresh: bool, exe: str | None = None) -> str:
    msg = {
        "reason": "compiler-artifact",
        "package_id": f"path+file:///ws/{pkg}",
        "fresh": fresh,
    }
    if exe:
        msg["executable"] = exe
    return json.dumps(msg)


# A recorded `cargo test --no-run --timings` over two crates, one rebuilt.
_BUILD_LOG = [
    _artifact("core/host#fb-core@0.1.0", True),
    _artifact("scf/gpu#fb-scf@0.1.0", False),
    _artifact("scf/gpu#fb-scf@0.1.0", False, "/t/deps/fb_scf-0123abcd"),
    _artifact("scf/gpu#fb-scf@0.1.0", False, "/t/deps/chain_device-4567"),
    '{"reason":"build-finished","success":true}',
    "      Timing report saved to {report}",
    "    Finished `test` profile [unoptimized + debuginfo] target(s) in 41.20s",
]

# The tier-4 test run that follows it: every unit fresh, then libtest.
_RUN_LOG = [
    _artifact("scf/gpu#fb-scf@0.1.0", True, "/t/deps/fb_scf-0123abcd"),
    _artifact("scf/gpu#fb-scf@0.1.0", True, "/t/deps/chain_device-4567"),
    "     Running unittests src/lib.rs (/t/deps/fb_scf-0123abcd)",
    "test diis::tests::extrapolates ... ok",
    "test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured;"
    " 0 filtered out; finished in 0.50s",
    "     Running tests/chain_device.rs (/t/deps/chain_device-4567)",
    "test water ... ok",
    "test tier5_two ... ignored, tier 5: needs two GPUs",
    "test result: ok. 9 passed; 0 failed; 1 ignored; 0 measured;"
    " 0 filtered out; finished in 41.07s",
    "   Doc-tests fb_scf",
    "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured;"
    " 0 filtered out; finished in 0.10s",
]


def _report(tmp_path: Path) -> Path:
    report = tmp_path / "cargo-timings" / "cargo-timing-20261211T0000Z-ab.html"
    report.parent.mkdir(parents=True)
    units = [
        {"name": "fb-scf", "duration": 30.0},
        {"name": "fb-scf", "duration": 8.5},
        {"name": "cc", "duration": 0.25},
    ]
    report.write_text(
        "<html><script>\nconst UNIT_DATA = "
        + json.dumps(units, indent=2)
        + ";\nconst CONCURRENCY_DATA = [];\n</script></html>\n"
    )
    return report


def _stats(tmp_path: Path) -> dict:
    """What cargo_tier4 hands back for the canned log: its build, and its
    run of fb-scf, selected by a path in scf/."""
    report = _report(tmp_path)
    lines = [line.replace("{report}", str(report)) for line in _BUILD_LOG]
    skipped = gates.cargo_skips(_RUN_LOG)
    return {
        "build": gates.build_facts(12.34, 41.2, "sccache", lines),
        "tier4": {
            "crates": ["fb-scf"],
            "path": gates.fired_paths(["tool.py", "scf/gpu/src/diis.rs"])[0],
            "seconds": 41.9,
            "binaries": gates.cargo_binaries(_RUN_LOG),
            "skipped": skipped,
            "cached": [],
        },
    }


@pytest.fixture
def stub_metrics(monkeypatch: pytest.MonkeyPatch):
    """metrics.py with the card and toolchain probe stood in for."""
    monkeypatch.setattr(
        metrics,
        "probe",
        lambda build, backend: (
            {"name": "NVIDIA GeForce RTX 3080", "driver": "580", "vram_mib": 10240},
            {"clang": "22", "cmake": "4.1.0", "nvcc": "13.0"},
        ),
    )
    monkeypatch.setattr(gates, "load_metrics", lambda: metrics)
    return metrics


def test_a_canned_gate_log_makes_the_documented_push_record(
    tmp_path: Path, stub_metrics
) -> None:
    stats = _stats(tmp_path)
    sha = "0123456789abcdef0123456789abcdef01234567"
    record = gates.push_record(_CFG, "default", sha, "2026-12-11T10:00:00Z", stats)
    assert list(record) == list(metrics.FIELDS)
    assert record["schema"] == metrics.SCHEMA == 4
    assert (record["kind"], record["commit"], record["host"]) == ("push", sha, "box")
    assert (record["backend"], record["preset"], record["result"]) == (
        "cuda",
        "default",
        "pass",
    )
    # Per-case times are the nightly's.
    assert record["cases"] == []
    assert record["build"] == {
        "mode": "incremental",
        "wrapper": "sccache",
        "cmake_seconds": 12.3,
        "cargo_seconds": 41.2,
        "compiled": 1,
        "fresh": 1,
        "crates": {"cc": 0.25, "fb-scf": 38.5},
    }
    # The per-build report is read and removed.
    assert not list((tmp_path / "cargo-timings").iterdir())
    assert record["tier4"] == {
        "crates": ["fb-scf"],
        "path": "scf/gpu/src/diis.rs",
        "seconds": 41.9,
        "binaries": [
            {
                "binary": "cargo fb-scf src/lib.rs",
                "package": "fb-scf",
                "cases": 12,
                "seconds": 0.5,
            },
            {
                "binary": "cargo fb-scf tests/chain_device.rs",
                "package": "fb-scf",
                "cases": 9,
                "seconds": 41.07,
            },
            {
                "binary": "cargo fb_scf doc-tests",
                "package": "fb_scf",
                "cases": 2,
                "seconds": 0.1,
            },
        ],
        "skipped": [
            "chain_device tests/chain_device.rs: tier5_two -- tier 5: needs two GPUs"
        ],
        "cached": [],
    }
    # One line, as append writes it.
    assert "\n" not in json.dumps(record, separators=(",", ":"))


def test_a_build_with_nothing_fresh_is_clean_and_an_unread_report_is_null(
    tmp_path: Path,
) -> None:
    lines = [
        _artifact("core/host#fb-core@0.1.0", False),
        "      Timing report saved to /nonexistent/cargo-timing-x.html",
    ]
    build = gates.build_facts(1.0, 2.0, "", lines)
    assert (build["mode"], build["compiled"], build["fresh"]) == ("clean", 1, 0)
    assert build["wrapper"] is None
    assert build["crates"] is None


# --- the gate ---------------------------------------------------------------


def _clean_env() -> dict[str, str]:
    return {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A main checkout with one commit, as REPO_ROOT, and no GIT_* or
    PRE_COMMIT_* from a pre-push hook that runs this suite. The
    gate's commit status is off: test_gate_status.py's."""
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("FB_GATE_STATUS", "0")
    r = tmp_path / "main"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "t@example.com")
    _git(r, "config", "user.name", "t")
    _git(r, "config", "commit.gpgsign", "false")
    (r / ".gitignore").write_text(".claude/worktrees/\n")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "main")
    monkeypatch.setattr(gates, "REPO_ROOT", r)
    return r


def _push(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
    rc: int = 0,
    ran: bool = True,
    hooked: bool = True,
    stats: dict | None = None,
) -> int:
    """The push gate over one Rust file with tier 4 stood in for: it
    returns `rc` and, when `ran`, fills `stats` as a run would (`stats`
    when given, else the canned run's)."""
    tmp = repo.parent
    monkeypatch.setattr(gates, "changed_files", lambda _env: ["scf/gpu/src/diis.rs"])
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc1234", ""))

    def tier4(tag, cfg, preset, files, jobs, log, options):
        stats = {}
        if ran:
            stats.update(given if given is not None else _stats(tmp / "t4"))
        return gates.Tier4Result(rc, stats=stats)

    given = stats

    monkeypatch.setattr(gates, "cargo_tier4", tier4)
    if hooked:
        monkeypatch.setenv("PRE_COMMIT", "1")
        monkeypatch.setenv("PRE_COMMIT_TO_REF", _git(repo, "rev-parse", "HEAD"))
    cfg = dict(_CFG, SLOW_TIER_REPORTS=str(tmp / "reports"))
    return gates.cmd_push(gates.parse(["push", "--preset", "default"]), cfg)


def _records(repo: Path) -> list[dict]:
    month = repo / ".claude" / "worktrees" / "metrics" / "runs"
    return [
        json.loads(line)
        for f in sorted(month.glob("*.jsonl"))
        for line in f.read_text().splitlines()
    ]


def test_a_push_that_ran_tier4_leaves_one_push_record(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_metrics,
) -> None:
    assert _push(monkeypatch, repo) == 0
    out = capsys.readouterr().out
    assert "test.py push PASS  rev=abc1234  ran=tier4  preset=default" in out
    head = _git(repo, "rev-parse", "HEAD")
    assert f"push: metrics: push record of {head[:12]} ->" in out
    [record] = _records(repo)
    assert (record["kind"], record["commit"]) == ("push", head)
    assert record["tier4"]["crates"] == ["fb-scf"]
    assert _git(repo, "log", "-1", "--format=%s", "metrics").startswith(
        f"metrics: push {head[:12]} default pass"
    )
    # main's tree and index are left alone.
    assert _git(repo, "status", "--porcelain") == ""


@pytest.mark.parametrize(
    "rc, ran, hooked, why",
    [
        (101, True, True, "a failing tier 4"),
        (0, False, True, "a tier 4 with no crate that links"),
        (0, True, False, "a hand run"),
    ],
)
def test_a_push_that_ran_nothing_failed_or_ran_by_hand_leaves_none(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    stub_metrics,
    rc: int,
    ran: bool,
    hooked: bool,
    why: str,
) -> None:
    assert _push(monkeypatch, repo, rc=rc, ran=ran, hooked=hooked) == rc, why
    assert _records(repo) == [], why


def test_a_push_the_store_answered_whole_leaves_a_record_of_its_cached_crates(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_metrics,
) -> None:
    """A push whose every crate the store answered ran no test and
    built nothing, and still leaves a record, naming what answered it."""
    entry = {"commit": "f" * 40, "date": "2026-12-16T09:00:00Z"}
    entry |= {"passed": 21, "ignored": 1}
    cached = {"fb-scf": entry | {"crate": "fb-scf"}}
    stats = {
        "cached": cached,
        "tier4": {
            "crates": [],
            "path": "scf/gpu/src/diis.rs",
            "seconds": 0.0,
            "binaries": [],
            "skipped": [],
            "cached": gates.cached_rows(cached),
        },
    }
    assert _push(monkeypatch, repo, stats=stats) == 0
    out = capsys.readouterr().out
    assert "cached=fb-scf@fffffff" in out
    head = _git(repo, "rev-parse", "HEAD")
    [record] = _records(repo)
    assert list(record) == list(metrics.FIELDS)
    assert (record["schema"], record["kind"], record["commit"]) == (4, "push", head)
    assert record["build"] is None
    assert record["tier4"] == {
        "crates": [],
        "path": "scf/gpu/src/diis.rs",
        "seconds": 0.0,
        "binaries": [],
        "skipped": [],
        "cached": [{"crate": "fb-scf"} | entry],
    }
    assert list(record["tier4"]["cached"][0]) == list(metrics.CACHED_FIELDS)


def test_a_cached_crate_missing_a_field_is_refused(stub_metrics) -> None:
    """The schema is pinned: a `tier4.cached` entry whose fields are not
    CACHED_FIELDS, in order, makes no record."""
    tier4 = {
        "crates": [],
        "path": None,
        "seconds": 0.0,
        "binaries": [],
        "skipped": [],
        "cached": [{"crate": "fb-scf", "commit": "f" * 40}],
    }
    with pytest.raises(metrics.MetricsError, match="each cached crate"):
        metrics.make_record(
            kind="push",
            started="",
            finished="",
            where=metrics.Where(
                commit="0" * 40,
                backend="cuda",
                preset="default",
                gpu=None,
                toolchain={},
                host="box",
            ),
            cases=[],
            result="pass",
            extras=metrics.Extras(tier4=tier4),
        )


def test_a_record_that_cannot_be_written_leaves_the_verdict_alone(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_metrics,
) -> None:
    def refuse(*_a, **_k):
        raise metrics.MetricsError("the metrics worktree is on another branch")

    monkeypatch.setattr(metrics, "append", refuse)
    assert _push(monkeypatch, repo) == 0
    captured = capsys.readouterr()
    assert "test.py push PASS  rev=abc1234  ran=tier4  preset=default" in captured.out
    assert (
        "push: metrics: not recorded: MetricsError: the metrics worktree is on"
        " another branch" in captured.err
    )


def test_a_bug_in_the_recorder_leaves_the_verdict_alone(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken():
        raise RuntimeError("no metrics.py")

    monkeypatch.setattr(gates, "load_metrics", broken)
    assert _push(monkeypatch, repo) == 0
    captured = capsys.readouterr()
    assert "test.py push PASS" in captured.out
    assert "push: metrics: not recorded: RuntimeError: no metrics.py" in captured.err
