"""devtools/test.py weekly: its arguments and plan, the memcheck leg over a
stand-in cargo (the runner it sets, the self-check on the planted write,
the errors and the unwrapped cases it reports), the week's issue through a
stand-in gh, the planted case's gating, and the systemd units. Nothing
here builds, needs a GPU, or files a real issue."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_UNITS = _ROOT / "devtools" / "systemd"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_weekly", _ROOT / "devtools" / "test.py")
ni = _load("devtools_nightly_issue_for_weekly", _ROOT / "devtools" / "nightly_issue.py")


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_* (#694).
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)


# --- arguments, plan, issue -------------------------------------------------


def test_weekly_defaults() -> None:
    args = gates.parse(["weekly"])
    assert args.gate == "weekly"
    assert args.rev == "origin/main" and args.preset is None
    assert not args.in_checkout and not args.dry_run


def test_config_carries_the_weekly_worktree() -> None:
    cfg = gates.read_config()
    assert cfg["WEEKLY_WORKTREE"] == ".claude/worktrees/weekly"
    # Its own checkout: the nightly's run may still be in its own.
    assert cfg["WEEKLY_WORKTREE"] != cfg["NIGHTLY_WORKTREE"]


def test_dry_run_names_the_runner_the_self_check_and_what_is_left_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert gates.main(["weekly", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "preset=default  card=cuda" in out
    assert "--tool memcheck --error-exitcode=1" in out
    assert "--features planted-oob --test planted_oob" in out
    assert "left out: doc-tests, tier5_*, fb-steps" in out
    assert "--features planted-ub --test planted_ub" in out
    assert "miri test, no card" in out


def test_the_weekly_files_under_a_title_of_its_own() -> None:
    assert gates.issue_title(gates.parse(["weekly"])) == gates.WEEKLY_TITLE
    assert gates.WEEKLY_TITLE != ni.DEFAULT_TITLE
    assert gates.issue_title(gates.parse(["weekly", "--rev", "b"])) is None
    assert gates.issue_title(gates.parse(["nightly"])) == ni.DEFAULT_TITLE


def test_the_weekly_body_names_the_weekly() -> None:
    night = {
        "summary": "s",
        "commit": "c",
        "host": "h",
        "preset": "default",
        "metrics": None,
        "log": "l",
    }
    body = gates.gate_body("weekly", ni.failure_body(night, ["memcheck"], [], []))
    assert body.startswith("The weekly failed (`devtools/test.py weekly`, #2291).")
    assert gates.gate_body("nightly", "The nightly failed") == "The nightly failed"


# --- the runner and its reports ---------------------------------------------


def test_the_runner_is_cargos_for_the_host_triple_with_the_exit_code() -> None:
    env = gates.runner_env("/cs", "x86_64-unknown-linux-gnu")
    assert list(env) == ["CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER"]
    cmd = env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER"].split()
    assert cmd[:3] == ["/cs", "--tool", "memcheck"]
    # The tool exits 0 with errors reported unless told otherwise.
    assert "--error-exitcode=1" in cmd


_PLANTED_OK = [
    "     Running tests/planted_oob.rs (/t/deps/planted_oob-0123abcd)",
    "========= Invalid __global__ write of size 8 bytes",
    "test planted_out_of_bounds_device_write ... ok",
    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured",
    "========= ERROR SUMMARY: 4 errors",
]


def test_memcheck_errors_names_each_binary_with_a_count() -> None:
    lines = [
        "     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)",
        "========= ERROR SUMMARY: 0 errors",
        *_PLANTED_OK,
    ]
    assert gates.memcheck_errors(lines) == [
        "planted_oob tests/planted_oob.rs: 4 memcheck error(s)"
    ]


@pytest.mark.parametrize(
    ("rc", "lines", "why"),
    [
        (1, _PLANTED_OK, None),
        (0, _PLANTED_OK, "--error-exitcode=1 is ignored"),
        (0, _PLANTED_OK[:1] + _PLANTED_OK[2:4], "memcheck did not wrap"),
        (101, _PLANTED_OK[:4], "no memcheck error counted"),
        (
            1,
            [*_PLANTED_OK[:3], "test result: FAILED. 0 passed; 1 failed; 0 ignored"]
            + _PLANTED_OK[4:],
            "the planted case itself failed",
        ),
    ],
)
def test_the_self_check_needs_memchecks_count_alone_to_fail_the_run(
    rc: int, lines: list[str], why: str | None
) -> None:
    got = gates.planted_verdict(rc, lines)
    assert got == why if why is None else why in got


# --- the leg over a stand-in cargo -------------------------------------------

_FAKE_CARGO = """
import os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_CARGO_LOG"], "a") as f:
    runner = any(k.endswith("_RUNNER") for k in os.environ)
    f.write(("RUNNER " if runner else "") + " ".join(args) + "\\n")
runner = next((v for k, v in os.environ.items() if k.endswith("_RUNNER")), "")
wraps = "--error-exitcode=1" in runner and not os.environ.get("FAKE_RUNNER_IGNORED")
if "--no-run" in args:
    sys.exit(0)
if "--list" in args:
    if "--doc" in args:
        print("   Doc-tests fb_core_gpu")
        print("core/gpu/src/lib.rs - Stream (line 3): test")
    elif "fb-steps" in args:
        print("     Running tests/examples.rs (/t/deps/examples-0123abcd)")
        print("examples_run: test")
    elif "tier5_" in args:
        print("     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)")
        print("flow::tests::tier5_two: test")
    sys.exit(0)
if "planted_oob" in args:
    print("     Running tests/planted_oob.rs (/t/deps/planted_oob-0123abcd)")
    print("test planted_out_of_bounds_device_write ... ok")
    print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
    if runner and not os.environ.get("FAKE_RUNNER_DROPPED"):
        print("========= ERROR SUMMARY: 4 errors")
        sys.exit(1 if wraps else 0)
    sys.exit(0)
errors = int(os.environ.get("FAKE_MEMCHECK_ERRORS", "0"))
print("     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)")
print("test device::tests::copies ... ok")
print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
print(f"========= ERROR SUMMARY: {errors} errors")
sys.exit(1 if errors else 0)
"""


class _HeldCard:
    taken: list[str] = []

    def __init__(self, backend: str, cfg: dict[str, str]) -> None:
        _HeldCard.taken.append(backend)

    def __enter__(self) -> _HeldCard:
        return self

    def __exit__(self, *exc: object) -> None:
        pass


@pytest.fixture
def leg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The leg's world: a stand-in cargo first on PATH, the card, probe,
    build and graph stubbed. Returns cargo's argument log."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_FAKE_CARGO}")
    cargo.chmod(0o755)
    calls = tmp_path / "cargo-calls.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CARGO_LOG", str(calls))
    for name in list(os.environ):
        if name.endswith("_RUNNER"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "memcheck_tool", lambda: "/cs")
    monkeypatch.setattr(gates, "host_triple", lambda: "x86_64-unknown-linux-gnu")
    monkeypatch.setattr(gates, "build_library", lambda *a: 0)
    monkeypatch.setattr(gates, "tier4_crates", lambda _f: ["fb-core-gpu", "fb-steps"])
    monkeypatch.setattr(gates, "Card", _HeldCard)
    monkeypatch.setattr(gates, "device_probe", lambda _b: (1, "1 device(s) visible"))
    monkeypatch.setattr(gates, "MEMCHECK_LEFT_OUT", {"fb-steps": "too slow"})
    monkeypatch.setattr(gates, "MEMCHECK_SKIPS", {})
    return calls


_CFG = {"GPU_HIP_PRESETS": "hip"}


def test_the_leg_wraps_the_tier4_binaries_after_the_self_check(
    leg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    got = gates.weekly_memcheck("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 0 and got.errors == [] and got.counts == [1, 0, 0]
    assert _HeldCard.taken[-1] == "cuda"
    calls = leg.read_text().splitlines()
    wrapped = [c for c in calls if c.startswith("RUNNER")]
    # The planted case first, then the subset, both under the runner.
    assert "--features planted-oob --test planted_oob" in wrapped[0]
    assert wrapped[1].startswith("RUNNER test --locked -j 4 --no-fail-fast")
    assert "-p fb-core-gpu" in wrapped[1] and "fb-steps" not in wrapped[1]
    assert "--include-ignored --skip tier5_" in wrapped[1]
    assert len(wrapped) == 2
    out = capsys.readouterr().out
    assert "self-check: the planted write failed the run" in out
    # Every tier-4 case not wrapped, with its reason.
    assert "memcheck did not wrap 3 case(s):" in out
    assert (
        "unwrapped doc-tests fb_core_gpu: core/gpu/src/lib.rs - Stream (line 3)"
        " -- doc-test: rustdoc runs it without cargo's runner" in out
    )
    assert "unwrapped fb_core_gpu unittests src/lib.rs: flow::tests::tier5_two" in out
    assert "unwrapped examples tests/examples.rs: examples_run -- too slow" in out


def test_a_memcheck_error_fails_the_leg_and_is_named(
    leg: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MEMCHECK_ERRORS", "2")
    got = gates.weekly_memcheck("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 1
    assert got.errors == ["fb_core_gpu unittests src/lib.rs: 2 memcheck error(s)"]


@pytest.mark.parametrize(
    ("switch", "why"),
    [
        ("FAKE_RUNNER_IGNORED", "--error-exitcode=1 is ignored"),
        ("FAKE_RUNNER_DROPPED", "memcheck did not wrap"),
    ],
)
def test_a_runner_that_checks_nothing_refuses_the_leg(
    leg: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    switch: str,
    why: str,
) -> None:
    monkeypatch.setenv(switch, "1")
    got = gates.weekly_memcheck("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 1
    assert why in capsys.readouterr().err
    # The subset never ran: a leg that cannot fail is no evidence.
    assert len([c for c in leg.read_text().splitlines() if "RUNNER" in c]) == 1


def test_the_leg_refuses_hip_and_a_missing_tool(
    leg: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "w.log"
    assert gates.weekly_memcheck("weekly", _CFG, "hip", "4", log).rc == 2
    monkeypatch.setattr(gates, "memcheck_tool", lambda: None)
    assert gates.weekly_memcheck("weekly", _CFG, "default", "4", log).rc == 2


def test_no_device_fails_the_leg(
    leg: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gates, "device_probe", lambda _b: (0, "no device visible"))
    got = gates.weekly_memcheck("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 1


# --- the Miri leg over a stand-in cargo -------------------------------------

_FAKE_MIRI_CARGO = """
import os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_CARGO_LOG"], "a") as f:
    f.write(" ".join(args) + " MIRIFLAGS=" + os.environ.get("MIRIFLAGS", "") + "\\n")
miri = len(args) > 1 and args[0].startswith("+") and args[1] == "miri"
if miri and "--version" in args:
    sys.exit(0 if not os.environ.get("FAKE_NO_MIRI") else 1)
if "--list" in args:
    if "--doc" in args:
        print("   Doc-tests fb_core")
        print("core/host/src/lib.rs - pack (line 3): test")
    elif "fb-doc-check" in args:
        print("     Running tests/rules.rs (/t/deps/rules-0123abcd)")
        print("rules_hold: test")
    sys.exit(0)
if "planted_ub" in args:
    print("     Running tests/planted_ub.rs (/t/deps/planted_ub-0123abcd)")
    if miri and not os.environ.get("FAKE_NOT_INTERPRETED"):
        print("test planted_uninitialised_read ... error: Undefined Behavior:"
              " reading memory at alloc1[0x5..0x6], but memory is uninitialized")
        sys.exit(1)
    print("test planted_uninitialised_read ... ok")
    print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
    sys.exit(0)
print("     Running unittests src/lib.rs (/t/deps/fb_core-0123abcd)")
print("test log::tests::a ... ok")
print("test log::tests::spawns ... ignored, miri: re-runs its own binary")
if os.environ.get("FAKE_MIRI_UB"):
    print("test pack::tests::b ... error: Undefined Behavior: out-of-bounds"
          " pointer use")
    sys.exit(101)
print("test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured")
sys.exit(0)
"""


@pytest.fixture
def miri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The Miri leg's world: a stand-in cargo first on PATH and the
    link-free crates stubbed. Returns cargo's argument log."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_FAKE_MIRI_CARGO}")
    cargo.chmod(0o755)
    calls = tmp_path / "cargo-calls.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CARGO_LOG", str(calls))
    monkeypatch.setenv("FB_RUST_NIGHTLY", "nightly-2000-01-01")
    monkeypatch.setattr(gates, "link_free_crates", lambda: ["fb-core", "fb-doc-check"])
    monkeypatch.setattr(gates, "MIRI_LEFT_OUT", {"fb-doc-check": "too slow"})
    return calls


def test_the_nightly_is_read_from_the_image_or_the_dockerfile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FB_RUST_NIGHTLY", "nightly-2000-01-01")
    assert gates.rust_nightly() == "nightly-2000-01-01"
    monkeypatch.delenv("FB_RUST_NIGHTLY")
    text = (_ROOT / "docker" / "Dockerfile.base").read_text()
    assert f"ARG RUST_NIGHTLY={gates.rust_nightly()}\n" in text


def test_miri_findings_names_each_binary_it_stopped() -> None:
    lines = [
        "     Running unittests src/lib.rs (/t/deps/fb_core-0123abcd)",
        "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured",
        "     Running tests/log.rs (/t/deps/log-0123abcd)",
        "error: unsupported operation: can't call foreign function `x`",
        "error: test failed, to rerun pass `-p fb-core --test log`",
        "     Running tests/planted_ub.rs (/t/deps/planted_ub-0123abcd)",
        # libtest printed the case's name before Miri stopped it.
        "test planted_uninitialised_read ... error: Undefined Behavior: reading",
    ]
    assert gates.miri_findings(lines) == [
        "log tests/log.rs: error: unsupported operation: can't call foreign"
        " function `x`",
        "planted_ub tests/planted_ub.rs: error: Undefined Behavior: reading",
    ]


@pytest.mark.parametrize(
    ("rc", "lines", "why"),
    [
        (101, ["error: Undefined Behavior: reading uninitialized memory"], None),
        (0, [], "did not go through Miri"),
        (101, ["error: unsupported operation: x"], "no undefined behaviour"),
    ],
)
def test_the_self_check_needs_miri_to_report_the_planted_read(
    rc: int, lines: list[str], why: str | None
) -> None:
    got = gates.miri_planted_verdict(rc, lines)
    assert got == why if why is None else why in got


def test_the_miri_leg_runs_the_link_free_binaries_after_the_self_check(
    miri: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    got = gates.weekly_miri("weekly", "4", tmp_path / "w.log")
    assert got.rc == 0 and got.findings == [] and got.counts == [1, 0, 1]
    calls = [c for c in miri.read_text().splitlines() if " miri test " in f" {c}"]
    # The planted case first, then the crates Miri runs, each interpreted.
    assert "--features planted-ub --test planted_ub" in calls[0]
    assert calls[1].startswith("+nightly-2000-01-01 miri test --locked -j 4")
    assert "-p fb-core" in calls[1] and "fb-doc-check" not in calls[1]
    assert "--lib --bins --tests" in calls[1]
    assert f"MIRIFLAGS={gates.MIRI_FLAGS}" in calls[1]
    assert len(calls) == 2
    out = capsys.readouterr().out
    assert "self-check: the planted read failed the run" in out
    # Every case Miri did not run, with its reason.
    assert "miri did not run 3 case(s):" in out
    assert (
        "not run fb_core unittests src/lib.rs: log::tests::spawns"
        " -- miri: re-runs its own binary" in out
    )
    assert "not run doc-tests fb_core: core/host/src/lib.rs - pack (line 3)" in out
    assert "not run rules tests/rules.rs: rules_hold -- too slow" in out


def test_undefined_behaviour_fails_the_miri_leg_and_is_named(
    miri: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MIRI_UB", "1")
    got = gates.weekly_miri("weekly", "4", tmp_path / "w.log")
    assert got.rc == 101
    assert got.findings == [
        "fb_core unittests src/lib.rs: error: Undefined Behavior:"
        " out-of-bounds pointer use"
    ]


def test_a_run_miri_did_not_interpret_refuses_the_leg(
    miri: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FAKE_NOT_INTERPRETED", "1")
    got = gates.weekly_miri("weekly", "4", tmp_path / "w.log")
    assert got.rc == 1
    assert "did not go through Miri" in capsys.readouterr().err
    # The crates never ran: a leg that cannot fail is no evidence.
    calls = [c for c in miri.read_text().splitlines() if " miri test " in f" {c}"]
    assert len(calls) == 1


def test_no_miri_refuses_the_leg(
    miri: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NO_MIRI", "1")
    assert gates.weekly_miri("weekly", "4", tmp_path / "w.log").rc == 2


# --- the week's run and its issue -------------------------------------------


class _FakeGh:
    """gh, recorded: no issue is open, so a failure creates one."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.bodies: list[str] = []

    def __call__(self, args: list[str], stdin: str | None = None) -> str:
        self.calls.append(args)
        if stdin is not None:
            self.bodies.append(stdin)
        if args[:2] == ["label", "list"]:
            return '[{"name": "nightly"}]'
        if args[:2] == ["issue", "list"]:
            return "[]"
        if args[:2] == ["issue", "create"]:
            return "https://github.com/o/r/issues/77\n"
        return ""


def _week(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    leg_result,
    mutants_result=None,
    miri_result=None,
) -> tuple[int, _FakeGh, str]:
    gh = _FakeGh()
    monkeypatch.setattr(ni, "gh_runner", lambda cwd: gh)
    monkeypatch.setattr(gates, "load_nightly_issue", lambda: ni)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc1234", ""))
    monkeypatch.setattr(gates, "weekly_memcheck", lambda *a: leg_result)
    miri_result = miri_result or gates.MiriLeg(0, [9, 0, 1], [], ["a: b -- miri: c"])
    monkeypatch.setattr(gates, "weekly_miri", lambda *a: miri_result)
    # The mutant round is test_mutants.py's; here it is a result.
    mutants_result = mutants_result or gates.MutantsLeg(0, [5, 1, 0, 2], [], None)
    monkeypatch.setattr(gates, "weekly_mutants", lambda *a: mutants_result)
    args = gates.parse(
        ["weekly", "--in-checkout", "--report", str(tmp_path), "--issue-title", "[t]"]
    )
    cfg = gates.read_config()
    rc = gates.weekly_run(args, cfg)
    return rc, gh, (tmp_path / "summary.log").read_text()


def test_a_failed_week_files_its_issue_with_the_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    error = "fb_x unittests src/lib.rs: 2 memcheck error(s)"
    leg = gates.WeeklyLeg(1, [3, 0, 0], [error], [])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg)
    assert rc == 1
    assert ["issue", "create"] == gh.calls[-1][:2] and "[t]" in gh.calls[-1]
    assert gh.bodies[-1].startswith("The weekly failed")
    assert error in gh.bodies[-1]
    assert "test.py weekly FAIL(rc=1)" in summary and "mode=weekly" in summary
    assert (
        "memcheck=3/0/0  memcheck-errors=1" in summary and "issue=opened#77" in summary
    )


def test_a_green_week_with_no_open_issue_files_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], ["a: b -- c"])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg)
    assert rc == 0
    assert not [
        c for c in gh.calls if c[:2] in (["issue", "create"], ["issue", "close"])
    ]
    assert "test.py weekly PASS" in summary and "unwrapped=1" in summary
    assert "miri=9/0/1  miri-findings=0  miri-unrun=1" in summary
    # Survivors are measured, not failed.
    assert "mutants=5/1/0/2" in summary


def test_a_mutant_round_that_could_not_run_fails_the_week(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], [])
    round_ = gates.MutantsLeg(1, [0, 0, 0, 0], [], None)
    rc, gh, summary = _week(monkeypatch, tmp_path, leg, round_)
    assert rc == 1
    assert "test.py weekly FAIL(rc=1)" in summary
    assert "mutants (rc=1)" in gh.bodies[-1]


def test_a_miri_finding_fails_the_week_and_is_named_in_its_issue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], [])
    finding = "fb_x unittests src/lib.rs: error: Undefined Behavior: reading"
    miri = gates.MiriLeg(1, [4, 1, 0], [finding], [])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg, miri_result=miri)
    assert rc == 1
    assert "test.py weekly FAIL(rc=1)" in summary and "miri-findings=1" in summary
    assert "miri (rc=1)" in gh.bodies[-1] and finding in gh.bodies[-1]


# --- the planted case is the weekly's alone ----------------------------------


def test_only_its_feature_builds_the_planted_case() -> None:
    manifest = tomllib.loads((_ROOT / "recipes" / "sys" / "Cargo.toml").read_text())
    (target,) = [t for t in manifest["test"] if t["name"] == gates.PLANTED_TEST]
    assert target["required-features"] == [gates.PLANTED_FEATURE]
    assert gates.PLANTED_FEATURE not in manifest["features"].get("default", [])
    assert (_ROOT / "recipes" / "sys" / "tests" / f"{gates.PLANTED_TEST}.rs").is_file()


def test_no_manifest_and_no_gate_but_the_weekly_turns_the_feature_on() -> None:
    # A dependent that turned it on would build the case into its tier 4.
    # The workspace's own manifests, from the members' list: a glob would
    # walk every target directory.
    members = tomllib.loads((_ROOT / "Cargo.toml").read_text())["workspace"]
    manifests = [_ROOT / m / "Cargo.toml" for m in members["members"]]
    users = [p for p in manifests if gates.PLANTED_FEATURE in p.read_text()]
    assert users == [_ROOT / "recipes" / "sys" / "Cargo.toml"]
    source = (_ROOT / "devtools" / "test.py").read_text()
    # One for each leg's self-check, memcheck's and Miri's.
    assert source.count('"--features"') == 2


def test_only_its_feature_builds_the_planted_ub_case() -> None:
    manifest = tomllib.loads((_ROOT / "core" / "host" / "Cargo.toml").read_text())
    (target,) = [t for t in manifest["test"] if t["name"] == gates.MIRI_PLANTED_TEST]
    assert target["required-features"] == [gates.MIRI_PLANTED_FEATURE]
    assert gates.MIRI_PLANTED_FEATURE not in manifest["features"].get("default", [])
    assert manifest["package"]["name"] == gates.MIRI_PLANTED_CRATE
    case = _ROOT / "core" / "host" / "tests" / f"{gates.MIRI_PLANTED_TEST}.rs"
    assert case.is_file()


def test_no_manifest_but_fb_cores_names_the_planted_ub_feature() -> None:
    members = tomllib.loads((_ROOT / "Cargo.toml").read_text())["workspace"]
    manifests = [_ROOT / m / "Cargo.toml" for m in members["members"]]
    users = [p for p in manifests if gates.MIRI_PLANTED_FEATURE in p.read_text()]
    assert users == [_ROOT / "core" / "host" / "Cargo.toml"]


# --- the systemd units ---------------------------------------------------------


def test_the_service_runs_the_weekly_in_the_container() -> None:
    text = (_UNITS / "free-breakfast-weekly@.service").read_text()
    start = [line for line in text.splitlines() if line.startswith("ExecStart=")]
    assert len(start) == 1
    assert "devtools/devcontainer.sh" in start[0] and "--combined shell -c" in start[0]
    assert "devtools/test.py weekly" in start[0]
    assert "Environment=FREE_BREAKFAST_ROOT=%f" in text
    assert not [ln for ln in text.splitlines() if "%I" in ln and not ln.startswith("#")]
    assert "Type=oneshot" in text


def test_the_timer_is_installable_and_weekly() -> None:
    text = (_UNITS / "free-breakfast-weekly@.timer").read_text()
    calendar = [ln for ln in text.splitlines() if ln.startswith("OnCalendar=")]
    assert calendar == ["OnCalendar=Sun *-*-* 06:00:00"]
    assert "WantedBy=timers.target" in text


@pytest.mark.skipif(
    shutil.which("systemd-analyze") is None or shutil.which("systemd-escape") is None,
    reason="no systemd-analyze/systemd-escape to verify the units with",
)
def test_the_units_verify(tmp_path: Path) -> None:
    instance = subprocess.run(
        ["systemd-escape", "--path", str(tmp_path / "main")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    paths = []
    for kind in ("service", "timer"):
        dst = tmp_path / f"free-breakfast-weekly@{instance}.{kind}"
        shutil.copy(_UNITS / f"free-breakfast-weekly@.{kind}", dst)
        paths.append(str(dst))
    proc = subprocess.run(
        ["systemd-analyze", "verify", "--man=no", *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    ours = [
        line for line in proc.stderr.splitlines() if "free-breakfast-weekly" in line
    ]
    assert proc.returncode == 0 and not ours, proc.stderr
