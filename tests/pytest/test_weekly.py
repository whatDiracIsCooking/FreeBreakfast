"""devtools/test.py weekly: its arguments and plan, the memcheck leg over a
stand-in cargo (the runner it sets, the self-check on the planted write,
the errors and the unwrapped cases it reports), the ASan leg over another
(its flags, both self-checks, its findings and the suppressions file), the
week's issue through a stand-in gh, the planted cases' gating, and the
systemd units. Nothing
here builds, needs a GPU, or files a real issue."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import ClassVar

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_UNITS = _ROOT / "devtools" / "systemd"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_weekly", _ROOT / "devtools" / "test.py")
_CFG = {"GPU_HIP_PRESETS": "hip"}
ni = _load("devtools_nightly_issue_for_weekly", _ROOT / "devtools" / "nightly_issue.py")


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_*.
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
    assert "left out: tier5_*, nothing else; each listed" in out
    assert "doc-tests (RUSTDOC_DOCTEST_BIN_PATH=/proc/self/exe, a process each)" in out
    assert "--features planted-ub --test planted_ub" in out
    assert "miri test, no card" in out
    assert "--features planted-asan --test planted_overflow / planted_leak" in out
    assert "RUSTFLAGS=-Zsanitizer=address -C target-feature=+fma" in out
    assert "ASAN_OPTIONS=protect_shadow_gap=0" in out
    assert "3. properties: cargo test, debug, no card, PROPTEST_CASES=100000" in out
    assert "fb-core-gpu --test budget_properties" in out


def test_the_weekly_files_under_a_title_of_its_own() -> None:
    assert gates.issue_title(gates.parse(["weekly"]), _CFG) == gates.WEEKLY_TITLE
    assert gates.WEEKLY_TITLE != ni.DEFAULT_TITLE
    assert gates.issue_title(gates.parse(["weekly", "--rev", "b"]), _CFG) is None
    assert gates.issue_title(gates.parse(["nightly"]), _CFG) == ni.DEFAULT_TITLE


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


def test_the_runner_bounds_the_launches_memcheck_holds_unsynchronized() -> None:
    # Unbounded, memcheck's records of a stream's unsynchronized launches
    # outgrew the card and it stopped tracking launches.
    env = gates.runner_env("/cs", "x86_64-unknown-linux-gnu")
    cmd = env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER"].split()
    at = cmd.index("--force-synchronization-limit")
    assert int(cmd[at + 1]) == gates.MEMCHECK_SYNC_LIMIT
    # 0 is no limit, 1 a blocking launch: a bound, not either end.
    assert 1 < gates.MEMCHECK_SYNC_LIMIT <= 4096


_PLANTED_OK = [
    "     Running tests/planted_oob.rs (/t/deps/planted_oob-0123abcd)",
    "========= Invalid __global__ write of size 8 bytes",
    "test planted_out_of_bounds_device_write ... ok",
    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured",
    "========= ERROR SUMMARY: 4 errors",
]
_FAIL = "test result: FAILED. 0 passed; 1 failed; 0 ignored"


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
            [*_PLANTED_OK[:3], _FAIL, _PLANTED_OK[4]],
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
    docbin = os.environ.get("RUSTDOC_DOCTEST_BIN_PATH")
    f.write(("RUNNER " if runner else "") + " ".join(args)
            + (f" DOCBIN={docbin}" if docbin else "") + "\\n")
runner = next((v for k, v in os.environ.items() if k.endswith("_RUNNER")), "")
wraps = "--error-exitcode=1" in runner and not os.environ.get("FAKE_RUNNER_IGNORED")
if "--no-run" in args:
    sys.exit(0)
if "--list" in args:
    if "--doc" in args and "fb-steps" in args:
        print("   Doc-tests fb_steps")
        print("steps/src/lib.rs - Config (line 9): test")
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
if os.environ.get("FAKE_HANG") and "--doc" not in args:
    # A case that never ends, with a child of its own in its group.
    import subprocess, time
    child = subprocess.Popen(["sleep", "60"])
    with open(os.environ["FAKE_HANG"], "w") as f:
        f.write(str(child.pid))
    print("     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)")
    print("test device::tests::quick ... ok")
    sys.stdout.write("test device::tests::hangs ... ")
    sys.stdout.flush()
    time.sleep(60)
if "--doc" in args:
    print("   Doc-tests fb_core_gpu")
    print("test core/gpu/src/lib.rs - Stream (line 3) ... ok")
    print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
    print("========= ERROR SUMMARY: 0 errors")
    sys.exit(0)
internal = int(os.environ.get("FAKE_MEMCHECK_INTERNAL", "0"))
print("     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)")
sys.stdout.write("test device::tests::copies ... ")
for _ in range(internal):
    print("========= Internal Sanitizer Error: The Sanitizer encountered an error"
          " while launching scal_kernel and didn't track the launch. Errors might"
          " go undetected. (Unable to allocate enough memory to perform the"
          " requested operation)")
    print("========= ")
print("ok")
print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
print(f"========= ERROR SUMMARY: {errors + internal} errors")
sys.exit(1 if errors + internal else 0)
"""


class _HeldCard:
    taken: ClassVar[list[str]] = []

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


def test_the_leg_wraps_the_tier4_binaries_after_the_self_check(
    leg: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    got = gates.weekly_memcheck("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 0 and got.errors == [] and got.counts == (2, 0, 0)
    assert _HeldCard.taken[-1] == "cuda"
    calls = leg.read_text().splitlines()
    wrapped = [c for c in calls if c.startswith("RUNNER")]
    # The planted case first, then the test binaries, then the doc-tests,
    # all under the runner, the crate left out in none of them.
    assert "--features planted-oob --test planted_oob" in wrapped[0]
    assert wrapped[1].startswith("RUNNER test --locked -j 4 --no-fail-fast")
    assert "-p fb-core-gpu --lib --bins --tests" in wrapped[1]
    assert "--include-ignored --skip tier5_" in wrapped[1]
    assert wrapped[2].startswith("RUNNER test --locked -j 4 --no-fail-fast")
    assert "-p fb-core-gpu --doc" in wrapped[2]
    assert not any("fb-steps" in c for c in wrapped)
    assert len(wrapped) == 3
    # Each doc-test its own process: rustdoc leaves the path unset for a
    # runner, and the merged binary then runs them all in one.
    assert wrapped[2].endswith("DOCBIN=/proc/self/exe")
    assert not any("DOCBIN" in c for c in wrapped[:2])
    out = capsys.readouterr().out
    assert "self-check: the planted write failed the run" in out
    # Every tier-4 case not wrapped, with its reason: a crate left out
    # lists its doc-tests too.
    assert "memcheck did not wrap 3 case(s):" in out
    assert "doc-test: rustdoc runs it without" not in out
    assert (
        "unwrapped doc-tests fb_steps: steps/src/lib.rs - Config (line 9)"
        " -- too slow" in out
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


def test_lost_coverage_fails_the_leg_apart_from_memory_errors(
    leg: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A binary that prints one Internal Sanitizer Error and no memory error:
    # the sanitizer's ERROR SUMMARY counts it, the leg reports it as lost
    # coverage and fails, and names no memory error.
    monkeypatch.setenv("FAKE_MEMCHECK_INTERNAL", "1")
    got = gates.weekly_memcheck("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 1
    assert got.errors == []
    assert got.lost == [
        "fb_core_gpu unittests src/lib.rs: 1 launch(es) memcheck did not track"
        " (Internal Sanitizer Error): its coverage is lost"
    ]
    err = capsys.readouterr().err
    assert "memcheck FAILED: lost coverage: fb_core_gpu unittests src/lib.rs" in err


def test_memory_errors_and_lost_coverage_are_counted_apart() -> None:
    running = "     Running tests/device/main.rs (/t/deps/device-0123abcd)"
    internal = (
        "========= Internal Sanitizer Error: The Sanitizer encountered an error"
        " while launching k and didn't track the launch."
    )
    lines = [
        running,
        # The first one lands after a case's name, mid-line.
        f"test zvectors_device::stretched_water ... {internal}",
        "=========",
        internal,
        "========= Invalid __global__ write of size 8 bytes",
        "========= ERROR SUMMARY: 5 errors",
        "     Running tests/host/main.rs (/t/deps/host-0123abcd)",
        "========= ERROR SUMMARY: 0 errors",
        "     Running tests/ci.rs (/t/deps/ci-0123abcd)",
        internal,
        "========= ERROR SUMMARY: 1 error",
    ]
    errors, lost = gates.memcheck_findings(lines)
    assert errors == ["device tests/device/main.rs: 3 memcheck error(s)"]
    assert lost == [
        "device tests/device/main.rs: 2 launch(es) memcheck did not track"
        " (Internal Sanitizer Error): its coverage is lost",
        "ci tests/ci.rs: 1 launch(es) memcheck did not track"
        " (Internal Sanitizer Error): its coverage is lost",
    ]
    assert gates.memcheck_errors(lines) == errors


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
    f.write(" ".join(args) + " MIRIFLAGS=" + os.environ.get("MIRIFLAGS", "")
            + " FB_RUST_DOC_ONLY=" + os.environ.get("FB_RUST_DOC_ONLY", "") + "\\n")
miri = len(args) > 1 and args[0].startswith("+") and args[1] == "miri"
if miri and "--version" in args:
    sys.exit(0 if not os.environ.get("FAKE_NO_MIRI") else 1)
gpu = "fb-core-gpu" in args
if gpu and "--list" in args:
    if "--doc" in args:
        print("   Doc-tests fb_core_gpu")
        print("core/gpu/src/budget.rs - budget (line 9): test")
    else:
        print("     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)")
        print("budget::tests::a: test")
        print("budget::tests::p: test")
        print("budget::tests::on_a_card: test")
        print("device::tests::d: test")
        print("     Running tests/budget_properties.rs (/t/deps/budget_properties-0a)")
        print("a_plan_keeps_its_counters_and_its_caps: test")
        print("     Running tests/flow_device.rs (/t/deps/flow_device-0b)")
        print("fans_out: test")
    sys.exit(0)
if gpu:
    if "--lib" in args:
        print("     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)")
        # Miri's warning between a case's name and its outcome.
        print("test budget::tests::a ... warning: files in `/proc` can bypass")
        print("ok")
        print("test budget::tests::p - should panic ... ok")
        print("test budget::tests::on_a_card ... ignored, tier 4: needs a GPU")
        print("test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured")
    else:
        print("     Running tests/budget_properties.rs (/t/deps/budget_properties-0a)")
        print("test a_plan_keeps_its_counters_and_its_caps ... ok")
        print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
    sys.exit(0)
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
    # fb-core's root holds unsafe, fb-doc-check's forbids it.
    core = tmp_path / "core.rs"
    core.write_text("//! The core.\n\npub mod log;\n")
    doc = tmp_path / "doc.rs"
    doc.write_text("//! The checks.\n\n#![forbid(unsafe_code)]\n")
    roots = {"fb-core": [core], "fb-doc-check": [doc]}
    monkeypatch.setattr(gates, "crate_roots", lambda: roots)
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
    assert got.rc == 0 and got.findings == [] and got.counts == (4, 0, 2)
    calls = [c for c in miri.read_text().splitlines() if " miri test " in f" {c}"]
    runs = [c for c in calls if "--list" not in c]
    # The planted case first, then the crates Miri runs, each interpreted.
    assert "--features planted-ub --test planted_ub" in runs[0]
    assert runs[1].startswith("+nightly-2000-01-01 miri test --locked -j 4")
    assert "-p fb-core " in runs[1] and "fb-doc-check" not in runs[1]
    assert "--lib --bins --tests" in runs[1]
    assert f"MIRIFLAGS={gates.MIRI_FLAGS}" in runs[1]
    assert runs[1].endswith("FB_RUST_DOC_ONLY=")
    assert len(runs) == 2 + sum(len(s) for s in gates.MIRI_LINKED.values())
    out = capsys.readouterr().out
    assert "self-check: the planted read failed the run" in out
    # Every case Miri did not run, with its reason.
    assert "miri did not run 7 case(s):" in out
    assert (
        "not run fb_core unittests src/lib.rs: log::tests::spawns"
        " -- miri: re-runs its own binary" in out
    )
    assert "not run doc-tests fb_core: core/host/src/lib.rs - pack (line 3)" in out
    assert (
        f"not run rules tests/rules.rs: rules_hold -- {gates.MIRI_FORBIDS_WHY}" in out
    )


def test_the_miri_leg_runs_the_budgets_host_only_cases_linking_nothing(
    miri: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    got = gates.weekly_miri("weekly", "4", tmp_path / "w.log")
    assert got.rc == 0
    calls = miri.read_text().splitlines()
    gpu = [c for c in calls if "-p fb-core-gpu" in c]
    # Its budget's unit cases and its property file, then its listings,
    # each built linking nothing.
    assert "miri test --locked -j 4 -p fb-core-gpu --lib -- budget::" in gpu[0]
    assert "-p fb-core-gpu --test budget_properties" in gpu[1]
    assert all(c.endswith("FB_RUST_DOC_ONLY=1") for c in gpu), gpu
    out = capsys.readouterr().out
    why = gates.MIRI_LINKED_WHY
    # The cases its selections did not reach, the ignored one with its own
    # reason, and none the run reported, a warning between name and outcome
    # or a should-panic mark included.
    assert f"not run fb_core_gpu unittests src/lib.rs: device::tests::d -- {why}" in out
    assert f"not run flow_device tests/flow_device.rs: fans_out -- {why}" in out
    assert (
        "not run fb_core_gpu unittests src/lib.rs: budget::tests::on_a_card"
        " -- tier 4: needs a GPU" in out
    )
    assert "not run doc-tests fb_core_gpu: core/gpu/src/budget.rs - budget" in out
    assert "budget::tests::a --" not in out
    assert "budget::tests::p --" not in out
    assert "a_plan_keeps_its_counters_and_its_caps --" not in out


def test_each_crate_the_miri_leg_runs_where_it_links_is_a_member_that_links() -> None:
    # A crate that stopped linking belongs with the link-free ones, and a
    # renamed member would leave a stale entry the leg cannot build.
    members = tomllib.loads((_ROOT / "Cargo.toml").read_text())["workspace"]["members"]
    manifests = {
        (m := tomllib.loads((_ROOT / d / "Cargo.toml").read_text()))["package"][
            "name"
        ]: m
        for d in members
    }
    for crate in gates.MIRI_LINKED:
        assert "wwr-sys" in manifests[crate].get("dependencies", {}), crate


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


@pytest.mark.parametrize(
    ("roots", "forbids"),
    [
        (["//! A crate.\n#![forbid(unsafe_code)]\n"], True),
        (["#![warn(missing_docs)]\n#![forbid(missing_docs, unsafe_code)]\n"], True),
        # A library that forbids it beside a binary that does not.
        (["#![forbid(unsafe_code)]\n", "fn main() {}\n"], False),
        (["#![deny(unsafe_code)]\n"], False),
        (["// #![forbid(unsafe_code)]\n"], False),
        (["//! Every crate root has `#![forbid(unsafe_code)]`.\n"], False),
        (["#![forbid(unsafe_op_in_unsafe_fn)]\n"], False),
        ([], False),
    ],
)
def test_a_crate_forbids_unsafe_only_when_every_root_does(
    tmp_path: Path, roots: list[str], forbids: bool
) -> None:
    paths = []
    for i, text in enumerate(roots):
        paths.append(tmp_path / f"root{i}.rs")
        paths[-1].write_text(text)
    assert gates.forbids_unsafe(paths) is forbids


def test_miri_runs_each_link_free_crate_whose_roots_may_hold_unsafe(
    tmp_path: Path,
) -> None:
    (tmp_path / "free.rs").write_text("#![forbid(unsafe_code)]\n")
    (tmp_path / "held.rs").write_text("pub mod log;\n")
    roots = {
        "fb-free": [tmp_path / "free.rs"],
        "fb-held": [tmp_path / "held.rs"],
        "fb-mixed": [tmp_path / "free.rs", tmp_path / "held.rs"],
    }
    # A crate the metadata did not report is run, never dropped unread.
    crates = ["fb-free", "fb-held", "fb-mixed", "fb-unknown"]
    assert gates.miri_crates(crates, roots) == ["fb-held", "fb-mixed", "fb-unknown"]


def test_a_crates_roots_are_its_library_and_binary_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meta = {
        "workspace_members": ["a 0.1.0", "t 0.1.0"],
        "packages": [
            {
                "id": "a 0.1.0",
                "name": "fb-a",
                "targets": [
                    {"kind": ["lib"], "src_path": "/w/a/src/lib.rs"},
                    {"kind": ["bin"], "src_path": "/w/a/src/main.rs"},
                    {"kind": ["test"], "src_path": "/w/a/tests/t.rs"},
                    {"kind": ["custom-build"], "src_path": "/w/a/build.rs"},
                    {"kind": ["bench"], "src_path": "/w/a/benches/b.rs"},
                ],
            },
            {
                "id": "t 0.1.0",
                "name": "fb-t",
                "targets": [{"kind": ["bin"], "src_path": "/w/t/src/main.rs"}],
            },
            {"id": "dep 1.0.0", "name": "dep", "targets": []},
        ],
    }
    seen: list[tuple[str, ...]] = []

    def query(*args: str) -> str:
        seen.append(args)
        return json.dumps(meta)

    monkeypatch.setattr(gates, "cargo_query", query)
    assert gates.crate_roots() == {
        "fb-a": [Path("/w/a/src/lib.rs"), Path("/w/a/src/main.rs")],
        "fb-t": [Path("/w/t/src/main.rs")],
    }
    assert seen == [("metadata", "--format-version", "1", "--no-deps")]


def test_the_miri_leg_runs_the_crates_that_hold_the_trees_unsafe() -> None:
    # Held to the workspace, read without cargo: the self-check's crate and
    # each crate that links whose cases the leg runs hold unsafe at a root, so
    # the leg runs them; a crate listed for unsafe in docs/programming_model.md
    # that stopped holding it would leave these entries checking nothing.
    members = tomllib.loads((_ROOT / "Cargo.toml").read_text())["workspace"]["members"]
    roots = {}
    for d in members:
        manifest = tomllib.loads((_ROOT / d / "Cargo.toml").read_text())
        src = _ROOT / d / "src"
        roots[manifest["package"]["name"]] = [
            p for p in (src / "lib.rs", src / "main.rs") if p.exists()
        ]
    for crate in [gates.MIRI_PLANTED_CRATE, *gates.MIRI_LINKED]:
        assert not gates.forbids_unsafe(roots[crate]), crate
    assert gates.miri_crates([gates.MIRI_PLANTED_CRATE], roots) == [
        gates.MIRI_PLANTED_CRATE
    ]


# --- the property leg over a stand-in cargo ---------------------------------

_FAKE_PROPS_CARGO = """
import os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_CARGO_LOG"], "a") as f:
    f.write(" ".join(args) + " PROPTEST_CASES=" + os.environ.get("PROPTEST_CASES", "")
            + " FB_RUST_BUILD_DIR=" + os.environ.get("FB_RUST_BUILD_DIR", "") + "\\n")
test = args[args.index("--test") + 1]
print(f"     Running tests/{test}.rs (/t/deps/{test}-0123abcd)")
if os.environ.get("FAKE_PROPERTY_FAILS") == test:
    print("test a_property ... FAILED")
    print("test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured")
    sys.exit(101)
print("test a_property ... ok")
print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
sys.exit(0)
"""


@pytest.fixture
def props(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The property leg's world: a stand-in cargo first on PATH and the
    library's build stubbed. Returns cargo's argument log."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_FAKE_PROPS_CARGO}")
    cargo.chmod(0o755)
    calls = tmp_path / "cargo-calls.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CARGO_LOG", str(calls))
    monkeypatch.delenv("PROPTEST_CASES", raising=False)
    built: list[str] = []
    monkeypatch.setattr(gates, "build_library", lambda _t, b, *a: built.append(b) or 0)
    monkeypatch.setattr(gates, "Card", None)
    return calls


def test_the_weekly_runs_every_property_file_at_the_large_count(
    props: Path, tmp_path: Path
) -> None:
    got = gates.weekly_props("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 0 and got.failed == []
    calls = props.read_text().splitlines()
    # One cargo test a crate, every property file of it, at 100000 cases.
    assert gates.PROPERTY_CASES == "100000"
    assert len(calls) == len(gates.PROPERTY_TESTS)
    for call, (crate, tests) in zip(calls, gates.PROPERTY_TESTS.items(), strict=True):
        assert call.startswith(f"test --locked -j 4 --no-fail-fast -p {crate} ")
        assert all(f"--test {t}" in call for t in tests)
        assert " PROPTEST_CASES=100000 " in call
        # fb-core-gpu links: the preset's library, which the leg builds.
        assert call.endswith(f"FB_RUST_BUILD_DIR={gates.REPO_ROOT / 'build-cuda'}")
        assert "--release" not in call
    assert got.counts == (len(gates.PROPERTY_TESTS), 0, 0)


def test_a_failing_property_fails_the_leg_and_is_named(
    props: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_PROPERTY_FAILS", "budget_properties")
    got = gates.weekly_props("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 101
    assert got.failed == ["budget_properties tests/budget_properties.rs: a_property"]
    # The other crate's properties still ran.
    assert len(props.read_text().splitlines()) == len(gates.PROPERTY_TESTS)


def _tracked_rust() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.rs"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [_ROOT / p for p in out.split()]


def test_the_leg_names_every_file_on_the_runner() -> None:
    runner = _ROOT / "core" / "host" / "tests" / "common" / "property.rs"
    on_it = {
        (
            tomllib.loads((p.parents[1] / "Cargo.toml").read_text())["package"]["name"],
            p.stem,
        )
        for p in _tracked_rust()
        if p != runner and '/property.rs"]' in p.read_text(errors="replace")
    }
    named = {(c, t) for c, tests in gates.PROPERTY_TESTS.items() for t in tests}
    assert on_it == named


def test_no_proptest_draws_from_a_random_seed() -> None:
    # Every proptest goes through the runner, which fixes the seed: no
    # `proptest!` block, whose runner draws a fresh one each run.
    runner = _ROOT / "core" / "host" / "tests" / "common" / "property.rs"
    users = [
        p
        for p in _tracked_rust()
        if "proptest" in p.read_text(errors="replace") and p != runner
    ]
    assert users
    for p in users:
        text = p.read_text(errors="replace")
        assert "proptest! {" not in text and "proptest!{" not in text, p
        assert '/property.rs"]' in text, f"{p} does not run on the runner"


# --- the ASan leg over a stand-in cargo -------------------------------------

_FAKE_ASAN_CARGO = """
import os, sys
args = sys.argv[1:]
flags = os.environ.get("RUSTFLAGS", "")
with open(os.environ["FAKE_CARGO_LOG"], "a") as f:
    f.write(" ".join(args) + " RUSTFLAGS=" + flags
            + " ASAN_OPTIONS=" + os.environ.get("ASAN_OPTIONS", "")
            + " LSAN_OPTIONS=" + os.environ.get("LSAN_OPTIONS", "") + "\\n")
sanitized = "-Zsanitizer=address" in flags and not os.environ.get("FAKE_PLAIN")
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
if "planted_overflow" in args:
    print("     Running tests/planted_overflow.rs (/t/deps/planted_overflow-01)")
    if sanitized:
        print("==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x1")
        print("SUMMARY: AddressSanitizer: heap-buffer-overflow ptr.rs:1 in read")
        sys.exit(1)
    print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
    sys.exit(0)
if "planted_leak" in args:
    print("     Running tests/planted_leak.rs (/t/deps/planted_leak-01)")
    print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
    if sanitized and not os.environ.get("FAKE_NO_LEAKS"):
        print("==1==ERROR: LeakSanitizer: detected memory leaks")
        print("SUMMARY: AddressSanitizer: 4242 byte(s) leaked in 1 allocation(s).")
        sys.exit(1)
    sys.exit(0)
print("     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)")
print("test device::tests::copies ... ok")
print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured")
if os.environ.get("FAKE_ASAN_LEAK"):
    print("SUMMARY: AddressSanitizer: 64 byte(s) leaked in 1 allocation(s).")
    sys.exit(101)
sys.exit(0)
"""


# The build_library calls the ASan leg made, each its arguments.
_BUILT: list[tuple] = []


@pytest.fixture
def asan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The ASan leg's world: a stand-in cargo first on PATH, the card,
    probe, build and graph stubbed. Returns cargo's argument log."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_FAKE_ASAN_CARGO}")
    cargo.chmod(0o755)
    calls = tmp_path / "cargo-calls.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CARGO_LOG", str(calls))
    monkeypatch.setenv("FB_RUST_NIGHTLY", "nightly-2000-01-01")
    monkeypatch.delenv("RUSTFLAGS", raising=False)
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "host_triple", lambda: "x86_64-unknown-linux-gnu")
    _BUILT.clear()
    monkeypatch.setattr(gates, "build_library", lambda *a: _BUILT.append(a) or 0)
    monkeypatch.setattr(gates, "tier4_crates", lambda _f: ["fb-core-gpu", "fb-steps"])
    monkeypatch.setattr(gates, "Card", _HeldCard)
    monkeypatch.setattr(gates, "asan_device_probe", lambda: (1, "1 device(s)"))
    monkeypatch.setattr(gates, "ASAN_LEFT_OUT", {"fb-steps": "too slow"})
    monkeypatch.setattr(gates, "ASAN_SKIPS", {})
    return calls


def test_the_asan_leg_runs_the_tier4_binaries_after_both_self_checks(
    asan: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    got = gates.weekly_asan("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 0 and got.findings == [] and got.counts == (1, 0, 0)
    assert _HeldCard.taken[-1] == "cuda"
    # The sanitized CMake build, not the gates'.
    assert _BUILT[-1][-1] == gates.ASAN_PRESET == "cuda-asan"
    runs = [c for c in asan.read_text().splitlines() if "--no-run" not in c]
    runs = [c for c in runs if "--list" not in c]
    # The planted cases first, each alone, then the subset.
    assert "--features planted-asan --test planted_overflow" in runs[0]
    assert "--features planted-asan --test planted_leak" in runs[1]
    main = runs[2]
    assert main.startswith(
        "+nightly-2000-01-01 test --locked --target x86_64-unknown-linux-gnu -j 4"
    )
    assert "-p fb-core-gpu" in main and "fb-steps" not in main.split("RUSTFLAGS")[0]
    assert "--include-ignored --skip tier5_" in main
    # A RUSTFLAGS replaces .cargo/config.toml's: +fma is carried beside it.
    assert "RUSTFLAGS=-Zsanitizer=address -C target-feature=+fma" in main
    assert "ASAN_OPTIONS=protect_shadow_gap=0:detect_leaks=1" in main
    assert f"suppressions={gates.LSAN_SUPPRESSIONS}" in main
    assert len(runs) == 3
    out = capsys.readouterr().out
    assert "self-check: the planted overflow and leak failed" in out
    assert "asan did not run 3 case(s):" in out
    assert "not run doc-tests fb_core_gpu: core/gpu/src/lib.rs - Stream" in out
    assert "not run fb_core_gpu unittests src/lib.rs: flow::tests::tier5_two" in out
    assert "not run examples tests/examples.rs: examples_run -- too slow" in out


def test_a_leak_fails_the_asan_leg_and_is_named(
    asan: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_ASAN_LEAK", "1")
    got = gates.weekly_asan("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 101
    assert got.findings == [
        "fb_core_gpu unittests src/lib.rs: 64 byte(s) leaked in 1 allocation(s)."
    ]


@pytest.mark.parametrize(
    ("switch", "why"),
    [
        ("FAKE_PLAIN", "planted_overflow: passed: the build is not instrumented"),
        ("FAKE_NO_LEAKS", "planted_leak: passed"),
    ],
)
def test_a_build_that_checks_nothing_refuses_the_asan_leg(
    asan: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    switch: str,
    why: str,
) -> None:
    monkeypatch.setenv(switch, "1")
    got = gates.weekly_asan("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 1
    assert why in capsys.readouterr().err
    # The crates never ran: a leg that cannot fail is no evidence.
    runs = [c for c in asan.read_text().splitlines() if "--no-run" not in c]
    assert not [c for c in runs if "-p fb-core-gpu" in c and "--list" not in c]


def test_the_asan_leg_refuses_hip(asan: Path, tmp_path: Path) -> None:
    assert gates.weekly_asan("weekly", _CFG, "hip", "4", tmp_path / "w.log").rc == 2


def test_asan_findings_names_each_binary_with_its_summary() -> None:
    lines = [
        "     Running unittests src/lib.rs (/t/deps/fb_core_gpu-0123abcd)",
        "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured",
        "SUMMARY: AddressSanitizer: 392 byte(s) leaked in 3 allocation(s).",
        "     Running tests/planted_overflow.rs (/t/deps/planted_overflow-01)",
        "SUMMARY: AddressSanitizer: heap-buffer-overflow ptr.rs:1 in read ",
    ]
    assert gates.asan_findings(lines) == [
        "fb_core_gpu unittests src/lib.rs: 392 byte(s) leaked in 3 allocation(s).",
        "planted_overflow tests/planted_overflow.rs: heap-buffer-overflow ptr.rs:1"
        " in read",
    ]


_LEAK_OK = [
    "     Running tests/planted_leak.rs (/t/deps/planted_leak-01)",
    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured",
    "SUMMARY: AddressSanitizer: 4242 byte(s) leaked in 1 allocation(s).",
]


@pytest.mark.parametrize(
    ("test", "rc", "lines", "why"),
    [
        ("planted_leak", 1, _LEAK_OK, None),
        ("planted_leak", 0, _LEAK_OK, "reported but the run exited 0"),
        ("planted_leak", 0, _LEAK_OK[:2], "LSan is off"),
        # A suppression that swallowed the planted leak.
        ("planted_leak", 1, _LEAK_OK[:2], "without reporting"),
        (
            "planted_leak",
            1,
            [_LEAK_OK[0], "test result: FAILED. 0 passed; 1 failed", _LEAK_OK[2]],
            "its failure is not LSan's",
        ),
        (
            "planted_overflow",
            1,
            ["SUMMARY: AddressSanitizer: heap-buffer-overflow x.rs:1 in f"],
            None,
        ),
        ("planted_overflow", 101, ["thread panicked"], "without reporting"),
    ],
)
def test_each_asan_self_check_needs_its_own_report(
    test: str, rc: int, lines: list[str], why: str | None
) -> None:
    got = gates.asan_planted_verdict(test, rc, lines)
    assert got == why if why is None else why in got


def test_every_suppression_names_its_owner_and_why() -> None:
    entries = gates.lsan_suppressions()
    for owner, why in entries:
        # A library (lib<name>.so), or a case of the tree leaking on purpose.
        library = owner.startswith("lib") and ".so" in owner
        assert library or "on purpose" in why or "by design" in why, (owner, why)
    # The planted leak is never suppressed: its self-check would refuse.
    assert not [o for o, _ in entries if "planted" in o]


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("leak:libcuda.so\n", "no comment saying why"),
        ("# why\nleak:*\n", "is not leak:lib"),
        ("# why\nleak:fb_core::*\n", "is not leak:lib"),
        ("# why\ninterceptor_via_lib:libcuda.so\n", "is not leak:lib"),
        # A blank line ends a reason: it does not carry to the next entry.
        ("# why\n\nleak:libcuda.so\n", "no comment saying why"),
    ],
)
def test_a_suppression_without_an_owner_or_a_reason_is_refused(
    tmp_path: Path, text: str, why: str
) -> None:
    path = tmp_path / "lsan.supp"
    path.write_text(text)
    with pytest.raises(ValueError, match=why):
        gates.lsan_suppressions(path)


def test_a_library_suppression_with_its_reason_is_read(tmp_path: Path) -> None:
    path = tmp_path / "lsan.supp"
    path.write_text("# The driver's init.\n# Never freed.\nleak:libcuda.so.1\n")
    assert gates.lsan_suppressions(path) == [
        ("libcuda.so.1", "The driver's init. Never freed.")
    ]


def test_only_its_feature_builds_the_planted_asan_cases() -> None:
    manifest = tomllib.loads((_ROOT / "recipes" / "gpu" / "Cargo.toml").read_text())
    assert manifest["package"]["name"] == gates.ASAN_PLANTED_CRATE
    for name in gates.ASAN_PLANTED:
        (target,) = [t for t in manifest["test"] if t["name"] == name]
        assert target["required-features"] == [gates.ASAN_PLANTED_FEATURE]
        assert (_ROOT / "recipes" / "gpu" / "tests" / f"{name}.rs").is_file()
    assert gates.ASAN_PLANTED_FEATURE not in manifest["features"].get("default", [])
    members = tomllib.loads((_ROOT / "Cargo.toml").read_text())["workspace"]
    manifests = [_ROOT / m / "Cargo.toml" for m in members["members"]]
    users = [p for p in manifests if gates.ASAN_PLANTED_FEATURE in p.read_text()]
    assert users == [_ROOT / "recipes" / "gpu" / "Cargo.toml"]


def test_the_asan_preset_is_the_cuda_one_with_the_sanitizer_alone() -> None:
    import json

    presets = json.loads((_ROOT / "CMakePresets.json").read_text())
    (preset,) = [
        p for p in presets["configurePresets"] if p["name"] == gates.ASAN_PRESET
    ]
    assert preset["inherits"] == "cuda"
    assert preset["binaryDir"] == "${sourceDir}/build-cuda-asan"
    # No WWR_* here: CMakeLists.txt mirrors FREE_BREAKFAST_ASAN onto wwr's.
    assert preset["cacheVariables"] == {"FREE_BREAKFAST_ASAN": "ON"}
    assert gates.ASAN_BUILD.name == "build-cuda-asan"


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
    asan_result=None,
    props_result=None,
    legs: dict | None = None,
) -> tuple[int, _FakeGh, str]:
    gh = _FakeGh()
    monkeypatch.setattr(ni, "gh_runner", lambda cwd: gh)
    monkeypatch.setattr(gates, "load_nightly_issue", lambda: ni)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc1234", ""))
    monkeypatch.setattr(gates, "weekly_memcheck", lambda *a: leg_result)
    asan_result = asan_result or gates.AsanLeg(0, [7, 0, 0], [], ["a: b -- c"])
    monkeypatch.setattr(gates, "weekly_asan", lambda *a: asan_result)
    props_result = props_result or gates.PropsLeg(0, [6, 0, 0], [])
    monkeypatch.setattr(gates, "weekly_props", lambda *a: props_result)
    miri_result = miri_result or gates.MiriLeg(0, [9, 0, 1], [], ["a: b -- miri: c"])
    monkeypatch.setattr(gates, "weekly_miri", lambda *a: miri_result)
    # The mutant round is test_mutants.py's; here it is a result.
    mutants_result = mutants_result or gates.MutantsLeg(0, [5, 1, 0, 2], [], None)
    monkeypatch.setattr(gates, "weekly_mutants", lambda *a: mutants_result)
    # A leg a test runs for real rather than as a result.
    for name, fn in (legs or {}).items():
        monkeypatch.setattr(gates, name, fn)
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
    leg = gates.WeeklyLeg(1, [3, 0, 0], [error], [], [])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg)
    assert rc == 1
    assert gh.calls[-1][:2] == ["issue", "create"] and "[t]" in gh.calls[-1]
    assert gh.bodies[-1].startswith("The weekly failed")
    assert error in gh.bodies[-1]
    assert "test.py weekly FAIL(rc=1)" in summary and "mode=weekly" in summary
    assert (
        "memcheck=3/0/0  memcheck-errors=1" in summary and "issue=opened#77" in summary
    )


def test_a_week_that_lost_memcheck_coverage_fails_and_names_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lost = (
        "device tests/device/main.rs: 9 launch(es) memcheck did not track"
        " (Internal Sanitizer Error): its coverage is lost"
    )
    leg = gates.WeeklyLeg(1, [3, 0, 0], [], [], [lost])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg)
    assert rc == 1
    assert lost in gh.bodies[-1]
    assert "memcheck-errors=0  memcheck-lost=1" in summary


def test_a_green_week_with_no_open_issue_files_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], ["a: b -- c"], [])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg)
    assert rc == 0
    assert not [
        c for c in gh.calls if c[:2] in (["issue", "create"], ["issue", "close"])
    ]
    assert "test.py weekly PASS" in summary and "unwrapped=1" in summary
    assert "miri=9/0/1  miri-findings=0  miri-unrun=1" in summary
    assert "asan=7/0/0  asan-findings=0  asan-unrun=1" in summary
    assert "props=6/0/0" in summary
    # Survivors are measured, not failed.
    assert "mutants=5/1/0/2" in summary


def test_a_mutant_round_that_could_not_run_fails_the_week(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], [], [])
    round_ = gates.MutantsLeg(1, [0, 0, 0, 0], [], None)
    rc, gh, summary = _week(monkeypatch, tmp_path, leg, round_)
    assert rc == 1
    assert "test.py weekly FAIL(rc=1)" in summary
    assert "mutants (rc=1)" in gh.bodies[-1]


def test_a_miri_finding_fails_the_week_and_is_named_in_its_issue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], [], [])
    finding = "fb_x unittests src/lib.rs: error: Undefined Behavior: reading"
    miri = gates.MiriLeg(1, [4, 1, 0], [finding], [])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg, miri_result=miri)
    assert rc == 1
    assert "test.py weekly FAIL(rc=1)" in summary and "miri-findings=1" in summary
    assert "miri (rc=1)" in gh.bodies[-1] and finding in gh.bodies[-1]


def test_an_asan_finding_fails_the_week_and_is_named_in_its_issue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], [], [])
    finding = "fb_x unittests src/lib.rs: 64 byte(s) leaked in 1 allocation(s)."
    asan_leg = gates.AsanLeg(101, [4, 0, 0], [finding], [])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg, asan_result=asan_leg)
    assert rc == 101
    assert "test.py weekly FAIL(rc=101)" in summary and "asan-findings=1" in summary
    assert "asan (rc=101)" in gh.bodies[-1] and finding in gh.bodies[-1]


def test_a_failing_property_fails_the_week_and_is_named_in_its_issue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], [], [])
    failed = "pack_properties tests/pack_properties.rs: a_packing_keeps_apart"
    props_leg = gates.PropsLeg(101, [5, 1, 0], [failed])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg, props_result=props_leg)
    assert rc == 101
    assert "test.py weekly FAIL(rc=101)" in summary and "props=5/1/0" in summary
    assert "properties (rc=101)" in gh.bodies[-1] and failed in gh.bodies[-1]


# --- the planted case is the weekly's alone ----------------------------------


def test_only_its_feature_builds_the_planted_case() -> None:
    manifest = tomllib.loads((_ROOT / "recipes" / "gpu" / "Cargo.toml").read_text())
    (target,) = [t for t in manifest["test"] if t["name"] == gates.PLANTED_TEST]
    assert target["required-features"] == [gates.PLANTED_FEATURE]
    assert gates.PLANTED_FEATURE not in manifest["features"].get("default", [])
    assert (_ROOT / "recipes" / "gpu" / "tests" / f"{gates.PLANTED_TEST}.rs").is_file()


def test_no_manifest_and_no_gate_but_the_weekly_turns_the_feature_on() -> None:
    # A dependent that turned it on would build the case into its tier 4.
    # The workspace's own manifests, from the members' list: a glob would
    # walk every target directory.
    members = tomllib.loads((_ROOT / "Cargo.toml").read_text())["workspace"]
    manifests = [_ROOT / m / "Cargo.toml" for m in members["members"]]
    users = [p for p in manifests if gates.PLANTED_FEATURE in p.read_text()]
    assert users == [_ROOT / "recipes" / "gpu" / "Cargo.toml"]
    source = "".join(p.read_text() for p in (_ROOT / "devtools/testpy").glob("*.py"))
    # One for each leg's self-check, memcheck's, ASan's and Miri's.
    assert source.count('"--features"') == 3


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


# --- each leg under its deadline ---------------------------------------


@pytest.mark.parametrize(
    ("text", "named"),
    [
        (
            "     Running unittests src/lib.rs (/t/deps/fb_core-0123abcd)\n"
            "test a::done ... ok\ntest a::stuck ... ",
            "fb_core unittests src/lib.rs: a::stuck",
        ),
        # Miri: a warning between the name and its outcome.
        (
            "     Running tests/p.rs (/t/deps/p-0123abcd)\n"
            "test a::warned ... warning: x\nmore\nok\ntest a::next ... warning: y\n",
            "p tests/p.rs: a::next",
        ),
        (
            "     Running tests/p.rs (/t/deps/p-0123abcd)\nrunning 4 tests\n",
            "p tests/p.rs (no case named: more than one test thread)",
        ),
        (
            "     Running tests/p.rs (/t/deps/p-0123abcd)\ntest a ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored\n   Compiling fb-io v0\n",
            "`cargo test`, its last line: Compiling fb-io v0",
        ),
        # A merged doc-test binary's standalone block, after its first
        # result line.
        (
            "   Doc-tests fb_core_gpu\nrunning 2 tests\n"
            "test src/a.rs - a (line 3) ... ok\n"
            "test result: ok. 2 passed; 0 failed; 0 ignored\nrunning 1 test\n"
            "test src/b.rs - b (line 9) ... ",
            "doc-tests fb_core_gpu: src/b.rs - b (line 9)",
        ),
    ],
)
def test_what_was_running_at_the_deadline_is_named(text: str, named: str) -> None:
    assert gates.still_running(["cargo", "test"], text) == named


def test_a_hung_memcheck_case_is_killed_at_the_legs_deadline_and_named(
    leg: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pid_file = tmp_path / "child.pid"
    monkeypatch.setenv("FAKE_HANG", str(pid_file))
    log = tmp_path / "w.log"
    with gates.leg_deadline("memcheck", 1.0) as deadline:  # hangs 0.04 s in
        got = gates.weekly_memcheck("weekly", _CFG, "default", "4", log)
    assert got.rc == gates.DEADLINE_RC
    assert deadline.running == "fb_core_gpu unittests src/lib.rs: device::tests::hangs"
    # Killed with its process group, the case's own child among it.
    assert _gone(int(pid_file.read_text()))
    said = (
        "weekly: memcheck: past its deadline of 1 s, killed; still running"
        " fb_core_gpu unittests src/lib.rs: device::tests::hangs"
    )
    assert said in capsys.readouterr().err
    assert said in log.read_text()
    # Nothing after it was started: not the doc-tests, not a listing.
    calls = leg.read_text().splitlines()
    assert not any("--doc" in c or "--list" in c for c in calls), calls
    assert "--- not run: the memcheck leg is past its deadline ---" in log.read_text()


def _gone(pid: int) -> bool:
    """Whether `pid` has died (a zombie no one has reaped yet counts) within
    five seconds."""
    until = time.monotonic() + 5
    while time.monotonic() < until:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            return True
        if state == "Z":
            return True
        time.sleep(0.05)
    return False


def test_the_deadline_counts_the_commands_not_the_wait_between(tmp_path: Path) -> None:
    log = tmp_path / "w.log"
    quick = [sys.executable, "-c", "import time; time.sleep(0.1)"]
    with gates.leg_deadline("properties", 1.0) as deadline:
        assert gates.run_captured(quick, None, log)[0] == 0
        time.sleep(1.0)  # the card lock's wait: no command, not counted
        assert gates.run_captured(quick, None, log)[0] == 0
    assert deadline.running is None
    assert 0.2 <= deadline.spent < 1.0  # two starts' margin is 0.8 s


def test_outside_a_leg_a_command_runs_unbounded() -> None:
    assert gates.testpy.shared._LEG is None
    rc, lines = gates.run_captured(
        [sys.executable, "-c", "print('a'); print('b')"], None, Path(os.devnull)
    )
    assert (rc, lines) == (0, ["a", "b"])


def test_every_leg_has_a_deadline_inside_the_services_backstop() -> None:
    legs = ["memcheck", "asan", "properties", "miri", "mutants"]
    assert list(gates.WEEKLY_DEADLINES) == legs
    unit = (_UNITS / "free-breakfast-weekly@.service").read_text()
    backstop = int(unit.split("TimeoutStartSec=", 1)[1].split("h", 1)[0]) * 3600
    assert sum(gates.WEEKLY_DEADLINES.values()) < backstop
    # The week's own, which counts the card's wait too, leaves the backstop
    # an hour for the checkout, the summary line, the record and the issue.
    assert max(gates.WEEKLY_DEADLINES.values()) < gates.WEEK_DEADLINE
    assert backstop - 3600 >= gates.WEEK_DEADLINE


def test_a_leg_past_its_deadline_fails_the_week_and_is_named_in_its_issue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hang = (
        "import sys, time\n"
        "print('     Running tests/x.rs (/t/deps/x-0123abcd)')\n"
        "sys.stdout.write('test a::stuck ... '); sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )

    def miri(tag: str, jobs: str, log: Path):
        rc, _ = gates.run_captured([sys.executable, "-c", hang], None, log)
        # The leg makes what it will of the kill: the week fails it at 124.
        return gates.MiriLeg(1 if rc else 0, [0, 0, 0], [], [])

    monkeypatch.setitem(gates.WEEKLY_DEADLINES, "miri", 1.0)  # named 0.05 s in
    leg = gates.WeeklyLeg(0, [3, 0, 0], [], [], [])
    rc, gh, summary = _week(monkeypatch, tmp_path, leg, legs={"weekly_miri": miri})
    assert rc == gates.DEADLINE_RC
    assert "test.py weekly FAIL(rc=124)" in summary and "deadline=miri" in summary
    body = gh.bodies[-1]
    assert "miri (rc=124: past its deadline of 1 s, still running" in body
    assert "still running at its deadline: x tests/x.rs: a::stuck" in body


def test_a_hung_git_call_fails_the_checkout_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "git").write_text("#!/bin/sh\nsleep 60\n")
    (bindir / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(gates, "GIT_DEADLINE", 1.0)
    with pytest.raises(
        gates.NightlyError,
        match="git fetch --quiet origin: past its deadline of 1 s, killed",
    ):
        gates._git(tmp_path, "fetch", "--quiet", "origin")


def test_the_dry_run_names_each_legs_deadline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert gates.main(["weekly", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "each leg under its deadline" in out
    assert (
        "memcheck 10800 s, asan 5400 s, properties 3600 s, miri 1800 s, mutants 25200 s"
        in out
    )
    assert "the week under its own, 54000 s from its start" in out


def test_a_daemon_holding_the_pipe_does_not_hold_the_command(tmp_path: Path) -> None:
    # sccache's server, started by a build, may inherit its stdout.
    script = "import subprocess; subprocess.Popen(['sleep', '5']); print('built')"
    start = time.monotonic()
    with gates.leg_deadline("asan", 60.0) as deadline:
        rc, lines = gates.run_captured(
            [sys.executable, "-c", script], None, tmp_path / "l"
        )
    assert (rc, lines) == (0, ["built"])
    assert deadline.running is None and time.monotonic() - start < 4


# --- the week under its own deadline -----------------------------------

_HANG = (
    "import sys, time\n"
    "print('     Running tests/x.rs (/t/deps/x-0123abcd)')\n"
    "sys.stdout.write('test a::stuck ... '); sys.stdout.flush()\n"
    "time.sleep(60)\n"
)


def test_a_command_past_the_weeks_deadline_is_killed_and_the_week_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "w.log"
    # The leg's own 60 s are far off: the week's end is the nearer.
    with gates.leg_deadline("miri", 60.0, until=time.monotonic() + 1.0) as deadline:
        rc, _ = gates.run_captured([sys.executable, "-c", _HANG], None, log)
    assert rc == gates.DEADLINE_RC
    assert deadline.running == "x tests/x.rs: a::stuck"
    said = (
        "weekly: miri: past the week's deadline of 54000 s, killed;"
        " still running x tests/x.rs: a::stuck"
    )
    assert said in capsys.readouterr().err and said in log.read_text()


def _held_card() -> object:
    """A Card another run holds for good, made without lib.sh."""
    card = gates.Card.__new__(gates.Card)
    card.backend, card.files = "cuda", []
    card.cfg = {"GPU_POLL_SECONDS": "0.05", "GPU_FOREIGN_VRAM_PCT": "50"}
    card.cfg |= {"GPU_WAIT_REPORT_SECONDS": "60", "GPU_IDLE_UTIL_PCT": "5"}
    card.dir = card.shared = Path("/nowhere")
    card._take, card.reading = (lambda: False), (lambda: ("?", "?"))
    return card


def test_outside_a_leg_the_cards_wait_has_no_end() -> None:
    assert gates.testpy.shared._LEG is None
    gates.leg_wait("its wait for the cuda card")  # nothing raised


def test_a_week_that_waits_out_its_deadline_on_the_card_still_writes_its_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A week can wait hours on the nightly's card; a wait with no end
    # would meet the service's backstop with nothing written.
    ran: list[str] = []

    def memcheck(*a):
        with _held_card():
            ran.append("memcheck")
        return gates.WeeklyLeg(0, [3, 0, 0], [], [], [])

    def asan(*a):
        ran.append("asan")
        return gates.AsanLeg(0, [7, 0, 0], [], [])

    monkeypatch.setattr(gates, "WEEK_DEADLINE", 0.5)
    rc, gh, summary = _week(
        monkeypatch,
        tmp_path,
        None,
        legs={"weekly_memcheck": memcheck, "weekly_asan": asan},
    )
    assert rc == gates.DEADLINE_RC and ran == []
    # One summary line, every leg on it with nothing run, and the issue.
    assert summary.count("test.py weekly FAIL(rc=124)") == 1
    assert "memcheck=0/0/0" in summary and "mutants=0/0/0/0" in summary
    assert "deadline=memcheck,asan,properties,miri,mutants" in summary
    assert "issue=opened#77" in summary
    body = gh.bodies[-1]
    assert (
        "memcheck (rc=124: past the week's deadline of 0.5 s, still running"
        " its wait for the cuda card, which another run held)" in body
    )
    assert (
        "asan (rc=124: past the week's deadline of 0.5 s, still running"
        " nothing: the leg was not started)" in body
    )
    log = next(tmp_path.glob("weekly-*.log")).read_text()
    assert "weekly: memcheck: past the week's deadline of 0.5 s, cut in its wait" in log
    assert "weekly: mutants: not run, the week past the week's deadline" in log
