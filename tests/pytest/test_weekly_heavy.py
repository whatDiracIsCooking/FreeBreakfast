"""devtools/test.py weekly's heavy leg (docs/testing.md, "Heavy cases")
over a stand-in cargo: the switch it sets and the nightly's and the gates'
environments never carry, the listed cases it selects by name, what fails
it, and its place in the week's plan, deadlines, summary line and issue.
Nothing here builds, needs a GPU, or files a real issue."""

from __future__ import annotations

import importlib.util
import os
import sys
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


gates = _load("devtools_test_py_for_weekly_heavy", _ROOT / "devtools" / "test.py")
_CFG = {"GPU_HIP_PRESETS": "hip"}
ni = _load("devtools_nightly_issue_for_heavy", _ROOT / "devtools" / "nightly_issue.py")


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_*.
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)


class _HeldCard:
    taken: ClassVar[list[str]] = []

    def __init__(self, backend: str, cfg: dict[str, str]) -> None:
        _HeldCard.taken.append(backend)

    def __enter__(self) -> _HeldCard:
        return self

    def __exit__(self, *exc: object) -> None:
        pass


_HEAVY_CARGO = """
import os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_CARGO_LOG"], "a") as f:
    f.write(" ".join(args)
            + " HEAVY=" + os.environ.get("FREE_BREAKFAST_HEAVY_TESTS", "unset")
            + " FAST=" + os.environ.get("FREE_BREAKFAST_FAST_TESTS", "unset")
            + " RUNNER=" + str(any(k.endswith("_RUNNER") for k in os.environ))
            + "\\n")
if "--no-run" in args:
    sys.exit(0)
print("     Running tests/stability/main.rs (/t/deps/stability-0123abcd)")
mode = os.environ.get("FAKE_HEAVY", "ok")
if mode == "ok":
    print("test stability_device::heavy_one ... ok <412.50s>")
    print("test stability_device::heavy_one_more ... ok <0.10s>")
    print("test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured")
elif mode == "failed":
    print("test stability_device::heavy_one ... FAILED <3.00s>")
    print("test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured")
    sys.exit(101)
else:
    print("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured")
"""


@pytest.fixture
def heavy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The heavy leg's world: a stand-in cargo first on PATH, the card,
    probe, build, graph and list stubbed. Returns cargo's argument log."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_HEAVY_CARGO}")
    cargo.chmod(0o755)
    calls = tmp_path / "cargo-calls.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CARGO_LOG", str(calls))
    for name in list(os.environ):
        if name.endswith("_RUNNER"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "host_triple", lambda: "x86_64-unknown-linux-gnu")
    monkeypatch.setattr(gates, "build_library", lambda *a: 0)
    monkeypatch.setattr(gates, "tier4_crates", lambda _f: ["fb-core-gpu", "fb-steps"])
    monkeypatch.setattr(gates, "Card", _HeldCard)
    monkeypatch.setattr(gates, "device_probe", lambda _b: (1, "1 device(s) visible"))
    monkeypatch.setattr(gates, "heavy_listed", lambda: ["heavy_one"])
    return calls


def test_the_heavy_leg_sets_the_switch_and_runs_the_listed_cases_by_name(
    heavy: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Whatever the caller's shell exported, the slow cases run.
    monkeypatch.setenv("FREE_BREAKFAST_FAST_TESTS", "1")
    monkeypatch.delenv("FREE_BREAKFAST_HEAVY_TESTS", raising=False)
    got = gates.weekly_heavy("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 0 and got.failed == [] and got.counts == (2, 0, 0)
    assert _HeldCard.taken[-1] == "cuda"
    build, run = heavy.read_text().splitlines()
    # Built before the card, the memcheck leg's own binaries.
    assert build.startswith(
        "test --locked -j 4 -p fb-core-gpu -p fb-steps --lib --bins --tests --no-run"
    )
    assert run.startswith(
        "test --locked -j 4 --no-fail-fast -p fb-core-gpu -p fb-steps"
        " --lib --bins --tests -- --test-threads=1 --include-ignored"
        " --skip tier5_ heavy_one HEAVY=1 FAST=unset"
    )
    # Each binary under case_runner.py, which times its cases.
    assert run.endswith("RUNNER=True")
    # The listed case with its time; the case its name's filter ran beside
    # it is counted and not a row.
    assert got.rows == ["  412.50s  stability tests/stability/main.rs: heavy_one"]
    out = capsys.readouterr().out
    assert "heavy cases run (FREE_BREAKFAST_HEAVY_TESTS=1)" in out
    assert "heavy: 2 passed, 0 failed, 0 ignored, 1 of 1 listed case(s) run" in out


def test_a_listed_case_no_binary_ran_fails_the_heavy_leg(
    heavy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # cargo exits 0 and libtest counts nothing: a skip, read as no pass.
    monkeypatch.setenv("FAKE_HEAVY", "none")
    got = gates.weekly_heavy("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 1 and got.rows == []
    assert got.failed == ["heavy_one: not run -- no test binary has it"]


def test_a_failing_heavy_case_fails_the_leg_and_is_named(
    heavy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_HEAVY", "failed")
    got = gates.weekly_heavy("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 101 and got.counts == (0, 1, 0)
    assert got.failed == ["stability tests/stability/main.rs: heavy_one: FAILED"]


def test_no_device_fails_the_heavy_leg(
    heavy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gates, "device_probe", lambda _b: (0, "no device visible"))
    got = gates.weekly_heavy("weekly", _CFG, "default", "4", tmp_path / "w.log")
    assert got.rc == 1
    # Built, and no test run.
    assert len(heavy.read_text().splitlines()) == 1


def test_the_nightlys_environment_never_carries_the_heavy_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exported by the caller's shell, and still cleared.
    monkeypatch.setenv("FREE_BREAKFAST_HEAVY_TESTS", "1")
    assert "FREE_BREAKFAST_HEAVY_TESTS" not in gates.full_env()
    # The nightly's tier 4 (Tier4Options(fast=False)) and the gates' (fast).
    for fast in (False, True):
        calls = gates.tier4_calls(
            "nightly",
            {"RUSTC_WRAPPER": ""},
            "cuda",
            "4",
            ["fb-steps"],
            gates.Tier4Options(fast=fast),
            recorded=False,
        )
        assert "FREE_BREAKFAST_HEAVY_TESTS" not in calls.env
        assert ("FREE_BREAKFAST_FAST_TESTS" in calls.env) == fast
    # The heavy leg's and the coverage run's own carries it, and no fast one.
    monkeypatch.setenv("FREE_BREAKFAST_FAST_TESTS", "1")
    env = gates.heavy_env()
    assert env["FREE_BREAKFAST_HEAVY_TESTS"] == "1"
    assert "FREE_BREAKFAST_FAST_TESTS" not in env
    assert "heavy cases skipped (no FREE_BREAKFAST_HEAVY_TESTS)" in gates.slow_line(
        fast=False
    )
    assert "heavy" not in gates.slow_line(fast=True)


def test_the_heavy_list_is_read_from_the_doc_and_each_case_is_a_slow_case() -> None:
    text = (_ROOT / "docs" / "testing.md").read_text()
    names = gates.heavy_case_list(text)
    assert "gly10s_check_converges_at_the_defaults" in names
    assert gates.heavy_listed() == names
    # A heavy case calls fast_tests() too, so "Slow cases" lists it, and the
    # slow-case check and the binary budget leave it out of the gate set.
    slow = gates.load_metrics().slow_case_list(text)[0]
    assert set(names) <= slow
    doc = (
        "x\n## Heavy cases\n\nProse `not_a_case`.\n\n- `a/b.rs`: `one`, `two`.\n"
        "- `c.rs`: `three`.\n\n## Next\n- `d.rs`: `four`.\n"
    )
    assert gates.heavy_case_list(doc) == ["one", "two", "three"]


def test_a_heavy_case_is_no_gate_set_case_in_any_record() -> None:
    # A weekly's time for a heavy case, in a record's shape: neither check
    # names it, since "Slow cases" lists it.
    metrics = gates.load_metrics()
    text = (_ROOT / "docs" / "testing.md").read_text()
    binary = "cargo fb-steps tests/stability/main.rs"
    name = "fb-steps tests/stability/main.rs::stability_device::"
    name += "gly10s_check_converges_at_the_defaults"
    case = {"name": name, "binary": binary, "status": "pass", "seconds": 1347.0}
    record = {"cases": [case]}
    assert metrics.over_bar(record, text) == []
    assert metrics.over_budget(record, text) == []


class _FakeGh:
    def __init__(self) -> None:
        self.bodies: list[str] = []

    def __call__(self, args: list[str], stdin: str | None = None) -> str:
        if stdin is not None:
            self.bodies.append(stdin)
        if args[:2] == ["label", "list"]:
            return '[{"name": "nightly"}]'
        if args[:2] == ["issue", "list"]:
            return "[]"
        if args[:2] == ["issue", "create"]:
            return "https://github.com/o/r/issues/77\n"
        return ""


def test_a_failed_heavy_leg_fails_the_week_and_is_named_in_its_issue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gh = _FakeGh()
    failure = "heavy_one: not run -- no test binary has it"
    order: list[str] = []

    def leg(name: str, result):
        def run(*a):
            order.append(name)
            return result

        return run

    results = {
        "weekly_heavy": gates.HeavyLeg(1, [0, 0, 0], [], [failure]),
        "weekly_memcheck": gates.WeeklyLeg(0, [3, 0, 0], [], [], []),
        "weekly_asan": gates.AsanLeg(0, [7, 0, 0], [], []),
        "weekly_coverage": gates.CoverageLeg(0, "  coverage=96.0%", []),
        "weekly_props": gates.PropsLeg(0, [6, 0, 0], []),
        "weekly_miri": gates.MiriLeg(0, [9, 0, 1], [], []),
        "weekly_generators": gates.GeneratorsLeg(0, 40, 24, []),
        "weekly_mutants": gates.MutantsLeg(0, [5, 1, 0, 2], [], None),
    }
    for name, result in results.items():
        monkeypatch.setattr(gates, name, leg(name, result))
    monkeypatch.setattr(ni, "gh_runner", lambda cwd: gh)
    monkeypatch.setattr(gates, "load_nightly_issue", lambda: ni)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc1234", ""))
    args = gates.parse(
        ["weekly", "--in-checkout", "--report", str(tmp_path), "--issue-title", "[t]"]
    )
    rc = gates.weekly_run(args, gates.read_config())
    summary = (tmp_path / "summary.log").read_text()
    # Before memcheck, and a failure of it leaves the other legs run.
    assert order == list(results)
    assert rc == 1
    assert "test.py weekly FAIL(rc=1)" in summary
    assert "heavy=0/0/0  heavy-failed=1  memcheck=3/0/0" in summary
    assert "heavy (rc=1)" in gh.bodies[-1] and failure in gh.bodies[-1]


def test_the_plan_names_the_heavy_leg_first_with_its_cases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert gates.main(["weekly", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "1. heavy: the CMake project" in out
    assert "FREE_BREAKFAST_HEAVY_TESTS=1 and no FREE_BREAKFAST_FAST_TESTS" in out
    assert "gly10s_check_converges_at_the_defaults" in out
    assert "2. memcheck: the CMake project" in out


def test_the_nightlys_tiers_1_to_3_clear_the_heavy_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FREE_BREAKFAST_HEAVY_TESTS", "1")
    envs: list[dict[str, str]] = []

    def run(cmd: list[str], env: dict[str, str], log: Path, *a: object):
        envs.append(env)
        return 0, []

    monkeypatch.setattr(gates.shutil, "which", lambda _t: "/bin/cargo")
    monkeypatch.setattr(gates, "link_free_crates", lambda: ["fb-core"])
    monkeypatch.setattr(gates, "run_captured", run)
    for fast in (False, True):
        half = gates.cargo_half("nightly", "4", tmp_path / "n.log", fast=fast)
        assert half.rc == 0
    assert envs and all("FREE_BREAKFAST_HEAVY_TESTS" not in e for e in envs)


def test_every_leg_has_a_deadline_inside_the_services_backstop() -> None:
    legs = ["heavy", "memcheck", "asan", "coverage", "properties", "miri"]
    legs += ["generators", "mutants"]
    assert list(gates.WEEKLY_DEADLINES) == legs
    unit = (_UNITS / "free-breakfast-weekly@.service").read_text()
    backstop = int(unit.split("TimeoutStartSec=", 1)[1].split("h", 1)[0]) * 3600
    assert sum(gates.WEEKLY_DEADLINES.values()) < backstop
    # The week's own, which counts the card's wait too, leaves the backstop
    # an hour for the checkout, the summary line, the record and the issue.
    assert max(gates.WEEKLY_DEADLINES.values()) < gates.WEEK_DEADLINE
    assert backstop - 3600 >= gates.WEEK_DEADLINE
