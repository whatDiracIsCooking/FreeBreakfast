"""A failing test binary leaves every later crate's run (docs/testing.md,
"The nightly"). Without `--no-fail-fast`, `cargo test -p a -p b`
stops at the first binary that fails, so one failure in fb-mcscf leaves
fb-mp2 through fb-steps unrun and the night counts about half its cases.
Here the night's cargo half runs over a stand-in
cargo that keeps that behaviour: a failure planted in one crate's binary,
the later crates must still run, be counted and be recorded, and each
crate's counts are printed, a crate with no binary started named."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_every_crate", _ROOT / "devtools" / "test.py")

# A stand-in `cargo`: `test -p A -p B ...` runs one binary per crate in
# order, two cases each, recorded (compiler-artifact messages) when the
# run is. The crate PLANT_FAIL names fails one case, and cargo's own rule
# holds: without --no-fail-fast it stops there, exit 101, the later crates
# never started; with it every crate runs and the exit is 101 at the end.
# `--no-run`, `--list`, `--ignored` (tier 4's device run: no case here is
# a device case) and `doc` print nothing and pass. Each call's
# arguments go to PLANT_CALLS.
_CARGO = """
import json, os, sys
args = sys.argv[1:]
with open(os.environ["PLANT_CALLS"], "a") as f:
    f.write(" ".join(args) + "\\n")
if args[0] != "test" or {"--no-run", "--list", "--ignored"} & set(args):
    sys.exit(0)
record = "--message-format=json-render-diagnostics" in args
crates = [args[i + 1] for i, a in enumerate(args) if a == "-p"]
failed = []
for crate in crates:
    lib = crate.replace("-", "_")
    exe = f"/t/deps/device-{abs(hash(crate)) % 10**8:08x}"
    if record:
        print(json.dumps({"reason": "compiler-artifact", "executable": exe,
                          "package_id": f"path+file:///ws/{crate}#{crate}@0.1.0"}))
    print(f"     Running tests/device/main.rs ({exe})")
    print(f"test {lib}_device::first ... ok")
    if crate == os.environ.get("PLANT_FAIL"):
        print(f"test {lib}_device::planted ... FAILED")
        print("test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured;"
              " 0 filtered out; finished in 0.10s")
        print(f"error: test failed, to rerun pass `-p {crate} --test device`")
        failed.append(crate)
        if "--no-fail-fast" not in args:
            sys.exit(101)
    else:
        print(f"test {lib}_device::second ... ok")
        print("test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured;"
              " 0 filtered out; finished in 0.10s")
if failed:
    print(f"error: {len(failed)} target failed:")
    sys.exit(101)
"""

CRATES = ["fb-mcscf", "fb-mp2", "fb-steps"]


class _HeldCard:
    def __init__(self, backend: str, cfg: dict[str, str]) -> None:
        pass

    def __enter__(self) -> _HeldCard:
        return self

    def __exit__(self, *exc: object) -> None:
        pass


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in cargo first on PATH, a failure planted in fb-mcscf's
    binary, the first of three crates; returns its argument log."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_CARGO}")
    cargo.chmod(0o755)
    calls = tmp_path / "calls.log"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PLANT_CALLS", str(calls))
    monkeypatch.setenv("PLANT_FAIL", CRATES[0])
    return calls


def _test_runs(calls: Path) -> list[str]:
    return [
        c
        for c in calls.read_text().splitlines()
        if c.startswith("test")
        and not {"--no-run", "--list", "--ignored"} & set(c.split())
    ]


def test_a_failing_crates_binary_leaves_the_later_crates_run(
    planted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The night's tier 4 over three crates, the first failing: every
    crate runs, its cases are counted and recorded, the failure is a
    `fail` case, and each crate's counts are a line of the log."""
    monkeypatch.setattr(
        gates, "cargo_half", lambda *a, **k: gates.CargoHalf(0, gates.Counts(), [])
    )
    monkeypatch.setattr(gates, "tier4_crates", lambda files: list(CRATES))
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "build_library", lambda *a, **k: 0)
    monkeypatch.setattr(gates, "Card", _HeldCard)
    monkeypatch.setattr(
        gates, "device_probe", lambda _build: (1, "1 device(s) visible")
    )
    log = tmp_path / "night.log"
    night = gates.nightly_cargo("nightly", {"GPU_HIP_PRESETS": "hip"}, "hip", "4", log)
    assert night.rc == 101
    [run] = _test_runs(planted)
    assert "--no-fail-fast" in run.split()
    # Five passed (one beside the planted failure, two in each later
    # crate), the one failure.
    assert night.counts == (5, 1, 0)
    status = {c["name"]: c["status"] for c in night.cases}
    assert status["fb-mcscf tests/device/main.rs::fb_mcscf_device::planted"] == "fail"
    for crate in CRATES[1:]:
        lib = crate.replace("-", "_")
        name = f"{crate} tests/device/main.rs::{lib}_device::second"
        assert status[name] == "pass"
    text = log.read_text()
    assert "nightly:   crate fb-mcscf: 1 passed, 1 failed, 0 ignored" in text
    assert "nightly:   crate fb-steps: 2 passed, 0 failed, 0 ignored" in text
    assert "NOT RUN" not in text
    # The failure is named although later crates' output follows it.
    assert (
        "nightly:   failed fb-mcscf tests/device/main.rs::fb_mcscf_device::planted"
        in (text)
    )


def test_a_failing_link_free_binary_leaves_the_later_crates_run(
    planted: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiers 1 to 3's `cargo test`, CI's `link-free` and the night's
    first, runs every link-free crate past a failing one."""
    monkeypatch.setattr(gates, "link_free_crates", lambda: list(CRATES))
    rc, counts, _ = gates.cargo_half("link-free", "4", tmp_path / "lf.log")
    assert rc == 101
    [run] = _test_runs(planted)
    assert "--no-fail-fast" in run.split()
    assert counts == (5, 1, 0)


def test_a_crate_the_run_never_reached_is_named() -> None:
    """A recorded run that stopped before a crate's binaries (cargo's own
    fail-fast, or a run killed partway) names that crate, never a silent
    nothing."""
    exe = "/t/deps/device-0123abcd"
    lines = [
        '{"reason": "compiler-artifact", "executable": "' + exe + '",'
        ' "package_id": "path+file:///ws/mcscf#fb-mcscf@0.1.0"}',
        f"     Running tests/device/main.rs ({exe})",
        "test x ... FAILED",
        "test result: FAILED. 3 passed; 1 failed; 2 ignored; 0 measured",
        "error: test failed, to rerun pass `-p fb-mcscf --test device`",
    ]
    assert gates.crate_rows(lines, ["fb-mcscf", "fb-steps"]) == [
        "crate fb-mcscf: 3 passed, 1 failed, 2 ignored",
        "crate fb-steps: NOT RUN, no test binary of it started",
    ]
    # A run not recorded cannot tell a binary's crate: no rows, not a guess.
    assert gates.crate_rows(lines[1:], ["fb-mcscf"]) == []
