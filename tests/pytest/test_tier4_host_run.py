"""Tier 4's two runs (docs/testing.md, "Running on a card: the process
model"): the host run, every case that is not ignored, with no card held,
and the device run, the ignored cases alone, under the card's lock; one
result of the two. Over a stand-in cargo and card: nothing here builds or
needs a GPU."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "devtools_test_py_for_host_run", _ROOT / "devtools" / "test.py"
)
gates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gates)

# A stand-in `cargo`: `test -p fb-core-gpu` runs two binaries, the
# library's (one host case, one device case, one tier-5 case) and
# tests/host (two host cases, no device case). A plain run reports the
# device cases ignored; `-- --ignored` runs them alone, less the tier-5 one
# under `--skip`. Each test call goes to PLANT_CALLS as `held` or `free`,
# whether PLANT_HELD exists (the stand-in card's), and its libtest
# arguments. PLANT_FAIL, `host` or `device`, fails one case of that run.
_CARGO = """
import json, os, sys
args = sys.argv[1:]
if args[0] != "test" or "--no-run" in args:
    sys.exit(0)
tail = args[args.index("--") + 1:] if "--" in args else []
with open(os.environ["PLANT_CALLS"], "a") as f:
    held = "held" if os.path.exists(os.environ["PLANT_HELD"]) else "free"
    f.write(" ".join([held, *tail]) + "\\n")
lib, host = "/t/deps/fb_core_gpu-0123abcd", "/t/deps/host-4567abcd"
print(f"     Running unittests src/lib.rs ({lib})")
if "--list" in tail:
    print("device::tier5_two: test")
    sys.exit(0)
for exe in (lib, host):
    print(json.dumps({"reason": "compiler-artifact", "executable": exe,
                      "package_id": "path+file:///ws/core/gpu#fb-core-gpu@0.1.0"}))
device = "--ignored" in tail
bad = os.environ.get("PLANT_FAIL") == ("device" if device else "host")
how = "FAILED" if bad else "ok"
if device:
    tier5 = "--skip" not in tail
    print(f"test device::syncs ... {how}")
    if tier5:
        print("test device::tier5_two ... ok")
    print(f"test result: {how}. {tier5 + (not bad)} passed; {int(bad)} failed;"
          " 0 ignored; 0 measured; 1 filtered out; finished in 2.00s")
    print(f"     Running tests/host/main.rs ({host})")
    print("test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured;"
          " 2 filtered out; finished in 0.00s")
else:
    print("test status::names ... ok")
    print("test device::syncs ... ignored, tier 4: needs a GPU")
    print("test device::tier5_two ... ignored, tier 5: needs two GPUs")
    print("test result: ok. 1 passed; 0 failed; 2 ignored; 0 measured;"
          " 0 filtered out; finished in 0.10s")
    print(f"     Running tests/host/main.rs ({host})")
    print("test parses::a ... ok")
    print(f"test parses::b ... {how}")
    print(f"test result: {how}. {2 - bad} passed; {int(bad)} failed; 0 ignored;"
          " 0 measured; 0 filtered out; finished in 0.50s")
sys.exit(101 if bad else 0)
"""

_LIB = "fb_core_gpu unittests src/lib.rs"


@pytest.fixture
def calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stand-in cargo first on PATH and a card that marks its hold;
    returns the log of its test calls."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    cargo = bindir / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_CARGO}")
    cargo.chmod(0o755)
    log, held = tmp_path / "calls.log", tmp_path / "held"

    class Card:
        def __init__(self, backend: str, cfg: dict[str, str]) -> None:
            pass

        def __enter__(self) -> Card:
            held.write_text("")
            return self

        def __exit__(self, *exc: object) -> None:
            held.unlink()

    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PLANT_CALLS", str(log))
    monkeypatch.setenv("PLANT_HELD", str(held))
    monkeypatch.setattr(gates, "Card", Card)
    monkeypatch.setattr(gates, "tier4_crates", lambda files: ["fb-core-gpu"])
    monkeypatch.setattr(gates, "toolchain_unavailable", lambda: None)
    monkeypatch.setattr(gates, "build_library", lambda *a, **k: 0)
    monkeypatch.setattr(gates, "build_facts", lambda *a: None)
    return log


def _tier4(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, devices: int):
    seen = f"{devices} device(s) visible" if devices else "no device visible: why"
    monkeypatch.setattr(gates, "device_probe", lambda _build: (devices, seen))
    return gates.cargo_tier4(
        "push",
        {"GPU_HIP_PRESETS": "hip"},
        "hip",
        ["core/gpu/src/lib.rs"],
        "4",
        tmp_path / "t4.log",
        gates.Tier4Options(stats=True, cases=True),
    )


def test_the_host_run_holds_no_card_and_the_device_run_holds_it(
    calls: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The host run first, as cargo runs it, with no card held; then the
    ignored cases alone on one test thread under the lock; the tier-5
    listing after it is released. The counts are the two runs' sum, each
    case counted once, and the skip list what neither ran."""
    result = _tier4(monkeypatch, tmp_path, devices=1)
    assert result.rc == 0
    assert calls.read_text().splitlines() == [
        "free",
        "held --test-threads=1 --ignored --skip tier5_",
        "free --list --ignored tier5_",
    ]
    # The host run's 3 passed and the device run's 1; the host run's 2
    # ignored were the device run's to run, and the one it did not is the
    # skip list's.
    assert result.counts == (4, 0, 0)
    tier5 = f"{_LIB}: device::tier5_two -- tier 5: needs two GPUs, one visible"
    assert result.skips == [tier5]
    assert result.stats["tier4"]["skipped"] == [tier5]
    out = capsys.readouterr().out
    assert "tier 4 host run, no card held: ok (3 passed, 0 failed, " in out
    assert (
        "tier 4: 1 test binary(ies) ran device cases under the card lock;"
        " 1 with none ran outside it alone:" in out
    )
    assert "push:     host-only host tests/host/main.rs" in out
    assert f"push:   {_LIB}: 2 passed, 0 failed, 0 ignored" in out
    assert "push:   host tests/host/main.rs: 2 passed, 0 failed, 0 ignored" in out
    assert "push:   crate fb-core-gpu: 4 passed, 0 failed, 0 ignored" in out
    assert "push:   tier 4: 4 passed, 0 failed, 0 ignored" in out
    assert "push: tier 4 skipped 1 case(s) (1 device(s) visible):" in out
    # Each binary once in the record, its cases and seconds both runs'.
    assert result.stats["tier4"]["binaries"] == [
        {
            "binary": "cargo fb-core-gpu src/lib.rs",
            "package": "fb-core-gpu",
            "cases": 2,
            "seconds": 2.1,
        },
        {
            "binary": "cargo fb-core-gpu tests/host/main.rs",
            "package": "fb-core-gpu",
            "cases": 2,
            "seconds": 0.5,
        },
    ]
    # The log carries DEVICE_RUN between the runs, so its reader counts a
    # binary once, as the run did.
    logged = (tmp_path / "t4.log").read_text().splitlines()
    assert logged.count(gates.DEVICE_RUN) == 1
    assert gates.cargo_binary_seconds(logged) == [
        (_LIB, 2.1),
        ("host tests/host/main.rs", 0.5),
    ]
    # Each case once: the device case with the device run's outcome, the
    # tier-5 case, which no run ran, skipped.
    status = {c["name"].split("::", 1)[1]: c["status"] for c in result.cases}
    assert len(result.cases) == len(status) == 5
    assert status["device::syncs"] == "pass"
    assert status["device::tier5_two"] == "skip"
    assert status["parses::b"] == "pass"


def test_two_devices_run_every_case_and_skip_none(
    calls: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _tier4(monkeypatch, tmp_path, devices=2)
    assert result.rc == 0
    assert calls.read_text().splitlines() == ["free", "held --test-threads=1 --ignored"]
    assert result.counts == (5, 0, 0)
    assert result.skips == []
    assert {c["status"] for c in result.cases} == {"pass"}


def test_without_a_device_the_host_run_is_the_whole_run(
    calls: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No device, no device run: the host run's ignored cases are the
    skip list, each with its reason, and the counts are its own."""
    result = _tier4(monkeypatch, tmp_path, devices=0)
    assert result.rc == 0
    assert calls.read_text().splitlines() == ["free"]
    assert result.counts == (3, 0, 2)
    assert result.skips == [
        f"{_LIB}: device::syncs -- tier 4: needs a GPU",
        f"{_LIB}: device::tier5_two -- tier 5: needs two GPUs",
    ]
    out = capsys.readouterr().out
    assert "tier 4 skipped 2 case(s) (no device visible: why):" in out
    assert "host-only" not in out


@pytest.mark.parametrize(
    "run, counts, failed",
    [
        ("host", (3, 1, 0), "fb-core-gpu tests/host/main.rs::parses::b"),
        ("device", (3, 1, 0), "fb-core-gpu src/lib.rs::device::syncs"),
    ],
)
def test_a_failure_in_either_run_fails_the_gate(
    calls: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    run: str,
    counts: tuple[int, int, int],
    failed: str,
) -> None:
    """A host case that fails does not stop the device run, and fails the
    gate as a device case does; the failed case is named either way."""
    monkeypatch.setenv("PLANT_FAIL", run)
    result = _tier4(monkeypatch, tmp_path, devices=1)
    assert result.rc == 101
    assert [c.split()[0] for c in calls.read_text().splitlines()] == [
        "free",
        "held",
        "free",
    ]
    assert result.counts == counts
    err = capsys.readouterr().err
    assert "push: tier 4 FAILED: cargo test exited 101" in err
    assert f"push:   failed {failed}" in err


def test_the_budgets_warning_is_the_device_runs(
    calls: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Past the budget, the slowest binaries named are the run's under
    the lock, each with its seconds there; the host run's are not in it."""
    monkeypatch.setattr(gates, "TIER4_BUDGET", -1)
    assert _tier4(monkeypatch, tmp_path, devices=2).rc == 0
    err = capsys.readouterr().err
    assert f"    2.0s  {_LIB}" in err
    assert "    0.5s" not in err


def test_a_run_with_no_host_run_is_every_case_under_the_card(
    calls: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tier4Calls without `host`, the coverage run's: one run of every
    case under the lock, device cases by --include-ignored."""
    monkeypatch.setattr(gates, "device_probe", lambda _b: (2, "2 device(s) visible"))
    cargo = ["cargo", "test", "-p", "fb-core-gpu"]
    env = dict(os.environ, FB_RUST_BUILD_DIR=str(tmp_path))
    run = gates.tier4_tests(
        "coverage", {}, "hip", gates.Tier4Calls(env, cargo, cargo), tmp_path / "c.log"
    )
    assert run.rc == 0 and run.host_seconds == 0.0
    assert calls.read_text().splitlines() == ["held --test-threads=1 --include-ignored"]
