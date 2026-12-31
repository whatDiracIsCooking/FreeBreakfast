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
# arguments. PLANT_FAIL, `host` or `device`, fails one case of that run;
# PLANT_ASKS makes `parses::b` ask for a device, as `device::syncs` always
# does: either fails where the backend's variable hides the card.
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
backend = "CUDA" if "target/cuda" in args else "HIP"
if device or "PLANT_ASKS" in os.environ:
    bad = bad or os.environ.get(f"{backend}_VISIBLE_DEVICES") == "-1"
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


def _tier4(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    devices: int,
    preset: str = "hip",
) -> gates.Tier4Result:
    seen = f"{devices} device(s) visible" if devices else "no device visible: why"
    monkeypatch.setattr(gates, "device_probe", lambda _build: (devices, seen))
    return gates.cargo_tier4(
        "push",
        {"GPU_HIP_PRESETS": "hip"},
        preset,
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


@pytest.mark.parametrize("preset", ["default", "hip"])
def test_a_host_case_that_asks_for_a_device_fails_the_gate(
    calls: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    preset: str,
) -> None:
    """The host run sees no card, though the caller's environment names one,
    so a case that is not ignored and asks for a device fails it; the device
    run sees the card as the caller does."""
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        monkeypatch.setenv(variable, "0")
    assert _tier4(monkeypatch, tmp_path, devices=1, preset=preset).rc == 0
    monkeypatch.setenv("PLANT_ASKS", "1")
    result = _tier4(monkeypatch, tmp_path, devices=1, preset=preset)
    assert result.rc == 101
    assert result.counts == (3, 1, 0)
    err = capsys.readouterr().err
    assert "push:   failed fb-core-gpu tests/host/main.rs::parses::b" in err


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


# A stand-in `cargo` whose host run times each case beside its neighbours:
# fb-steps' tests/host is 200 gate-set cases read as 1.3 s each, and one
# slow case, PLANT_SLOW, which returns at once under
# FREE_BREAKFAST_FAST_TESTS; fb-cc has a target of the same name. On one
# thread a case of fb-steps' takes PLANT_ALONE seconds, or with
# PLANT_ALONE `dies` the binary ends after its first. A call goes to
# PLANT_CALLS as in the stand-in above, with the arguments before `--` that
# select a target.
_PARALLEL_CARGO = """
import json, os, sys
args = sys.argv[1:]
if args[0] != "test" or "--no-run" in args:
    sys.exit(0)
at = args.index("--") if "--" in args else len(args)
head, tail = args[:at], args[at + 1:]
target = head[head.index("--test"):] if "--test" in head else []
with open(os.environ["PLANT_CALLS"], "a") as f:
    held = "held" if os.path.exists(os.environ["PLANT_HELD"]) else "free"
    f.write(" ".join([held, *target, *tail]) + "\\n")
if held == "free" and os.environ.get("HIP_VISIBLE_DEVICES") != "-1":
    sys.exit("the card is visible with no card held")
alone, slow = os.environ["PLANT_ALONE"], os.environ["PLANT_SLOW"]
one = "--test-threads=1" in tail
fast = "FREE_BREAKFAST_FAST_TESTS" in os.environ
for package, exe in (("fb-cc", "/t/deps/host-0123abcd"),
                     ("fb-steps", "/t/deps/host-4567abcd")):
    print(json.dumps({"reason": "compiler-artifact", "executable": exe,
                      "target": {"kind": ["test"], "name": "host"},
                      "package_id": f"path+file:///ws/x#{package}@0.1.0"}))
    print(f"     Running tests/host/main.rs ({exe})")
    if "--ignored" in tail:
        continue
    if package == "fb-cc":
        print("test plans::case_0 ... ok <9.000s>")
        continue
    print(f"test plans::{slow} ... ok <{0 if fast else 70}.000s>")
    for i in range(200):
        took = "0.190" if alone == "dies" else alone
        print(f"test plans::case_{i} ... ok <{took if one else '1.300'}s>")
        if one and alone == "dies":
            sys.exit(101)
"""

_HOST = "cargo fb-steps tests/host/main.rs"


def _parallel(
    calls: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alone: str,
    options: gates.Tier4Options,
) -> gates.Tier4Result:
    """cargo_tier4 over _PARALLEL_CARGO, one device seen."""
    cargo = tmp_path / "bin" / "cargo"
    cargo.write_text(f"#!{sys.executable}\n{_PARALLEL_CARGO}")
    slow, representatives = gates.load_metrics().slow_case_list(
        (_ROOT / "docs" / "testing.md").read_text()
    )
    monkeypatch.setenv("PLANT_SLOW", min(slow - representatives))
    monkeypatch.setenv("PLANT_ALONE", alone)
    monkeypatch.setattr(gates, "tier4_crates", lambda files: ["fb-cc", "fb-steps"])
    monkeypatch.setattr(gates, "case_runner_env", dict)
    monkeypatch.setattr(gates, "device_probe", lambda _b: (2, "2 device(s) visible"))
    cfg, files = {"GPU_HIP_PRESETS": "hip"}, ["steps/src/lib.rs"]
    log = tmp_path / "t4.log"
    return gates.cargo_tier4("push", cfg, "hip", files, "4", log, options)


@pytest.mark.parametrize(
    "alone, seconds",
    [
        ("0.190", None),
        ("0.000", None),
        # A regression: the cases grown to five times theirs, each still
        # under the per-case bar.
        ("0.950", 190),
        # A re-time that dies clears no case it did not time.
        ("dies", 259),
    ],
)
def test_a_host_binarys_budget_is_of_its_cases_one_thread_times(
    calls: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    alone: str,
    seconds: int | None,
) -> None:
    """A host run whose gate-set cases, timed beside each other, sum to
    260 s, over the 150 s: the binary's host cases are timed again on one
    thread, with no card held, and the budget's warning reads those."""
    options = gates.Tier4Options(stats=True, baseline=None)
    result = _parallel(calls, tmp_path, monkeypatch, alone, options)
    assert result.rc == 0
    assert calls.read_text().splitlines() == [
        "free",
        "held --test-threads=1 --ignored",
        "free --test host --test-threads=1",
    ]
    said = capsys.readouterr()
    assert f"tier 4 re-time: {_HOST}: " in said.out
    assert ("; the re-time exited 101" in said.out) == (alone == "dies")
    warning = f"WARNING tier 4: {_HOST}'s gate-set cases took"
    if seconds is None:
        assert "WARNING" not in said.err
        assert result.stats["slow"]["binaries"] == []
    else:
        assert f"{warning} {seconds}s, over its 150 s budget" in said.err
        assert result.stats["slow"]["binaries"] == [_HOST]


def test_the_nights_record_has_a_retimed_host_cases_one_thread_time(
    calls: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The night's record carries the re-timed binary's one-thread times,
    which the binary budget and the bar read; its slow case, which
    returned at once in the re-time, keeps the run's, and so does a binary
    within its budget, one with a target of the same name included."""
    options = gates.Tier4Options(fast=False, cases=True)
    result = _parallel(calls, tmp_path, monkeypatch, "0.190", options)
    seconds = {c["name"]: c["seconds"] for c in result.cases}
    steps = "fb-steps tests/host/main.rs::plans::"
    assert len(result.cases) == len(seconds) == 202
    assert {seconds[f"{steps}case_{i}"] for i in range(200)} == {0.19}
    assert seconds[steps + os.environ["PLANT_SLOW"]] == 70.0
    assert seconds["fb-cc tests/host/main.rs::plans::case_0"] == 9.0
    text = (_ROOT / "docs" / "testing.md").read_text()
    assert gates.load_metrics().over_budget({"cases": result.cases}, text) == []


def test_a_host_binary_within_its_budget_is_not_timed_again(
    calls: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metrics = gates.load_metrics()
    monkeypatch.setattr(metrics, "BINARY_BUDGET", 300.0)
    monkeypatch.setattr(gates, "load_metrics", lambda: metrics)
    options = gates.Tier4Options(stats=True, baseline=None)
    assert _parallel(calls, tmp_path, monkeypatch, "0.190", options).rc == 0
    assert calls.read_text().splitlines() == ["free", "held --test-threads=1 --ignored"]
