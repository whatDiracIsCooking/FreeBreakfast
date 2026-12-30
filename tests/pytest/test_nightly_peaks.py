"""The nightly's case times and peaks: devtools/case_runner.py, the
runner each recorded cargo test binary runs under, run on stand-in
executables; test.py's Peaks reading what it wrote; and `test.py
slow-cases`, the slow-case check, over a record in a stand-in `metrics`
worktree. Nothing here builds or needs a GPU."""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_RUNNER = _ROOT / "devtools" / "case_runner.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_peaks", _ROOT / "devtools" / "test.py")
# The checkout's Rust function names, read once a module (a worker's
# process): the scan is every tracked `.rs`, and no case here changes one.
_tree_functions = functools.cache(gates.tree_functions)


@pytest.fixture(autouse=True)
def tree_scanned_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """`tree_functions` answers from the module's one scan, a set of the
    caller's own."""
    monkeypatch.setattr(gates, "tree_functions", lambda: set(_tree_functions()))


# A stand-in test binary: prints what it was given, holds _HELD bytes with
# every page written, and exits with the status its first argument names (a
# negative one, by that signal). It pins itself to one CPU first, so every
# page of the held block is faulted, and counted, on that CPU (see _rss_bar).
_HELD = 64 * 1024 * 1024
_BINARY = """
import json, os, signal, sys
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
page = os.sysconf("SC_PAGE_SIZE")
held = bytearray(HELD)
held[::page] = b"\\x01" * len(range(0, HELD, page))
print(json.dumps({
    "args": sys.argv[1:],
    "bootstrap": os.environ.get("RUSTC_BOOTSTRAP"),
    "doctest": os.environ.get("RUSTDOC_DOCTEST_BIN_PATH"),
    "log": os.environ.get("FB_CASE_RUNNER_LOG"),
}))
sys.stdout.flush()
code = int(sys.argv[1])
if code < 0:
    os.kill(os.getpid(), -code)
sys.exit(code)
""".replace("HELD", str(_HELD))


def _binary(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{_BINARY}")
    path.chmod(0o755)
    return path


def _run(exe: Path, code: int, log: Path) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(_RUNNER), str(exe), str(code), "--test-threads=1"],
        env={"FB_CASE_RUNNER_LOG": str(log), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, json.loads(proc.stdout.splitlines()[0])


def test_a_cargo_test_target_is_timed_and_measured(tmp_path: Path) -> None:
    exe = _binary(tmp_path / "target/debug/deps/hessian_device-0123456789abcdef")
    log = tmp_path / "rss.jsonl"
    rc, seen = _run(exe, 0, log)
    assert rc == 0
    # libtest's case times, unlocked for this process alone.
    assert seen["args"] == [
        "0",
        "--test-threads=1",
        "-Z",
        "unstable-options",
        "--report-time",
    ]
    assert seen["bootstrap"] == "1"
    assert seen["log"] is None
    [line] = [json.loads(x) for x in log.read_text().splitlines()]
    assert line["binary"] == "hessian_device"
    assert line["maxrss_kib"] >= _rss_bar()


def _rss_bar() -> int:
    """The least peak, in KiB, the kernel can report for a process that held
    _HELD bytes, every page written on one CPU.

    ru_maxrss is the mm's resident count, and Linux keeps that count per
    CPU: since 6.2 a percpu_counter that folds a CPU's delta into the total
    once it reaches the batch, max(32, 2 * online CPUs) pages, and before
    6.2 a per-task cache flushed every 64 faults. A reading therefore lags
    the truth by less than one batch on the CPU that faulted the pages, and
    the interpreter's own pages, faulted across CPUs, may not show at all:
    on a 64-CPU, 64 KiB-page box (the GH200) the batch is 128 pages, 8 MiB,
    a bare interpreter reads 0 and this stand-in reads exactly 65536 KiB,
    a multiple of the batch. So the bar is the held size less one
    batch short of a page; on x86-64 (4 KiB pages) that is at most
    max(64, 2 * CPUs) * 4 KiB under 64 MiB, which the interpreter's ~10 MiB
    covers anyway."""
    page_kib = os.sysconf("SC_PAGE_SIZE") // 1024
    batch = max(64, 2 * (os.cpu_count() or 1))
    return _HELD // 1024 - (batch - 1) * page_kib


def test_a_doc_test_runs_as_given_each_case_in_its_own_process(
    tmp_path: Path,
) -> None:
    exe = _binary(tmp_path / "rustdoctestXYZ/rust_out")
    log = tmp_path / "rss.jsonl"
    rc, seen = _run(exe, 0, log)
    assert rc == 0
    assert seen["args"] == ["0", "--test-threads=1"]
    assert seen["bootstrap"] is None
    assert seen["doctest"] == str(exe)
    assert json.loads(log.read_text())["binary"] == "doc-tests"


def test_the_binarys_status_is_the_runners(tmp_path: Path) -> None:
    exe = _binary(tmp_path / "target/debug/deps/t-0123456789abcdef")
    assert _run(exe, 101, tmp_path / "rss.jsonl")[0] == 101
    # A signal N is 128 + N, as a shell reports it; still measured.
    assert _run(exe, -15, tmp_path / "rss.jsonl")[0] == 143
    assert len((tmp_path / "rss.jsonl").read_text().splitlines()) == 2


def test_peaks_rss_is_the_largest_process(tmp_path: Path) -> None:
    log = tmp_path / "rss.jsonl"
    peaks = gates.Peaks("cuda", log, None)
    assert peaks.rss() is None
    assert peaks.device() is None
    log.write_text(
        '{"binary": "a", "maxrss_kib": 2048}\n'
        "not json\n"
        '{"binary": "b", "maxrss_kib": 3174}\n'
        '{"binary": "c", "maxrss_kib": 100}\n'
    )
    assert peaks.rss() == {"mib": 3.1, "binary": "b"}


# --- test.py slow-cases ------------------------------------------------------


_GPU = "fb-core-gpu src/lib.rs::device::tests::"


def _record(**change) -> dict:
    record = {
        "schema": 2,
        "kind": "nightly",
        "started": "2026-12-03T02:30:00Z",
        "host": "box",
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "preset": "default",
        "cases": [
            {
                "name": _GPU + "trsm_matches_a_host_solve",
                "binary": "cargo fb-core-gpu src/lib.rs",
                "status": "pass",
                "seconds": 30.0,
            },
            {
                "name": _GPU + "cholesky_matches_a_host_factor",
                "binary": "cargo fb-core-gpu src/lib.rs",
                "status": "pass",
                "seconds": 4.0,
            },
            {
                "name": "fb-steps tests/scf_device.rs::a_new_slow_case",
                "binary": "cargo fb-steps tests/scf_device.rs",
                "status": "pass",
                "seconds": 2.5,
            },
        ],
    }
    record.update(change)
    return record


def _slow_cases(tmp_path: Path, record: dict, *argv: str) -> int:
    runs = tmp_path / "metrics" / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "2026-12.jsonl").write_text(json.dumps(record) + "\n")
    cfg = {
        "PRIMARY_ROOT": str(tmp_path),
        "METRICS_WORKTREE": "metrics",
        "METRICS_HOST": "box",
    }
    return gates.cmd_slow_cases(gates.parse(["slow-cases", *argv]), cfg)


def test_slow_cases_names_a_gate_set_case_over_the_bar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Against docs/testing.md's own list: trsm is nightly-only, cholesky
    its family's representative, and the third is neither."""
    defined = gates.tree_functions() | {"a_new_slow_case"}
    monkeypatch.setattr(gates, "tree_functions", lambda: defined)
    assert _slow_cases(tmp_path, _record()) == 1
    out = capsys.readouterr().out
    assert "1 gate-set case(s) over 1.5 s" in out
    assert "2.50s  fb-steps tests/scf_device.rs::a_new_slow_case" in out
    assert "trsm" not in out and "cholesky" not in out
    assert _slow_cases(tmp_path, _record(), "--bar", "3") == 0


def test_slow_cases_without_a_timed_record_cannot_say(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _slow_cases(tmp_path, _record(schema=1)) == 2
    assert _slow_cases(tmp_path, _record(host="vm")) == 2
    assert "carries case times" in capsys.readouterr().err


def test_slow_cases_passes_over_a_case_the_tree_no_longer_defines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A case renamed or removed since the record is no case to move: the
    check names only what this checkout defines."""
    assert "a_new_slow_case" not in gates.tree_functions()
    assert "trsm_matches_a_host_solve" in gates.tree_functions()
    assert _slow_cases(tmp_path, _record()) == 0
    assert "0 gate-set case(s) over 1.5 s" in capsys.readouterr().out


def _heavy(count: int, seconds: float, package: str = "fb-steps") -> list[dict]:
    """`count` gate-set cases of `seconds` each in one binary of `package`,
    each a function this checkout defines (the check passes over one it
    does not) and the "Slow cases" list does not name."""
    doc = (gates.REPO_ROOT / "docs" / "testing.md").read_text()
    slow = gates.load_metrics().slow_case_list(doc)[0]
    defined = sorted(gates.tree_functions() - slow)[:count]
    return [
        {
            "name": f"{package} tests/device/main.rs::{fn}",
            "binary": f"cargo {package} tests/device/main.rs",
            "status": "pass",
            "seconds": seconds,
        }
        for fn in defined
    ]


def test_slow_cases_names_a_binary_over_its_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A binary whose gate-set cases sum over 150 s, none of them over the
    bar, exits 1 and is named with its sum; one under is not."""
    assert _slow_cases(tmp_path, _record(cases=_heavy(110, 1.4))) == 1
    out = capsys.readouterr().out
    assert "0 gate-set case(s) over 1.5 s" in out
    assert "1 test binary(ies) whose gate-set cases sum over their budget" in out
    assert "  154.00s over 150 s  cargo fb-steps tests/device/main.rs" in out
    assert out.count("     1.40s  fb-steps tests/device/main.rs::") == 5
    assert _slow_cases(tmp_path, _record(cases=_heavy(100, 1.4))) == 0
    out = capsys.readouterr().out
    assert "0 test binary(ies) whose gate-set cases sum over their budget" in out
    assert "(150 s, 200 s a method crate's)" in out
    assert "cargo fb-steps tests/device/main.rs" not in out


def test_slow_cases_holds_a_method_crates_binary_to_its_own_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """fb-mcscf's binary at 180 s is within its 200 s and at 210 s is named
    with it; fb-steps' at 160 s is over its 150 s."""
    assert _slow_cases(tmp_path, _record(cases=_heavy(120, 1.5, "fb-mcscf"))) == 0
    assert "cargo fb-mcscf" not in capsys.readouterr().out
    assert _slow_cases(tmp_path, _record(cases=_heavy(140, 1.5, "fb-mcscf"))) == 1
    out = capsys.readouterr().out
    assert "  210.00s over 200 s  cargo fb-mcscf tests/device/main.rs" in out
    assert _slow_cases(tmp_path, _record(cases=_heavy(128, 1.25, "fb-steps"))) == 1
    out = capsys.readouterr().out
    assert "  160.00s over 150 s  cargo fb-steps tests/device/main.rs" in out


def test_slow_report_counts_the_cases_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The night's check says how many cases it named, which fails the night
    (test_coverage_floor.py's test_a_slow_case_fails_the_night_and_is_named)."""
    defined = gates.tree_functions() | {"a_new_slow_case"}
    monkeypatch.setattr(gates, "tree_functions", lambda: defined)
    log = tmp_path / "night.log"
    assert gates.slow_report(_record(), "nightly", log) == 1
    assert "2.50s  fb-steps tests/scf_device.rs::a_new_slow_case" in log.read_text()
    assert gates.slow_report(_record(cases=[]), "nightly", log) == 0
    assert gates.slow_report(_record(cases=_heavy(110, 1.4)), "nightly", log) == 1
    assert "154.00s over 150 s  cargo fb-steps tests/device/main.rs" in (
        log.read_text()
    )
