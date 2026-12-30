"""The push gate's `tier4` commit status (docs/testing.md "Gates"):
its state and description from a canned gate result, its `gh api` call
through a stand-in `gh` on PATH, and a post that fails, waits or is turned
off leaving the gate's exit code alone. Nothing here builds, needs a GPU,
or talks to GitHub."""

from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_gate_status", _ROOT / "devtools" / "test.py")
metrics = _load("devtools_metrics_for_gate_status", _ROOT / "devtools" / "metrics.py")

_SHA = "0123456789abcdef0123456789abcdef01234567"
_CFG = {
    "SLOW_TIER_REPORTS": "",
    "BUILD_JOBS": "4",
    "CMAKE_PRESET": "default",
    "GPU_HIP_PRESETS": "hip",
    "METRICS_HOST": "box",
    "METRICS_WORKTREE": ".claude/worktrees/metrics",
    "PRIMARY_ROOT": "",
}
_SKIPPED = [
    "chain_device tests/chain_device.rs: tier5_two -- tier 5: needs two GPUs",
]


def _stats(skipped: list[str] = _SKIPPED, crates: list[str] | None = None) -> dict:
    """What cargo_tier4 hands back once its test run ran."""
    return {
        "build": None,
        "tier4": {
            "crates": crates or ["fb-scf"],
            "path": "scf/gpu/src/diis.rs",
            "seconds": 41.9,
            "binaries": [
                {
                    "binary": "cargo fb-scf tests/chain_device.rs",
                    "package": "fb-scf",
                    "cases": 21,
                    "seconds": 41.07,
                }
            ],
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


def _status(files, rc=0, stats=None, counts=(21, 0, 1)):
    return gates.gate_status(
        _CFG,
        "default",
        _SHA,
        "2026-12-11T10:00:00Z",
        files,
        gates.Tier4Result(rc, gates.Counts(*counts), stats=stats or {}),
    )


_RUN = "NVIDIA GeForce RTX 3080 default: fb-scf: {counts}, 42s run; not run: tier5_two"


def test_the_three_states_payloads_from_a_canned_gate_result(
    monkeypatch: pytest.MonkeyPatch, stub_metrics
) -> None:
    rust = ["scf/gpu/src/diis.rs"]
    # Tier 4 ran and passed: push_record's fields and the counts.
    assert _status(rust, 0, _stats()) == (
        "success",
        _RUN.format(counts="21 passed, 0 failed, 1 ignored"),
    )
    # Tier 4 ran and failed.
    assert _status(rust, 101, _stats(), (20, 1, 1)) == (
        "failure",
        _RUN.format(counts="20 passed, 1 failed, 1 ignored"),
    )
    # Clippy, rustdoc or the build failed: no test ran.
    state, text = _status(rust, 101)
    assert state == "failure"
    assert text.startswith("default: tier 4 failed before its tests (exit 101)")
    # A push with no workspace path.
    assert _status(["devtools/test.py"]) == (
        "success",
        "tier 4 not run: no workspace path changed",
    )
    # A workspace path that selects no crate that links (docs/ only).
    monkeypatch.setattr(gates, "tier4_crates", lambda files: [])
    assert _status(["docs/testing.md"]) == (
        "success",
        "tier 4 not run: no crate that links (docs/testing.md)",
    )
    # Tier 4 skipped itself whole (no cargo, no cmake): no status at all.
    monkeypatch.setattr(gates, "tier4_crates", lambda files: ["fb-scf"])
    assert _status(rust) is None


def test_a_long_description_is_cut_to_what_github_keeps(stub_metrics) -> None:
    skipped = [
        f"device tests/device.rs: case_{i} -- tier 4: needs a GPU" for i in range(40)
    ]
    crates = [f"fb-crate-{i}" for i in range(7)]
    state, text = _status(["Cargo.lock"], 0, _stats(skipped, crates), (3, 0, 40))
    assert state == "success"
    assert len(text) == gates.STATUS_LENGTH
    assert text.startswith(
        "NVIDIA GeForce RTX 3080 default: 7 crates: 3 passed, 0 failed, 40 ignored"
    )
    assert text.endswith("…")


# --- the post ---------------------------------------------------------------

_FAKE_GH = """#!/bin/sh
printf '%s\\n' "$@" >> "$FAKE_GH_LOG"
echo --- >> "$FAKE_GH_LOG"
n=$(cat "$FAKE_GH_COUNT" 2>/dev/null || echo 0)
echo $((n + 1)) > "$FAKE_GH_COUNT"
case "$FAKE_GH_MODE" in
  ok) echo '{"state":"success"}' ;;
  denied)
    echo '{"message":"Resource not accessible by personal access token"}'
    echo 'gh: Resource not accessible by personal access token (HTTP 403)' >&2
    exit 1 ;;
  never|missing)
    if [ "$FAKE_GH_MODE" = never ] || [ "$n" -lt 2 ]; then
      echo '{"message":"No commit found for SHA: x"}'
      echo 'gh: No commit found for SHA: x (HTTP 422)' >&2
      exit 1
    fi
    echo '{"state":"success"}' ;;
esac
"""


@pytest.fixture
def fake_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A `gh` on PATH that logs its argv to the returned file and answers
    as FAKE_GH_MODE says: `ok`, `denied` (a 403), `missing` (a 422 for
    a commit GitHub lacks, twice, then ok) or `never` (that 422 always)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(_FAKE_GH)
    gh.chmod(0o755)
    calls = tmp_path / "gh-calls"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GH_LOG", str(calls))
    monkeypatch.setenv("FAKE_GH_COUNT", str(tmp_path / "gh-count"))
    monkeypatch.setenv("FAKE_GH_MODE", "ok")
    monkeypatch.delenv("FB_GATE_STATUS", raising=False)
    return calls


def _calls(log: Path) -> list[list[str]]:
    if not log.exists():
        return []
    return [c.strip("\n").split("\n") for c in log.read_text().split("---\n") if c]


def _hooked(monkeypatch: pytest.MonkeyPatch) -> None:
    """As pre-commit's pre-push stage runs the gate, the head stood in for."""
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("PRE_COMMIT", "1")
    monkeypatch.setenv("PRE_COMMIT_TO_REF", "refs/heads/topic")
    monkeypatch.setattr(gates, "pushed_head", lambda env: _SHA)


def _push(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rc: int, files=None) -> int:
    """The push gate over one Rust file with tier 4 stood in for: it
    returns `rc`, `stats` and `counts` as a run would."""
    files = files or ["scf/gpu/src/diis.rs"]
    monkeypatch.setattr(gates, "changed_files", lambda _env: files)
    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc1234", ""))
    monkeypatch.setattr(gates, "record_push", lambda *_a: None)

    def tier4(tag, cfg, preset, f, jobs, log, options):
        counts = gates.Counts(21, 0, 1) if rc == 0 else gates.Counts(20, 1, 1)
        return gates.Tier4Result(rc, counts, stats=_stats())

    monkeypatch.setattr(gates, "cargo_tier4", tier4)
    cfg = dict(_CFG, SLOW_TIER_REPORTS=str(tmp_path / "reports"))
    return gates.cmd_push(gates.parse(["push", "--preset", "default"]), cfg)


@pytest.mark.parametrize("rc", [0, 101])
def test_the_gate_posts_its_status_on_the_head_after_its_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_gh: Path,
    stub_metrics,
    rc: int,
) -> None:
    _hooked(monkeypatch)
    assert _push(monkeypatch, tmp_path, rc) == rc
    state = "success" if rc == 0 else "failure"
    [call] = _calls(fake_gh)
    assert call[:4] == [
        "api",
        "-X",
        "POST",
        f"repos/{{owner}}/{{repo}}/statuses/{_SHA}",
    ]
    fields = dict(f.split("=", 1) for f in call[5::2])
    assert call[4::2] == ["-f"] * 3
    assert (fields["state"], fields["context"]) == (state, "tier4")
    assert fields["description"].startswith("NVIDIA GeForce RTX 3080 default: fb-scf")
    captured = capsys.readouterr()
    posted = f"push: status: tier4 {state} on {_SHA[:12]}: {fields['description']}"
    if rc == 0:
        assert captured.out.index("test.py push PASS") < captured.out.index(posted)
    else:
        # The FAIL line is stderr's; the post is stdout's, after it.
        assert f"test.py push FAIL(rc={rc})" in captured.err
        assert posted in captured.out


@pytest.mark.parametrize("rc", [0, 101])
def test_a_refused_post_is_a_line_and_leaves_the_exit_code_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_gh: Path,
    stub_metrics,
    rc: int,
) -> None:
    _hooked(monkeypatch)
    monkeypatch.setenv("FAKE_GH_MODE", "denied")
    assert _push(monkeypatch, tmp_path, rc) == rc
    state = "success" if rc == 0 else "failure"
    assert (
        f"push: status: tier4 {state} not posted on {_SHA[:12]}: gh: Resource not"
        " accessible by personal access token (HTTP 403) (the token needs"
        " statuses=write)" in capsys.readouterr().err
    )


def test_no_gh_or_a_broken_status_leaves_the_exit_code_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stub_metrics,
) -> None:
    _hooked(monkeypatch)
    monkeypatch.delenv("FB_GATE_STATUS", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert _push(monkeypatch, tmp_path, 0) == 0
    assert "push: status: tier4 success not posted on" in capsys.readouterr().err

    def broken(*_a):
        raise RuntimeError("no metrics.py")

    monkeypatch.setattr(gates, "load_metrics", broken)
    assert _push(monkeypatch, tmp_path, 101) == 101
    assert (
        "push: status: not posted: RuntimeError: no metrics.py"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "hooked, env, why",
    [
        (True, {"FB_GATE_STATUS": "0"}, "not posted (FB_GATE_STATUS=0)"),
        (False, {}, "not posted (run by hand, not by git push)"),
    ],
)
def test_off_or_by_hand_posts_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_gh: Path,
    stub_metrics,
    hooked: bool,
    env: dict[str, str],
    why: str,
) -> None:
    if hooked:
        _hooked(monkeypatch)
    else:
        for name in list(os.environ):
            if name.startswith(("GIT_", "PRE_COMMIT")):
                monkeypatch.delenv(name)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert _push(monkeypatch, tmp_path, 0) == 0
    assert f"push: status: {why}" in capsys.readouterr().out
    assert _calls(fake_gh) == []


def test_pr_posts_nothing() -> None:
    """`pr` tests an uncommitted tree: no commit to carry a status."""
    assert "post_gate_status" not in inspect.getsource(gates.cmd_pr)
    [caller] = [
        name
        for name, fn in inspect.getmembers(gates, inspect.isfunction)
        if fn.__module__.startswith("testpy.")
        and "post_gate_status(" in inspect.getsource(fn)
        and name != "post_gate_status"
    ]
    assert caller == "cmd_push"


def test_a_head_github_lacks_yet_is_posted_once_it_lands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_gh: Path,
    stub_metrics,
) -> None:
    """The pre-push hook runs before the push: the gate hands the post to
    a detached child (post_later), which retries until the commit lands."""
    _hooked(monkeypatch)
    monkeypatch.setenv("FAKE_GH_MODE", "missing")
    later: list[tuple] = []
    monkeypatch.setattr(gates, "post_later", lambda *a: later.append(a))
    assert _push(monkeypatch, tmp_path, 0) == 0
    [(commit, state, text, log)] = later
    assert (commit, state) == (_SHA, "success")
    assert "once GitHub has it, posted in the background" in capsys.readouterr().out
    # What the child runs: two more refusals, then the post.
    monkeypatch.setattr(gates, "STATUS_POLL", 0.0)
    gates.wait_and_post(commit, state, text, log)
    assert len(_calls(fake_gh)) == 3
    assert f"push: status: tier4 success on {_SHA[:12]}" in log.read_text()


def test_a_head_that_never_lands_is_given_up_on_in_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_gh: Path
) -> None:
    monkeypatch.setenv("FAKE_GH_MODE", "never")
    monkeypatch.setattr(gates, "STATUS_WAIT", 0.0)
    log = tmp_path / "status.log"
    gates.wait_and_post(_SHA, "success", "x", log)
    assert (
        f"push: status: tier4 success not posted on {_SHA[:12]}: no commit found"
        in log.read_text()
    )


def test_post_later_detaches_and_returns_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_gh: Path
) -> None:
    """The child holds none of the hook's output open, so a reader of it
    (pre-commit) sees its end while the child still waits: here two 422s,
    a 1 s poll after each, which the parent's run does not wait out. The
    poll is set where wait_and_post reads it, the package's push module."""
    monkeypatch.setenv("FAKE_GH_MODE", "missing")
    log = tmp_path / "status.log"
    test_py = str(_ROOT / "devtools" / "test.py")
    script = "\n".join(
        [
            "import importlib.util, pathlib",
            f"spec = importlib.util.spec_from_file_location('g', {test_py!r})",
            "g = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(g)",
            "g.testpy.push.STATUS_POLL = 1.0",
            f"g.post_later({_SHA!r}, 'success', 'x', pathlib.Path({str(log)!r}))",
            "print('parent done')",
        ]
    )
    begin = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    # The child sleeps its two polls whatever else it does. A parent that
    # waits it out takes as long; one that does not takes only its own
    # start-up, and the rest of the two polls is the bound's margin.
    assert time.monotonic() - begin < 2.0
    assert proc.stdout == "parent done\n"
    # The child posts on its own clock; wait on the log it writes.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not log.exists():
        time.sleep(0.1)
    assert f"push: status: tier4 success on {_SHA[:12]}" in log.read_text()
