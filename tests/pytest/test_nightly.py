"""devtools/test.py nightly: its arguments, the clean checkout (in throwaway
repositories under tmp_path), the record's host identity, the card wait, the
systemd units, and a reduced run. Nothing here builds, needs a GPU, or reads
this checkout's history."""

from __future__ import annotations

import fcntl
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_DATA = Path(__file__).resolve().parent / "data" / "metrics"
_UNITS = _ROOT / "devtools" / "systemd"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gates = _load("devtools_test_py_for_nightly", _ROOT / "devtools" / "test.py")
metrics = _load("devtools_metrics_for_nightly", _ROOT / "devtools" / "metrics.py")


def _clean_env(**extra: str) -> dict[str, str]:
    # The pre-push hook exports GIT_DIR and PRE_COMMIT_*; a test that runs git
    # under them acts on this checkout's own repository.
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }
    env.update(extra)
    return env


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("GIT_", "PRE_COMMIT")):
            monkeypatch.delenv(name)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


# --- arguments --------------------------------------------------------------


def test_nightly_defaults() -> None:
    args = gates.parse(["nightly"])
    assert args.gate == "nightly"
    assert args.rev == "origin/main" and args.preset is None
    assert not args.in_checkout


def test_config_carries_the_nightly_settings() -> None:
    cfg = gates.read_config(_clean_env())
    assert cfg["NIGHTLY_WORKTREE"] == ".claude/worktrees/nightly"


def test_full_env_drops_the_fast_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FREE_BREAKFAST_FAST_TESTS", "1")
    assert "FREE_BREAKFAST_FAST_TESTS" not in gates.full_env()
    assert gates.fast_env()["FREE_BREAKFAST_FAST_TESTS"] == "1"


# --- the clean checkout ------------------------------------------------------


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A primary checkout with two commits on main, ignoring build/ and
    .claude/worktrees/ as this tree's .gitignore does."""
    r = tmp_path / "main"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "config", "user.email", "t@example.com")
    _git(r, "config", "user.name", "t")
    _git(r, "config", "commit.gpgsign", "false")
    # No detached auto-maintenance: its .git/objects/maintenance.lock comes and
    # goes under a copytree of this repository.
    _git(r, "config", "maintenance.auto", "false")
    _git(r, "config", "gc.auto", "0")
    (r / ".gitignore").write_text("build/\n.claude/worktrees/\n")
    (r / "src.txt").write_text("one\n")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "one")
    (r / "src.txt").write_text("two\n")
    _git(r, "commit", "-q", "-am", "two")
    return r


def test_first_checkout_is_made_detached_at_the_rev(repo: Path) -> None:
    wt = repo / ".claude" / "worktrees" / "nightly"
    before = (_git(repo, "status", "--porcelain"), _git(repo, "rev-parse", "HEAD"))
    sha = gates.nightly_checkout(repo, wt, "main~1")
    assert sha == _git(repo, "rev-parse", "main~1")
    assert _git(wt, "rev-parse", "HEAD") == sha
    assert (wt / "src.txt").read_text() == "one\n"
    # Detached: no branch of the primary checkout is held.
    assert subprocess.run(
        ["git", "-C", str(wt), "symbolic-ref", "-q", "HEAD"],
        env=_clean_env(),
        check=False,
    ).returncode
    assert (
        _git(repo, "status", "--porcelain"),
        _git(repo, "rev-parse", "HEAD"),
    ) == before


def test_a_later_night_resets_everything_but_the_ignored(repo: Path) -> None:
    wt = repo / ".claude" / "worktrees" / "nightly"
    gates.nightly_checkout(repo, wt, "main~1")
    (wt / "src.txt").write_text("edited\n")
    (wt / "stray.txt").write_text("untracked\n")
    (wt / "build").mkdir()
    (wt / "build" / "warm.o").write_text("object\n")
    sha = gates.nightly_checkout(repo, wt, "main")
    assert sha == _git(repo, "rev-parse", "main")
    assert (wt / "src.txt").read_text() == "two\n"
    assert not (wt / "stray.txt").exists()
    assert (wt / "build" / "warm.o").is_file()
    assert _git(wt, "status", "--porcelain") == ""


def test_a_deleted_checkout_is_remade(repo: Path) -> None:
    wt = repo / ".claude" / "worktrees" / "nightly"
    gates.nightly_checkout(repo, wt, "main")
    shutil.rmtree(wt)
    assert gates.nightly_checkout(repo, wt, "main") == _git(repo, "rev-parse", "main")


def test_an_unknown_rev_is_refused(repo: Path) -> None:
    with pytest.raises(gates.NightlyError, match="rev-parse"):
        gates.nightly_checkout(repo, repo / "wt", "no-such-ref")


def test_an_unrelated_directory_is_refused(repo: Path) -> None:
    wt = repo / ".claude" / "worktrees" / "nightly"
    wt.mkdir(parents=True)
    (wt / "mine.txt").write_text("keep\n")
    with pytest.raises(gates.NightlyError, match="not a worktree"):
        gates.nightly_checkout(repo, wt, "main")
    assert (wt / "mine.txt").read_text() == "keep\n"


def test_another_repositorys_worktree_is_refused(repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    shutil.copytree(repo, other)
    wt = repo / ".claude" / "worktrees" / "nightly"
    _git(other, "worktree", "add", "-q", "--detach", str(wt), "main")
    with pytest.raises(gates.NightlyError, match="another repository"):
        gates.nightly_checkout(repo, wt, "main")


# --- the record's host -------------------------------------------------------


def _dmi(tmp_path: Path, **fields: str) -> Path:
    d = tmp_path / "dmi"
    d.mkdir()
    for name, value in fields.items():
        (d / name).write_text(value + "\n")
    return d


def test_host_is_the_board(tmp_path: Path) -> None:
    dmi = _dmi(
        tmp_path,
        board_vendor="ASUSTeK COMPUTER INC.",
        board_name="ROG CROSSHAIR VIII DARK HERO",
        sys_vendor="ASUS",
        product_name="System Product Name",
    )
    assert metrics.host_name(None, dmi) == (
        "ASUSTeK COMPUTER INC. ROG CROSSHAIR VIII DARK HERO"
    )
    # The same on every call: nothing in it is the container's.
    assert metrics.host_name("", dmi) == metrics.host_name(None, dmi)


def test_host_without_a_board_is_the_system(tmp_path: Path) -> None:
    dmi = _dmi(tmp_path, sys_vendor="QEMU", product_name="Standard PC (Q35)")
    assert metrics.host_name(None, dmi) == "QEMU Standard PC (Q35)"


def test_host_override_wins(tmp_path: Path) -> None:
    dmi = _dmi(tmp_path, board_vendor="V", board_name="B")
    assert metrics.host_name("  lab-box ", dmi) == "lab-box"


def test_host_without_dmi_is_the_hostname(tmp_path: Path) -> None:
    import socket

    assert metrics.host_name(None, tmp_path / "absent") == socket.gethostname()


def test_config_has_metrics_host_empty_by_default() -> None:
    env = _clean_env()
    env.pop("METRICS_HOST", None)
    assert gates.read_config(env)["METRICS_HOST"] == ""
    assert gates.read_config(_clean_env(METRICS_HOST="x"))["METRICS_HOST"] == "x"


def test_a_record_defaults_to_host_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics, "host_name", lambda: "the-board")
    record = metrics.make_record(
        kind="nightly",
        started="2026-11-07T02:30:00Z",
        finished="2026-11-07T04:00:00Z",
        where=metrics.Where(
            commit="0" * 40,
            backend="cuda",
            preset="default",
            gpu={"name": None, "driver": None, "vram_mib": None},
            toolchain={},
        ),
        cases=[],
        result="pass",
    )
    assert record["host"] == "the-board"


# --- the card: a held one is waited for, never shared ------------------------


def test_nightly_waits_on_a_held_card(tmp_path: Path) -> None:
    """A Card is not entered while another process holds either lock file,
    and is entered once that holder exits."""
    cfg = dict(
        gates.read_config(_clean_env()),
        PRIMARY_ROOT=str(tmp_path),
        GPU_LOCK_DIR="locks",
        GPU_LOCK_PATH=str(tmp_path / "fj-{backend}.{index}.lock"),
        GPU_POLL_SECONDS="0.1",
        GPU_FOREIGN_VRAM_PCT="101",
    )
    (tmp_path / "locks").mkdir()
    # The holder's command writes `done` as its last act. flock(1) drops the
    # lock only after that command has exited (its descriptor closes when
    # flock(1) and any child sharing it have exited), so the file exists
    # before the lock is free, on every order of flock(1)'s release and its
    # own exit. Whether flock(1) has exited yet is no evidence either way.
    done = tmp_path / "done"
    holder = subprocess.Popen(
        [
            "flock",
            str(tmp_path / "locks" / "cuda.1.lock"),
            sys.executable,
            "-c",
            "import pathlib, sys, time; time.sleep(1.5);"
            " pathlib.Path(sys.argv[1]).write_text('done')",
            str(done),
        ]
    )
    # Until flock(1) holds it, the test would race the holder.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with (tmp_path / "locks" / "cuda.1.lock").open("w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
            except OSError:
                break
        time.sleep(0.02)
    start = time.monotonic()
    card = gates.Card("cuda", cfg)
    card.reading = lambda: ("?", "?")
    with card:
        assert done.exists(), "entered while the holder held the card"
    holder.wait()
    assert time.monotonic() - start > 0.5


# --- the systemd units --------------------------------------------------------


def test_the_service_runs_the_nightly_in_the_container() -> None:
    text = (_UNITS / "free-breakfast-nightly@.service").read_text()
    start = [line for line in text.splitlines() if line.startswith("ExecStart=")]
    assert len(start) == 1
    assert "devtools/devcontainer.sh" in start[0] and "--combined shell -c" in start[0]
    assert "devtools/test.py nightly" in start[0]
    # %f is the instance unescaped *with* its leading "/"; %I drops it, and the
    # root resolved against $HOME (exit 127).
    assert "Environment=FREE_BREAKFAST_ROOT=%f" in text
    assert not [ln for ln in text.splitlines() if "%I" in ln and not ln.startswith("#")]
    assert "Type=oneshot" in text


def test_the_timer_is_installable_and_nightly() -> None:
    text = (_UNITS / "free-breakfast-nightly@.timer").read_text()
    assert "OnCalendar=" in text and " *-*-* 02:30:00" in text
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
        dst = tmp_path / f"free-breakfast-nightly@{instance}.{kind}"
        shutil.copy(_UNITS / f"free-breakfast-nightly@.{kind}", dst)
        paths.append(str(dst))
    proc = subprocess.run(
        ["systemd-analyze", "verify", "--man=no", *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    # verify prints every parse problem, and exits 0 for some of them. It also
    # loads the host's own units and warns about theirs (a newer systemd on a
    # CI image), so only the lines naming ours count.
    ours = [
        line for line in proc.stderr.splitlines() if "free-breakfast-nightly" in line
    ]
    assert proc.returncode == 0 and not ours, proc.stderr


# --- the HIP leg --------------------------------------------------------


def _hip_cfg(tmp_path: Path) -> dict[str, str]:
    return {
        "GPU_HIP_PRESETS": "hip hip-asan ci-hip",
        "BUILD_JOBS": "8",
        "SLOW_TIER_REPORTS": str(tmp_path / "reports"),
        "METRICS_HOST": "",
        "PRIMARY_ROOT": str(tmp_path),
        "METRICS_WORKTREE": "m",
        "NIGHTLY_WORKTREE": ".claude/worktrees/nightly",
        "WEEKLY_WORKTREE": ".claude/worktrees/weekly",
    }


def test_the_hip_leg_files_under_its_own_title(tmp_path: Path) -> None:
    cfg = _hip_cfg(tmp_path)
    cuda = gates.issue_title(gates.parse(["nightly"]), cfg)
    hip = gates.issue_title(gates.parse(["nightly", "--preset", "hip"]), cfg)
    assert cuda == "Nightly fails on origin/main"
    # Its own title: a HIP pass must never close the CUDA night's issue.
    assert hip == gates.HIP_NIGHT_TITLE != cuda
    weekly = gates.parse(["weekly", "--preset", "hip"])
    assert gates.issue_title(weekly, cfg) == gates.WEEKLY_TITLE
    other = gates.parse(["nightly", "--preset", "hip", "--rev", "HEAD~1"])
    assert gates.issue_title(other, cfg) is None


@pytest.mark.parametrize(
    ("argv", "worktree"),
    [
        (["nightly"], "nightly"),
        (["nightly", "--preset", "hip"], "nightly-hip"),
        (["weekly", "--preset", "hip"], "weekly"),
    ],
)
def test_the_hip_leg_checks_out_in_its_own_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], worktree: str
) -> None:
    # The two legs may overlap: one must never reset the other's tree.
    seen: dict = {}

    def checkout(primary: Path, wt: Path, rev: str) -> str:
        seen["worktree"] = wt
        return "0" * 40

    monkeypatch.setattr(gates, "_git", lambda *a: "")
    monkeypatch.setattr(gates, "nightly_checkout", checkout)
    monkeypatch.setattr(
        gates.subprocess,
        "run",
        lambda cmd, **k: seen.update(cmd=cmd) or subprocess.CompletedProcess(cmd, 0),
    )
    assert gates.cmd_nightly(gates.parse(argv), _hip_cfg(tmp_path)) == 0
    assert seen["worktree"] == tmp_path / ".claude" / "worktrees" / worktree
    if "hip" in argv and argv[0] == "nightly":
        assert seen["cmd"][seen["cmd"].index("--preset") + 1] == "hip"
        title = seen["cmd"][seen["cmd"].index("--issue-title") + 1]
        assert title == gates.HIP_NIGHT_TITLE


def test_the_hip_legs_plan_is_tier_4_alone(tmp_path: Path) -> None:
    plan = gates.nightly_plan(
        gates.parse(["nightly", "--preset", "hip"]), _hip_cfg(tmp_path)
    )
    text = "\n".join(plan)
    assert "nightly-hip" in plan[0] and "the HIP leg" in plan[1]
    assert "tier 4 of every crate" in text and "hip card lock" in text
    assert "not run here: pytest, tiers 1 to 3, the cross-backend compile" in text
    assert "1. pytest" not in text and "coverage" not in text
    cuda = "\n".join(gates.nightly_plan(gates.parse(["nightly"]), _hip_cfg(tmp_path)))
    assert "1. pytest" in cuda and "4. coverage" not in cuda
    assert "coverage: not run by the night; the weekly's coverage leg" in cuda


def test_the_hip_leg_runs_tier_4_alone_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """nightly_run on the HIP preset, the suites stood in for: tier 4
    only (nightly_cargo without its link-free half), none of pytest, the
    cross-backend compile or the timing page; a record of
    preset=hip; and a failure files its issue as the CUDA night's does."""
    called: list[str] = []
    filed: dict = {}

    def stub(name: str, value=None):
        def f(*a, **k):
            called.append(name)
            return value

        return f

    def cargo(tag, cfg, preset, jobs, log, peaks, *, link_free=True):
        called.append(f"nightly_cargo link_free={link_free} preset={preset}")
        return gates.CargoNight(
            1, gates.Counts(3, 1, 0), [{"name": "a::b", "status": "fail"}], [], {}
        )

    class _M:
        MetricsError = RuntimeError
        Where = metrics.Where
        Extras = metrics.Extras

        def probe(self, *a):
            return {}, {}

        def make_record(self, *, where, extras, **k):
            filed["record"] = {**where._asdict(), **extras._asdict(), **k}
            return {"commit": "0" * 40, "cases": k["cases"], "host": "box"}

        def host_name(self, *a):
            return "box"

        def append(self, *a):
            return "1" * 40, "metrics"

    def file_issue(title, night, body, log, tag, *, passed) -> str:
        filed.update(title=title, passed=passed, summary=night["summary"])
        return "issue=opened#1"

    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc123", ""))
    monkeypatch.setattr(gates, "load_metrics", _M)
    monkeypatch.setattr(gates, "_git", lambda *a: "0" * 40)
    monkeypatch.setattr(gates, "python_half", stub("python_half", 0))
    monkeypatch.setattr(gates, "nightly_cargo", cargo)
    monkeypatch.setattr(gates, "cargo_summary", lambda *a: "  cargo=3/1/0")
    monkeypatch.setattr(gates, "cargo_unfinished_report", lambda *a: ("", []))
    monkeypatch.setattr(gates, "nightly_cross_backend", stub("cross", (0, "", {})))
    monkeypatch.setattr(gates, "nightly_timing", stub("timing"))
    monkeypatch.setattr(
        gates,
        "Peaks",
        lambda *a: SimpleNamespace(rss=lambda: None, device=lambda: None),
    )
    monkeypatch.setattr(gates, "report_peaks", lambda *a: None)
    monkeypatch.setattr(gates, "slow_report", lambda *a: 0)
    monkeypatch.setattr(gates, "file_issue", file_issue)
    monkeypatch.setattr(gates, "nightly_issue_body", lambda *a: "")
    args = gates.parse(
        ["nightly", "--preset", "hip", "--report", str(tmp_path / "reports")]
    )
    args.issue_title = gates.HIP_NIGHT_TITLE
    rc = gates.nightly_run(args, _hip_cfg(tmp_path))
    assert rc == 1
    assert called == ["nightly_cargo link_free=False preset=hip"]
    assert filed["record"]["preset"] == "hip" and filed["record"]["backend"] == "hip"
    assert filed["record"]["cases"] == [{"name": "a::b", "status": "fail"}]
    assert filed["title"] == gates.HIP_NIGHT_TITLE and filed["passed"] is False
    assert filed["summary"].startswith("test.py nightly FAIL(rc=1)  rev=abc123")
    assert "preset=hip  mode=nightly" in filed["summary"]
    assert "cross-backend=" not in filed["summary"]
    assert "coverage=" not in filed["summary"]
    (log,) = (tmp_path / "reports").glob("nightly-*-abc123-hip.log")
    assert "the HIP leg: tier 4 of every crate" in log.read_text()


def test_the_hip_units_run_the_hip_leg() -> None:
    text = (_UNITS / "free-breakfast-nightly-hip@.service").read_text()
    start = [line for line in text.splitlines() if line.startswith("ExecStart=")]
    assert len(start) == 1 and "--combined shell -c" in start[0]
    assert "devtools/test.py nightly --preset hip" in start[0]
    assert "Environment=FREE_BREAKFAST_ROOT=%f" in text
    assert not [ln for ln in text.splitlines() if "%I" in ln and not ln.startswith("#")]
    timer = (_UNITS / "free-breakfast-nightly-hip@.timer").read_text()
    assert "WantedBy=timers.target" in timer


_WEEK = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _days(unit: str) -> tuple[set[str], str]:
    """A timer's OnCalendar weekdays and its time of day."""
    text = (_UNITS / unit).read_text()
    (when,) = [ln for ln in text.splitlines() if ln.startswith("OnCalendar=")]
    days, date, hour = when.removeprefix("OnCalendar=").split()
    assert date == "*-*-*", when
    return set(days.split(",")), hour


def test_the_legs_take_alternate_nights() -> None:
    cuda, cuda_hour = _days("free-breakfast-nightly@.timer")
    hip, hip_hour = _days("free-breakfast-nightly-hip@.timer")
    weekly, _ = _days("free-breakfast-weekly@.timer")
    # Every night is one leg's, and no night is both's.
    assert not cuda & hip and cuda | hip == set(_WEEK)
    assert cuda_hour == hip_hour == "02:30:00"
    # The weekly's morning follows a CUDA night.
    assert weekly <= cuda


# --- a reduced run, --only ------------------------------------------------------


stale = _load(
    "devtools_nightly_stale_for_nightly", _ROOT / "devtools" / "nightly_stale.py"
)


def test_only_selects_phases_in_the_nights_order() -> None:
    assert gates.parse(["nightly"]).only is None
    args = gates.parse(["nightly", "--only", "timing, cross-backend,timing"])
    assert args.only == ("cross-backend", "timing")
    # The weekly shares the outer half, and selects nothing.
    assert gates.parse(["weekly"]).only is None


@pytest.mark.parametrize("value", ["bogus", "", ",", "timing,record", "coverage"])
def test_only_refuses_an_unknown_phase(value: str) -> None:
    with pytest.raises(SystemExit) as e:
        gates.parse(["nightly", "--only", value])
    assert e.value.code == 2


def test_the_hip_leg_selects_tier_4_alone(tmp_path: Path) -> None:
    cfg = _hip_cfg(tmp_path)
    hip = gates.parse(["nightly", "--preset", "hip", "--only", "cargo"])
    assert gates.only_refused(hip, cfg) is None
    page = gates.parse(["nightly", "--preset", "hip", "--only", "cargo,timing"])
    assert "--only timing: not run on the HIP leg" in gates.only_refused(page, cfg)
    assert gates.only_refused(gates.parse(["nightly", "--only", "timing"]), cfg) is None


def test_a_reduced_runs_plan_names_its_phases_alone(tmp_path: Path) -> None:
    cfg = _hip_cfg(tmp_path)
    plan = gates.nightly_plan(
        gates.parse(["nightly", "--only", "cross-backend,timing"]), cfg
    )
    steps = [line.split(".", 1)[0] for line in plan if line[:1].isdigit()]
    assert steps == ["3", "5"]
    assert "only cross-backend,timing: a reduced run, run=reduced" in plan[2]
    assert plan[-1].startswith("not run: the metrics record")
    assert "the night's issue" in plan[-1]
    # The whole night's plan is unchanged by the selection's machinery.
    full = gates.nightly_plan(gates.parse(["nightly"]), cfg)
    assert [ln.split(".", 1)[0] for ln in full if ln[:1].isdigit()] == list("12345")
    hip = gates.nightly_plan(
        gates.parse(["nightly", "--preset", "hip", "--only", "cargo"]), cfg
    )
    assert [ln.split(".", 1)[0] for ln in hip if ln[:1].isdigit()] == ["1"]
    assert _hip_not_run(hip[-1])


def _hip_not_run(line: str) -> bool:
    return line.startswith("not run: the metrics record (preset=hip)") and (
        gates.HIP_NIGHT_TITLE in line
    )


def test_a_reduced_run_files_under_no_title(tmp_path: Path) -> None:
    cfg = _hip_cfg(tmp_path)
    argv = ["nightly", "--only", "timing", "--issue-title", "Nightly fails"]
    assert gates.issue_title(gates.parse(argv), cfg) is None
    assert gates.issue_title(gates.parse(argv[:3]), cfg) is None


def test_the_outer_half_forwards_the_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict = {}
    monkeypatch.setattr(gates, "_git", lambda *a: "")
    monkeypatch.setattr(gates, "nightly_checkout", lambda *a: "0" * 40)
    monkeypatch.setattr(
        gates.subprocess,
        "run",
        lambda cmd, **k: seen.update(cmd=cmd) or subprocess.CompletedProcess(cmd, 0),
    )
    args = gates.parse(["nightly", "--only", "timing,cross-backend"])
    assert gates.cmd_nightly(args, _hip_cfg(tmp_path)) == 0
    cmd = seen["cmd"]
    assert cmd[cmd.index("--only") + 1] == "cross-backend,timing"
    assert "--in-checkout" in cmd and "--issue-title" not in cmd


def test_a_reduced_runs_failed_checkout_files_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def checkout(*a):
        raise gates.NightlyError("git fetch: no network")

    def gh(*a):
        raise AssertionError("a reduced run must not reach gh")

    monkeypatch.setattr(gates, "_git", lambda *a: "")
    monkeypatch.setattr(gates, "nightly_checkout", checkout)
    monkeypatch.setattr(gates, "load_nightly_issue", gh)
    monkeypatch.setattr(
        gates, "load_metrics", lambda: SimpleNamespace(host_name=lambda *a: "box")
    )
    args = gates.parse(
        ["nightly", "--only", "timing", "--report", str(tmp_path / "reports")]
    )
    assert gates.cmd_nightly(args, _hip_cfg(tmp_path)) == 1
    (line,) = (tmp_path / "reports" / "summary.log").read_text().splitlines()
    assert "run=reduced  only=timing" in line and "issue=" not in line
    night = stale.parse(line)
    assert night is not None and not night.timer


def test_a_reduced_run_writes_no_record_and_files_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """nightly_run under --only cross-backend,timing, the phases stood in for:
    the compile and the timing page alone, in that order; no record, no
    slow-case check, no issue; a summary line the staleness check passes
    over, its verdict the phases' own."""
    called: list[str] = []

    def stub(name: str, value=None):
        def f(*a, **k):
            called.append(name)
            return value

        return f

    def never(name: str):
        def f(*a, **k):
            raise AssertionError(f"a reduced run called {name}")

        return f

    class _M:
        MetricsError = RuntimeError

        def host_name(self, *a):
            return "box"

        make_record = never("make_record")
        append = never("append")

    monkeypatch.setattr(gates, "tree_rev", lambda: ("abc123", ""))
    monkeypatch.setattr(gates, "load_metrics", _M)
    monkeypatch.setattr(gates, "python_half", never("python_half"))
    monkeypatch.setattr(gates, "nightly_cargo", never("nightly_cargo"))
    monkeypatch.setattr(
        gates,
        "nightly_cross_backend",
        stub("cross-backend", (1, "  cross-backend=HIP:FAIL", {"status": "fail"})),
    )
    monkeypatch.setattr(gates, "nightly_timing", stub("timing"))
    monkeypatch.setattr(
        gates,
        "Peaks",
        lambda *a: SimpleNamespace(rss=lambda: None, device=lambda: None),
    )
    monkeypatch.setattr(gates, "slow_report", never("slow_report"))
    monkeypatch.setattr(gates, "file_issue", never("file_issue"))
    report = tmp_path / "reports"
    args = gates.parse(
        ["nightly", "--only", "cross-backend,timing", "--report", str(report)]
    )
    rc = gates.nightly_run(args, _hip_cfg(tmp_path))
    assert rc == 1
    assert called == ["cross-backend", "timing"]
    (line,) = (report / "summary.log").read_text().splitlines()
    assert line.startswith("test.py nightly FAIL(rc=1)  rev=abc123")
    assert "run=reduced  only=cross-backend,timing" in line
    assert "cross-backend=HIP:FAIL" in line and "coverage=" not in line
    assert "cargo=" not in line and "metrics=" not in line and "issue=" not in line
    night = stale.parse(line)
    assert night is not None and not night.timer
    (log,) = report.glob("nightly-*-abc123-default.log")
    text = log.read_text()
    assert "only cross-backend,timing: a reduced run" in text
    assert "failed: cross-backend=HIP:FAIL" in text
    assert "every case, unskipped" not in text
