"""devtools/nightly_stale.py, the nightly's and the weekly's dead man's switch
(#1127, #3912), over
stubbed summary.log files, and with stub systemctl/systemd-escape for the
host's timer report. Nothing here reads this box's own reports or systemd."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stale = _load("devtools_nightly_stale", _ROOT / "devtools" / "nightly_stale.py")
gates = _load("devtools_test_py_for_stale", _ROOT / "devtools" / "test.py")

NOW = time.mktime(time.strptime("20261109-120000", "%Y%m%d-%H%M%S"))
FRESH = "20261109-023000"  # 9.5 h before NOW
STALE = "20261106-023000"  # 81.5 h before NOW


def _night(verdict: str, stamp: str, extra: str = "") -> str:
    return (
        f"test.py nightly {verdict}  rev=abc1234  preset=default  mode=nightly"
        f"  stamp={stamp}{extra}  metrics=0123456789ab"
    )


def _week(verdict: str, stamp: str, extra: str = "") -> str:
    return (
        f"test.py weekly {verdict}  rev=abc1234  preset=default  mode=weekly"
        f"  stamp={stamp}{extra}  memcheck=446/0/0  mutants=5/1/0/2"
    )


WEEK_FRESH = "20261108-060000"  # 30 h before NOW
WEEK_STALE = "20261031-060000"  # 9.25 d before NOW

PR = "test.py pr PASS  rev=abc1234  preset=default  stamp=20261109-110000"


def _reports(tmp_path: Path, *lines: str) -> Path:
    reports = tmp_path / "reports"
    reports.mkdir(parents=True)
    (reports / "summary.log").write_text("".join(f"{x}\n" for x in lines))
    return reports


def _never(primary: Path, gate: str = "nightly") -> bool:
    raise AssertionError("the timer is asked only when no night is on record")


def _check(reports: Path, installed=_never, hours: float = 36):
    return stale.check(reports, hours, reports.parent, now=NOW, installed=installed)


def test_fresh_pass_is_ok(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _night("PASS", STALE), _night("PASS", FRESH), PR)
    level, text = _check(reports)
    assert level == "ok"
    assert "10h ago" in text


def test_a_night_warning_of_coverage_under_its_marks_is_ok(tmp_path: Path) -> None:
    """A floor warning is no failure (#4147): the night's verdict is PASS,
    and `coverage-floor=pass warn(N)` makes it no FAIL here or in doctor."""
    extra = "  coverage=97.2%  coverage-floor=pass warn(5)"
    reports = _reports(tmp_path, _night("PASS", FRESH, extra))
    level, _text = _check(reports)
    assert level == "ok"
    assert "warn(5)" in stale.newest((reports / "summary.log").read_text()).line


def test_stale_pass_warns(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _night("PASS", STALE), PR)
    level, text = _check(reports)
    assert level == "warn"
    assert "NIGHTLY_STALE_HOURS=36" in text
    assert "3.4d ago" in text


def test_zero_hours_warns_on_any_night(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _night("PASS", FRESH))
    assert _check(reports, hours=0)[0] == "warn"


def test_fresh_fail_warns(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _night("PASS", STALE), _night("FAIL(rc=1)", FRESH))
    level, text = _check(reports)
    assert level == "warn"
    assert "FAILED" in text
    assert "FAIL(rc=1)" in text


def test_a_failed_checkout_line_counts(tmp_path: Path) -> None:
    # The outer half's line: no mode, no preset, its error in parentheses.
    line = f"test.py nightly FAIL(rc=1)  rev=origin/main  stamp={FRESH}  (fetch failed)"
    reports = _reports(tmp_path, _night("PASS", STALE), line)
    level, text = _check(reports)
    assert (level, "FAILED" in text) == ("warn", True)


def test_none_at_all_without_a_timer_skips(tmp_path: Path) -> None:
    reports = tmp_path / "reports"  # no summary.log at all
    level, text = _check(reports, installed=lambda p, g: False)
    assert level == "skip"
    assert "no nightly expected here" in text


def test_none_at_all_with_a_timer_warns(tmp_path: Path) -> None:
    reports = _reports(tmp_path, PR)
    level, text = _check(reports, installed=lambda p, g: True)
    assert level == "warn"
    assert "no nightly has run here" in text


def test_only_rev_and_reduced_lines_count_as_none(tmp_path: Path) -> None:
    reports = _reports(
        tmp_path,
        _night("PASS", FRESH, "  ref=HEAD~3"),
        _night("PASS", FRESH, "  run=reduced"),
        _night("FAIL(rc=1)", FRESH, "  ref=abc  run=reduced"),
    )
    assert _check(reports, installed=lambda p, g: False)[0] == "skip"
    assert _check(reports, installed=lambda p, g: True)[0] == "warn"


def test_rev_and_reduced_lines_are_passed_over(tmp_path: Path) -> None:
    # A by-hand reduced run after a stale timer night does not freshen it.
    reports = _reports(
        tmp_path, _night("PASS", STALE), _night("FAIL(rc=1)", FRESH, "  run=reduced")
    )
    level, text = _check(reports)
    assert level == "warn"
    assert "PASS" in text and "3.4d ago" in text


def test_the_logs_mtime_beats_the_stamp(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _night("PASS", STALE))
    log = reports / f"nightly-{STALE}-abc1234-default.log"
    log.write_text("")
    os.utime(log, (NOW - 3600, NOW - 3600))
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(NOW - 3600))
    assert _check(reports) == ("ok", f"the last nightly passed 1h ago ({when})")


def test_a_line_without_a_stamp_warns(tmp_path: Path) -> None:
    reports = _reports(tmp_path, "test.py nightly FAIL(rc=1)  rev=origin/main  (old)")
    assert _check(reports)[0] == "warn"


def test_the_default_matches_config() -> None:
    cfg = gates.read_config(
        env={k: v for k, v in os.environ.items() if k != "NIGHTLY_STALE_HOURS"}
    )
    assert float(cfg["NIGHTLY_STALE_HOURS"]) == stale.DEFAULT_HOURS


def _fires(unit: str) -> list[float]:
    """The hours of the week a weekday timer fires at, from its OnCalendar."""
    week = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    text = (_ROOT / "devtools" / "systemd" / f"{unit}@.timer").read_text()
    (when,) = [ln for ln in text.splitlines() if ln.startswith("OnCalendar=")]
    days, _, clock = when.removeprefix("OnCalendar=").split()
    h, m, _ = (int(x) for x in clock.split(":"))
    return sorted(week.index(d) * 24 + h + m / 60 for d in days.split(","))


@pytest.mark.parametrize("gate", ["nightly", "nightly-hip"])
def test_each_legs_hours_cover_its_timers_largest_gap(gate: str) -> None:
    # An off night never warns, and a missed one does within a day more.
    fires = _fires(stale.UNITS[gate])
    gaps = [b - a for a, b in zip(fires, [*fires[1:], fires[0] + 7 * 24], strict=True)]
    assert 12 <= stale.HOURS[gate] - max(gaps) <= 24, (gate, max(gaps))


def test_the_gates_judge_the_hip_leg_over_its_own_hours(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    # 70 h: past the CUDA leg's hours, inside the HIP leg's Sat-to-Tue gap.
    old = time.strftime("%Y%m%d-%H%M%S", time.localtime(time.time() - 70 * 3600))
    now = time.strftime("%Y%m%d-%H%M%S")
    _reports(tmp_path, _night("PASS", old), _hip_night("PASS", old), _week("PASS", now))
    gates.nightly_warning(_cfg(tmp_path, str(stale.DEFAULT_HOURS)), "push")
    err = capsys.readouterr().err
    assert err.startswith("push: WARNING nightly: the last nightly ran"), err
    assert err.count("\n") == 1


def test_the_unit_is_the_shipped_one() -> None:
    for kind in ("service", "timer"):
        assert (_ROOT / "devtools" / "systemd" / f"{stale.UNIT}@.{kind}").is_file()


# --- the summary line's markers (test.py) ------------------------------------


@pytest.mark.parametrize(
    ("rev", "fields"),
    [("origin/main", ""), ("HEAD~1", "  ref=HEAD~1")],
)
def test_run_fields_mark_what_the_timer_did_not_start(rev: str, fields: str) -> None:
    assert gates.run_fields(argparse.Namespace(rev=rev, only=None)) == fields
    night = stale.parse(_night("PASS", FRESH, fields))
    assert night is not None and night.timer == (not fields)


def test_an_old_reduced_night_is_not_the_timers() -> None:
    # summary.log keeps the C++ tree's reduced runs (`run=reduced`).
    for fields in ("  run=reduced", "  ref=abc  run=reduced"):
        night = stale.parse(_night("PASS", FRESH, fields))
        assert night is not None and not night.timer


# --- test.py's warning line ----------------------------------------------------


def _cfg(tmp_path: Path, hours: str) -> dict[str, str]:
    return {
        "PRIMARY_ROOT": str(tmp_path),
        "SLOW_TIER_REPORTS": "reports",
        "NIGHTLY_STALE_HOURS": hours,
    }


def test_the_gates_warn_in_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    now = time.strftime("%Y%m%d-%H%M%S")
    _reports(tmp_path, _night("PASS", STALE), _week("PASS", now))
    gates.nightly_warning(_cfg(tmp_path, "36"), "push")
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.startswith("push: WARNING nightly: the last nightly ran")
    assert out.err.count("\n") == 1


def test_the_gates_warn_of_a_weekly_that_never_ran_beside_the_nightly(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    # #3912: the nightly ran each night, the weekly never.
    _reports(tmp_path, _night("PASS", time.strftime("%Y%m%d-%H%M%S")))
    gates.nightly_warning(_cfg(tmp_path, "36"), "push")
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.startswith("push: WARNING weekly: no weekly has run here")
    assert out.err.count("\n") == 1


def test_the_gates_say_nothing_when_fresh(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    now = time.strftime("%Y%m%d-%H%M%S")
    _reports(tmp_path, _night("PASS", now), _week("PASS", now))
    gates.nightly_warning(_cfg(tmp_path, "36"), "pr")
    assert capsys.readouterr() == ("", "")


def test_the_gates_never_fail_on_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    gates.nightly_warning(_cfg(tmp_path, "not-a-number"), "pr")
    assert capsys.readouterr() == ("", "")


# --- the host's systemd half, stubbed ------------------------------------------


def _stub_systemd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timer: str, service: str
) -> None:
    """systemd-escape and a systemctl that answers `show` from fixed text."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "systemd-escape").write_text('#!/bin/sh\necho "x-y"\n')
    (bin_ / "systemctl").write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        f"  *.timer*) printf '%s' '{timer}' ;;\n"
        f"  *.service*) printf '%s' '{service}' ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    for f in bin_.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")


def test_systemd_report_a_healthy_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_systemd(
        tmp_path,
        monkeypatch,
        "LoadState=loaded\nActiveState=active\n"
        "LastTriggerUSec=Mon 2026-11-09 02:30:00 PST\n"
        "NextElapseUSecRealtime=Tue 2026-11-10 02:30:00 PST\n",
        "Result=success\nExecMainStatus=0\n",
    )
    report = stale.systemd_report(tmp_path)
    assert report == [
        (
            "ok",
            f"timer {stale.UNIT}@x-y.timer active: last trigger Mon 2026-11-09"
            " 02:30:00 PST, next Tue 2026-11-10 02:30:00 PST",
        )
    ]
    assert stale.timer_installed(tmp_path)


def test_systemd_report_a_failed_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The #1120 night: the timer fired, the service exited 127 at once.
    _stub_systemd(
        tmp_path,
        monkeypatch,
        "LoadState=loaded\nActiveState=active\n"
        "LastTriggerUSec=Sun 2026-11-08 02:30:00 PST\n",
        "Result=exit-code\nExecMainStatus=127\n"
        "ExecMainExitTimestamp=Sun 2026-11-08 02:30:00 PST\n",
    )
    levels = [level for level, _ in stale.systemd_report(tmp_path)]
    assert levels == ["ok", "warn", "note"]
    assert "exit status 127" in stale.systemd_report(tmp_path)[1][1]


def test_systemd_report_no_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_systemd(tmp_path, monkeypatch, "LoadState=not-found\n", "")
    assert stale.systemd_report(tmp_path) == [
        ("note", f"timer {stale.UNIT}@x-y.timer not installed")
    ]
    assert not stale.timer_installed(tmp_path)


def test_systemd_report_no_user_manager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The container: systemctl is there, its user bus is not.
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "systemd-escape").write_text('#!/bin/sh\necho "x-y"\n')
    (bin_ / "systemctl").write_text(
        "#!/bin/sh\necho 'Failed to connect to bus' >&2\nexit 1\n"
    )
    for f in bin_.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    [(level, text)] = stale.systemd_report(tmp_path)
    assert level == "note" and "no systemd user manager" in text
    assert stale.timer_installed(tmp_path) is None


def test_none_at_all_where_the_timer_cannot_be_asked_says_so(tmp_path: Path) -> None:
    # The container: no line, and systemctl cannot say whether a timer is
    # installed. The skip must not claim there is none.
    reports = tmp_path / "reports"
    level, text = _check(reports, installed=lambda p, g: None)
    assert level == "skip"
    assert "cannot be checked from here" in text
    assert "no timer unit" not in text and "expected" not in text


def test_the_command_line_prints_tab_separated_levels(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    reports = _reports(tmp_path, _night("PASS", STALE))
    assert stale.main(["--reports", str(reports), "--hours", "0"]) == 0
    level, _, text = capsys.readouterr().out.partition("\t")
    assert level == "warn" and text.startswith("the last nightly ran")


# --- the weekly (#3912) ----------------------------------------------------------


def _weekly(reports: Path, installed=_never):
    return stale.check(
        reports,
        stale.WEEKLY_HOURS,
        reports.parent,
        now=NOW,
        installed=installed,
        gate="weekly",
    )


def test_a_fresh_week_is_ok_and_a_night_is_no_week(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _week("PASS", WEEK_FRESH), _night("PASS", FRESH))
    level, text = _weekly(reports)
    assert level == "ok"
    assert text.startswith("the last weekly passed 30h ago")
    # And the nightly's verdict reads no weekly line.
    assert _check(reports)[1].startswith("the last nightly passed 10h ago")


def test_a_week_older_than_eight_days_warns(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _week("PASS", WEEK_STALE), _night("PASS", FRESH))
    level, text = _weekly(reports)
    assert level == "warn"
    assert "the last weekly ran 9.2d ago" in text and "over 192 h" in text
    assert stale.WEEKLY_HOURS == 8 * 24


def test_a_failed_week_warns(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _week("FAIL(rc=124)", WEEK_FRESH, "  deadline=miri"))
    level, text = _weekly(reports)
    assert level == "warn" and text.startswith("the last weekly FAILED, 30h ago")


def test_the_weeks_log_mtime_beats_its_stamp(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _week("PASS", WEEK_STALE))
    log = reports / f"weekly-{WEEK_STALE}-abc1234-default.log"
    log.write_text("")
    os.utime(log, (NOW - 7200, NOW - 7200))
    assert _weekly(reports)[0] == "ok"


def test_no_week_beside_a_nightly_on_record_warns(tmp_path: Path) -> None:
    # The box of #3912, read from the container: nightly lines every night,
    # no weekly line, and no systemd to ask.
    reports = _reports(tmp_path, _night("PASS", STALE), _night("PASS", FRESH), PR)
    level, text = _weekly(reports, installed=lambda p, g: False)
    assert level == "warn"
    assert "no weekly has run here, and the nightly does" in text
    assert "free-breakfast-weekly@.service has the commands" in text
    # A --rev or reduced weekly by hand is not the timer's.
    reports = _reports(
        tmp_path / "x", _night("PASS", FRESH), _week("PASS", WEEK_FRESH, "  ref=HEAD")
    )
    assert _weekly(reports, installed=lambda p, g: False)[0] == "warn"


def test_no_week_beside_an_installed_nightly_timer_warns(tmp_path: Path) -> None:
    reports = _reports(tmp_path, PR)
    level, text = _weekly(reports, installed=lambda p, g: g == "nightly")
    assert level == "warn" and "no weekly has run here, and the nightly does" in text


def test_no_week_with_its_timer_installed_warns(tmp_path: Path) -> None:
    reports = _reports(tmp_path, PR)
    level, text = _weekly(reports, installed=lambda p, g: g == "weekly")
    assert level == "warn" and "no weekly has run here (the timer is installed" in text


def test_no_week_on_a_box_that_runs_no_timer_skips(tmp_path: Path) -> None:
    reports = _reports(tmp_path, PR)
    level, text = _weekly(reports, installed=lambda p, g: False)
    assert level == "skip" and "no weekly expected here" in text


def test_no_week_where_the_timers_cannot_be_asked_says_so(tmp_path: Path) -> None:
    # The container, with no night on record either: neither timer can be
    # asked, so it is neither a warning nor "not expected".
    reports = _reports(tmp_path, PR)
    level, text = _weekly(reports, installed=lambda p, g: None)
    assert level == "skip" and "cannot be checked from here" in text
    # The weekly's own timer not installed, the nightly's unaskable: the same.
    level, text = _weekly(
        reports, installed=lambda p, g: False if g == "weekly" else None
    )
    assert level == "skip" and "cannot be checked from here" in text


def test_no_week_beside_a_night_warns_in_the_container(tmp_path: Path) -> None:
    # summary.log is read in the container too: a night on record is the
    # evidence, and no timer need be asked.
    reports = _reports(tmp_path, _night("PASS", FRESH), PR)
    level, text = _weekly(reports, installed=lambda p, g: None)
    assert level == "warn" and "no weekly has run here, and the nightly does" in text


def test_the_weekly_unit_is_the_shipped_one() -> None:
    for kind in ("service", "timer"):
        path = _ROOT / "devtools" / "systemd" / f"{stale.WEEKLY_UNIT}@.{kind}"
        assert path.is_file()


def _stub_two_timers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nightly: str, weekly: str
) -> Path:
    """systemd-escape, and a systemctl whose nightly timer answers `nightly`
    and weekly timer `weekly` (LoadState lines). Returns the stub dir."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(parents=True)
    (bin_ / "systemd-escape").write_text('#!/bin/sh\necho "x-y"\n')
    (bin_ / "systemctl").write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        f"  *{stale.UNIT}@*.timer*) printf 'LoadState={nightly}\\n"
        "ActiveState=active\\n' ;;\n"
        f"  *{stale.WEEKLY_UNIT}@*.timer*) printf 'LoadState={weekly}\\n"
        "ActiveState=active\\n' ;;\n"
        "  *.service*) printf 'Result=success\\n' ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    for f in bin_.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    return bin_


def test_systemd_report_a_weekly_timer_missing_beside_the_nightlys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_two_timers(tmp_path, monkeypatch, "loaded", "not-found")
    [(level, text)] = stale.systemd_report(tmp_path, "weekly")
    assert level == "warn"
    assert text.startswith(f"timer {stale.WEEKLY_UNIT}@x-y.timer not installed")
    assert "beside the nightly's" in text
    assert stale.timer_installed(tmp_path, "nightly")
    assert not stale.timer_installed(tmp_path, "weekly")


def test_systemd_report_both_timers_or_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_two_timers(tmp_path, monkeypatch, "loaded", "loaded")
    [(level, text)] = stale.systemd_report(tmp_path, "weekly")
    assert level == "ok" and text.startswith(f"timer {stale.WEEKLY_UNIT}@x-y.timer")
    monkeypatch.undo()
    _stub_two_timers(tmp_path / "n", monkeypatch, "not-found", "not-found")
    assert stale.systemd_report(tmp_path, "weekly") == [
        ("note", f"timer {stale.WEEKLY_UNIT}@x-y.timer not installed")
    ]


def test_the_command_line_judges_the_weekly(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    reports = _reports(tmp_path, _week("PASS", WEEK_STALE))
    assert stale.main(["--reports", str(reports), "--gate", "weekly"]) == 0
    level, _, text = capsys.readouterr().out.partition("\t")
    assert level == "warn" and "over 192 h" in text


# --- doctor.sh's weekly section, over a throwaway repository --------------------


def _doctor_weekly(
    tmp_path: Path,
    stub_bin: Path,
    lines: list[str],
    section: str = "weekly",
    after: str = "rust",
) -> str:
    """doctor's `section` (by default `weekly`, up to `after`'s heading) in a
    throwaway repository whose summary.log holds `lines`, with `stub_bin`
    first on PATH."""
    repo = tmp_path / "repo"
    (repo / "devtools").mkdir(parents=True)
    for name in ("doctor.sh", "lib.sh", "config.sh", "nightly_stale.py"):
        (repo / "devtools" / name).write_bytes((_ROOT / "devtools" / name).read_bytes())
    # Without the caller's GIT_*: a pre-push hook exports GIT_DIR (#694).
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }
    env |= {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    env.pop("SLOW_TIER_REPORTS", None)
    git = ["git", "-C", str(repo)]
    subprocess.run([*git, "init", "-q", "-b", "main"], env=env, check=True)
    subprocess.run([*git, "add", "-A"], env=env, check=True)
    subprocess.run([*git, "commit", "-qm", "init"], env=env, check=True)
    cfg = gates.read_config(
        env={k: v for k, v in env.items() if k != "SLOW_TIER_REPORTS"}
    )
    reports = repo / cfg["SLOW_TIER_REPORTS"]
    reports.mkdir(parents=True)
    (reports / "summary.log").write_text("".join(f"{x}\n" for x in lines))
    proc = subprocess.run(
        ["bash", str(repo / "devtools" / "doctor.sh")],
        cwd=repo,
        env={**env, "PATH": f"{stub_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.split(f"\n{section}\n", 1)[1].split(f"\n{after}\n", 1)[0]


def test_doctor_warns_of_a_weekly_timer_missing_beside_the_nightlys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The host of #3912: the nightly's timer installed and running nightly,
    # the weekly's never installed, so no weekly line.
    stub = _stub_two_timers(tmp_path, monkeypatch, "loaded", "not-found")
    now = time.strftime("%Y%m%d-%H%M%S")
    section = _doctor_weekly(tmp_path, stub, [_night("PASS", now)])
    warns = [ln for ln in section.splitlines() if "[warn]" in ln]
    assert len(warns) == 2, section
    assert "weekly: no weekly has run here, and the nightly does" in warns[0]
    assert f"weekly: timer {stale.WEEKLY_UNIT}@x-y.timer not installed" in warns[1]


def test_doctor_is_quiet_of_a_fresh_week_with_both_timers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = _stub_two_timers(tmp_path, monkeypatch, "loaded", "loaded")
    now = time.strftime("%Y%m%d-%H%M%S")
    section = _doctor_weekly(tmp_path, stub, [_night("PASS", now), _week("PASS", now)])
    assert "[warn]" not in section, section
    assert "weekly: the last weekly passed" in section, section


def test_doctor_cannot_check_the_weekly_from_the_container(tmp_path: Path) -> None:
    # The container: systemctl is there, its user bus is not, and no night or
    # week is on record. A note naming why, never a warning or an ok.
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "systemd-escape").write_text('#!/bin/sh\necho "x-y"\n')
    (bin_ / "systemctl").write_text(
        "#!/bin/sh\necho 'Failed to connect to bus' >&2\nexit 1\n"
    )
    for f in bin_.iterdir():
        f.chmod(0o755)
    section = _doctor_weekly(tmp_path, bin_, [PR])
    assert "[warn]" not in section and "[ ok ]" not in section, section
    assert "weekly: none in" in section and "cannot be checked from here" in section
    assert "no systemd user manager here" in section, section


# --- the nightly's HIP leg (#4105) ---------------------------------------------


def _hip_night(verdict: str, stamp: str, extra: str = "") -> str:
    return _night(verdict, stamp, extra).replace("preset=default", "preset=hip")


def _hip(reports: Path, installed=_never):
    return stale.check(
        reports, 36, reports.parent, now=NOW, installed=installed, gate="nightly-hip"
    )


def test_the_hip_leg_is_judged_apart_from_the_cuda_leg(tmp_path: Path) -> None:
    # A fresh HIP pass hides no stopped CUDA night, nor the other way round.
    reports = _reports(tmp_path, _night("PASS", STALE), _hip_night("PASS", FRESH))
    assert _check(reports)[0] == "warn"
    level, text = _hip(reports)
    assert level == "ok" and "the last nightly-hip passed" in text
    reports = _reports(
        tmp_path / "b", _night("PASS", FRESH), _hip_night("FAIL(rc=1)", FRESH)
    )
    assert _check(reports)[0] == "ok"
    level, text = _hip(reports)
    assert level == "warn" and "the last nightly-hip FAILED" in text


def test_no_hip_leg_without_its_timer_is_a_note(tmp_path: Path) -> None:
    # A box with no HIP card, or a VM: the CUDA nights alone, no HIP timer.
    reports = _reports(tmp_path, _night("PASS", FRESH))
    level, text = _hip(reports, installed=lambda p, g: False)
    assert level == "skip" and "no nightly-hip expected here" in text
    level, text = _hip(reports, installed=lambda p, g: g == "nightly-hip")
    assert level == "warn" and "no nightly-hip has run here" in text


def test_a_hip_rev_run_is_not_the_timers(tmp_path: Path) -> None:
    reports = _reports(tmp_path, _hip_night("PASS", FRESH, "  ref=HEAD~1"))
    assert _hip(reports, installed=lambda p, g: False)[0] == "skip"


def test_the_hip_unit_is_the_shipped_one() -> None:
    for kind in ("service", "timer"):
        assert (_ROOT / "devtools" / "systemd" / f"{stale.HIP_UNIT}@.{kind}").is_file()


def test_the_gates_warn_of_a_failed_hip_leg(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    now = time.strftime("%Y%m%d-%H%M%S")
    _reports(
        tmp_path, _night("PASS", now), _hip_night("FAIL(rc=1)", now), _week("PASS", now)
    )
    gates.nightly_warning(_cfg(tmp_path, "36"), "push")
    out = capsys.readouterr()
    assert out.err.startswith("push: WARNING nightly-hip: the last nightly-hip FAILED")
    assert out.err.count("\n") == 1


def test_doctor_reports_the_hip_leg(tmp_path: Path) -> None:
    # The container: no user bus, so the HIP leg's line is read from
    # summary.log alone.
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "systemd-escape").write_text('#!/bin/sh\necho "x-y"\n')
    (bin_ / "systemctl").write_text(
        "#!/bin/sh\necho 'Failed to connect to bus' >&2\nexit 1\n"
    )
    for f in bin_.iterdir():
        f.chmod(0o755)
    now = time.strftime("%Y%m%d-%H%M%S")
    lines = [_night("PASS", now), _hip_night("FAIL(rc=1)", now)]
    section = _doctor_weekly(tmp_path, bin_, lines, "nightly-hip", "weekly")
    warns = [ln for ln in section.splitlines() if "[warn]" in ln]
    assert len(warns) == 1 and "nightly-hip: the last nightly-hip FAILED" in warns[0]
