#!/usr/bin/env python3
"""Has the nightly run, and the weekly? A dead man's switch (#1127, #3912;
docs/testing.md "How to tell it ran", "The weekly run").

A passing night makes no noise, and neither does a night that never ran: the
box off at 02:30, the combined devcontainer down, a broken unit. This reads
`<reports>/summary.log` and judges its newest `test.py nightly` line from a
full run of origin/main, what the timer starts. A `--rev` run (`ref=` on its
line) and a reduced one (`run=reduced`) say nothing about the timer and are
passed over.

- **ok**: that line is a PASS, and newer than NIGHTLY_STALE_HOURS (60: the
  CUDA leg's timer fires every other day, at most 48 h apart).
- **warn**: it is older, or it is a FAIL, or there is none and the timer unit
  is installed ("no nightly has run here").
- **skip**: there is none and no timer unit is installed: a VM or a box that
  is not meant to run the nightly is never nagged. Where systemctl cannot say
  (the container, no user manager) the skip says the timer cannot be checked
  from here, never that there is no timer.

`--gate nightly-hip` judges the nightly's HIP leg (#4105), its `test.py
nightly` lines of `preset=hip`, from a timer of its own, the same way but
over HIP_HOURS (84: its timer's largest gap is 72 h, Sat to Tue);
`--gate nightly` the others, the CUDA leg's.

`--gate weekly` judges the newest `test.py weekly` line the same way, over
WEEKLY_HOURS (eight days: a week and a day's slack), and with none on
record it warns where the box runs the nightly, its timer installed or a
timer night on record (which the container can read), with the weekly's
timer installed or not: a weekly timer never installed beside the
nightly's is #3912's gap. With `--systemd` on the host, a weekly timer
missing beside an installed nightly timer is a warning of its own.

A night's time is its log's mtime (`<mode>-<stamp>-<rev>-<preset>.log`, beside
summary.log) where the log is there, else its `stamp=` read as local time. The
mtime is the end of the run and means the same on the host and in the
container, whose clock zones differ; the stamp is the writer's local time.

`devtools/test.py push` and `pr` print `check()`'s line when it warns, and
never fail on it. `devtools/doctor.sh` runs this file, which prints the same
verdict and, with `--systemd`, the host's timer and service state:

  devtools/nightly_stale.py --reports DIR [--gate nightly|weekly] [--hours H]
                            [--primary PATH] [--systemd]
  (--gate nightly-hip for the nightly's HIP leg)

Each output line is `<ok|warn|note>\\t<text>`. Standard library only: it runs
under a bare python3, inside the push hook.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# devtools/systemd/<UNIT>@.service and .timer; the instance is the primary
# checkout's path, `systemd-escape --path`ed.
UNIT = "free-breakfast-nightly"
DEFAULT_HOURS = 60.0
# The weekly's: its unit, and its staleness, a week and a day.
WEEKLY_UNIT = "free-breakfast-weekly"
WEEKLY_HOURS = 8 * 24.0
# The nightly's HIP leg (#4105): `test.py nightly --preset hip`, its lines
# those of `preset=hip`, on a timer of its own, judged as the nightly is,
# over its own hours: its timer fires Tue, Thu and Sat, 72 h apart at most
# (Sat to Tue), and 84 is that and half a day.
HIP_UNIT = "free-breakfast-nightly-hip"
HIP_PRESET = "hip"
HIP_HOURS = 84.0
UNITS = {"nightly": UNIT, "nightly-hip": HIP_UNIT, "weekly": WEEKLY_UNIT}
HOURS = {"nightly": DEFAULT_HOURS, "nightly-hip": HIP_HOURS, "weekly": WEEKLY_HOURS}
_FIELD = re.compile(r"(\w[\w-]*)=(\S+)")


class Night:
    """One `test.py nightly` line of summary.log. A plain class, not a
    dataclass: test.py loads this file by path, unregistered in sys.modules,
    where @dataclass fails."""

    def __init__(self, line: str, verdict: str, fields: dict[str, str]) -> None:
        self.line = line
        self.verdict = verdict  # PASS, or FAIL(rc=N)
        self.fields = fields

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS"

    @property
    def timer(self) -> bool:
        """A full run of origin/main: neither --rev nor reduced."""
        return "ref" not in self.fields and self.fields.get("run") != "reduced"

    def when(self, reports: Path) -> float | None:
        """Seconds since the epoch: the log's mtime, else the stamp as local
        time, else None (a line from before stamps were written)."""
        f = self.fields
        stamp = f.get("stamp")
        if stamp is None:
            return None
        if "mode" in f and "rev" in f and "preset" in f:
            log = reports / f"{f['mode']}-{stamp}-{f['rev']}-{f['preset']}.log"
            try:
                return log.stat().st_mtime
            except OSError:
                pass
        try:
            return time.mktime(time.strptime(stamp, "%Y%m%d-%H%M%S"))
        except ValueError:
            return None


def parse(line: str, gate: str = "nightly") -> Night | None:
    """A summary.log line of `gate` as a Night, or None for any other
    gate's line. `nightly-hip`'s are the `test.py nightly` lines of
    `preset=hip`, and `nightly`'s the rest."""
    prefix = f"test.py {'nightly' if gate == 'nightly-hip' else gate} "
    if not line.startswith(prefix):
        return None
    rest = line[len(prefix) :].split(None, 1)
    if not rest:
        return None
    tail = rest[1] if len(rest) > 1 else ""
    night = Night(line.rstrip("\n"), rest[0], dict(_FIELD.findall(tail)))
    if gate.startswith("nightly"):
        hip = night.fields.get("preset") == HIP_PRESET
        if hip != (gate == "nightly-hip"):
            return None
    return night


def newest(text: str, gate: str = "nightly") -> Night | None:
    """The last timer run of `gate` in summary.log's text (it is append-only,
    so the last is the newest)."""
    nights = [n for x in text.splitlines() if (n := parse(x, gate)) is not None]
    timer = [n for n in nights if n.timer]
    return timer[-1] if timer else None


def _systemctl(*args: str) -> str | None:
    """`systemctl --user <args>`'s stdout, or None where it cannot run (no
    systemctl, or no user manager: the container)."""
    if shutil.which("systemctl") is None:
        return None
    try:
        r = subprocess.run(
            ["systemctl", "--user", *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def unit_name(primary: Path, gate: str = "nightly") -> str | None:
    """`<unit>@<escaped path>`, `gate`'s instance for this primary checkout."""
    if shutil.which("systemd-escape") is None:
        return None
    try:
        r = subprocess.run(
            ["systemd-escape", "--path", str(primary)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{UNITS[gate]}@{r.stdout.strip()}" if r.returncode == 0 else None


def _show(unit: str, *props: str) -> dict[str, str] | None:
    out = _systemctl("show", unit, *(f"--property={p}" for p in props))
    if out is None:
        return None
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def timer_installed(primary: Path, gate: str = "nightly") -> bool | None:
    """Whether this checkout's timer unit of `gate` is loaded in the user
    manager; None where that cannot be asked (no systemctl or systemd-escape,
    or no user manager: the container)."""
    unit = unit_name(primary, gate)
    if unit is None:
        return None
    shown = _show(f"{unit}.timer", "LoadState")
    if shown is None:
        return None
    return shown.get("LoadState") == "loaded"


def _age(seconds: float) -> str:
    hours = seconds / 3600
    return f"{hours:.0f}h" if hours < 72 else f"{hours / 24:.1f}d"


def check(
    reports: Path,
    hours: float,
    primary: Path,
    now: float | None = None,
    installed=timer_installed,
    gate: str = "nightly",
) -> tuple[str, str]:
    """The verdict on `gate`, `(level, text)`, level one of ok, warn and
    skip. `installed(primary, gate)` (True, False, or None where it cannot
    be asked) is asked only when no timer run of `gate` is on record."""
    now = time.time() if now is None else now
    summary = reports / "summary.log"
    try:
        text = summary.read_text(errors="replace")
    except OSError:
        text = ""
    night = newest(text, gate)
    if night is None:
        mine = installed(primary, gate)
        if mine:
            return (
                "warn",
                f"no {gate} has run here (the timer is installed; {summary})",
            )
        # The weekly's: does this box run the nightly? A night on record
        # says so without systemd; else its timer is asked.
        nightly: bool | None = False
        if gate == "weekly":
            nightly = newest(text) is not None or installed(primary, "nightly")
        if nightly:
            return "warn", (
                f"no weekly has run here, and the nightly does ({summary}):"
                f" is the weekly's timer installed? devtools/systemd/"
                f"{WEEKLY_UNIT}@.service has the commands"
            )
        if mine is None or nightly is None:
            return "skip", (
                f"none in {summary}, and its timer cannot be checked from here"
                " (no systemd user manager: the container?); run doctor on the host"
            )
        return "skip", f"no {gate} expected here (no timer unit, none in {summary})"
    when = night.when(reports)
    if when is None:
        return "warn", f"the newest {gate} line has no stamp: {night.line}"
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(when))
    age = now - when
    if not night.passed:
        return (
            "warn",
            f"the last {gate} FAILED, {_age(age)} ago ({stamp}): {night.line}",
        )
    if age > hours * 3600:
        over = f"NIGHTLY_STALE_HOURS={hours:g}" if gate == "nightly" else f"{hours:g} h"
        return "warn", (
            f"the last {gate} ran {_age(age)} ago ({stamp}, PASS), over"
            f" {over}: has the timer stopped?"
        )
    return "ok", f"the last {gate} passed {_age(age)} ago ({stamp})"


def systemd_report(primary: Path, gate: str = "nightly") -> list[tuple[str, str]]:
    """The host's timer and service state of `gate`, when the unit is
    installed: the last trigger, the next, and the last result when it is
    not success. A weekly timer missing beside an installed nightly timer
    is a warning."""
    unit = unit_name(primary, gate)
    timer = None
    if unit is not None:
        timer = _show(
            f"{unit}.timer",
            "LoadState",
            "ActiveState",
            "LastTriggerUSec",
            "NextElapseUSecRealtime",
        )
    if timer is None:
        return [
            ("note", "no systemd user manager here (the container?): timer unchecked")
        ]
    if timer.get("LoadState") != "loaded":
        if gate == "weekly" and timer_installed(primary, "nightly"):
            return [
                (
                    "warn",
                    f"timer {unit}.timer not installed, beside the nightly's:"
                    f" devtools/systemd/{WEEKLY_UNIT}@.service has the commands",
                )
            ]
        return [("note", f"timer {unit}.timer not installed")]
    out: list[tuple[str, str]] = []
    state = timer.get("ActiveState", "?")
    last = timer.get("LastTriggerUSec") or "never"
    nxt = timer.get("NextElapseUSecRealtime") or "none"
    level = "ok" if state == "active" else "warn"
    out.append((level, f"timer {unit}.timer {state}: last trigger {last}, next {nxt}"))
    service = _show(
        f"{unit}.service", "Result", "ExecMainStatus", "ExecMainExitTimestamp"
    )
    if service is not None:
        result = service.get("Result", "?")
        if result != "success":
            out.append(
                (
                    "warn",
                    f"service {unit}.service last result {result} (exit status"
                    f" {service.get('ExecMainStatus', '?')}, at"
                    f" {service.get('ExecMainExitTimestamp') or '?'})",
                )
            )
            out.append(("note", f'read: journalctl --user -u "{unit}.service" -n 50'))
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="devtools/nightly_stale.py", description=__doc__)
    p.add_argument("--reports", required=True, help="the SLOW_TIER_REPORTS directory")
    p.add_argument("--gate", choices=sorted(UNITS), default="nightly")
    p.add_argument("--hours", type=float, help="default: the gate's, 60, 84 or 192")
    p.add_argument("--primary", default=".", help="the primary checkout")
    p.add_argument("--systemd", action="store_true", help="also the timer's state")
    args = p.parse_args(argv)
    primary = Path(args.primary).resolve()
    hours = HOURS[args.gate] if args.hours is None else args.hours
    level, text = check(Path(args.reports), hours, primary, gate=args.gate)
    print(f"{'note' if level == 'skip' else level}\t{text}")
    if args.systemd:
        for level, text in systemd_report(primary, args.gate):
            print(f"{level}\t{text}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
