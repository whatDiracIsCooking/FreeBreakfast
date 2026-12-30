"""The Python half: the pytest run of the nightly, its deadline and its report."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import NamedTuple

from .shared import (
    REPO_ROOT,
    find_pytest,
    run_phase,
    say,
)

# The nightly's pytest phase's deadline (docs/testing.md, "The nightly"), a
# backstop: over the generator reruns' own timeouts in turn (9,460 s), so a
# case's own timeout names it first. Past it the phase is killed and the
# night goes on, naming the cases in flight from their started lines.
PYTEST_DEADLINE = 3 * 3600.0


# The nightly's pytest plugins: case_lines (devtools/pytest_plugins/), the
# started and finished line of each case, and pytest-timeout, each case's
# timeout. Named by -p, so a virtualenv without one fails the phase loudly
# rather than running the cases unbounded.
PYTEST_PLUGINS = REPO_ROOT / "devtools" / "pytest_plugins"


PYTEST_LINE = re.compile(
    r"pytest: (?:(?P<started>started)|finished (?P<outcome>\w+) (?P<seconds>[0-9.]+)s"
    r"(?: waited (?P<wait>[0-9.]+)s)?)"
    r" (?P<node>.+)$"
)


PYTEST_SECTIONS = re.compile(r"=+ (?:FAILURES|ERRORS|warnings summary) =+$")


class PytestLines(NamedTuple):
    """What the case lines of one pytest phase say: each finished case's
    outcome and seconds, by node id, and the cases started and never
    finished, in the order they started; and `waits`, the seconds a
    case's generator reruns waited for their lock, which its seconds leave
    out."""

    finished: dict[str, tuple[str, float]]
    unfinished: list[str]
    waits: dict[str, float]

    def named(self, outcome: str) -> list[str]:
        return [n for n, (o, _) in self.finished.items() if o == outcome]

    def cases(self) -> list[dict]:
        """The record's pytest cases from the lines alone, for a phase that
        wrote no JUnit report: a case in flight is `fail`, untimed."""
        status = {"passed": "pass", "skipped": "skip"}
        out = [
            {
                "name": n,
                "binary": "pytest",
                "status": status.get(o, "fail"),
                "seconds": s if o != "skipped" else None,
                **({"wait": self.waits[n]} if n in self.waits else {}),
            }
            for n, (o, s) in self.finished.items()
        ]
        return out + [
            {"name": n, "binary": "pytest", "status": "fail", "seconds": None}
            for n in self.unfinished
        ]


def pytest_lines(log: Path, offset: int = 0) -> PytestLines:
    """The case lines of `log` from byte `offset` (case_lines.py's), up to
    pytest's end-of-run sections."""
    finished: dict[str, tuple[str, float]] = {}
    waits: dict[str, float] = {}
    started: list[str] = []
    try:
        with log.open("rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
    except OSError:
        text = ""
    for line in text.splitlines():
        # pytest's end-of-run sections can quote a case's own output, a
        # planted run's lines among them: the run's own lines come before.
        if PYTEST_SECTIONS.match(line):
            break
        m = PYTEST_LINE.match(line)
        if m is None:
            continue
        if m["started"]:
            started.append(m["node"])
        else:
            finished[m["node"]] = (m["outcome"], float(m["seconds"]))
            if m["wait"]:
                waits[m["node"]] = float(m["wait"])
    unfinished = [n for n in dict.fromkeys(started) if n not in finished]
    return PytestLines(finished, unfinished, waits)


def pytest_report(tag: str, lines: PytestLines, log: Path) -> tuple[str, list[str]]:
    """The night's word on its pytest cases that timed out or never
    finished: the summary line's fields, and one failure each for the
    issue, each printed."""
    field = ""
    failed = []
    if timeouts := lines.named("timeout"):
        field += f"  pytest-timeout={','.join(timeouts)}"
        failed += [f"pytest: {n} timed out" for n in timeouts]
    if lines.unfinished:
        field += f"  pytest-unfinished={','.join(lines.unfinished)}"
        failed += [f"pytest: {n} started and never finished" for n in lines.unfinished]
    for f in failed:
        say(f"{tag}: {f}", log=log)
    return field, failed


def python_half(tag: str, cfg: dict[str, str], log: Path, junit: Path) -> int:
    """The nightly's pytest: the whole suite, JOBS workers, -rs so the skips
    are listed, no .pytest_cache written, and a JUnit report at `junit`
    (xunit1, which names each case's file). Each case has its timeout and
    its started and finished lines (PYTEST_PLUGINS), and the phase its
    deadline, PYTEST_DEADLINE. The fast set is CI's `test` job's, and no
    local gate runs it."""
    pytest = find_pytest(cfg)
    if pytest is None:
        say(f"{tag}: no pytest found in {cfg['VENV_PATHS']} or on PATH", err=True)
        say(
            f"{' ' * len(tag)}  run 'uv sync'"
            " (or set VENV_PATHS in devtools/config.sh)",
            err=True,
        )
        return 1
    cmd = [pytest]
    if cfg["JOBS"]:
        cmd += ["-n", cfg["JOBS"]]
    cmd += ["-q", "-rs", "-p", "no:cacheprovider", "-p", "case_lines", "-p", "timeout"]
    cmd += [f"--junitxml={junit}", "-o", "junit_family=xunit1"]
    path = os.environ.get("PYTHONPATH")
    # Each worker's thread pools are at one by pyproject.toml's own
    # `-p worker_pools`, as in any launch (docs/testing.md, "The
    # generator reruns").
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(PYTEST_PLUGINS), *([path] if path else [])]),
    )
    return run_phase("pytest", cmd, log, env=env, deadline=PYTEST_DEADLINE)
