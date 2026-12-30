"""`pr`, the hand tool: push's tier 4 over origin/main...HEAD and the uncommitted
tree.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import time
from pathlib import Path

from .selection import (
    DiffError,
    cargo_why,
    changed_files,
    tier4_fires,
)
from .shared import (
    REPO_ROOT,
    auto_preset,
    report_dir_of,
    say,
    tree_rev,
    tree_rev_header,
)
from .tier4 import (
    cargo_tier4,
)


def nightly_warning(cfg: dict[str, str], tag: str) -> None:
    """One line each when the nightly or the weekly looks stopped or failed
    (devtools/nightly_stale.py, which doctor.sh runs too). Never fails the
    gate: any error in the check is swallowed. summary.log is the primary
    checkout's, where the nightly and the weekly write it, from any
    worktree."""
    try:
        spec = importlib.util.spec_from_file_location(
            "fbf_nightly_stale", REPO_ROOT / "devtools" / "nightly_stale.py"
        )
        stale = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stale)
        primary = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
        reports = primary / cfg["SLOW_TIER_REPORTS"]
        verdicts = [
            (
                "nightly",
                stale.check(reports, float(cfg["NIGHTLY_STALE_HOURS"]), primary),
            ),
            (
                "nightly-hip",
                stale.check(reports, stale.HIP_HOURS, primary, gate="nightly-hip"),
            ),
            (
                "weekly",
                stale.check(reports, stale.WEEKLY_HOURS, primary, gate="weekly"),
            ),
        ]
    except Exception:  # noqa: BLE001 -- a warning must never break a gate
        return
    for gate, (level, text) in verdicts:
        if level == "warn":
            say(f"{tag}: WARNING {gate}: {text}", err=True)


def run_cases(metrics, results: Path) -> list[dict]:
    """Every case pytest's JUnit report names. A report that is absent was
    not written (pytest did not run, or crashed), and adds nothing."""
    if (results / "pytest.xml").is_file():
        return metrics.junit_cases(results / "pytest.xml")
    return []


def cmd_pr(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """push's tier 4 by hand, over origin/main...HEAD and the uncommitted
    tree; no gate requires it."""
    tag = "pr"
    preset = args.preset or cfg["CMAKE_PRESET"]
    if preset == "auto":
        preset = auto_preset()
    jobs = args.jobs or cfg["BUILD_JOBS"]
    try:
        files = changed_files(dict(os.environ))
    except DiffError:
        # A diff git cannot read tests more, not less.
        files = None
    fires = args.all or tier4_fires(files)

    report = report_dir_of(args.report or cfg["SLOW_TIER_REPORTS"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rev, diff_hash = tree_rev()
    log = report / f"pr-{stamp}-{rev}-{preset}.log"
    say(f"{tag}: {REPO_ROOT} @ {rev}  preset={preset} -> {log}")
    tree_rev_header(tag, log)
    why = "--all" if args.all else cargo_why(files)
    say(f"{tag}: tier 4: {'yes' if fires else 'no'} ({why})", log=log)

    rc = 0
    if fires:
        # --all, or a diff git cannot read: every crate's tier 4.
        rc = cargo_tier4(tag, cfg, preset, None if args.all else files, jobs, log)

    verdict = "PASS" if rc == 0 else f"FAIL(rc={rc})"
    summary = f"test.py pr {verdict}  rev={rev}  preset={preset}  stamp={stamp}"
    if args.all:
        summary += "  all"
    if diff_hash:
        summary += f"  diff={diff_hash}"
    say(summary, log=log)
    with (report / "summary.log").open("a") as f:
        f.write(summary + "\n")
    return rc
