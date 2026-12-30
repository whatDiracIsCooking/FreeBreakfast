"""The timing page: the nightly's render of the step timings, and `timing` by
hand.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .cargo import (
    CargoError,
    cargo_query,
    link_free_crates,
)
from .coverage import (
    members_dirs,
)
from .selection import (
    affected_crates,
)
from .shared import (
    REPO_ROOT,
    NightlyError,
    _git,
    load_metrics,
    load_nightly_issue,
    report_dir_of,
    say,
    tree_rev,
)


def pages_dispatch(tag: str, log: Path) -> None:
    """docs.yml dispatched on main (`gh workflow run`), so the Pages site
    serves what the night just pushed to the badges branch. A trigger that
    fails is a line, and the night goes on."""
    ni = load_nightly_issue()
    dispatch = ["workflow", "run", "docs.yml", "--ref", "main"]
    try:
        ni.gh_runner(REPO_ROOT)(dispatch, None)
        say(f"{tag}: Pages -> docs.yml dispatched", log=log)
    except (ni.IssueError, OSError) as e:
        say(f"{tag}: Pages not triggered: {e}", err=True, log=log)


def timing_selections() -> dict[str, list[str]]:
    """Each workspace member that links to the crates tier 4 runs when a
    file of it changes (affected_crates, less the link-free ones): the
    selections the timing page sets against the push gate's budget."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1"))
    free = set(link_free_crates())
    return {
        name: sorted(affected_crates([f"{d}Cargo.toml"], meta) - free)
        for d, name in members_dirs().items()
        if name not in free
    }


def timing_render(cfg: dict[str, str], out: Path, tag: str, log: Path | None) -> dict:
    """The timing page (metrics.py's timing_pages) from this host's records
    on `metrics`, written into `out`; its pages. The selections are left
    out, with a line, where cargo cannot give them, and a pair's commits
    where git cannot (a rev the checkout lacks)."""
    metrics = load_metrics()
    root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
    host = metrics.host_name(cfg["METRICS_HOST"])
    records = metrics.timing_records(root / cfg["METRICS_WORKTREE"], host)
    try:
        selections = timing_selections()
    except (CargoError, ValueError, KeyError, OSError) as e:
        say(f"{tag}: timing: no selections: {e}", err=True, log=log)
        selections = None

    def commits(old: str, new: str) -> list[str] | None:
        try:
            text = _git(REPO_ROOT, "log", "--format=%H %s", f"{old}..{new}")
        except NightlyError:
            return None
        return text.splitlines()

    try:
        origin = _git(REPO_ROOT, "remote", "get-url", "origin")
        m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", origin)
        url = f"https://github.com/{m.group(1)}" if m else None
    except NightlyError:
        url = None
    pages = metrics.timing_pages(
        records,
        (REPO_ROOT / "docs" / "testing.md").read_text(),
        host,
        selections,
        commits,
        url,
    )
    for rel, text in pages.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(text)
    say(
        f"{tag}: timing: {len(records)} record(s) of {host!r}, {len(pages)} page(s)"
        f" -> {out}",
        log=log,
    )
    return pages


def nightly_timing(tag: str, cfg: dict[str, str], log: Path) -> None:
    """The night's last step: the timing page rendered beside the log
    (`<log>.timing/`), pushed to the badges branch under `timing/` beside
    the coverage report (metrics.py's publish_pages), and docs.yml
    dispatched. A report, so a render, a push or a trigger that fails is a
    line, and the night goes on."""
    metrics = load_metrics()
    try:
        pages = timing_render(cfg, log.with_suffix(".timing"), tag, log)
        files = {f"{metrics.TIMING_DIR}/{p}": t for p, t in pages.items()}
        keep = (metrics.BADGE_FILE, metrics.COVERAGE_DIR)
        sha = metrics.publish_pages(
            files, keep, f"badges: timing at {tree_rev()[0]}", REPO_ROOT
        )
        say(f"{tag}: timing: page -> {metrics.BADGE_BRANCH} @ {sha[:12]}", log=log)
    # Any exception: a report that cannot be made, a record it misreads
    # among them, must never cost the night its summary.
    except Exception as e:  # noqa: BLE001 -- a page must never break the night
        say(f"{tag}: timing: not published: {e!r}", err=True, log=log)
        return
    pages_dispatch(f"{tag}: timing", log)


def cmd_timing(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """`test.py timing` by hand: the timing page from this host's records,
    written into <report>/timing/. Publishes nothing: the nightly's is the
    page on the site."""
    report = report_dir_of(args.report or cfg["SLOW_TIER_REPORTS"])
    timing_render(cfg, report / "timing", "timing", None)
    return 0
