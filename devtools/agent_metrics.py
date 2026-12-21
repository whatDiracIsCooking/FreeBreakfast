#!/usr/bin/env python3
"""The agents, measured per milestone, from GitHub's record (#4528).

Prints one Markdown table row per milestone number given: its issues
closed, its merged PRs, the push gate's first-pass rate over them, its
issues by the milestone run's kind labels, and its follow-ups per merged
issue (`.claude/skills/milestone/SKILL.md` names the labels). Nothing reads
local transcripts, so what an agent read before its first edit is out of
reach. `docs/measured/agents.md` holds the baseline it printed; no gate
reads it.

What it counts, from REST `gh api` alone:

- **A milestone's merged PRs** are the merged PRs whose body names one of
  its issues after `Closes`, `Fixes`, `Resolves` (and their other tenses)
  or `Part of`: a PR carries no milestone of its own. The closed PRs are
  listed newest first, back to the oldest milestone's creation.
- **A merged issue** is an issue of the milestone some merged PR names.
- **First pass** is a merged PR whose first `tier4` commit status
  (`docs/testing.md`, "Gates"), the earliest over every head GitHub still
  knows (each of its commits, and each head a force-push left), was
  `success`. A PR with no `tier4` status is no first pass, and is counted
  apart as ungated, so a low rate can be told from a missing gate.
- **The kind labels** are counted as they stand now: a `needs-user` park
  the run lifted is gone from the record.
- **Follow-ups per merged issue** is the milestone's `run-follow-up`
  issues over its merged issues.

Every call to GitHub goes through `gh`, by subprocess, and through one
function (`gh_runner`), which the tests replace. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any

KINDS = (
    "split-prelaunch",
    "split-midrun",
    "enumerated",
    "run-failure",
    "run-follow-up",
    "needs-user",
)
FOLLOW_UP = "run-follow-up"
STATUS_CONTEXT = "tier4"
# gh fills in the owner and name from the checkout's `origin`.
REPO = "repos/{owner}/{repo}"
PER_PAGE = 100
# A PR names its issue with a closing keyword, or with the milestone run's
# "Part of" when it leaves the issue open.
LINK = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?|part\s+of)\s*:?\s+#(\d+)",
    re.IGNORECASE,
)

COLUMNS = (
    "milestone",
    "issues",
    "closed",
    "merged PRs",
    "first pass",
    "ungated",
    *KINDS,
    "merged issues",
    "follow-ups / merged issue",
)

# A REST path, relative to the API root, to its parsed JSON.
Gh = Callable[[str], Any]


class MetricsError(Exception):
    """gh is missing, or refused a call."""


def gh_runner() -> Gh:
    """`gh api` in the current directory, whose `origin` names the repository
    that `{owner}/{repo}` in a path stands for."""

    def run(path: str) -> Any:
        try:
            proc = subprocess.run(
                ["gh", "api", path],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as e:
            raise MetricsError("gh is not installed") from e
        if proc.returncode != 0:
            why = (proc.stderr.strip() or proc.stdout.strip()).splitlines()[-1:]
            raise MetricsError(f"gh api {path}: {why[0] if why else 'failed'}")
        return json.loads(proc.stdout)

    return run


def pages(gh: Gh, path: str, stop: Callable[[dict], bool] | None = None):
    """Each item of a listing, page by page, until a short page or `stop`."""
    sep = "&" if "?" in path else "?"
    page = 1
    while True:
        items = gh(f"{path}{sep}per_page={PER_PAGE}&page={page}")
        for item in items:
            if stop is not None and stop(item):
                return
            yield item
        if len(items) < PER_PAGE:
            return
        page += 1


def linked(body: str | None) -> set[int]:
    """The issue numbers a PR's body names as its own."""
    return {int(n) for n in LINK.findall(body or "")}


def first_status(statuses: list[dict]) -> dict | None:
    """The earliest `tier4` status of a PR's heads, or None."""
    gate = [s for s in statuses if s.get("context") == STATUS_CONTEXT]
    return min(gate, key=lambda s: s["created_at"], default=None)


def heads(gh: Gh, number: int) -> list[str]:
    """Every commit of PR `number` and every head a force-push left on it."""
    shas = [c["sha"] for c in pages(gh, f"{REPO}/pulls/{number}/commits")]
    for event in pages(gh, f"{REPO}/issues/{number}/events"):
        if event.get("event") == "head_ref_force_pushed" and event.get("commit_id"):
            shas.append(event["commit_id"])
    return list(dict.fromkeys(shas))


def gather(gh: Gh, numbers: list[int]) -> list[dict]:
    """Each milestone's record: its issues, and the merged PRs naming them
    with their `tier4` statuses. `row` takes one."""
    milestones = [gh(f"{REPO}/milestones/{n}") for n in numbers]
    records = []
    owner: dict[int, int] = {}
    for m in milestones:
        issues = [
            {
                "number": i["number"],
                "state": i["state"],
                "labels": sorted(label["name"] for label in i["labels"]),
            }
            for i in pages(gh, f"{REPO}/issues?milestone={m['number']}&state=all")
            if "pull_request" not in i
        ]
        for i in issues:
            owner[i["number"]] = m["number"]
        records.append(
            {"number": m["number"], "title": m["title"], "issues": issues, "pulls": []}
        )
    oldest = min(m["created_at"] for m in milestones)
    by_number = {r["number"]: r for r in records}
    listing = f"{REPO}/pulls?state=closed&sort=created&direction=desc"
    for pr in pages(gh, listing, stop=lambda p: p["created_at"] < oldest):
        if not pr.get("merged_at"):
            continue
        names = linked(pr.get("body"))
        for m in sorted({owner[n] for n in names if n in owner}):
            statuses = []
            for sha in heads(gh, pr["number"]):
                statuses += [
                    {k: s[k] for k in ("context", "state", "created_at")}
                    for s in pages(gh, f"{REPO}/commits/{sha}/statuses")
                    if s.get("context") == STATUS_CONTEXT
                ]
            by_number[m]["pulls"].append(
                {
                    "number": pr["number"],
                    "issues": sorted(n for n in names if owner.get(n) == m),
                    "statuses": sorted(statuses, key=lambda s: s["created_at"]),
                }
            )
    return records


def row(record: dict) -> dict[str, Any]:
    """The columns of one milestone's record, as numbers."""
    issues = record["issues"]
    pulls = record["pulls"]
    firsts = [first_status(p["statuses"]) for p in pulls]
    numbers = {i["number"] for i in issues}
    merged_issues = {n for p in pulls for n in p["issues"] if n in numbers}
    kinds = {k: sum(k in i["labels"] for i in issues) for k in KINDS}
    return {
        "milestone": record["number"],
        "issues": len(issues),
        "closed": sum(i["state"] == "closed" for i in issues),
        "merged PRs": len(pulls),
        "first pass": sum(f is not None and f["state"] == "success" for f in firsts),
        "ungated": sum(f is None for f in firsts),
        **kinds,
        "merged issues": len(merged_issues),
        "follow-ups / merged issue": (
            kinds[FOLLOW_UP] / len(merged_issues) if merged_issues else None
        ),
    }


def cells(r: dict[str, Any]) -> list[str]:
    """One row's table cells: the first-pass share as `n/merged (pct%)`."""
    out = []
    for c in COLUMNS:
        v = r[c]
        if c == "first pass":
            pct = f" ({100 * v / r['merged PRs']:.0f}%)" if r["merged PRs"] else ""
            out.append(f"{v}/{r['merged PRs']}{pct}")
        elif c == "follow-ups / merged issue":
            out.append("-" if v is None else f"{v:.2f}")
        else:
            out.append(str(v))
    return out


def table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join("---" for _ in COLUMNS) + "|",
    ]
    lines += ["| " + " | ".join(cells(r)) + " |" for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None, gh: Gh | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("milestones", nargs="+", type=int, help="milestone numbers")
    args = parser.parse_args(argv)
    try:
        records = gather(gh or gh_runner(), args.milestones)
    except MetricsError as e:
        print(f"agent_metrics: cannot run: {e}", file=sys.stderr)
        return 2
    print(f"As of {datetime.date.today().isoformat()}:\n")
    print(table([row(r) for r in records]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
