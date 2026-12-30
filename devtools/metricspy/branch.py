"""The `metrics` branch: its worktree, and the appends of a run's, a mutant
round's and a coverage run's record.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
from pathlib import Path

from .record import MetricsError

BRANCH = "metrics"

# A crate's kill matrix (devtools/mutants.py), in mutants/YYYY-MM.jsonl: its
# own schema, held to docs/testing.md's table ("The mutant round") as FIELDS
# is to the run's.
MUTANT_SCHEMA = 1
MUTANT_FIELDS = (
    "schema",
    "kind",
    "started",
    "finished",
    "host",
    "commit",
    "crate",
    "tool",
    "args",
    "counts",
    "tests",
    "mutants",
    "result",
)


# A coverage run's line coverage, per crate (test.py coverage), in
# coverage/YYYY-MM.jsonl: its own schema, held to docs/testing.md's table
# ("Coverage") as FIELDS is to the run's.
COVERAGE_SCHEMA = 2
COVERAGE_FIELDS = (
    "schema",
    "kind",
    "started",
    "finished",
    "host",
    "commit",
    "backend",
    "preset",
    "toolchain",
    "tier4",
    "excluded",
    "excluded_lines",
    "lines",
    "crates",
    "skipped",
    "result",
)


# --- the metrics branch -----------------------------------------------------


def _git_env() -> dict[str, str]:
    """No GIT_* (pre-commit's pre-push stage exports GIT_DIR, which would aim
    every command here at the hook's repository) and no PRE_COMMIT_*."""
    return {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        env=_git_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise MetricsError(
            f"git {' '.join(args)}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def ensure_worktree(repo: Path, worktree: Path) -> None:
    """The `metrics` worktree at `worktree`, made if absent: on the local
    branch if there is one, else tracking origin's, else on a new orphan
    branch. git worktree add writes under the common git directory and into
    `worktree`, never into the checkout it is run from."""
    worktree = Path(worktree)
    if (worktree / ".git").exists():
        head = _git(worktree, "symbolic-ref", "--short", "HEAD", check=False)
        on = head.stdout.strip() or "a detached HEAD"
        if on != BRANCH:
            raise MetricsError(f"{worktree} is a worktree of {on}, not {BRANCH}")
        return
    if worktree.exists() and any(worktree.iterdir()):
        raise MetricsError(f"{worktree} exists and is not the {BRANCH} worktree")
    # A worktree directory deleted by hand is still registered; forget it.
    _git(repo, "worktree", "prune")
    worktree.parent.mkdir(parents=True, exist_ok=True)

    def has(ref: str) -> bool:
        return (
            _git(repo, "rev-parse", "--verify", "--quiet", ref, check=False).returncode
            == 0
        )

    if has(f"refs/heads/{BRANCH}"):
        _git(repo, "worktree", "add", str(worktree), BRANCH)
    elif has(f"refs/remotes/origin/{BRANCH}"):
        _git(
            repo,
            "worktree",
            "add",
            "--track",
            "-b",
            BRANCH,
            str(worktree),
            f"origin/{BRANCH}",
        )
    else:
        _git(repo, "worktree", "add", "--orphan", "-b", BRANCH, str(worktree))


def append(record: dict, repo: Path, worktree: Path) -> tuple[str, Path]:
    """Append `record` to runs/<started's YYYY-MM>.jsonl on `metrics`, and
    commit it there. (the commit's SHA, the file). Appends from two runs at
    once are serialised by a lock in the common git directory."""
    message = (
        f"metrics: {record['kind']} {record['commit'][:12]}"
        f" {record['preset']} {record['result']}"
    )
    rel = Path("runs") / f"{record['started'][:7]}.jsonl"
    return _append_line(record, rel, message, repo, worktree)


def append_mutants(record: dict, repo: Path, worktree: Path) -> tuple[str, Path]:
    """Append one crate's kill matrix (devtools/mutants.py's `matrix`) to
    mutants/<started's YYYY-MM>.jsonl on `metrics`, as `append` appends a
    run: its own series, since a matrix is no run of the suite."""
    if list(record) != list(MUTANT_FIELDS):
        raise MetricsError(
            f"a mutants record has the fields {', '.join(MUTANT_FIELDS)}"
        )
    if record["kind"] != "mutants" or record["schema"] != MUTANT_SCHEMA:
        raise MetricsError("not a mutants record of schema 1")
    if not re.fullmatch(r"[0-9a-f]{40}", record["commit"]):
        raise MetricsError(f"commit {record['commit']!r} is not a full SHA")
    message = (
        f"metrics: mutants {record['commit'][:12]} {record['crate']} {record['result']}"
    )
    rel = Path("mutants") / f"{record['started'][:7]}.jsonl"
    return _append_line(record, rel, message, repo, worktree)


def _lines(value: object) -> bool:
    """A {count, covered} pair of non-negative counts, covered <= count."""
    return (
        isinstance(value, dict)
        and list(value) == ["count", "covered"]
        and all(isinstance(v, int) and v >= 0 for v in value.values())
        and value["covered"] <= value["count"]
    )


def append_coverage(record: dict, repo: Path, worktree: Path) -> tuple[str, Path]:
    """Append one coverage run's table (test.py's `coverage_record`) to
    coverage/<started's YYYY-MM>.jsonl on `metrics`, as `append` appends a
    run: its own series, since a coverage run is no run of the suite's
    cases. `lines` is the sum of `crates`."""
    if list(record) != list(COVERAGE_FIELDS):
        raise MetricsError(
            f"a coverage record has the fields {', '.join(COVERAGE_FIELDS)}"
        )
    if record["kind"] != "coverage" or record["schema"] != COVERAGE_SCHEMA:
        raise MetricsError(f"not a coverage record of schema {COVERAGE_SCHEMA}")
    if not re.fullmatch(r"[0-9a-f]{40}", record["commit"]):
        raise MetricsError(f"commit {record['commit']!r} is not a full SHA")
    if record["result"] not in ("pass", "fail"):
        raise MetricsError(f"result {record['result']!r} is neither pass nor fail")
    crates = record["crates"]
    if not isinstance(crates, dict) or not all(map(_lines, crates.values())):
        raise MetricsError("each crate's lines are {count, covered}")
    total = {k: sum(c[k] for c in crates.values()) for k in ("count", "covered")}
    if record["lines"] != total:
        raise MetricsError(f"lines {record['lines']} is not the crates' sum {total}")
    pct = 100.0 * total["covered"] / total["count"] if total["count"] else 0.0
    message = (
        f"metrics: coverage {record['commit'][:12]} {record['preset']}"
        f" {pct:.1f}% {record['result']}"
    )
    rel = Path("coverage") / f"{record['started'][:7]}.jsonl"
    return _append_line(record, rel, message, repo, worktree)


def _append_line(
    record: dict, rel: Path, message: str, repo: Path, worktree: Path
) -> tuple[str, Path]:
    """`record` as one line appended to `rel` on `metrics`, committed with
    `message`, under the lock."""
    worktree = Path(worktree)
    common = Path(
        _git(
            repo, "rev-parse", "--path-format=absolute", "--git-common-dir"
        ).stdout.strip()
    )
    line = json.dumps(record, separators=(",", ":"), sort_keys=False)
    if "\n" in line:
        raise MetricsError("a record must be one line")
    with (common / "metrics.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_worktree(repo, worktree)
        target = worktree / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a") as f:
            f.write(line + "\n")
        _git(worktree, "add", "--", str(rel))
        # commit-tree and update-ref, not `git commit`: the hooks installed
        # in the common git directory are main's pre-commit hooks, which
        # have no config on a data branch, and no pre-commit at all to run
        # on the host. The worktree's HEAD names refs/heads/metrics, so the
        # update leaves it clean.
        parent = _git(worktree, "rev-parse", "--verify", "--quiet", "HEAD", check=False)
        old = parent.stdout.strip() if parent.returncode == 0 else "0" * 40
        tree = _git(worktree, "write-tree").stdout.strip()
        sha = _git(
            worktree,
            "commit-tree",
            tree,
            *(["-p", old] if parent.returncode == 0 else []),
            "-m",
            message,
        ).stdout.strip()
        _git(worktree, "update-ref", "-m", message, f"refs/heads/{BRANCH}", sha, old)
    return sha, target
