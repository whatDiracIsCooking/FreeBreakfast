"""`push`, the gate `git push` runs: tier 4 over the pushed range, its record on
`metrics` and its `tier4` commit status.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    CargoError,
)
from .selection import (
    DiffError,
    _dirty_files,
    cargo_why,
    changed_files,
    fired_paths,
    range_additions,
    tier4_crates,
    tier4_fires,
)
from .shared import (
    REPO_ROOT,
    NightlyError,
    _git,
    _git_env,
    auto_preset,
    backend_of_preset,
    load_metrics,
    report_dir_of,
    say,
    tree_rev,
    utc_now,
)
from .slow_cases import (
    push_baseline,
)
from .tier4 import (
    Tier4Options,
    Tier4Result,
    cargo_tier4,
)


class PushRun(NamedTuple):
    """What the push gate's tier 4 stage leaves the stages after it."""

    # The preset tier 4 ran under, or None where the push ran none.
    preset: str | None
    # When the gate started, as a record's `started`.
    started: str
    # The tier 4 log, or None where the push ran none.
    log: Path | None
    # cargo_tier4's result, or a passed one of no run.
    result: Tier4Result


def cmd_push(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    try:
        files = changed_files(dict(os.environ))
    except DiffError as e:
        say(f"push: {e}", err=True)
        return 2
    fires = pushed_range(files, listed=args.dry_run)
    if args.dry_run:
        return 0
    run = PushRun(preset=None, started=utc_now(), log=None, result=Tier4Result(0))
    if fires:
        run = push_tier4(args, cfg, files)
        if run.result.rc == 0 and "tier4" in run.result.stats:
            record_push(cfg, run.preset, run.started, run.result.stats, run.log)
    result_line(run, fires=fires)
    post_gate_status(cfg, run.preset, run.started, files, run.result, run.log)
    return run.result.rc


def pushed_range(files: list[str] | None, *, listed: bool) -> bool:
    """The gate's first line: the pushed range's size, whether tier 4 fires
    on it, which is returned, and the workspace path that says so; `listed`
    (a dry run) adds each file and the crates tier 4 would select."""
    fires = tier4_fires(files)
    what = "the whole history" if files is None else f"{len(files)} changed file(s)"
    say(f"push: {what} -> tier 4: {'yes' if fires else 'no'} ({cargo_why(files)})")
    if not listed:
        return fires
    for f in files or []:
        say(f"push:   {f}")
    if fires:
        try:
            crates = tier4_crates(files)
        except (CargoError, OSError, ValueError, KeyError) as e:
            say(f"push: tier 4: cannot read the workspace graph: {e}")
        else:
            say(f"push: tier 4 crate(s): {' '.join(crates) or 'none'}")
    return fires


def push_tier4(
    args: argparse.Namespace, cfg: dict[str, str], files: list[str] | None
) -> PushRun:
    """The gate's tier 4 run over `files`: on the gate's preset, into its
    log, answered by the store where store_commit names a commit, and
    judged against the last nightly's slow cases (push_baseline)."""
    preset = args.preset or cfg["CMAKE_PRESET"]
    if preset == "auto":
        preset = auto_preset()
    report = report_dir_of(cfg["SLOW_TIER_REPORTS"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log = report / f"push-{stamp}-{tree_rev()[0]}-tier4.log"
    jobs = args.jobs or cfg["BUILD_JOBS"]
    started = utc_now()
    commit, why = store_commit(args)
    if why:
        say(f"push: tier 4: the store is not read: {why}")
    options = Tier4Options(
        stats=True,
        store_commit=commit,
        baseline=push_baseline(cfg, preset, "push"),
        added=range_additions(dict(os.environ)),
    )
    result = cargo_tier4("push", cfg, preset, files, jobs, log, options)
    return PushRun(preset=preset, started=started, log=log, result=result)


def result_line(run: PushRun, *, fires: bool) -> None:
    """The gate's result line: PASS or FAIL, the tree's revision, what ran,
    the preset and the crates the store answered."""
    rc, stats = run.result.rc, run.result.stats
    rev, _ = tree_rev()
    fields = f"rev={rev}  ran={'tier4' if fires else 'none'}"
    fields += f"  preset={run.preset}" if run.preset else ""
    if stats.get("cached"):
        fields += "  cached=" + ",".join(
            f"{c}@{e['commit'][:7]}" for c, e in stats["cached"].items()
        )
    if rc != 0:
        say(
            f"test.py push FAIL(rc={rc})  failed=tier4  {fields}"
            "  (bypass one push with --no-verify)",
            err=True,
        )
    else:
        say(f"test.py push PASS  {fields}")


def store_commit(args: argparse.Namespace) -> tuple[str | None, str]:
    """The commit whose inputs key the push gate's store, or None and why
    the store is not read: --no-cache or FB_GATE_CACHE=0, a pushed head
    that is not the checkout's HEAD, or a workspace path uncommitted, since
    tier 4 tests the checkout, not the commit."""
    if args.no_cache:
        return None, "--no-cache"
    if os.environ.get("FB_GATE_CACHE") == "0":
        return None, "FB_GATE_CACHE=0"
    try:
        head = _git(REPO_ROOT, "rev-parse", "HEAD")
        pushed = pushed_head(dict(os.environ))
        dirty = _dirty_files(REPO_ROOT, _git_env())
    except (NightlyError, OSError, subprocess.SubprocessError) as e:
        return None, f"git cannot say what the checkout holds ({e})"
    if pushed is not None and pushed != head:
        return None, f"the pushed head {pushed[:12]} is not the checkout's HEAD"
    if fired := fired_paths(dirty):
        return None, f"{fired[0]} is uncommitted"
    return head, ""


def pushed_head(env: dict[str, str]) -> str | None:
    """The full SHA of the pushed range's head, under pre-commit's pre-push
    stage (PRE_COMMIT_TO_REF, or PRE_COMMIT_LOCAL_BRANCH for a whole
    history); None by hand, which pushes nothing."""
    if env.get("PRE_COMMIT") != "1":
        return None
    ref = env.get("PRE_COMMIT_TO_REF") or env.get("PRE_COMMIT_LOCAL_BRANCH")
    return (
        _git(REPO_ROOT, "rev-parse", "--verify", f"{ref}^{{commit}}") if ref else None
    )


def push_record(
    cfg: dict[str, str],
    preset: str,
    commit: str,
    started: str,
    stats: dict,
    result: str = "pass",
) -> dict:
    """The push gate's record (docs/testing.md, "Metrics"): kind `push`, of
    `commit` on this host, with tier 4's `build` and `tier4` from `stats`
    (cargo_tier4's), the card and the toolchain probed now, and no `cases`:
    per-case times are the nightly's. `result` is the gate's, `pass` or
    `fail`. Raises metrics.MetricsError where the fields do not make a
    record. The one place a push gate's verdict becomes fields: its
    commit status (gate_status) reads them here."""
    metrics = load_metrics()
    backend = backend_of_preset(preset, cfg)
    gpu, tools = metrics.probe(REPO_ROOT / f"build-{backend}", backend)
    return metrics.make_record(
        kind="push",
        started=started,
        finished=utc_now(),
        where=metrics.Where(
            commit=commit,
            backend=backend,
            preset=preset,
            gpu=gpu,
            toolchain=tools,
            host=metrics.host_name(cfg["METRICS_HOST"]),
        ),
        cases=[],
        result=result,
        extras=metrics.Extras(build=stats.get("build"), tier4=stats["tier4"]),
    )


def record_push(
    cfg: dict[str, str], preset: str, started: str, stats: dict, log: Path
) -> None:
    """A passed push's record (push_record) appended to `metrics`, through
    the one METRICS_WORKTREE. Never in the gate's way: a record that cannot
    be built or written, or a hand run with no pushed head, is one line,
    and the gate's verdict is what it was."""
    begin = time.monotonic()
    try:
        commit = pushed_head(dict(os.environ))
        if commit is None:
            say("push: metrics: not recorded (run by hand, not by git push)", log=log)
            return
        record = push_record(cfg, preset, commit, started, stats)
        root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
        sha, where = load_metrics().append(
            record, REPO_ROOT, root / cfg["METRICS_WORKTREE"]
        )
    except Exception as e:  # noqa: BLE001 -- a record must never break a gate
        say(f"push: metrics: not recorded: {type(e).__name__}: {e}", err=True, log=log)
        return
    say(
        f"push: metrics: push record of {commit[:12]} -> {where} @ {sha[:12]}"
        f" ({time.monotonic() - begin:.1f}s)",
        log=log,
    )


# The push gate's commit status (docs/testing.md, "Gates"): its context, the
# longest description GitHub keeps, and how long, and how often, a post
# waits for the pushed commit to reach GitHub, which the pre-push hook runs
# before.
STATUS_CONTEXT = "tier4"


STATUS_LENGTH = 140


STATUS_WAIT = 600.0


STATUS_POLL = 10.0


def gate_status(
    cfg: dict[str, str],
    preset: str | None,
    commit: str,
    started: str,
    files: list[str] | None,
    result: Tier4Result,
) -> tuple[str, str] | None:
    """The push gate's `tier4` status on `commit`, (state, description):
    `success` when tier 4 ran and passed or the push selected no crate
    that links (the description says which), `failure` when it failed;
    None when tier 4 skipped itself whole (no cargo, no cmake), which
    proves nothing. A run's description is push_record's fields (the card,
    the preset, the crates, the run's seconds and the cases that did not
    run) with tier 4's passed, failed and ignored counts, cut to
    STATUS_LENGTH; the exit status, the counts and the `stats` are
    `result`'s, cargo_tier4's or a passed one of no run. The crates the
    store answered (`stats`' `cached`) are named `cached from <sha>`, with
    their stored counts."""
    if not tier4_fires(files):
        return "success", f"tier 4 not run: {cargo_why(files)}"
    rc, stats = result.rc, result.stats
    state = "success" if rc == 0 else "failure"
    cached = stats.get("cached", {})
    shas = sorted({e["commit"][:12] for e in cached.values()})
    hit = f"cached from {', '.join(shas)}"
    ran = (stats.get("tier4") or {}).get("crates")
    if not ran and cached and rc == 0:
        which = " ".join(cached) if len(cached) <= 3 else f"{len(cached)} crates"
        passed = sum(e["passed"] for e in cached.values())
        ignored = sum(e["ignored"] for e in cached.values())
        text = f"{preset}: {which}: {hit}: {passed} passed, {ignored} ignored"
        if len(text) > STATUS_LENGTH:
            text = text[: STATUS_LENGTH - 1] + "…"
        return state, text
    if "tier4" not in stats:
        if rc != 0:
            return state, (
                f"{preset}: tier 4 failed before its tests (exit {rc}):"
                " the build; see the gate's log"
            )
        if tier4_crates(files):
            return None
        return state, f"tier 4 not run: no crate that links ({cargo_why(files)})"
    record = push_record(
        cfg, preset, commit, started, stats, "pass" if rc == 0 else "fail"
    )
    run = record["tier4"]
    crates = run["crates"]
    which = " ".join(crates) if len(crates) <= 3 else f"{len(crates)} crates"
    counts = result.counts
    text = (
        f"{record['gpu']['name'] or record['backend']} {record['preset']}:"
        f" {which}: {counts.passed} passed, {counts.failed} failed,"
        f" {counts.ignored} ignored, {run['seconds']:.0f}s run"
    )
    slow = stats.get("slow") or {}
    if slow.get("cases"):
        text += f"; {len(slow['cases'])} new slow case(s)"
    if slow.get("binaries"):
        text += f"; {len(slow['binaries'])} binary(ies) over budget"
    if cached:
        text += f"; {len(cached)} crate(s) {hit}"
    if run["skipped"]:
        names = [s.split(": ", 1)[-1].split(" -- ")[0] for s in run["skipped"]]
        text += f"; not run: {', '.join(names)}"
    if len(text) > STATUS_LENGTH:
        text = text[: STATUS_LENGTH - 1] + "…"
    return state, text


def post_status(commit: str, state: str, text: str) -> tuple[bool, str]:
    """One `gh api` POST of the `tier4` status on `commit`: (posted, why
    not, as one line). A refusal for the permission names it."""
    cmd = ["gh", "api", "-X", "POST", f"repos/{{owner}}/{{repo}}/statuses/{commit}"]
    for field in (f"state={state}", f"context={STATUS_CONTEXT}", f"description={text}"):
        cmd += ["-f", field]
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except FileNotFoundError:
        return False, "gh not found"
    except subprocess.TimeoutExpired:
        return False, "gh api timed out"
    if proc.returncode == 0:
        return True, ""
    lines = (proc.stderr or proc.stdout).strip().splitlines()
    why = lines[-1] if lines else f"gh exited {proc.returncode}"
    if "HTTP 403" in why:
        why += " (the token needs statuses=write)"
    if "No commit found" in proc.stdout + proc.stderr:
        why = "no commit found"
    return False, why


def wait_and_post(commit: str, state: str, text: str, log: Path) -> None:
    """Post until GitHub has `commit` (the push lands after its pre-push
    hook) or STATUS_WAIT passes, the outcome one line in `log`."""
    deadline = time.monotonic() + STATUS_WAIT
    while True:
        posted, why = post_status(commit, state, text)
        if posted:
            say(f"push: status: {STATUS_CONTEXT} {state} on {commit[:12]}", log=log)
            return
        if why != "no commit found" or time.monotonic() >= deadline:
            say(
                f"push: status: {STATUS_CONTEXT} {state} not posted on"
                f" {commit[:12]}: {why}",
                log=log,
            )
            return
        time.sleep(STATUS_POLL)


def post_later(commit: str, state: str, text: str, log: Path) -> None:
    """wait_and_post in a detached child, so the push this hook holds up
    can land: its own session, and stdio on /dev/null, since pre-commit
    reads the hook's output to its end."""
    if os.fork() != 0:
        return
    try:
        os.setsid()
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        wait_and_post(commit, state, text, log)
    finally:
        os._exit(0)


def post_gate_status(
    cfg: dict[str, str],
    preset: str | None,
    started: str,
    files: list[str] | None,
    result: Tier4Result,
    log: Path | None,
) -> None:
    """The push gate's `tier4` status (gate_status) posted on the pushed
    head, after the gate's result line. Never in the gate's way: off under
    FB_GATE_STATUS=0, nothing by hand, and a status that cannot be built or
    posted is one line naming what was not posted. When GitHub does not
    have the head yet, which is every new commit, since the hook runs
    before the push, a detached child posts it once it lands (post_later)
    and says how in the log."""
    if os.environ.get("FB_GATE_STATUS") == "0":
        say("push: status: not posted (FB_GATE_STATUS=0)", log=log)
        return
    try:
        commit = pushed_head(dict(os.environ))
        if commit is None:
            say("push: status: not posted (run by hand, not by git push)", log=log)
            return
        status = gate_status(cfg, preset, commit, started, files, result)
        if status is None:
            say("push: status: not posted (tier 4 skipped itself)", log=log)
            return
        state, text = status
        posted, why = post_status(commit, state, text)
        if posted:
            say(
                f"push: status: {STATUS_CONTEXT} {state} on {commit[:12]}: {text}",
                log=log,
            )
            return
        if why != "no commit found":
            say(
                f"push: status: {STATUS_CONTEXT} {state} not posted on"
                f" {commit[:12]}: {why}",
                err=True,
                log=log,
            )
            return
        if log is None:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            log = report_dir_of(cfg["SLOW_TIER_REPORTS"]) / (
                f"push-{stamp}-{commit[:7]}-status.log"
            )
        say(
            f"push: status: {STATUS_CONTEXT} {state} on {commit[:12]} once GitHub"
            f" has it, posted in the background -> {log}: {text}",
            log=log,
        )
        post_later(commit, state, text, log)
    except Exception as e:  # noqa: BLE001 -- a status must never break a gate
        say(f"push: status: not posted: {type(e).__name__}: {e}", err=True, log=log)
