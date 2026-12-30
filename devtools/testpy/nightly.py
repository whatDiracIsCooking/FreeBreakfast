"""`nightly`: the clean checkout, the night's phases, its record and its issue
(docs/testing.md, "The nightly").
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    CargoError,
    cargo_half,
    cargo_unfinished_report,
)
from .case_runner import (
    Peaks,
)
from .coverage import (
    COVERAGE_FLOOR,
    coverage_floor_report,
    coverage_floors,
    coverage_record,
    coverage_run,
    coverage_summary,
    members_dirs,
)
from .pr import (
    run_cases,
)
from .pytest_half import (
    PYTEST_DEADLINE,
    pytest_lines,
    pytest_report,
    python_half,
)
from .shared import (
    DEADLINE_RC,
    REPO_ROOT,
    NightlyError,
    _git,
    backend_of_preset,
    lib,
    load_metrics,
    load_nightly_issue,
    report_dir_of,
    run_captured,
    say,
    tree_rev,
    utc_now,
)
from .slow_cases import (
    slow_report,
)
from .tier4 import (
    Tier4Options,
    cargo_tier4,
)
from .timing_page import (
    nightly_timing,
    pages_dispatch,
)


def nightly_checkout(primary: Path, worktree: Path, rev: str) -> str:
    """`rev` checked out clean, detached, in `worktree`, made on first use
    from `primary`. Tracked changes and untracked files go, in the submodules
    too; ignored ones stay, so the build directory is still warm. Returns the
    full SHA."""
    sha = _git(primary, "rev-parse", "--verify", f"{rev}^{{commit}}")
    if not (worktree / ".git").exists():
        if worktree.exists() and any(worktree.iterdir()):
            raise NightlyError(f"{worktree} exists and is not a worktree")
        # A worktree directory deleted by hand is still registered; forget it.
        _git(primary, "worktree", "prune")
        worktree.parent.mkdir(parents=True, exist_ok=True)
        _git(primary, "worktree", "add", "--detach", str(worktree), sha)
    else:
        mine = Path(
            _git(primary, "rev-parse", "--path-format=absolute", "--git-common-dir")
        )
        theirs = Path(
            _git(worktree, "rev-parse", "--path-format=absolute", "--git-common-dir")
        )
        if mine.resolve() != theirs.resolve():
            raise NightlyError(f"{worktree} is a worktree of another repository")
        _git(worktree, "checkout", "--quiet", "--force", "--detach", sha)
        _git(worktree, "reset", "--quiet", "--hard", sha)
        _git(worktree, "clean", "-ffdq")
    _git(worktree, "submodule", "sync", "--quiet", "--recursive")
    _git(worktree, "submodule", "update", "--quiet", "--init", "--recursive", "--force")
    _git(worktree, "submodule", "foreach", "--quiet", "--recursive", "git clean -ffdq")
    return sha


# The weekly's issue title, beside nightly_issue.py's DEFAULT_TITLE: the same
# label and the same open-or-comment rule, a title of its own.
WEEKLY_TITLE = "Weekly fails on origin/main"


# The nightly's HIP leg (docs/testing.md, "The nightly"): `nightly
# --preset hip`, from a timer of its own. It files under a title of its own,
# so its pass never closes the CUDA night's issue, and checks out in a
# worktree of its own, NIGHTLY_WORKTREE with `-hip` after it: the two legs
# may overlap, and one must never reset the other's tree mid-run.
HIP_NIGHT_TITLE = "Nightly fails on origin/main on the HIP card"


# The phases `nightly --only` selects (docs/testing.md, "A reduced run"), each
# its step's number in the plan, in the night's order. The record, the
# slow-case check and the issue are no phase of them: they are a full
# night's alone, so a reduced run never writes a `nightly` record that
# reads as a night, nor files, comments on or closes the night's issue.
NIGHT_PHASES = {
    "pytest": 1,
    "cargo": 2,
    "cross-backend": 3,
    "coverage": 4,
    "timing": 6,
}


# The HIP leg's: tier 4 alone.
HIP_NIGHT_PHASES = {"cargo": 1}


def night_phases(text: str) -> tuple[str, ...]:
    """--only's value, comma-separated NIGHT_PHASES keys, in the night's
    order. An unknown or empty key is argparse's error, exit 2."""
    keys = {k.strip() for k in text.split(",")}
    if "" in keys or keys - NIGHT_PHASES.keys():
        raise argparse.ArgumentTypeError(
            f"{text!r}: one or more of {','.join(NIGHT_PHASES)}, comma-separated"
        )
    return tuple(k for k in NIGHT_PHASES if k in keys)


def only_refused(args: argparse.Namespace, cfg: dict[str, str]) -> str | None:
    """Why --only cannot run as asked, or None: on the HIP leg it selects
    among that leg's phases alone, tier 4."""
    if args.only is None or not hip_night(args, cfg):
        return None
    if other := [k for k in args.only if k not in HIP_NIGHT_PHASES]:
        return (
            f"--only {','.join(other)}: not run on the HIP leg, which runs"
            f" {','.join(HIP_NIGHT_PHASES)} alone; they are the CUDA leg's"
        )
    return None


def hip_night(args: argparse.Namespace, cfg: dict[str, str]) -> bool:
    """Whether this run is the nightly's HIP leg: a nightly on a HIP preset."""
    return (
        args.gate == "nightly"
        and backend_of_preset(args.preset or "default", cfg) == "hip"
    )


def issue_title(args: argparse.Namespace, cfg: dict[str, str]) -> str | None:
    """The title a night (or a week) files under: --issue-title, else the
    gate's default for origin/main (the HIP leg's its own), else none (a run
    of another rev opens no issue, nor does a reduced run, --only, whatever
    it is given: its pass must never close the night's issue)."""
    if args.only is not None:
        return None
    if args.issue_title:
        return args.issue_title
    if args.rev == "origin/main":
        if args.gate == "weekly":
            return WEEKLY_TITLE
        if hip_night(args, cfg):
            return HIP_NIGHT_TITLE
        return load_nightly_issue().DEFAULT_TITLE
    return None


def file_issue(
    title: str | None, passed: bool, night: dict, body, log: Path | None, tag: str
) -> str:
    """The nightly's issue: a failure opens or comments on it, a pass
    comments on and closes an open one. `body` makes the failure's body.
    Returns the summary field ('' when nothing was filed), `issue=FAILED`
    when gh could not."""
    if title is None:
        return ""
    ni = load_nightly_issue()
    gh = ni.gh_runner(REPO_ROOT)
    try:
        if passed:
            action, number = ni.report_recovery(
                gh, title, gate_body(tag, ni.recovery_body(night))
            )
        else:
            action, number = ni.report_failure(gh, title, body())
    except (ni.IssueError, OSError, ValueError, KeyError) as e:
        say(f"{tag}: issue: FAILED to file {title!r}: {e}", err=True, log=log)
        return "issue=FAILED"
    if number is not None:
        say(f"{tag}: issue: {action} #{number} ({title!r})", log=log)
    return ni.summary_field(action, number)


def gate_body(tag: str, body: str) -> str:
    """nightly_issue.py's issue body for `tag`'s run. Its first line names
    the nightly; a weekly's names the weekly."""
    if tag != "weekly":
        return body
    first, _, rest = body.partition("\n")
    first = first.replace("nightly", "weekly").replace("#986", "#2291")
    return f"{first}\n{rest}"


def run_fields(args: argparse.Namespace) -> str:
    """The summary-line fields that mark a night the timer did not start:
    `ref=` for another rev, and `run=reduced  only=<phases>` for a
    selection (--only). The staleness check (devtools/nightly_stale.py)
    passes over either."""
    fields = f"  ref={args.rev}" if args.rev != "origin/main" else ""
    if args.only is not None:
        fields += f"  run=reduced  only={','.join(args.only)}"
    return fields


def cmd_nightly(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """The outer half of the nightly and of the weekly (`args.gate`): fetch,
    the clean checkout (NIGHTLY_WORKTREE, or WEEKLY_WORKTREE for the
    weekly), then that checkout's own test.py with --in-checkout. What runs
    is the code under test, not whatever the primary checkout has. A
    checkout that cannot be made files the run's issue here, since no inner
    half runs."""
    tag = args.gate
    primary = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
    worktree = primary / cfg[f"{tag.upper()}_WORKTREE"]
    if hip_night(args, cfg):
        worktree = worktree.with_name(f"{worktree.name}-hip")
    report = report_dir_of(args.report or str(primary / cfg["SLOW_TIER_REPORTS"]))
    title = issue_title(args, cfg)
    try:
        say(f"{tag}: fetching origin in {primary} ...")
        _git(primary, "fetch", "--quiet", "origin")
        sha = nightly_checkout(primary, worktree, args.rev)
    except NightlyError as e:
        say(f"{tag}: {e}", err=True)
        line = (
            f"test.py {tag} FAIL(rc=1)  rev={args.rev}"
            f"  stamp={time.strftime('%Y%m%d-%H%M%S')}{run_fields(args)}"
            f"  ({e})"
        )
        night = {
            "summary": line,
            "commit": args.rev,
            "host": load_metrics().host_name(cfg["METRICS_HOST"]),
            "preset": args.preset or "default",
            "metrics": None,
            "log": "(none: the checkout failed before the run)",
        }
        field = file_issue(
            title,
            False,
            night,
            lambda why=str(e): gate_body(
                tag, load_nightly_issue().failure_body(night, ["checkout"], [], [why])
            ),
            None,
            tag,
        )
        line += f"  {field}" if field else ""
        say(line, err=True)
        with (report / "summary.log").open("a") as f:
            f.write(line + "\n")
        return 1
    say(f"{tag}: {args.rev} = {sha[:12]} checked out clean in {worktree}")
    cmd = [
        sys.executable,
        str(worktree / "devtools" / "test.py"),
        tag,
        "--in-checkout",
        "--report",
        str(report),
        "--rev",
        args.rev,
    ]
    if args.preset:
        cmd += ["--preset", args.preset]
    if args.jobs:
        cmd += ["--jobs", args.jobs]
    if args.only is not None:
        cmd += ["--only", ",".join(args.only)]
    if title is not None:
        cmd += ["--issue-title", title]
    return subprocess.run(cmd, cwd=worktree, check=False).returncode


class CargoNight(NamedTuple):
    """What the nightly's cargo half brings back for the summary and the
    record."""

    rc: int
    # [passed, failed, ignored] over both cargo test runs.
    counts: list[int]
    # Every case either run reported, as cargo_cases records it.
    cases: list[dict]
    # The tier-4 cases reported ignored, as cargo_skips names them.
    skips: list[str]
    # Tier 4's `build` and `tier4` for the record (cargo_tier4's result's `stats`),
    # each absent where tier 4 did not get that far.
    stats: dict


def cargo_summary(cargo: CargoNight, tag: str, log: Path) -> str:
    """The cargo half's fields of the night's summary line, `cargo=P/F/I`
    (passed, failed and ignored over both cargo test runs) and
    `cargo-skipped=N` (the tier-4 cases that did not run), after printing
    the tier-4 skip list, each case with its reason, to stdout and `log`
    beside the summary."""
    say(
        f"{tag}: cargo tier 4 skipped: "
        + (f"{len(cargo.skips)} case(s)" if cargo.skips else "none"),
        log=log,
    )
    for skip in cargo.skips:
        say(f"{tag}:   skipped {skip}", log=log)
    return (
        f"  cargo={'/'.join(map(str, cargo.counts))}  cargo-skipped={len(cargo.skips)}"
    )


def nightly_cargo(
    tag: str,
    cfg: dict[str, str],
    preset: str,
    jobs: str,
    log: Path,
    peaks: Peaks | None = None,
    link_free: bool = True,
) -> CargoNight:
    """The nightly's cargo half: `link-free`'s tiers 1 to 3 and then `pr
    --all`'s tier 4, every crate's, on `preset`'s card under its lock, with no
    FREE_BREAKFAST_FAST_TESTS, so the slow cases run, each cargo test
    recorded (cargo_cases), and with `peaks` each under its runner and
    tier 4's cards sampled (Peaks), and its build and test run kept for
    the record (`stats`). Without `link_free` (the HIP leg), tier 4 alone."""
    counts, cases, skips, stats = [0, 0, 0], [], [], {}
    rc = 0
    if link_free:
        half = cargo_half(tag, jobs, log, fast=False, cases=True, peaks=peaks)
        rc, counts, cases = half.rc, list(half.counts), half.cases
    if rc == 0:
        options = Tier4Options(fast=False, cases=True, peaks=peaks, stats=True)
        tier4 = cargo_tier4(tag, cfg, preset, None, jobs, log, options)
        rc, skips, stats = tier4.rc, tier4.skips, tier4.stats
        counts = [c + t for c, t in zip(counts, tier4.counts, strict=True)]
        cases += tier4.cases
    else:
        say(f"{tag}: tier 4 not run -- tiers 1 to 3 failed", log=log)
    return CargoNight(rc, counts, cases, skips, stats)


CROSS_BACKEND = REPO_ROOT / "devtools" / "cross-backend-check.sh"


def nightly_cross_backend(
    tag: str, backend: str, jobs: str, log: Path
) -> tuple[int, str, dict]:
    """The night's cross-backend compile: devtools/cross-backend-check.sh
    for the backend the night's card is not, the one portability hole a
    single-backend run cannot see (CLAUDE.md). Its status for the night (1
    when the other backend does not compile, 0 when it does or could not
    run), its summary-line field (`cross-backend=HIP:pass`, `:FAIL` or
    `:skip`) and its record case. Exit 2, the check could not run, is a
    skip named with its reason, never a pass. On the CUDA night the HIP
    tree it leaves is then read by nightly_kernel_tidy, whose status and
    field join these."""
    other = "HIP" if backend.upper() == "CUDA" else "CUDA"
    cmd = [str(CROSS_BACKEND), "-j", jobs]
    say(f"{tag}: cross-backend: compiling the kernel libraries for {other}", log=log)
    began = time.monotonic()
    rc, lines = run_captured(cmd, dict(os.environ, CROSS_CHECK_BACKEND=other), log)
    seconds = round(time.monotonic() - began, 1)
    if rc == 0:
        status, rc_night = "pass", 0
        say(f"{tag}: cross-backend {other}: pass ({seconds} s)", log=log)
    elif rc == 2:
        status, rc_night = "skip", 0
        why = next(
            (x for x in reversed(lines) if x.startswith("cross-backend-check:")),
            "no reason printed",
        )
        say(f"{tag}: cross-backend {other}: SKIPPED, could not run: {why}", log=log)
    else:
        status, rc_night = "fail", 1
        say(f"{tag}: cross-backend {other}: FAILED (rc={rc}); its tail:", log=log)
        for line in lines[-20:]:
            say(f"{tag}:   {line}", log=log)
    case = {
        "name": f"devtools/cross-backend-check.sh::{other}",
        "binary": "devtools/cross-backend-check.sh",
        "status": status,
        "seconds": seconds if status != "skip" else None,
    }
    field = f"  cross-backend={other}:{'FAIL' if status == 'fail' else status}"
    if other == "HIP":
        tidy_rc, tidy_field = nightly_kernel_tidy(tag, status == "pass", jobs, log)
        rc_night, field = rc_night or tidy_rc, field + tidy_field
    return rc_night, field, case


KERNEL_TIDY = REPO_ROOT / "devtools" / "kernel-tidy.sh"


def nightly_kernel_tidy(
    tag: str, compiled: bool, jobs: str, log: Path
) -> tuple[int, str]:
    """The night's naming check of the hand-written kernel sources
    (docs/style.md, "Naming"): devtools/kernel-tidy.sh over the HIP tree the
    cross-backend compile configured, CROSS_CHECK_BUILD_DIR, when it
    `compiled`. Its status for the night (1 on a finding, 0 when there is
    none or it could not run) and its summary-line field (`kernel-tidy=pass`,
    `:FAIL` or `:skip`). Exit 2, and a tree that did not compile, is a skip
    named with its reason, never a pass."""
    if not compiled:
        why = "the cross-backend compile did not pass, so its tree is not read"
        say(f"{tag}: kernel-tidy: SKIPPED, could not run: {why}", log=log)
        return 0, "  kernel-tidy=skip"
    tree = REPO_ROOT / lib('printf %s "$CROSS_CHECK_BUILD_DIR"').stdout
    say(f"{tag}: kernel-tidy: the hand-written kernels' names, from {tree}", log=log)
    began = time.monotonic()
    rc, lines = run_captured(
        [str(KERNEL_TIDY), "--build-dir", str(tree), "-j", jobs], None, log
    )
    seconds = round(time.monotonic() - began, 1)
    if rc == 0:
        say(f"{tag}: kernel-tidy: pass ({seconds} s)", log=log)
        return 0, "  kernel-tidy=pass"
    if rc == 2:
        why = next(
            (x for x in reversed(lines) if x.startswith("kernel-tidy:")),
            "no reason printed",
        )
        say(f"{tag}: kernel-tidy: SKIPPED, could not run: {why}", log=log)
        return 0, "  kernel-tidy=skip"
    say(f"{tag}: kernel-tidy: FAILED (rc={rc}); its tail:", log=log)
    for line in lines[-20:]:
        say(f"{tag}:   {line}", log=log)
    return 1, "  kernel-tidy=FAIL"


def nightly_plan(args: argparse.Namespace, cfg: dict[str, str]) -> list[str]:
    """What `nightly --dry-run` prints: the night's phases, in nightly_run's
    order, and what each runs; under --only, the selected phases alone and
    what a selection never runs. Nothing is fetched or run."""
    plan = night_plan(args, cfg)
    if args.only is None:
        return plan
    hip = hip_night(args, cfg)
    steps = tuple(
        f"{(HIP_NIGHT_PHASES if hip else NIGHT_PHASES).get(k)}." for k in args.only
    )
    night = plan[-1] if hip else plan[-2]
    return [
        *plan[:2],
        f"only {','.join(args.only)}: a reduced run, run=reduced on its summary line",
        *[line for line in plan if line.startswith(steps)],
        f"not run: {night.split('. ', 1)[1]}, a full night's alone; a checkout"
        " that cannot be made files nothing either",
    ]


def night_plan(args: argparse.Namespace, cfg: dict[str, str]) -> list[str]:
    """The whole night's plan, nightly_plan's without --only."""
    preset = args.preset or "default"
    backend = backend_of_preset(preset, cfg)
    if backend == "hip":
        return [
            f"{args.rev} checked out clean in {cfg['NIGHTLY_WORKTREE']}-hip, then"
            " its own test.py",
            f"preset={preset}  card={backend}  the HIP leg",
            "every case, unskipped (no FREE_BREAKFAST_FAST_TESTS)",
            "1. cargo half, tier 4 alone: tier 4 of every crate (the tests under"
            " the hip card lock); slow"
            " cases included; each cargo test --no-fail-fast, tier 4's counts per"
            " crate; each test binary under devtools/case_runner.py (case times,"
            " peak RSS, a deadline naming the cases a hung binary still runs),"
            " the card's memory sampled while the tests run",
            "not run here: pytest, tiers 1 to 3, the cross-backend compile,"
            " coverage and the timing page, which need no HIP card and are the"
            " CUDA leg's",
            "2. the metrics record (preset=hip), the slow-case check's list,"
            f" the night's issue ({HIP_NIGHT_TITLE!r})",
        ]
    return [
        f"{args.rev} checked out clean in {cfg['NIGHTLY_WORKTREE']}, then its"
        " own test.py",
        f"preset={preset}  card={backend}",
        "every case, unskipped (no FREE_BREAKFAST_FAST_TESTS)",
        "1. pytest: the whole suite, slow included, each case under its timeout"
        f" and the phase under its {PYTEST_DEADLINE:g} s deadline",
        "2. cargo half: tiers 1 to 3 (cargo test over the"
        " link-free crates, cargo doc over every member), then tier 4 of every"
        f" crate (the tests under the {backend} card lock); slow cases"
        " included; each cargo test --no-fail-fast, so a failing binary"
        " leaves every later crate run, and tier 4's counts per crate;"
        " each test binary under devtools/case_runner.py (case"
        " times, peak RSS, a deadline naming the cases a hung binary still"
        " runs), the cards' memory sampled while tier 4's tests run",
        f"3. cross-backend: devtools/cross-backend-check.sh for"
        f" {'HIP' if backend.upper() == 'CUDA' else 'CUDA'}, the kernel libraries"
        " compiled for the backend the card is not; exit 2 (could not run) a"
        " named skip; then devtools/kernel-tidy.sh, the hand-written kernels'"
        " names by clang-tidy from that HIP tree's compile commands",
        "4. coverage: cargo llvm-cov over tiers 1 to 3 and every crate's tier 4"
        f" under the {backend} card lock, every case unskipped, merged; the"
        " per-crate table held to devtools/coverage_floor.toml and appended to metrics"
        " (coverage/YYYY-MM.jsonl); the badge and the HTML report pushed to the"
        " badges branch, and docs.yml dispatched to serve it on Pages",
        "5. the metrics record (with the case times, the peaks, and tier 4's"
        " build and binaries), the"
        " slow-case check's list, the night's issue",
        "6. timing: the page of this host's records rendered, pushed to the"
        " badges branch under timing/, and docs.yml dispatched",
    ]


def nightly_run(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """The inner half, in the nightly checkout: pytest, then the cargo half
    (its tier 4 under the card), the other backend's compile
    (nightly_cross_backend), the coverage run (nightly_coverage), then the
    record and the issue. Under --only, the selected phases alone,
    then the summary line, marked reduced (run_fields)."""
    tag = "nightly"
    failed: list[str] = []
    preset = args.preset or "default"
    backend = backend_of_preset(preset, cfg)
    # The HIP leg: a night on a HIP preset, its timer's own.
    hip = backend == "hip"

    def runs(phase: str) -> bool:
        return args.only is None or phase in args.only

    jobs = args.jobs or cfg["BUILD_JOBS"]
    report = report_dir_of(args.report or cfg["SLOW_TIER_REPORTS"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rev, diff_hash = tree_rev()
    if diff_hash:
        say(
            f"{tag}: {REPO_ROOT} has tracked changes at {rev} -- not a clean checkout",
            err=True,
        )
        return 2
    log = report / f"nightly-{stamp}-{rev}-{preset}.log"
    results = log.with_suffix(".results")
    say(f"{tag}: {REPO_ROOT} @ {rev}  preset={preset} -> {log}")
    metrics = load_metrics()
    started = utc_now()

    # 1. Everything, unskipped: pytest, then the cargo half, whose tier 4
    # takes the card by itself.
    if runs("pytest") or runs("cargo"):
        say(f"{tag}: every case, unskipped (no FREE_BREAKFAST_FAST_TESTS)", log=log)
    if args.only is not None:
        say(
            f"{tag}: only {','.join(args.only)}: a reduced run; no record, no"
            " slow-case check, no issue",
            log=log,
        )
    os.environ.pop("FREE_BREAKFAST_FAST_TESTS", None)
    results.mkdir(parents=True, exist_ok=True)
    if not hip and not runs("pytest"):
        prc, pytest_field, pytest_failed, pytest_cases = 0, "", [], []
    elif hip:
        # The HIP leg: tier 4 alone. Everything else needs no HIP card and
        # is the CUDA leg's, its one home.
        say(
            f"{tag}: the HIP leg: tier 4 of every crate; pytest, tiers 1 to 3,"
            " the cross-backend compile, coverage and the timing page are the"
            " CUDA leg's",
            log=log,
        )
        prc, pytest_field, pytest_failed, pytest_cases = 0, "", [], []
    else:
        mark = log.stat().st_size if log.is_file() else 0
        prc = python_half(tag, cfg, log, results / "pytest.xml")
        lines = pytest_lines(log, mark)
        pytest_field, pytest_failed = pytest_report(tag, lines, log)
        pytest_cases = run_cases(metrics, results) or lines.cases()
    peaks = Peaks(backend, results / "rss.jsonl", metrics)
    cmark = log.stat().st_size if log.is_file() else 0
    if runs("cargo"):
        cargo = nightly_cargo(tag, cfg, preset, jobs, log, peaks, not hip)
        cargo_field, cargo_failed = cargo_unfinished_report(tag, log, cmark)
    else:
        cargo = CargoNight(0, [0, 0, 0], [], [], {})
        cargo_field, cargo_failed = "", []
    rc = prc or cargo.rc
    if prc:
        failed.append(
            f"pytest (rc={prc}"
            + (
                f", killed at its {PYTEST_DEADLINE:g} s deadline"
                if prc == DEADLINE_RC
                else ""
            )
            + ")"
        )
    failed += pytest_failed
    if cargo.rc:
        failed.append(f"cargo half (rc={cargo.rc})")
    failed += cargo_failed
    cross_rc, cross_field, cross_cases = 0, "", []
    cov_rc, cov_field, under = 0, "", []
    if not hip and runs("cross-backend"):
        cross_rc, cross_field, cross_case = nightly_cross_backend(
            tag, backend, jobs, log
        )
        cross_cases = [cross_case]
    if not hip and runs("coverage"):
        cov_rc, cov_field, under = nightly_coverage(
            tag, cfg, preset, jobs, log, cargo.rc
        )
    rc = rc or cross_rc
    if cross_rc:
        failed.append(cross_field.strip())
    rc = rc or cov_rc
    if cov_rc:
        failed.append(f"coverage (rc={cov_rc})")
    failed += [f"coverage floor: {u}" for u in under]

    # 2. The record, pass or fail.
    verdict = "PASS" if rc == 0 else f"FAIL(rc={rc})"
    # mode= names the log, as nightly_stale.py rebuilds its path.
    summary = (
        f"test.py nightly {verdict}  rev={rev}  preset={preset}  mode=nightly"
        f"  stamp={stamp}{run_fields(args)}"
    )
    summary += (
        pytest_field
        + (cargo_summary(cargo, tag, log) if runs("cargo") else "")
        + cargo_field
        + cross_field
        + cov_field
    )
    if args.only is not None:
        # A reduced run: no record (it would read as a night), no slow-case
        # check (it reads that record), no issue (its pass must not close a
        # failed night's); the timing page if selected, then the line.
        for line in failed:
            say(f"{tag}: failed: {line}", err=True, log=log)
        if runs("timing") and not hip:
            nightly_timing(tag, cfg, log)
        say(summary, log=log)
        with (report / "summary.log").open("a") as f:
            f.write(summary + "\n")
        return rc
    try:
        gpu, tools = metrics.probe(REPO_ROOT / f"build-{backend}", backend)
        record = metrics.make_record(
            kind="nightly",
            started=started,
            finished=utc_now(),
            where=metrics.Where(
                commit=_git(REPO_ROOT, "rev-parse", "HEAD"),
                backend=backend,
                preset=preset,
                gpu=gpu,
                toolchain=tools,
                host=metrics.host_name(cfg["METRICS_HOST"]),
            ),
            cases=pytest_cases + cargo.cases + cross_cases,
            result="pass" if rc == 0 else "fail",
            extras=metrics.Extras(
                peak_rss=peaks.rss(),
                peak_device=peaks.device(),
                build=cargo.stats.get("build"),
                tier4=cargo.stats.get("tier4"),
            ),
        )
        root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
        sha, where = metrics.append(record, REPO_ROOT, root / cfg["METRICS_WORKTREE"])
        say(
            f"{tag}: metrics: {len(record['cases'])} case(s), host"
            f" {record['host']!r} -> {where} @ {sha[:12]}",
            log=log,
        )
        summary += f"  metrics={sha[:12]}"
        recorded = True
        report_peaks(record, tag, log)
        worktree = root / cfg["METRICS_WORKTREE"]
        if slow := slow_report(record, tag, log, worktree):
            failed.append(
                f"slow cases: {slow} gate-set case(s) over the bar"
                " or binary(ies) over the budget"
            )
            rc = rc or 1
    except (metrics.MetricsError, NightlyError, OSError, ValueError, SyntaxError) as e:
        say(f"{tag}: metrics: FAILED to record the run: {e}", err=True, log=log)
        summary += "  metrics=FAILED"
        failed.append("metrics: the record was not written")
        rc = rc or 1
        recorded = False
        sha = None

    # 3. The issue: opened or commented on by a failure, closed by the
    # next pass. A record that failed after the tests passed fails the
    # night, and so does an issue that could not be filed.
    if rc != 0 and verdict == "PASS":
        summary = summary.replace(" PASS ", f" FAIL(rc={rc}) ", 1)
    night = {
        "summary": summary,
        "commit": record["commit"] if recorded else rev,
        "host": metrics.host_name(cfg["METRICS_HOST"]),
        "preset": preset,
        "metrics": sha[:12] if sha else None,
        "log": str(log),
    }
    field = file_issue(
        args.issue_title,
        rc == 0,
        night,
        lambda: nightly_issue_body(night, failed, record if recorded else None, log),
        log,
        tag,
    )
    if field == "issue=FAILED" and rc == 0:
        rc = 1
        summary = summary.replace(" PASS ", f" FAIL(rc={rc}) ", 1)
    if field:
        summary += f"  {field}"
    # 4. The timing page, from the records the night just added to: the
    # CUDA leg's, so the page's newest night is always that leg's.
    if not hip:
        nightly_timing(tag, cfg, log)
    say(summary, log=log)
    with (report / "summary.log").open("a") as f:
        f.write(summary + "\n")
    return rc


def report_peaks(record: dict, tag: str, log: Path) -> None:
    """The record's peaks, one line: the largest test process's RSS and
    each card's peak memory."""
    rss = record["peak_rss"]
    cards = record["peak_device"] or []
    say(
        f"{tag}: peaks: rss "
        + (f"{rss['mib']} MiB ({rss['binary']})" if rss else "none")
        + "; device "
        + (
            ", ".join(
                f"card {c['index']} {c['peak_mib']}/{c['total_mib']} MiB" for c in cards
            )
            or "none"
        ),
        log=log,
    )


def nightly_coverage(
    tag: str, cfg: dict[str, str], preset: str, jobs: str, log: Path, cargo_rc: int
) -> tuple[int, str, list[str]]:
    """The night's coverage run (coverage_run, every crate), once the cargo
    half has passed, held to the committed floors (coverage_floor_report)
    and its `coverage` record appended to `metrics`. Its status (a failed
    run, a number under LEAST_FLOOR, or a record not written, fails the
    night; a number under its mark alone warns), its summary-line fields
    (`coverage=NN.N%`, `coverage-floor=`, and the record's
    `coverage-metrics=` commit), and each floor failure, for the night's
    issue."""
    if cargo_rc:
        say(f"{tag}: coverage not run -- the cargo half failed", log=log)
        return 0, "  coverage=none", []
    started = utc_now()
    run = coverage_run(tag, cfg, preset, None, jobs, log)
    field = coverage_summary(run)
    if not run.crates:
        return run.rc or 1, field, []
    under, floor_field = coverage_floor_report(tag, run.crates, log)
    field += floor_field
    rc = run.rc or (1 if under else 0)
    metrics = load_metrics()
    try:
        record = coverage_record(
            run,
            cfg=cfg,
            backend=backend_of_preset(preset, cfg),
            preset=preset,
            started=started,
            finished=utc_now(),
        )
        root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
        sha, where = metrics.append_coverage(
            record, REPO_ROOT, root / cfg["METRICS_WORKTREE"]
        )
    except (metrics.MetricsError, NightlyError, OSError, ValueError) as e:
        say(f"{tag}: coverage: FAILED to record: {e}", err=True, log=log)
        return rc or 1, field + "  coverage-metrics=FAILED", under
    say(
        f"{tag}: coverage: {len(record['crates'])} crate(s) -> {where} @ {sha[:12]}",
        log=log,
    )
    # The README's badge and the report it links to, on Pages through
    # docs.yml. Cosmetic, so a page, a push or a trigger that fails is said
    # and the night goes on.
    pages = None
    try:
        if run.report is None:
            raise OSError("the run wrote no coverage.lcov")
        pages = metrics.coverage_pages(
            record,
            run.report.read_text(),
            REPO_ROOT,
            members_dirs(),
            coverage_floors(COVERAGE_FLOOR.read_text(), str(COVERAGE_FLOOR)),
        )
        html = run.report.parent / "html"
        for rel, text in pages.items():
            (html / rel).parent.mkdir(parents=True, exist_ok=True)
            (html / rel).write_text(text)
        say(f"{tag}: coverage: {len(pages)} page(s) -> {html}", log=log)
    except (metrics.MetricsError, CargoError, OSError, ValueError) as e:
        say(f"{tag}: coverage: no report pages: {e}", err=True, log=log)
    try:
        badge = metrics.publish_badge(record, REPO_ROOT, pages=pages)
        say(
            f"{tag}: coverage: badge -> {metrics.BADGE_BRANCH} @ {badge[:12]}",
            log=log,
        )
    except metrics.MetricsError as e:
        say(f"{tag}: coverage: badge not published: {e}", err=True, log=log)
    else:
        pages_dispatch(f"{tag}: coverage", log)
    return rc, field + f"  coverage-metrics={sha[:12]}", under


def nightly_issue_body(
    night: dict, failed: list[str], record: dict | None, log: Path
) -> str:
    """A failed night's issue body: its failing cases from the record, and
    the end of its log."""
    ni = load_nightly_issue()
    text = log.read_text(errors="replace") if log.is_file() else ""
    return ni.failure_body(
        night, failed, record["cases"] if record else [], ni.excerpt(text)
    )
