"""The arguments and the dispatch: `parse` and `main`.

`parse` prints this module's `__doc__`, which devtools/test.py sets to its own
docstring, the gates' usage.
"""

from __future__ import annotations

import argparse
import os
import resource

from .cargo import (
    cmd_cargo_lint,
    cmd_link_free,
)
from .coverage import (
    cmd_coverage,
)
from .nightly import (
    NIGHT_PHASES,
    cmd_nightly,
    night_phases,
    nightly_plan,
    nightly_run,
    only_refused,
)
from .pr import (
    cmd_pr,
    nightly_warning,
)
from .push import (
    cmd_push,
)
from .shared import (
    REPO_ROOT,
    read_config,
    say,
    strip_git_env,
)
from .slow_cases import (
    cmd_slow_cases,
)
from .timing_page import (
    cmd_timing,
)
from .weekly import (
    weekly_plan,
    weekly_run,
)


def parse(argv: list[str]) -> argparse.Namespace:
    """The gate and its options."""
    parser = argparse.ArgumentParser(
        prog="devtools/test.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="More in devtools/test.py's docstring and docs/testing.md.",
    )
    gates = parser.add_subparsers(
        dest="gate",
        required=True,
        metavar="{push,pr,nightly,weekly,coverage,slow-cases,timing,link-free,"
        "cargo-lint}",
    )
    push = gates.add_parser("push", help="what the pre-push hook runs: tier 4")
    pr = gates.add_parser(
        "pr", help="push's tier 4 over the working tree, by hand (no gate)"
    )
    nightly = gates.add_parser("nightly", help="what the timer runs")
    weekly = gates.add_parser(
        "weekly",
        help="what the weekly timer runs: memcheck and ASan over tier 4, Miri and"
        " the mutant round over tier 3",
    )
    coverage = gates.add_parser(
        "coverage", help="line coverage over tiers 1 to 4, per crate"
    )
    slow = gates.add_parser(
        "slow-cases",
        help="the latest nightly's gate-set cases over the bar, not"
        " representatives, and binaries over their budget",
    )
    slow.add_argument(
        "--preset",
        help="the nightly leg whose record is read: hip for the HIP leg's"
        " (default: default, the CUDA leg's)",
    )
    slow.add_argument(
        "--bar",
        type=float,
        help="the bar, in seconds (default: metrics.py's SLOW_BAR, 1.5)",
    )
    timing = gates.add_parser(
        "timing",
        help="the timing page from this host's metrics records, published nowhere",
    )
    timing.add_argument(
        "--report", help="writes <report>/timing/ (default: SLOW_TIER_REPORTS)"
    )
    gates.add_parser(
        "link-free",
        help="tiers 1 to 3: cargo test and cargo doc over the link-free crates (CI's)",
    )
    lint = gates.add_parser(
        "cargo-lint", help="cargo fmt --check and clippy on the link-free crates (CI's)"
    )
    lint.add_argument(
        "--fmt-only",
        action="store_true",
        help="cargo fmt --check alone (the commit hook's mirror)",
    )
    for p in (push, pr):
        p.add_argument(
            "--preset",
            help="the card tier 4 runs on: hip, or default for CUDA"
            " (default: CMAKE_PRESET)",
        )
    for p in (nightly, weekly, coverage):
        p.add_argument(
            "--preset", help="the card tier 4 runs on (default: default, the CUDA card)"
        )
    for p in (push, pr, nightly, weekly, coverage):
        p.add_argument("-j", "--jobs", help="compile jobs (default: BUILD_JOBS)")
    coverage.add_argument(
        "--crate",
        action="append",
        help="the run over this crate alone, in its tier (repeatable)",
    )
    coverage.add_argument("--report", help="log directory (default: SLOW_TIER_REPORTS)")
    push.add_argument(
        "--no-cache",
        action="store_true",
        help="run every selected crate's tier 4, whatever the store holds"
        " (FB_GATE_CACHE=0 too)",
    )
    push.add_argument(
        "--dry-run",
        action="store_true",
        help="say whether tier 4 would run, and over which crates; run nothing",
    )
    nightly.add_argument(
        "--only",
        type=night_phases,
        metavar="PHASE[,PHASE...]",
        help="a reduced run of these phases alone: "
        + ", ".join(NIGHT_PHASES)
        + " (the HIP leg: cargo); it writes no record and files no issue",
    )
    weekly.set_defaults(only=None)
    for p in (nightly, weekly):
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="say what the run would do, and fetch and run nothing",
        )
    pr.add_argument(
        "--all",
        action="store_true",
        help="tier 4 over every crate that links, not only the affected ones",
    )
    pr.add_argument("--report", help="log directory (default: SLOW_TIER_REPORTS)")
    for p in (nightly, weekly):
        p.add_argument(
            "--rev", default="origin/main", help="what to test (default: origin/main)"
        )
        p.add_argument(
            "--report",
            help="log directory (default: SLOW_TIER_REPORTS, primary checkout)",
        )
        p.add_argument(
            "--issue-title",
            help="file the run's GitHub issue under this title (default: one for"
            " origin/main; another rev files none)",
        )
        # Internal: the outer half re-runs the clean checkout's own test.py
        # with it, once the checkout is made.
        p.add_argument("--in-checkout", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse(argv)
    strip_git_env()
    if args.gate == "cargo-lint":
        # No config.sh: CI's lint job runs it with nothing but the toolchain.
        return cmd_cargo_lint(fmt_only=args.fmt_only)
    os.chdir(REPO_ROOT)
    # No core files: a case that aborts on purpose left `core` in its crate's
    # directory, untracked, on every run.
    resource.setrlimit(
        resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1])
    )
    if args.gate == "link-free":
        # No config.sh either: CI's link-free job.
        return cmd_link_free()
    cfg = read_config()
    if args.gate == "nightly":
        if why := only_refused(args, cfg):
            say(f"nightly: {why}", err=True)
            return 2
        if args.dry_run:
            for line in nightly_plan(args, cfg):
                say(f"nightly: {line}")
            return 0
        if args.in_checkout:
            return nightly_run(args, cfg)
        return cmd_nightly(args, cfg)
    if args.gate == "weekly":
        if args.dry_run:
            for line in weekly_plan(args, cfg):
                say(f"weekly: {line}")
            return 0
        if args.in_checkout:
            return weekly_run(args, cfg)
        return cmd_nightly(args, cfg)
    if args.gate == "coverage":
        return cmd_coverage(args, cfg)
    if args.gate == "slow-cases":
        return cmd_slow_cases(args, cfg)
    if args.gate == "timing":
        return cmd_timing(args, cfg)
    rc = cmd_push(args, cfg) if args.gate == "push" else cmd_pr(args, cfg)
    nightly_warning(cfg, args.gate)
    return rc
