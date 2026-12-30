"""The weekly's memcheck leg: tier 4 under compute-sanitizer (docs/testing.md,
"Sanitizers").
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    CargoError,
    Counts,
    cargo_cmd,
    cargo_counts,
    slow_line,
)
from .case_runner import (
    host_triple,
    runner_var,
)
from .libtest import (
    CARGO_RESULT,
    CARGO_RUNNING,
    cargo_binary,
)
from .selection import (
    tier4_crates,
)
from .shared import (
    REPO_ROOT,
    Card,
    backend_of_preset,
    fast_env,
    run_captured,
    run_logged,
    say,
)
from .tier4 import (
    TIER5_PREFIX,
    TIER5_REASON,
    build_library,
    cargo_listed,
    cargo_skips,
    device_probe,
    toolchain_unavailable,
)

# The weekly's memcheck leg (docs/testing.md, "Sanitizers"): tier 4's test
# binaries under compute-sanitizer, through cargo's runner. CUDA only.
# --error-exitcode=1 is load-bearing: the tool exits 0 with errors reported.
# --require-cuda-init=no: a binary that never calls the runtime (a test that
# reads cargo's graph) is not an error.
# --force-synchronization-limit: memcheck holds each launch's record, on the
# host and the device, until its stream synchronizes, and a case that queues
# its whole pipeline on one stream grew it by 4.6 GiB in two minutes until
# the tool could track no launch; a sync every 1024 launches bounds
# it, a bound and no tuning (docs/testing.md, "The weekly run").
MEMCHECK_SYNC_LIMIT = 1024


MEMCHECK_FLAGS = (
    "--tool",
    "memcheck",
    "--error-exitcode=1",
    "--require-cuda-init=no",
    "--print-limit",
    "100",
    "--force-synchronization-limit",
    str(MEMCHECK_SYNC_LIMIT),
)


MEMCHECK_TOOL = "/usr/local/cuda/bin/compute-sanitizer"


MEMCHECK_SUMMARY = re.compile(r"^=+ ERROR SUMMARY: (\d+) errors?$")


# The sanitizer's own failure, which its ERROR SUMMARY counts beside the
# memory errors: a launch it did not track, so its coverage is lost, and no
# error in the binary's code. Matched anywhere in a line, since it can
# land mid-line after a case's name.
MEMCHECK_INTERNAL = "Internal Sanitizer Error"


# The leg's self-check: one out-of-bounds device write, in a case only its
# feature builds, which no gate passes (recipes/gpu/tests/planted_oob.rs).
PLANTED_CRATE = "fb-recipes"


PLANTED_FEATURE = "planted-oob"


PLANTED_TEST = "planted_oob"


# The tier-4 crates the leg leaves out whole, and the cases it leaves out of
# the rest as libtest filters, each with why. Both are empty: the whole tier
# fits the week (docs/testing.md, "The weekly run", has the timing). Every
# case left out is listed, with its reason, by each run.
MEMCHECK_LEFT_OUT: dict[str, str] = {}


MEMCHECK_SKIPS: dict[str, str] = {}


# rustdoc sets RUSTDOC_DOCTEST_BIN_PATH only for a merged doc-test binary it
# runs itself; under a runner it leaves it unset, and the binary then runs
# every doc-test in one process (devtools/case_runner.py, the nightly's
# runner, says the same). Set to /proc/self/exe, the merged binary runs each
# doc-test as a child of its own, which memcheck follows.
DOCTEST_BIN = {"RUSTDOC_DOCTEST_BIN_PATH": "/proc/self/exe"}


class WeeklyLeg(NamedTuple):
    """What the memcheck leg brings back for the summary line."""

    rc: int
    # The wrapped run's cases.
    counts: Counts
    # One `<binary>: N memcheck error(s)` per binary that reported any.
    errors: list[str]
    # Every tier-4 case the leg did not wrap, as `<binary>: <case> -- why`.
    unwrapped: list[str]
    # One `<binary>: N launch(es) memcheck did not track` per binary whose
    # coverage the sanitizer's own failures lost.
    lost: list[str]


def memcheck_tool() -> str | None:
    """compute-sanitizer: on PATH, else where the CUDA image installs it."""
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    return MEMCHECK_TOOL if os.access(MEMCHECK_TOOL, os.X_OK) else None


def runner_env(tool: str, triple: str) -> dict[str, str]:
    """CARGO_TARGET_<TRIPLE>_RUNNER set to memcheck: cargo runs each test
    binary under it, as CMAKE_TEST_LAUNCHER ran each ctest one."""
    return {runner_var(triple): shlex.join([tool, *MEMCHECK_FLAGS])}


def memcheck_findings(lines: list[str]) -> tuple[list[str], list[str]]:
    """Each test binary's memory errors and its lost coverage, apart: one
    `<binary>: N memcheck error(s)` for each whose ERROR SUMMARY counts
    more than its Internal Sanitizer Errors, and one `<binary>: N
    launch(es) memcheck did not track (Internal Sanitizer Error): its
    coverage is lost` for each that printed any, the binary named as
    cargo_counts names it. The summary counts both kinds; the internal
    ones are each printed, whatever --print-limit says."""
    errors: list[str] = []
    lost: list[str] = []
    name = "?"
    internal = 0
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            name = cargo_binary(m)
            internal = 0
        elif MEMCHECK_INTERNAL in line:
            internal += 1
        elif m := MEMCHECK_SUMMARY.match(line.strip()):
            if (count := int(m.group(1)) - internal) > 0:
                errors.append(f"{name}: {count} memcheck error(s)")
            if internal:
                lost.append(
                    f"{name}: {internal} launch(es) memcheck did not track"
                    f" ({MEMCHECK_INTERNAL}): its coverage is lost"
                )
            internal = 0
    return errors, lost


def memcheck_errors(lines: list[str]) -> list[str]:
    """One `<binary>: N memcheck error(s)` for each test binary whose
    ERROR SUMMARY counts any memory error (memcheck_findings)."""
    return memcheck_findings(lines)[0]


def planted_verdict(rc: int, lines: list[str]) -> str | None:
    """None when the planted case ran as the self-check needs: memcheck
    reported its write, the case itself passed, and the run exited
    non-zero. Else why the leg cannot be trusted."""
    errors = memcheck_errors(lines)
    passed = any(
        (m := CARGO_RESULT.match(line)) and m.group(1) == "1" for line in lines
    )
    if rc == 0:
        if errors:
            return (
                "memcheck reported the planted write but the run exited 0:"
                " --error-exitcode=1 is ignored"
            )
        return "the planted write passed: memcheck did not wrap the test binary"
    if not errors:
        return f"the planted case failed (exit {rc}) with no memcheck error counted"
    if not passed:
        return "the planted case itself failed: its failure is not memcheck's"
    return None


def cargo_listing(
    selected: list[str],
    args: list[str],
    env: dict[str, str],
    log: Path,
    test: list[str] | None = None,
) -> tuple[int, list[str]]:
    """`cargo test <selected> -- --list <args>`'s lines, unwrapped: a
    listing runs no case under the tool. `test` replaces `cargo test
    --locked` (the ASan leg's nightly command)."""
    cmd = [*(test or cargo_cmd("test")), *selected, "--", "--list", *args]
    return run_captured(cmd, env, log, f"--- weekly listing: {' '.join(cmd)} ---")


def memcheck_build(
    tag: str, cmds: list[list[str]], env: dict[str, str], log: Path
) -> int:
    """The leg's test binaries built, each of `cmds` in turn: 0, or the
    exit status of the first that failed, said."""
    for build_cmd in cmds:
        if rc := run_logged(build_cmd, env, log):
            say(f"{tag}: memcheck: FAILED to build: {' '.join(build_cmd)}", err=True)
            return rc
    return 0


def memcheck_planted_case(
    tag: str, build: Path, planted: list[str], wrapped: dict[str, str], log: Path
) -> bool:
    """The self-check, on the card: whether wwr sees a device and the
    planted case failed under the runner by memcheck's count alone
    (planted_verdict); each said."""
    count, seen = device_probe(build)
    say(f"{tag}:   {seen}", log=log)
    if not count:
        say(f"{tag}: memcheck: no device, so nothing to check", err=True)
        return False
    rc, lines = run_captured(planted, wrapped, log)
    if why := planted_verdict(rc, lines):
        say(f"{tag}: memcheck self-check FAILED: {why}", err=True, log=log)
        return False
    say(f"{tag}:   self-check: the planted write failed the run, as it must")
    return True


def memcheck_listings(
    tag: str,
    lines: list[str],
    selected: list[str],
    left_out: list[str],
    env: dict[str, str],
    log: Path,
) -> tuple[int, list[str]]:
    """Every tier-4 case the run `lines` did not wrap, each with its
    reason: the cases it reported ignored, and, listed, tier 5's, those
    MEMCHECK_SKIPS filters out and the crates `left_out`. The status of a
    listing that failed, said, else 0, with the cases read till then."""
    targets = ["--lib", "--bins", "--tests"]
    unwrapped = cargo_skips(lines)
    listings = [
        (
            [*selected, *targets],
            ["--include-ignored", TIER5_PREFIX],
            f"{TIER5_REASON}, and the weekly sees one",
        ),
        *(
            ([*selected, *targets], ["--include-ignored", p], why)
            for p, why in MEMCHECK_SKIPS.items()
        ),
        *(
            (["-p", c, *sel], ["--include-ignored"], MEMCHECK_LEFT_OUT[c])
            for c in left_out
            for sel in (targets, ["--doc"])
        ),
    ]
    for sel, args, why in listings:
        lrc, listed = cargo_listing(sel, args, env, log)
        if lrc != 0:
            say(f"{tag}: memcheck: FAILED to list the unwrapped cases", err=True)
            return lrc, unwrapped
        unwrapped += cargo_listed(listed, why)
    return 0, unwrapped


def memcheck_counts_line(tag: str, leg: WeeklyLeg, start: float, log: Path) -> None:
    """The leg's result said: its counts line, timed from `start`, each
    binary's errors and lost coverage, every case not wrapped, and cargo's
    exit status (`leg.rc`) where it failed."""
    counts, errors, lost, unwrapped = leg.counts, leg.errors, leg.lost, leg.unwrapped
    say(
        f"{tag}:   memcheck: {counts.passed} passed, {counts.failed} failed,"
        f" {counts.ignored} ignored, {len(errors)} binary(ies) with errors,"
        f" {len(lost)} with lost coverage ({time.monotonic() - start:.0f}s)",
        log=log,
    )
    for e in errors:
        say(f"{tag}:   {e}", log=log)
    for e in lost:
        say(f"{tag}: memcheck FAILED: lost coverage: {e}", err=True, log=log)
    if unwrapped:
        say(f"{tag}: memcheck did not wrap {len(unwrapped)} case(s):", log=log)
        for u in unwrapped:
            say(f"{tag}:   unwrapped {u}", log=log)
    else:
        say(f"{tag}: memcheck did not wrap: none", log=log)
    if leg.rc:
        say(f"{tag}: memcheck FAILED: cargo test exited {leg.rc}", err=True)


def weekly_memcheck(
    tag: str, cfg: dict[str, str], preset: str, jobs: str, log: Path
) -> WeeklyLeg:
    """The memcheck leg: every crate tier 4 tests (every one that links the
    library), its test binaries -- the libraries', binaries' and tests/
    targets' -- and its doc-tests, each doc-test its own process
    (DOCTEST_BIN), but the crates MEMCHECK_LEFT_OUT names, run under
    compute-sanitizer memcheck through cargo's runner, on the CUDA card
    under its lock, device cases included, one test thread, the slow cases
    returning at once (FREE_BREAKFAST_FAST_TESTS). First the self-check:
    the planted case (PLANTED_TEST) must fail under the same runner by
    memcheck's count alone, or the leg is refused. Every tier-4 case not
    wrapped is listed with its reason."""
    fail = WeeklyLeg(1, Counts(), [], [], [])
    if backend_of_preset(preset, cfg) != "cuda":
        say(f"{tag}: memcheck is CUDA only; preset {preset} is not", err=True)
        return fail._replace(rc=2)
    tool = memcheck_tool()
    if tool is None:
        say(f"{tag}: compute-sanitizer not found (PATH, {MEMCHECK_TOOL})", err=True)
        return fail._replace(rc=2)
    if why := toolchain_unavailable():
        say(f"{tag}: {why}", err=True)
        return fail._replace(rc=2)
    try:
        every = tier4_crates(None)
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: memcheck: cannot read the workspace graph: {e}", err=True)
        return fail
    crates = [c for c in every if c not in MEMCHECK_LEFT_OUT]
    left_out = [c for c in every if c in MEMCHECK_LEFT_OUT]
    say(f"{tag}: memcheck over {len(crates)} crate(s): {' '.join(crates)}", log=log)
    if rc := build_library(tag, "cuda", jobs, log):
        return fail._replace(rc=rc)
    build = REPO_ROOT / "build-cuda"
    env = dict(
        fast_env(),
        CARGO_TARGET_DIR=str(REPO_ROOT / "target" / "cuda"),
        FB_RUST_BUILD_DIR=str(build),
    )
    wrapped = env | runner_env(tool, host_triple())
    say(f"{tag}: memcheck runner: {shlex.join([tool, *MEMCHECK_FLAGS])}", log=log)
    jflag = ["-j", jobs] if jobs else []
    selected = [a for c in crates for a in ("-p", c)]
    targets = ["--lib", "--bins", "--tests"]
    planted = cargo_cmd(
        "test",
        *jflag,
        *("-p", PLANTED_CRATE, "--features", PLANTED_FEATURE),
        *("--test", PLANTED_TEST),
    )
    cmd = cargo_cmd("test", *jflag, "--no-fail-fast", *selected, *targets)
    cmd += ["--", "--test-threads=1", "--include-ignored"]
    for pattern in [TIER5_PREFIX, *MEMCHECK_SKIPS]:
        cmd += ["--skip", pattern]
    docs = cargo_cmd("test", *jflag, "--no-fail-fast", *selected, "--doc")
    # Built before the card is taken: the build needs no device.
    builds = [
        [*planted, "--no-run"],
        cargo_cmd("test", *jflag, *selected, *targets, "--no-run"),
    ]
    if rc := memcheck_build(tag, builds, env, log):
        return fail._replace(rc=rc)
    with Card("cuda", cfg):
        if not memcheck_planted_case(tag, build, planted, wrapped, log):
            return fail
        start = time.monotonic()
        rc, lines = run_captured(cmd, wrapped, log)
        doc_rc, doc_lines = run_captured(docs, wrapped | DOCTEST_BIN, log)
        rc = rc or doc_rc
        lines += doc_lines
    rows, counts = cargo_counts(lines)
    for row in rows:
        say(f"{tag}:   {row}", log=log)
    say(f"{tag}:   {slow_line(fast=True)}", log=log)
    errors, lost = memcheck_findings(lines)
    lrc, unwrapped = memcheck_listings(tag, lines, selected, left_out, env, log)
    if lrc != 0:
        return WeeklyLeg(lrc, counts, errors, unwrapped, lost)
    memcheck_counts_line(
        tag, WeeklyLeg(rc, counts, errors, unwrapped, lost), start, log
    )
    # A launch the sanitizer did not track is a case it did not check:
    # the leg fails on it whatever cargo's exit says.
    return WeeklyLeg(rc or (1 if lost else 0), counts, errors, unwrapped, lost)
