"""The weekly's Miri leg (docs/testing.md, "Sanitizers")."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    CargoError,
    Counts,
    cargo_counts,
    cargo_env,
    cargo_query,
    link_free_crates,
    rust_nightly,
    slow_line,
)
from .libtest import (
    CARGO_RUNNING,
    TEST_LISTED,
    TEST_STARTED,
    cargo_binary,
)
from .memcheck import (
    cargo_listing,
)
from .shared import (
    REPO_ROOT,
    fast_env,
    run_captured,
    say,
)
from .tier4 import (
    cargo_lines_by_binary,
    cargo_listed,
    cargo_skips,
)

# The weekly's Miri leg (docs/testing.md, "Sanitizers"): tier 3's test
# binaries interpreted by Miri, on the pinned nightly toolchain, no card.
# Isolation off: the cases write temporary files, read the clock and read
# FREE_BREAKFAST_FAST_TESTS and PROPTEST_CASES, none of which an isolated
# interpreter allows. Deterministic floats: by default Miri adds a few ulps
# of noise to every transcendental function, as a platform's libm may, and a
# case that pins a result exactly then fails, which is no undefined
# behaviour.
MIRI_FLAGS = "-Zmiri-disable-isolation -Zmiri-deterministic-floats"


# A property test's case count under Miri: proptest's 256 cost minutes a
# case in the interpreter, and the leg looks for undefined behaviour on the
# paths a case takes, not for the input that breaks a relation, which the
# gates' tier 3 runs at full count.
MIRI_PROPTEST_CASES = "16"


# Its own target directory: Miri's artifacts are not the gates'.
MIRI_TARGET = REPO_ROOT / "target" / "miri"


# The leg's self-check: one read of uninitialised memory, in a case only its
# feature builds, which no gate passes (core/host/tests/planted_ub.rs).
MIRI_PLANTED_CRATE = "fb-core"


MIRI_PLANTED_FEATURE = "planted-ub"


MIRI_PLANTED_TEST = "planted_ub"


# What Miri stops a test binary for: undefined behaviour, an operation the
# interpreter cannot do (a foreign call, a process spawn), a leak at exit,
# a deadlock. Each ends the binary there, so the cases after it in that
# binary do not run. Its line starts the error, or follows the case's own
# `test <name> ... `, which libtest printed before the case ran.
MIRI_FINDING = re.compile(
    r"(?:^|^test .* \.\.\. )(error: (?:Undefined Behavior|unsupported operation"
    r"|memory leaked|deadlock|the main thread terminated).*)$"
)


# Which link-free crates the leg runs (docs/testing.md, "Sanitizers"):
# Miri is there for the tree's own `unsafe`, so it runs a crate whose
# source may hold some, one with a crate root (a library's or a binary's,
# by cargo's metadata) that does not forbid `unsafe_code`. Every other
# crate forbids it at each root (docs/programming_model.md, "Capabilities
# are enforced by lints"; doc_check/tests/unsafe_code.rs and rustc hold
# that), so its cases hold no `unsafe` of the tree's and all Miri could
# find there is in a dependency, for an hour of scanning the tree's
# sources interpreted. Each such crate is left out whole, every case of
# it listed with MIRI_FORBIDS_WHY.
MIRI_FORBID = re.compile(r"^#!\[forbid\([^)\]]*\bunsafe_code\b[^)\]]*\)\]", re.M)


MIRI_FORBIDS_WHY = "not in the Miri subset: every root of its crate forbids unsafe_code"


# The crates that link whose host-only cases the leg runs where they are,
# each as the test selections that reach them: Miri never links and
# stops only at a foreign call, so they are built with FB_RUST_DOC_ONLY=1,
# which links nothing. fb-core-gpu's budget on the plain heap
# (`Backing::Host`) and dry: its unit cases and its property file. Every
# other case of the crate is listed as not run, with MIRI_LINKED_WHY.
MIRI_LINKED: dict[str, list[list[str]]] = {
    "fb-core-gpu": [["--lib", "--", "budget::"], ["--test", "budget_properties"]],
}


MIRI_LINKED_WHY = (
    "not in the Miri subset: the crate links, and Miri runs its"
    " budget's host-only cases alone"
)


def crate_roots() -> dict[str, list[Path]]:
    """Each workspace member's crate roots: the source file of each of its
    library, binary and proc-macro targets, by cargo's metadata."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1", "--no-deps"))
    ids = set(meta["workspace_members"])
    kinds = {"lib", "rlib", "bin", "proc-macro"}
    return {
        p["name"]: [Path(t["src_path"]) for t in p["targets"] if kinds & set(t["kind"])]
        for p in meta["packages"]
        if p["id"] in ids
    }


def forbids_unsafe(roots: list[Path]) -> bool:
    """Whether every crate root in `roots` forbids `unsafe_code` by an
    inner attribute on a line of its own; False for no root at all."""
    return bool(roots) and all(MIRI_FORBID.search(r.read_text()) for r in roots)


def miri_crates(crates: list[str], roots: dict[str, list[Path]]) -> list[str]:
    """The crates of `crates` the Miri leg runs: each whose roots do not
    all forbid `unsafe_code` (MIRI_FORBID). A crate with no known root is
    run, so a crate the metadata misses is never dropped unread."""
    return [c for c in crates if c not in roots or not forbids_unsafe(roots[c])]


class MiriLeg(NamedTuple):
    """What the Miri leg brings back for the summary line."""

    rc: int
    # The interpreted run's cases.
    counts: Counts
    # One `<binary>: <Miri's error line>` per binary Miri stopped.
    findings: list[str]
    # Every tier-3 case Miri did not run, as `<binary>: <case> -- why`.
    unrun: list[str]


def miri_unavailable(nightly: str | None) -> str | None:
    """Why `cargo +<nightly> miri` cannot run here, or None."""
    if not nightly:
        return "no pinned nightly toolchain (FB_RUST_NIGHTLY, docker/Dockerfile.base)"
    proc = subprocess.run(
        ["cargo", f"+{nightly}", "miri", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return f"miri on {nightly} not found -- it lives in the container"
    return None


def miri_cmd(nightly: str, *args: str) -> list[str]:
    """`cargo +<nightly> miri test --locked <args>`."""
    return ["cargo", f"+{nightly}", "miri", "test", "--locked", *args]


def miri_env() -> dict[str, str]:
    """The leg's environment: the gates' fast set, Miri's own target
    directory, its flags and the property tests' count."""
    return dict(
        fast_env(),
        CARGO_TARGET_DIR=str(MIRI_TARGET),
        MIRIFLAGS=MIRI_FLAGS,
        PROPTEST_CASES=MIRI_PROPTEST_CASES,
    )


def miri_findings(lines: list[str]) -> list[str]:
    """One `<binary>: <error line>` for each error Miri stopped a test
    binary with, the binary named as cargo_counts names it."""
    found = []
    name = "?"
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            name = cargo_binary(m)
        elif m := MIRI_FINDING.match(line.strip()):
            found.append(f"{name}: {m.group(1)}")
    return found


def miri_planted_verdict(rc: int, lines: list[str]) -> str | None:
    """None when the planted case failed as the self-check needs: Miri
    reported its read as undefined behaviour and the run exited non-zero.
    Else why the leg cannot be trusted."""
    ub = [f for f in miri_findings(lines) if "Undefined Behavior" in f]
    if rc == 0:
        return "the planted read passed: the run did not go through Miri"
    if not ub:
        return f"the planted case failed (exit {rc}) with no undefined behaviour"
    return None


def miri_listings(
    tag: str,
    lines: list[str],
    crates: list[str],
    left_out: list[str],
    nightly: str,
    linked_env: dict[str, str],
    log: Path,
) -> tuple[int, list[str]]:
    """Every tier-3 case the run `lines` over `crates` did not run, each
    with its reason: the cases it reported ignored, and, listed, the
    doc-tests, the crates `left_out`, and a linked crate's cases the
    selections did not reach. The status of a listing that failed, said,
    else 0, with the cases read till then."""
    selected = [a for c in crates for a in ("-p", c)]
    targets = ["--lib", "--bins", "--tests"]
    unrun = cargo_skips(lines)
    # Listed by the stable toolchain in the gates' own target directory:
    # a listing runs no case. A crate left out is listed whole, with no
    # target filter: `--lib` refuses a crate that has only binaries.
    listings = [
        ([*selected, "--doc"], "doc-test: not interpreted by the Miri leg"),
        *((["-p", c], MIRI_FORBIDS_WHY) for c in left_out),
    ]
    for sel, why in listings:
        lrc, listed = cargo_listing(sel, [], cargo_env(), log)
        if lrc != 0:
            say(f"{tag}: miri: FAILED to list the cases it did not run", err=True)
            return lrc, unrun
        unrun += cargo_listed(listed, why)
    # A linked crate's cases the selections did not reach: its test
    # binaries listed under Miri, which links nothing either, less each
    # case the run reported; its doc-tests listed as the others'.
    reached = {
        (binary, m.group(1))
        for binary, line in cargo_lines_by_binary(lines)
        if (m := TEST_STARTED.match(line))
    }
    for crate in MIRI_LINKED:
        whole = miri_cmd(nightly, "-p", crate, *targets)
        lrc, listed = cargo_listing([], [], linked_env, log, test=whole)
        drc, docs = cargo_listing(["-p", crate, "--doc"], [], linked_env, log)
        if lrc or drc:
            say(f"{tag}: miri: FAILED to list the cases it did not run", err=True)
            return lrc or drc, unrun
        kept = [
            line
            for binary, line in cargo_lines_by_binary(listed)
            if not ((m := TEST_LISTED.match(line)) and (binary, m.group(1)) in reached)
        ]
        unrun += cargo_listed(kept, MIRI_LINKED_WHY)
        unrun += cargo_listed(docs, "doc-test: not interpreted by the Miri leg")
    return 0, unrun


def miri_counts_line(tag: str, leg: MiriLeg, start: float, log: Path) -> None:
    """The leg's result said: its counts line, timed from `start`, each
    finding, every case not run, and cargo's exit status (`leg.rc`) where
    it failed."""
    counts, findings, unrun = leg.counts, leg.findings, leg.unrun
    say(
        f"{tag}:   miri: {counts.passed} passed, {counts.failed} failed,"
        f" {counts.ignored} ignored, {len(findings)} finding(s)"
        f" ({time.monotonic() - start:.0f}s)",
        log=log,
    )
    for f in findings:
        say(f"{tag}:   {f}", log=log)
    if unrun:
        say(f"{tag}: miri did not run {len(unrun)} case(s):", log=log)
        for u in unrun:
            say(f"{tag}:   not run {u}", log=log)
    else:
        say(f"{tag}: miri did not run: none", log=log)
    if leg.rc:
        say(f"{tag}: miri FAILED: cargo miri test exited {leg.rc}", err=True)


def weekly_miri(tag: str, jobs: str, log: Path) -> MiriLeg:
    """The Miri leg: the test binaries of every link-free crate miri_crates
    keeps -- the libraries', binaries' and tests/ targets', not the
    doc-tests -- under
    `cargo miri test` on the pinned nightly toolchain, in MIRI_TARGET, with
    no card, the slow cases returning at once (FREE_BREAKFAST_FAST_TESTS)
    and each property test at MIRI_PROPTEST_CASES. First the self-check:
    the planted case (MIRI_PLANTED_TEST) must fail with undefined behaviour
    reported, or the leg is refused. Then the host-only cases of
    the crates that link MIRI_LINKED names, built with FB_RUST_DOC_ONLY=1.
    Every case Miri did not run is listed with its reason."""
    fail = MiriLeg(1, Counts(), [], [])
    nightly = rust_nightly()
    if why := miri_unavailable(nightly):
        say(f"{tag}: {why}", err=True)
        return fail._replace(rc=2)
    try:
        every = link_free_crates()
        crates = miri_crates(every, crate_roots())
    except (CargoError, ValueError, KeyError, OSError) as e:
        say(f"{tag}: miri: cannot list the link-free crates: {e}", err=True)
        return fail
    left_out = [c for c in every if c not in crates]
    say(f"{tag}: miri over {len(crates)} crate(s): {' '.join(crates)}", log=log)
    say(f"{tag}: miri on {nightly}, MIRIFLAGS={MIRI_FLAGS}", log=log)
    env = miri_env()
    jflag = ["-j", jobs] if jobs else []
    selected = [a for c in crates for a in ("-p", c)]
    targets = ["--lib", "--bins", "--tests"]
    planted = miri_cmd(
        nightly,
        *jflag,
        *("-p", MIRI_PLANTED_CRATE, "--features", MIRI_PLANTED_FEATURE),
        *("--test", MIRI_PLANTED_TEST),
    )
    rc, lines = run_captured(planted, env, log)
    if why := miri_planted_verdict(rc, lines):
        say(f"{tag}: miri self-check FAILED: {why}", err=True, log=log)
        return fail
    say(f"{tag}:   self-check: the planted read failed the run, as it must")
    start = time.monotonic()
    # No `-p` at all would be the whole workspace, so no crates, no run.
    cmd = miri_cmd(nightly, *jflag, "--no-fail-fast", *selected, *targets)
    rc, lines = run_captured(cmd, env, log) if selected else (0, [])
    # The crates that link, linking nothing: Miri stops only at a call.
    linked_env = dict(env, FB_RUST_DOC_ONLY="1")
    for crate, selections in MIRI_LINKED.items():
        for sel in selections:
            lrc, more = run_captured(
                miri_cmd(nightly, *jflag, "-p", crate, *sel), linked_env, log
            )
            rc = rc or lrc
            lines += more
    rows, counts = cargo_counts(lines)
    for row in rows:
        say(f"{tag}:   {row}", log=log)
    say(f"{tag}:   {slow_line(fast=True)}", log=log)
    findings = miri_findings(lines)
    lrc, unrun = miri_listings(tag, lines, crates, left_out, nightly, linked_env, log)
    if lrc != 0:
        return MiriLeg(lrc, counts, findings, unrun)
    miri_counts_line(tag, MiriLeg(rc, counts, findings, unrun), start, log)
    return MiriLeg(rc, counts, findings, unrun)
