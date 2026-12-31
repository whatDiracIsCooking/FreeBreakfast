"""Tier 4: the CMake project built for the gate's card, the affected crates' test
binaries, their host cases on libtest's threads with no card held, and their
device cases under the card's lock (docs/testing.md, "Selecting GPU tiers in
cargo").
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    CARGO_RECORD_FLAG,
    PLAIN,
    CargoError,
    Counts,
    Tier4Run,
    cargo_binaries,
    cargo_binary_seconds,
    cargo_blocks,
    cargo_cases,
    cargo_cmd,
    cargo_counts,
    cargo_failed,
    device_lines,
    slow_line,
)
from .case_runner import (
    Peaks,
    case_runner_env,
)
from .gate_store import (
    RunIdentity,
    cached_rows,
    crate_rows,
    gate_context,
    gate_keys,
    gate_store,
    store_run,
    stored_pass,
)
from .libtest import (
    CARGO_RUNNING,
    DEVICE_RUN,
    TEST_IGNORED,
    TEST_LISTED,
    cargo_binary,
    libtest_outcomes,
)
from .selection import (
    fired_paths,
    tier4_crates,
)
from .shared import (
    REPO_ROOT,
    Card,
    backend_of_preset,
    fast_env,
    full_env,
    run_captured,
    say,
)
from .slow_cases import (
    build_facts,
    retime_host,
    slow_judge,
    slow_verdict,
    with_host_times,
)

# A device case is declared once, on the case: `#[ignore = "tier 4: needs a
# GPU"]` (docs/testing.md, "Selecting GPU tiers in cargo"). A plain
# `cargo test` lists it as ignored, with that reason, and that is tier 4's
# host run, made with no card held; tier 4 runs the device cases with
# --ignored under the card's lock, and only once wwr itself has seen a
# device. A case that
# needs a second device is `#[ignore = "tier 5: needs two GPUs"]` on a
# function named `tier5_...` (fb-doc-check holds the pair): with one device
# tier 4 skips it by that name, and lists it as skipped.
TIER5_PREFIX = "tier5_"


# Tier 4's host run sees no card, on either backend (CUDA and HIP each stop
# their list at an index that is no device): a case that is not ignored and
# asks for a device fails there, and none touches a card another run holds
# (docs/testing.md, "Gates").
NO_CARD = {"CUDA_VISIBLE_DEVICES": "-1", "HIP_VISIBLE_DEVICES": "-1"}


# The push gate's budget, seconds of tier 4's test run on an idle card, its
# build apart (docs/testing.md, "Gates"); a run past it is warned of, naming
# the BUDGET_NAMES slowest test binaries.
TIER4_BUDGET = 300


BUDGET_NAMES = 5


TIER5_REASON = "tier 5: needs two GPUs"


# The C ABI library, relative to the CMake project's build directory (capi_dir.rs).
CAPI_LIB = "deps/WarpWraps/src/capi/libwwr_capi_runtime_api.so"


# Run in a child, so the gate itself never opens the runtime: the status and
# the count wwr_get_device_count gives, the call every device case starts by.
DEVICE_PROBE = (
    "import ctypes, sys\n"
    "n = ctypes.c_int(0)\n"
    "status = ctypes.CDLL(sys.argv[1]).wwr_get_device_count(ctypes.byref(n))\n"
    "print(status, n.value)\n"
)


def device_probe(build: Path, env: dict[str, str] | None = None) -> tuple[int, str]:
    """How many devices wwr sees from this environment (`env`, else the
    caller's), and a line saying so, or 0 and why not."""
    lib_path = build / CAPI_LIB
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", DEVICE_PROBE, str(lib_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0, "no device visible: wwr_get_device_count did not return in 120s"
    try:
        status, count = (int(x) for x in proc.stdout.split())
    except ValueError:
        why = proc.stderr.strip().splitlines()[-1:] or [f"exit {proc.returncode}"]
        return 0, f"no device visible: the probe could not call wwr ({why[0]})"
    if status != 0:
        return 0, f"no device visible: wwr_get_device_count returned status {status}"
    if count == 0:
        return 0, "no device visible: wwr_get_device_count found none"
    return count, f"{count} device(s) visible"


def cargo_skips(lines: list[str]) -> list[str]:
    """Every case cargo test reported ignored, as `<binary>: <case> --
    <reason>`, the binary named as cargo_counts names it."""
    skips = []
    name = "?"
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            name = cargo_binary(m)
        elif m := TEST_IGNORED.match(line):
            skips.append(f"{name}: {m.group(1)} -- {m.group(2) or 'no reason given'}")
    return skips


# What a test build prints as it exits holding budget bytes on a device
# (fb_core_gpu::budget's check at exit; docs/testing.md, "The steps' tests").
EXIT_LEAK = re.compile(r"^leak: (device \d+ holds \d+ budget bytes at exit)$")


def cargo_leaks(lines: list[str]) -> list[str]:
    """Every leak a test binary reported as it exited (EXIT_LEAK), as
    `<binary>: device <d> holds <n> budget bytes at exit`, the binary
    named as cargo_counts names it."""
    return [
        f"{name}: {m.group(1)}"
        for name, line in cargo_lines_by_binary(lines)
        if (m := EXIT_LEAK.match(line))
    ]


def cargo_lines_by_binary(lines: list[str]) -> list[tuple[str, str]]:
    """Each line of a cargo test run or listing beside the test binary it
    falls under, named as cargo_binary names it; a binary's own `Running`
    line is kept, under itself."""
    out = []
    name = "?"
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            name = cargo_binary(m)
        out.append((name, line))
    return out


def cargo_listed(lines: list[str], reason: str) -> list[str]:
    """Every case a `cargo test -- --list` printed, as cargo_skips names a
    skipped one, each with `reason`."""
    listed = []
    name = "?"
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            name = cargo_binary(m)
        elif m := TEST_LISTED.match(line):
            listed.append(f"{name}: {m.group(1)} -- {reason}")
    return listed


@dataclass(frozen=True)
class Tier4Options:
    """How cargo_tier4 runs, beyond what it runs and where."""

    # FREE_BREAKFAST_FAST_TESTS set, as cargo_half's `fast`.
    fast: bool = True
    # Whether each case is recorded (cargo_cases), for the result's `cases`.
    cases: bool = False
    # The runner the test run is under, and the cards' sampler.
    peaks: Peaks | None = None
    # Whether the build and the test run are kept, for the result's `stats`.
    stats: bool = False
    # The commit whose inputs key the push gate's store of passes.
    store_commit: str | None = None
    # The last nightly record, or None when there is none; False, no
    # slow-case check.
    baseline: dict | bool | None = False
    # The pushed range's range_additions.
    added: tuple[frozenset[str], frozenset[str]] | None = None


@dataclass
class Tier4Result:
    """What cargo_tier4 brings back, each field as far as the run got."""

    # The exit status.
    rc: int
    # The test run's cases by outcome.
    counts: Counts = field(default_factory=Counts)
    # Every case the test run reported, as cargo_cases records it.
    cases: list[dict] = field(default_factory=list)
    # Every case the test run reported ignored (cargo_skips).
    skips: list[str] = field(default_factory=list)
    # A record's `build`, `tier4`, `cached` and `slow`.
    stats: dict = field(default_factory=dict)


class Tier4Calls(NamedTuple):
    """Tier 4's cargo calls and their environment."""

    # The environment of each.
    env: dict[str, str]
    # The test run, its crates named, no `--` yet.
    test: list[str]
    # The call whose `-- --list` names the tier-5 cases.
    listing: list[str]
    # The test binaries' build, where they are built before the card is taken.
    build: list[str] | None = None
    # The host run, whole: every case that is not ignored, on libtest's
    # threads, before the card is taken. None, and the test run is every
    # case's, under the card.
    host: list[str] | None = None


class Tier4Store(NamedTuple):
    """What the push gate's store of passes answers for a run's crates."""

    # The store, or None where it is not read.
    store: Path | None
    # Each crate's key at the commit.
    keys: dict[str, str]
    # Each crate the store answered, mapped to its entry.
    cached: dict[str, dict]


def cargo_tier4(
    tag: str,
    cfg: dict[str, str],
    preset: str,
    files: list[str] | None,
    jobs: str,
    log: Path,
    options: Tier4Options | None = None,
) -> Tier4Result:
    """Tier 4, the push gate (docs/testing.md, "What runs when"):
    every test of the affected crates (affected_crates) that link the
    library, in debug: the cases that are not ignored, which need no
    device, on libtest's threads with no card held, then the device cases
    on one test thread on the card `preset`'s backend names, held whole
    (tier4_tests); the counts are the two runs' together, a case counted
    once. Builds the root CMake project
    for that backend first (build-<backend>), and builds the crates in
    target/<backend>. Before the card is taken, the test binaries are
    built (`cargo test --no-run`); a failure runs no test. The run is
    `--no-fail-fast`: a failing binary leaves every later one run, and
    each crate's counts are printed, a crate with no binary started named
    (crate_rows). Their clippy
    and rustdoc are CI's, under FB_RUST_DOC_ONLY=1 (cmd_cargo_lint,
    cargo_half); with that switch set here nothing would link, so tier 4
    refuses, exit 2. A device case runs only
    when wwr sees a device under the card lock; otherwise it is reported
    ignored, and every ignored case is printed in one list with its
    reason. A tier-5 case (TIER5_PREFIX) runs only when wwr sees two
    devices; with one it is skipped by name and listed in that list.
    Skips, exit 0, where cargo is absent, or cmake: the libraries cannot
    be built.
    `options` (Tier4Options; the defaults with none): `fast` as
    cargo_half's; with `cases`, each case is recorded and the result
    carries them (cargo_cases), the host cases of a binary over its budget
    with their one-thread times (retime_host); with `peaks`, the test run is
    under its runner, as cargo_half's, and the cards are sampled while it runs
    (tier4_tests). With `stats`, both cargo test calls are recorded
    (CARGO_RECORD_FLAG), the build passes `--timings`, and the result's
    `stats` holds a record's `build` once the build passed (build_facts)
    and its `tier4` once the test run ran (tier4_facts; each binary's
    seconds are cargo_binaries'), for the nightly's record and the push
    gate's (push_record).
    With `store_commit`, the push gate's store of passes (docs/testing.md,
    "Gates") answers for each crate whose key at that commit (gate_keys)
    holds a pass, and tier 4 runs the rest; each crate of a run that
    passed with a device seen is stored. `stats` then holds `cached`, each
    crate the store answered mapped to its entry.
    With `baseline` (the last nightly record, or None when there is none;
    False, the default, for no check), the push gate's slow-case check
    (slow_judge, slow_verdict): the run is timed case by case, and a pass
    that a judged case fails is a failure, exit 1, and stores nothing.
    Only a case `added` (the pushed range's range_additions) adds can fail
    it; with no `added`, none can.
    The result (Tier4Result) is the exit status, the test run's counts,
    and every case it reported ignored (cargo_skips), each as far as the
    run got."""
    options = options or Tier4Options()
    backend = backend_of_preset(preset, cfg)
    if (rc := tier4_unavailable(tag)) is not None:
        return Tier4Result(rc)
    rc, crates = tier4_selected(tag, files)
    if not crates:
        return Tier4Result(rc)
    answers = store_answers(tag, cfg, backend, crates, options, log)
    cached = answers.cached
    stats: dict = {"cached": cached} if options.stats and cached else {}
    crates = [c for c in crates if c not in cached]
    if not crates:
        say(f"{tag}: tier 4: every crate answered from the store -- no test run")
        if options.stats:
            stats["tier4"] = tier4_facts(files, [], 0.0, [], [], cached)
        return Tier4Result(0, stats=stats)
    say(f"{tag}: tier 4 on the {backend} card: {len(crates)} crate(s), log -> {log}")
    say(f"{tag}:   {' '.join(crates)}")
    start = time.monotonic()
    if rc := build_library(tag, backend, jobs, log):
        return Tier4Result(rc, stats=stats)
    cmake_seconds = time.monotonic() - start
    recorded = options.cases or options.stats or bool(answers.keys)
    calls = tier4_calls(tag, cfg, backend, jobs, crates, options, recorded=recorded)
    built, build_seconds, built_lines = build_binaries(tag, calls, log)
    if built != 0:
        return Tier4Result(built, stats=stats)
    if options.stats:
        stats["build"] = build_facts(
            cmake_seconds, build_seconds, calls.env["RUSTC_WRAPPER"], built_lines
        )
    judge = (
        None
        if options.baseline is False
        else slow_judge(options.baseline or None, calls.listing, options.added)
    )
    run = tier4_tests(tag, cfg, backend, calls, log, options.peaks, judge)
    lines = run.lines
    counts = say_counts(tag, lines, crates, log, fast=options.fast)
    judged = options.baseline is not False
    reads = options.cases or (judged and run.rc == 0)
    hidden = calls.env | NO_CARD
    alone = retime_host(tag, calls.listing, hidden, lines, log) if reads else None
    run = run._replace(host_times=alone)
    cases = with_host_times(cargo_cases(lines), run.host_times) if options.cases else []
    result = Tier4Result(run.rc, counts, cases, stats=stats)
    if run.listed:
        say(f"{tag}: tier 4 FAILED: listing the tier-5 cases", err=True)
        result.rc = run.listed
        return result
    result.skips = run.ignored
    if options.stats:
        stats["tier4"] = tier4_facts(
            files,
            crates,
            round(run.seconds, 1),
            cargo_binaries(lines),
            run.ignored,
            cached,
        )
    say_skips(tag, run, log)
    if run.rc != 0:
        say_failure(tag, run, log, recorded=recorded)
        return result
    say_passed(tag, run, build_seconds, log, fast=options.fast)
    if judged and slow_verdict(tag, run, lines, log, stats if options.stats else None):
        result.rc = 1
        return result
    if answers.keys and answers.store is not None:
        identity = RunIdentity(backend, options.fast, options.store_commit)
        store_run(tag, cfg, identity, answers.store, crates, run, log)
    return result


def tier4_unavailable(tag: str) -> int | None:
    """The exit status tier 4 ends with before it selects a crate, said, or
    None: 2 under FB_RUST_DOC_ONLY=1, a skip, 0, where cargo is absent, or
    cmake."""
    if os.environ.get("FB_RUST_DOC_ONLY") == "1":
        say(
            f"{tag}: tier 4 refused: FB_RUST_DOC_ONLY=1 is set, under which no"
            " build script links (capi_dir.rs); unset it",
            err=True,
        )
        return 2
    if shutil.which("cargo") is None:
        say(f"{tag}: cargo not found -- the Rust toolchain lives in the container")
        say(f"{tag}: skipping tier 4")
        return 0
    if why := toolchain_unavailable():
        say(f"{tag}: {why}")
        say(f"{tag}: skipping tier 4 of the cargo half (no library to link)")
        return 0
    return None


def tier4_selected(tag: str, files: list[str] | None) -> tuple[int, list[str]]:
    """The crates tier 4 runs for `files` (tier4_crates), after 0; none
    after 1 where the workspace graph cannot be read, and after 0 where no
    affected crate links, each said."""
    try:
        crates = tier4_crates(files)
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: tier 4: cannot read the workspace graph: {e}", err=True)
        return 1, []
    if not crates:
        say(f"{tag}: tier 4: no affected crate links the library -- nothing to run")
    return 0, crates


def store_answers(
    tag: str,
    cfg: dict[str, str],
    backend: str,
    crates: list[str],
    options: Tier4Options,
    log: Path,
) -> Tier4Store:
    """The push gate's store of passes read for `crates` at
    `options.store_commit`, each crate it answers said; nothing answered
    with no commit, or where the store cannot be read, which is said."""
    keys: dict[str, str] = {}
    store = None
    if options.store_commit:
        try:
            store = gate_store()
            context = gate_context(cfg, backend, fast=options.fast)
            keys = gate_keys(crates, options.store_commit, context)
        except (
            CargoError,
            OSError,
            ValueError,
            KeyError,
            subprocess.SubprocessError,
        ) as e:
            # A store that cannot be read runs the tests: never a skip.
            say(f"{tag}: tier 4: the store answers nothing: {e}", log=log)
            keys = {}
    now = time.time()
    cached = {c: e for c in keys if (e := stored_pass(store, keys[c], now))}
    for crate, entry in cached.items():
        say(
            f"{tag}: tier 4: {crate} answered from the store: its inputs passed"
            f" at {entry['commit'][:12]} on {entry['date']} ({entry['passed']}"
            f" passed, {entry['ignored']} ignored)",
            log=log,
        )
    return Tier4Store(store, keys, cached)


def tier4_facts(
    files: list[str] | None,
    crates: list[str],
    seconds: float,
    binaries: list[dict],
    skipped: list[str],
    cached: dict[str, dict],
) -> dict:
    """A record's `tier4` (metrics.TIER4_FIELDS): the crates run, the first
    path that selected them (fired_paths; null for a whole-workspace run),
    the run's seconds, each binary's, the cases that did not run and the
    crates the store answered."""
    fired = fired_paths(files)
    return {
        "crates": crates,
        "path": fired[0] if fired else None,
        "seconds": seconds,
        "binaries": binaries,
        "skipped": skipped,
        "cached": cached_rows(cached),
    }


def tier4_calls(
    tag: str,
    cfg: dict[str, str],
    backend: str,
    jobs: str,
    crates: list[str],
    options: Tier4Options,
    *,
    recorded: bool,
) -> Tier4Calls:
    """Tier 4's cargo calls over `crates`, built in target/<backend> against
    build-<backend>; `recorded`, with CARGO_RECORD_FLAG."""
    env = dict(
        fast_env() if options.fast else full_env(),
        FB_RUST_BUILD_DIR=str(REPO_ROOT / f"build-{backend}"),
        RUSTC_WRAPPER=rustc_wrapper(tag, cfg),
        **PLAIN,
    )
    # The target directory is a flag, never CARGO_TARGET_DIR: sccache keys
    # each compile on every CARGO_* variable, and this worktree's path in one
    # would miss every entry another worktree wrote (docs/build.md).
    env.pop("CARGO_TARGET_DIR", None)
    selected = [a for c in crates for a in ("-p", c)]
    jflag = ["-j", jobs] if jobs else []
    jflag += ["--target-dir", f"target/{backend}"]
    record = [CARGO_RECORD_FLAG] if recorded else []
    timings = ["--timings"] if options.stats else []
    # --no-fail-fast: cargo stops at the first failing test binary without
    # it, and every crate after it goes unrun and uncounted.
    test = cargo_cmd("test", *jflag, "--no-fail-fast", *record, *selected)
    return Tier4Calls(
        env=env,
        test=test,
        listing=cargo_cmd("test", *jflag, *selected),
        build=cargo_cmd("test", *jflag, *record, *timings, "--no-run", *selected),
        host=test,
    )


def build_binaries(
    tag: str, calls: Tier4Calls, log: Path
) -> tuple[int, float, list[str]]:
    """The test binaries, built (`--no-run`, the run's own flags) before the
    card is taken, so the run's seconds are the run's: the budget is the
    run's, and the build's time is printed beside it. Their clippy and
    rustdoc are CI's (cmd_cargo_lint, cargo_half). The build's exit status,
    a failure said, its seconds and its lines."""
    build = calls.build
    start = time.monotonic()
    built, built_lines = run_captured(
        build, calls.env, log, f"--- tier 4 build: {' '.join(build)} ---"
    )
    if built != 0:
        tool = "cargo test --no-run"
        say(f"{tag}:   tier 4 build: FAILED, {tool} exited {built}", log=log)
        say(f"{tag}: tier 4 FAILED: {tool} exited {built}", err=True)
        for line in built_lines[-25:]:
            say(f"{tag}:   {line}", err=True)
        return built, 0.0, built_lines
    build_seconds = time.monotonic() - start
    say(f"{tag}:   tier 4 build: ok ({build_seconds:.0f}s)", log=log)
    return 0, build_seconds, built_lines


def say_counts(
    tag: str, lines: list[str], crates: list[str], log: Path, *, fast: bool
) -> Counts:
    """A test run's counts said, each binary's and each crate's row and the
    total, which is returned."""
    rows, totals = cargo_counts(lines)
    for row in [*rows, *crate_rows(lines, crates)]:
        say(f"{tag}:   {row}", log=log)
    passed, failed, ignored = totals
    say(f"{tag}:   {slow_line(fast=fast)}", log=log)
    say(
        f"{tag}:   tier 4: {passed} passed, {failed} failed, {ignored} ignored",
        log=log,
    )
    return Counts(passed, failed, ignored)


def say_skips(tag: str, run: Tier4Run, log: Path) -> None:
    """Every case of `run` that did not run, in one list with its reason."""
    if run.ignored:
        say(f"{tag}: tier 4 skipped {len(run.ignored)} case(s) ({run.seen}):", log=log)
        for s in run.ignored:
            say(f"{tag}:   skipped {s}", log=log)
    else:
        say(f"{tag}: tier 4 skipped: none", log=log)


def say_failure(tag: str, run: Tier4Run, log: Path, *, recorded: bool) -> None:
    """A failed test run said: its exit status, every failed case by name,
    every leak, and its last lines."""
    lines = run.lines
    say(f"{tag}: tier 4 FAILED: cargo test exited {run.rc}", err=True, log=log)
    # Every failed case by name: past --no-fail-fast, the later crates'
    # output follows a failure, so the tail need not carry it.
    failures = (
        [c["name"] for c in cargo_cases(lines) if c["status"] == "fail"]
        if recorded
        else cargo_failed(lines)
    )
    for name in failures:
        say(f"{tag}:   failed {name}", err=True, log=log)
    # A binary whose cases all passed and that left holding device
    # bytes has no failed case: its leak lines are its failure.
    for leak in cargo_leaks(lines):
        say(f"{tag}:   leak {leak}", err=True, log=log)
    for line in lines[-25:]:
        say(f"{tag}:   {line}", err=True)


def say_passed(
    tag: str, run: Tier4Run, build_seconds: float, log: Path, *, fast: bool
) -> None:
    """A passed test run said, with the seconds of its run under the card
    lock and the build's (the host run's are on its own line, host_run's),
    and with `fast` the budget's warning where the run under the lock ran
    past it."""
    say(
        f"{tag}:   tier 4: ok ({run.seconds:.0f}s run, {build_seconds:.0f}s build)",
        log=log,
    )
    if fast and run.seconds > TIER4_BUDGET:
        budget_warning(tag, run.seconds, device_lines(run.lines), log)


def rustc_wrapper(tag: str, cfg: dict[str, str]) -> str:
    """config.sh's RUSTC_WRAPPER for tier 4's cargo calls, or "" (cargo's
    no-wrapper) when it is empty or not on PATH: a missing cache makes the
    build slower, never different, so it is said and not failed."""
    wrapper = cfg.get("RUSTC_WRAPPER", "")
    if wrapper and shutil.which(wrapper) is None:
        say(f"{tag}: tier 4: RUSTC_WRAPPER {wrapper} not found -- building uncached")
        return ""
    return wrapper


def budget_warning(tag: str, seconds: float, lines: list[str], log: Path) -> None:
    """The push gate's budget passed (docs/testing.md, "Gates"): a warning,
    never a failure, naming the budget and the slowest test binaries of
    `lines`, the run under the card lock."""
    say(
        f"{tag}: WARNING tier 4: the test run took {seconds:.0f}s, past the push"
        f' gate\'s {TIER4_BUDGET} s budget (docs/testing.md, "Gates");'
        " the slowest test binaries:",
        err=True,
        log=log,
    )
    for name, s in cargo_binary_seconds(lines)[:BUDGET_NAMES]:
        say(f"{tag}:   {s:7.1f}s  {name}", err=True, log=log)


def tier4_tests(
    tag: str,
    cfg: dict[str, str],
    backend: str,
    calls: Tier4Calls,
    log: Path,
    peaks: Peaks | None = None,
    judge: Callable[[list[str]], list[dict]] | None = None,
) -> Tier4Run:
    """Tier 4's test runs, the gates' and the coverage run's. With
    `calls.host`, first the host run, with no card held and none visible
    (NO_CARD): that command as it is, which runs every case that is not
    ignored on libtest's threads and reports each device case ignored.
    Then `calls.test` (a cargo test command with its crates, no `--` yet)
    with one test thread on the
    `backend` card, held whole: after a host run the device cases alone
    (`--ignored`), and only when wwr sees a device there; with no host
    run every case, device cases included (`--include-ignored`) when it
    sees one. Tier-5 cases are skipped by name when it sees one device;
    then,
    with one, those tier-5 cases named by `calls.listing -- --list` (a second
    build-free call), since libtest does not name what --skip filtered
    out. Every line to `log`, each run's as it comes (run_captured).
    The run's lines are the host run's, DEVICE_RUN and the device run's,
    which cargo.py's readers count each case of once; its status is the
    device run's, else the host run's; its ignored cases are those no run
    ran: the device run's and the tier-5 ones after a device run, the
    host run's with no device. A binary no case of which ran under the
    lock is named, with the others' count.
    With `peaks`, each run is under its runner, each card's memory is
    printed once before the run under the lock (Peaks.start), and the
    cards are sampled while
    it runs. With `judge`, each run is under the runner too,
    which times each case, and when they passed, each case `judge` names
    from their lines (a dict with its `case`, libtest's name, and `rerun`,
    the cargo test command that
    selects its binary) runs again alone, still holding the card
    (retime), its time `again` in the run's `retimed`; one that is not
    the push's `own` is carried there unre-timed, `again` None."""
    env, listing = calls.env, calls.listing
    build = Path(env["FB_RUST_BUILD_DIR"])
    runner = peaks.runner() if peaks else case_runner_env() if judge else {}
    host_rc, host_lines, host_seconds = 0, [], 0.0
    if calls.host:
        host_rc, host_lines, host_seconds = host_run(tag, calls.host, env | runner, log)
    cmd = [*calls.test, "--", "--test-threads=1"]
    returncode, lines, seconds = host_rc, host_lines, 0.0
    retimed: list[dict] = []
    with Card(backend, cfg):
        count, seen = device_probe(build)
        say(f"{tag}:   {seen}")
        if count:
            cmd.append("--ignored" if calls.host else "--include-ignored")
        if count == 1:
            cmd += ["--skip", TIER5_PREFIX]
        if count or not calls.host:
            for line in peaks.start() if peaks else []:
                say(f"{tag}:   {line}", log=log)
            header = f"--- tier 4: {' '.join(cmd)} ---"
            if calls.host:
                # In the log too, so a reader of it counts as this run does.
                header = f"{DEVICE_RUN}\n{header}"
            start = time.monotonic()
            with peaks.sampling() if peaks else nullcontext():
                returncode, lines = run_captured(cmd, env | runner, log, header)
            seconds = time.monotonic() - start
            if calls.host:
                say_host_only(tag, host_lines, lines, log)
                lines = [*host_lines, DEVICE_RUN, *lines]
                returncode = returncode or host_rc
        if judge and returncode == 0:
            for case in judge(lines):
                own = case.get("own", True)
                again = retime(case, count, env | runner, log) if own else None
                retimed.append({**case, "again": again})
    ignored = cargo_skips(device_lines(lines))
    if count == 1:
        listing = [*listing, "--", "--list", "--ignored", TIER5_PREFIX]
        with log.open("a") as f:
            f.write(f"--- tier 4: {' '.join(listing)} ---\n")
            listed = subprocess.run(
                listing,
                cwd=REPO_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            f.write(listed.stdout)
        if listed.returncode != 0:
            return Tier4Run(
                returncode, lines, ignored, seen, listed.returncode, seconds, count
            )
        ignored += cargo_listed(
            listed.stdout.splitlines(), f"{TIER5_REASON}, one visible"
        )
    return Tier4Run(
        returncode,
        lines,
        ignored,
        seen,
        0,
        seconds,
        count,
        tuple(retimed),
        host_seconds,
    )


def host_run(
    tag: str, cmd: list[str], env: dict[str, str], log: Path
) -> tuple[int, list[str], float]:
    """Tier 4's host run, `cmd`, with no card held and none visible
    (NO_CARD): its exit status, said, its lines and its seconds."""
    start = time.monotonic()
    rc, lines = run_captured(
        cmd,
        env | NO_CARD,
        log,
        f"--- tier 4 host run, no card held: {' '.join(cmd)} ---",
    )
    seconds = time.monotonic() - start
    _, totals = cargo_counts(lines)
    say(
        f"{tag}:   tier 4 host run, no card held: {'ok' if rc == 0 else 'FAILED'}"
        f" ({totals.passed} passed, {totals.failed} failed, {seconds:.0f}s)",
        log=log,
    )
    return rc, lines, seconds


def say_host_only(tag: str, host: list[str], device: list[str], log: Path) -> None:
    """After the device run: each test binary of the `host` run's lines no
    case of which the `device` run ran, which so ran with no card held
    alone, named as cargo_counts names it, with the count of the rest."""

    def line(m: re.Match[str]) -> str:
        return m.group(0).strip()

    on_card = {
        key for key, ran, _ in cargo_blocks(device, line) if ran and any(ran[:2])
    }
    names = cargo_blocks(host, cargo_binary)
    alone = [
        name
        for (key, _, _), (name, _, _) in zip(
            cargo_blocks(host, line), names, strict=True
        )
        if key not in on_card
    ]
    say(
        f"{tag}:   tier 4: {len(names) - len(alone)} test binary(ies) ran device"
        f" cases under the card lock; {len(alone)} with none ran outside it alone:",
        log=log,
    )
    for name in alone:
        say(f"{tag}:     host-only {name}", log=log)


def retime(case: dict, devices: int, env: dict[str, str], log: Path) -> float | None:
    """One case run again alone (`--exact`), as tier 4 ran it: its
    `rerun` command, one test thread, device cases included when a device
    is seen, under the runner `env` names; its time as libtest printed it,
    or None where it printed none (the case did not run or end)."""
    cmd = [*case["rerun"], "--", "--exact", case["case"], "--test-threads=1"]
    if devices:
        cmd.append("--include-ignored")
    _, lines = run_captured(cmd, env, log, f"--- tier 4 re-time: {' '.join(cmd)} ---")
    for _, out in libtest_outcomes(lines):
        if out and out[0].removesuffix(" - should panic") == case["case"]:
            return out[2]
    return None


def compiler_drift(tree: Path) -> str:
    """What lib.sh's build_tree_compiler_drift prints of the build tree
    `tree`: `<old> -> <new>`, or nothing where its compiler is unchanged."""
    return subprocess.run(
        [
            *("bash", "-c", '. "$1" && build_tree_compiler_drift "$2"', "_"),
            *(str(REPO_ROOT / "devtools" / "lib.sh"), str(tree)),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()


def build_library(
    tag: str, backend: str, jobs: str, log: Path, preset: str | None = None
) -> int:
    """The root CMake project built for `backend` (build-<backend>), or by
    the CMake preset `preset` into build-<preset> (the ASan leg's
    cuda-asan), configured first where it has no cache; the output to
    `log`. A tree a compiler since changed configured (lib.sh's
    build_tree_compiler_drift) is configured afresh and cleaned: ninja does
    not track the compiler, and one clang's module files are errors to
    another."""
    preset = preset or backend
    build = REPO_ROOT / f"build-{preset}"
    steps = [["cmake", "--build", "--preset", preset] + (["-j", jobs] if jobs else [])]
    if not (build / "CMakeCache.txt").is_file():
        steps.insert(0, ["cmake", "--preset", preset])
    elif drift := compiler_drift(build):
        say(f"{tag}:   compiler changed ({drift}); build-{preset} is rebuilt", log=log)
        steps = [
            ["cmake", "--preset", preset, "--fresh"],
            ["cmake", "--build", "--preset", preset, "--target", "clean"],
            *steps,
        ]
    for cmd in steps:
        # run_captured: inside a weekly leg, held to its deadline.
        rc, _ = run_captured(cmd, None, log, f"--- tier 4: {' '.join(cmd)} ---")
        if rc:
            say(
                f"{tag}: tier 4 FAILED: {' '.join(cmd)} exited {rc} -- see {log}",
                err=True,
            )
            return rc
    return 0


def cmake_floor() -> str | None:
    text = (REPO_ROOT / "CMakeLists.txt").read_text()
    m = re.search(r"^cmake_minimum_required\(VERSION ([0-9.]+)\)", text, re.M)
    return m.group(1) if m else None


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def toolchain_unavailable() -> str | None:
    """Why this machine cannot configure the root CMake project, or None:
    cmake and ninja, at its floor."""
    for tool in ("cmake", "ninja"):
        if shutil.which(tool) is None:
            return f"{tool} not found -- the toolchain lives in the GPU container"
    # Present is not usable: a distro cmake below the project's floor cannot
    # even parse CMakePresets.json, and that read as a build failure.
    floor = cmake_floor()
    out = subprocess.run(
        ["cmake", "--version"], capture_output=True, text=True, check=False
    ).stdout
    m = re.search(r"([0-9][0-9.]*)", out.splitlines()[0] if out else "")
    if floor and m and version_tuple(m.group(1)) < version_tuple(floor):
        return (
            f"cmake {m.group(1)} is below the CMake project's {floor} floor"
            " -- the toolchain lives in the GPU container"
        )
    return None
