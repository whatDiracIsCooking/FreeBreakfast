"""Tier 4: the CMake project built for the gate's card, the affected crates' test
binaries, and their tests under the card's lock (docs/testing.md, "Selecting
GPU tiers in cargo").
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
from pathlib import Path

from .cargo import (
    CARGO_RECORD_FLAG,
    PLAIN,
    CargoError,
    Tier4Run,
    cargo_binaries,
    cargo_binary_seconds,
    cargo_cases,
    cargo_cmd,
    cargo_counts,
    cargo_failed,
    slow_line,
)
from .case_runner import (
    Peaks,
    case_runner_env,
)
from .gate_store import (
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
    slow_judge,
    slow_verdict,
)

# A device case is declared once, on the case: `#[ignore = "tier 4: needs a
# GPU"]` (docs/testing.md, "Selecting GPU tiers in cargo"). A plain
# `cargo test` lists it as ignored, with that reason; tier 4 runs it with
# --include-ignored, and only once wwr itself has seen a device. A case that
# needs a second device is `#[ignore = "tier 5: needs two GPUs"]` on a
# function named `tier5_...` (fb-doc-check holds the pair): with one device
# tier 4 skips it by that name, and lists it as skipped.
TIER5_PREFIX = "tier5_"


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


def cargo_tier4(
    tag: str,
    cfg: dict[str, str],
    preset: str,
    files: list[str] | None,
    jobs: str,
    log: Path,
    fast: bool = True,
    counts: list[int] | None = None,
    cases: list[dict] | None = None,
    skips: list[str] | None = None,
    peaks: Peaks | None = None,
    stats: dict | None = None,
    store_commit: str | None = None,
    baseline: dict | bool = False,
    added: tuple[frozenset[str], frozenset[str]] | None = None,
) -> int:
    """Tier 4, the push gate (docs/testing.md, "What runs when"):
    every test of the affected crates (affected_crates) that link the
    library, device cases included, in debug, one test thread, on the card
    `preset`'s backend names, held whole. Builds the root CMake project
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
    `fast`, `counts` and `cases` as cargo_half's; with `skips`, every
    case the test run reported ignored is appended to it (cargo_skips);
    with `peaks`, the test run is under its runner, as cargo_half's, and
    the cards are sampled while it runs (tier4_tests). With `stats`, both
    cargo test calls are recorded (CARGO_RECORD_FLAG), the build passes
    `--timings`, and `stats` gets a record's `build` once the build passed
    (build_facts) and its `tier4` once the test run ran (metrics.TIER4_FIELDS:
    the crates, the first path that selected them (fired_paths; null for a
    whole-workspace run), the run's seconds, each binary's (cargo_binaries)
    and the cases that did not run), for the nightly's record and the push
    gate's (push_record).
    With `store_commit`, the push gate's store of passes (docs/testing.md,
    "Gates") answers for each crate whose key at that commit (gate_keys)
    holds a pass, and tier 4 runs the rest; each crate of a run that
    passed with a device seen is stored. `stats` then gets `cached`, each
    crate the store answered mapped to its entry.
    With `baseline` (the last nightly record, or None when there is none;
    False, the default, for no check), the push gate's slow-case check
    (slow_judge, slow_verdict): the run is timed case by case, and a pass
    that a judged case fails is a failure, exit 1, and stores nothing.
    Only a case `added` (the pushed range's range_additions) adds can fail
    it; with no `added`, none can."""
    backend = backend_of_preset(preset, cfg)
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
    try:
        crates = tier4_crates(files)
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: tier 4: cannot read the workspace graph: {e}", err=True)
        return 1
    if not crates:
        say(f"{tag}: tier 4: no affected crate links the library -- nothing to run")
        return 0
    keys: dict[str, str] = {}
    store = None
    if store_commit:
        try:
            store = gate_store()
            keys = gate_keys(crates, store_commit, gate_context(cfg, backend, fast))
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
    if stats is not None and cached:
        stats["cached"] = cached
    crates = [c for c in crates if c not in cached]
    if not crates:
        say(f"{tag}: tier 4: every crate answered from the store -- no test run")
        if stats is not None:
            fired = fired_paths(files)
            stats["tier4"] = {
                "crates": [],
                "path": fired[0] if fired else None,
                "seconds": 0.0,
                "binaries": [],
                "skipped": [],
                "cached": cached_rows(cached),
            }
        return 0
    say(f"{tag}: tier 4 on the {backend} card: {len(crates)} crate(s), log -> {log}")
    say(f"{tag}:   {' '.join(crates)}")
    build = REPO_ROOT / f"build-{backend}"
    start = time.monotonic()
    if rc := build_library(tag, backend, jobs, log):
        return rc
    cmake_seconds = time.monotonic() - start
    env = dict(
        fast_env() if fast else full_env(),
        FB_RUST_BUILD_DIR=str(build),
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
    # The test binaries, built (`--no-run`, the run's own flags) before the
    # card is taken, so the run's seconds are the run's: the budget is the
    # run's, and the build's time is printed beside it. Their clippy and
    # rustdoc are CI's (cmd_cargo_lint, cargo_half).
    recorded = cases is not None or stats is not None or keys
    record = [CARGO_RECORD_FLAG] if recorded else []
    timings = ["--timings"] if stats is not None else []
    build = cargo_cmd("test", *jflag, *record, *timings, "--no-run", *selected)
    start = time.monotonic()
    built, built_lines = run_captured(
        build, env, log, f"--- tier 4 build: {' '.join(build)} ---"
    )
    if built != 0:
        tool = "cargo test --no-run"
        say(f"{tag}:   tier 4 build: FAILED, {tool} exited {built}", log=log)
        say(f"{tag}: tier 4 FAILED: {tool} exited {built}", err=True)
        for line in built_lines[-25:]:
            say(f"{tag}:   {line}", err=True)
        return built
    build_seconds = time.monotonic() - start
    say(f"{tag}:   tier 4 build: ok ({build_seconds:.0f}s)", log=log)
    if stats is not None:
        stats["build"] = build_facts(
            cmake_seconds, build_seconds, env["RUSTC_WRAPPER"], built_lines
        )
    # --no-fail-fast: cargo stops at the first failing test binary without
    # it, and every crate after it goes unrun and uncounted.
    run = tier4_tests(
        tag,
        cfg,
        backend,
        cargo_cmd("test", *jflag, "--no-fail-fast", *record, *selected),
        cargo_cmd("test", *jflag, *selected),
        env,
        log,
        peaks,
        None
        if baseline is False
        else slow_judge(baseline or None, cargo_cmd("test", *jflag, *selected), added),
    )
    lines, ignored_cases, seen = run.lines, run.ignored, run.seen
    rows, totals = cargo_counts(lines)
    for row in [*rows, *crate_rows(lines, crates)]:
        say(f"{tag}:   {row}", log=log)
    passed, failed, ignored = totals
    say(f"{tag}:   {slow_line(fast)}", log=log)
    say(
        f"{tag}:   tier 4: {passed} passed, {failed} failed, {ignored} ignored",
        log=log,
    )
    if counts is not None:
        counts[:] = [c + t for c, t in zip(counts, totals, strict=True)]
    if cases is not None:
        cases += cargo_cases(lines)
    if run.listed:
        say(f"{tag}: tier 4 FAILED: listing the tier-5 cases", err=True)
        return run.listed
    if skips is not None:
        skips += ignored_cases
    if stats is not None:
        fired = fired_paths(files)
        stats["tier4"] = {
            "crates": crates,
            "path": fired[0] if fired else None,
            "seconds": round(run.seconds, 1),
            "binaries": cargo_binaries(lines),
            "skipped": ignored_cases,
            "cached": cached_rows(stats.get("cached", {})),
        }
    if ignored_cases:
        say(f"{tag}: tier 4 skipped {len(ignored_cases)} case(s) ({seen}):", log=log)
        for s in ignored_cases:
            say(f"{tag}:   skipped {s}", log=log)
    else:
        say(f"{tag}: tier 4 skipped: none", log=log)
    if run.rc != 0:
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
        return run.rc
    say(
        f"{tag}:   tier 4: ok ({run.seconds:.0f}s run, {build_seconds:.0f}s build)",
        log=log,
    )
    if fast and run.seconds > TIER4_BUDGET:
        budget_warning(tag, run.seconds, lines, log)
    if baseline is not False and slow_verdict(tag, run, lines, log, stats):
        return 1
    if keys and store is not None:
        store_run(tag, cfg, backend, fast, store, store_commit, crates, run, log)
    return 0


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
    never a failure, naming the budget and the slowest test binaries."""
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
    test: list[str],
    listing: list[str],
    env: dict[str, str],
    log: Path,
    peaks: Peaks | None = None,
    judge: Callable[[list[str]], list[dict]] | None = None,
) -> Tier4Run:
    """Tier 4's test run, the gates' and the coverage run's: `test` (a cargo
    test command with its crates, no `--` yet) with one test thread on the
    `backend` card, held whole, device cases included when wwr sees a
    device there and tier-5 cases skipped by name when it sees one; then,
    with one, those tier-5 cases named by `listing -- --list` (a second
    build-free call), since libtest does not name what --skip filtered
    out. Every line to `log`, the test run's as it comes (run_captured).
    With `peaks`, the test run is under its runner, each card's memory is
    printed once before it (Peaks.start), and the cards are sampled while
    it runs. With `judge`, the run is under the runner too,
    which times each case, and when it passed, each case `judge` names
    from its lines (a dict with its `case`, libtest's name, and `rerun`,
    the cargo test command that
    selects its binary) runs again alone, still holding the card
    (retime), its time `again` in the run's `retimed`; one that is not
    the push's `own` is carried there unre-timed, `again` None."""
    build = Path(env["FB_RUST_BUILD_DIR"])
    cmd = [*test, "--", "--test-threads=1"]
    runner = peaks.runner() if peaks else case_runner_env() if judge else {}
    retimed: list[dict] = []
    with Card(backend, cfg):
        count, seen = device_probe(build)
        say(f"{tag}:   {seen}")
        if count:
            cmd.append("--include-ignored")
        if count == 1:
            cmd += ["--skip", TIER5_PREFIX]
        for line in peaks.start() if peaks else []:
            say(f"{tag}:   {line}", log=log)
        start = time.monotonic()
        with peaks.sampling() if peaks else nullcontext():
            returncode, lines = run_captured(
                cmd, env | runner, log, f"--- tier 4: {' '.join(cmd)} ---"
            )
        seconds = time.monotonic() - start
        if judge and returncode == 0:
            for case in judge(lines):
                own = case.get("own", True)
                again = retime(case, count, env | runner, log) if own else None
                retimed.append({**case, "again": again})
    ignored = cargo_skips(lines)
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
    return Tier4Run(returncode, lines, ignored, seen, 0, seconds, count, tuple(retimed))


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
