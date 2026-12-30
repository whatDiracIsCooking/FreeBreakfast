"""The weekly's ASan and LSan leg (docs/testing.md, "Sanitizers")."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    CargoError,
    Counts,
    cargo_counts,
    rust_nightly,
    slow_line,
)
from .case_runner import (
    host_triple,
)
from .libtest import (
    CARGO_RESULT,
    CARGO_RUNNING,
    cargo_binary,
)
from .memcheck import (
    cargo_listing,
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

# The weekly's ASan leg (docs/testing.md, "Sanitizers"): tier 4's test
# binaries built with -Zsanitizer=address on the pinned nightly toolchain,
# against the libraries of the cuda-asan preset (their host C++ under
# -fsanitize=address), run with leak detection on. CUDA, as the weekly.
ASAN_PRESET = "cuda-asan"


ASAN_BUILD = REPO_ROOT / f"build-{ASAN_PRESET}"


# Its own target directory: sanitized artifacts are not the gates'.
ASAN_TARGET = REPO_ROOT / "target" / "asan-cuda"


# A RUSTFLAGS in the environment replaces .cargo/config.toml's, so +fma is
# repeated here, or fb-integrals-host refuses to compile. Cargo applies it
# to the --target artifacts alone, never to build scripts or proc macros.
ASAN_RUSTFLAGS = "-Zsanitizer=address -C target-feature=+fma"


# protect_shadow_gap=0: the CUDA driver's address reservation collides with
# ASan's shadow gap, and the first runtime call fails without it (the C++
# tree's lesson). Leak detection is on by default on x86-64 Linux; said
# here, so the run's environment shows it.
ASAN_OPTIONS = "protect_shadow_gap=0:detect_leaks=1"


# The leaks LSan does not report, one `leak:<owner>` line each under a
# comment saying why: a GPU library that allocates at init and never frees,
# or a case of the tree that leaks on purpose, by its function's or test
# step's path.
LSAN_SUPPRESSIONS = REPO_ROOT / "devtools" / "lsan.supp"


LSAN_ENTRY = re.compile(r"leak:(lib[\w.+-]*\.so[\w.]*|[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)")


# The leg's self-checks: one host heap overflow and one leak, each its own
# test binary (a leak is reported at a process's exit), in cases only their
# feature builds, which no gate passes (recipes/gpu/tests/planted_*.rs).
# Each must fail the run with its report, or the leg is refused.
ASAN_PLANTED_CRATE = "fb-recipes"


ASAN_PLANTED_FEATURE = "planted-asan"


ASAN_PLANTED: dict[str, str] = {
    "planted_overflow": "heap-buffer-overflow",
    "planted_leak": "4242 byte(s) leaked in 1 allocation(s)",
}


# What ASan and LSan end every report with.
ASAN_SUMMARY = re.compile(r"^SUMMARY: AddressSanitizer: (.*?)\s*$")


# The tier-4 crates the leg leaves out whole, and the cases it leaves out of
# the rest as libtest filters, each with why. Every case left out is
# listed, with its reason, by each run.
ASAN_LEFT_OUT: dict[str, str] = {}


ASAN_SKIPS: dict[str, str] = {}


class AsanLeg(NamedTuple):
    """What the ASan leg brings back for the summary line."""

    rc: int
    # The sanitized run's cases.
    counts: Counts
    # One `<binary>: <ASan's SUMMARY>` per report.
    findings: list[str]
    # Every tier-4 case the leg did not run, as `<binary>: <case> -- why`.
    unrun: list[str]


def asan_env(build: Path = ASAN_BUILD) -> dict[str, str]:
    """The leg's environment: the gates' fast set, its own target
    directory, the sanitized libraries, the flags, and the options ASan
    and LSan read at start, a symbolizer among them where one is found."""
    env = dict(
        fast_env(),
        CARGO_TARGET_DIR=str(ASAN_TARGET),
        FB_RUST_BUILD_DIR=str(build),
        RUSTFLAGS=ASAN_RUSTFLAGS,
        ASAN_OPTIONS=ASAN_OPTIONS,
        LSAN_OPTIONS=f"suppressions={LSAN_SUPPRESSIONS}:print_suppressions=1",
    )
    for name in ("llvm-symbolizer", *(f"llvm-symbolizer-{v}" for v in (24, 23, 22))):
        if found := shutil.which(name):
            env["ASAN_SYMBOLIZER_PATH"] = found
            break
    return env


def asan_device_probe(build: Path = ASAN_BUILD) -> tuple[int, str]:
    """device_probe over the sanitized library: Python is not instrumented,
    so clang's ASan runtime is preloaded for the library's __asan_*
    symbols, leak detection off (the interpreter's own exit is no finding)."""
    # Named without the architecture in LLVM's own releases, the image's
    # (docker/Dockerfile.base), whose runtimes are in a directory per target.
    runtime = subprocess.run(
        ["clang++", "-print-file-name=libclang_rt.asan.so"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if not Path(runtime).is_absolute():
        return 0, "no device visible: clang's ASan runtime not found to probe with"
    env = dict(
        os.environ,
        LD_PRELOAD=runtime,
        ASAN_OPTIONS="protect_shadow_gap=0:detect_leaks=0",
    )
    return device_probe(build, env)


def lsan_suppressions(path: Path = LSAN_SUPPRESSIONS) -> list[tuple[str, str]]:
    """The suppressions file's entries, each `(owner, reason)`: a
    `leak:lib<name>.so` line (a library) or a `leak:<path>` line (the
    function or test step of a case that leaks on purpose) under the
    comment lines that say why. Raises ValueError on an entry with no
    reason, a pattern that names neither, or any other kind of line."""
    entries = []
    reason: list[str] = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.startswith("#"):
            reason.append(line.lstrip("# ").strip())
            continue
        if not line.strip():
            reason = []
            continue
        m = re.fullmatch(LSAN_ENTRY, line.strip())
        if not m:
            raise ValueError(
                f"{path}:{n}: {line!r} is not leak:lib<name>.so or leak:<path>"
            )
        why = " ".join(r for r in reason if r)
        if not why:
            raise ValueError(f"{path}:{n}: {line!r} has no comment saying why")
        entries.append((m.group(1), why))
        reason = []
    return entries


def asan_findings(lines: list[str]) -> list[str]:
    """One `<binary>: <summary>` for each report ASan or LSan ended a test
    binary with, the binary named as cargo_counts names it."""
    found = []
    name = "?"
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            name = cargo_binary(m)
        elif m := ASAN_SUMMARY.match(line.strip()):
            found.append(f"{name}: {m.group(1)}")
    return found


def asan_planted_verdict(test: str, rc: int, lines: list[str]) -> str | None:
    """None when the planted case `test` failed as its self-check needs:
    its report (ASAN_PLANTED) in the output and the run exited non-zero.
    The leak's case must also pass by itself, so that only LSan fails it.
    Else why the leg cannot be trusted."""
    want = ASAN_PLANTED[test]
    reported = any(want in f for f in asan_findings(lines))
    if rc == 0:
        if reported:
            return f"{test}: reported but the run exited 0"
        return f"{test}: passed: the build is not instrumented or LSan is off"
    if not reported:
        return f"{test}: failed (exit {rc}) without reporting {want!r}"
    if test == "planted_leak" and not any(
        (m := CARGO_RESULT.match(line)) and m.group(1) == "1" for line in lines
    ):
        return f"{test}: the case itself failed: its failure is not LSan's"
    return None


def asan_cmd(nightly: str, triple: str, *args: str) -> list[str]:
    """`cargo +<nightly> test --locked --target <triple> <args>`: the
    explicit target keeps the sanitizer off build scripts and proc macros."""
    return ["cargo", f"+{nightly}", "test", "--locked", "--target", triple, *args]


def asan_build(tag: str, cmds: list[list[str]], env: dict[str, str], log: Path) -> int:
    """The leg's test binaries built, each of `cmds` in turn: 0, or the
    exit status of the first that failed, said."""
    for build_cmd in cmds:
        if rc := run_logged(build_cmd, env, log):
            say(f"{tag}: asan: FAILED to build: {' '.join(build_cmd)}", err=True)
            return rc
    return 0


def asan_planted_case(
    tag: str, planted: dict[str, list[str]], env: dict[str, str], log: Path
) -> bool:
    """The self-checks, on the card: whether wwr sees a device and each
    planted case (`planted`, its test to its command) failed the run with
    its report (asan_planted_verdict); each said."""
    count, seen = asan_device_probe()
    say(f"{tag}:   {seen}", log=log)
    if not count:
        say(f"{tag}: asan: no device, so nothing to check", err=True)
        return False
    for test, planted_cmd in planted.items():
        rc, lines = run_captured(planted_cmd, env, log)
        if why := asan_planted_verdict(test, rc, lines):
            say(f"{tag}: asan self-check FAILED: {why}", err=True, log=log)
            return False
    say(f"{tag}:   self-check: the planted overflow and leak failed, as they must")
    return True


def asan_listings(
    tag: str,
    lines: list[str],
    selected: list[str],
    left_out: list[str],
    listing_cmd: list[str],
    env: dict[str, str],
    log: Path,
) -> tuple[int, list[str]]:
    """Every tier-4 case the run `lines` did not run, each with its
    reason: the cases it reported ignored, and, listed by `listing_cmd`,
    the doc-tests, tier 5's, those ASAN_SKIPS filters out and the crates
    `left_out`. The status of a listing that failed, said, else 0, with
    the cases read till then."""
    targets = ["--lib", "--bins", "--tests"]
    unrun = cargo_skips(lines)
    # Listed by the leg's own build: a listing runs no case.
    listings = [
        ([*selected, "--doc"], [], "doc-test: not built by the ASan leg"),
        (
            [*selected, *targets],
            ["--include-ignored", TIER5_PREFIX],
            f"{TIER5_REASON}, and the weekly sees one",
        ),
        *(
            ([*selected, *targets], ["--include-ignored", p], why)
            for p, why in ASAN_SKIPS.items()
        ),
        *(
            (["-p", c, *targets], ["--include-ignored"], ASAN_LEFT_OUT[c])
            for c in left_out
        ),
    ]
    for sel, args, why in listings:
        lrc, listed = cargo_listing(sel, args, env, log, listing_cmd)
        if lrc != 0:
            say(f"{tag}: asan: FAILED to list the cases it did not run", err=True)
            return lrc, unrun
        unrun += cargo_listed(listed, why)
    return 0, unrun


def asan_counts_line(tag: str, leg: AsanLeg, start: float, log: Path) -> None:
    """The leg's result said: its counts line, timed from `start`, each
    finding, every case not run, and cargo's exit status (`leg.rc`) where
    it failed."""
    counts, findings, unrun = leg.counts, leg.findings, leg.unrun
    say(
        f"{tag}:   asan: {counts.passed} passed, {counts.failed} failed,"
        f" {counts.ignored} ignored, {len(findings)} finding(s)"
        f" ({time.monotonic() - start:.0f}s)",
        log=log,
    )
    for f in findings:
        say(f"{tag}:   {f}", log=log)
    if unrun:
        say(f"{tag}: asan did not run {len(unrun)} case(s):", log=log)
        for u in unrun:
            say(f"{tag}:   not run {u}", log=log)
    else:
        say(f"{tag}: asan did not run: none", log=log)
    if leg.rc:
        say(f"{tag}: asan FAILED: cargo test exited {leg.rc}", err=True)


def weekly_asan(
    tag: str, cfg: dict[str, str], preset: str, jobs: str, log: Path
) -> AsanLeg:
    """The ASan leg: every crate tier 4 tests but those ASAN_LEFT_OUT
    names, its test binaries -- the libraries', binaries' and tests/
    targets', not the doc-tests -- built on the pinned nightly toolchain
    with -Zsanitizer=address against the cuda-asan libraries, in
    ASAN_TARGET, and run with leak detection on, on the CUDA card under its
    lock, device cases included, one test thread, the slow cases returning
    at once (FREE_BREAKFAST_FAST_TESTS). First the self-checks: each
    planted case (ASAN_PLANTED) must fail the run with its report, or the
    leg is refused. Every tier-4 case not run is listed with its reason."""
    fail = AsanLeg(1, Counts(), [], [])
    if backend_of_preset(preset, cfg) != "cuda":
        say(f"{tag}: the ASan leg is CUDA only; preset {preset} is not", err=True)
        return fail._replace(rc=2)
    nightly = rust_nightly()
    if not nightly:
        say(f"{tag}: asan: no pinned nightly toolchain", err=True)
        return fail._replace(rc=2)
    if why := toolchain_unavailable():
        say(f"{tag}: {why}", err=True)
        return fail._replace(rc=2)
    try:
        suppressed = lsan_suppressions()
        every = tier4_crates(None)
    except (CargoError, ValueError, KeyError, OSError) as e:
        say(f"{tag}: asan: {e}", err=True)
        return fail
    crates = [c for c in every if c not in ASAN_LEFT_OUT]
    left_out = [c for c in every if c in ASAN_LEFT_OUT]
    say(f"{tag}: asan over {len(crates)} crate(s): {' '.join(crates)}", log=log)
    say(
        f"{tag}: asan on {nightly}, RUSTFLAGS={ASAN_RUSTFLAGS},"
        f" ASAN_OPTIONS={ASAN_OPTIONS}, {len(suppressed)} suppression(s)"
        f" ({', '.join(lib for lib, _ in suppressed) or 'none'})",
        log=log,
    )
    if rc := build_library(tag, "cuda", jobs, log, ASAN_PRESET):
        return fail._replace(rc=rc)
    env = asan_env()
    triple = host_triple()
    jflag = ["-j", jobs] if jobs else []
    selected = [a for c in crates for a in ("-p", c)]
    targets = ["--lib", "--bins", "--tests"]
    planted = {
        test: asan_cmd(
            nightly,
            triple,
            *jflag,
            *("-p", ASAN_PLANTED_CRATE, "--features", ASAN_PLANTED_FEATURE),
            *("--test", test),
        )
        for test in ASAN_PLANTED
    }
    cmd = asan_cmd(nightly, triple, *jflag, "--no-fail-fast", *selected, *targets)
    cmd += ["--", "--test-threads=1", "--include-ignored"]
    for pattern in [TIER5_PREFIX, *ASAN_SKIPS]:
        cmd += ["--skip", pattern]
    # Built before the card is taken: the build needs no device.
    builds = [[*c, "--no-run"] for c in [*planted.values(), cmd[: cmd.index("--")]]]
    if rc := asan_build(tag, builds, env, log):
        return fail._replace(rc=rc)
    with Card("cuda", cfg):
        if not asan_planted_case(tag, planted, env, log):
            return fail
        start = time.monotonic()
        rc, lines = run_captured(cmd, env, log)
    rows, counts = cargo_counts(lines)
    for row in rows:
        say(f"{tag}:   {row}", log=log)
    say(f"{tag}:   {slow_line(fast=True)}", log=log)
    findings = asan_findings(lines)
    listing_cmd = asan_cmd(nightly, triple, *jflag)
    lrc, unrun = asan_listings(tag, lines, selected, left_out, listing_cmd, env, log)
    if lrc != 0:
        return AsanLeg(lrc, counts, findings, unrun)
    asan_counts_line(tag, AsanLeg(rc, counts, findings, unrun), start, log)
    return AsanLeg(rc, counts, findings, unrun)
