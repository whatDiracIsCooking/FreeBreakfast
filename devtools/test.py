#!/usr/bin/env python3
"""The test gates, one subcommand per gate (docs/testing.md "Gates").

  devtools/test.py push [--preset NAME] [-j N] [--no-cache] [--dry-run]
  devtools/test.py pr   [--preset NAME] [--all] [-j N] [--report DIR]
  devtools/test.py nightly [--rev REF] [--preset NAME] [-j N] [--report DIR]
                        [--issue-title TITLE] [--only PHASE,...] [--dry-run]
  devtools/test.py weekly [--rev REF] [--preset NAME] [-j N] [--report DIR]
                        [--issue-title TITLE] [--dry-run]
  devtools/test.py coverage [--preset NAME] [--crate NAME]... [-j N]
                        [--report DIR]
  devtools/test.py slow-cases [--preset NAME] [--bar SECONDS]
  devtools/test.py link-free
  devtools/test.py cargo-lint [--fmt-only]

The gates test the Rust workspace and the Python tooling. The C++ tree is not
tested from here: it lives on at the `cpp-final` tag, whose own test.py
builds and tests it (docs/build.md, "Building the C++ tree").

Each check has one enforcing home (docs/testing.md, "Gates"): CI runs
everything that needs no card (lint, cargo-lint, `link-free` and pytest),
and `push` is the one gate on a card.

push: what `git push` runs, by pre-commit's pre-push stage: tier 4 alone.
  It reads the pushed range (PRE_COMMIT_FROM_REF...PRE_COMMIT_TO_REF, which
  pre-commit exports; by hand, origin/main...HEAD) and runs tier 4 when a
  workspace path changed (CARGO_FILES: a member's module directory,
  Cargo.*, the CMake project, the kernel sources, docs/, data/ and the
  rest), naming the first path that fired it; any other push runs nothing.
  --dry-run prints the changed files, whether tier 4 would run, and the
  crates it would test.
  Tier 4: the root CMake project built for the preset's backend
  (build-<backend>), then over the crates the diff affects that link the
  library (each changed file's crate and its reverse dependents, from
  `cargo metadata`; a lint-config change affects them all), in
  target/<backend>: their test binaries built (`cargo test --no-run`),
  then under that card's lock every test, one test thread. Their clippy
  and rustdoc are CI's (cargo-lint and link-free, below). A device case is
  `#[ignore = "tier 4: needs a GPU"]`: it runs (--include-ignored) only when
  wwr sees a device; a case that needs a second one is `#[ignore = "tier 5:
  needs two GPUs"]` on a `tier5_` function, and runs only when wwr sees
  two. Every case that did not run is printed in one list with its reason.
  It skips itself, exit 0, where cargo or cmake is absent, and refuses,
  exit 2, with FB_RUST_DOC_ONLY=1 set, under which nothing links. Every
  cargo call but `cargo fmt` passes --locked: a manifest change that did
  not update Cargo.lock fails the gate. A crate whose inputs already
  passed on this box is answered from the store of passes (gate_keys);
  --no-cache, or FB_GATE_CACHE=0, reads none.

pr: a hand tool, no gate: push's tier 4 over origin/main...HEAD and the
  uncommitted tree, for a check before the commit. Nothing requires it.
  Runs nothing when no workspace path changed (--all: every crate's tier 4
  whatever changed). Logged to <report>/pr-<stamp>-<rev>-<preset>.log, and
  its result line appended to <report>/summary.log.
    --preset NAME  the card tier 4 runs on: a GPU_HIP_PRESETS name (hip) is
                   the HIP card, any other (default) the CUDA one
                   (default: CMAKE_PRESET, `auto`, the least-loaded live card)
    --all          tier 4 over every crate that links, not only the affected
    -j N           compile jobs (default: BUILD_JOBS)
    --report DIR   log directory (default: SLOW_TIER_REPORTS)

nightly: what the timer runs (docs/testing.md "The nightly"). Fetch origin,
  check REF (default origin/main) out clean in NIGHTLY_WORKTREE, and run that
  checkout's own test.py there: the whole pytest suite, then the cargo half,
  `link-free`'s tiers 1 to 3 and `pr --all`'s tier 4, with the slow cases (no
  FREE_BREAKFAST_FAST_TESTS; tier 4 under the card lock), and a `nightly`
  record appended to `metrics`; then devtools/cross-backend-check.sh for
  the other backend (exit 2, could not run, a named skip; a failure fails
  the night), its verdict on the summary line and in the record, and
  devtools/kernel-tidy.sh over the HIP tree it leaves (the same); then
  the coverage run (below), its table
  held to devtools/coverage_floor.toml's floors (a number under 95 % fails
  the night, one under its floor, its high-water mark, warns) and
  appended to `metrics` as coverage/YYYY-MM.jsonl.
  That is the CUDA leg (--preset default). `--preset hip` is the HIP leg,
  on a timer of its own: checked out in NIGHTLY_WORKTREE-hip, it
  runs tier 4 of every crate alone, unskipped, on the HIP card, records it
  (preset=hip) and files under "Nightly fails on origin/main on the HIP
  card"; pytest, tiers 1 to 3, the cross-backend compile, coverage and the
  timing page are the CUDA leg's.
  Each cargo test binary runs under devtools/case_runner.py, which times
  each case (libtest's --report-time) and measures each process's peak
  RSS; each card's memory is sampled while tier 4's tests run. The record
  carries the case times, the peak RSS and each card's peak, and the log
  the slow-case check's list (slow-cases, below).
  Logged to <report>/nightly-<stamp>-<rev>-<preset>.log under the primary
  checkout. A failed night of origin/main opens a GitHub issue labelled
  `nightly`, or comments on the open one with its title; a green one after
  it comments that it recovered and closes it (devtools/nightly_issue.py).
    --issue-title TITLE  file under this title (default: "Nightly fails on
                   origin/main" for origin/main; another rev files nothing)
    --only PHASE,...  a reduced run, checked out and locked as the night:
                   these phases alone, of pytest, cargo, cross-backend,
                   coverage and timing (the HIP leg: cargo), e.g. `--only
                   coverage,timing` for the README's two badges. It writes
                   no `nightly` record, runs no slow-case check and files,
                   comments on and closes no issue, whatever --issue-title
                   says; its summary line carries `run=reduced
                   only=<phases>`, which nightly_stale.py passes over
    --dry-run      print the night's phases and what each runs (under
                   --only, the selected ones); nothing is fetched or run

weekly: what the weekly timer runs (docs/testing.md "Sanitizers"). The
  nightly's outer half, in WEEKLY_WORKTREE; then, CUDA only, the memcheck
  leg: the self-check (recipes/gpu/tests/planted_oob.rs, built by its
  planted-oob feature alone, must fail under the runner by memcheck's count)
  and then the test binaries of every tier-4 crate but those
  MEMCHECK_LEFT_OUT names, and their doc-tests, each its own process
  (RUSTDOC_DOCTEST_BIN_PATH), under CARGO_TARGET_<triple>_RUNNER set to
  compute-sanitizer memcheck with --error-exitcode=1, on the card under its
  lock. Every tier-4 case not wrapped is listed with its reason. Then the
  ASan leg: the cuda-asan CMake preset (build-cuda-asan, the libraries'
  host C++ under -fsanitize=address), then `cargo +$FB_RUST_NIGHTLY test
  --target <host>` with RUSTFLAGS=-Zsanitizer=address (and +fma) in
  target/asan-cuda, leak detection on, devtools/lsan.supp the driver's
  leaks; its self-checks (recipes/gpu/tests/planted_overflow.rs and
  planted_leak.rs, built by the planted-asan feature alone, must each fail
  with its report) and then every tier-4 crate's test binaries on the card
  under its lock, each case not run listed with its reason. Then, with no
  card, the property leg: each property test file (PROPERTY_TESTS) in a
  debug build at PROPTEST_CASES=100000 from the runner's fixed seed. Logged to
  <report>/weekly-<stamp>-<rev>-<preset>.log; a failed week of origin/main
  opens or comments on "Weekly fails on origin/main", as the nightly's.
  Then, with no card, the Miri leg: its self-check
  (core/host/tests/planted_ub.rs, built by fb-core's planted-ub feature
  alone, must fail with undefined behaviour reported) and then `cargo
  +$FB_RUST_NIGHTLY miri test` over the test binaries of every link-free
  crate with a crate root that does not forbid unsafe_code (fb-core), in
  target/miri, each crate whose every root forbids it left out and its
  cases listed, then, built with
  FB_RUST_DOC_ONLY=1, the host-only cases of the crates that link
  MIRI_LINKED names (fb-core-gpu's budget). Every case Miri did not run is
  listed with its reason. Then the mutant round: cargo mutants
  over every link-free crate (devtools/mutants.py), each crate's kill
  matrix appended to `metrics` as mutants/YYYY-MM.jsonl. A surviving
  mutant is measured, not failed.
  Each leg is held to its deadline (WEEKLY_DEADLINES), its commands' own
  seconds, and the week to WEEK_DEADLINE from its start, a wait on the card
  counted: what a deadline cuts is named, and the summary line, the record
  and the issue are written all the same.

coverage: line coverage (docs/testing.md "Coverage"). `cargo llvm-cov` over
  tiers 1 to 3, then tier 4 of every crate that links on the preset's card
  under its lock (`--crate`: those named, each in its tier), the gates'
  commands instrumented in LLVM's continuous mode (a child that aborts
  still counts), without FREE_BREAKFAST_FAST_TESTS (the slow cases run, as
  the nightly's do), built in target/coverage-<backend>; the two
  runs' profiles merged into one LCOV report, the files
  devtools/coverage_exclude.toml lists (each with its reason) left out, and
  the lines it lists, by their text, rewritten out of the report.
  Prints the per-crate table and every case that did not run, with its
  reason, then the table against devtools/coverage_floor.toml (a crate or
  the total under 95 % fails the run; one 0.1 % or more under its floor,
  its high-water mark, is a warning; a floor the run would raise is
  printed). Logged to <report>/coverage-<stamp>-<rev>-<preset>.log, the
  report in <log>.coverage/. Records nothing; the nightly's run is the
  series.
  Exit 2 when it cannot run (no cargo-llvm-cov, no cmake).
    --preset NAME  the card tier 4 runs on (default: default, the CUDA card)
    --crate NAME   tier 4 over this crate alone (repeatable; by hand, a
                   partial measure, held to no floor)

slow-cases: the slow-case check (docs/testing.md "Slow cases") over this
  host's latest nightly record on `metrics`: every gate-set cargo case (one
  the "Slow cases" list does not name as nightly-only) timed over the bar,
  1.5 s, that the list does not name as its family's representative, and
  every test binary whose gate-set cases sum over its budget, 150 s, or
  200 s for a method crate's (fb-scf, fb-mp2, fb-cc, fb-mcscf, fb-mrpt,
  fb-ci), with its sum, its budget and its slowest cases. Exit 1 when it
  names any, 2 when no record carries case times.
    --preset NAME  the nightly leg whose record is read: hip for the HIP
                   leg's (default: default, the CUDA leg's)

link-free: CI's `link-free` job, tiers 1 to 3: `cargo test` in debug over
  the workspace members that build without any native library (found from
  `cargo tree`, not named), then `cargo doc --workspace` with warnings
  denied over every member, the ones that link included, under
  FB_RUST_DOC_ONLY=1 (capi_dir.rs: no build script links), in
  target/link-free; it prints each test binary's counts,
  and logs to target/link-free.log. Needs no card. Reads no config.sh.
  Skips, exit 0, where cargo is absent, but fails under CI (CI set).

cargo-lint: CI's lint job: `cargo +<pin> fmt --all --check`, and `cargo clippy
  --workspace --all-targets -D warnings` over every member, the ones that
  link included, under FB_RUST_DOC_ONLY=1: a check build links nothing, so
  it needs no CMake build and no toolchain but cargo's. Reads no
  config.sh. Its clippy passes --locked, as the gates' cargo calls do. --fmt-only:
  the format check alone, the commit hook's seconds-long mirror. <pin> is
  the pinned nightly toolchain, docker/Dockerfile.base's ARG RUST_NIGHTLY
  (the weekly's sanitizers' too): rustfmt.toml's import options are
  unstable, so the stable `cargo fmt` is no gate. Fails, naming the rustup
  command, where that toolchain has no rustfmt.

push, pr and link-free run with FREE_BREAKFAST_FAST_TESTS=1, so every slow
cargo case returns at once; nightly is the unskipped run. Every setting is read from
devtools/config.sh, and an environment variable still overrides it.

Standard library only: this is the push hook on the host and in the container,
under a bare python3.
"""

from __future__ import annotations

import argparse
import calendar
import codecs
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import resource
import select
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB = REPO_ROOT / "devtools" / "lib.sh"

# The values test.py takes from devtools/config.sh (and PRIMARY_ROOT from
# lib.sh). config.sh is the one place they are written down.
CONFIG_VARS = (
    "CMAKE_PRESET",
    "GPU_HIP_PRESETS",
    "BUILD_JOBS",
    "RUSTC_WRAPPER",
    "GPU_LOCK_DIR",
    "GPU_LOCK_PATH",
    "GPU_FOREIGN_VRAM_PCT",
    "GPU_POLL_SECONDS",
    "SLOW_TIER_REPORTS",
    "METRICS_WORKTREE",
    "METRICS_HOST",
    "NIGHTLY_WORKTREE",
    "WEEKLY_WORKTREE",
    "NIGHTLY_STALE_HOURS",
    "VENV_PATHS",
    "JOBS",
    "PRIMARY_ROOT",
)

# What fires the push gate's tier 4. A submodule bump changes no path
# under these patterns, and its own hooks are its repository's business; the
# exclude is .pre-commit-config.yaml's, but for vendor/contracts/: the
# workspace builds the contracts crate from it ([patch.crates-io]), so
# it is build input and fires tier 4, while pre-commit's format hooks
# still leave upstream's code alone.
EXCLUDED = re.compile(
    r"^(vendor/(?!contracts/)|third_party/|deps/WarpWraps/|deps/FelizJueves/)"
)
# The workspace and its CMake project are the repository root's, so what
# fires tier 4 is a list of the root's paths: each member's module
# directory (its first path component, which holds its kernels and its -sys
# crate too; a member under tools/, beside the Python tools, its own
# directory), and the workspace's files beside them, its docs, examples,
# shared test data (tests/data/, not tests/pytest/ beside it, which is
# CI's pytest's), the compiled-in data/ and the patched contracts crate
# (vendor/contracts/) among them, whatever it is --
# Rust, a .cu, the CMake project, docs, docs/md2html.py (docs.yml runs it).
WORKSPACE_FILES = (
    "Cargo.toml",
    "Cargo.lock",
    ".cargo/",
    "clippy.toml",
    "CMakeLists.txt",
    "CMakePresets.json",
    "capi_dir.rs",
    "kernel_lib.rs",
    "device_headers/",
    "docs/",
    "examples/",
    "tests/data/",
    "data/",
    "vendor/contracts/",
    "README.md",
    "CLAUDE.md",
)


def workspace_dirs(manifest: Path) -> tuple[str, ...]:
    """The members' directories that fire tier 4, from the workspace
    manifest's `members`: each one's first path component, or the member's
    own directory under tools/. Empty when the manifest cannot be read."""
    try:
        members = tomllib.loads(manifest.read_text())["workspace"]["members"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return ()
    return tuple(
        sorted(
            {
                f"{m}/" if m.startswith("tools/") else f"{m.split('/')[0]}/"
                for m in members
            }
        )
    )


WORKSPACE_PATHS = re.compile(
    "|".join(
        "^" + re.escape(p) + ("" if p.endswith("/") else "$")
        for p in WORKSPACE_FILES + workspace_dirs(REPO_ROOT / "Cargo.toml")
    )
)
# devtools/rust-bindings.py fires it too: fb-device-check runs it and
# compares the committed bindings.
CARGO_FILES = re.compile(WORKSPACE_PATHS.pattern + r"|^devtools/rust-bindings\.py$")
# The cargo half's and cargo-lint's target directory. Only link-free crates
# are built in it, so no build.rs bakes a library's path into an rpath, and a
# backend's own target directory (docs/build.md "Build and test") is left
# alone.
CARGO_TARGET_DIR = REPO_ROOT / "target" / "link-free"
CARGO_RUNNING = re.compile(r"^\s*(Running|Doc-tests) (.*)$")
CARGO_RESULT = re.compile(
    r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored"
)

# The two lock files of a card, held together. A branch old enough lets
# two runs share a card, each holding one; holding both keeps such a run
# out. lib.sh's GPU_CARD_LOCKS, which the shell tools take.
CARD_LOCKS = ("0", "1")


def say(*parts: object, err: bool = False, log: Path | None = None) -> None:
    """Print one line, and append it to `log` when given."""
    line = " ".join(str(p) for p in parts)
    print(line, file=sys.stderr if err else sys.stdout, flush=True)
    if log is not None:
        with log.open("a") as f:
            f.write(line + "\n")


# --- config.sh and lib.sh --------------------------------------------------


def read_config(env: dict[str, str] | None = None) -> dict[str, str]:
    """devtools/config.sh's values, evaluated by bash through lib.sh.

    Sourcing it in bash, rather than parsing it, is what keeps one copy of
    every default, and lets an environment variable win as it does for the
    shell tools."""
    script = '. "$1"; shift; for v; do printf "%s\\0%s\\0" "$v" "${!v}"; done'
    out = subprocess.run(
        ["bash", "-c", script, "_", str(LIB), *CONFIG_VARS],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    fields = out.split("\0")
    return dict(zip(fields[0:-1:2], fields[1::2], strict=True))


def lib(
    script: str, *args: str, capture: bool = True, **kw
) -> subprocess.CompletedProcess[str]:
    """Run a bash snippet after sourcing lib.sh: the shell tools' own
    functions, so test.py keeps no second copy of them. `args` are the
    snippet's $1, $2, ..."""
    return subprocess.run(
        ["bash", "-c", f'. "{LIB}"; {script}', "_", *args],
        capture_output=capture,
        text=True,
        check=False,
        **kw,
    )


def backend_of_preset(preset: str, cfg: dict[str, str]) -> str:
    """`hip` for a preset named in GPU_HIP_PRESETS, else `cuda`."""
    return "hip" if preset in cfg["GPU_HIP_PRESETS"].split() else "cuda"


def auto_preset() -> str:
    """lib.sh's gpu_auto_preset: the least-loaded live card's preset. Its
    `gpu: auto -> <preset>` line goes to stderr."""
    proc = lib("gpu_auto_preset", capture=False, stdout=subprocess.PIPE)
    return proc.stdout.strip()


def tree_rev() -> tuple[str, str]:
    """lib.sh's tree_rev: (HEAD's short sha, +dirty with tracked changes; the
    hash of `git diff HEAD`, empty on a clean tree)."""
    out = lib(
        'tree_rev "$REPO_ROOT"; printf "%s\\n%s\\n" "$TREE_REV" "$TREE_DIFF_HASH"'
    )
    rev, diff_hash = ([*out.stdout.split("\n"), "", ""])[:2]
    return rev or "unknown", diff_hash


def tree_rev_header(tag: str, log: Path) -> None:
    """lib.sh's tree_rev_header: what made the tree dirty, to stdout and the
    head of `log`; nothing on a clean tree."""
    lib(
        'tree_rev "$REPO_ROOT"; tree_rev_header "$1" "$2"', tag, str(log), capture=False
    )


def report_dir_of(value: str) -> Path:
    d = Path(value)
    d = d if d.is_absolute() else REPO_ROOT / d
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_pytest(cfg: dict[str, str]) -> str | None:
    """lib.sh's find_tool: each VENV_PATHS entry's bin/ under this checkout,
    then under the primary one, then PATH. A .claude/worktrees/ checkout has no
    virtualenv of its own."""
    roots = [REPO_ROOT] + ([Path(cfg["PRIMARY_ROOT"])] if cfg["PRIMARY_ROOT"] else [])
    for root in roots:
        for v in cfg["VENV_PATHS"].split():
            p = Path(v) if v.startswith("/") else root / v
            if os.access(p / "bin" / "pytest", os.X_OK):
                return str(p / "bin" / "pytest")
    return shutil.which("pytest")


def strip_git_env() -> None:
    """pre-commit's pre-push stage exports GIT_DIR, GIT_WORK_TREE and
    GIT_INDEX_FILE for its own dispatch. Every child would inherit them -- a
    test's `git init` marking this one bare -- and nothing here needs
    them."""
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        os.environ.pop(name, None)


# --- the card lock ---------------------------------------------------------


class Card:
    """One whole card, held: every lock file of it under GPU_LOCK_DIR, and the
    lock it shares with FelizJueves (GPU_LOCK_PATH, lib.sh's gpu_shared_lock;
    #2342), so FJ's `pytest -m gpu` and tier 4 wait for each other.

    fcntl.flock is flock(2), the lock flock(1) takes in lib.sh's
    with_gpu_card, so a test.py run and a shell tool's run exclude each other.
    The lock belongs to the open file, so it is released on exit, SIGKILL
    included."""

    def __init__(self, backend: str, cfg: dict[str, str]) -> None:
        self.backend = backend
        self.cfg = cfg
        # lib.sh's gpu_lock_dir, spelled the same way: a relative path under
        # the MAIN checkout, so every worktree sees the same files; an
        # absolute one as given, which `/` does by itself.
        root = cfg["PRIMARY_ROOT"] or str(REPO_ROOT)
        self.dir = Path(root) / cfg["GPU_LOCK_DIR"]
        self.shared = Path(
            lib(
                'gpu_shared_lock "$1"',
                backend,
                env=os.environ | {"GPU_LOCK_PATH": cfg["GPU_LOCK_PATH"]},
            ).stdout.strip()
        )
        self.files: list = []

    def _take(self) -> bool:
        self.dir.mkdir(parents=True, exist_ok=True)
        paths = [self.dir / f"{self.backend}.{i}.lock" for i in CARD_LOCKS]
        # "a": FJ writes its holder's pid into the shared file; keep it.
        for path in [*paths, self.shared]:
            f = path.open("a")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                self.release()
                return False
            self.files.append(f)
        return True

    def release(self) -> None:
        for f in self.files:
            f.close()
        self.files = []

    def vram(self) -> str:
        return lib('gpu_card_mem "$1"', self.backend).stdout.strip() or "?"

    def __enter__(self) -> Card:
        poll = float(self.cfg["GPU_POLL_SECONDS"])
        limit = int(self.cfg["GPU_FOREIGN_VRAM_PCT"])
        said = False
        while not self._take():
            if not said:
                say(
                    f"devtools: waiting for the {self.backend} card --"
                    f" another run holds it ({self.dir}, {self.shared})",
                    err=True,
                )
                said = True
            # A weekly leg's wait ends with the week (WEEK_DEADLINE): the
            # only wait with an end, and it raises LegCut.
            leg_wait(f"its wait for the {self.backend} card, which another run held")
            time.sleep(poll)
        # Holding the lock, memory in use belongs to something that takes
        # none. Starting into a full card ends in an abort (CreatePolicy), so
        # it is waited out with no timeout; compute load never makes it wait.
        said = False
        while (mem := self.vram()) != "?" and int(mem) >= limit:
            if not said:
                say(
                    f"devtools: waiting -- {self.backend} VRAM {mem}% >= {limit}%"
                    " held by a job outside these locks",
                    err=True,
                )
                said = True
            try:
                leg_wait(f"its wait for the {self.backend} card's memory to free")
            except LegCut:
                self.release()
                raise
            time.sleep(poll)
        say(f"devtools: {self.backend} card held (VRAM {mem}%)", err=True)
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


# --- phases ----------------------------------------------------------------


def run_phase(
    name: str,
    cmd: list[str],
    log: Path,
    env: dict[str, str] | None = None,
    deadline: float | None = None,
) -> int:
    """A header, then the command's output, to stdout and the log, each line
    as it comes; the command's own status. Past `deadline` seconds the
    command's whole process group (it is a session of its own) is killed,
    with a line saying so, and the status is DEADLINE_RC; a command killed
    by a signal N from outside is 128 + N."""
    say(f"--- {name}: {' '.join(cmd)} ---", log=log)
    expired = threading.Event()
    with log.open("a") as f:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=deadline is not None,
        )

        def kill() -> None:
            expired.set()
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

        timer = threading.Timer(deadline, kill) if deadline is not None else None
        if timer is not None:
            timer.daemon = True
            timer.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
        rc = proc.wait()
        if timer is not None:
            timer.cancel()
    if expired.is_set():
        say(f"--- {name}: past its deadline of {deadline:g} s, killed ---", log=log)
        return DEADLINE_RC
    # A command killed by signal N, as the shell reports it: 128 + N.
    return 128 - rc if rc < 0 else rc


def fast_env() -> dict[str, str]:
    # The slow cases return at once (docs/testing.md, "Slow cases").
    return dict(os.environ, FREE_BREAKFAST_FAST_TESTS="1")


def full_env() -> dict[str, str]:
    """The nightly's: nothing skips, whatever the caller's shell exported."""
    env = dict(os.environ)
    env.pop("FREE_BREAKFAST_FAST_TESTS", None)
    return env


# The nightly's pytest phase's deadline (docs/testing.md, "The nightly"), a
# backstop: over the generator reruns' own timeouts in turn (9,460 s), so a
# case's own timeout names it first. Past it the phase is killed and the
# night goes on, naming the cases in flight from their started lines.
PYTEST_DEADLINE = 3 * 3600.0
# A phase killed at its deadline, as timeout(1) reports one.
DEADLINE_RC = 124
# The nightly's pytest plugins: case_lines (devtools/pytest_plugins/), the
# started and finished line of each case, and pytest-timeout, each case's
# timeout. Named by -p, so a virtualenv without one fails the phase loudly
# rather than running the cases unbounded.
PYTEST_PLUGINS = REPO_ROOT / "devtools" / "pytest_plugins"
PYTEST_LINE = re.compile(
    r"pytest: (?:(?P<started>started)|finished (?P<outcome>\w+) (?P<seconds>[0-9.]+)s)"
    r" (?P<node>.+)$"
)
PYTEST_SECTIONS = re.compile(r"=+ (?:FAILURES|ERRORS|warnings summary) =+$")


class PytestLines(NamedTuple):
    """What the case lines of one pytest phase say: each finished case's
    outcome and seconds, by node id, and the cases started and never
    finished, in the order they started."""

    finished: dict[str, tuple[str, float]]
    unfinished: list[str]

    def named(self, outcome: str) -> list[str]:
        return [n for n, (o, _) in self.finished.items() if o == outcome]

    def cases(self) -> list[dict]:
        """The record's pytest cases from the lines alone, for a phase that
        wrote no JUnit report: a case in flight is `fail`, untimed."""
        status = {"passed": "pass", "skipped": "skip"}
        out = [
            {
                "name": n,
                "binary": "pytest",
                "status": status.get(o, "fail"),
                "seconds": s if o != "skipped" else None,
            }
            for n, (o, s) in self.finished.items()
        ]
        return out + [
            {"name": n, "binary": "pytest", "status": "fail", "seconds": None}
            for n in self.unfinished
        ]


def pytest_lines(log: Path, offset: int = 0) -> PytestLines:
    """The case lines of `log` from byte `offset` (case_lines.py's), up to
    pytest's end-of-run sections."""
    finished: dict[str, tuple[str, float]] = {}
    started: list[str] = []
    try:
        with log.open("rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
    except OSError:
        text = ""
    for line in text.splitlines():
        # pytest's end-of-run sections can quote a case's own output, a
        # planted run's lines among them: the run's own lines come before.
        if PYTEST_SECTIONS.match(line):
            break
        m = PYTEST_LINE.match(line)
        if m is None:
            continue
        if m["started"]:
            started.append(m["node"])
        else:
            finished[m["node"]] = (m["outcome"], float(m["seconds"]))
    unfinished = [n for n in dict.fromkeys(started) if n not in finished]
    return PytestLines(finished, unfinished)


# case_runner.py's word on a test binary killed at its deadline, one line
# per case still running (docs/testing.md, "The nightly").
CARGO_UNFINISHED = re.compile(
    r"^case_runner\.py: (?P<binary>\S+): past its deadline of (?P<deadline>[0-9.]+) s,"
    r" killed; still running (?P<case>.+)$"
)


# Its word on a binary that ended in time but past its leg's share of the
# deadline (NEAR_DEADLINE): a warning, never a failure.
CARGO_NEAR_DEADLINE = re.compile(
    r"^case_runner\.py: (?P<package>\S+) (?P<binary>\S+): (?P<seconds>[0-9]+) s,"
    r" (?P<percent>[0-9]+) % of its deadline of (?P<deadline>[0-9.]+) s$"
)


def cargo_unfinished_report(tag: str, log: Path, offset: int) -> tuple[str, list[str]]:
    """The cargo half's cases still running when case_runner.py killed their
    binary at its deadline, from `log` after byte `offset`: the summary
    line's `cargo-unfinished=` field and one failure each for the issue,
    each printed. Each is also a `fail` case of the record, from the
    `FAILED` line the runner prints for it. After that field,
    `cargo-near-deadline=`: each binary the runner named as near its
    deadline, printed as a warning, which fails nothing."""
    try:
        with log.open("rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
    except OSError:
        text = ""
    found = {
        f"{m['binary']}::{m['case']}": m["deadline"]
        for x in text.splitlines()
        if (m := CARGO_UNFINISHED.match(x))
    }
    names = list(found)
    failed = [
        f"cargo: {n} still running at its binary's {d} s deadline"
        for n, d in found.items()
    ]
    for f in failed:
        say(f"{tag}: {f}", log=log)
    field = f"  cargo-unfinished={','.join(names)}" if names else ""
    near = [m for x in text.splitlines() if (m := CARGO_NEAR_DEADLINE.match(x))]
    for m in near:
        say(
            f"{tag}:   warning: {m['package']} {m['binary']} took {m['seconds']} s,"
            f" {m['percent']} % of its {m['deadline']} s deadline",
            log=log,
        )
    if near:
        entries = (f"{m['package']}:{m['binary']}:{m['seconds']}" for m in near)
        field += f"  cargo-near-deadline={','.join(entries)}"
    return field, failed


def pytest_report(tag: str, lines: PytestLines, log: Path) -> tuple[str, list[str]]:
    """The night's word on its pytest cases that timed out or never
    finished: the summary line's fields, and one failure each for the
    issue, each printed."""
    field = ""
    failed = []
    if timeouts := lines.named("timeout"):
        field += f"  pytest-timeout={','.join(timeouts)}"
        failed += [f"pytest: {n} timed out" for n in timeouts]
    if lines.unfinished:
        field += f"  pytest-unfinished={','.join(lines.unfinished)}"
        failed += [f"pytest: {n} started and never finished" for n in lines.unfinished]
    for f in failed:
        say(f"{tag}: {f}", log=log)
    return field, failed


def python_half(tag: str, cfg: dict[str, str], log: Path, junit: Path) -> int:
    """The nightly's pytest: the whole suite, JOBS workers, -rs so the skips
    are listed, no .pytest_cache written, and a JUnit report at `junit`
    (xunit1, which names each case's file). Each case has its timeout and
    its started and finished lines (PYTEST_PLUGINS), and the phase its
    deadline, PYTEST_DEADLINE. The fast set is CI's `test` job's, and no
    local gate runs it."""
    pytest = find_pytest(cfg)
    if pytest is None:
        say(f"{tag}: no pytest found in {cfg['VENV_PATHS']} or on PATH", err=True)
        say(
            f"{' ' * len(tag)}  run 'uv sync'"
            " (or set VENV_PATHS in devtools/config.sh)",
            err=True,
        )
        return 1
    cmd = [pytest]
    if cfg["JOBS"]:
        cmd += ["-n", cfg["JOBS"]]
    cmd += ["-q", "-rs", "-p", "no:cacheprovider", "-p", "case_lines", "-p", "timeout"]
    cmd += [f"--junitxml={junit}", "-o", "junit_family=xunit1"]
    path = os.environ.get("PYTHONPATH")
    # Each worker's thread pools are at one by pyproject.toml's own
    # `-p worker_pools`, as in any launch (docs/testing.md, "The
    # generator reruns").
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(PYTEST_PLUGINS), *([path] if path else [])]),
    )
    return run_phase("pytest", cmd, log, env=env, deadline=PYTEST_DEADLINE)


# --- the cargo half --------------------------------------------------------


class CargoError(Exception):
    """cargo cannot list the workspace or its graph."""


# Every cargo run the gates read: plain text. CI's toolchain action exports
# CARGO_TERM_COLOR=always, which wraps cargo's `Running` lines in escape codes
# that CARGO_RUNNING never matches, so the counts read 0 while every case ran.
PLAIN = {"CARGO_TERM_COLOR": "never"}


def cargo_env() -> dict[str, str]:
    return dict(os.environ, CARGO_TARGET_DIR=str(CARGO_TARGET_DIR)) | PLAIN


def cargo_cmd(sub: str, *args: str) -> list[str]:
    """`cargo <sub>` as every gate runs it: --locked, so a manifest whose
    Cargo.lock was not updated with it fails here, loudly, instead of
    resolving whatever crates.io serves today (docs/build.md, "Build and
    test"). `cargo fmt` alone is run bare: it resolves nothing and takes no
    --locked."""
    return ["cargo", sub, "--locked", *args]


def cargo_query(*args: str) -> str:
    proc = subprocess.run(
        cargo_cmd(*args),
        cwd=REPO_ROOT,
        env=cargo_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        # cargo's `error:` line, not the `help:` after it: a stale lock's
        # last line says how to regenerate it, not that it is stale.
        lines = proc.stderr.strip().splitlines()
        errors = [line for line in lines if line.startswith("error")]
        why = (errors or lines[-1:] or ["no output"])[0]
        raise CargoError(f"cargo {args[0]} exited {proc.returncode}: {why}")
    return proc.stdout


def link_free_crates() -> list[str]:
    """The workspace members that build without any native library, what
    the cargo half tests and cargo-lint lints. A member qualifies when no
    package in its own graph -- normal, dev and build edges, with its
    default features -- declares `links` from a path, not the registry:
    wwr-sys does, and so does every kernel library's -sys crate. Each member
    is resolved alone, as `cargo test -p` resolves it, so another member's
    features do not leak in. One feature set is enough: no member links a
    library only through a default feature (doc_check's
    build_doc_sorts_every_member_by_what_it_links holds that)."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1"))
    # Path packages alone: a registry crate's `links` key names no native
    # library of this tree's (rayon-core's guards against two rayons).
    linking = {
        p["name"]
        for p in meta["packages"]
        if p.get("links") and p.get("source") is None
    }
    ids = set(meta["workspace_members"])
    members = [p["name"] for p in meta["packages"] if p["id"] in ids]

    def free(name: str) -> bool:
        out = cargo_query(
            *("tree", "-p", name, "-e", "normal,dev,build"),
            *("--prefix", "none", "--format", "{p}"),
        )
        return not linking & {line.split(" ")[0] for line in out.splitlines()}

    return [m for m in members if free(m)]


def cargo_binary(running: re.Match[str]) -> str:
    """The test binary a CARGO_RUNNING line starts, as the gate names it."""
    what = running.group(2)
    # `unittests src/lib.rs (target/.../deps/fb_core-0123abcd)`
    if b := re.search(r"\(.*/([^/]+?)(-[0-9a-f]+)?\)$", what):
        what = f"{b.group(1)} {what[: b.start()].strip()}"
    return f"doc-tests {what}" if running.group(1) == "Doc-tests" else what


def cargo_blocks(
    lines: list[str], name: Callable[[re.Match[str]], str]
) -> list[tuple[str, list[int] | None, float | None]]:
    """Each test binary of a cargo test run, named by `name` from its
    CARGO_RUNNING line, with its [passed, failed, ignored] and its seconds
    summed over every libtest result line under that line until the next:
    a merged doc-test binary prints two, its merged and its standalone
    doctests. The counts are None where no result line came
    (`harness = false`, or one that died), the seconds None where no result
    line carried libtest's `finished in`."""
    out: list[tuple[str, list[int] | None, float | None]] = []
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            out.append((name(m), None, None))
        elif out and (m := CARGO_RESULT.match(line)):
            binary, counts, seconds = out[-1]
            ran = [int(x) for x in m.groups()]
            counts = [a + b for a, b in zip(counts or [0, 0, 0], ran, strict=True)]
            if took := CARGO_FINISHED.search(line):
                seconds = (seconds or 0.0) + float(took.group(1))
            out[-1] = (binary, counts, seconds)
    return out


def cargo_counts(lines: list[str]) -> tuple[list[str], list[int]]:
    """cargo test's output read into one line per test binary that ran a
    case, and the [passed, failed, ignored] totals, each binary's summed
    over its result lines (cargo_blocks). A binary with no libtest result
    line (`harness = false`, or one that died) gets a line saying so, never
    a silent nothing."""
    rows: list[str] = []
    totals = [0, 0, 0]
    for name, counts, _ in cargo_blocks(lines, cargo_binary):
        if counts is None:
            rows.append(f"{name}: no libtest counts (harness = false, or died)")
            continue
        totals = [t + c for t, c in zip(totals, counts, strict=True)]
        if any(counts):
            rows.append(
                f"{name}: {counts[0]} passed, {counts[1]} failed, {counts[2]} ignored"
            )
    return rows, totals


# libtest's `finished in` on a binary's result line, its wall time.
CARGO_FINISHED = re.compile(r"; finished in ([0-9.]+)s\s*$")


def cargo_binary_seconds(lines: list[str]) -> list[tuple[str, float]]:
    """Each test binary's wall time from libtest's result lines (`finished
    in`, summed over them: cargo_blocks), as cargo_counts names the binary,
    slowest first."""
    times = [
        (name, seconds)
        for name, _, seconds in cargo_blocks(lines, cargo_binary)
        if seconds is not None
    ]
    return sorted(times, key=lambda t: -t[1])


def slow_line(fast: bool) -> str:
    """The line beside each cargo test run's counts that says whether its
    slow cases ran (libtest counts a returned one as passed)."""
    if fast:
        return "slow cases skipped (FREE_BREAKFAST_FAST_TESTS=1)"
    return "slow cases run (no FREE_BREAKFAST_FAST_TESTS)"


def cargo_half(
    tag: str,
    jobs: str,
    log: Path,
    fast: bool = True,
    counts: list[int] | None = None,
    cases: list[dict] | None = None,
    peaks: Peaks | None = None,
) -> int:
    """Tiers 1 to 3 (docs/testing.md, "What runs when"), CI's `link-free`
    job and the first half of the nightly's and coverage's cargo runs:
    `cargo test` over link_free_crates, in debug so every contract is on,
    then `cargo doc --workspace` with warnings denied over every member,
    the ones that link included, under FB_RUST_DOC_ONLY=1, which every
    build script that links reads and so links nothing (capi_dir.rs):
    rustdoc never links. Needs neither card nor library, so it
    never takes the card lock; skips, exit 0, where cargo is absent. Every
    line goes to `log`; the test counts, one line per binary that ran a case, to
    stdout too. `fast` sets FREE_BREAKFAST_FAST_TESTS, so the slow cases
    return at once (docs/testing.md, "Slow cases"); the nightly clears
    it. With `counts`, the [passed, failed, ignored] totals are added to it;
    with `cases`, the cargo test passes CARGO_RECORD_FLAG and every case it
    ran is appended to it (cargo_cases), for the nightly's record; with
    `peaks`, the cargo test runs each binary under its runner
    (case_runner.py), which times each case and measures each process."""
    if shutil.which("cargo") is None:
        say(f"{tag}: cargo not found -- the Rust toolchain lives in the container")
        say(f"{tag}: skipping the cargo half")
        return 0
    try:
        tested = link_free_crates()
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: cargo half: cannot list the link-free crates: {e}", err=True)
        return 1
    say(f"{tag}: cargo half: {len(tested)} link-free crate(s), full log -> {log}")
    say(f"{tag}:   {' '.join(tested)}")
    jflag = ["-j", jobs] if jobs else []
    steps = (
        (
            "cargo test",
            # --no-fail-fast: a failing binary leaves the rest run, so
            # every failure is reported.
            cargo_cmd("test", *jflag, "--no-fail-fast")
            + ([CARGO_RECORD_FLAG] if cases is not None else [])
            + [a for c in tested for a in ("-p", c)],
            # The slow cases return at once (docs/testing.md, "Slow
            # cases").
            ({"FREE_BREAKFAST_FAST_TESTS": "1"} if fast else {})
            | (peaks.runner() if peaks else {}),
        ),
        (
            "cargo doc",
            cargo_cmd("doc", *jflag, "--workspace", "--no-deps"),
            {"RUSTDOCFLAGS": "-D warnings", "FB_RUST_DOC_ONLY": "1"},
        ),
    )
    for name, cmd, extra in steps:
        start = time.monotonic()
        env = cargo_env() | extra
        if not fast:
            env.pop("FREE_BREAKFAST_FAST_TESTS", None)
        returncode, lines = run_captured(
            cmd, env, log, f"--- {name}: {' '.join(cmd)} ---"
        )
        if name == "cargo test":
            say(f"{tag}:   {slow_line(fast)}", log=log)
            rows, totals = cargo_counts(lines)
            for row in rows:
                say(f"{tag}:   {row}", log=log)
            passed, failed, ignored = totals
            say(
                f"{tag}:   cargo test: {passed} passed, {failed} failed,"
                f" {ignored} ignored",
                log=log,
            )
            if counts is not None:
                counts[:] = [c + t for c, t in zip(counts, totals, strict=True)]
            if cases is not None:
                cases += cargo_cases(lines)
        if returncode != 0:
            say(f"{tag}: cargo half FAILED: {name} exited {returncode}", err=True)
            for line in lines[-25:]:
                say(f"{tag}:   {line}", err=True)
            return returncode
        say(f"{tag}:   {name}: ok ({time.monotonic() - start:.0f}s)")
    return 0


# --- the cargo half's tier 4 -------------------------------------------------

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
# One case of libtest's --list output.
TEST_LISTED = re.compile(r"^(.+): test$")
# A case libtest started, whatever followed: under Miri a warning can come
# between the name and the outcome, which then lands on a line of its own.
# A `#[should_panic]` case is printed with ` - should panic` after its name.
TEST_STARTED = re.compile(r"^test (.+?)(?: - should panic)? \.\.\. ")
TEST_IGNORED = re.compile(r"^test (.+?) \.\.\. ignored(?:, (.*))?$")
# One case's outcome in libtest's human output, with its time when libtest
# was asked for it (--report-time, which case_runner.py passes).
TEST_OUTCOME = re.compile(
    r"^test (.+?) \.\.\. (ok|FAILED|ignored)(?:, .*?)?(?: <([0-9.]+)s>)?$"
)
# The outcome alone, starting a line: with one test thread libtest prints
# `test <name> ... ` before the case runs, and output it does not capture
# (a child process's, a logger writing to the stream itself) lands after
# it, so the outcome ends a later line of its own.
TEST_OUTCOME_ALONE = re.compile(r"^(ok|FAILED|ignored)(?:, .*?)?(?: <([0-9.]+)s>)?$")


def libtest_outcomes(
    lines: list[str],
) -> Iterator[tuple[str, tuple[str, str, float | None] | None]]:
    """Each line of a libtest run beside the case outcome it ends, `(name,
    outcome, seconds)` (`ok`, `FAILED` or `ignored`; seconds where
    --report-time printed them), else None. An outcome ends the line its
    `test <name> ... ` began (TEST_OUTCOME), or, when uncaptured output
    came between, the first later line that is the outcome alone
    (TEST_OUTCOME_ALONE); a binary's `Running` or result line ends a case
    left without one."""
    pending = None
    for line in lines:
        out = None
        if m := TEST_OUTCOME.match(line):
            out, pending = (m.group(1), m.group(2), _seconds(m.group(3))), None
        elif m := TEST_STARTED.match(line):
            # Named as TEST_OUTCOME names it, ` - should panic` kept.
            pending = m.group(0).removeprefix("test ").removesuffix(" ... ")
        elif pending and (m := TEST_OUTCOME_ALONE.match(line)):
            out, pending = (pending, m.group(1), _seconds(m.group(2))), None
        elif CARGO_RUNNING.match(line) or CARGO_RESULT.match(line):
            pending = None
        yield line, out


def _seconds(text: str | None) -> float | None:
    return float(text) if text else None


# What a recorded cargo test passes beside its arguments: each test
# executable's compiler-artifact message on stdout, which names its package,
# and the diagnostics rendered as cargo prints them anyway.
CARGO_RECORD_FLAG = "--message-format=json-render-diagnostics"
# Files that lie in no crate but belong to one, determinator's path rules
# (docs/testing.md, "Selection"): a module's forked kernels belong to
# the crate beside them that declares `links` (<module>/sys/, or
# <module>/gpu/ for a module with no -sys crate, fb-recipes, fb-mp2, fb-cc,
# fb-ci and fb-core-gpu, whose core/kernels/ is the runtime's own library),
# and so to every crate that depends on it; no kernel library links
# another, which fb-doc-check's path_rules.rs holds; docs/ is read
# by fb-doc-check alone, examples/ by fb-steps (whose tests run them
# through the binary), and devtools/rust-bindings.py by
# fb-device-check. Any other file outside every crate affects the whole
# workspace.
KERNELS_PATH = re.compile(r"^[^/]+/kernels/")
DOC_PATHS = re.compile(r"^docs/|^README\.md$|^CLAUDE\.md$")
EXAMPLES_PATH = re.compile(r"^examples/")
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


def kernels_sys_dir(f: str) -> str:
    """The directory of the crate that links the module whose kernels/
    holds `f`: <module>/kernels/... gives <module>/sys/, or <module>/gpu/
    where the module has no sys/ (fb-recipes, fb-mp2, fb-cc, fb-ci and
    fb-core-gpu, each one crate over its library)."""
    module = f.split("/")[0]
    if (REPO_ROOT / module / "sys").is_dir():
        return f"{module}/sys/"
    return f"{module}/gpu/"


def affected_crates(files: list[str] | None, meta: dict) -> set[str]:
    """The workspace members a diff can have broken: the crate each changed
    file lies in, and every member that depends on one of them, through any
    edge (a dev-dependent's tests use it too), transitively. `files` are
    repo-relative; None, or a workspace file that lies in no crate and no
    path rule covers, affects every member. Read from `cargo metadata`'s
    packages and resolve graph."""
    ids = set(meta["workspace_members"])
    root = Path(meta["workspace_root"])
    dirs = {}
    for p in meta["packages"]:
        if p["id"] in ids:
            rel = Path(p["manifest_path"]).parent.relative_to(root)
            dirs[f"{rel.as_posix()}/"] = p["name"]
    every = set(dirs.values())
    if files is None:
        return every
    hit: set[str] = set()
    for f in files:
        if not CARGO_FILES.match(f):
            continue
        if KERNELS_PATH.match(f):
            f = kernels_sys_dir(f)
        elif f == "devtools/rust-bindings.py":
            f = "device_check/"
        elif DOC_PATHS.match(f):
            f = "doc_check/"
        elif EXAMPLES_PATH.match(f):
            f = "steps/"
        owner = max((d for d in dirs if f.startswith(d)), key=len, default=None)
        if owner is None:
            return every
        hit.add(dirs[owner])
    names = {p["id"]: p["name"] for p in meta["packages"]}
    users: dict[str, set[str]] = {}
    for node in meta["resolve"]["nodes"]:
        for dep in node["deps"]:
            users.setdefault(names[dep["pkg"]], set()).add(names[node["id"]])
    todo = list(hit)
    while todo:
        for user in users.get(todo.pop(), set()) & every:
            if user not in hit:
                hit.add(user)
                todo.append(user)
    return hit


def tier4_crates(files: list[str] | None) -> list[str]:
    """The crates tier 4 runs for a diff: the affected crates
    (affected_crates) that link the library, sorted. Raises CargoError,
    ValueError or KeyError when the workspace graph cannot be read."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1"))
    return sorted(affected_crates(files, meta) - set(link_free_crates()))


# The push gate's store of passes (docs/testing.md, "Gates"): one file per
# crate whose tier 4 passed on this box, named by its key, in the common
# git directory, which every worktree of the box shares (as metrics.lock);
# an entry older than GATE_STORE_DAYS answers nothing.
GATE_STORE = "fb-gate-passes"
GATE_STORE_DAYS = 14


def gate_store(root: Path = REPO_ROOT) -> Path:
    """The store's directory: GATE_STORE in `root`'s common git directory."""
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        env=_git_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(proc.stdout.strip()) / GATE_STORE


def crate_inputs(commit: str, meta: dict, root: Path = REPO_ROOT) -> dict[str, list]:
    """Each workspace member's inputs at `commit`: every tracked file of its
    tree whose change selects the member (affected_crates: its own crate's,
    each crate's it depends on, its kernel sources, and every workspace file
    in no crate), as `<path> <object id>` lines, and each submodule's
    checked-out commit. From `git ls-tree`, so no file is read."""
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "-z", commit],
        env=_git_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    out: dict[str, list] = {name: [] for name in affected_crates(None, meta)}
    # Below the root every path rule and crate is a directory's, so the
    # files of one directory select alike: one affected_crates per directory.
    selects: dict[str, set[str]] = {}
    for entry in filter(None, proc.stdout.split("\0")):
        head, path = entry.split("\t", 1)
        _, kind, obj = head.split()
        if kind == "commit":
            sub = subprocess.run(
                ["git", "-C", str(root / path), "rev-parse", "HEAD"],
                env=_git_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            line = f"{path} checked out {sub.stdout.strip() or 'absent'}"
            for lines in out.values():
                lines.append(line)
            continue
        if not CARGO_FILES.match(path) or EXCLUDED.match(path):
            continue
        where = path.rsplit("/", 1)[0] if "/" in path else path
        if where not in selects:
            selects[where] = affected_crates([path], meta)
        for name in selects[where]:
            out[name].append(f"{path} {obj}")
    return out


def gate_keys(
    crates: list[str], commit: str, context: dict, root: Path = REPO_ROOT
) -> dict[str, str]:
    """Each of `crates`' key in the store: a hash over its inputs at
    `commit` (crate_inputs) and `context` (the card, the toolchain, the
    slow-case switch: gate_context's)."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1"))
    inputs = crate_inputs(commit, meta, root)
    keys = {}
    for crate in crates:
        text = json.dumps([crate, sorted(inputs[crate]), context], sort_keys=True)
        keys[crate] = hashlib.sha256(text.encode()).hexdigest()
    return keys


def gate_context(cfg: dict[str, str], backend: str, fast: bool) -> dict:
    """What, beside the tree, a tier 4 pass depends on: the backend, the
    card's name and driver and the toolchain (the record's, metrics.probe),
    rustc's version, and FREE_BREAKFAST_FAST_TESTS. Raises ValueError when
    the vendor tool cannot name the card, which then answers nothing."""
    gpu, tools = load_metrics().probe(REPO_ROOT / f"build-{backend}", backend)
    if not gpu.get("name"):
        raise ValueError("the vendor tool cannot name the card")
    rustc = subprocess.run(
        ["rustc", "-vV"], capture_output=True, text=True, check=True
    ).stdout
    return {
        "backend": backend,
        "card": gpu["name"],
        "driver": gpu.get("driver"),
        "toolchain": tools,
        "rustc": rustc,
        "fast": (fast_env() if fast else full_env()).get("FREE_BREAKFAST_FAST_TESTS"),
    }


def cached_rows(cached: dict[str, dict]) -> list[dict]:
    """The crates the store answered (crate -> its stored pass), as a
    record's `tier4.cached` holds them: each crate's `crate`, and the
    `commit`, `date`, `passed` and `ignored` of the pass that answered it
    (metrics.CACHED_FIELDS), in the order the gate named them."""
    return [
        {
            "crate": crate,
            "commit": e["commit"],
            "date": e["date"],
            "passed": e["passed"],
            "ignored": e["ignored"],
        }
        for crate, e in cached.items()
    ]


def stored_pass(store: Path, key: str, now: float) -> dict | None:
    """The store's pass under `key`, or None: none stored, unreadable, or
    older than GATE_STORE_DAYS at `now` (epoch seconds)."""
    try:
        entry = json.loads((store / f"{key}.json").read_text())
        date = calendar.timegm(time.strptime(entry["date"], "%Y-%m-%dT%H:%M:%SZ"))
        if not isinstance(entry["commit"], str) or not all(
            isinstance(entry[k], int) for k in ("passed", "ignored")
        ):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return entry if 0 <= now - date <= GATE_STORE_DAYS * 86400 else None


def store_passes(store: Path, keys: dict[str, str], entries: dict[str, dict]) -> None:
    """Each of `entries` (crate -> its pass: commit, date, counts) written
    under its key, each file whole or not at all; then every entry past
    GATE_STORE_DAYS removed."""
    store.mkdir(parents=True, exist_ok=True)
    for crate, entry in entries.items():
        tmp = store / f".{keys[crate]}.{os.getpid()}"
        tmp.write_text(json.dumps(entry, sort_keys=True) + "\n")
        tmp.replace(store / f"{keys[crate]}.json")
    now = time.time()
    for old in store.glob("*.json"):
        if stored_pass(store, old.stem, now) is None:
            old.unlink(missing_ok=True)


def crate_counts(lines: list[str], crates: list[str]) -> dict[str, list[int]] | None:
    """A recorded cargo test run's [passed, failed, ignored] per crate of
    `crates`, each test binary's by its package (a doc-test's by its
    crate); None when a binary's package cannot be told."""
    packages = cargo_messages(lines)[0]
    names = {c.replace("-", "_"): c for c in crates}
    counts = {c: [0, 0, 0] for c in crates}
    for binary, ran, _ in cargo_blocks(lines, lambda m: recorded_binary(m, packages)):
        if ran is None:
            continue
        crate = names.get(binary.split(" ")[1].replace("-", "_"))
        if crate is None:
            return None
        counts[crate] = [a + b for a, b in zip(counts[crate], ran, strict=True)]
    return counts


def crate_rows(lines: list[str], crates: list[str]) -> list[str]:
    """A recorded cargo test run's counts, one line per crate of `crates`
    over every test binary of it (crate_counts), and for a crate none of
    whose binaries started, a line saying so: a crate the run never
    reached is named, never a silent nothing. Empty when a
    binary's package cannot be told (a run not recorded)."""
    counts = crate_counts(lines, crates)
    if counts is None:
        return []
    packages = cargo_messages(lines)[0]
    started = {
        recorded_binary(m, packages).split(" ")[1].replace("-", "_")
        for line in lines
        if (m := CARGO_RUNNING.match(line))
    }
    rows = []
    for crate in crates:
        if crate.replace("-", "_") not in started:
            rows.append(f"crate {crate}: NOT RUN, no test binary of it started")
            continue
        passed, failed, ignored = counts[crate]
        rows.append(
            f"crate {crate}: {passed} passed, {failed} failed, {ignored} ignored"
        )
    return rows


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


def cargo_package(package_id: str) -> str:
    """The package name in a cargo package id, in any of its spellings:
    `path+file:///…/dir#name@0.1.0`, `path+file:///…/name#0.1.0` (the
    name the directory's), or the old `name 0.1.0 (path+file:///…)`."""
    if "#" not in package_id:
        return package_id.split(" ", 1)[0]
    url, frag = package_id.split("#", 1)
    return frag.split("@", 1)[0] if "@" in frag else url.rstrip("/").rsplit("/", 1)[-1]


def cargo_messages(lines: list[str]) -> tuple[dict[str, str], list[dict]]:
    """A recorded cargo run's compiler-artifact messages (CARGO_RECORD_FLAG):
    each test executable's file name mapped to its package, and every
    message, in order."""
    packages: dict[str, str] = {}
    artifacts: list[dict] = []
    for line in lines:
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        artifacts.append(msg)
        if msg.get("executable"):
            packages[Path(msg["executable"]).name] = cargo_package(
                msg.get("package_id", "")
            )
    return packages, artifacts


def recorded_binary(running: re.Match[str], packages: dict[str, str]) -> str:
    """The test binary a CARGO_RUNNING line starts, as a record names it:
    `cargo <package> <source>`, a doc-test's `cargo <crate> doc-tests`."""
    what = running.group(2).strip()
    if running.group(1) == "Doc-tests":
        return f"cargo {what} doc-tests"
    exe = re.search(r"\(([^()]*)\)$", what)
    src = (what[: exe.start()] if exe else what).strip()
    package = packages.get(Path(exe.group(1)).name, "?") if exe else "?"
    return f"cargo {package} {src.removeprefix('unittests ')}"


def cargo_binaries(lines: list[str]) -> list[dict]:
    """Each test binary of a recorded cargo test that printed libtest's
    result line, as a record's `tier4.binaries` names it: `binary` as
    cargo_cases names it, its `package` (a doc-test's, its crate), `cases`
    run (passed and failed; the ignored are among the skips) and `seconds`,
    libtest's `finished in`, null where it printed none; both summed over
    the binary's result lines (cargo_blocks)."""
    packages = cargo_messages(lines)[0]
    return [
        {
            "binary": binary,
            "package": binary.split(" ")[1],
            "cases": counts[0] + counts[1],
            "seconds": seconds,
        }
        for binary, counts, seconds in cargo_blocks(
            lines, lambda m: recorded_binary(m, packages)
        )
        if counts is not None
    ]


# Where `cargo --timings` says it wrote its report, and the units' data in it.
TIMING_SAVED = re.compile(r"^\s*Timing report saved to (.+\.html)\s*$")
TIMING_UNITS = "const UNIT_DATA = "


def timing_crates(lines: list[str]) -> dict[str, float] | None:
    """Each crate's compile seconds from the report a `cargo --timings`
    build wrote (named on its `Timing report saved to` line): the sum of its
    units' durations (its lib, its test targets, its build script), crates
    sorted by name. The report, one per build beside cargo-timing.html (a
    hard link to the newest), is removed once read, so the target directory
    does not gather one a push. None when no report is named or it cannot
    be read."""
    path = next(
        (REPO_ROOT / m.group(1) for line in lines if (m := TIMING_SAVED.match(line))),
        None,
    )
    if path is None:
        return None
    try:
        text = path.read_text(errors="replace")
        units, _ = json.JSONDecoder().raw_decode(
            text, text.index(TIMING_UNITS) + len(TIMING_UNITS)
        )
    except (OSError, ValueError):
        return None
    if path.name != "cargo-timing.html":
        path.unlink(missing_ok=True)
    crates: dict[str, float] = {}
    for unit in units:
        name = str(unit.get("name", "?"))
        crates[name] = crates.get(name, 0.0) + float(unit.get("duration") or 0.0)
    return {k: round(crates[k], 2) for k in sorted(crates)}


def build_facts(
    cmake_seconds: float, cargo_seconds: float, wrapper: str, lines: list[str]
) -> dict:
    """Tier 4's build, as a record's `build` (metrics.BUILD_FIELDS): the
    CMake project's and `cargo test --no-run`'s seconds, the RUSTC_WRAPPER
    it compiled through (null for none), how many packages
    that build compiled and how many were fresh (cargo's own compiler-artifact
    messages: a package with any unit rebuilt is compiled), `mode` `clean`
    when none was fresh, else `incremental`, and `crates`, each compiled
    crate's seconds (timing_crates)."""
    units: dict[str, bool] = {}
    for msg in cargo_messages(lines)[1]:
        pid = msg.get("package_id", "?")
        units[pid] = units.get(pid, True) and bool(msg.get("fresh"))
    fresh = sum(units.values())
    return {
        "mode": "clean" if units and not fresh else "incremental",
        "wrapper": wrapper or None,
        "cmake_seconds": round(cmake_seconds, 1),
        "cargo_seconds": round(cargo_seconds, 1),
        "compiled": len(units) - fresh,
        "fresh": fresh,
        "crates": timing_crates(lines),
    }


def cargo_cases(lines: list[str]) -> list[dict]:
    """Every case a recorded cargo test ran (CARGO_RECORD_FLAG among its
    arguments), as a metrics record's case: `binary` the package and the
    target's source (`cargo fb-core-gpu tests/budget_device.rs`; a doc-test's
    `cargo <crate> doc-tests`), `name` that and the case, `status` from
    libtest's outcome (an ignored case is `skip`), and `seconds` the time
    libtest printed beside it (--report-time, which the nightly's runner
    passes, case_runner.py), else null. The package comes from the
    compiler-artifact message that names the binary's executable; an
    executable no message names is `?`. A case whose outcome came on a
    later line than its name, past output libtest did not capture, is
    read as libtest_outcomes reads it."""
    packages = cargo_messages(lines)[0]
    cases: list[dict] = []
    binary = None
    for line, out in libtest_outcomes(lines):
        if m := CARGO_RUNNING.match(line):
            binary = recorded_binary(m, packages)
        elif binary and out:
            name, outcome, seconds = out
            cases.append(
                {
                    "name": f"{binary.removeprefix('cargo ')}::{name}",
                    "binary": binary,
                    "status": {"ok": "pass", "FAILED": "fail", "ignored": "skip"}[
                        outcome
                    ],
                    "seconds": seconds,
                }
            )
    return cases


def binary_targets(lines: list[str]) -> dict[str, list[str]]:
    """Each test binary of a recorded cargo test, named as cargo_cases names
    it, mapped to the cargo test arguments that select its target, `--test
    <name>`, `--bin <name>` or `--lib`, from the compiler-artifact message
    that names its executable. Beside the run's own `-p` list, never alone:
    a package selected alone can resolve its dependencies' features apart,
    and rebuild them."""
    packages, artifacts = cargo_messages(lines)
    select: dict[str, list[str]] = {}
    for msg in artifacts:
        exe, target = msg.get("executable"), msg.get("target") or {}
        if not exe:
            continue
        kind = (target.get("kind") or ["lib"])[0]
        flag = ["--test", target["name"]] if kind == "test" else ["--lib"]
        if kind == "bin":
            flag = ["--bin", target["name"]]
        select[Path(exe).name] = flag
    out = {}
    for line in lines:
        if (m := CARGO_RUNNING.match(line)) and m.group(1) == "Running":
            exe = re.search(r"\(([^()]*)\)$", m.group(2).strip())
            if exe and Path(exe.group(1)).name in select:
                out[recorded_binary(m, packages)] = select[Path(exe.group(1)).name]
    return out


def slow_judge(
    baseline: dict | None,
    base: list[str],
    added: tuple[frozenset[str], frozenset[str]] | None = None,
) -> Callable[[list[str]], list[dict]]:
    """The push gate's judge for tier4_tests: from a passed run's lines,
    each new case over the push's threshold (metrics.new_over, against
    `baseline`, the last nightly record, its `own` from `added`, the
    pushed range's range_additions), with `case` its libtest name and
    `rerun` the cargo test command `base` (the run's, its crates
    selected) with its binary's target."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()

    def judge(lines: list[str]) -> list[dict]:
        targets = binary_targets(lines)
        return [
            {
                **c,
                "case": c["name"].split("::", 1)[1].removesuffix(" - should panic"),
                "rerun": [*base, *targets[c["binary"]]],
            }
            for c in metrics.new_over(cargo_cases(lines), baseline, text, added=added)
            if c["binary"] in targets
        ]

    return judge


def push_baseline(cfg: dict[str, str], preset: str, tag: str) -> dict | None:
    """The nightly record the push gate's slow-case check judges new cases
    against: the newer of this host's latest of `preset`'s leg and of the
    CUDA leg's (`default`), with case times; a leg that has failed for
    days would otherwise call every case since new. None, and a line,
    when there is none or it cannot be read: then no case is judged new,
    and none fails."""
    try:
        metrics = load_metrics()
        root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
        host = metrics.host_name(cfg["METRICS_HOST"])
        worktree = root / cfg["METRICS_WORKTREE"]
        legs = [
            r
            for leg in dict.fromkeys((preset, "default"))
            if (r := metrics.latest_record(worktree, host, leg))
            and r.get("schema", 1) >= 2
        ]
        if legs:
            record = max(legs, key=lambda r: str(r.get("started")))
            say(
                f"{tag}: slow cases: new cases judged against the"
                f" {record.get('started')} night of"
                f" {str(record.get('commit'))[:12]} ({record.get('preset')})"
            )
            return record
        say(
            f"{tag}: slow cases: no nightly record of host {host!r} with case"
            f" times in {worktree}: no case is judged new"
        )
    except Exception as e:  # noqa: BLE001 -- a baseline must never break a gate
        say(
            f"{tag}: slow cases: the nightly record cannot be read"
            f" ({type(e).__name__}: {e}): no case is judged new"
        )
    return None


def slow_verdict(
    tag: str, run: Tier4Run, lines: list[str], log: Path, stats: dict | None
) -> int:
    """The push gate's slow-case check, printed (docs/testing.md, "Slow
    cases"): each judged case the pushed range adds (`own`) and over its
    threshold again on its re-time fails the push, one under it is named
    and passes; one it does not add is a warning, never re-timed; each
    test binary whose
    gate-set cases sum over its budget (metrics.over_budget, over this run's
    times) is a warning. `stats` gets `slow`, the failing cases and the
    binaries over budget, for the `tier4` status. How many cases fail."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()
    failing = [
        c
        for c in run.retimed
        if c.get("own", True) and (c["again"] is None or c["again"] > c["threshold"])
    ]
    for c in run.retimed:
        was = "untimed" if c["before"] is None else f"{c['before']:.2f}s"
        if not c.get("own", True):
            say(
                f"{tag}: WARNING slow case not this push's: {c['seconds']:.2f}s,"
                f" over {c['threshold']:g} s, the night {was}: {c['name']}"
                " (the nightly's; the pushed range does not add it)",
                err=True,
                log=log,
            )
            continue
        again = "no time" if c["again"] is None else f"{c['again']:.2f}s"
        verdict = "FAILED" if c in failing else "under it on its re-time"
        say(
            f"{tag}:   slow case {verdict}: {c['seconds']:.2f}s, again {again},"
            f" over {c['threshold']:g} s, the night {was}: {c['name']}",
            err=c in failing,
            log=log,
        )
    over = metrics.over_budget({"cases": cargo_cases(lines)}, text)
    for b in over:
        say(
            f"{tag}: WARNING tier 4: {b['binary']}'s gate-set cases took"
            f" {b['seconds']:.0f}s, over its {b['budget']:g} s budget"
            ' (docs/testing.md, "Slow cases"); its slowest:',
            err=True,
            log=log,
        )
        for c in b["cases"]:
            say(f"{tag}:   {c['seconds']:8.2f}s  {c['name']}", err=True, log=log)
    if stats is not None:
        stats["slow"] = {
            "cases": [c["name"] for c in failing],
            "binaries": [b["binary"] for b in over],
        }
    if failing:
        say(
            f"{tag}: tier 4 FAILED: {len(failing)} new gate-set case(s) over"
            f" {metrics.PUSH_FACTOR:g} times the bar ({metrics.SLOW_BAR:g} s, a"
            f" representative's {metrics.REPRESENTATIVE_CAP:g} s), twice: move"
            ' each behind fast_tests (docs/testing.md, "Slow cases") or make'
            " it faster",
            err=True,
            log=log,
        )
    else:
        say(f"{tag}:   slow cases: no new case over the push's threshold", log=log)
    return len(failing)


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


def store_run(
    tag: str,
    cfg: dict[str, str],
    backend: str,
    fast: bool,
    store: Path,
    commit: str,
    crates: list[str],
    run: Tier4Run,
    log: Path,
) -> None:
    """A passed tier 4 run's crates written to the store (store_passes),
    each with `commit`, the date and its counts, under its key as the run
    left the build (the toolchain read once the CMake project is
    configured, which a first build does after the lookup); nothing when
    wwr saw no device, whose pass proves nothing of a card, or when a test
    binary's crate cannot be told. Never in the gate's way: a store that
    cannot be written is one line."""
    if not run.devices:
        say(f"{tag}: tier 4: not stored: no device was visible", log=log)
        return
    counts = crate_counts(run.lines, crates)
    if counts is None:
        say(f"{tag}: tier 4: not stored: a test binary's crate is unknown", log=log)
        return
    date = utc_now()
    entries = {
        c: {
            "crate": c,
            "commit": commit,
            "date": date,
            "passed": counts[c][0],
            "ignored": counts[c][2],
        }
        for c in crates
    }
    try:
        keys = gate_keys(crates, commit, gate_context(cfg, backend, fast))
        store_passes(store, keys, entries)
    except (
        CargoError,
        OSError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as e:
        say(f"{tag}: tier 4: not stored: {e}", err=True, log=log)
        return
    say(
        f"{tag}: tier 4: {len(crates)} crate(s) stored as passed at {commit[:12]}",
        log=log,
    )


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


class Tier4Run(NamedTuple):
    """What tier4_tests brings back."""

    # The test run's exit status.
    rc: int
    # Its output.
    lines: list[str]
    # Every case it reported ignored, and every tier-5 case the --skip
    # filtered out with one device visible, as cargo_skips names them.
    ignored: list[str]
    # device_probe's line.
    seen: str
    # The listing's exit status when it failed, else 0.
    listed: int
    # The test run's wall time.
    seconds: float
    # How many devices wwr saw (device_probe).
    devices: int = 0
    # The judged cases the run re-timed, each with its time `again`.
    retimed: tuple[dict, ...] = ()


# The nightly's runner (case_runner.py): each test binary's case times and
# peak RSS. How often Peaks samples the cards' memory while tier 4's tests
# hold the card: a peak shorter than this can fall between two samples.
CASE_RUNNER = REPO_ROOT / "devtools" / "case_runner.py"
CASE_RUNNER_LOG = "FB_CASE_RUNNER_LOG"
# The share of case_runner.py's deadline past which the nightly warns of a
# test binary, by the leg's backend (docs/testing.md, "The nightly"): the
# CUDA leg's leaves the gfx1200 its worst measured ratio to the 3080, the
# HIP leg's the card's own margin.
CASE_RUNNER_SHARE = "FB_CASE_RUNNER_SHARE"
NEAR_DEADLINE = {"cuda": 0.35, "hip": 0.75}
SAMPLE_SECONDS = 1.0


def case_runner_env() -> dict[str, str]:
    """The environment that runs each test binary under case_runner.py,
    which times each case. Cargo splits a runner on spaces, and quotes
    nothing."""
    return {runner_var(host_triple()): f"{sys.executable} {CASE_RUNNER}"}


class Peaks:
    """The nightly's peaks, for its record (docs/testing.md, "Metrics"):
    the largest resident set of any test process, which case_runner.py
    (cargo's runner, `runner()`) writes one line per process for to
    `rss_log`, and each card's largest memory use, sampled every
    SAMPLE_SECONDS by `sampling()` (metrics.device_memory) while tier 4's
    tests hold the card. A card's use is the card's, every process's: the
    tests hold their card whole, and a card no run holds shows what else
    uses it."""

    def __init__(self, backend: str, rss_log: Path, metrics) -> None:
        self.backend = backend
        self.rss_log = rss_log
        self.metrics = metrics
        self.cards: dict[int, dict] = {}

    def runner(self) -> dict[str, str]:
        """The environment that runs each test binary under case_runner.py,
        its peak RSS logged and its leg's share of the deadline named."""
        return {
            **case_runner_env(),
            CASE_RUNNER_LOG: str(self.rss_log),
            CASE_RUNNER_SHARE: str(NEAR_DEADLINE[self.backend]),
        }

    def start(self) -> list[str]:
        """One reading of each card as tier 4's tests take it, a line a
        card for the log: what another tenant holds is in it, so a night
        on a contended card names itself."""
        cards = self.metrics.device_memory(self.backend)
        lines = []
        for card in cards:
            used, total = card["used_mib"], card["total_mib"]
            name = f" ({card['name']})" if card["name"] else ""
            free = f", {total - used} MiB free of {total} MiB" if total else ""
            lines.append(
                f"card {card['index']}{name} at tier 4's start: {used} MiB used{free}"
            )
        return lines or ["no card's memory read at tier 4's start"]

    def sample(self) -> None:
        for card in self.metrics.device_memory(self.backend):
            seen = self.cards.setdefault(
                card["index"],
                {
                    "index": card["index"],
                    "name": card["name"],
                    "peak_mib": 0,
                    "total_mib": card["total_mib"],
                },
            )
            seen["peak_mib"] = max(seen["peak_mib"], card["used_mib"])

    @contextmanager
    def sampling(self):
        """Sample the cards from entry to exit, from a thread."""
        stop = threading.Event()

        def loop() -> None:
            self.sample()
            while not stop.wait(SAMPLE_SECONDS):
                self.sample()

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            stop.set()
            thread.join()

    def device(self) -> list[dict] | None:
        """Each card's peak, by index; None when no sample read a card."""
        return [self.cards[i] for i in sorted(self.cards)] or None

    def rss(self) -> dict | None:
        """The largest test process's `{mib, binary}`; None when the runner
        wrote no line."""
        best = None
        try:
            lines = self.rss_log.read_text().splitlines()
        except OSError:
            return None
        for line in lines:
            try:
                row = json.loads(line)
                kib = int(row["maxrss_kib"])
            except (ValueError, KeyError, TypeError):
                continue
            if best is None or kib > best[0]:
                best = (kib, str(row.get("binary", "?")))
        if best is None:
            return None
        return {"mib": round(best[0] / 1024, 1), "binary": best[1]}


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


FMT_NO_PIN = "docker/Dockerfile.base names no ARG RUST_NIGHTLY, the format's toolchain"


def fmt_check_cmd() -> list[str] | None:
    """`cargo +<pin> fmt --all --check`, or None where the tree names no
    pin. rustfmt.toml's import options are unstable, which only a nightly
    rustfmt reads, so the pin is the checkout's own (pinned_nightly), never
    the environment's: the format is the tree's, and a container built
    before a date moved must fail on the missing toolchain, not pass on the
    old one."""
    pin = pinned_nightly()
    return ["cargo", f"+{pin}", "fmt", "--all", "--check"] if pin else None


def rustfmt_unavailable(fmt: list[str]) -> str | None:
    """Why the pinned toolchain cannot format here, with the command that
    mends it, or None. An image built before the pin carried rustfmt has
    the toolchain and not the component."""
    pin = fmt[1].removeprefix("+")
    proc = subprocess.run(
        [*fmt[:3], "--version"], capture_output=True, text=True, check=False
    )
    if proc.returncode == 0:
        return None
    return (
        f"rustfmt is not installed for the pinned toolchain {pin}: run `rustup"
        f" toolchain install {pin} --profile minimal --component rustfmt` (the"
        " image carries it once rebuilt: `devtools/devcontainer.sh rebuild` on"
        " the host)"
    )


def cmd_cargo_lint(fmt_only: bool = False) -> int:
    """CI's Rust lint: `cargo +<pin> fmt --all --check` (fmt_check_cmd), and
    `cargo clippy --workspace --all-targets -D warnings` over every member, the
    ones that link included, under FB_RUST_DOC_ONLY=1: every build script
    that links reads it and links nothing (capi_dir.rs), and a check build
    never links, so no CMake build is needed. `fmt_only`: the format check
    alone, the commit hook's mirror of it, which takes seconds."""
    if shutil.which("cargo") is None:
        say("cargo-lint: cargo not found -- skipped (the toolchain is the container's)")
        return 0
    fmt = fmt_check_cmd()
    if fmt is None:
        say(f"cargo-lint: {FMT_NO_PIN}", err=True)
        return 1
    say(f"--- {' '.join(fmt)} ---")
    if why := rustfmt_unavailable(fmt):
        say(f"cargo-lint: {why}", err=True)
        return 1
    rc = subprocess.run(fmt, cwd=REPO_ROOT, env=cargo_env(), check=False).returncode
    if fmt_only:
        return rc
    clippy = cargo_cmd("clippy", "--workspace", "--all-targets", "--", "-D", "warnings")
    say(f"--- {' '.join(clippy)} ---")
    proc = subprocess.run(
        clippy, cwd=REPO_ROOT, env=cargo_env() | {"FB_RUST_DOC_ONLY": "1"}, check=False
    )
    return rc or proc.returncode


# The link-free command's log: beside its target directory, not in
# SLOW_TIER_REPORTS, since CI reads no config.sh.
LINK_FREE_LOG = REPO_ROOT / "target" / "link-free.log"


def cmd_link_free() -> int:
    """CI's `link-free` job: tiers 1 to 3 (cargo_half) over the link-free
    crates, the slow cases returning at once, the full log in LINK_FREE_LOG.
    Skips where cargo is absent, as cargo_half does, but not under CI (`CI`
    set, as every CI runner sets it): there a missing toolchain is a
    failure, never a green job that tested nothing. For the same reason a
    run that counts no case at all fails: the output was not read."""
    if shutil.which("cargo") is None and os.environ.get("CI"):
        say("link-free: cargo not found under CI -- the job installs none", err=True)
        return 1
    LINK_FREE_LOG.parent.mkdir(parents=True, exist_ok=True)
    LINK_FREE_LOG.write_text("")
    counts = [0, 0, 0]
    rc = cargo_half("link-free", "", LINK_FREE_LOG, counts=counts)
    if rc == 0 and shutil.which("cargo") and sum(counts) == 0:
        say(
            "link-free: cargo test counted no case -- its output was not read"
            f" (see {LINK_FREE_LOG})",
            err=True,
        )
        rc = 1
    say(f"test.py link-free {'PASS' if rc == 0 else f'FAIL(rc={rc})'}")
    return rc


# --- push ------------------------------------------------------------------


class DiffError(Exception):
    """The range a push gate was asked to read cannot be diffed."""


def whole_tree(
    ref: str | None, root: Path, git_env: dict[str, str]
) -> list[str] | None:
    """Every file of `ref`'s tree, a submodule as its own path: what a push
    of `ref`'s whole history changes. None when there is no ref or git
    cannot read it."""
    if not ref:
        return None
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "--name-only", "-z", ref],
        env=git_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return sorted(f for f in proc.stdout.split("\0") if f)


def changed_files(env: dict[str, str], root: Path = REPO_ROOT) -> list[str] | None:
    """The files a push changes: pre-commit's PRE_COMMIT_FROM_REF...TO_REF,
    the same three-dot diff its own `files:` filters read (two dots when the
    two have no merge base); by hand, origin/main...HEAD, and when the tree
    is dirty its staged, unstaged and untracked (non-ignored) files too, with
    a line saying so: a hand run before the commit tests the edit. A
    submodule appears as its own path, never the files inside it.

    A push of a whole history (its root commit among the pushed) carries no
    range: pre-commit sets PRE_COMMIT_LOCAL_BRANCH alone, and the push
    changes every file of that ref's tree, which it lists (the nightly's
    one-file `badges` branch, metrics.py's publish_badge, so runs nothing).

    None means tier 4 runs: a whole history whose tree cannot be read (or
    no ref named at all), and under pre-commit a range git cannot read (a
    shallow clone missing the remote's commit) is reported and tested in
    full, never skipped. By hand, an unreadable range raises DiffError
    instead, naming the fix."""
    old, new = env.get("PRE_COMMIT_FROM_REF"), env.get("PRE_COMMIT_TO_REF")
    hooked = env.get("PRE_COMMIT") == "1"
    git_env = {k: v for k, v in env.items() if not k.startswith("GIT_")}
    if not (old and new):
        if hooked:
            return whole_tree(env.get("PRE_COMMIT_LOCAL_BRANCH"), root, git_env)
        old, new = "origin/main", "HEAD"
    for spec in (f"{old}...{new}", f"{old}..{new}"):
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "diff",
                "--name-only",
                "--no-ext-diff",
                "-z",
                spec,
            ],
            env=git_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            files = [f for f in proc.stdout.split("\0") if f]
            if hooked:
                return files
            dirty = _dirty_files(root, git_env)
            if dirty:
                say(f"{len(dirty)} uncommitted file(s) in the tree -- included")
            return sorted(set(files) | set(dirty))
    why = proc.stderr.strip().splitlines()[-1:] or ["no output"]
    if hooked:
        say(
            f"push: cannot diff {old}...{new} ({why[0]}) -- testing in full",
            err=True,
        )
        return None
    raise DiffError(
        f"cannot diff {old}...{new} ({why[0]}). By hand, `push` diffs against"
        " origin/main: fetch it (`git fetch origin main`, or `git fetch"
        " --unshallow` in a shallow clone), or set PRE_COMMIT_FROM_REF and"
        " PRE_COMMIT_TO_REF to the range to test."
    )


def range_additions(
    env: dict[str, str], root: Path = REPO_ROOT
) -> tuple[frozenset[str], frozenset[str]] | None:
    """What the push adds, for the push gate's slow-case check
    (metrics.added_by): the identifiers of its diff's added lines, and the
    module names of the `.rs` files it adds. The range is the pushed head's
    commits not on origin/main, origin/main...PRE_COMMIT_TO_REF,
    origin/main fetched first: a rebase's force-push tests main's commits
    too (changed_files), but adds none of their cases. When origin/main
    cannot be read it is the pushed range, PRE_COMMIT_FROM_REF...TO_REF
    (two dots with no merge base), with a line. By hand, origin/main...HEAD
    and the tree's uncommitted edits, its untracked files added whole.
    None, and a line, when git cannot read it, or it is a whole history:
    then no case is the push's, and none fails."""
    old, new = env.get("PRE_COMMIT_FROM_REF"), env.get("PRE_COMMIT_TO_REF")
    hooked = env.get("PRE_COMMIT") == "1"
    git_env = {k: v for k, v in env.items() if not k.startswith("GIT_")}
    if not (old and new):
        if hooked:
            say("push: slow cases: a whole history has no range: none is the push's")
            return None
        old, new = "origin/main", "HEAD"
    diff = ["diff", "--no-ext-diff", "--no-color", "-U0"]
    status = ["diff", "--no-ext-diff", "--name-only", "--diff-filter=A", "-z"]
    ident = load_metrics().IDENTIFIER

    def git(*args: str) -> str | None:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            env=git_env,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        return proc.stdout if proc.returncode == 0 else None

    specs = [f"{old}...{new}", f"{old}..{new}"]
    if hooked:
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                ["git", "-C", str(root), "fetch", "--quiet", "origin", "main"],
                env=git_env | {"GIT_TERMINAL_PROMPT": "0"},
                capture_output=True,
                timeout=60,
                check=False,
            )
        specs.insert(0, f"origin/main...{new}")
    for spec in specs:
        if (text := git(*diff, spec)) is not None:
            break
    else:
        say(f"push: slow cases: cannot diff {old}...{new}: none is the push's")
        return None
    if hooked and not spec.startswith("origin/main"):
        say(
            f"push: slow cases: cannot read origin/main...{new}:"
            f" judged over the pushed range {spec}"
        )
    names = git(*status, spec) or ""
    if not hooked:
        text += git(*diff, "HEAD") or ""
        names += git(*status, "HEAD") or ""
    words = {
        w
        for line in text.splitlines()
        if line.startswith("+") and not line.startswith("+++ ")
        for w in ident.findall(line)
    }
    files = names.split("\0")
    if not hooked:
        untracked = git("ls-files", "--others", "--exclude-standard", "-z") or ""
        for f in untracked.split("\0"):
            if f.endswith(".rs"):
                files.append(f)
                with suppress(OSError):
                    words |= set(ident.findall((root / f).read_text()))
    modules = {
        Path(f).parent.name if Path(f).name == "mod.rs" else Path(f).stem
        for f in files
        if f.endswith(".rs")
    }
    return frozenset(words), frozenset(modules)


def _dirty_files(root: Path, git_env: dict[str, str]) -> list[str]:
    """The tree's tracked changes against HEAD, staged or not, and its
    untracked files git does not ignore. With the committed range from the
    merge base this is the tree's diff against that base."""
    found: set[str] = set()
    for cmd in (
        ["diff", "--name-only", "--no-ext-diff", "-z", "HEAD"],
        ["ls-files", "--others", "--exclude-standard", "-z"],
    ):
        proc = subprocess.run(
            ["git", "-C", str(root), *cmd],
            env=git_env,
            capture_output=True,
            text=True,
            check=True,
        )
        found |= {f for f in proc.stdout.split("\0") if f}
    return sorted(found)


def tier4_fires(files: list[str] | None) -> bool:
    """Whether a change fires the push gate's tier 4: a workspace path
    (CARGO_FILES), or a diff that cannot be read."""
    if files is None:
        return True
    return any(CARGO_FILES.match(f) for f in files if not EXCLUDED.match(f))


def fired_paths(files: list[str] | None) -> list[str]:
    """The paths of `files` that fire tier 4 (CARGO_FILES), in order; none
    for None, a diff that cannot be read, or a whole-workspace run."""
    return [f for f in files or [] if not EXCLUDED.match(f) and CARGO_FILES.match(f)]


def cargo_why(files: list[str] | None) -> str:
    """Why tier 4 runs for `files`, for the gate's line: the first path
    that fires it, or the diff git could not read."""
    if files is None:
        return "the diff cannot be read"
    fired = fired_paths(files)
    if not fired:
        return "no workspace path changed"
    more = f" and {len(fired) - 1} more" if len(fired) > 1 else ""
    return f"{fired[0]}{more}"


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


def cmd_push(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    try:
        files = changed_files(dict(os.environ))
    except DiffError as e:
        say(f"push: {e}", err=True)
        return 2
    fires = tier4_fires(files)
    what = "the whole history" if files is None else f"{len(files)} changed file(s)"
    say(f"push: {what} -> tier 4: {'yes' if fires else 'no'} ({cargo_why(files)})")
    if args.dry_run:
        for f in files or []:
            say(f"push:   {f}")
        if fires:
            try:
                crates = tier4_crates(files)
            except (CargoError, OSError, ValueError, KeyError) as e:
                say(f"push: tier 4: cannot read the workspace graph: {e}")
            else:
                say(f"push: tier 4 crate(s): {' '.join(crates) or 'none'}")
        return 0
    rc = 0
    preset = None
    stats: dict = {}
    counts = [0, 0, 0]
    started = utc_now()
    log = None
    if fires:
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
        rc = cargo_tier4(
            "push",
            cfg,
            preset,
            files,
            jobs,
            log,
            counts=counts,
            stats=stats,
            store_commit=commit,
            baseline=push_baseline(cfg, preset, "push"),
            added=range_additions(dict(os.environ)),
        )
        if rc == 0 and "tier4" in stats:
            record_push(cfg, preset, started, stats, log)
    rev, _ = tree_rev()
    fields = f"rev={rev}  ran={'tier4' if fires else 'none'}"
    fields += f"  preset={preset}" if preset else ""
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
    post_gate_status(cfg, preset, started, files, rc, stats, counts, log)
    return rc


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


def utc_now() -> str:
    """Now, as a record's `started` and `finished` spell it."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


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
        host=metrics.host_name(cfg["METRICS_HOST"]),
        started=started,
        finished=utc_now(),
        commit=commit,
        backend=backend,
        preset=preset,
        gpu=gpu,
        toolchain=tools,
        cases=[],
        result=result,
        build=stats.get("build"),
        tier4=stats["tier4"],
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
    rc: int,
    stats: dict,
    counts: list[int],
) -> tuple[str, str] | None:
    """The push gate's `tier4` status on `commit`, (state, description):
    `success` when tier 4 ran and passed or the push selected no crate
    that links (the description says which), `failure` when it failed;
    None when tier 4 skipped itself whole (no cargo, no cmake), which
    proves nothing. A run's description is push_record's fields (the card,
    the preset, the crates, the run's seconds and the cases that did not
    run) with tier 4's passed, failed and ignored `counts`, cut to
    STATUS_LENGTH. The crates the store answered (`stats`' `cached`) are
    named `cached from <sha>`, with their stored counts."""
    if not tier4_fires(files):
        return "success", f"tier 4 not run: {cargo_why(files)}"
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
    passed, failed, ignored = counts
    text = (
        f"{record['gpu']['name'] or record['backend']} {record['preset']}:"
        f" {which}: {passed} passed, {failed} failed, {ignored} ignored,"
        f" {run['seconds']:.0f}s run"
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
    rc: int,
    stats: dict,
    counts: list[int],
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
        status = gate_status(cfg, preset, commit, started, files, rc, stats, counts)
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


# --- pr --------------------------------------------------------------------


def load_metrics():
    """devtools/metrics.py, by path: under `python3 -I` the script's own
    directory is not on sys.path."""
    spec = importlib.util.spec_from_file_location(
        "fbf_metrics", REPO_ROOT / "devtools" / "metrics.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_nightly_issue():
    """devtools/nightly_issue.py, by path, as load_metrics."""
    spec = importlib.util.spec_from_file_location(
        "fbf_nightly_issue", REPO_ROOT / "devtools" / "nightly_issue.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nightly_warning(cfg: dict[str, str], tag: str) -> None:
    """One line each when the nightly or the weekly looks stopped or failed
    (devtools/nightly_stale.py, which doctor.sh runs too). Never fails the
    gate: any error in the check is swallowed. summary.log is the primary
    checkout's, where the nightly and the weekly write it, from any
    worktree."""
    try:
        spec = importlib.util.spec_from_file_location(
            "fbf_nightly_stale", REPO_ROOT / "devtools" / "nightly_stale.py"
        )
        stale = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stale)
        primary = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
        reports = primary / cfg["SLOW_TIER_REPORTS"]
        verdicts = [
            (
                "nightly",
                stale.check(reports, float(cfg["NIGHTLY_STALE_HOURS"]), primary),
            ),
            (
                "nightly-hip",
                stale.check(reports, stale.HIP_HOURS, primary, gate="nightly-hip"),
            ),
            (
                "weekly",
                stale.check(reports, stale.WEEKLY_HOURS, primary, gate="weekly"),
            ),
        ]
    except Exception:  # noqa: BLE001 -- a warning must never break a gate
        return
    for gate, (level, text) in verdicts:
        if level == "warn":
            say(f"{tag}: WARNING {gate}: {text}", err=True)


def run_cases(metrics, results: Path) -> list[dict]:
    """Every case pytest's JUnit report names. A report that is absent was
    not written (pytest did not run, or crashed), and adds nothing."""
    if (results / "pytest.xml").is_file():
        return metrics.junit_cases(results / "pytest.xml")
    return []


def cmd_pr(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """push's tier 4 by hand, over origin/main...HEAD and the uncommitted
    tree; no gate requires it."""
    tag = "pr"
    preset = args.preset or cfg["CMAKE_PRESET"]
    if preset == "auto":
        preset = auto_preset()
    jobs = args.jobs or cfg["BUILD_JOBS"]
    try:
        files = changed_files(dict(os.environ))
    except DiffError:
        # A diff git cannot read tests more, not less.
        files = None
    fires = args.all or tier4_fires(files)

    report = report_dir_of(args.report or cfg["SLOW_TIER_REPORTS"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rev, diff_hash = tree_rev()
    log = report / f"pr-{stamp}-{rev}-{preset}.log"
    say(f"{tag}: {REPO_ROOT} @ {rev}  preset={preset} -> {log}")
    tree_rev_header(tag, log)
    why = "--all" if args.all else cargo_why(files)
    say(f"{tag}: tier 4: {'yes' if fires else 'no'} ({why})", log=log)

    rc = 0
    if fires:
        # --all, or a diff git cannot read: every crate's tier 4.
        rc = cargo_tier4(tag, cfg, preset, None if args.all else files, jobs, log)

    verdict = "PASS" if rc == 0 else f"FAIL(rc={rc})"
    summary = f"test.py pr {verdict}  rev={rev}  preset={preset}  stamp={stamp}"
    if args.all:
        summary += "  all"
    if diff_hash:
        summary += f"  diff={diff_hash}"
    say(summary, log=log)
    with (report / "summary.log").open("a") as f:
        f.write(summary + "\n")
    return rc


# --- nightly ---------------------------------------------------------------


class NightlyError(Exception):
    """The nightly checkout cannot be made or reset as asked."""


def _git_env() -> dict[str, str]:
    return {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }


# Each git call of the nightly's and the weekly's outer half (the fetch,
# the checkout, the submodules' update) has a deadline: a fetch that
# hangs on the network would otherwise hold the run to the service's 16 h
# TimeoutStartSec with nothing named. Past it the call's process group is
# killed, and the run fails at its checkout, filing its issue.
GIT_DEADLINE = 1800.0


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.Popen(
        ["git", "-C", str(cwd), *args],
        env=_git_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=GIT_DEADLINE)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
        raise NightlyError(
            f"git {' '.join(args)}: past its deadline of {GIT_DEADLINE:g} s, killed"
        ) from None
    proc = subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    if proc.returncode != 0:
        why = (proc.stderr.strip() or proc.stdout.strip()).splitlines()[-1:]
        raise NightlyError(f"git {' '.join(args)}: {why[0] if why else 'failed'}")
    return proc.stdout.strip()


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
    # Tier 4's `build` and `tier4` for the record (cargo_tier4's `stats`),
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
        rc = cargo_half(
            tag, jobs, log, fast=False, counts=counts, cases=cases, peaks=peaks
        )
    if rc == 0:
        rc = cargo_tier4(
            tag,
            cfg,
            preset,
            None,
            jobs,
            log,
            fast=False,
            counts=counts,
            cases=cases,
            skips=skips,
            peaks=peaks,
            stats=stats,
        )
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
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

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
            host=metrics.host_name(cfg["METRICS_HOST"]),
            started=started,
            finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            commit=_git(REPO_ROOT, "rev-parse", "HEAD"),
            backend=backend,
            preset=preset,
            gpu=gpu,
            toolchain=tools,
            cases=pytest_cases + cargo.cases + cross_cases,
            result="pass" if rc == 0 else "fail",
            peak_rss=peaks.rss(),
            peak_device=peaks.device(),
            build=cargo.stats.get("build"),
            tier4=cargo.stats.get("tier4"),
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


# A Rust function's name, as a case's libtest path ends with it.
RUST_FN = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)")


def tree_functions() -> set[str]:
    """Every function name the tracked Rust sources of this checkout define."""
    names: set[str] = set()
    for rel in _git(REPO_ROOT, "ls-files", "--", "*.rs").splitlines():
        try:
            names.update(RUST_FN.findall((REPO_ROOT / rel).read_text(errors="replace")))
        except OSError:
            continue
    return names


def slow_lines(record: dict, bar: float, worktree: Path | None = None) -> list[str]:
    """The slow-case check over `record` (metrics.over_bar, against this
    checkout's docs/testing.md): one line per gate-set cargo case over
    `bar` seconds that is not its family's representative, and that this
    checkout still defines: a case renamed or removed since the record is
    no case to move, and its successor is timed by the next night. With
    `worktree` (the metrics worktree), each line names the commits between
    which the case came (metrics.first_seen, over the nights of the
    record's host and preset), `came in <before>..<first>`, or `in the
    first night, <first>`; a history that cannot be read names none."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()
    defined = tree_functions()
    cases = [
        c
        for c in metrics.over_bar(record, text, bar)
        if c["name"].rsplit("::", 1)[-1] in defined
    ]
    seen: dict = {}
    if worktree is not None and cases:
        try:
            seen = metrics.first_seen(
                worktree,
                {c["name"] for c in cases},
                record.get("host"),
                record.get("preset"),
            )
        except (OSError, ValueError):
            seen = {}
    lines = []
    for c in cases:
        line = f"{c['seconds']:8.2f}s  {c['name']}"
        if c["name"] in seen:
            first, before = seen[c["name"]]
            line += (
                f"  (came in {before[:12]}..{first[:12]})"
                if before
                else f"  (in the first night, {first[:12]})"
            )
        lines.append(line)
    return lines


def budget_lines(record: dict) -> tuple[int, list[str]]:
    """The binary budget's check over `record` (metrics.over_budget, against
    this checkout's docs/testing.md and the functions it defines): how many
    binaries' gate-set cases sum over their own budget (binary_budget), and
    the lines naming each with its sum and its budget, then its slowest
    cases."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()
    over = metrics.over_budget(record, text, defined=tree_functions())
    lines = []
    for b in over:
        lines.append(f"{b['seconds']:8.2f}s over {b['budget']:g} s  {b['binary']}")
        lines += [f"  {c['seconds']:8.2f}s  {c['name']}" for c in b["cases"]]
    return len(over), lines


def budget_report(record: dict, tag: str, log: Path | None = None) -> int:
    """The binary budget's check, printed; how many binaries it names."""
    count, lines = budget_lines(record)
    metrics = load_metrics()
    say(
        f"{tag}: binary budget: {count} test binary(ies) whose gate-set cases"
        f" sum over their budget ({metrics.BINARY_BUDGET:g} s,"
        f" {metrics.METHOD_BINARY_BUDGET:g} s a method crate's)",
        log=log,
    )
    for line in lines:
        say(f"{tag}:   {line}", log=log)
    return count


def slow_report(record: dict, tag: str, log: Path, worktree: Path | None = None) -> int:
    """The night's slow-case check, printed: the cases over the bar, each
    with the commits it came between when `worktree` is given (slow_lines),
    and the binaries over their budget; how many it names, each of which
    fails the night (docs/testing.md, "Slow cases")."""
    lines = slow_lines(record, load_metrics().SLOW_BAR, worktree)
    say(
        f"{tag}: slow cases: {len(lines)} gate-set case(s) over"
        f" {load_metrics().SLOW_BAR} s not their family's representative",
        log=log,
    )
    for line in lines:
        say(f"{tag}:   {line}", log=log)
    return len(lines) + budget_report(record, tag, log)


def cmd_slow_cases(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """The slow-case check over this host's latest nightly record of
    --preset (default: default, the CUDA leg's): every
    gate-set cargo case over the bar that is not its family's
    representative, and every test binary whose gate-set cases sum over
    its budget (docs/testing.md, "Slow cases"). Exit 1 when it names
    any, 2 when no record of this host carries case times."""
    tag = "slow-cases"
    metrics = load_metrics()
    root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
    host = metrics.host_name(cfg["METRICS_HOST"])
    preset = args.preset or "default"
    record = metrics.latest_record(root / cfg["METRICS_WORKTREE"], host, preset)
    if record is None or record.get("schema", 1) < 2:
        say(
            f"{tag}: no {preset} nightly record of host {host!r} carries case times"
            f" (schema 2) in {root / cfg['METRICS_WORKTREE']}",
            err=True,
        )
        return 2
    bar = args.bar if args.bar is not None else metrics.SLOW_BAR
    lines = slow_lines(record, bar)
    say(
        f"{tag}: the {record['started']} night of {record['commit'][:12]}"
        f" ({record['preset']}, {host}): {len(lines)} gate-set case(s) over"
        f" {bar} s not their family's representative"
    )
    for line in lines:
        say(f"{tag}:   {line}")
    over = budget_report(record, tag)
    return 1 if lines or over else 0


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
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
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
            finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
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


def pages_dispatch(tag: str, log: Path) -> None:
    """docs.yml dispatched on main (`gh workflow run`), so the Pages site
    serves what the night just pushed to the badges branch. A trigger that
    fails is a line, and the night goes on."""
    ni = load_nightly_issue()
    dispatch = ["workflow", "run", "docs.yml", "--ref", "main"]
    try:
        ni.gh_runner(REPO_ROOT)(dispatch, None)
        say(f"{tag}: Pages -> docs.yml dispatched", log=log)
    except (ni.IssueError, OSError) as e:
        say(f"{tag}: Pages not triggered: {e}", err=True, log=log)


def timing_selections() -> dict[str, list[str]]:
    """Each workspace member that links to the crates tier 4 runs when a
    file of it changes (affected_crates, less the link-free ones): the
    selections the timing page sets against the push gate's budget."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1"))
    free = set(link_free_crates())
    return {
        name: sorted(affected_crates([f"{d}Cargo.toml"], meta) - free)
        for d, name in members_dirs().items()
        if name not in free
    }


def timing_render(cfg: dict[str, str], out: Path, tag: str, log: Path | None) -> dict:
    """The timing page (metrics.py's timing_pages) from this host's records
    on `metrics`, written into `out`; its pages. The selections are left
    out, with a line, where cargo cannot give them, and a pair's commits
    where git cannot (a rev the checkout lacks)."""
    metrics = load_metrics()
    root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
    host = metrics.host_name(cfg["METRICS_HOST"])
    records = metrics.timing_records(root / cfg["METRICS_WORKTREE"], host)
    try:
        selections = timing_selections()
    except (CargoError, ValueError, KeyError, OSError) as e:
        say(f"{tag}: timing: no selections: {e}", err=True, log=log)
        selections = None

    def commits(old: str, new: str) -> list[str] | None:
        try:
            text = _git(REPO_ROOT, "log", "--format=%H %s", f"{old}..{new}")
        except NightlyError:
            return None
        return text.splitlines()

    try:
        origin = _git(REPO_ROOT, "remote", "get-url", "origin")
        m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", origin)
        url = f"https://github.com/{m.group(1)}" if m else None
    except NightlyError:
        url = None
    pages = metrics.timing_pages(
        records,
        (REPO_ROOT / "docs" / "testing.md").read_text(),
        host,
        selections,
        commits,
        url,
    )
    for rel, text in pages.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(text)
    say(
        f"{tag}: timing: {len(records)} record(s) of {host!r}, {len(pages)} page(s)"
        f" -> {out}",
        log=log,
    )
    return pages


def nightly_timing(tag: str, cfg: dict[str, str], log: Path) -> None:
    """The night's last step: the timing page rendered beside the log
    (`<log>.timing/`), pushed to the badges branch under `timing/` beside
    the coverage report (metrics.py's publish_pages), and docs.yml
    dispatched. A report, so a render, a push or a trigger that fails is a
    line, and the night goes on."""
    metrics = load_metrics()
    try:
        pages = timing_render(cfg, log.with_suffix(".timing"), tag, log)
        files = {f"{metrics.TIMING_DIR}/{p}": t for p, t in pages.items()}
        keep = (metrics.BADGE_FILE, metrics.COVERAGE_DIR)
        sha = metrics.publish_pages(
            files, keep, f"badges: timing at {tree_rev()[0]}", REPO_ROOT
        )
        say(f"{tag}: timing: page -> {metrics.BADGE_BRANCH} @ {sha[:12]}", log=log)
    # Any exception: a report that cannot be made, a record it misreads
    # among them, must never cost the night its summary.
    except Exception as e:  # noqa: BLE001 -- a page must never break the night
        say(f"{tag}: timing: not published: {e!r}", err=True, log=log)
        return
    pages_dispatch(f"{tag}: timing", log)


def cmd_timing(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """`test.py timing` by hand: the timing page from this host's records,
    written into <report>/timing/. Publishes nothing: the nightly's is the
    page on the site."""
    report = report_dir_of(args.report or cfg["SLOW_TIER_REPORTS"])
    timing_render(cfg, report / "timing", "timing", None)
    return 0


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


# --- weekly ----------------------------------------------------------------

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
    # [passed, failed, ignored] of the wrapped run.
    counts: list[int]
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


def host_triple() -> str:
    """rustc's host target triple, which names cargo's runner variable."""
    out = subprocess.run(
        ["rustc", "-vV"], capture_output=True, text=True, check=True
    ).stdout
    return next(
        line.split(":", 1)[1].strip()
        for line in out.splitlines()
        if line.startswith("host:")
    )


def runner_var(triple: str) -> str:
    """CARGO_TARGET_<TRIPLE>_RUNNER, the variable that names the runner cargo
    runs each test binary under for `triple`."""
    return "CARGO_TARGET_" + re.sub(r"[^A-Z0-9]", "_", triple.upper()) + "_RUNNER"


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
    fail = WeeklyLeg(1, [0, 0, 0], [], [], [])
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
    for build_cmd in (
        [*planted, "--no-run"],
        cargo_cmd("test", *jflag, *selected, *targets, "--no-run"),
    ):
        if rc := run_logged(build_cmd, env, log):
            say(f"{tag}: memcheck: FAILED to build: {' '.join(build_cmd)}", err=True)
            return fail._replace(rc=rc)
    with Card("cuda", cfg):
        count, seen = device_probe(build)
        say(f"{tag}:   {seen}", log=log)
        if not count:
            say(f"{tag}: memcheck: no device, so nothing to check", err=True)
            return fail
        rc, lines = run_captured(planted, wrapped, log)
        if why := planted_verdict(rc, lines):
            say(f"{tag}: memcheck self-check FAILED: {why}", err=True, log=log)
            return fail
        say(f"{tag}:   self-check: the planted write failed the run, as it must")
        start = time.monotonic()
        rc, lines = run_captured(cmd, wrapped, log)
        doc_rc, doc_lines = run_captured(docs, wrapped | DOCTEST_BIN, log)
        rc = rc or doc_rc
        lines += doc_lines
    rows, counts = cargo_counts(lines)
    for row in rows:
        say(f"{tag}:   {row}", log=log)
    say(f"{tag}:   {slow_line(True)}", log=log)
    errors, lost = memcheck_findings(lines)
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
            return WeeklyLeg(lrc, counts, errors, unwrapped, lost)
        unwrapped += cargo_listed(listed, why)
    say(
        f"{tag}:   memcheck: {counts[0]} passed, {counts[1]} failed,"
        f" {counts[2]} ignored, {len(errors)} binary(ies) with errors,"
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
    if rc:
        say(f"{tag}: memcheck FAILED: cargo test exited {rc}", err=True)
    # A launch the sanitizer did not track is a case it did not check:
    # the leg fails on it whatever cargo's exit says.
    return WeeklyLeg(rc or (1 if lost else 0), counts, errors, unwrapped, lost)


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
    # [passed, failed, ignored] of the sanitized run.
    counts: list[int]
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
    fail = AsanLeg(1, [0, 0, 0], [], [])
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
    for build_cmd in (
        [*c, "--no-run"] for c in [*planted.values(), cmd[: cmd.index("--")]]
    ):
        if rc := run_logged(build_cmd, env, log):
            say(f"{tag}: asan: FAILED to build: {' '.join(build_cmd)}", err=True)
            return fail._replace(rc=rc)
    with Card("cuda", cfg):
        count, seen = asan_device_probe()
        say(f"{tag}:   {seen}", log=log)
        if not count:
            say(f"{tag}: asan: no device, so nothing to check", err=True)
            return fail
        for test, planted_cmd in planted.items():
            rc, lines = run_captured(planted_cmd, env, log)
            if why := asan_planted_verdict(test, rc, lines):
                say(f"{tag}: asan self-check FAILED: {why}", err=True, log=log)
                return fail
        say(f"{tag}:   self-check: the planted overflow and leak failed, as they must")
        start = time.monotonic()
        rc, lines = run_captured(cmd, env, log)
    rows, counts = cargo_counts(lines)
    for row in rows:
        say(f"{tag}:   {row}", log=log)
    say(f"{tag}:   {slow_line(True)}", log=log)
    findings = asan_findings(lines)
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
    listing_cmd = asan_cmd(nightly, triple, *jflag)
    for sel, args, why in listings:
        lrc, listed = cargo_listing(sel, args, env, log, listing_cmd)
        if lrc != 0:
            say(f"{tag}: asan: FAILED to list the cases it did not run", err=True)
            return AsanLeg(lrc, counts, findings, unrun)
        unrun += cargo_listed(listed, why)
    say(
        f"{tag}:   asan: {counts[0]} passed, {counts[1]} failed,"
        f" {counts[2]} ignored, {len(findings)} finding(s)"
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
    if rc:
        say(f"{tag}: asan FAILED: cargo test exited {rc}", err=True)
    return AsanLeg(rc, counts, findings, unrun)


# The weekly's property leg (docs/testing.md, "Fuzzing"): every property
# test file at the large case count, from the runner's fixed seed
# (core/host/tests/common/property.rs). Debug, as the gates build them:
# each file is cfg(debug_assertions), its contracts the oracle.
PROPERTY_CASES = "100000"
# Each crate's property test targets: every file that includes the runner,
# which tests/pytest/test_weekly.py holds this to.
PROPERTY_TESTS: dict[str, list[str]] = {
    "fb-core": ["pack_properties", "primitives_properties"],
    "fb-core-gpu": ["budget_properties"],
}
TEST_FAILED = re.compile(r"^test (.+?) \.\.\. FAILED$")


class PropsLeg(NamedTuple):
    """What the property leg brings back for the summary line."""

    rc: int
    # [passed, failed, ignored] over every property file.
    counts: list[int]
    # One `<binary>: <case>` per property that failed.
    failed: list[str]


def props_env(backend: str) -> dict[str, str]:
    """The leg's environment: the target directory and library the
    memcheck leg built (fb-core-gpu links, though its properties need no
    device), and the large count."""
    return dict(
        fast_env(),
        CARGO_TARGET_DIR=str(REPO_ROOT / "target" / backend),
        FB_RUST_BUILD_DIR=str(REPO_ROOT / f"build-{backend}"),
        PROPTEST_CASES=PROPERTY_CASES,
    )


def cargo_failed(lines: list[str]) -> list[str]:
    """Every case cargo test reported FAILED, as `<binary>: <case>`."""
    failed = []
    name = "?"
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            name = cargo_binary(m)
        elif m := TEST_FAILED.match(line):
            failed.append(f"{name}: {m.group(1)}")
    return failed


def weekly_props(
    tag: str, cfg: dict[str, str], preset: str, jobs: str, log: Path
) -> PropsLeg:
    """The property leg: each PROPERTY_TESTS target in a debug build at
    PROPERTY_CASES cases a property, from the runner's fixed seed, so a
    failure's printed command reproduces it. No card: the ledger is dry
    and the buffers on the heap, though fb-core-gpu links the preset's
    library, built first. Each failing property is named."""
    backend = backend_of_preset(preset, cfg)
    if rc := build_library(tag, backend, jobs, log):
        return PropsLeg(rc, [0, 0, 0], [])
    env = props_env(backend)
    jflag = ["-j", jobs] if jobs else []
    say(f"{tag}: properties at PROPTEST_CASES={PROPERTY_CASES}", log=log)
    start = time.monotonic()
    rc = 0
    counts = [0, 0, 0]
    failed: list[str] = []
    for crate, tests in PROPERTY_TESTS.items():
        targets = [a for t in tests for a in ("--test", t)]
        cmd = cargo_cmd("test", *jflag, "--no-fail-fast", "-p", crate, *targets)
        crc, lines = run_captured(cmd, env, log)
        rows, got = cargo_counts(lines)
        for row in rows:
            say(f"{tag}:   {row}", log=log)
        counts = [a + b for a, b in zip(counts, got, strict=True)]
        failed += cargo_failed(lines)
        rc = rc or crc
    say(
        f"{tag}:   properties: {counts[0]} passed, {counts[1]} failed,"
        f" {counts[2]} ignored ({time.monotonic() - start:.0f}s)",
        log=log,
    )
    for f in failed:
        say(f"{tag}:   failed {f}", log=log)
    if rc:
        say(f"{tag}: properties FAILED: cargo test exited {rc}", err=True)
    return PropsLeg(rc, counts, failed)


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
    # [passed, failed, ignored] of the interpreted run.
    counts: list[int]
    # One `<binary>: <Miri's error line>` per binary Miri stopped.
    findings: list[str]
    # Every tier-3 case Miri did not run, as `<binary>: <case> -- why`.
    unrun: list[str]


def rust_nightly() -> str | None:
    """The pinned nightly toolchain Miri and ASan run on: FB_RUST_NIGHTLY,
    which the image sets, else the checkout's pin (as doctor.sh reads it)."""
    return os.environ.get("FB_RUST_NIGHTLY") or pinned_nightly()


def pinned_nightly() -> str | None:
    """docker/Dockerfile.base's ARG RUST_NIGHTLY: the one place the pinned
    nightly toolchain is written down, for the weekly's sanitizers and the
    format check alike."""
    try:
        text = (REPO_ROOT / "docker" / "Dockerfile.base").read_text()
    except OSError:
        return None
    m = re.search(r"^ARG RUST_NIGHTLY=(\S+)$", text, re.MULTILINE)
    return m.group(1) if m else None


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
    fail = MiriLeg(1, [0, 0, 0], [], [])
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
    say(f"{tag}:   {slow_line(True)}", log=log)
    findings = miri_findings(lines)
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
            return MiriLeg(lrc, counts, findings, unrun)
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
            return MiriLeg(lrc or drc, counts, findings, unrun)
        kept = [
            line
            for binary, line in cargo_lines_by_binary(listed)
            if not ((m := TEST_LISTED.match(line)) and (binary, m.group(1)) in reached)
        ]
        unrun += cargo_listed(kept, MIRI_LINKED_WHY)
        unrun += cargo_listed(docs, "doc-test: not interpreted by the Miri leg")
    say(
        f"{tag}:   miri: {counts[0]} passed, {counts[1]} failed,"
        f" {counts[2]} ignored, {len(findings)} finding(s)"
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
    if rc:
        say(f"{tag}: miri FAILED: cargo miri test exited {rc}", err=True)
    return MiriLeg(rc, counts, findings, unrun)


def load_mutants():
    """devtools/mutants.py, by path, as load_metrics."""
    spec = importlib.util.spec_from_file_location(
        "fbf_mutants", REPO_ROOT / "devtools" / "mutants.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MutantsLeg(NamedTuple):
    """What the mutant round brings back for the summary line."""

    rc: int
    # caught, missed, timeout, unviable over every crate recorded.
    counts: list[int]
    # One `<crate>: …` line per crate, its counts and kill rate.
    rows: list[str]
    # The metrics commit of the last record written, or None.
    sha: str | None


def weekly_mutants(tag: str, cfg: dict[str, str], log: Path) -> MutantsLeg:
    """The mutant round (docs/testing.md, "The mutant round"): cargo
    mutants over every link-free crate (link_free_crates, tier 3), one at a
    time, its output under `<log>.mutants/<crate>`, each crate's kill
    matrix read from it (devtools/mutants.py) and appended to `metrics`.
    Needs no card. A surviving mutant is a measurement, not a failure: the
    leg fails only when a crate's unmutated tree fails, cargo mutants cannot
    run, or a record cannot be written. A crate cargo mutants finds no
    mutant in is said so and writes no record. Past the leg's deadline the
    crate under way is recorded as far as it got (`partial`) and the crates
    after it are named as not run, none of them started."""
    fail = MutantsLeg(1, [0, 0, 0, 0], [], None)
    if shutil.which("cargo-mutants") is None:
        say(f"{tag}: cargo-mutants not found -- it lives in the container", err=True)
        return fail._replace(rc=2)
    try:
        crates = link_free_crates()
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: mutants: cannot list the link-free crates: {e}", err=True)
        return fail
    mutants = load_mutants()
    metrics = load_metrics()
    root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
    commit = _git(REPO_ROOT, "rev-parse", "HEAD")
    host = metrics.host_name(cfg["METRICS_HOST"])
    base = log.with_suffix(".mutants")
    say(f"{tag}: mutants over {len(crates)} crate(s): {' '.join(crates)}", log=log)
    rc = 0
    counts = [0, 0, 0, 0]
    rows: list[str] = []
    sha = None
    env = mutants.round_env()
    for i, crate in enumerate(crates):
        leg = _LEG
        if leg is not None and leg.over():
            rest = crates[i:]
            if leg.running is None:
                leg.running = f"nothing: {len(rest)} crate(s) of the round not started"
            say(
                f"{tag}: mutants: not run, the leg past {leg.past()}: {' '.join(rest)}",
                err=True,
                log=log,
            )
            rc = rc or DEADLINE_RC
            break
        start = time.monotonic()
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        # The round's command run here, not by mutants.run_crate, so it
        # is held to the leg's deadline (run_logged).
        (base / crate).mkdir(parents=True, exist_ok=True)
        crc = run_logged(mutants.round_command(crate, base / crate), env, log)
        if crc == 0 and mutants.no_mutants(base / crate):
            # Nothing to record: no outcomes.json is written.
            row = f"{crate}: no mutants (cargo mutants found none to test)"
            rows.append(row)
            say(f"{tag}:   mutants {row}", log=log)
            continue
        try:
            record = mutants.matrix(
                base / crate,
                commit=commit,
                host=host,
                started=started,
                finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            sha, _ = metrics.append_mutants(
                record, REPO_ROOT, root / cfg["METRICS_WORKTREE"]
            )
            mutants.prune(base / crate)
        except (mutants.MutantsError, metrics.MetricsError, OSError, ValueError) as e:
            say(f"{tag}: mutants: {crate}: FAILED to record: {e}", err=True, log=log)
            rc = rc or 1
            continue
        c = record["counts"]
        got = [c["caught"], c["missed"], c["timeout"], c["unviable"]]
        counts = [a + b for a, b in zip(counts, got, strict=True)]
        rate = mutants.kill_rate(record)
        row = (
            f"{crate}: {got[0]} caught, {got[1]} missed, {got[2]} timeout,"
            f" {got[3]} unviable, kill rate"
            f" {'-' if rate is None else f'{rate:.3f}'}, {record['result']}"
            f" ({time.monotonic() - start:.0f}s)"
        )
        rows.append(row)
        say(f"{tag}:   mutants {row}", log=log)
        # 0 all caught, 2 some missed, 3 some timed out: measurements. 4 is
        # an unmutated tree that failed, anything else cargo mutants'.
        if crc not in (0, 2, 3) or record["result"] != "complete":
            say(
                f"{tag}: mutants: {crate}: cargo mutants exited {crc},"
                f" {record['result']}",
                err=True,
                log=log,
            )
            rc = rc or 1
    return MutantsLeg(rc, counts, rows, sha)


# Each weekly leg's deadline: the seconds its commands may run, summed over
# the leg, its builds included; a wait on the card lock is no command and
# is not counted. About three times each leg's measured time ("The weekly
# run": memcheck 29 min, ASan 5, the properties 2, Miri 8 over the crates
# that hold unsafe, the mutant round 3 h 20), room for a cold build;
# together 13 h.
WEEKLY_DEADLINES: dict[str, float] = {
    "memcheck": 3 * 3600.0,
    "asan": 1.5 * 3600.0,
    "properties": 3600.0,
    "miri": 1800.0,
    "mutants": 7 * 3600.0,
}
# The week's own deadline: the wall seconds from the inner half's
# start by which its last command has ended, a wait on the card lock
# counted. The legs' deadlines bound their commands and not the wait
# (hours, when the nightly holds the card), so their sum does not bound
# the week; this does, an hour inside the service's 16 h TimeoutStartSec
# for the checkout before it and the summary line, the record and the
# issue after it. The backstop kills the week unread.
WEEK_DEADLINE = 15 * 3600.0


class LegCut(Exception):
    """A weekly leg's wait that the week's deadline ended (leg_wait)."""


class LegDeadline:
    """One weekly leg's deadline while it runs: `seconds` of its commands'
    own run time, `spent` so far, `until`, the week's end on
    time.monotonic()'s clock (None: no week's deadline), and `running`,
    what was running when a deadline cut it (None while none has). A plain
    class, as nightly_stale.py's Night."""

    def __init__(self, leg: str, seconds: float, until: float | None = None) -> None:
        self.leg = leg
        self.seconds = seconds
        self.until = until
        self.spent = 0.0
        self.running: str | None = None

    def week_left(self) -> float:
        return math.inf if self.until is None else self.until - time.monotonic()

    def left(self) -> float:
        return min(self.seconds - self.spent, self.week_left())

    def over(self) -> bool:
        """Cut already, or nothing left: no further command is started."""
        return self.running is not None or self.left() <= 0

    def past(self) -> str:
        """The deadline that has passed, as the lines name it: the leg's
        own where its seconds are spent, else the week's."""
        if self.spent >= self.seconds:
            return f"its deadline of {self.seconds:g} s"
        return f"the week's deadline of {WEEK_DEADLINE:g} s"


# The leg under way, which run_captured holds each command to; None outside
# the weekly's legs, where a command runs unbounded.
_LEG: LegDeadline | None = None


@contextmanager
def leg_deadline(leg: str, seconds: float | None = None, until: float | None = None):
    """The weekly leg `leg` under its deadline (WEEKLY_DEADLINES, or
    `seconds`) and the week's (`until`): every run_captured, run_logged,
    cargo_listing and build_library call inside is held to what is left of
    the nearer, and a wait on the card (leg_wait) to the week's."""
    global _LEG
    _LEG = LegDeadline(
        leg, WEEKLY_DEADLINES[leg] if seconds is None else seconds, until
    )
    try:
        yield _LEG
    finally:
        _LEG = None


def leg_wait(what: str) -> None:
    """Called from a wait that is no command (the card lock's): inside a
    weekly leg, past the week's deadline, the leg is cut, `what` named as
    what it was doing, and LegCut raised; anywhere else, nothing."""
    leg = _LEG
    if leg is None or leg.week_left() > 0:
        return
    leg.running = what
    say(f"weekly: {leg.leg}: past {leg.past()}, cut; still in {what}", err=True)
    raise LegCut(what)


# libtest's line before a block of cases: a binary's, or one of a merged
# doc-test binary's two.
LIBTEST_RUNNING = re.compile(r"^running \d+ tests?$")


def still_running(cmd: list[str], text: str) -> str:
    """What a command killed at its leg's deadline was running, from its
    output `text`: the test binary and the case whose `test <name> ... `
    line has no outcome yet (one test thread: libtest prints the name
    before it runs the case), else the binary alone, else, between
    binaries or in a build, the command and its last line. A binary whose
    result line came is current again at its next `running N tests` (a
    merged doc-test binary's standalone block)."""
    binary = case = done = None
    last = ""
    for line in text.splitlines():
        if line.strip():
            last = line.strip()
        if m := CARGO_RUNNING.match(line):
            binary, case, done = cargo_binary(m), None, None
        elif CARGO_RESULT.match(line):
            done, binary, case = binary or done, None, None
        elif done and LIBTEST_RUNNING.match(line):
            binary, done = done, None
        elif m := TEST_STARTED.match(line):
            rest = line[m.end() :].lstrip()
            ended = rest.startswith(("ok", "FAILED", "ignored"))
            case = None if ended else m.group(1)
        elif case and line.strip().split(" ", 1)[0] in ("ok", "FAILED", "ignored"):
            # Miri: a warning came between the name and its outcome.
            case = None
    if binary and case:
        return f"{binary}: {case}"
    if binary:
        return f"{binary} (no case named: more than one test thread)"
    said = shlex.join(cmd)
    said = said if len(said) <= 200 else said[:199] + "\u2026"
    return f"`{said}`, its last line: {last or '(none)'}"


def run_captured(
    cmd: list[str],
    env: dict[str, str] | None,
    log: Path,
    header: str | None = None,
) -> tuple[int, list[str]]:
    """`cmd`'s output to `log` as it comes, and back as lines; its status.
    Inside a weekly leg (leg_deadline) it is held to what is left of the
    leg's deadline, or of the week's where that is nearer: past it the
    command's process group (a session of its own) is killed, a line names
    what was still running (still_running),
    and the status is DEADLINE_RC; once the deadline has passed, a command
    is not started, and its status is DEADLINE_RC too."""
    leg = _LEG
    decode = codecs.getincrementaldecoder("utf-8")(errors="replace")
    text = ""
    closed = True
    with log.open("a") as f:
        f.write((header or f"--- {' '.join(cmd)} ---") + "\n")
        f.flush()
        if leg is not None and leg.over():
            f.write(f"--- not run: the {leg.leg} leg is past its deadline ---\n")
            return DEADLINE_RC, []
        start = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=leg is not None,
        )
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        until = None if leg is None else start + leg.left()
        while True:
            wait = 1.0 if until is None else min(1.0, until - time.monotonic())
            if wait <= 0:
                closed = False
                break
            if not select.select([fd], [], [], wait)[0]:
                # The command gone and its output read: a daemon it started
                # (sccache's server) may hold the pipe open, and is not waited
                # for, as a command writing to the log file is not.
                if proc.poll() is not None:
                    break
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            got = decode.decode(chunk)
            f.write(got)
            f.flush()
            text += got
        if not closed:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        proc.stdout.close()
        rc = proc.wait()
        text += decode.decode(b"", final=True)
        if leg is not None:
            leg.spent += time.monotonic() - start
    if not closed:
        assert leg is not None
        leg.running = still_running(cmd, text)
        say(
            f"weekly: {leg.leg}: past {leg.past()}, killed;"
            f" still running {leg.running}",
            err=True,
            log=log,
        )
        return DEADLINE_RC, text.splitlines()
    return rc, text.splitlines()


def run_logged(cmd: list[str], env: dict[str, str] | None, log: Path) -> int:
    """`cmd`'s output to `log` alone; its status (run_captured's, so held
    to a weekly leg's deadline the same way)."""
    return run_captured(cmd, env, log)[0]


def weekly_plan(args: argparse.Namespace, cfg: dict[str, str]) -> list[str]:
    """What `weekly --dry-run` prints: the week's legs, in weekly_run's
    order. Nothing is fetched or run."""
    preset = args.preset or "default"
    skips = ", ".join([*MEMCHECK_LEFT_OUT, *MEMCHECK_SKIPS]) or "nothing else"
    asan_skips = ", ".join([*ASAN_LEFT_OUT, *ASAN_SKIPS]) or "nothing else"
    return [
        f"{args.rev} checked out clean in {cfg['WEEKLY_WORKTREE']}, then its"
        " own test.py",
        f"preset={preset}  card={backend_of_preset(preset, cfg)}",
        "1. memcheck: the CMake project, then under the card lock the"
        f" self-check ({PLANTED_CRATE} --features {PLANTED_FEATURE} --test"
        f" {PLANTED_TEST}, which must fail), then every tier-4 crate's test"
        " binaries and doc-tests (RUSTDOC_DOCTEST_BIN_PATH=/proc/self/exe,"
        " a process each) under compute-sanitizer " + " ".join(MEMCHECK_FLAGS),
        f"   left out: {TIER5_PREFIX}*, {skips}; each listed",
        f"2. asan: the {ASAN_PRESET} CMake project, then cargo +{rust_nightly()}"
        f" test --target <host> with RUSTFLAGS={ASAN_RUSTFLAGS},"
        f" ASAN_OPTIONS={ASAN_OPTIONS}, LSan suppressions"
        f" {LSAN_SUPPRESSIONS.relative_to(REPO_ROOT)}; under the card lock the"
        f" self-checks ({ASAN_PLANTED_CRATE} --features {ASAN_PLANTED_FEATURE}"
        f" --test {' / '.join(ASAN_PLANTED)}, which must fail), then every"
        " tier-4 crate's test binaries",
        f"   left out: doc-tests, {TIER5_PREFIX}*, {asan_skips}; each listed",
        f"3. properties: cargo test, debug, no card, PROPTEST_CASES={PROPERTY_CASES}"
        " from the runner's fixed seed: "
        + "; ".join(
            f"{crate} --test {' --test '.join(tests)}"
            for crate, tests in PROPERTY_TESTS.items()
        ),
        f"4. miri: cargo +{rust_nightly()} miri test, no card, MIRIFLAGS="
        f"{MIRI_FLAGS} PROPTEST_CASES={MIRI_PROPTEST_CASES}: the self-check"
        f" ({MIRI_PLANTED_CRATE} --features {MIRI_PLANTED_FEATURE} --test"
        f" {MIRI_PLANTED_TEST}, which must fail), then the test binaries of"
        " every link-free crate with a root that does not forbid unsafe_code,"
        " then with FB_RUST_DOC_ONLY=1 "
        + "; ".join(
            f"{crate} " + ", ".join(" ".join(sel) for sel in sels)
            for crate, sels in MIRI_LINKED.items()
        ),
        "   left out: doc-tests, cfg_attr(miri, ignore) cases, each link-free"
        " crate whose every root forbids unsafe_code; each listed",
        "5. mutants: cargo mutants "
        + " ".join(load_mutants().ROUND_ARGS)
        + " over every link-free crate, no card; each crate's kill matrix"
        " appended to metrics (mutants/YYYY-MM.jsonl)",
        "each leg under its deadline, its commands' own seconds (a wait on"
        " the card lock not counted), past which what was running is killed"
        " and named: "
        + ", ".join(f"{leg} {s:g} s" for leg, s in WEEKLY_DEADLINES.items()),
        f"the week under its own, {WEEK_DEADLINE:g} s from its start, a wait on"
        " the card counted: past it the leg under way is cut and named, the"
        " legs after it are not started, and the summary line, the record and"
        " the issue are still written",
        "6. the week's issue",
    ]


def weekly_run(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """The inner half, in the weekly checkout: the memcheck leg, the ASan
    leg, the property leg, the Miri leg, the mutant round, then the
    issue."""
    tag = "weekly"
    preset = args.preset or "default"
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
    log = report / f"weekly-{stamp}-{rev}-{preset}.log"
    say(f"{tag}: {REPO_ROOT} @ {rev}  preset={preset} -> {log}")
    failed: list[str] = []
    killed: list[LegDeadline] = []
    week_end = time.monotonic() + WEEK_DEADLINE

    def under_deadline(name: str, none: NamedTuple, run: Callable[[], NamedTuple]):
        """One leg under its deadline (WEEKLY_DEADLINES) and the week's
        (WEEK_DEADLINE): a leg either cut fails with DEADLINE_RC, whatever
        the leg made of its last command, and what was running is named
        on the summary line and in the issue. A leg the week's deadline
        leaves no time is not started, and one cut in its wait for the
        card ran nothing: each brings back `none`, the leg with nothing
        run."""
        with leg_deadline(name, until=week_end) as deadline:
            if deadline.over():
                deadline.running = "nothing: the leg was not started"
                say(
                    f"{tag}: {name}: not run, the week past {deadline.past()}",
                    err=True,
                    log=log,
                )
                got = none
            else:
                try:
                    got = run()
                except LegCut as e:
                    say(f"{tag}: {name}: past {deadline.past()}, cut in {e}", log=log)
                    got = none
        if deadline.running is not None:
            killed.append(deadline)
            got = got._replace(rc=DEADLINE_RC)
            failed.append(
                f"{name} (rc={DEADLINE_RC}: past {deadline.past()},"
                f" still running {deadline.running})"
            )
        elif got.rc:
            failed.append(f"{name} (rc={got.rc})")
        return got

    leg = under_deadline(
        "memcheck",
        WeeklyLeg(1, [0, 0, 0], [], [], []),
        lambda: weekly_memcheck(tag, cfg, preset, jobs, log),
    )
    # The card in turn: each leg takes it and gives it back.
    asan = under_deadline(
        "asan",
        AsanLeg(1, [0, 0, 0], [], []),
        lambda: weekly_asan(tag, cfg, preset, jobs, log),
    )
    # The card is free again: the properties, Miri and the round need none.
    props = under_deadline(
        "properties",
        PropsLeg(1, [0, 0, 0], []),
        lambda: weekly_props(tag, cfg, preset, jobs, log),
    )
    miri = under_deadline(
        "miri", MiriLeg(1, [0, 0, 0], [], []), lambda: weekly_miri(tag, jobs, log)
    )
    mut = under_deadline(
        "mutants",
        MutantsLeg(1, [0, 0, 0, 0], [], None),
        lambda: weekly_mutants(tag, cfg, log),
    )
    rc = leg.rc or asan.rc or props.rc or miri.rc or mut.rc
    verdict = "PASS" if rc == 0 else f"FAIL(rc={rc})"
    summary = (
        f"test.py weekly {verdict}  rev={rev}  preset={preset}  mode=weekly"
        f"  stamp={stamp}{run_fields(args)}"
        f"  memcheck={'/'.join(map(str, leg.counts))}"
        f"  memcheck-errors={len(leg.errors)}  memcheck-lost={len(leg.lost)}"
        f"  unwrapped={len(leg.unwrapped)}"
        f"  asan={'/'.join(map(str, asan.counts))}"
        f"  asan-findings={len(asan.findings)}  asan-unrun={len(asan.unrun)}"
        f"  props={'/'.join(map(str, props.counts))}"
        f"  miri={'/'.join(map(str, miri.counts))}"
        f"  miri-findings={len(miri.findings)}  miri-unrun={len(miri.unrun)}"
        f"  mutants={'/'.join(map(str, mut.counts))}"
    )
    if killed:
        summary += f"  deadline={','.join(d.leg for d in killed)}"
    if mut.sha:
        summary += f"  metrics={mut.sha[:12]}"
    week = {
        "summary": summary,
        "commit": rev,
        "host": load_metrics().host_name(cfg["METRICS_HOST"]),
        "preset": preset,
        "metrics": mut.sha[:12] if mut.sha else None,
        "log": str(log),
    }

    def body() -> str:
        ni = load_nightly_issue()
        text = log.read_text(errors="replace") if log.is_file() else ""
        cases = [
            {"name": e, "binary": "memcheck", "status": "fail"}
            for e in [*leg.errors, *leg.lost]
        ]
        cases += [
            {"name": f, "binary": "asan", "status": "fail"} for f in asan.findings
        ]
        cases += [
            {"name": f, "binary": "properties", "status": "fail"} for f in props.failed
        ]
        cases += [
            {"name": f, "binary": "miri", "status": "fail"} for f in miri.findings
        ]
        cases += [
            {
                "name": f"still running at its deadline: {d.running}",
                "binary": d.leg,
                "status": "fail",
            }
            for d in killed
        ]
        return gate_body(tag, ni.failure_body(week, failed, cases, ni.excerpt(text)))

    field = file_issue(args.issue_title, rc == 0, week, body, log, tag)
    if field == "issue=FAILED" and rc == 0:
        rc = 1
        summary = summary.replace(" PASS ", f" FAIL(rc={rc}) ", 1)
    if field:
        summary += f"  {field}"
    say(summary, log=log)
    with (report / "summary.log").open("a") as f:
        f.write(summary + "\n")
    return rc


# --- coverage --------------------------------------------------------------

# The coverage run (docs/testing.md, "Coverage"): line coverage from
# cargo-llvm-cov, merged over tiers 1 to 3 and tier 4, per crate. Its
# exclusions are one list, each with its reason.
COVERAGE_EXCLUDE = REPO_ROOT / "devtools" / "coverage_exclude.toml"
# The test command before its crates, run under coverage_env's environment
# (no report per run: the two runs' profiles are merged by one `report`),
# every test binary run to its end, so one failing case does not leave the
# rest of the crates unmeasured.
COVERAGE_TEST = ("test", "--locked", "--no-fail-fast")
# LLVM's continuous mode: `%c` in LLVM_PROFILE_FILE has each process map
# its counters onto its profile as it runs, so a child that ends in
# abort() (a death test's) leaves the lines it reached, where the default
# writes the profile only at a clean exit. On Linux it needs the counters
# relocated at run time, a flag of the instrumented crates' own.
CONTINUOUS_PROFILE = "%c"
CONTINUOUS_RUSTFLAGS = "-Cllvm-args=-runtime-counter-relocation"
# cargo-llvm-cov's wrapper's flags for the instrumented crates, the unit
# separator between them.
LLVM_COV_RUSTFLAGS = "__CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS"
SHOW_ENV_LINE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
LCOV_FILE = re.compile(r"^SF:(.*)$")
LCOV_LINES = re.compile(r"^L([FH]):(\d+)$")


def coverage_target(backend: str) -> Path:
    """The instrumented builds' own target directory, so an instrumented
    artifact never lands in the gates' (target/link-free, target/<backend>)
    and no gate rebuilds after a coverage run."""
    return REPO_ROOT / "target" / f"coverage-{backend}"


def coverage_env(lines: list[str]) -> dict[str, str]:
    """`cargo llvm-cov show-env`'s output (`lines`; any line not `NAME=value`,
    its `info:` notes, ignored) as the environment it names, set for LLVM's
    continuous mode: `%c` before LLVM_PROFILE_FILE's `.profraw`, and
    CONTINUOUS_RUSTFLAGS after the wrapper's flags (LLVM_COV_RUSTFLAGS), so
    the workspace's crates alone are built with it. cargo-llvm-cov 0.9.2
    has no flag for either. Raises ValueError when the output names no
    profile ending `.profraw` or no wrapper flags."""
    env: dict[str, str] = {}
    for line in lines:
        if SHOW_ENV_LINE.match(line):
            name, _, value = shlex.split(line)[0].partition("=")
            env[name] = value
    profile = env.get("LLVM_PROFILE_FILE", "")
    if not profile.endswith(".profraw") or LLVM_COV_RUSTFLAGS not in env:
        raise ValueError(
            "cargo llvm-cov show-env named no LLVM_PROFILE_FILE ending .profraw"
            f" and {LLVM_COV_RUSTFLAGS}: {env}"
        )
    env["LLVM_PROFILE_FILE"] = profile.removesuffix(".profraw") + (
        f"{CONTINUOUS_PROFILE}.profraw"
    )
    env[LLVM_COV_RUSTFLAGS] += f"\x1f{CONTINUOUS_RUSTFLAGS}"
    return env


def coverage_excludes(
    path: Path = COVERAGE_EXCLUDE, kind: str = "exclude"
) -> list[dict[str, str]]:
    """The exclusions file's entries of `kind`, the files' (`exclude`) or
    the lines' (`exclude_line`), each a `pattern` and its `reason`. Raises
    ValueError on an entry without either, a pattern Python cannot
    compile, or a file with no files' list or with anything but the two."""
    try:
        doc = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"{path}: {e}") from e
    if not doc.get("exclude") or not set(doc) <= {"exclude", "exclude_line"}:
        raise ValueError(
            f"{path}: one [[exclude]] list and one [[exclude_line]] list,"
            " and nothing else"
        )
    for e in [*doc["exclude"], *doc.get("exclude_line", [])]:
        if set(e) != {"pattern", "reason"} or not all(
            isinstance(v, str) and v.strip() for v in e.values()
        ):
            raise ValueError(f"{path}: {e!r} is not a pattern with its reason")
        try:
            re.compile(e["pattern"])
        except re.error as err:
            raise ValueError(f"{path}: {e['pattern']!r}: {err}") from err
    return doc.get(kind, [])


def coverage_regex(root: Path, patterns: list[str]) -> str:
    """The exclusions as one --ignore-filename-regex: llvm-cov matches a
    file's absolute path, so each repo-relative pattern is anchored at
    `root`. The root is escaped by hand, character by character, as POSIX
    extended syntax reads it (Python's re.escape writes escapes ERE leaves
    undefined)."""
    special = set(".[]()*+?{}|^$\\")
    anchored = "".join(f"\\{c}" if c in special else c for c in str(root))
    return f"^{anchored}/({'|'.join(patterns)})"


def lcov_filter(
    text: str, patterns: list[str], read: Callable[[str], str] | None = None
) -> tuple[str, dict[str, int]]:
    """An LCOV report rewritten with the lines' exclusions (`patterns`,
    each matched against a source line's whole text, stripped) left out:
    each file's DA line for a line one matches dropped, and its LF and LH
    counted from the DA lines left (lines found, and found with a count
    above zero), so the report and the table read from it agree. llvm-cov's
    own LF and LH are its per-function summary's, which can count a line
    in more than one function, or a generic one's by one instantiation; a
    DA line is the line once, its count merged over every instantiation.
    Also each file's number of lines dropped. A file `read` (its path to
    its text; the file on disk by default) cannot give is counted whole."""
    leave = re.compile("|".join(f"(?:{p})" for p in patterns)) if patterns else None
    out: list[str] = []
    dropped: dict[str, int] = {}
    source: list[str] = []
    name = None
    found = hit = 0
    for line in text.splitlines():
        if m := LCOV_FILE.match(line):
            name, found, hit = m.group(1), 0, 0
            try:
                source = (read or (lambda p: Path(p).read_text()))(name).splitlines()
            except (OSError, UnicodeDecodeError):
                source = []
            dropped[name] = 0
        elif name is not None and line.startswith("DA:"):
            number, count = (int(f) for f in line[3:].split(",")[:2])
            code = source[number - 1].strip() if number <= len(source) else None
            if leave is not None and code is not None and leave.fullmatch(code):
                dropped[name] += 1
                continue
            found += 1
            hit += count > 0
        elif name is not None and LCOV_LINES.match(line):
            continue
        elif line == "end_of_record" and name is not None:
            out += [f"LF:{found}", f"LH:{hit}"]
            name = None
        out.append(line)
    return "\n".join(out) + "\n", dropped


def lcov_files(text: str) -> dict[str, tuple[int, int]]:
    """An LCOV report's (lines found, lines hit) per source file."""
    files: dict[str, tuple[int, int]] = {}
    name = None
    found = hit = 0
    for line in text.splitlines():
        if m := LCOV_FILE.match(line):
            name, found, hit = m.group(1), 0, 0
        elif (m := LCOV_LINES.match(line)) and name is not None:
            if m.group(1) == "F":
                found = int(m.group(2))
            else:
                hit = int(m.group(2))
        elif line == "end_of_record" and name is not None:
            old = files.get(name, (0, 0))
            files[name] = (old[0] + found, old[1] + hit)
            name = None
    return files


def coverage_table(
    files: dict[str, tuple[int, int]],
    root: Path,
    members: dict[str, str],
    patterns: list[str],
) -> tuple[dict[str, dict[str, int]], list[str]]:
    """The per-crate table: each member (`members`, its directory relative
    to `root` with a trailing slash, to its name) with the lines found and
    hit in the files it holds, the exclusions (`patterns`, from the path's
    start) left out. Every member is a row, a crate no test binary compiled
    with none. Also, sorted, every file no member holds that the exclusions
    do not cover, which the table cannot place."""
    leave = re.compile("|".join(f"(?:{p})" for p in patterns)) if patterns else None
    crates = {name: {"count": 0, "covered": 0} for name in sorted(members.values())}
    stray = []
    for path, (found, hit) in sorted(files.items()):
        try:
            rel = Path(path).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            stray.append(path)
            continue
        if leave is not None and leave.match(rel):
            continue
        owner = max((d for d in members if rel.startswith(d)), key=len, default=None)
        if owner is None:
            stray.append(rel)
            continue
        row = crates[members[owner]]
        row["count"] += found
        row["covered"] += hit
    return crates, stray


def percent(row: dict[str, int]) -> str:
    """A row's line coverage, one decimal; `-` with no line to cover."""
    return f"{100.0 * row['covered'] / row['count']:.1f}%" if row["count"] else "-"


def coverage_rows(crates: dict[str, dict[str, int]]) -> list[str]:
    """The table as printed: a row per crate, then the total."""
    total = {k: sum(c[k] for c in crates.values()) for k in ("count", "covered")}
    width = max([len(n) for n in crates] + [len("total")])
    rows = [
        f"{name:<{width}}  {row['covered']:>7}/{row['count']:<7} {percent(row):>6}"
        for name, row in crates.items()
    ]
    rows.append(
        f"{'total':<{width}}  {total['covered']:>7}/{total['count']:<7}"
        f" {percent(total):>6}"
    )
    return rows


def members_dirs() -> dict[str, str]:
    """Each workspace member's directory, repo-relative with a trailing
    slash, to its package name, from `cargo metadata`."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1", "--no-deps"))
    root = Path(meta["workspace_root"])
    ids = set(meta["workspace_members"])
    return {
        f"{Path(p['manifest_path']).parent.relative_to(root).as_posix()}/": p["name"]
        for p in meta["packages"]
        if p["id"] in ids
    }


def tool_version(cmd: list[str]) -> str | None:
    """A tool's `--version` line, or None."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() or None if proc.returncode == 0 else None


class CoverageRun(NamedTuple):
    """What a coverage run brings back for the summary and the record."""

    # 0; 1 when a test failed or no report was written; 2 when it could
    # not run at all.
    rc: int
    # The crates tier 4 ran over.
    tier4: list[str]
    # Per crate, {count, covered}; empty when no report was written.
    crates: dict[str, dict[str, int]]
    # Every case that did not run, either tier, with its reason.
    skipped: list[str]
    # The merged report, or None.
    report: Path | None


def coverage_run(
    tag: str,
    cfg: dict[str, str],
    preset: str,
    only: list[str] | None,
    jobs: str,
    log: Path,
) -> CoverageRun:
    """The coverage run (docs/testing.md, "Coverage"): tiers 1 to 3 (the
    link-free crates) and then tier 4 (every crate that links, on
    `preset`'s card under its lock), or of `only`'s crates those in each
    tier (a tier none is in does not run), the gates' commands
    instrumented under `cargo llvm-cov show-env`'s environment set for
    continuous mode (coverage_env), so a child that aborts still counts,
    in debug, without FREE_BREAKFAST_FAST_TESTS (full_env), so the slow
    cases run as the nightly's cargo half runs them, built in
    coverage_target; the two runs' profiles merged
    by one `cargo llvm-cov report` into one LCOV report beside `log`
    (`<log>.coverage/llvm-cov.lcov`), the exclusions file's files left
    out, and that report rewritten with its lines left out too
    (lcov_filter, `<log>.coverage/coverage.lcov`, which the table reads);
    then the per-crate table, the lines left out per crate, and every case
    that did not run, with its reason, printed. A failing test still yields
    the report, and fails the run."""
    fail = CoverageRun(2, [], {}, [], None)
    backend = backend_of_preset(preset, cfg)
    if shutil.which("cargo-llvm-cov") is None:
        say(f"{tag}: cargo-llvm-cov not found -- it lives in the container", err=True)
        return fail
    try:
        excludes = coverage_excludes()
        line_excludes = coverage_excludes(kind="exclude_line")
        free = link_free_crates()
        members = members_dirs()
        linking = sorted(set(members.values()) - set(free))
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: coverage: {e}", err=True)
        return fail
    if only:
        if unknown := sorted(set(only) - set(members.values())):
            say(f"{tag}: coverage: no workspace member is named {unknown}", err=True)
            return fail
        free = sorted(set(free) & set(only))
        linking = sorted(set(linking) & set(only))
    if linking and (why := toolchain_unavailable()):
        say(f"{tag}: {why} -- tier 4 cannot be built", err=True)
        return fail
    patterns = [e["pattern"] for e in excludes]
    line_patterns = [e["pattern"] for e in line_excludes]
    build = REPO_ROOT / f"build-{backend}"
    # Every case, the slow ones included (docs/testing.md, "Coverage"):
    # the push-budget trims put device cases behind fast_tests(), and a
    # line only they reach is still tested, by the nightly.
    env = dict(
        full_env(),
        CARGO_TARGET_DIR=str(coverage_target(backend)),
        FB_RUST_BUILD_DIR=str(build),
    )
    jflag = ["-j", jobs] if jobs else []
    out = log.with_suffix(".coverage")
    out.mkdir(parents=True, exist_ok=True)
    say(
        f"{tag}: coverage on the {backend} card: tiers 1 to 3 over"
        f" {len(free)} crate(s), tier 4 over {len(linking)}, in"
        f" {coverage_target(backend)}, log -> {log}"
    )
    if only:
        say(f"{tag}:   tiers 1 to 3: {' '.join(free) or 'not run'}", log=log)
    say(f"{tag}:   tier 4: {' '.join(linking) or 'not run'}", log=log)
    say(f"{tag}:   {slow_line(False)}", log=log)
    rc, lines = run_captured(["cargo", "llvm-cov", "show-env"], env, log)
    try:
        if rc:
            raise ValueError(f"cargo llvm-cov show-env exited {rc}")
        env |= coverage_env(lines)
    except ValueError as e:
        say(f"{tag}: coverage: {e}", err=True, log=log)
        return fail
    say(
        f"{tag}:   continuous mode: LLVM_PROFILE_FILE={env['LLVM_PROFILE_FILE']},"
        f" {CONTINUOUS_RUSTFLAGS}",
        log=log,
    )
    # The last run's profiles go, and the workspace's instrumented
    # artifacts with them; the dependencies' stay built.
    rc, _ = run_captured(["cargo", "llvm-cov", "clean", "--workspace"], env, log)
    if rc:
        say(f"{tag}: coverage: cargo llvm-cov clean exited {rc}", err=True, log=log)
        return fail._replace(rc=1)
    if linking and build_library(tag, backend, jobs, log):
        return fail._replace(rc=1)
    test = ["cargo", *COVERAGE_TEST, *jflag]
    rc13, skipped = 0, []
    if free:
        start = time.monotonic()
        rc13, lines = run_captured(
            [*test, *(a for c in free for a in ("-p", c))], env, log
        )
        rows, totals = cargo_counts(lines)
        for row in rows:
            say(f"{tag}:   {row}", log=log)
        say(
            f"{tag}:   tiers 1 to 3: {totals[0]} passed, {totals[1]} failed,"
            f" {totals[2]} ignored ({time.monotonic() - start:.0f}s)",
            log=log,
        )
        skipped = [f"tiers 1-3 {s}" for s in cargo_skips(lines)]
    run = Tier4Run(0, [], [], "tier 4 not run", 0, 0.0)
    if linking:
        selected = [a for c in linking for a in ("-p", c)]
        run = tier4_tests(
            tag, cfg, backend, [*test, *selected], [*test, *selected], env, log
        )
        rows, totals = cargo_counts(run.lines)
        for row in rows:
            say(f"{tag}:   {row}", log=log)
        say(
            f"{tag}:   tier 4: {totals[0]} passed, {totals[1]} failed,"
            f" {totals[2]} ignored ({run.seconds:.0f}s)",
            log=log,
        )
        skipped += [f"tier 4 {s}" for s in run.ignored]
    say(
        f"{tag}: coverage skipped {len(skipped)} case(s) ({run.seen}):"
        if skipped
        else f"{tag}: coverage skipped: none",
        log=log,
    )
    for s in skipped:
        say(f"{tag}:   skipped {s}", log=log)
    rc = 1 if (rc13 or run.rc or run.listed) else 0
    if rc:
        say(
            f"{tag}: coverage: a test run failed (tiers 1-3 exited {rc13},"
            f" tier 4 {run.rc}); the report is still written",
            err=True,
            log=log,
        )
    raw = out / "llvm-cov.lcov"
    report = [
        *("cargo", "llvm-cov", "report", "--lcov", "--output-path", str(raw)),
        *("--ignore-filename-regex", coverage_regex(REPO_ROOT, patterns)),
    ]
    rrc, _ = run_captured(report, env, log)
    if rrc or not raw.is_file():
        say(f"{tag}: coverage: cargo llvm-cov report exited {rrc}", err=True, log=log)
        return CoverageRun(1, linking, {}, skipped, None)
    text, dropped = lcov_filter(raw.read_text(), line_patterns)
    lcov = out / "coverage.lcov"
    lcov.write_text(text)
    crates, stray = coverage_table(lcov_files(text), REPO_ROOT, members, patterns)
    for path in stray:
        say(f"{tag}: coverage: {path} is in no member, and not excluded", log=log)
    left, _ = coverage_table(
        {p: (n, 0) for p, n in dropped.items()}, REPO_ROOT, members, patterns
    )
    say(
        f"{tag}: coverage: lines the line exclusions left out:"
        f" {sum(r['count'] for r in left.values())}"
        + "".join(f", {c} {r['count']}" for c, r in left.items() if r["count"]),
        log=log,
    )
    say(f"{tag}: line coverage, merged over tiers 1 to 4 -> {lcov}", log=log)
    table = coverage_rows(crates)
    for row in table:
        say(f"{tag}:   {row}", log=log)
    (out / "table.txt").write_text("\n".join(table) + "\n")
    return CoverageRun(rc, linking, crates, skipped, lcov)


def coverage_record(
    run: CoverageRun,
    *,
    cfg: dict[str, str],
    backend: str,
    preset: str,
    started: str,
    finished: str,
) -> dict:
    """The run's `coverage` record (metrics.py's COVERAGE_FIELDS)."""
    metrics = load_metrics()
    return {
        "schema": metrics.COVERAGE_SCHEMA,
        "kind": "coverage",
        "started": started,
        "finished": finished,
        "host": metrics.host_name(cfg["METRICS_HOST"]),
        "commit": _git(REPO_ROOT, "rev-parse", "HEAD"),
        "backend": backend,
        "preset": preset,
        "toolchain": {
            "rustc": tool_version(["rustc", "--version"]),
            "cargo-llvm-cov": tool_version(["cargo", "llvm-cov", "--version"]),
        },
        "tier4": run.tier4,
        "excluded": [e["pattern"] for e in coverage_excludes()],
        "excluded_lines": [
            e["pattern"] for e in coverage_excludes(kind="exclude_line")
        ],
        "lines": {
            k: sum(c[k] for c in run.crates.values()) for k in ("count", "covered")
        },
        "crates": run.crates,
        "skipped": run.skipped,
        "result": "pass" if run.rc == 0 else "fail",
    }


def coverage_summary(run: CoverageRun) -> str:
    """The run's summary-line field, `coverage=NN.N%` over every crate, or
    `coverage=none` with no report."""
    if not run.crates:
        return "  coverage=none"
    total = {k: sum(c[k] for c in run.crates.values()) for k in ("count", "covered")}
    return f"  coverage={percent(total)}"


# The committed floors (docs/testing.md, "Coverage"): each crate's line
# coverage and the total's high-water mark, at most one decimal and never
# under LEAST_FLOOR, raised by the PR that raises the number and lowered
# only with a reason on the entry. A number under LEAST_FLOOR fails the
# run; one 0.1 % or more under its mark is a warning. A crate with no
# line to count is `exempt`, with why, instead of under a floor below
# the least.
COVERAGE_FLOOR = REPO_ROOT / "devtools" / "coverage_floor.toml"
LEAST_FLOOR = 95.0


def nonempty_text(where: str, entry: dict, key: str) -> None:
    """`entry[key]`, when present, is text with something in it. Raises
    ValueError."""
    text = entry.get(key)
    if text is not None and not (isinstance(text, str) and text.strip()):
        raise ValueError(f"{where}: an empty {key}")


def floor_entry(where: str, entry: object, least: float, exempt: bool = True) -> dict:
    """One floor entry, checked: a `floor` from `least` to 100 with at most
    one decimal and an optional non-empty `reason`; or, where `exempt` is
    allowed, a non-empty `exempt` saying why the crate has no floor and
    nothing else. Raises ValueError."""
    if exempt and isinstance(entry, dict) and "exempt" in entry:
        if set(entry) != {"exempt"}:
            raise ValueError(f"{where}: an exempt entry has its reason alone")
        nonempty_text(where, entry, "exempt")
        return entry
    if not isinstance(entry, dict) or not set(entry) <= {"floor", "reason"}:
        raise ValueError(f"{where}: {entry!r} is not a floor and its reason")
    floor = entry.get("floor")
    if (
        isinstance(floor, bool)
        or not isinstance(floor, int | float)
        or not 0 <= floor <= 100
        or abs(floor * 10 - round(floor * 10)) > 1e-9
    ):
        raise ValueError(f"{where}: floor {floor!r} is not 0 to 100, one decimal")
    if round(floor * 10) < round(least * 10):
        raise ValueError(
            f"{where}: floor {floor:.1f} is under {least:.1f}, the least a floor"
            " may be (a crate with no line to count is `exempt`, with why)"
        )
    nonempty_text(where, entry, "reason")
    return entry


def coverage_floors(
    text: str, where: str = "coverage_floor.toml", least: float = LEAST_FLOOR
) -> dict:
    """The floors file's text, read and checked: `{"total": entry,
    "crates": {name: entry}}`, each entry a `floor` no lower than `least`
    (LEAST_FLOOR; 0 reads a version from before it) and an optional
    `reason`, or a crate's `exempt`. Raises ValueError on anything else."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{where}: {e}") from e
    if set(doc) != {"total", "crates"} or not isinstance(doc["crates"], dict):
        raise ValueError(f"{where}: a [total] and a [crates] table, and nothing else")
    return {
        "total": floor_entry(f"{where}: total", doc["total"], least, exempt=False),
        "crates": {
            name: floor_entry(f"{where}: {name}", e, least)
            for name, e in doc["crates"].items()
        },
    }


def under_floor(row: dict[str, int], floor: float) -> bool:
    """Whether a row's line coverage is under `floor`, exactly: covered /
    count against the floor's tenths, in integers. A row with no line to
    count is under no floor."""
    return (
        bool(row["count"]) and row["covered"] * 1000 < round(floor * 10) * row["count"]
    )


def under_mark(row: dict[str, int], mark: float) -> bool:
    """Whether a row's line coverage is 0.1 % or more under its high-water
    `mark`, exactly: covered / count at or under the mark less a tenth, in
    integers. A row with no line to count is under no mark."""
    return (
        bool(row["count"])
        and row["covered"] * 1000 <= (round(mark * 10) - 1) * row["count"]
    )


def floor_of(row: dict[str, int]) -> float:
    """The floor a row would set: its coverage rounded down to 0.1 %."""
    return row["covered"] * 1000 // row["count"] / 10 if row["count"] else 0.0


def coverage_floor_check(
    crates: dict[str, dict[str, int]], floors: dict
) -> tuple[list[str], list[str], list[str]]:
    """A run's table against the floors: what fails (a crate or the total
    under LEAST_FLOOR, a measured crate with no entry, an entry with no
    crate measured, an exempt crate with a line to count); apart, what
    warns (a crate or the total 0.1 % or more under its entry, its
    high-water mark, and not under LEAST_FLOOR), which fails nothing; and
    each mark the run would raise (its number rounded down to 0.1 % above
    the mark), which fails nothing."""
    under: list[str] = []
    warn: list[str] = []
    raise_: list[str] = []
    total = {k: sum(c[k] for c in crates.values()) for k in ("count", "covered")}
    rows = [("total", total, floors["total"])]
    for name, row in crates.items():
        if name not in floors["crates"]:
            under.append(f"{name} has no floor ({percent(row)} measured)")
            continue
        rows.append((name, row, floors["crates"][name]))
    under += [
        f"{name} has a floor and was not measured: no such crate"
        for name in sorted(set(floors["crates"]) - set(crates))
    ]
    for name, row, entry in rows:
        tally = f"{percent(row)} ({row['covered']}/{row['count']})"
        if "exempt" in entry:
            if row["count"]:
                under.append(
                    f"{name} is exempt ({entry['exempt']}) but has {row['count']}"
                    f" lines ({tally}): give it a floor of {LEAST_FLOOR:.1f}% or more"
                )
            continue
        if under_floor(row, LEAST_FLOOR):
            under.append(
                f"{name} {tally} is under {LEAST_FLOOR:.1f}%, the least"
                f" (its mark {entry['floor']:.1f}%)"
            )
        elif under_mark(row, entry["floor"]):
            warn.append(f"{name} {tally} is under its mark {entry['floor']:.1f}%")
        elif floor_of(row) > entry["floor"]:
            raise_.append(
                f"{name} {tally}: its floor {entry['floor']:.1f}% can rise to"
                f" {floor_of(row):.1f}%"
            )
    return under, warn, raise_


def coverage_floor_report(
    tag: str, crates: dict[str, dict[str, int]], log: Path | None
) -> tuple[list[str], str]:
    """A run's table held to COVERAGE_FLOOR, printed: every failure, every
    warning, then every floor the run would raise. The failures, and the
    summary-line field `coverage-floor=pass` or `coverage-floor=FAIL(N)`,
    with ` warn(M)` after it when M numbers are under their marks."""
    try:
        floors = coverage_floors(COVERAGE_FLOOR.read_text(), str(COVERAGE_FLOOR))
    except (OSError, ValueError) as e:
        under, warn, raise_ = [str(e)], [], []
    else:
        under, warn, raise_ = coverage_floor_check(crates, floors)
    say(
        f"{tag}: coverage floor: {len(under)} under {LEAST_FLOOR:.1f}%,"
        f" {len(warn)} under their marks ({COVERAGE_FLOOR.name})",
        err=bool(under),
        log=log,
    )
    for u in under:
        say(f"{tag}:   UNDER {u}", err=True, log=log)
    for w in warn:
        say(f"{tag}:   WARNING {w}", log=log)
    for r in raise_:
        say(f"{tag}:   raise {r}", log=log)
    field = f"  coverage-floor=FAIL({len(under)})" if under else "  coverage-floor=pass"
    return under, field + (f" warn({len(warn)})" if warn else "")


def floor_lowerings(old: dict, new: dict) -> list[str]:
    """Every floor `new` (coverage_floors) lowers from `old` without a
    reason: a lowered entry needs a `reason`, and not the one it already
    had. An entry gone or added is no lowering (the nightly holds the
    entries to the workspace's members), and neither is one made or
    unmade exempt (the nightly fails an exempt crate with a line)."""
    pairs = [("total", old["total"], new["total"])] + [
        (name, old["crates"][name], e)
        for name, e in new["crates"].items()
        if name in old["crates"]
        and "exempt" not in e
        and "exempt" not in old["crates"][name]
    ]
    return [
        f"{name}: floor {was['floor']:.1f} -> {now['floor']:.1f} with no new reason"
        for name, was, now in pairs
        if round(now["floor"] * 10) < round(was["floor"] * 10)
        and (not now.get("reason") or now.get("reason") == was.get("reason"))
    ]


def cmd_coverage(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """`test.py coverage` by hand: the run, logged to
    <report>/coverage-<stamp>-<rev>-<preset>.log with its report beside it,
    and its result line appended to <report>/summary.log. Records nothing:
    the nightly's run is the series."""
    tag = "coverage"
    preset = args.preset or "default"
    if preset == "auto":
        preset = auto_preset()
    jobs = args.jobs or cfg["BUILD_JOBS"]
    report = report_dir_of(args.report or cfg["SLOW_TIER_REPORTS"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rev, diff_hash = tree_rev()
    log = report / f"coverage-{stamp}-{rev}-{preset}.log"
    say(f"{tag}: {REPO_ROOT} @ {rev}  preset={preset} -> {log}")
    tree_rev_header(tag, log)
    run = coverage_run(tag, cfg, preset, args.crate, jobs, log)
    rc, floor_field = run.rc, ""
    if run.crates and not args.crate:
        under, floor_field = coverage_floor_report(tag, run.crates, log)
        rc = rc or (1 if under else 0)
    verdict = "PASS" if rc == 0 else f"FAIL(rc={rc})"
    summary = (
        f"test.py coverage {verdict}  rev={rev}  preset={preset}  stamp={stamp}"
        f"{coverage_summary(run)}{floor_field}  skipped={len(run.skipped)}"
    )
    if args.crate:
        summary += f"  crates={','.join(sorted(args.crate))}"
    if diff_hash:
        summary += f"  diff={diff_hash}"
    say(summary, log=log)
    with (report / "summary.log").open("a") as f:
        f.write(summary + "\n")
    return rc


# --- arguments -------------------------------------------------------------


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
        return cmd_cargo_lint(args.fmt_only)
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


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    sys.exit(main(sys.argv[1:]))
