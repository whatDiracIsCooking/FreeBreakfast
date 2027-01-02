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
  It reads the pushed head's commits not on origin/main
  (origin/main...PRE_COMMIT_TO_REF, origin/main fetched first; the pushed
  range, PRE_COMMIT_FROM_REF...PRE_COMMIT_TO_REF, where that cannot be
  read; by hand, origin/main...HEAD) and runs tier 4 when a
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
  then every case that is not ignored, with no card held, then under that
  card's lock the device cases, one test thread. Their clippy
  and rustdoc are CI's (cargo-lint and link-free, below). A device case is
  `#[ignore = "tier 4: needs a GPU"]`: it runs (--ignored) only when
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
  checkout's own test.py there: the whole pytest suite (a generator rerun
  whose inputs already passed answered from a store), then the cargo half,
  `link-free`'s tiers 1 to 3 and `pr --all`'s tier 4, with the slow cases (no
  FREE_BREAKFAST_FAST_TESTS; tier 4 under the card lock), and a `nightly`
  record appended to `metrics`; then devtools/cross-backend-check.sh for
  the other backend (exit 2, could not run, a named skip; a failure fails
  the night), its verdict on the summary line and in the record, and
  devtools/kernel-tidy.sh over the HIP tree it leaves (the same). It runs
  no coverage: that is the weekly's leg, and the summary line says
  `coverage=weekly`.
  That is the CUDA leg (--preset default). `--preset hip` is the HIP leg,
  on a timer of its own: checked out in NIGHTLY_WORKTREE-hip, it
  runs tier 4 of every crate alone, unskipped, on the HIP card, records it
  (preset=hip) and files under "Nightly fails on origin/main on the HIP
  card"; pytest, tiers 1 to 3, the cross-backend compile and the timing
  page are the CUDA leg's.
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
                   these phases alone, of pytest, cargo, cross-backend
                   and timing (the HIP leg: cargo), e.g. `--only timing`
                   for the README's timing badge. It writes
                   no `nightly` record, runs no slow-case check and files,
                   comments on and closes no issue, whatever --issue-title
                   says; its summary line carries `run=reduced
                   only=<phases>`, which nightly_stale.py passes over
    --dry-run      print the night's phases and what each runs (under
                   --only, the selected ones); nothing is fetched or run

weekly: what the weekly timer runs (docs/testing.md "Sanitizers"). The
  nightly's outer half, in WEEKLY_WORKTREE; then the heavy leg: the cases
  docs/testing.md's "Heavy cases" lists, by name, on the card under its
  lock with FREE_BREAKFAST_HEAVY_TESTS set, a listed case that failed or
  did not run failing it; then, CUDA only, the memcheck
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
  under its lock, each case not run listed with its reason. Then the
  coverage leg: the coverage run (below) over every crate, its table held
  to devtools/coverage_floor.toml's floors (a number under 95 % fails the
  week, one under its floor, its high-water mark, warns), appended to
  `metrics` as coverage/YYYY-MM.jsonl, and its badge and report pushed to
  the badges branch. Then, with no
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
  listed with its reason. Then the generator leg: pytest over every module
  that reruns a PySCF generator, none answered from the store of their
  passes. Then the mutant round: cargo mutants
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
  the nightly's do) and with FREE_BREAKFAST_HEAVY_TESTS (the heavy ones run,
  as the weekly's heavy leg's do), built in target/coverage-<backend>; the two
  runs' profiles merged into one LCOV report, the files
  devtools/coverage_exclude.toml lists (each with its reason) left out, and
  the lines it lists, by their text, rewritten out of the report.
  Prints the per-crate table and every case that did not run, with its
  reason, then the table against devtools/coverage_floor.toml (a crate or
  the total under 95 % fails the run; one 0.1 % or more under its floor,
  its high-water mark, is a warning; a floor the run would raise is
  printed). Logged to <report>/coverage-<stamp>-<rev>-<preset>.log, the
  report in <log>.coverage/. Records nothing; the weekly's run is the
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

cargo-lint: CI's lint job: `cargo +<pin> fmt --all --check`, `cargo clippy
  --workspace --all-targets -D warnings` and `cargo check --workspace --lib
  --bins`, the build without the tests' features, over every member, the ones
  that link included, under FB_RUST_DOC_ONLY=1: a check build links nothing, so
  it needs no CMake build and no toolchain but cargo's. Reads no
  config.sh. Its clippy and check pass --locked, as the gates' cargo calls
  do. --fmt-only: the format check alone, the commit hook's seconds-long mirror.
  <pin> is the pinned nightly toolchain, docker/Dockerfile.base's ARG RUST_NIGHTLY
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

import importlib.util
import signal
import sys
from pathlib import Path
from types import ModuleType

# This file is the entry point alone. The gates are the package beside it,
# devtools/testpy/, a module per job: `WORKSPACE_PATHS` and the crates a
# change affects in selection.py, tier 4 in tier4.py, each subcommand in the
# module of its name, what they share in shared.py. Every name of the package
# is a name of this module too, `WORKSPACE_PATHS` among them.


def load_package() -> ModuleType:
    """The package beside this file, loaded by path: under `python3 -I`, or a
    test's loader, devtools/ is not on sys.path."""
    name = "testpy"
    if name not in sys.modules:
        directory = Path(__file__).resolve().parent / name
        spec = importlib.util.spec_from_file_location(
            name, directory / "__init__.py", submodule_search_locations=[str(directory)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


testpy = load_package()
# `parse` prints this docstring as the usage.
testpy.cli.__doc__ = __doc__
for _module in testpy.MODULES:
    globals().update({k: v for k, v in vars(_module).items() if not k.startswith("__")})

if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    sys.exit(testpy.cli.main(sys.argv[1:]))
