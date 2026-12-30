"""The weekly's property leg: the property tests at PROPERTY_CASES cases."""

from __future__ import annotations

import time
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    Counts,
    cargo_cmd,
    cargo_counts,
    cargo_failed,
)
from .shared import (
    REPO_ROOT,
    backend_of_preset,
    fast_env,
    run_captured,
    say,
)
from .tier4 import (
    build_library,
)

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


class PropsLeg(NamedTuple):
    """What the property leg brings back for the summary line."""

    rc: int
    # The cases over every property file.
    counts: Counts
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
        return PropsLeg(rc, Counts(), [])
    env = props_env(backend)
    jflag = ["-j", jobs] if jobs else []
    say(f"{tag}: properties at PROPTEST_CASES={PROPERTY_CASES}", log=log)
    start = time.monotonic()
    rc = 0
    counts = Counts()
    failed: list[str] = []
    for crate, tests in PROPERTY_TESTS.items():
        targets = [a for t in tests for a in ("--test", t)]
        cmd = cargo_cmd("test", *jflag, "--no-fail-fast", "-p", crate, *targets)
        crc, lines = run_captured(cmd, env, log)
        rows, got = cargo_counts(lines)
        for row in rows:
            say(f"{tag}:   {row}", log=log)
        counts = Counts(*(a + b for a, b in zip(counts, got, strict=True)))
        failed += cargo_failed(lines)
        rc = rc or crc
    say(
        f"{tag}:   properties: {counts.passed} passed, {counts.failed} failed,"
        f" {counts.ignored} ignored ({time.monotonic() - start:.0f}s)",
        log=log,
    )
    for f in failed:
        say(f"{tag}:   failed {f}", log=log)
    if rc:
        say(f"{tag}: properties FAILED: cargo test exited {rc}", err=True)
    return PropsLeg(rc, counts, failed)
