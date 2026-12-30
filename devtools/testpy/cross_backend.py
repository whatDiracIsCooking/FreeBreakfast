"""The night's cross-backend compile and the naming check that reads its
tree (docs/testing.md, "The nightly").
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from .shared import (
    REPO_ROOT,
    lib,
    run_captured,
    say,
)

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
        tidy_rc, tidy_field = nightly_kernel_tidy(
            tag, jobs, log, compiled=status == "pass"
        )
        rc_night, field = rc_night or tidy_rc, field + tidy_field
    return rc_night, field, case


KERNEL_TIDY = REPO_ROOT / "devtools" / "kernel-tidy.sh"


def nightly_kernel_tidy(
    tag: str, jobs: str, log: Path, *, compiled: bool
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
