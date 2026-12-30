"""A reference test's generator rerun, as the nightly can afford it
(docs/testing.md, "The generator reruns").

Each rerun runs its PySCF generator as a child, one at a time, at a bounded
thread count and under a timeout:

- **One at a time.** The nightly's pytest runs eight workers; the reruns
  among them take turns on a lock (`LOCK`, in the temporary directory), so
  however many workers there are, one generator runs.
- **The threads.** Unbounded, a generator's small matrices take every
  core's BLAS and OpenMP threads: one that takes 15 s at eight threads
  did not finish in 300 s unbounded, and eight such at once held the
  nightly's pytest for hours. The child gets THREADS in each
  variable a pool reads: OpenMP's (PySCF's libgomp), OpenBLAS's and MKL's.
  A process carries up to three OpenBLAS copies (numpy's, scipy's and
  PySCF's own), each its own pool, so the busy cores can be twice THREADS
  (1,450% CPU measured), one rerun at a time.
- **The timeout.** A child past its `seconds` is killed, and the case
  fails naming it (`subprocess.TimeoutExpired`), rather than holding the
  night. The wait for the lock is not counted.
- **The wait and the work, apart.** Each rerun's seconds queued for the
  lock and its child's own go to TIMES; the hook below gives a case's wait
  to its report (WAIT), which the nightly's record takes out of the case's
  seconds (devtools/metrics.py's junit_cases). A case's seconds with the
  wait in them count every other worker's turn again.
- **The case's own clock**, pytest-timeout's (pyproject.toml's
  `timeout`, a SIGALRM timer): stopped while the rerun waits its turn, and
  once it has the lock, at least the child's `seconds` and GRACE, so the
  child's timeout is the one that fires and names the command.

Not a test module (its name has no `test_`); the reference tests import
it from their own directory, and conftest.py takes its hook.
"""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Each pool's threads: the generators' own (each module docstring's
# command), which wrote the committed files, and the count docs/testing.md's
# times and timeouts are set at. A test's bar covers the threads' rounding
# by its analysis, at any count (the CASSCF Hessian's at 1, 4 and 8).
THREADS = 8
POOLS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
LOCK = Path(tempfile.gettempdir()) / "free-breakfast-generator-rerun.lock"
# The case's own seconds after its child: reading two files and comparing.
GRACE = 120.0
# A case's report's property (pytest's user_properties, JUnit's
# <property>): the seconds its reruns waited for LOCK. devtools/metrics.py's
# junit_cases and devtools/pytest_plugins/case_lines.py read it by name.
WAIT = "rerun_wait"


class Times(NamedTuple):
    """One rerun's seconds: its `wait` for LOCK, and its `work`, the
    child's own from the lock taken to the child's end."""

    wait: float
    work: float


# Each rerun since the running case began, a failed or killed one too.
TIMES: list[Times] = []


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """A case's reruns' wait, summed, on its report as WAIT; a case that
    ran no rerun gets none."""
    TIMES.clear()
    try:
        return (yield)
    finally:
        if TIMES:
            item.user_properties.append((WAIT, round(sum(t.wait for t in TIMES), 3)))


def env() -> dict[str, str]:
    """The child's environment: this one, each pool at THREADS."""
    return {**os.environ, **dict.fromkeys(POOLS, str(THREADS))}


def rerun(*args: str, seconds: float, **kwargs) -> subprocess.CompletedProcess:
    """`python <args>` from the repository root, once no other rerun holds
    LOCK, at THREADS a pool, and killed past `seconds`; check=True, so a
    failure or a timeout fails the caller. The case's own timer, when one
    runs, stops for the wait and then covers `seconds` and GRACE. The wait
    and the child's seconds are appended to TIMES, however it ends."""
    # pytest-timeout's timer, in the main thread alone (where its signal
    # lands): stopped for the wait, then given the child's time.
    timed = threading.current_thread() is threading.main_thread()
    left = signal.setitimer(signal.ITIMER_REAL, 0)[0] if timed else 0.0
    began = time.monotonic()
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        locked = time.monotonic()
        if left:
            signal.setitimer(signal.ITIMER_REAL, max(left, seconds + GRACE))
        try:
            return subprocess.run(
                [sys.executable, *map(str, args)],
                check=True,
                cwd=ROOT,
                env=env(),
                timeout=seconds,
                **kwargs,
            )
        finally:
            TIMES.append(Times(locked - began, time.monotonic() - locked))
