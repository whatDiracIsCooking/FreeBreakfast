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
  nightly's pytest for hours (#3900). The child gets THREADS in each
  variable a pool reads: OpenMP's (PySCF's libgomp), OpenBLAS's and MKL's.
  A process carries up to three OpenBLAS copies (numpy's, scipy's and
  PySCF's own), each its own pool, so the busy cores can be twice THREADS
  (1,450% CPU measured), one rerun at a time.
- **The timeout.** A child past its `seconds` is killed, and the case
  fails naming it (`subprocess.TimeoutExpired`), rather than holding the
  night. The wait for the lock is not counted.

Not a test module (its name has no `test_`); the reference tests import
it from their own directory.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Each pool's threads: the generators' own (each module docstring's
# command), which wrote the committed files. At four the CASSCF Hessian's
# rerun misses its 1e-8 bar by threaded rounding (1.3e-8); at eight, 9.8e-9.
THREADS = 8
POOLS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
LOCK = Path(tempfile.gettempdir()) / "free-breakfast-generator-rerun.lock"


def env() -> dict[str, str]:
    """The child's environment: this one, each pool at THREADS."""
    return {**os.environ, **dict.fromkeys(POOLS, str(THREADS))}


def rerun(*args: str, seconds: float, **kwargs) -> subprocess.CompletedProcess:
    """`python <args>` from the repository root, once no other rerun holds
    LOCK, at THREADS a pool, and killed past `seconds`; check=True, so a
    failure or a timeout fails the caller."""
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return subprocess.run(
            [sys.executable, *map(str, args)],
            check=True,
            cwd=ROOT,
            env=env(),
            timeout=seconds,
            **kwargs,
        )
