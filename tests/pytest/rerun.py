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
- **The store.** Where the run names one (rerun_store.py: the nightly and
  the weekly), a case whose generator and everything it read are as they
  were at its last pass ends at its first rerun as a pass, no child run. A
  case is stored once it passed whole, its teardown too. STORED on its
  report says which: answered, or why its generator ran.

Not a test module (its name has no `test_`); the reference tests import
it from their own directory, and conftest.py takes its hooks.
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
import rerun_store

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
# Another, where the run has a store: `answered from the store: passed at
# <commit>`, or `ran: <why>`, with `not stored: <why>` where its pass could
# not be. devtools/pytest_plugins/case_lines.py and devtools/metrics.py's
# junit_cases read it by name.
STORED = "rerun_store"


class Times(NamedTuple):
    """One rerun's seconds: its `wait` for LOCK, and its `work`, the
    child's own from the lock taken to the child's end."""

    wait: float
    work: float


# Each rerun since the running case began, a failed or killed one too.
TIMES: list[Times] = []


class Answered(Exception):
    """The store answered the case: rerun() raises it to end the case, and
    the hook below makes that a pass."""


class Case:
    """The running case, in a run with a store: its reruns so far and what
    the store said of it. A plain class, as testpy's LegDeadline."""

    def __init__(self, store: Path, item: pytest.Item) -> None:
        self.store = store
        self.scratch = tempfile.TemporaryDirectory(prefix="rerun-trace-")
        self.name = item.nodeid
        self.module = Path(item.path)
        self.commands: list[list[str]] = []
        self.traces: list[Path] = []
        self.context: dict = {}
        self.said = ""
        self.unkeyed = False

    def start(self, args: tuple[object, ...]) -> Path:
        """One rerun of the case about to run, and the file its trace goes
        to. The case's first asks the store, which may answer the whole
        case (Answered)."""
        command = rerun_store.command_of(args)
        if not self.commands:
            self.context = rerun_store.context(THREADS, POOLS)
            answer = rerun_store.lookup(self.store, self.name, command, self.context)
            if answer.commit is not None:
                self.said = answer.why
                raise Answered(self.name)
            self.said = f"ran: {answer.why}"
        self.commands.append(command)
        self.traces.append(Path(self.scratch.name) / f"{len(self.traces)}")
        return self.traces[-1]

    def entry(self) -> dict | None:
        """The entry to store of the case, its call passed; None, and why
        in `said`, where an input of it is not known."""
        try:
            if self.unkeyed:
                raise rerun_store.Unstorable("a generator outside the checkout ran")
            return rerun_store.entry_of(
                self.name, self.module, self.commands, self.traces, self.context
            )
        except (rerun_store.Unstorable, OSError) as e:
            self.said += f"; not stored: {e}"
            return None


# The case whose call is running, in a run with a store; and the entry of
# the one whose call passed, until its teardown has too.
CASE: Case | None = None
PASSED: dict | None = None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """A case's reruns' wait, summed, on its report as WAIT, and what the
    store said of it as STORED; a case that ran no rerun gets neither. A
    case the store answered (Answered) passes."""
    global CASE, PASSED
    TIMES.clear()
    PASSED = None
    store = rerun_store.store_dir()
    CASE = case = None if store is None else Case(store, item)
    try:
        result = yield
        if case is not None and case.commands:
            PASSED = case.entry()
        return result
    except Answered:
        return None
    finally:
        CASE = None
        if TIMES:
            item.user_properties.append((WAIT, round(sum(t.wait for t in TIMES), 3)))
        if case is not None:
            case.scratch.cleanup()
        if case is not None and case.said:
            item.user_properties.append((STORED, case.said))


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """The passed case's entry stored once its teardown has passed; any
    other outcome of any phase stores nothing."""
    global PASSED
    entry = PASSED
    if entry is None or report.nodeid != entry["case"]:
        return
    if report.outcome != "passed":
        PASSED = None
    elif report.when == "teardown":
        PASSED = None
        try:
            rerun_store.save(rerun_store.store_dir(), entry)
        except OSError as e:
            print(f"rerun: {report.nodeid}: not stored: {e}", file=sys.stderr)


def env(trace: Path | None = None) -> dict[str, str]:
    """The child's environment: this one, each pool at THREADS; with
    `trace`, what it reads recorded there (rerun_trace/)."""
    child = {**os.environ, **dict.fromkeys(POOLS, str(THREADS))}
    if trace is not None:
        path = [str(rerun_store.TRACER), child.get("PYTHONPATH")]
        child["PYTHONPATH"] = os.pathsep.join(filter(None, path))
        child[rerun_store.trace.TRACE] = str(trace)
    return child


def rerun(*args: str, seconds: float, **kwargs) -> subprocess.CompletedProcess:
    """`python <args>` from the repository root, once no other rerun holds
    LOCK, at THREADS a pool, and killed past `seconds`; check=True, so a
    failure or a timeout fails the caller. The case's own timer, when one
    runs, stops for the wait and then covers `seconds` and GRACE. The wait
    and the child's seconds are appended to TIMES, however it ends. In a
    run with a store, a generator of the checkout asks it first, and an
    answered case ends here, before the lock."""
    # A generator outside the checkout (a test's own script) has no key.
    trace = None
    if CASE is not None:
        if rerun_store.tree_path(str(args[0])) is None:
            CASE.unkeyed = True
        else:
            trace = CASE.start(args)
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
                env=env(trace),
                timeout=seconds,
                **kwargs,
            )
        finally:
            TIMES.append(Times(locked - began, time.monotonic() - locked))
