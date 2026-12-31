"""What every gate shares: the repository's paths, config.sh and lib.sh, the card
lock, a phase's run, a command's run under a weekly leg's deadline, git, and
the sibling modules loaded by path.
"""

from __future__ import annotations

import codecs
import fcntl
import importlib.util
import math
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from types import ModuleType
from typing import Any

from .libtest import (
    CARGO_RESULT,
    CARGO_RUNNING,
    TEST_STARTED,
    cargo_binary,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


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
    "GPU_WAIT_REPORT_SECONDS",
    "GPU_IDLE_UTIL_PCT",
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
    script: str, *args: str, capture: bool = True, **kw: Any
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
        self.ticket: Path | None = None
        self.ticket_file: Any = None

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

    def reading(self) -> tuple[str, str]:
        """The card's compute utilization and VRAM use in percent, one
        sample of lib.sh's gpu_card_util_mem; `?` for a figure the vendor
        tool could not give."""
        out = lib('gpu_card_util_mem "$1"', self.backend).stdout.strip()
        util, _, mem = out.partition(",")
        return (
            util.strip() if util.strip().isdigit() else "?",
            mem.strip() if mem.strip().isdigit() else "?",
        )

    def vram(self) -> str:
        return lib('gpu_card_mem "$1"', self.backend).stdout.strip() or "?"

    def _join(self) -> None:
        """Take a ticket in the card's queue (lib.sh's gpu_queue_join, the
        same files): locked under a name no one reads, then renamed, so a
        ticket seen unlocked is a dead waiter's. Without one (the queue
        cannot be written) the wait is unordered."""
        queue = self.dir / f"{self.backend}.queue"
        try:
            queue.mkdir(parents=True, exist_ok=True)
            tmp = queue / f".new.{os.getpid()}.{id(self)}"
            f = tmp.open("w")
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.ticket = queue / f"{time.time_ns()}.{os.getpid()}"
            tmp.rename(self.ticket)
            self.ticket_file = f
        except OSError as e:
            self.ticket = None
            say(
                f"devtools: no ticket in {queue} ({e}) --"
                f" waiting for the {self.backend} card unordered",
                err=True,
            )

    def _leave(self) -> None:
        if self.ticket is not None:
            self.ticket.unlink(missing_ok=True)
            self.ticket_file.close()
            self.ticket = None

    def _ahead(self) -> int:
        """The live tickets before ours, by arrival then pid as lib.sh's
        gpu_queue_ahead orders them; a dead waiter's is removed."""
        if self.ticket is None:
            return 0

        def key(name: str) -> tuple[int, int] | None:
            ns, _, pid = name.partition(".")
            return (int(ns), int(pid)) if ns.isdigit() and pid.isdigit() else None

        mine = key(self.ticket.name)
        ahead = 0
        for path in self.ticket.parent.iterdir():
            k = key(path.name)
            if k is None or k >= mine:
                continue
            try:
                with path.open() as f:
                    try:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError:
                        ahead += 1
                    else:
                        path.unlink(missing_ok=True)
            except OSError:
                continue
        return ahead

    def __enter__(self) -> Card:
        poll = float(self.cfg["GPU_POLL_SECONDS"])
        limit = int(self.cfg["GPU_FOREIGN_VRAM_PCT"])
        report = float(self.cfg["GPU_WAIT_REPORT_SECONDS"])
        idle_util = int(self.cfg["GPU_IDLE_UTIL_PCT"])
        # First come, first served: the card is tried only with no live
        # ticket before ours, and the lock files still do the excluding.
        self._join()
        try:
            due = 0.0
            while (ahead := self._ahead()) or not self._take():
                if time.monotonic() >= due:
                    say(
                        f"devtools: waiting for the {self.backend} card --"
                        f" another run holds it, {ahead} ahead in the queue,"
                        f" VRAM {self.reading()[1]}% ({self.dir}, {self.shared})",
                        err=True,
                    )
                    due = time.monotonic() + report
                # A weekly leg's wait ends with the week (WEEK_DEADLINE): the
                # only wait with an end, and it raises LegCut.
                leg_wait(
                    f"its wait for the {self.backend} card, which another run held"
                )
                time.sleep(poll)
        finally:
            self._leave()
        # Holding the lock, memory in use belongs to something that takes
        # none. Starting into a full card ends in an abort (CreatePolicy), so
        # it is waited out, until the reading drops or the card has sat idle
        # for one whole report interval (config.sh): that reading is the
        # card's own. Compute load never makes it wait.
        due, since, lo, hi, busy = 0.0, None, 0, 0, False
        while (r := self.reading())[1] != "?" and int(r[1]) >= limit:
            util, mem = r[0], int(r[1])
            computing = util == "?" or int(util) >= idle_util
            lo, hi, busy = min(lo, mem), max(hi, mem), busy or computing
            now = time.monotonic()
            if now >= due:
                if since is not None and not busy and hi - lo <= 1:
                    say(
                        f"devtools: {self.backend} VRAM {mem}% >= {limit}%, but"
                        f" the card sat idle for {now - since:.0f}s (VRAM steady,"
                        f" utilization under {idle_util}%): no job holds that"
                        " memory -- taking the card; set GPU_FOREIGN_VRAM_PCT"
                        " above the card's idle reading to skip this wait",
                        err=True,
                    )
                    break
                say(
                    f"devtools: waiting -- {self.backend} VRAM {mem}% >= {limit}%"
                    f" held by a job outside these locks (utilization {util}%)",
                    err=True,
                )
                since, lo, hi, busy, due = now, mem, mem, computing, now + report
            try:
                leg_wait(f"its wait for the {self.backend} card's memory to free")
            except LegCut:
                self.release()
                raise
            time.sleep(poll)
        say(f"devtools: {self.backend} card held (VRAM {r[1]}%)", err=True)
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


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
    # The slow cases return at once (docs/testing.md, "Slow cases"), the
    # heavy ones among them, whose switch no gate carries.
    env = dict(os.environ, FREE_BREAKFAST_FAST_TESTS="1")
    env.pop("FREE_BREAKFAST_HEAVY_TESTS", None)
    return env


def full_env() -> dict[str, str]:
    """The nightly's: no slow case skips and every heavy one does
    (docs/testing.md, "Heavy cases"), whatever the caller's shell
    exported."""
    env = dict(os.environ)
    env.pop("FREE_BREAKFAST_FAST_TESTS", None)
    env.pop("FREE_BREAKFAST_HEAVY_TESTS", None)
    return env


def heavy_env() -> dict[str, str]:
    """The weekly's heavy leg's and the coverage run's: nothing skips, the
    heavy cases included."""
    return dict(full_env(), FREE_BREAKFAST_HEAVY_TESTS="1")


# A phase killed at its deadline, as timeout(1) reports one.
DEADLINE_RC = 124


def utc_now() -> str:
    """Now, as a record's `started` and `finished` spell it."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_sibling(name: str) -> ModuleType:
    """devtools/<name>.py as the module `fbf_<name>`, by path: under
    `python3 -I` the script's own directory is not on sys.path."""
    spec = importlib.util.spec_from_file_location(
        f"fbf_{name}", REPO_ROOT / "devtools" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_metrics() -> ModuleType:
    """devtools/metrics.py (load_sibling)."""
    return load_sibling("metrics")


def load_nightly_issue() -> ModuleType:
    """devtools/nightly_issue.py (load_sibling)."""
    return load_sibling("nightly_issue")


class NightlyError(Exception):
    """The nightly checkout cannot be made or reset as asked."""


def _git_env() -> dict[str, str]:
    return {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }


# Each git call of the nightly's and the weekly's outer half (the fetch,
# the checkout, the submodules' update) has a deadline: a fetch that
# hangs on the network would otherwise hold the run to its service's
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


# Each weekly leg's deadline: the seconds its commands may run, summed over
# the leg, its builds included; a wait on the card lock is no command and
# is not counted. Each of the sanitizer legs, the generators and the round
# keeps 1.8 times its measured time or more ("The weekly run": memcheck
# 29 min over the binaries the heavy leg built, ASan 5, the properties 2,
# Miri 8 over the crates that hold unsafe, the generators 50, the mutant
# round 3 h 20), room for a cold build; the coverage leg's is 1.26 times the
# 20,000 s its run is reckoned at from the nightly's case times, the most
# the week has for it; together 19 h.
WEEKLY_DEADLINES: dict[str, float] = {
    "heavy": 2 * 3600.0,
    "memcheck": 3600.0,
    "asan": 1800.0,
    "coverage": 7 * 3600.0,
    "properties": 1800.0,
    "miri": 1800.0,
    "generators": 5400.0,
    "mutants": 6 * 3600.0,
}


# The week's own deadline: the wall seconds from the inner half's
# start by which its last command has ended, a wait on the card lock
# counted. The legs' deadlines bound their commands and not the wait
# (hours, when the nightly holds the card), so their sum does not bound
# the week; this does, an hour inside the service's 20 h TimeoutStartSec
# for the checkout before it and the summary line, the record and the
# issue after it. The backstop kills the week unread, and ends before
# Monday's night starts.
WEEK_DEADLINE = 19 * 3600.0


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
def leg_deadline(
    leg: str, seconds: float | None = None, until: float | None = None
) -> Iterator[LegDeadline]:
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
