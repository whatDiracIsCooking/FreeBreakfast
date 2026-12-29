#!/usr/bin/env python3
"""The nightly's cargo runner (docs/testing.md, "Metrics"): cargo runs each
test binary as `case_runner.py <executable> <args>...`, through
CARGO_TARGET_<triple>_RUNNER, which test.py sets for the nightly's two
recorded `cargo test` runs alone. A runner is no part of any fingerprint,
so the run builds nothing the gates did not.

For each process it starts it does four things:

- **times each case.** A cargo test target (an executable under a target
  directory's `deps/`) is run with `-Z unstable-options --report-time`
  and RUSTC_BOOTSTRAP=1 in its environment alone, so libtest prints each
  case's wall time beside its outcome (`test x ... ok <0.123s>`). Set in
  cargo's environment instead, RUSTC_BOOTSTRAP would rerun proc-macro2's
  build script, and with it rebuild the workspace. A doc-test's merged
  binary is rustdoc's, under a temporary directory: it runs as given, and
  its cases are not timed. rustdoc sets RUSTDOC_DOCTEST_BIN_PATH only for
  a binary it runs itself, and without it the merged binary runs every
  doc-test in one process, where a panic in one takes the rest; the
  runner sets it to the binary. A `harness = false` target ignores the
  flags (steps_threads does); one that parsed its arguments would not.
- **measures its peak RSS.** It forks and execs the binary and reaps it
  with wait4, whose rusage carries the process's peak resident set and
  that of every child it reaped, and appends one JSON line, `{"binary",
  "maxrss_kib"}`, to the file FB_CASE_RUNNER_LOG names, when it is set.
- **holds it to a deadline** (DEADLINE, #3900). libtest prints a case's
  line when it ends, so a hung binary is otherwise silent. The binary's
  output passes through the runner, which reads off each case that ended;
  past DEADLINE the binary's process group (its own) is killed, and the
  runner names each case still running: with one test thread, the case
  whose `test <name> ... ` line has no outcome yet; with more, every case
  the binary lists (`--list`, with the run's filters) that did not end.
  Each is printed as libtest would a failure, `test <name> ... FAILED`,
  so the night records it as failed, and beside it `case_runner.py:
  <binary>: past its deadline of N s, killed; still running <name>`,
  which test.py reads back (CARGO_UNFINISHED). The runner's status is
  then DEADLINE_RC.
- **warns of a binary near it** (near_deadline, #7384). A binary that
  ended in time but past the share of DEADLINE that FB_CASE_RUNNER_SHARE
  names, the nightly leg's own, gets one line, `case_runner.py: <package>
  <binary>: N s, P % of its deadline of 7200 s`, which test.py reads back
  (CARGO_NEAR_DEADLINE). Unset, as in a run by hand, there is no warning.

The binary's exit status is the runner's (128 + N for a signal N).
Standard library only, like test.py.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

LOG_VAR = "FB_CASE_RUNNER_LOG"
SHARE_VAR = "FB_CASE_RUNNER_SHARE"
DOCTEST_VAR = "RUSTDOC_DOCTEST_BIN_PATH"
TIMED = ["-Z", "unstable-options", "--report-time"]
# A test binary's deadline: about five times the slowest binary of the
# last finished night (fb-steps' stability_device, 1,356 s, 2026-12-09),
# room for a binary whose cases came since and are untimed. A backstop:
# a case's own slowness is the slow-case check's ("Slow cases").
DEADLINE = 7200.0
# The runner's status for a binary killed at DEADLINE, as timeout(1)'s.
DEADLINE_RC = 124
# libtest's outcome on a case's line, a case's line begun, and the outcome
# alone on a later line: with one test thread output libtest does not
# capture (a child process's, a logger's) lands between a case's name and
# its outcome (#4076).
ENDED = re.compile(r"^test (.+?)(?: - should panic)? \.\.\. (?:ok|FAILED|ignored)")
STARTED = re.compile(r"^test (.+?)(?: - should panic)? \.\.\. ")
ALONE = re.compile(r"^(?:ok|FAILED|ignored)(?:, .*?)?(?: <[0-9.]+s>)?$")
LISTED = re.compile(r"^(.+): test$")


def binary_name(exe: str) -> str:
    """The test binary as the record names it: the executable's name less
    cargo's hash (`hessian_device`), or `doc-tests` for rustdoc's."""
    if "/deps/" not in exe:
        return "doc-tests"
    return re.sub(r"-[0-9a-f]{16}$", "", Path(exe).name)


def command(argv: list[str], env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """What runs for `argv` (the executable and its arguments): a cargo test
    target with libtest's case times turned on, anything else as given."""
    exe, *args = argv
    env = dict(env)
    env.pop(LOG_VAR, None)
    env.pop(SHARE_VAR, None)
    if "/deps/" in exe:
        env["RUSTC_BOOTSTRAP"] = "1"
        args = [*args, *TIMED]
    else:
        env.setdefault(DOCTEST_VAR, exe)
    return [exe, *args], env


def relay(fd: int, deadline: float) -> tuple[bool, set[str], str, str | None]:
    """The binary's output from `fd` to the runner's stdout as it comes,
    until it closes or `deadline` (a monotonic time) passes: whether it
    closed in time, the cases that ended, the unfinished tail, and the case
    begun with no outcome yet, if any (its outcome may come on a later
    line, past output libtest does not capture)."""
    ended: set[str] = set()
    begun: str | None = None
    buf = b""
    out = sys.stdout.buffer
    while True:
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            return False, ended, buf.decode(errors="replace"), begun
        chunk = os.read(fd, 65536)
        if not chunk:
            return True, ended, buf.decode(errors="replace"), begun
        out.write(chunk)
        out.flush()
        buf += chunk
        *lines, buf = buf.split(b"\n")
        for raw in lines:
            line = raw.decode(errors="replace")
            if m := ENDED.match(line):
                ended.add(m.group(1))
                begun = None
            elif m := STARTED.match(line):
                begun = m.group(1)
            elif begun and ALONE.match(line):
                ended.add(begun)
                begun = None


def still_running(
    argv: list[str], ended: set[str], tail: str, begun: str | None = None
) -> list[str]:
    """The cases of a binary killed at its deadline that had not ended: the
    one its unfinished line names, or the one begun with no outcome yet
    (one test thread), else every case its `--list` names, with the run's
    own filters, that did not end."""
    if (m := STARTED.match(tail)) and not ENDED.match(tail):
        return [m.group(1)]
    if begun:
        return [begun]
    exe, *args = argv
    try:
        listed = subprocess.run(
            [exe, *args, "--list"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    names = [m.group(1) for x in listed.splitlines() if (m := LISTED.match(x))]
    return [n for n in names if n not in ended]


def near_deadline(binary: str, seconds: float, env: dict[str, str]) -> str | None:
    """The line for a binary that ended in time, `seconds` after it began,
    but past the share of DEADLINE that `env` names (SHARE_VAR), else None:
    none either with the share unset or no number. The package is cargo's
    CARGO_PKG_NAME, since every crate has a `device` binary."""
    try:
        share = float(env[SHARE_VAR])
    except (KeyError, ValueError):
        return None
    if seconds <= share * DEADLINE:
        return None
    package = env.get("CARGO_PKG_NAME", "?")
    return (
        f"case_runner.py: {package} {binary}: {seconds:.0f} s,"
        f" {100 * seconds / DEADLINE:.0f} % of its deadline of {DEADLINE:g} s"
    )


def main(argv: list[str]) -> int:
    if not argv:
        print("case_runner.py: no executable given", file=sys.stderr)
        return 2
    log = os.environ.get(LOG_VAR)
    cmd, env = command(argv, dict(os.environ))
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            # A process group of its own, so the deadline takes its
            # children with it.
            os.setpgid(0, 0)
            os.close(read)
            os.dup2(write, 1)
            os.execve(cmd[0], cmd, env)
        except OSError as e:
            print(f"case_runner.py: cannot run {cmd[0]}: {e}", file=sys.stderr)
        os._exit(127)
    os.close(write)
    # A signal sent to the runner reaches the binary it stands for.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s, _f: os.kill(pid, s))
    began = time.monotonic()
    closed, ended, tail, begun = relay(read, began + DEADLINE)
    running: list[str] = []
    if not closed:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)
        if "/deps/" in cmd[0]:
            running = still_running(argv, ended, tail, begun)
    os.close(read)
    _, status, usage = os.wait4(pid, 0)
    seconds = time.monotonic() - began
    if log:
        line = {"binary": binary_name(cmd[0]), "maxrss_kib": usage.ru_maxrss}
        with Path(log).open("a") as f:
            f.write(json.dumps(line) + "\n")
    if not closed:
        name = binary_name(cmd[0])
        said = f"case_runner.py: {name}: past its deadline of {DEADLINE:g} s, killed"
        if tail:
            print(flush=True)
        if not running:
            print(f"{said}; no case named", flush=True)
        for case in running:
            print(f"test {case} ... FAILED", flush=True)
            print(f"{said}; still running {case}", flush=True)
        return DEADLINE_RC
    if warning := near_deadline(binary_name(cmd[0]), seconds, os.environ):
        print(warning, flush=True)
    code = os.waitstatus_to_exitcode(status)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
