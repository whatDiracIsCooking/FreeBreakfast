#!/usr/bin/env python3
"""The nightly's cargo runner (docs/testing.md, "Metrics"): cargo runs each
test binary as `case_runner.py <executable> <args>...`, through
CARGO_TARGET_<triple>_RUNNER, which test.py sets for the nightly's two
recorded `cargo test` runs alone. A runner is no part of any fingerprint,
so the run builds nothing the gates did not.

For each process it starts it does two things:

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

The binary's exit status is the runner's (128 + N for a signal N).
Standard library only, like test.py.
"""

from __future__ import annotations

import json
import os
import re
import signal
import sys
from pathlib import Path

LOG_VAR = "FB_CASE_RUNNER_LOG"
DOCTEST_VAR = "RUSTDOC_DOCTEST_BIN_PATH"
TIMED = ["-Z", "unstable-options", "--report-time"]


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
    if "/deps/" in exe:
        env["RUSTC_BOOTSTRAP"] = "1"
        args = [*args, *TIMED]
    else:
        env.setdefault(DOCTEST_VAR, exe)
    return [exe, *args], env


def main(argv: list[str]) -> int:
    if not argv:
        print("case_runner.py: no executable given", file=sys.stderr)
        return 2
    log = os.environ.get(LOG_VAR)
    cmd, env = command(argv, dict(os.environ))
    pid = os.fork()
    if pid == 0:
        try:
            os.execve(cmd[0], cmd, env)
        except OSError as e:
            print(f"case_runner.py: cannot run {cmd[0]}: {e}", file=sys.stderr)
        os._exit(127)
    # A signal sent to the runner reaches the binary it stands for.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s, _f: os.kill(pid, s))
    _, status, usage = os.wait4(pid, 0)
    if log:
        line = {"binary": binary_name(cmd[0]), "maxrss_kib": usage.ru_maxrss}
        with open(log, "a") as f:
            f.write(json.dumps(line) + "\n")
    code = os.waitstatus_to_exitcode(status)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
