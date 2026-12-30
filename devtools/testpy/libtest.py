"""cargo's and libtest's lines: the patterns a run's output is read by, and a
case's outcome.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

CARGO_RUNNING = re.compile(r"^\s*(Running|Doc-tests) (.*)$")


CARGO_RESULT = re.compile(
    r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored"
)


# The line tier 4 puts between its two runs' output (tier4_tests): the host
# run's above it, each device case there reported ignored, and the device
# run's (`--ignored`) below, which ran them. cargo.py's readers count a
# case once across it.
DEVICE_RUN = "--- tier 4: the device run, under the card lock ---"


def cargo_binary(running: re.Match[str]) -> str:
    """The test binary a CARGO_RUNNING line starts, as the gate names it."""
    what = running.group(2)
    # `unittests src/lib.rs (target/.../deps/fb_core-0123abcd)`
    if b := re.search(r"\(.*/([^/]+?)(-[0-9a-f]+)?\)$", what):
        what = f"{b.group(1)} {what[: b.start()].strip()}"
    return f"doc-tests {what}" if running.group(1) == "Doc-tests" else what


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
