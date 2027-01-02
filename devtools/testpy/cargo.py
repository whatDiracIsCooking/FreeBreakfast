"""The cargo half: cargo's environment and queries, tiers 1 to 3 (`link-free`),
`cargo-lint`, the pinned nightly toolchain, and libtest's lines as cargo
prints them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from .case_runner import (
    Peaks,
)
from .libtest import (
    CARGO_RESULT,
    CARGO_RUNNING,
    DEVICE_RUN,
    cargo_binary,
    libtest_outcomes,
)
from .shared import (
    REPO_ROOT,
    run_captured,
    say,
)

# The cargo half's and cargo-lint's target directory. Only link-free crates
# are built in it, so no build.rs bakes a library's path into an rpath, and a
# backend's own target directory (docs/build.md "Build and test") is left
# alone.
CARGO_TARGET_DIR = REPO_ROOT / "target" / "link-free"


# case_runner.py's word on a test binary killed at its deadline, one line
# per case still running (docs/testing.md, "The nightly").
CARGO_UNFINISHED = re.compile(
    r"^case_runner\.py: (?P<binary>\S+): past its deadline of (?P<deadline>[0-9.]+) s,"
    r" killed; still running (?P<case>.+)$"
)


# Its word on a binary that ended in time but past its leg's share of the
# deadline (NEAR_DEADLINE): a warning, never a failure.
CARGO_NEAR_DEADLINE = re.compile(
    r"^case_runner\.py: (?P<package>\S+) (?P<binary>\S+): (?P<seconds>[0-9]+) s,"
    r" (?P<percent>[0-9]+) % of its deadline of (?P<deadline>[0-9.]+) s$"
)


def cargo_unfinished_report(tag: str, log: Path, offset: int) -> tuple[str, list[str]]:
    """The cargo half's cases still running when case_runner.py killed their
    binary at its deadline, from `log` after byte `offset`: the summary
    line's `cargo-unfinished=` field and one failure each for the issue,
    each printed. Each is also a `fail` case of the record, from the
    `FAILED` line the runner prints for it. After that field,
    `cargo-near-deadline=`: each binary the runner named as near its
    deadline, printed as a warning, which fails nothing."""
    try:
        with log.open("rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
    except OSError:
        text = ""
    found = {
        f"{m['binary']}::{m['case']}": m["deadline"]
        for x in text.splitlines()
        if (m := CARGO_UNFINISHED.match(x))
    }
    names = list(found)
    failed = [
        f"cargo: {n} still running at its binary's {d} s deadline"
        for n, d in found.items()
    ]
    for f in failed:
        say(f"{tag}: {f}", log=log)
    field = f"  cargo-unfinished={','.join(names)}" if names else ""
    near = [m for x in text.splitlines() if (m := CARGO_NEAR_DEADLINE.match(x))]
    for m in near:
        say(
            f"{tag}:   warning: {m['package']} {m['binary']} took {m['seconds']} s,"
            f" {m['percent']} % of its {m['deadline']} s deadline",
            log=log,
        )
    if near:
        entries = (f"{m['package']}:{m['binary']}:{m['seconds']}" for m in near)
        field += f"  cargo-near-deadline={','.join(entries)}"
    return field, failed


class CargoError(Exception):
    """cargo cannot list the workspace or its graph."""


# Every cargo run the gates read: plain text. CI's toolchain action exports
# CARGO_TERM_COLOR=always, which wraps cargo's `Running` lines in escape codes
# that CARGO_RUNNING never matches, so the counts read 0 while every case ran.
PLAIN = {"CARGO_TERM_COLOR": "never"}


def cargo_env() -> dict[str, str]:
    return dict(os.environ, CARGO_TARGET_DIR=str(CARGO_TARGET_DIR)) | PLAIN


def cargo_cmd(sub: str, *args: str) -> list[str]:
    """`cargo <sub>` as every gate runs it: --locked, so a manifest whose
    Cargo.lock was not updated with it fails here, loudly, instead of
    resolving whatever crates.io serves today (docs/build.md, "Build and
    test"). `cargo fmt` alone is run bare: it resolves nothing and takes no
    --locked."""
    return ["cargo", sub, "--locked", *args]


def cargo_query(*args: str) -> str:
    proc = subprocess.run(
        cargo_cmd(*args),
        cwd=REPO_ROOT,
        env=cargo_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        # cargo's `error:` line, not the `help:` after it: a stale lock's
        # last line says how to regenerate it, not that it is stale.
        lines = proc.stderr.strip().splitlines()
        errors = [line for line in lines if line.startswith("error")]
        why = (errors or lines[-1:] or ["no output"])[0]
        raise CargoError(f"cargo {args[0]} exited {proc.returncode}: {why}")
    return proc.stdout


def link_free_crates() -> list[str]:
    """The workspace members that build without any native library, what
    the cargo half tests and cargo-lint lints. A member qualifies when no
    package in its own graph -- normal, dev and build edges, with its
    default features -- declares `links` from a path, not the registry:
    wwr-sys does, and so does every kernel library's -sys crate. Each member
    is resolved alone, as `cargo test -p` resolves it, so another member's
    features do not leak in. One feature set is enough: no member links a
    library only through a default feature (doc_check's
    build_doc_sorts_every_member_by_what_it_links holds that)."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1"))
    # Path packages alone: a registry crate's `links` key names no native
    # library of this tree's (rayon-core's guards against two rayons).
    linking = {
        p["name"]
        for p in meta["packages"]
        if p.get("links") and p.get("source") is None
    }
    ids = set(meta["workspace_members"])
    members = [p["name"] for p in meta["packages"] if p["id"] in ids]

    def free(name: str) -> bool:
        out = cargo_query(
            *("tree", "-p", name, "-e", "normal,dev,build"),
            *("--prefix", "none", "--format", "{p}"),
        )
        return not linking & {line.split(" ")[0] for line in out.splitlines()}

    return [m for m in members if free(m)]


class Counts(NamedTuple):
    """A cargo test run's cases by outcome."""

    passed: int = 0
    failed: int = 0
    ignored: int = 0


def cargo_blocks(
    lines: list[str], name: Callable[[re.Match[str]], str]
) -> list[tuple[str, Counts | None, float | None]]:
    """Each test binary of a cargo test run, named by `name` from its
    CARGO_RUNNING line, with its Counts and its seconds
    summed over every libtest result line under that line until the next:
    a merged doc-test binary prints two, its merged and its standalone
    doctests. The counts are None where no result line came
    (`harness = false`, or one that died), the seconds None where no result
    line carried libtest's `finished in`. Past DEVICE_RUN, tier 4's device
    run, a binary the host run above it started is the same binary: its
    passed, failed and seconds add, and its ignored are the device run's
    alone, which was handed every case the host run reported ignored."""
    out: list[tuple[str, Counts | None, float | None]] = []
    started: list[str] = []
    host: dict[str, int] | None = None
    at = -1
    for line in lines:
        if line == DEVICE_RUN:
            host = {key: i for i, key in enumerate(started)}
        elif m := CARGO_RUNNING.match(line):
            key = m.group(0).strip()
            if host is not None and key in host:
                at = host[key]
                binary, counts, seconds = out[at]
                out[at] = (binary, counts and counts._replace(ignored=0), seconds)
                continue
            out.append((name(m), None, None))
            started.append(key)
            at = len(out) - 1
        elif out and (m := CARGO_RESULT.match(line)):
            binary, counts, seconds = out[at]
            ran = [int(x) for x in m.groups()]
            counts = Counts(
                *(a + b for a, b in zip(counts or Counts(), ran, strict=True))
            )
            if took := CARGO_FINISHED.search(line):
                seconds = (seconds or 0.0) + float(took.group(1))
            out[at] = (binary, counts, seconds)
    return out


def device_lines(lines: list[str]) -> list[str]:
    """The lines of tier 4's device run in `lines`, those past DEVICE_RUN;
    every line of a run with no host run apart."""
    return lines[lines.index(DEVICE_RUN) + 1 :] if DEVICE_RUN in lines else lines


def cargo_counts(lines: list[str]) -> tuple[list[str], Counts]:
    """cargo test's output read into one line per test binary that ran a
    case, and the totals, each binary's summed
    over its result lines (cargo_blocks). A binary with no libtest result
    line (`harness = false`, or one that died) gets a line saying so, never
    a silent nothing."""
    rows: list[str] = []
    totals = Counts()
    for name, counts, _ in cargo_blocks(lines, cargo_binary):
        if counts is None:
            rows.append(f"{name}: no libtest counts (harness = false, or died)")
            continue
        totals = Counts(*(t + c for t, c in zip(totals, counts, strict=True)))
        if any(counts):
            rows.append(
                f"{name}: {counts.passed} passed, {counts.failed} failed,"
                f" {counts.ignored} ignored"
            )
    return rows, totals


# libtest's `finished in` on a binary's result line, its wall time.
CARGO_FINISHED = re.compile(r"; finished in ([0-9.]+)s\s*$")


def cargo_binary_seconds(lines: list[str]) -> list[tuple[str, float]]:
    """Each test binary's wall time from libtest's result lines (`finished
    in`, summed over them: cargo_blocks), as cargo_counts names the binary,
    slowest first."""
    times = [
        (name, seconds)
        for name, _, seconds in cargo_blocks(lines, cargo_binary)
        if seconds is not None
    ]
    return sorted(times, key=lambda t: -t[1])


def slow_line(*, fast: bool, heavy: bool = False) -> str:
    """The line beside each cargo test run's counts that says whether its
    slow cases ran (libtest counts a returned one as passed), and, where
    they did, whether its heavy ones did (`heavy`, heavy_env's run;
    docs/testing.md, "Heavy cases"): a fast run returns both."""
    if fast:
        return "slow cases skipped (FREE_BREAKFAST_FAST_TESTS=1)"
    if heavy:
        return (
            "slow cases run (no FREE_BREAKFAST_FAST_TESTS), heavy cases run"
            " (FREE_BREAKFAST_HEAVY_TESTS=1)"
        )
    return (
        "slow cases run (no FREE_BREAKFAST_FAST_TESTS), heavy cases skipped"
        " (no FREE_BREAKFAST_HEAVY_TESTS)"
    )


class CargoHalf(NamedTuple):
    """What cargo_half brings back."""

    # Its exit status: the first failing step's, else 0.
    rc: int
    # The cargo test's totals.
    counts: Counts
    # Every case the cargo test ran (cargo_cases), where it was recorded.
    cases: list[dict]


def cargo_half(
    tag: str,
    jobs: str,
    log: Path,
    *,
    fast: bool = True,
    cases: bool = False,
    peaks: Peaks | None = None,
) -> CargoHalf:
    """Tiers 1 to 3 (docs/testing.md, "What runs when"), CI's `link-free`
    job and the first half of the nightly's and coverage's cargo runs:
    `cargo test` over link_free_crates, in debug so every contract is on,
    then `cargo doc --workspace` with warnings denied over every member,
    the ones that link included, under FB_RUST_DOC_ONLY=1, which every
    build script that links reads and so links nothing (capi_dir.rs):
    rustdoc never links. Needs neither card nor library, so it
    never takes the card lock; skips, exit 0, where cargo is absent. Every
    line goes to `log`; the test counts, one line per binary that ran a case, to
    stdout too. `fast` sets FREE_BREAKFAST_FAST_TESTS, so the slow cases
    return at once (docs/testing.md, "Slow cases"); the nightly clears
    it. It brings back its exit status and the cargo test's totals; with
    `cases`, the cargo test passes CARGO_RECORD_FLAG and every case it
    ran comes back too (cargo_cases), for the nightly's record; with
    `peaks`, the cargo test runs each binary under its runner
    (case_runner.py), which times each case and measures each process."""
    if shutil.which("cargo") is None:
        say(f"{tag}: cargo not found -- the Rust toolchain lives in the container")
        say(f"{tag}: skipping the cargo half")
        return CargoHalf(0, Counts(), [])
    try:
        tested = link_free_crates()
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: cargo half: cannot list the link-free crates: {e}", err=True)
        return CargoHalf(1, Counts(), [])
    say(f"{tag}: cargo half: {len(tested)} link-free crate(s), full log -> {log}")
    say(f"{tag}:   {' '.join(tested)}")
    jflag = ["-j", jobs] if jobs else []
    steps = (
        (
            "cargo test",
            # --no-fail-fast: a failing binary leaves the rest run, so
            # every failure is reported.
            cargo_cmd("test", *jflag, "--no-fail-fast")
            + ([CARGO_RECORD_FLAG] if cases else [])
            + [a for c in tested for a in ("-p", c)],
            # The slow cases return at once (docs/testing.md, "Slow
            # cases").
            ({"FREE_BREAKFAST_FAST_TESTS": "1"} if fast else {})
            | (peaks.runner() if peaks else {}),
        ),
        (
            "cargo doc",
            cargo_cmd("doc", *jflag, "--workspace", "--no-deps"),
            {"RUSTDOCFLAGS": "-D warnings", "FB_RUST_DOC_ONLY": "1"},
        ),
    )
    counts, ran = Counts(), []
    for name, cmd, extra in steps:
        start = time.monotonic()
        env = cargo_env() | extra
        if not fast:
            env.pop("FREE_BREAKFAST_FAST_TESTS", None)
        # The heavy cases are the weekly's, whatever the shell exported.
        env.pop("FREE_BREAKFAST_HEAVY_TESTS", None)
        returncode, lines = run_captured(
            cmd, env, log, f"--- {name}: {' '.join(cmd)} ---"
        )
        if name == "cargo test":
            say(f"{tag}:   {slow_line(fast=fast)}", log=log)
            rows, counts = cargo_counts(lines)
            for row in rows:
                say(f"{tag}:   {row}", log=log)
            say(
                f"{tag}:   cargo test: {counts.passed} passed, {counts.failed} failed,"
                f" {counts.ignored} ignored",
                log=log,
            )
            if cases:
                ran = cargo_cases(lines)
        if returncode != 0:
            say(f"{tag}: cargo half FAILED: {name} exited {returncode}", err=True)
            for line in lines[-25:]:
                say(f"{tag}:   {line}", err=True)
            return CargoHalf(returncode, counts, ran)
        say(f"{tag}:   {name}: ok ({time.monotonic() - start:.0f}s)")
    return CargoHalf(0, counts, ran)


# What a recorded cargo test passes beside its arguments: each test
# executable's compiler-artifact message on stdout, which names its package,
# and the diagnostics rendered as cargo prints them anyway.
CARGO_RECORD_FLAG = "--message-format=json-render-diagnostics"


def cargo_package(package_id: str) -> str:
    """The package name in a cargo package id, in any of its spellings:
    `path+file:///…/dir#name@0.1.0`, `path+file:///…/name#0.1.0` (the
    name the directory's), or the old `name 0.1.0 (path+file:///…)`."""
    if "#" not in package_id:
        return package_id.split(" ", 1)[0]
    url, frag = package_id.split("#", 1)
    return frag.split("@", 1)[0] if "@" in frag else url.rstrip("/").rsplit("/", 1)[-1]


def cargo_messages(lines: list[str]) -> tuple[dict[str, str], list[dict]]:
    """A recorded cargo run's compiler-artifact messages (CARGO_RECORD_FLAG):
    each test executable's file name mapped to its package, and every
    message, in order."""
    packages: dict[str, str] = {}
    artifacts: list[dict] = []
    for line in lines:
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        artifacts.append(msg)
        if msg.get("executable"):
            packages[Path(msg["executable"]).name] = cargo_package(
                msg.get("package_id", "")
            )
    return packages, artifacts


def recorded_binary(running: re.Match[str], packages: dict[str, str]) -> str:
    """The test binary a CARGO_RUNNING line starts, as a record names it:
    `cargo <package> <source>`, a doc-test's `cargo <crate> doc-tests`."""
    what = running.group(2).strip()
    if running.group(1) == "Doc-tests":
        return f"cargo {what} doc-tests"
    exe = re.search(r"\(([^()]*)\)$", what)
    src = (what[: exe.start()] if exe else what).strip()
    package = packages.get(Path(exe.group(1)).name, "?") if exe else "?"
    return f"cargo {package} {src.removeprefix('unittests ')}"


def cargo_binaries(lines: list[str]) -> list[dict]:
    """Each test binary of a recorded cargo test that printed libtest's
    result line, as a record's `tier4.binaries` names it: `binary` as
    cargo_cases names it, its `package` (a doc-test's, its crate), `cases`
    run (passed and failed; the ignored are among the skips) and `seconds`,
    libtest's `finished in`, null where it printed none; both summed over
    the binary's result lines (cargo_blocks)."""
    packages = cargo_messages(lines)[0]
    return [
        {
            "binary": binary,
            "package": binary.split(" ")[1],
            "cases": counts.passed + counts.failed,
            "seconds": seconds,
        }
        for binary, counts, seconds in cargo_blocks(
            lines, lambda m: recorded_binary(m, packages)
        )
        if counts is not None
    ]


def cargo_cases(lines: list[str]) -> list[dict]:
    """Every case a recorded cargo test ran (CARGO_RECORD_FLAG among its
    arguments), as a metrics record's case: `binary` the package and the
    target's source (`cargo fb-core-gpu tests/budget_device.rs`; a doc-test's
    `cargo <crate> doc-tests`), `name` that and the case, `status` from
    libtest's outcome (an ignored case is `skip`), and `seconds` the time
    libtest printed beside it (--report-time, which the nightly's runner
    passes, case_runner.py), else null. The package comes from the
    compiler-artifact message that names the binary's executable; an
    executable no message names is `?`. A case whose outcome came on a
    later line than its name, past output libtest did not capture, is
    read as libtest_outcomes reads it. A case tier 4's host run reported
    ignored and its device run, past DEVICE_RUN, then ran is one case,
    with the device run's outcome."""
    packages = cargo_messages(lines)[0]
    cases: list[dict] = []
    skipped: dict[str, int] | None = None
    binary = None
    for line, out in libtest_outcomes(lines):
        if line == DEVICE_RUN:
            skipped = {
                c["name"]: i for i, c in enumerate(cases) if c["status"] == "skip"
            }
        elif m := CARGO_RUNNING.match(line):
            binary = recorded_binary(m, packages)
        elif binary and out:
            name, outcome, seconds = out
            case = {
                "name": f"{binary.removeprefix('cargo ')}::{name}",
                "binary": binary,
                "status": {"ok": "pass", "FAILED": "fail", "ignored": "skip"}[outcome],
                "seconds": seconds,
            }
            if skipped is not None and case["name"] in skipped:
                cases[skipped[case["name"]]] = case
            else:
                cases.append(case)
    return cases


class Tier4Run(NamedTuple):
    """What tier4_tests brings back."""

    # The test run's exit status.
    rc: int
    # Its output.
    lines: list[str]
    # Every case it reported ignored, and every tier-5 case the --skip
    # filtered out with one device visible, as cargo_skips names them.
    ignored: list[str]
    # device_probe's line.
    seen: str
    # The listing's exit status when it failed, else 0.
    listed: int
    # The wall time of the run under the card lock: the device run's, or
    # the one run's where no host run is made apart.
    seconds: float
    # How many devices wwr saw (device_probe).
    devices: int = 0
    # The judged cases the run re-timed, each with its time `again`.
    retimed: tuple[dict, ...] = ()
    # The host run's wall time, outside the card lock; 0 with none.
    host_seconds: float = 0.0
    # The one-thread seconds of the host cases of a binary over its budget,
    # by recorded name (retime_host).
    host_times: dict[str, float] | None = None


FMT_NO_PIN = "docker/Dockerfile.base names no ARG RUST_NIGHTLY, the format's toolchain"


def fmt_check_cmd() -> list[str] | None:
    """`cargo +<pin> fmt --all --check`, or None where the tree names no
    pin. rustfmt.toml's import options are unstable, which only a nightly
    rustfmt reads, so the pin is the checkout's own (pinned_nightly), never
    the environment's: the format is the tree's, and a container built
    before a date moved must fail on the missing toolchain, not pass on the
    old one."""
    pin = pinned_nightly()
    return ["cargo", f"+{pin}", "fmt", "--all", "--check"] if pin else None


def rustfmt_unavailable(fmt: list[str]) -> str | None:
    """Why the pinned toolchain cannot format here, with the command that
    mends it, or None. An image built before the pin carried rustfmt has
    the toolchain and not the component."""
    pin = fmt[1].removeprefix("+")
    proc = subprocess.run(
        [*fmt[:3], "--version"], capture_output=True, text=True, check=False
    )
    if proc.returncode == 0:
        return None
    return (
        f"rustfmt is not installed for the pinned toolchain {pin}: run `rustup"
        f" toolchain install {pin} --profile minimal --component rustfmt` (the"
        " image carries it once rebuilt: `devtools/devcontainer.sh rebuild` on"
        " the host)"
    )


def cmd_cargo_lint(*, fmt_only: bool = False) -> int:
    """CI's Rust lint: `cargo +<pin> fmt --all --check` (fmt_check_cmd),
    `cargo clippy --workspace --all-targets -D warnings` and `cargo check
    --workspace --lib --bins` over every member, the ones that link
    included, under FB_RUST_DOC_ONLY=1: every build script that links reads
    it and links nothing (capi_dir.rs), and a check build never links, so no
    CMake build is needed. The check is the shipped build's: clippy's test
    targets turn on the dev-dependencies' `test-support` features, under
    which a library's call of a test build's item compiles. It comes second,
    in clippy's target directory, to reuse the dependencies clippy checked.
    `fmt_only`: the format check alone, the commit hook's mirror of it,
    which takes seconds."""
    if shutil.which("cargo") is None:
        say("cargo-lint: cargo not found -- skipped (the toolchain is the container's)")
        return 0
    fmt = fmt_check_cmd()
    if fmt is None:
        say(f"cargo-lint: {FMT_NO_PIN}", err=True)
        return 1
    say(f"--- {' '.join(fmt)} ---")
    if why := rustfmt_unavailable(fmt):
        say(f"cargo-lint: {why}", err=True)
        return 1
    rc = subprocess.run(fmt, cwd=REPO_ROOT, env=cargo_env(), check=False).returncode
    if fmt_only:
        return rc
    clippy = cargo_cmd("clippy", "--workspace", "--all-targets", "--", "-D", "warnings")
    env = cargo_env() | {"FB_RUST_DOC_ONLY": "1"}
    for cmd in (clippy, cargo_cmd("check", "--workspace", "--lib", "--bins")):
        say(f"--- {' '.join(cmd)} ---")
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=False)
        rc = rc or proc.returncode
    return rc


# The link-free command's log: beside its target directory, not in
# SLOW_TIER_REPORTS, since CI reads no config.sh.
LINK_FREE_LOG = REPO_ROOT / "target" / "link-free.log"


def cmd_link_free() -> int:
    """CI's `link-free` job: tiers 1 to 3 (cargo_half) over the link-free
    crates, the slow cases returning at once, the full log in LINK_FREE_LOG.
    Skips where cargo is absent, as cargo_half does, but not under CI (`CI`
    set, as every CI runner sets it): there a missing toolchain is a
    failure, never a green job that tested nothing. For the same reason a
    run that counts no case at all fails: the output was not read."""
    if shutil.which("cargo") is None and os.environ.get("CI"):
        say("link-free: cargo not found under CI -- the job installs none", err=True)
        return 1
    LINK_FREE_LOG.parent.mkdir(parents=True, exist_ok=True)
    LINK_FREE_LOG.write_text("")
    rc, counts, _ = cargo_half("link-free", "", LINK_FREE_LOG)
    if rc == 0 and shutil.which("cargo") and sum(counts) == 0:
        say(
            "link-free: cargo test counted no case -- its output was not read"
            f" (see {LINK_FREE_LOG})",
            err=True,
        )
        rc = 1
    say(f"test.py link-free {'PASS' if rc == 0 else f'FAIL(rc={rc})'}")
    return rc


TEST_FAILED = re.compile(r"^test (.+?) \.\.\. FAILED$")


def cargo_failed(lines: list[str]) -> list[str]:
    """Every case cargo test reported FAILED, as `<binary>: <case>`."""
    failed = []
    name = "?"
    for line in lines:
        if m := CARGO_RUNNING.match(line):
            name = cargo_binary(m)
        elif m := TEST_FAILED.match(line):
            failed.append(f"{name}: {m.group(1)}")
    return failed


def rust_nightly() -> str | None:
    """The pinned nightly toolchain Miri and ASan run on: FB_RUST_NIGHTLY,
    which the image sets, else the checkout's pin (as doctor.sh reads it)."""
    return os.environ.get("FB_RUST_NIGHTLY") or pinned_nightly()


def pinned_nightly() -> str | None:
    """docker/Dockerfile.base's ARG RUST_NIGHTLY: the one place the pinned
    nightly toolchain is written down, for the weekly's sanitizers and the
    format check alike."""
    try:
        text = (REPO_ROOT / "docker" / "Dockerfile.base").read_text()
    except OSError:
        return None
    m = re.search(r"^ARG RUST_NIGHTLY=(\S+)$", text, re.MULTILINE)
    return m.group(1) if m else None
