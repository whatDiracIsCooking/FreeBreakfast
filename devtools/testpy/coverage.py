"""`coverage`: the instrumented run, its LCOV report and table, and the floors it
is held to (docs/testing.md, "Coverage").
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    CargoError,
    Tier4Run,
    cargo_counts,
    cargo_query,
    link_free_crates,
    slow_line,
)
from .shared import (
    REPO_ROOT,
    _git,
    auto_preset,
    backend_of_preset,
    heavy_env,
    load_metrics,
    report_dir_of,
    run_captured,
    say,
    tree_rev,
    tree_rev_header,
)
from .tier4 import (
    Tier4Calls,
    build_library,
    cargo_skips,
    tier4_tests,
    toolchain_unavailable,
)

# The coverage run (docs/testing.md, "Coverage"): line coverage from
# cargo-llvm-cov, merged over tiers 1 to 3 and tier 4, per crate. Its
# exclusions are one list, each with its reason.
COVERAGE_EXCLUDE = REPO_ROOT / "devtools" / "coverage_exclude.toml"


# The test command before its crates, run under coverage_env's environment
# (no report per run: the two runs' profiles are merged by one `report`),
# every test binary run to its end, so one failing case does not leave the
# rest of the crates unmeasured.
COVERAGE_TEST = ("test", "--locked", "--no-fail-fast")


# LLVM's continuous mode: `%c` in LLVM_PROFILE_FILE has each process map
# its counters onto its profile as it runs, so a child that ends in
# abort() (a death test's) leaves the lines it reached, where the default
# writes the profile only at a clean exit. On Linux it needs the counters
# relocated at run time, a flag of the instrumented crates' own.
CONTINUOUS_PROFILE = "%c"


CONTINUOUS_RUSTFLAGS = "-Cllvm-args=-runtime-counter-relocation"


# cargo-llvm-cov's wrapper's flags for the instrumented crates, the unit
# separator between them.
LLVM_COV_RUSTFLAGS = "__CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS"


SHOW_ENV_LINE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


LCOV_FILE = re.compile(r"^SF:(.*)$")


LCOV_LINES = re.compile(r"^L([FH]):(\d+)$")


def coverage_target(backend: str) -> Path:
    """The instrumented builds' own target directory, so an instrumented
    artifact never lands in the gates' (target/link-free, target/<backend>)
    and no gate rebuilds after a coverage run."""
    return REPO_ROOT / "target" / f"coverage-{backend}"


def coverage_env(lines: list[str]) -> dict[str, str]:
    """`cargo llvm-cov show-env`'s output (`lines`; any line not `NAME=value`,
    its `info:` notes, ignored) as the environment it names, set for LLVM's
    continuous mode: `%c` before LLVM_PROFILE_FILE's `.profraw`, and
    CONTINUOUS_RUSTFLAGS after the wrapper's flags (LLVM_COV_RUSTFLAGS), so
    the workspace's crates alone are built with it. cargo-llvm-cov 0.9.2
    has no flag for either. Raises ValueError when the output names no
    profile ending `.profraw` or no wrapper flags."""
    env: dict[str, str] = {}
    for line in lines:
        if SHOW_ENV_LINE.match(line):
            name, _, value = shlex.split(line)[0].partition("=")
            env[name] = value
    profile = env.get("LLVM_PROFILE_FILE", "")
    if not profile.endswith(".profraw") or LLVM_COV_RUSTFLAGS not in env:
        raise ValueError(
            "cargo llvm-cov show-env named no LLVM_PROFILE_FILE ending .profraw"
            f" and {LLVM_COV_RUSTFLAGS}: {env}"
        )
    env["LLVM_PROFILE_FILE"] = profile.removesuffix(".profraw") + (
        f"{CONTINUOUS_PROFILE}.profraw"
    )
    env[LLVM_COV_RUSTFLAGS] += f"\x1f{CONTINUOUS_RUSTFLAGS}"
    return env


def coverage_excludes(
    path: Path = COVERAGE_EXCLUDE, kind: str = "exclude"
) -> list[dict[str, str]]:
    """The exclusions file's entries of `kind`, the files' (`exclude`) or
    the lines' (`exclude_line`), each a `pattern` and its `reason`. Raises
    ValueError on an entry without either, a pattern Python cannot
    compile, or a file with no files' list or with anything but the two."""
    try:
        doc = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ValueError(f"{path}: {e}") from e
    if not doc.get("exclude") or not set(doc) <= {"exclude", "exclude_line"}:
        raise ValueError(
            f"{path}: one [[exclude]] list and one [[exclude_line]] list,"
            " and nothing else"
        )
    for e in [*doc["exclude"], *doc.get("exclude_line", [])]:
        if set(e) != {"pattern", "reason"} or not all(
            isinstance(v, str) and v.strip() for v in e.values()
        ):
            raise ValueError(f"{path}: {e!r} is not a pattern with its reason")
        try:
            re.compile(e["pattern"])
        except re.error as err:
            raise ValueError(f"{path}: {e['pattern']!r}: {err}") from err
    return doc.get(kind, [])


def coverage_regex(root: Path, patterns: list[str]) -> str:
    """The exclusions as one --ignore-filename-regex: llvm-cov matches a
    file's absolute path, so each repo-relative pattern is anchored at
    `root`. The root is escaped by hand, character by character, as POSIX
    extended syntax reads it (Python's re.escape writes escapes ERE leaves
    undefined)."""
    special = set(".[]()*+?{}|^$\\")
    anchored = "".join(f"\\{c}" if c in special else c for c in str(root))
    return f"^{anchored}/({'|'.join(patterns)})"


def lcov_filter(
    text: str, patterns: list[str], read: Callable[[str], str] | None = None
) -> tuple[str, dict[str, int]]:
    """An LCOV report rewritten with the lines' exclusions (`patterns`,
    each matched against a source line's whole text, stripped) left out:
    each file's DA line for a line one matches dropped, and its LF and LH
    counted from the DA lines left (lines found, and found with a count
    above zero), so the report and the table read from it agree. llvm-cov's
    own LF and LH are its per-function summary's, which can count a line
    in more than one function, or a generic one's by one instantiation; a
    DA line is the line once, its count merged over every instantiation.
    Also each file's number of lines dropped. A file `read` (its path to
    its text; the file on disk by default) cannot give is counted whole."""
    leave = re.compile("|".join(f"(?:{p})" for p in patterns)) if patterns else None
    out: list[str] = []
    dropped: dict[str, int] = {}
    source: list[str] = []
    name = None
    found = hit = 0
    for line in text.splitlines():
        if m := LCOV_FILE.match(line):
            name, found, hit = m.group(1), 0, 0
            try:
                source = (read or (lambda p: Path(p).read_text()))(name).splitlines()
            except (OSError, UnicodeDecodeError):
                source = []
            dropped[name] = 0
        elif name is not None and line.startswith("DA:"):
            number, count = (int(f) for f in line[3:].split(",")[:2])
            code = source[number - 1].strip() if number <= len(source) else None
            if leave is not None and code is not None and leave.fullmatch(code):
                dropped[name] += 1
                continue
            found += 1
            hit += count > 0
        elif name is not None and LCOV_LINES.match(line):
            continue
        elif line == "end_of_record" and name is not None:
            out += [f"LF:{found}", f"LH:{hit}"]
            name = None
        out.append(line)
    return "\n".join(out) + "\n", dropped


def lcov_files(text: str) -> dict[str, tuple[int, int]]:
    """An LCOV report's (lines found, lines hit) per source file."""
    files: dict[str, tuple[int, int]] = {}
    name = None
    found = hit = 0
    for line in text.splitlines():
        if m := LCOV_FILE.match(line):
            name, found, hit = m.group(1), 0, 0
        elif (m := LCOV_LINES.match(line)) and name is not None:
            if m.group(1) == "F":
                found = int(m.group(2))
            else:
                hit = int(m.group(2))
        elif line == "end_of_record" and name is not None:
            old = files.get(name, (0, 0))
            files[name] = (old[0] + found, old[1] + hit)
            name = None
    return files


def coverage_table(
    files: dict[str, tuple[int, int]],
    root: Path,
    members: dict[str, str],
    patterns: list[str],
) -> tuple[dict[str, dict[str, int]], list[str]]:
    """The per-crate table: each member (`members`, its directory relative
    to `root` with a trailing slash, to its name) with the lines found and
    hit in the files it holds, the exclusions (`patterns`, from the path's
    start) left out. Every member is a row, a crate no test binary compiled
    with none. Also, sorted, every file no member holds that the exclusions
    do not cover, which the table cannot place."""
    leave = re.compile("|".join(f"(?:{p})" for p in patterns)) if patterns else None
    crates = {name: {"count": 0, "covered": 0} for name in sorted(members.values())}
    stray = []
    for path, (found, hit) in sorted(files.items()):
        try:
            rel = Path(path).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            stray.append(path)
            continue
        if leave is not None and leave.match(rel):
            continue
        owner = max((d for d in members if rel.startswith(d)), key=len, default=None)
        if owner is None:
            stray.append(rel)
            continue
        row = crates[members[owner]]
        row["count"] += found
        row["covered"] += hit
    return crates, stray


def percent(row: dict[str, int]) -> str:
    """A row's line coverage, one decimal; `-` with no line to cover."""
    return f"{100.0 * row['covered'] / row['count']:.1f}%" if row["count"] else "-"


def coverage_rows(crates: dict[str, dict[str, int]]) -> list[str]:
    """The table as printed: a row per crate, then the total."""
    total = {k: sum(c[k] for c in crates.values()) for k in ("count", "covered")}
    width = max([len(n) for n in crates] + [len("total")])
    rows = [
        f"{name:<{width}}  {row['covered']:>7}/{row['count']:<7} {percent(row):>6}"
        for name, row in crates.items()
    ]
    rows.append(
        f"{'total':<{width}}  {total['covered']:>7}/{total['count']:<7}"
        f" {percent(total):>6}"
    )
    return rows


def members_dirs() -> dict[str, str]:
    """Each workspace member's directory, repo-relative with a trailing
    slash, to its package name, from `cargo metadata`."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1", "--no-deps"))
    root = Path(meta["workspace_root"])
    ids = set(meta["workspace_members"])
    return {
        f"{Path(p['manifest_path']).parent.relative_to(root).as_posix()}/": p["name"]
        for p in meta["packages"]
        if p["id"] in ids
    }


def tool_version(cmd: list[str]) -> str | None:
    """A tool's `--version` line, or None."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() or None if proc.returncode == 0 else None


class CoverageRun(NamedTuple):
    """What a coverage run brings back for the summary and the record."""

    # 0; 1 when a test failed or no report was written; 2 when it could
    # not run at all.
    rc: int
    # The crates tier 4 ran over.
    tier4: list[str]
    # Per crate, {count, covered}; empty when no report was written.
    crates: dict[str, dict[str, int]]
    # Every case that did not run, either tier, with its reason.
    skipped: list[str]
    # The merged report, or None.
    report: Path | None


class CoveragePlan(NamedTuple):
    """What a coverage run covers and leaves out."""

    # Each member's directory, to its name (members_dirs).
    members: dict[str, str]
    # The link-free crates tiers 1 to 3 test, and the crates tier 4 does.
    free: list[str]
    linking: list[str]
    # The exclusions file's file patterns, and its line patterns.
    patterns: list[str]
    line_patterns: list[str]


def coverage_plan(tag: str, only: list[str] | None) -> CoveragePlan | None:
    """The run's crates, each in its tier (of `only`'s, those in each), and
    the exclusions file's patterns; None, with the reason said, where they
    cannot be read, `only` names no member, or tier 4 cannot be built."""
    try:
        excludes = coverage_excludes()
        line_excludes = coverage_excludes(kind="exclude_line")
        free = link_free_crates()
        members = members_dirs()
        linking = sorted(set(members.values()) - set(free))
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: coverage: {e}", err=True)
        return None
    if only:
        if unknown := sorted(set(only) - set(members.values())):
            say(f"{tag}: coverage: no workspace member is named {unknown}", err=True)
            return None
        free = sorted(set(free) & set(only))
        linking = sorted(set(linking) & set(only))
    if linking and (why := toolchain_unavailable()):
        say(f"{tag}: {why} -- tier 4 cannot be built", err=True)
        return None
    return CoveragePlan(
        members=members,
        free=free,
        linking=linking,
        patterns=[e["pattern"] for e in excludes],
        line_patterns=[e["pattern"] for e in line_excludes],
    )


def coverage_instrument(
    tag: str, backend: str, env: dict[str, str], *, tier4: bool, jobs: str, log: Path
) -> tuple[int, dict[str, str]]:
    """`env` set for an instrumented run in continuous mode (coverage_env),
    the last run's profiles cleaned, and, for `tier4`, the library built:
    0 and that environment, or the run's exit status where a step failed,
    said."""
    rc, lines = run_captured(["cargo", "llvm-cov", "show-env"], env, log)
    try:
        if rc:
            raise ValueError(f"cargo llvm-cov show-env exited {rc}")
        env = env | coverage_env(lines)
    except ValueError as e:
        say(f"{tag}: coverage: {e}", err=True, log=log)
        return 2, env
    say(
        f"{tag}:   continuous mode: LLVM_PROFILE_FILE={env['LLVM_PROFILE_FILE']},"
        f" {CONTINUOUS_RUSTFLAGS}",
        log=log,
    )
    # The last run's profiles go, and the workspace's instrumented
    # artifacts with them; the dependencies' stay built.
    rc, _ = run_captured(["cargo", "llvm-cov", "clean", "--workspace"], env, log)
    if rc:
        say(f"{tag}: coverage: cargo llvm-cov clean exited {rc}", err=True, log=log)
        return 1, env
    if tier4 and build_library(tag, backend, jobs, log):
        return 1, env
    return 0, env


def coverage_tests(
    tag: str,
    cfg: dict[str, str],
    backend: str,
    plan: CoveragePlan,
    env: dict[str, str],
    jobs: str,
    log: Path,
) -> tuple[int, list[str]]:
    """The two instrumented test runs, tiers 1 to 3 and then tier 4 on the
    card, each with its counts said: the run's exit status, 1 where a test
    run failed, and every case that did not run, with its reason, said."""
    jflag = ["-j", jobs] if jobs else []
    test = ["cargo", *COVERAGE_TEST, *jflag]
    rc13, skipped = 0, []
    if plan.free:
        start = time.monotonic()
        rc13, lines = run_captured(
            [*test, *(a for c in plan.free for a in ("-p", c))], env, log
        )
        rows, totals = cargo_counts(lines)
        for row in rows:
            say(f"{tag}:   {row}", log=log)
        say(
            f"{tag}:   tiers 1 to 3: {totals.passed} passed, {totals.failed} failed,"
            f" {totals.ignored} ignored ({time.monotonic() - start:.0f}s)",
            log=log,
        )
        skipped = [f"tiers 1-3 {s}" for s in cargo_skips(lines)]
    run = Tier4Run(0, [], [], "tier 4 not run", 0, 0.0)
    if plan.linking:
        selected = [a for c in plan.linking for a in ("-p", c)]
        calls = Tier4Calls(env, [*test, *selected], [*test, *selected])
        run = tier4_tests(tag, cfg, backend, calls, log)
        rows, totals = cargo_counts(run.lines)
        for row in rows:
            say(f"{tag}:   {row}", log=log)
        say(
            f"{tag}:   tier 4: {totals.passed} passed, {totals.failed} failed,"
            f" {totals.ignored} ignored ({run.seconds:.0f}s)",
            log=log,
        )
        skipped += [f"tier 4 {s}" for s in run.ignored]
    say(
        f"{tag}: coverage skipped {len(skipped)} case(s) ({run.seen}):"
        if skipped
        else f"{tag}: coverage skipped: none",
        log=log,
    )
    for s in skipped:
        say(f"{tag}:   skipped {s}", log=log)
    rc = 1 if (rc13 or run.rc or run.listed) else 0
    if rc:
        say(
            f"{tag}: coverage: a test run failed (tiers 1-3 exited {rc13},"
            f" tier 4 {run.rc}); the report is still written",
            err=True,
            log=log,
        )
    return rc, skipped


def coverage_export(
    tag: str, plan: CoveragePlan, env: dict[str, str], out: Path, log: Path
) -> tuple[dict[str, dict[str, int]], Path] | None:
    """The runs' profiles merged into one LCOV report in `out`, its lines
    left out (lcov_filter), and the per-crate table said and written: the
    table and the filtered report's path, or None, said, where `cargo
    llvm-cov report` wrote none."""
    raw = out / "llvm-cov.lcov"
    report = [
        *("cargo", "llvm-cov", "report", "--lcov", "--output-path", str(raw)),
        *("--ignore-filename-regex", coverage_regex(REPO_ROOT, plan.patterns)),
    ]
    rrc, _ = run_captured(report, env, log)
    if rrc or not raw.is_file():
        say(f"{tag}: coverage: cargo llvm-cov report exited {rrc}", err=True, log=log)
        return None
    text, dropped = lcov_filter(raw.read_text(), plan.line_patterns)
    lcov = out / "coverage.lcov"
    lcov.write_text(text)
    crates, stray = coverage_table(
        lcov_files(text), REPO_ROOT, plan.members, plan.patterns
    )
    for path in stray:
        say(f"{tag}: coverage: {path} is in no member, and not excluded", log=log)
    left, _ = coverage_table(
        {p: (n, 0) for p, n in dropped.items()}, REPO_ROOT, plan.members, plan.patterns
    )
    say(
        f"{tag}: coverage: lines the line exclusions left out:"
        f" {sum(r['count'] for r in left.values())}"
        + "".join(f", {c} {r['count']}" for c, r in left.items() if r["count"]),
        log=log,
    )
    say(f"{tag}: line coverage, merged over tiers 1 to 4 -> {lcov}", log=log)
    table = coverage_rows(crates)
    for row in table:
        say(f"{tag}:   {row}", log=log)
    (out / "table.txt").write_text("\n".join(table) + "\n")
    return crates, lcov


def coverage_run(
    tag: str,
    cfg: dict[str, str],
    preset: str,
    only: list[str] | None,
    jobs: str,
    log: Path,
) -> CoverageRun:
    """The coverage run (docs/testing.md, "Coverage"): tiers 1 to 3 (the
    link-free crates) and then tier 4 (every crate that links, on
    `preset`'s card under its lock), or of `only`'s crates those in each
    tier (a tier none is in does not run), the gates' commands
    instrumented under `cargo llvm-cov show-env`'s environment set for
    continuous mode (coverage_env), so a child that aborts still counts,
    in debug, without FREE_BREAKFAST_FAST_TESTS and with
    FREE_BREAKFAST_HEAVY_TESTS (heavy_env), so the slow cases run as the
    nightly's cargo half runs them and the heavy ones as the weekly's heavy
    leg does, built in
    coverage_target; the two runs' profiles merged
    by one `cargo llvm-cov report` into one LCOV report beside `log`
    (`<log>.coverage/llvm-cov.lcov`), the exclusions file's files left
    out, and that report rewritten with its lines left out too
    (lcov_filter, `<log>.coverage/coverage.lcov`, which the table reads);
    then the per-crate table, the lines left out per crate, and every case
    that did not run, with its reason, printed. A failing test still yields
    the report, and fails the run."""
    fail = CoverageRun(2, [], {}, [], None)
    backend = backend_of_preset(preset, cfg)
    if shutil.which("cargo-llvm-cov") is None:
        say(f"{tag}: cargo-llvm-cov not found -- it lives in the container", err=True)
        return fail
    plan = coverage_plan(tag, only)
    if plan is None:
        return fail
    free, linking = plan.free, plan.linking
    build = REPO_ROOT / f"build-{backend}"
    # Every case, the slow ones included (docs/testing.md, "Coverage"):
    # the push-budget trims put device cases behind fast_tests(), and a
    # line only they reach is still tested, by the nightly; and the heavy
    # ones ("Heavy cases"), by the weekly, whose coverage leg this is.
    env = dict(
        heavy_env(),
        CARGO_TARGET_DIR=str(coverage_target(backend)),
        FB_RUST_BUILD_DIR=str(build),
    )
    out = log.with_suffix(".coverage")
    out.mkdir(parents=True, exist_ok=True)
    say(
        f"{tag}: coverage on the {backend} card: tiers 1 to 3 over"
        f" {len(free)} crate(s), tier 4 over {len(linking)}, in"
        f" {coverage_target(backend)}, log -> {log}"
    )
    if only:
        say(f"{tag}:   tiers 1 to 3: {' '.join(free) or 'not run'}", log=log)
    say(f"{tag}:   tier 4: {' '.join(linking) or 'not run'}", log=log)
    say(f"{tag}:   {slow_line(fast=False, heavy=True)}", log=log)
    rc, env = coverage_instrument(
        tag, backend, env, tier4=bool(linking), jobs=jobs, log=log
    )
    if rc:
        return fail._replace(rc=rc)
    rc, skipped = coverage_tests(tag, cfg, backend, plan, env, jobs, log)
    exported = coverage_export(tag, plan, env, out, log)
    if exported is None:
        return CoverageRun(1, linking, {}, skipped, None)
    crates, lcov = exported
    return CoverageRun(rc, linking, crates, skipped, lcov)


def coverage_record(
    run: CoverageRun,
    *,
    cfg: dict[str, str],
    backend: str,
    preset: str,
    started: str,
    finished: str,
) -> dict:
    """The run's `coverage` record (metrics.py's COVERAGE_FIELDS)."""
    metrics = load_metrics()
    return {
        "schema": metrics.COVERAGE_SCHEMA,
        "kind": "coverage",
        "started": started,
        "finished": finished,
        "host": metrics.host_name(cfg["METRICS_HOST"]),
        "commit": _git(REPO_ROOT, "rev-parse", "HEAD"),
        "backend": backend,
        "preset": preset,
        "toolchain": {
            "rustc": tool_version(["rustc", "--version"]),
            "cargo-llvm-cov": tool_version(["cargo", "llvm-cov", "--version"]),
        },
        "tier4": run.tier4,
        "excluded": [e["pattern"] for e in coverage_excludes()],
        "excluded_lines": [
            e["pattern"] for e in coverage_excludes(kind="exclude_line")
        ],
        "lines": {
            k: sum(c[k] for c in run.crates.values()) for k in ("count", "covered")
        },
        "crates": run.crates,
        "skipped": run.skipped,
        "result": "pass" if run.rc == 0 else "fail",
    }


def coverage_summary(run: CoverageRun) -> str:
    """The run's summary-line field, `coverage=NN.N%` over every crate, or
    `coverage=none` with no report."""
    if not run.crates:
        return "  coverage=none"
    total = {k: sum(c[k] for c in run.crates.values()) for k in ("count", "covered")}
    return f"  coverage={percent(total)}"


# The committed floors (docs/testing.md, "Coverage"): each crate's line
# coverage and the total's high-water mark, at most one decimal and never
# under LEAST_FLOOR, raised by the PR that raises the number and lowered
# only with a reason on the entry. A number under LEAST_FLOOR fails the
# run; one 0.1 % or more under its mark is a warning. A crate with no
# line to count is `exempt`, with why, instead of under a floor below
# the least.
COVERAGE_FLOOR = REPO_ROOT / "devtools" / "coverage_floor.toml"


LEAST_FLOOR = 95.0


def nonempty_text(where: str, entry: dict, key: str) -> None:
    """`entry[key]`, when present, is text with something in it. Raises
    ValueError."""
    text = entry.get(key)
    if text is not None and not (isinstance(text, str) and text.strip()):
        raise ValueError(f"{where}: an empty {key}")


def floor_entry(
    where: str, entry: object, least: float, *, exempt: bool = True
) -> dict:
    """One floor entry, checked: a `floor` from `least` to 100 with at most
    one decimal and an optional non-empty `reason`; or, where `exempt` is
    allowed, a non-empty `exempt` saying why the crate has no floor and
    nothing else. Raises ValueError."""
    if exempt and isinstance(entry, dict) and "exempt" in entry:
        if set(entry) != {"exempt"}:
            raise ValueError(f"{where}: an exempt entry has its reason alone")
        nonempty_text(where, entry, "exempt")
        return entry
    if not isinstance(entry, dict) or not set(entry) <= {"floor", "reason"}:
        raise ValueError(f"{where}: {entry!r} is not a floor and its reason")
    floor = entry.get("floor")
    if (
        isinstance(floor, bool)
        or not isinstance(floor, int | float)
        or not 0 <= floor <= 100
        or abs(floor * 10 - round(floor * 10)) > 1e-9
    ):
        raise ValueError(f"{where}: floor {floor!r} is not 0 to 100, one decimal")
    if round(floor * 10) < round(least * 10):
        raise ValueError(
            f"{where}: floor {floor:.1f} is under {least:.1f}, the least a floor"
            " may be (a crate with no line to count is `exempt`, with why)"
        )
    nonempty_text(where, entry, "reason")
    return entry


def coverage_floors(
    text: str, where: str = "coverage_floor.toml", least: float = LEAST_FLOOR
) -> dict:
    """The floors file's text, read and checked: `{"total": entry,
    "crates": {name: entry}}`, each entry a `floor` no lower than `least`
    (LEAST_FLOOR; 0 reads a version from before it) and an optional
    `reason`, or a crate's `exempt`. Raises ValueError on anything else."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{where}: {e}") from e
    if set(doc) != {"total", "crates"} or not isinstance(doc["crates"], dict):
        raise ValueError(f"{where}: a [total] and a [crates] table, and nothing else")
    return {
        "total": floor_entry(f"{where}: total", doc["total"], least, exempt=False),
        "crates": {
            name: floor_entry(f"{where}: {name}", e, least)
            for name, e in doc["crates"].items()
        },
    }


def under_floor(row: dict[str, int], floor: float) -> bool:
    """Whether a row's line coverage is under `floor`, exactly: covered /
    count against the floor's tenths, in integers. A row with no line to
    count is under no floor."""
    return (
        bool(row["count"]) and row["covered"] * 1000 < round(floor * 10) * row["count"]
    )


def under_mark(row: dict[str, int], mark: float) -> bool:
    """Whether a row's line coverage is 0.1 % or more under its high-water
    `mark`, exactly: covered / count at or under the mark less a tenth, in
    integers. A row with no line to count is under no mark."""
    return (
        bool(row["count"])
        and row["covered"] * 1000 <= (round(mark * 10) - 1) * row["count"]
    )


def floor_of(row: dict[str, int]) -> float:
    """The floor a row would set: its coverage rounded down to 0.1 %."""
    return row["covered"] * 1000 // row["count"] / 10 if row["count"] else 0.0


def coverage_floor_check(
    crates: dict[str, dict[str, int]], floors: dict
) -> tuple[list[str], list[str], list[str]]:
    """A run's table against the floors: what fails (a crate or the total
    under LEAST_FLOOR, a measured crate with no entry, an entry with no
    crate measured, an exempt crate with a line to count); apart, what
    warns (a crate or the total 0.1 % or more under its entry, its
    high-water mark, and not under LEAST_FLOOR), which fails nothing; and
    each mark the run would raise (its number rounded down to 0.1 % above
    the mark), which fails nothing."""
    under: list[str] = []
    warn: list[str] = []
    raise_: list[str] = []
    total = {k: sum(c[k] for c in crates.values()) for k in ("count", "covered")}
    rows = [("total", total, floors["total"])]
    for name, row in crates.items():
        if name not in floors["crates"]:
            under.append(f"{name} has no floor ({percent(row)} measured)")
            continue
        rows.append((name, row, floors["crates"][name]))
    under += [
        f"{name} has a floor and was not measured: no such crate"
        for name in sorted(set(floors["crates"]) - set(crates))
    ]
    for name, row, entry in rows:
        tally = f"{percent(row)} ({row['covered']}/{row['count']})"
        if "exempt" in entry:
            if row["count"]:
                under.append(
                    f"{name} is exempt ({entry['exempt']}) but has {row['count']}"
                    f" lines ({tally}): give it a floor of {LEAST_FLOOR:.1f}% or more"
                )
            continue
        if under_floor(row, LEAST_FLOOR):
            under.append(
                f"{name} {tally} is under {LEAST_FLOOR:.1f}%, the least"
                f" (its mark {entry['floor']:.1f}%)"
            )
        elif under_mark(row, entry["floor"]):
            warn.append(f"{name} {tally} is under its mark {entry['floor']:.1f}%")
        elif floor_of(row) > entry["floor"]:
            raise_.append(
                f"{name} {tally}: its floor {entry['floor']:.1f}% can rise to"
                f" {floor_of(row):.1f}%"
            )
    return under, warn, raise_


def coverage_floor_report(
    tag: str, crates: dict[str, dict[str, int]], log: Path | None
) -> tuple[list[str], str]:
    """A run's table held to COVERAGE_FLOOR, printed: every failure, every
    warning, then every floor the run would raise. The failures, and the
    summary-line field `coverage-floor=pass` or `coverage-floor=FAIL(N)`,
    with ` warn(M)` after it when M numbers are under their marks."""
    try:
        floors = coverage_floors(COVERAGE_FLOOR.read_text(), str(COVERAGE_FLOOR))
    except (OSError, ValueError) as e:
        under, warn, raise_ = [str(e)], [], []
    else:
        under, warn, raise_ = coverage_floor_check(crates, floors)
    say(
        f"{tag}: coverage floor: {len(under)} under {LEAST_FLOOR:.1f}%,"
        f" {len(warn)} under their marks ({COVERAGE_FLOOR.name})",
        err=bool(under),
        log=log,
    )
    for u in under:
        say(f"{tag}:   UNDER {u}", err=True, log=log)
    for w in warn:
        say(f"{tag}:   WARNING {w}", log=log)
    for r in raise_:
        say(f"{tag}:   raise {r}", log=log)
    field = f"  coverage-floor=FAIL({len(under)})" if under else "  coverage-floor=pass"
    return under, field + (f" warn({len(warn)})" if warn else "")


def floor_lowerings(old: dict, new: dict) -> list[str]:
    """Every floor `new` (coverage_floors) lowers from `old` without a
    reason: a lowered entry needs a `reason`, and not the one it already
    had. An entry gone or added is no lowering (the weekly holds the
    entries to the workspace's members), and neither is one made or
    unmade exempt (the weekly fails an exempt crate with a line)."""
    pairs = [("total", old["total"], new["total"])] + [
        (name, old["crates"][name], e)
        for name, e in new["crates"].items()
        if name in old["crates"]
        and "exempt" not in e
        and "exempt" not in old["crates"][name]
    ]
    return [
        f"{name}: floor {was['floor']:.1f} -> {now['floor']:.1f} with no new reason"
        for name, was, now in pairs
        if round(now["floor"] * 10) < round(was["floor"] * 10)
        and (not now.get("reason") or now.get("reason") == was.get("reason"))
    ]


def cmd_coverage(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """`test.py coverage` by hand: the run, logged to
    <report>/coverage-<stamp>-<rev>-<preset>.log with its report beside it,
    and its result line appended to <report>/summary.log. Records nothing:
    the weekly's run is the series."""
    tag = "coverage"
    preset = args.preset or "default"
    if preset == "auto":
        preset = auto_preset()
    jobs = args.jobs or cfg["BUILD_JOBS"]
    report = report_dir_of(args.report or cfg["SLOW_TIER_REPORTS"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rev, diff_hash = tree_rev()
    log = report / f"coverage-{stamp}-{rev}-{preset}.log"
    say(f"{tag}: {REPO_ROOT} @ {rev}  preset={preset} -> {log}")
    tree_rev_header(tag, log)
    run = coverage_run(tag, cfg, preset, args.crate, jobs, log)
    rc, floor_field = run.rc, ""
    if run.crates and not args.crate:
        under, floor_field = coverage_floor_report(tag, run.crates, log)
        rc = rc or (1 if under else 0)
    verdict = "PASS" if rc == 0 else f"FAIL(rc={rc})"
    summary = (
        f"test.py coverage {verdict}  rev={rev}  preset={preset}  stamp={stamp}"
        f"{coverage_summary(run)}{floor_field}  skipped={len(run.skipped)}"
    )
    if args.crate:
        summary += f"  crates={','.join(sorted(args.crate))}"
    if diff_hash:
        summary += f"  diff={diff_hash}"
    say(summary, log=log)
    with (report / "summary.log").open("a") as f:
        f.write(summary + "\n")
    return rc
