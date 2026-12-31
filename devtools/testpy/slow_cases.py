"""Slow cases: the push gate's verdict on a new slow case, and the slow-case
check over a nightly record (docs/testing.md, "Slow cases").
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path

from .cargo import (
    Tier4Run,
    cargo_cases,
    cargo_messages,
    recorded_binary,
)
from .case_runner import (
    case_runner_env,
)
from .libtest import (
    CARGO_RUNNING,
    DEVICE_RUN,
    libtest_outcomes,
)
from .shared import (
    REPO_ROOT,
    _git,
    load_metrics,
    run_captured,
    say,
)

# Where `cargo --timings` says it wrote its report, and the units' data in it.
TIMING_SAVED = re.compile(r"^\s*Timing report saved to (.+\.html)\s*$")


TIMING_UNITS = "const UNIT_DATA = "


def timing_crates(lines: list[str]) -> dict[str, float] | None:
    """Each crate's compile seconds from the report a `cargo --timings`
    build wrote (named on its `Timing report saved to` line): the sum of its
    units' durations (its lib, its test targets, its build script), crates
    sorted by name. The report, one per build beside cargo-timing.html (a
    hard link to the newest), is removed once read, so the target directory
    does not gather one a push. None when no report is named or it cannot
    be read."""
    path = next(
        (REPO_ROOT / m.group(1) for line in lines if (m := TIMING_SAVED.match(line))),
        None,
    )
    if path is None:
        return None
    try:
        text = path.read_text(errors="replace")
        units, _ = json.JSONDecoder().raw_decode(
            text, text.index(TIMING_UNITS) + len(TIMING_UNITS)
        )
    except (OSError, ValueError):
        return None
    if path.name != "cargo-timing.html":
        path.unlink(missing_ok=True)
    crates: dict[str, float] = {}
    for unit in units:
        name = str(unit.get("name", "?"))
        crates[name] = crates.get(name, 0.0) + float(unit.get("duration") or 0.0)
    return {k: round(crates[k], 2) for k in sorted(crates)}


def build_facts(
    cmake_seconds: float, cargo_seconds: float, wrapper: str, lines: list[str]
) -> dict:
    """Tier 4's build, as a record's `build` (metrics.BUILD_FIELDS): the
    CMake project's and `cargo test --no-run`'s seconds, the RUSTC_WRAPPER
    it compiled through (null for none), how many packages
    that build compiled and how many were fresh (cargo's own compiler-artifact
    messages: a package with any unit rebuilt is compiled), `mode` `clean`
    when none was fresh, else `incremental`, and `crates`, each compiled
    crate's seconds (timing_crates)."""
    units: dict[str, bool] = {}
    for msg in cargo_messages(lines)[1]:
        pid = msg.get("package_id", "?")
        units[pid] = units.get(pid, True) and bool(msg.get("fresh"))
    fresh = sum(units.values())
    return {
        "mode": "clean" if units and not fresh else "incremental",
        "wrapper": wrapper or None,
        "cmake_seconds": round(cmake_seconds, 1),
        "cargo_seconds": round(cargo_seconds, 1),
        "compiled": len(units) - fresh,
        "fresh": fresh,
        "crates": timing_crates(lines),
    }


def binary_targets(lines: list[str]) -> dict[str, list[str]]:
    """Each test binary of a recorded cargo test, named as cargo_cases names
    it, mapped to the cargo test arguments that select its target, `--test
    <name>`, `--bin <name>` or `--lib`, from the compiler-artifact message
    that names its executable. Beside the run's own `-p` list, never alone:
    a package selected alone can resolve its dependencies' features apart,
    and rebuild them."""
    packages, artifacts = cargo_messages(lines)
    select: dict[str, list[str]] = {}
    for msg in artifacts:
        exe, target = msg.get("executable"), msg.get("target") or {}
        if not exe:
            continue
        kind = (target.get("kind") or ["lib"])[0]
        flag = ["--test", target["name"]] if kind == "test" else ["--lib"]
        if kind == "bin":
            flag = ["--bin", target["name"]]
        select[Path(exe).name] = flag
    out = {}
    for line in lines:
        if (m := CARGO_RUNNING.match(line)) and m.group(1) == "Running":
            exe = re.search(r"\(([^()]*)\)$", m.group(2).strip())
            if exe and Path(exe.group(1)).name in select:
                out[recorded_binary(m, packages)] = select[Path(exe.group(1)).name]
    return out


def slow_judge(
    baseline: dict | None,
    base: list[str],
    added: tuple[frozenset[str], frozenset[str]] | None = None,
) -> Callable[[list[str]], list[dict]]:
    """The push gate's judge for tier4_tests: from a passed run's lines,
    each new case over the push's threshold (metrics.new_over, against
    `baseline`, the last nightly record, its `own` from `added`, the
    pushed range's range_additions), with `case` its libtest name and
    `rerun` the cargo test command `base` (the run's, its crates
    selected) with its binary's target."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()

    def judge(lines: list[str]) -> list[dict]:
        targets = binary_targets(lines)
        return [
            {
                **c,
                "case": c["name"].split("::", 1)[1].removesuffix(" - should panic"),
                "rerun": [*base, *targets[c["binary"]]],
            }
            for c in metrics.new_over(cargo_cases(lines), baseline, text, added=added)
            if c["binary"] in targets
        ]

    return judge


def retime_host(
    tag: str, base: list[str], env: dict[str, str], lines: list[str], log: Path
) -> dict[str, float]:
    """The host cases' seconds on one thread, by their recorded names, of
    each test binary whose gate-set cases sum over its budget in a tier 4
    run's `lines` (docs/testing.md, "Slow cases"). The host run times a case
    beside its neighbours, which reads long, so a sum within the budget
    needs no second reading, and one over it is read again: the binary's
    host cases, the slow ones returning at once, under `base` (the run's
    cargo test, its crates selected) with the binary's target and
    `--test-threads=1`, with no card held. A case the re-time gives no time
    keeps the run's, so one that fails or dies clears nothing."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()
    slow = metrics.slow_case_list(text)[0]
    host = lines[: lines.index(DEVICE_RUN)] if DEVICE_RUN in lines else lines
    timed = {c["binary"] for c in cargo_cases(host) if c["seconds"] is not None}
    packages, targets = cargo_messages(host)[0], binary_targets(host)
    started = {
        recorded_binary(m, packages): line.strip()
        for line in host
        if (m := CARGO_RUNNING.match(line))
    }
    env = env | case_runner_env() | {"FREE_BREAKFAST_FAST_TESTS": "1"}
    alone: dict[str, float] = {}
    for b in metrics.over_budget({"cases": cargo_cases(lines)}, text):
        binary = b["binary"]
        if binary not in timed or binary not in targets:
            continue
        cmd = [*base, *targets[binary], "--", "--test-threads=1"]
        header = f"--- tier 4 re-time, no card held: {' '.join(cmd)} ---"
        rc, again = run_captured(cmd, env, log, header)
        # The target's name can be another selected crate's too (`host`):
        # only the binary's own block is read.
        mine, times = False, {}
        for line, out in libtest_outcomes(again):
            if CARGO_RUNNING.match(line):
                mine = line.strip() == started[binary]
            elif mine and out and out[0].rsplit("::", 1)[-1] not in slow:
                times[f"{binary.removeprefix('cargo ')}::{out[0]}"] = out[2]
        times = {name: took for name, took in times.items() if took is not None}
        say(
            f"{tag}:   tier 4 re-time: {binary}: {len(times)} host case(s) took"
            f" {sum(times.values()):.0f}s on one thread; the run's gate-set"
            f" cases read {b['seconds']:.0f}s, the host ones beside each other"
            + (f"; the re-time exited {rc}" if rc else ""),
            log=log,
        )
        alone |= times
    return alone


def with_host_times(cases: list[dict], alone: dict[str, float] | None) -> list[dict]:
    """`cases` (cargo_cases), each that `alone` (retime_host) times with
    those seconds."""
    alone = alone or {}
    return [{**c, "seconds": alone.get(c["name"], c["seconds"])} for c in cases]


def push_baseline(cfg: dict[str, str], preset: str, tag: str) -> dict | None:
    """The nightly record the push gate's slow-case check judges new cases
    against: the newer of this host's latest of `preset`'s leg and of the
    CUDA leg's (`default`), with case times; a leg that has failed for
    days would otherwise call every case since new. None, and a line,
    when there is none or it cannot be read: then no case is judged new,
    and none fails."""
    try:
        metrics = load_metrics()
        root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
        host = metrics.host_name(cfg["METRICS_HOST"])
        worktree = root / cfg["METRICS_WORKTREE"]
        legs = [
            r
            for leg in dict.fromkeys((preset, "default"))
            if (r := metrics.latest_record(worktree, host, leg))
            and r.get("schema", 1) >= 2
        ]
        if legs:
            record = max(legs, key=lambda r: str(r.get("started")))
            say(
                f"{tag}: slow cases: new cases judged against the"
                f" {record.get('started')} night of"
                f" {str(record.get('commit'))[:12]} ({record.get('preset')})"
            )
            return record
        say(
            f"{tag}: slow cases: no nightly record of host {host!r} with case"
            f" times in {worktree}: no case is judged new"
        )
    except Exception as e:  # noqa: BLE001 -- a baseline must never break a gate
        say(
            f"{tag}: slow cases: the nightly record cannot be read"
            f" ({type(e).__name__}: {e}): no case is judged new"
        )
    return None


def slow_verdict(
    tag: str, run: Tier4Run, lines: list[str], log: Path, stats: dict | None
) -> int:
    """The push gate's slow-case check, printed (docs/testing.md, "Slow
    cases"): each judged case the pushed range adds (`own`) and over its
    threshold again on its re-time fails the push, one under it is named
    and passes; one it does not add is a warning, never re-timed; each
    test binary whose
    gate-set cases sum over its budget (metrics.over_budget, over this run's
    times, a re-timed host case's its one-thread time: retime_host) is a
    warning. `stats` gets `slow`, the failing cases and the
    binaries over budget, for the `tier4` status. How many cases fail."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()
    failing = [
        c
        for c in run.retimed
        if c.get("own", True) and (c["again"] is None or c["again"] > c["threshold"])
    ]
    for c in run.retimed:
        was = "untimed" if c["before"] is None else f"{c['before']:.2f}s"
        if not c.get("own", True):
            say(
                f"{tag}: WARNING slow case not this push's: {c['seconds']:.2f}s,"
                f" over {c['threshold']:g} s, the night {was}: {c['name']}"
                " (the nightly's; the pushed range does not add it)",
                err=True,
                log=log,
            )
            continue
        again = "no time" if c["again"] is None else f"{c['again']:.2f}s"
        verdict = "FAILED" if c in failing else "under it on its re-time"
        say(
            f"{tag}:   slow case {verdict}: {c['seconds']:.2f}s, again {again},"
            f" over {c['threshold']:g} s, the night {was}: {c['name']}",
            err=c in failing,
            log=log,
        )
    cases = with_host_times(cargo_cases(lines), run.host_times)
    over = metrics.over_budget({"cases": cases}, text)
    for b in over:
        say(
            f"{tag}: WARNING tier 4: {b['binary']}'s gate-set cases took"
            f" {b['seconds']:.0f}s, over its {b['budget']:g} s budget"
            ' (docs/testing.md, "Slow cases"); its slowest:',
            err=True,
            log=log,
        )
        for c in b["cases"]:
            say(f"{tag}:   {c['seconds']:8.2f}s  {c['name']}", err=True, log=log)
    if stats is not None:
        stats["slow"] = {
            "cases": [c["name"] for c in failing],
            "binaries": [b["binary"] for b in over],
        }
    if failing:
        say(
            f"{tag}: tier 4 FAILED: {len(failing)} new gate-set case(s) over"
            f" {metrics.PUSH_FACTOR:g} times the bar ({metrics.SLOW_BAR:g} s, a"
            f" representative's {metrics.REPRESENTATIVE_CAP:g} s), twice: move"
            ' each behind fast_tests (docs/testing.md, "Slow cases") or make'
            " it faster",
            err=True,
            log=log,
        )
    else:
        say(f"{tag}:   slow cases: no new case over the push's threshold", log=log)
    return len(failing)


# A case named in docs/testing.md's "Heavy cases" list: a function name in
# backticks (its file's path never is one).
HEAVY_NAME = re.compile(r"`([a-z_][a-z0-9_]*)`")


def heavy_case_list(testing_md: str) -> list[str]:
    """docs/testing.md's "Heavy cases" list, each case's function name in
    the list's order: the cases that run only under
    FREE_BREAKFAST_HEAVY_TESTS, which the weekly's heavy leg selects by
    name. An item is a file's line, as the "Slow cases" list's."""
    section = testing_md.split("\n## Heavy cases\n", 1)[1].split("\n## ", 1)[0]
    names: list[str] = []
    for item in section.split("\n- ")[1:]:
        names += HEAVY_NAME.findall(item.split("\n\n", 1)[0])
    return list(dict.fromkeys(names))


# A Rust function's name, as a case's libtest path ends with it.
RUST_FN = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)")


def tree_functions() -> set[str]:
    """Every function name the tracked Rust sources of this checkout define."""
    names: set[str] = set()
    for rel in _git(REPO_ROOT, "ls-files", "--", "*.rs").splitlines():
        try:
            names.update(RUST_FN.findall((REPO_ROOT / rel).read_text(errors="replace")))
        except OSError:
            continue
    return names


def slow_lines(record: dict, bar: float, worktree: Path | None = None) -> list[str]:
    """The slow-case check over `record` (metrics.over_bar, against this
    checkout's docs/testing.md): one line per gate-set cargo case over
    `bar` seconds that is not its family's representative, and that this
    checkout still defines: a case renamed or removed since the record is
    no case to move, and its successor is timed by the next night. With
    `worktree` (the metrics worktree), each line names the commits between
    which the case came (metrics.first_seen, over the nights of the
    record's host and preset), `came in <before>..<first>`, or `in the
    first night, <first>`; a history that cannot be read names none."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()
    defined = tree_functions()
    cases = [
        c
        for c in metrics.over_bar(record, text, bar)
        if c["name"].rsplit("::", 1)[-1] in defined
    ]
    seen: dict = {}
    if worktree is not None and cases:
        try:
            seen = metrics.first_seen(
                worktree,
                {c["name"] for c in cases},
                record.get("host"),
                record.get("preset"),
            )
        except (OSError, ValueError):
            seen = {}
    lines = []
    for c in cases:
        line = f"{c['seconds']:8.2f}s  {c['name']}"
        if c["name"] in seen:
            first, before = seen[c["name"]]
            line += (
                f"  (came in {before[:12]}..{first[:12]})"
                if before
                else f"  (in the first night, {first[:12]})"
            )
        lines.append(line)
    return lines


def budget_lines(record: dict) -> tuple[int, list[str]]:
    """The binary budget's check over `record` (metrics.over_budget, against
    this checkout's docs/testing.md and the functions it defines): how many
    binaries' gate-set cases sum over their own budget (binary_budget), and
    the lines naming each with its sum and its budget, then its slowest
    cases."""
    metrics = load_metrics()
    text = (REPO_ROOT / "docs" / "testing.md").read_text()
    over = metrics.over_budget(record, text, defined=tree_functions())
    lines = []
    for b in over:
        lines.append(f"{b['seconds']:8.2f}s over {b['budget']:g} s  {b['binary']}")
        lines += [f"  {c['seconds']:8.2f}s  {c['name']}" for c in b["cases"]]
    return len(over), lines


def budget_report(record: dict, tag: str, log: Path | None = None) -> int:
    """The binary budget's check, printed; how many binaries it names."""
    count, lines = budget_lines(record)
    metrics = load_metrics()
    say(
        f"{tag}: binary budget: {count} test binary(ies) whose gate-set cases"
        f" sum over their budget ({metrics.BINARY_BUDGET:g} s,"
        f" {metrics.METHOD_BINARY_BUDGET:g} s a method crate's)",
        log=log,
    )
    for line in lines:
        say(f"{tag}:   {line}", log=log)
    return count


def slow_report(record: dict, tag: str, log: Path, worktree: Path | None = None) -> int:
    """The night's slow-case check, printed: the cases over the bar, each
    with the commits it came between when `worktree` is given (slow_lines),
    and the binaries over their budget; how many it names, each of which
    fails the night (docs/testing.md, "Slow cases")."""
    lines = slow_lines(record, load_metrics().SLOW_BAR, worktree)
    say(
        f"{tag}: slow cases: {len(lines)} gate-set case(s) over"
        f" {load_metrics().SLOW_BAR} s not their family's representative",
        log=log,
    )
    for line in lines:
        say(f"{tag}:   {line}", log=log)
    return len(lines) + budget_report(record, tag, log)


def cmd_slow_cases(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """The slow-case check over this host's latest nightly record of
    --preset (default: default, the CUDA leg's): every
    gate-set cargo case over the bar that is not its family's
    representative, and every test binary whose gate-set cases sum over
    its budget (docs/testing.md, "Slow cases"). Exit 1 when it names
    any, 2 when no record of this host carries case times."""
    tag = "slow-cases"
    metrics = load_metrics()
    root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
    host = metrics.host_name(cfg["METRICS_HOST"])
    preset = args.preset or "default"
    record = metrics.latest_record(root / cfg["METRICS_WORKTREE"], host, preset)
    if record is None or record.get("schema", 1) < 2:
        say(
            f"{tag}: no {preset} nightly record of host {host!r} carries case times"
            f" (schema 2) in {root / cfg['METRICS_WORKTREE']}",
            err=True,
        )
        return 2
    bar = args.bar if args.bar is not None else metrics.SLOW_BAR
    lines = slow_lines(record, bar)
    say(
        f"{tag}: the {record['started']} night of {record['commit'][:12]}"
        f" ({record['preset']}, {host}): {len(lines)} gate-set case(s) over"
        f" {bar} s not their family's representative"
    )
    for line in lines:
        say(f"{tag}:   {line}")
    over = budget_report(record, tag)
    return 1 if lines or over else 0
