"""The run's record and the slow-case bar: `make_record`, and the checks that
read a record back against docs/testing.md's "Slow cases" list.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

from .machine import host_name

# 2: cargo cases carry their time, and the run its peaks. 3: a `push`
# kind, tier 4's build in `build`, and its test run in `tier4`. 4:
# `tier4.cached`, the crates the push gate's store answered, and a
# push the store answered whole recorded, its `tier4` running no crate.
# 5: a pytest case's `wait`, its generator reruns' seconds queued for their
# lock, out of its `seconds`; a case that ran no rerun has no `wait`.
SCHEMA = 5
# The series also holds the C++ tree's `weekly` and `manual` records; a
# nightly and a push gate write one now.
KINDS = ("nightly", "push")
# `build`'s fields (docs/testing.md, "Metrics"), and its modes.
BUILD_FIELDS = (
    "mode",
    "wrapper",
    "cmake_seconds",
    "cargo_seconds",
    "compiled",
    "fresh",
    "crates",
)
BUILD_MODES = ("clean", "incremental")
# `tier4`'s fields, each of its `binaries`' and each of its `cached`'.
TIER4_FIELDS = ("crates", "path", "seconds", "binaries", "skipped", "cached")
BINARY_FIELDS = ("binary", "package", "cases", "seconds")
CACHED_FIELDS = ("crate", "commit", "date", "passed", "ignored")
STATUSES = ("pass", "fail", "skip")

# The record's fields, in docs/testing.md's order. A test holds the table
# there to this tuple.
FIELDS = (
    "schema",
    "kind",
    "started",
    "finished",
    "host",
    "commit",
    "backend",
    "preset",
    "gpu",
    "toolchain",
    "build",
    "tier4",
    "cases",
    "peak_rss",
    "peak_device",
    "result",
)

# A gate-set case's share of the gate: about 1.5 s on the 3080, past which a
# case is nightly-only unless its family's representative (docs/testing.md,
# "What runs when").
SLOW_BAR = 1.5
# A test binary's share of the gate: the seconds of its gate-set cases, past
# which the binary is over its budget (docs/testing.md, "Slow cases"), so a
# crate cannot grow past the push gate's 300 s one case under the bar at a
# time.
BINARY_BUDGET = 150.0
# A method crate's test binary's budget: its numerics against a
# reference live in it (docs/step.md, "What the steps crate tests"), and
# a push that selects it selects fb-steps too. Two-thirds of the push gate's
# 300 s, leaving 100 s for the share of fb-steps that runs beside it
# (docs/measured/testing.md, "The method binaries' budget"). A method crate
# is one the steps' tests may not call (doc_check/tests/step_tests.rs'
# METHOD_CRATES, the integrals aside), by package name.
METHOD_BINARY_BUDGET = 200.0
METHOD_CRATES = frozenset({"fb-scf", "fb-mp2", "fb-cc", "fb-mcscf", "fb-mrpt", "fb-ci"})
# How many of an over-budget binary's slowest cases the check names.
BUDGET_CASES = 5
# A family's representative's share of the gate: about 5 s on the 3080
# (docs/testing.md, "Slow cases"). The push gate holds a new case to
# PUSH_FACTOR times the bar, or times this cap for a representative.
REPRESENTATIVE_CAP = 5.0
# The push gate's margin over the nightly's numbers, the same on both cards:
# the gfx1200's roughly 1.4x and a shared box's load fit inside it.
PUSH_FACTOR = 2.0


class MetricsError(Exception):
    """A record that cannot be written as asked."""


# --- the record -------------------------------------------------------------


class Where(NamedTuple):
    """Where a run was made: its commit, the card and the toolchain, and the
    machine. `host` defaults to host_name()."""

    commit: str
    backend: str
    preset: str
    gpu: dict
    toolchain: dict
    host: str | None = None


class Extras(NamedTuple):
    """A record's optional fields. `peak_rss` is the largest test process's
    `{mib, binary}`, `peak_device` each card's `{index, name, peak_mib,
    total_mib}`; null where the run measured none. `build` is tier 4's build
    (BUILD_FIELDS) and `tier4` its test run (TIER4_FIELDS, each binary
    BINARY_FIELDS, each crate the store answered CACHED_FIELDS), as test.py's
    cargo_tier4 reads them; null where tier 4 did not build or run."""

    peak_rss: dict | None = None
    peak_device: list[dict] | None = None
    build: dict | None = None
    tier4: dict | None = None


def make_record(
    *,
    kind: str,
    started: str,
    finished: str,
    where: Where,
    cases: list[dict],
    result: str,
    extras: Extras | None = None,
) -> dict:
    """One record, schema 5, with docs/testing.md's fields in its order:
    the run's `kind`, times, `cases` and `result`, `where` it was made, and
    `extras`, its optional fields (none by default)."""
    commit, backend, preset, gpu, toolchain, host = where
    peak_rss, peak_device, build, tier4 = extras or Extras()
    if kind not in KINDS:
        raise MetricsError(f"kind {kind!r} is not one of {', '.join(KINDS)}")
    if result not in ("pass", "fail"):
        raise MetricsError(f"result {result!r} is neither pass nor fail")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise MetricsError(f"commit {commit!r} is not a full SHA")
    for case in cases:
        if case.get("status") not in STATUSES:
            raise MetricsError(f"case {case.get('name')!r} has no valid status")
    if peak_rss is not None and not (
        list(peak_rss) == ["mib", "binary"]
        and isinstance(peak_rss["mib"], (int, float))
        and peak_rss["mib"] >= 0
    ):
        raise MetricsError(f"peak_rss {peak_rss!r} is not {{mib, binary}}")
    if peak_device is not None and not all(
        list(card) == ["index", "name", "peak_mib", "total_mib"]
        and isinstance(card["index"], int)
        and isinstance(card["peak_mib"], int)
        for card in peak_device
    ):
        raise MetricsError(
            f"peak_device {peak_device!r} is not a list of"
            " {index, name, peak_mib, total_mib}"
        )
    if build is not None and not (
        list(build) == list(BUILD_FIELDS) and build["mode"] in BUILD_MODES
    ):
        raise MetricsError(
            f"build is not {{{', '.join(BUILD_FIELDS)}}} with mode"
            f" {' or '.join(BUILD_MODES)}"
        )
    if tier4 is not None and not (
        list(tier4) == list(TIER4_FIELDS)
        and all(list(b) == list(BINARY_FIELDS) for b in tier4["binaries"])
        and all(list(c) == list(CACHED_FIELDS) for c in tier4["cached"])
    ):
        raise MetricsError(
            f"tier4 is not {{{', '.join(TIER4_FIELDS)}}}, each binary"
            f" {{{', '.join(BINARY_FIELDS)}}}, each cached crate"
            f" {{{', '.join(CACHED_FIELDS)}}}"
        )
    return {
        "schema": SCHEMA,
        "kind": kind,
        "started": started,
        "finished": finished,
        "host": host or host_name(),
        "commit": commit,
        "backend": backend,
        "preset": preset,
        "gpu": gpu,
        "toolchain": toolchain,
        "build": build,
        "tier4": tier4,
        "cases": cases,
        "peak_rss": peak_rss,
        "peak_device": peak_device,
        "result": result,
    }


# --- the slow-case bar --------------------------------------------------------

# A case named in docs/testing.md's "Slow cases" list: a function name in
# backticks (a crate, a path or a config key never is one).
_CASE_NAME = re.compile(r"`([a-z_][a-z0-9_]*)`")


def slow_case_list(testing_md: str) -> tuple[set[str], set[str]]:
    """docs/testing.md's "Slow cases" list read as (the nightly-only cases,
    their families' representatives), each a case's function name. An
    item is a file's line: the case names before its `representatives` are
    its slow cases, those after it their families' representatives."""
    section = testing_md.split("\n## Slow cases\n", 1)[1].split("\n## ", 1)[0]
    slow: set[str] = set()
    representatives: set[str] = set()
    for item in section.split("\n- ")[1:]:
        item = item.split("\n\n", 1)[0]
        cases, _, reps = item.partition("representatives")
        slow.update(_CASE_NAME.findall(cases))
        representatives.update(_CASE_NAME.findall(reps))
    return slow, representatives


def over_bar(record: dict, testing_md: str, bar: float = SLOW_BAR) -> list[dict]:
    """The record's gate-set cargo cases timed over `bar` seconds that are
    not their family's representative, slowest first. A gate-set case is a
    cargo case the "Slow cases" list does not name as nightly-only (the
    gates return those at once); a case is matched to the list by its
    function name, the libtest path's last part. A case with no time (a
    doc-test, a skipped one, a schema-1 record's) is never over."""
    slow, representatives = slow_case_list(testing_md)
    out = [
        case
        for case in record.get("cases", [])
        if str(case.get("binary", "")).startswith("cargo ")
        and isinstance(case.get("seconds"), (int, float))
        and case["seconds"] > bar
        and case["name"].rsplit("::", 1)[-1] not in slow | representatives
    ]
    return sorted(out, key=lambda c: -c["seconds"])


def binary_budget(binary: str) -> float:
    """A cargo test binary's budget, by its record's `binary` (`cargo
    <package> <source>`): METHOD_BINARY_BUDGET for a method crate's,
    BINARY_BUDGET for every other."""
    parts = binary.split()
    package = parts[1] if len(parts) > 1 else ""
    return METHOD_BINARY_BUDGET if package in METHOD_CRATES else BINARY_BUDGET


def over_budget(
    record: dict,
    testing_md: str,
    budget: float | None = None,
    defined: set[str] | None = None,
) -> list[dict]:
    """The record's cargo test binaries whose gate-set cases sum over their
    budget (`budget` seconds for every binary when given, else each one's
    binary_budget), the greatest sum first: each one's `binary`, its
    `seconds`, its `budget` and its BUDGET_CASES slowest gate-set `cases`,
    slowest first.
    A gate-set case is one the "Slow cases" list does not name as
    nightly-only (timing_binaries' `gate`), its family's representative
    included: the gates run it. With `defined`, a case whose function name
    is not in it (renamed or removed since the record) counts nothing. A
    case with no time counts 0 s."""
    slow = slow_case_list(testing_md)[0]
    binaries: dict[str, list[dict]] = {}
    for case in record.get("cases", []):
        binary = str(case.get("binary", ""))
        fn = case["name"].rsplit("::", 1)[-1]
        if (
            not binary.startswith("cargo ")
            or fn in slow
            or (defined is not None and fn not in defined)
        ):
            continue
        seconds = case.get("seconds")
        seconds = seconds if isinstance(seconds, (int, float)) else 0.0
        binaries.setdefault(binary, []).append({**case, "seconds": seconds})
    out = []
    for binary, cases in binaries.items():
        total = sum(c["seconds"] for c in cases)
        limit = binary_budget(binary) if budget is None else budget
        if total > limit:
            cases.sort(key=lambda c: -c["seconds"])
            out.append(
                {
                    "binary": binary,
                    "seconds": total,
                    "budget": limit,
                    "cases": cases[:BUDGET_CASES],
                }
            )
    return sorted(out, key=lambda b: -b["seconds"])


# An identifier, as the push gate reads one off an added line of its range.
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def added_by(name: str, added: tuple[frozenset[str], frozenset[str]]) -> bool:
    """Whether the range `added` describes adds the cargo case `name`
    (`<crate> <target>::<module>::...::<fn>`, as a record names it):
    `added` is the identifiers of the range's added lines and the module
    names of the `.rs` files it adds (a file's stem, its directory's for a
    `mod.rs`). The case's function name is among the identifiers, or one of
    its modules is an added file's (a case a macro writes there)."""
    words, modules = added
    path = name.split("::")[1:]
    return bool(path) and (path[-1] in words or bool(set(path[:-1]) & modules))


def new_over(
    cases: list[dict],
    record: dict | None,
    testing_md: str,
    factor: float = PUSH_FACTOR,
    added: tuple[frozenset[str], frozenset[str]] | None = None,
) -> list[dict]:
    """The push gate's slow-case check: each of `cases` (a push's cargo
    cases, as a record carries them) that is a gate-set case, ran over
    `factor` times its bar (SLOW_BAR, REPRESENTATIVE_CAP for its family's
    representative) and is new to the night: `record` (the last nightly's)
    does not time it, or timed it under that bar. Each is the case with its
    `threshold`, the nightly's `before` seconds (None where the record had
    none) and `own`, whether the pushed range adds it (added_by, over
    `added`; never with no `added`, a range that cannot be read): only an
    own case can fail the push, the rest are the nightly's. Slowest first.
    A case of a binary the record did not run (a night cut short, a binary
    new since) is not judged, nor is any with no `record`: the night has
    not said what it holds, and the case is the nightly's."""
    if not record:
        return []
    slow, representatives = slow_case_list(testing_md)
    before = {
        c.get("name"): c.get("seconds")
        for c in record.get("cases", [])
        if str(c.get("binary", "")).startswith("cargo ")
    }
    ran = {c.get("binary") for c in record.get("cases", [])}
    out = []
    for case in cases:
        fn = str(case.get("name", "")).rsplit("::", 1)[-1]
        seconds = case.get("seconds")
        if (
            not str(case.get("binary", "")).startswith("cargo ")
            or case.get("binary") not in ran
            or not isinstance(seconds, (int, float))
            or fn in slow
        ):
            continue
        bar = REPRESENTATIVE_CAP if fn in representatives else SLOW_BAR
        threshold = factor * bar
        was = before.get(case["name"])
        was = was if isinstance(was, (int, float)) else None
        if seconds > threshold and (was is None or was <= bar):
            own = added is not None and added_by(case["name"], added)
            out.append({**case, "threshold": threshold, "before": was, "own": own})
    return sorted(out, key=lambda c: -c["seconds"])


def records(
    worktree: Path, host: str | None = None, preset: str | None = None
) -> Iterator[dict]:
    """Every `nightly` record in runs/ of the `metrics` worktree, oldest
    first, of `host` and `preset` when given (as latest_record)."""
    for path in sorted((Path(worktree) / "runs").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(record, dict)
                and record.get("kind") == "nightly"
                and host in (None, record.get("host"))
                and preset in (None, record.get("preset"))
            ):
                yield record


def first_seen(
    worktree: Path, names: set[str], host: str | None = None, preset: str | None = None
) -> dict[str, tuple[str, str | None]]:
    """For each case of `names`, the commit of the first nightly record of
    `host` and `preset` that has it and that of the record before it (None
    when it is the first): the case came in that range."""
    seen: dict[str, tuple[str, str | None]] = {}
    last = None
    for record in records(worktree, host, preset):
        commit = str(record.get("commit", ""))
        for case in record.get("cases", []):
            name = case.get("name")
            if name in names and name not in seen:
                seen[name] = (commit, last)
        last = commit
    return seen


def latest_record(
    worktree: Path, host: str | None = None, preset: str | None = None
) -> dict | None:
    """The newest `nightly` record in runs/ of the `metrics` worktree, of
    `host` when given (only one host's records are a timing series) and of
    `preset` when given (the nightly's CUDA and HIP legs); None when
    there is none."""
    for path in sorted((Path(worktree) / "runs").glob("*.jsonl"), reverse=True):
        for line in reversed(path.read_text().splitlines()):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if (
                record.get("kind") == "nightly"
                and host in (None, record.get("host"))
                and preset in (None, record.get("preset"))
            ):
                return record
    return None
