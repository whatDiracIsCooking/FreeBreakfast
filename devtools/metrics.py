#!/usr/bin/env python3
"""The metrics recorder (docs/testing.md "Metrics").

One run becomes one JSON record, on one line, appended to
runs/YYYY-MM.jsonl on the orphan branch `metrics`, which is written through
its own worktree (METRICS_WORKTREE in devtools/config.sh, under the primary
checkout) and never through main's tree or index. The branch and the
worktree are created on first use.

The record is read from what the run already wrote:

  junit_cases   pytest's --junitxml (junit_family=xunit1, which carries
                each case's file)
  probe         the card, and the toolchain the CMake build directory was
                configured with

and make_record puts them together, with the cargo cases test.py reads from
cargo test's own output (each timed by libtest, under case_runner.py), the
run's peaks (device_memory samples each card), and tier 4's build and test
run (test.py's cargo_tier4), under the documented field names; append
writes it. over_bar and over_budget read a record back against
docs/testing.md's "Slow cases" list (slow_case_list), test.py slow-cases's
check: a case over the bar, a binary over its budget.
The nightly (#985) and the push gate (#3611, test.py's push_record) are
its callers. append_mutants writes a crate's kill
matrix from the mutant round (devtools/mutants.py) to mutants/YYYY-MM.jsonl
on the same branch, through the same worktree and lock, and
append_coverage a coverage run's per-crate table (test.py coverage, which
the nightly runs) to coverage/YYYY-MM.jsonl.

Standard library only, like test.py: it runs under a bare python3.
"""

from __future__ import annotations

import fcntl
import html
import itertools
import json
import math
import os
import re
import shutil
import socket
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

# 2 (#2293): cargo cases carry their time, and the run its peaks. 3 (#3611):
# a `push` kind, tier 4's build in `build`, and its test run in `tier4`. 4
# (#3721): `tier4.cached`, the crates the push gate's store answered, and a
# push the store answered whole recorded, its `tier4` running no crate.
SCHEMA = 4
BRANCH = "metrics"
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
# time (#3897).
BINARY_BUDGET = 150.0
# A method crate's test binary's budget (#3911): its numerics against a
# reference live in it (docs/step.md, "What the steps crate tests"), and
# a push that selects it selects fb-steps too. Two-thirds of the push gate's
# 300 s, leaving 100 s for the share of fb-steps #3898 runs beside it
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

# A crate's kill matrix (devtools/mutants.py), in mutants/YYYY-MM.jsonl: its
# own schema, held to docs/testing.md's table ("The mutant round") as FIELDS
# is to the run's.
MUTANT_SCHEMA = 1
MUTANT_FIELDS = (
    "schema",
    "kind",
    "started",
    "finished",
    "host",
    "commit",
    "crate",
    "tool",
    "args",
    "counts",
    "tests",
    "mutants",
    "result",
)


# A coverage run's line coverage, per crate (test.py coverage), in
# coverage/YYYY-MM.jsonl: its own schema, held to docs/testing.md's table
# ("Coverage") as FIELDS is to the run's.
COVERAGE_SCHEMA = 2
COVERAGE_FIELDS = (
    "schema",
    "kind",
    "started",
    "finished",
    "host",
    "commit",
    "backend",
    "preset",
    "toolchain",
    "tier4",
    "excluded",
    "excluded_lines",
    "lines",
    "crates",
    "skipped",
    "result",
)


class MetricsError(Exception):
    """A record that cannot be written as asked."""


# --- the run's own outputs --------------------------------------------------


def _seconds(value: object) -> float:
    """JUnit's "0.012", as a number."""
    text = str(value or "0").strip().removesuffix("s")
    try:
        return round(float(text), 6)
    except ValueError:
        return 0.0


def _pytest_node(file: str, classname: str, name: str) -> str:
    """A pytest node id from xunit1's file, classname and name: the classname
    is the module's dotted path, then any class."""
    module = file.removesuffix(".py").replace("/", ".")
    rest = classname[len(module) :].lstrip(".") if classname.startswith(module) else ""
    return "::".join([file, *([rest.replace(".", "::")] if rest else []), name])


def junit_cases(path: Path) -> list[dict]:
    """Every case of pytest's --junitxml report, named by its node id (from
    the `file` attribute junit_family=xunit1 writes), with binary `pytest`.
    <failure> or <error> is `fail`; <skipped> is `skip`."""
    root = ET.parse(path).getroot()
    cases = []
    for case in root.iter("testcase"):
        name = _pytest_node(
            case.get("file", ""), case.get("classname", ""), case.get("name", "")
        )
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            status = "fail"
        elif "skipped" in tags:
            status = "skip"
        else:
            status = "pass"
        cases.append(
            {
                "name": name,
                "binary": "pytest",
                "status": status,
                "seconds": _seconds(case.get("time")),
            }
        )
    return cases


# --- the machine ------------------------------------------------------------


def _run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        p = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def _cache(build_dir: Path) -> dict[str, str]:
    """CMakeCache.txt's NAME:TYPE=VALUE entries."""
    out = {}
    try:
        text = (Path(build_dir) / "CMakeCache.txt").read_text(errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_.+-]+):[A-Z]+=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _compiler_version(build_dir: Path, lang: str) -> str | None:
    """CMAKE_<LANG>_COMPILER_VERSION as the configure recorded it: the
    compiler that built this directory, not whichever is first on PATH."""
    for f in sorted(Path(build_dir).glob(f"CMakeFiles/*/CMake{lang}Compiler.cmake")):
        m = re.search(rf'set\(CMAKE_{lang}_COMPILER_VERSION "([^"]+)"\)', f.read_text())
        if m:
            return m.group(1)
    return None


def gpu_info(backend: str) -> dict:
    """The card's name, driver version and VRAM (MiB); None where the vendor
    tool cannot say. The first card: a gate runs on one."""
    info: dict = {"name": None, "driver": None, "vram_mib": None}
    if backend == "cuda":
        out = _run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        if out and out.strip():
            name, driver, vram = (
                [f.strip() for f in out.splitlines()[0].split(",")] + ["", "", ""]
            )[:3]
            info.update(
                name=name or None,
                driver=driver or None,
                vram_mib=int(vram) if vram.isdigit() else None,
            )
        return info
    out = _run(
        [
            "rocm-smi",
            "--showproductname",
            "--showdriverversion",
            "--showmeminfo",
            "vram",
            "--json",
        ]
    )
    try:
        doc = json.loads(out or "")
    except ValueError:
        return info
    cards = [v for k, v in sorted(doc.items()) if k.startswith("card")]
    if cards:
        card = cards[0]
        info["name"] = card.get("Card Series") or card.get("Card series")
        total = card.get("VRAM Total Memory (B)")
        if str(total).isdigit():
            info["vram_mib"] = int(total) // (1024 * 1024)
    info["driver"] = (doc.get("system") or {}).get("Driver version")
    return info


def device_memory(backend: str) -> list[dict]:
    """One sample of every card's memory: `index`, `name`, `used_mib` and
    `total_mib`, the card's whole use, every process's. [] where the
    vendor tool cannot say."""
    cards = []
    if backend == "cuda":
        out = _run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        for line in (out or "").splitlines():
            fields = [f.strip() for f in line.split(",")]
            if len(fields) == 4 and all(f.isdigit() for f in [*fields[::2], fields[3]]):
                index, name, used, total = fields
                cards.append(
                    {
                        "index": int(index),
                        "name": name or None,
                        "used_mib": int(used),
                        "total_mib": int(total),
                    }
                )
        return cards
    out = _run(["rocm-smi", "--showmeminfo", "vram", "--showproductname", "--json"])
    try:
        doc = json.loads(out or "")
    except ValueError:
        return cards
    for key, card in sorted(doc.items()):
        used = str(card.get("VRAM Total Used Memory (B)", ""))
        total = str(card.get("VRAM Total Memory (B)", ""))
        if not (re.fullmatch(r"card[0-9]+", key) and used.isdigit()):
            continue
        cards.append(
            {
                "index": int(key[4:]),
                "name": card.get("Card Series") or card.get("Card series"),
                "used_mib": int(used) // (1024 * 1024),
                "total_mib": int(total) // (1024 * 1024) if total.isdigit() else None,
            }
        )
    return cards


def toolchain(build_dir: Path, backend: str) -> dict:
    """clang, CMake and nvcc (CUDA) or hipcc (HIP) versions. The compilers'
    are the build directory's own, read from its configure."""
    cache = _cache(build_dir)
    major = cache.get("CMAKE_CACHE_MAJOR_VERSION")
    cmake = (
        ".".join(
            cache.get(f"CMAKE_CACHE_{p}_VERSION", "0")
            for p in ("MAJOR", "MINOR", "PATCH")
        )
        if major
        else None
    )
    out = {"clang": _compiler_version(build_dir, "CXX"), "cmake": cmake}
    if backend == "cuda":
        out["nvcc"] = _compiler_version(build_dir, "CUDA")
    else:
        hip = _run(["hipconfig", "--version"]) or _run(
            ["/opt/rocm/bin/hipconfig", "--version"]
        )
        out["hipcc"] = hip.strip() if hip else None
    return out


DMI = Path("/sys/class/dmi/id")


def host_name(override: str | None = None, dmi: Path = DMI) -> str:
    """The record's `host`: the machine, named the same way on the host and
    in every container on it, and across a devcontainer rebuild.

    METRICS_HOST (devtools/config.sh, or the environment) wins when set.
    Otherwise the board's vendor and name from DMI (else the system's), which
    a container reads as the host does: /sys/class/dmi/id is world-readable
    there, where the hostname is the container's id and /etc/machine-id the
    image's. Only where DMI says nothing (no /sys, a non-x86 board) is it the
    hostname."""
    if override and override.strip():
        return override.strip()

    def field(name: str) -> str:
        try:
            return (dmi / name).read_text(errors="replace").strip()
        except OSError:
            return ""

    for vendor, name in (
        ("board_vendor", "board_name"),
        ("sys_vendor", "product_name"),
    ):
        if field(name):
            return " ".join(p for p in (field(vendor), field(name)) if p)
    return socket.gethostname()


def probe(build_dir: Path, backend: str) -> tuple[dict, dict]:
    """(gpu, toolchain) for this machine and this build directory."""
    return gpu_info(backend), toolchain(build_dir, backend)


# --- the record -------------------------------------------------------------


def make_record(
    *,
    kind: str,
    started: str,
    finished: str,
    commit: str,
    backend: str,
    preset: str,
    gpu: dict,
    toolchain: dict,
    cases: list[dict],
    result: str,
    host: str | None = None,
    peak_rss: dict | None = None,
    peak_device: list[dict] | None = None,
    build: dict | None = None,
    tier4: dict | None = None,
) -> dict:
    """One record, schema 4, with docs/testing.md's fields in its order.
    `host` defaults to host_name(). `peak_rss` is the largest test
    process's `{mib, binary}`, `peak_device` each card's `{index, name,
    peak_mib, total_mib}`; null where the run measured none. `build` is
    tier 4's build (BUILD_FIELDS) and `tier4` its test run (TIER4_FIELDS,
    each binary BINARY_FIELDS, each crate the store answered CACHED_FIELDS),
    as test.py's cargo_tier4 reads them; null where tier 4 did not build or
    run."""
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


def records(worktree: Path, host: str | None = None, preset: str | None = None):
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
    `preset` when given (the nightly's CUDA and HIP legs, #4105); None when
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


# --- the metrics branch -----------------------------------------------------


def _git_env() -> dict[str, str]:
    """No GIT_* (pre-commit's pre-push stage exports GIT_DIR, which would aim
    every command here at the hook's repository, #694) and no PRE_COMMIT_*."""
    return {
        k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRE_COMMIT"))
    }


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        env=_git_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise MetricsError(
            f"git {' '.join(args)}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def ensure_worktree(repo: Path, worktree: Path) -> None:
    """The `metrics` worktree at `worktree`, made if absent: on the local
    branch if there is one, else tracking origin's, else on a new orphan
    branch. git worktree add writes under the common git directory and into
    `worktree`, never into the checkout it is run from."""
    worktree = Path(worktree)
    if (worktree / ".git").exists():
        head = _git(worktree, "symbolic-ref", "--short", "HEAD", check=False)
        on = head.stdout.strip() or "a detached HEAD"
        if on != BRANCH:
            raise MetricsError(f"{worktree} is a worktree of {on}, not {BRANCH}")
        return
    if worktree.exists() and any(worktree.iterdir()):
        raise MetricsError(f"{worktree} exists and is not the {BRANCH} worktree")
    # A worktree directory deleted by hand is still registered; forget it.
    _git(repo, "worktree", "prune")
    worktree.parent.mkdir(parents=True, exist_ok=True)

    def has(ref: str) -> bool:
        return (
            _git(repo, "rev-parse", "--verify", "--quiet", ref, check=False).returncode
            == 0
        )

    if has(f"refs/heads/{BRANCH}"):
        _git(repo, "worktree", "add", str(worktree), BRANCH)
    elif has(f"refs/remotes/origin/{BRANCH}"):
        _git(
            repo,
            "worktree",
            "add",
            "--track",
            "-b",
            BRANCH,
            str(worktree),
            f"origin/{BRANCH}",
        )
    else:
        _git(repo, "worktree", "add", "--orphan", "-b", BRANCH, str(worktree))


def append(record: dict, repo: Path, worktree: Path) -> tuple[str, Path]:
    """Append `record` to runs/<started's YYYY-MM>.jsonl on `metrics`, and
    commit it there. (the commit's SHA, the file). Appends from two runs at
    once are serialised by a lock in the common git directory."""
    message = (
        f"metrics: {record['kind']} {record['commit'][:12]}"
        f" {record['preset']} {record['result']}"
    )
    rel = Path("runs") / f"{record['started'][:7]}.jsonl"
    return _append_line(record, rel, message, repo, worktree)


def append_mutants(record: dict, repo: Path, worktree: Path) -> tuple[str, Path]:
    """Append one crate's kill matrix (devtools/mutants.py's `matrix`) to
    mutants/<started's YYYY-MM>.jsonl on `metrics`, as `append` appends a
    run: its own series, since a matrix is no run of the suite."""
    if list(record) != list(MUTANT_FIELDS):
        raise MetricsError(
            f"a mutants record has the fields {', '.join(MUTANT_FIELDS)}"
        )
    if record["kind"] != "mutants" or record["schema"] != MUTANT_SCHEMA:
        raise MetricsError("not a mutants record of schema 1")
    if not re.fullmatch(r"[0-9a-f]{40}", record["commit"]):
        raise MetricsError(f"commit {record['commit']!r} is not a full SHA")
    message = (
        f"metrics: mutants {record['commit'][:12]} {record['crate']} {record['result']}"
    )
    rel = Path("mutants") / f"{record['started'][:7]}.jsonl"
    return _append_line(record, rel, message, repo, worktree)


def _lines(value: object) -> bool:
    """A {count, covered} pair of non-negative counts, covered <= count."""
    return (
        isinstance(value, dict)
        and list(value) == ["count", "covered"]
        and all(isinstance(v, int) and v >= 0 for v in value.values())
        and value["covered"] <= value["count"]
    )


def append_coverage(record: dict, repo: Path, worktree: Path) -> tuple[str, Path]:
    """Append one coverage run's table (test.py's `coverage_record`) to
    coverage/<started's YYYY-MM>.jsonl on `metrics`, as `append` appends a
    run: its own series, since a coverage run is no run of the suite's
    cases. `lines` is the sum of `crates`."""
    if list(record) != list(COVERAGE_FIELDS):
        raise MetricsError(
            f"a coverage record has the fields {', '.join(COVERAGE_FIELDS)}"
        )
    if record["kind"] != "coverage" or record["schema"] != COVERAGE_SCHEMA:
        raise MetricsError(f"not a coverage record of schema {COVERAGE_SCHEMA}")
    if not re.fullmatch(r"[0-9a-f]{40}", record["commit"]):
        raise MetricsError(f"commit {record['commit']!r} is not a full SHA")
    if record["result"] not in ("pass", "fail"):
        raise MetricsError(f"result {record['result']!r} is neither pass nor fail")
    crates = record["crates"]
    if not isinstance(crates, dict) or not all(map(_lines, crates.values())):
        raise MetricsError("each crate's lines are {count, covered}")
    total = {k: sum(c[k] for c in crates.values()) for k in ("count", "covered")}
    if record["lines"] != total:
        raise MetricsError(f"lines {record['lines']} is not the crates' sum {total}")
    pct = 100.0 * total["covered"] / total["count"] if total["count"] else 0.0
    message = (
        f"metrics: coverage {record['commit'][:12]} {record['preset']}"
        f" {pct:.1f}% {record['result']}"
    )
    rel = Path("coverage") / f"{record['started'][:7]}.jsonl"
    return _append_line(record, rel, message, repo, worktree)


def _append_line(
    record: dict, rel: Path, message: str, repo: Path, worktree: Path
) -> tuple[str, Path]:
    """`record` as one line appended to `rel` on `metrics`, committed with
    `message`, under the lock."""
    worktree = Path(worktree)
    common = Path(
        _git(
            repo, "rev-parse", "--path-format=absolute", "--git-common-dir"
        ).stdout.strip()
    )
    line = json.dumps(record, separators=(",", ":"), sort_keys=False)
    if "\n" in line:
        raise MetricsError("a record must be one line")
    with (common / "metrics.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ensure_worktree(repo, worktree)
        target = worktree / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a") as f:
            f.write(line + "\n")
        _git(worktree, "add", "--", str(rel))
        # commit-tree and update-ref, not `git commit`: the hooks installed
        # in the common git directory are main's pre-commit hooks, which
        # have no config on a data branch, and no pre-commit at all to run
        # on the host. The worktree's HEAD names refs/heads/metrics, so the
        # update leaves it clean.
        parent = _git(worktree, "rev-parse", "--verify", "--quiet", "HEAD", check=False)
        old = parent.stdout.strip() if parent.returncode == 0 else "0" * 40
        tree = _git(worktree, "write-tree").stdout.strip()
        sha = _git(
            worktree,
            "commit-tree",
            tree,
            *(["-p", old] if parent.returncode == 0 else []),
            "-m",
            message,
        ).stdout.strip()
        _git(worktree, "update-ref", "-m", message, f"refs/heads/{BRANCH}", sha, old)
    return sha, target


# The README's coverage badge (docs/testing.md, "Coverage"): shields.io's
# endpoint badge reads BADGE_FILE on BADGE_BRANCH through
# raw.githubusercontent.com. The branch is an orphan of one commit, replaced
# by each night's, so it never grows; `metrics` itself stays on this box.
BADGE_BRANCH = "badges"
BADGE_FILE = "coverage.json"
# shields.io's colours, by line coverage; the first bar met wins.
BADGE_COLOURS = ((95.0, "brightgreen"), (90.0, "green"), (80.0, "yellow"))


def coverage_badge(record: dict) -> dict:
    """A coverage record's total as a shields.io endpoint badge."""
    lines = record["lines"]
    pct = 100.0 * lines["covered"] / lines["count"] if lines["count"] else 0.0
    colour = next((c for bar, c in BADGE_COLOURS if pct >= bar), "red")
    return {
        "schemaVersion": 1,
        "label": "coverage",
        "message": f"{pct:.1f}%",
        "color": colour,
    }


# The night's report (#3567), published under COVERAGE_DIR on BADGE_BRANCH
# beside the badge and served by docs.yml at the Pages site's /coverage/:
# a per-crate index, a page per crate listing its files, and a page per
# file with its lines, all read from the coverage run's coverage.lcov, so
# the page agrees with the table, the record and the floors.
COVERAGE_DIR = "coverage"
# Dark by default, and light by the toggle every page carries (_page), the
# choice kept in localStorage. The timing page shares it (timing_pages).
COVERAGE_CSS = """\
:root{color-scheme:dark;--bg:#0f1117;--panel:#171a22;--line:#272c38;
--text:#e3e6eb;--muted:#8b93a1;--accent:#6ea8fe;--good:#3fb950;--warn:#d29922;
--bad:#f85149;--hit:rgba(63,185,80,.14);--miss:rgba(248,81,73,.18)}
:root[data-theme=light]{color-scheme:light;--bg:#f6f7f9;--panel:#fff;
--line:#dde1e7;--text:#1f2328;--muted:#656d76;--accent:#0969da;--good:#1a7f37;
--warn:#9a6700;--bad:#cf222e;--hit:#dafbe1;--miss:#ffebe9}
*{box-sizing:border-box}
body{font:14px/1.45 system-ui,sans-serif;margin:0 auto;max-width:72em;
padding:1em 1.25em 3em;color:var(--text);background:var(--bg)}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:1.5em;margin:.2em 0}h2{font-size:1.1em;margin:1.6em 0 .6em}
.top{display:flex;align-items:center;justify-content:space-between;gap:1em}
.theme{font:inherit;color:var(--muted);background:var(--panel);cursor:pointer;
border:1px solid var(--line);border-radius:6px;padding:.25em .7em}
.crumbs,.meta,.muted{color:var(--muted)}.crumbs{margin:0}
.hero{display:flex;flex-wrap:wrap;gap:1.5em;align-items:center;margin:1em 0}
.ring{width:9em;height:9em}.ring .track{stroke:var(--line)}
.ring text{fill:var(--text);font-size:7.5px;font-weight:600}
.ring .sub{fill:var(--muted);font-size:3.6px;font-weight:400}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(9.5em,1fr));
gap:.75em;flex:1;min-width:18em}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:8px;
padding:.6em .8em}.tile b{display:block;font-size:1.4em}
.tile span{color:var(--muted);font-size:.85em}
.tile b .bad{color:var(--bad)}.tile b .good{color:var(--good)}
table{border-collapse:collapse;width:100%}
td,th{padding:.35em .6em;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}
th{color:var(--muted);font-weight:500;border-bottom:1px solid var(--line)}
.cov tr+tr td{border-top:1px solid var(--line)}
.cov tr.total th{color:var(--text);font-weight:600;border-top:2px solid var(--line)}
td.bar{width:45%;min-width:8em}
.track{position:relative;height:.7em;background:var(--line);border-radius:4px}
.fill{height:100%;border-radius:4px}
.flr{position:absolute;top:-.25em;bottom:-.25em;width:2px;background:var(--text)}
.muted{color:var(--muted)}.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.fill.good,.ring .good{background:var(--good);stroke:var(--good)}
.fill.warn,.ring .warn{background:var(--warn);stroke:var(--warn)}
.fill.bad,.ring .bad{background:var(--bad);stroke:var(--bad)}
.below{font-weight:600}
pre{margin:0;font:12px/1.4 ui-monospace,monospace}
.src{width:auto;min-width:100%}
.src td{padding:0 .6em;text-align:left;vertical-align:top}
.src td.n,.src td.c{text-align:right;color:var(--muted);user-select:none}
tr.hit{background:var(--hit)}tr.miss{background:var(--miss)}
"""
_THEME = (
    "<script>(function(){var t=localStorage.getItem('fb-theme');"
    "if(t)document.documentElement.dataset.theme=t})();"
    "function fbTheme(){var r=document.documentElement,"
    "t=r.dataset.theme==='light'?'dark':'light';r.dataset.theme=t;"
    "localStorage.setItem('fb-theme',t)}</script>"
)


def _nav(here: str) -> str:
    """The two reports' indexes link each other: siblings on the Pages
    site, under COVERAGE_DIR and TIMING_DIR; `here` is the one shown."""
    return " · ".join(
        f"<b>{label}</b>" if d == here else f'<a href="../{d}/">{label}</a>'
        for d, label in (("coverage", "coverage"), ("timing", "test and build time"))
    )


_TOGGLE = (
    '<button class="theme" onclick="fbTheme()" title="dark or light">theme</button>'
)


def _lcov_lines(text: str) -> dict[str, tuple[int, int, dict[int, int]]]:
    """An LCOV report's (lines found, lines hit, each DA line's count) per source
    file, a file named twice summed as test.py's lcov_files sums it."""
    files: dict[str, tuple[int, int, dict[int, int]]] = {}
    name = None
    found = hit = 0
    da: dict[int, int] = {}
    for line in text.splitlines():
        if line.startswith("SF:"):
            name, found, hit, da = line[3:], 0, 0, {}
        elif name is None:
            continue
        elif line.startswith("DA:"):
            number, count = (int(f) for f in line[3:].split(",")[:2])
            da[number] = da.get(number, 0) + count
        elif line.startswith("LF:"):
            found = int(line[3:])
        elif line.startswith("LH:"):
            hit = int(line[3:])
        elif line == "end_of_record":
            old = files.get(name, (0, 0, {}))
            merged = dict(old[2])
            for n, c in da.items():
                merged[n] = merged.get(n, 0) + c
            files[name] = (old[0] + found, old[1] + hit, merged)
            name = None
    return files


def _pct(covered: int, count: int) -> str:
    return f"{100.0 * covered / count:.1f}%" if count else "-"


def _grade(covered: int, count: int) -> str:
    """The badge's bands (BADGE_COLOURS) as the page's three classes, and
    `muted` for a crate or file with no lines to count."""
    if not count:
        return "muted"
    pct = 100.0 * covered / count
    return "good" if pct >= 90.0 else "warn" if pct >= 80.0 else "bad"


def _bar(covered: int, count: int, floor: float | None = None) -> str:
    """A horizontal bar of `covered` over `count`, with a tick at `floor`,
    red when it falls short of it."""
    pct = 100.0 * covered / count if count else 0.0
    short = floor is not None and count > 0 and pct < floor
    grade = "bad" if short else _grade(covered, count)
    tick = (
        f'<div class="flr" style="left:{floor:.1f}%" title="floor {floor:.1f}%"></div>'
        if floor is not None
        else ""
    )
    return (
        f'<td class="bar"><div class="track"><div class="fill'
        f' {grade}" style="width:{pct:.1f}%"></div>{tick}'
        "</div></td>"
    )


def _ring(covered: int, count: int, caption: str) -> str:
    """A donut of `covered` over `count`, its percentage in the middle."""
    pct = 100.0 * covered / count if count else 0.0
    return (
        '<svg class="ring" viewBox="0 0 42 42" role="img">'
        f"<title>{_pct(covered, count)} of lines covered</title>"
        '<circle class="track" cx="21" cy="21" r="15.9" fill="none"'
        ' stroke-width="4"/>'
        f'<circle class="{_grade(covered, count)}" cx="21" cy="21" r="15.9"'
        ' fill="none" stroke-width="4" stroke-linecap="round" pathLength="100"'
        f' stroke-dasharray="{pct:.2f} 100" transform="rotate(-90 21 21)"/>'
        f'<text x="21" y="22" text-anchor="middle">{_pct(covered, count)}</text>'
        f'<text class="sub" x="21" y="29" text-anchor="middle">'
        f"{html.escape(caption)}</text></svg>"
    )


def _tiles(tiles: list[tuple[str, str]]) -> str:
    return (
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><b>{value}</b><span>{label}</span></div>'
            for value, label in tiles
        )
        + "</div>"
    )


def _page(title: str, depth: int, body: str) -> str:
    css = "../" * depth + "style.css"
    return (
        '<!doctype html><html lang="en" data-theme="dark"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f'<link rel="stylesheet" href="{css}">{_THEME}'
        f"<title>{html.escape(title)}</title><body>{body}</body></html>\n"
    )


def _header(title: str, crumbs: str = "") -> str:
    """A page's heading with the theme toggle, under its breadcrumbs."""
    return (
        f'<p class="crumbs">{crumbs}</p>' if crumbs else ""
    ) + f'<div class="top"><h1>{title}</h1>{_TOGGLE}</div>'


def coverage_pages(
    record: dict,
    lcov: str,
    root: Path,
    members: dict[str, str],
    floors: dict | None,
    read: Callable[[str], str] | None = None,
) -> dict[str, str]:
    """The night's HTML report from `lcov` (coverage.lcov's text): each
    page's path under COVERAGE_DIR to its text. `index.html` is the
    record's commit and date, the total as a ring with its tiles, and the
    per-crate table, lowest first (a bar against the floor from `floors`,
    test.py's coverage_floors, or none, covered over lines, the percentage
    and the floor); `crates/<name>.html` a crate's files, lowest first,
    each with its bar; and `files/<path>.html` a file's source (`read`,
    its path to its text; the file on disk by default), each counted line
    marked hit or missed with its count. A file belongs to the member
    (`members`, its directory relative to `root` with a trailing slash, to
    its name) whose directory holds it, as test.py's coverage_table places
    it. Raises MetricsError when a crate's totals differ from the
    record's."""
    read = read or (lambda p: Path(p).read_text())
    crates: dict[str, dict[str, tuple[int, int, dict[int, int]]]] = {
        name: {} for name in record["crates"]
    }
    for path, row in _lcov_lines(lcov).items():
        try:
            rel = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            continue
        owner = max((d for d in members if rel.startswith(d)), key=len, default=None)
        if owner is not None and members[owner] in crates:
            crates[members[owner]][rel] = row
    for name, files in crates.items():
        got = {
            "count": sum(f[0] for f in files.values()),
            "covered": sum(f[1] for f in files.values()),
        }
        if got != record["crates"][name]:
            raise MetricsError(
                f"{name}: the report counts {got}, the record {record['crates'][name]}"
            )

    def bar(entry: dict | None) -> float | None:
        return None if entry is None or "exempt" in entry else entry["floor"]

    def floor(entry: dict | None) -> str:
        if entry is None:
            return "-"
        return "exempt" if "exempt" in entry else f"{entry['floor']:.1f}%"

    def below(row: dict, entry: dict | None) -> bool:
        at = bar(entry)
        return (
            at is not None
            and row["count"] > 0
            and (100.0 * row["covered"] / row["count"] < at)
        )

    def ratio(row: dict) -> float:
        return row["covered"] / row["count"] if row["count"] else 1.0

    e = html.escape
    commit = record["commit"]
    when = record["started"][:16].replace("T", " ")
    stamp = (
        f'<p class="meta"><code title="{e(commit)}">{e(commit[:12])}</code>'
        f" &middot; {e(when)} UTC &middot; nightly on"
        f" {e(record['backend'])} ({e(record['preset'])})</p>"
    )
    crate_floors = (floors or {}).get("crates", {})
    head = (
        "<tr><th>crate</th><th></th><th>covered/lines</th><th>%</th><th>floor</th></tr>"
    )
    rows = []
    for name, row in sorted(record["crates"].items(), key=lambda x: ratio(x[1])):
        entry = crate_floors.get(name)
        short = below(row, entry)
        grade = "bad" if short else _grade(row["covered"], row["count"])
        mark = " below" if short else ""
        rows.append(
            f'<tr><td><a href="crates/{e(name)}.html">{e(name)}</a></td>'
            f"{_bar(row['covered'], row['count'], bar(entry))}"
            f"<td>{row['covered']}/{row['count']}</td>"
            f'<td class="{grade}{mark}">{_pct(row["covered"], row["count"])}</td>'
            f"<td>{floor(entry)}</td></tr>"
        )
    total = record["lines"]
    entry = (floors or {}).get("total")
    rows.append(
        f'<tr class="total"><th>total</th><th></th>'
        f"<th>{total['covered']}/{total['count']}</th>"
        f"<th>{_pct(total['covered'], total['count'])}</th><th>{floor(entry)}</th>"
        "</tr>"
    )
    short = sum(below(r, crate_floors.get(n)) for n, r in record["crates"].items())
    tiles = _tiles(
        [
            (f"{total['covered']:,}", "lines covered"),
            (f"{total['count'] - total['covered']:,}", "lines missed"),
            (str(len(record["crates"])), "crates"),
            (str(sum(len(f) for f in crates.values())), "files"),
            (
                f'<span class="{"bad" if short else "good"}">{short}</span>',
                "crates below their floor",
            ),
        ]
    )
    pages = {
        "style.css": COVERAGE_CSS,
        "index.html": _page(
            "free-breakfast coverage",
            0,
            _header("free-breakfast coverage", _nav("coverage"))
            + stamp
            + '<section class="hero">'
            + _ring(total["covered"], total["count"], f"floor {floor(entry)}")
            + tiles
            + "</section><h2>By crate</h2>"
            + f'<table class="cov">{head}{"".join(rows)}</table>',
        ),
    }
    for name, files in crates.items():
        lines = [
            f'<tr><td><a href="../files/{e(rel)}.html">{e(rel)}</a></td>'
            f"{_bar(hit, found)}<td>{hit}/{found}</td>"
            f'<td class="{_grade(hit, found)}">{_pct(hit, found)}</td></tr>'
            for rel, (found, hit, _) in sorted(
                files.items(), key=lambda x: (x[1][1] / x[1][0] if x[1][0] else 1, x[0])
            )
        ]
        row = record["crates"][name]
        entry = crate_floors.get(name)
        pages[f"crates/{name}.html"] = _page(
            name,
            1,
            _header(e(name), '<a href="../index.html">coverage</a> / ' + e(name))
            + '<section class="hero">'
            + _ring(row["covered"], row["count"], f"floor {floor(entry)}")
            + _tiles(
                [
                    (f"{row['covered']:,}", "lines covered"),
                    (f"{row['count'] - row['covered']:,}", "lines missed"),
                    (str(len(files)), "files"),
                ]
            )
            + "</section><h2>By file</h2>"
            '<table class="cov"><tr><th>file</th><th></th><th>covered/lines</th>'
            f"<th>%</th></tr>{''.join(lines)}</table>",
        )
        for rel, (found, hit, da) in files.items():
            try:
                source = read(str(Path(root) / rel)).splitlines()
            except (OSError, UnicodeDecodeError):
                source = []
            last = max([len(source), *da])
            out = []
            for n in range(1, last + 1):
                code = e(source[n - 1]) if n <= len(source) else ""
                if n in da:
                    cls, count = ("hit" if da[n] else "miss"), str(da[n])
                else:
                    cls, count = "", ""
                out.append(
                    f'<tr class="{cls}"><td class="n">{n}</td><td class="c">{count}'
                    f"</td><td><pre>{code}</pre></td></tr>"
                )
            depth = 1 + rel.count("/")
            up = "../" * depth
            pages[f"files/{rel}.html"] = _page(
                rel,
                depth,
                _header(
                    e(rel),
                    f'<a href="{up}index.html">coverage</a> / <a href="{up}crates/'
                    f'{e(name)}.html">{e(name)}</a>',
                )
                + f'<p class="meta">{hit}/{found} lines,'
                f' <span class="{_grade(hit, found)}">{_pct(hit, found)}</span></p>'
                + ("" if source else "<p>The source could not be read.</p>")
                + f'<table class="src">{"".join(out)}</table>',
            )
    return pages


def publish_badge(
    record: dict,
    repo: Path,
    remote: str = "origin",
    pages: dict[str, str] | None = None,
) -> str:
    """Force-push `record`'s badge (coverage_badge) to BADGE_BRANCH on
    `remote` as a parentless commit holding BADGE_FILE and, under
    COVERAGE_DIR, `pages` (coverage_pages), beside the branch's TIMING_DIR
    as it was (publish_pages). The commit's SHA."""
    files = {
        BADGE_FILE: json.dumps(coverage_badge(record), separators=(",", ":")) + "\n",
        **{f"{COVERAGE_DIR}/{p}": text for p, text in (pages or {}).items()},
    }
    message = (
        f"badges: coverage {coverage_badge(record)['message']}"
        f" at {record['commit'][:12]}"
    )
    return publish_pages(files, (TIMING_DIR,), message, repo, remote)


def publish_pages(
    files: dict[str, str],
    keep: tuple[str, ...],
    message: str,
    repo: Path,
    remote: str = "origin",
) -> str:
    """Force-push `files` (each path to its text) to BADGE_BRANCH on
    `remote` as one parentless commit, with the entries of the branch's
    commit there now that lie under `keep` (a file, or a directory's
    whole tree) carried over, so the branch stays one commit and one
    publisher does not drop another's. Built with plumbing through a
    throwaway index, so no worktree, index or ref of `repo` changes. The
    commit's SHA."""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(_git_env(), GIT_INDEX_FILE=str(Path(tmp) / "index"))
        paths = sorted(files)
        staged = []
        for i, path in enumerate(paths):
            staged.append(Path(tmp) / f"{i}")
            staged[-1].write_text(files[path])

        def git(*args: str, stdin: str | None = None) -> str:
            proc = subprocess.run(
                ["git", "-C", str(repo), *args],
                input=stdin,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise MetricsError(f"git {args[0]}: {proc.stderr.strip()}")
            return proc.stdout

        info = ""
        head = git("ls-remote", remote, f"refs/heads/{BADGE_BRANCH}").split()
        if head and keep:
            git("fetch", "--quiet", "--no-write-fetch-head", remote, head[0])
            for line in git("ls-tree", "-r", "--full-tree", head[0]).splitlines():
                path = line.split("\t", 1)[1]
                if path not in files and any(
                    path == k or path.startswith(f"{k}/") for k in keep
                ):
                    info += line + "\n"
        names = "".join(f"{s}\n" for s in staged)
        blobs = git("hash-object", "-w", "--stdin-paths", stdin=names).split()
        info += "".join(f"100644 {b}\t{p}\n" for b, p in zip(blobs, paths, strict=True))
        git("update-index", "--add", "--index-info", stdin=info)
        tree = git("write-tree").strip()
    sha = _git(repo, "commit-tree", tree, "-m", message).stdout.strip()
    _git(repo, "push", "--force", "--quiet", remote, f"{sha}:refs/heads/{BADGE_BRANCH}")
    return sha


# --- the timing page (#3612) -------------------------------------------------

# Where test and build time goes, and which commits moved it
# (docs/testing.md, "Metrics"), published under TIMING_DIR on BADGE_BRANCH
# beside the coverage report and served by docs.yml at the site's /timing/.
TIMING_DIR = "timing"
# The push gate's budget (docs/testing.md, "Gates"), in seconds.
GATE_BUDGET = 300.0
# A binary's or a case's time moved when it changed by more than both.
MOVED_RATIO = 0.20
MOVED_SECONDS = 1.0


def timing_records(worktree: Path, host: str) -> list[dict]:
    """`host`'s `nightly` and `push` records with times (schema 2 and up) in
    runs/ of the `metrics` worktree, oldest first: only one host's records
    are a timing series."""
    out = []
    for path in sorted((Path(worktree) / "runs").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if (
                record.get("kind") in KINDS
                and record.get("schema", 1) >= 2
                and record.get("host") == host
            ):
                out.append(record)
    return sorted(out, key=lambda r: r["started"])


def timing_binaries(record: dict, slow: set[str]) -> dict[str, dict]:
    """The record's cargo test binaries, keyed by `binary` as its `cases`
    name it (`cargo <package> <source>`): each one's `package` (a
    doc-test's crate, hyphenated), `count` of cases, `cases` (each case's
    name to its seconds; a push's are none), `gate` (the seconds of its
    gate-set cases: those `slow`, the "Slow cases" list's nightly-only
    names, does not name) and `all` (every case's seconds; None for a
    push, which ran the gate set alone). A case with no time counts 0 s."""
    out: dict[str, dict] = {}
    if record["kind"] == "push":
        for b in (record.get("tier4") or {}).get("binaries", []):
            out[b["binary"]] = {
                "package": b["binary"].split()[1].replace("_", "-"),
                "count": b["cases"],
                "cases": {},
                "gate": b["seconds"],
                "all": None,
            }
        return out
    for case in record.get("cases", []):
        binary = str(case.get("binary", ""))
        if not binary.startswith("cargo "):
            continue
        row = out.setdefault(
            binary,
            {
                "package": binary.split()[1].replace("_", "-"),
                "count": 0,
                "cases": {},
                "gate": 0.0,
                "all": 0.0,
            },
        )
        seconds = case.get("seconds") or 0.0
        row["count"] += 1
        row["cases"][case["name"]] = seconds
        row["all"] += seconds
        if case["name"].rsplit("::", 1)[-1] not in slow:
            row["gate"] += seconds
    return out


def _moved(old: float, new: float) -> bool:
    return abs(new - old) > MOVED_SECONDS and abs(new - old) > MOVED_RATIO * old


def timing_moves(old: dict, new: dict, slow: set[str]) -> dict:
    """What moved from record `old` to `new`, two of one series (one kind,
    one preset): `binaries` and `cases` whose time moved (MOVED_RATIO and
    MOVED_SECONDS), each `(key, old s, new s)`; `new` and `removed`, each
    `(key, seconds, cases)`, a binary that came or went whole as one entry
    and its cases not again; `total`, the common binaries' `(old s, new
    s)`; and `load`, the total's ratio when it moved while no binary's
    share of it did (every binary moved together: the box, not the code),
    with `binaries` and `cases` then empty; else None. A nightly's time is
    every case's, a push's the gate set's; between two pushes only the
    crates both ran are compared."""
    field = "gate" if new["kind"] == "push" else "all"
    a, b = timing_binaries(old, slow), timing_binaries(new, slow)
    if new["kind"] == "push":
        both = set((old.get("tier4") or {}).get("crates", [])) & set(
            (new.get("tier4") or {}).get("crates", [])
        )
        a = {k: v for k, v in a.items() if v["package"] in both}
        b = {k: v for k, v in b.items() if v["package"] in both}
    common = sorted(set(a) & set(b))
    binaries = [(k, a[k][field], b[k][field]) for k in common]
    cases = []
    added = [(k, b[k][field], b[k]["count"]) for k in sorted(set(b) - set(a))]
    removed = [(k, a[k][field], a[k]["count"]) for k in sorted(set(a) - set(b))]
    for k in common:
        ca, cb = a[k]["cases"], b[k]["cases"]
        cases += [(n, ca[n], cb[n]) for n in sorted(set(ca) & set(cb))]
        added += [(n, cb[n], 1) for n in sorted(set(cb) - set(ca))]
        removed += [(n, ca[n], 1) for n in sorted(set(ca) - set(cb))]
    total = (sum(x[1] for x in binaries), sum(x[2] for x in binaries))
    load = None
    if _moved(*total) and total[0] > 0 and total[1] > 0:
        shares = [
            (n / total[1]) / (o / total[0])
            for _, o, n in binaries
            if max(o, n) >= MOVED_SECONDS and o > 0
        ]
        if all(1 / (1 + MOVED_RATIO) <= s <= 1 + MOVED_RATIO for s in shares):
            load = total[1] / total[0]
    return {
        "binaries": [] if load else [x for x in binaries if _moved(*x[1:])],
        "cases": [] if load else [x for x in cases if _moved(*x[1:])],
        "new": added,
        "removed": removed,
        "total": total,
        "load": load,
    }


def _fmt_s(seconds: float) -> str:
    """Seconds as a tile shows them: `s` under two minutes, else `m` (and
    `h` over two hours), to one decimal."""
    if seconds < 120:
        return f"{seconds:.1f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def _span(value: float, top: float, cls: str, title: str = "") -> str:
    """A bar cell of `value` over `top`."""
    pct = 100.0 * value / top if top > 0 else 0.0
    tip = f' title="{html.escape(title)}"' if title else ""
    return (
        f'<td class="bar"{tip}><div class="track"><div class="fill {cls}"'
        f' style="width:{min(pct, 100.0):.1f}%"></div></div></td>'
    )


def _stack(gate: float, every: float, top: float) -> str:
    """A bar cell of `gate` (the gate set's seconds) and, after it, the
    rest of `every` (the nightly-only seconds), both over `top`."""
    g = 100.0 * gate / top if top > 0 else 0.0
    n = 100.0 * (every - gate) / top if top > 0 else 0.0
    return (
        f'<td class="bar" title="{gate:.2f} s gate set, {every - gate:.2f} s'
        f' nightly only"><div class="track stack"><div class="fill gate"'
        f' style="width:{g:.1f}%"></div><div class="fill all"'
        f' style="width:{n:.1f}%"></div></div></td>'
    )


def _delta(old: float, new: float) -> str:
    """`new - old` as a signed chip: red when slower, green when faster."""
    d = new - old
    cls = "bad" if d > 0 else "good" if d < 0 else "muted"
    pct = f" ({100.0 * d / old:+.0f}%)" if old > 0 else ""
    return f'<span class="{cls}">{d:+.2f} s{pct}</span>'


def _trend(
    series: list[tuple[str, str, list[float | None]]],
    labels: list[str],
    budget: float | None = None,
) -> str:
    """An inline SVG line chart with a y axis: each of `series` (its name,
    its CSS class, a value a label, None for no point), one point a label,
    oldest first; a dashed line at `budget`; each point titled with its
    label and value."""
    values = [v for _, _, vs in series for v in vs if v is not None]
    if not values or not labels:
        return ""
    w, h, left, right, top_pad, bottom = 760, 200, 44, 10, 10, 24
    peak = max(values + ([budget] if budget else [])) or 1.0
    unit = 10 ** math.floor(math.log10(peak / 4))
    tick = next(k * unit for k in (1, 2, 2.5, 5, 10) if k * unit * 4 >= peak)
    top = tick * 4
    step = (w - left - right) / max(len(labels) - 1, 1)

    def x(i: int) -> float:
        return left + i * step

    def y(v: float) -> float:
        return top_pad + (h - top_pad - bottom) * (1 - v / top)

    grid = []
    for k in range(5):
        v = top * k / 4
        grid.append(
            f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(v):.1f}"'
            f' y2="{y(v):.1f}"/><text class="axis" x="{left - 6}" y="{y(v) + 3:.1f}"'
            f' text-anchor="end">{v:g} s</text>'
        )
    if budget:
        grid.append(
            f'<line class="budget" x1="{left}" x2="{w - right}" y1="{y(budget):.1f}"'
            f' y2="{y(budget):.1f}"><title>budget {budget:.0f} s</title></line>'
        )
    ticks = sorted({0, len(labels) - 1, (len(labels) - 1) // 2})
    for i in ticks:
        anchor = "start" if i == 0 else "end" if i == len(labels) - 1 else "middle"
        grid.append(
            f'<text class="axis" x="{x(i):.1f}" y="{h - 6}" text-anchor="{anchor}">'
            f"{html.escape(labels[i][:10])}</text>"
        )
    lines = []
    for name, cls, vs in series:
        pts = [(x(i), y(v), labels[i], v) for i, v in enumerate(vs) if v is not None]
        line = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
        dots = "".join(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3"><title>{html.escape(name)},'
            f" {html.escape(lab)}: {v:.1f} s</title></circle>"
            for px, py, lab, v in pts
        )
        lines.append(
            f'<g class="s {cls}"><polyline fill="none" points="{line}"/>{dots}</g>'
        )
    legend = "".join(
        f'<span class="key {cls}"><i></i>{html.escape(name)}</span>'
        for name, cls, _ in series
    ) + (
        f'<span class="key budget"><i></i>push gate budget {budget:.0f} s</span>'
        if budget
        else ""
    )
    return (
        f'<figure class="trend"><div class="legend">{legend}</div>'
        f'<svg viewBox="0 0 {w} {h}" role="img">{"".join(grid)}'
        f"{''.join(lines)}</svg></figure>"
    )


def _spark(name: str, href: str, labels: list[str], points: list[float]) -> str:
    """A small card: a crate's name, its latest value, its change from the
    night before, and an inline SVG line of `points`, one a label."""
    w, h, pad = 160, 36, 3
    top = max(points) or 1.0
    step = (w - 2 * pad) / max(len(points) - 1, 1)
    xy = [
        (pad + i * step, h - pad - (h - 2 * pad) * v / top)
        for i, v in enumerate(points)
    ]
    line = " ".join(f"{px:.1f},{py:.1f}" for px, py in xy)
    dots = "".join(
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2"><title>{html.escape(lab)}:'
        f" {v:.1f} s</title></circle>"
        for (px, py), lab, v in zip(xy, labels, points, strict=True)
    )
    change = _delta(points[-2], points[-1]) if len(points) > 1 else ""
    return (
        f'<div class="spark"><div><a href="{href}">{html.escape(name)}</a>'
        f"<b>{points[-1]:.1f} s</b></div><small>{change}</small>"
        f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img">'
        f'<polyline fill="none" points="{line}"/>{dots}</svg></div>'
    )


def _build_seconds(build: dict | None) -> float | None:
    """A schema-3 build's seconds, the CMake project's and cargo's; None
    for a record without one."""
    if not build or "cargo_seconds" not in build:
        return None
    return (build.get("cmake_seconds") or 0.0) + (build.get("cargo_seconds") or 0.0)


def _environment(old: dict, new: dict) -> list[str]:
    """The driver and toolchain versions that differ between two records."""
    a = {"driver": (old.get("gpu") or {}).get("driver"), **(old.get("toolchain") or {})}
    b = {"driver": (new.get("gpu") or {}).get("driver"), **(new.get("toolchain") or {})}
    return [
        f"{k} {a.get(k)} -> {b.get(k)}"
        for k in sorted(set(a) | set(b))
        if a.get(k) != b.get(k)
    ]


# The README's timing badge, a shields.io endpoint read like BADGE_FILE,
# from TIMING_DIR on BADGE_BRANCH.
TIMING_BADGE = "badge.json"


def timing_badge(slowest: float | None, gate_total: float) -> dict:
    """The newest nightly as a shields.io endpoint badge: the slowest
    tier-4 selection's gate-set seconds against GATE_BUDGET, coloured as
    the page's budget bars are; the whole gate set's seconds, grey, where
    there are no selections."""
    if slowest is None:
        message, colour = f"gate set {gate_total:.0f} s", "lightgrey"
    else:
        share = slowest / GATE_BUDGET
        colour = "red" if share > 1 else "yellow" if share > 0.75 else "brightgreen"
        message = f"{slowest:.0f} s of {GATE_BUDGET:.0f} s"
    return {
        "schemaVersion": 1,
        "label": "push gate",
        "message": message,
        "color": colour,
    }


# What moved it: the newest comparisons open; the rest folded under one
# summary, so the page opens on the night's state rather than its history.
MOVES_SHOWN = 12
# A comparison's biggest moves shown; the rest folded under "N more".
MOVE_ROWS = 8
# The extra rules the timing pages add to COVERAGE_CSS.
TIMING_CSS = """\
:root{--c2:#d2a8ff}:root[data-theme=light]{--c2:#8250df}
.fill.gate{background:var(--accent)}.fill.all{background:var(--c2)}
.fill.muted{background:var(--muted)}
.scroll{overflow-x:auto}
.tile b small{font-size:.6em;color:var(--muted);font-weight:400}
.trend{margin:.5em 0 1em;background:var(--panel);border:1px solid var(--line);
border-radius:8px;padding:.6em .8em}
.trend svg{width:100%;height:auto;display:block}
.trend .grid{stroke:var(--line);stroke-width:1}
.trend .axis{fill:var(--muted);font-size:10px}
.trend .budget{stroke:var(--bad);stroke-width:1.5;stroke-dasharray:6 4}
.s polyline{stroke-width:2}.s circle{stroke:var(--panel);stroke-width:1}
.s.gate polyline{stroke:var(--accent)}.s.gate circle{fill:var(--accent)}
.s.all polyline{stroke:var(--c2)}.s.all circle{fill:var(--c2)}
.legend{display:flex;flex-wrap:wrap;gap:1em;color:var(--muted);font-size:.85em}
.key i{display:inline-block;width:1.2em;height:3px;margin-right:.4em;
vertical-align:middle;border-radius:2px}
.key.gate i{background:var(--accent)}.key.all i{background:var(--c2)}
.key.budget i{background:var(--bad)}
.sparks{display:grid;grid-template-columns:repeat(auto-fill,minmax(13em,1fr));
gap:.6em}
.spark{background:var(--panel);border:1px solid var(--line);border-radius:8px;
padding:.45em .7em}.spark div{display:flex;justify-content:space-between}
.spark small{font-size:.8em}
.spark svg{width:100%;height:2.4em;display:block;margin-top:.2em}
.spark polyline{stroke:var(--accent);stroke-width:1.5;
vector-effect:non-scaling-stroke}
.spark circle{fill:transparent}.spark circle:hover{fill:var(--accent)}
.move{background:var(--panel);border:1px solid var(--line);border-radius:8px;
padding:.5em .8em;margin:.6em 0}
.move h3{font-size:1em;margin:0;display:flex;flex-wrap:wrap;gap:.4em .8em;
align-items:baseline;font-weight:500}
.move table{margin:.4em 0}.move td{padding:.2em .5em}
.move td:first-child{white-space:normal;word-break:break-all}
.still{color:var(--muted);margin:.25em 0;font-size:.9em}
.pill{display:inline-block;font-size:.78em;padding:0 .5em;border-radius:1em;
border:1px solid var(--line);color:var(--muted)}
.pill.new{color:var(--good);border-color:var(--good)}
.pill.removed{color:var(--bad);border-color:var(--bad)}
.load{color:var(--warn)}
details>summary{cursor:pointer;color:var(--muted);margin:.3em 0}
.bin summary{color:var(--text)}
.bin{border-top:1px solid var(--line);padding:.2em 0}
.cases td:first-child{white-space:normal;word-break:break-all;
font:12px/1.4 ui-monospace,monospace}
.track.stack{display:flex}.track.stack .fill{border-radius:0}
.track.stack .fill:first-child{border-radius:4px 0 0 4px}
"""


def timing_pages(
    records: list[dict],
    testing_md: str,
    host: str,
    selections: dict[str, list[str]] | None = None,
    log: Callable[[str, str], list[str] | None] | None = None,
    url: str | None = None,
) -> dict[str, str]:
    """The timing page from `host`'s `records` (timing_records), each
    page's path under TIMING_DIR to its text. `index.html` holds the
    newest nightly's totals as tiles, each tier-4 selection in
    `selections` (a crate to the crates a change to it tests) as a bar
    against GATE_BUDGET, "Now" (the newest nightly's per-crate gate-set
    and unskipped seconds, binaries, cases and build seconds, with their
    totals), "Over time" (a chart a night of the gate set's total and the
    build's, and a small one of each crate's) and "What moved it"
    (timing_moves for each consecutive pair of one kind and preset, newest
    first, the MOVES_SHOWN newest open and MOVE_ROWS moves of each, with
    `log(old, new)`'s `git log --oneline old..new`, None when git cannot
    say). `crates/<crate>.html`
    lists a crate's binaries in the newest nightly, slowest first, each
    opening to its cases, slowest first. `url` is the repository's web
    address, which links each commit."""
    slow = slow_case_list(testing_md)[0]
    e = html.escape

    def commit(sha: str) -> str:
        code = f"<code>{e(sha[:12])}</code>"
        return f'<a href="{e(url)}/commit/{e(sha)}">{code}</a>' if url else code

    nights = [r for r in records if r["kind"] == "nightly"]
    now = nights[-1] if nights else None
    pages = {"style.css": COVERAGE_CSS + TIMING_CSS}
    body = [_header("Test and build time", _nav("timing"))]
    crates: dict[str, dict] = {}
    if now is None:
        body.append(
            f'<p class="meta">{e(host)}. A report: it gates nothing.</p>'
            "<h2>Now</h2><p>No nightly record of this host carries case times.</p>"
        )
    else:
        binaries = timing_binaries(now, slow)
        for name, row in binaries.items():
            c = crates.setdefault(
                row["package"], {"gate": 0.0, "all": 0.0, "binaries": {}, "cases": 0}
            )
            c["gate"] += row["gate"]
            c["all"] += row["all"]
            c["cases"] += row["count"]
            c["binaries"][name] = row
        # The newest build's crates, of the nightly's preset where one has
        # them: a build for the other card compiles other kernels.
        built = sorted(
            (r for r in records if (r.get("build") or {}).get("crates")),
            key=lambda r: (r["preset"] == now["preset"], r["started"]),
        )
        built = built[-1] if built else None
        build_crates = built["build"]["crates"] if built else {}
        gpu = now.get("gpu") or {}
        tools = ", ".join(f"{k} {v}" for k, v in (now.get("toolchain") or {}).items())
        gate_total = sum(c["gate"] for c in crates.values())
        all_total = sum(c["all"] for c in crates.values())
        body.append(
            f'<p class="meta">{commit(now["commit"])} · nightly of'
            f" {e(now['started'][:16].replace('T', ' '))}Z · {e(now['preset'])} on"
            f" the {e(str(gpu.get('name')))} · {e(host)} · driver"
            f" {e(str(gpu.get('driver')))}, {e(tools)}. A report: it gates"
            " nothing.</p>"
        )
        picked = {
            name: (len(p), sum(crates.get(c, {}).get("gate", 0.0) for c in p))
            for name, p in (selections or {}).items()
        }
        worst = max(picked.items(), key=lambda kv: kv[1][1]) if picked else None
        over = sum(1 for _, s in picked.values() if s > GATE_BUDGET)
        build_s = _build_seconds(built["build"]) if built else None
        tiles = [
            (_fmt_s(gate_total), "gate set, every crate"),
            (_fmt_s(all_total), "unskipped (nightly)"),
            ("-" if build_s is None else _fmt_s(build_s), "build, CMake + cargo"),
            (f"{sum(c['cases'] for c in crates.values())}", "cases"),
            (f"{len(binaries)}", "test binaries"),
        ]
        if worst:
            share = 100.0 * worst[1][1] / GATE_BUDGET
            grade = "bad" if share > 100 else "warn" if share > 75 else "good"
            tiles.append(
                (
                    f'<span class="{grade}">{share:.0f}%</span>'
                    f" <small>{e(worst[0])}</small>",
                    f"slowest push of {GATE_BUDGET:.0f} s; {over} over",
                )
            )
        body.append(f'<div class="hero">{_tiles(tiles)}</div>')
        pages[TIMING_BADGE] = (
            json.dumps(
                timing_badge(worst[1][1] if worst else None, gate_total),
                separators=(",", ":"),
            )
            + "\n"
        )

        if picked:
            top = max(*(s for _, s in picked.values()), GATE_BUDGET)
            rows = []
            for name, (n, s) in sorted(picked.items(), key=lambda kv: -kv[1][1]):
                share = 100.0 * s / GATE_BUDGET
                grade = "bad" if share > 100 else "warn" if share > 75 else "good"
                flr = 100.0 * GATE_BUDGET / top
                rows.append(
                    f"<tr><td>{e(name)}</td>"
                    f'<td class="bar"><div class="track"><div class="fill {grade}"'
                    f' style="width:{100.0 * s / top:.1f}%"></div>'
                    f'<div class="flr" style="left:{flr:.1f}%"'
                    f' title="budget {GATE_BUDGET:.0f} s"></div></div></td>'
                    f"<td>{n}</td><td>{s:.2f}</td>"
                    f'<td class="{grade}">{share:.0f}%</td></tr>'
                )
            body.append(
                f'<h2>Push gate budget</h2><p class="muted">The gate-set seconds a'
                f" change to each crate costs (it and every dependent that links),"
                f" against the push gate's {GATE_BUDGET:.0f} s; the tick is the"
                " budget. Summed from the cases, so each binary's start and the"
                " card's setup are left out.</p>"
                '<div class="scroll"><table class="cov"><tr><th>a change to</th>'
                "<th></th><th>crates tested</th><th>gate set s</th>"
                f"<th>of {GATE_BUDGET:.0f} s</th></tr>{''.join(rows)}</table></div>"
            )

        top = max((c["gate"] for c in crates.values()), default=0.0)
        head = (
            "<tr><th>crate</th><th></th><th>gate set s</th><th>unskipped s</th>"
            "<th>binaries</th><th>cases</th><th>build s</th></tr>"
        )
        rows = []
        for name, c in sorted(crates.items(), key=lambda kv: (-kv[1]["gate"], kv[0])):
            b = build_crates.get(name)
            rows.append(
                f'<tr><td><a href="crates/{e(name)}.html">{e(name)}</a></td>'
                + _span(c["gate"], top, "gate", f"{c['gate']:.2f} s gate set")
                + f"<td>{c['gate']:.2f}</td><td>{c['all']:.2f}</td>"
                f"<td>{len(c['binaries'])}</td><td>{c['cases']}</td>"
                f"<td>{'-' if b is None else f'{b:.2f}'}</td></tr>"
            )
        rows.append(
            f'<tr class="total"><th>total</th><th></th><th>{gate_total:.2f}</th>'
            f"<th>{all_total:.2f}</th><th>{len(binaries)}</th>"
            f"<th>{sum(c['cases'] for c in crates.values())}</th>"
            f"<th>{sum(build_crates.values()):.2f}</th></tr>"
        )
        body.append(
            '<h2>Now</h2><p class="muted">Per crate, slowest gate set first. Gate'
            " set: the cases the gates run, with <code>FREE_BREAKFAST_FAST_TESTS"
            '</code> set (every case the "Slow cases" list does not name);'
            " unskipped: every case, as the nightly runs them.</p>"
            f'<div class="scroll"><table class="cov">{head}{"".join(rows)}'
            "</table></div>"
        )
        if built:
            b = built["build"]
            body.append(
                f'<p class="muted">Build: the {e(built["kind"])} of'
                f" {e(built['started'])} at {commit(built['commit'])}"
                f" ({e(built['preset'])}, {e(b['mode'])}, wrapper"
                f" {e(str(b['wrapper']))}): CMake {b['cmake_seconds']:.1f} s,"
                f" <code>cargo test --no-run</code> {b['cargo_seconds']:.1f} s,"
                f" {b['compiled']} package(s) compiled and {b['fresh']} fresh.</p>"
            )
        else:
            body.append(
                '<p class="muted">Build: no record of this host carries a build\'s'
                " crates.</p>"
            )
        for name, c in crates.items():
            bins = sorted(c["binaries"].items(), key=lambda kv: -kv[1]["all"])
            btop = max((row["all"] for _, row in bins), default=0.0)
            table = "".join(
                f"<tr><td><code>{e(binary)}</code></td>"
                + _stack(row["gate"], row["all"], btop)
                + f"<td>{row['gate']:.2f}</td><td>{row['all']:.2f}</td>"
                f"<td>{row['count']}</td></tr>"
                for binary, row in bins
            )
            out = []
            for binary, row in bins:
                ctop = max(row["cases"].values(), default=0.0)
                cases = "".join(
                    f"<tr><td>{e(n)}</td>"
                    + _span(
                        s,
                        ctop,
                        "all" if n.rsplit("::", 1)[-1] in slow else "gate",
                    )
                    + f"<td>{s:.2f}</td><td>"
                    + (
                        '<span class="pill">nightly only</span>'
                        if n.rsplit("::", 1)[-1] in slow
                        else ""
                    )
                    + "</td></tr>"
                    for n, s in sorted(row["cases"].items(), key=lambda kv: -kv[1])
                )
                out.append(
                    f'<details class="bin"><summary><code>{e(binary)}</code>:'
                    f" {row['gate']:.2f} s gate set, {row['all']:.2f} s unskipped,"
                    f" {row['count']} case(s)</summary>"
                    f'<div class="scroll"><table class="cases">{cases}</table></div>'
                    "</details>"
                )
            b = build_crates.get(name)
            pages[f"crates/{name}.html"] = _page(
                name,
                1,
                _header(e(name), '<a href="../index.html">timing</a> / ' + e(name))
                + f'<p class="meta">{commit(now["commit"])} · nightly of'
                f" {e(now['started'][:16].replace('T', ' '))}Z, binaries slowest"
                " first.</p>"
                + _tiles(
                    [
                        (_fmt_s(c["gate"]), "gate set"),
                        (_fmt_s(c["all"]), "unskipped"),
                        ("-" if b is None else _fmt_s(b), "build"),
                        (f"{len(c['binaries'])}", "binaries"),
                        (f"{c['cases']}", "cases"),
                    ]
                )
                + "<h2>Binaries</h2>"
                + '<div class="legend"><span class="key gate"><i></i>gate set</span>'
                '<span class="key all"><i></i>nightly only</span></div>'
                + '<div class="scroll"><table class="cov"><tr><th>binary</th>'
                "<th></th><th>gate set s</th><th>unskipped s</th>"
                f"<th>cases</th></tr>{table}</table></div>"
                + "<h2>Cases</h2>"
                + '<p class="muted">Each binary opens to its cases, slowest first;'
                " a case the gates skip is marked nightly only.</p>" + "".join(out),
            )

    # Over time: one point a night, of the newest nightly's preset.
    series = [r for r in nights if now and r["preset"] == now["preset"]]
    charts = []
    if series:
        per = [timing_binaries(r, slow) for r in series]
        label = [f"{r['started'][:10]} {r['commit'][:12]}" for r in series]
        charts.append(
            _trend(
                [
                    (
                        "gate set, every crate",
                        "gate",
                        [sum(b["gate"] for b in p.values()) for p in per],
                    ),
                    (
                        "build, CMake and cargo",
                        "all",
                        [_build_seconds(r.get("build")) for r in series],
                    ),
                ],
                label,
            )
        )
        sparks = []
        for name in sorted(crates, key=lambda n: (-crates[n]["gate"], n)):
            sparks.append(
                _spark(
                    name,
                    f"crates/{e(name)}.html",
                    label,
                    [
                        sum(b["gate"] for b in p.values() if b["package"] == name)
                        for p in per
                    ],
                )
            )
        charts.append(
            '<h3>Each crate\'s gate set</h3><div class="sparks">'
            + "".join(sparks)
            + "</div>"
        )
    body.append(
        "<h2>Over time</h2>"
        + (
            f'<p class="muted">The {e(now["preset"])} nightlies of this host, one'
            " point a night; hover a point for its date, commit and seconds.</p>"
            + "".join(charts)
            if charts
            else "<p>No nightly yet.</p>"
        )
    )

    # What moved it: consecutive records of one kind and one preset; a push
    # the store answered whole ran nothing to compare, and is passed over.
    timed = [
        r
        for r in records
        if r["kind"] != "push" or (r.get("tier4") or {}).get("crates")
    ]
    pairs = []
    for kind in KINDS:
        for preset in sorted({r["preset"] for r in timed if r["kind"] == kind}):
            run = [r for r in timed if r["kind"] == kind and r["preset"] == preset]
            pairs += list(itertools.pairwise(run))
    out = []
    for old, new in sorted(pairs, key=lambda p: p[1]["started"], reverse=True):
        m = timing_moves(old, new, slow)
        rng = f"{old['commit'][:12]}..{new['commit'][:12]}"
        link = (
            f'<a href="{e(url)}/compare/{e(old["commit"])}...{e(new["commit"])}">'
            f"<code>{e(rng)}</code></a>"
            if url
            else f"<code>{e(rng)}</code>"
        )
        rows = [
            f'<tr><td><span class="pill">{kind}</span> <code>{e(k)}</code></td>'
            f"<td>{a:.2f} s to {b:.2f} s</td><td>{_delta(a, b)}</td></tr>"
            for kind, moved in (("binary", m["binaries"]), ("case", m["cases"]))
            for k, a, b in sorted(moved, key=lambda r: -abs(r[2] - r[1]))
        ]
        rows += [
            f'<tr><td><span class="pill {kind}">{kind}</span> <code>{e(k)}</code>'
            + (f" ({n} cases)" if n > 1 else "")
            + f"</td><td>{s:.2f} s</td><td></td></tr>"
            for kind, items in (("new", m["new"]), ("removed", m["removed"]))
            for k, s, n in items
        ]
        notes = [f'<span class="pill">{e(x)}</span>' for x in _environment(old, new)]
        if m["load"]:
            notes.append(
                f'<span class="load">load: the total moved x{m["load"]:.2f}'
                f" ({m['total'][0]:.1f} s to {m['total'][1]:.1f} s) and every"
                " binary with it; not a change</span>"
            )
        commits = log(old["commit"], new["commit"]) if log else None
        listed = (
            ""
            if commits is None
            else f"<details><summary>{len(commits)} commit(s)</summary><ul>"
            + "".join(
                f"<li>{commit(sha)} {e(subject)}</li>"
                for sha, _, subject in (c.partition(" ") for c in commits)
            )
            + "</ul></details>"
        )
        title = (
            f'<span class="pill">{e(new["kind"])} {e(new["preset"])}</span>'
            f" {e(old['started'][:16].replace('T', ' '))} to"
            f" {e(new['started'][:16].replace('T', ' '))} {link}"
        )
        a, b = m["total"]
        if rows or notes:
            out.append(
                f'<div class="move"><h3>{title}'
                + (f" <span>{_delta(a, b)}</span>" if a or b else "")
                + "</h3>"
                + (f"<p>{' '.join(notes)}</p>" if notes else "")
                + (
                    f'<div class="scroll"><table>{"".join(rows[:MOVE_ROWS])}</table>'
                    "</div>"
                    if rows
                    else ""
                )
                + (
                    f"<details><summary>{len(rows) - MOVE_ROWS} more</summary>"
                    f'<div class="scroll"><table>{"".join(rows[MOVE_ROWS:])}</table>'
                    "</div></details>"
                    if len(rows) > MOVE_ROWS
                    else ""
                )
                + listed
                + "</div>"
            )
        else:
            out.append(f'<div class="still">{title} · nothing moved{listed}</div>')
    shown, older = out[:MOVES_SHOWN], out[MOVES_SHOWN:]
    body.append(
        '<h2>What moved it</h2><p class="muted">Each two consecutive records of'
        " one kind and preset, newest first: every binary and case whose time"
        f" changed by more than {100 * MOVED_RATIO:.0f}% and {MOVED_SECONDS:.0f} s,"
        " new and removed ones (a binary that came or went whole is one line), the"
        " driver and toolchain where they changed, and the commits between. A push"
        " is compared over the crates both pushes ran.</p>"
        + ("".join(shown) or "<p>No two records yet.</p>")
        + (
            f"<details><summary>{len(older)} older comparison(s)</summary>"
            + "".join(older)
            + "</details>"
            if older
            else ""
        )
    )
    pages["index.html"] = _page("free-breakfast timing", 0, "".join(body))
    return pages
