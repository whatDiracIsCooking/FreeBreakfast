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
writes it. over_bar reads a record back against
docs/testing.md's "Slow cases" list (slow_case_list), test.py slow-cases's
check.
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
import json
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
# a `push` kind, tier 4's build in `build`, and its test run in `tier4`.
SCHEMA = 3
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
# `tier4`'s fields, and each of its `binaries`'.
TIER4_FIELDS = ("crates", "path", "seconds", "binaries", "skipped")
BINARY_FIELDS = ("binary", "package", "cases", "seconds")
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
            if len(fields) == 4 and all(f.isdigit() for f in fields[::2] + [fields[3]]):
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
    """One record, schema 3, with docs/testing.md's fields in its order.
    `host` defaults to host_name(). `peak_rss` is the largest test
    process's `{mib, binary}`, `peak_device` each card's `{index, name,
    peak_mib, total_mib}`; null where the run measured none. `build` is
    tier 4's build (BUILD_FIELDS) and `tier4` its test run (TIER4_FIELDS,
    each binary BINARY_FIELDS), as test.py's cargo_tier4 reads them; null
    where tier 4 did not build or run."""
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
    ):
        raise MetricsError(
            f"tier4 is not {{{', '.join(TIER4_FIELDS)}}}, each binary"
            f" {{{', '.join(BINARY_FIELDS)}}}"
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
    item's first case name is its slow case; the case named last before
    each `representative` in it is that family's representative."""
    section = testing_md.split("\n## Slow cases\n", 1)[1].split("\n## ", 1)[0]
    slow: set[str] = set()
    representatives: set[str] = set()
    for item in section.split("\n- ")[1:]:
        item = item.split("\n\n", 1)[0]
        names = [(m.start(), m.group(1)) for m in _CASE_NAME.finditer(item)]
        if not names:
            continue
        slow.add(names[0][1])
        for rep in re.finditer(r"\brepresentative\b", item):
            before = [name for at, name in names if at < rep.start()]
            if before:
                representatives.add(before[-1])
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


def latest_record(worktree: Path, host: str | None = None) -> dict | None:
    """The newest `nightly` record in runs/ of the `metrics` worktree, of
    `host` when given (only one host's records are a timing series); None
    when there is none."""
    for path in sorted((Path(worktree) / "runs").glob("*.jsonl"), reverse=True):
        for line in reversed(path.read_text().splitlines()):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("kind") == "nightly" and host in (None, record.get("host")):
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
COVERAGE_CSS = """\
body{font:14px/1.4 system-ui,sans-serif;margin:1em auto;max-width:72em;
padding:0 1em;color:#222;background:#fff}
table{border-collapse:collapse}td,th{padding:.15em .6em;text-align:right}
td:first-child,th:first-child{text-align:left}
pre{margin:0;font:12px/1.35 ui-monospace,monospace}
.src td{padding:0 .5em;text-align:left;vertical-align:top}
.src td.n,.src td.c{text-align:right;color:#888}
tr.hit{background:#dfd}tr.miss{background:#fdd}
"""


def _lcov_lines(text: str) -> dict[str, tuple[int, int, dict[int, int]]]:
    """An LCOV report's (lines found, lines hit, each DA line's count) per
    source file, a file named twice summed as test.py's lcov_files sums
    it."""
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


def _page(title: str, depth: int, body: str) -> str:
    css = "../" * depth + "style.css"
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f'<link rel="stylesheet" href="{css}"><title>{html.escape(title)}</title>'
        f"<body>{body}</body></html>\n"
    )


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
    per-crate table (covered over lines, the percentage, and the floor
    from `floors`, test.py's coverage_floors, or none), with the record's
    commit and date; `crates/<name>.html` a crate's files; and
    `files/<path>.html` a file's source (`read`, its path to its text; the
    file on disk by default), each counted line marked hit or missed with
    its count. A file belongs to the member (`members`, its directory
    relative to `root` with a trailing slash, to its name) whose directory
    holds it, as test.py's coverage_table places it. Raises MetricsError
    when a crate's totals differ from the record's."""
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

    def floor(entry: dict | None) -> str:
        if entry is None:
            return "-"
        return "exempt" if "exempt" in entry else f"{entry['floor']:.1f}%"

    commit = record["commit"]
    stamp = (
        f"<p>Line coverage of <code>{commit}</code>, the nightly of"
        f" {html.escape(record['started'])} on the {html.escape(record['backend'])}"
        f" card ({html.escape(record['preset'])}). Every page is read from the run's"
        " <code>coverage.lcov</code>, with"
        " <code>devtools/coverage_exclude.toml</code>'s"
        ' files and lines left out (docs/testing.md, "Coverage").</p>'
    )
    head = "<tr><th>crate</th><th>covered/lines</th><th>%</th><th>floor</th></tr>"
    rows = []
    for name, row in record["crates"].items():
        entry = (floors or {}).get("crates", {}).get(name)
        rows.append(
            f'<tr><td><a href="crates/{html.escape(name)}.html">'
            f"{html.escape(name)}</a></td><td>{row['covered']}/{row['count']}</td>"
            f"<td>{_pct(row['covered'], row['count'])}</td><td>{floor(entry)}</td></tr>"
        )
    total = record["lines"]
    entry = (floors or {}).get("total")
    rows.append(
        f"<tr><th>total</th><th>{total['covered']}/{total['count']}</th>"
        f"<th>{_pct(total['covered'], total['count'])}</th><th>{floor(entry)}</th></tr>"
    )
    pages = {
        "style.css": COVERAGE_CSS,
        "index.html": _page(
            "free-breakfast coverage",
            0,
            f"<h1>free-breakfast: line coverage</h1>{stamp}"
            f"<table>{head}{''.join(rows)}</table>",
        ),
    }
    for name, files in crates.items():
        lines = [
            f'<tr><td><a href="../files/{html.escape(rel)}.html">{html.escape(rel)}'
            f"</a></td><td>{hit}/{found}</td><td>{_pct(hit, found)}</td></tr>"
            for rel, (found, hit, _) in sorted(files.items())
        ]
        row = record["crates"][name]
        pages[f"crates/{name}.html"] = _page(
            name,
            1,
            f'<p><a href="../index.html">coverage</a> / {html.escape(name)}</p>'
            f"<h1>{html.escape(name)}: {row['covered']}/{row['count']},"
            f" {_pct(row['covered'], row['count'])}</h1>"
            "<table><tr><th>file</th><th>covered/lines</th><th>%</th></tr>"
            f"{''.join(lines)}</table>",
        )
        for rel, (found, hit, da) in files.items():
            try:
                source = read(str(Path(root) / rel)).splitlines()
            except (OSError, UnicodeDecodeError):
                source = []
            last = max([len(source), *da])
            out = []
            for n in range(1, last + 1):
                code = html.escape(source[n - 1]) if n <= len(source) else ""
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
                f'<p><a href="{up}index.html">coverage</a> / <a href="{up}crates/'
                f'{html.escape(name)}.html">{html.escape(name)}</a></p>'
                f"<h1>{html.escape(rel)}: {hit}/{found}, {_pct(hit, found)}</h1>"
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
    COVERAGE_DIR, `pages` (coverage_pages), built with plumbing through a
    throwaway index, so no worktree, index or ref of `repo` changes. The
    commit's SHA."""
    files = {
        BADGE_FILE: json.dumps(coverage_badge(record), separators=(",", ":")) + "\n",
        **{f"{COVERAGE_DIR}/{p}": text for p, text in (pages or {}).items()},
    }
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

        names = "".join(f"{s}\n" for s in staged)
        blobs = git("hash-object", "-w", "--stdin-paths", stdin=names).split()
        info = "".join(f"100644 {b}\t{p}\n" for b, p in zip(blobs, paths, strict=True))
        git("update-index", "--add", "--index-info", stdin=info)
        tree = git("write-tree").strip()
    message = (
        f"badges: coverage {coverage_badge(record)['message']}"
        f" at {record['commit'][:12]}"
    )
    sha = _git(repo, "commit-tree", tree, "-m", message).stdout.strip()
    _git(repo, "push", "--force", "--quiet", remote, f"{sha}:refs/heads/{BADGE_BRANCH}")
    return sha
