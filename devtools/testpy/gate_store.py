"""The store of passes: a crate whose inputs already passed on this box is
answered from it (docs/testing.md, "Gates").
"""

from __future__ import annotations

import calendar
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

from .cargo import (
    CargoError,
    Tier4Run,
    cargo_blocks,
    cargo_messages,
    cargo_query,
    recorded_binary,
)
from .libtest import (
    CARGO_RUNNING,
)
from .selection import (
    CARGO_FILES,
    EXCLUDED,
    LOCK,
    affected_crates,
    lock_packages,
    lock_trees,
)
from .shared import (
    REPO_ROOT,
    _git_env,
    fast_env,
    full_env,
    load_metrics,
    say,
    utc_now,
)

# The push gate's store of passes (docs/testing.md, "Gates"): one file per
# crate whose tier 4 passed on this box, named by its key, in the common
# git directory, which every worktree of the box shares (as metrics.lock);
# an entry older than GATE_STORE_DAYS answers nothing.
GATE_STORE = "fb-gate-passes"


GATE_STORE_DAYS = 14


def gate_store(root: Path = REPO_ROOT) -> Path:
    """The store's directory: GATE_STORE in `root`'s common git directory."""
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        env=_git_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(proc.stdout.strip()) / GATE_STORE


def crate_inputs(commit: str, meta: dict, root: Path = REPO_ROOT) -> dict[str, list]:
    """Each workspace member's inputs at `commit`: every tracked file of its
    tree whose change selects the member (affected_crates: its own crate's,
    each crate's it depends on, its kernel sources, the shared test data it
    reads, and every workspace file in no crate), as `<path> <object id>`
    lines, each submodule's checked-out commit, and of Cargo.lock the
    packages of the member's tree (lock_inputs). From `git ls-tree`, so no
    file but the lock is read."""
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "-z", commit],
        env=_git_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    out: dict[str, list] = {name: [] for name in affected_crates(None, meta)}
    # Below the root every path rule and crate is a directory's, so the
    # files of one directory select alike: one affected_crates per directory.
    selects: dict[str, set[str]] = {}
    for entry in filter(None, proc.stdout.split("\0")):
        head, path = entry.split("\t", 1)
        _, kind, obj = head.split()
        if kind == "commit":
            sub = subprocess.run(
                ["git", "-C", str(root / path), "rev-parse", "HEAD"],
                env=_git_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            line = f"{path} checked out {sub.stdout.strip() or 'absent'}"
            for lines in out.values():
                lines.append(line)
            continue
        if not CARGO_FILES.match(path) or EXCLUDED.match(path):
            continue
        if path == LOCK and (locked := lock_inputs(commit, meta, root)) is not None:
            for name, lines in locked.items():
                out[name] += lines
            continue
        where = path.rsplit("/", 1)[0] if "/" in path else path
        if where not in selects:
            selects[where] = affected_crates([path], meta)
        for name in selects[where]:
            out[name].append(f"{path} {obj}")
    return out


def lock_inputs(commit: str, meta: dict, root: Path) -> dict[str, list] | None:
    """Each workspace member's share of Cargo.lock at `commit`, as input
    lines: what the lock holds outside its packages, and a line per package
    of the member's resolved tree (lock_trees) with a hash of its entry, so
    a change to a package moves the key of the members it can reach and no
    other (affected_crates' rule for the lock). None, and then the whole
    file is every member's input, where the lock cannot be read or does not
    hold the packages of the checkout's graph."""
    proc = subprocess.run(
        ["git", "-C", str(root), "show", f"{commit}:{LOCK}"],
        env=_git_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        rest, entries = lock_packages(proc.stdout)
    except (ValueError, KeyError, TypeError):
        return None
    lines: dict[str, str] = {}
    for (name, version, _), entry in sorted(entries.items(), key=repr):
        digest = hashlib.sha256(json.dumps(entry, sort_keys=True).encode())
        lines.setdefault(f"{name} {version}", "")
        lines[f"{name} {version}"] += digest.hexdigest()
    trees = lock_trees(meta)
    if proc.returncode != 0 or set(lines) != set().union(*trees.values()):
        return None
    head = f"{LOCK} {json.dumps(rest, sort_keys=True)}"
    return {
        member: [head, *(f"{LOCK} {p} {lines[p]}" for p in sorted(tree))]
        for member, tree in trees.items()
    }


def gate_keys(
    crates: list[str], commit: str, context: dict, root: Path = REPO_ROOT
) -> dict[str, str]:
    """Each of `crates`' key in the store: a hash over its inputs at
    `commit` (crate_inputs) and `context` (the card, the toolchain, the
    slow-case switch: gate_context's)."""
    meta = json.loads(cargo_query("metadata", "--format-version", "1"))
    inputs = crate_inputs(commit, meta, root)
    keys = {}
    for crate in crates:
        text = json.dumps([crate, sorted(inputs[crate]), context], sort_keys=True)
        keys[crate] = hashlib.sha256(text.encode()).hexdigest()
    return keys


def gate_context(cfg: dict[str, str], backend: str, *, fast: bool) -> dict:
    """What, beside the tree, a tier 4 pass depends on: the backend, the
    card's name and driver and the toolchain (the record's, metrics.probe),
    rustc's version, and FREE_BREAKFAST_FAST_TESTS. Raises ValueError when
    the vendor tool cannot name the card, which then answers nothing."""
    gpu, tools = load_metrics().probe(REPO_ROOT / f"build-{backend}", backend)
    if not gpu.get("name"):
        raise ValueError("the vendor tool cannot name the card")
    rustc = subprocess.run(
        ["rustc", "-vV"], capture_output=True, text=True, check=True
    ).stdout
    return {
        "backend": backend,
        "card": gpu["name"],
        "driver": gpu.get("driver"),
        "toolchain": tools,
        "rustc": rustc,
        "fast": (fast_env() if fast else full_env()).get("FREE_BREAKFAST_FAST_TESTS"),
    }


def cached_rows(cached: dict[str, dict]) -> list[dict]:
    """The crates the store answered (crate -> its stored pass), as a
    record's `tier4.cached` holds them: each crate's `crate`, and the
    `commit`, `date`, `passed` and `ignored` of the pass that answered it
    (metrics.CACHED_FIELDS), in the order the gate named them."""
    return [
        {
            "crate": crate,
            "commit": e["commit"],
            "date": e["date"],
            "passed": e["passed"],
            "ignored": e["ignored"],
        }
        for crate, e in cached.items()
    ]


def stored_pass(store: Path, key: str, now: float) -> dict | None:
    """The store's pass under `key`, or None: none stored, unreadable, or
    older than GATE_STORE_DAYS at `now` (epoch seconds)."""
    try:
        entry = json.loads((store / f"{key}.json").read_text())
        date = calendar.timegm(time.strptime(entry["date"], "%Y-%m-%dT%H:%M:%SZ"))
        if not isinstance(entry["commit"], str) or not all(
            isinstance(entry[k], int) for k in ("passed", "ignored")
        ):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return entry if 0 <= now - date <= GATE_STORE_DAYS * 86400 else None


def store_passes(store: Path, keys: dict[str, str], entries: dict[str, dict]) -> None:
    """Each of `entries` (crate -> its pass: commit, date, counts) written
    under its key, each file whole or not at all; then every entry past
    GATE_STORE_DAYS removed."""
    store.mkdir(parents=True, exist_ok=True)
    for crate, entry in entries.items():
        tmp = store / f".{keys[crate]}.{os.getpid()}"
        tmp.write_text(json.dumps(entry, sort_keys=True) + "\n")
        tmp.replace(store / f"{keys[crate]}.json")
    now = time.time()
    for old in store.glob("*.json"):
        if stored_pass(store, old.stem, now) is None:
            old.unlink(missing_ok=True)


def crate_counts(lines: list[str], crates: list[str]) -> dict[str, list[int]] | None:
    """A recorded cargo test run's [passed, failed, ignored] per crate of
    `crates`, each test binary's by its package (a doc-test's by its
    crate); None when a binary's package cannot be told."""
    packages = cargo_messages(lines)[0]
    names = {c.replace("-", "_"): c for c in crates}
    counts = {c: [0, 0, 0] for c in crates}
    for binary, ran, _ in cargo_blocks(lines, lambda m: recorded_binary(m, packages)):
        if ran is None:
            continue
        crate = names.get(binary.split(" ")[1].replace("-", "_"))
        if crate is None:
            return None
        counts[crate] = [a + b for a, b in zip(counts[crate], ran, strict=True)]
    return counts


def crate_rows(lines: list[str], crates: list[str]) -> list[str]:
    """A recorded cargo test run's counts, one line per crate of `crates`
    over every test binary of it (crate_counts), and for a crate none of
    whose binaries started, a line saying so: a crate the run never
    reached is named, never a silent nothing. Empty when a
    binary's package cannot be told (a run not recorded)."""
    counts = crate_counts(lines, crates)
    if counts is None:
        return []
    packages = cargo_messages(lines)[0]
    started = {
        recorded_binary(m, packages).split(" ")[1].replace("-", "_")
        for line in lines
        if (m := CARGO_RUNNING.match(line))
    }
    rows = []
    for crate in crates:
        if crate.replace("-", "_") not in started:
            rows.append(f"crate {crate}: NOT RUN, no test binary of it started")
            continue
        passed, failed, ignored = counts[crate]
        rows.append(
            f"crate {crate}: {passed} passed, {failed} failed, {ignored} ignored"
        )
    return rows


class RunIdentity(NamedTuple):
    """What names a tier 4 run in the store, beside its crates."""

    # The run's backend, as gate_context takes it.
    backend: str
    # Whether FREE_BREAKFAST_FAST_TESTS was set, as gate_context takes it.
    fast: bool
    # The commit whose inputs key the run's crates (gate_keys).
    commit: str


def store_run(
    tag: str,
    cfg: dict[str, str],
    identity: RunIdentity,
    store: Path,
    crates: list[str],
    run: Tier4Run,
    log: Path,
) -> None:
    """A passed tier 4 run's crates written to the store (store_passes),
    each with `identity`'s commit, the date and its counts, under its key
    as the run left the build (the toolchain read once the CMake project is
    configured, which a first build does after the lookup); nothing when
    wwr saw no device, whose pass proves nothing of a card, or when a test
    binary's crate cannot be told. Never in the gate's way: a store that
    cannot be written is one line."""
    if not run.devices:
        say(f"{tag}: tier 4: not stored: no device was visible", log=log)
        return
    counts = crate_counts(run.lines, crates)
    if counts is None:
        say(f"{tag}: tier 4: not stored: a test binary's crate is unknown", log=log)
        return
    commit = identity.commit
    date = utc_now()
    entries = {
        c: {
            "crate": c,
            "commit": commit,
            "date": date,
            "passed": counts[c][0],
            "ignored": counts[c][2],
        }
        for c in crates
    }
    try:
        context = gate_context(cfg, identity.backend, fast=identity.fast)
        keys = gate_keys(crates, commit, context)
        store_passes(store, keys, entries)
    except (
        CargoError,
        OSError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as e:
        say(f"{tag}: tier 4: not stored: {e}", err=True, log=log)
        return
    say(
        f"{tag}: tier 4: {len(crates)} crate(s) stored as passed at {commit[:12]}",
        log=log,
    )
