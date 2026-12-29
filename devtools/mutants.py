#!/usr/bin/env python3
"""The mutant round (docs/testing.md "Redundancy", "The mutant round"):
cargo-mutants over one link-free crate, read into its kill matrix, one
`mutants` record per crate on the `metrics` branch.

  devtools/mutants.py record [--commit SHA] DIR...

record: read each DIR, a crate's `cargo mutants -o DIR` output from an
  earlier run of ROUND_ARGS, into its kill matrix and append it to
  `metrics` (mutants/YYYY-MM.jsonl), as the weekly does with its own round.
  The crate is read from the round's mutants.json; --commit names the commit
  the round mutated (default: HEAD).

The weekly (devtools/test.py weekly) runs the round itself: run_crate over
each link-free crate, then matrix and metrics.append_mutants.

Test-level attribution: the round runs `cargo test --no-fail-fast` for every
mutant, so every test binary runs to its end and libtest names every case
that failed. A mutant's `killed_by` is those cases, read from its log; a
contract's panic is a failed case like any other, and the contracts it
tripped are named beside it. No test is rerun.

Standard library only, like test.py: it runs under a bare python3.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SCHEMA = 1
# What every crate's round passes cargo mutants beside -p, --jobs and -o:
# --locked as every gate's cargo call; --no-fail-fast so every test binary
# runs to its end under each mutant, which is what attributes a kill to
# every case that makes it.
ROUND_ARGS = (
    "--cargo-arg=--locked",
    "--cargo-test-arg=--no-fail-fast",
    "--colors",
    "never",
)
# Two mutants at once, each cargo build and each test binary four threads
# wide: eight in all, as a gate's -j 8.
ROUND_JOBS = 2
ROUND_THREADS = 4
OUTCOMES = {
    "CaughtMutant": "caught",
    "MissedMutant": "missed",
    "Timeout": "timeout",
    "Unviable": "unviable",
}

# A test binary's start in a verbose cargo test log: `Running `<exe> …``,
# the executable under target/…/deps, named `<target>-<16 hex>`; the same
# word starts every rustc line, whose executable is no test's.
TEST_RUNNING = re.compile(r"^\s*Running `([^` ]*/deps/([A-Za-z0-9_]+)-[0-9a-f]{16})\b")
DOC_TESTS = re.compile(r"^\s*Doc-tests (\S+)")
CASE = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)(?:, .*)?$")
RESULT = re.compile(r"^test result: ")
# A failed case's captured output, which libtest prints after the run: a
# contract named there tripped in that case. The panic hook's own line, on
# the process's stderr, is never captured, and an expected panic's
# (#[should_panic], a child process) is no kill.
FAILURE_OUTPUT = re.compile(r"^---- (.+) std(?:out|err) ----$")
DOC_LINE = re.compile(r" \(line \d+\)")
# A contract's panic, as the contracts crate words it, without the values
# fb_core's panic hook appends.
CONTRACT = re.compile(
    r"((?:Pre-condition|Post-condition|Invariant) of \S+ violated: [^\[\n]*?)"
    r"(?:: (?:le|lt|eq|fits_i32)!.*)?\s*(?:\[|$)"
)


class MutantsError(Exception):
    """A round that cannot be read as asked."""


def round_command(crate: str, out: Path) -> list[str]:
    """The cargo mutants call for one crate's round, its output in `out`."""
    return [
        "cargo",
        "mutants",
        "-p",
        crate,
        "--jobs",
        str(ROUND_JOBS),
        "-o",
        str(out),
        *ROUND_ARGS,
    ]


def round_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """The round's environment: the build and the test threads bounded so the
    whole round stays eight wide, and the slow cases returning at once
    (FREE_BREAKFAST_FAST_TESTS), as in the gates' tier 3: a slow case's
    kills are not in the matrix."""
    env = dict(os.environ if base is None else base)
    # Each mutant builds in its own copy of the tree, with its own target
    # directory; a shared one would serialise the jobs and mix their builds.
    env.pop("CARGO_TARGET_DIR", None)
    env.update(
        CARGO_BUILD_JOBS=str(ROUND_THREADS),
        RUST_TEST_THREADS=str(ROUND_THREADS),
        FREE_BREAKFAST_FAST_TESTS="1",
        CARGO_TERM_COLOR="never",
    )
    return env


def run_crate(crate: str, out: Path, log: Path, env: dict[str, str]) -> int:
    """One crate's round, cargo mutants' console to `log`. Its exit status:
    0 with every mutant caught or unviable, 2 with any missed, 3 with any
    timeout, 4 when the unmutated tree failed (mutants.rs, "Exit codes")."""
    out.mkdir(parents=True, exist_ok=True)
    cmd = round_command(crate, out)
    with log.open("a") as f:
        f.write(f"--- {' '.join(cmd)} ---\n")
        f.flush()
        return subprocess.run(
            cmd, cwd=REPO_ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=False
        ).returncode


# --- one log ------------------------------------------------------------------


def _targets(package: str, root: Path) -> dict[str, str]:
    """Each test executable's stem (`fb_core`, `plan`) to its target's
    source relative to the package (`src/lib.rs`, `tests/plan.rs`), from
    cargo metadata; a stem two targets share maps to itself."""
    proc = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise MutantsError(f"cargo metadata exited {proc.returncode}")
    found: dict[str, list[str]] = {}
    for p in json.loads(proc.stdout)["packages"]:
        if p["name"] != package:
            continue
        here = Path(p["manifest_path"]).parent
        for t in p["targets"]:
            src = Path(t["src_path"])
            rel = src.relative_to(here) if src.is_relative_to(here) else src
            found.setdefault(t["name"].replace("-", "_"), []).append(str(rel))
    return {stem: srcs[0] if len(srcs) == 1 else stem for stem, srcs in found.items()}


def read_log(lines: list[str], targets: dict[str, str]) -> dict:
    """A cargo test log, read: `cases`, each case it ran or ignored, by
    name, with `ok`, `FAILED` or `ignored`; `died`, each test binary that
    started and printed no result line (aborted, overflowed its stack,
    killed); `contracts`, each contract a panic named in a failed case's
    captured output. A case's name is its
    target's source and the libtest path (`src/lib.rs::tests::case`,
    `tests/plan.rs::case`), a doc-test's `doc-tests::` and rustdoc's name
    without its `(line N)`, since a mutant that shortens a body moves every
    doc-test below it (a second example of one item is told apart by `#2`)."""
    cases: dict[str, str] = {}
    died: list[str] = []
    contracts: list[str] = []
    binary: str | None = None
    open_binary: str | None = None
    doc_seen: dict[str, int] = {}
    in_failure = False
    for line in lines:
        if RESULT.match(line) or TEST_RUNNING.match(line) or DOC_TESTS.match(line):
            in_failure = False
        if m := TEST_RUNNING.match(line):
            if open_binary:
                died.append(open_binary)
            binary = targets.get(m.group(2), m.group(2))
            open_binary = binary
            continue
        if m := DOC_TESTS.match(line):
            if open_binary:
                died.append(open_binary)
            binary = "doc-tests"
            open_binary = binary
            doc_seen = {}
            continue
        if binary and (m := CASE.match(line)):
            name = m.group(1)
            if binary == "doc-tests":
                base = DOC_LINE.sub("", name)
                doc_seen[base] = doc_seen.get(base, 0) + 1
                k = doc_seen[base]
                name = base if k == 1 else f"{base} #{k}"
            cases[f"{binary}::{name}"] = m.group(2)
        elif RESULT.match(line):
            open_binary = None
        elif m := FAILURE_OUTPUT.match(line):
            in_failure = True
        elif line == "failures:":
            in_failure = False
        elif in_failure and "violated: " in line and (m := CONTRACT.search(line)):
            text = m.group(1).rstrip(":. ")
            if text not in contracts:
                contracts.append(text)
    if open_binary:
        died.append(open_binary)
    return {"cases": cases, "died": died, "contracts": contracts}


# --- one crate's round ----------------------------------------------------------


def _mutant(scenario: dict) -> dict:
    m = scenario["Mutant"]
    return {
        "name": m["name"],
        "file": m["file"],
        "line": m["span"]["start"]["line"],
        "function": (m.get("function") or {}).get("function_name"),
        "genre": m.get("genre"),
        "replacement": m.get("replacement"),
    }


def matrix(
    out: Path,
    *,
    commit: str,
    host: str,
    started: str,
    finished: str,
    root: Path = REPO_ROOT,
) -> dict:
    """One crate's kill matrix, read from `out`/mutants.out: the record
    docs/testing.md's "The mutant round" lays out. `tests` is every case
    the unmutated tree ran (ok or ignored); each mutant's `killed_by` is the
    indices into it of the cases that failed under the mutant."""
    mo = Path(out) / "mutants.out"
    try:
        doc = json.loads((mo / "outcomes.json").read_text())
        listed = json.loads((mo / "mutants.json").read_text())
    except (OSError, ValueError) as e:
        raise MutantsError(f"{mo}: {e}") from e
    packages = {m["package"] for m in listed}
    if len(packages) > 1:
        raise MutantsError(f"{mo}: more than one crate: {sorted(packages)}")
    crate = packages.pop() if packages else Path(out).name
    targets = _targets(crate, root)

    def log_of(o: dict) -> list[str]:
        path = o.get("log_path")
        if not path:
            return []
        return (mo / path).read_text(errors="replace").splitlines()

    outcomes = doc.get("outcomes", [])
    baseline = next((o for o in outcomes if o["scenario"] == "Baseline"), None)
    if baseline is None or baseline["summary"] != "Success":
        result = "baseline-failed"
        tests: list[str] = []
    else:
        result = "complete"
        tests = sorted(read_log(log_of(baseline), targets)["cases"])
    index = {name: i for i, name in enumerate(tests)}
    mutants = []
    for o in outcomes:
        if o["scenario"] == "Baseline":
            continue
        row = _mutant(o["scenario"])
        row["outcome"] = OUTCOMES.get(o["summary"], o["summary"].lower())
        read = read_log(log_of(o), targets) if row["outcome"] == "caught" else None
        failed = (
            sorted(n for n, s in read["cases"].items() if s == "FAILED") if read else []
        )
        row["killed_by"] = sorted(index[n] for n in failed if n in index)
        # A failed case the baseline never ran (a renamed doc-test) is kept
        # by name rather than lost.
        row["killed_by_unlisted"] = [n for n in failed if n not in index]
        row["died"] = read["died"] if read else []
        row["contracts"] = read["contracts"] if read else []
        mutants.append(row)
    counts = dict.fromkeys(OUTCOMES.values(), 0)
    for row in mutants:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    if result == "complete" and len(mutants) < doc.get("total_mutants", 0):
        result = "partial"
    return {
        "schema": SCHEMA,
        "kind": "mutants",
        "started": started,
        "finished": finished,
        "host": host,
        "commit": commit,
        "crate": crate,
        "tool": f"cargo-mutants {doc.get('cargo_mutants_version', '?')}",
        "args": list(ROUND_ARGS),
        "counts": counts,
        "tests": tests,
        "mutants": mutants,
        "result": result,
    }


def no_mutants(out: Path) -> bool:
    """Whether the round in `out` found no mutant to test: cargo mutants
    lists none in mutants.json, tests nothing, not the unmutated tree
    either, writes no outcomes.json and exits 0. A crate with nothing to
    mutate, not a round that failed."""
    mo = Path(out) / "mutants.out"
    try:
        listed = json.loads((mo / "mutants.json").read_text())
    except (OSError, ValueError):
        return False
    return listed == [] and not (mo / "outcomes.json").exists()


def prune(out: Path) -> None:
    """Every mutant's log under `out`, gone once its matrix is recorded: the
    record holds what they said, and a round's logs are some 45 KB a mutant.
    The unmutated tree's (baseline.log) stays, to say how the round ran."""
    logs = Path(out) / "mutants.out" / "log"
    for f in logs.glob("*.log"):
        if f.name != "baseline.log":
            f.unlink()


def survivors(record: dict) -> list[str]:
    """The record's missed mutants, by cargo-mutants' name."""
    return [m["name"] for m in record["mutants"] if m["outcome"] == "missed"]


def kill_rate(record: dict) -> float | None:
    """caught over caught, missed and timeout: an unviable mutant is not
    code a test could check, and a timeout is counted surviving (no case
    failed). None with nothing viable."""
    c = record["counts"]
    viable = c["caught"] + c["missed"] + c["timeout"]
    return c["caught"] / viable if viable else None


# --- by hand --------------------------------------------------------------------


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _iso(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def cmd_record(args: argparse.Namespace) -> int:
    gates = _load("fbf_gates_for_mutants", REPO_ROOT / "devtools" / "test.py")
    metrics = gates.load_metrics()
    cfg = gates.read_config()
    root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", args.commit],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    host = metrics.host_name(cfg["METRICS_HOST"])
    rc = 0
    for d in args.dirs:
        if no_mutants(Path(d)):
            print(f"mutants: {d}: no mutants (cargo mutants found none to test)")
            continue
        mo = Path(d) / "mutants.out" / "outcomes.json"
        try:
            doc = json.loads(mo.read_text())
            record = matrix(
                Path(d),
                commit=commit,
                host=host,
                started=doc.get("start_time") or _iso(mo.stat().st_mtime),
                finished=doc.get("end_time") or _iso(mo.stat().st_mtime),
            )
            sha, where = metrics.append_mutants(
                record, REPO_ROOT, root / cfg["METRICS_WORKTREE"]
            )
        except (OSError, ValueError, MutantsError, metrics.MetricsError) as e:
            print(f"mutants: {d}: FAILED to record: {e}", file=sys.stderr)
            rc = 1
            continue
        rate = kill_rate(record)
        print(
            f"mutants: {record['crate']}: {record['counts']}"
            f"  kill rate {'-' if rate is None else f'{rate:.3f}'}"
            f"  {record['result']}  metrics={sha[:12]} ({where})"
        )
    return rc


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="devtools/mutants.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="record earlier rounds' kill matrices")
    rec.add_argument("--commit", default="HEAD", help="the commit the round mutated")
    rec.add_argument("dirs", nargs="+", metavar="DIR", help="a crate's -o directory")
    args = parser.parse_args(argv)
    return cmd_record(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
