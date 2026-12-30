"""`weekly`: the mutant round, the week's plan and its run of the legs
(docs/testing.md, "The weekly run").
"""

from __future__ import annotations

import argparse
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

from . import shared
from .asan import (
    ASAN_LEFT_OUT,
    ASAN_OPTIONS,
    ASAN_PLANTED,
    ASAN_PLANTED_CRATE,
    ASAN_PLANTED_FEATURE,
    ASAN_PRESET,
    ASAN_RUSTFLAGS,
    ASAN_SKIPS,
    LSAN_SUPPRESSIONS,
    AsanLeg,
    weekly_asan,
)
from .cargo import (
    CargoError,
    Counts,
    link_free_crates,
    rust_nightly,
)
from .memcheck import (
    MEMCHECK_FLAGS,
    MEMCHECK_LEFT_OUT,
    MEMCHECK_SKIPS,
    PLANTED_CRATE,
    PLANTED_FEATURE,
    PLANTED_TEST,
    WeeklyLeg,
    weekly_memcheck,
)
from .miri import (
    MIRI_FLAGS,
    MIRI_LINKED,
    MIRI_PLANTED_CRATE,
    MIRI_PLANTED_FEATURE,
    MIRI_PLANTED_TEST,
    MIRI_PROPTEST_CASES,
    MiriLeg,
    weekly_miri,
)
from .nightly import (
    file_issue,
    gate_body,
    run_fields,
)
from .props import (
    PROPERTY_CASES,
    PROPERTY_TESTS,
    PropsLeg,
    weekly_props,
)
from .shared import (
    DEADLINE_RC,
    REPO_ROOT,
    WEEK_DEADLINE,
    WEEKLY_DEADLINES,
    LegCut,
    LegDeadline,
    _git,
    backend_of_preset,
    leg_deadline,
    load_metrics,
    load_nightly_issue,
    load_sibling,
    report_dir_of,
    run_logged,
    say,
    tree_rev,
    utc_now,
)
from .tier4 import (
    TIER5_PREFIX,
)


def load_mutants() -> ModuleType:
    """devtools/mutants.py (load_sibling)."""
    return load_sibling("mutants")


class MutantCounts(NamedTuple):
    """A mutant round's mutants by outcome."""

    caught: int = 0
    missed: int = 0
    timeout: int = 0
    unviable: int = 0


class MutantsLeg(NamedTuple):
    """What the mutant round brings back for the summary line."""

    rc: int
    # The mutants over every crate recorded.
    counts: MutantCounts
    # One `<crate>: …` line per crate, its counts and kill rate.
    rows: list[str]
    # The metrics commit of the last record written, or None.
    sha: str | None


def weekly_mutants(tag: str, cfg: dict[str, str], log: Path) -> MutantsLeg:
    """The mutant round (docs/testing.md, "The mutant round"): cargo
    mutants over every link-free crate (link_free_crates, tier 3), one at a
    time, its output under `<log>.mutants/<crate>`, each crate's kill
    matrix read from it (devtools/mutants.py) and appended to `metrics`.
    Needs no card. A surviving mutant is a measurement, not a failure: the
    leg fails only when a crate's unmutated tree fails, cargo mutants cannot
    run, or a record cannot be written. A crate cargo mutants finds no
    mutant in is said so and writes no record. Past the leg's deadline the
    crate under way is recorded as far as it got (`partial`) and the crates
    after it are named as not run, none of them started."""
    fail = MutantsLeg(1, MutantCounts(), [], None)
    if shutil.which("cargo-mutants") is None:
        say(f"{tag}: cargo-mutants not found -- it lives in the container", err=True)
        return fail._replace(rc=2)
    try:
        crates = link_free_crates()
    except (CargoError, ValueError, KeyError) as e:
        say(f"{tag}: mutants: cannot list the link-free crates: {e}", err=True)
        return fail
    mutants = load_mutants()
    metrics = load_metrics()
    root = Path(cfg["PRIMARY_ROOT"] or REPO_ROOT)
    commit = _git(REPO_ROOT, "rev-parse", "HEAD")
    host = metrics.host_name(cfg["METRICS_HOST"])
    base = log.with_suffix(".mutants")
    say(f"{tag}: mutants over {len(crates)} crate(s): {' '.join(crates)}", log=log)
    rc = 0
    counts = MutantCounts()
    rows: list[str] = []
    sha = None
    env = mutants.round_env()
    for i, crate in enumerate(crates):
        leg = shared._LEG
        if leg is not None and leg.over():
            rest = crates[i:]
            if leg.running is None:
                leg.running = f"nothing: {len(rest)} crate(s) of the round not started"
            say(
                f"{tag}: mutants: not run, the leg past {leg.past()}: {' '.join(rest)}",
                err=True,
                log=log,
            )
            rc = rc or DEADLINE_RC
            break
        start = time.monotonic()
        started = utc_now()
        # The round's command run here, not by mutants.run_crate, so it
        # is held to the leg's deadline (run_logged).
        (base / crate).mkdir(parents=True, exist_ok=True)
        crc = run_logged(mutants.round_command(crate, base / crate), env, log)
        if crc == 0 and mutants.no_mutants(base / crate):
            # Nothing to record: no outcomes.json is written.
            row = f"{crate}: no mutants (cargo mutants found none to test)"
            rows.append(row)
            say(f"{tag}:   mutants {row}", log=log)
            continue
        try:
            record = mutants.matrix(
                base / crate,
                commit=commit,
                host=host,
                started=started,
                finished=utc_now(),
            )
            sha, _ = metrics.append_mutants(
                record, REPO_ROOT, root / cfg["METRICS_WORKTREE"]
            )
            mutants.prune(base / crate)
        except (mutants.MutantsError, metrics.MetricsError, OSError, ValueError) as e:
            say(f"{tag}: mutants: {crate}: FAILED to record: {e}", err=True, log=log)
            rc = rc or 1
            continue
        c = record["counts"]
        got = MutantCounts(c["caught"], c["missed"], c["timeout"], c["unviable"])
        counts = MutantCounts(*(a + b for a, b in zip(counts, got, strict=True)))
        rate = mutants.kill_rate(record)
        row = (
            f"{crate}: {got.caught} caught, {got.missed} missed, {got.timeout} timeout,"
            f" {got.unviable} unviable, kill rate"
            f" {'-' if rate is None else f'{rate:.3f}'}, {record['result']}"
            f" ({time.monotonic() - start:.0f}s)"
        )
        rows.append(row)
        say(f"{tag}:   mutants {row}", log=log)
        # 0 all caught, 2 some missed, 3 some timed out: measurements. 4 is
        # an unmutated tree that failed, anything else cargo mutants'.
        if crc not in (0, 2, 3) or record["result"] != "complete":
            say(
                f"{tag}: mutants: {crate}: cargo mutants exited {crc},"
                f" {record['result']}",
                err=True,
                log=log,
            )
            rc = rc or 1
    return MutantsLeg(rc, counts, rows, sha)


def weekly_plan(args: argparse.Namespace, cfg: dict[str, str]) -> list[str]:
    """What `weekly --dry-run` prints: the week's legs, in weekly_run's
    order. Nothing is fetched or run."""
    preset = args.preset or "default"
    skips = ", ".join([*MEMCHECK_LEFT_OUT, *MEMCHECK_SKIPS]) or "nothing else"
    asan_skips = ", ".join([*ASAN_LEFT_OUT, *ASAN_SKIPS]) or "nothing else"
    return [
        f"{args.rev} checked out clean in {cfg['WEEKLY_WORKTREE']}, then its"
        " own test.py",
        f"preset={preset}  card={backend_of_preset(preset, cfg)}",
        "1. memcheck: the CMake project, then under the card lock the"
        f" self-check ({PLANTED_CRATE} --features {PLANTED_FEATURE} --test"
        f" {PLANTED_TEST}, which must fail), then every tier-4 crate's test"
        " binaries and doc-tests (RUSTDOC_DOCTEST_BIN_PATH=/proc/self/exe,"
        " a process each) under compute-sanitizer " + " ".join(MEMCHECK_FLAGS),
        f"   left out: {TIER5_PREFIX}*, {skips}; each listed",
        f"2. asan: the {ASAN_PRESET} CMake project, then cargo +{rust_nightly()}"
        f" test --target <host> with RUSTFLAGS={ASAN_RUSTFLAGS},"
        f" ASAN_OPTIONS={ASAN_OPTIONS}, LSan suppressions"
        f" {LSAN_SUPPRESSIONS.relative_to(REPO_ROOT)}; under the card lock the"
        f" self-checks ({ASAN_PLANTED_CRATE} --features {ASAN_PLANTED_FEATURE}"
        f" --test {' / '.join(ASAN_PLANTED)}, which must fail), then every"
        " tier-4 crate's test binaries",
        f"   left out: doc-tests, {TIER5_PREFIX}*, {asan_skips}; each listed",
        f"3. properties: cargo test, debug, no card, PROPTEST_CASES={PROPERTY_CASES}"
        " from the runner's fixed seed: "
        + "; ".join(
            f"{crate} --test {' --test '.join(tests)}"
            for crate, tests in PROPERTY_TESTS.items()
        ),
        f"4. miri: cargo +{rust_nightly()} miri test, no card, MIRIFLAGS="
        f"{MIRI_FLAGS} PROPTEST_CASES={MIRI_PROPTEST_CASES}: the self-check"
        f" ({MIRI_PLANTED_CRATE} --features {MIRI_PLANTED_FEATURE} --test"
        f" {MIRI_PLANTED_TEST}, which must fail), then the test binaries of"
        " every link-free crate with a root that does not forbid unsafe_code,"
        " then with FB_RUST_DOC_ONLY=1 "
        + "; ".join(
            f"{crate} " + ", ".join(" ".join(sel) for sel in sels)
            for crate, sels in MIRI_LINKED.items()
        ),
        "   left out: doc-tests, cfg_attr(miri, ignore) cases, each link-free"
        " crate whose every root forbids unsafe_code; each listed",
        "5. mutants: cargo mutants "
        + " ".join(load_mutants().ROUND_ARGS)
        + " over every link-free crate, no card; each crate's kill matrix"
        " appended to metrics (mutants/YYYY-MM.jsonl)",
        "each leg under its deadline, its commands' own seconds (a wait on"
        " the card lock not counted), past which what was running is killed"
        " and named: "
        + ", ".join(f"{leg} {s:g} s" for leg, s in WEEKLY_DEADLINES.items()),
        f"the week under its own, {WEEK_DEADLINE:g} s from its start, a wait on"
        " the card counted: past it the leg under way is cut and named, the"
        " legs after it are not started, and the summary line, the record and"
        " the issue are still written",
        "6. the week's issue",
    ]


class Week(NamedTuple):
    """What the week's legs bring back, in the plan's order."""

    memcheck: WeeklyLeg
    asan: AsanLeg
    props: PropsLeg
    miri: MiriLeg
    mutants: MutantsLeg
    # One `<leg> (rc=…)` per leg that failed.
    failed: list[str]
    # The deadline of each leg cut at it.
    killed: list[LegDeadline]


def weekly_legs(
    tag: str, cfg: dict[str, str], preset: str, jobs: str, log: Path
) -> Week:
    """The week's legs, each under its deadline and the week's, in the
    plan's order (weekly_plan): the memcheck leg, the ASan leg, the
    property leg, the Miri leg, the mutant round."""
    failed: list[str] = []
    killed: list[LegDeadline] = []
    week_end = time.monotonic() + WEEK_DEADLINE

    def under_deadline(
        name: str, none: NamedTuple, run: Callable[[], NamedTuple]
    ) -> NamedTuple:
        """One leg under its deadline (WEEKLY_DEADLINES) and the week's
        (WEEK_DEADLINE): a leg either cut fails with DEADLINE_RC, whatever
        the leg made of its last command, and what was running is named
        on the summary line and in the issue. A leg the week's deadline
        leaves no time is not started, and one cut in its wait for the
        card ran nothing: each brings back `none`, the leg with nothing
        run."""
        with leg_deadline(name, until=week_end) as deadline:
            if deadline.over():
                deadline.running = "nothing: the leg was not started"
                say(
                    f"{tag}: {name}: not run, the week past {deadline.past()}",
                    err=True,
                    log=log,
                )
                got = none
            else:
                try:
                    got = run()
                except LegCut as e:
                    say(f"{tag}: {name}: past {deadline.past()}, cut in {e}", log=log)
                    got = none
        if deadline.running is not None:
            killed.append(deadline)
            got = got._replace(rc=DEADLINE_RC)
            failed.append(
                f"{name} (rc={DEADLINE_RC}: past {deadline.past()},"
                f" still running {deadline.running})"
            )
        elif got.rc:
            failed.append(f"{name} (rc={got.rc})")
        return got

    leg = under_deadline(
        "memcheck",
        WeeklyLeg(1, Counts(), [], [], []),
        lambda: weekly_memcheck(tag, cfg, preset, jobs, log),
    )
    # The card in turn: each leg takes it and gives it back.
    asan = under_deadline(
        "asan",
        AsanLeg(1, Counts(), [], []),
        lambda: weekly_asan(tag, cfg, preset, jobs, log),
    )
    # The card is free again: the properties, Miri and the round need none.
    props = under_deadline(
        "properties",
        PropsLeg(1, Counts(), []),
        lambda: weekly_props(tag, cfg, preset, jobs, log),
    )
    miri = under_deadline(
        "miri", MiriLeg(1, Counts(), [], []), lambda: weekly_miri(tag, jobs, log)
    )
    mut = under_deadline(
        "mutants",
        MutantsLeg(1, MutantCounts(), [], None),
        lambda: weekly_mutants(tag, cfg, log),
    )
    return Week(
        memcheck=leg,
        asan=asan,
        props=props,
        miri=miri,
        mutants=mut,
        failed=failed,
        killed=killed,
    )


def weekly_body(tag: str, week: dict, legs: Week, log: Path) -> str:
    """The week's issue body: its summary (`week`), each leg that failed,
    and every finding and every command cut at a deadline as a case."""
    leg, asan, props, miri = legs.memcheck, legs.asan, legs.props, legs.miri
    failed, killed = legs.failed, legs.killed
    ni = load_nightly_issue()
    text = log.read_text(errors="replace") if log.is_file() else ""
    cases = [
        {"name": e, "binary": "memcheck", "status": "fail"}
        for e in [*leg.errors, *leg.lost]
    ]
    cases += [{"name": f, "binary": "asan", "status": "fail"} for f in asan.findings]
    cases += [
        {"name": f, "binary": "properties", "status": "fail"} for f in props.failed
    ]
    cases += [{"name": f, "binary": "miri", "status": "fail"} for f in miri.findings]
    cases += [
        {
            "name": f"still running at its deadline: {d.running}",
            "binary": d.leg,
            "status": "fail",
        }
        for d in killed
    ]
    return gate_body(tag, ni.failure_body(week, failed, cases, ni.excerpt(text)))


def weekly_run(args: argparse.Namespace, cfg: dict[str, str]) -> int:
    """The inner half, in the weekly checkout: the memcheck leg, the ASan
    leg, the property leg, the Miri leg, the mutant round, then the
    issue."""
    tag = "weekly"
    preset = args.preset or "default"
    jobs = args.jobs or cfg["BUILD_JOBS"]
    report = report_dir_of(args.report or cfg["SLOW_TIER_REPORTS"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rev, diff_hash = tree_rev()
    if diff_hash:
        say(
            f"{tag}: {REPO_ROOT} has tracked changes at {rev} -- not a clean checkout",
            err=True,
        )
        return 2
    log = report / f"weekly-{stamp}-{rev}-{preset}.log"
    say(f"{tag}: {REPO_ROOT} @ {rev}  preset={preset} -> {log}")
    legs = weekly_legs(tag, cfg, preset, jobs, log)
    leg, asan, props, miri = legs.memcheck, legs.asan, legs.props, legs.miri
    mut, killed = legs.mutants, legs.killed
    rc = leg.rc or asan.rc or props.rc or miri.rc or mut.rc
    verdict = "PASS" if rc == 0 else f"FAIL(rc={rc})"
    summary = (
        f"test.py weekly {verdict}  rev={rev}  preset={preset}  mode=weekly"
        f"  stamp={stamp}{run_fields(args)}"
        f"  memcheck={'/'.join(map(str, leg.counts))}"
        f"  memcheck-errors={len(leg.errors)}  memcheck-lost={len(leg.lost)}"
        f"  unwrapped={len(leg.unwrapped)}"
        f"  asan={'/'.join(map(str, asan.counts))}"
        f"  asan-findings={len(asan.findings)}  asan-unrun={len(asan.unrun)}"
        f"  props={'/'.join(map(str, props.counts))}"
        f"  miri={'/'.join(map(str, miri.counts))}"
        f"  miri-findings={len(miri.findings)}  miri-unrun={len(miri.unrun)}"
        f"  mutants={'/'.join(map(str, mut.counts))}"
    )
    if killed:
        summary += f"  deadline={','.join(d.leg for d in killed)}"
    if mut.sha:
        summary += f"  metrics={mut.sha[:12]}"
    week = {
        "summary": summary,
        "commit": rev,
        "host": load_metrics().host_name(cfg["METRICS_HOST"]),
        "preset": preset,
        "metrics": mut.sha[:12] if mut.sha else None,
        "log": str(log),
    }

    def body() -> str:
        return weekly_body(tag, week, legs, log)

    field = file_issue(args.issue_title, week, body, log, tag, passed=rc == 0)
    if field == "issue=FAILED" and rc == 0:
        rc = 1
        summary = summary.replace(" PASS ", f" FAIL(rc={rc}) ", 1)
    if field:
        summary += f"  {field}"
    say(summary, log=log)
    with (report / "summary.log").open("a") as f:
        f.write(summary + "\n")
    return rc
