#!/usr/bin/env python3
"""The once-a-milestone timing check (docs/step.md, "What done means for
a PR of the refactor"): a chain timed per step from `timing.json` on one
card, main, the candidate, main again.

  devtools/timing.py run <main-rev> <candidate-rev> [--config TOML]...
                         [--changed STEP]... [--out DIR] [-j N]
  devtools/timing.py compare <main> <candidate> <main-again>
                             [--changed STEP]...

`run` checks each revision out clean, detached, in a checkout of its own
under the primary checkout's .temp/timing/ (`main` and `candidate`, kept
between runs so their build directories stay warm; never the caller's
tree), builds the CMake project there by the `cuda` preset and the release
`free-breakfast` binary over it, and only then takes the card: one
`with_gpu_card cuda` (devtools/lib.sh) around the whole set, every chain
run main, candidate, main. Each run is a directory of its own under --out
(default .temp/timing/runs/<stamp>): the config copied in with its `xyz`
made absolute, the binary's output as `run.log`, and its `fbf_output`.
--config defaults to both of gly5's chains, timing_gly5_hessian.toml and
timing_gly5_mp2_gradient.toml. A config given by a bare file name is each
revision's own, `devtools/<name>` in its checkout, so a revision is timed
under the config its binary reads (a config key the candidate renamed or
refused is spelt each side's way); a config given as a path is the same
file for both. The backend is CUDA: the check is one card's, and `cuda` is
the preset it builds.

`compare` applies the rule to three runs already made, each a run
directory (its `fbf_output/timing.json` and `run.log`).

The rule, per step, its time `run` + `write` + `sync` from `timing.json`
(the time inside the step's body, inside its write and in its wrapper's
sync, so a step that enqueues and returns is timed to the device's end of
it, and a step whose write moved out of its body is timed as before; a
record from before `write` was timed apart has none, and counts it zero): a
step whose candidate time is over 1 s FAILS where that time is more than
10% above both main runs; where the two main runs differ by more than 10%
(of the faster) the comparison is VOID for that step, and the step is to be
run again. 10% is what the check
is for: a refactor's regressions are structural (a pass walked twice, a
narrowed batch, a lost overlap), each tens of percent of a step. Beside
the times it prints each step's batch widths and pass counts as the run
logged them (the `step '<name>': ...` lines of `log_widths`, and
hessian_response's lines of its batches; not the scope timings, `step
'<name>': <scope>: <n> ×, <time>; <n> syncs, <time> blocked`, a wall time
the line's form shares, nor the Hessian steps' notice of the gradient's
largest component, a number from the run's state), and FAILS where the
candidate's differ from main's; where the two mains' differ, that is VOID too. A step
in one run and not another FAILS, unless it is named by --changed (once
per step, each with its issue in the PR that names it): a step the
candidate adds on purpose, in the candidate alone, or drops on purpose, in
both mains alone, is then neither timed nor its widths compared. A named
step in all three runs is held to the rule as any other.

Exit 0 pass, 1 a failure or a void step, 2 could not run (a checkout,
build or run failed, a timing.json missing, a debug build's record, or a
step loaded from files rather than run).

Standard library only, like test.py: it runs under a bare python3.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB_SH = REPO_ROOT / "devtools" / "lib.sh"
CONFIGS = ("timing_gly5_hessian.toml", "timing_gly5_mp2_gradient.toml")
PRESET = "cuda"
BACKEND = "cuda"
ROLES = ("main", "candidate", "main again")

# A step is held to the rule only over this, in the candidate's run.
FLOOR_S = 1.0
# The bar: more than this fraction above both mains fails, and mains this
# far apart void the step.
BAR = 0.10

# The width lines: fb-steps' `log_widths` (`step '<name>': ...`), and
# hessian_response's own `progress` lines that name its batches (its atom
# batch, the explicit orbital Hessian's aux batches); its CPHF sweep lines
# are a solver's convergence, not a width, and are left out. So are the
# scope timings (fb-core-gpu's flow::scope), which share the `step '<name>':`
# form but carry a wall time and a sync count: `<scope>: <n> ×, <time>; <n>
# syncs, <time> blocked`. So is the `hessian` and `mp2_hessian` steps'
# notice of a gradient off a stationary point, `the gradient's largest
# component is <g> hartree/bohr, above ...`: the same form, but its number is
# the geometry's and the SCF's last digits, not a batch width.
STEP_LINE = re.compile(r"\] step '([^']+)': (.*)$")
SCOPE_LINE = re.compile(r": \d+ ×, \S+; \d+ syncs, \S+ blocked$")
GRADIENT_NOTICE = re.compile(r"\] step '[^']+': the gradient's largest component is ")
RESPONSE_LINE = re.compile(r"\] (hessian_response): (.*batches.*)$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


class CannotRun(Exception):
    """Exit 2: the check could not be made."""


@dataclass
class Record:
    """One run: each step's time in seconds, and its width lines."""

    times: dict[str, float]
    widths: dict[str, list[str]]


def load_timing(path: Path) -> dict[str, float]:
    """Each step's `run` + `write` + `sync` from a `timing.json`, in seconds
    (`write` zero where the record has none; a name
    that appears twice summed). Refuses a debug build's record and a step
    that loaded its files, whose own time is zero."""
    if not path.is_file():
        raise CannotRun(f"{path}: no timing.json")
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise CannotRun(f"{path}: {e}") from e
    if doc.get("profile") != "release":
        raise CannotRun(f"{path}: profile {doc.get('profile')!r}, not release")
    times: dict[str, float] = {}
    for step in doc.get("steps", []):
        if step.get("loaded"):
            raise CannotRun(f"{path}: step {step['name']!r} loaded its files")
        ns = int(step["run"]) + int(step.get("write", 0)) + int(step["sync"])
        seconds = ns / 1e9
        times[step["name"]] = times.get(step["name"], 0.0) + seconds
    return times


def load_widths(path: Path) -> dict[str, list[str]]:
    """Each step's width lines from a run's log, in the order it logged
    them, the log's stamp and colour stripped; a scope timing and the
    gradient's notice are none."""
    if not path.is_file():
        raise CannotRun(f"{path}: no run log")
    widths: dict[str, list[str]] = {}
    for line in path.read_text(errors="replace").splitlines():
        line = ANSI.sub("", line).rstrip()
        if SCOPE_LINE.search(line) or GRADIENT_NOTICE.search(line):
            continue
        m = STEP_LINE.search(line) or RESPONSE_LINE.search(line)
        if m:
            widths.setdefault(m.group(1), []).append(m.group(2).strip())
    return widths


def load_run(run: Path) -> Record:
    """A run directory: its `fbf_output/timing.json` and its `run.log`."""
    return Record(
        load_timing(run / "fbf_output" / "timing.json"), load_widths(run / "run.log")
    )


@dataclass
class Verdict:
    """The comparison of three runs: its printed lines, and each step that
    failed or was void, by name with why."""

    lines: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    void: list[str] = field(default_factory=list)

    @property
    def code(self) -> int:
        return 1 if self.failed or self.void else 0


def compare(
    main: Record, candidate: Record, again: Record, changed: tuple[str, ...] = ()
) -> Verdict:
    """The rule (the module doc) over main, the candidate and main again;
    `changed` the steps the candidate adds or drops on purpose."""
    out = Verdict()
    runs = (main, candidate, again)
    names = list(main.times)
    for r in runs[1:]:
        names += [n for n in r.times if n not in names]
    out.lines.append(
        f"{'step':<24} {'main':>10} {'candidate':>10} {'main again':>10}"
        f" {'c/faster':>9}  verdict"
    )
    for name in names:
        t = [r.times.get(name) for r in runs]
        shown = " ".join(f"{x:>9.3f}s" if x is not None else f"{'-':>10}" for x in t)
        m1, c, m2 = t
        on_purpose = name in changed and (
            (m1 is None and m2 is None and c is not None)
            or (m1 is not None and m2 is not None and c is None)
        )
        if on_purpose:
            verdict = f"ok ({'added' if c is not None else 'dropped'}, --changed)"
            ratio = f"{'-':>9}"
        elif m1 is None or c is None or m2 is None:
            missing = ", ".join(ROLES[i] for i, x in enumerate(t) if x is None)
            verdict = f"FAIL: not in {missing}"
            out.failed.append(f"{name}: not in {missing}")
            ratio = f"{'-':>9}"
        else:
            fast = min(m1, m2)
            ratio = f"{c / fast:>9.3f}" if fast > 0 else f"{'-':>9}"
            if c <= FLOOR_S:
                verdict = f"ok (under {FLOOR_S:g} s)"
            elif abs(m1 - m2) > BAR * fast:
                verdict = f"VOID: the mains differ by {abs(m1 - m2) / fast:.1%}"
                out.void.append(f"{name}: the mains differ by more than {BAR:.0%}")
            elif c > (1 + BAR) * m1 and c > (1 + BAR) * m2:
                verdict = f"FAIL: {c / max(m1, m2) - 1:.1%} above both mains"
                out.failed.append(f"{name}: more than {BAR:.0%} above both mains")
            else:
                verdict = "ok"
        out.lines.append(f"{name:<24} {shown} {ratio}  {verdict}")
        out.lines += width_lines(
            name, [r.widths.get(name, []) for r in runs], out, on_purpose
        )
    for name in [n for r in runs for n in r.widths]:
        if name in names:
            continue
        names.append(name)
        out.lines.append(f"{name:<24} (no row in timing.json)")
        out.lines += width_lines(name, [r.widths.get(name, []) for r in runs], out)
    if out.failed or out.void:
        out.lines.append("")
        out.lines += [f"FAIL {f}" for f in out.failed]
        out.lines += [f"VOID {v} -- run it again" for v in out.void]
    return out


def width_lines(
    name: str, widths: list[list[str]], out: Verdict, on_purpose: bool = False
) -> list[str]:
    """A step's width lines, once where the three runs logged the same, else
    each run's; a candidate's that differ from main's fail, mains' that
    differ from each other void the step, unless the candidate adds or drops
    the step on purpose."""
    m1, c, m2 = widths
    if m1 == c == m2:
        return [f"    widths: {w}" for w in m1]
    lines = []
    for role, ws in zip(ROLES, widths, strict=True):
        lines += [f"    widths ({role}): {w}" for w in ws] or [
            f"    widths ({role}): (none logged)"
        ]
    if on_purpose:
        return lines
    if c != m1:
        lines.append("    FAIL: the candidate's widths differ from main's")
        out.failed.append(f"{name}: widths differ from main's")
    if m1 != m2:
        lines.append("    VOID: the two mains' widths differ")
        out.void.append(f"{name}: the mains' widths differ")
    return lines


# --- run: checkouts, builds, the card --------------------------------------


def say(*parts: object, sep: str = " ") -> None:
    print(*parts, sep=sep, flush=True)


def git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        why = (proc.stderr.strip() or proc.stdout.strip()).splitlines()[-1:]
        raise CannotRun(f"git {' '.join(args)}: {why[0] if why else 'failed'}")
    return proc.stdout.strip()


def primary_root() -> Path:
    """The checkout that owns the shared .git directory, as lib.sh's
    PRIMARY_ROOT finds it: the scratch trees live under it, shared by every
    worktree."""
    common = git(REPO_ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(common).parent


def checkout(primary: Path, tree: Path, sha: str) -> None:
    """`sha` checked out clean, detached, in `tree`, made on first use; its
    ignored files (the build directories) kept, as test.py's nightly
    checkout keeps them."""
    if not (tree / ".git").exists():
        if tree.exists() and any(tree.iterdir()):
            raise CannotRun(f"{tree} exists and is not a worktree")
        git(primary, "worktree", "prune")
        tree.parent.mkdir(parents=True, exist_ok=True)
        git(primary, "worktree", "add", "--detach", str(tree), sha)
    else:
        git(tree, "checkout", "--quiet", "--force", "--detach", sha)
        git(tree, "reset", "--quiet", "--hard", sha)
        git(tree, "clean", "-ffdq")
    git(tree, "submodule", "sync", "--quiet", "--recursive")
    git(tree, "submodule", "update", "--quiet", "--init", "--recursive", "--force")


def build(tree: Path, jobs: str, log: Path) -> Path:
    """The CMake project by the `cuda` preset and the release binary over
    it, in `tree`; the output to `log`. Returns the binary."""
    target = tree / "target" / BACKEND
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        FB_RUST_BUILD_DIR=str(tree / f"build-{PRESET}"),
        CARGO_TERM_COLOR="never",
    )
    cmds = []
    if not (tree / f"build-{PRESET}" / "CMakeCache.txt").is_file():
        cmds.append(["cmake", "--preset", PRESET])
    cmds.append(["cmake", "--build", "--preset", PRESET, "-j", jobs])
    cmds.append(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "-j",
            jobs,
            "-p",
            "fb-steps",
            "--bin",
            "free-breakfast",
        ]
    )
    for cmd in cmds:
        with log.open("a") as f:
            f.write(f"--- {' '.join(cmd)} ---\n")
            f.flush()
            rc = subprocess.run(
                cmd, cwd=tree, env=env, stdout=f, stderr=subprocess.STDOUT, check=False
            ).returncode
        if rc:
            raise CannotRun(f"{' '.join(cmd)} exited {rc} in {tree} -- see {log}")
    return target / "release" / "free-breakfast"


def stage(config: Path, run: Path) -> Path:
    """`config` copied into the fresh run directory `run`, its `xyz` made
    absolute against the config's own directory, so the run's fbf_output
    lands in `run`. Returns the copy."""
    text = config.read_text()
    try:
        xyz = tomllib.loads(text)["molecule"]["xyz"]
    except (tomllib.TOMLDecodeError, KeyError) as e:
        raise CannotRun(f"{config}: no [molecule] xyz ({e})") from e
    absolute = (config.parent / xyz).resolve()
    text, n = re.subn(
        r'^(\s*xyz\s*=\s*)"[^"]*"',
        lambda m: f'{m.group(1)}"{absolute}"',
        text,
        count=1,
        flags=re.M,
    )
    if n != 1:
        raise CannotRun(f"{config}: cannot rewrite its xyz line")
    run.mkdir(parents=True)
    copy = run / config.name
    copy.write_text(text)
    return copy


def held(plan: Path) -> int:
    """The set, run while with_gpu_card holds the card: each entry of the
    plan's JSON list, `[binary, config, run directory]`, in order. Stops at
    the first run that fails."""
    for binary, config, run in json.loads(plan.read_text()):
        run = Path(run)
        say(f"timing: {run.parent.name}/{run.name}: running ...")
        began = time.monotonic()
        with (run / "run.log").open("w") as f:
            rc = subprocess.run(
                [binary, config],
                cwd=run,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        wall = time.monotonic() - began
        say(f"timing: {run.parent.name}/{run.name}: exit {rc} in {wall:.1f} s")
        if rc:
            tail = (run / "run.log").read_text(errors="replace").splitlines()[-5:]
            say(*(f"    {ANSI.sub('', t)}" for t in tail), sep="\n")
            return 2
    return 0


def run_set(args: argparse.Namespace) -> int:
    configs = args.config or list(CONFIGS)
    primary = primary_root()
    base = primary / ".temp" / "timing"
    out = (
        Path(args.out).resolve()
        if args.out
        else base / "runs" / time.strftime("%Y%m%d-%H%M%S")
    )
    if out.exists():
        raise CannotRun(f"{out} exists")
    out.mkdir(parents=True)
    shas = {
        "main": git(REPO_ROOT, "rev-parse", "--verify", f"{args.main}^{{commit}}"),
        "candidate": git(
            REPO_ROOT, "rev-parse", "--verify", f"{args.candidate}^{{commit}}"
        ),
    }
    binaries = {}
    sides: dict[str, list[Path]] = {}
    for role, sha in shas.items():
        tree = base / role
        say(f"timing: {role} = {sha[:12]}, checked out clean in {tree}")
        checkout(primary, tree, sha)
        sides[role] = [
            tree / "devtools" / c if Path(c).name == c else Path(c).resolve()
            for c in configs
        ]
        for c in sides[role]:
            if not c.is_file():
                raise CannotRun(f"{c}: no such config")
        began = time.monotonic()
        binaries[role] = build(tree, args.jobs, out / f"build-{role}.log")
        say(f"timing: {role} built in {time.monotonic() - began:.0f} s")
    plan = []
    for i, config in enumerate(configs):
        chain = out / Path(config).stem
        for role, key in zip(ROLES, ("main", "candidate", "main"), strict=True):
            run = chain / role.replace(" ", "_")
            staged = stage(sides[key][i], run)
            plan.append([str(binaries[key]), str(staged), str(run)])
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    rc = subprocess.run(
        [
            "bash",
            "-c",
            '. "$0" && with_gpu_card "$1" "${@:2}"',
            str(LIB_SH),
            BACKEND,
            sys.executable,
            str(Path(__file__).resolve()),
            "held",
            str(out / "plan.json"),
        ],
        check=False,
    ).returncode
    if rc:
        raise CannotRun(f"the set stopped (exit {rc}); its runs are under {out}")
    code = 0
    for config in configs:
        chain = out / Path(config).stem
        say(
            f"\ntiming: {chain.name}: main {shas['main'][:12]}, candidate "
            f"{shas['candidate'][:12]}, runs under {chain}"
        )
        verdict = compare(
            *(load_run(chain / r.replace(" ", "_")) for r in ROLES),
            tuple(args.changed),
        )
        say(*verdict.lines, sep="\n")
        code = max(code, verdict.code)
    say(f"\ntiming: {'PASS' if code == 0 else 'FAIL or VOID'} (exit {code})")
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="build two revisions and time each chain")
    r.add_argument("main", help="the main revision")
    r.add_argument("candidate", help="the candidate revision")
    r.add_argument(
        "--config",
        action="append",
        default=[],
        help="a chain's config (repeatable): a bare name each revision's own "
        "devtools/<name>, a path the same file for both; default gly5's two",
    )

    r.add_argument("--out", help="the runs' directory, which must not exist")
    r.add_argument("-j", "--jobs", default=str(os.cpu_count() or 1))
    c = sub.add_parser("compare", help="the rule over three run directories")
    c.add_argument("runs", nargs=3, type=Path, metavar="RUN")
    for sub_parser in (r, c):
        sub_parser.add_argument(
            "--changed",
            action="append",
            default=[],
            metavar="STEP",
            help="a step the candidate adds or drops on purpose (repeatable)",
        )
    h = sub.add_parser("held", help=argparse.SUPPRESS)
    h.add_argument("plan", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "held":
            return held(args.plan)
        if args.command == "compare":
            verdict = compare(
                *(load_run(run) for run in args.runs), tuple(args.changed)
            )
            say(*verdict.lines, sep="\n")
            return verdict.code
        return run_set(args)
    except CannotRun as e:
        say(f"timing: cannot run: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
