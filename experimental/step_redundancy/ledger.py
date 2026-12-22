"""The redundancy ledger of one carried dynamics step (milestone 90, #4809).

A step needs two QD states' gradients and their coupling. A run's plan takes
one `[gradient] root` and one `[nac] states` pair, so the step is two runs of
the binary over one input: `step_0.toml` (state 0's gradient and the coupling
<0|d1/dR>) and `step_1.toml` (state 1's gradient). This script runs them and
reads their `timing.json` and logs into `redundancy.md`: one row a stage, its
calls and seconds a run, and which of its seconds repeat an identical input
within the step, grouped by what would remove them.

    ledger.py run [--binary B] [--lrsb DIR]   # under the card's lock
    ledger.py table [--lrsb]                  # writes redundancy.md

`run` runs `converged.toml` first when `runs/converged` is missing (the
converged run the step is carried from), then the step's two runs back to
back. With `--lrsb DIR` (the workstation's `.temp/nevpt2/rsb/sim/`, its
`md_step/` and `261213/02_energy/out/`) it also writes and runs L-RSB's two
configs under `runs/lrsb/`; without it L-RSB is skipped, and the table says
so. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE / "runs"

# Acceptance (#4809): each run's rows sum to its steps' run within 1 s (up
# to 0.4 s of nevpt2_response no scope covers, docs/measured/nevpt2_gradient.md,
# "What a run measured", doubled), and the two runs' QD energies agree to
# 1e-10 hartree (the CASSCF's conv_tol_grad 1e-6 squared, with room).
SUM_BAR_S = 1.0
ENERGY_BAR = 1e-10

NS = 1e-9

# What would remove a repeat (#4809's Scope, redundancy.md's groups).
GROUPS = {
    1: "every state and coupling from one run",
    2: "one probe and one block of right-hand sides (#4798, #4800)",
    3: "the coupling's two solves as one, their right-hand sides summed",
    4: "the kets' walk kept for D^PT2",
    5: "one derivative pass for several adjoints",
}


# ---------------------------------------------------------------- the runs


def lrsb_configs(sim: Path, into: Path) -> list[Path]:
    """L-RSB's two step configs from `sim`'s carried energy config."""
    md = sim / "md_step"
    carried = (md / "lrsb_carried.toml").read_text()
    start = (sim / "261213" / "02_energy" / "out").resolve()
    body = []
    for line in carried.splitlines():
        if line.startswith("input"):
            continue
        if line.startswith("xyz"):
            line = f'xyz = "{(md / "lrsb_md.xyz").resolve()}"'
        body.append(line)
    into.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, extra in (
        (0, "[gradient]\nroot = 0\n\n[nac]\nstates = [0, 1]\n"),
        (1, "[gradient]\nroot = 1\n"),
    ):
        head = (
            f"# L-RSB's carried step, run {k}: written by ledger.py from "
            f"{md / 'lrsb_carried.toml'}\n"
            f'input = "{start}"\noutput = "step_{k}"\nlog_level = "debug"\n'
            "sync_stages = true\n"
        )
        text = head + "\n".join(body[_first_table(body) :]) + "\n\n" + extra
        text += "\n[resources]\nhost_compute_threads = 8\n"
        path = into / f"step_{k}.toml"
        path.write_text(text)
        paths.append(path)
    return paths


def _first_table(lines: list[str]) -> int:
    return next(i for i, line in enumerate(lines) if line.startswith("["))


def run_one(binary: Path, config: Path, log: Path) -> None:
    print(f"running {config} -> {log}", flush=True)
    with log.open("w") as out:
        code = subprocess.call(
            [str(binary), str(config)], stdout=out, stderr=subprocess.STDOUT
        )
    if code != 0:
        sys.exit(f"{config} failed ({code}); see {log}")


def cmd_run(args: argparse.Namespace) -> None:
    binary = Path(args.binary).resolve()
    RUNS.mkdir(exist_ok=True)
    if not (RUNS / "converged").exists():
        run_one(binary, HERE / "converged.toml", RUNS / "converged.log")
    if any((RUNS / f"step_{k}").exists() for k in (0, 1)):
        print("decapentaene's step is in runs/ already: not run again")
    else:
        for k in (0, 1):
            run_one(binary, HERE / f"step_{k}.toml", RUNS / f"step_{k}.log")
    if args.lrsb:
        for config in lrsb_configs(Path(args.lrsb), RUNS / "lrsb"):
            run_one(binary, config, config.with_suffix(".log"))
    else:
        print("L-RSB skipped: no --lrsb <dir>")


# ---------------------------------------------------------------- reading


def load(run: Path) -> dict:
    return json.loads((run / "timing.json").read_text())


# The ledger's rows: (label, fb step, scope path under it, or None for the
# step's whole run). A row's seconds are its node's total less the rows
# nested under it, so the rows of a step sum to its top rows' totals. A
# label starting "rest:" is time inside a scope that no scope of its own
# covers.
SCF_STEPS = (
    "overlap",
    "core_hamiltonian",
    "guess",
    "orthogonalizer",
    "metric",
    "eri",
    "scf",
)
L = ("lagrangian",)
QF = L + ("qd forward",)
BW = L + ("E[W] backwards",)
HPQ = L + ("h_PQ lagrangian",)
ROWS = [
    ("The SCF and B's build (overlap to scf, seven steps)", "scf*", None),
    ("The CASSCF", "casscf", ()),
    ("H̃'s point: h, B over every pair, F, the Hessian", "nevpt2_response", ("point",)),
    ("rest: QD forward, H_eff", "nevpt2_response", QF),
    (
        "The forward builders: the shared arrays, the rest",
        "nevpt2_response",
        QF + ("builders forward",),
    ),
    (
        "Each root's `rdm3`",
        "nevpt2_response",
        QF + ("builders forward", "own rdms"),
    ),
    (
        "The pair's `trans_rdm3`",
        "nevpt2_response",
        QF + ("builders forward", "transition rdms"),
    ),
    ("E[W]'s walk forward", "nevpt2_response", QF + ("walk forward",)),
    ("The class walks backwards", "nevpt2_response", BW + ("qd walk backwards",)),
    (
        "The RDM adjoints: `trans_rdm3_adjoint`'s hand-off",
        "nevpt2_response",
        BW + ("hand-off",),
    ),
    ("The builders backwards", "nevpt2_response", BW + ("builders backwards",)),
    (
        "The RDM adjoints: `rdm3_adjoint`",
        "nevpt2_response",
        BW + ("builders backwards", "own rdms backwards"),
    ),
    ("rest: E[W] backwards", "nevpt2_response", BW),
    (
        "The state's orbital source, z^c and Φ, right-hand side",
        "nevpt2_response",
        L + ("orbital source",),
    ),
    ("", "nevpt2_response", L + ("z^c",)),
    ("", "nevpt2_response", L + ("z^c adjoint",)),
    ("", "nevpt2_response", L + ("right-hand side",)),
    ("The Lagrangian's Z-vector", "nevpt2_response", L + ("Z-vector",)),
    ("The Lagrangian's symmetry gate", "nevpt2_response", L + ("gate",)),
    (
        "h_PQ's orbital source, z^c and Φ, right-hand side",
        "nevpt2_response",
        HPQ + ("orbital source",),
    ),
    ("", "nevpt2_response", HPQ + ("z^c",)),
    ("", "nevpt2_response", HPQ + ("z^c adjoint",)),
    ("", "nevpt2_response", HPQ + ("right-hand side",)),
    ("h_PQ's Z-vector", "nevpt2_response", HPQ + ("Z-vector",)),
    ("h_PQ's symmetry gate", "nevpt2_response", HPQ + ("gate",)),
    ("rest: h_PQ lagrangian", "nevpt2_response", HPQ),
    (
        "D^PT2's second forward walk of the diagonal pairs' kets",
        "nevpt2_response",
        L + ("D^PT2",),
    ),
    (
        "The d^CAS + d^PT2 combination's Z-vector",
        "nevpt2_response",
        L + ("d^CAS and d^PT2",),
    ),
    ("rest: lagrangian", "nevpt2_response", L),
    ("rest: nevpt2_response, no scope (reads, M = Cᵀ ȳ)", "nevpt2_response", ()),
    ("The derivative passes' prelude: J/K at the point", "df_gradient", ("integrals",)),
    ("The derivative pass, an adjoint each", "df_gradient", ("pass",)),
    ("rest: df_gradient", "df_gradient", ()),
    ("densities", "densities", None),
    ("The one-electron gradient, host", "one_electron_gradient", None),
    ("The host sum: `gradient`'s metric terms", "gradient", ("metric terms",)),
    ("rest: gradient", "gradient", ()),
    ("The host sum: `nac`'s one-electron terms", "nac", ("one-electron terms",)),
    ("rest: nac", "nac", ()),
]
# Rows whose label is "" join the row above them.
PROBE = "of it, the probe column (columns' share, no scope)"


def node(step: dict, path: tuple[str, ...]) -> dict | None:
    for name in path:
        kids = [c for c in step.get("scopes", []) if c["name"] == name]
        if not kids:
            return None
        step = kids[0]
    return step


def measure(timing: dict) -> list[tuple[int, float]]:
    """(calls, seconds) for each of ROWS in one run; seconds are self:
    the node's total (a step's run) less the rows' nodes nested in it."""
    steps = {s["name"]: s for s in timing["steps"]}
    named = {s for _, s, _ in ROWS} - {"scf*"}
    unknown = set(steps) - named - set(SCF_STEPS)
    if unknown:
        sys.exit(f"steps with no row: {sorted(unknown)}")
    out = []
    for _, name, path in ROWS:
        if name == "scf*":
            out.append((1, sum(steps[s]["run"] for s in SCF_STEPS) * NS))
            continue
        st = steps.get(name)
        if st is None:
            out.append((0, 0.0))
            continue
        if path is None:
            out.append((1, st["run"] * NS))
            continue
        here = node(st, path) if path else st
        if here is None:
            out.append((0, 0.0))
            continue
        total = st["run"] if not path else here["total"]
        nested = [
            p
            for _, n2, p in ROWS
            if n2 == name
            and p is not None
            and len(p) > len(path)
            and p[: len(path)] == path
        ]
        # Only the outermost nested rows are subtracted.
        nested = [
            p
            for p in nested
            if not any(len(q) < len(p) and p[: len(q)] == q for q in nested)
        ]
        sub = sum(node(st, p)["total"] for p in nested if node(st, p) is not None)
        calls = 1 if not path else here["count"]
        out.append((calls, (total - sub) * NS))
    return out


def zvector_calls(log: Path) -> list[tuple[int, int]]:
    """Each Z-vector call's (probe products, own products), in order, from
    the debug log: the probe's line, then the solve's unreduced residual."""
    probes, solves = [], []
    for line in log.read_text().splitlines():
        if m := re.search(r"probe column: .* after (\d+) products", line):
            probes.append(int(m.group(1)))
        if m := re.search(r"CP-CASSCF's columns .* after (\d+) products", line):
            solves.append(int(m.group(1)))
    if len(probes) != len(solves):
        sys.exit(f"{log}: {len(probes)} probes but {len(solves)} solves")
    return list(zip(probes, solves, strict=True))


def qd_energies(run: Path) -> list[float]:
    return json.loads((run / "gradient.json").read_text())["eigenvalues"]


def table(name: str, runs: list[Path], logs: list[Path]) -> tuple[list[str], dict]:
    timings = [load(r) for r in runs]
    cols = [measure(t) for t in timings]
    calls = [zvector_calls(log) for log in logs]
    zrows = [
        "The Lagrangian's Z-vector",
        "h_PQ's Z-vector",
        "The d^CAS + d^PT2 combination's Z-vector",
    ]
    # Merge the "" rows into the row above, and split each Z-vector row
    # into its probe column and the rest by their share of H̃'s columns.
    rows: list[list] = []  # label, [(calls, s) per run]
    for (label, _, _), *per in zip(ROWS, *cols, strict=True):
        if label == "":
            for k, (c, sec) in enumerate(per):
                rows[-1][1][k] = (rows[-1][1][k][0] + c, rows[-1][1][k][1] + sec)
            continue
        rows.append([label, list(per)])
    out_rows = []
    first_probe = True
    repeat = {g: 0.0 for g in GROUPS}
    hpq_own = None
    for label, per in rows:
        splits = None
        if label in zrows:
            splits = []
            for k, (c, sec) in enumerate(per):
                i = (
                    [lab for lab, p in rows if lab in zrows and p[k][0]].index(label)
                    if c
                    else None
                )
                if c:
                    probe, own = calls[k][i]
                    share = probe / (probe + own)
                    splits.append((c, sec * share, sec * (1 - share), probe, own))
                else:
                    splits.append(None)
        if splits:
            rep = 0.0
            for sp in splits:
                if sp is None:
                    continue
                if first_probe:
                    first_probe = False
                else:
                    rep += sp[1]
                    repeat[2] += sp[1]
            if label == "h_PQ's Z-vector":
                hpq_own = next(sp for sp in splits if sp)
            rep3 = 0.0
            if label.startswith("The d^CAS") and hpq_own:
                sp = next(sp for sp in splits if sp)
                rep3 = sp[2] * min(hpq_own[4], sp[4]) / sp[4]
                repeat[3] += rep3
            out_rows.append((label, per, rep3, "3" if rep3 else ""))
            out_rows.append(
                (
                    "  " + PROBE,
                    [(sp[3], sp[1]) if sp else (0, 0.0) for sp in splits],
                    rep,
                    "2" if rep else "",
                )
            )
            continue
        rep, group = 0.0, ""
        identical = label.startswith(
            (
                "The SCF",
                "The CASSCF",
                "H̃'s point",
                "rest: QD forward",
                "The forward builders",
                "Each root's",
                "The pair's",
                "E[W]'s walk",
                "The derivative passes' prelude",
            )
        )
        if identical and per[1][0]:
            rep, group = per[1][1], "1"
            repeat[1] += rep
        if label.startswith("D^PT2") and per[0][0]:
            rep, group = per[0][1], "4"
            repeat[4] += rep
        if label.startswith("The derivative pass,"):
            # Run 0's pass holds two sub-passes (the state's and the
            # coupling's adjoints), run 1's one: every sub-pass after the
            # step's first, counted whole, a bound.
            rep = per[0][1] / 2 + per[1][1]
            group = "5"
            repeat[5] += rep
        if label.startswith("The one-electron gradient") and per[1][0]:
            rep, group = per[1][1], "5"
            repeat[5] += rep
        out_rows.append((label, per, rep, group))
    lines = [f"### {name}", ""]
    lines.append(
        "| Stage | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | Repeat s "
        "| Removed by |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for label, per, rep, group in out_rows:

        def cell(cs):
            c, sec = cs
            return ("", "") if not c else (str(c), f"{sec:.3f}")

        a, b = cell(per[0]), cell(per[1])
        lines.append(
            f"| {label} | {a[0]} | {a[1]} | {b[0]} | {b[1]} | "
            f"{f'{rep:.3f}' if rep else ''} | {group} |"
        )
    run_s = [sum(s["run"] for s in t["steps"]) * NS for t in timings]
    rows_s = [
        sum(per[k][1] for label, per, _, _ in out_rows if not label.startswith("  "))
        for k in (0, 1)
    ]
    rest_s = [
        sum(per[k][1] for label, per, _, _ in out_rows if label.startswith("rest:"))
        for k in (0, 1)
    ]
    named_s = [rows_s[k] - rest_s[k] for k in (0, 1)]
    lines.append(
        f"| **The steps' runs, summed** | | **{run_s[0]:.3f}** | "
        f"| **{run_s[1]:.3f}** | "
        f"**{sum(repeat.values()):.3f}** | |"
    )
    lines.append("")
    step_s = sum(run_s)
    lines.append(
        f"The step: {step_s:.3f} s of the steps' runs over its two runs "
        f"({timings[0]['execute'] * NS:.3f} s and {timings[1]['execute'] * NS:.3f} s "
        "of wall time, `execute`, the host steps running beside the device's). "
        "Its repeats, by what would remove them:"
    )
    lines.append("")
    lines.append("| | What would remove them | Repeat s | Share of the step |")
    lines.append("|---|---|---|---|")
    for g, what in GROUPS.items():
        lines.append(
            f"| ({g}) | {what} | {repeat[g]:.3f} | {100 * repeat[g] / step_s:.1f} % |"
        )
    total = sum(repeat.values())
    lines.append(
        f"| | **All five** | **{total:.3f}** | **{100 * total / step_s:.1f} %** |"
    )
    lines.append("")
    e = [qd_energies(r) for r in runs]
    de = max(abs(x - y) for x, y in zip(*e, strict=True))
    checks = {
        "gaps": [abs(run_s[k] - named_s[k]) for k in (0, 1)],
        "rest": rest_s,
        "energies": e,
        "de": de,
    }
    return lines, checks


def acceptance(checks: dict) -> list[str]:
    lines = []
    for k in (0, 1):
        gap = checks["gaps"][k]
        verdict = "pass" if gap <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- run {k}: the named rows sum to the steps' runs within {gap:.3f} s "
            f"(the rest rows), against {SUM_BAR_S} s: {verdict}"
        )
    de = checks["de"]
    verdict = "pass" if de <= ENERGY_BAR else "FAIL"
    lines.append(
        f"- the two runs' QD energies {checks['energies'][0]} and "
        f"{checks['energies'][1]}: max |ΔE| {de:.2e} hartree against "
        f"{ENERGY_BAR:.0e}: {verdict}"
    )
    return lines


def cmd_table(args: argparse.Namespace) -> None:
    body, checks = table(
        "Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT",
        [RUNS / "step_0", RUNS / "step_1"],
        [RUNS / "step_0.log", RUNS / "step_1.log"],
    )
    acc = acceptance(checks)
    lrsb = RUNS / "lrsb"
    if (lrsb / "step_0" / "timing.json").exists() and (
        lrsb / "step_1" / "timing.json"
    ).exists():
        lbody, lchecks = table(
            "L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)",
            [lrsb / "step_0", lrsb / "step_1"],
            [lrsb / "step_0.log", lrsb / "step_1.log"],
        )
        lacc = acceptance(lchecks)
    else:
        lbody, lacc = (
            ["### L-RSB", "", "Skipped: no `--lrsb <dir>` run in `runs/lrsb/`."],
            [],
        )
    text = [
        HEADER,
        "",
        *body,
        "Acceptance (`ledger.py table`'s check):",
        "",
        *acc,
        "",
        *lbody,
    ]
    if lacc:
        text += ["L-RSB's same checks, not gated:", "", *lacc]
    (HERE / "redundancy.md").write_text("\n".join(text) + "\n")
    print("\n".join(acc + lacc))
    if any("FAIL" in line for line in acc):
        sys.exit(1)


HEADER = """# The redundancy ledger of one carried step

Written by `ledger.py table` from `runs/`'s two runs of the step (`README.md`
says how they were run). One row a stage, its calls (a scope's count; a
Z-vector's columns of H̃) and seconds a run (`timing.json`, the stage's own
time, its nested rows taken out), and the seconds that repeat an identical
input within the step, numbered by what would remove them (the groups under
each table). A "rest:" row is time inside a scope that no scope of its own
covers. Under `sync_stages = true` the RDM rows (`rdm3`, `trans_rdm3` and
their adjoints) sync at their ends, as do the shared builders and the class
walks backwards before them, so their seconds are the device's. A probe
column has no scope: its seconds are its call's, at its share of the call's
columns of H̃."""


def walk(node: dict, depth: int = 0, out=None) -> list[str]:
    """The scope tree as indented lines: name, count, total ms."""
    out = [] if out is None else out
    for child in node.get("scopes", []):
        out.append(
            f"{'  ' * depth}{child['name']}  x{child['count']}  "
            f"{child['total'] * 1e-6:.1f} ms"
        )
        walk(child, depth + 1, out)
    return out


def cmd_tree(args: argparse.Namespace) -> None:
    timing = load(Path(args.run))
    for s in timing["steps"]:
        print(f"{s['name']}  run {s['run'] * 1e-6:.1f} ms  loaded {s['loaded']}")
        for line in walk(s, 1):
            print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the step's two configs")
    run.add_argument(
        "--binary", default=str(ROOT / "target" / "release" / "free-breakfast")
    )
    run.add_argument("--lrsb", help="L-RSB's inputs, .temp/nevpt2/rsb/sim/")
    run.set_defaults(func=cmd_run)
    tab = sub.add_parser("table", help="write redundancy.md from runs/")
    tab.set_defaults(func=cmd_table)
    tree = sub.add_parser("tree", help="print a run's scope tree")
    tree.add_argument("run")
    tree.set_defaults(func=cmd_tree)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
