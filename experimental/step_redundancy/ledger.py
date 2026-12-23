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
    ledger.py walks                           # writes walks.md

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
    pass_lines, pass_checks = pass_table(timings)
    lines += pass_lines
    e = [qd_energies(r) for r in runs]
    de = max(abs(x - y) for x, y in zip(*e, strict=True))
    checks = {
        "gaps": [abs(run_s[k] - named_s[k]) for k in (0, 1)],
        "rest": rest_s,
        "energies": e,
        "de": de,
        **pass_checks,
    }
    return lines, checks


# Group (5) opened (#4981): one derivative pass, `df_gradient › pass`, split
# into its Γ build, its fit and its three-centre derivative kernels. The
# kernels are pass two's `launches` (their `cells` inside); the fit is the
# `fit` scope and the `transform` before it, which makes the store's partner
# T^w = Cᵀ B C that only the fit reads (`EriManager::transform`'s trace
# scope, added by #4981); the Γ build is every other scope: the adjoint's
# RDMs, its J/K, the Fock, the store's assembly, the Coulomb vectors,
# and pass two's `rows` (the store's rows up) and `gamma` (Γ's gemms).
PASS = ("pass",)
PASS_TWO = "pass two"
PASS_KERNELS = "launches"
FIT_LABELS = {
    "transform": "the partner T^w = Cᵀ B C's transform",
    "fit": "the fit's own scope (`upload`, `trsm`, `product`, `download`)",
}
GAMMA_LABELS = {
    "rdms": "the adjoint's RDMs",
    "broadcast": "its J/K: broadcast",
    "contract": "its J/K: contract",
    "reduce": "its J/K: reduce",
    "fock": "the Fock, F + F_L",
    "store assembly": "the store's assembly",
    "coulomb vectors": "the Coulomb vectors",
    "rows": "pass two's rows of the store up",
    "gamma": "pass two's Γ gemms",
}


def pass_split(timing: dict) -> dict | None:
    """One run's `df_gradient › pass` split, in seconds: its count and
    total, the Γ build's pieces and the fit's, each (name, calls, s), the
    fit's upload and trsm halved (the partner's half), the kernels, and the
    rest no scope covers."""
    step = {s["name"]: s for s in timing["steps"]}.get("df_gradient")
    here = node(step, PASS) if step else None
    if here is None:
        return None
    kids = {c["name"]: c for c in here.get("scopes", [])}
    two = kids.get(PASS_TWO, {"scopes": []})
    two_kids = {c["name"]: c for c in two.get("scopes", [])}
    pieces = [(n, c) for n, c in kids.items() if n != PASS_TWO]
    pieces += [(n, c) for n, c in two_kids.items() if n != PASS_KERNELS]
    unknown = [n for n, _ in pieces if n not in GAMMA_LABELS and n not in FIT_LABELS]
    if unknown:
        sys.exit(f"df_gradient › pass: scopes with no row: {unknown}")
    fit = [(n, c["count"], c["total"] * NS) for n, c in pieces if n in FIT_LABELS]
    gamma = [(n, c["count"], c["total"] * NS) for n, c in pieces if n in GAMMA_LABELS]
    fit_kids = {
        c["name"]: c["total"] * NS for c in kids.get("fit", {}).get("scopes", [])
    }
    kernels = two_kids.get(PASS_KERNELS)
    out = {
        "count": here["count"],
        "total": here["total"] * NS,
        "gamma": gamma,
        "fit": fit,
        "partner": (fit_kids.get("upload", 0.0) + fit_kids.get("trsm", 0.0)) / 2,
        "kernels": (kernels["count"], kernels["total"] * NS) if kernels else (0, 0.0),
        "average": sum(
            c["total"] * NS
            for c in kids.get("fock", {}).get("scopes", [])
            if c["name"] == "average fock"
        ),
    }
    named = sum(s for _, _, s in gamma + fit) + out["kernels"][1]
    out["rest"] = out["total"] - named
    return out


def pass_table(timings: list[dict]) -> tuple[list[str], dict]:
    splits = [pass_split(t) for t in timings]
    if any(s is None for s in splits):
        sys.exit("a run has no df_gradient › pass scope")
    a, b = splits

    # Run 0's pass is two sub-passes (the state's adjoint and the
    # coupling's), run 1's one: what comes after the step's first sub-pass
    # is half of run 0's and all of run 1's.
    def after(x0: float, x1: float) -> float:
        return x0 / 2 + x1

    def row(label: str, c0, s0: float, c1, s1: float) -> str:
        return f"| {label} | {c0} | {s0:.3f} | {c1} | {s1:.3f} | {after(s0, s1):.3f} |"

    def group(label: str, key: str, labels: dict) -> list[str]:
        total = [sum(s for _, _, s in sp[key]) for sp in splits]
        out = [row(f"The {label}", "", total[0], "", total[1])]
        of_b = {n: (c, s) for n, c, s in b[key]}
        for n, c, s in a[key]:
            out.append(row(f"  of it, {labels[n]}", c, s, *of_b.get(n, (0, 0.0))))
        return out

    lines = [
        "Group (5) opened: one derivative pass, `df_gradient › pass`, an "
        "adjoint a sub-pass (run 0 two, run 1 one), split into its Γ build, "
        "its fit and its three-centre derivative kernels (pass two's "
        "`launches`). Each row is its scopes' totals. The fit holds the "
        "`transform` that makes its partner T^w = Cᵀ B C, which only the fit "
        'reads. The "rest" row is the pass\'s time no scope covers: κ and '
        "the densities' gemms.",
        "",
        "| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s | After the step's "
        "first sub-pass s |",
        "|---|---|---|---|---|---|",
    ]
    lines += group("Γ build", "gamma", GAMMA_LABELS)
    lines += group("fit", "fit", FIT_LABELS)
    lines.append(
        row(
            "  of the fit's own, the partner's half of its upload and trsm",
            "",
            a["partner"],
            "",
            b["partner"],
        )
    )
    lines.append(
        row("The three-centre derivative kernels", *a["kernels"], *b["kernels"])
    )
    lines.append(
        row(
            "rest: pass, no scope (κ, the densities' gemms)", 1, a["rest"], 1, b["rest"]
        )
    )
    lines.append(
        f"| **The pass** | {a['count']} | **{a['total']:.3f}** | {b['count']} "
        f"| **{b['total']:.3f}** | **{after(a['total'], b['total']):.3f}** |"
    )
    lines.append("")

    def piece(key: str, name: str) -> float:
        got = [next((s for n, _, s in sp[key] if n == name), 0.0) for sp in splits]
        return after(*got)

    kernels = after(a["kernels"][1], b["kernels"][1])
    transform = piece("fit", "transform")
    partner = after(a["partner"], b["partner"])
    keep = kernels + transform + partner
    average = after(a["average"], b["average"])
    lines.append(
        f"A shared pass could at most keep {keep:.3f} s of the step: the "
        f"kernels' generation after the step's first sub-pass, {kernels:.3f} s "
        "(their contraction with each further Γ counted as free), and the "
        "pieces whose input is the same for every adjoint: the partner's "
        f"transform, {transform:.3f} s, and the partner's half of the fit's "
        f"upload and trsm, {partner:.3f} s. Of the Γ build, the Fock's "
        "F̄^A and F̄ (γ̄ and Γ̄'s, `fock › average fock`) share their input too: "
        f"{average:.3f} s after the first sub-pass, which would raise the bound "
        f"to {keep + average:.3f} s. "
        "The RDMs past γ̄ and Γ̄, the J/K, the store, the Coulomb vectors, "
        "Γ's gemms and the fit's product and download are each adjoint's own."
    )
    lines.append("")
    return lines, {
        "pass_rest": [a["rest"], b["rest"]],
        "pass": [a["total"], b["total"]],
    }


def acceptance(checks: dict) -> list[str]:
    lines = []
    for k in (0, 1):
        gap = checks["gaps"][k]
        verdict = "pass" if gap <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- run {k}: the named rows sum to the steps' runs within {gap:.3f} s "
            f"(the rest rows), against {SUM_BAR_S} s: {verdict}"
        )
    for k in (0, 1):
        gap = abs(checks["pass_rest"][k])
        verdict = "pass" if gap <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- run {k}: the derivative pass's three rows sum to its "
            f"{checks['pass'][k]:.3f} s within {gap:.3f} s (its rest row), "
            f"against {SUM_BAR_S} s: {verdict}"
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


# ---------------------------------------------------------------- walks.md

# The class walks backwards (#4857): the scope `ledger.py table` reads as one
# row, and the RDM adjoints' synced rows beside it in E[W] backwards.
WALKS = BW + ("qd walk backwards",)
BESIDE = (
    ("`trans_rdm3_adjoint`'s fold of the held pairs", BW + ("hand-off",)),
    ("`rdm3_adjoint`", BW + ("builders backwards", "own rdms backwards")),
)
# The seven classes `ket backwards` scopes one each (#4951), pc_adjoint's
# names, in `Class::ALL`'s order less Sijrs.
CLASSES = ("sr", "si", "sijr", "srsi", "srs", "sij", "sir")
# What each scope's own time is, by its name.
OWN = {
    "ket backwards": "ket backwards' own: the framing beside its classes",
    **{f"{c} backwards": f"{c} backwards' own: its reverse" for c in CLASSES},
    "sijrs backwards": "sijrs backwards' own: Sijrs' reverse",
    "slab": "the slab's own",
    "block fetch": "the fetch less its gather: upload and waits",
    "gather": "the gather, a host loop",
    "bars drain": "the drain less its scatter: download and waits",
    "scatter": "the scatter onto Λ's host rows, a host loop",
    "hand-off": "the pairs' bars copied aside",
    "bars flush": "the flush's own",
}
TILE_MIB = (256, 512)  # adjoint::TILE_BYTES, and the cap #4648's key can set


def walk_rows(node_: dict, path: tuple[str, ...] = ()) -> list[dict]:
    """Every scope under `node_`, a parent before its children: its path,
    calls, own seconds (its total less its children's) and own waits."""
    out = []
    for child in node_.get("scopes", []):
        here = path + (child["name"],)
        kids = child.get("scopes", [])
        out.append(
            {
                "path": here,
                "calls": child["count"],
                "own": (child["total"] - sum(k["total"] for k in kids)) * NS,
                "total": child["total"] * NS,
                "waits": (child["blocked"] - sum(k["blocked"] for k in kids)) * NS,
            }
        )
        out.extend(walk_rows(child, here))
    return out


def counts_of(run: Path, log: Path) -> dict:
    """The walks' frame from a run's log and orbitals: aux, core, act, virt."""
    text = log.read_text()
    aux = int(re.search(r"(\d+) aux functions", text).group(1))
    core = int(re.search(r"over a core of (\d+)", text).group(1))
    act = int(re.search(r"CAS\((\d+),", text).group(1))
    with (run / "casscf_orbitals.npy").open("rb") as f:
        f.read(8)
        header = f.read(int.from_bytes(f.read(2), "little")).decode()
    nmo = int(re.search(r"'shape': \(\d+, (\d+)\)", header).group(1))
    return {"aux": aux, "core": core, "act": act, "virt": nmo - core - act}


def slot_columns(c: dict, mib: int) -> int:
    """`integrals::streamed_scratch`'s slot in B_cv's columns (aux each)."""
    nc, nv = c["core"], c["virt"]
    rows = max(1, min(nc * nv, (mib << 20) // 8 // (2 * c["aux"])))
    return min(nc * nv, max(rows, max(nc, nv)))


def walks_table(name: str, runs: list[Path], logs: list[Path]) -> tuple[list, dict]:
    timings = [load(r) for r in runs]
    steps = [{s["name"]: s for s in t["steps"]}["nevpt2_response"] for t in timings]
    roots = [node(st, WALKS) for st in steps]
    if any(r is None for r in roots):
        sys.exit(f"{name}: a run has no {' > '.join(WALKS)} scope")
    per = [{row["path"]: row for row in walk_rows(r)} for r in roots]
    paths = list(per[0]) + [p for p in per[1] if p not in per[0]]
    none = {"calls": 0, "own": 0.0, "total": 0.0, "waits": 0.0}

    def seed_cells(a: float, b: float) -> list[str]:
        # One seed is run 1's; the second's increment run 0 less run 1; a
        # third seed (#4845's one walk) projected at that increment again.
        return [f"{b:.3f}", f"{a - b:+.3f}", f"{b + 2 * (a - b):.3f}"]

    lines = [f"### {name}", ""]
    lines.append(
        "| Row (own time) | Run 0 calls | Run 0 s | Run 0 waits s | Run 1 calls "
        "| Run 1 s | One seed s | Second seed s | Three seeds s (projected) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    rows = []
    for p in paths:
        a, b = per[0].get(p, none), per[1].get(p, none)
        label = " › ".join(p[:-1] + (OWN.get(p[-1], p[-1]),))
        rows.append((p, label, a, b))
    walls = [r["total"] * NS for r in roots]
    rest = [w - sum(row[2 + j]["own"] for row in rows) for j, w in enumerate(walls)]
    for _, label, a, b in rows:
        lines.append(
            f"| {label} | {a['calls']} | {a['own']:.3f} | {a['waits']:.3f} "
            f"| {b['calls']} | {b['own']:.3f} | "
            + " | ".join(seed_cells(a["own"], b["own"]))
            + " |"
        )
    lines.append(
        f"| rest: qd walk backwards, no scope | 1 | {rest[0]:.3f} | | 1 "
        f"| {rest[1]:.3f} | " + " | ".join(seed_cells(*rest)) + " |"
    )
    lines.append(
        f"| **The class walks backwards** | 1 | **{walls[0]:.3f}** | | 1 "
        f"| **{walls[1]:.3f}** | " + " | ".join(seed_cells(*walls)) + " |"
    )
    lines.append("")
    lines.append(
        "Beside it in `E[W] backwards`, outside the walks' scope and its sum, "
        "#4851's synced RDM rows:"
    )
    lines.append("")
    lines.append(
        "| Row | Run 0 calls | Run 0 s | Run 1 calls | Run 1 s "
        "| One seed s | Second seed s | Three seeds s (projected) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for label, path in BESIDE:
        got = [node(st, path) for st in steps]
        cs = [g["count"] if g else 0 for g in got]
        ss = [g["total"] * NS if g else 0.0 for g in got]
        lines.append(
            f"| {label} | {cs[0]} | {ss[0]:.3f} | {cs[1]} | {ss[1]:.3f} | "
            + " | ".join(seed_cells(*ss))
            + " |"
        )
    lines.append("")

    # The levers, each an upper bound on the seconds it can remove.
    def summed(last: str, key: str, j: int) -> float:
        return sum(row[2 + j][key] for row in rows if row[0][-1] == last)

    def calls(last: str, j: int) -> int:
        return sum(row[2 + j]["calls"] for row in rows if row[0][-1] == last)

    gather = [summed("gather", "own", j) for j in (0, 1)]
    drain = [summed("bars drain", "total", j) for j in (0, 1)]
    fetch_rest = [summed("block fetch", "own", j) for j in (0, 1)]
    fetch = [summed("block fetch", "total", j) for j in (0, 1)]
    device = [
        sum(summed(f"{c} backwards", "own", j) for c in CLASSES + ("sijrs",))
        for j in (0, 1)
    ]
    side = [min(drain[j] + fetch_rest[j], device[j]) for j in (0, 1)]
    c = counts_of(runs[0], logs[0])
    cols = {mib: slot_columns(c, mib) for mib in TILE_MIB}
    whole = c["core"] * c["virt"]
    ratio = cols[TILE_MIB[0]] / cols[TILE_MIB[1]]
    tile = [(fetch[j] + drain[j]) * (1 - ratio) for j in (0, 1)]
    lines.append(
        "What each open lever can reach, read off the rows, an upper bound in "
        "seconds (the three overlap, so they do not add):"
    )
    lines.append("")
    lines.append(
        "| Lever | What it can remove | Run 0 s | Run 1 s "
        "| One seed s | Second seed s | Three seeds s (projected) |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    lines.append(
        "| #4457, the fetch gather-free (`upload_2d`) | every gather "
        f"| {gather[0]:.3f} | {gather[1]:.3f} | "
        + " | ".join(seed_cells(*gather))
        + " |"
    )
    lines.append(
        "| #4661, fetch and drain on a side stream | every drain (its scatter "
        "and waits) and every fetch less its gather, at most the classes' own "
        f"time it can hide behind | {side[0]:.3f} | {side[1]:.3f} | "
        + " | ".join(seed_cells(*side))
        + " |"
    )
    lines.append(
        f"| #4648, `tile_mib` {TILE_MIB[1]} for {TILE_MIB[0]} | every fetch and "
        f"drain, at calls in proportion to 1 / columns a slot "
        f"(1 − {ratio:.2f}) | {tile[0]:.3f} | {tile[1]:.3f} | "
        + " | ".join(seed_cells(*tile))
        + " |"
    )
    lines.append("")
    lines.append(
        f"#4648's counts: the frame is {c['aux']} aux, {c['core']} core, "
        f"{c['act']} active and {c['virt']} virtual orbitals, so B_cv is "
        f"{whole} columns of {c['aux']} aux. A slot holds "
        + ", ".join(
            f"{cols[m]} columns at {m} MiB"
            + (" (B_cv whole)" if cols[m] == whole else "")
            for m in TILE_MIB
        )
        + f", and at k seeds the source's runs and each seed's bar slot are a "
        f"k-th of that: run 0 (k = 2) {cols[TILE_MIB[0]] // 2} columns a fetch "
        f"at {TILE_MIB[0]} MiB, run 1 (k = 1) {cols[TILE_MIB[0]]}. The walks "
        f"made {calls('block fetch', 0)} and {calls('block fetch', 1)} fetches "
        f"and {calls('bars drain', 0)} and {calls('bars drain', 1)} drains. "
        "The bound counts a fetch's and a drain's whole time as per call; "
        "#4457's H100 measurement saw the counts fall 3.7× (5773 → 1573) "
        "from 256 to 512 MiB, more than the columns' 2×, so a cap's real "
        "saving can pass this row's."
    )
    lines.append("")
    lead = sorted(rows, key=lambda r: r[3]["own"] + 2 * (r[2]["own"] - r[3]["own"]))
    lead = lead[::-1][:3]
    levers = {
        "gather": "#4457 (the gather) and #4648 (fewer fetches)",
        "scatter": "#4661 (the drain on a side stream) and #4648 (fewer drains)",
        "bars drain": "#4661 and #4648",
        "block fetch": "#4661 (hidden on a side stream) and #4648",
    }
    lines.append("The three rows that lead, at three seeds projected:")
    lines.append("")
    for p, label, a, b in lead:
        three = b["own"] + 2 * (a["own"] - b["own"])
        lever = levers.get(p[-1])
        lines.append(
            f"- {label}: {three:.3f} s. "
            + (f"Lever: {lever}." if lever else "No open lever.")
        )
    lines.append("")
    # `ket backwards`' total against its seven class scopes', its own and
    # its hand-off's (#4951's acceptance).
    ket = [per[j].get(("ket backwards",), none) for j in (0, 1)]
    kids = [
        [
            row
            for path, row in per[j].items()
            if len(path) == 2 and path[0] == "ket backwards"
        ]
        for j in (0, 1)
    ]
    classes = [
        sum(
            r["total"]
            for r in kids[j]
            if r["path"][1].removesuffix(" backwards") in CLASSES
        )
        for j in (0, 1)
    ]
    parts = [ket[j]["own"] + sum(r["total"] for r in kids[j]) for j in (0, 1)]
    checks = {
        "rest": rest,
        "walls": walls,
        "ket": [(ket[j]["total"], classes[j], ket[j]["own"], parts[j]) for j in (0, 1)],
        "energies": [qd_energies(r) for r in runs],
    }
    return lines, checks


def walks_acceptance(checks: dict, reference: list[list[float]] | None) -> list[str]:
    lines = []
    for j in (0, 1):
        r = checks["rest"][j]
        verdict = "pass" if abs(r) <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- run {j}: the named rows sum to the walks' {checks['walls'][j]:.3f} s "
            f"within {abs(r):.3f} s (the rest row), against {SUM_BAR_S} s: {verdict}"
        )
    for j in (0, 1):
        total, classes, own, parts = checks["ket"][j]
        verdict = "pass" if abs(total - parts) <= SUM_BAR_S else "FAIL"
        lines.append(
            f"- run {j}: `ket backwards`' {total:.3f} s is its seven classes' "
            f"{classes:.3f} s, its own {own:.3f} s and its hand-off's, within "
            f"{abs(total - parts):.3f} s against {SUM_BAR_S} s: {verdict}"
        )
    if reference is None:
        return lines
    for j in (0, 1):
        got, want = checks["energies"][j], reference[j]
        de = max(abs(x - y) for x, y in zip(got, want, strict=True))
        verdict = "pass" if de <= ENERGY_BAR else "FAIL"
        lines.append(
            f"- run {j}: QD energies {got} against redundancy.md's {want}: "
            f"max |ΔE| {de:.2e} hartree against {ENERGY_BAR:.0e}: {verdict}"
        )
    return lines


def redundancy_energies() -> list[list[float]]:
    """Decapentaene's two runs' QD energies, as redundancy.md quotes them."""
    text = (HERE / "redundancy.md").read_text()
    m = re.search(r"QD energies (\[[^\]]*\]) and (\[[^\]]*\])", text)
    if m is None:
        sys.exit("redundancy.md quotes no QD energies")
    return [json.loads(m.group(1)), json.loads(m.group(2))]


def cmd_walks(args: argparse.Namespace) -> None:
    body, checks = walks_table(
        "Decapentaene π CAS(10,10), SA(2), cc-pVDZ / cc-pVDZ-JKFIT",
        [RUNS / "step_0", RUNS / "step_1"],
        [RUNS / "step_0.log", RUNS / "step_1.log"],
    )
    acc = walks_acceptance(checks, redundancy_energies())
    lrsb = RUNS / "lrsb"
    lacc: list[str] = []
    if all((lrsb / f"step_{k}" / "timing.json").exists() for k in (0, 1)):
        lbody, lchecks = walks_table(
            "L-RSB SA(2)-CAS(12,12), cc-pVDZ / cc-pVDZ-JKFIT (not gated)",
            [lrsb / "step_0", lrsb / "step_1"],
            [lrsb / "step_0.log", lrsb / "step_1.log"],
        )
        lacc = walks_acceptance(lchecks, None)
    else:
        lbody = ["### L-RSB", "", "Skipped: no `--lrsb <dir>` run in `runs/lrsb/`."]
    text = [WALKS_HEADER, "", *body, "Acceptance (`ledger.py walks`' check):", ""]
    text += [*acc, "", *lbody]
    if lacc:
        text += ["L-RSB's same sum, not gated:", "", *lacc]
    (HERE / "walks.md").write_text("\n".join(text) + "\n")
    print("\n".join(acc + lacc))
    if any("FAIL" in line for line in acc):
        sys.exit(1)


WALKS_HEADER = """# The class walks backwards, fixed against a seed

Written by `ledger.py walks` from `runs/`'s two runs of the step (`README.md`
says how they were run): the inside of `redundancy.md`'s row "The class walks
backwards", `nevpt2_response › lagrangian › E[W] backwards › qd walk
backwards`. One row a scope under it, at its own time (its total less its
children's), the scope's path written down to it; "rest:" is the walks'
time no scope under it covers. Run 0 walks two seeds at once (the state's
and the coupling's, `qd_adjoint_seeds`), run 1 one, over the same two kets.
So one seed is run 1's seconds, the second seed's increment is run 0's less
run 1's, and the three-seed walk #4845's one run would make is projected at
that increment again: projected, not measured. Waits are the host's time
blocked in a sync inside the row, its own. The walks' fetch, slab and drain
scopes are `trace` scopes; a run records every level, so the runs'
`log_level = "debug"` keeps them.

Inside `ket backwards` each of the seven classes' `reverse` calls is a scope
of its own (#4951), `sr backwards` to `sir backwards`, so a ket's walk splits
by class. A class's own row is every second inside its scope its fetch,
slab and drain scopes do not cover: its kernels and their host waits.
`ket backwards`' own row is the walk's framing beside its classes, the pair
bars' zero and the bras' weights; the pairs' hand-off is a row of its own."""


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
    walks = sub.add_parser("walks", help="write walks.md from runs/")
    walks.set_defaults(func=cmd_walks)
    tree = sub.add_parser("tree", help="print a run's scope tree")
    tree.add_argument("run")
    tree.set_defaults(func=cmd_tree)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
