"""The PC-QD-NEVPT2 energy over natural auxiliary functions (#7706).
`energy.md` says what it found.

    energy.py run --system S [--sets jkfit,accd-4] [--accd FILE]
                  [--lrsb DIR] [--timeout S]
    energy.py read --system S                the runs into energy.json
    energy.py page                           write energy_tables.md from it

A system is ../step_redundancy's (`workstation.py`). Its CASSCF at x0 is
converged once a fitting set, runs/<system>/<set>-converged, and every energy
over the set loads it. `<set>-base` is the unpatched binary's, and `<set>-<t>`
naf.patch's (PATCHED below) at a threshold of THRESHOLDS, 0 keeping every
function. `--accd` is ../step_aux's acCD set at 1e-4. A run is one hold of
the card's lock, taken here: never wrap `run` in `with_gpu_card`. Standard
library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step_redundancy"))
import ledger  # noqa: E402
import workstation as ws  # noqa: E402

RUNS = HERE / "runs"
RECORD, PAGE = HERE / "energy.json", HERE / "energy_tables.md"
CARD = "hip"
ws.RUNS = RUNS
BINARY = ws.binary_of(CARD)
PATCHED = BINARY.with_name("fbf-naf")
SYSTEMS = ("psb3", "decapentaene", "lrsb-cas10")
SETS = {"jkfit": "JKFIT", "accd-4": "acCD 1e-4"}
THRESHOLDS = ("0", "1e-5", "1e-4", "1e-3", "1e-2")
SAME = 1e-10  # hartree, the acceptance bar with every function kept
GAP_BAR, STATE_BAR = 1.0, 0.1  # meV, mhartree
MEV = 27211.386245988
SCOPES = ("mo blocks", "naf", "naf w", "naf eigensolve", "naf project")
SCOPES += ("couplings", "transition rdms", "slab", "block fetch", "solve")
KEPT = re.compile(
    r"functions: (\d+) of (\d+) kept at \S+ Eh, the discarded weight (\S+) of (\S+) Eh"
)


# ---------------------------------------------------------------- the runs


def energy(system: str, lrsb: str | None, into: Path, aux: str, file) -> tuple:
    """The converged run's config over the set `aux`, and an energy's that
    loads it: the carried step's `[nevpt2]` at x0, with no gradient and no
    coupling."""
    made = dict(ws.configs(system, lrsb, into, None, CARD))
    converged = made["converged"]
    if aux != "jkfit":
        converged["eri"]["aux_basis"] = str(Path(file).resolve())
    config = json.loads(json.dumps(converged))
    config["input"] = str(into / f"{aux}-converged")
    for key in ("start", "write"):
        config["casscf"].pop(key, None)
    config["casscf"]["load"] = True
    config["nevpt2"] = dict(made["step"]["nevpt2"])
    return converged, config


def one(binary: Path, config: dict, into: Path, name: str, timeout: int) -> None:
    if (into / name / "timing.json").exists():
        print(f"{into / name} is there already: not run again")
        return
    config["output"] = str(into / name)
    path, log = into / f"{name}.toml", into / f"{name}.log"
    path.write_text(ledger.toml_text(config, f"# {name}: written by energy.py"))
    # Inside the lock: a wedged card (#477) ends the run, not the queue.
    me = ["timeout", "-k", "30", str(timeout), sys.executable]
    me += [str(HERE.parent / "step_redundancy" / "ledger.py"), "exec"]
    me += [ws.head(), CARD, str(binary), str(path), str(log)]
    code = ws.locked_call(CARD, me).returncode
    if code != 0:
        sys.exit(f"{path} failed ({code}); see {log}")
    meta = json.loads(log.with_suffix(".meta.json").read_text())
    print(f"{into.name} {name}: {meta['seconds']:.1f} s", flush=True)


def cmd_run(args) -> None:
    into = RUNS / args.system
    for aux in args.sets.split(","):
        converged, config = energy(args.system, args.lrsb, into, aux, args.accd)
        one(BINARY, converged, into, f"{aux}-converged", args.timeout)
        one(BINARY, config, into, f"{aux}-base", args.timeout)
        for t in THRESHOLDS:
            more = json.loads(json.dumps(config))
            more["nevpt2"]["naf_threshold"] = float(t)
            one(PATCHED, more, into, f"{aux}-{t}", args.timeout)


# ---------------------------------------------------------------- reading


def found(scope: dict, name: str) -> list[dict]:
    """The scopes `name` under `scope`, none inside another."""
    out = []
    for c in scope.get("scopes", []):
        out += [c] if c["name"] == name else found(c, name)
    return out


def read_run(into: Path, name: str) -> dict:
    record = json.loads((into / name / "nevpt2.json").read_text())
    timing = ledger.load(into / name)
    meta = json.loads((into / f"{name}.meta.json").read_text())
    step = next(s for s in timing["steps"] if s["name"] == "nevpt2")
    budget = (into / name / "budget.txt").read_text()
    kept = KEPT.search((into / f"{name}.log").read_text())
    scopes = {}
    for s in SCOPES:
        at = found(step, s)
        seconds = sum(c["total"] for c in at) * ledger.NS
        scopes[s] = [sum(c["count"] for c in at), round(seconds, 4)]
    return {
        "card": meta["card"],
        "commit": meta["commit"],
        "seconds": round(meta["seconds"], 2),
        "load": meta["load_start"],
        "kept": [int(x) for x in kept.groups()[:2]] if kept else None,
        "weight": [float(x) for x in kept.groups()[2:]] if kept else None,
        "energies": record["quasi_degenerate"]["energies"],
        "coupling": record["quasi_degenerate"]["effective_hamiltonian"][0][1],
        "classes": [
            {c["name"]: c["energy"] for c in root["classes"]}
            for root in record["roots"]
        ],
        "step_s": round(step["run"] * ledger.NS, 4),
        "scopes": scopes,
        "planned": ws.TOTAL.search(budget).group(1),
    }


def cmd_read(args) -> None:
    into = RUNS / args.system
    names = [f"{a}-{t}" for a in SETS for t in ("base", *THRESHOLDS)]
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    record[args.system] = {
        n: read_run(into, n) for n in names if (into / n / "timing.json").exists()
    }
    parts = (
        f" {json.dumps(k)}: {{\n"
        + ",\n".join(f"  {json.dumps(n)}: {json.dumps(v)}" for n, v in part.items())
        + "\n }"
        for k, part in record.items()
    )
    RECORD.write_text("{\n" + ",\n".join(parts) + "\n}\n")
    print("\n".join(checks(args.system, record[args.system])))


# ---------------------------------------------------------------- the page


def walks(run: dict) -> float:
    """The walks forward: the couplings less the RDMs made inside them."""
    return run["scopes"]["couplings"][1] - run["scopes"]["transition rdms"][1]


def moved(run: dict, ref: dict) -> tuple[list[float], list[float]]:
    """`run` less `ref`: each QD state, mhartree, and each gap to state 0,
    meV."""
    d = [a - b for a, b in zip(run["energies"], ref["energies"], strict=True)]
    return [1000 * x for x in d], [MEV * (x - d[0]) for x in d[1:]]


def class_moves(run: dict, ref: dict) -> list[dict]:
    """Each root's classes, `run` less `ref`, hartree."""
    pairs = zip(run["classes"], ref["classes"], strict=True)
    return [{c: a[c] - b[c] for c in a} for a, b in pairs]


def checks(system: str, got: dict) -> list[str]:
    lines = []
    for aux, title in SETS.items():
        if f"{aux}-0" not in got:
            continue
        run, base = got[f"{aux}-0"], got[f"{aux}-base"]
        states = max(abs(x) for x in moved(run, base)[0]) / 1000
        classes = max(abs(x) for r in class_moves(run, base) for x in r.values())
        lines.append(
            f"- {ws.SYSTEMS[system]}, {title}, {run['kept'][0]} of {run['kept'][1]} "
            f"functions kept, against the unpatched run: the QD energies "
            f"{states:.1e} hartree against {SAME:.0e}, the classes {classes:.1e}: "
            f"{'pass' if states <= SAME else 'FAIL'}"
        )
    return lines


def table(head: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def rows_of(got: dict) -> list[tuple[str, str, dict, dict]]:
    """Each run: its set, its threshold, itself and its set's unpatched one."""
    return [
        (SETS[aux], t, got[f"{aux}-{t}"], got[f"{aux}-base"])
        for aux in SETS
        for t in ("base", *THRESHOLDS)
        if f"{aux}-{t}" in got
    ]


def share(run: dict) -> str:
    kept = run["kept"]
    return f"{kept[0]} ({kept[0] / kept[1]:.1%})" if kept else "unpatched"


def energy_rows(got: dict) -> list[str]:
    n = len(got["jkfit-base"]["energies"])
    head = ["Set", "Threshold", "Kept", "Discarded weight, hartree"]
    head += [f"ΔE{s}, mhartree" for s in range(n)]
    head += [f"Δgap 0–{s}, meV" for s in range(1, n)]
    head += ["H_eff's element 0, 1, mhartree"]
    rows = []
    for title, t, run, base in rows_of(got):
        if t == "base":
            row = [title, "", share(run), ""]
            row += [f"{x:.8f} hartree" for x in run["energies"]]
            e = run["energies"]
            row += [f"{MEV * (x - e[0]):.3f}" for x in e[1:]]
        else:
            states, gaps = moved(run, base)
            row = [title, t, share(run), f"{abs(run['weight'][0]):.1e}"]
            row += [f"{x:+.4f}" for x in states] + [f"{x:+.4f}" for x in gaps]
        rows.append([*row, f"{1000 * run['coupling']:.4f}"])
    return table(head, rows)


def cost_rows(got: dict) -> list[str]:
    head = ["Set", "Threshold", "Kept", "The walks forward, s", "of the unpatched"]
    head += ["Slabs, calls, s", "Block fetches, calls, s", "Solves, calls, s"]
    head += ["W, s", "Eigensolve, s", "Project, s", "Walks and projection, s"]
    head += ["The step, s", "The run, s", "Plan's peak", "Load"]
    rows = []
    for title, t, run, base in rows_of(got):
        s = run["scopes"]
        rows.append(
            [title, "" if t == "base" else t, share(run), f"{walks(run):.2f}"]
            + [f"{100 * walks(run) / walks(base):.0f} %"]
            + [f"{s[k][0]}, {s[k][1]:.2f}" for k in ("slab", "block fetch", "solve")]
            + [f"{s[k][1]:.3f}" for k in ("naf w", "naf eigensolve", "naf project")]
            + [f"{walks(run) + s['naf'][1]:.2f}", f"{run['step_s']:.2f}"]
            + [f"{run['seconds']:.1f}", run["planned"], f"{run['load']:.1f}"]
        )
    return table(head, rows)


def class_rows(got: dict, root: int) -> list[str]:
    names = list(got["jkfit-base"]["classes"][root])
    rows = []
    for title, t, run, base in rows_of(got):
        if t == "base":
            e = run["classes"][root]
            rows.append([title, "", *(f"{e[c]:.6f}" for c in names)])
        elif t != "0":
            d = class_moves(run, base)[root]
            rows.append([title, t, *(f"{1000 * d[c]:+.4f}" for c in names)])
    return table(["Set", "Threshold", *names], rows)


def cmd_page(_args) -> None:
    record = json.loads(RECORD.read_text())
    shown = [s for s in SYSTEMS if s in record]
    some = record[shown[0]]["jkfit-base"]
    lines = ["# The energy's tables", ""]
    lines += ["Written by `energy.py page` from `energy.json`;"]
    lines += ["[`energy.md`](energy.md) reads them. Every run is one card's: the"]
    lines += [
        f"{some['card']}, HIP, at {some['commit']}, a threshold's with `naf.patch`"
    ]
    lines += [
        "on it. A difference is against the same set's unpatched run.",
        "",
        "## Checks",
        "",
    ]
    for system in shown:
        lines += checks(system, record[system])
    for system in shown:
        got = record[system]
        lines += ["", f"## {ws.SYSTEMS[system]}", "", *energy_rows(got), ""]
        lines += ["The walks and the projection:", "", *cost_rows(got)]
        for root in range(len(got["jkfit-base"]["classes"])):
            lines += ["", f"Root {root}'s classes: hartree in the unpatched run, then"]
            lines += ["the change in mhartree:", "", *class_rows(got, root)]
    PAGE.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "read"):
        q = sub.add_parser(name)
        q.add_argument("--system", choices=SYSTEMS, required=True)
        if name == "run":
            q.add_argument("--sets", default=",".join(SETS))
            q.add_argument("--accd")
            q.add_argument("--lrsb")
            q.add_argument("--timeout", type=int, default=600)
    sub.add_parser("page")
    args = p.parse_args()
    if args.command == "run" and args.sets != "jkfit" and not args.accd:
        p.error("the acCD set needs --accd")
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
