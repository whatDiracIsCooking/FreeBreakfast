"""The PC-QD-NEVPT2 energy over fewer virtual orbitals (#7702, #7703).
`README.md` says what it found.

    virtuals.py run --system S [--cuts a,b] [--lrsb DIR] [--timeout S]
    virtuals.py read --system S              the runs into virtuals.json
    virtuals.py page                         write tables.md from it

A system is ../step_redundancy's (`workstation.py`). `run` makes its
converged CASSCF at x0 once, then energies alone from it, every one a load of
the same reference: `base`, the unpatched binary's, and one a cut and a share
of SHARES by `virtuals.patch`'s binary (PATCHED below). The natural cut loads
`natural.py`'s orbitals instead, which wants `converged` and is run between. A run
is one hold of the card's lock, taken here: never wrap `run` in
`with_gpu_card`. Runs are under runs/<system>/. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step_redundancy"))
import ledger  # noqa: E402
import workstation as ws  # noqa: E402

RUNS = HERE / "runs"
RECORD, PAGE = HERE / "virtuals.json", HERE / "tables.md"
CARD = "hip"
ws.RUNS = RUNS
BINARY = ws.binary_of(CARD)
PATCHED = BINARY.with_name("fbf-virtuals")
SYSTEMS = ("psb3", "decapentaene", "lrsb-cas10")
SHARES = (0, 5, 10, 20, 30, 40)  # per cent of the virtuals left out
# A cut: its column's name, the run whose reference it loads, the `[nevpt2]`
# keys that leave k out, and the bar on its k = 0 against `base`, hartree.
CUTS = {
    "canonical": ("Canonical", "converged", {}, 1e-12),
    "natural": ("Natural", "rotated", {"natural_virtuals": True}, 1e-8),
}
MOVES = 1e-12  # hartree: a class that moves less is one no cut reaches
GAP_BAR = 1.0  # meV
MEV = 27211.386245988


# ---------------------------------------------------------------- the runs


def virtuals(converged: Path) -> int:
    record = json.loads((converged / "casscf.json").read_text())
    (_, n_mo), _ = ws.read_fortran(converged / "casscf_orbitals.npy")
    return n_mo - record["n_core"] - record["ncas"]


def left_out(whole: int, share: int) -> int:
    return round(whole * share / 100)


def energy(system: str, lrsb: str | None, into: Path) -> tuple[dict, dict]:
    """The converged run's config, and an energy's that loads it: the carried
    step's `[nevpt2]` at x0, with no gradient and no coupling."""
    made = dict(ws.configs(system, lrsb, into, None, CARD))
    converged, step = made["converged"], made["step"]
    config = json.loads(json.dumps(converged))
    config["input"] = str(into / "converged")
    for key in ("start", "write"):
        config["casscf"].pop(key, None)
    config["casscf"]["load"] = True
    config["nevpt2"] = dict(step["nevpt2"])
    return converged, config


def one(binary: Path, config: dict, into: Path, name: str, timeout: int) -> None:
    if (into / name / "timing.json").exists():
        print(f"{into / name} is there already: not run again")
        return
    config["output"] = str(into / name)
    path, log = into / f"{name}.toml", into / f"{name}.log"
    path.write_text(ledger.toml_text(config, f"# {name}: written by virtuals.py"))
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
    converged, config = energy(args.system, args.lrsb, into)
    one(BINARY, converged, into, "converged", args.timeout)
    whole = virtuals(into / "converged")
    if "natural" in args.cuts and not (into / "rotated" / "natural.json").exists():
        sys.exit(f"natural.py --system {args.system} makes {into / 'rotated'} first")
    one(BINARY, config, into, "base", args.timeout)
    for cut in args.cuts.split(","):
        for share in SHARES:
            more = json.loads(json.dumps(config))
            _, start, keys, _ = CUTS[cut]
            more["input"] = str(into / start)
            more["nevpt2"] |= {"cut_virtuals": left_out(whole, share)} | keys
            one(PATCHED, more, into, f"{cut}-{share}", args.timeout)


# ---------------------------------------------------------------- reading


EDGE = re.compile(
    r"last kept Some\(([-\d.e]+)\) Eh, the first dropped Some\(([-\d.e]+)\)"
)


def found(scope: dict, name: str) -> list[dict]:
    """The scopes `name` under `scope`, none inside another."""
    out = []
    for c in scope.get("scopes", []):
        out += [c] if c["name"] == name else found(c, name)
    return out


def edge_of(into: Path, name: str, k: int, natural: dict) -> list[float] | None:
    """The last kept and the first dropped virtual: their energies, or a
    natural cut's occupations."""
    if k and name.startswith("natural"):
        at = len(natural["occupations"]) - k
        return natural["occupations"][at - 1 : at + 1]
    edge = EDGE.search((into / f"{name}.log").read_text())
    return [float(x) for x in edge.groups()] if edge else None


def read_run(into: Path, name: str, natural: dict) -> dict:
    record = json.loads((into / name / "nevpt2.json").read_text())
    timing = ledger.load(into / name)
    meta = json.loads((into / f"{name}.meta.json").read_text())
    step = next(s for s in timing["steps"] if s["name"] == "nevpt2")
    keys = tomllib.loads((into / f"{name}.toml").read_text())["nevpt2"]
    budget = (into / name / "budget.txt").read_text()
    k = keys.get("cut_virtuals", 0)

    def seconds(scope: str) -> float:
        return round(sum(c["total"] for c in found(step, scope)) * ledger.NS, 4)

    return {
        "card": meta["card"],
        "commit": meta["commit"],
        "seconds": round(meta["seconds"], 2),
        "load": meta["load_start"],
        "k": k,
        "edge": edge_of(into, name, k, natural),
        "energies": record["quasi_degenerate"]["energies"],
        "coupling": record["quasi_degenerate"]["effective_hamiltonian"][0][1],
        "classes": [
            {c["name"]: c["energy"] for c in root["classes"]}
            for root in record["roots"]
        ],
        "correlation": [root["correlation_energy"] for root in record["roots"]],
        "step_s": round(step["run"] * ledger.NS, 4),
        "scopes": {
            s: [sum(c["count"] for c in found(step, s)), seconds(s)]
            for s in ("mo blocks", "couplings", "transition rdms", "slab", "solve")
        },
        "planned": ws.TOTAL.search(budget).group(1),
    }


def cmd_read(args) -> None:
    into = RUNS / args.system
    names = [
        name
        for name in ("base", *(f"{c}-{s}" for c in CUTS for s in SHARES))
        if (into / name / "timing.json").exists()
    ]
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    whole = virtuals(into / "converged")
    natural = json.loads((into / "rotated" / "natural.json").read_text())
    runs = {n: read_run(into, n, natural) for n in names}
    record[args.system] = {"virtuals": whole, "density": natural} | runs
    parts = (
        f" {json.dumps(k)}: {{\n"
        + ",\n".join(f"  {json.dumps(n)}: {json.dumps(v)}" for n, v in part.items())
        + "\n }"
        for k, part in record.items()
    )
    RECORD.write_text("{\n" + ",\n".join(parts) + "\n}\n")
    print("\n".join(checks(args.system, record[args.system])))


# ---------------------------------------------------------------- the page


def rows_of(got: dict) -> list[tuple[str, int, dict, dict]]:
    """Each cut's runs: its name, share, the run and the run at k = 0."""
    return [
        (name, share, got[f"{cut}-{share}"], got[f"{cut}-0"])
        for cut, (name, *_) in CUTS.items()
        for share in SHARES
        if f"{cut}-{share}" in got
    ]


def walks(run: dict) -> float:
    """The walks forward: the couplings less the RDMs made inside them."""
    return run["scopes"]["couplings"][1] - run["scopes"]["transition rdms"][1]


def differences(run: dict, ref: dict) -> list[float]:
    """Every energy of `run` less `ref`'s: the QD states' and the classes'."""
    out = [a - b for a, b in zip(run["energies"], ref["energies"], strict=True)]
    for a, b in zip(run["classes"], ref["classes"], strict=True):
        out += [a[name] - b[name] for name in a]
    return out


def checks(system: str, got: dict) -> list[str]:
    lines = []
    bars = {name: bar for name, _, _, bar in CUTS.values()}
    for name, share, run, zero in rows_of(got):
        if share == 0:
            n = len(run["energies"])
            d = [abs(x) for x in differences(run, got["base"])]
            verdict = "pass" if max(d[:n]) <= bars[name] else "FAIL"
            lines.append(
                f"- {ws.SYSTEMS[system]}, {name.lower()}, k = 0 against the unpatched "
                f"run: the QD energies {max(d[:n]):.1e} hartree against "
                f"{bars[name]:.0e}, the classes {max(d[n:]):.1e}: {verdict}"
            )
            continue
        still = [
            abs(a[c] - b[c])
            for a, b in zip(run["classes"], zero["classes"], strict=True)
            for c in ("Sij", "Si")
        ]
        up = all(
            a[c] - b[c] > -MOVES
            for a, b in zip(run["classes"], zero["classes"], strict=True)
            for c in a
        )
        lines.append(
            f"- {ws.SYSTEMS[system]}, {name.lower()}, {share} %: Si and Sij, which "
            f"have no external index, move {max(still):.1e} hartree; no class "
            f"gains energy: {'pass' if up else 'FAIL'}"
        )
    return lines


def table(head: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def side_by_side(record: dict) -> list[str]:
    """Each system and share: what every cut does to the gap 0-1 and to E0."""
    names = [name for name, *_ in CUTS.values()]
    head = ["System, share", "k"] + [f"{n}: Δgap, meV" for n in names]
    head += [f"{n}: ΔE0, mhartree" for n in names]
    rows = []
    for system in SYSTEMS:
        for share in SHARES[1:]:
            gap, first = [], []
            for run, zero in (
                (r, z) for _, s, r, z in rows_of(record[system]) if s == share
            ):
                e, e0 = run["energies"], zero["energies"]
                gap.append(f"{MEV * (e[1] - e[0] - e0[1] + e0[0]):+.2f}")
                first.append(f"{1000 * (e[0] - e0[0]):+.2f}")
            rows.append([f"{ws.SYSTEMS[system]}, {share} %", run["k"], *gap, *first])
    return table(head, rows)


def density_rows(record: dict) -> list[str]:
    head = ["System", "C^T S C less 1", "F less the run's energies"]
    head += ["1-RDM less the run's", "Energy less the run's, hartree"]
    head += ["Lowest virtual over highest occupied, hartree"]
    head += ["Trace of D", "Host, s", "Host's peak, GiB"]
    rows = []
    for system in SYSTEMS:
        d = record[system]["density"]
        keys = ("orthonormality", "fock", "rdm", "energy")
        row = [ws.SYSTEMS[system], *(f"{d[k]:.1e}" for k in keys)]
        row += [f"{d['gap']:.3f}", f"{sum(d['occupations']):.3f}"]
        rows.append([*row, d["seconds"], d["peak_gib"]])
    return table(head, rows)


def energy_rows(got: dict) -> list[str]:
    n = len(got["base"]["energies"])
    head = ["Cut", "Share", "k", "Last kept, first dropped"]
    head += [f"E{s}, hartree" for s in range(n)] + [
        f"ΔE{s}, mhartree" for s in range(n)
    ]
    gaps = [(0, s) for s in range(1, n)]
    head += [f"Gap {a}–{b}, hartree" for a, b in gaps]
    head += [f"Δgap {a}–{b}, meV" for a, b in gaps]
    head += ["H_eff's element 0, 1, mhartree"]
    rows = []
    for name, share, run, zero in rows_of(got):
        e, e0 = run["energies"], zero["energies"]
        style = ".1e" if name == "Natural" else ".3f"
        edge = ", ".join(f"{x:{style}}" for x in run["edge"] or [])
        rows.append(
            [name, f"{share} %", run["k"], edge]
            + [f"{x:.8f}" for x in e]
            + [f"{1000 * (x - y):+.3f}" for x, y in zip(e, e0, strict=True)]
            + [f"{e[b] - e[a]:.7f}" for a, b in gaps]
            + [f"{MEV * (e[b] - e[a] - e0[b] + e0[a]):+.3f}" for a, b in gaps]
            + [f"{1000 * run['coupling']:.4f}"]
        )
    return table(head, rows)


def class_rows(got: dict, root: int) -> list[str]:
    runs = rows_of(got)
    names = list(got["base"]["classes"][root])
    moving = [
        c
        for c in names
        if any(
            abs(r["classes"][root][c] - z["classes"][root][c]) > MOVES
            for *_, r, z in runs
        )
    ]
    head = ["Cut", "Share", *(f"{c}" for c in moving), "Correlation"]
    rows = []
    for name, share, run, zero in runs:
        row = [name, f"{share} %"]
        for c in moving:
            e, e0 = run["classes"][root][c], zero["classes"][root][c]
            row.append(f"{e:.6f}" if share == 0 else f"{1000 * (e - e0):+.3f}")
        e, e0 = run["correlation"][root], zero["correlation"][root]
        row.append(f"{e:.6f}" if share == 0 else f"{1000 * (e - e0):+.3f}")
        rows.append(row)
    return table(head, rows)


def cost_rows(got: dict) -> list[str]:
    head = ["Run", "k", "The walks forward, s", "of k = 0", "Slabs, calls, s"]
    head += ["Solves, calls, s", "MO blocks, s", "The step, s", "The run, s"]
    head += ["Plan's peak", "Load"]
    runs = [("Unpatched", got["base"], got["base"])]
    runs += [(f"{name}, {share} %", r, z) for name, share, r, z in rows_of(got)]
    rows = []
    for label, run, zero in runs:
        s = run["scopes"]
        rows.append(
            [label, run["k"], f"{walks(run):.2f}"]
            + [f"{100 * walks(run) / walks(zero):.0f} %"]
            + [f"{s[k][0]}, {s[k][1]:.2f}" for k in ("slab", "solve")]
            + [f"{s['mo blocks'][1]:.2f}", f"{run['step_s']:.2f}"]
            + [f"{run['seconds']:.1f}", run["planned"], f"{run['load']:.1f}"]
        )
    return table(head, rows)


def cmd_page(_args) -> None:
    record = json.loads(RECORD.read_text())
    some = next(iter(record.values()))["base"]
    lines = ["# The tables", "", "Written by `virtuals.py page` from `virtuals.json`;"]
    lines += ["[`README.md`](README.md) reads them. Every run is one card's: the"]
    lines += [
        f"{some['card']}, HIP, at {some['commit']}, a cut's with `virtuals.patch`"
    ]
    lines += ["on it. A difference is against the same cut's run at k = 0. A"]
    lines += ["canonical cut's edge is in hartree, a natural one's in electrons.", ""]
    lines += ["## Both cuts at equal k", "", *side_by_side(record), ""]
    lines += ["## The density's checks", "", *density_rows(record), ""]
    lines += ["## Checks", ""]
    shown = [s for s in SYSTEMS if s in record]
    for system in shown:
        lines += checks(system, record[system])
    for system in shown:
        got = record[system]
        lines += ["", f"## {ws.SYSTEMS[system]}: {got['virtuals']} virtuals", ""]
        lines += [*energy_rows(got), ""]
        lines += ["The walks and the run:", "", *cost_rows(got)]
        for root in range(len(got["base"]["classes"])):
            lines += ["", f"Root {root}'s classes that move: hartree at k = 0, then"]
            lines += ["the change in mhartree:", "", *class_rows(got, root)]
    PAGE.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "read"):
        q = sub.add_parser(name)
        q.add_argument("--system", choices=SYSTEMS, required=True)
        if name == "run":
            q.add_argument("--cuts", default=",".join(CUTS))
            q.add_argument("--lrsb")
            q.add_argument("--timeout", type=int, default=600)
    sub.add_parser("page")
    args = p.parse_args()
    globals()[f"cmd_{args.command}"](args)


if __name__ == "__main__":
    main()
