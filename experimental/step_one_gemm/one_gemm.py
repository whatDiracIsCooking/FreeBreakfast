#!/usr/bin/env python3
"""The carried step with the walks backwards' shared-factor batches as
batches (`old`) and as one gemm (`new`), one binary, `FB_ONE_GEMM` its switch
(#7161). `README.md` is the page; its step tables are written by `table`.

    one_gemm.py run --system S [--card C] --binary B --form old|new [--mode M]
    one_gemm.py table --system S [--card C]

`run` is `../step_efficiency/efficiency.py`'s: one `step` from the harness's
`previous` and `earlier` under the card's lock (never wrap it), here into
`runs/one_gemm/<system>/<card>-<mode>-<form>/`. `table` exits 1 where an answer
moves past the issue's bars. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "step_efficiency"), str(HERE.parent)]
import efficiency as eff  # noqa: E402

ws, ledger = eff.ws, eff.ledger
RUNS = ws.RUNS / "one_gemm"
PAGE, RECORD = HERE / "README.md", HERE / "one_gemm.json"
BAR = 1e-8  # the issue's, hartree/bohr and relative
WALKS = ("sr", "si", "sij", "sir", "srs", "srsi", "sijr", "sijrs")


def cmd_run(args) -> None:
    os.environ["FB_ONE_GEMM"] = str(int(args.form == "new"))
    eff.RUNS, args.tag = RUNS, args.form
    eff.cmd_run(args)


def walks(run: Path) -> dict[str, dict]:
    """Each class's walk backwards, everything inside its scope: seconds,
    syncs, the device layer's calls, and the aux-wide gemms among them, as
    a batch and as one."""
    out: dict = {f"{w} backwards": defaultdict(float) for w in WALKS}

    def visit(node: dict) -> None:
        if node["name"] in out:
            at = out[node["name"]]
            at["s"] += node["total"] * ws.NS
            at["syncs"] += node["syncs"]
        else:
            for k in node.get("scopes", []):
                visit(k)

    for s in ledger.load(run / "out")["steps"]:
        visit(s)
    aux = {"decapentaene": 976, "lrsb-cas10": 2578}[run.parent.name]
    for key, what, (m, n, k, _), calls, flops in eff.Meter(run / "meter.tsv").ops:
        name = next((x for x in key if x in out), None)
        if name is None or what in eff.BYTES or what == "syevd_lwork":
            continue
        at = out[name]
        at["calls"] += calls
        if m == aux and what in ("gemm", "gemm_batched"):
            at[what] += calls
            if what == "gemm_batched":
                at["computed"] += saved(run, m, n, k, flops)
    return out


def saved(run: Path, m: int, n: int, k: int, flops: int) -> float:
    """#7114's computed saving of a batch: its flops over the two rates it
    timed at the nearest shape."""
    card = run.name.split("-")[0]
    shapes = json.loads((HERE.parent / "step_efficiency/efficiency.json").read_text())
    many, one, _ = eff.probe(shapes["shapes"][card], "gemm_batched", m, n, k)
    return flops * ws.NS * (1 / many - 1 / max(many, one))


def answers(run: Path) -> tuple[list[float], list[float]]:
    return tuple(ledger.read_npy(run / "out" / f"{x}.npy") for x in ("gradient", "nac"))


def record(system: str, card: str) -> dict:
    old, new = (RUNS / system / f"{card}-meter-{f}" for f in ("old", "new"))
    a, b = walks(old), walks(new)
    (g, d), (g1, d1) = answers(old), answers(new)
    sign = 1.0 if sum(x * y for x, y in zip(d, d1, strict=True)) >= 0 else -1.0
    top = max(map(abs, d))
    runs = {}
    for form, run in (("old", old), ("new", new)):
        meta = json.loads((run / "meta.json").read_text())
        peak = ws.TOTAL.search((run / "out" / "budget.txt").read_text())
        step = eff.Step(run, 0.0)
        runs[form] = {
            "execute": step.execute,
            "calls": sum(v["calls_made"] for v in step.own.values()),
            "syncs": sum(v["syncs"] for v in step.own.values()),
            "peak": peak.group(1),
            "sampled_mib": step.sampler["memory_mib"],
            "load": [meta["load_start"], meta["load_end"]],
            "counts": eff.counts_line(step),
        }
    return {
        "runs": runs,
        "walks": {w: [dict(a[w]), dict(b[w])] for w in a},
        "gradient": max(abs(x - y) for x, y in zip(g, g1, strict=True)),
        "coupling": max(abs(x - sign * y) for x, y in zip(d, d1, strict=True)) / top,
    }


def cmd_table(args) -> None:
    got = record(args.system, args.card)
    whole = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    whole.setdefault(args.system, {})[args.card] = got
    RECORD.write_text(json.dumps(eff.rounded(whole), indent=1) + "\n")
    old, new = got["runs"]["old"], got["runs"]["new"]
    lines = [
        f"### {ws.SYSTEMS[args.system]}, {ws.CARDS[args.card]}",
        "",
        "| Walk backwards | Batches, old | left, new | Calls, old | new "
        "| Old, s | New, s | Saved, s | Computed, s |",
        "|---|" + "---:|" * 8,
    ]
    total: dict = defaultdict(float)
    for w, (a, b) in got["walks"].items():
        row = [a.get("gemm_batched", 0), b.get("gemm_batched", 0)]
        row += [a["calls"], b["calls"], a["s"], b["s"], a["s"] - b["s"]]
        row.append(a.get("computed", 0.0))
        for k, x in enumerate(row):
            total[k] += x
        lines.append(line(w, row))
    lines.append(line("**all eight**", [total[k] for k in range(8)]))
    lines.append(
        f"| **the step** | | | {old['calls']} | {new['calls']} | {old['execute']:.2f} "
        f"| {new['execute']:.2f} | {old['execute'] - new['execute']:.2f} | |"
    )
    ok = got["gradient"] <= BAR and got["coupling"] <= BAR
    lines += [
        "",
        f"- The plan's peak: {old['peak']} old, {new['peak']} new. The card's sampled "
        f"peak: {old['sampled_mib']} and {new['sampled_mib']} MiB.",
        f"- Syncs: {old['syncs']} and {new['syncs']}.",
        "- Load average, start and end: "
        f"{old['load'][0]:.1f}, {old['load'][1]:.1f} old; "
        f"{new['load'][0]:.1f}, {new['load'][1]:.1f} new.",
        f"- The gradients' largest difference {got['gradient']:.1e} hartree/bohr, the "
        f"coupling's {got['coupling']:.1e} of its largest component, each against "
        f"{BAR:.0e}: {'pass' if ok else 'FAIL'}",
        f"- Old. {old['counts']}",
        f"- New. {new['counts']}",
    ]
    if PAGE.exists():
        ws.put(PAGE, f"{args.system} {args.card}", lines)
    print("\n".join(lines))
    if not ok:
        sys.exit(1)


def line(name: str, row: list) -> str:
    counts = " | ".join(f"{x:.0f}" for x in row[:4])
    return f"| {name} | {counts} | " + " | ".join(f"{x:.2f}" for x in row[4:]) + " |"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(required=True)
    for name, f in (("run", cmd_run), ("table", cmd_table)):
        q = sub.add_parser(name)
        q.set_defaults(func=f)
        q.add_argument(
            "--system", required=True, choices=["decapentaene", "lrsb-cas10"]
        )
        q.add_argument("--card", default="cuda", choices=list(ws.CARDS))
        if name == "run":
            q.add_argument("--binary", required=True)
            q.add_argument("--form", required=True, choices=("old", "new"))
            q.add_argument("--mode", default="meter", choices=("meter", "trace"))
            q.add_argument("--source", choices=list(ws.CARDS))
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
