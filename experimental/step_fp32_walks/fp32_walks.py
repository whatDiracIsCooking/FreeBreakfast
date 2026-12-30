#!/usr/bin/env python3
"""The class walks backwards' gemms in fp32, on seeded blocks (#7700):
`README.md` is the page, and its tables are written by `table`.

    fp32_walks.py shapes --meters DIR
    fp32_walks.py run --card C --binary B walks|products
    fp32_walks.py share --binary FBF --starts DIR
    fp32_walks.py table

`shapes` reads the walks' logged gemms of #7161's one-gemm steps (`DIR` holds
`<system>/cuda-meter-new/`) into `fp32_walks.json`. `run` runs `seeded.rs`'s
example a system a hold of the card's lock (never wrap it); its logs land in
`../step_redundancy/runs/fp32_walks/`. `share` runs decapentaene's step twice
on the RTX 3080, the walks' products once and twice over, from the `previous`
and `earlier` in `DIR`. `table` exits 1 where a check failed. Standard library
only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "step_efficiency"), str(HERE.parent)]
import efficiency as eff  # noqa: E402

ws, ledger = eff.ws, eff.ledger
RUNS = ws.RUNS / "fp32_walks"
PAGE, RECORD = HERE / "README.md", HERE / "fp32_walks.json"
AUX = {"decapentaene": 976, "lrsb-cas10": 2578, "lrsb": 2578}
NAMES = {
    "decapentaene": "Decapentaene, CAS(10,10)",
    "lrsb-cas10": "The L-RSB geometry, CAS(10,10)",
    "lrsb": "Full L-RSB, CAS(12,12)",
}
# Full L-RSB's products, by `seeded.rs`'s widths and slot: (n, k) of X̄.
FULL = {
    "srsi": [(24 * 87, 431 * 12), (31 * 12, 5 * 431)],
    "srs": [(216 * 12, 431 * 12)],
    "sijr": [(24 * 87, 87 * 12)],
    "sijrs": [(5 * 431, 5 * 431)],
    "sir": [(24 * 87, 144), (216 * 12, 87 * 12)],
}
SMALL = 1e-4  # a shape under this share of the walks' flops is not timed


def cmd_shapes(args) -> None:
    whole = load()
    for system in ("decapentaene", "lrsb-cas10"):
        run = Path(args.meters) / system / "cuda-meter-new"
        calls: dict = defaultdict(int)
        seconds: dict = defaultdict(float)
        for key, what, (m, n, k, _), made, _ in eff.Meter(run / "meter.tsv").ops:
            name = next((x for x in key if x[:-10] in WALKS), None)
            if name and what == "gemm" and m == AUX[system]:
                calls[name[:-10], n, k] += made

        def visit(node: dict, seconds: dict = seconds) -> None:
            if node["name"][:-10] in WALKS and node["name"].endswith(" backwards"):
                seconds[node["name"][:-10]] += node["total"] * ws.NS
                return
            for child in node.get("scopes", []):
                visit(child)

        steps = ledger.load(run / "out")["steps"]
        for s in steps:
            visit(s)
        whole.setdefault("steps", {})[system] = {
            "calls": [[*key, made] for key, made in sorted(calls.items())],
            "seconds": {w: seconds[w] for w in WALKS},
            "execute": eff.Step(run, 0.0).execute,
        }
        flops = sum(2 * n * k * made for (_, n, k), made in calls.items())
        big = sorted(
            {
                (n, k)
                for (_, n, k), made in calls.items()
                if 2 * n * k * made > SMALL * flops
            }
        )
        write_shapes(system, big)
    write_shapes(
        "lrsb",
        sorted({s for v in FULL.values() for a, b in v for s in ((a, b), (b, a))}),
    )
    RECORD.write_text(json.dumps(whole, indent=1) + "\n")


WALKS = ("sr", "si", "sij", "sir", "srs", "srsi", "sijr", "sijrs")


def write_shapes(system: str, shapes: list) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{system}.shapes").write_text("".join(f"{n} {k}\n" for n, k in shapes))


def load() -> dict:
    return json.loads(RECORD.read_text()) if RECORD.exists() else {}


def cmd_run(args) -> None:
    for system, aux in AUX.items():
        what = ["walks", system]
        if args.what == "products":
            what = ["products", str(aux), str(RUNS / f"{system}.shapes")]
        log = RUNS / f"{args.what}-{args.card}-{system}.log"
        load = os.getloadavg()[0]
        with log.open("w") as out:
            command = ["timeout", "1200", str(Path(args.binary).resolve()), *what]
            code = ws.locked_call(args.card, command, stdout=out).returncode
            out.write(f"# exit {code}, load average at the start {load:.1f}\n")
        print(f"{log}: exit {code}", flush=True)


def cmd_share(args) -> None:
    source = Path(args.starts).resolve()
    text = (source / "step.toml").read_text()
    text = re.sub(r"(?m)^input = .*$", f'input = "{source}/previous"', text)
    text = re.sub(
        r"(?m)^earlier_input = .*$", f'earlier_input = "{source}/earlier"', text
    )
    text = re.sub(r"(?m)^xyz = .*$", f'xyz = "{ledger.HERE}/moved.xyz"', text)
    for scale in ("1", "2"):
        out = RUNS / f"share-{scale}"
        config = RUNS / f"share-{scale}.toml"
        config.write_text(re.sub(r"(?m)^output = .*$", f'output = "{out}"', text))
        os.environ["FB_ONE_GEMM"], os.environ["FB_WALKS_SCALE"] = "1", scale
        ws.run_config(
            "cuda", Path(args.binary).resolve(), config, config.with_suffix(".log")
        )


# ------------------------------------------------------------- the tables


def lines_of(kind: str, what: str, card: str, system: str) -> list[list[str]]:
    log = RUNS / f"{what}-{card}-{system}.log"
    if not log.exists():
        return []
    return [
        r[1:] for x in log.read_text().splitlines() if (r := x.split("\t"))[0] == kind
    ]


def norm(x: list[float]) -> float:
    return sum(v * v for v in x) ** 0.5


def share() -> dict:
    """The walks' part of decapentaene's answers: twice their products less
    once, its norm over the answer's, a root a row and the coupling."""
    answers = [
        {
            x: ledger.read_npy(RUNS / f"share-{s}" / f"{x}.npy")
            for x in ("gradient", "nac")
        }
        for s in (1, 2)
    ]
    g, g2 = (list(a["gradient"]) for a in answers)
    d, d2 = (list(a["nac"]) for a in answers)
    if sum(x * y for x, y in zip(d, d2, strict=True)) < 0:
        d2 = [-x for x in d2]
    half = len(g) // 2
    out = {}
    for name, a, b in (
        ("root 0", g[:half], g2[:half]),
        ("root 1", g[half:], g2[half:]),
        ("coupling", d, d2),
    ):
        part = [y - x for x, y in zip(a, b, strict=True)]
        out[name] = {
            "norm": norm(a),
            "walks": norm(part),
            "largest": max(map(abs, a)),
            "walks_largest": max(map(abs, part)),
        }
    return out


def collect() -> dict:
    whole = load()
    for card in ws.CARDS:
        for system in AUX:
            for kind, what in (
                ("walk", "walks"),
                ("product", "products"),
                ("bits", "walks"),
            ):
                if got := lines_of(kind, what, card, system):
                    rows = whole.setdefault(kind, {}).setdefault(card, {})
                    rows[system] = [[number(x) for x in r] for r in got]
    if (RUNS / "share-2" / "gradient.npy").exists():
        whole["share"] = share()
    RECORD.write_text(json.dumps(whole) + "\n")
    return whole


def number(x: str) -> float | int | str:
    for kind in (int, float):
        try:
            return kind(x)
        except ValueError:
            pass
    return x


def walk_table(whole: dict, system: str) -> list[str]:
    lines = [
        "| Walk | Batch | k | 3080: fp64, ms | fp32, ms | × | Largest Δ / largest "
        "| ‖Δ‖ / ‖bar‖ | Δ / bound | gfx1200: fp64, ms | fp32, ms | × | ‖Δ‖ / ‖bar‖ "
        "| Δ / bound | fp32 scratch, MiB |",
        "|---|" + "---:|" * 14,
    ]
    cards = [whole["walk"].get(c, {}).get(system, []) for c in ("cuda", "hip")]
    other = {r[0]: r for r in cards[1]}
    for r in cards[0]:
        name, width, k, _, a, b, top, rms, bound, mib, _ = r
        row = f"| {name} | {width} | {k} | {a * 1e3:.2f} | {b * 1e3:.2f} | {a / b:.1f} "
        row += f"| {top:.1e} | {rms:.1e} | {bound:.1e} "
        if h := other.get(name):
            row += f"| {h[4] * 1e3:.2f} | {h[5] * 1e3:.2f} | {h[4] / h[5]:.1f} "
            row += f"| {h[7]:.1e} | {h[8]:.1e} "
        else:
            row += "| | | | | "
        lines.append(row + f"| {mib} |")
    return lines


def timed(whole: dict, card: str, system: str) -> dict:
    """(n, k) to its pieces' seconds a call, the mean of the two products'."""
    at = defaultdict(list)
    for n, k, _, *t in whole["product"].get(card, {}).get(system, []):
        at[n, k].append(t)
    return {s: [sum(x) / len(x) for x in zip(*t, strict=True)] for s, t in at.items()}


def product_table(whole: dict, system: str, shapes: list) -> list[str]:
    q = AUX[system]
    lines = [
        "| n, k | 3080: `Dgemm` | `Sgemm` | fp32 with its casts | × "
        "| casts and add, of it | gfx1200: `Dgemm` | `Sgemm` "
        "| fp32 with its casts | × |",
        "|---|" + "---:|" * 9,
    ]
    for n, k in shapes:
        row = f"| {n}, {k} "
        for card in ("cuda", "hip"):
            t = timed(whole, card, system).get((n, k))
            if not t:
                row += "| " * (5 if card == "cuda" else 4)
                continue
            rate = [2 * q * n * k / x / 1e9 for x in t[:3]]
            row += (
                f"| {rate[0]:.0f} | {rate[2]:.0f} | {rate[1]:.0f} | {t[0] / t[1]:.1f} "
            )
            if card == "cuda":
                row += f"| {100 * sum(t[3:]) / (sum(t[3:]) + t[2]):.0f} % "
        lines.append(row + "|")
    return lines


def step_table(whole: dict, system: str) -> list[str]:
    step, q = whole["steps"][system], AUX[system]
    lines = [
        "| Walk backwards | In the step, s | Gemms | Gflop | 3080: fp64, s | fp32, s "
        "| × | Saved, s | gfx1200: fp64, s | fp32, s | Saved, s |",
        "|---|" + "---:|" * 10,
    ]
    total: list = [0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for w in WALKS:
        row = [step["seconds"][w], 0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for name, n, k, made in step["calls"]:
            if name != w:
                continue
            row[1] += made
            row[2] += 2e-9 * q * n * k * made
            for at, card in ((3, "cuda"), (5, "hip")):
                if t := timed(whole, card, system).get((n, k)):
                    row[at] += t[0] * made
                    row[at + 1] += t[1] * made
        total = [a + b for a, b in zip(total, row, strict=True)]
        lines.append(step_line(f"{w} backwards", row))
    lines.append(step_line("**all eight**", total))
    saved = total[3] - total[4]
    lines += [
        "",
        f"The step is {step['execute']:.1f} s with #7161's one gemm, so {saved:.1f} s "
        f"is {100 * saved / step['execute']:.1f} % of it, and the walks go from "
        f"{total[0]:.1f} s to {total[0] - saved:.1f} s, "
        f"{total[0] / (total[0] - saved):.2f}×.",
    ]
    return lines


def step_line(name: str, r: list) -> str:
    times = f"{r[3] / r[4]:.1f}" if r[4] else ""
    return (
        f"| {name} | {r[0]:.2f} | {r[1]} | {r[2]:.0f} | {r[3]:.2f} | {r[4]:.2f} "
        f"| {times} | {r[3] - r[4]:.2f} | {r[5]:.2f} | {r[6]:.2f} "
        f"| {r[5] - r[6]:.2f} |"
    )


def share_table(whole: dict) -> list[str]:
    worst = {
        c: max(r[7] for r in whole["walk"][c]["decapentaene"])
        for c in ("cuda", "hip")
        if c in whole["walk"]
    }
    lines = [
        "| Answer | Norm | The walks' part | Share | Its error, 3080 "
        "| Its error, gfx1200 |",
        "|---|" + "---:|" * 5,
    ]
    for name, r in whole["share"].items():
        errors = [
            f"{worst[c] * r['walks']:.1e}" if c in worst else ""
            for c in ("cuda", "hip")
        ]
        lines.append(
            f"| {name} | {r['norm']:.4f} | {r['walks']:.4f} "
            f"| {r['walks'] / r['norm']:.3f} "
            f"| {errors[0]} | {errors[1]} |"
        )
    return lines


def cmd_table(_) -> None:
    whole = collect()
    bad = [
        f"{card} {system} {r[0]}"
        for card, systems in whole["walk"].items()
        for system, rows in systems.items()
        for r in rows
        if r[8] > 1 or r[10] != "same"
    ]
    for system in AUX:
        ws.put(
            PAGE,
            f"walks {system}",
            [f"### {NAMES[system]}", "", *walk_table(whole, system)],
        )
    step = whole["steps"]["lrsb-cas10"]
    flops: dict = defaultdict(float)
    for _, n, k, made in step["calls"]:
        flops[n, k] += n * k * made
    top = sorted(flops, key=flops.get, reverse=True)[:12]
    ws.put(PAGE, "products lrsb-cas10", product_table(whole, "lrsb-cas10", sorted(top)))
    full = sorted({s for v in FULL.values() for a, b in v for s in ((a, b), (b, a))})
    ws.put(PAGE, "products lrsb", product_table(whole, "lrsb", full))
    for system in ("lrsb-cas10", "decapentaene"):
        ws.put(
            PAGE,
            f"step {system}",
            [f"### {NAMES[system]}", "", *step_table(whole, system)],
        )
    if "share" in whole:
        ws.put(PAGE, "share", share_table(whole))
    if bad:
        sys.exit(f"FAIL: {bad}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("shapes")
    q.add_argument("--meters", required=True)
    q.set_defaults(func=cmd_shapes)
    q = sub.add_parser("run")
    q.add_argument("--card", default="cuda", choices=list(ws.CARDS))
    q.add_argument("--binary", required=True)
    q.add_argument("what", choices=("walks", "products"))
    q.set_defaults(func=cmd_run)
    q = sub.add_parser("share")
    q.add_argument("--binary", required=True)
    q.add_argument("--starts", required=True)
    q.set_defaults(func=cmd_share)
    sub.add_parser("table").set_defaults(func=cmd_table)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
