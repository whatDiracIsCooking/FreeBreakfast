#!/usr/bin/env python3
"""The carried step with the class walks backwards' products as the crate's
batches (`batched`), as one fp64 gemm (`one`, #7161's) and in fp32 (`fp32`),
one binary, `FB_ONE_GEMM` and `FB_FP32_WALKS` its switches (#7701).
`README.md` is the page; its step blocks are written by `table`.

    fp32_step.py run --system S --form F --binary B [--name step|cold] [--lrsb DIR]
    fp32_step.py bits --crate C --binary B
    fp32_step.py table

`run` makes one `step` or `cold` of the harness's own config on the RTX 3080,
the meter on, under the card's lock (never wrap it), from the `converged`,
`previous` and `earlier` in `../step_redundancy/runs/<system>/`, into
`../step_redundancy/runs/fp32_step/<system>/<name>-<form>/`; `unpatched` is a
binary without the patches, whose second run is the harness's own `step`.
`bits` runs `seeded.rs`'s example built without its feature from the crate
(`C`) and from the patched tree (`B`), no switch set, a system a hold.
`table` exits 1 where the switched-off binary moves an answer past 1e-12 or a
bit of a seeded walk's bars, or another form an answer past the port's 1e-6.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import fp32_walks as seeded  # noqa: E402

eff, ws, ledger = seeded.eff, seeded.ws, seeded.ledger
RUNS = ws.RUNS / "fp32_step"
PAGE, RECORD = HERE / "README.md", HERE / "fp32_step.json"
# `unpatched` is a binary without the patches, its answers alone read.
FORMS = {
    "unpatched": ("0", "0"),
    "batched": ("0", "0"),
    "one": ("1", "0"),
    "fp32": ("0", "1"),
}
OFF, PORT = 1e-12, 1e-6  # the issue's bars, hartree/bohr and relative
CARD = "cuda"
BITS = (*seeded.AUX, "psb3", "psb3-slots")  # `seeded.rs`'s systems


def cmd_run(args) -> None:
    home = ws.run_dir(args.system)
    config = dict(ws.configs(args.system, args.lrsb, home))[args.name]
    into = RUNS / args.system / f"{args.name}-{args.form}"
    if (into / "meta.json").exists():
        sys.exit(f"{into} is there already")
    into.mkdir(parents=True, exist_ok=True)
    config["output"] = str(into / "out")
    path = into / "config.toml"
    path.write_text(ledger.toml_text(config, "# written by fp32_step.py"))
    os.environ["FB_ONE_GEMM"], os.environ["FB_FP32_WALKS"] = FORMS[args.form]
    sample = [sys.executable, str(Path(eff.__file__).parent / "sample.py")]
    binary = str(Path(args.binary).resolve())
    done = ws.locked_call(CARD, [*sample, CARD, "meter", str(into), binary, str(path)])
    if done.returncode:
        sys.exit(f"{into} failed ({done.returncode}); see {into}/run.log")


def cmd_bits(args) -> None:
    for switch in ("FB_ONE_GEMM", "FB_FP32_WALKS", "FB_WALKS_SCALE", "FB_METER"):
        os.environ.pop(switch, None)
    RUNS.mkdir(parents=True, exist_ok=True)
    for system in BITS:
        for side, binary in (("crate", args.crate), ("patched", args.binary)):
            log = RUNS / f"bits-{side}-{system}.log"
            command = ["timeout", "1200", str(Path(binary).resolve()), "walks", system]
            with log.open("w") as out:
                code = ws.locked_call(CARD, command, stdout=out).returncode
            print(f"{log}: exit {code}", flush=True)


def bits(side: str, system: str) -> dict:
    """A walk's hash of its five bars' bits, by its name."""
    log = RUNS / f"bits-{side}-{system}.log"
    rows = [x.split("\t") for x in log.read_text().splitlines()]
    return {r[1]: r[2] for r in rows if r[0] == "bits"}


def answers(out: Path, against: Path) -> dict:
    """How far `out`'s gradients and coupling are from `against`'s: a root's
    largest component and norm, hartree/bohr, and the coupling's largest over
    its largest and its norm over its norm. The states' phases are free."""
    g, g1 = (list(ledger.read_npy(x / "gradient.npy")) for x in (against, out))
    d, d1 = (list(ledger.read_npy(x / "nac.npy")) for x in (against, out))
    if sum(x * y for x, y in zip(d, d1, strict=True)) < 0:
        d1 = [-x for x in d1]
    half, got = len(g) // 2, {}
    for name, a, b in (
        ("root 0", g[:half], g1[:half]),
        ("root 1", g[half:], g1[half:]),
        ("coupling", d, d1),
    ):
        off = [y - x for x, y in zip(a, b, strict=True)]
        top, whole = 1.0, 1.0
        if name == "coupling":
            top, whole = max(map(abs, a)), seeded.norm(a)
        got[name] = [max(map(abs, off)) / top, seeded.norm(off) / whole]
    return got


def read(system: str, run: Path) -> dict:
    """One run's rows: its walks' seconds, calls and syncs by class, and the
    step's seconds, counts, plan and claims."""
    walk = {w: defaultdict(float) for w in seeded.WALKS}

    def visit(node: dict) -> None:
        if (w := node["name"].removesuffix(" backwards")) in walk:
            walk[w]["s"] += node["total"] * ws.NS
            walk[w]["syncs"] += node["syncs"]
        else:
            for k in node.get("scopes", []):
                visit(k)

    step = eff.Step(run, 0.0)
    for s in step.timing["steps"]:
        visit(s)
    shapes: dict = defaultdict(int)
    for key, what, (m, n, k, _), calls, _ in step.meter.ops:
        w = next((x[:-10] for x in key if x[:-10] in walk), None)
        if w is None or what in eff.BYTES or what == "syevd_lwork":
            continue
        walk[w]["calls"] += calls
        # A walk's own products are `n_aux` rows high; the slabs' are not.
        if what == "gemm" and m == seeded.AUX.get(system):
            shapes[w, n, k] += calls
    budget = (run / "out" / "budget.txt").read_text()
    region = next(x for x in budget.splitlines() if "scratch device 0:" in x)
    return {
        "walks": {w: dict(v) for w, v in walk.items()},
        "shapes": [[*k, v] for k, v in sorted(shapes.items())],
        "execute": step.execute,
        "calls": sum(v["calls_made"] for v in step.own.values()),
        "syncs": sum(v["syncs"] for v in step.own.values()),
        "peak": ws.TOTAL.search(budget).group(1),
        "scratch": region.split("packed ")[1].split(",")[0],
        "claims": [
            [name, int(got), int(most)]
            for name, _, got, most, _, _ in ws.CLAIM.findall(budget)
        ],
        "sampled_mib": step.sampler["memory_mib"],
        "counts": eff.counts_line(step),
    }


def collect() -> tuple[dict, dict]:
    whole = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    hashes = whole.pop("bits", {})
    for system in BITS:
        if (RUNS / f"bits-patched-{system}.log").exists():
            hashes[system] = {x: bits(x, system) for x in ("crate", "patched")}
    for run in sorted(RUNS.glob("*/*/meta.json")):
        system, (name, form) = run.parent.parent.name, run.parent.name.split("-")
        if form == "unpatched":
            continue
        whole.setdefault(system, {})
        whole[system][name] = whole[system].get(name, {})
        whole[system][name][form] = read(system, run.parent)
    for system, names in whole.items():
        for name, forms in names.items():
            at = RUNS / system
            pairs = {
                "unpatched twice": (
                    at / f"{name}-unpatched/out",
                    ws.run_dir(system) / name,
                ),
                "switch off against unpatched": (
                    at / f"{name}-batched/out",
                    at / f"{name}-unpatched/out",
                ),
                "one gemm against batches": (
                    at / f"{name}-one/out",
                    at / f"{name}-batched/out",
                ),
                "fp32 against one gemm": (
                    at / f"{name}-fp32/out",
                    at / f"{name}-one/out",
                ),
            }
            forms["answers"] = {}
            for what, (a, b) in pairs.items():
                if (a / "nac.npy").exists() and (b / "nac.npy").exists():
                    forms["answers"][what] = answers(a, b)
    record = eff.rounded(whole) | {"bits": hashes}
    RECORD.write_text(json.dumps(record, indent=1) + "\n")
    return whole, hashes


def computed(system: str, shapes: list) -> dict | None:
    """#7700's saving a class: a call's seconds there, fp64 less fp32, times
    the calls of this run's one-gemm form at the shape."""
    times = seeded.timed(seeded.load(), CARD, system)
    if not times:
        return None
    out: dict = defaultdict(float)
    for w, n, k, calls in shapes:
        if t := times.get((n, k)):
            out[w] += calls * (t[0] - t[1])
    return out


def step_block(system: str, name: str, forms: dict) -> list[str]:
    have = [f for f in FORMS if f in forms]
    one, new = forms["one"], forms["fp32"]
    saved = computed(system, one["shapes"])
    head = [f"{x}, {f}" for x in ("Calls", "s") for f in have]
    lines = [
        f"### {ws.SYSTEMS[system]}, `{name}`",
        "",
        "| Walk backwards | " + " | ".join(head) + " | one − fp32, s | Computed, s |",
        "|---|" + "---:|" * (len(head) + 2),
    ]

    def row(label: str, calls: list, s: list, last: float | None) -> str:
        cells = [f"{x:.0f}" for x in calls] + [f"{x:.2f}" for x in s]
        cells += [f"{s[-2] - s[-1]:.2f}", "" if last is None else f"{last:.2f}"]
        return f"| {label} | " + " | ".join(cells) + " |"

    total = [[0.0] * len(have), [0.0] * len(have)]
    for w in seeded.WALKS:
        at = [[forms[f]["walks"][w].get(x, 0.0) for f in have] for x in ("calls", "s")]
        total = [
            [a + b for a, b in zip(x, y, strict=True)]
            for x, y in zip(total, at, strict=True)
        ]
        lines.append(row(f"{w} backwards", *at, saved and saved[w]))
    lines.append(row("**all eight**", *total, saved and sum(saved.values())))
    whole = [[forms[f][x] for f in have] for x in ("calls", "execute")]
    lines += [row("**the step**", *whole, None), ""]
    for what, key in (
        ("The plan's peak", "peak"),
        ("Its scratch region", "scratch"),
        ("The card's sampled peak, MiB", "sampled_mib"),
        ("Syncs", "syncs"),
    ):
        lines.append(f"- {what}: " + ", ".join(f"{forms[f][key]} {f}" for f in have))
    lines.append(
        "- Rows the claims were granted, one gemm and fp32: "
        + ", ".join(
            f"{a[0]} {a[1]} and {b[1]} of {a[2]}"
            for a, b in zip(one["claims"], new["claims"], strict=True)
        )
    )
    lines += [f"- {f}. {forms[f]['counts']}" for f in have]
    return lines


def cmd_table(_) -> None:
    (whole, hashes), bad = collect(), []
    for system, sides in hashes.items():
        a, b = sides["crate"], sides["patched"]
        walks = a.keys() | b.keys()
        same = sum(a.get(w) == b.get(w) for w in walks)
        print(f"{system}: {same} of {len(walks)} walks bit for bit")
        if not walks or same < len(walks):
            bad.append(f"{system}: a walk's bits differ")
    lines = [
        "| Run | Compared | Root 0, largest | Root 1, largest | Coupling, largest "
        "| Root 0, norm | Root 1, norm | Coupling, norm |",
        "|---|---|" + "---:|" * 6,
    ]
    for system, names in whole.items():
        for name, forms in names.items():
            ws.put(PAGE, f"{system} {name}", step_block(system, name, forms))
            for what, got in forms["answers"].items():
                cells = [f"{got[a][k]:.1e}" for k in (0, 1) for a in got]
                lines.append(
                    f"| {ws.SYSTEMS[system]}, `{name}` | {what} | "
                    + " | ".join(cells)
                    + " |"
                )
                bar = OFF if what.startswith("switch off") else PORT
                worst = max(got[a][0] for a in got)
                if worst > bar:
                    bad.append(f"{system} {name}, {what}: {worst:.1e} past {bar:.0e}")
    ws.put(PAGE, "answers", lines)
    print("\n".join(lines))
    if bad:
        sys.exit("FAIL: " + "; ".join(bad))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(required=True)
    q = sub.add_parser("run")
    q.set_defaults(func=cmd_run)
    q.add_argument("--system", required=True, choices=list(ws.SYSTEMS))
    q.add_argument("--form", required=True, choices=list(FORMS))
    q.add_argument("--binary", required=True)
    q.add_argument("--name", default="step", choices=("step", "cold"))
    q.add_argument("--lrsb")
    q = sub.add_parser("bits")
    q.set_defaults(func=cmd_bits)
    q.add_argument("--crate", required=True)
    q.add_argument("--binary", required=True)
    sub.add_parser("table").set_defaults(func=cmd_table)
    args = p.parse_args()
    args.func(args)
