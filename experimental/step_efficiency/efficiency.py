#!/usr/bin/env python3
"""The step's efficiency ledger (#7114): a ledger row's utilisation,
launches, syncs, achieved rate and class, over `../step_redundancy/`'s rows
and runs. `README.md` is the page; its tables are written by `table`.

    efficiency.py run --system S [--card C] --binary B --mode M [--tag T]
    efficiency.py table --system S [--card C]
    efficiency.py inspect --system S [--card C] [--row TEXT]

`run` makes one `step` from S's `previous` and `earlier` in
`../step_redundancy/runs/S/` under the card's lock (never wrap it), into
`runs/efficiency/S/<card>-<mode>-<tag>/`. `table` reads those runs and writes
the page's blocks. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "step_redundancy"))
import ledger  # noqa: E402
import workstation as ws  # noqa: E402

HERE = Path(__file__).resolve().parent

RUNS = ws.RUNS / "efficiency"
PAGE = HERE / "README.md"
RECORD = HERE / "efficiency.json"
IDLE, FLOPS_SHARE = 0.50, 0.25  # the issue's thresholds, its definitions
OVER = 0.05  # a row that needs a class, and one that may carry an issue
INSIDE = 0.02  # a scope the inside table shows
NS = 1e-9


# ------------------------------------------------------------------ the run


def cmd_run(args) -> None:
    source = ws.run_dir(args.system, args.source or args.card)
    text = (source / "step.toml").read_text()
    # The harness's configs name the worktree that wrote them.
    text = re.sub(r'"/[^"]*/step_redundancy/runs', f'"{ws.RUNS.resolve()}', text)
    text = re.sub(r'"/[^"]*/step_redundancy/(?!runs)', f'"{ledger.HERE}/', text)
    if (args.system, args.card) not in ws.CAPS:
        text = re.sub(r"(?m)^device_cap_mib = .*\n", "", text)
    into = RUNS / args.system / f"{args.card}-{args.mode}-{args.tag}"
    if (into / "meta.json").exists():
        sys.exit(f"{into} is there already")
    into.mkdir(parents=True, exist_ok=True)
    text = re.sub(r"(?m)^output = .*$", f'output = "{into.resolve()}/out"', text)
    (into / "config.toml").write_text(text)
    peak = into / "peak.json"
    me = sys.executable
    # The peak first, in the same hold: the session's own Dgemm and copy.
    code = ws.locked_call(
        args.card,
        [
            "bash",
            "-ec",
            f"{me} {HERE}/peak.py {args.card} {peak}; {me} {HERE}/sample.py "
            f"{args.card} {args.mode} {into} {Path(args.binary).resolve()} "
            f"{into}/config.toml",
        ],
    ).returncode
    if code:
        sys.exit(f"{into} failed ({code}); see {into}/run.log")


# --------------------------------------------------------------- the meter


class Meter:
    """`meter.tsv`: each row's path, the time each was the innermost open
    scope, and the calls under it."""

    def __init__(self, path: Path):
        names: dict = {}
        stacks: dict = defaultdict(list)
        began: dict = {}
        last: dict = {}
        self.spans: list[tuple[int, int, tuple]] = []
        self.ops: list[tuple[tuple, str, tuple, int, int]] = []

        def close(step: str, t: int) -> None:
            if t > last[step]:
                key = names[step, stacks[step][-1]] if stacks[step] else (step,)
                self.spans.append((last[step], t, key))
            last[step] = t

        for line in path.read_text().splitlines():
            f = line.split("\t")
            kind, step = f[0], f[1]
            if kind == "D":
                row, parent = int(f[2]), int(f[3])
                base = names[step, parent] if parent >= 0 else (step,)
                names[step, row] = (*base, f[4])
            elif kind == "B":
                began[step] = last[step] = int(f[2])
            elif kind == "E":
                close(step, int(f[2]))
            elif kind in "+-":
                close(step, int(f[3]))
                if kind == "+":
                    stacks[step].append(int(f[2]))
                else:
                    stacks[step].remove(int(f[2]))
            elif kind == "K":
                row = int(f[2])
                key = names[step, row] if row >= 0 else (step,)
                shape = tuple(int(x) for x in f[4:8])
                self.ops.append((key, f[3], shape, int(f[8]), int(f[9])))
        self.spans.sort()


# ---------------------------------------------------------------- the rows


def ledger_row(key: tuple) -> str:
    """The ledger's row a scope's own time is in: its deepest named scope."""
    step, path = key[0], key[1:]
    if step in ledger.SCF_STEPS:
        return ledger.ROWS[0][0]
    best, found, label = -1, None, ""
    for text, name, at in ledger.ROWS:
        label = text or label
        at = at or ()
        if name == step and path[: len(at)] == at and len(at) > best:
            best, found = len(at), label
    if found is None:
        sys.exit(f"no ledger row holds {key}")
    return found


def own_times(timing: dict) -> dict[tuple, dict]:
    """Each scope's own seconds, syncs and blocked seconds, by path."""
    out: dict = defaultdict(lambda: {"calls": 0, "s": 0.0, "syncs": 0, "blocked": 0.0})

    def visit(node: dict, key: tuple, total: int) -> None:
        kids = node.get("scopes", [])
        at = out[key]
        at["calls"] += node.get("count", 1)
        at["s"] += (total - sum(k["total"] for k in kids)) * NS
        if "syncs" in node:
            at["syncs"] += node["syncs"] - sum(k["syncs"] for k in kids)
            at["blocked"] += (node["blocked"] - sum(k["blocked"] for k in kids)) * NS
        for k in kids:
            visit(k, (*key, k["name"]), k["total"])

    for s in timing["steps"]:
        visit(s, (s["name"],), s["run"])
    return out


def overlap(spans: list, pieces: list) -> dict[tuple, float]:
    """Seconds of `pieces` (disjoint, sorted (start, end, weight)) inside
    each span's key, weighted."""
    starts = [p[0] for p in pieces]
    out: dict = defaultdict(float)
    for a, b, key in spans:
        i = max(bisect_right(starts, a) - 1, 0)
        while i < len(pieces) and pieces[i][0] < b:
            lo, hi = max(a, pieces[i][0]), min(b, pieces[i][1])
            if hi > lo:
                out[key] += (hi - lo) * NS * pieces[i][2]
            i += 1
    return out


def sampled(path: Path, lag_ms: float) -> tuple[list, dict]:
    """The sampler's readings as pieces (start, end, utilisation), each
    standing for the time up to it, `lag_ms` back."""
    rows = []
    for line in path.read_text().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 6 or not f[1].isdigit():
            continue
        if "/" in f[0]:
            t = datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        else:
            t = float(f[0])
        rows.append((int((t - lag_ms / 1e3) / NS), int(f[1]) / 100, int(f[3])))
    pieces = [
        (a[0], b[0], b[1]) for a, b in zip(rows, rows[1:], strict=False) if b[0] > a[0]
    ]
    took = (rows[-1][0] - rows[0][0]) * NS
    changes = sum(a[1] != b[1] for a, b in zip(rows, rows[1:], strict=False))
    return pieces, {
        "samples": len(rows),
        "hz": len(rows) / took,
        "changes_hz": changes / took,
        "memory_mib": max(r[2] for r in rows),
    }


def joined(kernels) -> list:
    """The union of (start, end), sorted by start, as pieces."""
    union: list = []
    for a, b in kernels:
        if union and a <= union[-1][1]:
            union[-1][1] = max(union[-1][1], b)
        else:
            union.append([a, b, 1.0])
    return union


def traced_hip(run: Path) -> dict | None:
    """`rocprofv3`'s record, `traced`'s shape. It names no launch call's time,
    so a kernel is counted under the scope open when it starts to run."""
    found = list(run.glob("prof/*/*_kernel_trace.csv"))
    if not found:
        return None
    zero = json.loads((run / "meta.json").read_text())["boot_to_epoch_ns"]
    rows = []
    with found[0].open() as f:
        for r in csv.DictReader(f):
            a, b = int(r["Start_Timestamp"]) + zero, int(r["End_Timestamp"]) + zero
            name = r["Kernel_Name"].split("(")
            name = "".join(name[2 if name[0] == "" else 0 :][:1])
            rows.append((a, b, name.split("::")[-1].strip()[:60]))
    rows.sort()
    return {
        "kernels": joined((a, b) for a, b, _ in rows),
        "launches": [(a, b - a, name) for a, b, name in rows],
    }


def traced(run: Path) -> dict | None:
    """`nsys`' record: the kernels' union as pieces, each kernel's launch
    call's time."""
    base = run / "trace.sqlite"
    if not base.exists():
        return traced_hip(run)
    db = sqlite3.connect(base)
    zero = db.execute(
        "select utcEpochNs from TARGET_INFO_SESSION_START_TIME"
    ).fetchone()[0]
    union = joined(
        (a + zero, b + zero)
        for a, b in db.execute(
            "select start, end from CUPTI_ACTIVITY_KIND_KERNEL order by start"
        )
    )
    launches = [
        (t + zero, d, name)
        for t, d, name in db.execute(
            "select r.start, k.end - k.start, s.value "
            "from CUPTI_ACTIVITY_KIND_KERNEL k "
            "join CUPTI_ACTIVITY_KIND_RUNTIME r on r.correlationId = k.correlationId "
            "join StringIds s on s.id = k.shortName order by r.start"
        )
    ]
    return {"kernels": union, "launches": launches}


def span_of(spans: list, starts: list, t: int) -> tuple | None:
    i = bisect_right(starts, t) - 1
    return spans[i][2] if i >= 0 and spans[i][0] <= t < spans[i][1] else None


LEVEL3 = {"gemm", "gemm_batched", "gemv", "symm", "syrk", "syr2k"}
BYTES = {"copy up", "copy down", "copy device", "fill"}


class Step:
    """One metered run, every scope's numbers by path."""

    def __init__(self, run: Path, lag_ms: float):
        self.run = run
        self.timing = ledger.load(run / "out")
        self.meter = Meter(run / "meter.tsv")
        self.own = own_times(self.timing)
        self.execute = self.timing["execute"] * NS
        spans = self.meter.spans
        pieces, self.sampler = sampled(run / "smi.csv", lag_ms)
        util = overlap(spans, pieces)
        seen = overlap(spans, [(a, b, 1.0) for a, b, _ in pieces])
        for v in self.own.values():
            v |= dict.fromkeys(
                ("util", "seen", "busy", "copy_s", "gemm", "bytes", "copied"), 0.0
            )
            v |= {"calls_made": 0, "kernels": 0, "kernel_s": 0.0, "gemms": 0}
            v["names"] = defaultdict(lambda: [0, 0, 0.0])
            v["shapes"] = defaultdict(lambda: [0, 0])
        for key, s in util.items():
            self.own[key]["util"] += s
        for key, s in seen.items():
            self.own[key]["seen"] += s
        for key, what, shape, calls, weight in self.meter.ops:
            v = self.own[key]
            if what == "syevd_lwork":  # a size query: nothing reaches the card
                continue
            if what in BYTES:
                v["bytes"] += weight
                v[what] = v.get(what, 0) + weight
                if what.startswith("copy"):
                    v["copied"] += weight
            else:
                if what in LEVEL3:
                    v["gemm"] += weight
                    v["gemms"] += calls
                    at = v["shapes"][(what, *shape)]
                    at[0] += calls
                    at[1] += weight
                v["calls_made"] += calls
            v["names"][what][0] += calls
        self.trace = traced(run)
        if self.trace:
            for key, s in overlap(spans, self.trace["kernels"]).items():
                self.own[key]["busy"] += s
            starts = [s[0] for s in spans]
            for t, d, name in self.trace["launches"]:
                key = span_of(spans, starts, t)
                if key is None:
                    continue
                v = self.own[key]
                v["kernels"] += 1
                v["kernel_s"] += d * NS
                at = v["names"][f"kernel {name}"]
                at[0] += 1
                at[2] += d * NS

    def rows(self, group) -> dict:
        """The scopes' numbers summed over `group(path)`."""
        out: dict = {}
        for key, v in self.own.items():
            at = out.setdefault(group(key), defaultdict(float))
            for name, x in v.items():
                if isinstance(x, (int, float)):
                    at[name] += x
        return out

    def names(self, inside) -> dict:
        got: dict = defaultdict(lambda: [0, 0.0])
        for key, v in self.own.items():
            if inside(key):
                for n, (calls, _, s) in v["names"].items():
                    got[n][0] += calls
                    got[n][1] += s
        return got


def label_of(key: tuple) -> str:
    """A scope for the inside table: its path past the ledger's framing."""
    drop = {"lagrangian", "E[W] backwards", "qd forward", "qd walk backwards"}
    drop |= {"ket backwards", "loop", "pass"}
    path = [p for p in key[1:] if p not in drop]
    return " › ".join([{"df_gradient": "df"}.get(key[0], key[0]), *path])


def judged(v: dict, step: Step, trace: dict | None, dgemm: float) -> dict:
    """A row's columns, its class among them. The seconds, calls, syncs and
    flops are the metered run's; the kernels and the share of the row's time
    with one running are the traced run's where there is one, and then the
    class and the rate are over that share, not the sampler's gauge."""
    gauge = v["util"] / v["seen"] if v["seen"] else 0.0
    busy = trace["busy"] / trace["s"] if trace and trace["s"] else None
    used = gauge if busy is None else busy
    rate = v["gemm"] * 1e-9 / (v["s"] * used) if v["s"] * used > 1e-6 else 0.0
    kind = "saturated"
    if used < IDLE:
        kind = "idle"
    elif rate < FLOPS_SHARE * dgemm:
        kind = "memory-bound"
    return {
        "s": v["s"],
        "share": v["s"] / step.execute,
        "gauge": gauge,
        "busy": busy,
        "calls": int(v["calls_made"]),
        "kernels": int(trace["kernels"]) if trace else None,
        "syncs": int(v["syncs"]),
        "gflop": v["gemm"] * 1e-9,
        "rate": rate,
        "of_dgemm": rate / dgemm,
        "gb": v["copied"] * 1e-9,
        "class": kind,
    }


HEAD = (
    "| Row | s | Share | Gauge | Kernels run | Calls | Kernels | Syncs | Gflop "
    "| GFLOP/s | of `Dgemm` | Copied, GB | Class |"
)


def md_rows(rows: list[tuple[str, dict]], least: float) -> list[str]:
    lines = [HEAD, "|---|" + "---:|" * 11 + "---|"]
    for label, r in rows:
        busy = "" if r["busy"] is None else f"{100 * r['busy']:.0f} %"
        kernels = "" if r["kernels"] is None else str(r["kernels"])
        kind = r["class"] if r["share"] >= least else ""
        lines.append(
            f"| {label} | {r['s']:.2f} | {100 * r['share']:.1f} % "
            f"| {100 * r['gauge']:.0f} % | {busy} | {r['calls']} | {kernels} "
            f"| {r['syncs']} | {r['gflop']:.0f} | {r['rate']:.0f} "
            f"| {100 * r['of_dgemm']:.0f} % | {r['gb']:.1f} | {kind} |"
        )
    return lines


def newest(system: str, card: str, mode: str) -> Path | None:
    got = sorted((RUNS / system).glob(f"{card}-{mode}-*/meta.json"))
    return got[-1].parent if got else None


LAG_MS = {"cuda": 1000.0, "hip": 100.0}


def counts_line(step: Step) -> str:
    """The run's counts, which the seconds stand beside."""
    casscf = json.loads((step.run / "out" / "casscf.json").read_text())
    log = step.run / "run.log"
    _, products = ledger.zvector_calls(log)
    sigmas = [0, 0]
    for text in log.read_text().splitlines():
        if m := ws.SIGMAS.search(text):
            sigmas["the Z-vector:" in text] += int(m.group(1)) + int(m.group(2))
    passes = sum(ws.count(s, "contract") for s in step.timing["steps"])
    total = {k: sum(v[k] for v in step.own.values()) for k in ("calls_made", "syncs")}
    load = json.loads((step.run / "meta.json").read_text())["load_start"]
    return (
        f"Counts: {casscf['macro_iterations']} CASSCF macro iterations, "
        f"{casscf['hessian_products']} orbital Hessian products, {passes} J/K passes, "
        f"{sigmas[0]} sigmas in the CASSCF's CI-response solves and {sigmas[1]} in the "
        f"Z-vectors', {', '.join(map(str, products))} Z-vector products (state "
        f"0, state 1, h_PQ), {total['calls_made']} calls, {total['syncs']} syncs. Load "
        f"average at the start {load:.1f}."
    )


def cmd_table(args) -> None:
    metered = newest(args.system, args.card, "meter")
    traced_ = newest(args.system, args.card, "trace")
    if metered is None:
        sys.exit(f"{args.system}: no metered run on {args.card}")
    step = Step(metered, LAG_MS[args.card])
    other = Step(traced_, LAG_MS[args.card]) if traced_ else None
    peak = json.loads((metered / "peak.json").read_text())
    dgemm = max(peak["dgemm_gflops"].values())
    out = {"peak": peak, "execute": step.execute, "sampler": step.sampler}
    for name, group, least in (
        ("rows", ledger_row, 0.0),
        ("inside", label_of, INSIDE),
    ):
        beside = other.rows(group) if other else {}
        out[name] = [
            [label, judged(v, step, beside.get(label), dgemm)]
            for label, v in step.rows(group).items()
            if v["s"] >= max(least * step.execute, 0.0005)
        ]
        out[name].sort(key=lambda r: -r[1]["s"])
    whole = sum(v["s"] for v in step.own.values())
    ran = sum(s["run"] for s in step.timing["steps"]) * NS
    gap = abs(step.execute - whole)
    named = [r for r in ledger.measure(step.timing)]
    rest = sum(
        s
        for (label, _, _), (_, s) in zip(ledger.ROWS, named, strict=True)
        if label.startswith("rest:")
    )
    line = (
        f"The rows sum to {whole:.3f} s of the steps' {ran:.3f} s, `execute` "
        f"{step.execute:.3f} s; the rest rows, the ledger's line, are {rest:.3f} s "
        f"against {ledger.SUM_BAR_S} s: "
        f"{'pass' if rest <= ledger.SUM_BAR_S and gap <= ledger.SUM_BAR_S else 'FAIL'}"
    )
    out["line"] = line
    title = f"{ws.SYSTEMS[args.system]}, {ws.CARDS[args.card]}"
    s = out["sampler"]
    cubes = ", ".join(f"{k} {v:.0f}" for k, v in peak["dgemm_gflops"].items())
    lines = [
        f"### {title}",
        "",
        f"`Dgemm`, GFLOP/s: {cubes}. Rows are held to {dgemm:.0f}. Copies, GB/s: "
        f"device {peak['device_gbs']:.0f}, up {peak['up_gbs']:.1f}, down "
        f"{peak['down_gbs']:.1f}. The sampler read {s['hz']:.0f} times a second, and "
        f"the gauge changed {s['changes_hz']:.1f} times a second.",
        "",
        *md_rows(out["rows"], OVER),
        "",
        line,
        "",
        counts_line(step),
        "",
        f"The scopes over {100 * INSIDE:.0f} % of the step:",
        "",
        *md_rows(out["inside"], 0.0),
    ]
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    record.setdefault(args.system, {})[args.card] = out
    RECORD.write_text(json.dumps(rounded(record), indent=1, ensure_ascii=False) + "\n")
    ws.put(PAGE, f"{args.system} {args.card}", lines)
    print("\n".join(lines))
    if "FAIL" in line:
        sys.exit(1)


def probe(shapes: list, what: str, m: int, n: int, k: int) -> tuple | None:
    """`shapes.py`'s rates, as called and as one gemm, at the nearest shape
    of the same kind: the same m, then the nearest n, then the nearest k."""
    how = {"gemm_batched": ("cols", "left")}.get(what, (what,))
    near = [
        r
        for r in shapes
        if r["how"] in how and (r["shape"][0] == m or what != "gemm_batched")
    ]
    if not near:
        return None

    def far(r) -> tuple:
        _, rn, rk, _ = r["shape"]
        return abs(math.log(rn / n)), abs(math.log(rk / k))

    r = min(near, key=far)
    return r["batched_gflops"], r["fused_gflops"], r["how"]


def lever_of(key: tuple, what: str, how: str) -> str | None:
    if what in ("syrk", "syr2k"):
        # The J/K pass's own syrk is n_ao wide, #1858's; the CI's is n_act².
        return None if "contract" in key else "the CI RDMs' syrk as a gemm"
    return "a batch sharing its left factor as one gemm" if how == "cols" else None


def cmd_levers(args) -> None:
    """Each lever's counted saving a ledger row: the calls' flops over the
    probe's two rates. A computed bound, not a run."""
    step = Step(newest(args.system, args.card, "meter"), LAG_MS[args.card])
    shapes = json.loads((RUNS / f"shapes-{args.card}.json").read_text())
    got: dict = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for key, v in step.own.items():
        for (what, m, n, k, _), (calls, flops) in v["shapes"].items():
            rates = probe(shapes, what, m, n, k)
            lever = rates and lever_of(key, what, rates[2])
            if not lever:
                continue
            for row in (label_of(key), "**the step**"):
                at = got[lever, row]
                at[0] += calls
                at[1] += flops * 1e-9
                at[2] += flops * 1e-9 / rates[0]
                at[3] += flops * 1e-9 / max(rates[1], rates[0])
    lines = [
        "| Lever | Scope | Calls | Gflop | Now, s | As one gemm, s | Saved, s "
        "| of the step |",
        "|---|---|" + "---:|" * 6,
    ]
    for (lever, row), (calls, gf, a, b) in sorted(
        got.items(), key=lambda r: (r[0][0], -r[1][2] + r[1][3])
    ):
        if a - b > 0.002 * step.execute:
            lines.append(
                f"| {lever} | {row} | {calls} | {gf:.0f} | {a:.2f} | {b:.2f} "
                f"| {a - b:.2f} | {100 * (a - b) / step.execute:.1f} % |"
            )
    # The probe's rates go beside the rows, since runs/ is not committed.
    record = json.loads(RECORD.read_text())
    record.setdefault("shapes", {})[args.card] = shapes
    RECORD.write_text(json.dumps(rounded(record), indent=1, ensure_ascii=False) + "\n")
    title = f"#### {ws.SYSTEMS[args.system]}, {ws.CARDS[args.card]}"
    ws.put(PAGE, f"levers {args.system} {args.card}", [title, "", *lines])
    print("\n".join([title, *lines]))


def rounded(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return [rounded(v) for v in x] if isinstance(x, list) else x


def cmd_inspect(args) -> None:
    step = Step(RUNS / args.system / args.run, args.lag)
    print(step.sampler, "execute", step.execute)
    rows = step.rows(ledger_row)
    for label, v in sorted(rows.items(), key=lambda r: -r[1]["s"]):
        if v["s"] < 0.01 * step.execute or (args.row and args.row not in label):
            continue
        print(line_of(label, v, step))
        scopes = [
            (k, x)
            for k, x in step.own.items()
            if ledger_row(k) == label and x["s"] > 0.005 * step.execute
        ]
        for k, x in sorted(scopes, key=lambda r: -r[1]["s"]):
            print("   ", line_of(" › ".join(k[1:]), x, step))
            top = sorted(x["names"].items(), key=lambda n: (-n[1][2], -n[1][0]))
            most = [f"{n} {c}x {s:.2f}s" for n, (c, _, s) in top[:9]]
            print("        ", "; ".join(most))
            for sh, (c, w) in sorted(x["shapes"].items(), key=lambda r: -r[1][1])[:4]:
                print("         ", sh, c, f"{w:.3g}")


def line_of(label: str, v: dict, step: Step) -> str:
    s = max(v["s"], 1e-9)
    gauge, gf = 100 * v["util"] / max(v["seen"], 1e-9), v["gemm"] * 1e-9
    return (
        f"{label}: {s:.2f}s {100 * s / step.execute:.1f}% gauge {gauge:.0f}% "
        f"busy {100 * v['busy'] / s:.0f}% calls {v['calls_made']:.0f} "
        f"kernels {v['kernels']:.0f} syncs {v['syncs']:.0f} gemm {gf:.0f}GF "
        f"{gf / max(v['busy'] or s, 1e-9):.0f}GF/s copied {v['copied'] * 1e-9:.1f}GB"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="what", required=True)
    for name, f in (
        ("run", cmd_run),
        ("table", cmd_table),
        ("levers", cmd_levers),
        ("inspect", cmd_inspect),
    ):
        q = sub.add_parser(name)
        q.set_defaults(func=f)
        q.add_argument("--system", required=True, choices=list(ws.SYSTEMS))
        q.add_argument("--card", default="cuda", choices=list(ws.CARDS))
        q.add_argument("--binary")
        q.add_argument("--source")
        q.add_argument("--mode", default="meter", choices=("plain", "meter", "trace"))
        q.add_argument("--tag", default="a")
        q.add_argument("--run")
        q.add_argument("--row")
        q.add_argument("--lag", type=float, default=0.0)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
