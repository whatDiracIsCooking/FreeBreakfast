#!/usr/bin/env python3
"""The arithmetic of `README.md` (#7162). Standard library only.

    overlap.py step RUN           the L-RSB step's logged fetches and drains
    overlap.py profile TSV DB     copy and kernel overlap of each loop

`step` reads a traced run of `../step_efficiency/` (its `meter.tsv` and
`trace.sqlite`): each class walk's fetches of B's rows and drains of the
bars, and what the bus beside the kernels could hide of them. `profile`
joins the driver's `span` lines with an `nsys` record of the same process.
"""

from __future__ import annotations

import sqlite3
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step_efficiency"))
import efficiency  # noqa: E402

AUX, CORE, VIRT = 2578, 88, 432
LINE = {"Cv": VIRT * AUX * 8, "Vc": CORE * AUX * 8}  # bytes of a row
TOTAL = {"Cv": CORE, "Vc": VIRT}  # rows of the block
# The most rows a run holds: today's two slots of a half, and three of a third.
HALVES = {1: {"Cv": 15, "Vc": 73}, 2: {"Cv": 7, "Vc": 36}}
THIRDS = {1: {"Cv": 10, "Vc": 49}, 2: {"Cv": 6, "Vc": 29}}
WALKS = (
    ("srsi backwards", "Srsi"),
    ("sijrs backwards", "Sijrs"),
    ("sijr backwards", "Sijr"),
    ("sir backwards", "Sir"),
    ("walk forward", "E[W]'s walk forward"),
)
UP, DOWN = 1, 2
# The block whose rows a driver's loop sweeps.
FIRST = defaultdict(lambda: "Cv", {("Srsi", "fetch"): "Vc"})
S = 1e-9


def open_db(path: Path) -> tuple[sqlite3.Connection, int]:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    zero = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME")
    return db, zero.fetchone()[0]


def kernels(db, zero: int, a: int, b: int) -> list:
    rows = db.execute(
        "select start, end from CUPTI_ACTIVITY_KIND_KERNEL "
        "where end > ? and start < ? order by start",
        (a - zero, b - zero),
    )
    return efficiency.joined((max(s + zero, a), min(e + zero, b)) for s, e in rows)


def copies(db, zero: int, a: int, b: int) -> list:
    rows = db.execute(
        "select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY "
        "where end > ? and start < ? order by start",
        (a - zero, b - zero),
    )
    return [(s + zero, e + zero, k, n) for s, e, k, n in rows]


def rows_of(n: int) -> tuple[str, int] | None:
    """A copy's block and rows: B_cv's or B_vc's, or neither's."""
    for m, line in LINE.items():
        if n % line == 0 and n // line <= HALVES[1][m]:
            return m, n // line
    return None


def one_walk(db, zero: int, a: int, b: int, seeds: int = 0) -> dict:
    """The walk over [a, b): its fetches and drains, and what is hidden of
    each when it runs beside the kernels that follow the one before it."""
    out: dict = defaultdict(float)
    busy = kernels(db, zero, a, b)
    big = [c for c in copies(db, zero, a, b) if c[2] in (UP, DOWN) and rows_of(c[3])]
    if not big:
        return out
    # A walk at one seed's slots has a run of 15 or 73 rows, and at two none.
    full = seeds or (1 if any(rows_of(c[3])[1] in (15, 73) for c in big) else 2)
    out["k"] = full

    starts = [s for s, _, _ in busy]

    def kernel_s(lo: int, hi: int) -> float:
        near = busy[max(bisect_right(starts, lo) - 1, 0) : bisect_right(starts, hi)]
        return sum(max(0, min(e, hi) - max(s, lo)) for s, e, _ in near) * S

    ups = [c for c in big if c[2] == UP]
    before, seen = None, 0
    for c in ups:
        m, n = rows_of(c[3])
        took = (c[1] - c[0]) * S
        out["fetches"] += 1
        out["fetched"] += c[3]
        out["fetch_s"] += took
        goes_on = (
            before is not None
            and before[0] == m
            and before[1] == HALVES[full][m]
            and seen + n <= TOTAL[m]
        )
        if goes_on:
            seen += n
            out["hidden_fetch"] += min(took, kernel_s(before[2], c[0]))
            out["later"] += 1
        else:
            seen = n
            if n == HALVES[full][m]:  # a sweep's first run, waited for
                out["first_s"] += took
                out["sweeps"] += 1
        before = (m, n, c[1])
    downs = [c for c in big if c[2] == DOWN]
    ends = [c[0] for c in downs[1:]] + [b] * bool(downs)
    for c, following in zip(downs, ends, strict=True):
        i = bisect_right(starts, c[1])
        again = starts[i] if i < len(starts) else c[1]
        took = (again - c[0]) * S
        out["drains"] += 1
        out["drained"] += c[3]
        out["drain_s"] += (c[1] - c[0]) * S
        out["add_s"] += (again - c[1]) * S
        out["hidden_drain"] += min(took, kernel_s(c[1], following))
    return out


def cmd_step(run: Path) -> None:
    db, zero = open_db(run / "trace.sqlite")
    meter = efficiency.Meter(run / "meter.tsv")
    print(
        "| Walk | Seeds | s | Fetches | GB up | Bus, s | GB/s | Drains | GB down | "
        "Bus, s | Host, s | Host, GB/s | Hidden: fetch, s | Hidden: drain, s | "
        "Hidden with thirds: fetch, s |"
    )
    print("|---|---|" + "---:|" * 13)
    total: dict = defaultdict(float)
    for scope, name in WALKS:
        whole: list = []
        for a, b, key in meter.spans:
            if scope in key:
                if whole and a - whole[-1][1] < 1000:
                    whole[-1][1] = b
                else:
                    whole.append([a, b])
        for k in (1, 2):
            got: dict = defaultdict(float)
            for a, b in whole:
                w = one_walk(db, zero, a, b)
                if w.pop("k", 0) == k:
                    got["s"] += (b - a) * S
                    for key, v in w.items():
                        got[key] += v
            if not got:
                continue
            # A smaller first run is waited for a shorter time.
            ratio = THIRDS[k]["Cv"] / HALVES[k]["Cv"]
            got["thirds"] = got["hidden_fetch"] + got["first_s"] * (1 - ratio)
            if scope != "walk forward":
                for key, v in got.items():
                    total[key] += v
            line(name, k, got)
    line("**The walks backwards**", "", total)


def line(name: str, k, g: dict) -> None:
    rate = g["drained"] / g["add_s"] / 1e9 if g["add_s"] else 0
    print(
        f"| {name} | {k} | {g['s']:.1f} | {g['fetches']:.0f} | "
        f"{g['fetched'] / 1e9:.1f} | "
        f"{g['fetch_s']:.2f} | {g['fetched'] / max(g['fetch_s'], S) / 1e9:.1f} | "
        f"{g['drains']:.0f} | {g['drained'] / 1e9:.1f} | {g['drain_s']:.2f} | "
        f"{g['add_s']:.2f} | {rate:.1f} | {g['hidden_fetch']:.2f} | "
        f"{g['hidden_drain']:.2f} | {g['thirds']:.2f} |"
    )


def both(a: list, b: list) -> float:
    """Seconds in both of two unions."""
    i = j = 0
    out = 0
    while i < len(a) and j < len(b):
        out += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out * S


def cmd_profile(tsv: Path, base: Path) -> None:
    db, zero = open_db(base)
    print(
        "| Class | Seeds | Loop | Slots | Way | s | A kernel runs | A copy runs | "
        "Both | Neither | Up, GB/s | Down, GB/s |"
    )
    print("|---|---|---|---|---|" + "---:|" * 7)
    seen: dict = {}
    for text in tsv.read_text().splitlines():
        f = text.split("\t")
        if f[0] == "load":  # the warm-up's spans are before it
            seen = seen if seen.get("done") else {"done": True}
        elif f[0] == "span" and seen:
            seen[tuple(f[1:6])] = (int(f[6]), int(f[7]))
    seen.pop("done", None)
    found: dict = {}
    for key, (a, b) in seen.items():
        ks, cs = kernels(db, zero, a, b), copies(db, zero, a, b)
        moved = efficiency.joined((s, e) for s, e, k, _ in cs if k in (UP, DOWN))
        kern = sum(e - s for s, e, _ in ks) * S
        copy = sum(e - s for s, e, _ in moved) * S
        lap = both(ks, moved)
        whole = (b - a) * S

        def rate(kind: int, cs=cs) -> str:
            some = [(e - s, n) for s, e, k, n in cs if k == kind and n > 1e6]
            took = sum(t for t, _ in some)
            return f"{sum(n for _, n in some) / took:.1f}" if took else ""

        found[key] = (a, b, whole - kern)
        print(
            f"| {' | '.join(key)} | {whole:.3f} | {kern:.3f} | {copy:.3f} | "
            f"{lap:.3f} | "
            f"{whole - kern - copy + lap:.3f} | {rate(UP)} | {rate(DOWN)} |"
        )
    print(
        "\n| Class | Seeds | Loop | No kernel, serial, s | Rule: hidden | Measured: "
        "extra slot | Rule: hidden, thirds | Measured: thirds |"
    )
    print("|---|---|---|" + "---:|" * 5)
    for (name, k, what, cut, way), (a, b, idle) in found.items():
        if (cut, way) != ("halves", "serial"):
            continue
        w = one_walk(db, zero, a, b, int(k))
        rule = w["hidden_fetch"] + w["hidden_drain"]
        ratio = (
            1 - THIRDS[int(k)][FIRST[name, what]] / HALVES[int(k)][FIRST[name, what]]
        )
        gains = [
            idle - found[name, k, what, "extra", "beside"][2],
            found[name, k, what, "thirds", "serial"][2]
            - found[name, k, what, "thirds", "beside"][2],
        ]
        print(
            f"| {name} | {k} | {what} | {idle:.3f} | {rule:.3f} | {gains[0]:.3f} | "
            f"{rule + w['first_s'] * ratio:.3f} | {gains[1]:.3f} |"
        )


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "step":
        cmd_step(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "profile":
        cmd_profile(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
