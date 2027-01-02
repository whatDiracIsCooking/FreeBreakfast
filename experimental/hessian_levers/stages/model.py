#!/usr/bin/env python3
"""One Hessian step's stages sharing device memory: overlaid spans against a split.

    uv run python experimental/hessian_levers/stages/model.py [--ranges]

`spans.json` is every gpu0 device span of each Hessian step of eleven plans;
`ranges.py` is when each is live. Exits non-zero at the first check that fails.
"""

import json
import re
import sys
from pathlib import Path

from ranges import ALL, COORDINATES, RULES, STAGES, WORK, absent

HERE = Path(__file__).resolve().parent
ALIGN = 64
NEVPT2_RESPONSE = "nevpt2_hessian_response"


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


class Overlap(Exception):
    """Two spans live in one stage share a byte: `Lease::carve`'s panic."""


def meet(a, b):
    return a[0] <= b[1] and b[0] <= a[1]


def pack(tenants):
    """`fb_core::pack::pack`: largest first, each at the lowest offset it may have."""
    order = sorted(range(len(tenants)), key=lambda i: -tenants[i][0])
    at, placed = [0] * len(tenants), []
    for i in order:
        size, live = tenants[i]
        held = sorted(
            (at[j], at[j] + tenants[j][0]) for j in placed if meet(tenants[j][1], live)
        )
        offset = 0
        for begin, end in held:
            if offset + size <= begin:
                break
            offset = max(offset, end)
        at[i] = offset
        placed.append(i)
    return at


def carve(tenants, at, stages):
    """The lease's `CarveSet` over the stages: a tenant's end gives back its range."""
    live = {}
    for stage in range(stages):
        for i in [i for i in live if tenants[i][1][1] < stage]:
            del live[i]
        for i, (size, (first, _)) in enumerate(tenants):
            if first != stage or size == 0:
                continue
            for b, e in live.values():
                if at[i] < e and b < at[i] + size:
                    raise Overlap(f"{at[i]}..{at[i] + size} meets {b}..{e}")
            live[i] = (at[i], at[i] + size)


def parse(ranges, names, present):
    """The index ranges `ranges` covers among the stages present."""
    out = []
    for part in ("-".join((names[0], names[-1])) if ranges == ALL else ranges).split(
        "|"
    ):
        first, _, last = part.partition("-")
        lo, hi = names.index(first), names.index(last or first)
        on = [present.index(s) for s in names[lo : hi + 1] if s in present]
        if on:
            out.append((on[0], on[-1]))
    return out


def model(case, step, rows, sites, one_direction=False):
    """The step's spans, (bytes today, [(bytes, range)], where, site), and stages."""
    names = STAGES[step].split()
    present = [s for s in names if s not in absent(case, step)]
    spans, seen = [], {}
    for site, size, repeat in rows:
        site = sites[site]
        rule = next((r for r in RULES[step] if re.search(r[0], site)), None)
        if rule is None:
            sys.exit(f"{case} {step}: no rule for {site} ({size} B)")
        pattern, ranges, where = rule
        for _ in range(repeat):
            at = seen.get(pattern, 0)
            seen[pattern] = at + 1
            today = align(size)
            live = ranges
            if isinstance(ranges, list):
                live = ranges[at]
            if one_direction and "layout\\.rs:264" in pattern:
                today = align(size // 3)
            if live == "WORK":
                three, product, rotation, one = WORK[case]
                assert size == max(three, product, rotation), (case, size)
                sizes = (one if one_direction else three, product, rotation)
                calls = ("run", "product-degenerate", "rotation")
                uses = [
                    (align(b), r)
                    for b, call in zip(sizes, calls, strict=True)
                    for r in parse(call, names, present)
                ]
                spans.append((today, uses, where, site))
                continue
            if "_pc_qd" in case and "product\\.rs:168" in pattern and at == 0:
                # Two of the x + 2 products are a partnered pair's (#7864).
                x = COORDINATES[case[:4]]
                unread = today - align(size // (x + 2) * x)
                spans.append((unread, [], where, site))
                today -= unread
            uses = [(today, r) for r in parse(live, names, present)]
            spans.append((today, uses, where, site))
    if not one_direction:
        for pattern, ranges, _ in RULES[step]:
            if isinstance(ranges, list) and pattern in seen:
                assert seen[pattern] == len(ranges), (
                    case,
                    step,
                    pattern,
                    seen[pattern],
                )
    return spans, present


def cuts(spans, stages):
    """Each cut: (bytes, stage it cuts before, bytes and spans carried, the parts').

    A span live on both sides is an `Output`, held for the run; each part lays
    out the rest it uses side by side, and the two ordered parts share a region.
    """
    found = []
    for cut in range(1, stages):
        parts, carried, count = [0, 0], 0, 0
        for _, uses, _, _ in spans:
            need = [0, 0]
            for size, (first, last) in uses:
                if first < cut <= last:
                    carried, count = carried + size, count + 1
                else:
                    side = int(first >= cut)
                    need[side] = max(need[side], size)
            parts = [p + n for p, n in zip(parts, need, strict=True)]
        total = max(parts) + carried
        found.append((total, cut, carried, count, parts))
    return found


def measure(spans, present):
    today = sum(s[0] for s in spans)
    unused = sum(s[0] for s in spans if not s[1])
    tenants = [use for s in spans for use in s[1] if use[0]]
    at = pack(tenants)
    carve(tenants, at, len(present))
    peak = max(a + t[0] for a, t in zip(at, tenants, strict=True))
    load = [
        sum(size for size, (lo, hi) in tenants if lo <= k <= hi)
        for k in range(len(present))
    ]
    bound = max(load)
    every = cuts(spans, len(present))
    assert bound <= peak <= today - unused, (bound, peak, today, unused)
    return {
        "today": today,
        "used": today - unused,
        "overlay": peak,
        "split": min(every, default=None),
        "cuts": every,
        "bound": bound,
        "stage": present[load.index(bound)],
        "load": dict(zip(present, load, strict=True)),
        "counts": (len(spans), sum(1 for s in spans if not s[1]), len(tenants)),
    }


def refused():
    """A span moved onto a live tenant is refused; after its last stage it is not."""
    tenants = [(128, (0, 1)), (64, (1, 2)), (128, (2, 2))]
    at = pack(tenants)
    carve(tenants, at, 3)
    assert at[2] == 0 and at[1] == 128, at
    try:
        carve(tenants, [0, 64, 192], 3)
    except Overlap:
        return
    sys.exit("a planted overlap was carved")


def main():
    refused()
    data = json.loads((HERE / "spans.json").read_text())
    sites = data["sites"]
    print("bytes: today | spans used | extension | split | bound (stage)")
    for case, steps in data["cases"].items():
        for step, rows in steps.items():
            m = measure(*model(case, step, rows, sites))
            assert m["today"] == sum(align(b) * r for _, b, r in rows)
            line = f"{case:13} {step:28} {m['today']:>14} {m['used']:>14}"
            line += f" {m['overlay']:>14}"
            if m["split"]:
                total, cut, carried, count, _ = m["split"]
                name = [s for s in STAGES[step].split() if s not in absent(case, step)][
                    cut
                ]
                line += (
                    f" {total:>14} (before {name}, {count} spans, {carried} B carried)"
                )
            else:
                line += f" {'-':>14}"
            print(f"{line} | {m['bound']} ({m['stage']}) spans {m['counts']}")
            if "--ranges" in sys.argv:
                print(
                    f"{'':16}{'stage':18}{'live':>16}{'cut before':>16}{'carried':>16}"
                )
                for (name, load), cut in zip(
                    m["load"].items(), [None, *m["cuts"]], strict=True
                ):
                    at = f"{cut[0]:>16}{cut[2]:>16}" if cut else ""
                    print(f"{'':16}{name:18}{load:>16}{at}")
    print("\nnevpt2_hessian_response, one direction a run in place of three")
    for case in WORK:
        rows = data["cases"][case][NEVPT2_RESPONSE]
        three, one = (
            measure(*model(case, NEVPT2_RESPONSE, rows, sites, single))
            for single in (False, True)
        )
        print(f"{case}: used {three['used']} -> {one['used']}", end=" ")
        print(f"extension {three['overlay']} -> {one['overlay']}", end=" ")
        print(f"tangents' run {three['load']['run']} -> {one['load']['run']}")
    print("\nnevpt2_hessian_response at L-RSB, no B-dot stack and no stored products")
    for case in ("lrsb_pc_qd", "lrsb_sc_qd"):
        rows = data["cases"][case][NEVPT2_RESPONSE]
        for single in (False, True):
            spans, present = model(case, NEVPT2_RESPONSE, rows, sites, single)
            kept = [s for s in spans if s[0] < 1e12]
            assert len(spans) - len(kept) == 2, case
            m = measure(kept, present)
            runs = "one direction" if single else "three directions"
            print(f"{case}, {runs}: used {m['used']} extension {m['overlay']}", end=" ")
            print(f"split {m['split'][:3]} bound {m['bound']} ({m['stage']})")
    print("\nEvery check passed.")


if __name__ == "__main__":
    main()
