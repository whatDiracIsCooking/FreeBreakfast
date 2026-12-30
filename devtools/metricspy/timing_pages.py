"""The timing page: where test and build time goes, and which commits moved
it, rendered from one host's records.
"""

from __future__ import annotations

import html
import itertools
import json
import math
from collections.abc import Callable
from pathlib import Path

from .coverage_pages import COVERAGE_CSS, _header, _nav, _page, _tiles
from .record import KINDS, slow_case_list

# --- the timing page -------------------------------------------------

# The push gate's budget (docs/testing.md, "Gates"), in seconds.
GATE_BUDGET = 300.0
# A binary's or a case's time moved when it changed by more than both.
MOVED_RATIO = 0.20
MOVED_SECONDS = 1.0


def timing_records(worktree: Path, host: str) -> list[dict]:
    """`host`'s `nightly` and `push` records with times (schema 2 and up) in
    runs/ of the `metrics` worktree, oldest first: only one host's records
    are a timing series."""
    out = []
    for path in sorted((Path(worktree) / "runs").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if (
                record.get("kind") in KINDS
                and record.get("schema", 1) >= 2
                and record.get("host") == host
            ):
                out.append(record)
    return sorted(out, key=lambda r: r["started"])


def timing_binaries(record: dict, slow: set[str]) -> dict[str, dict]:
    """The record's cargo test binaries, keyed by `binary` as its `cases`
    name it (`cargo <package> <source>`): each one's `package` (a
    doc-test's crate, hyphenated), `count` of cases, `cases` (each case's
    name to its seconds; a push's are none), `gate` (the seconds of its
    gate-set cases: those `slow`, the "Slow cases" list's nightly-only
    names, does not name) and `all` (every case's seconds; None for a
    push, which ran the gate set alone). A case with no time counts 0 s."""
    out: dict[str, dict] = {}
    if record["kind"] == "push":
        for b in (record.get("tier4") or {}).get("binaries", []):
            out[b["binary"]] = {
                "package": b["binary"].split()[1].replace("_", "-"),
                "count": b["cases"],
                "cases": {},
                "gate": b["seconds"],
                "all": None,
            }
        return out
    for case in record.get("cases", []):
        binary = str(case.get("binary", ""))
        if not binary.startswith("cargo "):
            continue
        row = out.setdefault(
            binary,
            {
                "package": binary.split()[1].replace("_", "-"),
                "count": 0,
                "cases": {},
                "gate": 0.0,
                "all": 0.0,
            },
        )
        seconds = case.get("seconds") or 0.0
        row["count"] += 1
        row["cases"][case["name"]] = seconds
        row["all"] += seconds
        if case["name"].rsplit("::", 1)[-1] not in slow:
            row["gate"] += seconds
    return out


def _moved(old: float, new: float) -> bool:
    return abs(new - old) > MOVED_SECONDS and abs(new - old) > MOVED_RATIO * old


def timing_moves(old: dict, new: dict, slow: set[str]) -> dict:
    """What changed between record `old` and `new`, two of one series (one kind,
    one preset): `binaries` and `cases` whose time moved (MOVED_RATIO and
    MOVED_SECONDS), each `(key, old s, new s)`; `new` and `removed`, each
    `(key, seconds, cases)`, a binary that came or went whole as one entry
    and its cases not again; `total`, the common binaries' `(old s, new
    s)`; and `load`, the total's ratio when it moved while no binary's
    share of it did (every binary moved together: the box, not the code),
    with `binaries` and `cases` then empty; else None. A nightly's time is
    every case's, a push's the gate set's; between two pushes only the
    crates both ran are compared."""
    field = "gate" if new["kind"] == "push" else "all"
    a, b = timing_binaries(old, slow), timing_binaries(new, slow)
    if new["kind"] == "push":
        both = set((old.get("tier4") or {}).get("crates", [])) & set(
            (new.get("tier4") or {}).get("crates", [])
        )
        a = {k: v for k, v in a.items() if v["package"] in both}
        b = {k: v for k, v in b.items() if v["package"] in both}
    common = sorted(set(a) & set(b))
    binaries = [(k, a[k][field], b[k][field]) for k in common]
    cases = []
    added = [(k, b[k][field], b[k]["count"]) for k in sorted(set(b) - set(a))]
    removed = [(k, a[k][field], a[k]["count"]) for k in sorted(set(a) - set(b))]
    for k in common:
        ca, cb = a[k]["cases"], b[k]["cases"]
        cases += [(n, ca[n], cb[n]) for n in sorted(set(ca) & set(cb))]
        added += [(n, cb[n], 1) for n in sorted(set(cb) - set(ca))]
        removed += [(n, ca[n], 1) for n in sorted(set(ca) - set(cb))]
    total = (sum(x[1] for x in binaries), sum(x[2] for x in binaries))
    load = None
    if _moved(*total) and total[0] > 0 and total[1] > 0:
        shares = [
            (n / total[1]) / (o / total[0])
            for _, o, n in binaries
            if max(o, n) >= MOVED_SECONDS and o > 0
        ]
        if all(1 / (1 + MOVED_RATIO) <= s <= 1 + MOVED_RATIO for s in shares):
            load = total[1] / total[0]
    return {
        "binaries": [] if load else [x for x in binaries if _moved(*x[1:])],
        "cases": [] if load else [x for x in cases if _moved(*x[1:])],
        "new": added,
        "removed": removed,
        "total": total,
        "load": load,
    }


def _fmt_s(seconds: float) -> str:
    """Seconds as a tile shows them: `s` under two minutes, else `m` (and
    `h` over two hours), to one decimal."""
    if seconds < 120:
        return f"{seconds:.1f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def _span(value: float, top: float, cls: str, title: str = "") -> str:
    """A bar cell of `value` over `top`."""
    pct = 100.0 * value / top if top > 0 else 0.0
    tip = f' title="{html.escape(title)}"' if title else ""
    return (
        f'<td class="bar"{tip}><div class="track"><div class="fill {cls}"'
        f' style="width:{min(pct, 100.0):.1f}%"></div></div></td>'
    )


def _stack(gate: float, every: float, top: float) -> str:
    """A bar cell of `gate` (the gate set's seconds) and, after it, the
    rest of `every` (the nightly-only seconds), both over `top`."""
    g = 100.0 * gate / top if top > 0 else 0.0
    n = 100.0 * (every - gate) / top if top > 0 else 0.0
    return (
        f'<td class="bar" title="{gate:.2f} s gate set, {every - gate:.2f} s'
        f' nightly only"><div class="track stack"><div class="fill gate"'
        f' style="width:{g:.1f}%"></div><div class="fill all"'
        f' style="width:{n:.1f}%"></div></div></td>'
    )


def _delta(old: float, new: float) -> str:
    """`new - old` as a signed chip: red when slower, green when faster."""
    d = new - old
    cls = "bad" if d > 0 else "good" if d < 0 else "muted"
    pct = f" ({100.0 * d / old:+.0f}%)" if old > 0 else ""
    return f'<span class="{cls}">{d:+.2f} s{pct}</span>'


def _trend(
    series: list[tuple[str, str, list[float | None]]],
    labels: list[str],
    budget: float | None = None,
) -> str:
    """An inline SVG line chart with a y axis: each of `series` (its name,
    its CSS class, a value a label, None for no point), one point a label,
    oldest first; a dashed line at `budget`; each point titled with its
    label and value."""
    values = [v for _, _, vs in series for v in vs if v is not None]
    if not values or not labels:
        return ""
    w, h, left, right, top_pad, bottom = 760, 200, 44, 10, 10, 24
    peak = max(values + ([budget] if budget else [])) or 1.0
    unit = 10 ** math.floor(math.log10(peak / 4))
    tick = next(k * unit for k in (1, 2, 2.5, 5, 10) if k * unit * 4 >= peak)
    top = tick * 4
    step = (w - left - right) / max(len(labels) - 1, 1)

    def x(i: int) -> float:
        return left + i * step

    def y(v: float) -> float:
        return top_pad + (h - top_pad - bottom) * (1 - v / top)

    grid = []
    for k in range(5):
        v = top * k / 4
        grid.append(
            f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(v):.1f}"'
            f' y2="{y(v):.1f}"/><text class="axis" x="{left - 6}" y="{y(v) + 3:.1f}"'
            f' text-anchor="end">{v:g} s</text>'
        )
    if budget:
        grid.append(
            f'<line class="budget" x1="{left}" x2="{w - right}" y1="{y(budget):.1f}"'
            f' y2="{y(budget):.1f}"><title>budget {budget:.0f} s</title></line>'
        )
    ticks = sorted({0, len(labels) - 1, (len(labels) - 1) // 2})
    for i in ticks:
        anchor = "start" if i == 0 else "end" if i == len(labels) - 1 else "middle"
        grid.append(
            f'<text class="axis" x="{x(i):.1f}" y="{h - 6}" text-anchor="{anchor}">'
            f"{html.escape(labels[i][:10])}</text>"
        )
    lines = []
    for name, cls, vs in series:
        pts = [(x(i), y(v), labels[i], v) for i, v in enumerate(vs) if v is not None]
        line = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
        dots = "".join(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3"><title>{html.escape(name)},'
            f" {html.escape(lab)}: {v:.1f} s</title></circle>"
            for px, py, lab, v in pts
        )
        lines.append(
            f'<g class="s {cls}"><polyline fill="none" points="{line}"/>{dots}</g>'
        )
    legend = "".join(
        f'<span class="key {cls}"><i></i>{html.escape(name)}</span>'
        for name, cls, _ in series
    ) + (
        f'<span class="key budget"><i></i>push gate budget {budget:.0f} s</span>'
        if budget
        else ""
    )
    return (
        f'<figure class="trend"><div class="legend">{legend}</div>'
        f'<svg viewBox="0 0 {w} {h}" role="img">{"".join(grid)}'
        f"{''.join(lines)}</svg></figure>"
    )


def _spark(name: str, href: str, labels: list[str], points: list[float]) -> str:
    """A small card: a crate's name, its latest value, its change from the
    night before, and an inline SVG line of `points`, one a label."""
    w, h, pad = 160, 36, 3
    top = max(points) or 1.0
    step = (w - 2 * pad) / max(len(points) - 1, 1)
    xy = [
        (pad + i * step, h - pad - (h - 2 * pad) * v / top)
        for i, v in enumerate(points)
    ]
    line = " ".join(f"{px:.1f},{py:.1f}" for px, py in xy)
    dots = "".join(
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2"><title>{html.escape(lab)}:'
        f" {v:.1f} s</title></circle>"
        for (px, py), lab, v in zip(xy, labels, points, strict=True)
    )
    change = _delta(points[-2], points[-1]) if len(points) > 1 else ""
    return (
        f'<div class="spark"><div><a href="{href}">{html.escape(name)}</a>'
        f"<b>{points[-1]:.1f} s</b></div><small>{change}</small>"
        f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img">'
        f'<polyline fill="none" points="{line}"/>{dots}</svg></div>'
    )


def _build_seconds(build: dict | None) -> float | None:
    """A schema-3 build's seconds, the CMake project's and cargo's; None
    for a record without one."""
    if not build or "cargo_seconds" not in build:
        return None
    return (build.get("cmake_seconds") or 0.0) + (build.get("cargo_seconds") or 0.0)


def _environment(old: dict, new: dict) -> list[str]:
    """The driver and toolchain versions that differ between two records."""
    a = {"driver": (old.get("gpu") or {}).get("driver"), **(old.get("toolchain") or {})}
    b = {"driver": (new.get("gpu") or {}).get("driver"), **(new.get("toolchain") or {})}
    return [
        f"{k} {a.get(k)} -> {b.get(k)}"
        for k in sorted(set(a) | set(b))
        if a.get(k) != b.get(k)
    ]


# The README's timing badge, a shields.io endpoint read like BADGE_FILE,
# from TIMING_DIR on BADGE_BRANCH.
TIMING_BADGE = "badge.json"


def timing_badge(slowest: float | None, gate_total: float) -> dict:
    """The newest nightly as a shields.io endpoint badge: the slowest
    tier-4 selection's gate-set seconds against GATE_BUDGET, coloured as
    the page's budget bars are; the whole gate set's seconds, grey, where
    there are no selections."""
    if slowest is None:
        message, colour = f"gate set {gate_total:.0f} s", "lightgrey"
    else:
        share = slowest / GATE_BUDGET
        colour = "red" if share > 1 else "yellow" if share > 0.75 else "brightgreen"
        message = f"{slowest:.0f} s of {GATE_BUDGET:.0f} s"
    return {
        "schemaVersion": 1,
        "label": "push gate",
        "message": message,
        "color": colour,
    }


# What moved it: the newest comparisons open; the rest folded under one
# summary, so the page opens on the night's state rather than its history.
MOVES_SHOWN = 12
# A comparison's biggest moves shown; the rest folded under "N more".
MOVE_ROWS = 8
# The extra rules the timing pages add to COVERAGE_CSS.
TIMING_CSS = """\
:root{--c2:#d2a8ff}:root[data-theme=light]{--c2:#8250df}
.fill.gate{background:var(--accent)}.fill.all{background:var(--c2)}
.fill.muted{background:var(--muted)}
.scroll{overflow-x:auto}
.tile b small{font-size:.6em;color:var(--muted);font-weight:400}
.trend{margin:.5em 0 1em;background:var(--panel);border:1px solid var(--line);
border-radius:8px;padding:.6em .8em}
.trend svg{width:100%;height:auto;display:block}
.trend .grid{stroke:var(--line);stroke-width:1}
.trend .axis{fill:var(--muted);font-size:10px}
.trend .budget{stroke:var(--bad);stroke-width:1.5;stroke-dasharray:6 4}
.s polyline{stroke-width:2}.s circle{stroke:var(--panel);stroke-width:1}
.s.gate polyline{stroke:var(--accent)}.s.gate circle{fill:var(--accent)}
.s.all polyline{stroke:var(--c2)}.s.all circle{fill:var(--c2)}
.legend{display:flex;flex-wrap:wrap;gap:1em;color:var(--muted);font-size:.85em}
.key i{display:inline-block;width:1.2em;height:3px;margin-right:.4em;
vertical-align:middle;border-radius:2px}
.key.gate i{background:var(--accent)}.key.all i{background:var(--c2)}
.key.budget i{background:var(--bad)}
.sparks{display:grid;grid-template-columns:repeat(auto-fill,minmax(13em,1fr));
gap:.6em}
.spark{background:var(--panel);border:1px solid var(--line);border-radius:8px;
padding:.45em .7em}.spark div{display:flex;justify-content:space-between}
.spark small{font-size:.8em}
.spark svg{width:100%;height:2.4em;display:block;margin-top:.2em}
.spark polyline{stroke:var(--accent);stroke-width:1.5;
vector-effect:non-scaling-stroke}
.spark circle{fill:transparent}.spark circle:hover{fill:var(--accent)}
.move{background:var(--panel);border:1px solid var(--line);border-radius:8px;
padding:.5em .8em;margin:.6em 0}
.move h3{font-size:1em;margin:0;display:flex;flex-wrap:wrap;gap:.4em .8em;
align-items:baseline;font-weight:500}
.move table{margin:.4em 0}.move td{padding:.2em .5em}
.move td:first-child{white-space:normal;word-break:break-all}
.still{color:var(--muted);margin:.25em 0;font-size:.9em}
.pill{display:inline-block;font-size:.78em;padding:0 .5em;border-radius:1em;
border:1px solid var(--line);color:var(--muted)}
.pill.new{color:var(--good);border-color:var(--good)}
.pill.removed{color:var(--bad);border-color:var(--bad)}
.load{color:var(--warn)}
details>summary{cursor:pointer;color:var(--muted);margin:.3em 0}
.bin summary{color:var(--text)}
.bin{border-top:1px solid var(--line);padding:.2em 0}
.cases td:first-child{white-space:normal;word-break:break-all;
font:12px/1.4 ui-monospace,monospace}
.track.stack{display:flex}.track.stack .fill{border-radius:0}
.track.stack .fill:first-child{border-radius:4px 0 0 4px}
"""


def _commit_link(sha: str, url: str | None) -> str:
    """A commit's short SHA, linked to the commit under `url`."""
    e = html.escape
    code = f"<code>{e(sha[:12])}</code>"
    return f'<a href="{e(url)}/commit/{e(sha)}">{code}</a>' if url else code


def _crate_sums(binaries: dict[str, dict]) -> dict[str, dict]:
    """A night's `binaries` (timing_binaries) by crate: each crate's `gate`
    and `all` seconds, its `cases` and its `binaries`."""
    crates: dict[str, dict] = {}
    for name, row in binaries.items():
        c = crates.setdefault(
            row["package"], {"gate": 0.0, "all": 0.0, "binaries": {}, "cases": 0}
        )
        c["gate"] += row["gate"]
        c["all"] += row["all"]
        c["cases"] += row["count"]
        c["binaries"][name] = row
    return crates


def _newest_build(records: list[dict], preset: str) -> dict | None:
    """The record of the newest build that carries its crates, None where
    none does."""
    # The newest build's crates, of the nightly's preset where one has
    # them: a build for the other card compiles other kernels.
    built = sorted(
        (r for r in records if (r.get("build") or {}).get("crates")),
        key=lambda r: (r["preset"] == preset, r["started"]),
    )
    return built[-1] if built else None


def _timing_meta(now: dict, host: str, url: str | None) -> str:
    """The index's line under its heading: the newest nightly `now`, its
    card and its toolchain."""
    e = html.escape
    gpu = now.get("gpu") or {}
    tools = ", ".join(f"{k} {v}" for k, v in (now.get("toolchain") or {}).items())
    return (
        f'<p class="meta">{_commit_link(now["commit"], url)} · nightly of'
        f" {e(now['started'][:16].replace('T', ' '))}Z · {e(now['preset'])} on"
        f" the {e(str(gpu.get('name')))} · {e(host)} · driver"
        f" {e(str(gpu.get('driver')))}, {e(tools)}. A report: it gates"
        " nothing.</p>"
    )


def _timing_hero(
    crates: dict[str, dict],
    binaries: int,
    built: dict | None,
    picked: dict[str, tuple[int, float]],
) -> tuple[str, str]:
    """The index's tiles, and the badge's file (timing_badge) as text: the
    newest nightly's totals over its `crates` and `binaries` (their count),
    the build's seconds, and the slowest of `picked`, each selection's
    crates and gate-set seconds."""
    e = html.escape
    gate_total = sum(c["gate"] for c in crates.values())
    all_total = sum(c["all"] for c in crates.values())
    worst = max(picked.items(), key=lambda kv: kv[1][1]) if picked else None
    over = sum(1 for _, s in picked.values() if s > GATE_BUDGET)
    build_s = _build_seconds(built["build"]) if built else None
    tiles = [
        (_fmt_s(gate_total), "gate set, every crate"),
        (_fmt_s(all_total), "unskipped (nightly)"),
        ("-" if build_s is None else _fmt_s(build_s), "build, CMake + cargo"),
        (f"{sum(c['cases'] for c in crates.values())}", "cases"),
        (f"{binaries}", "test binaries"),
    ]
    if worst:
        share = 100.0 * worst[1][1] / GATE_BUDGET
        grade = "bad" if share > 100 else "warn" if share > 75 else "good"
        tiles.append(
            (
                f'<span class="{grade}">{share:.0f}%</span>'
                f" <small>{e(worst[0])}</small>",
                f"slowest push of {GATE_BUDGET:.0f} s; {over} over",
            )
        )
    badge = (
        json.dumps(
            timing_badge(worst[1][1] if worst else None, gate_total),
            separators=(",", ":"),
        )
        + "\n"
    )
    return f'<div class="hero">{_tiles(tiles)}</div>', badge


def _timing_budget(picked: dict[str, tuple[int, float]]) -> str:
    """ "Push gate budget": each selection of `picked` as a bar against
    GATE_BUDGET, slowest first."""
    e = html.escape
    top = max(*(s for _, s in picked.values()), GATE_BUDGET)
    rows = []
    for name, (n, s) in sorted(picked.items(), key=lambda kv: -kv[1][1]):
        share = 100.0 * s / GATE_BUDGET
        grade = "bad" if share > 100 else "warn" if share > 75 else "good"
        flr = 100.0 * GATE_BUDGET / top
        rows.append(
            f"<tr><td>{e(name)}</td>"
            f'<td class="bar"><div class="track"><div class="fill {grade}"'
            f' style="width:{100.0 * s / top:.1f}%"></div>'
            f'<div class="flr" style="left:{flr:.1f}%"'
            f' title="budget {GATE_BUDGET:.0f} s"></div></div></td>'
            f"<td>{n}</td><td>{s:.2f}</td>"
            f'<td class="{grade}">{share:.0f}%</td></tr>'
        )
    return (
        f'<h2>Push gate budget</h2><p class="muted">The gate-set seconds a'
        f" change to each crate costs (it and every dependent that links),"
        f" against the push gate's {GATE_BUDGET:.0f} s; the tick is the"
        " budget. Summed from the cases, so each binary's start and the"
        " card's setup are left out.</p>"
        '<div class="scroll"><table class="cov"><tr><th>a change to</th>'
        "<th></th><th>crates tested</th><th>gate set s</th>"
        f"<th>of {GATE_BUDGET:.0f} s</th></tr>{''.join(rows)}</table></div>"
    )


def _timing_now(crates: dict[str, dict], binaries: int, build_crates: dict) -> str:
    """ "Now": the newest nightly's per-crate table, slowest gate set first,
    with its totals."""
    e = html.escape
    gate_total = sum(c["gate"] for c in crates.values())
    all_total = sum(c["all"] for c in crates.values())
    top = max((c["gate"] for c in crates.values()), default=0.0)
    head = (
        "<tr><th>crate</th><th></th><th>gate set s</th><th>unskipped s</th>"
        "<th>binaries</th><th>cases</th><th>build s</th></tr>"
    )
    rows = []
    for name, c in sorted(crates.items(), key=lambda kv: (-kv[1]["gate"], kv[0])):
        b = build_crates.get(name)
        rows.append(
            f'<tr><td><a href="crates/{e(name)}.html">{e(name)}</a></td>'
            + _span(c["gate"], top, "gate", f"{c['gate']:.2f} s gate set")
            + f"<td>{c['gate']:.2f}</td><td>{c['all']:.2f}</td>"
            f"<td>{len(c['binaries'])}</td><td>{c['cases']}</td>"
            f"<td>{'-' if b is None else f'{b:.2f}'}</td></tr>"
        )
    rows.append(
        f'<tr class="total"><th>total</th><th></th><th>{gate_total:.2f}</th>'
        f"<th>{all_total:.2f}</th><th>{binaries}</th>"
        f"<th>{sum(c['cases'] for c in crates.values())}</th>"
        f"<th>{sum(build_crates.values()):.2f}</th></tr>"
    )
    return (
        '<h2>Now</h2><p class="muted">Per crate, slowest gate set first. Gate'
        " set: the cases the gates run, with <code>FREE_BREAKFAST_FAST_TESTS"
        '</code> set (every case the "Slow cases" list does not name);'
        " unskipped: every case, as the nightly runs them.</p>"
        f'<div class="scroll"><table class="cov">{head}{"".join(rows)}'
        "</table></div>"
    )


def _timing_build(built: dict | None, url: str | None) -> str:
    """The line under "Now" naming the build its build seconds are read
    from."""
    e = html.escape
    if built:
        b = built["build"]
        return (
            f'<p class="muted">Build: the {e(built["kind"])} of'
            f" {e(built['started'])} at {_commit_link(built['commit'], url)}"
            f" ({e(built['preset'])}, {e(b['mode'])}, wrapper"
            f" {e(str(b['wrapper']))}): CMake {b['cmake_seconds']:.1f} s,"
            f" <code>cargo test --no-run</code> {b['cargo_seconds']:.1f} s,"
            f" {b['compiled']} package(s) compiled and {b['fresh']} fresh.</p>"
        )
    return (
        '<p class="muted">Build: no record of this host carries a build\'s crates.</p>'
    )


def _timing_crate(
    name: str, c: dict, b: float | None, now: dict, slow: set[str], url: str | None
) -> str:
    """`crates/<name>.html`: crate `name`'s binaries in the newest nightly
    `now` (`c`, _crate_sums' row), slowest first, each opening to its cases;
    `b` is its build's seconds."""
    e = html.escape
    bins = sorted(c["binaries"].items(), key=lambda kv: -kv[1]["all"])
    btop = max((row["all"] for _, row in bins), default=0.0)
    table = "".join(
        f"<tr><td><code>{e(binary)}</code></td>"
        + _stack(row["gate"], row["all"], btop)
        + f"<td>{row['gate']:.2f}</td><td>{row['all']:.2f}</td>"
        f"<td>{row['count']}</td></tr>"
        for binary, row in bins
    )
    out = []
    for binary, row in bins:
        ctop = max(row["cases"].values(), default=0.0)
        cases = "".join(
            f"<tr><td>{e(n)}</td>"
            + _span(
                s,
                ctop,
                "all" if n.rsplit("::", 1)[-1] in slow else "gate",
            )
            + f"<td>{s:.2f}</td><td>"
            + (
                '<span class="pill">nightly only</span>'
                if n.rsplit("::", 1)[-1] in slow
                else ""
            )
            + "</td></tr>"
            for n, s in sorted(row["cases"].items(), key=lambda kv: -kv[1])
        )
        out.append(
            f'<details class="bin"><summary><code>{e(binary)}</code>:'
            f" {row['gate']:.2f} s gate set, {row['all']:.2f} s unskipped,"
            f" {row['count']} case(s)</summary>"
            f'<div class="scroll"><table class="cases">{cases}</table></div>'
            "</details>"
        )
    return _page(
        name,
        1,
        _header(e(name), '<a href="../index.html">timing</a> / ' + e(name))
        + f'<p class="meta">{_commit_link(now["commit"], url)} · nightly of'
        f" {e(now['started'][:16].replace('T', ' '))}Z, binaries slowest"
        " first.</p>"
        + _tiles(
            [
                (_fmt_s(c["gate"]), "gate set"),
                (_fmt_s(c["all"]), "unskipped"),
                ("-" if b is None else _fmt_s(b), "build"),
                (f"{len(c['binaries'])}", "binaries"),
                (f"{c['cases']}", "cases"),
            ]
        )
        + "<h2>Binaries</h2>"
        + '<div class="legend"><span class="key gate"><i></i>gate set</span>'
        '<span class="key all"><i></i>nightly only</span></div>'
        + '<div class="scroll"><table class="cov"><tr><th>binary</th>'
        "<th></th><th>gate set s</th><th>unskipped s</th>"
        f"<th>cases</th></tr>{table}</table></div>"
        + "<h2>Cases</h2>"
        + '<p class="muted">Each binary opens to its cases, slowest first;'
        " a case the gates skip is marked nightly only.</p>" + "".join(out),
    )


def _timing_over_time(
    nights: list[dict], now: dict | None, crates: dict[str, dict], slow: set[str]
) -> str:
    """ "Over time": a chart a night of the gate set's total and the
    build's, and a small one of each of `crates`."""
    e = html.escape
    # Over time: one point a night, of the newest nightly's preset.
    series = [r for r in nights if now and r["preset"] == now["preset"]]
    charts = []
    if series:
        per = [timing_binaries(r, slow) for r in series]
        label = [f"{r['started'][:10]} {r['commit'][:12]}" for r in series]
        charts.append(
            _trend(
                [
                    (
                        "gate set, every crate",
                        "gate",
                        [sum(b["gate"] for b in p.values()) for p in per],
                    ),
                    (
                        "build, CMake and cargo",
                        "all",
                        [_build_seconds(r.get("build")) for r in series],
                    ),
                ],
                label,
            )
        )
        sparks = []
        for name in sorted(crates, key=lambda n: (-crates[n]["gate"], n)):
            sparks.append(
                _spark(
                    name,
                    f"crates/{e(name)}.html",
                    label,
                    [
                        sum(b["gate"] for b in p.values() if b["package"] == name)
                        for p in per
                    ],
                )
            )
        charts.append(
            '<h3>Each crate\'s gate set</h3><div class="sparks">'
            + "".join(sparks)
            + "</div>"
        )
    return "<h2>Over time</h2>" + (
        f'<p class="muted">The {e(now["preset"])} nightlies of this host, one'
        " point a night; hover a point for its date, commit and seconds.</p>"
        + "".join(charts)
        if charts
        else "<p>No nightly yet.</p>"
    )


def _timing_pairs(records: list[dict]) -> list[tuple[dict, dict]]:
    """Each two consecutive `records` of one kind and preset, newest
    first."""
    # What moved it: consecutive records of one kind and one preset; a push
    # the store answered whole ran nothing to compare, and is passed over.
    timed = [
        r
        for r in records
        if r["kind"] != "push" or (r.get("tier4") or {}).get("crates")
    ]
    pairs = []
    for kind in KINDS:
        for preset in sorted({r["preset"] for r in timed if r["kind"] == kind}):
            run = [r for r in timed if r["kind"] == kind and r["preset"] == preset]
            pairs += list(itertools.pairwise(run))
    return sorted(pairs, key=lambda p: p[1]["started"], reverse=True)


def _timing_comparison(
    old: dict,
    new: dict,
    slow: set[str],
    log: Callable[[str, str], list[str] | None] | None,
    url: str | None,
) -> str:
    """One comparison of "What moved it": what timing_moves finds between
    records `old` and `new`, the environment's changes and the commits
    between."""
    e = html.escape
    m = timing_moves(old, new, slow)
    rng = f"{old['commit'][:12]}..{new['commit'][:12]}"
    link = (
        f'<a href="{e(url)}/compare/{e(old["commit"])}...{e(new["commit"])}">'
        f"<code>{e(rng)}</code></a>"
        if url
        else f"<code>{e(rng)}</code>"
    )
    rows = [
        f'<tr><td><span class="pill">{kind}</span> <code>{e(k)}</code></td>'
        f"<td>{a:.2f} s to {b:.2f} s</td><td>{_delta(a, b)}</td></tr>"
        for kind, moved in (("binary", m["binaries"]), ("case", m["cases"]))
        for k, a, b in sorted(moved, key=lambda r: -abs(r[2] - r[1]))
    ]
    rows += [
        f'<tr><td><span class="pill {kind}">{kind}</span> <code>{e(k)}</code>'
        + (f" ({n} cases)" if n > 1 else "")
        + f"</td><td>{s:.2f} s</td><td></td></tr>"
        for kind, items in (("new", m["new"]), ("removed", m["removed"]))
        for k, s, n in items
    ]
    notes = [f'<span class="pill">{e(x)}</span>' for x in _environment(old, new)]
    if m["load"]:
        notes.append(
            f'<span class="load">load: the total moved x{m["load"]:.2f}'
            f" ({m['total'][0]:.1f} s to {m['total'][1]:.1f} s) and every"
            " binary with it; not a change</span>"
        )
    commits = log(old["commit"], new["commit"]) if log else None
    listed = (
        ""
        if commits is None
        else f"<details><summary>{len(commits)} commit(s)</summary><ul>"
        + "".join(
            f"<li>{_commit_link(sha, url)} {e(subject)}</li>"
            for sha, _, subject in (c.partition(" ") for c in commits)
        )
        + "</ul></details>"
    )
    title = (
        f'<span class="pill">{e(new["kind"])} {e(new["preset"])}</span>'
        f" {e(old['started'][:16].replace('T', ' '))} to"
        f" {e(new['started'][:16].replace('T', ' '))} {link}"
    )
    a, b = m["total"]
    if rows or notes:
        return (
            f'<div class="move"><h3>{title}'
            + (f" <span>{_delta(a, b)}</span>" if a or b else "")
            + "</h3>"
            + (f"<p>{' '.join(notes)}</p>" if notes else "")
            + (
                f'<div class="scroll"><table>{"".join(rows[:MOVE_ROWS])}</table></div>'
                if rows
                else ""
            )
            + (
                f"<details><summary>{len(rows) - MOVE_ROWS} more</summary>"
                f'<div class="scroll"><table>{"".join(rows[MOVE_ROWS:])}</table>'
                "</div></details>"
                if len(rows) > MOVE_ROWS
                else ""
            )
            + listed
            + "</div>"
        )
    return f'<div class="still">{title} · nothing moved{listed}</div>'


def _timing_moved(out: list[str]) -> str:
    """ "What moved it": the comparisons `out`, newest first, the
    MOVES_SHOWN newest open."""
    shown, older = out[:MOVES_SHOWN], out[MOVES_SHOWN:]
    return (
        '<h2>What moved it</h2><p class="muted">Each two consecutive records of'
        " one kind and preset, newest first: every binary and case whose time"
        f" changed by more than {100 * MOVED_RATIO:.0f}% and {MOVED_SECONDS:.0f} s,"
        " new and removed ones (a binary that came or went whole is one line), the"
        " driver and toolchain where they changed, and the commits between. A push"
        " is compared over the crates both pushes ran.</p>"
        + ("".join(shown) or "<p>No two records yet.</p>")
        + (
            f"<details><summary>{len(older)} older comparison(s)</summary>"
            + "".join(older)
            + "</details>"
            if older
            else ""
        )
    )


def timing_pages(
    records: list[dict],
    testing_md: str,
    host: str,
    selections: dict[str, list[str]] | None = None,
    log: Callable[[str, str], list[str] | None] | None = None,
    url: str | None = None,
) -> dict[str, str]:
    """The timing page from `host`'s `records` (timing_records), each
    page's path under TIMING_DIR to its text. `index.html` holds the
    newest nightly's totals as tiles, each tier-4 selection in
    `selections` (a crate to the crates a change to it tests) as a bar
    against GATE_BUDGET, "Now" (the newest nightly's per-crate gate-set
    and unskipped seconds, binaries, cases and build seconds, with their
    totals), "Over time" (a chart a night of the gate set's total and the
    build's, and a small one of each crate's) and "What moved it"
    (timing_moves for each consecutive pair of one kind and preset, newest
    first, the MOVES_SHOWN newest open and MOVE_ROWS moves of each, with
    `log(old, new)`'s `git log --oneline old..new`, None when git cannot
    say). `crates/<crate>.html`
    lists a crate's binaries in the newest nightly, slowest first, each
    opening to its cases, slowest first. `url` is the repository's web
    address, which links each commit."""
    slow = slow_case_list(testing_md)[0]
    e = html.escape
    nights = [r for r in records if r["kind"] == "nightly"]
    now = nights[-1] if nights else None
    pages = {"style.css": COVERAGE_CSS + TIMING_CSS}
    body = [_header("Test and build time", _nav("timing"))]
    crates: dict[str, dict] = {}
    if now is None:
        body.append(
            f'<p class="meta">{e(host)}. A report: it gates nothing.</p>'
            "<h2>Now</h2><p>No nightly record of this host carries case times.</p>"
        )
    else:
        binaries = timing_binaries(now, slow)
        crates = _crate_sums(binaries)
        built = _newest_build(records, now["preset"])
        build_crates = built["build"]["crates"] if built else {}
        body.append(_timing_meta(now, host, url))
        picked = {
            name: (len(p), sum(crates.get(c, {}).get("gate", 0.0) for c in p))
            for name, p in (selections or {}).items()
        }
        hero, pages[TIMING_BADGE] = _timing_hero(crates, len(binaries), built, picked)
        body.append(hero)
        if picked:
            body.append(_timing_budget(picked))
        body.append(_timing_now(crates, len(binaries), build_crates))
        body.append(_timing_build(built, url))
        for name, c in crates.items():
            pages[f"crates/{name}.html"] = _timing_crate(
                name, c, build_crates.get(name), now, slow, url
            )
    body.append(_timing_over_time(nights, now, crates, slow))
    body.append(
        _timing_moved(
            [
                _timing_comparison(old, new, slow, log, url)
                for old, new in _timing_pairs(records)
            ]
        )
    )
    pages["index.html"] = _page("free-breakfast timing", 0, "".join(body))
    return pages
