"""The coverage badge and report: the pages rendered from a run's
coverage.lcov, and their publication on the `badges` branch.
"""

from __future__ import annotations

import html
import json
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from .branch import _git, _git_env
from .record import MetricsError

# The README's coverage badge (docs/testing.md, "Coverage"): shields.io's
# endpoint badge reads BADGE_FILE on BADGE_BRANCH through
# raw.githubusercontent.com. The branch is an orphan of one commit, replaced
# by each night's, so it never grows; `metrics` itself stays on this box.
BADGE_BRANCH = "badges"
BADGE_FILE = "coverage.json"
# shields.io's colours, by line coverage; the first bar met wins.
BADGE_COLOURS = ((95.0, "brightgreen"), (90.0, "green"), (80.0, "yellow"))


def coverage_badge(record: dict) -> dict:
    """A coverage record's total as a shields.io endpoint badge."""
    lines = record["lines"]
    pct = 100.0 * lines["covered"] / lines["count"] if lines["count"] else 0.0
    colour = next((c for bar, c in BADGE_COLOURS if pct >= bar), "red")
    return {
        "schemaVersion": 1,
        "label": "coverage",
        "message": f"{pct:.1f}%",
        "color": colour,
    }


# The night's report, published under COVERAGE_DIR on BADGE_BRANCH
# beside the badge and served by docs.yml at the Pages site's /coverage/:
# a per-crate index, a page per crate listing its files, and a page per
# file with its lines, all read from the coverage run's coverage.lcov, so
# the page agrees with the table, the record and the floors.
COVERAGE_DIR = "coverage"
# Where test and build time goes, and which commits moved it
# (docs/testing.md, "Metrics"), published under TIMING_DIR on BADGE_BRANCH
# beside the coverage report and served by docs.yml at the site's /timing/.
TIMING_DIR = "timing"
# Dark by default, and light by the toggle every page carries (_page), the
# choice kept in localStorage. The timing page shares it (timing_pages).
COVERAGE_CSS = """\
:root{color-scheme:dark;--bg:#0f1117;--panel:#171a22;--line:#272c38;
--text:#e3e6eb;--muted:#8b93a1;--accent:#6ea8fe;--good:#3fb950;--warn:#d29922;
--bad:#f85149;--hit:rgba(63,185,80,.14);--miss:rgba(248,81,73,.18)}
:root[data-theme=light]{color-scheme:light;--bg:#f6f7f9;--panel:#fff;
--line:#dde1e7;--text:#1f2328;--muted:#656d76;--accent:#0969da;--good:#1a7f37;
--warn:#9a6700;--bad:#cf222e;--hit:#dafbe1;--miss:#ffebe9}
*{box-sizing:border-box}
body{font:14px/1.45 system-ui,sans-serif;margin:0 auto;max-width:72em;
padding:1em 1.25em 3em;color:var(--text);background:var(--bg)}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:1.5em;margin:.2em 0}h2{font-size:1.1em;margin:1.6em 0 .6em}
.top{display:flex;align-items:center;justify-content:space-between;gap:1em}
.theme{font:inherit;color:var(--muted);background:var(--panel);cursor:pointer;
border:1px solid var(--line);border-radius:6px;padding:.25em .7em}
.crumbs,.meta,.muted{color:var(--muted)}.crumbs{margin:0}
.hero{display:flex;flex-wrap:wrap;gap:1.5em;align-items:center;margin:1em 0}
.ring{width:9em;height:9em}.ring .track{stroke:var(--line)}
.ring text{fill:var(--text);font-size:7.5px;font-weight:600}
.ring .sub{fill:var(--muted);font-size:3.6px;font-weight:400}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(9.5em,1fr));
gap:.75em;flex:1;min-width:18em}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:8px;
padding:.6em .8em}.tile b{display:block;font-size:1.4em}
.tile span{color:var(--muted);font-size:.85em}
.tile b .bad{color:var(--bad)}.tile b .good{color:var(--good)}
table{border-collapse:collapse;width:100%}
td,th{padding:.35em .6em;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}
th{color:var(--muted);font-weight:500;border-bottom:1px solid var(--line)}
.cov tr+tr td{border-top:1px solid var(--line)}
.cov tr.total th{color:var(--text);font-weight:600;border-top:2px solid var(--line)}
td.bar{width:45%;min-width:8em}
.track{position:relative;height:.7em;background:var(--line);border-radius:4px}
.fill{height:100%;border-radius:4px}
.flr{position:absolute;top:-.25em;bottom:-.25em;width:2px;background:var(--text)}
.muted{color:var(--muted)}.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.fill.good,.ring .good{background:var(--good);stroke:var(--good)}
.fill.warn,.ring .warn{background:var(--warn);stroke:var(--warn)}
.fill.bad,.ring .bad{background:var(--bad);stroke:var(--bad)}
.below{font-weight:600}
pre{margin:0;font:12px/1.4 ui-monospace,monospace}
.src{width:auto;min-width:100%}
.src td{padding:0 .6em;text-align:left;vertical-align:top}
.src td.n,.src td.c{text-align:right;color:var(--muted);user-select:none}
tr.hit{background:var(--hit)}tr.miss{background:var(--miss)}
"""
_THEME = (
    "<script>(function(){var t=localStorage.getItem('fb-theme');"
    "if(t)document.documentElement.dataset.theme=t})();"
    "function fbTheme(){var r=document.documentElement,"
    "t=r.dataset.theme==='light'?'dark':'light';r.dataset.theme=t;"
    "localStorage.setItem('fb-theme',t)}</script>"
)


def _nav(here: str) -> str:
    """The two reports' indexes link each other: siblings on the Pages
    site, under COVERAGE_DIR and TIMING_DIR; `here` is the one shown."""
    return " · ".join(
        f"<b>{label}</b>" if d == here else f'<a href="../{d}/">{label}</a>'
        for d, label in (("coverage", "coverage"), ("timing", "test and build time"))
    )


_TOGGLE = (
    '<button class="theme" onclick="fbTheme()" title="dark or light">theme</button>'
)


def _lcov_lines(text: str) -> dict[str, tuple[int, int, dict[int, int]]]:
    """An LCOV report's (lines found, lines hit, each DA line's count) per source
    file, a file named twice summed as test.py's lcov_files sums it."""
    files: dict[str, tuple[int, int, dict[int, int]]] = {}
    name = None
    found = hit = 0
    da: dict[int, int] = {}
    for line in text.splitlines():
        if line.startswith("SF:"):
            name, found, hit, da = line[3:], 0, 0, {}
        elif name is None:
            continue
        elif line.startswith("DA:"):
            number, count = (int(f) for f in line[3:].split(",")[:2])
            da[number] = da.get(number, 0) + count
        elif line.startswith("LF:"):
            found = int(line[3:])
        elif line.startswith("LH:"):
            hit = int(line[3:])
        elif line == "end_of_record":
            old = files.get(name, (0, 0, {}))
            merged = dict(old[2])
            for n, c in da.items():
                merged[n] = merged.get(n, 0) + c
            files[name] = (old[0] + found, old[1] + hit, merged)
            name = None
    return files


def _pct(covered: int, count: int) -> str:
    return f"{100.0 * covered / count:.1f}%" if count else "-"


def _grade(covered: int, count: int) -> str:
    """The badge's bands (BADGE_COLOURS) as the page's three classes, and
    `muted` for a crate or file with no lines to count."""
    if not count:
        return "muted"
    pct = 100.0 * covered / count
    return "good" if pct >= 90.0 else "warn" if pct >= 80.0 else "bad"


def _bar(covered: int, count: int, floor: float | None = None) -> str:
    """A horizontal bar of `covered` over `count`, with a tick at `floor`,
    red when it falls short of it."""
    pct = 100.0 * covered / count if count else 0.0
    short = floor is not None and count > 0 and pct < floor
    grade = "bad" if short else _grade(covered, count)
    tick = (
        f'<div class="flr" style="left:{floor:.1f}%" title="floor {floor:.1f}%"></div>'
        if floor is not None
        else ""
    )
    return (
        f'<td class="bar"><div class="track"><div class="fill'
        f' {grade}" style="width:{pct:.1f}%"></div>{tick}'
        "</div></td>"
    )


def _ring(covered: int, count: int, caption: str) -> str:
    """A donut of `covered` over `count`, its percentage in the middle."""
    pct = 100.0 * covered / count if count else 0.0
    return (
        '<svg class="ring" viewBox="0 0 42 42" role="img">'
        f"<title>{_pct(covered, count)} of lines covered</title>"
        '<circle class="track" cx="21" cy="21" r="15.9" fill="none"'
        ' stroke-width="4"/>'
        f'<circle class="{_grade(covered, count)}" cx="21" cy="21" r="15.9"'
        ' fill="none" stroke-width="4" stroke-linecap="round" pathLength="100"'
        f' stroke-dasharray="{pct:.2f} 100" transform="rotate(-90 21 21)"/>'
        f'<text x="21" y="22" text-anchor="middle">{_pct(covered, count)}</text>'
        f'<text class="sub" x="21" y="29" text-anchor="middle">'
        f"{html.escape(caption)}</text></svg>"
    )


def _tiles(tiles: list[tuple[str, str]]) -> str:
    return (
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><b>{value}</b><span>{label}</span></div>'
            for value, label in tiles
        )
        + "</div>"
    )


def _page(title: str, depth: int, body: str) -> str:
    css = "../" * depth + "style.css"
    return (
        '<!doctype html><html lang="en" data-theme="dark"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f'<link rel="stylesheet" href="{css}">{_THEME}'
        f"<title>{html.escape(title)}</title><body>{body}</body></html>\n"
    )


def _header(title: str, crumbs: str = "") -> str:
    """A page's heading with the theme toggle, under its breadcrumbs."""
    return (
        f'<p class="crumbs">{crumbs}</p>' if crumbs else ""
    ) + f'<div class="top"><h1>{title}</h1>{_TOGGLE}</div>'


def _coverage_files(
    record: dict, lcov: str, root: Path, members: dict[str, str]
) -> dict[str, dict[str, tuple[int, int, dict[int, int]]]]:
    """Each of `record`'s crates with its files of `lcov`, a file's path
    under `root` to its _lcov_lines row. Raises MetricsError when a crate's
    totals differ from the record's."""
    crates: dict[str, dict[str, tuple[int, int, dict[int, int]]]] = {
        name: {} for name in record["crates"]
    }
    for path, row in _lcov_lines(lcov).items():
        try:
            rel = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            continue
        owner = max((d for d in members if rel.startswith(d)), key=len, default=None)
        if owner is not None and members[owner] in crates:
            crates[members[owner]][rel] = row
    for name, files in crates.items():
        got = {
            "count": sum(f[0] for f in files.values()),
            "covered": sum(f[1] for f in files.values()),
        }
        if got != record["crates"][name]:
            raise MetricsError(
                f"{name}: the report counts {got}, the record {record['crates'][name]}"
            )
    return crates


def _floor_bar(entry: dict | None) -> float | None:
    """The floor a crate's bar is ticked at, from its `entry` of the floors;
    None for no entry and for an exempt one."""
    return None if entry is None or "exempt" in entry else entry["floor"]


def _floor_text(entry: dict | None) -> str:
    """A floors `entry` as the page prints it."""
    if entry is None:
        return "-"
    return "exempt" if "exempt" in entry else f"{entry['floor']:.1f}%"


def _below(row: dict, entry: dict | None) -> bool:
    """Whether `row`, a crate's `{count, covered}`, is under its floor."""
    at = _floor_bar(entry)
    return (
        at is not None
        and row["count"] > 0
        and (100.0 * row["covered"] / row["count"] < at)
    )


def _coverage_index(record: dict, files: int, floors: dict | None) -> str:
    """`index.html`: the record's commit and date, the total as a ring with
    its tiles (`files`, how many the report places), and the per-crate
    table, lowest first."""

    def ratio(row: dict) -> float:
        return row["covered"] / row["count"] if row["count"] else 1.0

    e = html.escape
    commit = record["commit"]
    when = record["started"][:16].replace("T", " ")
    stamp = (
        f'<p class="meta"><code title="{e(commit)}">{e(commit[:12])}</code>'
        f" &middot; {e(when)} UTC &middot; nightly on"
        f" {e(record['backend'])} ({e(record['preset'])})</p>"
    )
    crate_floors = (floors or {}).get("crates", {})
    head = (
        "<tr><th>crate</th><th></th><th>covered/lines</th><th>%</th><th>floor</th></tr>"
    )
    rows = []
    for name, row in sorted(record["crates"].items(), key=lambda x: ratio(x[1])):
        entry = crate_floors.get(name)
        short = _below(row, entry)
        grade = "bad" if short else _grade(row["covered"], row["count"])
        mark = " below" if short else ""
        rows.append(
            f'<tr><td><a href="crates/{e(name)}.html">{e(name)}</a></td>'
            f"{_bar(row['covered'], row['count'], _floor_bar(entry))}"
            f"<td>{row['covered']}/{row['count']}</td>"
            f'<td class="{grade}{mark}">{_pct(row["covered"], row["count"])}</td>'
            f"<td>{_floor_text(entry)}</td></tr>"
        )
    total = record["lines"]
    entry = (floors or {}).get("total")
    rows.append(
        f'<tr class="total"><th>total</th><th></th>'
        f"<th>{total['covered']}/{total['count']}</th>"
        f"<th>{_pct(total['covered'], total['count'])}</th>"
        f"<th>{_floor_text(entry)}</th></tr>"
    )
    short = sum(_below(r, crate_floors.get(n)) for n, r in record["crates"].items())
    tiles = _tiles(
        [
            (f"{total['covered']:,}", "lines covered"),
            (f"{total['count'] - total['covered']:,}", "lines missed"),
            (str(len(record["crates"])), "crates"),
            (str(files), "files"),
            (
                f'<span class="{"bad" if short else "good"}">{short}</span>',
                "crates below their floor",
            ),
        ]
    )
    return _page(
        "free-breakfast coverage",
        0,
        _header("free-breakfast coverage", _nav("coverage"))
        + stamp
        + '<section class="hero">'
        + _ring(total["covered"], total["count"], f"floor {_floor_text(entry)}")
        + tiles
        + "</section><h2>By crate</h2>"
        + f'<table class="cov">{head}{"".join(rows)}</table>',
    )


def _coverage_crate(
    name: str,
    files: dict[str, tuple[int, int, dict[int, int]]],
    row: dict,
    entry: dict | None,
) -> str:
    """`crates/<name>.html`: crate `name`'s `files`, lowest first, each with
    its bar, under the crate's total (`row`) and its floor (`entry`)."""
    e = html.escape
    lines = [
        f'<tr><td><a href="../files/{e(rel)}.html">{e(rel)}</a></td>'
        f"{_bar(hit, found)}<td>{hit}/{found}</td>"
        f'<td class="{_grade(hit, found)}">{_pct(hit, found)}</td></tr>'
        for rel, (found, hit, _) in sorted(
            files.items(), key=lambda x: (x[1][1] / x[1][0] if x[1][0] else 1, x[0])
        )
    ]
    return _page(
        name,
        1,
        _header(e(name), '<a href="../index.html">coverage</a> / ' + e(name))
        + '<section class="hero">'
        + _ring(row["covered"], row["count"], f"floor {_floor_text(entry)}")
        + _tiles(
            [
                (f"{row['covered']:,}", "lines covered"),
                (f"{row['count'] - row['covered']:,}", "lines missed"),
                (str(len(files)), "files"),
            ]
        )
        + "</section><h2>By file</h2>"
        '<table class="cov"><tr><th>file</th><th></th><th>covered/lines</th>'
        f"<th>%</th></tr>{''.join(lines)}</table>",
    )


def _coverage_file(
    name: str, rel: str, row: tuple[int, int, dict[int, int]], source: list[str]
) -> str:
    """`files/<rel>.html`: the lines of `source`, crate `name`'s file `rel`,
    each counted line of `row` marked hit or missed with its count."""
    e = html.escape
    found, hit, da = row
    last = max([len(source), *da])
    out = []
    for n in range(1, last + 1):
        code = e(source[n - 1]) if n <= len(source) else ""
        if n in da:
            cls, count = ("hit" if da[n] else "miss"), str(da[n])
        else:
            cls, count = "", ""
        out.append(
            f'<tr class="{cls}"><td class="n">{n}</td><td class="c">{count}'
            f"</td><td><pre>{code}</pre></td></tr>"
        )
    depth = 1 + rel.count("/")
    up = "../" * depth
    return _page(
        rel,
        depth,
        _header(
            e(rel),
            f'<a href="{up}index.html">coverage</a> / <a href="{up}crates/'
            f'{e(name)}.html">{e(name)}</a>',
        )
        + f'<p class="meta">{hit}/{found} lines,'
        f' <span class="{_grade(hit, found)}">{_pct(hit, found)}</span></p>'
        + ("" if source else "<p>The source could not be read.</p>")
        + f'<table class="src">{"".join(out)}</table>',
    )


def coverage_pages(
    record: dict,
    lcov: str,
    root: Path,
    members: dict[str, str],
    floors: dict | None,
    read: Callable[[str], str] | None = None,
) -> dict[str, str]:
    """The night's HTML report from `lcov` (coverage.lcov's text): each
    page's path under COVERAGE_DIR to its text. `index.html` is the
    record's commit and date, the total as a ring with its tiles, and the
    per-crate table, lowest first (a bar against the floor from `floors`,
    test.py's coverage_floors, or none, covered over lines, the percentage
    and the floor); `crates/<name>.html` a crate's files, lowest first,
    each with its bar; and `files/<path>.html` a file's source (`read`,
    its path to its text; the file on disk by default), each counted line
    marked hit or missed with its count. A file belongs to the member
    (`members`, its directory relative to `root` with a trailing slash, to
    its name) whose directory holds it, as test.py's coverage_table places
    it. Raises MetricsError when a crate's totals differ from the
    record's."""
    read = read or (lambda p: Path(p).read_text())
    crates = _coverage_files(record, lcov, root, members)
    crate_floors = (floors or {}).get("crates", {})
    pages = {
        "style.css": COVERAGE_CSS,
        "index.html": _coverage_index(
            record, sum(len(f) for f in crates.values()), floors
        ),
    }
    for name, files in crates.items():
        pages[f"crates/{name}.html"] = _coverage_crate(
            name, files, record["crates"][name], crate_floors.get(name)
        )
        for rel, row in files.items():
            try:
                source = read(str(Path(root) / rel)).splitlines()
            except (OSError, UnicodeDecodeError):
                source = []
            pages[f"files/{rel}.html"] = _coverage_file(name, rel, row, source)
    return pages


def publish_badge(
    record: dict,
    repo: Path,
    remote: str = "origin",
    pages: dict[str, str] | None = None,
) -> str:
    """Force-push `record`'s badge (coverage_badge) to BADGE_BRANCH on
    `remote` as a parentless commit holding BADGE_FILE and, under
    COVERAGE_DIR, `pages` (coverage_pages), beside the branch's TIMING_DIR
    as it was (publish_pages). The commit's SHA."""
    files = {
        BADGE_FILE: json.dumps(coverage_badge(record), separators=(",", ":")) + "\n",
        **{f"{COVERAGE_DIR}/{p}": text for p, text in (pages or {}).items()},
    }
    message = (
        f"badges: coverage {coverage_badge(record)['message']}"
        f" at {record['commit'][:12]}"
    )
    return publish_pages(files, (TIMING_DIR,), message, repo, remote)


def publish_pages(
    files: dict[str, str],
    keep: tuple[str, ...],
    message: str,
    repo: Path,
    remote: str = "origin",
) -> str:
    """Force-push `files` (each path to its text) to BADGE_BRANCH on
    `remote` as one parentless commit, with the entries of the branch's
    commit there now that lie under `keep` (a file, or a directory's
    whole tree) carried over, so the branch stays one commit and one
    publisher does not drop another's. Built with plumbing through a
    throwaway index, so no worktree, index or ref of `repo` changes. The
    commit's SHA."""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(_git_env(), GIT_INDEX_FILE=str(Path(tmp) / "index"))
        paths = sorted(files)
        staged = []
        for i, path in enumerate(paths):
            staged.append(Path(tmp) / f"{i}")
            staged[-1].write_text(files[path])

        def git(*args: str, stdin: str | None = None) -> str:
            proc = subprocess.run(
                ["git", "-C", str(repo), *args],
                input=stdin,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise MetricsError(f"git {args[0]}: {proc.stderr.strip()}")
            return proc.stdout

        info = ""
        head = git("ls-remote", remote, f"refs/heads/{BADGE_BRANCH}").split()
        if head and keep:
            git("fetch", "--quiet", "--no-write-fetch-head", remote, head[0])
            for line in git("ls-tree", "-r", "--full-tree", head[0]).splitlines():
                path = line.split("\t", 1)[1]
                if path not in files and any(
                    path == k or path.startswith(f"{k}/") for k in keep
                ):
                    info += line + "\n"
        names = "".join(f"{s}\n" for s in staged)
        blobs = git("hash-object", "-w", "--stdin-paths", stdin=names).split()
        info += "".join(f"100644 {b}\t{p}\n" for b, p in zip(blobs, paths, strict=True))
        git("update-index", "--add", "--index-info", stdin=info)
        tree = git("write-tree").strip()
    sha = _git(repo, "commit-tree", tree, "-m", message).stdout.strip()
    _git(repo, "push", "--force", "--quiet", remote, f"{sha}:refs/heads/{BADGE_BRANCH}")
    return sha
