"""Each Hessian step's gpu0 device spans, out of the traces `spans.patch` prints.

    python extract.py spans.json <case>=<trace> ...

A span that stands for a nested layout is opened where that layout fills it.
Fails if a step's spans do not follow one another at 64-byte alignment or do
not end at the bytes the step declares.
"""

import json
import sys
from pathlib import Path


def short(frames):
    out = []
    for f in frames:
        f = (
            f.rsplit(":", 1)[0]
            .replace("/gpu/src/", "/")
            .replace("steps/src/steps/", "steps/")
            .replace("steps/src/", "steps/")
        )
        if not out or out[-1] != f:
            out.append(f)
    return "<".join(out[:6])


def align(n):
    return (n + 63) // 64 * 64


def steps(path):
    cur = None
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("SCRATCH"):
            _, s, g, k, b = line.split()
            if g == "0" and k == "Device":
                cur = out[s] = {"bytes": int(b), "rows": []}
            else:
                cur = None
        elif line.startswith("SPAN") and cur is not None:
            f = line.split()
            cur["rows"].append((int(f[1]), int(f[2]), int(f[3]), short(f[4:])))
    return out


def leaves(rows, i, d):
    res = []
    while i < len(rows) and rows[i][0] >= d:
        _, o, b, s = rows[i]
        j = i + 1
        if j < len(rows) and rows[j][0] > d:
            sub, j = leaves(rows, j, d + 1)
            end = max(o2 + b2 for o2, b2, _ in sub)
            res += (
                [(o + o2, b2, s2 + "<" + s.split("<")[0]) for o2, b2, s2 in sub]
                if end == b
                else [(o, b, s)]
            )
        else:
            res.append((o, b, s))
        i = j
    return res, i


if __name__ == "__main__":
    data = {}
    for case, path in (a.split("=") for a in sys.argv[2:]):
        data[case] = {}
        for s, v in steps(path).items():
            if "hessian" not in s and s != "nevpt2_eigenvector_response":
                continue
            if s in ("hessian_shell",):
                continue
            ls, _ = leaves(v["rows"], 0, 0)
            if not ls:
                ls = [(0, v["bytes"], "unattributed")]
            off = 0
            spans = []
            for o, b, site in ls:
                assert o == align(off), (case, s, o, off, site)
                off = o + b
                if spans and spans[-1][0] == site and spans[-1][1] == b:
                    spans[-1][2] += 1
                else:
                    spans.append([site, b, 1])
            assert off == v["bytes"], (case, s, off, v["bytes"])
            data[case][s] = spans
    sites = sorted({r[0] for c in data.values() for s in c.values() for r in s})
    at = {s: i for i, s in enumerate(sites)}
    for c in data.values():
        for s in c:
            c[s] = [[at[r[0]], r[1], r[2]] for r in c[s]]
    Path(sys.argv[1]).write_text(
        json.dumps({"sites": sites, "cases": data}, separators=(",", ":")) + "\n"
    )
    for c, v in data.items():
        print(c, {s: len(x) for s, x in v.items()})
