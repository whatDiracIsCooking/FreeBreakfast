#!/usr/bin/env python3
"""A by-thread CPU sampler that needs no privilege (#6014), for a box
where `perf` cannot sample (`perf_event_paranoid` 4, no `perf` binary).

`threads.py record <out.jsonl> -- <cmd…>` runs `<cmd>` and, every
`--every` seconds, reads `/proc/<pid>/task/<tid>/stat` of each
`free-breakfast` process under it: each thread's name, state and its
user and system CPU time. It reads another process's `/proc` files, so it
interrupts nothing in the run it watches; it costs one core of the box's.

`threads.py windows <out.jsonl> <run.log>` takes the windows the debug log
marks (each Z-vector call and each CASSCF step, see `windows`) and prints,
for each, the wall seconds and each busy thread's CPU seconds and the
share of its samples it was running (`R`). A thread on the CPU for the
whole of a window it does not compute in is spinning in a wait.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

TICK = os.sysconf("SC_CLK_TCK")
NAME = "free-breakfast"


def descendants(root: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for d in (p.name for p in Path("/proc").iterdir()):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
        except OSError:
            continue
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        kids.setdefault(ppid, []).append(int(d))
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out


def sample(pid: int) -> list[list]:
    rows = []
    try:
        tids = [p.name for p in Path(f"/proc/{pid}/task").iterdir()]
    except OSError:
        return rows
    for tid in tids:
        try:
            stat = Path(f"/proc/{pid}/task/{tid}/stat").read_text()
        except OSError:
            continue
        head, tail = stat.rsplit(")", 1)
        comm = head.split("(", 1)[1]
        f = tail.split()
        # state, utime, stime: fields 3, 14, 15 of stat(5).
        rows.append([int(tid), comm, f[0], int(f[11]), int(f[12])])
    return rows


def cmd_record(args: argparse.Namespace) -> None:
    child = subprocess.Popen(args.cmd)
    with Path(args.out).open("w") as out:
        while child.poll() is None:
            t = time.time()
            for p in descendants(child.pid):
                try:
                    comm = Path(f"/proc/{p}/comm").read_text().strip()
                except OSError:
                    continue
                if comm.startswith(NAME[:15]):
                    out.write(json.dumps({"t": t, "pid": p, "threads": sample(p)}))
                    out.write("\n")
            time.sleep(args.every)
    sys.exit(child.returncode)


STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\] \[(\d+)\]")
ZEND = re.compile(r"Lagrangian.*the Z-vector: (\d+) products")
STEP = re.compile(r"macro +(\d+) +step: .* step ([\d.]+) s of ([\d.]+) s")


def stamp(line: str) -> tuple[float, int] | None:
    m = STAMP.match(line)
    if not m:
        return None
    t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
    return t, int(m.group(2))


def windows(log: Path) -> list[tuple[str, float, float]]:
    """(label, start, end) in epoch seconds: a CASSCF macro step's from its
    line's own `step <s> s` back from the line; a Z-vector's from the first
    line of its solve (the probe line or the first pcg line after the line
    before it that is no solve's) to its "the Z-vector: N products" line."""
    out: list[tuple[str, float, float]] = []
    lines = log.read_text().splitlines()
    start = None
    for line in lines:
        s = stamp(line)
        if s is None:
            continue
        t = s[0]
        if m := STEP.search(line):
            out.append((f"CASSCF step, macro {m.group(1)}", t - float(m.group(2)), t))
            continue
        solve = any(k in line for k in ("pcg.rs", "zvector.rs"))
        if m := ZEND.search(line):
            if start is not None:
                out.append((f"Z-vector, {m.group(1)} products", start, t))
            start = None
        elif solve and start is None:
            start = t
        elif not solve:
            start = None
    return out


def cmd_windows(args: argparse.Namespace) -> None:
    samples = [json.loads(x) for x in Path(args.samples).read_text().splitlines()]
    for label, a, b in windows(Path(args.log)):
        inside = [s for s in samples if a <= s["t"] <= b]
        if len(inside) < 2:
            print(f"{label}: no samples")
            continue
        first, last = inside[0], inside[-1]
        wall = last["t"] - first["t"]
        cpu0 = {r[0]: r[3] + r[4] for r in first["threads"]}
        names = {r[0]: r[1] for r in last["threads"]}
        busy = []
        for r in last["threads"]:
            tid = r[0]
            cpu = (r[3] + r[4] - cpu0.get(tid, r[3] + r[4])) / TICK
            if cpu < 0.05 * wall:
                continue
            running = sum(
                1 for s in inside for q in s["threads"] if q[0] == tid and q[2] == "R"
            )
            busy.append((tid, names[tid], cpu, running / len(inside)))
        print(f"{label}: wall {wall:.2f} s over {len(inside)} samples")
        for tid, name, cpu, run in sorted(busy, key=lambda x: -x[2]):
            share = cpu / wall
            print(f"  {tid} {name:16s} cpu {cpu:7.2f} s ({share:5.1%})  R {run:5.1%}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd_name", required=True)
    r = sub.add_parser("record")
    r.add_argument("out")
    r.add_argument("--every", type=float, default=0.02)
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    r.set_defaults(func=cmd_record)
    w = sub.add_parser("windows")
    w.add_argument("samples")
    w.add_argument("log")
    w.set_defaults(func=cmd_windows)
    args = p.parse_args()
    if getattr(args, "cmd", None) and args.cmd[:1] == ["--"]:
        args.cmd = args.cmd[1:]
    args.func(args)


if __name__ == "__main__":
    main()
