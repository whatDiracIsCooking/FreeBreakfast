"""The carried step with the card's cap lowered until each ranked claim is
the first one cut (#7120). `README.md` says what it found.

    short_card.py ladder --system S             the caps, from plans, no card
    short_card.py run --system S --rungs a,b    one step a rung, on the 3080
    short_card.py read --system S               the runs into short_card.json
    short_card.py page                          write grants.md from it

A rung is a cap of `ladder`'s: `whole` (every claim whole), `<Rank>` (that
rank first cut, its leading units granted) and `<Rank>-0` (that rank given
nothing, every lower one whole). `whole-2` is `whole` again. A number is a
cap in MiB. The step's inputs are ../step_redundancy's runs/<system>/, read
only; the runs are under runs/short-card/<system>/. `run` takes the card's
lock itself, one hold a call. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step_redundancy"))
import ledger  # noqa: E402
import workstation as ws  # noqa: E402

RUNS = ws.RUNS / "short-card"
RECORD, PAGE = HERE / "short_card.json", HERE / "grants.md"
MIB = 1 << 20
RANKS = (
    "EriRows",
    "LambdaCore",
    "BMoCorners",
    "BMoWhole",
    "GammaStores",
    "LambdaRest",
)
SIZES = {"B": 1, "KiB": 1 << 10, "MiB": MIB, "GiB": 1 << 30}
BYTES = re.compile(r"([\d.]+) (B|KiB|MiB|GiB)")
GRADIENT_BAR = 1e-8  # hartree/bohr
COUPLING_BAR = 1e-8  # of the coupling's largest component


def config(system: str, name: str, cap: int | None) -> dict:
    """The harness's own `step` config, its inputs read where they lie."""
    source = ws.RUNS / system
    c = tomllib.loads((source / "step.toml").read_text())
    c["input"] = str((source / "previous").resolve())
    c["casscf"]["earlier_input"] = str((source / "earlier").resolve())
    if system == "decapentaene":
        c["molecule"]["xyz"] = str(HERE.parent / "step_redundancy" / "moved.xyz")
    c["output"] = str(RUNS / system / name)
    c["resources"].pop("device_cap_mib", None)
    if cap:
        c["resources"]["device_cap_mib"] = cap
    return c


def write_config(system: str, name: str, cap: int | None) -> Path:
    path = RUNS / system / f"{name}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ledger.toml_text(config(system, name, cap), "# written by short_card.py")
    path.write_text(text)
    return path


def plan(system: str, cap: int | None) -> tuple[bool, dict, str]:
    """`--budget-only` with no card visible: accepted, {rank: (units, most,
    bytes)}, the text."""
    path = write_config(system, "plan", cap)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    run = subprocess.run(
        [str(ws.binary_of("cuda")), str(path), "--budget-only"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    text = run.stdout + run.stderr
    if "memory budget:" not in text:
        sys.exit(f"{system} at {cap}: no plan ({run.returncode}): {text[-2000:]}")
    return "memory budget: accepted" in text, grants(text), text


def size(text: str) -> float:
    m = BYTES.match(text)
    return float(m.group(1)) * SIZES[m.group(2)] if m else 0.0


def grants(text: str) -> dict:
    return {
        rank: (int(got), int(most), int(got) * int(unit) if unit else size(held))
        for rank, _, got, most, unit, held in ws.CLAIM.findall(text)
    }


def first_cut(g: dict) -> str:
    return next((r for r in RANKS if g[r][0] < g[r][1]), "none")


def ladder(system: str) -> dict:
    """{rung: cap MiB}, largest first, each rung's plan checked. The least
    is the smallest whole MiB the plan accepts."""
    whole = plan(system, None)[1]
    refused, accepted = 1, 1 << 17
    while accepted - refused > 1:
        mid = (refused + accepted) // 2
        if plan(system, mid)[0]:
            accepted = mid
        else:
            refused = mid
    sizes = [whole[r][2] / MIB for r in RANKS]
    rungs = {"EriRows-0": accepted}
    at = float(accepted)
    for rank, mib in zip(RANKS, sizes, strict=True):
        if whole[rank][1] > 1:
            rungs[rank] = round(at + mib / 2)
        at += mib
        # A whole MiB past the sum, so the next rank may still get a few of
        # its units where they are small.
        after = RANKS[RANKS.index(rank) + 1 :]
        rungs[f"{after[0]}-0" if after else "whole"] = int(at) + 1
    rungs = dict(reversed(rungs.items()))
    for rung, cap in rungs.items():
        ok, g, _ = plan(system, cap)
        want = "none" if rung == "whole" else rung.removesuffix("-0")
        if not ok or first_cut(g) != want:
            sys.exit(f"{rung} at {cap}: accepted {ok}, first cut {first_cut(g)}")
    return rungs


def cmd_ladder(args) -> None:
    rungs = ladder(args.system)
    (RUNS / args.system / "ladder.json").write_text(json.dumps(rungs, indent=1) + "\n")
    for rung, cap in rungs.items():
        g = plan(args.system, cap)[1]
        cells = "  ".join(f"{r} {g[r][0]}/{g[r][1]}" for r in RANKS)
        print(f"{rung:14} {cap:6} MiB  {cells}")


def cmd_run(args) -> None:
    into = RUNS / args.system
    rungs = json.loads((into / "ladder.json").read_text())
    names = []
    for name in args.rungs.split(","):
        if (into / name / "timing.json").exists():
            print(f"{into / name} is there already: not run again")
            continue
        cap = int(name) if name.isdigit() else rungs[rung_of(name)]
        write_config(args.system, name, cap)
        names.append(name)
    if not names:
        return
    me = [sys.executable, str(HERE / "short_card.py"), "hold"]
    names_ = ",".join(names)
    me += ["--system", args.system, "--rungs", names_, "--commit", ws.head()]
    code = ws.locked_call("cuda", me).returncode
    for name in names:
        ran = (into / name / "timing.json").exists()
        print(difference(into, name, args.reference) if ran else f"{name}: no run")
    sys.exit(code)


def cmd_hold(args) -> None:
    """`run`'s inside, the lock held: the runs in turn, to the first that
    fails."""
    into, binary = RUNS / args.system, ws.binary_of("cuda")
    for name in args.rungs.split(","):
        log = into / f"{name}.log"
        code = ws.exec_one(args.commit, "cuda", binary, into / f"{name}.toml", log)
        print(f"{name}: exit {code}", flush=True)
        if code != 0:
            sys.exit(f"{name} failed; see {log}")


def difference(into: Path, name: str, reference: str) -> str:
    d = against(into / name, into / reference)
    return (
        f"{name} against {reference}: |dg| {d['gradient']:.2e} "
        f"|dd| {d['coupling']:.2e} |dE| {d['energy']:.2e}"
    )


def against(run: Path, ref: Path) -> dict:
    """The largest differences of `run` from `ref`: the gradients in
    hartree/bohr, the coupling as a part of its largest component with its
    sign aligned, the QD energies in hartree."""
    g, g0 = (ledger.read_npy(r / "gradient.npy") for r in (run, ref))
    d, d0 = (ledger.read_npy(r / "nac.npy") for r in (run, ref))
    sign = 1.0 if sum(x * y for x, y in zip(d, d0, strict=True)) >= 0 else -1.0
    return {
        "gradient": ledger.largest_delta(g, g0),
        "coupling": ledger.largest_delta([sign * x for x in d], d0) / max(map(abs, d0)),
        "energy": ledger.largest_delta(
            ledger.qd_energies(run), ledger.qd_energies(ref)
        ),
    }


def read_run(into: Path, name: str, cap: int) -> dict:
    """What the page needs of one run, so it outlives runs/."""
    run = ws.Run(into, name)
    text = (run.dir / "budget.txt").read_text()
    counts = run.counts()
    keep = ("macro", "jk", "hessian", "casscf_sigmas", "z_sigmas", "products")
    keep += ("jk_total", "syncs", "runs_s", "execute_s", "blocked_s")
    keep += ("load_start", "vram_before_mib", "vram_peak_mib", "commit")
    return {
        "cap": cap,
        "grants": grants(text),
        "counts": {k: counts[k] for k in keep},
        "rows": {r[0]: r[2] for r in ws.stage_rows(run)},
    }


def rung_of(name: str) -> str:
    return re.sub(r"-[2-9]$", "", name)


def cmd_read(args) -> None:
    """The system's finished runs into short_card.json."""
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    into = RUNS / args.system
    got = {}
    for path in into.glob("*/timing.json"):
        name = path.parent.name
        c = tomllib.loads((into / f"{name}.toml").read_text())
        got[name] = read_run(into, name, c["resources"]["device_cap_mib"])
        got[name]["against"] = against(into / name, into / args.reference)
    record[args.system] = {
        "reference": args.reference,
        # #7131's and #7110's own `step`, another build of the same step.
        "harness": against(ws.RUNS / args.system / "step", into / args.reference),
        "runs": dict(sorted(got.items(), key=lambda kv: (-kv[1]["cap"], len(kv[0])))),
    }
    text = json.dumps(record, indent=1, ensure_ascii=False)
    # A grant's three numbers on one line.
    text = re.sub(
        r"\[\s+([-\d.e]+),\s+([-\d.e]+),\s+([-\d.e]+)\s+\]", r"[\1, \2, \3]", text
    )
    RECORD.write_text(text + "\n")


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def runs_at(got: dict, rung: str) -> list[dict]:
    return [r for name, r in got.items() if rung_of(name) == rung]


def answer_table(got: dict) -> list[str]:
    """A row a run: the cap, the grants, and its answer against the
    reference's."""
    lines = [
        "| Run | Cap, MiB | First cut | "
        + " | ".join(f"`{r}`" for r in RANKS)
        + " | max \\|Δg\\|, hartree/bohr | coupling, relative "
        "| max \\|ΔE\\|, hartree |",
        "|---|---:|---|" + "---:|" * (len(RANKS) + 3),
    ]
    for name, r in got.items():
        g, d = r["grants"], r["against"]
        units = " | ".join(f"{g[k][0]} of {g[k][1]}" for k in RANKS)
        ok = d["gradient"] <= GRADIENT_BAR and d["coupling"] <= COUPLING_BAR
        lines.append(
            f"| `{name}` | {r['cap']} | {first_cut(g)} | {units} | "
            f"{d['gradient']:.1e} | {d['coupling']:.1e}{'' if ok else ' **over**'} "
            f"| {d['energy']:.1e} |"
        )
    return lines


COUNTS = (
    ("CASSCF macros", "macro"),
    ("Its Hessian products", "hessian"),
    ("Its sigmas", "casscf_sigmas"),
    ("Z-vector products", "products"),
    ("Z-vector sigmas", "z_sigmas"),
    ("J/K passes", "jk_total"),
    ("Syncs", "syncs"),
    ("The steps' runs, s", "runs_s"),
    ("Blocked in a sync, s", "blocked_s"),
    ("Device peak less what was in use before, MiB", "vram"),
)


def counts_table(got: dict) -> list[str]:
    lines = [
        "| Run | " + " | ".join(label for label, _ in COUNTS) + " |",
        "|---|" + "---:|" * len(COUNTS),
    ]
    for name, r in got.items():
        cells = []
        for _, key in COUNTS:
            c = r["counts"]
            v = c["vram_peak_mib"] - c["vram_before_mib"] if key == "vram" else c[key]
            if isinstance(v, list):
                v = ", ".join(map(str, v))
            cells.append(f"{v:.2f}" if isinstance(v, float) else str(v))
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    return lines


def pair(got: dict, k: int) -> tuple[list[dict], list[dict]]:
    """The runs where rank k has nothing, and those where it is whole (or,
    where the card holds none, the one that grants it the most), every
    lower rank whole in both and every higher one given nothing."""
    without = runs_at(got, f"{RANKS[k]}-0")
    upper = f"{RANKS[k + 1]}-0" if k + 1 < len(RANKS) else "whole"
    having = runs_at(got, upper)
    if not having:
        cut = [r for r in got.values() if first_cut(r["grants"]) == RANKS[k]]
        having = sorted(cut, key=lambda r: r["cap"])[-1:]
    return without, having


def shed_table(got: dict) -> list[str]:
    """A row a rank, `pair`'s runs; the seconds are means, their least and
    most beside them."""
    lines = [
        "| Rank | Units | GiB | s without them | s with them | saved, s | s a GiB | "
        "The rows that moved, s |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    def cell(runs: list[dict]) -> tuple[float, str]:
        s = [r["counts"]["runs_s"] for r in runs]
        span = f" ({min(s):.2f} to {max(s):.2f})" if len(s) > 1 else ""
        return mean(s), f"{mean(s):.2f}{span}"

    for k, rank in enumerate(RANKS):
        without, having = pair(got, k)
        if not without or not having:
            continue
        lo, hi = (q[0]["grants"][rank] for q in (without, having))
        gib = (hi[2] - lo[2]) / (1 << 30)
        (a, was), (b, now) = cell(without), cell(having)
        moved = {
            row: mean([r["rows"].get(row, 0.0) for r in without])
            - mean([r["rows"].get(row, 0.0) for r in having])
            for row in without[0]["rows"]
        }
        top = sorted(moved.items(), key=lambda kv: -abs(kv[1]))[:5]
        cells = "; ".join(f"{row} {v:+.2f}" for row, v in top if abs(v) >= 0.05)
        lines.append(
            f"| `{rank}` | {lo[0]} to {hi[0]} of {hi[1]} | {gib:.3f} | {was} | {now} "
            f"| {a - b:.2f} | {(a - b) / gib:.2f} | {cells} |"
        )
    return lines


def cmd_page(_args) -> None:
    lines = ["# The runs: grants, answers, counts, seconds", ""]
    lines += ["Written by `short_card.py page` from `short_card.json`.", ""]
    for system, record in json.loads(RECORD.read_text()).items():
        got, h = record["runs"], record["harness"]
        lines += [f"## {ws.SYSTEMS[system]}", ""]
        lines += [
            f"The answers are against `{record['reference']}`'s. The harness's own "
            "`step`, from another build at the same inputs, is within "
            f"{h['gradient']:.1e} hartree/bohr and {h['coupling']:.1e} of it.",
            "",
        ]
        for title, table in (
            ("The grants and the answers", answer_table),
            ("The counts", counts_table),
            ("The seconds a rank", shed_table),
        ):
            lines += [f"### {title}", "", *table(got), ""]
    PAGE.write_text("\n".join(lines).rstrip("\n") + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("ladder", help="the caps, from plans with no card")
    one.set_defaults(func=cmd_ladder)
    run = sub.add_parser("run", help="one step a rung, under the card's lock")
    run.add_argument("--rungs", required=True, help="comma-separated, in run order")
    run.add_argument("--reference", default="whole", help="the run compared with")
    run.set_defaults(func=cmd_run)
    hold = sub.add_parser("hold", help="run's own, the lock held")
    hold.add_argument("--rungs", required=True)
    hold.add_argument("--commit", required=True)
    hold.set_defaults(func=cmd_hold)
    read = sub.add_parser("read", help="the runs into short_card.json")
    read.add_argument("--reference", default="whole")
    read.set_defaults(func=cmd_read)
    sub.add_parser("page", help="write grants.md").set_defaults(func=cmd_page)
    for p in (one, run, hold, read):
        p.add_argument("--system", choices=ws.SYSTEMS, required=True)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
