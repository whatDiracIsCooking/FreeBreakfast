"""Milestone 154's ports in whole steps (#7761): the stand-ins' paths on two
builds, `before` at 281f7f22d and `after` on `main` with the ports in.

    ports.py run --system S --before FBF     every run of one system
    ports.py trace --system S --before FBF   each side's `step` under nsys
    ports.py plans --before FBF --lrsb DIR   full L-RSB's step, planned by both
    ports.py table                           workstation.json and .md's section

`lrsb-cas10` needs `--lrsb DIR`, .temp/nevpt2/rsb/sim/, and has the two paths
and the energies alone. `--only before/step,after/step` is a part of a system,
so that a run can have a quiet window of its own.

The runs are in runs/ports/<system>/<path>/, read as workstation.py's are:

- `before` and `after`: the path, both carried from `before`'s one CASSCF.
- `before-uncoupled`, `after-uncoupled`: the carried step with no `[nac]`, on
  its own path, since a carried response keeps its set of couplings.
- `after-no-hp`: the path over cc-pVDZ-no-H-p, from a CASSCF of its own.
- `energy`: the NEVPT2 energy over the loaded CASSCF, on both builds and, on
  `after`'s, at `naf_threshold = 1e-3`.

A run is one hold of the card's lock, taken here: never wrap it in
`with_gpu_card`. Seconds need a box with no build on it. `table` takes the
states' overlap on the host too, by ../step_state_overlap's functions, and so
needs PySCF (`uv run --group tools`).
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path

import ledger
import workstation as ws

CARD = "cuda"
PORTS = ws.RUNS / "ports"
BEFORE = "281f7f22d"
SIDES = ("before", "after")
SYSTEMS = ("psb3", "decapentaene", "lrsb-cas10")
# Minutes a run: its two paths, `cold` and the energies alone, and no trace.
LONG = ("lrsb-cas10",)
CUT = "cc-pVDZ-no-H-p"
NAF = 1e-3  # hartree
PLAN_CAP = 8000  # MiB, the 3080's for full L-RSB (workstation.py's PLANS)
UNCOUPLED = ("earlier", "previous", "step")


# ---------------------------------------------------------------- the runs


def one(build: tuple[Path, str], config: dict, path: Path, name: str) -> None:
    if (path / name / "timing.json").exists():
        print(f"{path / name} is there already: not run again")
        return
    path.mkdir(parents=True, exist_ok=True)
    config["output"] = str(path / name)
    toml = path / f"{name}.toml"
    toml.write_text(ledger.toml_text(config, f"# {name}: written by ports.py"))
    ws.run_config(CARD, build[0], toml, path / f"{name}.log", build[1])


def configs(system: str, path: str, lrsb: str | None = None) -> dict:
    """The path's configs by name, `converged` `before`'s but over the cut
    set, which needs its own. The cut set keeps decapentaene's active list
    (../step_basis/basis.py picks it by the π weight)."""
    into = PORTS / system / path
    got = dict(ws.configs(system, lrsb, into, None, CARD))
    if path == "after-no-hp":
        for config in got.values():
            config["basis"]["name"] = CUT
    else:
        for name in ("earlier", "cold"):
            got[name]["input"] = str(PORTS / system / "before" / "converged")
    if path.endswith("-uncoupled"):
        for config in got.values():
            config.pop("nac", None)
    return got


def builds(before: str, commit: str | None = None) -> dict:
    return {
        "before": (Path(before).resolve(), BEFORE),
        "after": (ws.binary_of(CARD), commit or ws.head()),
    }


def energy(system: str, threshold: float | None, lrsb: str | None) -> dict:
    """The carried step's `[nevpt2]` at x0 over the loaded CASSCF."""
    got = configs(system, "before", lrsb)
    config = json.loads(json.dumps(got["converged"]))
    config["input"] = str(PORTS / system / "before" / "converged")
    for key in ("start", "write"):
        config["casscf"].pop(key, None)
    config["casscf"]["load"] = True
    config["nevpt2"] = dict(got["step"]["nevpt2"])
    config["sync_stages"] = True
    if threshold:
        config["nevpt2"]["naf_threshold"] = threshold
    return config


def todo(system: str, lrsb: str | None) -> list[tuple[str, str, dict]]:
    """Every run as (path, name, config), in run order: the CASSCF both sides
    start from, then the paths, run by run where a run is minutes, so that a
    pair shares the box's hour."""
    got = {p: configs(system, p, lrsb) for p in SIDES}
    out = [("before", "converged", got["before"]["converged"])]
    if system in LONG:
        out += [(p, n, got[p][n]) for n in ws.PATH for p in SIDES]
    else:
        out += [(p, n, got[p][n]) for p in SIDES for n in ws.PATH]
        cut = configs(system, "after-no-hp")
        out += [("after-no-hp", n, cut[n]) for n in ("converged", *ws.PATH)]
        for path in (f"{s}-uncoupled" for s in SIDES):
            alone = configs(system, path)
            out += [(path, n, alone[n]) for n in UNCOUPLED]
    for name, threshold in (("before", None), ("after", None), ("after-naf", NAF)):
        out.append(("energy", name, energy(system, threshold, lrsb)))
    return out


def cmd_run(args) -> None:
    build = builds(args.before, args.commit)
    only = args.only.split(",") if args.only else None
    for path, name, config in todo(args.system, args.lrsb):
        if only and f"{path}/{name}" not in only:
            continue
        side = (name if path == "energy" else path).split("-")[0]
        one(build[side], config, PORTS / args.system / path, name)


def cmd_trace(args) -> None:
    """Each side's `step` again under nsys, its kernels alone. The seconds of
    a traced run are not read, only its kernels' own."""
    for side, build in builds(args.before).items():
        into = PORTS / args.system / side
        config = configs(args.system, side)["step"]
        config["output"] = str(into / "traced")
        toml, trace = into / "traced.toml", into / "traced.nsys-rep"
        toml.write_text(ledger.toml_text(config, "# traced: written by ports.py"))
        call = ["nsys", "profile", "--trace=cuda", "--sample=none"]
        call += ["--cpuctxsw=none", "-o", str(trace), str(build[0]), str(toml)]
        with (into / "traced.log").open("w") as log:
            ws.locked_call(CARD, call, stdout=log, stderr=log).check_returncode()
        call = ["nsys", "export", "--type=sqlite", "-o", f"{trace}.sqlite", trace]
        subprocess.run(call, check=True)


def cmd_plans(args) -> None:
    """Full L-RSB's step, SA2-CAS(12,12), planned by both builds at the
    3080's cap of 8000 MiB, its earlier points ../device_lambda/sizing.py's
    stand-ins. No card: the cap is written, and nothing is run."""
    sys.path.insert(0, str(ws.HERE.parent / "device_lambda"))
    import sizing

    texts = {}
    for side, (binary, commit) in builds(args.before, args.commit).items():
        into = PORTS / "plans" / side
        into.mkdir(parents=True, exist_ok=True)
        source = tomllib.loads(ledger.CARRIED.read_text())
        source["molecule"]["xyz"] = str(
            Path(args.lrsb).resolve() / "md_step" / "lrsb_md.xyz"
        )
        source["input"] = source["casscf"]["earlier_input"] = str(into / "none")
        source["resources"] = {
            "host_compute_threads": ws.HOST_THREADS,
            "device_cap_mib": PLAN_CAP,
        }
        (into / "source.toml").write_text(ledger.toml_text(source, "# plans' source"))
        texts[f"{side} `{commit}`"] = sizing.plan(binary, into / "source.toml", into)
    lines = ["### Full L-RSB, SA2-CAS(12,12): planned at 8000 MiB, not run", ""]
    lines += ws.plan_lines([(CARD, n, t) for n, t in texts.items()])
    ws.put(ws.PAGES["table"], "ports plans", lines)
    print("\n".join(lines))


# ---------------------------------------------------------------- reading

CI = re.compile(r"mcscf: macro +\d+  E = .*?  ci (\d+)  ")
KEPT = re.compile(r"functions: (\d+) of (\d+) kept")
SWEEPS = re.compile(r"sweeps (\d+) \(")
# A sigma product on the trace: from its gather of D to its launch over G.
GATHER, SPREAD = ("gather_d", "gather_pivots"), ("sigma_from_g",)


def spans(trace: Path) -> dict:
    """The traced step's kernels: every one's seconds, and the sigmas': a
    sigma's are its gather's, its gemm's and its spread's, which are
    consecutive on one stream."""
    db = sqlite3.connect(f"{trace}.sqlite")
    rows = db.execute(
        "select k.streamId, k.start, k.end, s.value from "
        "CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.demangledName "
        "order by k.streamId, k.start"
    ).fetchall()
    out = {"kernels_s": sum(e - b for _, b, e, _ in rows) * ledger.NS}
    sums = {"gather": 0, "gemm": 0, "spread": 0}
    put_back = sum(e - b for _, b, e, name in rows if "put_back" in name)
    products, held, stream = 0, None, None
    for at, begin, end, name in rows:
        if at != stream:
            held, stream = None, at
        if any(g in name for g in GATHER):
            held = {"gather": end - begin, "gemm": 0}
        elif held and any(s in name for s in SPREAD):
            products += 1
            for k, v in held.items():
                sums[k] += v
            sums["spread"] += end - begin
            held = None
        elif held:
            held["gemm"] += end - begin
    return out | {
        "sigmas": products,
        **{f"{k}_s": v * ledger.NS for k, v in sums.items()},
        "sigma_s": sum(sums.values()) * ledger.NS,
        "put_back_s": put_back * ledger.NS,
    }


def within(scope: dict, name: str) -> float:
    """The seconds of every scope `name` under `scope`, none inside another."""
    kids = scope.get("scopes", [])
    return sum(
        c["total"] * ledger.NS if c["name"] == name else within(c, name) for c in kids
    )


def step_run(path: Path, name: str) -> dict:
    run = ws.Run(path, name)
    log = run.log.read_text()
    casscf = run.steps["casscf"]
    return run.counts() | {
        "ci": sum(map(int, CI.findall(log))),
        "sweeps": sum(map(int, SWEEPS.findall(log))),
        "stages": [
            [a, n, round(s, 4), round(w, 4)] for a, n, s, w in ws.stage_rows(run)
        ],
        "casscf_s": {
            k: round(ledger.node(casscf, ("loop", k))["total"] * ledger.NS, 4)
            for k in ("integrals", "ci", "fock", "step")
        },
    }


def energy_run(path: Path, name: str) -> dict:
    timing = ledger.load(path / name)
    (step,) = [s for s in timing["steps"] if s["name"] == "nevpt2"]
    kept = KEPT.search((path / f"{name}.log").read_text())
    record = json.loads((path / name / "nevpt2.json").read_text())
    return {
        "step_s": step["run"] * ledger.NS,
        "walks_s": within(step, "couplings") - within(step, "transition rdms"),
        "naf_s": within(step, "naf"),
        "kept": [int(x) for x in kept.groups()] if kept else None,
        "energies": record["quasi_degenerate"]["energies"],
    }


def arrays(path: Path, name: str) -> dict:
    out = {"gradient": ledger.read_npy(path / name / "gradient.npy")}
    if (path / name / "nac.npy").exists():
        out["coupling"] = ledger.read_npy(path / name / "nac.npy")
    return out


def line(what: str, run: dict, ref: dict) -> str:
    """`run` against `ref` at #4969's bars, the coupling's sign aligned."""
    dg = ledger.largest_delta(run["gradient"], ref["gradient"])
    text = f"{what}: max |Δg| {dg:.2e} hartree/bohr against {ledger.GRADIENT_BAR:.0e}"
    ok = dg <= ledger.GRADIENT_BAR
    if "coupling" in run and "coupling" in ref:
        d, d0 = run["coupling"], ref["coupling"]
        sign = 1.0 if sum(x * y for x, y in zip(d, d0, strict=True)) >= 0 else -1.0
        dd = ledger.largest_delta([sign * x for x in d], d0) / max(map(abs, d0))
        text += f", the coupling's largest |Δ| {dd:.2e} relative against "
        text += f"{ledger.COUPLING_BAR:.0e}"
        ok &= dd <= ledger.COUPLING_BAR
    return f"- {text}: {'pass' if ok else 'FAIL'}"


def acceptance(into: Path) -> list[str]:
    """The lines of #7761's bars whose two runs are there."""
    lines = []
    for what, run, ref in (
        ("`step` after against `cold` after", "after/step", "after/cold"),
        ("`cold` after against `cold` before", "after/cold", "before/cold"),
        ("`step` before against `cold` before", "before/step", "before/cold"),
        (f"Over {CUT}, `step` against `cold`", "after-no-hp/step", "after-no-hp/cold"),
        (
            "The step without its coupling, after, against `cold` after",
            "after-uncoupled/step",
            "after/cold",
        ),
    ):
        a, b = into / run, into / ref
        if a.exists() and b.exists():
            lines.append(line(what, arrays(a.parent, a.name), arrays(b.parent, b.name)))
    return lines


def overlap(into: Path, system: str) -> dict:
    """The QD states' overlap from `previous` to `step` of the path with no
    `[nac]`, on the host: ../step_state_overlap's S over the eigenvectors
    nevpt2_response.json carries."""
    sys.path.insert(0, str(ws.HERE.parent / "step_state_overlap"))
    import numpy as np
    import overlap as states

    points = []
    for name in ("previous", "step"):
        run = into / "after-uncoupled" / name
        point = states.Point(run, 1 if system == "psb3" else 0)
        record = json.loads((run / "nevpt2_response.json").read_text())
        r = np.array(record["quasi_degenerate"]["eigenvectors"])
        point.r = r.reshape(point.r.shape)
        points.append(point)
    got = states.measure(*points)
    return {k: got[k] for k in ("seconds", "loss", "coupling", "S")}


def read(system: str) -> dict:
    into = PORTS / system
    out = {
        p: {
            n: step_run(into / p, n)
            for n in ("step", "cold")
            if (into / p / n).exists()
        }
        for p in (*SIDES, *(f"{s}-uncoupled" for s in SIDES), "after-no-hp")
    }
    out["energy"] = {
        n: energy_run(into / "energy", n) for n in ("before", "after", "after-naf")
    }
    if system not in LONG:
        out["traced"] = {s: spans(into / s / "traced.nsys-rep") for s in SIDES}
        out["overlap"] = overlap(into, system)
    out["acceptance"] = acceptance(into)
    return out


# ---------------------------------------------------------------- the page


def md(head: list, rows: list) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    return lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def change(a: float, b: float) -> str:
    return f"{100 * (b - a) / a:+.1f} %"


# A stage below this in every column is added into one row, seconds.
SMALL_S = 0.05


def stages(got: dict) -> list[str]:
    cols = [got[s][n] for n in ("step", "cold") for s in SIDES]
    rows, small = [], [0.0] * 4
    for k, (label, *_) in enumerate(cols[0]["stages"]):
        s = [c["stages"][k][2] for c in cols]
        if max(s) < SMALL_S:
            small = [a + b for a, b in zip(small, s, strict=True)]
            continue
        rows.append([label, *(f"{x:.3f}" for x in s)])
        if label == "The CASSCF":
            for key, what in (
                ("ci", "of it the CI solves"),
                ("step", "of it the orbital steps, the CI response in them"),
            ):
                rows.append([what, *(f"{c['casscf_s'][key]:.3f}" for c in cols)])
    rows.append([f"Every row under {SMALL_S} s", *(f"{x:.3f}" for x in small)])
    rows.append(["**The steps' runs**", *(f"**{c['runs_s']:.2f}**" for c in cols)])
    return md(["s", *(f"`{n}` {s}" for n in ("step", "cold") for s in SIDES)], rows)


COUNTS = (
    ("CASSCF macro iterations", lambda c: c["macro"]),
    ("CASSCF orbital Hessian products", lambda c: c["hessian"]),
    ("J/K passes: the CASSCF, the whole run", lambda c: f"{c['jk']}, {c['jk_total']}"),
    (
        "Z-vector products, state 0, state 1, h_PQ (probe)",
        lambda c: ", ".join(map(str, c["products"])) + f" ({c['probe']})",
    ),
    ("CI iterations, the last macro iteration's not logged", lambda c: c["ci"]),
    ("Sweeps of the CI response's CG", lambda c: c["sweeps"]),
    (
        "Sigmas in the CI response: the CASSCF, the Z-vectors",
        lambda c: f"{c['casscf_sigmas']}, {c['z_sigmas']}",
    ),
    ("Syncs", lambda c: c["syncs"]),
    ("Device peak, planned", lambda c: c["planned"]),
    ("Load average at the start", lambda c: f"{c['load_start']:.1f}"),
)


def sigma_rows(got: dict) -> list[list]:
    b, a = (got["traced"][s] for s in SIDES)
    runs = [got[s]["step"]["runs_s"] for s in SIDES]
    rows = [["Sigma products, each block of one counted", b["sigmas"], a["sigmas"]]]
    for key, what in (
        ("gather_s", "Their gathers of D, s"),
        ("gemm_s", "Their gemms, s"),
        ("spread_s", "σ from G, s"),
        ("sigma_s", "**All three, s**"),
    ):
        rows.append([what, f"{b[key]:.3f}", f"{a[key]:.3f}"])
    rows.append(
        [
            "The mean of them, ms",
            *(f"{1000 * t['sigma_s'] / t['sigmas']:.3f}" for t in (b, a)),
        ]
    )
    rows.append(
        [
            "**The sigma's share of the step's runs**",
            *(
                f"**{100 * t['sigma_s'] / r:.1f} %**"
                for t, r in zip((b, a), runs, strict=True)
            ),
        ]
    )
    rows.append(
        [
            "The put-back into the singlets, s",
            *(f"{t['put_back_s']:.3f}" for t in (b, a)),
        ]
    )
    rows.append(["Every kernel, s", *(f"{t['kernels_s']:.3f}" for t in (b, a))])
    return rows


def levers(got: dict) -> list[str]:
    e, full = got["energy"], {s: got[s]["step"]["runs_s"] for s in SIDES}
    rows = [["`step`", *(f"{full[s]:.2f}" for s in SIDES), change(*full.values())]]
    if got["after-uncoupled"]:
        alone = {s: got[f"{s}-uncoupled"]["step"]["runs_s"] for s in SIDES}
        cut = {n: got["after-no-hp"][n]["runs_s"] for n in ("step", "cold")}
        rows += [
            [
                "`step` without its coupling",
                *(f"{alone[s]:.2f}" for s in SIDES),
                change(*alone.values()),
            ],
            [
                "the same against `step`",
                *(change(full[s], alone[s]) for s in SIDES),
                "",
            ],
            ["one QD overlap, host", "", f"{got['overlap']['seconds']:.3f}", ""],
            [f"`step` over {CUT}", "", f"{cut['step']:.2f}", ""],
            ["the same against `step`", "", change(full["after"], cut["step"]), ""],
            [f"`cold` over {CUT}", "", f"{cut['cold']:.2f}", ""],
        ]
    naf = e["after-naf"]
    rows += [
        [
            "`[nevpt2]` alone, its run",
            *(f"{e[s]['step_s']:.3f}" for s in SIDES),
            change(*(e[s]["step_s"] for s in SIDES)),
        ],
        [f"with `naf_threshold = {NAF:g}`", "", f"{naf['step_s']:.3f}", ""],
        ["the walks forward", *(f"{e[s]['walks_s']:.3f}" for s in SIDES), ""],
        [
            "with the threshold, and its projection",
            "",
            f"{naf['walks_s']:.3f} + {naf['naf_s']:.3f}",
            "",
        ],
    ]
    return md(["s", "before", "after", "after on before"], rows)


def naf_line(got: dict) -> str:
    run, ref = got["energy"]["after-naf"], got["energy"]["after"]
    d = [a - b for a, b in zip(run["energies"], ref["energies"], strict=True)]
    kept, whole = run["kept"]
    return (
        f"- `naf_threshold = {NAF:g}` keeps {kept} of {whole} functions and moves "
        f"each state by at most {1000 * max(map(abs, d)):.4f} mhartree, the gap "
        f"of states 0 and 1 by {27211.386 * (d[1] - d[0]):+.3f} meV"
    )


def cmd_table(args) -> None:
    record = json.loads(ws.RECORD.read_text())
    ports = record.setdefault("ports", {})
    for system in [args.system] if args.system else SYSTEMS:
        ports[system] = read(system)
    ws.RECORD.write_text(ws.record_text(record))
    lines = []
    for system, got in ports.items():
        commits = ", ".join(f"{s} `{got[s]['step']['commit']}`" for s in SIDES)
        lines += [f"### {ws.SYSTEMS[system]}: {commits}, {ws.CARDS[CARD]}", ""]
        lines += [*stages(got), ""]
        cols = [got[s][n] for n in ("step", "cold") for s in SIDES]
        head = ["Count", *(f"`{n}` {s}" for n in ("step", "cold") for s in SIDES)]
        lines += [*md(head, [[k, *map(f, cols)] for k, f in COUNTS]), ""]
        if "traced" in got:
            head = ["The sigma in `step`, traced", *SIDES]
            lines += [*md(head, sigma_rows(got)), ""]
        lines += [*levers(got), "", *got["acceptance"], naf_line(got), ""]
    ws.put(ws.PAGES["table"], "ports", lines[:-1])
    failed = [x for g in ports.values() for x in g["acceptance"] if "FAIL" in x]
    print("\n".join(lines))
    if failed:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, func in (("run", cmd_run), ("trace", cmd_trace)):
        p = sub.add_parser(name)
        p.add_argument("--system", choices=SYSTEMS, required=True)
        p.add_argument("--before", required=True, help="281f7f22d's release fbf")
        p.add_argument("--commit", help="after's, where the checkout moved on")
        p.add_argument("--lrsb", help="L-RSB's inputs, .temp/nevpt2/rsb/sim/")
        p.add_argument("--only", help="run: a list of <path>/<name>")
        p.set_defaults(func=func)
    plans = sub.add_parser("plans")
    plans.add_argument("--before", required=True, help="281f7f22d's release fbf")
    plans.add_argument("--commit", help="after's, where the checkout moved on")
    plans.add_argument("--lrsb", required=True, help="L-RSB's inputs")
    plans.set_defaults(func=cmd_plans)
    table = sub.add_parser("table")
    table.add_argument("--system", choices=SYSTEMS, help="read again; all if absent")
    table.set_defaults(func=cmd_table)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
