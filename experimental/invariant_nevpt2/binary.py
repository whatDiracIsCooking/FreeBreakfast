#!/usr/bin/env python3
"""PSB3's loops and cuts from the tree's own binary: the uniform PC-QD-NEVPT2
beside the state-specific default (#4686).

The geometries are #4354's (`systems/psb3_meci/geoms/`), the theory and its
host answer `artifact.py`'s (`results/<set>.csv`). Every point is two
`free-breakfast` runs, in turn, each under the card's lock
(`devtools/lib.sh`'s `with_gpu_card`):

- `<label>.ss`: DF-SA3-CASSCF(6,6)/cc-pVDZ over cc-pVDZ-JKFIT, charge +1,
  started from the point's own (`[casscf] start = "input"` from the seed
  run at `meci.xyz`, as #4354's sweep), `conv_tol_grad` 1e-8, then the
  default PC-QD-NEVPT2 (state-specific perturbers);
- `<label>.uni`: the same SCF and CASSCF loaded from `<label>.ss`
  (`load = true`), then `perturbers = "uniform"`. So both theories read
  one CASSCF.

Subcommands, run from the repository root:

    uv run --frozen --group tools python experimental/invariant_nevpt2/binary.py \\
        run --binary target/cuda/release/free-breakfast --runs DIR [--only SET ...]
    ... binary.py report --runs DIR

- `run`: the seed, then every point of each set (default all four), skipping
  a run whose directory is complete. A run that fails (a refusal among them)
  stops the sweep, naming its log.
- `report`: `results/binary/<set>.csv` (each point's CASSCF and both
  theories' energies, beside the prototype's and #4354's), `systems/fit.py`'s
  measure over both loops per theory (`results/fit/binary_<theory>/`), and
  `results/binary/summary.json`.

The run directories are large (the SCF's and CASSCF's files) and are not
committed: `--runs` names where they go.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import pathlib
import subprocess
import time

import numpy

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PSB3 = HERE / "systems" / "psb3_meci"
RESULTS = HERE / "results"
OUT = RESULTS / "binary"
SETS = ("loop0.002", "loop0.02", "cutg", "cuth")
CLASSES = ["Sr", "Si", "Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir"]
THEORIES = ("ss", "uni")  # state-specific (the default), uniform

COMMON = """[molecule]
xyz = "{xyz}"
charge = 1

[basis]
name = "cc-pvdz"

[eri]
aux_basis = "cc-pvdz-jkfit"

"""
CASSCF = """[casscf]
{start}ncas = 6
nelecas = 6
nroots = 3
conv_tol_grad = 1e-8

"""
NEVPT2 = """[nevpt2]
contraction = "pc"
quasi_degenerate = true
frozen_core = false
{perturbers}"""


def config(out: pathlib.Path, xyz: pathlib.Path, theory: str, inp=None) -> str:
    head = f'output = "{out}"\n' + (f'input = "{inp}"\n' if inp else "") + "\n"
    body = COMMON.format(xyz=xyz)
    if theory == "uni":
        body += "[scf]\nload = true\n\n" + CASSCF.format(start="load = true\n")
        tail = NEVPT2.format(perturbers='perturbers = "uniform"\n')
    else:
        start = 'start = "input"\n' if inp else ""
        body += CASSCF.format(start=start)
        tail = NEVPT2.format(perturbers="")
    return head + body + tail


def run(args, name: str, xyz: pathlib.Path, theory: str, inp=None) -> pathlib.Path:
    """One binary run under the card's lock; its directory, reused if done."""
    out = args.runs / name
    if (out / "done").exists():
        return out
    if out.exists():
        subprocess.run(["rm", "-rf", str(out)], check=True)
    cfg = args.runs / f"{name}.toml"
    cfg.write_text(config(out, xyz, theory, inp))
    log = args.runs / f"{name}.log"
    held = 'source devtools/lib.sh && with_gpu_card cuda "$@"'
    t0 = time.perf_counter()
    with log.open("w") as f:
        r = subprocess.run(
            ["bash", "-c", held, "_", str(args.binary), str(cfg)],
            cwd=ROOT,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    dt = time.perf_counter() - t0
    print(f"{name}: exit {r.returncode}, {dt:.1f} s", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"{name} failed, see {log}")
    (out / "done").write_text(f"{dt:.2f}\n")
    return out


def labels(name: str) -> list:
    """(label, coordinate) of each point of a set, the prototype's order."""
    with (RESULTS / f"{name}.csv").open() as f:
        return [(r["label"], float(r["coord"])) for r in csv.DictReader(f)]


def sweep(args) -> None:
    args.runs.mkdir(parents=True, exist_ok=True)
    seed = run(args, "meci.ss", PSB3 / "meci.xyz", "ss")
    for name in args.only or SETS:
        for label, _ in labels(name):
            xyz = PSB3 / "geoms" / f"{label}.xyz"
            ss = run(args, f"{label}.ss", xyz, "ss", seed)
            run(args, f"{label}.uni", xyz, "uni", ss)


def record(out: pathlib.Path) -> dict:
    cas = json.loads((out / "casscf.json").read_text())["energies"]
    rec = json.loads((out / "nevpt2.json").read_text())
    drop = [[c["dropped"] for c in r["classes"]] for r in rec["roots"]]
    return {
        "cas": numpy.array(cas),
        "qd": numpy.array(rec["quasi_degenerate"]["energies"]),
        "sir": " ".join(str(d[CLASSES.index("Sir")]) for d in drop),
        "perturbers": rec.get("perturbers", "state_specific"),
        "seconds": float((out / "done").read_text()),
    }


def read_csv(path: pathlib.Path) -> dict:
    with path.open() as f:
        return {r["label"]: r for r in csv.DictReader(f)}


def fit_module():
    spec = importlib.util.spec_from_file_location("fit", HERE / "systems" / "fit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def report(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary, tables = {}, {}
    for name in SETS:
        proto = read_csv(RESULTS / f"{name}.csv")
        rows = []
        for label, coord in labels(name):
            outs = {t: args.runs / f"{label}.{t}" for t in THEORIES}
            if not all((o / "done").exists() for o in outs.values()):
                continue
            ss, uni = (record(outs[t]) for t in THEORIES)
            assert uni["perturbers"] == "uniform", label
            p = proto[label]
            row = {"label": label, "coord": coord}
            for i in range(3):
                row[f"e_cas{i}"] = repr(float(ss["cas"][i]))
                row[f"ss{i}"] = repr(float(ss["qd"][i]))
                row[f"uni{i}"] = repr(float(uni["qd"][i]))
            row["uni_vs_prototype"] = max(
                abs(uni["qd"][i] - float(p[f"uni{i}"])) for i in range(3)
            )
            row["ss_vs_prototype"] = max(
                abs(ss["qd"][i] - float(p[f"conv{i}"])) for i in range(3)
            )
            row["ss_vs_4354"] = max(
                abs(ss["qd"][i] - float(p[f"rust_qd{i}"])) for i in range(3)
            )
            row["cas_vs_prototype"] = max(
                abs(ss["cas"][i] - float(p[f"e_cas{i}"])) for i in range(3)
            )
            row["cas_uni_vs_ss"] = float(numpy.abs(uni["cas"] - ss["cas"]).max())
            row["sir_dropped_ss"] = ss["sir"]
            row["sir_dropped_uni"] = uni["sir"]
            row["seconds_ss"] = ss["seconds"]
            row["seconds_uni"] = uni["seconds"]
            rows.append(row)
        if not rows:
            continue
        tables[name] = rows
        with (OUT / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        def col(key, rows=rows):
            return numpy.array([float(r[key]) for r in rows])

        gap = {t: col(f"{t}1") - col(f"{t}0") for t in ("e_cas", "ss", "uni")}
        summary[name] = {
            "points": len(rows),
            "uni_vs_prototype_max": float(col("uni_vs_prototype").max()),
            "ss_vs_prototype_max": float(col("ss_vs_prototype").max()),
            "ss_vs_4354_max": float(col("ss_vs_4354").max()),
            "cas_vs_prototype_max": float(col("cas_vs_prototype").max()),
            "cas_uni_vs_ss_max": float(col("cas_uni_vs_ss").max()),
            "gap_range": {k: [float(v.min()), float(v.max())] for k, v in gap.items()},
            "sir_dropped_ss": sorted({r["sir_dropped_ss"] for r in rows}),
            "sir_dropped_uni": sorted({r["sir_dropped_uni"] for r in rows}),
            "seconds_per_point": {
                t: float(col(f"seconds_{t}").mean()) for t in THEORIES
            },
        }
    loops = [n for n in SETS if n.startswith("loop") and n in tables]
    if len(loops) == 2:
        fit = fit_module()
        for theory, label in (("ss", "state_specific"), ("uni", "uniform")):
            d = RESULTS / "fit" / f"binary_{label}"
            d.mkdir(parents=True, exist_ok=True)
            for name in loops:
                out = []
                for r in tables[name]:
                    o = {"label": r["label"], "theta_deg": r["coord"]}
                    for i in range(2):
                        o[f"e_cas{i}"] = r[f"e_cas{i}"]
                        o[f"e_qd{i}"] = r[f"{theory}{i}"]
                    o["gap_cas"] = repr(float(r["e_cas1"]) - float(r["e_cas0"]))
                    o["gap_qd"] = repr(float(r[f"{theory}1"]) - float(r[f"{theory}0"]))
                    out.append(o)
                with (d / f"{name}.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(out[0]))
                    w.writeheader()
                    w.writerows(out)
            summary.setdefault("fit", {})[label] = fit.measure(d)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=["run", "report"])
    p.add_argument("--runs", type=pathlib.Path, required=True)
    p.add_argument("--binary", type=pathlib.Path, default=None)
    p.add_argument("--only", action="append", choices=SETS)
    args = p.parse_args()
    args.runs = args.runs.resolve()
    if args.command == "run":
        if args.binary is None:
            p.error("run needs --binary")
        args.binary = args.binary.resolve()
        if not os.access(args.binary, os.X_OK):
            p.error(f"{args.binary} is not an executable")
        sweep(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
