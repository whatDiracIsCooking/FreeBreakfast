"""The carried step with its CASSCF stopped early, single steps (#7708):
`chain`, `run`, `bx` and `table`.

Each step starts from four earlier converged points (`predictors.py`'s
`start_directory`, "four"), and its CASSCF ends at macro iteration 1, 2 or 3 by
FB_CASSCF_CAP (`early.patch`), the CI solved to its floor at the stop's
orbitals, or where the tolerances end it. A stop counts as the program does:
stop k has taken k - 1 orbital steps.

Decapentaene's points are #7119's, `trajectory.py`'s states at `--base`. PSB3's
are on the ledger's line from close0 to close1, a quarter of it apart, and
`chain` makes the states they start from. Every run takes the card's lock
itself: never wrap this in `with_gpu_card`. Needs numpy; atomic units.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "step_redundancy")]
import ledger  # noqa: E402
import predictors  # noqa: E402
import trajectory  # noqa: E402
import workstation  # noqa: E402

label = trajectory.label
CAP = "FB_CASSCF_CAP"
BAR = 1e-6  # hartree/bohr, #4969's
H = 0.01  # bohr, `bx`'s forward difference, step_tolerances' own
BX_ATOMS = 4  # step_tolerances' count for L-RSB
POINTS = {"decapentaene": (21, 22, 23, 24), "psb3": (4, 5, 6, 7)}
# PSB3's point n is close0 + (n - 3) / 4 (close1 - close0): 7 is close1.
ORIGIN, PARTS = 3, 4
# A row: its cap, and what it changes in the step's [casscf].
ROWS = {
    "reference": (None, {}),  # by the unpatched binary
    "converged": (50, {}),
    "stop1": (1, {}),
    "stop2": (2, {}),
    "stop3": (3, {}),
    "loose": (None, {"conv_tol": 1e-7, "conv_tol_grad": 1e-5}),
    "tight": (None, {"response_tolerance": 1e-8}),
}
MACRO = re.compile(r"mcscf: macro +(\d+) +E = \S+ +dE = (\S+) +\|g\| = (\S+)")


def base_of(args, system: str) -> Path:
    return args.base if system == "decapentaene" else args.into / "psb3" / "chain"


def psb3_xyz(n: int, into: Path) -> Path:
    d = workstation.definition("psb3", None)
    names, a = ledger.read_xyz(d["x0"])
    _, b = ledger.read_xyz(d["x1"])
    t = (n - ORIGIN) / PARTS
    x = trajectory.moved(a, t, trajectory.moved(b, -1.0, a))
    path = into / f"{label(n)}.xyz"
    bohr = [[v / trajectory.BOHR for v in p] for p in x]
    trajectory.write_xyz(path, names, bohr, f"close0 + {t} (close1 - close0)")
    return path


def config(args, system: str, n: int, output: Path, source: Path) -> dict:
    """The ledger's step of `system` at point n, its orbitals and response
    read from `source` and nothing extrapolated."""
    into = output.parent
    c = workstation.definition(system, None)["step"]
    xyz = psb3_xyz(n, into) if system == "psb3" else args.base / f"{label(n)}.xyz"
    c = {**c, "input": str(source), "output": str(output)}
    c |= {"log_level": "debug", "sync_stages": True}
    c["molecule"]["xyz"] = str(xyz)
    c.setdefault("resources", {})["host_compute_threads"] = workstation.HOST_THREADS
    c["casscf"].pop("earlier_input", None)
    return c


def launch(args, c: dict, path: Path, cap: int | None, old: bool = False) -> None:
    """One run under one hold of the card, unless it is there."""
    out = Path(c["output"])
    if (out / "timing.json").exists():
        return
    shutil.rmtree(out, ignore_errors=True)
    path.write_text(ledger.toml_text(c, f"# {path.stem}: written by early.py"))
    os.environ.pop(CAP, None)
    if cap:
        os.environ[CAP] = str(cap)
    binary = args.unpatched if old else args.binary
    commit = args.commit + ("" if old else "+early.patch")
    workstation.run_config(args.card, binary, path, path.with_suffix(".log"), commit)


def cmd_chain(args) -> None:
    """PSB3's states, each a carried step from the last two, as `trajectory.py
    run` makes decapentaene's; point 7's gives a guess its overlap matrix alone."""
    into = base_of(args, "psb3")
    into.mkdir(parents=True, exist_ok=True)
    for n in range(max(POINTS["psb3"]) + 1):
        source = into / label(n - 1) if n else args.converged
        c = config(args, "psb3", n, into / label(n), source)
        if n == 0:
            del c["nevpt2_response"]["start"]
        if n >= 2:
            c["casscf"]["earlier_input"] = str(into / label(n - 2))
        launch(args, c, into / f"{label(n)}.toml", None)


def cmd_run(args) -> None:
    for system in args.systems:
        into = args.into / system
        starts = SimpleNamespace(base=base_of(args, system), into=into)
        for n in args.at or POINTS[system]:
            start = into / "start" / label(n) / "four"
            if not start.exists():
                predictors.start_directory(starts, n, "four")
            for row in args.rows:
                name = f"{label(n)}_{row}"
                cap, casscf = ROWS[row]
                c = config(args, system, n, into / name, start)
                c["casscf"] |= casscf
                launch(args, c, into / f"{name}.toml", cap, row == "reference")
        # The ledger's own step, by the patched binary with no cap reached.
        step = args.ledger / system / "step"
        c = tomllib.loads((step / "config.toml").read_text())
        c["input"] = str(step.with_name("previous"))
        c["casscf"]["earlier_input"] = str(step.with_name("earlier"))
        c["molecule"]["xyz"] = str(workstation.definition(system, None)["x1"])
        c["output"] = str(into / "ledger_step")
        launch(args, c, into / "ledger_step.toml", 50)


def cmd_bx(args) -> None:
    """The largest derivative right-hand side's norm, b^x, at each system's
    last point as `../step_tolerances/tolerances.py` has it: the CI-relaxed
    orbital gradient at a coordinate moved H, over H, from the converged row.
    Over the BX_ATOMS atoms with stop 1's largest errors."""
    for system in args.systems:
        n, into = POINTS[system][-1], args.into / system
        source = into / f"{label(n)}_converged"
        g, _ = answers(source)
        error = np.abs(answers(into / f"{label(n)}_stop1")[0] - g).max((0, 2))
        (into / "bx").mkdir(exist_ok=True)
        c = config(args, system, n, into / "bx" / "x", source)
        names, x = ledger.read_xyz(Path(c["molecule"]["xyz"]))
        for table in ("gradient", "nac", "nevpt2_response", "nevpt2"):
            del c[table]
        del c["casscf"]["response_tolerance"]
        for atom in np.argsort(-error)[:BX_ATOMS]:
            for axis in range(3):
                name = f"{atom:02d}{'xyz'[axis]}"
                moved = [[v / trajectory.BOHR for v in p] for p in x]
                moved[atom][axis] += H
                xyz = into / "bx" / f"{name}.xyz"
                trajectory.write_xyz(xyz, names, moved, f"{name} + {H} bohr")
                c["molecule"]["xyz"] = str(xyz)
                c["output"] = str(into / "bx" / name)
                launch(args, c, into / "bx" / f"{name}.toml", 1)


# ---------------------------------------------------------------- reading


def answers(run: Path) -> tuple[np.ndarray, np.ndarray]:
    """The states' gradients, states x atoms x 3, and the coupling."""
    d = np.load(run / "nac.npy").reshape(-1, 3)
    return np.load(run / "gradient.npy").reshape(-1, len(d), 3), d


def errors(run: Path, against: Path) -> tuple[list[float], float, float]:
    """Each state's largest |dg|, the coupling's largest |dd| over its largest
    |d|, sign aligned, and the QD energies' largest |dE| of the two states."""
    (g, d), (g0, d0) = answers(run), answers(against)
    d = d * np.sign((d * d0).sum())
    e, e0 = (np.array(ledger.qd_energies(r))[:2] for r in (run, against))
    return (
        [float(x) for x in np.abs(g - g0).max((1, 2))],
        float(np.abs(d - d0).max() / np.abs(d0).max()),
        float(np.abs(e - e0).max()),
    )


def bx_norm(into: Path) -> tuple[float, str, int]:
    norms = {
        p.parent.name: json.loads(p.read_text())["gradient_norm"] / H
        for p in into.glob("bx/*/casscf.json")
    }
    worst = max(norms, key=norms.get)
    return norms[worst], worst, len(norms)


def cmd_table(args) -> None:
    fine = True
    for system in args.systems:
        into = args.into / system
        bx, where, count = bx_norm(into)
        print(f"\n{system}: |b^x| {bx:.3f} ({where}, the largest of {count})\n")
        print(
            "| Point | Row | \\|g\\| | Macro | J/K: CASSCF, step | Saved | Products "
            "| Sigmas: CASSCF, Z | State 0 | State 1 | Coupling | Energies "
            "| Estimate | Measured over it | CASSCF, s | Runs, s |\n|---:|---|"
            + "---:|"
            * 14
        )
        for n in POINTS[system]:
            runs = {r: workstation.Run(into, f"{label(n)}_{r}") for r in ROWS}
            whole = runs["converged"].counts()
            for row, run in runs.items():
                if row == "reference":
                    fine &= max(errors(run.dir, runs["converged"].dir)[0]) <= 1e-8
                    continue
                k = run.counts()
                record = json.loads((run.dir / "casscf.json").read_text())
                response = json.loads((run.dir / "nevpt2_response.json").read_text())
                g, rho = record["gradient_norm"], response["rho"]
                dg, dc, de = errors(run.dir, runs["converged"].dir)
                estimate, ratio = "–", "–"
                if row.startswith("stop"):
                    size = g * bx / rho
                    estimate, ratio = f"{size:.1e}", f"{max(dg) / size:.1e}"
                products = ", ".join(map(str, k["products"]))
                print(
                    f"| {n} | {row} | {g:.1e} | {k['macro']} "
                    f"| {k['jk']}, {k['jk_total']} "
                    f"| {whole['jk_total'] - k['jk_total']} "
                    f"| {products} | {k['casscf_sigmas']}, {k['z_sigmas']} "
                    f"| {dg[0]:.1e} | {dg[1]:.1e} | {dc:.1e} | {de:.1e} "
                    f"| {estimate} | {ratio} "
                    f"| {run.steps['casscf']['run'] * ledger.NS:.1f} "
                    f"| {k['runs_s']:.1f} |"
                )
            log = runs["converged"].log.read_text()
            walk = ", ".join(f"{m[3]}, {m[2]} at {m[1]}" for m in MACRO.finditer(log))
            print(f"<!-- {n}: |g|, dE by macro: {walk}; rho {rho:.4f} -->")
        dg, dc, de = errors(into / "ledger_step", args.ledger / system / "step")
        fine &= max(dg) <= 1e-8
        print(f"\nthe ledger's step: {max(dg):.1e}, coupling {dc:.1e}, dE {de:.1e}")
        metas = [json.loads(p.read_text()) for p in into.rglob("*.meta.json")]
        seconds = sum(m["seconds"] for m in metas)
        print(f"{len(metas)} runs, {seconds:.0f} s of the card")
    print("\nacceptance:", "pass" if fine else "FAIL")
    sys.exit(0 if fine else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = {"chain": cmd_chain, "run": cmd_run, "bx": cmd_bx, "table": cmd_table}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--systems", nargs="*", default=list(POINTS))
    parser.add_argument("--at", type=int, nargs="*", help="run: these points alone")
    parser.add_argument("--rows", nargs="*", default=list(ROWS))
    parser.add_argument("--card", default="hip")
    parser.add_argument("--into", type=Path, default=HERE / "states" / "early")
    parser.add_argument(
        "--base", type=Path, default=HERE / "states" / "base", help="#7119's states"
    )
    parser.add_argument(
        "--ledger", type=Path, help="the ledger's runs of each system, on this card"
    )
    parser.add_argument("--converged", type=Path, help="chain: PSB3's converged run")
    parser.add_argument("--binary", type=Path, help="built with early.patch")
    parser.add_argument("--unpatched", type=Path, help="the same commit's without it")
    parser.add_argument("--commit", default=workstation.head())
    args = parser.parse_args()
    for k in ("base", "into", "ledger", "converged", "binary", "unpatched"):
        if getattr(args, k):
            setattr(args, k, getattr(args, k).resolve())
    commands[args.command](args)


if __name__ == "__main__":
    main()
