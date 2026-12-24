#!/usr/bin/env python3
"""The metric's cut eta: what the relaxed energy at exact order does as eta
moves, as the orbitals rotate at each eta, and along water's symmetric
stretch, where functions cross the cut.

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/ic_mr_ccsd/threshold.py [--only <text>] [--gather]

runs the tasks whose name has <text>, each an eta of a scan or a point of
the stretch, kept in `cache/threshold/` and not run again, then writes
`results/threshold/` once every task is there. `--gather` runs nothing, and
`--summary` prints what the results say.

**`scan.json`**: a case of `SCANNED` to a row per eta of `ETAS`: a solve's
fields below and `rotations`, for the core, active and virtual orbitals each
turned among themselves by a seeded rotation, c carried along and the
amplitudes solved again from zero: `change`, its energy less the row's,
`kept_same`, whether each class keeps as many, `converged` and `residual`.
None where the row did not converge.
`h2o_631g_cas44 gno` is a second scan of that case, with the cut of `SHIFTED`
and no rotations.

**`stretch.json`**: an eta of `STRETCH_ETAS` to a row per point of `STRETCH`
(the O-H distances over the equilibrium one, the angle fixed): a solve's
fields, `x` and `e_fci`. `gno <eta>` is with the cut of `SHIFTED`.

**A solve's fields**: `eta`, `energy`, `converged`, `residual` (the last
|R~|), `macro` and `updates`, the counts, `kept`, class to count, `size`,
their their sum, `least_kept` and `most_cut`, the metric eigenvalues next to the
cut on either side, each over its class's largest, or over 2 with `SHIFTED`
(`most_cut` leaves out those under 1e-12, exact zeros; None where there is
none). A solve that did not converge has its last energy, or None where that
is not finite.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math

import numpy
import solve
import states
from pyscf.fci import addons
from scipy import linalg

RESULTS = states.HERE / "results" / "threshold"
PIECES = states.CACHE / "threshold"
SEED = 5817
SCANNED = ("lih_str_631g_cas22", "h2o_631g_cas44")
ETAS = tuple(10.0**-n for n in range(2, 11))
# `icmrccsd`'s.
DEFAULT = 1e-6
STRETCH_ETAS = (1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10)
STRETCH = tuple(round(0.9 + 0.05 * k, 2) for k in range(21))
# The cut #5819 recommends for the port: over the doubles normal-ordered to
# the reference, absolute, at 2 eta. Its etas and its key in both files.
SHIFTED = {"gno": True, "scale": 2.0}
SHIFTED_ETAS = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
SHIFTED_STRETCH = (1e-4, 1e-5)
SHIFTED_CASE = "h2o_631g_cas44"
ZERO = 1e-12
KINDS = ("core", "active", "virtual")


# --------------------------------------------------------------- the stretch

# caspt2_reference's water, at its equilibrium.
OXYGEN = (0.0, 0.0, 0.2216)
HYDROGENS = ((0.0, 1.4309, -0.8867), (0.0, -1.4309, -0.8867))


def _stretched(x: float) -> str:
    return f"threshold_h2o_{x:.2f}"


def add_stretch() -> None:
    """The points as `states.CASES`: 6-31G, O 1s frozen, CAS(4,4), each from
    its neighbour's orbitals on the equilibrium's side."""
    middle = min(range(len(STRETCH)), key=lambda k: abs(STRETCH[k] - 1.0))
    for k, x in enumerate(STRETCH):
        o = numpy.array(OXYGEN)
        atoms = [("O", OXYGEN)] + [("H", o + x * (h - o)) for h in HYDROGENS]
        near = k + (k < middle) - (k > middle)
        states.CASES[_stretched(x)] = states.molecule(
            atoms,
            "6-31g",
            (4, 4),
            nfrozen=1,
            aux="cc-pVDZ-JKFIT",
            start=None if near == k else _stretched(STRETCH[near]),
        )


add_stretch()


# ---------------------------------------------------------------- the solves


def fields(out: dict, eta: float, scale: float | None = None) -> dict:
    """`solve.icmrccsd`'s result as a solve's fields, the cut eta times
    `scale` or each class's largest eigenvalue."""
    basis = out["basis"]
    kept, cut = [], []
    for cls, values in basis.spectra.items():
        if basis.largest[cls] > ZERO:
            ratios = values / (scale or basis.largest[cls])
            kept += list(ratios[ratios > eta])
            cut += list(ratios[(ratios <= eta) & (ratios > ZERO)])

    def finite(x):
        return float(x) if math.isfinite(x) else None

    return {
        "eta": eta,
        "energy": finite(out["energy"]),
        "converged": bool(out["converged"]),
        "residual": finite(out["history"][-1]),
        "macro": len(out["macro"]),
        "updates": out["iterations"],
        "kept": dict(out["kept"]),
        "size": basis.size,
        "least_kept": float(min(kept)) if kept else None,
        "most_cut": float(max(cut)) if cut else None,
    }


def rotated(state: dict, ci: numpy.ndarray, kind: str) -> tuple[dict, dict]:
    """The state in `kind`'s orbitals turned among themselves, and a start
    there: `ci` carried along and T = 0."""
    counts = {"core": state["nc"], "active": state["na"], "virtual": state["nv"]}
    rng = numpy.random.default_rng(SEED + KINDS.index(kind))
    k = rng.uniform(-1.0, 1.0, (counts[kind],) * 2)
    turn = {x: numpy.eye(n) for x, n in counts.items()}
    turn[kind] = linalg.expm(k - k.T)
    u = linalg.block_diag(*turn.values())
    g = state["g"]
    for _ in range(4):
        g = numpy.tensordot(g, u, axes=(0, 0))

    def carried(vector):
        return addons.transform_ci_for_orbital_rotation(
            vector, state["na"], state["nelec"], turn["active"]
        )

    other = state | {"h": u.T @ state["h"] @ u, "g": g, "ci": carried(state["ci"])}
    return other, {"ci": carried(ci), "amps": {}}


def scan(name: str, eta: float) -> dict:
    """A row of `scan.json`."""
    state = states.load(name)
    out = solve.icmrccsd(state, eta=eta)
    row = fields(out, eta) | {"rotations": None}
    if out["converged"]:
        row["rotations"] = {}
        for kind in KINDS:
            other, start = rotated(state, out["ci"], kind)
            there = solve.icmrccsd(other, eta=eta, start=start)
            made = fields(there, eta)
            row["rotations"][kind] = {
                "change": made["energy"] and made["energy"] - row["energy"],
                "kept_same": made["kept"] == row["kept"],
                "converged": made["converged"],
                "residual": made["residual"],
            }
    return row


def stretch(x: float) -> dict:
    """An eta of `STRETCH_ETAS` to the row of `stretch.json` at x: the
    default's from nothing, the others from its solution."""
    state = states.load(_stretched(x))
    first = solve.icmrccsd(state, eta=DEFAULT)
    out = {}
    for eta in STRETCH_ETAS:
        there = first
        if eta != DEFAULT:
            there = solve.icmrccsd(state, eta=eta, start=first)
        out[f"{eta:.0e}"] = {"x": x, "e_fci": state["e_fci"]} | fields(there, eta)
    return out


def shifted(state: dict, eta: float, start: dict | None = None) -> dict:
    """The relaxed solve with the cut of `SHIFTED`, as its fields."""
    equations = solve.Determinants(state, **SHIFTED)
    out = solve.icmrccsd(state, eta=eta, start=start, equations=equations)
    return fields(out, eta, SHIFTED["scale"])


def shifted_scan(eta: float) -> dict:
    return shifted(states.load(SHIFTED_CASE), eta) | {"rotations": None}


def shifted_stretch(x: float) -> dict:
    """`stretch` with that cut, from the plain default's solution."""
    state = states.load(_stretched(x))
    first = solve.icmrccsd(state, eta=DEFAULT)
    return {
        f"gno {eta:.0e}": {"x": x, "e_fci": state["e_fci"]} | shifted(state, eta, first)
        for eta in SHIFTED_STRETCH
    }


TASKS = {f"scan-{n}-{e:.0e}": (scan, n, e) for n in SCANNED for e in ETAS} | {
    f"stretch-{x:.2f}": (stretch, x) for x in STRETCH
}
TASKS |= {f"gno-scan-{e:.0e}": (shifted_scan, e) for e in SHIFTED_ETAS}
TASKS |= {f"gno-stretch-{x:.2f}": (shifted_stretch, x) for x in STRETCH}


# --------------------------------------------------------------- the results


def gather() -> dict:
    """The result files' contents, from the pieces."""

    def read(task):
        return json.loads((PIECES / f"{task}.json").read_text())

    scanned = {n: [read(f"scan-{n}-{e:.0e}") for e in ETAS] for n in SCANNED}
    scanned[f"{SHIFTED_CASE} gno"] = [read(f"gno-scan-{e:.0e}") for e in SHIFTED_ETAS]
    points = [read(f"stretch-{x:.2f}") | read(f"gno-stretch-{x:.2f}") for x in STRETCH]
    return {
        "scan": scanned,
        "stretch": {key: [p[key] for p in points] for key in points[0]},
    }


def write(name: str, groups: dict) -> None:
    """One row a line."""
    parts = []
    for key, rows in groups.items():
        lines = ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows)
        parts.append(f"{json.dumps(key)}:[\n{lines}\n]")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text("{\n" + ",\n".join(parts) + "\n}\n")


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


# --------------------------------------------------------------- what it says


def plateaus(rows: list, within: float = 1e-6) -> list:
    """The runs of two or more etas of a scan, each converged and its energy
    within `within` of the run's first: (first eta, last eta)."""
    runs, run = [], []
    for row in rows:
        if run and row["converged"] and abs(row["energy"] - run[0]["energy"]) < within:
            run.append(row)
            continue
        runs.append(run)
        run = [row] if row["converged"] else []
    runs.append(run)
    return [(run[0]["eta"], run[-1]["eta"]) for run in runs if len(run) > 1]


def second_differences(rows: list) -> list:
    """The energy's, at the inner points."""
    e = [row["energy"] for row in rows]
    return [e[k - 1] - 2.0 * e[k] + e[k + 1] for k in range(1, len(e) - 1)]


def steps(rows: list) -> list:
    """The curve's jump in each interval that has a neighbour on both sides:
    (x, x of the next, whether the kept counts differ, the step of E - E_FCI
    less the mean of the steps beside it). E_FCI carries the curvature, so a
    smooth interval gives next to nothing and a kink its own size (and less
    half of it in the intervals beside)."""
    error = [row["energy"] - row["e_fci"] for row in rows]
    step = [b - a for a, b in itertools.pairwise(error)]
    return [
        (
            rows[k]["x"],
            rows[k + 1]["x"],
            rows[k]["kept"] != rows[k + 1]["kept"],
            step[k] - 0.5 * (step[k - 1] + step[k + 1]),
        )
        for k in range(1, len(step) - 1)
    ]


def summary() -> None:
    """The three statements' numbers, from the committed results."""
    scanned, stretched = load("scan"), load("stretch")
    for name, rows in scanned.items():
        print(name, "stable to 1e-6 hartree over", plateaus(rows))
        for row in rows:
            turned = [r["change"] for r in (row["rotations"] or {}).values()]
            print(
                f"  {row['eta']:.0e} {row['energy']:.9f} kept {row['size']} "
                f"converged {row['converged']} |R| {row['residual']:.0e} updates "
                f"{row['updates']} least {row['least_kept']:.1e} rotations {turned}"
            )
    for eta, rows in stretched.items():
        found = steps(rows)
        print(
            f"stretch at {eta}: not converged {sum(not r['converged'] for r in rows)}"
        )
        print(
            "  E - E_FCI, mEh",
            *(f"{1e3 * (r['energy'] - r['e_fci']):.3f}" for r in rows),
        )
        print("  kept", *(r["size"] for r in rows))
        print(
            "  second difference, mEh",
            *(f"{1e3 * d:.3f}" for d in second_differences(rows)),
        )
        crossed = [s for s in found if s[2]]
        ends = {x for s in crossed for x in s[:2]}
        quiet = [s for s in found if not ends & set(s[:2])]
        for what, some in (
            ("where kept counts change", crossed),
            ("away from any change", quiet),
        ):
            if some:
                x, y, _, jump = max(some, key=lambda s: abs(s[3]))
                print(f"  {len(some)} intervals {what}: up to {jump:.1e}, {x} to {y}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="")
    parser.add_argument("--gather", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary()
        return
    PIECES.mkdir(parents=True, exist_ok=True)
    for name, (function, *rest) in TASKS.items():
        path = PIECES / f"{name}.json"
        if args.gather or args.only not in name or path.exists():
            continue
        with numpy.errstate(all="ignore"):
            row = function(*rest)
        path.write_text(json.dumps(row))
        print(name, "done", flush=True)
    missing = [t for t in TASKS if not (PIECES / f"{t}.json").exists()]
    if missing:
        print(f"{len(missing)} of {len(TASKS)} tasks to run")
        return
    for name, groups in gather().items():
        write(name, groups)


if __name__ == "__main__":
    main()
