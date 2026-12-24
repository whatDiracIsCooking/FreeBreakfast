#!/usr/bin/env python3
"""icMRCCSD beside CCSD, CASPT2 and PC-NEVPT2, against FCI, on the four
curves of `states.CURVES`, every method over one case's h and g.

- `icmrccsd`: `solve.icmrccsd` at the note's default, the exact order and
  the reference relaxed.
- `caspt2`: `caspt2_reference.oracle`, no shift, internally contracted.
- `nevpt2`: PC-NEVPT2 by `qd_nevpt2_reference.pc_qd` at one root, its
  integral blocks made here from h and g.
- `ccsd`: PySCF's, over the closed-shell determinant of its own RHF in the
  correlated orbitals. The frozen core stays the case's, so FCI is the same.

`run(curves)` writes `results/benchmark/<curve>.json`:

- `points`, in order: `x`, `case`, the counts, `e_ref`, `e_fci`, and
  `methods`. A method's entry has `converged`, its last `residual` (|R| of
  icMRCCSD, |t_new - t| of CCSD, the linear solve's relative residual of
  CASPT2, None of NEVPT2, which solves nothing by iteration), `energy` and
  `error` = energy - e_fci (null when not finite), and fields of its own. A
  point that does not converge keeps its last energy, marked by
  `converged`; none is dropped.
- `summary`, a method to `largest`, its error of largest magnitude, and
  `nonparallelity`, the largest error less the smallest, over the
  converged points; `points` counts those. icMRCCSD's `kept_changes` are
  the points at which a class keeps another number of functions than at
  the one before: there the metric's cut can put a step in the curve.

The multireference methods each report the reference energy they computed,
`e_ref`, the same number as the case's. CCSD's is its determinant's,
`e_hf`.

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/ic_mr_ccsd/benchmark.py [--curve <name>] [--piece <case> <method>]

runs two pieces (a case and a method) at a time, once the cases are built,
and keeps each under `cache/benchmark/`, so a run stopped goes on from there.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import time
import types

import numpy
import solve
import states
from pyscf import ao2mo, cc, fci, gto, scf

RESULTS = states.HERE / "results" / "benchmark"
METHODS = ("icmrccsd", "caspt2", "nevpt2", "ccsd")
# RHF orbital gradient and CCSD amplitude step, both norms.
HF_GRADIENT = 1e-8
CCSD_STEP = 1e-8
# Tried in turn: (the part of each step taken, the first DIIS cycle, the most
# cycles). PySCF's own diverges on stretched N2, where a damped one converges.
CCSD_SOLVES = ((1.0, 0, 200), (0.2, 20, 1000))


# ------------------------------------------------------------- the methods


def icmrccsd(state: dict) -> dict:
    out = solve.icmrccsd(state)
    space, basis = states.space(state), out["basis"]
    c = space.embed(state["ci"])
    e_ref = float(numpy.vdot(c, space.apply_h(c, state["h"], state["g"])))
    return {
        "converged": bool(out["converged"]),
        "residual": out["history"][-1],
        "energy": float(out["energy"]),
        "e_ref": e_ref + state["e_const"],
        "eigenvalue": out["eigenvalue"],
        "overlap": abs(float(numpy.vdot(out["ci"], state["ci"]))),
        "macro_iterations": len(out["macro"]),
        "iterations": out["iterations"],
        "kept": {k: int(n) for k, n in basis.kept.items()},
    }


def caspt2(state: dict) -> dict:
    import caspt2_reference

    result = caspt2_reference.oracle(states.reference(state))
    plain = result["solutions"]["none"]
    least = [d for d in plain["least_denominator"].values() if d is not None]
    return {
        "converged": True,
        "residual": plain["residual"],
        "energy": result["e_ref"] + plain["total"],
        "e_ref": result["e_ref"],
        "norm": plain["norm"],
        "least_denominator": min(least),
        "kept": plain["kept"],
    }


def blocks(state: dict) -> dict:
    """The integrals `qd_nevpt2_reference` reads, under its
    `integral_blocks`' names, over the correlated orbitals."""
    h, g, nc = state["h"], state["g"], state["nc"]
    nocc = nc + state["na"]
    c, a, v = slice(0, nc), slice(nc, nocc), slice(nocc, None)
    gamma = numpy.zeros_like(h)
    gamma[c, c] = 2.0 * numpy.eye(nc)
    gamma[a, a] = fci.direct_spin1.make_rdm1(state["ci"], state["na"], state["nelec"])
    f = h + numpy.einsum("pqrs,rs->pq", g, gamma)
    f = f - 0.5 * numpy.einsum("psrq,rs->pq", g, gamma)
    for part in (f[c, c], f[v, v]):
        off = part - numpy.diag(numpy.diag(part))
        assert abs(off).max(initial=0.0) < 1e-6, "the orbitals are not canonical"
    core = h + 2.0 * numpy.einsum("pqii->pq", g[:, :, c, c])
    core = core - numpy.einsum("piiq->pq", g[:, c, c, :])
    e_core = state["e_const"] + numpy.trace(h[c, c]) + numpy.trace(core[c, c])
    sr = g[v, a][:, :, a, a].transpose(0, 2, 1, 3)
    pacv = g[:, a][:, :, c, v]
    papa = g[:, a, :, a]
    return {
        "h1e": core[a, a],
        "h2e": g[a, a, a, a].transpose(0, 2, 1, 3),
        "e_const": float(e_core),
        "e_core": numpy.diag(f)[c].copy(),
        "e_virt": numpy.diag(f)[v].copy(),
        "h1e_v_Sr": core[v, a] - numpy.einsum("mbbn->mn", sr),
        "h1e_v_Si": core[a, c],
        "h1e_v_Sir": core[v, c],
        "_h2e_v_Sr": sr,
        "_h2e_v_Si": g[a, c, a, a].transpose(0, 2, 1, 3),
        "_cvcv": g[c, v, c, v],
        "_h2e_v_Sijr": pacv[c].transpose(3, 1, 2, 0),
        "_h2e_v_Srsi": pacv[v].transpose(3, 0, 2, 1),
        "_h2e_v_Srs": papa[v, :, v].transpose(0, 2, 1, 3),
        "_h2e_v_Sij": papa[c, :, c].transpose(1, 3, 0, 2),
        "_h2e_v1_Sir": g[v, c, a, a].transpose(0, 2, 1, 3),
        "_h2e_v2_Sir": papa[v, :, c].transpose(0, 3, 1, 2),
    }


def nevpt2_classes(state: dict) -> tuple[dict, float, list]:
    """PC-NEVPT2's energy per class, the reference's total energy and the
    classes `pc_qd` refuses (an intruder, or a metric of zero)."""
    import qd_nevpt2_reference as qd

    blk = blocks(state)
    root = types.SimpleNamespace(
        name=state["name"],
        blocks=blk,
        ci=[state["ci"]],
        casci=types.SimpleNamespace(ncas=state["na"], nelecas=state["nelec"]),
        energies=numpy.array([state["e_ref"]]),
    )
    rdms = qd.transition_rdms(root)[0]
    # Sijrs has no active label: MP2's sum, which `pc_qd` takes as given.
    g = blk["_cvcv"]
    e_c, e_v = blk["e_core"], blk["e_virt"]
    gap = e_v[None, :, None, None] + e_v - e_c[:, None, None, None] - e_c[:, None]
    direct = numpy.zeros((1, 1, qd.NCLASS))
    direct[0, 0, qd.CLASSES_INDEX["Sijrs"]] = -(
        g * (2.0 * g - g.transpose(0, 3, 2, 1)) / gap
    ).sum()
    out, info = qd.pc_qd(root, rdms, {"couplings": direct})
    energies = out["pc_class_energies"][0]
    d = rdms[0, 0]
    pairs = d["dm2"] - numpy.einsum("qr,ps->pqrs", numpy.eye(state["na"]), d["dm1"])
    e_ref = blk["e_const"] + numpy.vdot(blk["h1e"], d["dm1"])
    e_ref += 0.5 * numpy.vdot(blk["h2e"].transpose(0, 2, 1, 3), pairs)
    by_class = {k: float(energies[n]) for k, n in qd.CLASSES_INDEX.items()}
    return by_class, float(e_ref), info["refusals"]


def nevpt2(state: dict) -> dict:
    by_class, e_ref, refusals = nevpt2_classes(state)
    # A class with no orbitals to excite from or to has nothing to refuse.
    outer = {"i": state["nc"], "j": state["nc"], "r": state["nv"], "s": state["nv"]}
    refused = [r for r in refusals if all(outer[x] for x in r["class"][1:])]
    return {
        "converged": not refused,
        "residual": None,
        "energy": e_ref + sum(by_class.values()),
        "e_ref": e_ref,
        "classes": by_class,
        "refused": refused,
    }


def hartree_fock(state: dict):
    """PySCF's closed-shell SCF over h and g, from the determinant of the
    most occupied natural orbitals."""
    m, nc = len(state["h"]), state["nc"]
    mol = gto.M(verbose=0)
    mol.nelectron = 2 * nc + sum(state["nelec"])
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *args: state["h"]
    mf.get_ovlp = lambda *args: numpy.eye(m)
    mf.energy_nuc = lambda *args: state["e_const"]
    mf._eri = ao2mo.restore(8, state["g"], m)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, HF_GRADIENT, 200
    a = slice(nc, nc + state["na"])
    gamma = fci.direct_spin1.make_rdm1(state["ci"], state["na"], state["nelec"])
    _, natural = numpy.linalg.eigh(gamma)
    occupied = natural[:, state["na"] - state["nelec"][0] :]
    dm = numpy.zeros((m, m))
    dm[range(nc), range(nc)] = 2.0
    dm[a, a] = 2.0 * occupied @ occupied.T
    mf.kernel(dm)
    if not mf.converged:
        mf = mf.newton()
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, HF_GRADIENT, 200
        mf.kernel(dm)
    return mf


def ccsd(state: dict) -> dict:
    mf = hartree_fock(state)
    solver = cc.CCSD(mf)
    solver.verbose = 0
    solver.conv_tol, solver.conv_tol_normt = 1e-10, CCSD_STEP
    for damping, diis_start, cycles in CCSD_SOLVES:
        solver.iterative_damping, solver.diis_start_cycle = damping, diis_start
        solver.max_cycle = cycles
        with numpy.errstate(all="ignore"):
            solver.kernel()
        if solver.converged:
            break
    t1, t2 = solver.t1, solver.t2
    new1, new2 = solver.update_amps(t1, t2, solver.ao2mo())
    step = math.hypot(numpy.linalg.norm(new1 - t1), numpy.linalg.norm(new2 - t2))
    return {
        "converged": bool(mf.converged and solver.converged),
        "residual": step,
        "energy": float(solver.e_tot),
        "e_hf": float(mf.e_tot),
        "hf_converged": bool(mf.converged),
        "hf_stable": bool(mf.stability(return_status=True)[2]),
        "iterations": solver.cycles,
        "damping": damping,
        "largest_t2": float(abs(t2).max()),
    }


FUNCTIONS = {"icmrccsd": icmrccsd, "caspt2": caspt2, "nevpt2": nevpt2, "ccsd": ccsd}


# --------------------------------------------------------------- the table


def finite(x):
    """JSON has no infinity: null for it, and for a number that is not one."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [finite(v) for v in x]
    if isinstance(x, float | numpy.floating):
        return float(x) if math.isfinite(x) else None
    return x


def entry(case: str, method: str) -> dict:
    state = states.load(case)
    out = finite(FUNCTIONS[method](state))
    energy = out["energy"]
    out["error"] = None if energy is None else energy - state["e_fci"]
    return out


def piece(case: str, method: str) -> dict:
    """`entry`, kept under `cache/` and made once per build of the case."""
    file = states.CACHE / "benchmark" / f"{case}-{method}.json"
    e_ref = states.load(case)["e_ref"]
    if file.exists():
        kept = json.loads(file.read_text())
        if abs(kept["case_e_ref"] - e_ref) < 1e-9:
            return kept["entry"]
    start = time.perf_counter()
    out = entry(case, method)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"case_e_ref": e_ref, "entry": out}))
    print(
        f"{case} {method}: error {out['error']}, converged {out['converged']}, "
        f"{time.perf_counter() - start:.1f} s",
        flush=True,
    )
    return out


def summary(points: list) -> dict:
    """Each method's largest error and non-parallelity over its converged
    points."""
    out = {}
    for method in METHODS:
        entries = [p["methods"][method] for p in points if method in p["methods"]]
        errors = [e["error"] for e in entries if e["converged"]]
        out[method] = {
            "points": len(errors),
            "largest": max(errors, key=abs) if errors else None,
            "nonparallelity": max(errors) - min(errors) if errors else None,
        }
    kept = [(p["x"], p["methods"]["icmrccsd"]["kept"]) for p in points]
    out["icmrccsd"]["kept_changes"] = [
        {"x": x, "classes": {k: [old[k], new[k]] for k in new if new[k] != old[k]}}
        for (_, old), (x, new) in itertools.pairwise(kept)
        if new != old
    ]
    return out


def path(curve: str):
    return RESULTS / f"{curve}.json"


def read(curve: str) -> dict:
    return json.loads(path(curve).read_text())


def write(curve: str, points: list) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = {"curve": curve, "points": points, "summary": summary(points)}
    text = json.dumps(table, separators=(",", ":"), allow_nan=False)
    path(curve).write_text(text.replace('{"x":', '\n{"x":') + "\n")


def point(x: float, case: str) -> dict:
    state = states.load(case)
    counts = {k: state[k] for k in ("nfrozen", "nc", "na", "nv", "e_ref", "e_fci")}
    return {"x": x, "case": case} | counts | {"methods": {}}


def run(curves, processes: int = 2) -> None:
    """The curves' tables, `processes` pieces at a time."""
    jobs = [(p, m) for c in curves for p in states.CURVES[c].values() for m in METHODS]
    for case in dict.fromkeys(case for case, _ in jobs):
        states.load(case)
    # Fresh processes: PySCF's and BLAS's threads do not survive a fork.
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        done = dict(zip(jobs, pool.starmap(piece, jobs, chunksize=1), strict=True))
    for curve in curves:
        points = [point(x, case) for x, case in states.CURVES[curve].items()]
        for p in points:
            p["methods"] = {m: done[p["case"], m] for m in METHODS}
        write(curve, points)


def show(curve: str) -> None:
    """The table, errors in millihartree; `*` marks a point not converged."""
    table = read(curve)
    print(f"{curve:<12}{'E_FCI':>14}" + "".join(f"{m:>12}" for m in METHODS))
    for p in table["points"]:
        cells = ""
        for m in METHODS:
            e = p["methods"].get(m)
            text = "-" if e is None or e["error"] is None else f"{1e3 * e['error']:.3f}"
            cells += f"{text + ('' if e is None or e['converged'] else '*'):>12}"
        print(f"{p['x']:<12g}{p['e_fci']:>14.8f}" + cells)
    for key in ("largest", "nonparallelity"):
        values = [table["summary"][m][key] for m in METHODS]
        cells = [f"{'-' if v is None else f'{1e3 * v:.3f}':>12}" for v in values]
        print(f"{key:<26}" + "".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--curve", choices=states.CURVES, action="append")
    parser.add_argument("--piece", nargs=2, metavar=("CASE", "METHOD"))
    parser.add_argument("--show", action="store_true", help="print the tables only")
    args = parser.parse_args()
    if args.piece:
        piece(*args.piece)
        return
    curves = args.curve or list(states.CURVES)
    if not args.show:
        run(curves)
    for curve in curves:
        show(curve)


if __name__ == "__main__":
    main()
