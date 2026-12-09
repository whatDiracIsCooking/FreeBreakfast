#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/dw_casscf_derivatives.json and its .npy
orbitals: the dynamically weighted DF-CASSCF's gradient and coupling
references (docs/casscf_gradient.md, "Dynamic weights"), the skew H2CO
of `casscf_nac.json`'s `h2co_skew_ccpvdz_sa3` (C1, so nothing vanishes by
symmetry), CAS(4,3), two singlets, cc-pVDZ over cc-pVDZ-JKFIT, at beta =
3 and 10 Eh^-1.

PySCF has no dynamically weighted method, so both are differences over
`dw_casscf_reference.py`'s outer loop: its fixed-weight `state_average_`
(`casscf`), restarted with the weights reset from the roots (`weights`)
until no weight moves by 1e-10, each solve polished by
`casscf_gradient_reference.py`'s Newton steps to |g| < 1e-10.

**R0.** From the exact RHF's orbitals at equal weights, the loop is run
twice, its inner solves by mc1step and by mc2step; the two fixed points'
energies and weights must agree to 1e-9 (`checks.two_start`). The mc1step
one is put in canonical orbitals (`casscf_gradient_reference.canonical`,
the CI re-solved densely) and its CI signed by `casscf_nac_reference.py`'s
rule (`signed`). Written: the energies, the weights, |g|, the CI, and the
orbitals (a .npy, the tree's AO order and normalization), so a test can
start from them.

**The differences.** Along `casscf_nac_reference.direction`'s committed
random unit displacement d (the unequal-weight coupling's), the loop is
re-converged at R0 + k h d, k = -2, -1, 1, 2, by that script's
`finite_difference`, which carries the R0 orbitals (Lowdin), converges a
fixed-weight solve, and takes the states' overlaps <I(R0)|J(R)>
(`ci_overlap`), each root phased to its own at R0 and a swap refused. Its
`polish` is replaced, for the call, by the whole outer loop at the
displaced geometry, from that solve: the function is shared, not copied.
The same four displaced fixed points give each root's energy, so

- the gradient, d . grad E_I, is the five-point difference of E_I, and
- the coupling, d . d_IJ = <I|d J/d(h d)>, the five-point difference of
  the overlaps, both recorded beside the three-point value over the same
  points.

**Error estimates.** Each value's estimate is |five-point - three-point|,
which bounds the truncation, plus NOISE / h, the energies' and overlaps'
1e-10 over the step. The tool refuses to write one over ERROR_BAR
(hartree/bohr, bohr^-1): a larger one means a displaced loop did not
converge. At h = 5e-3 root 0's gradient at beta 3 has an estimate of
2.1e-6, the three-point value's h^2 f'''/6 (casscf_nac.json's unequal
case found 5.6e-6 there), so the step is 1e-3, as there: 25 times less
truncation, a noise floor of 1e-7.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/dw_casscf_derivative_reference.py

Re-run it to regenerate; the files are never hand-edited. A rerun agrees
to threaded rounding, not byte for byte.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time
from unittest import mock

import numpy
import pyscf
from pyscf import gto, scf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import casscf_nac_reference as nac  # noqa: E402
import dw_casscf_reference as dw  # noqa: E402
from casscf_gradient_reference import (  # noqa: E402
    CONVERGED_AGREEMENT,
    DATA,
    aux_basis,
    canonical,
    check_aux,
    derivatives,
    fitted_scf,
    matrix,
    molecule,
    polish,
    rows,
)

STEM = "dw_casscf_derivatives"
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/dw_casscf_derivative_reference.py"
)

NAME = "h2co_skew_ccpvdz_dw2"
CASE = {
    "name": NAME,
    "atoms": nac.FORMALDEHYDE_SKEW,
    "basis": "cc-pvdz",
    "cas": (4, 3),
    "weights": [0.5, 0.5],
}
NROOTS = 2
BETAS = [3.0, 10.0]
# The five-point stencil's step (bohr); see the module docstring.
STEP = 1e-3
# The energies' and overlaps' error at each point, whose 1e-10 over STEP
# joins the truncation in each estimate.
NOISE = 1e-10
# The most a recorded estimate may be, and the antisymmetry |s_01 + s_10|
# of the coupling's differences, which an exact derivative holds exactly.
ERROR_BAR = 1e-6
ANTISYMMETRY = 1e-6


def outer_loop(mf, auxbasis, beta: float, mo, ci, w, kind: str) -> dict:
    """`dw_casscf_reference.py`'s loop from (mo, ci) at weights w, each
    inner solve by `kind` ("kernel", mc1step, or "mc2step") then polished:
    the fixed point's solver, orbitals, energies, weights (those of its last
    solve), |g| and outer iterations."""
    nelecas, ncas = CASE["cas"]
    w = numpy.asarray(w, dtype=float)
    for outer in range(1, dw.OUTER_CYCLES + 1):
        mc = dw.casscf(mf, ncas, nelecas, w, auxbasis)
        getattr(mc, kind)(mo, ci)
        mo = polish(NAME, mc, mc.mo_coeff, list(w))
        energies, _, _, g, _ = derivatives(mc, mo, list(w))
        ci = mc.ci
        new = dw.weights(beta, energies)
        if float(numpy.abs(new - w).max()) < dw.WEIGHTS_MOVE:
            return {
                "mc": mc,
                "mo": mo,
                "energies": [float(e) for e in energies],
                "weights": [float(x) for x in w],
                "gradient_norm": float(numpy.linalg.norm(g)),
                "outer_iterations": outer,
            }
        w = new
    raise AssertionError(f"beta {beta}: the weights did not settle ({kind})")


def reference_point(mol, auxbasis, start, beta: float) -> tuple[dict, dict]:
    """The fixed point at R0 from mc1step and from mc2step, which must
    agree; the mc1step one canonical and signed, and the agreement."""
    found = {}
    for kind in ("kernel", "mc2step"):
        began = time.perf_counter()
        mf = fitted_scf(mol, auxbasis, start)
        found[kind] = outer_loop(mf, auxbasis, beta, start, None, [0.5, 0.5], kind)
        print(
            f"beta {beta}: R0 by {kind}: {time.perf_counter() - began:.0f} s, "
            f"E {found[kind]['energies']} w {found[kind]['weights']} "
            f"outer {found[kind]['outer_iterations']}",
            flush=True,
        )
    a, b = found["kernel"], found["mc2step"]
    agreement = max(
        float(numpy.abs(numpy.subtract(a["energies"], b["energies"])).max()),
        float(numpy.abs(numpy.subtract(a["weights"], b["weights"])).max()),
    )
    assert agreement < CONVERGED_AGREEMENT, f"beta {beta}: two starts by {agreement}"
    check_aux(NAME, a["mc"], mol, auxbasis)
    state = canonical(NAME, a["mc"], a["mo"], a["weights"])
    miss = float(numpy.abs(numpy.subtract(state["energies"], a["energies"])).max())
    assert miss < CONVERGED_AGREEMENT, f"beta {beta}: canonical orbitals by {miss}"
    state["ci"] = nac.signed(NAME, state["ci"])
    return {**a, "state": state}, {"two_start": agreement}


def displaced(case: dict, mol, state: dict, auxbasis, beta: float, along, step):
    """`casscf_nac_reference.finite_difference` with its polish the whole
    outer loop: the overlaps' five- and three-point differences, and each
    displaced fixed point (k = -2, -1, 1, 2, in that order)."""
    points = []

    def dynamic(name, mc, mo, w):
        began = time.perf_counter()
        point = outer_loop(mc._scf, auxbasis, beta, mo, mc.ci, w, "kernel")
        point.pop("mc")
        points.append(point)
        print(
            f"beta {beta}: displaced loop {len(points)}: "
            f"{time.perf_counter() - began:.0f} s, outer "
            f"{point['outer_iterations']}, |g| {point['gradient_norm']:.1e}",
            flush=True,
        )
        return point.pop("mo")

    with mock.patch.object(nac, "polish", dynamic):
        five, three = nac.finite_difference(case, mol, state, auxbasis, along, step)
    assert len(points) == 4, f"beta {beta}: {len(points)} displaced points"
    return five, three, dict(zip((-2, -1, 1, 2), points, strict=True))


def estimate(five: float, three: float, step: float, what: str) -> float:
    value = abs(five - three) + NOISE / step
    print(f"{what}: five-point {five:.12f}, error estimate {value:.2e}", flush=True)
    assert value < ERROR_BAR, f"{what}: error estimate {value}"
    return value


def beta_reference(mol, auxbasis, start, beta: float, step: float):
    """One beta's record and its arrays."""
    r0, checks = reference_point(mol, auxbasis, start, beta)
    state = r0["state"]
    case = dict(CASE, weights=r0["weights"])
    along = nac.direction(case)
    five, three, points = displaced(case, mol, state, auxbasis, beta, along, step)

    energies = {k: numpy.array(p["energies"]) for k, p in points.items()}
    slope5 = (energies[-2] - 8 * energies[-1] + 8 * energies[1] - energies[2]) / (
        12 * step
    )
    slope3 = (energies[1] - energies[-1]) / (2 * step)
    gradient = []
    for root in range(NROOTS):
        what = f"beta {beta}: root {root}'s gradient"
        gradient.append(
            {
                "root": root,
                "directional": float(slope5[root]),
                "three_point": float(slope3[root]),
                "error_estimate": estimate(slope5[root], slope3[root], step, what),
            }
        )
    couplings = []
    for bra, ket in itertools.permutations(range(NROOTS), 2):
        what = f"beta {beta}: ({bra}, {ket})'s coupling"
        couplings.append(
            {
                "bra": bra,
                "ket": ket,
                "energy_gap": float(state["energies"][ket] - state["energies"][bra]),
                "directional": float(five[bra, ket]),
                "three_point": float(three[bra, ket]),
                "error_estimate": estimate(five[bra, ket], three[bra, ket], step, what),
            }
        )
    antisymmetry = abs(float(five[0, 1] + five[1, 0]))
    assert antisymmetry < ANTISYMMETRY, f"beta {beta}: antisymmetry {antisymmetry}"
    checks.update(
        {
            "gradient_error": max(g["error_estimate"] for g in gradient),
            "coupling_error": max(c["error_estimate"] for c in couplings),
            "antisymmetry": antisymmetry,
            "displaced_gradient_norm": max(p["gradient_norm"] for p in points.values()),
        }
    )
    weights = r0["weights"]
    record = {
        "beta": beta,
        "weights": weights,
        "energies": [float(e) for e in state["energies"]],
        "energy": float(numpy.dot(weights, state["energies"])),
        "gradient_norm": r0["gradient_norm"],
        "outer_iterations": r0["outer_iterations"],
        "orbitals": {
            "core_energies": [float(e) for e in state["core_energies"]],
            "virtual_energies": [float(e) for e in state["virtual_energies"]],
            "natural_occupations": [float(n) for n in state["natural_occupations"]],
        },
        "ci": [matrix(c) for c in state["ci"]],
        "gradient": gradient,
        "couplings": couplings,
        "displaced": [
            {
                "k": k,
                "energies": p["energies"],
                "weights": p["weights"],
                "gradient_norm": p["gradient_norm"],
                "outer_iterations": p["outer_iterations"],
            }
            for k, p in points.items()
        ],
        "checks": checks,
    }
    print(f"beta {beta}:", json.dumps(checks), flush=True)
    return record, {"c": nac.tree_orbitals(CASE, mol, state["mo"])}


def label(beta: float) -> str:
    return f"beta{beta:g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument("--beta", type=float, action="append", help="only these")
    parser.add_argument("--step", type=float, default=STEP, help="bohr")
    args = parser.parse_args()
    betas = args.beta or BETAS
    if (args.beta or args.step != STEP) and args.out == DATA:
        raise SystemExit("a subset of the betas or a step: pass --out")
    args.out.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()

    mol = molecule(CASE)
    auxbasis, aux_provenance = aux_basis(CASE, mol)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, "RHF did not converge"

    written = []
    for beta in betas:
        record, arrays = beta_reference(mol, auxbasis, mf.mo_coeff, beta, args.step)
        record["arrays"] = {
            k: nac.save(args.out, f"{STEM}_{label(beta)}_{k}", v)
            for k, v in arrays.items()
        }
        written.append(record)
    doc = {
        "description": "Dynamically weighted DF-CASSCF (w_r = sech^2(beta "
        "(E_r - E_0)) / sum_s sech^2(beta (E_s - E_0))) of the skew H2CO, "
        "CAS(4,3), two singlets, over this tree's data/basis and "
        "data/aux_basis files, PySCF's fixed-weight state average in an "
        "outer loop resetting the weights until none moves by 1e-10, each "
        "solve polished to |g| < 1e-10. Per beta, the fixed point at R0 "
        "(canonical orbitals, signed CI) and, along 'direction', each "
        "root's directional gradient d . grad E_I by a five-point "
        "difference of its energy and each ordered pair's directional "
        "coupling d . d_IJ = <I|dJ> by a five-point difference of the "
        "states' overlaps <I(R0)|J(R)>, each with the three-point value "
        "and an error estimate |five - three| + 1e-10 / step. Hartree, "
        "bohr; arrays '<f8' Fortran-order .npy beside this file, c in the "
        "tree's AO order and normalization",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": COMMAND,
        },
        "name": NAME,
        "from": "casscf_nac.json h2co_skew_ccpvdz_sa3",
        "basis": CASE["basis"],
        "aux_basis": aux_provenance,
        "charge": 0,
        "atoms": [
            {"symbol": symbol, "z": gto.charge(symbol), "coord": list(coord)}
            for symbol, coord in CASE["atoms"]
        ],
        "electrons": int(mol.nelectron),
        "nao": int(mol.nao),
        "nmo": int(mf.mo_coeff.shape[1]),
        "ncore": (int(mol.nelectron) - CASE["cas"][0]) // 2,
        "ncas": CASE["cas"][1],
        "nelecas": CASE["cas"][0],
        "direction": rows(nac.direction(CASE)),
        "step": args.step,
        "cases": written,
    }
    manifest = args.out / f"{STEM}.json"
    manifest.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {manifest} in {time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
