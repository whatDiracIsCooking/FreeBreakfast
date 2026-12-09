#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/casscf_nac.json and its .npy orbitals: the
DF SA-CASSCF nonadiabatic couplings the fixed-weight coupling tests read
(docs/casscf_gradient.md, "The coupling").

Carried from `cpp-final:tools/emit/casscf_nac_reference.py`, its
equal-weight cases, checks and keys unchanged but the fitting-set ladder
(below), over `casscf_gradient_reference.py`'s CASSCF: for each case the
density-fitted state-averaged CASSCF is converged by mc1step and by
mc2step to one minimum, polished by Newton steps to |g| < 1e-10, put in
canonical orbitals (`mc.canonicalize(sort=True, cas_natorb=True)`) and
its CI re-solved densely, over a DF-RHF `_scf` sharing the CASSCF's
`with_df`, so every two-electron quantity is over this tree's
data/aux_basis file. Both sets are read from the tree's own BSE JSON.

**Equal weights: PySCF's couplings.** For every ordered pair (I, J) of
the roots, PySCF's analytic derivative coupling d_IJ = <I|d J/dR> and its
pieces. PySCF 2.14's `pyscf.nac.sacasscf.NonAdiabaticCouplings` derives
from the non-DF `grad.sacasscf.Gradients`; `DFNonAdiabaticCouplings`
below puts its NAC methods (the transition RDMs in place of a root's, the
core and nuclear terms removed, the CSF term) over
`df.grad.sacasscf.Gradients`, whose Lagrange terms and DF-CASSCF
Hellmann-Feynman gradient are fitted. The total coupling is checked
against a five-point difference of the fitted states' overlaps
<I(R0)|J(R)> along a random unit displacement (`finite_difference`,
`ci_overlap`), which also fixes which state is the bra: PySCF's
`kernel(state=(I, J))` is <I|d J/dR> = h_IJ / (E_J - E_I) + d^CSF_IJ, the
reverse of what its docstring says, and the tool calls it so.

**Unequal weights: the overlaps' difference.** PySCF refuses unequal
weights in SA gradients and couplings. For the skewed SA-3 at (0.5, 0.3,
0.2) the file records, for every ordered pair, the directional coupling
d . d_IJ along one committed random unit displacement d, by the same
five-point difference of the overlaps, with its error estimate (the
five-point value less the three-point one over the same points); the
tool refuses to write one over UNEQUAL_ERROR. With it, the converged
orbitals (a .npy, in the tree's AO order and normalization), the signed
CI vectors and the energies at R0.

**Signs.** A coupling changes sign with either state's phase. After the
dense re-solve, each CI vector is signed so that its first coefficient,
in row-major (alpha string, beta string) order, of magnitude within 1e-8
of its largest is positive; the tool refuses a vector with a coefficient
between 1e-8 and 1e-4 short of its largest, where that choice would be
fragile. The orbitals' signs are PySCF's.

**No fitting-set ladder.** The C++ tool also compared the fitted
couplings with PySCF's exact ones over cc-pVDZ-, cc-pVTZ- and
cc-pVQZ-JKFIT; the tree carries no cc-pVQZ-JKFIT, and the overlap
difference already checks the DF patch, so the ladder stays at the tag.

`ci_overlap` and `finite_difference` are importable: the dynamically
weighted couplings' generator uses them.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_nac_reference.py

Re-run it to regenerate; the files are never hand-edited. A rerun agrees
to threaded rounding, not byte for byte.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys

import numpy
import pyscf
from pyscf import fci, gto, lib, scf
from pyscf.df.grad import casscf as dfcasscf_grad
from pyscf.df.grad import rhf as dfrhf_grad
from pyscf.df.grad import sacasscf as dfsacasscf_grad
from pyscf.grad import casscf as casscf_grad
from pyscf.nac import sacasscf as nac_sacasscf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from casscf_gradient_reference import (  # noqa: E402
    BASES,
    DATA,
    FORMALDEHYDE,
    aux_basis,
    build,
    check_aux,
    check_recorded,
    matrix,
    minimum,
    molecule,
    optimize,
    polish,
    rows,
    spin_roots,
)
from casscf_reference import molecule_reference, tree_rows  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
STEM = "casscf_nac"
OUT = DATA / f"{STEM}.json"

COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_nac_reference.py"
)

# Formaldehyde pyramidalized and twisted (bohr): C1, so no coupling
# component vanishes by symmetry.
FORMALDEHYDE_SKEW = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.12, -0.08, 2.29)),
    ("H", (0.45, 1.74, -1.13)),
    ("H", (-0.31, -1.81, -1.02)),
]

# All cc-pVDZ over cc-pVDZ-JKFIT, CAS(4,3) frontier (1b1 pi, 2b2 n, 2b1 pi*
# at the planar geometry). The equal-weight cases are PySCF's; the
# unequal one ("unequal") the overlaps' difference alone.
CASES = [
    {
        "name": "h2co_ccpvdz_sa2",
        "from": "h2co_ccpvdz_sa2",
        "atoms": FORMALDEHYDE,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": [0.5, 0.5],
    },
    {
        "name": "h2co_skew_ccpvdz_sa3",
        "atoms": FORMALDEHYDE_SKEW,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": [1 / 3, 1 / 3, 1 / 3],
    },
    {
        "name": "h2co_skew_ccpvdz_sa3_unequal",
        "atoms": FORMALDEHYDE_SKEW,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": [0.5, 0.3, 0.2],
        "unequal": True,
    },
]

# The Lagrange solve's tolerances (PySCF's defaults: rtol 1e-7, atol 1e-12).
LAGRANGE_RTOL = 1e-12
LAGRANGE_ATOL = 1e-14
# The CI sign rule's tie band and the margin it must clear.
SIGN_TIE = 1e-8
SIGN_MARGIN = 1e-4
# PySCF's own NAC rerun, the pieces' sums, d_IJ + d_JI, h_IJ - h_JI and the
# CSF-free coupling's translational sum.
RERUN_TOL = 1e-9
PIECES_TOL = 1e-10
ANTISYMMETRY_TOL = 1e-8
TRANSLATION_TOL = 1e-8
# The overlap finite difference: the five-point stencil's step (bohr), the
# direction's seed, and the tolerance on each pair's directional derivative
# against PySCF's analytic one.
FD_STEP = 5e-3
FD_SEED = 658
FD_TOL = 1e-6
# At unequal weights: the most the error estimate (five-point less
# three-point) of a recorded directional coupling may be, bohr^-1, and the
# antisymmetry |s_IJ + s_JI| of the differences, which an exact derivative
# holds exactly.
UNEQUAL_ERROR = 1e-6
UNEQUAL_ANTISYMMETRY = 1e-6
# Its step (bohr): at FD_STEP the three-point value is 5.6e-6 off the
# five-point one (its error h^2 f'''/6), over UNEQUAL_ERROR; at 1e-3 it is
# 25 times smaller.
UNEQUAL_STEP = 1e-3


class DFNonAdiabaticCouplings(
    nac_sacasscf.NonAdiabaticCouplings, dfsacasscf_grad.Gradients
):
    """PySCF's SA-CASSCF NACs over the DF SA-CASSCF gradient.

    The NAC class calls `sacasscf_grad.Gradients.kernel` by name, past the
    DF class's kernel, so this kernel does what that one does: hand it a
    DF-RHF mf_grad and make `casscf_grad.Gradients` (which both
    `get_ham_response`s build) the DF-CASSCF gradient. `get_LdotJnuc` comes
    from the DF class through the MRO."""

    def __init__(self, mc, state=None, mult_ediff=False, use_etfs=False):
        self.auxbasis_response = True
        nac_sacasscf.NonAdiabaticCouplings.__init__(
            self, mc, state=state, mult_ediff=mult_ediff, use_etfs=use_etfs
        )

    def kernel(self, *args, **kwargs):
        if kwargs.get("mf_grad") is None:
            kwargs["mf_grad"] = dfrhf_grad.Gradients(self.base._scf)
        with lib.temporary_env(casscf_grad, Gradients=dfcasscf_grad.Gradients):
            return nac_sacasscf.NonAdiabaticCouplings.kernel(self, *args, **kwargs)


def signed(name: str, vectors: list) -> list:
    """Each CI vector under the sign rule in the module docstring."""
    out = []
    for vector in vectors:
        flat = numpy.abs(vector.ravel())
        top = flat.max()
        near = flat[(flat < top - SIGN_TIE) & (flat > top - SIGN_MARGIN)]
        assert near.size == 0, f"{name}: the CI sign rule is fragile"
        first = int(numpy.argmax(flat >= top - SIGN_TIE))
        out.append(vector if vector.ravel()[first] > 0 else -vector)
    return out


def couplings(mc, state: dict) -> dict:
    """Every ordered pair's couplings at the state, with their pieces,
    transition RDMs and multipliers."""
    mc.mo_coeff, mc.ci = state["mo"], list(state["ci"])
    mc.fcisolver.e_states = list(state["energies"])
    ncas, nelecas = mc.ncas, mc.nelecas
    out = {}
    for bra, ket in itertools.permutations(range(len(state["ci"])), 2):

        def nac(bra=bra, ket=ket, **kwargs):
            method = DFNonAdiabaticCouplings(mc, state=(bra, ket))
            method.verbose = 0
            method.conv_rtol, method.conv_atol = LAGRANGE_RTOL, LAGRANGE_ATOL
            return method, method.kernel(state=(bra, ket), **kwargs)

        _, total = nac(use_etfs=False)
        _, etf = nac(use_etfs=True)
        record = {"total": total, "etf": etf}
        method, h = nac(use_etfs=True, mult_ediff=True)
        record["h"] = h
        record["csf"] = nac_sacasscf.nac_csf(
            method, state=(bra, ket), mf_grad=dfrhf_grad.Gradients(mc._scf)
        )
        record.update(pieces(method, mc, state, bra, ket))
        ci = state["ci"]
        t1, t2 = fci.direct_spin1.trans_rdm12(ci[bra], ci[ket], ncas, nelecas)
        record["rdm"] = {
            "trans_1": t1,
            "trans_2": t2,
            "sym_1": 0.5 * (t1 + t1.T),
            "sym_2": 0.5 * (t2 + t2.transpose(1, 0, 3, 2)),
        }
        out[(bra, ket)] = record
    return out


def pieces(method, mc, state: dict, bra: int, ket: int) -> dict:
    """h_IJ's Hellmann-Feynman and Lagrange halves, the transition orbital
    gradient b and the multipliers z, from the h_IJ run's own solve."""
    mo, ci = state["mo"], list(state["ci"])
    mf_grad = dfrhf_grad.Gradients(mc._scf)
    with lib.temporary_env(casscf_grad, Gradients=dfcasscf_grad.Gradients):
        hellmann_feynman = method.get_ham_response(
            state=(bra, ket), mo=mo, ci=ci, mf_grad=mf_grad, use_etfs=True
        )
        lagrange = method.get_LdotJnuc(
            method.Lvec, state=(bra, ket), mo=mo, ci=ci, mf_grad=mf_grad
        )
        b = method.get_wfn_response(state=(bra, ket), mo=mo, ci=ci)
        aop, _ = method.get_Aop_Adiag(state=(bra, ket), mo=mo, ci=ci)
    assert method.converged, f"({bra}, {ket}): the Lagrange solve did not converge"
    z = method.Lvec
    _, z_ci = method.unpack_uniq_var(z)
    return {
        "hellmann_feynman": hellmann_feynman,
        "lagrange": lagrange,
        "b": {
            "orbital": b[: method.ngorb],
            "ci_norm": float(numpy.linalg.norm(b[method.ngorb :])),
        },
        "z": {
            "orbital": z[: method.ngorb],
            "ci": z_ci,
            "residual": float(numpy.linalg.norm(aop(z) + b)),
        },
    }


def ci_overlap(mol0, mo0, ci0, mol1, mo1, ci1, ncore, ncas, nelecas) -> numpy.ndarray:
    """<I(mol0)|J(mol1)> for every root pair, by determinant overlaps over
    the two geometries' orbitals and the mixed AO overlap."""
    s = mo0.T @ gto.intor_cross("int1e_ovlp", mol0, mol1) @ mo1
    core = list(range(ncore))

    def strings(n):
        return [
            core + [ncore + p for p in range(ncas) if bits >> p & 1]
            for bits in fci.cistring.make_strings(range(ncas), n)
        ]

    def table(n):
        occ = strings(n)
        return numpy.array(
            [[numpy.linalg.det(s[numpy.ix_(a, b)]) for b in occ] for a in occ]
        )

    da, db = table(nelecas[0]), table(nelecas[1])
    return numpy.array([[numpy.sum(c0 * (da @ c1 @ db.T)) for c1 in ci1] for c0 in ci0])


def direction(case: dict) -> numpy.ndarray:
    """The committed random unit displacement, n_atom x 3."""
    shape = (len(case["atoms"]), 3)
    d = numpy.random.default_rng(FD_SEED).standard_normal(shape)
    return d / numpy.linalg.norm(d)


def finite_difference(
    case: dict, mol0, state: dict, auxbasis, along: numpy.ndarray, step=FD_STEP
):
    """d/dh <I(R0)|J(R0 + h along)> at h = 0 for every root pair, by the
    five-point and the three-point differences over the same points: the
    displaced states re-converged (mc1step from the Löwdin-carried R0
    orbitals, polished) at the case's weights, each root phased to its own
    root at R0. Their difference is the five-point value's error estimate."""
    name, weights = case["name"], case["weights"]
    nelecas, ncas = case["cas"]
    coords = numpy.array([r for _, r in case["atoms"]], dtype=float)
    s = {}
    for k in (-2, -1, 1, 2):
        moved = dict(
            case,
            atoms=[
                (sym, tuple(r))
                for (sym, _), r in zip(
                    case["atoms"], coords + k * step * along, strict=True
                )
            ],
        )
        mol = molecule(moved)
        mo = state["mo"]
        overlap = mo.T @ mol.intor("int1e_ovlp") @ mo
        values, vectors = numpy.linalg.eigh(overlap)
        mo = mo @ vectors @ numpy.diag(values**-0.5) @ vectors.T
        mc = build(moved, mol, auxbasis, mo)
        optimize(mc, mc.kernel, mo)
        assert mc.converged, f"{name}: a displaced mc1step did not converge"
        mo = polish(name, mc, mc.mo_coeff, weights)
        _, ci, _ = spin_roots(mc, mo, len(weights))
        overlaps = ci_overlap(
            mol0, state["mo"], state["ci"], mol, mo, ci, mc.ncore, ncas, mc.nelecas
        )
        diagonal = numpy.diag(overlaps)
        assert numpy.abs(diagonal).min() > 0.99, f"{name}: a root swapped"
        s[k] = overlaps * numpy.sign(diagonal)[None, :]
    five = (s[-2] - 8 * s[-1] + 8 * s[1] - s[2]) / (12 * step)
    three = (s[1] - s[-1]) / (2 * step)
    return five, three


def check_finite_difference(case: dict, mol0, state: dict, auxbasis, nac) -> float:
    """The worst miss of each pair's analytic total coupling along the
    committed direction against the overlaps' five-point difference."""
    along = direction(case)
    five, _ = finite_difference(case, mol0, state, auxbasis, along)
    worst = 0.0
    for (bra, ket), record in nac.items():
        miss = abs(float(numpy.sum(record["total"] * along)) - five[bra, ket])
        assert miss < FD_TOL, f"{case['name']}: ({bra}, {ket}) off by {miss}"
        worst = max(worst, miss)
    return worst


def check_pairs(name: str, nac: dict) -> dict:
    """d_IJ = -d_JI, h_IJ = h_JI, h = HF + Lagrange, d = h/dE + d^CSF and
    the CSF-free coupling's translational sum."""
    worst = {"antisymmetry": 0.0, "pieces": 0.0, "translation": 0.0}
    for (bra, ket), r in nac.items():
        t = nac[(ket, bra)]
        worst["antisymmetry"] = max(
            worst["antisymmetry"],
            float(numpy.abs(r["total"] + t["total"]).max()),
            float(numpy.abs(r["etf"] + t["etf"]).max()),
            float(numpy.abs(r["h"] - t["h"]).max()),
        )
        worst["pieces"] = max(
            worst["pieces"],
            float(numpy.abs(r["hellmann_feynman"] + r["lagrange"] - r["h"]).max()),
            float(numpy.abs(r["etf"] + r["csf"] - r["total"]).max()),
        )
        worst["translation"] = max(
            worst["translation"], float(numpy.abs(r["etf"].sum(axis=0)).max())
        )
    assert worst["antisymmetry"] < ANTISYMMETRY_TOL, f"{name}: {worst}"
    assert worst["pieces"] < PIECES_TOL, f"{name}: {worst}"
    assert worst["translation"] < TRANSLATION_TOL, f"{name}: {worst}"
    return worst


def tree_orbitals(case: dict, mol, mo: numpy.ndarray) -> numpy.ndarray:
    """mo in the tree's AO order and normalization: PySCF's rows permuted
    from its by-l shell order to the document's, then divided by each
    function's contraction norm (`steps/tests/data/molecule.py`)."""
    symbols = {symbol for symbol, _ in case["atoms"]}
    shells = pyscf_basis(BASES[case["basis"]], symbols)
    order = tree_rows(mol, case["atoms"], shells)
    contraction_norms = molecule_reference().contraction_norms
    norms = numpy.array(
        [d for symbol, _ in case["atoms"] for d in contraction_norms(shells[symbol])]
    )
    return mo[order, :] / norms[:, None]


def pyscf_couplings(case: dict, mol, mc, state: dict, auxbasis) -> dict:
    """The equal-weight case's records: PySCF's couplings and their checks."""
    name = case["name"]
    nac = couplings(mc, state)
    rerun = 0.0
    for (bra, ket), record in nac.items():
        fresh = DFNonAdiabaticCouplings(mc, state=(bra, ket))
        fresh.verbose = 0
        fresh.conv_rtol, fresh.conv_atol = LAGRANGE_RTOL, LAGRANGE_ATOL
        rerun = max(rerun, float(numpy.abs(fresh.kernel() - record["total"]).max()))
    assert rerun < RERUN_TOL, f"{name}: PySCF's own default solve by {rerun}"
    checks = check_pairs(name, nac)
    fd = check_finite_difference(case, mol, state, auxbasis, nac)

    nmo = state["mo"].shape[1]
    mask = mc.uniq_var_indices(nmo, mc.ncore, mc.ncas, mc.frozen)
    pairs = numpy.argwhere(mask)
    assert all(p > q for p, q in pairs)
    records = []
    for (bra, ket), r in sorted(nac.items()):
        records.append(
            {
                "bra": bra,
                "ket": ket,
                "energy_gap": float(state["energies"][ket] - state["energies"][bra]),
                "total": rows(r["total"]),
                "etf": rows(r["etf"]),
                "csf": rows(r["csf"]),
                "h": rows(r["h"]),
                "hellmann_feynman": rows(r["hellmann_feynman"]),
                "lagrange": rows(r["lagrange"]),
                "rdm": {
                    "trans_1": matrix(r["rdm"]["trans_1"]),
                    "trans_2": r["rdm"]["trans_2"].ravel().tolist(),
                    "sym_1": matrix(r["rdm"]["sym_1"]),
                    "sym_2": r["rdm"]["sym_2"].ravel().tolist(),
                },
                "b": {
                    "orbital": [float(x) for x in r["b"]["orbital"]],
                    "ci_norm": r["b"]["ci_norm"],
                },
                "z": {
                    "orbital": [float(x) for x in r["z"]["orbital"]],
                    "ci": [matrix(z) for z in r["z"]["ci"]],
                    "residual": r["z"]["residual"],
                },
            }
        )
    return {
        "pairs": [[int(p), int(q)] for p, q in pairs],
        "couplings": records,
        "checks": {
            "rerun": rerun,
            "antisymmetry": checks["antisymmetry"],
            "pieces": checks["pieces"],
            "etf_translation": checks["translation"],
            "finite_difference": fd,
        },
    }


def overlap_couplings(case: dict, mol, state: dict, auxbasis) -> dict:
    """The unequal-weight case's records: each ordered pair's directional
    coupling by the overlaps' difference, refused over UNEQUAL_ERROR."""
    name = case["name"]
    along = direction(case)
    five, three = finite_difference(case, mol, state, auxbasis, along, UNEQUAL_STEP)
    error = numpy.abs(five - three)
    records, worst, antisymmetry = [], 0.0, 0.0
    for bra, ket in itertools.permutations(range(len(case["weights"])), 2):
        estimate = float(error[bra, ket])
        assert estimate < UNEQUAL_ERROR, f"{name}: ({bra}, {ket}) error {estimate}"
        worst = max(worst, estimate)
        antisymmetry = max(antisymmetry, abs(float(five[bra, ket] + five[ket, bra])))
        records.append(
            {
                "bra": bra,
                "ket": ket,
                "energy_gap": float(state["energies"][ket] - state["energies"][bra]),
                "directional": float(five[bra, ket]),
                "three_point": float(three[bra, ket]),
                "error_estimate": estimate,
            }
        )
    assert antisymmetry < UNEQUAL_ANTISYMMETRY, f"{name}: {antisymmetry}"
    return {
        "direction": rows(along),
        "step": UNEQUAL_STEP,
        "couplings": records,
        "checks": {"error_estimate": worst, "antisymmetry": antisymmetry},
    }


def case_reference(case: dict) -> tuple[dict, dict]:
    """The case's record and its arrays."""
    name, weights = case["name"], case["weights"]
    nelecas, ncas = case["cas"]
    mol = molecule(case)
    auxbasis, aux_provenance = aux_basis(case, mol)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, f"{name}: RHF did not converge"

    (mc, state), _ = minimum(case, mol, auxbasis, mf.mo_coeff)
    check_aux(name, mc, mol, auxbasis)
    check_recorded(case, state)
    state["ci"] = signed(name, state["ci"])
    if case.get("unequal"):
        out = overlap_couplings(case, mol, state, auxbasis)
        arrays = {"c": tree_orbitals(case, mol, state["mo"])}
    else:
        out = pyscf_couplings(case, mol, mc, state, auxbasis)
        arrays = {}

    record = {
        "name": name,
        "from": case.get("from"),
        "basis": case["basis"],
        "aux_basis": aux_provenance,
        "charge": 0,
        "atoms": [
            {"symbol": symbol, "z": gto.charge(symbol), "coord": list(coord)}
            for symbol, coord in case["atoms"]
        ],
        "electrons": int(mol.nelectron),
        "nao": int(mol.nao),
        "nmo": int(state["mo"].shape[1]),
        "ncore": int(mc.ncore),
        "ncas": ncas,
        "nelecas": nelecas,
        "weights": weights,
        "energies": [float(e) for e in state["energies"]],
        "energy": float(numpy.dot(weights, state["energies"])),
        "orbitals": {
            "core_energies": [float(e) for e in state["core_energies"]],
            "virtual_energies": [float(e) for e in state["virtual_energies"]],
            "natural_occupations": [float(n) for n in state["natural_occupations"]],
        },
        "ci": [matrix(c) for c in state["ci"]],
        **out,
    }
    print(name, json.dumps(record["checks"]), flush=True)
    return record, arrays


def save(out: pathlib.Path, name: str, array: numpy.ndarray) -> str:
    """Write one '<f8' Fortran-order .npy; its file name."""
    path = out / f"{name}.npy"
    numpy.save(path, numpy.asfortranarray(array, dtype="<f8"), allow_pickle=False)
    return path.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument("--case", action="append", help="only these cases")
    args = parser.parse_args()
    cases = [case for case in CASES if not args.case or case["name"] in args.case]
    if args.case and args.out == DATA:
        raise SystemExit("a subset of the cases: pass --out, not the reference")
    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for case in cases:
        record, arrays = case_reference(case)
        if arrays:
            record["arrays"] = {
                k: save(args.out, f"{STEM}_{case['name']}_{k}", v)
                for k, v in arrays.items()
            }
        written.append(record)
    doc = {
        "description": "DF SA-CASSCF nonadiabatic couplings, over this "
        "tree's data/basis and data/aux_basis files, each case's CASSCF and "
        "its _scf sharing one fit. At equal weights PySCF's analytic "
        "couplings (pyscf.nac.sacasscf over df.grad.sacasscf), per ordered "
        "pair (bra I, ket J): d_IJ = <I|dJ/dR> (total), without the CSF term "
        "(etf), the CSF term (csf), h_IJ, its Hellmann-Feynman and Lagrange "
        "halves, the transition RDMs, the orbital gradient b and the "
        "multipliers z. At unequal weights, per ordered pair, the "
        "directional coupling along 'direction' by a five-point difference "
        "of <I(R0)|J(R)>, with its error estimate. Hartree, bohr; row A, "
        "column k is d/dR_Ak; arrays '<f8' Fortran-order .npy beside this "
        "file, c in the tree's AO order and normalization",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "command": COMMAND,
        },
        "cases": written,
    }
    manifest = args.out / f"{STEM}.json"
    manifest.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {manifest}")


if __name__ == "__main__":
    main()
