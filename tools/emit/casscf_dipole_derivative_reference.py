#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/casscf_dipole_derivative.json: the fixed-weight
DF-CASSCF dipole derivative's references (docs/casscf_hessian.md, "The
dipole derivative") and the stretched water's state-specific IR
intensities ("Intensities"), each from other code than the tree's.

**The derivative.** A uniform field F couples to the electrons alone,
h -> h + F . r (H - mu . F, mu = -r an electron's dipole about the xyz
frame's origin); the nuclei's energy does not see it. Root I's dipole
derivative, at x = 3 A + k, is

    d mu_c / dx = Z_A delta_kc - d (dE_I / dx) / dF_c,

the second term a difference in the field of an analytic relaxed gradient
re-solved at every field point. Per case and component c, the gradient at
F = s h e_c, s = -4, -2, -1, 1, 2, 4: the five-point (Richardson) central
difference over h and 2h is `dipole_derivative`, and the same over 2h and
4h is `coarse`. Their gap over 15 is each element's error estimate
(`error_estimate`), the first's h^4 truncation (docs/casscf_hessian.md,
"The bars": "the two field steps' difference", as the prototype measures
it). The tool refuses to write if one is over ERROR_BAR = 1e-7 e, or if a
root's sum over atoms per axis, less the charge times the identity, is.
Eighteen re-solves a case, not twelve: the four points of one Richardson
difference carry no estimate of its own truncation, and the plain
(three-point) difference's h^2 truncation, the convention of the sibling
references, would need h near 1e-5 at an equal-weight pair, where the
solves' rounding over h binds. See FIELD_STEP for the step.

**The gradients.**

- **H2CO, PySCF's** `df.grad.casscf` / `df.grad.sacasscf`: CAS(4,3)
  cc-pVDZ / cc-pVDZ-JKFIT, state-specific (`h2co_ccpvdz`) and both roots of
  SA-2 at (0.5, 0.5) (`h2co_ccpvdz_sa2`), at the Hessian references' R0:
  `casscf_hessian_directional.json`'s geometry, minimum and energies (to
  ENERGY_AGREEMENT), built as `casscf_stretched_reference.py --part
  directional` builds them. The field enters through PySCF's own hooks,
  `SCF.get_hcore` (+ F . r) and the gradients' `hcore_generator` (+ F .
  d r / dx, `int1e_irp`), patched for the field point alone; each field
  point is re-converged from R0's orbitals and polished to |g| < 1e-10,
  each root checked to be R0's by its CI overlap.
- **The stretched water, the exact gradient** of
  `casscf_stretched_reference.py` (`cpp-final:tools/emit/
  casscf_hessian_reference.py`'s), where PySCF refuses unequal weights:
  6-31G / cc-pVDZ-JKFIT CAS(4,4), at (0.5, 0.3, 0.2)
  (`h2o_631g_sa3_unequal`), (0.4, 0.4, 0.2) (`h2o_631g_sa3_mixed`, the
  pair (0, 1) eliminated) and three equal weights (`h2o_631g_sa3`, every
  pair eliminated: the equal-pair term's control, #3301), every root, and
  state-specific (`h2o_631g`).
  R0 is `casscf_hessian.json`'s (its energies to ENERGY_AGREEMENT); at
  each field point h and h^x gain the field's terms, Newton re-converges
  to |dE_SA / dlambda| < 1e-11 and each root's relaxed gradient is the
  Lagrangian E_I + z . g_SA with its own z there. The dipole's gradient
  integrals are checked against a fourth-order difference of `int1e_r`.

- **The skew H2CO at dynamic weights** (#3298), the dense analytic
  dynamically weighted gradient of `casscf_hessian_prototype.py`
  (`relaxed_gradient`, the mix v = e_I + u): CAS(4,3) cc-pVDZ /
  cc-pVDZ-JKFIT, two singlets, sech^2 weights at beta = 3 and 10 Eh^-1,
  both roots (`h2co_skew_ccpvdz_dw2_beta3`, `_beta10`). R0 is
  `dw_casscf_hessian_reference.reference_point`'s (dw_casscf_derivatives.
  json's fixed point, re-converged; `dw_casscf_hessian.json`'s energies
  and weights). Each field point is the prototype's dynamic Newton from
  R0, the weights re-set from the roots at every step, R0's Jacobian
  A + G W' G^T, to |F| < 1e-11; the run refuses one whose |F| is over
  1e-10 or whose weights one more Newton step moves by 1e-10. A point is
  about 30 s of Python whatever the threads, so the 18 a case run over
  DW_WORKERS forked processes, each on one BLAS thread.

**The relaxed dipole** (`--relaxed`, #3382), written to
mcscf/gpu/tests/data/casscf_dipole_relaxed.json and leaving the file above
alone: each root's mu_c = sum_A Z_A R_Ac - dE_I / dF_c, the field's
relaxed density's (gradient::Tenants::lagrangian's d) dipole. For the
stretched water (`h2o_631g`, `h2o_631g_sa3_unequal`, `h2o_631g_sa3_mixed`),
each root's E_I at F = s h e_c over the same OFFSETS, re-solved from R0 as
the gradients' field points are but to |dE_SA / dlambda| < ENERGY_GRADIENT
(E_I is no stationary point of the average, so its own error is first
order in the solve's); the five-point difference over h and 2h, the same
over 2h and 4h as `coarse`, and their gap over 15 as the estimate,
refused past ERROR_BAR. Energies only.

**Intensities.** For the state-specific water, the harmonic analysis of
`casscf_hessian.json`'s analytic Hessian (`casscf_hessian_h2o_631g_root0_
hessian.npy`, symmetrized) by `pyscf.hessian.thermo.harmonic_analysis` at
the most abundant isotopes' masses (`fb_core::constants::ISOTOPE_MASSES`
is PySCF's `COMMON_ISOTOPE_MASSES`), and each mode's intensity
K |sum_x L_xq d mu / dx|^2 in km/mol, L its `norm_mode` and K
docs/hessian.md's ("Intensities") 974.88 km/mol per (e / sqrt(Da))^2.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_dipole_derivative_reference.py [--only NAME] [--time]
    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_dipole_derivative_reference.py --relaxed [--time]

`--only NAME` (repeatable) re-runs those cases and keeps the file's
others; `--relaxed` writes the relaxed dipole's file alone. `--time`
re-solves one field point of each kind and prints the run's estimate,
writing nothing. Re-run it to regenerate; the file is never
hand-edited. A rerun agrees to threaded rounding, not byte for byte.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing
import pathlib
import sys
import time

import numpy as np
import pyscf
from pyscf import lib, scf
from pyscf.data import elements
from pyscf.grad import rhf as rhf_grad
from pyscf.hessian import thermo

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import casscf_gradient_reference as grad_ref  # noqa: E402
import casscf_nac_reference as nac  # noqa: E402
import casscf_stretched_reference as stretched  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
STEM = "casscf_dipole_derivative"
RELAXED_STEM = "casscf_dipole_relaxed"
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_dipole_derivative_reference.py"
)

# The field's step h, a.u.: the points are +-h, +-2h, +-4h. At 1e-3 the
# prototype's equal-weight waters stood 2.0e-7 and 3.7e-6 e off by the
# same estimate (#3113): the roots' transition dipoles over gaps of 0.07
# and 0.12 Eh turn them into each other within a few 1e-3 a.u., and the
# estimate falls 16 times a halving. At #3113's 2.5e-4 the (0.4, 0.4, 0.2)
# water's root 1 stood at 7.0e-8, 70% of the bar; half that step puts the
# truncation 16 times under it, and the rounding, the re-solves' gradient
# error over h, stays near 1e-9.
FIELD_STEP = 1.25e-4
OFFSETS = (-4, -2, -1, 1, 2, 4)
# The most an error estimate, or a sum over atoms less the charge, may be.
ERROR_BAR = 1e-7
# R0's energies against the Hessian fixtures', and the dipole's gradient
# integrals against their difference.
ENERGY_AGREEMENT = 1e-9
INTEGRAL_AGREEMENT = 1e-9
# The relaxed dipole's field points: the SA gradient they are re-solved to.
# E_I's own error is first order in it, and the five-point difference
# multiplies an energy's error by at most 1.5 / h, about 1.2e4.
ENERGY_GRADIENT = 1e-13
# A field point's roots: each one's overlap with R0's.
ROOT_OVERLAP = 0.99

# An IR intensity in km/mol per (e / sqrt(Da))^2, N_A e^2 / (12 eps_0 c^2
# m_u) over 1000 m/km at CODATA 2018 (fb_core::constants::
# KM_PER_MOL_PER_E2_DALTON).
KM_PER_MOL = (
    6.02214076e23
    * 1.602176634e-19
    * 1.602176634e-19
    / (12.0 * 8.8541878128e-12 * 299792458.0 * 299792458.0 * 1.66053906660e-27)
    / 1000.0
)

WATER_CASES = [
    {"name": "h2o_631g", "weights": [1.0], "intensities": True},
    {"name": "h2o_631g_sa3_unequal", "weights": [0.5, 0.3, 0.2]},
    {"name": "h2o_631g_sa3_mixed", "weights": [0.4, 0.4, 0.2]},
    {"name": "h2o_631g_sa3", "weights": [1 / 3, 1 / 3, 1 / 3]},
]
H2CO_CASES = [
    {"name": "h2co_ccpvdz", "weights": [1.0], "descend": True},
    {"name": "h2co_ccpvdz_sa2", "weights": [0.5, 0.5]},
]
# --relaxed's cases: the three equal weights' water (#3301) is no case of
# casscf_dipole_relaxed.json.
RELAXED_NAMES = ["h2o_631g", "h2o_631g_sa3_unequal", "h2o_631g_sa3_mixed"]
NAMES = [c["name"] for c in H2CO_CASES + WATER_CASES] + [
    f"h2co_skew_ccpvdz_dw2_beta{b:g}" for b in (3.0, 10.0)
]


# --- the difference -------------------------------------------------------


def nuclei(charges: np.ndarray) -> np.ndarray:
    """Z_A delta_kc, (3 n_atom, 3)."""
    return np.repeat(charges, 3)[:, None] * np.tile(np.eye(3), (len(charges), 1))


def difference(grads: dict, charges, total_charge: int, name: str) -> list[dict]:
    """Per root, from grads[c, s] (each root's flat gradient at F = s h e_c):
    the dipole derivative, its coarse twin, the error estimates and the sum
    over atoms; refused past ERROR_BAR."""
    h = FIELD_STEP
    nroots = len(grads[0, 1])
    n = len(grads[0, 1][0])

    def five(c, r, k):
        g = {s: grads[c, s][r] for s in OFFSETS}
        return (g[-2 * k] - 8 * g[-k] + 8 * g[k] - g[2 * k]) / (12 * k * h)

    out = []
    for r in range(nroots):
        fine = np.zeros((n, 3))
        coarse = np.zeros((n, 3))
        for c in range(3):
            fine[:, c] = five(c, r, 1)
            coarse[:, c] = five(c, r, 2)
        z = nuclei(charges)
        dmu, dmu_coarse = z - fine, z - coarse
        estimate = np.abs(fine - coarse) / 15
        translation = np.abs(
            dmu.reshape(-1, 3, 3).sum(axis=0) - total_charge * np.eye(3)
        ).max()
        print(
            f"  {name} root {r}: max |d mu / dx| {np.abs(dmu).max():.3f} e, "
            f"error estimate {estimate.max():.1e}, sum over atoms less the "
            f"charge {translation:.1e}",
            flush=True,
        )
        assert estimate.max() < ERROR_BAR, (name, r, estimate.max())
        assert translation < ERROR_BAR, (name, r, translation)
        out.append(
            {
                "root": r,
                "dipole_derivative": dmu.tolist(),
                "coarse": dmu_coarse.tolist(),
                "error_estimate": estimate.tolist(),
                "max_error_estimate": float(estimate.max()),
                "translation": float(translation),
            }
        )
    return out


def dipole_first(mol) -> np.ndarray:
    """d r_c / dx in the AO basis, (3 n_atom, 3, nao, nao): int1e_irp is
    <m| r_c nabla_k |n> at 3 c + k, nabla minus the derivative by n's
    centre (`casscf_hessian_prototype.py`'s)."""
    irp = mol.intor("int1e_irp", comp=9).reshape(3, 3, mol.nao, mol.nao)
    out = np.zeros((3 * mol.natm, 3, mol.nao, mol.nao))
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        for k in range(3):
            m = np.zeros((3, mol.nao, mol.nao))
            m[:, :, p0:p1] = -irp[:, k][:, :, p0:p1]
            out[3 * a + k] = m + m.transpose(0, 2, 1)
    return out


def check_dipole_first(mol) -> float:
    """dipole_first against the fourth-order difference of int1e_r."""
    x0 = mol.atom_coords()
    step = stretched.INTEGRAL_STEP
    worst = 0.0
    analytic = dipole_first(mol)
    for k in range(x0.size):
        acc = 0.0
        for s, cf in stretched.FOURTH:
            moved = mol.set_geom_(stretched.displaced(x0, (k, s * step)), unit="Bohr")
            acc = acc + cf * moved.intor("int1e_r", comp=3)
        worst = max(worst, float(np.abs(analytic[k] - acc / step).max()))
    mol.set_geom_(x0, unit="Bohr")
    assert worst < INTEGRAL_AGREEMENT, ("int1e_irp vs difference", worst)
    return worst


# --- the stretched water: the exact gradient ------------------------------


class FieldGeometry(stretched.Geometry):
    """stretched.Geometry at a uniform field: h + F . r, h^x + F . r^x."""

    def __init__(self, case, coords, order, field):
        self.field = np.asarray(field, float)
        super().__init__(case, coords, order)
        self.h = self.h + np.einsum(
            "c,cmn->mn", self.field, self.mol.intor("int1e_r", comp=3)
        )

    def first(self):
        super().first()
        self.h1 = self.h1 + np.einsum("c,xcmn->xmn", self.field, dipole_first(self.mol))


def water_reference(case: dict):
    """R0, polished as `casscf_stretched_reference.case_reference` does, and
    its SA Hessian; checked against casscf_hessian.json's energies."""
    x0 = np.array([coord for _, coord in stretched.WATER_STRETCHED])
    geom = stretched.Geometry(case, x0, 0)
    model = stretched.Model(case, geom.nao, geom.mol.nelectron)
    idx, w_sa = model.p, np.diag(model.weights)
    c, v, _ = stretched.start(case, model, geom)
    low, _ = stretched.minimum(model, geom, c, v)
    ref = stretched.newton(
        model, geom, low.c, low.v, low.hessian(w_sa, idx), stretched.POLISH_GRADIENT
    )
    a_sa = ref.hessian(w_sa, idx)
    ref = stretched.newton(model, geom, ref.c, ref.v, a_sa, stretched.POLISH_GRADIENT)
    energies = np.diag(ref.hmat())
    fixture = json.loads((DATA / "casscf_hessian.json").read_text())
    (want,) = [c for c in fixture["cases"] if c["name"] == case["name"]]
    gap = float(np.abs(energies - want["energies"]).max())
    print(f"  {case['name']}: R0 energies {energies}, vs the fixture {gap:.1e}")
    assert gap < ENERGY_AGREEMENT, (case["name"], gap)
    return model, ref, a_sa, gap


def water_gradients(model, ref, a_sa, field) -> list[np.ndarray]:
    """Each root's relaxed gradient at the field, re-solved from R0."""
    geom = FieldGeometry(ref.geom.case, ref.geom.coords, 1, field)
    pt = stretched.newton(model, geom, ref.c, ref.v, a_sa, stretched.RELAX_GRADIENT)
    overlap = np.abs(np.diag(pt.cs.T @ ref.cs))
    assert overlap.min() > ROOT_OVERLAP, ("a root changed", overlap)
    pt.derivatives()
    w_sa = np.diag(model.weights)
    a_pt = pt.hessian(w_sa, model.p) if model.nroots > 1 else None
    return [pt.root_gradient(r, w_sa, model.p, a_pt)[0] for r in range(model.nroots)]


def water_energies(model, ref, a_sa, field) -> np.ndarray:
    """Each root's energy at the field, re-solved from R0 to ENERGY_GRADIENT."""
    geom = FieldGeometry(ref.geom.case, ref.geom.coords, 0, field)
    pt = stretched.newton(model, geom, ref.c, ref.v, a_sa, ENERGY_GRADIENT)
    overlap = np.abs(np.diag(pt.cs.T @ ref.cs))
    assert overlap.min() > ROOT_OVERLAP, ("a root changed", overlap)
    return np.diag(pt.hmat())


def relaxed_case(case: dict, timing: bool = False) -> dict | None:
    """The relaxed dipole of each root: sum_A Z_A R_Ac less the five-point
    difference of E_I in F_c, its coarse twin and their gap over 15."""
    t0 = time.time()
    name = case["name"]
    print(f"{name} (relaxed dipole): weights {case['weights']}", flush=True)
    model, ref, a_sa, gap = water_reference(case)
    mol = ref.geom.mol
    print(f"  R0 in {time.time() - t0:.0f} s", flush=True)
    energies = {}
    for c in range(3):
        for s in OFFSETS:
            t1 = time.time()
            energies[c, s] = water_energies(
                model, ref, a_sa, s * FIELD_STEP * np.eye(3)[c]
            )
            if timing:
                one = time.time() - t1
                print(
                    f"  {name}: one field point in {one:.1f} s; "
                    f"{3 * len(OFFSETS)} a case: {3 * len(OFFSETS) * one:.0f} s"
                )
                return None
    h = FIELD_STEP
    nuclear = mol.atom_charges() @ mol.atom_coords()
    r0 = np.diag(ref.hmat())
    roots = []
    for r in range(model.nroots):

        def five(c, k, r=r):
            e = {s: energies[c, s][r] for s in OFFSETS}
            return (e[-2 * k] - 8 * e[-k] + 8 * e[k] - e[2 * k]) / (12 * k * h)

        fine = np.array([five(c, 1) for c in range(3)])
        coarse = np.array([five(c, 2) for c in range(3)])
        estimate = np.abs(fine - coarse) / 15
        dipole = nuclear - fine
        print(
            f"  {name} root {r}: dipole {dipole} e bohr, error estimate "
            f"{estimate.max():.1e}",
            flush=True,
        )
        assert estimate.max() < ERROR_BAR, (name, r, estimate.max())
        roots.append(
            {
                "root": r,
                "energy": float(r0[r]),
                "field_energies": [
                    [float(energies[c, s][r]) for s in OFFSETS] for c in range(3)
                ],
                "dipole": dipole.tolist(),
                "coarse": (nuclear - coarse).tolist(),
                "error_estimate": estimate.tolist(),
                "max_error_estimate": float(estimate.max()),
            }
        )
    print(f"  {name} done in {time.time() - t0:.0f} s", flush=True)
    return {
        "name": name,
        "gradient": "none: energies (casscf_stretched_reference.py)",
        "basis": stretched.BASIS[0],
        "aux_basis": stretched.AUX_BASIS[0],
        "atoms": atoms_out(mol),
        "charge": int(mol.charge),
        "ncore": model.ncore,
        "ncas": model.ncas,
        "nelecas": list(model.nelecas),
        "weights": [float(w) for w in model.weights],
        "eliminated_pairs": [list(p) for p in model.eliminated],
        "energies": [float(e) for e in r0],
        "nuclear": nuclear.tolist(),
        "r0_from": f"casscf_hessian.json:{name}",
        "checks": {"r0_energies": gap},
        "roots": roots,
    }


def relaxed_main(out: pathlib.Path, timing: bool) -> None:
    """--relaxed: casscf_dipole_relaxed.json, RELAXED_NAMES' water cases."""
    t0 = time.time()
    if timing:
        relaxed_case(WATER_CASES[2], timing=True)
        print(f"timing done in {time.time() - t0:.0f} s")
        return
    cases = [relaxed_case(c) for c in WATER_CASES if c["name"] in RELAXED_NAMES]
    doc = {
        "description": "The relaxed dipole of each root of the stretched "
        "water's DF-CASSCF, mu_c = sum_A Z_A R_Ac - dE_I / dF_c about the xyz "
        "origin: `dipole` the five-point central difference in the field "
        "over h and 2h of E_I at h_core + F . r (`field_energies`[c] at "
        "F = s h e_c, s in `offsets`), `coarse` the same over 2h and 4h, "
        "`error_estimate` |dipole - coarse| / 15 per component, `nuclear` "
        "sum_A Z_A R_A. Bohr, hartree, e bohr, atomic units of field",
        "field_step": FIELD_STEP,
        "offsets": list(OFFSETS),
        "error_bar": ERROR_BAR,
        "energy_gradient": ENERGY_GRADIENT,
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "command": COMMAND + " --relaxed",
            "seconds": round(time.time() - t0),
        },
        "cases": cases,
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{RELAXED_STEM}.json"
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {path} in {time.time() - t0:.0f} s", flush=True)


def harmonic(mol, hessian: np.ndarray, dmu: np.ndarray) -> dict:
    """Frequencies (cm^-1) and IR intensities (km/mol) of the symmetrized
    Hessian, PySCF's analysis at the most abundant isotopes' masses."""
    natm = mol.natm
    sym = 0.5 * (hessian + hessian.T)
    four = sym.reshape(natm, 3, natm, 3).transpose(0, 2, 1, 3)
    mass = np.array([elements.COMMON_ISOTOPE_MASSES[z] for z in mol.atom_charges()])
    modes = thermo.harmonic_analysis(mol, four, imaginary_freq=False, mass=mass)
    norm_mode = modes["norm_mode"].reshape(-1, 3 * natm)
    dq = norm_mode @ dmu
    return {
        "hessian_from": "casscf_hessian_h2o_631g_root0_hessian.npy",
        "masses": [float(m) for m in mass],
        "frequencies": [float(f) for f in modes["freq_wavenumber"]],
        "intensities": [float(i) for i in KM_PER_MOL * (dq**2).sum(axis=1)],
    }


def water_case(case: dict, timing: bool = False) -> dict | None:
    t0 = time.time()
    name = case["name"]
    print(f"{name}: weights {case['weights']}", flush=True)
    model, ref, a_sa, gap = water_reference(case)
    mol = ref.geom.mol
    integrals = check_dipole_first(mol)
    print(f"  R0 in {time.time() - t0:.0f} s; int1e_irp vs difference {integrals:.1e}")
    grads = {}
    for c in range(3):
        for s in OFFSETS:
            t1 = time.time()
            field = s * FIELD_STEP * np.eye(3)[c]
            grads[c, s] = water_gradients(model, ref, a_sa, field)
            if timing:
                one = time.time() - t1
                print(
                    f"  {name}: one field point in {one:.1f} s; "
                    f"{3 * len(OFFSETS)} a case: {3 * len(OFFSETS) * one:.0f} s"
                )
                return None
    roots = difference(grads, mol.atom_charges(), mol.charge, name)
    energies = np.diag(ref.hmat())
    for r, root in enumerate(roots):
        root["energy"] = float(energies[r])
    record = {
        "name": name,
        "gradient": "exact (casscf_stretched_reference.py)",
        "basis": stretched.BASIS[0],
        "aux_basis": stretched.AUX_BASIS[0],
        "atoms": atoms_out(mol),
        "charge": int(mol.charge),
        "ncore": model.ncore,
        "ncas": model.ncas,
        "nelecas": list(model.nelecas),
        "weights": [float(w) for w in model.weights],
        "eliminated_pairs": [list(p) for p in model.eliminated],
        "energies": [float(e) for e in energies],
        "r0_from": f"casscf_hessian.json:{name}",
        "checks": {"r0_energies": gap, "dipole_integrals": integrals},
        "roots": roots,
    }
    if case.get("intensities"):
        hessian = np.load(DATA / "casscf_hessian_h2o_631g_root0_hessian.npy")
        dmu = np.array(roots[0]["dipole_derivative"])
        record["harmonic"] = harmonic(mol, hessian, dmu)
        print(
            f"  frequencies {record['harmonic']['frequencies']} cm^-1, "
            f"intensities {record['harmonic']['intensities']} km/mol"
        )
    print(f"  {name} done in {time.time() - t0:.0f} s", flush=True)
    return record


def atoms_out(mol) -> list[dict]:
    return [
        {
            "symbol": mol.atom_pure_symbol(a),
            "z": int(mol.atom_charge(a)),
            "coord": [float(x) for x in mol.atom_coord(a)],
        }
        for a in range(mol.natm)
    ]


# --- H2CO: PySCF's gradients ----------------------------------------------


@contextlib.contextmanager
def field_on(field: np.ndarray):
    """PySCF at h + F . r: the SCF's core Hamiltonian (which the CASSCF and
    its gradients read through `_scf.get_hcore`) and every gradient's
    `hcore_generator` (the CASSCF's, the SA Lagrangian's), + F . d r / dx."""
    field = np.asarray(field, float)
    get_hcore = scf.hf.SCF.get_hcore
    generator = rhf_grad.GradientsBase.hcore_generator

    def hcore(self, mol=None):
        mol = self.mol if mol is None else mol
        return get_hcore(self, mol) + np.einsum(
            "c,cmn->mn", field, mol.intor("int1e_r", comp=3)
        )

    def hcore_generator(self, mol=None):
        mol = self.mol if mol is None else mol
        base = generator(self, mol)
        extra = np.einsum("c,xcmn->xmn", field, dipole_first(mol))

        def deriv(atom):
            return base(atom) + extra[3 * atom : 3 * atom + 3]

        return deriv

    with (
        lib.temporary_env(scf.hf.SCF, get_hcore=hcore),
        lib.temporary_env(rhf_grad.GradientsBase, hcore_generator=hcore_generator),
    ):
        yield


def h2co_spec(spec: dict) -> dict:
    return {
        "name": spec["name"],
        "atoms": grad_ref.FORMALDEHYDE,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": spec["weights"],
    }


def h2co_analytic(mc, mo, nroots: int):
    """Each root's energy, CI and PySCF analytic DF gradient at mo
    (`casscf_stretched_reference.directional_case`'s)."""
    energies, vectors, _ = grad_ref.spin_roots(mc, mo, nroots)
    out = []
    if nroots == 1:
        mc.mo_coeff, mc.ci, mc.e_tot = mo, vectors[0], energies[0]
        grad = mc.nuc_grad_method()
        grad.verbose = 0
        out.append(grad.kernel(mo_coeff=mo, ci=vectors[0]))
    else:
        mc.mo_coeff, mc.ci = mo, list(vectors)
        mc.fcisolver.e_states = list(energies)
        for root in range(nroots):
            grad = mc.nuc_grad_method()
            grad.verbose = 0
            grad.conv_rtol = grad_ref.LAGRANGE_RTOL
            grad.conv_atol = grad_ref.LAGRANGE_ATOL
            out.append(grad.kernel(state=root))
    return energies, vectors, [np.asarray(g).ravel() for g in out]


def h2co_reference(spec: dict):
    """R0 as `casscf_stretched_reference.directional_case` finds it."""
    case = h2co_spec(spec)
    name, weights = case["name"], case["weights"]
    mol = grad_ref.molecule(case)
    auxbasis, aux_provenance = grad_ref.aux_basis(case, mol)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-14, 1e-11, 200, 0
    mf.kernel()
    assert mf.converged, f"{name}: RHF did not converge"
    if spec.get("descend"):
        mc = grad_ref.build(case, mol, auxbasis, mf.mo_coeff)
        grad_ref.optimize(mc, mc.kernel, mf.mo_coeff)
        assert mc.converged, f"{name}: mc1step did not converge"
        mo, _ = stretched.saddle_free(name, mc, mc.mo_coeff, weights)
        mo = grad_ref.polish(name, mc, mo, weights)
        state = grad_ref.canonical(name, mc, mo, weights)
    else:
        (mc, state), _ = grad_ref.minimum(case, mol, auxbasis, mf.mo_coeff)
    grad_ref.check_aux(name, mc, mol, auxbasis)
    fixture = json.loads((DATA / "casscf_hessian_directional.json").read_text())
    (want,) = [c for c in fixture["cases"] if c["name"] == name]
    gap = float(np.abs(np.subtract(state["energies"], want["energies"])).max())
    print(f"  {name}: R0 energies {state['energies']}, vs the fixture {gap:.1e}")
    assert gap < ENERGY_AGREEMENT, (name, gap)
    return case, mol, auxbasis, aux_provenance, state, gap


def h2co_gradients(case, mol, auxbasis, state, field):
    """Each root's PySCF gradient at the field, re-solved from R0; the
    polish's |g|."""
    name, weights = case["name"], case["weights"]
    with field_on(field):
        mo = state["mo"]
        mc = grad_ref.build(case, mol, auxbasis, mo)
        grad_ref.optimize(mc, mc.kernel, mo)
        assert mc.converged, f"{name}: a field point's mc1step did not converge"
        mo = grad_ref.polish(name, mc, mc.mo_coeff, weights)
        *_, g, _ = grad_ref.derivatives(mc, mo, weights)
        _, ci, grads = h2co_analytic(mc, mo, len(weights))
    overlaps = nac.ci_overlap(
        mol, state["mo"], state["ci"], mol, mo, ci, mc.ncore, mc.ncas, mc.nelecas
    )
    assert np.abs(np.diag(overlaps)).min() > ROOT_OVERLAP, f"{name}: a root swapped"
    return grads, float(np.linalg.norm(g))


def h2co_case(spec: dict, timing: bool = False) -> dict | None:
    t0 = time.time()
    name = spec["name"]
    print(f"{name}: weights {spec['weights']}", flush=True)
    case, mol, auxbasis, aux_provenance, state, gap = h2co_reference(spec)
    integrals = check_dipole_first(mol)
    print(f"  R0 in {time.time() - t0:.0f} s; int1e_irp vs difference {integrals:.1e}")
    grads, polish = {}, 0.0
    for c in range(3):
        for s in OFFSETS:
            t1 = time.time()
            field = s * FIELD_STEP * np.eye(3)[c]
            grads[c, s], g = h2co_gradients(case, mol, auxbasis, state, field)
            polish = max(polish, g)
            if timing:
                one = time.time() - t1
                print(
                    f"  {name}: one field point in {one:.1f} s; "
                    f"{3 * len(OFFSETS)} a case: {3 * len(OFFSETS) * one:.0f} s"
                )
                return None
    roots = difference(grads, mol.atom_charges(), mol.charge, name)
    for r, root in enumerate(roots):
        root["energy"] = float(state["energies"][r])
    print(f"  {name} done in {time.time() - t0:.0f} s", flush=True)
    return {
        "name": name,
        "gradient": "pyscf df.grad." + ("sacasscf" if len(roots) > 1 else "casscf"),
        "basis": "cc-pvdz",
        "aux_basis": aux_provenance,
        "atoms": atoms_out(mol),
        "charge": int(mol.charge),
        "ncore": int((mol.nelectron - 4) // 2),
        "ncas": 3,
        "nelecas": [2, 2],
        "weights": spec["weights"],
        "eliminated_pairs": [[0, 1]] if len(roots) > 1 else [],
        "energies": [float(e) for e in state["energies"]],
        "r0_from": f"casscf_hessian_directional.json:{name}",
        "checks": {
            "r0_energies": gap,
            "dipole_integrals": integrals,
            "polish_gradient": polish,
        },
        "roots": roots,
    }


# --- the skew H2CO at dynamic weights: the prototype's gradient -------------


DW_BETAS = [3.0, 10.0]
DW_NAMES = [f"h2co_skew_ccpvdz_dw2_beta{b:g}" for b in DW_BETAS]
# A field point's dynamic loop: |F| (2-norm) at the end, and how far one more
# Newton step from there moves the weights.
DW_RESIDUAL = 1e-10
DW_WEIGHTS = 1e-10


@contextlib.contextmanager
def dw_threads():
    """As the prototype's main: PySCF's OpenMP over the CI's tiny strings is
    all thread start-up; numpy's BLAS keeps OMP_NUM_THREADS."""
    before = lib.num_threads()
    lib.num_threads(1)
    try:
        yield
    finally:
        lib.num_threads(before)


# The field points' worker processes (forked after R0, each one BLAS
# thread: OMP_NUM_THREADS's eight threads become eight single-threaded
# points; a point is Python-bound, as fast on one thread as on eight).
DW_WORKERS = 8
_DW: dict = {}


def single_blas() -> None:
    """One thread in numpy's and scipy's OpenBLAS (no threadpoolctl here)."""
    import ctypes
    import glob
    import os

    import scipy

    names = ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads")
    for pkg in (np, scipy):
        libs = os.path.join(os.path.dirname(pkg.__file__), "..", f"{pkg.__name__}.libs")
        for path in glob.glob(os.path.join(libs, "*openblas*.so")):
            blas = ctypes.CDLL(path)
            for symbol in names:
                if hasattr(blas, symbol):
                    getattr(blas, symbol)(1)
                    break


def _dw_point(key):
    """One field point of the dynamic loop: each root's gradient, |F| and
    how far one more Newton step moves the weights."""
    import casscf_hessian_prototype as proto
    import dw_casscf_hessian_reference as dw

    c, s = key
    solver, ref, jac = _DW["solver"], _DW["ref"], _DW["jac"]
    field = s * FIELD_STEP * np.eye(3)[c]
    point = proto.relaxed(solver, ref, _DW["x0"], jac, field)
    point.derivatives()
    f = solver.residual(point)
    u, v = point.rotated(-np.linalg.solve(jac, f))
    nxt = proto.Point(solver.model, point.geom, point.c @ u, v)
    moved = float(np.abs(solver.weights(nxt) - solver.weights(point)).max())
    grads = [g[: _DW["n"]] for g in dw.gradients(solver, point)]
    return grads, float(np.linalg.norm(f)), moved


def dw_case(beta: float, timing: bool = False) -> dict | None:
    """The skew H2CO CAS(4,3), two singlets, sech^2 weights at beta: R0 is
    `dw_casscf_hessian_reference.reference_point`'s (dw_casscf_derivatives.
    json's fixed point, re-converged), each field point the prototype's
    dynamic Newton from R0 with R0's Jacobian A + G W' G^T, and each root's
    gradient `relaxed_gradient` there."""
    import dw_casscf_hessian_reference as dw

    t0 = time.time()
    name = f"h2co_skew_ccpvdz_dw2_beta{beta:g}"
    print(f"{name}: beta {beta}", flush=True)
    source = json.loads((DATA / dw.SOURCE).read_text())
    (record,) = [c for c in source["cases"] if c["beta"] == beta]
    x0 = np.array([r for _, r in dw.CASE["atoms"]], dtype=float)
    solver, ref, start = dw.reference_point(source, record, x0)
    mol = ref.geom.mol
    n = ref.geom.n
    jac = solver.jacobian(ref)
    integrals = check_dipole_first(mol)
    print(f"  R0 in {time.time() - t0:.0f} s; int1e_irp vs difference {integrals:.1e}")
    _DW.update(solver=solver, ref=ref, jac=jac, x0=x0, n=n)
    keys = [(c, s) for c in range(3) for s in OFFSETS]
    if timing:
        t1 = time.time()
        _dw_point(keys[0])
        one = time.time() - t1
        print(
            f"  {name}: one field point in {one:.1f} s; {len(keys)} a case over "
            f"{DW_WORKERS} workers: about {len(keys) * one / DW_WORKERS:.0f} s"
        )
        return None
    t1 = time.time()
    with multiprocessing.get_context("fork").Pool(
        DW_WORKERS, initializer=single_blas
    ) as pool:
        found = pool.map(_dw_point, keys)
    print(f"  {len(keys)} field points in {time.time() - t1:.0f} s", flush=True)
    grads = {k: g for k, (g, _, _) in zip(keys, found, strict=True)}
    residual = max(f for _, f, _ in found)
    moved = max(m for _, _, m in found)
    assert residual < DW_RESIDUAL, (name, "|F|", residual)
    assert moved < DW_WEIGHTS, (name, "weights moved", moved)
    roots = difference(grads, mol.atom_charges(), mol.charge, name)
    energies = np.diag(ref.hmat())
    for r, root in enumerate(roots):
        root["energy"] = float(energies[r])
    print(
        f"  {name}: field points' |F| {residual:.1e}, weights' next move "
        f"{moved:.1e}; done in {time.time() - t0:.0f} s",
        flush=True,
    )
    return {
        "name": name,
        "gradient": "dynamic (casscf_hessian_prototype.py relaxed_gradient)",
        "basis": source["basis"],
        "aux_basis": source["aux_basis"],
        "atoms": atoms_out(mol),
        "charge": int(mol.charge),
        "ncore": int(source["ncore"]),
        "ncas": int(source["ncas"]),
        "nelecas": [2, 2],
        "beta": beta,
        "weights": [float(w) for w in solver.weights(ref)],
        "eliminated_pairs": [],
        "energies": [float(e) for e in energies],
        "r0_from": f"dw_casscf_hessian.json:beta{beta:g}",
        "checks": {
            "r0_energies": start,
            "dipole_integrals": integrals,
            "field_residual": residual,
            "field_weights": moved,
        },
        "roots": roots,
    }


# --- writing ---------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA)
    parser.add_argument("--only", choices=NAMES, action="append")
    parser.add_argument(
        "--time",
        action="store_true",
        help="time one field point of each kind (the SA water and SA H2CO)",
    )
    parser.add_argument(
        "--relaxed",
        action="store_true",
        help="write casscf_dipole_relaxed.json (the water's relaxed dipole) alone",
    )
    args = parser.parse_args()
    if args.relaxed:
        if args.only:
            parser.error(
                "--relaxed writes its three water cases; --only is for the other file"
            )
        relaxed_main(args.out, args.time)
        return
    t0 = time.time()
    if args.time:
        h2co_case(H2CO_CASES[1], timing=True)
        water_case(WATER_CASES[2], timing=True)
        with dw_threads():
            dw_case(10.0, timing=True)
        print(f"timing done in {time.time() - t0:.0f} s")
        return
    chosen = set(args.only or NAMES)
    cases = [h2co_case(c) for c in H2CO_CASES if c["name"] in chosen]
    cases += [water_case(c) for c in WATER_CASES if c["name"] in chosen]
    with dw_threads():
        cases += [
            dw_case(b) for b, n in zip(DW_BETAS, DW_NAMES, strict=True) if n in chosen
        ]
    doc = {
        "description": "The fixed-weight DF-CASSCF dipole derivative, "
        "d mu_c / dx = Z_A delta_kc - d (dE_I / dx) / dF_c, each root's "
        "`dipole_derivative` [x][c] (x = 3 A + k) the five-point central "
        "difference in the field over h and 2h of an analytic relaxed "
        "gradient at h_core + F . r, `coarse` the same over 2h and 4h, "
        "`error_estimate` |dipole_derivative - coarse| / 15 per element, "
        "`translation` the largest |sum over atoms less the charge times "
        "the identity|; the state-specific water's `harmonic`, PySCF's "
        "normal modes of casscf_hessian.json's Hessian and the IR "
        "intensities in km/mol. Bohr, hartree, e, atomic units of field",
        "field_step": FIELD_STEP,
        "offsets": list(OFFSETS),
        "error_bar": ERROR_BAR,
        "km_per_mol": KM_PER_MOL,
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "command": COMMAND,
            "seconds": round(time.time() - t0),
        },
        "cases": cases,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / f"{STEM}.json"
    if args.only and manifest.exists():
        # --only replaces its cases in the file and keeps the others.
        kept = {c["name"]: c for c in json.loads(manifest.read_text())["cases"]}
        kept.update({c["name"]: c for c in cases})
        doc["cases"] = [kept[n] for n in NAMES if n in kept]
    manifest.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {manifest} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
