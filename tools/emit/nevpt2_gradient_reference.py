#!/usr/bin/env python3
"""Write mrpt/gpu/tests/data/nevpt2_gradient/nevpt2_gradient_frozen_core.json:
the numerical gradients the frozen-core single-state SC- and PC-NEVPT2
gradient's test reads (`docs/nevpt2_gradient.md`, "Frozen core").

The port of `cpp-final:tools/emit/nevpt2_gradient_reference.py`, which wrote
the carried all-electron `nevpt2_gradient.json` (pinned bytes, never
rewritten here), with a frozen-core mode: each case names its
`frozen_core` count n_f. Only the energy at a point changes. The helpers it
imported from the retired `casscf_reference.py` and `casci_reference.py`
are `casscf_gradient_reference.py`'s, and the NEVPT2 energies
`nevpt2_reference.py`'s frozen-core modes, the ones
`nevpt2/nevpt2_df_frozen_core.json` is written by.

No reference program has a NEVPT2 nuclear gradient this tree can import, so
the oracle is the numerical gradient of re-converged energies over the same
fitting set the tree uses, both sets read from the tree's own BSE JSON
(`scf_reference.pyscf_basis`). At each geometry, for a single-state
closed-shell DF-CASSCF:

- **CASSCF.** `casscf_gradient_reference.casscf`'s DF mc1step from the
  reference's polished orbitals carried over (Lowdin-orthonormalized in the
  displaced overlap), then polished to |g| < POLISH_GRAD against one
  orbital Hessian built at mc1step's orbitals (`polished`).
- **The state.** A DFCASCI on the polished orbitals over the same fit, its
  CI vector the dense singlet, the core and virtuals canonicalized over the
  root's Fock (the core whole) and the active orbitals left unrotated
  (`cas_natorb=False`); the lowest n_f canonical core orbitals frozen.
- **SC-NEVPT2.** `nevpt2_reference.sc_classes(..., nfrozen)`: PySCF's eight
  class functions over `dfnevpt2._ERIS`'s integrals with the frozen
  orbitals sliced out (h1eff over the whole core).
- **PC-NEVPT2.** `nevpt2_reference.block2(..., "pc", frozen=)`: block2's
  `WickICNEVPT2` over the same sliced integrals.

At the reference geometry alone the energies' gates run as well: block2's
SC against PySCF's per class, PC's Sijrs against SC's, frozen Sr and Srs
(no core index) against the all-electron ones, and SC and PC again after
a fixed active rotation (`nevpt2_reference.rotated`).

**The differences.** For every Cartesian component (atom A, axis k), the
energies at R0 +- h e_Ak for each h of the case's steps (bohr, halving); the
central difference D(h) = (E(+h) - E(-h)) / 2h at each step, one Richardson
step over the two finest, (4 D(h/2) - D(h)) / 3, and its error bar: its
distance from the same step over the two coarser. For the CASSCF, SC and PC
total energies alike.

**The continuity guard.** Every displaced CASSCF must, before it is
differenced, (1) have converged and polished, (2) sit within
PREDICTION_BOUND h^2 of the first-order prediction E0 + g . dR, g being
PySCF's analytic DF-CASSCF gradient at the reference (`df.grad.casscf`), (3)
have an active space whose smallest singular value of overlap with the
reference's is above 1 - SUBSPACE_TOL, and (4) a CI vector whose overlap
with the reference's, through that orbital overlap, is above 1 - CI_TOL. And
every displaced PC must keep the reference's number of modes over all its
solves (`KeptModes`), so no displacement crosses a rank change. A miss
refuses emission.

**The checks.** Per component, the Richardson estimate and the finest
central difference agree to RICHARDSON_TOL; the ladder's ratio
(D(4h) - D(2h)) / (D(2h) - D(h)) lies in LADDER wherever its denominator is
above LADDER_FLOOR; the translational sum of each Richardson gradient is
below TRANSLATION_TOL; every error bar is at most ERROR_BAR; and the
CASSCF's Richardson gradient matches PySCF's analytic one to ANALYTIC_TOL,
which checks the differencing itself.

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        tools/emit/nevpt2_gradient_reference.py [--out <file>]

A rerun agrees to threaded rounding, not byte for byte; never hand-edited.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from importlib.metadata import version

import numpy
import pyscf
from pyscf import fci, gto, mcscf, scf
from pyscf.df.grad import casscf as dfcasscf_grad
from pyscf.mcscf import mc1step
from pyscf.mcscf.df import _DFCAS

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from casscf_gradient_reference import (
    POLISH_CURVATURE,
    POLISH_GRAD,
    POLISH_STEPS,
    ROOT_GAP,
    WATER_SKEW,
    aux_basis,
    casscf,
    check_aux,
    derivatives,
    fitted_scf,
    molecule,
    optimize,
    spin_roots,
)
from nevpt2_reference import (
    BLOCK2_SC,
    CASCI_AGREEMENT,
    CLASSES,
    FROZEN_ZERO,
    INVARIANCE,
    SAME_STATE,
    block2,
    canonical,
    df_eris,
    rotated,
    sc_classes,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = (
    ROOT
    / "mrpt"
    / "gpu"
    / "tests"
    / "data"
    / "nevpt2_gradient"
    / "nevpt2_gradient_frozen_core.json"
)
COMMAND = (
    "OMP_NUM_THREADS=12 uv run --frozen --group tools python "
    "tools/emit/nevpt2_gradient_reference.py"
)

# The carried file's h2o_skew_ccpvdz, its O 1s frozen (frozen_core = 1,
# what `true` resolves to): no symmetry a displacement could break, its
# steps the carried case's (water's SC has a third derivative near 25
# hartree/bohr^3 from its 3.0e-3 virtual gap, so the finer ladder).
CASES = [
    {
        "name": "h2o_skew_ccpvdz",
        "atoms": WATER_SKEW,
        "basis": "cc-pvdz",
        "cas": (4, 4),
        "active": [2, 3, 5, 6],
        "frozen_core": 1,
        "steps": (5e-4, 2.5e-4, 1.25e-4),
    },
]

# The guard (cpp-final's): a displaced CASSCF energy within
# PREDICTION_BOUND h^2 of the first-order prediction (hartree/bohr^2), its
# active space's smallest singular value of overlap with the reference's
# above 1 - SUBSPACE_TOL, its CI vector's overlap above 1 - CI_TOL. A
# different stationary point misses by orders of magnitude.
PREDICTION_BOUND = 2.0
SUBSPACE_TOL = 1e-3
CI_TOL = 1e-3
# A PC mode is counted kept when its singular value relative to its
# solve's largest is above this (cpp-final's PC cut).
PC_TAU = 1e-13
# The checks (hartree/bohr).
RICHARDSON_TOL = 2e-7
LADDER = (3.2, 4.8)
LADDER_FLOOR = 1e-7
TRANSLATION_TOL = 1e-8
ANALYTIC_TOL = 1e-8
# Each reference's error bar, at most (the milestone's bar for a carried
# difference oracle; the gradient's test holds 1e-6).
ERROR_BAR = 1e-7

QUANTITIES = ("casscf", "sc", "pc")


def rows(gradient: numpy.ndarray) -> list[list[float]]:
    return [[float(x) for x in row] for row in gradient]


def run_rhf(name: str, mol: gto.Mole) -> scf.hf.SCF:
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, f"{name}: RHF did not converge"
    return mf


def singlet(mc, mo: numpy.ndarray) -> tuple[float, numpy.ndarray]:
    """The lowest singlet over mo by a dense diagonalisation, refused
    unless the next is ROOT_GAP above it."""
    energies, vectors, following = spin_roots(mc, mo, 1)
    if following is not None:
        assert following - energies[0] > ROOT_GAP, "the root is degenerate"
    return energies[0], vectors[0]


def orbital_gradient(mc, mo: numpy.ndarray):
    """The singlet's energy and CI vector over mo, and the orbital gradient
    there (gen_g_hop's doubled)."""
    energy, ci = singlet(mc, mo)
    dm1, dm2 = fci.direct_spin1.make_rdm12(ci, mc.ncas, mc.nelecas)
    mc.mo_coeff = mo
    half_g, *_ = mc1step.gen_g_hop(mc, mo, 1, dm1, dm2, mc.ao2mo(mo))
    return energy, ci, 2 * half_g


def polished(name, mf, mo, ncas, nelecas, auxbasis):
    """The DF mc1step from mo, polished to |g| < POLISH_GRAD against one
    orbital Hessian built at mc1step's orbitals (a chord method: the same
    fixed point at a fraction of the cost), its least eigenvalue gated.
    Returns the CASSCF, the polished orbitals, the energy and the singlet."""
    mc = casscf(mf, ncas, nelecas, [1.0], auxbasis)
    optimize(mc, mc.kernel, mo)
    assert mc.converged, f"{name}: mc1step did not converge"
    orbitals = mc.mo_coeff
    _, _, _, _, hessian = derivatives(mc, orbitals, [1.0])
    curvature = numpy.linalg.eigvalsh(hessian)[0]
    assert curvature > POLISH_CURVATURE, f"{name}: H's least eigenvalue {curvature}"
    energy, ci, g = orbital_gradient(mc, orbitals)
    for _ in range(POLISH_STEPS):
        if numpy.linalg.norm(g) < POLISH_GRAD:
            break
        x = -numpy.linalg.solve(hessian, g)
        orbitals = orbitals @ mc1step.expmat(mc.unpack_uniq_var(x))
        energy, ci, g = orbital_gradient(mc, orbitals)
    else:
        raise AssertionError(f"{name}: the polish did not reach |g| {POLISH_GRAD}")
    return mc, orbitals, energy, ci


class KeptModes:
    """Counts the modes PC's per-tuple solves keep (relative singular value
    above PC_TAU) over all of a run's solves; block2 calls
    icnevpt2_full._linear_solve as it finds it, so this wrapper sees each."""

    def __init__(self):
        # Here, not at the top: the module derives its equations as it
        # loads, which an import of this one never reads.
        from pyblock2.icmr import icnevpt2_full

        self.kept = 0
        self.module = icnevpt2_full
        self.saved = icnevpt2_full._linear_solve

    def __enter__(self):
        def counted(a, b):
            if len(a):
                sv = numpy.linalg.svd(a, compute_uv=False)
                live = sv[:, 0] > 0
                self.kept += int((sv[live] / sv[live, :1] > PC_TAU).sum())
            return self.saved(a, b)

        self.module._linear_solve = counted
        return self

    def __exit__(self, *exc):
        self.module._linear_solve = self.saved


def nevpt2_at(name, mol, auxbasis, orbitals, ncas, nelecas, nfrozen, e_casscf, full):
    """SC and PC with the lowest `nfrozen` canonical core orbitals frozen,
    at the polished orbitals. `full` adds the reference point's gates.
    Returns the SC and PC correlation energies, PC's kept modes, the
    smallest canonical core and virtual gaps, and (full) the classes."""
    casci = mcscf.CASCI(fitted_scf(mol, auxbasis, orbitals), ncas, nelecas)
    assert isinstance(casci, _DFCAS), f"{name}: the CASCI is not fitted"
    casci.fcisolver.conv_tol = 1e-14
    casci.fix_spin_(ss=0)
    casci.verbose = 0
    casci.kernel(orbitals)
    check_aux(name, casci, mol, auxbasis)
    e_casci, ci = singlet(casci, casci.mo_coeff)
    overlap = abs(numpy.vdot(casci.ci, ci))
    assert overlap > 1 - SAME_STATE, f"{name}: Davidson overlap {overlap}"
    assert abs(e_casci - casci.e_tot) < CASCI_AGREEMENT, f"{name}: Davidson"
    assert abs(e_casci - e_casscf) < CASCI_AGREEMENT, f"{name}: CASCI"

    state = canonical(casci, ci, natorb=False)
    eris = df_eris(casci, state)
    classes = sc_classes(casci, state, eris, nfrozen)
    with KeptModes() as kept:
        pc = block2(casci, state, eris, "pc", nfrozen)
    _, _, mo_energy = state
    ncore, nocc = casci.ncore, casci.ncore + casci.ncas
    gaps = {
        space: float(numpy.diff(numpy.sort(values)).min())
        for space, values in (
            ("core", mo_energy[:ncore]),
            ("virtual", mo_energy[nocc:]),
        )
        if len(values) > 1
    }
    record = {
        "sc": sum(energy for _, energy in classes.values()),
        "pc": sum(pc[key] for key in CLASSES),
        "kept": kept.kept,
        "gaps": gaps,
    }
    if not full:
        return record

    whole = sc_classes(casci, state, eris, 0)
    no_core = max(
        abs(classes[k][i] - whole[k][i]) for k in ("Sr", "Srs") for i in range(2)
    )
    assert no_core < FROZEN_ZERO, f"{name}: frozen Sr/Srs off by {no_core}"
    b2_sc = block2(casci, state, eris, "sc", nfrozen)
    b2_miss = max(abs(b2_sc[k] - classes[k][1]) for k in CLASSES)
    assert b2_miss < BLOCK2_SC, f"{name}: block2 SC off PySCF's by {b2_miss}"
    sijrs = abs(pc["Sijrs"] - b2_sc["Sijrs"])
    assert sijrs < BLOCK2_SC, f"{name}: PC Sijrs by {sijrs}"
    other = rotated(casci, state)
    other_eris = df_eris(casci, other)
    sc_other = sc_classes(casci, other, other_eris, nfrozen)
    pc_other = block2(casci, other, other_eris, "pc", nfrozen)
    sc_miss = max(abs(sc_other[k][i] - classes[k][i]) for k in CLASSES for i in (0, 1))
    pc_miss = max(abs(pc_other[k] - pc[k]) for k in CLASSES)
    assert sc_miss < INVARIANCE, f"{name}: SC under an active rotation by {sc_miss}"
    assert pc_miss < INVARIANCE, f"{name}: PC under an active rotation by {pc_miss}"
    record["classes"] = classes
    record["pc_classes"] = pc
    record["checks"] = {
        "no_core_class": float(no_core),
        "block2_sc": float(b2_miss),
        "pc_sijrs": float(sijrs),
        "sc_invariance": float(sc_miss),
        "pc_invariance": float(pc_miss),
    }
    return record


def moved(case: dict, coords: numpy.ndarray) -> dict:
    atoms = [(s, tuple(r)) for (s, _), r in zip(case["atoms"], coords, strict=True)]
    return dict(case, atoms=atoms)


def carried(mo: numpy.ndarray, mol: gto.Mole) -> numpy.ndarray:
    """mo Lowdin-orthonormalized in mol's overlap."""
    values, vectors = numpy.linalg.eigh(mo.T @ mol.intor("int1e_ovlp") @ mo)
    return mo @ vectors @ numpy.diag(values**-0.5) @ vectors.T


class Case:
    """One case's reference point and the guard every displacement passes."""

    def __init__(self, case: dict):
        self.case = case
        self.name = case["name"]
        self.nelecas, self.ncas = case["cas"]
        self.nfrozen = case["frozen_core"]
        self.coords = numpy.array([r for _, r in case["atoms"]], dtype=float)
        self.mol = molecule(case)
        self.auxbasis, self.aux_provenance = aux_basis(case, self.mol)
        mf = run_rhf(self.name, self.mol)
        start = mf.mo_coeff
        if "active" in case:
            start = casscf(mf, self.ncas, self.nelecas, [1.0]).sort_mo(
                case["active"], base=0
            )
        mc, self.mo, self.energy, self.ci = polished(
            self.name, mf, start, self.ncas, self.nelecas, self.auxbasis
        )
        self.ncore = mc.ncore
        assert 0 < self.nfrozen <= self.ncore, f"{self.name}: n_f {self.nfrozen}"
        check_aux(self.name, mc, self.mol, self.auxbasis)
        self.nevpt2 = self.energies(self.mol, self.auxbasis, self.mo, self.energy, True)
        self.gradient = self.analytic()
        self.worst = {
            "prediction": 0.0,
            "subspace": 0.0,
            "ci": 0.0,
            "inactive_gap": min(self.nevpt2["gaps"].values()),
        }

    def energies(self, mol, auxbasis, mo, energy, full) -> dict:
        return nevpt2_at(
            self.name,
            mol,
            auxbasis,
            mo,
            self.ncas,
            self.nelecas,
            self.nfrozen,
            energy,
            full,
        )

    def analytic(self) -> numpy.ndarray:
        """PySCF's DF-CASSCF gradient at the reference, over a DF _scf
        sharing the CASSCF's fit."""
        mf = fitted_scf(self.mol, self.auxbasis, self.mo)
        mc = casscf(mf, self.ncas, self.nelecas, [1.0], self.auxbasis)
        assert mc.with_df is mc._scf.with_df, f"{self.name}: two fits"
        mc.mo_coeff, mc.ci, mc.e_tot = self.mo, self.ci, self.energy
        grad = mc.nuc_grad_method()
        assert isinstance(grad, dfcasscf_grad.Gradients), type(grad)
        assert grad.auxbasis_response
        grad.verbose = 0
        return grad.kernel(mo_coeff=self.mo, ci=self.ci)

    def point(self, displacement: numpy.ndarray) -> dict:
        """The three energies at R0 + displacement, guarded."""
        name = self.name
        case = moved(self.case, self.coords + displacement)
        mol = molecule(case)
        auxbasis, _ = aux_basis(case, mol)
        mf = run_rhf(name, mol)
        _, mo, energy, ci = polished(
            name, mf, carried(self.mo, mol), self.ncas, self.nelecas, auxbasis
        )

        step2 = float(numpy.sum(displacement**2))
        predicted = self.energy + float(numpy.sum(self.gradient * displacement))
        prediction = abs(energy - predicted) / step2
        assert prediction < PREDICTION_BOUND, (
            f"{name}: {prediction:.3f} h^2 off the first-order prediction"
        )
        act = slice(self.ncore, self.ncore + self.ncas)
        cross = gto.intor_cross("int1e_ovlp", self.mol, mol)
        s = self.mo[:, act].T @ cross @ mo[:, act]
        subspace = 1 - numpy.linalg.svd(s, compute_uv=False).min()
        assert subspace < SUBSPACE_TOL, f"{name}: active subspace by {subspace}"
        nelec = (self.nelecas // 2, self.nelecas // 2)
        ci_miss = 1 - abs(float(fci.addons.overlap(self.ci, ci, self.ncas, nelec, s)))
        assert ci_miss < CI_TOL, f"{name}: CI overlap off 1 by {ci_miss}"
        for key, value in (
            ("prediction", prediction),
            ("subspace", subspace),
            ("ci", ci_miss),
        ):
            self.worst[key] = max(self.worst[key], float(value))

        nevpt2 = self.energies(mol, auxbasis, mo, energy, False)
        gap = min(nevpt2["gaps"].values())
        self.worst["inactive_gap"] = min(self.worst["inactive_gap"], gap)
        assert nevpt2["kept"] == self.nevpt2["kept"], (
            f"{name}: PC keeps {nevpt2['kept']} modes, the reference "
            f"{self.nevpt2['kept']}: a rank change"
        )
        return {
            "casscf": energy,
            "sc": energy + nevpt2["sc"],
            "pc": energy + nevpt2["pc"],
        }


def ladder_ratios(central: list[numpy.ndarray]) -> list[float]:
    """(D(4h) - D(2h)) / (D(2h) - D(h)) where the denominator is above
    LADDER_FLOOR."""
    coarse, middle, fine = central
    upper, lower = (coarse - middle).ravel(), (middle - fine).ravel()
    return [
        float(u / v) for u, v in zip(upper, lower, strict=True) if abs(v) > LADDER_FLOOR
    ]


def case_reference(case: dict) -> dict:
    started = time.perf_counter()
    ref = Case(case)
    name = ref.name
    natom = len(case["atoms"])
    steps = case["steps"]
    e0 = {"casscf": ref.energy}
    e0["sc"] = ref.energy + ref.nevpt2["sc"]
    e0["pc"] = ref.energy + ref.nevpt2["pc"]
    print(f"{name}: reference point {time.perf_counter() - started:.0f} s", flush=True)

    displaced = []
    central = {q: [numpy.zeros((natom, 3)) for _ in steps] for q in QUANTITIES}
    for atom in range(natom):
        for axis in range(3):
            entry = {"atom": atom, "axis": axis}
            for q in QUANTITIES:
                entry[q] = []
            for i, h in enumerate(steps):
                pair = {}
                for sign in (-1, 1):
                    displacement = numpy.zeros((natom, 3))
                    displacement[atom, axis] = sign * h
                    pair[sign] = ref.point(displacement)
                for q in QUANTITIES:
                    entry[q].append([pair[-1][q], pair[1][q]])
                    central[q][i][atom, axis] = (pair[1][q] - pair[-1][q]) / (2 * h)
            displaced.append(entry)
            print(
                f"{name}: atom {atom} axis {axis} done, "
                f"{time.perf_counter() - started:.0f} s",
                flush=True,
            )

    gradients, checks = {}, {}
    for q in QUANTITIES:
        coarse, fine = central[q][-2], central[q][-1]
        richardson = (4 * fine - coarse) / 3
        miss = float(numpy.abs(richardson - fine).max())
        ratios = ladder_ratios(central[q])
        translation = float(numpy.abs(richardson.sum(axis=0)).max())
        coarser = (4 * coarse - central[q][-3]) / 3
        error_bar = numpy.abs(richardson - coarser)
        print(
            f"{name} {q}: Richardson - finest {miss:.1e}, translation "
            f"{translation:.1e}, error bar {error_bar.max():.1e}, ladder ratios "
            f"{min(ratios, default=0):.3f}..{max(ratios, default=0):.3f} "
            f"over {len(ratios)}",
            flush=True,
        )
        assert miss < RICHARDSON_TOL, f"{name} {q}: Richardson off the finest by {miss}"
        for ratio in ratios:
            assert LADDER[0] < ratio < LADDER[1], f"{name} {q}: ladder ratio {ratio}"
        assert translation < TRANSLATION_TOL, f"{name} {q}: translation {translation}"
        assert error_bar.max() <= ERROR_BAR, f"{name} {q}: error bar {error_bar.max()}"
        gradients[q] = {
            "central": [rows(d) for d in central[q]],
            "richardson": rows(richardson),
            "error_bar": rows(error_bar),
        }
        checks[q] = {
            "richardson_minus_finest": miss,
            "ladder_ratios": [min(ratios), max(ratios)] if ratios else None,
            "ladder_components": len(ratios),
            "translation": translation,
        }
    analytic = float(
        numpy.abs(numpy.array(gradients["casscf"]["richardson"]) - ref.gradient).max()
    )
    print(f"{name}: CASSCF Richardson - analytic {analytic:.1e}", flush=True)
    assert analytic < ANALYTIC_TOL, (
        f"{name}: CASSCF Richardson off analytic by {analytic}"
    )
    checks["casscf"]["analytic"] = analytic

    print(f"{name}: {time.perf_counter() - started:.0f} s", flush=True)
    return {
        "name": name,
        "basis": case["basis"],
        "aux_basis": ref.aux_provenance,
        "charge": 0,
        "atoms": [
            {"symbol": symbol, "z": gto.charge(symbol), "coord": list(coord)}
            for symbol, coord in case["atoms"]
        ],
        "electrons": int(ref.mol.nelectron),
        "nao": int(ref.mol.nao),
        "ncore": int(ref.ncore),
        "frozen_core": ref.nfrozen,
        "ncas": ref.ncas,
        "nelecas": ref.nelecas,
        "active": case.get("active"),
        "weights": [1.0],
        "energies": e0,
        "e_corr": {"sc": ref.nevpt2["sc"], "pc": ref.nevpt2["pc"]},
        "classes": [
            {
                "name": key,
                "norm": ref.nevpt2["classes"][key][0],
                "energy": ref.nevpt2["classes"][key][1],
                "pc_energy": ref.nevpt2["pc_classes"][key],
            }
            for key in CLASSES
        ],
        "inactive_gaps": ref.nevpt2["gaps"],
        "pc_kept_modes": ref.nevpt2["kept"],
        "casscf_gradient": rows(ref.gradient),
        "steps": list(steps),
        "gradients": gradients,
        "displaced": displaced,
        "guard": dict(ref.worst),
        "checks": {**checks, "reference_point": ref.nevpt2["checks"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=OUT,
        help="where to write (default: the tree's)",
    )
    parser.add_argument(
        "--time-one",
        action="store_true",
        help="time the reference point and one displaced point, write nothing",
    )
    args = parser.parse_args()
    if args.time_one:
        case = CASES[0]
        started = time.perf_counter()
        ref = Case(case)
        middle = time.perf_counter()
        displacement = numpy.zeros((len(case["atoms"]), 3))
        displacement[0, 0] = case["steps"][0]
        ref.point(displacement)
        print(
            f"reference {middle - started:.1f} s, one point "
            f"{time.perf_counter() - middle:.1f} s"
        )
        return
    doc = {
        "description": "Numerical nuclear gradients of the single-state "
        "density-fitted CASSCF, frozen-core SC-NEVPT2 (PySCF's class "
        "functions over dfnevpt2's integrals, the lowest frozen_core "
        "canonical core orbitals sliced out) and frozen-core PC-NEVPT2 "
        "(block2 WickICNEVPT2, frozen=, over the same integrals) total "
        "energies, each re-converged at every displaced geometry over this "
        "tree's data/basis files: central differences at each of 'steps' "
        "and one Richardson step over the two finest, every displacement "
        "through the continuity guard. Hartree, bohr; G[A][k] = dE/dR_Ak",
        "provenance": {
            "pyscf": pyscf.__version__,
            "block2": version("block2"),
            "numpy": numpy.__version__,
            "command": COMMAND,
        },
        "guard": {
            "prediction_bound": PREDICTION_BOUND,
            "subspace_tol": SUBSPACE_TOL,
            "ci_tol": CI_TOL,
            "pc_tau": PC_TAU,
        },
        "tolerances": {
            "richardson": RICHARDSON_TOL,
            "ladder": list(LADDER),
            "ladder_floor": LADDER_FLOOR,
            "translation": TRANSLATION_TOL,
            "analytic": ANALYTIC_TOL,
            "error_bar": ERROR_BAR,
        },
        "cases": [case_reference(case) for case in CASES],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
