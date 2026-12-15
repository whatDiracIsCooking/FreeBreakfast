#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/qd_nevpt2/: the SC- and PC-QD-NEVPT2
references the `fb_mcscf::nevpt2` quasi-degenerate tests read.

The port of `cpp-final:tools/emit/qd_nevpt2_reference.py` and
`cpp-final:tools/emit/nevpt2_transition_golden.py` (the transition RDMs
and their checks, which every pair here carries). Neither PySCF nor
block2 implements QD-NEVPT2, so the reference is this tree's own, built
over PySCF's `mrpt.nevpt2` class arithmetic and `dfnevpt2`'s fitted
integrals, and checked by PySCF's and block2's diagonal and by the brute
force over every determinant on the small hydrogen cases. The
conventions, layouts and gates are the data README's "`qd_nevpt2/`"
section.

**The states.** Per case (`CASES`) a density-fitted SA-CASSCF over this
tree's data/basis and data/aux_basis JSON (`scf_reference.pyscf_basis`),
cc-pVDZ-JKFIT throughout: mc1step from the RHF's frontier orbitals,
polished by `casscf_gradient_reference.polish`'s Newton steps to
|g| < 1e-10, then a multi-root DFCASCI over its orbitals whose roots are
the dense singlets (PySCF's Davidson stalls short of them), signed by
`casscf_nac_reference.signed`. The core and virtual orbitals are
canonicalized over the **state-averaged** Fock at the case's weights and
shared by every root; the active orbitals are not rotated, so the CI
vectors are the SA-CASSCF's. A case carried in `casscf_df.json` or
`casscf_nac.json` must reproduce its energies (each root 1e-6, the
weighted energy 1e-9).

**The dynamically weighted case** (`h2co_skew_ccpvdz_sa3_dw`):
`casscf_nac.json`'s skewed H2CO SA-3 at `dynamic_weights_beta` = BETA.
Its solution is the fixed-weight state average at the held weights
(docs/casscf.md, "Dynamic weights"), reached as
`dw_casscf_reference.py` reaches it: the fixed-weight `state_average_`,
polished, in an outer loop resetting w_r = sech^2(beta (E_r - E_0)) /
sum_s sech^2(beta (E_s - E_0)) from its roots until no weight moves by
1e-10. From there it is a fixed-weight case at those weights; beta, the
weights and the outer iterations are recorded.

**The open-shell cases** (`OPEN_CASES`, `qd_nevpt2_open_shell.json`):
the water cation (a doublet) and methylene (a triplet) in STO-3G, at
`casscf_gradient_reference`'s WATER_SKEW and METHYLENE, both off their
symmetry (at `examples/water_cation.xyz`'s C2v geometry the SA-3 breaks the
mirror, and which of its two mirror-image minima a run reaches is
threading noise), so every
determinant fits, each an SA-3 over the lowest roots of the molecule's spin
S at M_S = S from the DF-ROHF's orbitals, built and gated as the closed
shells are, the brute force among the gates, but for their active
orbitals: not the SA-CASSCF's as they fall, a gauge that moves between
threaded runs and with it the couplings' signs, but its state-averaged
natural orbitals, signed by `signed`'s rule, the roots re-solved over
them. Each root's <S^2> is S(S+1) and its spin-summed RDMs the M_S = S - 1
component's
(`nevpt2_reference.spin_gate`), and the polished SA-CASSCF is a minimum:
the coupled orbital-CI Hessian's least eigenvalue is over 1e-4
(`nevpt2_reference.coupled_minimum`, #3712), where the polish's orbital
Hessian alone cannot see a saddle along a CI direction. The C++ tree never
ran an open shell: these are the only check the open-shell QD path has.

**What is computed.** For every ordered pair (I, J) of a case's roots the
transition dm1, dm2, dm3 (bra I, `make_dm123`'s raw order, dm1 transposed
into dm2's), f3ca and f3ac (the transition 4-RDM contracted as
`make_a16`'s comments give them); per class the transition norms T^t_IJ
and the SC couplings -sum_t T^t_IJ / (Delta_t + H^J_t / N^J_t); PC's
couplings -sum_t b_{I<-J,t}^T (K_J + Delta_t S_J)^+ b_{J,t} over J's own
metric cut at `pc_cut`; and per method H_eff = diag(E) + the couplings,
its symmetrization, eigenvalues and eigenvectors (each signed so its
largest component is positive).

Gates, every one before anything of a case is written:

- Each root's SC class norms and energies equal PySCF's
  `mrpt.NEVPT(casci, root=I)` on the SA-canonical orbitals, its DF branch
  (`DIAGONAL`), and each root's PC class energies block2's `WickICNEVPT2`
  (`PC_DIAGONAL`).
- dm1-dm4 equal explicit products of the spin-summed excitation operators
  on the CI vectors, `make_dm123`'s dm1-dm3 `make_dm1234`'s (`RDM_TOL`),
  and the einsum f3ca and f3ac PySCF's `_contract4pdm` at I = J
  (`F3_TOL`); the B blocks reproduce `dfnevpt2._ERIS`'s (`B_TOL`).
- On the brute-force cases (`h6_631g_sa2`, `h8_sto3g_sa3_polished`,
  `h8_ring_sto3g_sa3_polished`): over all orbitals and every determinant,
  with H from the same h1 and fitted (pq|rs) and the Dyall Hamiltonian
  applied explicitly, every class's T, SC coupling and PC coupling, and
  both H_eff, to `BRUTE_FORCE`; PC's null dimension per generic tuple is
  the metric's cut count.
- A PC refusal (a metric with no positive eigenvalue, a denominator at
  round-off, an intruder amplitude over 1) refuses the case.

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        tools/emit/qd_nevpt2_reference.py [--only <case>] [--out <dir>]

`--only` writes one case and its own manifest, to an `--out` other than the
reference; `--only open_shell` writes every open-shell case and
`qd_nevpt2_open_shell.json`, the reference's included. A rerun agrees to
threaded rounding, not byte for byte; never hand-edited.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import pathlib
import shutil
import sys
from importlib.metadata import version

import numpy
import pyscf
from pyscf import fci, gto, mcscf, scf
from pyscf.mcscf import mc1step
from pyscf.mcscf.df import _DFCAS
from pyscf.mrpt import nevpt2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dw_casscf_reference as dw  # noqa: E402
from casscf_gradient_reference import (  # noqa: E402
    CONVERGED_AGREEMENT,
    FORMALDEHYDE,
    OUT_DF,
    POLISH_GRAD,
    ROOT_AGREEMENT,
    WATER_SKEW,
    aux_basis,
    casscf,
    check_aux,
    derivatives,
    fitted_scf,
    optimize,
    polish,
    spin_roots,
)
from casscf_nac_reference import FORMALDEHYDE_SKEW, signed  # noqa: E402
from casscf_nac_reference import OUT as NAC_OUT  # noqa: E402
from nevpt2_reference import (  # noqa: E402
    CLASSES,
    DEGENERATE,
    METHYLENE,
    MS_RDMS,
    SPIN,
    b_blocks,
    block2,
    coupled_minimum,
    df_eris,
    nevpt,
    open_molecule,
    save,
    spin_gate,
)
from scf_reference import pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "qd_nevpt2"
MANIFEST_FILE = "qd_nevpt2.json"
OPEN_FILE = "qd_nevpt2_open_shell.json"
COMMAND = (
    "OMP_NUM_THREADS=12 uv run --frozen --group tools python "
    "tools/emit/qd_nevpt2_reference.py"
)
BASES = {"cc-pvdz": "cc-pVDZ.json", "6-31g": "6-31g.json", "sto-3g": "sto-3g.json"}

# The Davidson CASCI, the dense CI and the CASSCF energies against each
# other (hartree); the dense vectors against the Davidson ones.
CASCI_AGREEMENT = 1e-10
SAME_STATE = 1e-8
# Each root's SC class norms and energies against PySCF's NEVPT, and its PC
# class energies against block2's: the same sums in another order.
DIAGONAL = 1e-10
PC_DIAGONAL = 1e-10
# The brute force against the generator, every class's T and coupling and
# both H_eff (hartree): the same sums over the same determinants.
BRUTE_FORCE = 1e-10
# The transition RDMs against the explicit operator products; the einsum
# f3ca/f3ac against `_contract4pdm` at I = J; the B blocks against
# dfnevpt2's integrals.
RDM_TOL = 1e-12
F3_TOL = 1e-12
B_TOL = 1e-12
# The dynamic weights against the function of the final roots' energies.
WEIGHTS_AGREEMENT = 1e-10
# PC's cut on a class's d x d metric S: its modes at or below pc_cut(d) of
# its largest are null, the larger of PC_TAU and PC_NOISE eps sqrt(d)
# (cpp-final:src/nevpt2/energy/README.md, "The cut, and refusals").
PC_TAU = 1e-13
PC_NOISE = 100.0
# Newton steps `approach` allows an open shell's SA-CASSCF.
APPROACH_STEPS = 400
# check-added-large-files' --maxkb in .pre-commit-config.yaml.
LIMIT = 3072 * 1024

# The transition f3ca and f3ac from the raw 4-RDM (make_dm1234's), as two of
# make_a16's comments give them, h2e the physicist block, h2e[p,q,r,s] =
# (pr|qs):
#   a16 += einsum('ijka,rpqbjcik->pqrabc', h2e, dm4) == f3ac.transpose(1,2,0,4,3,5)
#   a16 -= einsum('kcij,rpqbajki->pqrabc', h2e, dm4) == f3ca.transpose(1,2,0,4,3,5)
F3CA = "kcij,rpqbajki->rpqbac"
F3AC = "ijka,rpqbjcik->rpqbac"

# Six hydrogens, three stretched and twisted H2 units, no symmetry (bohr).
# 6-31G, 12 orbitals: a core of two, CAS(2,3), seven virtuals, so every
# class has distinct pairs, and 48 400 determinants in the full space.
HEXAHYDROGEN = [
    ("H", (0.00, 0.00, 0.00)),
    ("H", (0.10, 0.05, 1.55)),
    ("H", (2.70, 0.30, 0.40)),
    ("H", (2.95, -0.20, 2.10)),
    ("H", (0.90, 2.60, 0.75)),
    ("H", (1.30, 3.05, 2.35)),
]
# Two stretched H2 "chromophores" 6 bohr apart, a short H2 beside one and
# another far from both, the short ones the core (bohr). STO-3G, 8
# orbitals: a core of two, CAS(4,4), two virtuals, 4900 determinants. Roots
# 1 and 2 are a near-degenerate pair coupled by about a quarter of their
# gap.
OCTAHYDROGEN = [
    ("H", (0.00, 3.00, -0.85)),
    ("H", (0.05, 3.00, 0.85)),
    ("H", (0.10, -3.00, -0.92)),
    ("H", (0.00, -3.00, 0.93)),
    ("H", (1.50, 4.50, 2.50)),
    ("H", (1.60, 4.50, 3.90)),
    ("H", (-3.40, -0.40, -4.10)),
    ("H", (-3.50, -0.20, -5.50)),
]
# Eight hydrogens on a slightly distorted ring of 2-bohr bonds, no symmetry
# (bohr). STO-3G, 8 orbitals: a core of one, CAS(6,4), three virtuals,
# 4900 determinants. Roots 0 and 2 are coupled by about a quarter of their
# gap, and every root's every PC metric clears its cut widely.
OCTAHYDROGEN_RING = [
    ("H", (2.6131, 0.0, -0.0045)),
    ("H", (1.7931, 1.9041, 0.0)),
    ("H", (0.0, 2.6178, 0.0045)),
    ("H", (-1.9075, 1.7963, -0.0045)),
    ("H", (-2.6225, 0.0, 0.0)),
    ("H", (-1.7996, -1.9109, 0.0045)),
    ("H", (0.0, -2.6272, -0.0045)),
    ("H", (1.9143, -1.8028, 0.0)),
]
THIRD = [1 / 3, 1 / 3, 1 / 3]
# beta of the dynamically weighted case, Eh^-1 (dw_casscf_reference.py's
# smaller one): the skew H2CO's weights settle at (0.489, 0.406, 0.106) in
# eleven outer iterations, unequal throughout and none negligible.
BETA = 3.0

# The cases. "source" names the file whose CASSCF energies a case must
# reproduce; "brute_force" the cases whose full determinant space is small
# enough; "beta" the dynamically weighted one, its "weights" the start.
CASES = {
    "h2co_ccpvdz_sa2": {
        "atoms": FORMALDEHYDE,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": [0.5, 0.5],
        "source": "casscf_df",
    },
    "h2co_ccpvdz_sa2_weighted": {
        "atoms": FORMALDEHYDE,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": [0.7, 0.3],
        "source": "casscf_df",
    },
    "h2co_skew_ccpvdz_sa3": {
        "atoms": FORMALDEHYDE_SKEW,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": THIRD,
        "source": "casscf_nac",
    },
    "h2co_skew_ccpvdz_sa3_dw": {
        "atoms": FORMALDEHYDE_SKEW,
        "basis": "cc-pvdz",
        "cas": (4, 3),
        "weights": THIRD,
        "beta": BETA,
    },
    "h6_631g_sa2": {
        "atoms": HEXAHYDROGEN,
        "basis": "6-31g",
        "cas": (2, 3),
        "weights": [0.5, 0.5],
        "brute_force": True,
    },
    "h8_sto3g_sa3_polished": {
        "atoms": OCTAHYDROGEN,
        "basis": "sto-3g",
        "cas": (4, 4),
        "weights": THIRD,
        "brute_force": True,
    },
    "h8_ring_sto3g_sa3_polished": {
        "atoms": OCTAHYDROGEN_RING,
        "basis": "sto-3g",
        "cas": (6, 4),
        "weights": THIRD,
        "brute_force": True,
    },
}

# The open-shell cases: bohr atoms, the
# charge and 2S, the basis (a data/basis file's stem) and the CAS over the
# ROHF's core. Both SA-CASSCFs polish to a minimum; each has one virtual.
OPEN_CASES = {
    "h2o_skew_cation_sto3g_sa3": {
        "atoms": WATER_SKEW,
        "charge": 1,
        "spin": 1,
        "basis": "sto-3g",
        "cas": (5, 4),
        "weights": THIRD,
        "brute_force": True,
    },
    "ch2_triplet_sto3g_sa3": {
        "atoms": METHYLENE,
        "charge": 0,
        "spin": 2,
        "basis": "sto-3g",
        "cas": (6, 5),
        "weights": THIRD,
        "brute_force": True,
    },
}

NCLASS = len(CLASSES)
CLASSES_LIST = list(CLASSES)
CLASSES_INDEX = {key: k for k, key in enumerate(CLASSES)}


def pc_cut(d: int) -> float:
    """The cut on a d x d metric, relative to its largest eigenvalue."""
    return max(PC_TAU, PC_NOISE * float(numpy.finfo(float).eps) * float(numpy.sqrt(d)))


@dataclasses.dataclass
class State:
    """One case's shared orbitals and integrals and its roots."""

    name: str
    record: dict
    casci: object
    mo: numpy.ndarray
    mo_energy: numpy.ndarray
    ci: list
    energies: numpy.ndarray
    weights: list
    blocks: dict


# ---------------------------------------------------------------- the states


def molecule(case: dict) -> gto.Mole:
    symbols = {symbol for symbol, _ in case["atoms"]}
    return gto.M(
        atom=[[symbol, coord] for symbol, coord in case["atoms"]],
        unit="Bohr",
        basis=pyscf_basis(BASES[case["basis"]], symbols),
        cart=False,
        verbose=0,
    )


def recorded_energies(name: str, source: str) -> list[float]:
    """The CASSCF energies the case's source file records."""
    if source == "casscf_df":
        doc = json.loads(OUT_DF.read_text())
        (rec,) = [c for c in doc["cases"] if c["name"] == name]
        return rec["casscf"]["energies"]
    doc = json.loads(NAC_OUT.read_text())
    (rec,) = [c for c in doc["cases"] if c["name"] == name]
    return rec["energies"]


def polished(name: str, mf, ncas, nelecas, weights, auxbasis, mo):
    """mc1step at fixed weights from mo, polished to |g| < 1e-10: the
    polished orbitals, each root's energy there and |g|."""
    mc = casscf(mf, ncas, nelecas, weights, auxbasis)
    optimize(mc, mc.kernel, mo)
    assert mc.converged, f"{name}: mc1step did not converge"
    mo = mc.mo_coeff
    if mf.mol.spin:
        mo = approach(mc, mo, list(weights))
    mo = polish(name, mc, mo, list(weights))
    if mf.mol.spin:
        coupled_minimum(name, mc, mo)
    energies, _, _, g, _ = derivatives(mc, mo, list(weights))
    return mo, energies, float(numpy.linalg.norm(g))


def approach(mc, mo: numpy.ndarray, weights: list) -> numpy.ndarray:
    """An open shell's SA-CASSCF brought within the polish's reach: the
    polish's Newton steps over the orbital Hessian alone, the CI re-solved
    densely, converge only linearly there (by about 0.9 a step on the
    water cation: the CI's response to a step, which that Hessian omits, is
    larger than the closed shells'), so up to APPROACH_STEPS of them, to
    |g| under POLISH_GRAD, before `polish` checks its curvature."""
    for _ in range(APPROACH_STEPS):
        _, _, _, g, hessian = derivatives(mc, mo, weights)
        if numpy.linalg.norm(g) < POLISH_GRAD:
            break
        mo = mo @ mc1step.expmat(mc.unpack_uniq_var(-numpy.linalg.solve(hessian, g)))
    return mo


def dynamic(name: str, mf, ncas, nelecas, weights, auxbasis, mo) -> tuple:
    """dw_casscf_reference.py's outer loop: its fixed-weight solve
    (`dw.casscf`, mc1step from the last orbitals and CI), polished, the
    weights reset from its roots until none moves by dw.WEIGHTS_MOVE. The
    orbitals, energies, |g|, the held weights and the outer iterations."""
    beta = (CASES | OPEN_CASES)[name]["beta"]
    w = numpy.asarray(weights, dtype=float)
    ci = None
    for outer in range(1, dw.OUTER_CYCLES + 1):
        mc = dw.casscf(mf, ncas, nelecas, w, auxbasis)
        mc.kernel(mo, ci)
        mo = polish(name, mc, mc.mo_coeff, list(w))
        if mf.mol.spin:
            coupled_minimum(name, mc, mo)
        energies, _, _, g, _ = derivatives(mc, mo, list(w))
        g = float(numpy.linalg.norm(g))
        ci = mc.ci
        new = dw.weights(beta, energies)
        move = float(numpy.abs(new - w).max())
        print(f"{name}: outer {outer}: w {w.tolist()} move {move:.1e}", flush=True)
        if move < dw.WEIGHTS_MOVE:
            return mo, energies, g, [float(x) for x in w], outer
        w = new
    raise AssertionError(f"{name}: the weights did not settle")


def build_state(name: str) -> State:
    """The case's SA-canonical orbitals, roots and fitted integrals."""
    case = (CASES | OPEN_CASES)[name]
    nelecas, ncas = case["cas"]
    spin = case.get("spin", 0)
    mol = open_molecule(case) if spin else molecule(case)
    if "xyz" in case:
        case = case | {
            "atoms": [
                (mol.atom_symbol(i), tuple(float(x) for x in mol.atom_coord(i)))
                for i in range(mol.natm)
            ]
        }
    auxbasis, provenance = aux_basis(case, mol)
    mf = scf.ROHF(mol) if spin else scf.RHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, f"{name}: RHF did not converge"
    fitted = fitted_scf(mol, auxbasis, mf.mo_coeff)

    weights = case["weights"]
    extra = {}
    if "beta" in case:
        orbitals, energies, g, weights, outer = dynamic(
            name, fitted, ncas, nelecas, weights, auxbasis, mf.mo_coeff
        )
        miss = float(numpy.abs(dw.weights(case["beta"], energies) - weights).max())
        assert miss < WEIGHTS_AGREEMENT, f"{name}: weights off their roots by {miss}"
        extra = {
            "dynamic_weights_beta": case["beta"],
            "outer_iterations": outer,
            "weights_vs_energies": miss,
        }
    else:
        orbitals, energies, g = polished(
            name, fitted, ncas, nelecas, weights, auxbasis, mf.mo_coeff
        )
    agreement = None
    if "source" in case:
        recorded = recorded_energies(name, case["source"])
        root = float(numpy.abs(numpy.subtract(energies, recorded)).max())
        assert root < ROOT_AGREEMENT, f"{name}: a root off its source by {root}"
        weighted = abs(numpy.dot(weights, energies) - numpy.dot(weights, recorded))
        assert weighted < CONVERGED_AGREEMENT, f"{name}: off its source by {weighted}"
        agreement = {"root": root, "weighted": float(weighted)}

    casci, roots, following = sa_canonical(
        name, mol, auxbasis, orbitals, energies, weights, case["cas"]
    )
    mo, mo_energy = casci.mo_coeff, casci.mo_energy
    if spin:
        extra |= {
            "spin": spin,
            "nelecas_alpha_beta": list(casci.nelecas),
            "spin_checks": spin_gate(name, casci, mo, list(casci.ci)),
        }
    nocc = casci.ncore + ncas
    blocks = integral_blocks(name, casci, mo, mo_energy)
    record = {
        "name": name,
        "source": None
        if "source" not in case
        else f"mcscf/gpu/tests/data/{case['source']}.json",
        "basis": case["basis"],
        "aux_basis": provenance,
        "atoms_bohr": [[s, list(c)] for s, c in case["atoms"]],
        "ncore": casci.ncore,
        "ncas": ncas,
        "nelecas": nelecas,
        "nvirt": int(mo.shape[1] - nocc),
        "naux": int(blocks["B_aa"].shape[0]),
        "nroots": len(weights),
        "weights": [float(w) for w in weights],
        **extra,
        "casscf_energies": [float(e) for e in energies],
        "casscf_gradient_norm": g,
        "casscf_agreement": agreement,
        "casci_energies": [float(e) for e in roots],
        "next_root_gap": None if following is None else float(following - roots[-1]),
    }
    return State(
        name=name,
        record=record,
        casci=casci,
        mo=mo,
        mo_energy=mo_energy,
        ci=list(casci.ci),
        energies=numpy.asarray(roots),
        weights=weights,
        blocks=blocks,
    )


def sa_canonical(name, mol, auxbasis, orbitals, casscf_energies, weights, cas):
    """The DFCASCI over the CASSCF's orbitals, its roots the dense singlets,
    signed, its core and virtuals canonicalized over the state-averaged
    Fock: casci.mo_coeff, mo_energy and ci hold them. Returns the CASCI,
    the roots' energies and the next root's."""
    nelecas, ncas = cas
    nroots = len(weights)
    casci = mcscf.CASCI(fitted_scf(mol, auxbasis, orbitals), ncas, nelecas)
    assert isinstance(casci, _DFCAS), f"{name}: the CASCI is not fitted"
    casci.fcisolver.nroots = nroots
    casci.fcisolver.conv_tol = 1e-14
    casci.fix_spin_(ss=mol.spin * (mol.spin + 2) / 4)
    casci.verbose = 0
    casci.kernel(orbitals)
    check_aux(name, casci, mol, auxbasis)
    energies, vectors, following = spin_roots(casci, orbitals, nroots)
    davidson = casci.ci if nroots > 1 else [casci.ci]
    for root, (old, new) in enumerate(zip(davidson, vectors, strict=True)):
        overlap = abs(numpy.vdot(old, new))
        assert overlap > 1 - SAME_STATE, f"{name} root {root}: overlap {overlap}"
    e_tot = numpy.atleast_1d(casci.e_tot)
    error = numpy.abs(numpy.subtract(energies, e_tot)).max()
    assert error < CASCI_AGREEMENT, f"{name}: Davidson off the dense CI by {error}"
    error = numpy.abs(numpy.subtract(energies, casscf_energies)).max()
    assert error < CASCI_AGREEMENT, f"{name}: CASCI off the CASSCF by {error}"
    # Contiguous: _contract4pdm reads a vector's buffer as C-ordered, and a
    # dense eigenvector is a strided column.
    vectors = [numpy.ascontiguousarray(v) for v in signed(name, vectors)]
    ncore = casci.ncore
    nocc = ncore + ncas

    def averaged(vectors):
        return sum(
            w * casci.fcisolver.make_rdm1(v, ncas, casci.nelecas)
            for w, v in zip(weights, vectors, strict=True)
        )

    sa_dm1 = averaged(vectors)
    if mol.spin:
        # An open shell's active orbitals are left wherever mc1step's
        # redundant active rotations drift, which moves from one threaded run
        # to the next and with it the sign of H_eff's couplings: they are
        # put in a fixed gauge, the state-averaged natural orbitals by
        # descending occupation, each signed by `signed`'s rule over its AO
        # coefficients (the first within SIGN_TIE of the largest positive:
        # the water cation's H 1s pairs tie by symmetry), and the roots
        # re-solved over them.
        occupations, u = numpy.linalg.eigh(sa_dm1)
        gap = float(numpy.diff(occupations).min())
        assert gap > DEGENERATE, f"{name}: two natural occupations {gap:.1e} apart"
        orbitals = numpy.array(orbitals)
        active = orbitals[:, ncore:nocc] @ u[:, ::-1]
        orbitals[:, ncore:nocc] = numpy.column_stack(
            signed(f"{name} active", list(active.T))
        )
        again, vectors, _ = spin_roots(casci, orbitals, nroots)
        error = numpy.abs(numpy.subtract(again, energies)).max()
        assert error < CASCI_AGREEMENT, f"{name}: the natural gauge moved E by {error}"
        vectors = [numpy.ascontiguousarray(v) for v in signed(name, vectors)]
        sa_dm1 = averaged(vectors)

    # Core and virtuals canonicalized over the state-averaged Fock; the
    # active orbitals, and so the CI vectors, unchanged.
    mo, _, mo_energy = casci.canonicalize(
        orbitals, ci=vectors[0], casdm1=sa_dm1, cas_natorb=False, verbose=0
    )
    assert numpy.array_equal(mo[:, ncore:nocc], orbitals[:, ncore:nocc]), name
    for space, values in (("core", mo_energy[:ncore]), ("virtual", mo_energy[nocc:])):
        gaps = numpy.diff(values)
        assert gaps.size == 0 or gaps.min() >= DEGENERATE, (
            f"{name}: two canonical {space} energies {gaps.min():.1e} apart"
        )
    again, _, _ = spin_roots(casci, mo, nroots)
    error = numpy.abs(numpy.subtract(again, energies)).max()
    assert error < CASCI_AGREEMENT, f"{name}: canonicalizing moved the roots by {error}"
    casci.mo_coeff = mo
    casci.mo_energy = mo_energy
    casci.ci = list(vectors)
    return casci, energies, following


def integral_blocks(name: str, casci, mo: numpy.ndarray, mo_energy) -> dict:
    """The shared inputs, as mcscf/gpu/tests/data/nevpt2/ names them, from
    dfnevpt2's integrals (`nevpt2_reference.df_eris`), and the fitted B
    blocks, checked against those integrals. The external four-index blocks
    (underscored) are not written: the slabs come from B."""
    ncore, ncas = casci.ncore, casci.ncas
    nocc = ncore + ncas
    nmo = mo.shape[1]
    c, a, v = slice(0, ncore), slice(ncore, nocc), slice(nocc, nmo)
    e = df_eris(casci, (mo, None, mo_energy))
    h1eff, ppaa, papa, pacv, cvcv = (
        e[k] for k in ("h1eff", "ppaa", "papa", "pacv", "cvcv")
    )
    b = b_blocks(casci, mo)
    worst = max(
        numpy.abs(numpy.einsum("Lpq,Lrs->pqrs", b, b[:, a, a]) - ppaa).max(),
        numpy.abs(numpy.einsum("Lpq,Lrs->pqrs", b[:, :, a], b[:, :, a]) - papa).max(),
        numpy.abs(numpy.einsum("Lpq,Lrs->pqrs", b[:, :, a], b[:, c, v]) - pacv).max(),
        numpy.abs(numpy.einsum("Lpq,Lrs->pqrs", b[:, c, v], b[:, c, v]) - cvcv).max(),
    )
    assert worst < B_TOL, f"{name}: B blocks off dfnevpt2's integrals by {worst}"

    h2e_v_sr = ppaa[v, a].transpose(0, 2, 1, 3)
    return {
        "B_aa": b[:, a, a],
        "B_ca": b[:, c, a],
        "B_va": b[:, v, a],
        "B_cv": b[:, c, v],
        "h1e": h1eff[a, a],
        "h2e": ppaa[a, a].transpose(0, 2, 1, 3),
        "e_core": mo_energy[:ncore],
        "e_virt": mo_energy[nocc:],
        "h1e_v_Sr": h1eff[v, a] - numpy.einsum("mbbn->mn", h2e_v_sr),
        "h1e_v_Si": h1eff[a, c],
        "h1e_v_Sir": h1eff[v, c],
        "_b_miss": worst,
        "_b": b,
        "_h2e_v_Sr": h2e_v_sr,
        "_h2e_v_Si": ppaa[a, c].transpose(0, 2, 1, 3),
        "_cvcv": cvcv,
        "_h2e_v_Sijr": pacv[c].transpose(3, 1, 2, 0),
        "_h2e_v_Srsi": pacv[v].transpose(3, 0, 2, 1),
        "_h2e_v_Srs": papa[v, :, v].transpose(0, 2, 1, 3),
        "_h2e_v_Sij": papa[c, :, c].transpose(1, 3, 0, 2),
        "_h2e_v1_Sir": ppaa[v, c].transpose(0, 2, 1, 3),
        "_h2e_v2_Sir": papa[v, :, c].transpose(0, 3, 1, 2),
    }


# ---------------------------------------------------------- transition RDMs


def excitation_operators(ncas: int, nelec) -> tuple[numpy.ndarray, numpy.ndarray]:
    """E^alpha_pq and E^beta_pq as dense string matrices: [p, q, out, in]."""
    out = []
    for n in nelec:
        link = fci.cistring.gen_linkstr_index(range(ncas), n)
        e = numpy.zeros((ncas, ncas, len(link), len(link)))
        for source, row in enumerate(link):
            for p, q, target, sign in row:
                e[p, q, target, source] += sign
        out.append(e)
    return out[0], out[1]


def explicit_rdms(bra, ket, ncas, nelec) -> list[numpy.ndarray]:
    """<bra|E_pq|ket> ... <bra|E_pq E_rs E_tu E_vw|ket>, each operator
    applied to the vectors explicitly."""
    ea, eb = excitation_operators(ncas, nelec)

    def apply(x):  # E_pq x for every p, q, its indices after x's own
        return numpy.einsum("pqij,...jb->...pqib", ea, x) + numpy.einsum(
            "pqij,...aj->...pqai", eb, x
        )

    k1 = apply(ket)  # E_tu |ket> at [t, u]
    k2 = apply(k1).transpose(2, 3, 0, 1, 4, 5)  # E_tu E_vw |ket> at [t, u, v, w]
    b1 = apply(bra)  # E_qp |bra> at [q, p]: <bra|E_pq = (E_qp |bra>)^T
    b2 = apply(b1).transpose(2, 3, 0, 1, 4, 5)  # E_sr E_qp |bra> at [s, r, q, p]
    dm1 = numpy.einsum("ab,pqab->pq", bra, k1)
    dm2 = numpy.einsum("qpab,rsab->pqrs", b1, k1)
    dm3 = numpy.einsum("srqpab,tuab->pqrstu", b2, k1)
    dm4 = numpy.einsum("srqpab,tuvwab->pqrstuvw", b2, k2)
    return [dm1, dm2, dm3, dm4]


def transition_rdms(state: State) -> tuple[dict, float, float]:
    """Per ordered pair (I, J): dm1, dm2, dm3 (bra I), f3ca and f3ac. With
    the largest misses of the RDMs against the explicit operator products
    and make_dm123's against make_dm1234's, and of the einsum f3 against
    PySCF's `_contract4pdm` at I = J."""
    ncas, nelec = state.casci.ncas, state.casci.nelecas
    h2e = state.blocks["h2e"]
    aaaa = numpy.ascontiguousarray(h2e.transpose(0, 2, 1, 3))
    link = tuple(fci.cistring.gen_linkstr_index(range(ncas), n) for n in nelec)
    out, rdm_miss, f3_miss = {}, 0.0, 0.0
    n = len(state.ci)
    for i, j in itertools.product(range(n), repeat=2):
        bra = numpy.ascontiguousarray(state.ci[i])
        ket = numpy.ascontiguousarray(state.ci[j])
        # make_dm123's dm1 is <I|E_qp|J> at [p, q] (trans_rdm1's
        # convention), while its dm2 and dm3 are <I|E_pq E_rs ..|J>; dm1 is
        # taken in dm2's convention, which the norm einsums read.
        dm1t, dm2, dm3 = fci.rdm.make_dm123("FCI3pdm_kern_sf", bra, ket, ncas, nelec)
        dm1 = dm1t.T
        four = fci.rdm.make_dm1234("FCI4pdm_kern_sf", bra, ket, ncas, nelec)
        for got, want in zip((dm1t, dm2, dm3), four[:3], strict=True):
            rdm_miss = max(rdm_miss, numpy.abs(got - want).max())
        dm4 = four[3]
        explicit = explicit_rdms(bra, ket, ncas, nelec)
        for got, want in zip((dm1, dm2, dm3, dm4), explicit, strict=True):
            rdm_miss = max(rdm_miss, numpy.abs(got - want).max())
        f3ca = numpy.einsum(F3CA, h2e, dm4, optimize=True)
        f3ac = numpy.einsum(F3AC, h2e, dm4, optimize=True)
        if i == j:
            for got, kern in (
                (f3ca, "NEVPTkern_cedf_aedf"),
                (f3ac, "NEVPTkern_aedf_ecdf"),
            ):
                want = nevpt2._contract4pdm(kern, aaaa, ket, ncas, nelec, link)
                f3_miss = max(f3_miss, numpy.abs(got - want).max())
        out[i, j] = {"dm1": dm1, "dm2": dm2, "dm3": dm3, "f3ca": f3ca, "f3ac": f3ac}
    assert rdm_miss < RDM_TOL, f"{state.name}: transition RDMs off by {rdm_miss}"
    assert f3_miss < F3_TOL, f"{state.name}: f3ca/f3ac off _contract4pdm by {f3_miss}"
    return out, float(rdm_miss), float(f3_miss)


# ------------------------------------------------------------- SC-QD-NEVPT2


def hdm1(dm1, s):
    """make_hdm1, its constant times the overlap s."""
    return 2.0 * s * numpy.eye(dm1.shape[0]) - dm1.T


def hdm2(dm1, dm2, s):
    """make_hdm2, its delta-delta terms times the overlap s."""
    delta = numpy.eye(dm2.shape[0])
    d2 = numpy.einsum("ikjl->ijkl", dm2) - numpy.einsum("jk,il->ijkl", delta, dm1)
    return (
        numpy.einsum("klij->ijkl", d2)
        + numpy.einsum("il,kj->ijkl", delta, dm1)
        + numpy.einsum("jk,li->ijkl", delta, dm1)
        - 2.0 * numpy.einsum("ik,lj->ijkl", delta, dm1)
        - 2.0 * numpy.einsum("jl,ki->ijkl", delta, dm1)
        + s * (-2.0 * numpy.einsum("il,jk->ijkl", delta, delta))
        + s * (4.0 * numpy.einsum("ik,jl->ijkl", delta, delta))
    )


def triu_pairs(x: numpy.ndarray, axes: tuple[int, int]) -> numpy.ndarray:
    """PySCF's Sijr / Srsi symmetrization over a pair of axes, x + x^T with
    the diagonal halved, kept on the upper triangle, flattened."""
    perm = list(range(3))
    perm[axes[0]], perm[axes[1]] = perm[axes[1]], perm[axes[0]]
    x = x + x.transpose(perm)
    n = x.shape[axes[0]]
    diag = numpy.diag_indices(n)
    triu = numpy.triu_indices(n)
    if axes == (1, 2):
        x[:, diag[0], diag[1]] *= 0.5
        return x[:, triu[0], triu[1]].ravel()
    x[diag] *= 0.5
    return x[triu].ravel()


def class_norms(blk: dict, d: dict, s: float) -> dict[str, numpy.ndarray]:
    """Each class's per-perturber <bra|V P_t V|ket> over the RDMs d of
    (bra, ket) and their overlap s: PySCF's norm einsums, eris branch, the
    zero-body terms times s. At bra = ket these are PySCF's norms."""
    dm1, dm2, dm3 = d["dm1"], d["dm2"], d["dm3"]
    delta = numpy.eye(dm1.shape[0])
    out = {}

    v, hv = blk["_h2e_v_Sr"], blk["h1e_v_Sr"]
    out["Sr"] = (
        numpy.einsum("ipqr,rpqbac,iabc->i", v, dm3, v)
        + numpy.einsum("ipqr,rpqa,ia->i", v, dm2, hv) * 2.0
        + numpy.einsum("ip,pa,ia->i", hv, dm1, hv)
    )

    v, hv = blk["_h2e_v_Si"], blk["h1e_v_Si"]
    dm3_h = numpy.einsum("abef,cd->abcdef", dm2, delta) * 2 - dm3.transpose(
        0, 1, 3, 2, 4, 5
    )
    dm2_h = numpy.einsum("ab,cd->abcd", dm1, delta) * 2 - dm2.transpose(0, 1, 3, 2)
    dm1_h = hdm1(dm1, s)
    out["Si"] = (
        numpy.einsum("qpir,rpqbac,baic->i", v, dm3_h, v)
        + numpy.einsum("qpir,rpqa,ai->i", v, dm2_h, hv) * 2.0
        + numpy.einsum("pi,pa,ai->i", hv, dm1_h, hv)
    )

    g = blk["_cvcv"]  # g[i, a, j, b] = (ia|jb)
    out["Sijrs"] = s * (g * (2.0 * g - g.transpose(0, 3, 2, 1))).ravel()

    v = blk["_h2e_v_Sijr"]
    h1 = hdm1(dm1, s)
    norm = 2.0 * numpy.einsum("rpji,raji,pa->rji", v, v, h1) - numpy.einsum(
        "rpji,raij,pa->rji", v, v, h1
    )
    out["Sijr"] = triu_pairs(norm, axes=(1, 2))

    v = blk["_h2e_v_Srsi"]
    norm = 2.0 * numpy.einsum("rsip,rsia,pa->rsi", v, v, dm1) - numpy.einsum(
        "rsip,sria,pa->rsi", v, v, dm1
    )
    out["Srsi"] = triu_pairs(norm, axes=(0, 1))

    v = blk["_h2e_v_Srs"]
    rm2 = numpy.einsum("iljk->ijkl", dm2) - numpy.einsum("ik,jl->ijkl", dm1, delta)
    out["Srs"] = 0.5 * numpy.einsum("rsqp,rsba,pqba->rs", v, v, rm2).ravel()

    v = blk["_h2e_v_Sij"]
    out["Sij"] = (
        0.5 * numpy.einsum("qpij,baij,pqab->ij", v, v, hdm2(dm1, dm2, s)).ravel()
    )

    v1, v2, hv = blk["_h2e_v1_Sir"], blk["_h2e_v2_Sir"], blk["h1e_v_Sir"]
    out["Sir"] = (
        numpy.einsum("rpiq,raib,qpab->ir", v1, v1, dm2) * 2.0
        - numpy.einsum("rpiq,rabi,qpab->ir", v1, v2, dm2)
        - numpy.einsum("rpqi,raib,qpab->ir", v2, v1, dm2)
        + numpy.einsum("raqi,rabi,qb->ir", v2, v2, dm1) * 2.0
        - numpy.einsum("rpqi,rabi,qbap->ir", v2, v2, dm2)
        + numpy.einsum("rpqi,raai,qp->ir", v2, v2, dm1)
        + numpy.einsum("rpiq,ri,qp->ir", v1, hv, dm1) * 4.0
        - numpy.einsum("rpqi,ri,qp->ir", v2, hv, dm1) * 2.0
        + s * numpy.einsum("ri,ri->ir", hv, hv) * 2.0
    ).ravel()
    return out


def rdm_dict(d: dict) -> dict:
    """The dms dict PySCF's make_* intermediates read."""
    return {
        "1": d["dm1"],
        "2": d["dm2"],
        "3": d["dm3"],
        "4": None,
        "f3ca": d["f3ca"],
        "f3ac": d["f3ac"],
    }


def class_hams(blk: dict, d: dict) -> dict[str, tuple]:
    """Each class's per-perturber Dyall part H_t (PySCF's `h` / `ener`) and
    gap Delta_t, over one state's own RDMs d: PySCF's arithmetic, eris
    branch."""
    h1e, h2e = blk["h1e"], blk["h2e"]
    dm1, dm2, dm3 = d["dm1"], d["dm2"], d["dm3"]
    ncas = dm1.shape[0]
    e_core, e_virt = blk["e_core"], blk["e_virt"]
    dms = rdm_dict(d)
    out = {}

    v, hv = blk["_h2e_v_Sr"], blk["h1e_v_Sr"]
    a16 = nevpt2.make_a16(h1e, h2e, dms, None, ncas, None)
    a17 = nevpt2.make_a17(h1e, h2e, dm2, dm3)
    a19 = nevpt2.make_a19(h1e, h2e, dm1, dm2)
    h = (
        numpy.einsum("ipqr,pqrabc,iabc->i", v, a16, v)
        + numpy.einsum("ipqr,pqra,ia->i", v, a17, hv) * 2.0
        + numpy.einsum("ip,pa,ia->i", hv, a19, hv)
    )
    out["Sr"] = (h, e_virt)

    v, hv = blk["_h2e_v_Si"], blk["h1e_v_Si"]
    a22 = nevpt2.make_a22(h1e, h2e, dms, None, ncas, None)
    a23 = nevpt2.make_a23(h1e, h2e, dm1, dm2, dm3)
    a25 = nevpt2.make_a25(h1e, h2e, dm1, dm2)
    h = (
        numpy.einsum("qpir,pqrabc,baic->i", v, a22, v)
        + numpy.einsum("qpir,pqra,ai->i", v, a23, hv) * 2.0
        + numpy.einsum("pi,pa,ai->i", hv, a25, hv)
    )
    out["Si"] = (h, -e_core)

    nc, nv = len(e_core), len(e_virt)
    gap = (
        -e_core[:, None, None, None]
        + e_virt[None, :, None, None]
        - e_core[None, None, :, None]
        + e_virt[None, None, None, :]
    )
    out["Sijrs"] = (numpy.zeros(nc * nv * nc * nv), gap.ravel())

    v = blk["_h2e_v_Sijr"]
    h1 = nevpt2.make_hdm1(dm1)
    a3 = nevpt2.make_a3(h1e, h2e, dm1, dm2, h1)
    h = 2.0 * numpy.einsum("rpji,raji,pa->rji", v, v, a3) - numpy.einsum(
        "rpji,raij,pa->rji", v, v, a3
    )
    gap = e_virt[:, None, None] - e_core[None, :, None] - e_core[None, None, :]
    triu = numpy.triu_indices(nc)
    out["Sijr"] = (triu_pairs(h, axes=(1, 2)), gap[:, triu[0], triu[1]].ravel())

    v = blk["_h2e_v_Srsi"]
    k27 = nevpt2.make_k27(h1e, h2e, dm1, dm2)
    h = 2.0 * numpy.einsum("rsip,rsia,pa->rsi", v, v, k27) - numpy.einsum(
        "rsip,sria,pa->rsi", v, v, k27
    )
    gap = e_virt[:, None, None] + e_virt[None, :, None] - e_core[None, None, :]
    triu = numpy.triu_indices(nv)
    out["Srsi"] = (triu_pairs(h, axes=(0, 1)), gap[triu].ravel())

    v = blk["_h2e_v_Srs"]
    _, a7 = nevpt2.make_a7(h1e, h2e, dm1, dm2, dm3)
    h = 0.5 * numpy.einsum("rsqp,rsba,pqab->rs", v, v, a7)
    out["Srs"] = (h.ravel(), (e_virt[:, None] + e_virt[None, :]).ravel())

    v = blk["_h2e_v_Sij"]
    h1 = nevpt2.make_hdm1(dm1)
    h2 = nevpt2.make_hdm2(dm1, dm2)
    h3 = nevpt2.make_hdm3(dm1, dm2, dm3, h1, h2)
    a9 = nevpt2.make_a9(h1e, h2e, h1, h2, h3)
    h = 0.5 * numpy.einsum("qpij,baij,pqab->ij", v, v, a9)
    out["Sij"] = (h.ravel(), -(e_core[:, None] + e_core[None, :]).ravel())

    v1, v2 = blk["_h2e_v1_Sir"], blk["_h2e_v2_Sir"]
    a12 = nevpt2.make_a12(h1e, h2e, dm1, dm2, dm3)
    a13 = nevpt2.make_a13(h1e, h2e, dm1, dm2, dm3)
    h = (
        numpy.einsum("rpiq,raib,pqab->ir", v1, v1, a12) * 2.0
        - numpy.einsum("rpiq,rabi,pqab->ir", v1, v2, a12)
        - numpy.einsum("rpqi,raib,pqab->ir", v2, v1, a12)
        + numpy.einsum("rpqi,rabi,pqab->ir", v2, v2, a13)
    )
    out["Sir"] = (h.ravel(), (e_virt[None, :] - e_core[:, None]).ravel())
    return out


def coupling(t: numpy.ndarray, n: numpy.ndarray, h, gap, guarded: bool) -> float:
    """-sum_t T_t / (Delta_t + H_t / N_t) over the ket's perturbers whose
    norm passes `_norm_to_energy`'s guard (Sijrs has none, and no H)."""
    if not guarded:
        return float(-(t / gap).sum())
    idx = numpy.abs(n) > nevpt2.NUMERICAL_ZERO
    return float(-(t[idx] / (gap[idx] + h[idx] / n[idx])).sum())


def spectrum(heff2: numpy.ndarray, energies: numpy.ndarray) -> dict:
    """H_eff = diag(E) + heff2 (row bra, column ket), its symmetrization and
    that's eigenvalues and eigenvectors, each column signed so its largest
    component is positive."""
    heff = numpy.diag(energies) + heff2
    heff_sym = 0.5 * (heff + heff.T)
    values, vectors = numpy.linalg.eigh(heff_sym)
    for col in range(len(energies)):
        if vectors[numpy.argmax(numpy.abs(vectors[:, col])), col] < 0:
            vectors[:, col] *= -1
    return {
        "heff2": heff2,
        "heff": heff,
        "heff_sym": heff_sym,
        "eigenvalues": values,
        "eigenvectors": vectors,
    }


def sc_qd(state: State, rdms: dict) -> tuple[dict, numpy.ndarray]:
    """SC-QD-NEVPT2: per class the transition norms and the couplings, and
    H_eff and its spectrum; with the largest per-perturber asymmetry of each
    class's norm einsums between (I, J) and (J, I)."""
    n = len(state.ci)
    t_norms = numpy.zeros((n, n, NCLASS))
    couplings = numpy.zeros((n, n, NCLASS))
    diag_norms = numpy.zeros((n, NCLASS))
    own_terms = {}
    for j in range(n):
        own = class_norms(state.blocks, rdms[j, j], 1.0)
        own_terms[j] = (own, class_hams(state.blocks, rdms[j, j]))
        for k, key in enumerate(CLASSES):
            diag_norms[j, k] = own[key].sum()
    asymmetry = numpy.zeros(NCLASS)
    for i, j in itertools.product(range(n), repeat=2):
        s = 1.0 if i == j else 0.0
        forward = class_norms(state.blocks, rdms[i, j], s)
        backward = class_norms(state.blocks, rdms[j, i], s)
        own, hams = own_terms[j]
        for k, key in enumerate(CLASSES):
            # Sr's, Si's and Sir's one-electron cross terms (PySCF's "* 2.0"
            # and "* 4.0 ... * 2.0") are two Hermitian-conjugate terms
            # folded into one, which holds only at I = J: per perturber,
            # <I|V P_t V|J> is the mean of the einsums over (I, J) and
            # (J, I). The other classes' einsums are symmetric already.
            asymmetry[k] = max(
                asymmetry[k], numpy.abs(forward[key] - backward[key]).max()
            )
            norms = 0.5 * (forward[key] + backward[key])
            h, gap = hams[key]
            t_norms[i, j, k] = norms.sum()
            couplings[i, j, k] = coupling(norms, own[key], h, gap, key != "Sijrs")
    return {
        "t_norms": t_norms,
        "couplings": couplings,
        "class_norms": diag_norms,
        "class_energies": couplings[range(n), range(n)],
        **spectrum(couplings.sum(axis=2), state.energies),
    }, asymmetry


def pyscf_diagonal(state: State) -> tuple[numpy.ndarray, numpy.ndarray]:
    """PySCF's own SC-NEVPT2 per root on the SA-canonical orbitals
    (`nevpt2_reference.nevpt`: canonicalized, its DF branch): (norms,
    energies), each (n, 8)."""
    n = len(state.ci)
    norms = numpy.zeros((n, NCLASS))
    energies = numpy.zeros((n, NCLASS))
    for root in range(n):
        _, classes = nevpt(
            state.casci, state.ci, root, (state.mo, state.ci[root], state.mo_energy)
        )
        for k, key in enumerate(CLASSES):
            norms[root, k], energies[root, k] = classes[key]
    state.casci.ci = list(state.ci)
    return norms, energies


# ------------------------------------------------------------- PC-QD-NEVPT2


def pc_metrics(blk: dict, d: dict, s: float) -> dict:
    """Each class's metric S and one-body metric S1 over the RDMs d of one
    pair and their overlap s, as `nevpt2::pc_class_energies` lays them out
    (row-major d x d and d x n1, S1 None where the class has none): at
    bra = ket, state J's own. Sijrs has no active index (PC = SC)."""
    dm1, dm2, dm3 = d["dm1"], d["dm2"], d["dm3"]
    n = dm1.shape[0]
    delta = numpy.eye(n)
    out = {}
    out["Sr"] = (
        numpy.einsum("rpqbac->pqrabc", dm3).reshape(n**3, n**3),
        numpy.einsum("rpqa->pqra", dm2).reshape(n**3, n),
    )
    dm3_h = 2.0 * numpy.einsum("abef,cd->abcdef", dm2, delta) - dm3.transpose(
        0, 1, 3, 2, 4, 5
    )
    dm2_h = 2.0 * numpy.einsum("ab,cd->abcd", dm1, delta) - dm2.transpose(0, 1, 3, 2)
    out["Si"] = (
        numpy.einsum("rpqbac->pqrabc", dm3_h).reshape(n**3, n**3),
        numpy.einsum("rpqa->pqra", dm2_h).reshape(n**3, n),
    )
    out["Sijr"] = (hdm1(dm1, s), None)
    out["Srsi"] = (dm1.copy(), None)
    rm2 = numpy.einsum("iljk->ijkl", dm2) - numpy.einsum("ik,jl->ijkl", dm1, delta)
    out["Srs"] = (numpy.einsum("pqba->pqab", rm2).reshape(n * n, n * n), None)
    out["Sij"] = (hdm2(dm1, dm2, s).reshape(n * n, n * n), None)
    # Sir: the two spin couplings as blocks x, y, held (x, p, q, y, a, b).
    s22 = (
        2.0 * numpy.einsum("pa,qb->pqab", delta, dm1)
        - numpy.einsum("qbap->pqab", dm2)
        + numpy.einsum("ab,qp->pqab", delta, dm1)
    )
    blocks = numpy.zeros((2, n, n, 2, n, n))
    s11 = numpy.einsum("qpab->pqab", dm2)
    blocks[0, :, :, 0] = 2.0 * s11
    blocks[0, :, :, 1] = -s11
    blocks[1, :, :, 0] = -s11
    blocks[1, :, :, 1] = s22
    s1 = numpy.stack([2.0 * dm1.T, -dm1.T]).reshape(2 * n * n, 1)
    out["Sir"] = (blocks.reshape(2 * n * n, 2 * n * n), s1)
    return out


def pc_dyall(blk: dict, d: dict) -> dict[str, numpy.ndarray]:
    """Each class's Dyall matrix K over one state's own RDMs d, in
    `pc_metrics`' layout: PySCF's make_* intermediates, as `class_hams`
    reads them."""
    h1e, h2e = blk["h1e"], blk["h2e"]
    dm1, dm2, dm3 = d["dm1"], d["dm2"], d["dm3"]
    n = dm1.shape[0]
    dms = rdm_dict(d)
    out = {}
    out["Sr"] = nevpt2.make_a16(h1e, h2e, dms, None, n, None).reshape(n**3, n**3)
    out["Si"] = nevpt2.make_a22(h1e, h2e, dms, None, n, None).reshape(n**3, n**3)
    h1 = nevpt2.make_hdm1(dm1)
    out["Sijr"] = nevpt2.make_a3(h1e, h2e, dm1, dm2, h1)
    out["Srsi"] = nevpt2.make_k27(h1e, h2e, dm1, dm2)
    out["Srs"] = nevpt2.make_a7(h1e, h2e, dm1, dm2, dm3)[1].reshape(n * n, n * n)
    h2 = nevpt2.make_hdm2(dm1, dm2)
    h3 = nevpt2.make_hdm3(dm1, dm2, dm3, h1, h2)
    out["Sij"] = nevpt2.make_a9(h1e, h2e, h1, h2, h3).reshape(n * n, n * n)
    a12 = nevpt2.make_a12(h1e, h2e, dm1, dm2, dm3)
    a13 = nevpt2.make_a13(h1e, h2e, dm1, dm2, dm3)
    blocks = numpy.zeros((2, n, n, 2, n, n))
    blocks[0, :, :, 0] = 2.0 * a12
    blocks[0, :, :, 1] = -a12
    blocks[1, :, :, 0] = -a12
    blocks[1, :, :, 1] = a13
    out["Sir"] = blocks.reshape(2 * n * n, 2 * n * n)
    return out


def pc_tuples(blk: dict) -> dict:
    """Each class's slab rows: per external tuple t (PySCF's ordered walk)
    the two-electron row x_t, the one-electron row h1_t (or None), the gap
    Delta_t, and how y pairs: a factor, or the exchange partner of each t
    (Sijr, Srsi: 2 direct - exchange over ordered pairs)."""
    e_core, e_virt = blk["e_core"], blk["e_virt"]
    nc, nv = len(e_core), len(e_virt)
    n = blk["h1e"].shape[0]
    out = {}
    v, hv = blk["_h2e_v_Sr"], blk["h1e_v_Sr"]
    out["Sr"] = (v.reshape(nv, n**3), hv, e_virt.copy(), 1.0)
    v, hv = blk["_h2e_v_Si"], blk["h1e_v_Si"]
    out["Si"] = (
        numpy.einsum("qpir->ipqr", v).reshape(nc, n**3),
        hv.T,
        -e_core,
        1.0,
    )
    v = blk["_h2e_v_Sijr"]  # [r, p, j, i]
    x = numpy.einsum("rpji->rjip", v).reshape(nv * nc * nc, n)
    gap = e_virt[:, None, None] - e_core[None, :, None] - e_core[None, None, :]
    partner = numpy.arange(nv * nc * nc).reshape(nv, nc, nc).transpose(0, 2, 1)
    out["Sijr"] = (x, None, gap.ravel(), partner.ravel())
    v = blk["_h2e_v_Srsi"]  # [r, s, i, p]
    x = v.reshape(nv * nv * nc, n)
    gap = e_virt[:, None, None] + e_virt[None, :, None] - e_core[None, None, :]
    partner = numpy.arange(nv * nv * nc).reshape(nv, nv, nc).transpose(1, 0, 2)
    out["Srsi"] = (x, None, gap.ravel(), partner.ravel())
    v = blk["_h2e_v_Srs"]  # [r, s, q, p]
    x = numpy.einsum("rsqp->rspq", v).reshape(nv * nv, n * n)
    out["Srs"] = (x, None, (e_virt[:, None] + e_virt[None, :]).ravel(), 0.5)
    v = blk["_h2e_v_Sij"]  # [q, p, i, j]
    x = numpy.einsum("qpij->ijpq", v).reshape(nc * nc, n * n)
    out["Sij"] = (x, None, -(e_core[:, None] + e_core[None, :]).ravel(), 0.5)
    v1, v2, hv = blk["_h2e_v1_Sir"], blk["_h2e_v2_Sir"], blk["h1e_v_Sir"]
    x1 = numpy.einsum("rpiq->ripq", v1).reshape(nv * nc, n * n)
    x2 = numpy.einsum("rpqi->ripq", v2).reshape(nv * nc, n * n)
    out["Sir"] = (
        numpy.hstack([x1, x2]),
        hv.reshape(nv * nc, 1),
        (e_virt[:, None] - e_core[None, :]).ravel(),
        1.0,
    )
    return out


def pc_solve(s: numpy.ndarray, k: numpy.ndarray) -> dict | None:
    """`solve_class`: S and K symmetrized, S's modes at or below pc_cut(d)
    of its largest dropped, K' = X^T K X over X = V_kept s_kept^-1/2,
    K' = W lambda W^T, U = X W. Returns lambda, U, the symmetrized S, the
    dropped count and the smallest kept over the largest dropped (recorded,
    not gated); None when S has no positive eigenvalue."""
    s = 0.5 * (s + s.T)
    k = 0.5 * (k + k.T)
    sigma, v = numpy.linalg.eigh(s)
    s_max = sigma[-1]
    if not s_max > 0.0:
        return None
    nd = 0
    while nd < len(sigma) and sigma[nd] <= pc_cut(len(sigma)) * s_max:
        nd += 1
    largest_dropped = numpy.abs(sigma[:nd]).max(initial=0.0) / s_max
    smallest_kept = sigma[nd] / s_max
    gap = smallest_kept / largest_dropped if largest_dropped > 0.0 else numpy.inf
    x = v[:, nd:] / numpy.sqrt(sigma[nd:])
    lam, w = numpy.linalg.eigh(x.T @ k @ x)
    return {"lambda": lam, "u": x @ w, "s": s, "dropped": nd, "gap": float(gap)}


def pc_y(x, h1, s, s1, u) -> numpy.ndarray:
    """y_t = U^T b_t, b_t = S x_t + S1 h1_t, for every tuple t: (nt, m)."""
    y = x @ (s.T @ u)
    if s1 is not None:
        y += h1 @ (s1.T @ u)
    return y


def pc_pair(y_bra, y_ket, lam, gap, pairing) -> float:
    """-sum_t y_bra,t^T diag(1 / (lambda + Delta_t)) y_ket,t, Sijr's and
    Srsi's exchange (2 direct - exchange) as a bilinear form."""
    den = lam[None, :] + gap[:, None]
    if isinstance(pairing, float):
        value = pairing * (y_bra * y_ket / den).sum()
    else:
        value = ((2.0 * y_bra * y_ket - y_bra * y_ket[pairing]) / den).sum()
    return float(-value)


def pc_intruder(y_ket, lam, gap, d: int) -> str | None:
    """`pc_intruder_check` over one ket's modes: why it is refused, or None.
    A denominator lambda_k + Delta_t at or below PC_NOISE eps sqrt(d) of the
    class's largest |lambda + Delta| is round-off; a mode whose first-order
    amplitude |y_tk / (lambda_k + Delta_t)| exceeds 1 is an intruder. No
    sign is checked: an excited root's perturber may lie below it."""
    den = lam[None, :] + gap[:, None]
    if den.size == 0:
        return None
    floor = (
        PC_NOISE
        * float(numpy.finfo(float).eps)
        * float(numpy.sqrt(d))
        * float(numpy.abs(den).max())
    )
    nearest = float(numpy.abs(den).min())
    if not nearest > floor:
        return f"denominator {nearest:.3e} at round-off"
    with numpy.errstate(divide="ignore", invalid="ignore"):
        t = numpy.abs(y_ket / den)
    if not float(t.max()) <= 1.0:
        return f"intruder, amplitude {float(t.max()):.3e}"
    return None


def pc_qd(state: State, rdms: dict, sc: dict) -> tuple[dict, dict]:
    """PC-QD-NEVPT2: per class and ket J, S_J, K_J and S1_J from J's own
    RDMs, solved once (`pc_solve`); per bra I the transition b_{I<-J,t}
    from the RDMs of the pair (J, I), so <I|V|Psi_J^(1)>_k = -sum_t
    b_{I<-J,t}^T (K_J + Delta_t S_J)^+ b_{J,t}. Sijrs is SC's. Returns the
    arrays, each class's smallest kept-over-dropped ratio and the
    refusals."""
    n = len(state.ci)
    tuples = pc_tuples(state.blocks)
    couplings = numpy.zeros((n, n, NCLASS))
    dropped = numpy.zeros((n, NCLASS))
    gaps = numpy.full(NCLASS, numpy.inf)
    refusals = []
    metrics = {
        (i, j): pc_metrics(state.blocks, rdms[i, j], 1.0 if i == j else 0.0)
        for i, j in itertools.product(range(n), repeat=2)
    }
    sijrs = CLASSES_INDEX["Sijrs"]
    couplings[:, :, sijrs] = sc["couplings"][:, :, sijrs]
    for j in range(n):
        own = metrics[j, j]
        dyall = pc_dyall(state.blocks, rdms[j, j])
        for key in tuples:
            k = CLASSES_INDEX[key]
            x, h1, gap, pairing = tuples[key]
            s, s1 = own[key]
            solve = pc_solve(s, dyall[key])
            if solve is None:
                refusals.append(
                    {"root": j, "class": key, "reason": "no positive eigenvalue"}
                )
                continue
            dropped[j, k] = solve["dropped"]
            gaps[k] = min(gaps[k], solve["gap"])
            lam, u = solve["lambda"], solve["u"]
            y_ket = pc_y(x, h1, solve["s"], s1, u)
            reason = pc_intruder(y_ket, lam, gap, s.shape[0])
            if reason is not None:
                refusals.append({"root": j, "class": key, "reason": reason})
            for i in range(n):
                sb, s1b = metrics[j, i][key]
                y_bra = pc_y(x, h1, sb, s1b, u)
                couplings[i, j, k] = pc_pair(y_bra, y_ket, lam, gap, pairing)
    answers = spectrum(couplings.sum(axis=2), state.energies)
    return {
        "pc_couplings": couplings,
        "pc_class_energies": couplings[range(n), range(n)],
        "pc_dropped": dropped,
        **{f"pc_{key}": value for key, value in answers.items()},
    }, {"gaps": gaps, "refusals": refusals}


def block2_diagonal(state: State) -> numpy.ndarray:
    """block2's WickICNEVPT2 per root and class on the SA-canonical orbitals
    and the root's CI vector, over PySCF's fitted integrals for them
    (`nevpt2_reference.block2`): (n, 8)."""
    n = len(state.ci)
    out = numpy.zeros((n, NCLASS))
    eris = df_eris(state.casci, (state.mo, None, state.mo_energy))
    for root in range(n):
        orbitals = (state.mo, state.ci[root], state.mo_energy)
        pc = block2(state.casci, orbitals, eris, "pc")
        out[root] = [pc[key] for key in CLASSES]
    state.casci.ci = list(state.ci)
    return out


# ------------------------------------------------------------- brute force


def full_space(state: State) -> dict:
    """The full determinant space over all orbitals: H from the same h1 and
    the fitted (pq|rs) = sum B B, the Dyall Hamiltonian sum_c e_c n_c +
    sum_r e_r n_r + H_cas (h1eff's active block and (aa|aa)), each root
    embedded, H|J>, H_D H|J> and <J|H_D|J>, and every determinant's
    external occupation key and hole and particle counts."""
    casci, mo = state.casci, state.mo
    ncore, ncas = casci.ncore, casci.ncas
    nocc = ncore + ncas
    nmo = mo.shape[1]
    nelec = casci.mol.nelec
    b = state.blocks["_b"]
    eri = numpy.einsum("Lpq,Lrs->pqrs", b, b)
    h1 = mo.T @ casci.get_hcore() @ mo
    h_full = fci.direct_spin1.absorb_h1e(h1, eri, nmo, nelec, 0.5)

    a = slice(ncore, nocc)
    h1d = numpy.zeros((nmo, nmo))
    h1d[range(ncore), range(ncore)] = state.mo_energy[:ncore]
    h1d[range(nocc, nmo), range(nocc, nmo)] = state.mo_energy[nocc:]
    h1d[a, a] = state.blocks["h1e"]
    erid = numpy.zeros_like(eri)
    erid[a, a, a, a] = eri[a, a, a, a]
    h_dyall = fci.direct_spin1.absorb_h1e(h1d, erid, nmo, nelec, 0.5)

    # The core h1eff the CASCI and NEVPT read must be this H's.
    core = 2.0 * numpy.einsum("ppqr->qr", eri[:ncore, :ncore]) - numpy.einsum(
        "pqpr->qr", eri[:ncore, :, :ncore]
    )
    miss_h1 = numpy.abs((h1 + core)[a, a] - state.blocks["h1e"]).max()
    assert miss_h1 < B_TOL, f"{state.name}: h1eff off the full H by {miss_h1}"

    strings = [fci.cistring.make_strings(range(nmo), n) for n in nelec]
    cas_strings = [fci.cistring.make_strings(range(ncas), n) for n in casci.nelecas]
    core_bits = (1 << ncore) - 1
    embed = [
        fci.cistring.strs2addr(nmo, n, core_bits | (s << ncore))
        for n, s in zip(nelec, cas_strings, strict=True)
    ]
    occ = [((s[:, None] >> numpy.arange(nmo)) & 1) for s in strings]
    ext = list(range(ncore)) + list(range(nocc, nmo))
    digits = 3 ** numpy.arange(len(ext))
    key = (occ[0][:, ext] @ digits)[:, None] + (occ[1][:, ext] @ digits)[None, :]
    holes = 2 * ncore - (occ[0][:, :ncore].sum(1)[:, None] + occ[1][:, :ncore].sum(1))
    parts = occ[0][:, nocc:].sum(1)[:, None] + occ[1][:, nocc:].sum(1)

    na, nb = len(strings[0]), len(strings[1])
    roots, hv, hdv, e0 = [], [], [], []
    for j in range(len(state.ci)):
        full = numpy.zeros((na, nb))
        full[numpy.ix_(embed[0], embed[1])] = state.ci[j]
        x = fci.direct_spin1.contract_2e(h_full, full, nmo, nelec)
        miss = abs(numpy.vdot(full, x) + casci.energy_nuc() - state.energies[j])
        assert miss < CASCI_AGREEMENT, f"{state.name}: <J|H|J> off E_J by {miss}"
        e0.append(
            numpy.vdot(full, fci.direct_spin1.contract_2e(h_dyall, full, nmo, nelec))
        )
        outside = (holes > 2) | (parts > 2)
        assert numpy.abs(x[outside]).max(initial=0.0) < 1e-12, state.name
        roots.append(full)
        hv.append(x)
        hdv.append(fci.direct_spin1.contract_2e(h_dyall, x, nmo, nelec))
    return {
        "nmo": nmo,
        "nelec": nelec,
        "na": na,
        "nb": nb,
        "h_dyall": h_dyall,
        "key": key,
        "holes": holes,
        "parts": parts,
        "roots": roots,
        "hv": hv,
        "hdv": hdv,
        "e0": e0,
    }


# Each class's external (holes, particles).
KINDS = {
    "Sr": (0, 1),
    "Si": (1, 0),
    "Sijrs": (2, 2),
    "Sijr": (2, 1),
    "Srsi": (1, 2),
    "Srs": (0, 2),
    "Sij": (2, 0),
    "Sir": (1, 1),
}


def brute_force(state: State, sc: dict, space: dict) -> float:
    """Every element of every class's T and SC coupling, and of H_eff,
    from the explicit perturbers in the full determinant space: V|J>
    restricted to an external occupation pattern t is H|J> restricted to it
    (H_D keeps every pattern, and |J> is the internal one). The largest
    miss."""
    assert list(KINDS) == CLASSES_LIST
    key, holes, parts = space["key"], space["holes"], space["parts"]
    hv, hdv, e0 = space["hv"], space["hdv"], space["e0"]
    n = len(state.ci)
    worst = 0.0
    total = numpy.zeros((n, n))
    for k, (cls, (nh, npart)) in enumerate(KINDS.items()):
        mask = (holes == nh) & (parts == npart)
        _, inverse = numpy.unique(key[mask], return_inverse=True)
        per = []
        for j in range(n):
            norm = numpy.bincount(inverse, weights=hv[j][mask] ** 2)
            dyall = numpy.bincount(inverse, weights=hv[j][mask] * hdv[j][mask])
            per.append((norm, dyall))
        for i, j in itertools.product(range(n), repeat=2):
            t = numpy.bincount(inverse, weights=hv[i][mask] * hv[j][mask])
            norm, dyall = per[j]
            idx = numpy.abs(norm) > nevpt2.NUMERICAL_ZERO
            gap = dyall[idx] / norm[idx] - e0[j]
            c = float(-(t[idx] / gap).sum())
            total[i, j] += c
            worst = max(
                worst,
                abs(t.sum() - sc["t_norms"][i, j, k]),
                abs(c - sc["couplings"][i, j, k]),
            )
            assert worst < BRUTE_FORCE, (
                f"{state.name} {cls} ({i}, {j}): T {t.sum()!r} vs "
                f"{sc['t_norms'][i, j, k]!r}, coupling {c!r} vs "
                f"{sc['couplings'][i, j, k]!r}"
            )
    worst = max(worst, numpy.abs(total - sc["heff2"]).max())
    assert worst < BRUTE_FORCE, f"{state.name}: H_eff off the brute force by {worst}"
    return float(worst)


def pc_operators(ncore: int, ncas: int, nmo: int) -> dict:
    """Each class's spin-free excitation operators per external tuple t, as
    (outer, inner) pairs of E_pq indices, E_outer E_inner: the PC space of
    tuple t on |J> is their span. The generic tuples (distinct external
    indices) have exactly `pc_metrics`' d operators."""
    core = range(ncore)
    act = range(ncore, ncore + ncas)
    virt = range(ncore + ncas, nmo)
    pairs = list(itertools.product(act, act))
    out = {key: [] for key in CLASSES}
    for x in virt:
        ops = [((x, p), (q, r)) for p in act for q, r in pairs]
        out["Sr"].append(((x,), ops, True))
    for i in core:
        ops = [((p, i), (q, r)) for p in act for q, r in pairs]
        out["Si"].append(((i,), ops, True))
    for i, j in itertools.combinations_with_replacement(core, 2):
        for x, y in itertools.combinations_with_replacement(virt, 2):
            ops = {((x, i), (y, j)), ((x, j), (y, i))}
            out["Sijrs"].append(((i, j, x, y), sorted(ops), False))
        for x in virt:
            ops = {((x, i), (p, j)) for p in act} | {((x, j), (p, i)) for p in act}
            out["Sijr"].append(((i, j, x), sorted(ops), False))
    for x, y in itertools.combinations_with_replacement(virt, 2):
        for i in core:
            ops = {((x, i), (y, p)) for p in act} | {((y, i), (x, p)) for p in act}
            out["Srsi"].append(((x, y, i), sorted(ops), False))
        ops = [((x, p), (y, q)) for p, q in pairs]
        out["Srs"].append(((x, y), ops, x != y))
    for i, j in itertools.combinations_with_replacement(core, 2):
        ops = [((p, i), (q, j)) for p, q in pairs]
        out["Sij"].append(((i, j), ops, i != j))
    for i in core:
        for x in virt:
            ops = [((x, i), (p, q)) for p, q in pairs]
            ops += [((x, p), (q, i)) for p, q in pairs]
            out["Sir"].append(((i, x), ops, True))
    return out


def pc_brute_force(state: State, pc: dict, space: dict) -> tuple[float, int]:
    """Every element of every class's PC coupling, and of PC H_eff, from
    the explicit PC first-order spaces in the full determinant space. Per
    ket J, class and tuple t, the span of the class's spin-free excitations
    E_pq E_rs (`pc_operators`) on |J>, orthonormalized (singular values
    squared at or below pc_cut(d) of the largest dropped, d the operator
    count), with the Dyall Hamiltonian applied explicitly:
    <I|V|Psi_J^(1)>_t = -(Q^T V|I>)^T (Q^T (H_D - <J|H_D|J>) Q)^-1 Q^T V|J>.
    On the generic tuples the span's null dimension must be the metric's
    cut count. The largest miss and the number of tuples solved."""
    casci = state.casci
    ncore, ncas = casci.ncore, casci.ncas
    nmo, nelec = space["nmo"], space["nelec"]
    na, nb = space["na"], space["nb"]
    h_dyall, hv, e0 = space["h_dyall"], space["hv"], space["e0"]
    ea, eb = excitation_operators(nmo, nelec)
    dropped = pc["pc_dropped"]

    def apply(pq, vec):
        p, q = pq
        return ea[p, q] @ vec + vec @ eb[p, q].T

    operators = pc_operators(ncore, ncas, nmo)
    n = len(state.ci)
    total = numpy.zeros((n, n, NCLASS))
    solved = 0
    for j in range(n):
        inner = {}
        for k, key in enumerate(CLASSES):
            for _, ops, generic in operators[key]:
                for _, pq in ops:
                    if pq not in inner:
                        inner[pq] = apply(pq, space["roots"][j])
                phi = numpy.stack(
                    [apply(outer, inner[pq]).ravel() for outer, pq in ops], axis=1
                )
                u, sigma, _ = numpy.linalg.svd(phi, full_matrices=False)
                if sigma[0] == 0.0:
                    continue
                kept = (sigma / sigma[0]) ** 2 > pc_cut(len(sigma))
                if generic:
                    null = len(ops) - int(kept.sum())
                    assert null == dropped[j, k], (
                        f"{state.name} root {j} {key}: brute-force null "
                        f"dimension {null} vs dropped {dropped[j, k]}"
                    )
                q = u[:, kept]
                hq = numpy.stack(
                    [
                        fci.direct_spin1.contract_2e(
                            h_dyall, col.reshape(na, nb), nmo, nelec
                        ).ravel()
                        for col in q.T
                    ],
                    axis=1,
                )
                m = q.T @ hq - e0[j] * numpy.eye(q.shape[1])
                ket = numpy.linalg.solve(m, q.T @ hv[j].ravel())
                for i in range(n):
                    total[i, j, k] -= (q.T @ hv[i].ravel()) @ ket
                solved += 1
    worst = 0.0
    for i, j, k in numpy.ndindex(total.shape):
        miss = abs(total[i, j, k] - pc["pc_couplings"][i, j, k])
        worst = max(worst, miss)
        assert miss < BRUTE_FORCE, (
            f"{state.name} PC {CLASSES_LIST[k]} ({i}, {j}): {total[i, j, k]!r} vs "
            f"{pc['pc_couplings'][i, j, k]!r}"
        )
    worst = max(worst, numpy.abs(total.sum(axis=2) - pc["pc_heff2"]).max())
    assert worst < BRUTE_FORCE, f"{state.name}: PC H_eff off the brute force by {worst}"
    return float(worst), solved


# ------------------------------------------------------------------ output


def write_case(out: pathlib.Path, state: State, rdms: dict, sc: dict, pc: dict) -> int:
    """The case's directory: the shared inputs, the CI vectors, the
    per-pair transition RDMs, the SC and PC answers. The bytes written."""
    out = out / state.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    written = 0
    for key, value in state.blocks.items():
        if not key.startswith("_"):
            written += save(out / f"{key}.npy", value)
    written += save(out / "ci.npy", numpy.stack(state.ci))
    written += save(out / "casci_energies.npy", state.energies)
    written += save(out / "weights.npy", numpy.asarray(state.weights))
    for key, value in (sc | pc).items():
        written += save(out / f"{key}.npy", value)
    for (i, j), d in rdms.items():
        pair = out / f"pair_{i}_{j}"
        pair.mkdir()
        for key in ("dm1", "dm2", "dm3", "f3ca", "f3ac"):
            written += save(pair / f"{key}.npy", d[key])
    over = [p for p in out.rglob("*.npy") if p.stat().st_size > LIMIT]
    assert not over, f"over the {LIMIT}-byte limit: {over}"
    return written


def off_diagonal(heff2: numpy.ndarray, energies: numpy.ndarray) -> tuple:
    """The largest |H_IJ|, I != J, and its largest ratio to |E_I - E_J|."""
    n = len(energies)
    off = numpy.abs(heff2 - numpy.diag(numpy.diag(heff2)))
    gaps = numpy.abs(energies[:, None] - energies[None, :])
    gaps[range(n), range(n)] = numpy.inf
    return float(off.max()), float((off / gaps).max())


def run_case(name: str, out: pathlib.Path) -> dict:
    """One case: its state, every gate, its directory; its record."""
    state = build_state(name)
    rdms, rdm_miss, f3_miss = transition_rdms(state)
    sc, asymmetry = sc_qd(state, rdms)
    norms, energies = pyscf_diagonal(state)
    diag = float(
        max(
            numpy.abs(norms - sc["class_norms"]).max(),
            numpy.abs(energies - sc["class_energies"]).max(),
        )
    )
    assert diag < DIAGONAL, f"{name}: diagonal off PySCF by {diag}"
    pc, info = pc_qd(state, rdms, sc)
    assert not info["refusals"], f"{name}: PC refused: {info['refusals']}"
    b2 = block2_diagonal(state)
    pc_diag = float(numpy.abs(b2 - pc["pc_class_energies"]).max())
    assert pc_diag < PC_DIAGONAL, f"{name}: PC diagonal off block2 by {pc_diag}"
    brute = pc_brute = tuples = None
    full = None
    if (CASES | OPEN_CASES)[name].get("brute_force"):
        space = full_space(state)
        brute = brute_force(state, sc, space)
        pc_brute, tuples = pc_brute_force(state, pc, space)
        full = {
            "ndet": int(space["na"] * space["nb"]),
            "nmo": space["nmo"],
            "nelec": list(space["nelec"]),
        }

    off, ratio = off_diagonal(sc["heff2"], state.energies)
    pc_off, pc_ratio = off_diagonal(pc["pc_heff2"], state.energies)
    gaps = [None if not numpy.isfinite(g) else float(g) for g in info["gaps"]]
    record = {k: v for k, v in state.record.items() if k != "spin_checks"} | {
        "full_space": full,
        "sc": {
            "e_corr": [float(x) for x in sc["class_energies"].sum(axis=1)],
            "heff": sc["heff"].tolist(),
            "eigenvalues": sc["eigenvalues"].tolist(),
            "max_off_diagonal": off,
            "max_off_diagonal_over_gap": ratio,
            "norm_einsum_asymmetry": dict(
                zip(CLASSES, (float(x) for x in asymmetry), strict=True)
            ),
        },
        "pc": {
            "e_corr": [float(x) for x in pc["pc_class_energies"].sum(axis=1)],
            "heff": pc["pc_heff"].tolist(),
            "eigenvalues": pc["pc_eigenvalues"].tolist(),
            "max_off_diagonal": pc_off,
            "max_off_diagonal_over_gap": pc_ratio,
            "dropped": pc["pc_dropped"].astype(int).tolist(),
            "min_kept_over_dropped": dict(zip(CLASSES, gaps, strict=True)),
        },
        "checks": {
            "diagonal_vs_pyscf": diag,
            "pc_diagonal_vs_block2": pc_diag,
            "brute_force": brute,
            "pc_brute_force": pc_brute,
            "pc_brute_force_tuples": tuples,
            "transition_rdms": rdm_miss,
            "f3_vs_contract4pdm": f3_miss,
            "b_blocks": float(state.blocks["_b_miss"]),
            **state.record.get("spin_checks", {}),
        },
    }
    written = write_case(out, state, rdms, sc, pc)
    print(
        f"{name}: {written} bytes; SC-QD {sc['eigenvalues']}, PC-QD "
        f"{pc['pc_eigenvalues']}; max |H_IJ| {off:.2e} (/gap {ratio:.2e}); "
        f"checks {record['checks']}",
        flush=True,
    )
    return record


def tolerances() -> dict:
    return {
        "diagonal_vs_pyscf": DIAGONAL,
        "pc_diagonal_vs_block2": PC_DIAGONAL,
        "brute_force": BRUTE_FORCE,
        "pc_brute_force": BRUTE_FORCE,
        "transition_rdms": RDM_TOL,
        "f3_vs_contract4pdm": F3_TOL,
        "b_blocks": B_TOL,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument("--only", choices=[*CASES, *OPEN_CASES, "open_shell"])
    args = parser.parse_args()
    whole = args.only in (None, "open_shell")
    if not whole and args.out.resolve() == DATA.resolve():
        raise SystemExit("one case alone: pass --out, not the reference")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only is None:
        names = [*CASES, *OPEN_CASES]
    elif args.only == "open_shell":
        names = list(OPEN_CASES)
    else:
        names = [args.only]
    records = {name: run_case(name, args.out) for name in names}
    provenance = {
        "pyscf": pyscf.__version__,
        "block2": version("block2"),
        "numpy": numpy.__version__,
        "command": COMMAND,
    }
    closed = [records[name] for name in CASES if name in records]
    if closed:
        doc = {
            "description": "SC- and PC-QD-NEVPT2 (this tree's, over PySCF's "
            "mrpt.nevpt2 class arithmetic and dfnevpt2's fitted integrals) on "
            "the SA-canonical orbitals of polished density-fitted SA-CASSCFs "
            "over this tree's data/basis and data/aux_basis JSON: per case its "
            "space, weights (and beta where they are dynamic), energies, H_eff "
            "and spectrum, and the generator's measured gate misses; the arrays "
            "are <case>/*.npy, the data README's qd_nevpt2/ section has the "
            "conventions. Hartree; geometries bohr",
            "provenance": provenance,
            "classes": CLASSES_LIST,
            "tolerances": tolerances(),
            "pc_cut": {"tau": PC_TAU, "noise": PC_NOISE},
            "cases": closed,
        }
        (args.out / MANIFEST_FILE).write_text(json.dumps(doc, indent=1) + "\n")
    open_shell = [records[name] for name in OPEN_CASES if name in records]
    if open_shell:
        doc = {
            "description": "Open-shell SC- and PC-QD-NEVPT2, qd_nevpt2.json's "
            "for SA-3s over the lowest roots of the molecule's spin S at "
            "M_S = S (nelecas_alpha_beta) from the DF-ROHF, every case checked "
            "by the brute force; <S^2> against S(S+1) and the spin-summed RDMs "
            "against the M_S = S - 1 component's among the gates. Hartree; "
            "geometries bohr",
            "provenance": provenance
            | {"command": COMMAND + (" --only open_shell" if args.only else "")},
            "classes": CLASSES_LIST,
            "tolerances": tolerances() | {"s2": SPIN, "ms_rdms": MS_RDMS},
            "pc_cut": {"tau": PC_TAU, "noise": PC_NOISE},
            "cases": open_shell,
        }
        (args.out / OPEN_FILE).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
