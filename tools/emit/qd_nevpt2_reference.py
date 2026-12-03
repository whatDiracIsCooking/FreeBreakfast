#!/usr/bin/env python3
"""Write the reference data the QD-NEVPT2 tests read: SC- and PC-QD-NEVPT2.

Neither PySCF (2.14) nor block2 (0.5.4) implements quasi-degenerate NEVPT2,
so this is this tree's own, built over PySCF's `mrpt.nevpt2` class
arithmetic and `dfnevpt2`'s fitted integrals, and checked two ways below.

**The states.** Per case, a density-fitted state-averaged CASSCF over this
tree's data/basis and data/aux_basis files, then a multi-root DFCASCI over
its orbitals, its CI vectors replaced by the dense singlets of the same
Hamiltonian and signed by casscf_nac_reference.py's rule (each vector's
first coefficient within 1e-8 of its largest is positive). The core and
virtual orbitals are canonicalized over the **state-averaged** Fock (the
case's weights; what `CasscfOutput::mo_energies` holds) and shared by every
state; the active orbitals are not rotated, so the CI vectors stand. The
existing cases start, polish and gate exactly as nevpt2_reference.py does
(mc1step, Newton steps to |g| < 1e-10, the energies checked against the
file the case comes from); the three tiny brute-force cases are mc1step DF
SA-CASSCFs, converged but not polished, since nothing they check needs a
stationary point, and two of them are written again polished, for the
pipeline's QD test. The cases and why each is there are at CASES.

**What is computed.** For every ordered pair (I, J) of a case's roots:

- the transition dm1, dm2, dm3 from `fci.rdm.make_dm123('FCI3pdm_kern_sf',
  ci_I, ci_J, ...)`, raw (not reordered): dm1[p, q] = <I|E_pq|J>,
  dm2[p, q, r, s] = <I|E_pq E_rs|J>, dm3 likewise, so I is the bra. dm1 is
  the transpose of make_dm123's own, which at I != J is <I|E_qp|J> at
  [p, q] (trans_rdm1's convention) while its dm2 and dm3 are not;
- the transition f3ca and f3ac: `NEVPTkern_cedf_aedf` /
  `NEVPTkern_aedf_ecdf`'s contractions of the transition 4-RDM
  (`make_dm1234('FCI4pdm_kern_sf', ci_I, ci_J)`) with h2e, as the einsums
  `make_a16` documents them (F3CA, F3AC below; at I = J they are checked
  against PySCF's `_contract4pdm`);
- per class k and per perturber t of it, PySCF's own tuples, the transition
  norm T^t_IJ = <I|V P_t V|J>: the class's norm einsums over the transition
  RDMs, with two changes, both found by the brute force below. Their
  zero-body terms (the 2 delta of hdm1 and dm1_h, the delta delta of hdm2,
  Sir's h1e_v h1e_v and the whole of Sijrs) are <I|J> = delta_IJ times a
  number. And Sr's, Si's and Sir's one-electron cross terms fold two
  Hermitian-conjugate terms into one (PySCF's "* 2.0"), which holds only at
  I = J, so T^t_IJ is the mean of the einsums over (I, J) and over (J, I);
  the other classes' einsums are already symmetric in I and J;
- the coupling <I|V|Psi_J^(1)>_k = -sum_t T^t_IJ / (Delta_t + H^J_t / N^J_t),
  J's own norms N^J_t, Dyall energies H^J_t and orbital-energy gaps Delta_t,
  over the t whose N^J_t passes PySCF's `_norm_to_energy` guard (|N| > 1e-14;
  Sijrs unguarded, as there);
- H_eff[I, J] = E_I delta_IJ + sum_k <I|V|Psi_J^(1)>_k, unsymmetrized (each
  column carries its ket's denominators) and 1/2 (H + H^T), whose eigenvalues
  and eigenvectors are the SC-QD-NEVPT2 energies and states.

**PC-QD-NEVPT2** (#671), over the same states, orbitals and transition
RDMs: per class k and ket J, S_J, K_J and S1_J (metric, Dyall matrix,
one-body metric) from J's own RDMs exactly as `nevpt2::pc_class_energies`
lays them out, solved as its `solve_class` (symmetrized, S cut at
pc_cut(d) of its largest, no gap rule), and

    <I|V|Psi_J^(1)>_k = -sum_t b_{I<-J,t}^T (K_J + Delta_t S_J)^+ b_{J,t}

with b_{J,t} = S_J x_t + S1_J h1_t and b_{I<-J,t} = <J|O_t^dag V|I> = the
same formulas over the RDMs of the pair (J, I), bra J (the brute force
settled it: S may come from either orientation, S1 only from (J, I)).
Sijr's and Srsi's 2 direct - exchange is its bilinear form; nothing is
averaged; Sijrs is SC's. A case where any root's class has a metric with no
positive eigenvalue, or meets a pole (`pc_intruder`: a denominator
lambda + Delta at round-off, or an intruder, a mode whose amplitude
|y / (lambda + Delta)| exceeds 1; no sign test, #874), which the C++ refuses
that state for, is refused whole: no pc_ arrays, its refusals and an ungated
diagnostic (not a test target) in the json. Then PC's H_eff, symmetrized,
and its spectrum.

**Validation**, in this script, every case:

1. Each diagonal element, per class (norm and energy), equals PySCF's
   `mrpt.NEVPT(casci, root=I)` with `canonicalized=True` on the
   SA-canonical orbitals, density-fitted (`dfnevpt2._ERIS`), to DIAGONAL.
2. Every transition RDM, dm1 to dm4, equals <I|E E ...|J> built by applying
   the spin-summed excitation operators to the CI vectors, to RDM_TOL.

And on the brute-force cases (all orbitals, the full determinant space):
the perturbers P_t V|J> are built explicitly as the full-space H|J>
restricted to each external occupation pattern t, their norms, their
overlaps <I|V P_t V|J> and their Dyall energies (H_D applied in the full
space) give every element of every class's T and coupling, and of H_eff,
to BRUTE_FORCE.

And for PC: each root's per-class PC energy equals block2's WickICNEVPT2 on
the SA-canonical orbitals, to PC_DIAGONAL; and on the brute-force cases,
per ket, class and external tuple, the span of the class's spin-free
E_pq E_rs on |J> in the full space, with H_D applied explicitly, gives
every element of every class's PC coupling, and of PC H_eff, to
BRUTE_FORCE. Both run ungated on a refused case, so its formula is
checked too.

Every array is written as a '<f8' Fortran-order .npy (the layout
`cpp-final:src/io/npy` reads),
cpp-final:test/gtest/data/qd_nevpt2/<case>/<array>.npy, and the scalars,
provenance and achieved validation errors to qd_nevpt2.json.
qd_nevpt2/README.md has the layouts and conventions. BLAS and OpenMP run on
one thread, and nothing run-dependent is written, so a rerun is
byte-identical:

    UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools \\
        tools/emit/qd_nevpt2_reference.py --out DIR --source SRC

writes DIR/qd_nevpt2/. Never hand-edited. DIR stands for
cpp-final:test/gtest/data/, where the C++ tree kept it, and SRC for a copy of
it holding the fixtures this reads.

The case setup (`State`), the transition RDMs and the integral blocks are
method-independent: the PC part reads them as the SC part does.

**Frozen core** (#859), with `--frozen-core`: the cases of FROZEN_CASES
built as above (the same polish, SA-canonical orbitals, roots and
transition RDMs), then per frozen_core value (a count, or "auto", PySCF's
`chemcore`) the lowest n_f SA-canonical core orbitals sliced out of
dfnevpt2's integrals and the orbital energies (h1eff still over the whole
core, `frozen_state`), and SC- and PC-QD-NEVPT2 over that state exactly as
above. Validated: each diagonal element, per class, against
nevpt2_reference.py's `frozen_classes` (PySCF's class functions over the
same slices) to DIAGONAL, and the PC diagonal against block2's
WickICNEVPT2 with frozen=n_f to PC_DIAGONAL. No brute force: its cases
have no core worth freezing. Only the answers the pipeline test reads are
written (the classes' diagonal, both H_eff and their spectra), to
qd_nevpt2/qd_nevpt2_frozen_core.json; qd_nevpt2.json and the arrays are
left alone:

    UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools \\
        tools/emit/qd_nevpt2_reference.py --frozen-core --out DIR --source SRC
"""

from __future__ import annotations

import argparse
import os

# Before numpy loads its BLAS: one thread, so every reduction runs in one
# order and the output is reproducible bit for bit.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import copy  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import shutil  # noqa: E402
import types  # noqa: E402

import numpy  # noqa: E402
import pyscf  # noqa: E402
from pyscf import df, fci, gto, lib, mcscf, mrpt, scf  # noqa: E402
from pyscf.mcscf.df import _DFCAS  # noqa: E402
from pyscf.mrpt import dfnevpt2, nevpt2  # noqa: E402

# isort: split
import nevpt2_reference  # noqa: E402

# The sibling tools pin their own thread counts on import; numpy is loaded
# by then, and main() pins PySCF's OpenMP.
from casci_reference import aux_basis  # noqa: E402
from casscf_nac_reference import CASES as NAC_CASES  # noqa: E402
from casscf_nac_reference import (  # noqa: E402
    FORMALDEHYDE_SKEW,
    signed,
)
from casscf_nac_reference import OUT as NAC_OUT  # noqa: E402
from casscf_reference import CASES as CASSCF_CASES  # noqa: E402
from casscf_reference import (  # noqa: E402
    OUT_DF,
    casscf,
    check_aux,
    molecule,
    optimize,
    spin_roots,
)
from nevpt2_reference import (  # noqa: E402
    CLASSES,
    DEGENERATE,
    Recorder,
    block2,
    frozen_classes,
    frozen_count,
    pc_cut,
    polished,
)
from scf_reference import pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path("qd_nevpt2")
COMMAND = (
    "UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools "
    "tools/emit/qd_nevpt2_reference.py"
)

# The polished CASSCF against its source file: each root to ROOT_AGREEMENT
# and the weighted energy to CASSCF_AGREEMENT (hartree), as
# casscf_nac_reference.py holds its own.
CASSCF_AGREEMENT = 1e-9
ROOT_AGREEMENT = 1e-6
# The Davidson CASCI, the dense CI and the CASSCF energies against each
# other (hartree); the dense vectors against the Davidson ones.
CASCI_AGREEMENT = 1e-10
SAME_STATE = 1e-8
# Validation 1: the diagonal, per class norm and energy, against PySCF's.
DIAGONAL = 1e-10
# Validation 2: the brute-force full-space H_eff, every element of every
# class's T and coupling and of H_eff (hartree).
BRUTE_FORCE = 1e-9
# PC validation 1: each root's per-class PC energy against block2's
# WickICNEVPT2 on the same orbitals, CI vector and fitted integrals (hartree).
PC_DIAGONAL = 1e-10
# The transition RDMs against the explicit operator products; the einsum
# f3ca/f3ac against PySCF's `_contract4pdm` at I = J; the fitted B blocks
# against dfnevpt2's integrals.
RDM_TOL = 1e-12
F3_TOL = 1e-12
B_TOL = 1e-12

# check-added-large-files' --maxkb in .pre-commit-config.yaml.
LIMIT = 3072 * 1024

# The transition f3ca and f3ac from the raw 4-RDM (make_dm1234's, before
# reordering), as two of make_a16's comments give them:
#   a16 += einsum('ijka,rpqbjcik->pqrabc', h2e, dm4) == f3ac.transpose(1,2,0,4,3,5)
#   a16 -= einsum('kcij,rpqbajki->pqrabc', h2e, dm4) == f3ca.transpose(1,2,0,4,3,5)
# solved for f3ac and f3ca. h2e is the physicist block, h2e[p,q,r,s] = (pr|qs).
# (Its third, 'kbij,rpqjkiac->pqrabc' == f3ca.transpose(1,4,0,2,5,3), does
# not hold even at I = J: that term rests on a symmetry of a <c|..|c> 4-RDM.)
# The two above are checked against `_contract4pdm` at I = J below.
F3CA = "kcij,rpqbajki->rpqbac"
F3AC = "ijka,rpqbjcik->rpqbac"

# The aux files of the tiny case's orbital basis, which casci_reference's
# AUX_FILES (cc-pVDZ only) does not pair.
TINY_AUX = ("cc-pVDZ-JKFIT", "../aux_basis/cc-pVDZ-JKFIT.json")
TINY_BASES = {"6-31g": "6-31g.json", "sto-3g": "sto-3g.json"}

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

# Two stretched H2 "chromophores" 6 bohr apart, A (1.7 bohr) and B (1.85
# bohr, slightly tilted), a short H2 (1.4 bohr) beside A and another far from
# both, the two short ones the core (bohr). STO-3G, 8 orbitals: a core of
# two, CAS(4,4) over the chromophores' sigma and sigma*, two virtuals, 4900
# determinants in the full space. The lowest singlet excitation is local to
# either chromophore, so roots 1 and 2 are a near-degenerate pair (19 mEh
# apart), and the neighbour on A correlates them differently: their H_eff
# coupling is about a quarter of their gap, and it moves the SC-QD energies
# by 1.7 mEh from the diagonal's.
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

# Eight hydrogens on a ring of 2.0-bohr bonds, every other one turned by
# 0.03 rad, the radii stretched by up to 0.6% and the atoms lifted off the
# plane by up to 0.0045 bohr, so no symmetry (bohr). STO-3G, 8 orbitals: a
# core of one, CAS(6,4), three virtuals, 4900 determinants in the full
# space. Roots 1 and 2 are 22 mEh apart, and roots 0 and 2 are coupled by
# about 0.03 Eh, a quarter of their gap, which moves both their SC- and
# PC-QD energies about 6 mEh off the diagonal's. Every root's every PC metric
# clears the gap rule by 2e7 or more, where h8_sto3g_sa3's root 0 clears it
# only by measuring against round-off (#687), so PC's couplings between
# nearly degenerate roots have a golden with a wide margin.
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

# The cases: two of casscf_df.json's (C2v formaldehyde, equal and unequal
# weights: its two roots are 1A1 and 1A2, so their couplings vanish by
# symmetry, a zero the C++ must reproduce), casscf_nac.json's skewed
# three-root formaldehyde (C1: no coupling vanishes; the roots are 0.11 and
# 0.19 Eh apart), and three brute-force cases, the only ones whose full
# determinant space is small enough: H6, generic, H8, whose roots 1 and 2
# are near-degenerate, so the off-diagonals matter, and the H8 ring, added
# for PC (#671), when H8's was refused (its root 0's Srs and Sij metrics,
# nothing cut, were measured against the cut itself until #687). No existing
# DF SA-CASSCF case has a near-degeneracy.
CASES = [
    {"from": "casscf_df", "case": "h2co_ccpvdz_sa2"},
    {"from": "casscf_df", "case": "h2co_ccpvdz_sa2_weighted"},
    {"from": "casscf_nac", "case": "h2co_skew_ccpvdz_sa3"},
    {
        "from": None,
        "case": {
            "name": "h6_631g_sa2",
            "atoms": HEXAHYDROGEN,
            "basis": "6-31g",
            "cas": (2, 3),
            "weights": [0.5, 0.5],
        },
        "brute_force": True,
    },
    {
        "from": None,
        "case": {
            "name": "h8_sto3g_sa3",
            "atoms": OCTAHYDROGEN,
            "basis": "sto-3g",
            "cas": (4, 4),
            "weights": [1 / 3, 1 / 3, 1 / 3],
        },
        "brute_force": True,
    },
    {
        "from": None,
        "case": {
            "name": "h8_ring_sto3g_sa3",
            "atoms": OCTAHYDROGEN_RING,
            "basis": "sto-3g",
            "cas": (6, 4),
            "weights": [1 / 3, 1 / 3, 1 / 3],
        },
        "brute_force": True,
    },
    # Two cases for the QD-NEVPT2 numerical gradients (#696), polished as
    # the formaldehyde cases are but with no source file to agree with.
    # casscf_nac.json's skewed formaldehyde (C1) with its three roots at
    # weights (0.4, 0.4, 0.2), so equal and unequal pairs meet in one state
    # average; and the one case with more than four active orbitals, where
    # the 3-RDM and 4-RDM-digest contractions' index ranges come apart:
    # OCTAHYDROGEN_RING scaled by 1.2 in cc-pVDZ, CAS(6,6) over the RHF's
    # frontier orbitals, two roots. Skewed formaldehyde at CAS(6,6) and
    # (8,6), two or three roots, has PC refused in every variant (Sr's and
    # Si's metrics meet the cut with gaps 1.3-264, under the gap rule
    # cpp-final:src/nevpt2/energy/README.md had before #853); the stretched ring's
    # smallest PC gap is 8e4.
    {
        "from": None,
        "case": {
            "name": "h2co_skew_ccpvdz_sa3_weighted",
            "atoms": FORMALDEHYDE_SKEW,
            "basis": "cc-pvdz",
            "cas": (4, 3),
            "weights": [0.4, 0.4, 0.2],
        },
        "polish": True,
    },
    {
        "from": None,
        "case": {
            "name": "h8_ring12_ccpvdz_cas66_sa2",
            "atoms": [(s, tuple(1.2 * x for x in c)) for s, c in OCTAHYDROGEN_RING],
            "basis": "cc-pvdz",
            "cas": (6, 6),
            "weights": [0.5, 0.5],
        },
        "polish": True,
    },
    # The two near-degenerate brute-force cases again, polished to |g| <
    # 1e-10 as the formaldehyde cases are (#688), for the pipeline's QD test
    # (cpp-final:test/gtest/pipeline_nevpt2_gpu.cpp), whose bar the unpolished
    # originals (mc1step's |g| < 1e-7, H_eff first order in it) cannot
    # support. Copies, not the originals polished in place: those feed
    # qd_nevpt2_nac_reference.py's brute-force densities, which assert the
    # committed CI vectors exactly, and the ladders measured in the NEVPT2
    # energy, gradient and NAC tests. mc1step from the RHF as the originals,
    # then the Newton polish, so each is the same stationary point.
    {
        "from": None,
        "case": {
            "name": "h8_sto3g_sa3_polished",
            "atoms": OCTAHYDROGEN,
            "basis": "sto-3g",
            "cas": (4, 4),
            "weights": [1 / 3, 1 / 3, 1 / 3],
        },
        "brute_force": True,
        "polish": True,
    },
    {
        "from": None,
        "case": {
            "name": "h8_ring_sto3g_sa3_polished",
            "atoms": OCTAHYDROGEN_RING,
            "basis": "sto-3g",
            "cas": (6, 4),
            "weights": [1 / 3, 1 / 3, 1 / 3],
        },
        "brute_force": True,
        "polish": True,
    },
]

# The frozen-core cases (--frozen-core): CASES' name -> the frozen_core
# values, as the [nevpt2] key spells them. The skew case is C1, so every
# coupling is live; "auto" freezes its C and O 1s, 1 only the O 1s.
FROZEN_CASES = {"h2co_skew_ccpvdz_sa3": ["auto", 1], "h2co_ccpvdz_sa2": ["auto"]}
OUT_FROZEN = OUT / "qd_nevpt2_frozen_core.json"

NCLASS = len(CLASSES)
CLASSES_LIST = list(CLASSES)
CLASSES_INDEX = {key: k for k, key in enumerate(CLASSES)}


@dataclasses.dataclass
class State:
    """One case's shared orbitals and integrals and its roots: everything
    an SC or PC part reads."""

    name: str
    record: dict
    casci: object
    mo: numpy.ndarray
    mo_energy: numpy.ndarray
    ci: list
    energies: numpy.ndarray
    weights: list
    eris: dict
    blocks: dict
    full: dict | None = None


# ---------------------------------------------------------------- the states


def tiny_molecule(case: dict) -> tuple[gto.Mole, dict, dict]:
    """The brute-force case's molecule, its fitting set and provenance."""
    symbols = {symbol for symbol, _ in case["atoms"]}
    mol = gto.M(
        atom=[[symbol, coord] for symbol, coord in case["atoms"]],
        unit="Bohr",
        basis=pyscf_basis(TINY_BASES[case["basis"]], symbols),
        charge=0,
        spin=0,
        cart=False,
        verbose=0,
    )
    name, file = TINY_AUX
    path = (ROOT / "data" / "basis" / file).resolve()
    auxbasis = pyscf_basis(file, symbols)
    provenance = {
        "name": name,
        "file": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "naux": int(df.addons.make_auxmol(mol, auxbasis).nao),
    }
    return mol, auxbasis, provenance


def source_case(entry: dict) -> tuple[dict, dict | None]:
    """The case's definition and the energies its source file records."""
    if entry["from"] is None:
        return entry["case"], None
    if entry["from"] == "casscf_df":
        case = next(c for c in CASSCF_CASES if c["name"] == entry["case"])
        doc = json.loads(OUT_DF.read_text())
        rec = next(c for c in doc["cases"] if c["name"] == entry["case"])
        return case, {"file": OUT_DF, "energies": rec["casscf"]["energies"]}
    case = next(c for c in NAC_CASES if c["name"] == entry["case"])
    doc = json.loads(NAC_OUT.read_text())
    rec = next(c for c in doc["cases"] if c["name"] == entry["case"])
    return case, {"file": NAC_OUT, "energies": rec["energies"]}


def fitted_b(with_df, mo: numpy.ndarray) -> numpy.ndarray:
    """B[L, p, q] over all orbitals, (pq|rs) = sum_L B[L,p,q] B[L,r,s]: the
    fitting object's metric-folded three-index tensor, transformed."""
    cderi = numpy.vstack([lib.unpack_tril(block) for block in with_df.loop()])
    half = numpy.einsum("Lmn,mp->Lpn", cderi, mo, optimize=True)
    return numpy.einsum("Lpn,nq->Lpq", half, mo, optimize=True)


def build_state(entry: dict) -> State:
    """The case's SA-canonical orbitals, roots and fitted integrals."""
    case, source = source_case(entry)
    name = case["name"]
    weights = case["weights"]
    nroots = len(weights)
    nelecas, ncas = case["cas"]
    if entry["from"] is None and case["basis"] in TINY_BASES:
        mol, auxbasis, provenance = tiny_molecule(case)
    else:
        mol = molecule(case)
        auxbasis, provenance = aux_basis(case, mol)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged, f"{name}: RHF did not converge"
    assert "active" not in case and "avas" not in case, name

    if source is None and entry.get("polish"):
        # Polished as below, with no source file to agree with.
        orbitals, casscf_energies = polished(
            name, mf, mf.mo_coeff, ncas, nelecas, weights, auxbasis
        )
        miss, miss_w = 0.0, 0.0
    elif source is not None:
        orbitals, casscf_energies = polished(
            name, mf, mf.mo_coeff, ncas, nelecas, weights, auxbasis
        )
        miss = numpy.abs(numpy.subtract(casscf_energies, source["energies"])).max()
        assert miss < ROOT_AGREEMENT, f"{name}: a root off its source by {miss}"
        weighted = numpy.dot(weights, casscf_energies)
        miss_w = abs(weighted - numpy.dot(weights, source["energies"]))
        assert miss_w < CASSCF_AGREEMENT, f"{name}: off its source by {miss_w}"
    else:
        mc = casscf(mf, ncas, nelecas, weights, auxbasis)
        optimize(mc, mc.kernel, mf.mo_coeff)
        assert mc.converged, f"{name}: mc1step did not converge"
        orbitals = mc.mo_coeff
        casscf_energies, _, _ = spin_roots(mc, orbitals, nroots)
        miss, miss_w = 0.0, 0.0

    casci, energies, following = sa_canonical(
        name, mf, auxbasis, orbitals, casscf_energies, weights, case["cas"]
    )
    mo, mo_energy, vectors = casci.mo_coeff, casci.mo_energy, casci.ci
    ncore = casci.ncore
    nocc = ncore + ncas

    eris = dfnevpt2._ERIS(casci, mo, casci.with_df)
    blocks = integral_blocks(name, casci, mo, eris)
    record = {
        "name": name,
        "source": None
        if source is None
        else str(pathlib.Path(source["file"].parent.name, source["file"].name)),
        "basis": case["basis"],
        "aux_basis": provenance,
        "atoms": [[s, list(c)] for s, c in case["atoms"]],
        "ncore": ncore,
        "ncas": ncas,
        "nelecas": nelecas,
        "nvirt": int(mo.shape[1] - nocc),
        "naux": int(blocks["B_aa"].shape[0]),
        "nroots": nroots,
        "weights": weights,
        "casscf_energies": [float(e) for e in casscf_energies],
        "casscf_agreement": {"root": float(miss), "weighted": float(miss_w)},
        "casci_energies": [float(e) for e in energies],
        "next_root_gap": None if following is None else float(following - energies[-1]),
    }
    return State(
        name=name,
        record=record,
        casci=casci,
        mo=mo,
        mo_energy=mo_energy,
        ci=list(vectors),
        energies=numpy.asarray(energies),
        weights=weights,
        eris=eris,
        blocks=blocks,
    )


def sa_canonical(
    name, mf, auxbasis, orbitals, casscf_energies, weights, cas, sign=True
):
    """The DFCASCI over the CASSCF's orbitals, its roots the dense singlets
    (signed by `signed` unless sign is False), and its core and virtuals
    canonicalized over the state-averaged Fock: casci.mo_coeff, mo_energy
    and ci hold them. Returns the CASCI, the roots' energies and the next
    root's. qd_nevpt2_nac_reference.py runs it at displaced geometries,
    where each root's sign is set by overlap instead."""
    nelecas, ncas = cas
    nroots = len(weights)
    # A DFCASCI over the exact RHF wrapped as a DF-RHF over the same set,
    # so NEVPT's core Fock is fitted too (nevpt2_reference.py's).
    casci = mcscf.CASCI(mf.density_fit(auxbasis=auxbasis), ncas, nelecas)
    assert isinstance(casci, _DFCAS), f"{name}: the CASCI is not fitted"
    casci.fcisolver.nroots = nroots
    casci.fcisolver.conv_tol = 1e-14
    casci.fix_spin_(ss=0)
    casci.verbose = 0
    casci.kernel(orbitals)
    check_aux(name, casci, mf.mol, auxbasis)
    energies, vectors, following = spin_roots(casci, orbitals, nroots)
    for root, (old, new) in enumerate(zip(casci.ci, vectors, strict=True)):
        overlap = abs(numpy.vdot(old, new))
        assert overlap > 1 - SAME_STATE, f"{name} root {root}: overlap {overlap}"
    error = numpy.abs(numpy.subtract(energies, casci.e_tot)).max()
    assert error < CASCI_AGREEMENT, f"{name}: Davidson off the dense CI by {error}"
    error = numpy.abs(numpy.subtract(energies, casscf_energies)).max()
    assert error < CASCI_AGREEMENT, f"{name}: CASCI off the CASSCF by {error}"
    if sign:
        vectors = signed(name, vectors)

    # Core and virtuals canonicalized over the state-averaged Fock; the
    # active orbitals, and so the CI vectors, unchanged.
    ncore = casci.ncore
    nocc = ncore + ncas
    sa_dm1 = sum(
        w * casci.fcisolver.make_rdm1(v, ncas, casci.nelecas)
        for w, v in zip(weights, vectors, strict=True)
    )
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


def integral_blocks(name: str, casci, mo: numpy.ndarray, eris: dict) -> dict:
    """The shared inputs `nevpt2::EnergyInputs` and the slabs read, as
    cpp-final:test/gtest/data/nevpt2/ names them, from dfnevpt2's integrals; and the
    fitted B blocks, checked against those integrals."""
    ncore, ncas = casci.ncore, casci.ncas
    nocc = ncore + ncas
    nmo = mo.shape[1]
    nvir = nmo - nocc
    c, a, v = slice(0, ncore), slice(ncore, nocc), slice(nocc, nmo)
    h1eff = numpy.asarray(eris["h1eff"])
    ppaa = numpy.asarray(eris["ppaa"]).reshape(nmo, nmo, ncas, ncas)
    papa = numpy.asarray(eris["papa"]).reshape(nmo, ncas, nmo, ncas)
    pacv = numpy.asarray(eris["pacv"]).reshape(nmo, ncas, ncore, nvir)
    cvcv = numpy.asarray(eris["cvcv"]).reshape(ncore, nvir, ncore, nvir)

    b = fitted_b(casci.with_df, mo)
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
        "e_core": casci.mo_energy[:ncore],
        "e_virt": casci.mo_energy[nocc:],
        "h1e_v_Sr": h1eff[v, a] - numpy.einsum("mbbn->mn", h2e_v_sr),
        "h1e_v_Si": h1eff[a, c],
        "h1e_v_Sir": h1eff[v, c],
        # The external blocks each class takes from eris, exactly as
        # PySCF's eris branch slices them (not written; the slabs are B's).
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
    """<bra|E_pq|ket> ... <bra|E_pq E_rs E_tu E_vw|ket>, each operator applied
    to the vectors explicitly."""
    ea, eb = excitation_operators(ncas, nelec)

    def apply(x):  # E_pq x for every p, q: [p, q, na, nb]
        return numpy.einsum("pqij,...jb->...pqib", ea, x) + numpy.einsum(
            "pqij,...aj->...pqai", eb, x
        )

    k1 = apply(ket)  # E_tu |ket>
    k2 = apply(k1)  # E_tu E_vw |ket>, [t,u,v,w] -> E_vw then E_tu: see below
    # apply() puts the new operator's indices after the old ones, so k2's
    # [v, w, t, u] is E_tu E_vw |ket>; reorder to [t, u, v, w].
    k2 = k2.transpose(2, 3, 0, 1, 4, 5)
    b1 = apply(bra)  # E_qp |bra> at [q, p]: <bra|E_pq = (E_qp |bra>)^T
    b2 = apply(b1).transpose(2, 3, 0, 1, 4, 5)  # E_sr E_qp |bra> at [s, r, q, p]
    dm1 = numpy.einsum("ab,pqab->pq", bra, k1)
    dm2 = numpy.einsum("qpab,rsab->pqrs", b1, k1)
    dm3 = numpy.einsum("srqpab,tuab->pqrstu", b2, k1)
    dm4 = numpy.einsum("srqpab,tuvwab->pqrstuvw", b2, k2)
    return [dm1, dm2, dm3, dm4]


def transition_rdms(state: State) -> tuple[dict, float, float]:
    """Per ordered pair (I, J): dm1, dm2, dm3 (bra I), f3ca and f3ac, and
    the overlap <I|J>. Returns them with the largest misses of the RDMs
    against the explicit operator products and of the einsum f3 against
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
        dm1t, dm2, dm3 = fci.rdm.make_dm123("FCI3pdm_kern_sf", bra, ket, ncas, nelec)
        # make_dm123's dm1 is <I|E_qp|J> at [p, q] (the transpose, as
        # trans_rdm1's is), while its dm2 and dm3 are <I|E_pq E_rs ..|J>; dm1
        # is taken in dm2's convention, which the norm einsums read.
        dm1 = dm1t.T
        _, _, _, dm4 = fci.rdm.make_dm1234("FCI4pdm_kern_sf", bra, ket, ncas, nelec)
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
        out[i, j] = {
            "dm1": dm1,
            "dm2": dm2,
            "dm3": dm3,
            "f3ca": f3ca,
            "f3ac": f3ac,
            "overlap": float(numpy.vdot(bra, ket)),
        }
    assert rdm_miss < RDM_TOL, f"{state.name}: transition RDMs off by {rdm_miss}"
    assert f3_miss < F3_TOL, f"{state.name}: f3ca/f3ac off _contract4pdm by {f3_miss}"
    return out, rdm_miss, f3_miss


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


def class_norms(blk: dict, d: dict, s: float) -> dict[str, numpy.ndarray]:
    """Each class's per-perturber <bra|V P_t V|ket> over the RDMs d of
    (bra, ket) and their overlap s: PySCF's norm einsums, eris branch, the
    zero-body terms times s. At bra = ket these are PySCF's norms."""
    dm1, dm2, dm3 = d["dm1"], d["dm2"], d["dm3"]
    ncas = dm1.shape[0]
    delta = numpy.eye(ncas)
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


def class_hams(blk: dict, d: dict) -> dict[str, numpy.ndarray]:
    """Each class's per-perturber Dyall part H_t (PySCF's `h` / `ener`) and
    gap Delta_t, over one state's own RDMs d: PySCF's arithmetic, eris branch."""
    h1e, h2e = blk["h1e"], blk["h2e"]
    dm1, dm2, dm3 = d["dm1"], d["dm2"], d["dm3"]
    ncas = dm1.shape[0]
    e_core, e_virt = blk["e_core"], blk["e_virt"]
    dms = {
        "1": dm1,
        "2": dm2,
        "3": dm3,
        "4": None,
        "f3ca": d["f3ca"],
        "f3ac": d["f3ac"],
    }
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
    """-sum_t T_t / (Delta_t + H_t / N_t) over the ket's perturbers whose norm
    passes `_norm_to_energy`'s guard (Sijrs has none, and no H)."""
    if not guarded:
        return float(-(t / gap).sum())
    idx = numpy.abs(n) > nevpt2.NUMERICAL_ZERO
    return float(-(t[idx] / (gap[idx] + h[idx] / n[idx])).sum())


def sc_qd(state: State, rdms: dict) -> tuple[dict, numpy.ndarray]:
    """SC-QD-NEVPT2 over the case: per class the transition norms and the
    couplings, and H_eff, its symmetrization and their spectrum."""
    n = len(state.ci)
    t_norms = numpy.zeros((n, n, NCLASS))
    couplings = numpy.zeros((n, n, NCLASS))
    diag_norms = numpy.zeros((n, NCLASS))
    diag_h = {}
    for j in range(n):
        own = class_norms(state.blocks, rdms[j, j], 1.0)
        hams = class_hams(state.blocks, rdms[j, j])
        diag_h[j] = (own, hams)
        for k, key in enumerate(CLASSES):
            diag_norms[j, k] = own[key].sum()
    asymmetry = numpy.zeros(NCLASS)
    for i, j in itertools.product(range(n), repeat=2):
        s = 1.0 if i == j else 0.0
        forward = class_norms(state.blocks, rdms[i, j], s)
        backward = class_norms(state.blocks, rdms[j, i], s)
        own, hams = diag_h[j]
        for k, key in enumerate(CLASSES):
            # Sr's, Si's and Sir's one-electron cross terms (PySCF's "* 2.0"
            # and "* 4.0 ... * 2.0") are two Hermitian-conjugate terms
            # folded into one, which holds only at I = J: per perturber,
            # <I|V P_t V|J> is the mean of the einsums over (I, J) and (J, I).
            # The other classes' einsums are already symmetric.
            asymmetry[k] = max(
                asymmetry[k], numpy.abs(forward[key] - backward[key]).max()
            )
            norms = 0.5 * (forward[key] + backward[key])
            h, gap = hams[key]
            t_norms[i, j, k] = norms.sum()
            couplings[i, j, k] = coupling(norms, own[key], h, gap, key != "Sijrs")
    heff2 = couplings.sum(axis=2)
    heff = numpy.diag(state.energies) + heff2
    heff_sym = 0.5 * (heff + heff.T)
    values, vectors = numpy.linalg.eigh(heff_sym)
    for col in range(n):
        if vectors[numpy.argmax(numpy.abs(vectors[:, col])), col] < 0:
            vectors[:, col] *= -1
    return {
        "t_norms": t_norms,
        "couplings": couplings,
        "class_norms": diag_norms,
        "class_energies": couplings[range(n), range(n)],
        "heff2": heff2,
        "heff": heff,
        "heff_sym": heff_sym,
        "eigenvalues": values,
        "eigenvectors": vectors,
    }, asymmetry


def pyscf_diagonal(state: State) -> tuple[numpy.ndarray, numpy.ndarray]:
    """PySCF's own SC-NEVPT2 per root on the SA-canonical orbitals,
    `canonicalized=True`, density-fitted: (norms, energies), each (n, 8)."""
    n = len(state.ci)
    norms = numpy.zeros((n, NCLASS))
    energies = numpy.zeros((n, NCLASS))
    for root in range(n):
        state.casci.ci = copy.deepcopy(state.ci)
        pt = mrpt.NEVPT(state.casci, root=root).set(canonicalized=True)
        pt.verbose = 0
        pt.mo_coeff = state.mo
        pt.mo_energy = state.mo_energy
        with Recorder() as recorder:
            pt.kernel()
        assert recorder.df_eris == 1, f"{state.name}: NEVPT did not take its DF branch"
        for k, key in enumerate(CLASSES):
            norms[root, k], energies[root, k] = recorder.classes[key]
    state.casci.ci = list(state.ci)
    return norms, energies


# ------------------------------------------------------------- PC-QD-NEVPT2


def pc_metrics(blk: dict, d: dict, s: float) -> dict:
    """Each class's metric S and one-body metric S1 over the RDMs d of one
    pair and their overlap s, exactly as `nevpt2::pc_class_energies` lays
    them out (row-major d x d and d x n1, S1 None where the class has none):
    at bra = ket, state J's own. Sijrs has no active index (PC = SC)."""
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
    `pc_metrics`' layout: PySCF's make_* intermediates, as SC's H_t reads
    them (`class_hams`)."""
    h1e, h2e = blk["h1e"], blk["h2e"]
    dm1, dm2, dm3 = d["dm1"], d["dm2"], d["dm3"]
    n = dm1.shape[0]
    dms = {
        "1": dm1,
        "2": dm2,
        "3": dm3,
        "4": None,
        "f3ca": d["f3ca"],
        "f3ac": d["f3ac"],
    }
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
    """Each class's slab rows: per external tuple t (PySCF's ordered walk) the
    two-electron row x_t, the one-electron row h1_t (or None), the gap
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
    """`solve_class`: S and K symmetrized, S's modes at or below pc_cut(d) of
    its largest dropped, K' = X^T K X over X = V_kept s_kept^-1/2,
    K' = W lambda W^T, U = X W. Returns lambda, U, the symmetrized S, the
    dropped count, and the cut's numbers, recorded but not gated: the
    smallest kept and largest dropped eigenvalue over the largest, and their
    ratio. None when S has no positive eigenvalue, which the C++ refuses; the
    caller records that (`pc_qd`)."""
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
    return {
        "lambda": lam,
        "u": x @ w,
        "s": s,
        "dropped": nd,
        "smallest_kept": float(smallest_kept),
        "largest_dropped": float(largest_dropped),
        "gap": float(gap),
    }


def pc_y(x, h1, s, s1, u) -> numpy.ndarray:
    """y_t = U^T b_t, b_t = S x_t + S1 h1_t, for every tuple t: (nt, m)."""
    y = x @ (s.T @ u)
    if s1 is not None:
        y += h1 @ (s1.T @ u)
    return y


def pc_pair(y_bra, y_ket, lam, gap, pairing) -> float:
    """-sum_t y_bra,t^T diag(1 / (lambda + Delta_t)) y_ket,t, Sijr and Srsi's
    exchange (2 direct - exchange) as a bilinear form."""
    den = lam[None, :] + gap[:, None]
    if isinstance(pairing, float):
        value = pairing * (y_bra * y_ket / den).sum()
    else:
        value = ((2.0 * y_bra * y_ket - y_bra * y_ket[pairing]) / den).sum()
    return float(-value)


def pc_intruder(y_ket, lam, gap, d: int) -> str | None:
    """nevpt2::pc_intruder_check over one ket's modes: why it is refused, or
    None. A denominator lambda_k + Delta_t at or below PC_NOISE eps sqrt(d)
    of the class's largest |lambda + Delta| is round-off; a mode whose
    first-order amplitude |y_tk / (lambda_k + Delta_t)| exceeds 1 is an
    intruder. No sign is checked: an excited root's perturber may lie below
    it (cpp-final:src/nevpt2/energy/README.md, "The cut, and refusals", #874)."""
    den = lam[None, :] + gap[:, None]
    if den.size == 0:
        return None
    floor = (
        nevpt2_reference.PC_NOISE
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
    """PC-QD-NEVPT2 over the case: per class and ket J, S_J, K_J and S1_J
    from J's own RDMs, solved once (`pc_solve`); per bra I the transition
    b_{I<-J,t} from the RDMs of the pair (J, I), so
    <I|V|Psi_J^(1)>_k = -sum_t b_{I<-J,t}^T (K_J + Delta_t S_J)^+ b_{J,t}.
    Sijrs is SC's. A class the C++ refuses, naming class and root (a metric
    with no positive eigenvalue, left zero here, or a pole, `pc_intruder`),
    is listed in `refusals`, and a case with any is refused whole
    (`main`). Returns the arrays, the per-class smallest smallest-kept over
    largest-dropped ratios (recorded, not gated) and the refusals."""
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
    heff2 = couplings.sum(axis=2)
    heff = numpy.diag(state.energies) + heff2
    heff_sym = 0.5 * (heff + heff.T)
    values, vectors = numpy.linalg.eigh(heff_sym)
    for col in range(n):
        if vectors[numpy.argmax(numpy.abs(vectors[:, col])), col] < 0:
            vectors[:, col] *= -1
    return {
        "pc_couplings": couplings,
        "pc_class_energies": couplings[range(n), range(n)],
        "pc_dropped": dropped,
        "pc_heff2": heff2,
        "pc_heff": heff,
        "pc_heff_sym": heff_sym,
        "pc_eigenvalues": values,
        "pc_eigenvectors": vectors,
    }, {"gaps": gaps, "refusals": refusals}


def block2_diagonal(state: State) -> numpy.ndarray:
    """block2's WickICNEVPT2 per root and class on the SA-canonical orbitals
    and the root's CI vector, over PySCF's fitted integrals for them
    (nevpt2_reference.py's `block2`): (n, 8)."""
    n = len(state.ci)
    out = numpy.zeros((n, NCLASS))
    for root in range(n):
        mo = (state.mo, state.ci[root], state.mo_energy)
        pc = block2(state.casci, mo, "pc")
        out[root] = [pc[key] for key in CLASSES]
    state.casci.ci = list(state.ci)
    return out


# ------------------------------------------------------------- brute force


def full_space(state: State) -> dict:
    """The brute-force cases' full determinant space over all orbitals: H from
    the same h1 and the fitted (pq|rs) = sum B B, the Dyall Hamiltonian
    sum_c e_c n_c + sum_r e_r n_r + H_cas (h1eff's active block and (aa|aa)),
    each root embedded, H|J>, H_D H|J> and <J|H_D|J>, and every determinant's
    external occupation key and hole and particle counts."""
    casci, mo = state.casci, state.mo
    ncore, ncas = casci.ncore, casci.ncas
    nocc = ncore + ncas
    nmo = mo.shape[1]
    nelec = casci.mol.nelec
    b = fitted_b(casci.with_df, mo)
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

    n = len(state.ci)
    na, nb = len(strings[0]), len(strings[1])
    roots, hv, hdv, e0 = [], [], [], []
    for j in range(n):
        full = numpy.zeros((na, nb))
        full[numpy.ix_(embed[0], embed[1])] = state.ci[j]
        e_full = numpy.vdot(
            full, fci.direct_spin1.contract_2e(h_full, full, nmo, nelec)
        )
        miss = abs(e_full + casci.energy_nuc() - state.energies[j])
        assert miss < CASCI_AGREEMENT, f"{state.name}: <J|H|J> off E_J by {miss}"
        e0.append(
            numpy.vdot(full, fci.direct_spin1.contract_2e(h_dyall, full, nmo, nelec))
        )
        x = fci.direct_spin1.contract_2e(h_full, full, nmo, nelec)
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


def brute_force(state: State, sc: dict, space: dict) -> float:
    """Validation 2: every element of every class's T and coupling, and of
    H_eff, from the explicit perturbers in the full determinant space.

    V|J> restricted to an external occupation pattern t is H|J> restricted to
    it (H_D keeps every pattern, and |J> is the internal one). The Dyall
    Hamiltonian is sum_c e_c n_c + sum_r e_r n_r + H_cas, H_cas over h1eff's
    active block and (aa|aa), in the full space (`full_space`). Returns the
    largest miss."""
    key, holes, parts = space["key"], space["holes"], space["parts"]
    hv, hdv, e0 = space["hv"], space["hdv"], space["e0"]
    kinds = {
        "Sr": (0, 1),
        "Si": (1, 0),
        "Sijrs": (2, 2),
        "Sijr": (2, 1),
        "Srsi": (1, 2),
        "Srs": (0, 2),
        "Sij": (2, 0),
        "Sir": (1, 1),
    }
    assert list(kinds) == list(CLASSES)

    n = len(state.ci)
    na, nb = space["na"], space["nb"]
    worst = 0.0
    total = numpy.zeros((n, n))
    for k, (cls, (nh, npart)) in enumerate(kinds.items()):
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
    state.full = {
        "ndet": int(na * nb),
        "nmo": space["nmo"],
        "nelec": list(space["nelec"]),
    }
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


def pc_brute_couplings(
    state: State, space: dict, dropped, gated: bool, psi1: numpy.ndarray | None = None
) -> tuple:
    """Validation 2 for PC: every element of every class's coupling, and of
    H_eff, from the explicit PC first-order spaces in the full determinant
    space. Per ket J, class and tuple t, the span of the class's spin-free
    excitations E_pq E_rs (`pc_operators`) on |J>, orthonormalized (singular
    values squared at or below pc_cut(d) of the largest dropped, d the
    operator count), with the Dyall Hamiltonian applied explicitly:
    <I|V|Psi_J^(1)>_t = -(Q^T V|I>)^T (Q^T (H_D - <J|H_D|J>) Q)^-1 Q^T V|J>,
    V|I> being H|I> on t's pattern. On the generic tuples the span's null
    dimension must equal `dropped` (the reference's per root and class), but
    on a refused case (`gated=False`), whose refused class has no reference
    count. Returns every coupling, (n, n, 8),
    and the number of tuples solved. Given psi1, zeros (n, 8, na, nb), adds
    each ket J's first-order function in class k, the sum over its tuples of
    -Q (Q^T (H_D - <J|H_D|J>) Q)^-1 Q^T V|J>, into psi1[J, k]
    (qd_nevpt2_nac_reference.py)."""
    casci = state.casci
    ncore, ncas = casci.ncore, casci.ncas
    nmo, nelec = space["nmo"], space["nelec"]
    na, nb = space["na"], space["nb"]
    h_dyall, hv, e0 = space["h_dyall"], space["hv"], space["e0"]
    ea, eb = excitation_operators(nmo, nelec)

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
                rel = (sigma / sigma[0]) ** 2
                kept = rel > pc_cut(len(rel))
                if generic and dropped is not None and gated:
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
                if psi1 is not None:
                    psi1[j, k] -= (q @ ket).reshape(na, nb)
                for i in range(n):
                    total[i, j, k] -= (q.T @ hv[i].ravel()) @ ket
                solved += 1
    return total, solved


def pc_brute_force(
    state: State, pc: dict, space: dict, gated: bool
) -> tuple[float, int]:
    """`pc_brute_couplings` against every element of every class's PC
    coupling and of PC H_eff. Returns the largest miss and the number of
    tuples solved."""
    total, solved = pc_brute_couplings(state, space, pc["pc_dropped"], gated)
    worst = numpy.abs(total - pc["pc_couplings"]).max()
    for i, j, k in numpy.ndindex(total.shape):
        miss = abs(total[i, j, k] - pc["pc_couplings"][i, j, k])
        assert miss < BRUTE_FORCE, (
            f"{state.name} PC {CLASSES_LIST[k]} ({i}, {j}): {total[i, j, k]!r} vs "
            f"{pc['pc_couplings'][i, j, k]!r}"
        )
    worst = max(worst, numpy.abs(total.sum(axis=2) - pc["pc_heff2"]).max())
    assert worst < BRUTE_FORCE, f"{state.name}: PC H_eff off the brute force by {worst}"
    return float(worst), solved


# ------------------------------------------------------------------ output


# ------------------------------------------------------------- frozen core


def frozen_state(state: State, nfrozen: int) -> State:
    """The case's state with its lowest `nfrozen` SA-canonical core orbitals
    frozen: sliced out of dfnevpt2's integrals (h1eff, over the whole core,
    included) and of the orbital energies, and the blocks rebuilt over the
    rest. The roots, their CI vectors and the CASCI are unchanged."""
    f = nfrozen
    casci = state.casci
    ncore, ncas = casci.ncore, casci.ncas
    nmo = state.mo.shape[1]
    nvir = nmo - ncore - ncas
    e = state.eris
    eris = {
        "h1eff": numpy.asarray(e["h1eff"])[f:, f:],
        "ppaa": numpy.asarray(e["ppaa"]).reshape(nmo, nmo, ncas, ncas)[f:, f:],
        "papa": numpy.asarray(e["papa"]).reshape(nmo, ncas, nmo, ncas)[f:, :, f:],
        "pacv": numpy.asarray(e["pacv"]).reshape(nmo, ncas, ncore, nvir)[f:, :, f:],
        "cvcv": numpy.asarray(e["cvcv"]).reshape(ncore, nvir, ncore, nvir)[f:, :, f:],
    }
    mo = state.mo[:, f:]
    sliced = types.SimpleNamespace(
        ncore=ncore - f,
        ncas=ncas,
        with_df=casci.with_df,
        mo_energy=state.mo_energy[f:],
    )
    blocks = integral_blocks(state.name, sliced, mo, eris)
    return dataclasses.replace(
        state, mo=mo, mo_energy=state.mo_energy[f:], eris=eris, blocks=blocks
    )


def frozen_answers(sc: dict, pc: dict, info: dict) -> dict:
    """One variant's written answers: SC's diagonal per class, both
    symmetrized H_eff and their spectra (eigenvectors as columns, [k][i]),
    PC's only where it is not refused."""

    def spectrum(prefix: str, out: dict) -> dict:
        return {
            "class_energies": out[f"{prefix}class_energies"].tolist(),
            "heff_sym": out[f"{prefix}heff_sym"].tolist(),
            "eigenvalues": out[f"{prefix}eigenvalues"].tolist(),
            "eigenvectors": out[f"{prefix}eigenvectors"].T.tolist(),
        }

    answers = {"sc": spectrum("", sc)}
    if info["refusals"]:
        answers["pc_refusals"] = info["refusals"]
    else:
        answers["pc"] = spectrum("pc_", pc) | {
            "dropped": pc["pc_dropped"].astype(int).tolist()
        }
    return answers


def main_frozen() -> None:
    """--frozen-core: qd_nevpt2_frozen_core.json."""
    lib.num_threads(1)
    assert lib.num_threads() == 1
    records = []
    worst = {"diagonal": 0.0, "pc_diagonal": 0.0}
    for entry in CASES:
        name = entry["case"] if entry["from"] else entry["case"]["name"]
        if name not in FROZEN_CASES:
            continue
        state = build_state(entry)
        rdms, _, _ = transition_rdms(state)
        mol = state.casci.mol
        variants = []
        for key in FROZEN_CASES[name]:
            nfrozen = frozen_count(mol, key)
            assert 0 < nfrozen <= state.casci.ncore, f"{name}: frozen_core {key}"
            frozen = frozen_state(state, nfrozen)
            sc, _ = sc_qd(frozen, rdms)
            pc, info = pc_qd(frozen, rdms, sc)
            diag, pc_diag = 0.0, 0.0
            for root, ci in enumerate(state.ci):
                full = (state.mo, ci, state.mo_energy)
                classes = frozen_classes(state.casci, full, nfrozen)
                for k, cls in enumerate(CLASSES):
                    diag = max(
                        diag,
                        abs(classes[cls][0] - sc["class_norms"][root, k]),
                        abs(classes[cls][1] - sc["class_energies"][root, k]),
                    )
                b2 = block2(state.casci, full, "pc", nfrozen)
                pc_diag = max(
                    pc_diag,
                    max(
                        abs(b2[cls] - pc["pc_class_energies"][root, k])
                        for k, cls in enumerate(CLASSES)
                    ),
                )
            state.casci.ci = list(state.ci)
            assert diag < DIAGONAL, f"{name} frozen {key}: diagonal off PySCF by {diag}"
            assert pc_diag < PC_DIAGONAL, (
                f"{name} frozen {key}: PC off block2 by {pc_diag}"
            )
            worst["diagonal"] = max(worst["diagonal"], diag)
            worst["pc_diagonal"] = max(worst["pc_diagonal"], pc_diag)
            print(
                f"{name} frozen_core {key} ({nfrozen}): diagonal vs PySCF {diag:.1e}, "
                f"PC vs block2 {pc_diag:.1e}, SC-QD {sc['eigenvalues']}, "
                + (
                    f"PC-QD {pc['pc_eigenvalues']}"
                    if not info["refusals"]
                    else f"PC REFUSED {info['refusals']}"
                )
            )
            variants.append(
                {"frozen_core": key, "n_frozen": nfrozen}
                | frozen_answers(sc, pc, info)
                | {
                    "checks": {
                        "diagonal_vs_pyscf": diag,
                        "pc_diagonal_vs_block2": pc_diag,
                    }
                }
            )
        records.append(state.record | {"variants": variants})
    doc = {
        "description": "Frozen-core SC- and PC-QD-NEVPT2 on qd_nevpt2.json's "
        "cases named here, the same states: per frozen_core value (as the "
        "[nevpt2] key spells it) and its count n_frozen, the lowest "
        "n_frozen SA-canonical core orbitals sliced out of dfnevpt2's "
        "integrals and orbital energies (h1eff over the whole core), then "
        "each class's diagonal coupling [root][class], the symmetrized "
        "H_eff, its eigenvalues and eigenvectors ([state][root]), SC's and "
        "PC's. Hartree",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "threads": 1,
            "command": COMMAND + " --frozen-core",
        },
        "classes": list(CLASSES),
        "validation": {
            "diagonal": "each root's per-class norm and energy against "
            "nevpt2_reference.py's frozen_classes (PySCF's class functions "
            "over the same slices) on the SA-canonical orbitals",
            "diagonal_tolerance": DIAGONAL,
            "pc_diagonal": "each root's per-class PC energy against block2's "
            "WickICNEVPT2 with frozen=n_frozen",
            "pc_diagonal_tolerance": PC_DIAGONAL,
            "max_difference": worst,
        },
        "cases": records,
    }
    OUT_FROZEN.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT_FROZEN}: {worst}")


def save(path: pathlib.Path, array) -> int:
    """One '<f8' Fortran-order .npy; its size in bytes."""
    numpy.save(path, numpy.asfortranarray(array, dtype="<f8"), allow_pickle=False)
    return path.stat().st_size


def write_case(state: State, rdms: dict, sc: dict, pc: dict | None) -> int:
    """The case's directory: the shared inputs, the CI vectors, the per-pair
    transition RDMs, the SC answers and, unless the case's PC is refused
    (None), the PC ones. Returns the bytes written."""
    out = OUT / state.name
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
    for key, value in sc.items():
        written += save(out / f"{key}.npy", value)
    for key, value in (pc or {}).items():
        written += save(out / f"{key}.npy", value)
    for (i, j), d in rdms.items():
        pair = out / f"pair_{i}_{j}"
        pair.mkdir()
        for key in ("dm1", "dm2", "dm3", "f3ca", "f3ac"):
            written += save(pair / f"{key}.npy", d[key])
    return written


def pc_record(state, pc, info, b2, diag, brute, tuples) -> dict:
    """One case's entry in qd_nevpt2.json's "pc": the cut, the checks and,
    unless refused, the PC H_eff and its spectrum; refused, the refusals and
    the ungated diagnostic (not a test target)."""
    n = len(state.ci)
    gaps = [None if not numpy.isfinite(g) else float(g) for g in info["gaps"]]
    rec = {
        "name": state.name,
        "refused": bool(info["refusals"]),
        "dropped": pc["pc_dropped"].astype(int).tolist(),
        "min_gap": dict(zip(CLASSES, gaps, strict=True)),
        "checks": {
            "diagonal_vs_block2": diag,
            "brute_force": brute,
            "brute_force_tuples": tuples,
        },
    }
    off = numpy.abs(pc["pc_heff2"] - numpy.diag(numpy.diag(pc["pc_heff2"])))
    answers = {
        "e_pc_nevpt2": [float(x) for x in pc["pc_class_energies"].sum(axis=1)],
        "block2_e_pc_nevpt2": [float(x) for x in b2.sum(axis=1)],
        "heff": pc["pc_heff"].tolist(),
        "eigenvalues": pc["pc_eigenvalues"].tolist(),
        "max_off_diagonal": float(off.max()) if n > 1 else 0.0,
    }
    if rec["refused"]:
        rec["refusals"] = info["refusals"]
        rec["ungated_diagnostic"] = answers | {
            "note": "every class solved past its refusal; NOT a test target: "
            "pc_class_energies refuses this case's state(s) named in refusals"
        }
    else:
        rec |= answers
    return rec


def main() -> None:
    lib.num_threads(1)
    assert lib.num_threads() == 1
    OUT.mkdir(parents=True, exist_ok=True)
    records, total = [], 0
    worst = {"diagonal": 0.0, "brute_force": 0.0, "rdm": 0.0, "f3": 0.0}
    pc_records = []
    pc_worst = {"diagonal": 0.0, "brute_force": 0.0}
    for entry in CASES:
        state = build_state(entry)
        rdms, rdm_miss, f3_miss = transition_rdms(state)
        sc, asymmetry = sc_qd(state, rdms)

        norms, energies = pyscf_diagonal(state)
        diag_miss = max(
            numpy.abs(norms - sc["class_norms"]).max(),
            numpy.abs(energies - sc["class_energies"]).max(),
        )
        assert diag_miss < DIAGONAL, f"{state.name}: diagonal off PySCF by {diag_miss}"
        space = full_space(state) if entry.get("brute_force") else None
        brute = brute_force(state, sc, space) if space is not None else None

        pc, pc_info = pc_qd(state, rdms, sc)
        refused = bool(pc_info["refusals"])
        b2 = block2_diagonal(state)
        pc_diag = float(numpy.abs(b2 - pc["pc_class_energies"]).max())
        assert pc_diag < PC_DIAGONAL, (
            f"{state.name}: PC diagonal off block2 by {pc_diag}"
        )
        pc_brute, tuples = None, None
        if space is not None:
            pc_brute, tuples = pc_brute_force(state, pc, space, gated=not refused)

        n = len(state.ci)
        off = numpy.abs(sc["heff2"] - numpy.diag(numpy.diag(sc["heff2"])))
        gaps = numpy.abs(state.energies[:, None] - state.energies[None, :])
        gaps[range(n), range(n)] = numpy.inf
        record = state.record | {
            "e_sc_nevpt2": [float(x) for x in sc["class_energies"].sum(axis=1)],
            "heff": sc["heff"].tolist(),
            "eigenvalues": sc["eigenvalues"].tolist(),
            "max_off_diagonal": float(off.max()),
            "max_off_diagonal_over_gap": float((off / gaps).max()),
            "checks": {
                "diagonal_vs_pyscf": float(diag_miss),
                "brute_force": brute,
                "transition_rdms_vs_explicit": float(rdm_miss),
                "f3_vs_contract4pdm": float(f3_miss),
            },
            "norm_einsum_asymmetry": dict(
                zip(CLASSES, (float(x) for x in asymmetry), strict=True)
            ),
        }
        if state.full is not None:
            record["full_space"] = state.full
        records.append(record)
        pc_records.append(pc_record(state, pc, pc_info, b2, pc_diag, pc_brute, tuples))
        total += write_case(state, rdms, sc, None if refused else pc)
        pc_worst["diagonal"] = max(pc_worst["diagonal"], pc_diag)
        if pc_brute is not None:
            pc_worst["brute_force"] = max(pc_worst["brute_force"], pc_brute)
        worst["diagonal"] = max(worst["diagonal"], diag_miss)
        worst["rdm"] = max(worst["rdm"], rdm_miss)
        worst["f3"] = max(worst["f3"], f3_miss)
        if brute is not None:
            worst["brute_force"] = max(worst["brute_force"], brute)
        print(
            f"{state.name}: diagonal vs PySCF NEVPT {diag_miss:.1e}, "
            + (f"brute-force H_eff {brute:.1e}, " if brute is not None else "")
            + f"transition RDMs {rdm_miss:.1e}, f3 {f3_miss:.1e}, "
            + f"max |H_IJ| {off.max():.2e} "
            + f"(/gap {record['max_off_diagonal_over_gap']:.2e})"
        )
        print(
            f"{state.name} PC: diagonal vs block2 {pc_diag:.1e}, "
            + (
                f"brute-force H_eff {pc_brute:.1e} ({tuples} tuples), "
                if tuples
                else ""
            )
            + f"dropped {pc['pc_dropped'].astype(int).tolist()}"
            + (f", REFUSED: {pc_info['refusals']}" if refused else "")
        )

    doc = {
        "description": "SC-QD-NEVPT2 (this tree's, over PySCF's mrpt.nevpt2 "
        "class arithmetic and dfnevpt2's fitted integrals) on the "
        "SA-canonical orbitals of density-fitted SA-CASSCFs over this tree's "
        "data/basis and data/aux_basis files: per case the transition "
        "RDMs, per-class transition norms and couplings, and H_eff. "
        "Arrays in <case>/*.npy; qd_nevpt2/README.md has the conventions. "
        "Hartree",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": numpy.__version__,
            "threads": 1,
            "command": COMMAND,
        },
        "classes": list(CLASSES),
        "validation": {
            "diagonal": "each root's per-class norm and energy against PySCF's "
            "mrpt.NEVPT(casci, root=I) with canonicalized=True on the "
            "SA-canonical orbitals, density-fitted",
            "diagonal_tolerance": DIAGONAL,
            "diagonal_max_difference": worst["diagonal"],
            "brute_force": "every class's T and coupling and H_eff from the "
            "explicit perturbers in the full determinant space (all orbitals), "
            "brute-force cases only",
            "brute_force_tolerance": BRUTE_FORCE,
            "brute_force_max_difference": worst["brute_force"],
            "transition_rdms": "dm1-dm4 against explicit products of the "
            "spin-summed excitation operators on the CI vectors",
            "transition_rdm_tolerance": RDM_TOL,
            "transition_rdm_max_difference": worst["rdm"],
            "f3": "the einsum f3ca/f3ac at I = J against PySCF's _contract4pdm",
            "f3_tolerance": F3_TOL,
            "f3_max_difference": worst["f3"],
        },
        "cases": records,
        "pc": {
            "description": "PC-QD-NEVPT2 on the same cases, orbitals and "
            "transition RDMs: per class <I|V|Psi_J^(1)> = -sum_t "
            "b_{I<-J,t}^T (K_J + Delta_t S_J)^+ b_{J,t}, nevpt2::"
            "pc_class_energies' S, K, S1 and cut; the arrays are "
            "<case>/pc_*.npy, qd_nevpt2/README.md has the conventions. A "
            "refused case (a class of a root with no positive metric eigenvalue "
            "or a non-positive denominator) has no pc_ arrays and no PC H_eff; "
            "its ungated_diagnostic is NOT a test target. min_gap is the "
            "smallest kept over the largest dropped eigenvalue, recorded, not gated",
            "pc_tau": nevpt2_reference.PC_TAU,
            "pc_noise": nevpt2_reference.PC_NOISE,
            "pc_cut": "max(pc_tau, pc_noise eps sqrt(d)) of S's largest eigenvalue",
            "validation": {
                "diagonal": "each root's per-class PC energy against block2's "
                "WickICNEVPT2 on the SA-canonical orbitals over PySCF's fitted "
                "integrals (ungated on a refused case)",
                "diagonal_tolerance": PC_DIAGONAL,
                "diagonal_max_difference": pc_worst["diagonal"],
                "brute_force": "every class's coupling and H_eff from the "
                "explicit PC first-order spaces (the span of the class's "
                "spin-free E_pq E_rs on |J> per external tuple, Dyall H "
                "applied) in the full determinant space, brute-force cases "
                "only (ungated on a refused case)",
                "brute_force_tolerance": BRUTE_FORCE,
                "brute_force_max_difference": pc_worst["brute_force"],
            },
            "cases": pc_records,
        },
    }
    (OUT / "qd_nevpt2.json").write_text(json.dumps(doc, indent=1) + "\n")
    over = [p for p in OUT.rglob("*") if p.is_file() and p.stat().st_size > LIMIT]
    assert not over, f"over the {LIMIT}-byte limit: {over}"
    print(
        f"wrote {OUT} ({total} bytes of arrays): diagonal vs PySCF "
        f"{worst['diagonal']:.1e} (tol {DIAGONAL:.0e}), brute-force H_eff "
        f"{worst['brute_force']:.1e} (tol {BRUTE_FORCE:.0e}); PC diagonal vs "
        f"block2 {pc_worst['diagonal']:.1e} (tol {PC_DIAGONAL:.0e}), PC "
        f"brute-force H_eff {pc_worst['brute_force']:.1e} (tol {BRUTE_FORCE:.0e})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--frozen-core",
        action="store_true",
        help="write qd_nevpt2_frozen_core.json alone",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="the directory that stands for cpp-final:test/gtest/data/: "
        "the fixture goes under it where the C++ tree kept it",
    )
    parser.add_argument(
        "--source",
        type=pathlib.Path,
        required=True,
        help="a copy of cpp-final:test/gtest/data/, where the C++ tree kept "
        "the fixtures this reads",
    )
    args = parser.parse_args()
    OUT = args.out / OUT
    OUT_FROZEN = args.out / OUT_FROZEN
    OUT_DF = args.source / OUT_DF
    NAC_OUT = args.source / NAC_OUT
    main_frozen() if args.frozen_core else main()
