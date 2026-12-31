#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/caspt2/: the CASPT2 references the
`fb_mrpt::caspt2` tests read, by a determinant-space oracle.

**The oracle.** A reference (orbitals, h, the fitted B and an active CI
vector) is laid out in determinants: every alpha and beta string over the
correlated orbitals with at most two core holes and two virtual electrons
(`Strings`), a state a sparse matrix over (alpha, beta) strings, E_pq the
sum of each spin's string excitation. Each of the eight classes' internally
contracted functions E_pq E_rs |0> (`CLASSES`) is built from that, projected
off the CAS space; the metric S = <Phi|Phi>, the generalized-Fock H0 =
<Phi|F|Phi> and the right-hand side V = <Phi|H|0> are formed from those
vectors as matrices, H|0> by the two-body H applied in determinants. No
RDM and no class formula is used: the classes' blocks are what `fb_mcscf`
derives in RDMs, and these are the numbers it is checked against.

**The solve** (`class_bases`, `solve`): each class's metric, block by block (a block is
a connected set of functions, one external tuple), cut at PC-NEVPT2's floor
(max(1e-13, 100 eps sqrt(d)) of the block's largest eigenvalue), H0 - E0 S
diagonalized in the kept range: its eigenvalues are the class's
denominators, and the class's **uncoupled** energy is -sum v^2 / d. The
**coupled** total is the whole first-order equation over every class in
those bases, the couplings through f_it, f_ta and f_ia included, solved
densely (`coupled`; MINRES past DENSE amplitudes, its residual gated). The
real shift adds eps to every denominator, the imaginary
shift eps^2 / d, each energy corrected by the Hylleraas value at the
shifted amplitudes (E - eps |t|^2, E - eps^2 sum t^2 / d); the IPEA shift
adds 1/2 eps s_P S_+-(PP) to H0 before the class solve, on the diagonal of
each +- block of a paired class (S_+-'s, mkbb/mkbe/mkbf/mkbg/mkbh.F90) and
on the raw diagonal of every other (Sir's two blocks, mkbd.F90): in the raw
labels, 1/2 eps s_P S_PQ between each function and the others of its +-
tuple (`ipea_matrix`). s_P is summed over the function's active labels,
D_tt for each its operators create into and 2 - D_tt for each they
annihilate from (docs/caspt2.md, "IPEA": OpenMolcas's convention). An
IPEA run's kept range is OpenMolcas's cut instead (`molcas_range`,
sbdiag_ser.F90): each +- block of Sijr, Srsi, Srs and Sij, and each raw
block of the rest, scaled by its diagonal, a function at or under 1e-10
dropped and the scaled eigenvalues at or under 1e-8 cut, since the term,
diagonal in a non-orthogonal basis, moves the energy at first order with
the near-null directions the cut keeps.

**The cases** (`CASES`), closed-shell singlets over this tree's
`data/basis` and `data/aux_basis` JSON (`scf_reference.pyscf_basis`), every
two-electron quantity over the DF-RHF's fit: water in 6-31G at CAS(2,2) and
CAS(4,4), at a converged DF-CASSCF and at a seeded random CI vector (the
CASSCF's plus a random singlet) and orbital rotation (non-stationary, so
f_ia is nonzero), CAS(4,4) over a CASCI on the DF-RHF orbitals and
CAS(0,0) (the closed-shell determinant, whose total is DF-MP2's), and the
CASSCF's CAS(4,4) again with its O 1s frozen. The data README lists the
arrays and `caspt2_cases.json` the energies and the gates' measured misses.

Its own gates, each case: the reference energy against PySCF's over the
same integrals; E0 in determinants against sum f D; H0 symmetric; the
metric between classes and H0 between classes no Fock block couples zero;
a shift of 0 the unshifted energy bitwise; and the whole oracle rerun with
the active orbitals mixed by a seeded rotation (the CI carried along), every
energy without IPEA invariant. CAS(0,0)'s total against PySCF's DF-MP2.

**The multistate forms** (`MULTI_CASES`, `multistate`, docs/caspt2.md "The
multistate forms"): a state average over the DF-RHF, polished to
|g| < 1e-10 (singlets, at equal
fixed weights or at dw_casscf_reference's dynamic weights at BETA), its
roots the lowest singlets over its orbitals by a dense solve. XMS: the
Fock of the weights' average density, the core and virtuals canonical over
it, F_IJ = <I|F|J> diagonalized, U's columns signed by their largest
component, the rotated states; each rotated state is one oracle pass at
that Fock, which also gives <J|H|Psi1_I> from its amplitudes and
Phi^T H|J>. XDW at zeta = 50 and 5: omega over the rotated states' <I|H|I>,
each state's Fock of D_I = sum_J omega_IJ gamma_J, its own core and
virtuals canonical; RMS: omega the identity. H_eff = <I|H|J> + 1/2 (C_IJ +
C_JI), each state's corrected E2 on its diagonal, at every shift. Cases:
the skewed water's 6-31G CAS(4,4) SA-2 (equal, dynamic, and frozen O 1s)
and LiH's 6-31G CAS(2,2) SA-3 near its ionic-covalent crossing (equal,
dynamic). Its gates, besides every pass's own: the reference block against
U^T diag(E) U, each XMS E0 against F's eigenvalue, XDW at zeta = 0 against
XMS at equal weights, omega the identity past 800 / gap^2 (RMS the limit),
XMS's eigenvalues under a seeded rotation of the input roots, and one
state through the multistate path against the single-state oracle.

**The open shells** (`OPEN_CASES`, `OPEN_MULTI_CASES`, docs/caspt2.md
"Open shells"): the same oracle at M_S = S, its determinants an alpha and
a beta `Strings` of N_alpha and N_beta electrons (`Space`; a closed shell's
two are equal, so every case takes this one path), the classes spin-free,
the Fock and IPEA's gamma the spin-summed dm1's. Each from its DF-ROHF:
NH2's 2B1 doublet in 6-31G at CAS(3,3) and CH2's 3B1 triplet in 6-31G at
CAS(4,4), each at its DF-CASSCF, state-specific; LiH+'s two lowest
doublets in 6-31G at CAS(1,2), SA-2, through every multistate form. Their
gates, besides the closed shells': each root's <S^2> against S(S+1) and
its spin-summed RDMs against the M_S = S - 1 component's
(`nevpt2_reference.spin_gate`); every energy but IPEA's of the oracle at
the M_S = S - 1 component (S_- applied) against M_S = S's, to the
invariance bar; and the closed shells' path: every case writing h1, b and
ci rerun from those committed arrays, each energy against the committed
caspt2_cases.json to CLOSED_PATH (1e-12). Each set is its own document
(`DOCUMENTS`); `--document` writes one alone and leaves the others as they
are. `--committed --only <case>` runs that check alone on one
state-specific case of either single-reference document, no CASSCF: the
test of a regeneration compares the CASPT2 energies so, since a rerun
CASSCF stops anywhere within CONV_TOL_GRAD (1e-7) of the minimum, and the
energies first order in the orbitals move with it.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import pathlib
import sys

import numpy
import pyscf
import scipy
from pyscf import fci, gto, scf
from pyscf.fci import addons, spin_op
from pyscf.mp import dfmp2
from scipy import linalg, sparse
from scipy.sparse import csgraph
from scipy.sparse import linalg as sparse_linalg

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dw_casscf_reference as dw
from casscf_gradient_reference import (
    AUX,
    WATER_SKEW,
    casscf,
    check_aux,
    optimize,
    polish,
    spin_roots,
)
from nevpt2_reference import (
    MS_RDMS,
    RESIDUAL,
    SPIN,
    b_blocks,
    fitted_casci,
    refine,
    spin_gate,
    write_case,
)
from scf_reference import AMIDOGEN, METHYLENE, WATER, pyscf_basis

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data" / "caspt2"
MANIFEST_FILE = "caspt2_cases.json"
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "tools/emit/caspt2_reference.py"
)

# name: molecule, basis file (under data/basis), CAS (electrons, orbitals),
# the orbitals (a DF-CASSCF's, the DF-RHF's, or a DF-CASSCF's rotated at
# random with a random singlet CI) and the frozen core count.
CASES = {
    "h2o_631g_cas00_rhf": ("water", "6-31g.json", (0, 0), "rhf", 0),
    "h2o_631g_cas22_casscf": ("water", "6-31g.json", (2, 2), "casscf", 0),
    "h2o_631g_cas22_random": ("water", "6-31g.json", (2, 2), "random", 0),
    "h2o_631g_cas44_casscf": ("water", "6-31g.json", (4, 4), "casscf", 0),
    "h2o_631g_cas44_random": ("water", "6-31g.json", (4, 4), "random", 0),
    "h2o_631g_cas44_casci": ("water", "6-31g.json", (4, 4), "rhf", 0),
    "h2o_631g_cas44_casscf_fc": ("water", "6-31g.json", (4, 4), "casscf", 1),
}
SMALLEST = "h2o_631g_cas22_casscf"
# A frozen-core case shares its all-electron twin's orbitals, CI and
# integrals, and writes none of them again.
INPUTS_OF = {
    "h2o_631g_cas44_casscf_fc": "h2o_631g_cas44_casscf",
    "h2o_skew_631g_cas44_sa2_fc": "h2o_skew_631g_cas44_sa2",
}
# LiH's bond length (bohr), stretched toward the ionic-covalent crossing of
# its two lowest singlets.
LIH_R = 6.0
# LiH+'s (bohr): its two lowest doublets, Li+ + H(1s) and Li(2s) + H+ in
# character, 0.37 Eh apart, both sigma, so F_IJ couples them (U mixes by
# 0.06, H_eff's off-diagonal 0.024 Eh).
LIH_CATION_R = 4.0
# Water (scf_reference's, bohr, C2v), the skewed water of
# casscf_gradient_reference (bohr, no symmetry, so every root mixes) and
# LiH along z: atoms, unit, point group (None: C1).
MOLECULES = {
    "water": (WATER, "Bohr", "C2v"),
    "water_skew": (WATER_SKEW, "Bohr", None),
    "lih": ([("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, LIH_R))], "Bohr", None),
    "nh2": (AMIDOGEN, "Bohr", None),
    "ch2": (METHYLENE, "Bohr", None),
    "lih_cation": (
        [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, LIH_CATION_R))],
        "Bohr",
        None,
    ),
}
# The open shells' (charge, 2S = N_alpha - N_beta), each from its DF-ROHF,
# the CI at M_S = S; a molecule not here is a neutral singlet from its
# DF-RHF.
OPEN_SHELLS = {"nh2": (0, 1), "ch2": (0, 2), "lih_cation": (1, 1)}
# The fitting sets, by name: their files under data/basis. Li is in
# def2-universal-JKFIT and not cc-pVDZ-JKFIT.
AUX_SETS = {
    AUX[0]: AUX[1],
    "def2-universal-JKFIT": "../aux_basis/def2-universal-JKFIT.json",
}

# The multistate cases: a state average of `weights` (equal and fixed, or
# with `beta` dynamic, dw_casscf_reference's sech^2 weights, from equal),
# its roots the lowest singlets over its orbitals, densely.
BETA = 3.0
MULTI_CASES = {
    "h2o_skew_631g_cas44_sa2": {
        "molecule": "water_skew",
        "basis": "6-31g.json",
        "aux": AUX[0],
        "cas": (4, 4),
        "weights": [0.5, 0.5],
        "nfrozen": 0,
    },
    "h2o_skew_631g_cas44_sa2_dw": {
        "molecule": "water_skew",
        "basis": "6-31g.json",
        "aux": AUX[0],
        "cas": (4, 4),
        "weights": [0.5, 0.5],
        "beta": BETA,
        "nfrozen": 0,
    },
    "h2o_skew_631g_cas44_sa2_fc": {
        "molecule": "water_skew",
        "basis": "6-31g.json",
        "aux": AUX[0],
        "cas": (4, 4),
        "weights": [0.5, 0.5],
        "nfrozen": 1,
    },
    "lih_631g_cas22_sa3": {
        "molecule": "lih",
        "basis": "6-31g.json",
        "aux": "def2-universal-JKFIT",
        "cas": (2, 2),
        "weights": [1 / 3, 1 / 3, 1 / 3],
        "nfrozen": 0,
    },
    "lih_631g_cas22_sa3_dw": {
        "molecule": "lih",
        "basis": "6-31g.json",
        "aux": "def2-universal-JKFIT",
        "cas": (2, 2),
        "weights": [1 / 3, 1 / 3, 1 / 3],
        "beta": BETA,
        "nfrozen": 0,
    },
}
MULTI_SMALLEST = "h2o_skew_631g_cas44_sa2"
MULTI_MANIFEST_FILE = "caspt2_multistate.json"

# The open shells, docs/caspt2.md "Open shells": spin-free, the
# reference at M_S = S, its RDMs spin-summed, the Fock spin-averaged. Laid
# out as CASES and MULTI_CASES, each in its own document. NH2 (scf_reference's
# AMIDOGEN, 2B1) and CH2 (its METHYLENE, 3B1, skewed), C1.
OPEN_CASES = {
    "nh2_631g_cas33_casscf": ("nh2", "6-31g.json", (3, 3), "casscf", 0),
    "ch2_631g_cas44_casscf": ("ch2", "6-31g.json", (4, 4), "casscf", 0),
}
OPEN_SMALLEST = "nh2_631g_cas33_casscf"
OPEN_MANIFEST_FILE = "caspt2_open_shell.json"
OPEN_MULTI_CASES = {
    "lih_cation_631g_cas12_sa2": {
        "molecule": "lih_cation",
        "basis": "6-31g.json",
        "aux": "def2-universal-JKFIT",
        "cas": (1, 2),
        "weights": [0.5, 0.5],
        "nfrozen": 0,
    },
}
OPEN_MULTI_MANIFEST_FILE = "caspt2_open_shell_multistate.json"
# The random roots: a multistate case's committed roots each plus
# RANDOM_ROOTS_NOISE times a seeded random singlet, orthonormalized, over
# its committed h1 and b: not eigenstates of its Hamiltonian, near enough
# to them to meet no intruder. Through XMS unshifted, each class's C_IJ
# recorded. The roots are drawn once and committed: a regeneration reads
# them back.
RANDOM_ROOTS_CASES = {"h2o_skew_631g_cas44_random2": "h2o_skew_631g_cas44_sa2"}
RANDOM_ROOTS_SEED = 6717
RANDOM_ROOTS_NOISE = 0.3
RANDOM_ROOTS_MANIFEST_FILE = "caspt2_random_roots.json"
# The per-class couplings' sum against the whole C_IJ: one sum's rounding.
ZERO_SUM = 1e-14
# The forms each multistate case runs: (form, zeta). RMS reads no zeta.
FORMS = {
    "xms": ("xms", None),
    "xdw50": ("xdw", 50.0),
    "xdw5": ("xdw", 5.0),
    "rms": ("rms", None),
}

# The eight classes, in the milestone's order, with Molcas's letter: the
# kinds of their labels (c core, v virtual, a active), and per function the
# operator pair E_pq E_rs (outer, inner) as label positions, inner applied
# first. Sir carries two functions a label, its axis k (third) choosing,
# the functions in that order (`functions`).
CLASSES = {
    "Sijrs": ("H", "ccvv", [((2, 0), (3, 1))]),  # E_ri E_sj, (i, j, r, s)
    "Sijr": ("E", "ccva", [((3, 0), (2, 1))]),  # E_ti E_rj, (i, j, r, t)
    "Srsi": ("G", "vvca", [((0, 2), (1, 3))]),  # E_ri E_st, (r, s, i, t)
    "Srs": ("F", "vvaa", [((0, 2), (1, 3))]),  # E_rt E_su, (r, s, t, u)
    "Sij": ("B", "ccaa", [((2, 0), (3, 1))]),  # E_ti E_uj, (i, j, t, u)
    # E_ri E_tu (k = 0) and E_ti E_ru (k = 1), (i, r, k, t, u)
    "Sir": ("D", "cvaa", [((1, 0), (2, 3)), ((2, 0), (1, 3))]),
    "Sr": ("C", "vaaa", [((0, 1), (2, 3))]),  # E_rt E_uv, (r, t, u, v)
    "Si": ("A", "caaa", [((1, 0), (2, 3))]),  # E_ti E_uv, (i, t, u, v)
}
# The class pairs a Fock block couples (the rest are zero, a gate).
COUPLINGS = {
    "f_it": [
        ("Si", "Sij"),
        ("Sr", "Sir"),
        ("Sir", "Sijr"),
        ("Srs", "Srsi"),
        ("Srsi", "Sijrs"),
    ],
    "f_ta": [
        ("Sr", "Srs"),
        ("Si", "Sir"),
        ("Sir", "Srsi"),
        ("Sij", "Sijr"),
        ("Sijr", "Sijrs"),
    ],
    "f_ia": [("Si", "Sijr"), ("Sr", "Srsi"), ("Sir", "Sijrs")],
}
# Each case's one nonzero value of each shift (hartree).
SHIFTS = {"real": 0.2, "imaginary": 0.2, "ipea": 0.25}

# Seeds: the active rotation of the invariance gate, the random CI and
# orbital rotation of a "random" case, the probe amplitudes.
ROTATION_SEED = 4699
RANDOM_SEED = 4700
PROBE_SEED = 4701
# A "random" case's orbital rotation, exp(K), K's entries uniform in
# [-RANDOM_STEP, RANDOM_STEP] (antisymmetrized).
RANDOM_STEP = 0.01
# Its CI: the DF-CASSCF's vector plus RANDOM_CI times a random unit singlet,
# normalized. A random singlet alone sits far above the ground state, where
# the coupled first-order equation nears a pole and its rounding passes the
# invariance bar (9e-9 hartree at CAS(4,4)).
RANDOM_CI = 0.1

# The gates (hartree). The total over an active rotation: the rounding of
# the solve (the issue's bar); every energy without IPEA, uncoupled too.
INVARIANCE = 1e-10
# CAS(0,0)'s total against PySCF's DF-MP2 over the same fit.
MP2 = 1e-10
# H0's asymmetry, and the reference energy and E0 in determinants against
# PySCF's CASCI energy over the same integrals and sum f D.
SYMMETRY = 1e-12
REFERENCE = 1e-10
E0 = 1e-12
# The metric between classes, H0 between classes no Fock block couples, and
# the CAS-space part projected off: exact zeros, so round-off at most.
ZERO = 1e-14
# The multistate gates: XDW at zeta = 0 against XMS at equal weights, in
# H_eff (the same Fock, other arithmetic); XMS's eigenvalues under a seeded
# rotation of the input roots (the coupled solve's rounding, the issue's
# bar); one state through the multistate path against the single-state
# oracle; the state average's CI solver's roots over the polished orbitals
# against the dense ones; the dynamic weights
# against the function of the final roots.
XDW_XMS = 1e-10
XMS_ROTATION = 1e-9
ONE_STATE = 1e-12
# The open-shell path on a closed-shell case's committed inputs against its
# committed energies: the same arithmetic over the same arrays.
CLOSED_PATH = 1e-12
ROOTS = 1e-8
WEIGHTS = 1e-9
# The spin penalty (hartree) of the state average's CI solver.
SPIN_SHIFT = 2.0
# The seed of the multistate rotation gate's n x n rotation.
MODEL_SEED = 4703
# The kept range's floor (PC-NEVPT2's cut, docs/nevpt2.md "SC and PC").
EPS = numpy.finfo(float).eps
FLOOR = 1e-13
# OpenMolcas's cut, an IPEA run's (sbdiag_ser.F90, docs/caspt2.md "IPEA"):
# a function whose metric diagonal is at or under THRSHN (ThrsHN) is
# dropped, and the diagonal-scaled metric's eigenvalues at or under
# THRSHS (ThrsHS) are cut.
THRSHN = 1e-10
THRSHS = 1e-8
# The coupled solve: dense up to DENSE amplitudes, MINRES past it to a
# relative residual of SOLVE_RTOL, its measured residual a gate at
# COUPLED_RESIDUAL (the energy's error is the residual squared over the
# least denominator, far under every bar).
DENSE = 6000
SOLVE_RTOL = 1e-13
COUPLED_RESIDUAL = 1e-11
# Functions a chunk of F Phi holds at once.
CHUNK = 512
# Each oracle pass's own gates.
STATE_BARS = {
    "e0_determinants": E0,
    "h0_symmetry": SYMMETRY,
    "cross_class_metric": ZERO,
    "uncoupled_h0": ZERO,
    "cas_projection": ZERO,
    "reference_energy": REFERENCE,
    "coupled_residual": COUPLED_RESIDUAL,
}


# --------------------------------------------------------------- strings


class Strings:
    """One spin's strings over m correlated orbitals (core, active,
    virtual), each a bitmask, at most two core holes and two virtual
    electrons; and E^sigma_pq on them, a sparse matrix per (p, q), the
    sign the creation operators' ascending order gives (PySCF's)."""

    def __init__(self, nc: int, na: int, nv: int, n: int):
        self.m = nc + na + nv
        full = (1 << nc) - 1
        out = []
        for h in range(min(2, nc) + 1):
            for p in range(min(2, nv) + 1):
                k = n - (nc - h) - p
                if not 0 <= k <= na:
                    continue
                for holes in itertools.combinations(range(nc), h):
                    core = full & ~sum(1 << i for i in holes)
                    for act in itertools.combinations(range(na), k):
                        a = sum(1 << (nc + t) for t in act)
                        for virt in itertools.combinations(range(nv), p):
                            out.append(core | a | sum(1 << (nc + na + r) for r in virt))
        self.strings = out
        self.n = len(out)
        self.index = {s: k for k, s in enumerate(out)}
        self.cas = [
            k for k, s in enumerate(out) if s & full == full and s >> (nc + na) == 0
        ]
        self.excitation = self.excitations()

    def excitations(self) -> dict:
        m, index = self.m, self.index
        entries = {(p, q): ([], [], []) for p in range(m) for q in range(m)}
        for k, s in enumerate(self.strings):
            for q in range(m):
                if not s >> q & 1:
                    continue
                removed = s ^ (1 << q)
                sign_q = (s & ((1 << q) - 1)).bit_count()
                for p in range(m):
                    if removed >> p & 1:
                        continue
                    target = index.get(removed | (1 << p))
                    if target is None:
                        continue
                    sign = sign_q + (removed & ((1 << p) - 1)).bit_count()
                    rows, cols, data = entries[(p, q)]
                    rows.append(target)
                    cols.append(k)
                    data.append(-1.0 if sign & 1 else 1.0)
        shape = (self.n, self.n)
        return {
            key: sparse.csr_matrix((d, (r, c)), shape=shape)
            for key, (r, c, d) in entries.items()
        }

    def one_body(self, f: numpy.ndarray):
        """sum_pq f_pq E^sigma_pq."""
        out = sparse.csr_matrix((self.n, self.n))
        for (p, q), e in self.excitation.items():
            if f[p, q] != 0.0 and e.nnz:
                out = out + f[p, q] * e
        return out.tocsr()


class Space:
    """The determinants: an alpha and a beta `Strings`, nc + nelec[0] and
    nc + nelec[1] electrons, a state a sparse (alpha, beta) matrix. A closed
    shell's two spins are two equal `Strings`, so its arithmetic is the
    open shell's at N_alpha = N_beta."""

    def __init__(self, nc: int, na: int, nv: int, nelec: tuple[int, int]):
        self.alpha = Strings(nc, na, nv, nc + nelec[0])
        self.beta = Strings(nc, na, nv, nc + nelec[1])
        self.m = self.alpha.m
        self.shape = (self.alpha.n, self.beta.n)
        # A flat index is alpha * n + beta (`flat`).
        self.n = self.beta.n

    def one_body(self, f: numpy.ndarray) -> tuple:
        """sum_pq f_pq E^sigma_pq, each spin's."""
        return self.alpha.one_body(f), self.beta.one_body(f)

    def apply(self, p: int, q: int, c):
        """E_pq C, both spins: E^a C + C E^b^T (E_pq^T = E_qp)."""
        return self.alpha.excitation[(p, q)] @ c + c @ self.beta.excitation[(q, p)]


def flat(c, n: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """A state's (alpha * n + beta, value) pairs, n the beta count."""
    c = c.tocoo()
    return c.row.astype(numpy.int64) * n + c.col, c.data


# --------------------------------------------------------------- inputs


def fock(h: numpy.ndarray, b: numpy.ndarray, d: numpy.ndarray) -> numpy.ndarray:
    """The generalized Fock f_pq = h_pq + sum_rs D_rs [(pq|rs) - 1/2 (ps|rq)]."""
    j = numpy.einsum("Qpq,Qrs,rs->pq", b, b, d, optimize=True)
    k = numpy.einsum("Qps,Qrq,rs->pq", b, b, d, optimize=True)
    return h + j - 0.5 * k


def density(ci: numpy.ndarray, ncore: int, nact: int, nmo: int, nelec) -> numpy.ndarray:
    """The spin-summed dm1 of `ci` (`nelec` its active (alpha, beta))."""
    d = numpy.zeros((nmo, nmo))
    d[numpy.arange(ncore), numpy.arange(ncore)] = 2.0
    if nact:
        a = slice(ncore, ncore + nact)
        d[a, a] = fci.direct_spin1.make_rdm1(ci, nact, tuple(nelec))
    return d


def nelec_of(ref: dict) -> tuple[int, int]:
    """A reference's active (alpha, beta) electron counts."""
    return tuple(ref["nelecas"])


def nelec_spin(nelec) -> float:
    """S(S+1) at 2S = N_alpha - N_beta."""
    two_s = nelec[0] - nelec[1]
    return two_s * (two_s + 2) / 4


def canonical(ref: dict, d: numpy.ndarray | None = None) -> dict:
    """The reference with its core and virtual orbitals over the
    generalized Fock's eigenvectors, each ascending (the active ones and
    the CI as given): h, B, the MO coefficients and f rotated with them.
    The Fock is that of `d` (the reference's own density when None), and
    `fock` in the result is too."""
    nc, na = ref["ncore"], ref["nact"]
    nmo = ref["h"].shape[0]
    if d is None:
        d = density(ref["ci"], nc, na, nmo, nelec_of(ref))
    f = fock(ref["h"], ref["b"], d)
    u = numpy.eye(nmo)
    for block in (slice(0, nc), slice(nc + na, nmo)):
        _, u[block, block] = numpy.linalg.eigh(f[block, block])
    out = dict(ref)
    out["h"] = u.T @ ref["h"] @ u
    out["b"] = numpy.einsum("Qpq,pr,qs->Qrs", ref["b"], u, u, optimize=True)
    out["mo"] = ref["mo"] @ u
    # d is 2 on the core, 0 on the virtuals and zero between the blocks,
    # so u leaves it unchanged.
    out["fock"] = fock(out["h"], out["b"], d)
    return out


def rotated_active(ref: dict, seed: int) -> dict:
    """The reference with its active orbitals mixed by a seeded orthogonal
    rotation, the CI carried along (`fci.addons.transform_ci`)."""
    nc, na = ref["ncore"], ref["nact"]
    rng = numpy.random.default_rng(seed)
    u_act, _ = numpy.linalg.qr(rng.standard_normal((na, na)))
    u = numpy.eye(ref["h"].shape[0])
    u[nc : nc + na, nc : nc + na] = u_act
    out = dict(ref)
    out["h"] = u.T @ ref["h"] @ u
    out["b"] = numpy.einsum("Qpq,pr,qs->Qrs", ref["b"], u, u, optimize=True)
    out["mo"] = ref["mo"] @ u
    out["ci"] = addons.transform_ci(ref["ci"], nelec_of(ref), u_act)
    return out


# --------------------------------------------------------------- the oracle


def oracle(
    ref: dict,
    probes: dict | None = None,
    fock_density: numpy.ndarray | None = None,
    others: tuple = (),
    active_fock=None,
    kept=None,
) -> dict:
    """The determinant-space CASPT2 of one canonical reference: its Fock,
    E0, each class's functions, metric, H0 and right-hand side, and the
    solutions at every shift. `probes` (class -> label-shaped amplitudes)
    are taken through each coupled pair's H0 block. H0's Fock is that of
    `fock_density` (the state's own density when None); E0 is <0|F|0>.
    For each CI vector of `others` (over the same active space), its
    <J|H|0> and Phi^T H|J>, the raw right-hand side of the coupling
    <J|H|Psi1> (the multistate forms). `active_fock`, when given, maps that
    Fock to the one H0 and E0 are over (RASPT2's F', f_tu zeroed between
    RAS subspaces: `raspt2_reference.py`). `kept`, when given, maps the
    `Space` to the (alpha, beta) mask of the determinants a class function
    keeps, the rest cut before its metric is made; H|0> is never cut (the
    core-refilling functions of a core-excited reference:
    `hexs_reference.py`)."""
    h, b, ci = ref["h"], ref["b"], ref["ci"]
    nc_all, na, nf = ref["ncore"], ref["nact"], ref["nfrozen"]
    nmo = h.shape[0]
    nc, nv = nc_all - nf, nmo - nc_all - na
    m = nmo - nf
    nelec = nelec_of(ref)
    d_full = density(ci, nc_all, na, nmo, nelec)
    f = fock(h, b, d_full if fock_density is None else fock_density)
    if active_fock is not None:
        f = active_fock(f)
    e0 = float(numpy.einsum("pq,pq", f, d_full))
    corr = slice(nf, nmo)
    fz = slice(0, nf)

    # The frozen orbitals as a field: heff, their energy and their Fock.
    heff = h + (
        2 * numpy.einsum("Qpq,Qkk->pq", b, b[:, fz, fz])
        - numpy.einsum("Qpk,Qkq->pq", b[:, :, fz], b[:, fz, :])
    )
    e_frozen = float(numpy.trace(h[fz, fz] + heff[fz, fz]))
    f_frozen = 2.0 * float(numpy.trace(f[fz, fz]))
    hc, bc, fc = heff[corr, corr], b[:, corr, corr], f[corr, corr]
    g = numpy.einsum("Qpq,Qrs->pqrs", bc, bc, optimize=True)

    assert ref["nelectron"] == 2 * nc_all + sum(nelec), "the electron count"
    space = Space(nc, na, nv, nelec)
    n, shape = space.n, space.shape
    side = None if kept is None else kept(space)
    c0 = embed(space, ci, nc, na, nelec)
    f_a, f_b = space.one_body(fc)
    fc0 = f_a @ c0 + c0 @ f_b.T
    e0_det = float((c0.multiply(fc0)).sum()) + f_frozen

    hprime = hc - 0.5 * numpy.einsum("prrq->pq", g)
    singles, hc0 = apply_h(space, c0, hprime, g)
    e_ref = float(c0.multiply(hc0).sum()) + e_frozen + ref["e_nuc"]
    h_others = [
        (c, apply_h(space, c, hprime, g)[1])
        for c in (embed(space, x, nc, na, nelec) for x in others)
    ]

    # The functions, class by class, in label order.
    ranges = {"c": range(nc), "a": range(nc, nc + na), "v": range(nc + na, m)}
    dims = {"c": nc, "a": na, "v": nv}
    dm1 = numpy.diag(d_full[corr, corr])
    cas_a, cas_b = numpy.array(space.alpha.cas), numpy.array(space.beta.cas)
    labels, phis, ipea_weight = {}, [], []
    removed = 0.0
    for name in CLASSES:
        labels[name] = label_shape(name, dims)
        for label, (op_out, op_in) in functions(name, ranges):
            (p, q), (r, s) = [(label[x], label[y]) for x, y in (op_out, op_in)]
            phi = space.apply(p, q, singles[(r, s)]).tocoo()
            # Projected off the CAS space (exactly zero there: every
            # function carries an external index).
            on_cas = numpy.isin(phi.row, cas_a) & numpy.isin(phi.col, cas_b)
            removed = max(removed, float(numpy.abs(phi.data[on_cas]).max(initial=0)))
            on = ~on_cas
            if side is not None:
                on &= side[phi.row, phi.col]
            phis.append(
                flat(
                    sparse.csr_matrix(
                        (phi.data[on], (phi.row[on], phi.col[on])),
                        shape=shape,
                    ),
                    n,
                )
            )
            # OpenMolcas's: gamma_tt for a label created into (role 0,
            # E_pq's p), 2 - gamma_tt for one annihilated from.
            ipea_weight.append(
                sum(
                    0.5 * dm1[x] if role == 0 else 0.5 * (2.0 - dm1[x])
                    for pair in ((p, q), (r, s))
                    for role, x in enumerate(pair)
                    if nc <= x < nc + na
                )
            )
    rows_all = numpy.unique(numpy.concatenate([c[0] for c in phis]))

    def restricted(idx, val):
        """The pairs on rows_all, as its positions."""
        pos = numpy.minimum(numpy.searchsorted(rows_all, idx), rows_all.size - 1)
        keep = rows_all[pos] == idx
        return pos[keep], val[keep]

    def matrix(cols_in) -> sparse.csc_matrix:
        r, c, v = [], [], []
        for k, (idx, val) in enumerate(cols_in):
            pos, kept = restricted(idx, val)
            r.append(pos)
            c.append(numpy.full(pos.size, k))
            v.append(kept)
        return sparse.csc_matrix(
            (numpy.concatenate(v), (numpy.concatenate(r), numpy.concatenate(c))),
            shape=(rows_all.size, len(cols_in)),
        )

    phi_m = matrix(phis)
    phi_t = phi_m.T.tocsr()
    s_raw = (phi_t @ phi_m).tocsr()
    # H0 = Phi^T F Phi, F Phi a chunk of columns at a time, each cut to the
    # functions' rows at once (F Phi's other rows meet no function).
    chunks = []
    for start in range(0, len(phis), CHUNK):
        f_cols = []
        for idx, val in phis[start : start + CHUNK]:
            phi = sparse.csr_matrix((val, (idx // n, idx % n)), shape=shape)
            f_cols.append(flat(f_a @ phi + phi @ f_b.T, n))
        chunks.append(phi_t @ matrix(f_cols))
    h_raw = sparse.hstack(chunks).tocsr() + f_frozen * s_raw
    hc0_flat = numpy.zeros(rows_all.size)
    pos, val = restricted(*flat(hc0, n))
    hc0_flat[pos] = val
    v_raw = phi_t @ hc0_flat
    coupling_rhs = []
    for c, hc in h_others:
        flat_hc = numpy.zeros(rows_all.size)
        pos, val = restricted(*flat(hc, n))
        flat_hc[pos] = val
        coupling_rhs.append(
            {"h": float(c.multiply(hc0).sum()), "phi_h": phi_t @ flat_hc}
        )

    h_sym = 0.5 * (h_raw + h_raw.T)
    slices, start = {}, 0
    for name in CLASSES:
        size = int(numpy.prod(labels[name]))
        slices[name] = slice(start, start + size)
        start += size
    coupled = {frozenset(p) for pairs in COUPLINGS.values() for p in pairs}
    cross_s, cross_h = 0.0, 0.0
    for x, y in itertools.combinations(CLASSES, 2):
        cross_s = max(cross_s, peak(s_raw[slices[x], slices[y]]))
        if frozenset((x, y)) not in coupled:
            cross_h = max(cross_h, peak(h_sym[slices[x], slices[y]]))

    a_raw = (h_sym - e0 * s_raw).tocsr()
    a_raw.sum_duplicates()
    a_raw.sort_indices()
    ipea_terms = ipea_matrix(s_raw, numpy.array(ipea_weight), slices, labels)
    out = {
        "fock": f,
        "e0": e0,
        "e_ref": e_ref,
        "labels": labels,
        "slices": slices,
        "s_raw": s_raw,
        "h_raw": h_sym,
        "v_raw": v_raw,
        "counts": {k: int(numpy.prod(labels[k])) for k in CLASSES},
        "others": coupling_rhs,
        "space": space,
        # Phi, a function a column over the determinants `rows` (`flat`'s).
        "functions": phi_m,
        "rows": rows_all,
        "checks": {
            "e0_determinants": abs(e0_det - e0),
            "h0_symmetry": peak(h_raw - h_raw.T),
            "cross_class_metric": float(cross_s),
            "uncoupled_h0": float(cross_h),
            "cas_projection": removed,
        },
    }
    basis = class_bases(a_raw, s_raw, slices)
    plain = solve(basis, v_raw, slices)
    ipea = class_bases(
        with_ipea(a_raw, SHIFTS["ipea"] * ipea_terms),
        s_raw,
        slices,
        labels if SHIFTS["ipea"] else None,
    )
    out["solutions"] = {
        "none": plain,
        "real": solve(basis, v_raw, slices, real=SHIFTS["real"]),
        "imaginary": solve(basis, v_raw, slices, imaginary=SHIFTS["imaginary"]),
        "ipea": solve(ipea, v_raw, slices),
    }
    ipea_zero = class_bases(with_ipea(a_raw, 0.0 * ipea_terms), s_raw, slices)
    zeros = {
        "real": solve(basis, v_raw, slices, real=0.0),
        "imaginary": solve(basis, v_raw, slices, imaginary=0.0),
        "ipea": solve(ipea_zero, v_raw, slices),
    }
    out["checks"]["zero_shift_bitwise"] = all(
        energies(z) == energies(plain) for z in zeros.values()
    )
    if not out["checks"]["zero_shift_bitwise"]:
        print({k: energies(z)[0] - energies(plain)[0] for k, z in zeros.items()})
    if probes is not None:
        out["sigma"] = {}
        for pairs in COUPLINGS.values():
            for x, y in pairs:
                for bra, ket in ((x, y), (y, x)):
                    block = h_sym[slices[bra], slices[ket]]
                    sigma = block @ probes[ket].ravel()
                    out["sigma"][(bra, ket)] = sigma.reshape(labels[bra])
    return out


def embed(space: Space, ci: numpy.ndarray, nc: int, na: int, nelec):
    """An active CI vector (PySCF's strings, `nelec` its (alpha, beta)) as
    a state over `space`'s (alpha, beta) strings, the correlated core
    doubly occupied."""
    c0 = sparse.lil_matrix(space.shape)
    if na:
        act_a, act_b = (
            [
                spin.index[((1 << nc) - 1) | (x << nc)]
                for x in fci.cistring.make_strings(range(na), k)
            ]
            for spin, k in zip((space.alpha, space.beta), nelec, strict=True)
        )
        for x, ia in enumerate(act_a):
            for y, ib in enumerate(act_b):
                c0[ia, ib] = ci[x, y]
    else:
        ((only_a,), (only_b,)) = space.alpha.cas, space.beta.cas
        c0[only_a, only_b] = 1.0
    return c0.tocsr()


def apply_h(space: Space, c0, hprime: numpy.ndarray, g: numpy.ndarray):
    """E_pq|c> for every (p, q), and H|c> = sum_pq h'_pq E_pq|c> + 1/2
    sum_pq E_pq W_pq, W_pq = sum_rs (pq|rs) E_rs|c>, h' = heff - 1/2
    sum_r (pr|rq)."""
    n, m = space.n, space.m
    singles = {(p, q): space.apply(p, q, c0) for p in range(m) for q in range(m)}
    keys = list(singles)
    support = numpy.unique(numpy.concatenate([flat(singles[k], n)[0] for k in keys]))
    y = numpy.zeros((support.size, len(keys)))
    for col, k in enumerate(keys):
        idx, val = flat(singles[k], n)
        y[numpy.searchsorted(support, idx), col] = val
    w = y @ g.reshape(m * m, m * m).T
    rows, cols = support // n, support % n
    hc0 = sparse.csr_matrix(space.shape)
    for col, (p, q) in enumerate(keys):
        hc0 = hc0 + hprime[p, q] * singles[(p, q)]
        wpq = sparse.csr_matrix((w[:, col], (rows, cols)), shape=space.shape)
        hc0 = hc0 + 0.5 * space.apply(p, q, wpq)
    return singles, hc0


# The paired classes (OpenMolcas's H, E, G, F, B): each function and its
# like-external-swapped partner span the class's + and - functions, its two
# like externals the label's first two axes.
PAIRED = ("Sijrs", "Sijr", "Srsi", "Srs", "Sij")


def ipea_matrix(s_raw, weight: numpy.ndarray, slices: dict, shapes: dict):
    """IPEA's term per unit eps in the raw labels: 1/2 s_P S_PQ (`weight`
    the 1/2 s_P) for P and every Q of its +- tuple, Q = P included.

    OpenMolcas adds 1/2 eps s_P S_+-(PP) on each +- block's own diagonal
    (mkbf.F90's BFP and BFM with SDP and SDM; mkbb, mkbe, mkbg, mkbh the
    same): over the raw labels that is S_PQ between every two labels whose
    functions are X or Y of the tuple's X +- Y, X and Y the like externals
    swapped (and, where the other two axes are alike too, Srs's, Sij's and
    Sijrs's duplicates E_pq E_rs = E_rs E_pq). s_P is the same across a
    tuple, so the term is symmetric. Every other class, Sir's two blocks
    among them (mkbd.F90's SD(tu) and SD(tu + NAS)), keeps the raw
    diagonal alone."""
    rows, cols = [], []
    for name, part in slices.items():
        kinds = CLASSES[name][1]
        tuples: dict = {}
        for k, label in enumerate(numpy.ndindex(*shapes[name])):
            if name in PAIRED:
                rest = label[2:4]
                key = (
                    tuple(sorted(label[:2])),
                    tuple(sorted(rest)) if kinds[2] == kinds[3] else rest,
                )
            else:
                key = label
            tuples.setdefault(key, []).append(part.start + k)
        for members in tuples.values():
            r, c = numpy.meshgrid(members, members, indexing="ij")
            rows.append(r.ravel())
            cols.append(c.ravel())
    rows = numpy.concatenate(rows) if rows else numpy.zeros(0, dtype=int)
    cols = numpy.concatenate(cols) if cols else numpy.zeros(0, dtype=int)
    values = weight[rows] * numpy.asarray(s_raw[rows, cols]).ravel()
    terms = sparse.csr_matrix((values, (rows, cols)), shape=s_raw.shape)
    return 0.5 * (terms + terms.T)


def with_ipea(a_raw, terms):
    """a_raw plus IPEA's `terms`, inside a_raw's stored structure (a term
    sits where S does, so a zero IPEA is the unshifted arithmetic,
    bitwise)."""
    return (a_raw + terms).tocsr()


def peak(m) -> float:
    """A sparse matrix's largest magnitude, 0 when it holds none."""
    return float(abs(m).max()) if m.nnz else 0.0


def label_shape(name: str, dims: dict) -> tuple[int, ...]:
    """A class's label shape, `dims` each kind's orbital count."""
    _, kinds, variants = CLASSES[name]
    shape = [dims[k] for k in kinds]
    if len(variants) > 1:
        shape.insert(2, len(variants))
    return tuple(shape)


def functions(name: str, ranges: dict):
    """A class's (label, operator pair) per function, in its label shape's
    row-major order: Sir's variant axis k at its axis 2, so its (i, r, k,
    t, u) is the functions' order too, and every array of it, reshaped to
    the labels, is laid out as the README states."""
    _, kinds, variants = CLASSES[name]
    axes = [ranges[k] for k in kinds]
    if len(variants) == 1:
        for label in itertools.product(*axes):
            yield label, variants[0]
        return
    for index in itertools.product(*axes[:2], range(len(variants)), *axes[2:]):
        yield index[:2] + index[3:], variants[index[2]]


def kept_basis(block: numpy.ndarray) -> numpy.ndarray:
    """A metric block's kept range, X = V sigma^-1/2 over the eigenvalues
    above PC-NEVPT2's cut (empty when none is positive)."""
    values, vectors = numpy.linalg.eigh(0.5 * (block + block.T))
    top = values.max(initial=0.0)
    if top <= 0.0:
        return numpy.zeros((block.shape[0], 0))
    cut = max(FLOOR, 100 * EPS * numpy.sqrt(block.shape[0])) * top
    keep = values > cut
    return vectors[:, keep] / numpy.sqrt(values[keep])


def blockwise(matrix, transform) -> tuple[sparse.csr_matrix, numpy.ndarray]:
    """`transform` over each connected block of `matrix`: the sparse
    block-diagonal result and, per column, what transform returns beside."""
    if matrix.shape[0] == 0:
        return sparse.csr_matrix((0, 0)), numpy.zeros(0)
    count, label = csgraph.connected_components(matrix != 0, directed=False)
    r, c, v, extra = [], [], [], []
    col = 0
    for k in range(count):
        idx = numpy.flatnonzero(label == k)
        x, side = transform(matrix[idx][:, idx].toarray())
        rr, cc = numpy.meshgrid(idx, col + numpy.arange(x.shape[1]), indexing="ij")
        r.append(rr.ravel())
        c.append(cc.ravel())
        v.append(x.ravel())
        extra.append(side)
        col += x.shape[1]
    shape = (matrix.shape[0], col)
    if not r:
        return sparse.csr_matrix(shape), numpy.zeros(0)
    out = sparse.csr_matrix(
        (numpy.concatenate(v), (numpy.concatenate(r), numpy.concatenate(c))),
        shape=shape,
    )
    return out, numpy.concatenate(extra)


def scaled_basis(block: numpy.ndarray) -> numpy.ndarray:
    """OpenMolcas's kept range of a metric block (sbdiag_ser.F90): the
    block scaled by its diagonal, a function at or under THRSHN scaled by
    0, X = D^-1/2 V mu^-1/2 over the scaled eigenvalues mu above THRSHS."""
    diag = numpy.diag(block).copy()
    scale = numpy.zeros_like(diag)
    passes = diag > THRSHN
    scale[passes] = 1.0 / numpy.sqrt(diag[passes])
    scaled = scale[:, None] * block * scale[None, :]
    values, vectors = numpy.linalg.eigh(0.5 * (scaled + scaled.T))
    keep = values > THRSHS
    return scale[:, None] * vectors[:, keep] / numpy.sqrt(values[keep])


def pm_functions(name: str, shape: tuple) -> list:
    """OpenMolcas's +- functions of a paired class over its raw labels
    (mkbb/mkbe/mkbf/mkbg.F90): per block (its like external pair, p >= q,
    the other externals, and the sign) the columns {raw index: coefficient}
    of X +- Y, X and Y the like externals swapped; Srs's and Sij's over
    their active pairs t >= u (the - block t > u), the - block only where
    the like externals differ."""
    index = {label: k for k, label in enumerate(numpy.ndindex(*shape))}
    blocks: dict = {}
    for label in numpy.ndindex(*shape):
        p, q, rest = label[0], label[1], label[2:]
        if p < q:
            continue
        swapped = index[(q, p, *rest)]
        if name in ("Srs", "Sij"):
            t, u = rest
            if t < u:
                continue
            key, minus = (p, q), p != q and t != u
        else:
            key, minus = (p, q, *rest[:-1]), p != q
        plus = {index[label]: 1.0}
        plus[swapped] = plus.get(swapped, 0.0) + 1.0
        blocks.setdefault((*key, "+"), []).append(plus)
        if minus:
            blocks.setdefault((*key, "-"), []).append(
                {index[label]: 1.0, swapped: -1.0}
            )
    return list(blocks.values())


def molcas_range(s, name: str, shape: tuple) -> sparse.csc_matrix:
    """A class's kept range at OpenMolcas's cut: each +- block of a paired
    class (PAIRED but Sijrs, which has no active label), each connected
    block of the raw metric of the rest, at `scaled_basis`."""
    if name not in PAIRED or name == "Sijrs":
        x, _ = blockwise(s, lambda blk: (scaled_basis(blk), numpy.zeros(0)))
        return x.tocsc()
    r, c, v = [], [], []
    col = 0
    for columns in pm_functions(name, shape):
        rows = sorted({i for column in columns for i in column})
        at = {i: k for k, i in enumerate(rows)}
        coefficients = numpy.zeros((len(rows), len(columns)))
        for j, column in enumerate(columns):
            for i, value in column.items():
                coefficients[at[i], j] = value
        block = s[rows][:, rows].toarray()
        x = coefficients @ scaled_basis(coefficients.T @ block @ coefficients)
        rr, cc = numpy.meshgrid(rows, col + numpy.arange(x.shape[1]), indexing="ij")
        r.append(rr.ravel())
        c.append(cc.ravel())
        v.append(x.ravel())
        col += x.shape[1]
    if not r:
        return sparse.csc_matrix((s.shape[0], 0))
    return sparse.csc_matrix(
        (numpy.concatenate(v), (numpy.concatenate(r), numpy.concatenate(c))),
        shape=(s.shape[0], col),
    )


def class_bases(a_raw, s_raw, slices, shapes: dict | None = None) -> dict:
    """Each class's basis (the metric's kept range, then H0 - E0 S's
    eigenvectors there) and denominators, and A over all of them. The
    range is PC-NEVPT2's cut, or with `shapes` (each class's label shape;
    an IPEA run's) OpenMolcas's (`molcas_range`)."""
    bases, denominators = [], []
    for name, part in slices.items():
        s = s_raw[part, part]
        if s.shape[0] == 0:
            bases.append(sparse.csc_matrix((0, 0)))
            denominators.append(numpy.zeros(0))
            continue
        if shapes is None:
            x, _ = blockwise(s, lambda blk: (kept_basis(blk), numpy.zeros(0)))
        else:
            x = molcas_range(s, name, shapes[name])
        a = (x.T @ a_raw[part, part] @ x).tocsr()
        a = 0.5 * (a + a.T)

        def diagonal(blk):
            values, vectors = numpy.linalg.eigh(blk)
            return vectors, values

        u, d = blockwise(a, diagonal)
        bases.append((x @ u).tocsc())
        denominators.append(d)
    t_all = sparse.block_diag(bases).tocsc()
    big = (t_all.T @ a_raw @ t_all).tocsc()
    return {
        "bases": bases,
        "denominators": denominators,
        "t_all": t_all,
        "big": 0.5 * (big + big.T),
    }


def solve(basis: dict, v_raw, slices, real=None, imaginary=None) -> dict:
    """Each class's uncoupled energy and the coupled solve over every
    class, in `basis`, at a real or an imaginary shift (None: not
    applied)."""
    bases, denominators = basis["bases"], basis["denominators"]
    uncoupled, corrected_classes = {}, {}
    for name, part, t_basis, d in zip(
        slices, slices.values(), bases, denominators, strict=True
    ):
        v = t_basis.T @ v_raw[part]
        amp = -v / shift(d, real, imaginary)
        uncoupled[name] = float(v @ amp)
        corrected_classes[name] = uncoupled[name] - correction(d, amp, real, imaginary)
    d_all = numpy.concatenate(denominators)
    v_all = basis["t_all"].T @ v_raw
    big = basis["big"] + sparse.diags(shift(d_all, real, imaginary) - d_all)
    amp, residual = coupled(big.tocsr(), -v_all, shift(d_all, real, imaginary))
    total = float(v_all @ amp)
    return {
        "uncoupled": uncoupled,
        "uncoupled_corrected": corrected_classes,
        "total": total,
        "corrected": total - correction(d_all, amp, real, imaginary),
        "norm": float(amp @ amp),
        "residual": residual,
        "kept": {k: int(b.shape[1]) for k, b in zip(slices, bases, strict=True)},
        # null (None) for a class with no kept function: JSON has no inf.
        "least_denominator": {
            k: float(numpy.abs(d).min()) if d.size else None
            for k, d in zip(slices, denominators, strict=True)
        },
        "raw": basis["t_all"] @ amp,
    }


def coupled(big, rhs, diagonal) -> tuple[numpy.ndarray, float]:
    """The coupled equation big y = rhs: dense LAPACK up to DENSE
    amplitudes, MINRES past it (preconditioned by |diagonal|, to a relative
    residual of SOLVE_RTOL); y and its relative residual."""
    if rhs.size == 0:
        return rhs, 0.0
    if rhs.size <= DENSE:
        amp = linalg.solve(big.toarray(), rhs, assume_a="sym")
    else:
        precondition = sparse.diags(1.0 / numpy.abs(diagonal))
        amp, info = sparse_linalg.minres(
            big, rhs, rtol=SOLVE_RTOL, M=precondition, maxiter=10_000
        )
        assert info == 0, f"MINRES stopped at info {info}"
    residual = numpy.linalg.norm(big @ amp - rhs) / numpy.linalg.norm(rhs)
    return amp, float(residual)


def shift(d, real, imaginary):
    if real is not None:
        return d + real
    if imaginary is not None:
        return d + imaginary**2 / d
    return d


def correction(d, amp, real, imaginary) -> float:
    """The shift's first-order effect at the shifted amplitudes (the
    Hylleraas functional's), subtracted from the shifted energy."""
    if real is not None:
        return real * float(amp @ amp)
    if imaginary is not None:
        return imaginary**2 * float(amp @ (amp / d))
    return 0.0


def energies(solution: dict) -> list[float]:
    return [
        solution["total"],
        solution["corrected"],
        *solution["uncoupled"].values(),
        *solution["uncoupled_corrected"].values(),
    ]


# --------------------------------------------------------------- references


@functools.cache
def scf_of(molecule: str, basis: str, aux: str = AUX[0]):
    atoms, unit, group = MOLECULES[molecule]
    charge, two_s = OPEN_SHELLS.get(molecule, (0, 0))
    symbols = {s for s, _ in atoms}
    mol = gto.M(
        atom=[[s, c] for s, c in atoms],
        unit=unit,
        basis=pyscf_basis(basis, symbols),
        symmetry=group or False,
        charge=charge,
        spin=two_s,
        cart=False,
        verbose=0,
    )
    auxbasis = pyscf_basis(AUX_SETS[aux], symbols)
    mf = (scf.ROHF if two_s else scf.RHF)(mol).density_fit(auxbasis=auxbasis)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged, f"{molecule}: the DF-(RO)HF did not converge"
    return mol, auxbasis, mf


def random_singlet(ci_shape, nact: int, nelec, rng) -> numpy.ndarray:
    """A seeded random singlet of the CI space: a normal vector over the
    whole space projected onto the singlets, Q Q^T v, Q the S^2 matrix's
    null space (built densely). The projector is the same whichever
    orthonormal basis of that degenerate eigenspace `eigh` returns, which
    the LAPACK build and its threads choose, so the vector is the
    seed's alone; a combination of Q's columns was not."""
    size = int(numpy.prod(ci_shape))
    s2 = numpy.empty((size, size))
    for k in range(size):
        unit = numpy.zeros(size)
        unit[k] = 1.0
        s2[:, k] = spin_op.contract_ss(unit.reshape(ci_shape), nact, nelec).ravel()
    values, vectors = numpy.linalg.eigh(0.5 * (s2 + s2.T))
    singlets = vectors[:, numpy.abs(values) < 1e-10]
    vector = singlets @ (singlets.T @ rng.standard_normal(size))
    return (vector / numpy.linalg.norm(vector)).reshape(ci_shape)


@functools.cache
def reference(name: str) -> tuple[dict, dict]:
    """A case's canonical reference and its record."""
    molecule, basis, (nelecas, ncas), orbitals, nfrozen = (CASES | OPEN_CASES)[name]
    mol, auxbasis, mf = scf_of(molecule, basis)
    ncore = (mol.nelectron - nelecas) // 2
    # PySCF's split by mol.spin, N_alpha - N_beta = 2S: M_S = S.
    nelec = ((nelecas + mol.spin) // 2, (nelecas - mol.spin) // 2)
    mo = mf.mo_coeff
    record = {"orbitals": orbitals}
    if orbitals in ("casscf", "random"):
        mc = casscf(mf, ncas, nelecas, [1.0])
        assert mc.with_df is mf.with_df, f"{name}: two fitting objects"
        optimize(mc, mc.kernel, mo)
        assert mc.converged, f"{name}: mc1step did not converge"
        mo = mc.mo_coeff
        record["e_casscf"] = float(mc.e_tot)
    if orbitals == "random":
        # No CASCI: its symmetry labelling refuses the rotated orbitals.
        rng = numpy.random.default_rng(RANDOM_SEED)
        k = rng.uniform(-RANDOM_STEP, RANDOM_STEP, (mo.shape[1], mo.shape[1]))
        mo = mo @ linalg.expm(k - k.T)
        noise = random_singlet(mc.ci.shape, ncas, (nelecas // 2,) * 2, rng)
        ci = mc.ci + RANDOM_CI * noise
        ci /= numpy.linalg.norm(ci)
    elif ncas:
        casci = fitted_casci(name, mf, ncas, nelecas, mo)
        check_aux(name, casci, mol, auxbasis)
        residual = refine(casci)
        assert residual < RESIDUAL, f"{name}: the CASCI's residual {residual}"
        record["casci_residual"] = residual
        ci = casci.ci
        assert tuple(casci.nelecas) == nelec, f"{name}: {casci.nelecas}"
        if mol.spin:
            record["spin"] = spin_gate(name, casci, mo, [ci])
    else:
        ci = numpy.ones((1, 1))
    ref = {
        "h": mo.T @ mf.get_hcore() @ mo,
        "b": b_blocks(mf, mo),
        "mo": mo,
        "ci": numpy.asarray(ci),
        "ncore": ncore,
        "nact": ncas,
        "nfrozen": nfrozen,
        "nelectron": mol.nelectron,
        "nelecas": nelec,
        "e_nuc": float(mol.energy_nuc()),
    }
    ref = canonical(ref)
    record |= {
        "molecule": molecule,
        "basis": basis.removesuffix(".json"),
        "aux_basis": AUX[0],
        "ncore": ncore,
        "nfrozen": nfrozen,
        "nact": ncas,
        "nelecas": list(nelec),
        "nvirt": mo.shape[1] - ncore - ncas,
        "naux": int(ref["b"].shape[0]),
        "e_nuc": ref["e_nuc"],
    }
    if mol.spin:
        record |= {"charge": mol.charge, "two_s": mol.spin}
    return ref, record


def pyscf_energy(ref: dict) -> float:
    """The reference's energy by PySCF's CASCI functions over the same
    fitted integrals (the RHF's at CAS(0,0))."""
    nc, na = ref["ncore"], ref["nact"]
    h, b = ref["h"], ref["b"]
    core = slice(0, nc)
    e = ref["e_nuc"] + 2 * numpy.trace(h[core, core])
    e += 2 * numpy.einsum("Qii,Qjj->", b[:, core, core], b[:, core, core])
    e -= numpy.einsum("Qij,Qji->", b[:, core, core], b[:, core, core])
    if na == 0:
        return float(e)
    a = slice(nc, nc + na)
    h1 = h[a, a] + 2 * numpy.einsum("Qpq,Qii->pq", b[:, a, a], b[:, core, core])
    h1 -= numpy.einsum("Qpi,Qiq->pq", b[:, a, core], b[:, core, a])
    h2 = numpy.einsum("Qpq,Qrs->pqrs", b[:, a, a], b[:, a, a])
    nelec = nelec_of(ref)
    return float(e + fci.direct_spin1.energy(h1, h2, ref["ci"], na, nelec))


def mp2_miss(name: str, solution: dict) -> float:
    molecule, basis, *_ = CASES[name]
    _, _, mf = scf_of(molecule, basis)
    pt = dfmp2.DFMP2(mf)
    assert pt.with_df is mf.with_df, f"{name}: DF-MP2 over another fit"
    e_corr, _ = pt.kernel()
    return abs(solution["total"] - float(e_corr))


def summary(solution: dict) -> dict:
    return {
        k: solution[k]
        for k in (
            "uncoupled",
            "uncoupled_corrected",
            "total",
            "corrected",
            "norm",
            "kept",
        )
    }


def case(name: str) -> tuple[dict, dict]:
    """One case's arrays and its manifest record, its gates applied."""
    ref, record = reference(name)
    rng = numpy.random.default_rng(PROBE_SEED)
    dims = {"c": nc_of(ref), "a": ref["nact"]}
    dims["v"] = ref["h"].shape[0] - ref["ncore"] - ref["nact"]
    probes = {k: rng.uniform(-1, 1, label_shape(k, dims)) for k in CLASSES}
    result = oracle(ref, probes)
    checks = state_checks(name, ref, result)
    if ref["nact"]:
        turned = oracle(canonical(rotated_active(ref, ROTATION_SEED)))
        miss = max(
            abs(x - y)
            for kind in ("none", "real", "imaginary")
            for x, y in zip(
                energies(result["solutions"][kind]),
                energies(turned["solutions"][kind]),
                strict=True,
            )
        )
        checks["invariance"] = miss
        ipea = abs(
            result["solutions"]["ipea"]["total"] - turned["solutions"]["ipea"]["total"]
        )
        checks["ipea_rotation_moves"] = ipea
        assert miss < INVARIANCE, f"{name}: an active rotation moves E by {miss}"
        if two_s_of(ref):
            checks |= record.pop("spin")
            checks["ms_component"], checks["ms_component_ipea"] = ms_miss(ref, result)
            assert checks["ms_component"] < INVARIANCE, f"{name}: {checks}"
    else:
        checks["mp2"] = mp2_miss(name, result["solutions"]["none"])
        assert checks["mp2"] < MP2, f"{name}: off DF-MP2 by {checks['mp2']}"
    sol = result["solutions"]
    record |= {
        "functions": result["counts"],
        "labels": {k: list(v) for k, v in result["labels"].items()},
        "e_ref": result["e_ref"],
        "e0": result["e0"],
        "shifts": SHIFTS,
        "energies": {kind: summary(s) for kind, s in sol.items()},
        "least_denominator": sol["none"]["least_denominator"],
        "checks": checks,
    }
    print(f"{name}: E2 {sol['none']['total']:.12f}, checks {checks}")

    arrays = {"fock": result["fock"]}
    if name not in INPUTS_OF:
        arrays |= {"h1": ref["h"], "b": ref["b"], "ci": ref["ci"]}
    for k in CLASSES:
        part = result["slices"][k]
        shape = result["labels"][k]
        arrays[f"rhs_{k}"] = result["v_raw"][part].reshape(shape)
        if 0 in shape:
            continue
        arrays[f"probe_{k}"] = probes[k]
        # The block at the first external tuple whose indices of one kind
        # differ (i, j = 0, 1; r, s = 0, 1): every active label beside it.
        kinds = CLASSES[k][1]
        external = [x for x in kinds if x != "a"]
        if any(
            external.count(x) > {"c": nc_of(ref), "v": record["nvirt"]}[x]
            for x in external
        ):
            continue
        first_tuple, seen = [], {"c": 0, "v": 0}
        for x in external:
            first_tuple.append(seen[x])
            seen[x] += 1
        grid = numpy.arange(int(numpy.prod(shape))).reshape(shape)
        picked = grid[tuple(first_tuple)].ravel()
        for key, raw in (("metric", result["s_raw"]), ("h0", result["h_raw"])):
            arrays[f"{key}_{k}"] = raw[part][:, part][picked][:, picked].toarray()
    for (bra, ket), sigma in result["sigma"].items():
        if sigma.size and probes[ket].size:
            arrays[f"sigma_{bra}_{ket}"] = sigma
    return arrays, record


def two_s_of(ref: dict) -> int:
    nelec = nelec_of(ref)
    return nelec[0] - nelec[1]


def lowered(ci: numpy.ndarray, nact: int, nelec) -> tuple[numpy.ndarray, tuple]:
    """S_- ci = sum_t b+_t a_t ci, normalized: the M_S = S - 1 component of
    the same multiplet, and its (alpha, beta)."""
    out = sum(
        addons.cre_b(
            addons.des_a(ci, nact, nelec, t), nact, (nelec[0] - 1, nelec[1]), t
        )
        for t in range(nact)
    )
    return out / numpy.linalg.norm(out), (nelec[0] - 1, nelec[1] + 1)


def ms_miss(ref: dict, result: dict) -> tuple[float, float]:
    """The oracle at the M_S = S - 1 component (`lowered`) against
    `result`, M_S = S's: the largest difference over E_ref, E0 and every
    energy at no shift and the real and imaginary ones, and IPEA's apart.
    The classes are spin-free, so S, H0 and b are spin-summed RDMs' and the
    same numbers at either component, up to rounding; IPEA's term, S's
    entries masked to each +- tuple, does not vanish on S's near-null
    directions, so the kept range's sigma^-1/2 amplifies that rounding
    (5e-11 in CH2's Srs, 1e-14 elsewhere), and it is recorded, not gated.
    Its <S^2> is asserted S(S+1) first."""
    ci, nelec = lowered(ref["ci"], ref["nact"], nelec_of(ref))
    s2, _ = fci.spin_op.spin_square0(ci, ref["nact"], nelec)
    assert abs(s2 - nelec_spin(nelec_of(ref))) < SPIN, f"S_- gave <S^2> {s2}"
    other = oracle(ref | {"ci": ci, "nelecas": nelec})

    def miss(kinds) -> float:
        return max(
            abs(x - y)
            for kind in kinds
            for x, y in zip(
                energies(result["solutions"][kind]),
                energies(other["solutions"][kind]),
                strict=True,
            )
        )

    plain = max(
        miss(("none", "real", "imaginary")),
        abs(result["e_ref"] - other["e_ref"]),
        abs(result["e0"] - other["e0"]),
    )
    return plain, miss(("ipea",))


def state_checks(name: str, ref: dict, result: dict) -> dict:
    """One oracle pass's gate misses, each asserted under its bar."""
    checks = dict(result["checks"])
    checks["reference_energy"] = abs(result["e_ref"] - pyscf_energy(ref))
    checks["coupled_residual"] = max(
        x["residual"] for x in result["solutions"].values()
    )
    assert checks["zero_shift_bitwise"], f"{name}: a zero shift moved an energy"
    for key, bar in STATE_BARS.items():
        assert checks[key] < bar, f"{name}: {key} {checks[key]}"
    return checks


def nc_of(ref: dict) -> int:
    return ref["ncore"] - ref["nfrozen"]


# --------------------------------------------------------------- multistate


def signed(vectors: numpy.ndarray) -> numpy.ndarray:
    """Each column signed so its largest-magnitude component is positive."""
    top = numpy.argmax(numpy.abs(vectors), axis=0)
    signs = numpy.sign(vectors[top, numpy.arange(vectors.shape[1])])
    return vectors * signs


def dynamic_omega(zeta: float | None, h_diag) -> numpy.ndarray:
    """XDW's weights over the rotated states, omega_IJ = exp(-zeta (H_II -
    H_JJ)^2) / sum_K exp(-zeta (H_II - H_KK)^2); the identity (RMS) at
    zeta None."""
    h = numpy.asarray(h_diag)
    if zeta is None:
        return numpy.eye(h.size)
    e = numpy.exp(-zeta * (h[:, None] - h[None, :]) ** 2)
    return e / e.sum(axis=1, keepdims=True)


@functools.cache
def sa_reference(name: str) -> tuple:
    """`state_average` of a multistate case by name."""
    return state_average(name, (MULTI_CASES | OPEN_MULTI_CASES)[name])


def state_average(name: str, case: dict) -> tuple:
    """A multistate case's state average over the DF-RHF, its weights
    fixed or dynamic (the fixed-weight solve from the last orbitals, the
    weights reset from its roots until none moves by dw.WEIGHTS_MOVE); the
    reference (in the SA-CASSCF's orbitals), its roots by a dense solve,
    each signed by its largest component, their energies, the weights and
    the record. `case` is laid out as MULTI_CASES'."""
    nelecas, ncas = case["cas"]
    mol, _auxbasis, mf = scf_of(case["molecule"], case["basis"], case["aux"])
    nelec = ((nelecas + mol.spin) // 2, (nelecas - mol.spin) // 2)
    mo = mf.mo_coeff
    w = numpy.asarray(case["weights"], dtype=float)
    record = {}
    for outer in range(1, dw.OUTER_CYCLES + 1):
        mc = casscf(mf, ncas, nelecas, [1.0])
        # The molecule's spin alone: at fix_spin's default shift (0.2)
        # LiH's average takes its triplet as a third root.
        mc.fix_spin_(shift=SPIN_SHIFT, ss=mol.spin * (mol.spin + 2) / 4)
        mc = mc.state_average_(list(w))
        assert mc.with_df is mf.with_df, f"{name}: two fitting objects"
        optimize(mc, mc.kernel, mo)
        assert mc.converged, f"{name}: mc1step did not converge"
        # mc1step stops at |g| 1e-7, which moves E2 by 1e-7 run to run:
        # Newton over the exact Hessian to |g| < POLISH_GRAD (1e-10).
        mo = polish(name, mc, mc.mo_coeff, list(w))
        if "beta" not in case:
            break
        new = dw.weights(case["beta"], spin_roots(mc, mo, len(w))[0])
        move = float(numpy.abs(new - w).max())
        print(f"{name}: outer {outer}: w {w.tolist()} move {move:.1e}", flush=True)
        if move < dw.WEIGHTS_MOVE:
            record |= {"beta": case["beta"], "outer_iterations": outer}
            break
        w = new
    else:
        raise AssertionError(f"{name}: the weights did not settle")
    energies, vectors, _ = spin_roots(mc, mo, len(w))
    # The average's own CI solver over the polished orbitals finds the
    # dense lowest singlets (at fix_spin's default shift it did not).
    h1, e_core = mc.get_h1eff(mo)
    mc.fcisolver.kernel(h1, mc.get_h2eff(mo), ncas, mc.nelecas)
    davidson = numpy.asarray(mc.fcisolver.e_states) + e_core
    checks = {
        "casscf_roots": float(numpy.abs(numpy.subtract(energies, davidson)).max())
    }
    if "beta" in case:
        checks["weights_vs_energies"] = float(
            numpy.abs(dw.weights(case["beta"], energies) - w).max()
        )
        assert checks["weights_vs_energies"] < WEIGHTS, f"{name}: {checks}"
    assert checks["casscf_roots"] < ROOTS, f"{name}: {checks}"
    cis = [
        signed(v.reshape(-1, 1)).reshape(v.shape)
        for v in (numpy.asarray(x) for x in vectors)
    ]
    ncore = (mol.nelectron - nelecas) // 2
    ref = {
        "h": mo.T @ mf.get_hcore() @ mo,
        "b": b_blocks(mf, mo),
        "mo": mo,
        "ci": cis[0],
        "ncore": ncore,
        "nact": ncas,
        "nfrozen": 0,
        "nelectron": mol.nelectron,
        "nelecas": nelec,
        "e_nuc": float(mol.energy_nuc()),
    }
    if mol.spin:
        record |= {"charge": mol.charge, "two_s": mol.spin}
        checks["s2"] = max(
            float(abs(fci.spin_op.spin_square0(c, ncas, nelec)[0] - nelec_spin(nelec)))
            for c in cis
        )
        assert checks["s2"] < SPIN, f"{name}: {checks}"
    record |= {
        "molecule": case["molecule"],
        "basis": case["basis"].removesuffix(".json"),
        "aux_basis": case["aux"],
        "ncore": ncore,
        "nact": ncas,
        "nelecas": list(nelec),
        "nvirt": mo.shape[1] - ncore - ncas,
        "naux": int(ref["b"].shape[0]),
        "nroots": len(w),
        "e_nuc": ref["e_nuc"],
        "weights": [float(x) for x in w],
        "casscf_energies": [float(e) for e in energies],
    }
    return ref, cis, [float(e) for e in energies], [float(x) for x in w], record, checks


def model_fock(base: dict, cis: list) -> numpy.ndarray:
    """F_IJ = <I|F|J> = 2 sum_i f_ii delta_IJ + sum_tu f_tu gamma^IJ_tu over
    the roots, f base's Fock, from the transition dm1."""
    nc, na = base["ncore"], base["nact"]
    f = base["fock"]
    act = slice(nc, nc + na)
    nel = nelec_of(base)
    core = 2.0 * float(numpy.trace(f[:nc, :nc]))
    n = len(cis)
    out = numpy.empty((n, n))
    for i, j in itertools.product(range(n), repeat=2):
        t = fci.direct_spin1.trans_rdm1(cis[i], cis[j], na, nel)
        out[i, j] = (core if i == j else 0.0) + float(
            numpy.einsum("tu,tu", f[act, act], t)
        )
    return 0.5 * (out + out.T)


def multistate(ref, cis, weights, forms, d=None) -> dict:
    """The multistate CASPT2 of `cis` (CI vectors over ref's orbitals): the
    XMS Fock of d (the weights' average density when None), the core and
    virtuals canonical over it, F_IJ, its signed eigenvectors U and the
    rotated states; then per form of `forms` (name -> (form, zeta)) each
    rotated state's Fock (XMS: the average's; XDW, RMS: its own of
    D_I = sum_J omega_IJ gamma_J, its core and virtuals canonical over it),
    its oracle pass with the couplings <J|H|Psi1_I>, and per shift H_eff,
    its eigenvalues and signed eigenvectors (docs/caspt2.md, "The
    multistate forms")."""
    nc, na = ref["ncore"], ref["nact"]
    nmo = ref["h"].shape[0]
    n = len(cis)
    if d is None:
        d = sum(
            w * density(c, nc, na, nmo, nelec_of(ref))
            for w, c in zip(weights, cis, strict=True)
        )
    base = canonical(ref | {"ci": cis[0]}, d)
    model = model_fock(base, cis)
    phi, u = numpy.linalg.eigh(model)
    u = signed(u)
    if n > 1:
        gap = float(numpy.diff(phi).min())
        assert gap > 100 * EPS * n * numpy.abs(phi).max(), f"F_IJ degenerate: {gap}"
    rotated = [sum(u[j, i] * cis[j] for j in range(n)) for i in range(n)]
    gammas = [density(c, nc, na, nmo, nelec_of(ref)) for c in rotated]
    h_diag = [pyscf_energy(base | {"ci": c}) for c in rotated]
    out = {
        "model_fock": model,
        "rotation": u,
        "phi": phi,
        "h_diag": h_diag,
        "rotated": rotated,
        "forms": {},
        "fock": {},
        "passes": [],
    }
    for name, (form, zeta) in forms.items():
        omega = None if form == "xms" else dynamic_omega(zeta, h_diag)
        states, focks = [], []
        for i in range(n):
            if omega is None:
                d_i, ref_i = d, base | {"ci": rotated[i]}
            else:
                d_i = sum(omega[i, j] * gammas[j] for j in range(n))
                ref_i = canonical(base | {"ci": rotated[i]}, d_i)
            focks.append(fock(base["h"], base["b"], d_i))
            states.append(oracle(ref_i, fock_density=d_i, others=tuple(rotated)))
            out["passes"].append((ref_i, states[-1]))
        out["fock"][name] = numpy.array(focks)
        out["forms"][name] = assemble(states, omega, zeta, u)
    return out


def assemble(states: list, omega, zeta, u) -> dict:
    """One form's results from its rotated states' passes: per shift each
    state's energies, the couplings C_IJ = <I|H|Psi1_J>, H_eff = <I|H|J> +
    1/2 (C_IJ + C_JI) with each state's corrected E2 on the diagonal, its
    eigenvalues ascending and its eigenvectors signed over the rotated
    states (and carried to the original roots, U v)."""
    n = len(states)
    h_ref = numpy.empty((n, n))
    for i, j in itertools.product(range(n), repeat=2):
        # states[j] is the pass of ket J: others[i] holds <I|H|J>.
        h_ref[i, j] = states[j]["e_ref"] if i == j else states[j]["others"][i]["h"]
    h_ref = 0.5 * (h_ref + h_ref.T)
    out = {
        "zeta": zeta,
        "omega": None if omega is None else omega.tolist(),
        "e0": [s["e0"] for s in states],
        "h_ref": h_ref.tolist(),
        "shifts": {},
    }
    for kind in states[0]["solutions"]:
        c = numpy.empty((n, n))
        for i, j in itertools.product(range(n), repeat=2):
            sol = states[j]["solutions"][kind]
            c[i, j] = float(sol["raw"] @ states[j]["others"][i]["phi_h"])
        heff = h_ref + 0.5 * (c + c.T)
        for i in range(n):
            heff[i, i] = h_ref[i, i] + states[i]["solutions"][kind]["corrected"]
        values, vectors = numpy.linalg.eigh(heff)
        vectors = signed(vectors)
        out["shifts"][kind] = {
            "states": [summary(s["solutions"][kind]) for s in states],
            "coupling": c.tolist(),
            "heff": heff.tolist(),
            "energies": values.tolist(),
            "vectors": vectors.tolist(),
            "vectors_original": (u @ vectors).tolist(),
        }
    return out


def pt2_transition_density(ref: dict, result: dict) -> numpy.ndarray:
    """<Psi1_M|E_xy|N> of `multistate`'s `result`, one form's, unshifted:
    (class, n, n, nmo, nmo), the class of the first-order functions in
    CLASSES' order, bra M, ket N, both the rotated states, E_xy spin summed,
    x and y over every one of ref's orbitals (a frozen one's rows and
    columns zero). Psi1_M = Phi t is taken in determinants against E_xy|N>
    there, no RDM, over the canonical core and virtuals M was solved in, and
    rotated back to ref's."""
    n, nmo, nf = len(result["rotated"]), ref["h"].shape[0], ref["nfrozen"]
    assert len(result["passes"]) == n, "one form's passes"
    out = numpy.zeros((len(CLASSES), n, n, nmo, nmo))
    for m, (ref_m, state) in enumerate(result["passes"]):
        space, rows = state["space"], state["rows"]
        raw = state["solutions"]["none"]["raw"]
        psi = numpy.stack(
            [state["functions"][:, x] @ raw[x] for x in state["slices"].values()]
        )
        kets = [
            embed(space, c, nc_of(ref), ref["nact"], nelec_of(ref))
            for c in result["rotated"]
        ]
        for j, x, y in itertools.product(range(n), range(space.m), range(space.m)):
            idx, val = flat(space.apply(x, y, kets[j]), space.n)
            pos = numpy.minimum(numpy.searchsorted(rows, idx), rows.size - 1)
            on = rows[pos] == idx
            out[:, m, j, nf + x, nf + y] = psi[:, pos[on]] @ val[on]
        frame = numpy.linalg.solve(ref["mo"], ref_m["mo"])
        out[:, m] = frame @ out[:, m] @ frame.T
    return out


def heff_miss(x: dict, y: dict, key: str = "heff") -> float:
    """The largest difference of two forms' `key` over every shift."""
    return max(
        float(numpy.abs(numpy.subtract(x["shifts"][k][key], y["shifts"][k][key])).max())
        for k in x["shifts"]
    )


def multi_case(name: str) -> tuple[dict, dict]:
    """One multistate case's arrays and manifest record, its gates applied."""
    case = (MULTI_CASES | OPEN_MULTI_CASES)[name]
    ref, cis, energies, w, record, checks = sa_reference(INPUTS_OF.get(name, name))
    ref = ref | {"nfrozen": case["nfrozen"]}
    record = dict(record) | {"nfrozen": case["nfrozen"]}
    checks = dict(checks)
    n = len(cis)
    equal = "beta" not in case
    forms = dict(FORMS)
    if equal:
        forms["xdw0"] = ("xdw", 0.0)
    result = multistate(ref, cis, w, forms)

    # Every pass's own gates, the largest miss of each kept.
    for k, (ref_i, res) in enumerate(result["passes"]):
        for key, miss in state_checks(f"{name} pass {k}", ref_i, res).items():
            if key != "zero_shift_bitwise":
                checks[key] = max(checks.get(key, 0.0), miss)
    checks["zero_shift_bitwise"] = True
    xms = result["forms"]["xms"]
    u = result["rotation"]
    checks["reference_block"] = float(
        numpy.abs(numpy.array(xms["h_ref"]) - u.T @ numpy.diag(energies) @ u).max()
    )
    checks["xms_e0"] = float(numpy.abs(numpy.subtract(xms["e0"], result["phi"])).max())
    assert checks["reference_block"] < REFERENCE, f"{name}: {checks}"
    assert checks["xms_e0"] < E0, f"{name}: {checks}"
    if equal:
        checks["xdw_zeta0"] = heff_miss(result["forms"].pop("xdw0"), xms)
        result["fock"].pop("xdw0")
        assert checks["xdw_zeta0"] < XDW_XMS, f"{name}: {checks}"
    # RMS is XDW's zeta -> infinity: past 800 / (least gap)^2 every
    # off-diagonal exp underflows to 0, so omega is the identity exactly.
    h = numpy.asarray(result["h_diag"])
    gaps = (h[:, None] - h[None, :])[~numpy.eye(n, dtype=bool)] ** 2
    big = 800.0 / gaps.min()
    checks["rms_limit"] = float(numpy.abs(dynamic_omega(big, h) - numpy.eye(n)).max())
    assert checks["rms_limit"] == 0.0, f"{name}: {checks}"

    # XMS under a seeded rotation of the input roots, the Fock held.
    rng = numpy.random.default_rng(MODEL_SEED)
    q, _ = numpy.linalg.qr(rng.standard_normal((n, n)))
    turned_cis = [sum(q[j, i] * cis[j] for j in range(n)) for i in range(n)]
    nc, na, nmo = ref["ncore"], ref["nact"], ref["h"].shape[0]
    d = sum(
        x * density(c, nc, na, nmo, nelec_of(ref)) for x, c in zip(w, cis, strict=True)
    )
    turned = multistate(ref, turned_cis, w, {"xms": FORMS["xms"]}, d=d)
    checks["xms_rotation"] = max(
        heff_miss(turned["forms"]["xms"], xms, "energies"),
        float(numpy.abs(turned["phi"] - result["phi"]).max()),
    )
    assert checks["xms_rotation"] < XMS_ROTATION, f"{name}: {checks}"

    # One state through the multistate path against the single-state oracle.
    single = oracle(canonical(ref | {"ci": cis[0]}))
    one = multistate(ref, cis[:1], [1.0], {"xms": FORMS["xms"]})
    checks["one_state"] = max(
        abs(
            one["forms"]["xms"]["shifts"][k]["heff"][0][0]
            - (single["e_ref"] + single["solutions"][k]["corrected"])
        )
        for k in single["solutions"]
    )
    assert checks["one_state"] < ONE_STATE, f"{name}: {checks}"

    record |= {
        "shifts": SHIFTS,
        "model_fock": result["model_fock"].tolist(),
        "rotation": u.tolist(),
        "model_fock_eigenvalues": result["phi"].tolist(),
        "h_rotated_diagonal": list(result["h_diag"]),
        "forms": result["forms"],
        "checks": checks,
    }
    print(f"{name}: XMS {xms['shifts']['none']['energies']}, checks {checks}")
    # Every array in the case's orbitals: the SA-CASSCF's, the core and
    # virtuals canonical over the XMS Fock (the h1 and b here), the roots
    # the dense ones over them.
    arrays = {}
    if name not in INPUTS_OF:
        base = canonical(ref | {"ci": cis[0]}, d)
        arrays |= {"h1": base["h"], "b": base["b"], "ci": numpy.array(cis)}
    for form, focks in result["fock"].items():
        arrays[f"fock_{form}"] = focks
    return arrays, record


def random_roots_case(name: str) -> tuple[dict, dict]:
    """One random-roots case's arrays and record: the source case's
    committed h1, b and record, its roots moved off the eigenstates (the
    committed ones when present, else drawn at RANDOM_ROOTS_SEED and
    orthonormalized),
    equal weights, and XMS unshifted with each class's coupling C_IJ =
    <I|H|Psi1_J> per ordered pair (`assemble`'s, split by class)."""
    source = RANDOM_ROOTS_CASES[name]
    record = json.loads((DATA / MULTI_MANIFEST_FILE).read_text())["cases"][source]
    arrays = {k: numpy.load(DATA / source / f"{k}.npy") for k in ("h1", "b", "ci")}
    nelec = tuple(record["nelecas"])
    na = record["nact"]
    shape = (math.comb(na, nelec[0]), math.comb(na, nelec[1]))
    committed = DATA / name / "ci.npy"
    if committed.exists():
        cis = list(numpy.load(committed))
    else:
        rng = numpy.random.default_rng(RANDOM_ROOTS_SEED)
        cis = []
        for root in arrays["ci"]:
            x = root + RANDOM_ROOTS_NOISE * random_singlet(shape, na, nelec, rng)
            for y in cis:
                x = x - numpy.vdot(y, x) * y
            cis.append(x / numpy.linalg.norm(x))
    ref = {
        "h": arrays["h1"],
        "b": arrays["b"],
        # The committed orbitals are the source's: the identity over them.
        "mo": numpy.eye(arrays["h1"].shape[0]),
        "ci": cis[0],
        "ncore": record["ncore"],
        "nact": na,
        "nfrozen": record["nfrozen"],
        "nelectron": 2 * record["ncore"] + sum(nelec),
        "nelecas": nelec,
        "e_nuc": record["e_nuc"],
    }
    n, w = len(cis), [0.5, 0.5]
    result = multistate(ref, cis, w, {"xms": FORMS["xms"]})
    xms = result["forms"]["xms"]
    states = [st for _, st in result["passes"]]
    classes = {}
    for k in CLASSES:
        c = numpy.zeros((n, n))
        for i, j in itertools.product(range(n), repeat=2):
            if i != j:
                sol, sl = states[j]["solutions"]["none"], states[j]["slices"][k]
                c[i, j] = float(sol["raw"][sl] @ states[j]["others"][i]["phi_h"][sl])
        classes[k] = c.tolist()
    total = sum(numpy.array(v) for v in classes.values())
    off = ~numpy.eye(n, dtype=bool)
    coupling = numpy.array(xms["shifts"]["none"]["coupling"])
    checks = {"classes_sum": float(numpy.abs(total - coupling)[off].max())}
    assert checks["classes_sum"] < ZERO_SUM, f"{name}: {checks}"
    gammas = [density(c, record["ncore"], na, ref["h"].shape[0], nelec) for c in cis]
    d = sum(x * g for x, g in zip(w, gammas, strict=True))
    base = canonical(ref, d)
    out = {
        key: record[key]
        for key in ("ncore", "nact", "nelecas", "nvirt", "naux", "e_nuc", "nfrozen")
    } | {
        "source": source,
        "nroots": n,
        "weights": w,
        "model_fock": result["model_fock"].tolist(),
        "rotation": result["rotation"].tolist(),
        "coupling": coupling.tolist(),
        "coupling_classes": classes,
        "checks": checks,
    }
    print(f"{name}: per class C {classes}, checks {checks}")
    arrays = {
        "h1": base["h"],
        "b": base["b"],
        "ci": numpy.array(cis),
        "fock_xms": result["fock"]["xms"],
    }
    return arrays, out


def random_roots(args) -> None:
    """caspt2_random_roots.json: RANDOM_ROOTS_CASES' per-class couplings."""
    manifest = {
        "description": "XMS couplings of two roots moved off a state "
        "average's by seeded random singlets (not Hamiltonian eigenstates) "
        "by the determinant-space "
        "oracle (tools/emit/caspt2_reference.py): per case the directory of "
        "h1, b (canonical over the roots' average), ci and fock_xms, and "
        "here its space, F_IJ, U and unshifted C_IJ = <I|H|Psi1_J>, whole "
        "and per class (hartree)",
        "provenance": provenance()
        | {"command": COMMAND + f" --document {RANDOM_ROOTS_MANIFEST_FILE}"},
        "seeds": {"roots": RANDOM_ROOTS_SEED, "noise": RANDOM_ROOTS_NOISE},
        "cases": {},
    }
    for name in [args.only] if args.only else list(RANDOM_ROOTS_CASES):
        arrays, record = random_roots_case(name)
        write_case(args.out, name, arrays)
        manifest["cases"][name] = record
    write_manifest(args.out / RANDOM_ROOTS_MANIFEST_FILE, manifest)


def geometry(molecules) -> dict:
    return {
        key: [
            [s, [float(x) for x in xyz]]
            for s, xyz in zip(
                [s for s, _ in MOLECULES[key][0]],
                gto.M(
                    atom=[[s, c] for s, c in MOLECULES[key][0]],
                    unit=MOLECULES[key][1],
                    basis="sto-3g",
                    charge=OPEN_SHELLS.get(key, (0, 0))[0],
                    spin=OPEN_SHELLS.get(key, (0, 0))[1],
                ).atom_coords(),
                strict=True,
            )
        ]
        for key in molecules
    }


def provenance() -> dict:
    return {
        "pyscf": pyscf.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "command": COMMAND,
    }


def tolerances() -> dict:
    return {
        "invariance": INVARIANCE,
        "mp2": MP2,
        "h0_symmetry": SYMMETRY,
        "reference_energy": REFERENCE,
        "e0_determinants": E0,
        "cross_class_metric": ZERO,
        "uncoupled_h0": ZERO,
        "cas_projection": ZERO,
        "coupled_residual": COUPLED_RESIDUAL,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument(
        "--only", choices=[name for d in DOCUMENTS.values() for name in d[0]]
    )
    parser.add_argument(
        "--document",
        choices=list(DOCUMENTS),
        help="write this manifest and its cases alone (the others untouched)",
    )
    parser.add_argument(
        "--committed",
        action="store_true",
        help="with --only, a state-specific case: no CASSCF, the oracle "
        "rerun on its committed h1, b and ci against its committed energies, "
        "the largest difference written to <out>/committed.json",
    )
    args = parser.parse_args()
    if args.only and args.out.resolve() == DATA.resolve():
        raise SystemExit("one case alone: pass --out, not the reference")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.committed:
        documents = {MANIFEST_FILE: CASES, OPEN_MANIFEST_FILE: OPEN_CASES}
        found = [d for d, cases in documents.items() if args.only in cases]
        if not found:
            raise SystemExit("--committed: --only one state-specific case")
        miss = closed_path_miss(args.only, found[0])
        write_manifest(args.out / "committed.json", {args.only: miss})
        return
    for document, (cases, writer) in DOCUMENTS.items():
        if args.only is not None and args.only not in cases:
            continue
        if args.document is not None and args.document != document:
            continue
        writer(args)


def write_manifest(path: pathlib.Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n")


def single(args) -> None:
    manifest = {
        "description": "Closed-shell CASPT2 of one reference by the "
        "determinant-space oracle (tools/emit/caspt2_reference.py): per case "
        "the directory of .npy arrays the README lists, and here its space, "
        "each class's function count and label shape, E_ref, E0, every "
        "energy at each shift (hartree) and the generator's measured gate "
        "misses",
        "provenance": provenance(),
        "geometry_bohr": geometry(["water"]),
        "classes": {k: {"molcas": v[0], "labels": v[1]} for k, v in CLASSES.items()},
        "couplings": {k: [list(p) for p in v] for k, v in COUPLINGS.items()},
        "seeds": {
            "rotation": ROTATION_SEED,
            "random": RANDOM_SEED,
            "probe": PROBE_SEED,
            "random_step": RANDOM_STEP,
            "random_ci": RANDOM_CI,
        },
        "tolerances": tolerances(),
        "cases": {},
    }
    for name in [args.only] if args.only else list(CASES):
        arrays, record = case(name)
        if name in INPUTS_OF:
            record["inputs_of"] = INPUTS_OF[name]
        write_case(args.out, name, arrays)
        manifest["cases"][name] = record
    write_manifest(args.out / MANIFEST_FILE, manifest)


def multi(args) -> None:
    manifest = {
        "description": "Closed-shell multistate CASPT2 (XMS, XDW, RMS) of a "
        "state average by the determinant-space oracle "
        "(tools/emit/caspt2_reference.py): per case the directory of .npy "
        "arrays the README lists, and here its space, weights, roots, F_IJ, "
        "the rotation, and per form and shift each rotated state's "
        "energies, the couplings, H_eff, its eigenvalues and eigenvectors "
        "(hartree), and the generator's measured gate misses",
        "provenance": provenance(),
        "geometry_bohr": geometry(
            sorted({c["molecule"] for c in MULTI_CASES.values()})
        ),
        "forms": {k: {"form": f, "zeta": z} for k, (f, z) in FORMS.items()},
        "seeds": {"model_rotation": MODEL_SEED},
        "tolerances": multi_tolerances(),
        "cases": {},
    }
    for name in [args.only] if args.only else list(MULTI_CASES):
        arrays, record = multi_case(name)
        if name in INPUTS_OF:
            record["inputs_of"] = INPUTS_OF[name]
        write_case(args.out, name, arrays)
        manifest["cases"][name] = record
    write_manifest(args.out / MULTI_MANIFEST_FILE, manifest)


def closed_path_miss(name: str, document: str = MANIFEST_FILE) -> float:
    """The oracle, the open-shell path every case now takes, rerun on a
    state-specific case from its committed h1, b and ci (in the oracle's
    orbitals already, so not re-canonicalized), against every energy the
    committed `document` (caspt2_cases.json by default) records for it:
    the largest difference."""
    record = json.loads((DATA / document).read_text())["cases"][name]
    arrays = {k: numpy.load(DATA / name / f"{k}.npy") for k in ("h1", "b", "ci")}
    nelec = tuple(record["nelecas"])
    ref = {
        "h": arrays["h1"],
        "b": arrays["b"],
        "ci": arrays["ci"],
        "ncore": record["ncore"],
        "nact": record["nact"],
        "nfrozen": record["nfrozen"],
        "nelectron": 2 * record["ncore"] + sum(nelec),
        "nelecas": nelec,
        "e_nuc": record["e_nuc"],
    }
    result = oracle(ref)
    pairs = [(result["e_ref"], record["e_ref"]), (result["e0"], record["e0"])]
    for kind, solution in result["solutions"].items():
        old = record["energies"][kind]
        for key in ("total", "corrected", "norm"):
            pairs.append((solution[key], old[key]))
        for part in ("uncoupled", "uncoupled_corrected"):
            pairs += [(solution[part][k], old[part][k]) for k in CLASSES]
    miss = max(abs(x - y) for x, y in pairs)
    print(f"{name} through the open-shell path: {miss:.1e}")
    return miss


def open_single(args) -> None:
    """caspt2_open_shell.json: CASES' layout for OPEN_CASES, its gates
    theirs, the spin's (s2, ms_rdms) and the closed-shell path's besides."""
    manifest = {
        "description": "Open-shell CASPT2 of one reference, spin-free at "
        'M_S = S over spin-summed RDMs (docs/caspt2.md, "Open shells"), by '
        "the determinant-space oracle (tools/emit/caspt2_reference.py), as "
        "caspt2_cases.json's: per case the directory of .npy arrays the "
        "README lists, and here its space, each class's function count and "
        "label shape, E_ref, E0, every energy at each shift (hartree) and "
        "the generator's measured gate misses",
        "provenance": provenance()
        | {"command": COMMAND + f" --document {OPEN_MANIFEST_FILE}"},
        "geometry_bohr": geometry(sorted({OPEN_CASES[k][0] for k in OPEN_CASES})),
        "classes": {k: {"molcas": v[0], "labels": v[1]} for k, v in CLASSES.items()},
        "couplings": {k: [list(p) for p in v] for k, v in COUPLINGS.items()},
        "seeds": {"rotation": ROTATION_SEED, "probe": PROBE_SEED},
        "tolerances": open_tolerances(),
        "cases": {},
    }
    if args.only is None:
        miss = max(closed_path_miss(name) for name in CLOSED_PATH_CASES)
        assert miss < CLOSED_PATH, f"the open-shell path off the goldens by {miss}"
        manifest["checks"] = {
            "closed_shell_path": miss,
            "closed_shell_path_cases": list(CLOSED_PATH_CASES),
        }
    for name in [args.only] if args.only else list(OPEN_CASES):
        arrays, record = case(name)
        write_case(args.out, name, arrays)
        manifest["cases"][name] = record
    write_manifest(args.out / OPEN_MANIFEST_FILE, manifest)


def open_multi(args) -> None:
    """caspt2_open_shell_multistate.json: MULTI_CASES' layout for
    OPEN_MULTI_CASES, the roots' <S^2> gated besides."""
    manifest = {
        "description": "Open-shell multistate CASPT2 (XMS, XDW, RMS) of a "
        "state average, spin-free at M_S = S over spin-summed RDMs, by the "
        "determinant-space oracle (tools/emit/caspt2_reference.py), as "
        "caspt2_multistate.json's: per case the directory of .npy arrays "
        "the README lists, and here its space, weights, roots, F_IJ, the "
        "rotation, and per form and shift each rotated state's energies, "
        "the couplings, H_eff, its eigenvalues and eigenvectors (hartree), "
        "and the generator's measured gate misses",
        "provenance": provenance()
        | {"command": COMMAND + f" --document {OPEN_MULTI_MANIFEST_FILE}"},
        "geometry_bohr": geometry(
            sorted({c["molecule"] for c in OPEN_MULTI_CASES.values()})
        ),
        "forms": {k: {"form": f, "zeta": z} for k, (f, z) in FORMS.items()},
        "seeds": {"model_rotation": MODEL_SEED},
        "tolerances": multi_tolerances() | {"s2": SPIN},
        "cases": {},
    }
    for name in [args.only] if args.only else list(OPEN_MULTI_CASES):
        arrays, record = multi_case(name)
        write_case(args.out, name, arrays)
        manifest["cases"][name] = record
    write_manifest(args.out / OPEN_MULTI_MANIFEST_FILE, manifest)


def open_tolerances() -> dict:
    return tolerances() | {
        "s2": SPIN,
        "ms_rdms": MS_RDMS,
        "closed_shell_path": CLOSED_PATH,
    }


def multi_tolerances() -> dict:
    return {k: tolerances()[k] for k in STATE_BARS} | {
        "xdw_zeta0": XDW_XMS,
        "xms_rotation": XMS_ROTATION,
        "one_state": ONE_STATE,
        "casscf_roots": ROOTS,
        "weights_vs_energies": WEIGHTS,
        "reference_block": REFERENCE,
        "xms_e0": E0,
        "rms_limit": 0.0,
    }


# The closed-shell cases the open-shell path reruns from their committed
# h1, b and ci (every one that writes them), every energy against the
# committed manifest to CLOSED_PATH.
CLOSED_PATH_CASES = tuple(k for k in CASES if k not in INPUTS_OF)
# Each manifest: its cases and its writer.
DOCUMENTS = {
    MANIFEST_FILE: (CASES, single),
    MULTI_MANIFEST_FILE: (MULTI_CASES, multi),
    OPEN_MANIFEST_FILE: (OPEN_CASES, open_single),
    OPEN_MULTI_MANIFEST_FILE: (OPEN_MULTI_CASES, open_multi),
    RANDOM_ROOTS_MANIFEST_FILE: (RANDOM_ROOTS_CASES, random_roots),
}


if __name__ == "__main__":
    main()
