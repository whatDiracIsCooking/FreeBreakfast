#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/caspt2/: the CASPT2 references the
`fb_mcscf::caspt2` tests read, by a determinant-space oracle.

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
adds 1/2 eps s_P S_PP to H0's raw diagonal before the class solve, s_P
summed over the function's active labels, 2 - D_tt for each its operators
create into and D_tt for each they annihilate from (docs/caspt2.md,
"IPEA").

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
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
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
from casscf_gradient_reference import AUX, casscf, check_aux, optimize  # noqa: E402
from nevpt2_reference import (  # noqa: E402
    RESIDUAL,
    b_blocks,
    fitted_casci,
    refine,
    write_case,
)
from scf_reference import WATER, pyscf_basis  # noqa: E402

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
INPUTS_OF = {"h2o_631g_cas44_casscf_fc": "h2o_631g_cas44_casscf"}
# Water (scf_reference's, bohr, C2v): atoms, unit, point group.
MOLECULES = {"water": (WATER, "Bohr", "C2v")}

# The eight classes, in the milestone's order, with Molcas's letter: the
# kinds of their labels (c core, v virtual, a active), and per function the
# operator pair E_pq E_rs (outer, inner) as label positions, inner applied
# first. Sir carries two functions a label, its axis k (third) choosing.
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
# The kept range's floor (PC-NEVPT2's cut, docs/nevpt2.md "SC and PC").
EPS = numpy.finfo(float).eps
FLOOR = 1e-13
# The coupled solve: dense up to DENSE amplitudes, MINRES past it to a
# relative residual of SOLVE_RTOL, its measured residual a gate at
# COUPLED_RESIDUAL (the energy's error is the residual squared over the
# least denominator, far under every bar).
DENSE = 6000
SOLVE_RTOL = 1e-13
COUPLED_RESIDUAL = 1e-11
# Functions a chunk of F Phi holds at once.
CHUNK = 512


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

    def apply(self, p: int, q: int, c):
        """E_pq C, both spins: E C + C E^T (E_pq^T = E_qp)."""
        return self.excitation[(p, q)] @ c + c @ self.excitation[(q, p)]


def flat(c, n: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """A state's (alpha * n + beta, value) pairs."""
    c = c.tocoo()
    return c.row.astype(numpy.int64) * n + c.col, c.data


# --------------------------------------------------------------- inputs


def fock(h: numpy.ndarray, b: numpy.ndarray, d: numpy.ndarray) -> numpy.ndarray:
    """The generalized Fock f_pq = h_pq + sum_rs D_rs [(pq|rs) - 1/2 (ps|rq)]."""
    j = numpy.einsum("Qpq,Qrs,rs->pq", b, b, d, optimize=True)
    k = numpy.einsum("Qps,Qrq,rs->pq", b, b, d, optimize=True)
    return h + j - 0.5 * k


def density(ci: numpy.ndarray, ncore: int, nact: int, nmo: int) -> numpy.ndarray:
    d = numpy.zeros((nmo, nmo))
    d[numpy.arange(ncore), numpy.arange(ncore)] = 2.0
    if nact:
        n = nelec_of(ci, nact)
        a = slice(ncore, ncore + nact)
        d[a, a] = fci.direct_spin1.make_rdm1(ci, nact, n)
    return d


def nelec_of(ci: numpy.ndarray, nact: int) -> tuple[int, int]:
    """The (alpha, alpha) count of a closed-shell CI array's strings."""
    for k in range(nact + 1):
        if fci.cistring.num_strings(nact, k) == ci.shape[0]:
            return k, k
    raise AssertionError(f"no electron count gives {ci.shape[0]} strings")


def canonical(ref: dict) -> dict:
    """The reference with its core and virtual orbitals over the
    generalized Fock's eigenvectors, each ascending (the active ones and
    the CI as given): h, B, the MO coefficients and f rotated with them."""
    nc, na = ref["ncore"], ref["nact"]
    nmo = ref["h"].shape[0]
    f = fock(ref["h"], ref["b"], density(ref["ci"], nc, na, nmo))
    u = numpy.eye(nmo)
    for block in (slice(0, nc), slice(nc + na, nmo)):
        _, u[block, block] = numpy.linalg.eigh(f[block, block])
    out = dict(ref)
    out["h"] = u.T @ ref["h"] @ u
    out["b"] = numpy.einsum("Qpq,pr,qs->Qrs", ref["b"], u, u, optimize=True)
    out["mo"] = ref["mo"] @ u
    out["fock"] = fock(out["h"], out["b"], density(ref["ci"], nc, na, nmo))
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
    out["ci"] = addons.transform_ci(ref["ci"], nelec_of(ref["ci"], na), u_act)
    return out


# --------------------------------------------------------------- the oracle


def oracle(ref: dict, probes: dict | None = None) -> dict:
    """The determinant-space CASPT2 of one canonical reference: its Fock,
    E0, each class's functions, metric, H0 and right-hand side, and the
    solutions at every shift. `probes` (class -> label-shaped amplitudes)
    are taken through each coupled pair's H0 block."""
    h, b, ci = ref["h"], ref["b"], ref["ci"]
    nc_all, na, nf = ref["ncore"], ref["nact"], ref["nfrozen"]
    nmo = h.shape[0]
    nc, nv = nc_all - nf, nmo - nc_all - na
    m = nmo - nf
    d_full = density(ci, nc_all, na, nmo)
    f = fock(h, b, d_full)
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

    n_el = (ref["nelectron"] - 2 * nf) // 2
    space = Strings(nc, na, nv, n_el)
    n = space.n
    c0 = sparse.lil_matrix((n, n))
    if na:
        act = [
            space.index[((1 << nc) - 1) | (x << nc)]
            for x in fci.cistring.make_strings(range(na), n_el - nc)
        ]
        for x, ia in enumerate(act):
            for y, ib in enumerate(act):
                c0[ia, ib] = ci[x, y]
    else:
        (only,) = space.cas
        c0[only, only] = 1.0
    c0 = c0.tocsr()
    f_str = space.one_body(fc)
    fc0 = f_str @ c0 + c0 @ f_str.T
    e0_det = float((c0.multiply(fc0)).sum()) + f_frozen

    # H|0> = sum_pq h'_pq E_pq|0> + 1/2 sum_pq E_pq W_pq,
    # W_pq = sum_rs (pq|rs) E_rs|0>, h' = heff - 1/2 sum_r (pr|rq).
    singles = {(p, q): space.apply(p, q, c0) for p in range(m) for q in range(m)}
    keys = list(singles)
    hprime = hc - 0.5 * numpy.einsum("prrq->pq", g)
    support = numpy.unique(numpy.concatenate([flat(singles[k], n)[0] for k in keys]))
    y = numpy.zeros((support.size, len(keys)))
    for col, k in enumerate(keys):
        idx, val = flat(singles[k], n)
        y[numpy.searchsorted(support, idx), col] = val
    w = y @ g.reshape(m * m, m * m).T
    rows, cols = support // n, support % n
    hc0 = sparse.csr_matrix((n, n))
    for col, (p, q) in enumerate(keys):
        hc0 = hc0 + hprime[p, q] * singles[(p, q)]
        wpq = sparse.csr_matrix((w[:, col], (rows, cols)), shape=(n, n))
        hc0 = hc0 + 0.5 * space.apply(p, q, wpq)
    e_ref = float(c0.multiply(hc0).sum()) + e_frozen + ref["e_nuc"]

    # The functions, class by class, in label order.
    ranges = {"c": range(nc), "a": range(nc, nc + na), "v": range(nc + na, m)}
    dims = {"c": nc, "a": na, "v": nv}
    dm1 = numpy.diag(d_full[corr, corr])
    cas = numpy.array(space.cas)
    labels, phis, ipea_weight = {}, [], []
    removed = 0.0
    for name, (_, kinds, variants) in CLASSES.items():
        labels[name] = label_shape(name, dims)
        for label in itertools.product(*(ranges[k] for k in kinds)):
            for op_out, op_in in variants:
                (p, q), (r, s) = [(label[x], label[y]) for x, y in (op_out, op_in)]
                phi = space.apply(p, q, singles[(r, s)]).tocoo()
                # Projected off the CAS space (exactly zero there: every
                # function carries an external index).
                on_cas = numpy.isin(phi.row, cas) & numpy.isin(phi.col, cas)
                removed = max(
                    removed, float(numpy.abs(phi.data[on_cas]).max(initial=0))
                )
                phis.append(
                    flat(
                        sparse.csr_matrix(
                            (phi.data[~on_cas], (phi.row[~on_cas], phi.col[~on_cas])),
                            shape=(n, n),
                        ),
                        n,
                    )
                )
                ipea_weight.append(
                    sum(
                        0.5 * (2.0 - dm1[x]) if role == 0 else 0.5 * dm1[x]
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
            phi = sparse.csr_matrix((val, (idx // n, idx % n)), shape=(n, n))
            f_cols.append(flat(f_str @ phi + phi @ f_str.T, n))
        chunks.append(phi_t @ matrix(f_cols))
    h_raw = sparse.hstack(chunks).tocsr() + f_frozen * s_raw
    hc0_flat = numpy.zeros(rows_all.size)
    pos, val = restricted(*flat(hc0, n))
    hc0_flat[pos] = val
    v_raw = phi_t @ hc0_flat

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
    ipea_diag = numpy.array(ipea_weight) * s_raw.diagonal()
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
    ipea = class_bases(with_ipea(a_raw, SHIFTS["ipea"] * ipea_diag), s_raw, slices)
    out["solutions"] = {
        "none": plain,
        "real": solve(basis, v_raw, slices, real=SHIFTS["real"]),
        "imaginary": solve(basis, v_raw, slices, imaginary=SHIFTS["imaginary"]),
        "ipea": solve(ipea, v_raw, slices),
    }
    ipea_zero = class_bases(with_ipea(a_raw, 0.0 * ipea_diag), s_raw, slices)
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


def with_ipea(a_raw, diagonal: numpy.ndarray):
    """a_raw with `diagonal` added to its diagonal, its stored structure
    kept (so a zero IPEA is the unshifted arithmetic, bitwise)."""
    out = a_raw.copy()
    out.setdiag(out.diagonal() + diagonal)
    return out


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


def class_bases(a_raw, s_raw, slices) -> dict:
    """Each class's basis (the metric's kept range, then H0 - E0 S's
    eigenvectors there) and denominators, and A over all of them."""
    bases, denominators = [], []
    for part in slices.values():
        s = s_raw[part, part]
        if s.shape[0] == 0:
            bases.append(sparse.csc_matrix((0, 0)))
            denominators.append(numpy.zeros(0))
            continue
        x, _ = blockwise(s, lambda blk: (kept_basis(blk), numpy.zeros(0)))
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
        "least_denominator": {
            k: float(numpy.abs(d).min(initial=numpy.inf))
            for k, d in zip(slices, denominators, strict=True)
        },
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
def scf_of(molecule: str, basis: str):
    atoms, unit, group = MOLECULES[molecule]
    symbols = {s for s, _ in atoms}
    mol = gto.M(
        atom=[[s, c] for s, c in atoms],
        unit=unit,
        basis=pyscf_basis(basis, symbols),
        symmetry=group,
        cart=False,
        verbose=0,
    )
    auxbasis = pyscf_basis(AUX[1], symbols)
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged, f"{molecule}: the DF-RHF did not converge"
    return mol, auxbasis, mf


def random_singlet(ci_shape, nact: int, nelec, rng) -> numpy.ndarray:
    """A seeded random combination of the singlets of the CI space (the
    S^2 matrix's null space, built densely)."""
    size = int(numpy.prod(ci_shape))
    s2 = numpy.empty((size, size))
    for k in range(size):
        unit = numpy.zeros(size)
        unit[k] = 1.0
        s2[:, k] = spin_op.contract_ss(unit.reshape(ci_shape), nact, nelec).ravel()
    values, vectors = numpy.linalg.eigh(0.5 * (s2 + s2.T))
    singlets = vectors[:, numpy.abs(values) < 1e-10]
    vector = singlets @ rng.standard_normal(singlets.shape[1])
    return (vector / numpy.linalg.norm(vector)).reshape(ci_shape)


@functools.cache
def reference(name: str) -> tuple[dict, dict]:
    """A case's canonical reference and its record."""
    molecule, basis, (nelecas, ncas), orbitals, nfrozen = CASES[name]
    mol, auxbasis, mf = scf_of(molecule, basis)
    ncore = (mol.nelectron - nelecas) // 2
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
        "nelecas": [nelecas // 2, nelecas // 2],
        "nvirt": mo.shape[1] - ncore - ncas,
        "naux": int(ref["b"].shape[0]),
        "e_nuc": ref["e_nuc"],
    }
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
    nelec = nelec_of(ref["ci"], na)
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
    checks = dict(result["checks"])
    checks["reference_energy"] = abs(result["e_ref"] - pyscf_energy(ref))
    checks["coupled_residual"] = max(
        x["residual"] for x in result["solutions"].values()
    )
    assert checks["zero_shift_bitwise"], f"{name}: a zero shift moved an energy"
    bars = {
        "e0_determinants": E0,
        "h0_symmetry": SYMMETRY,
        "cross_class_metric": ZERO,
        "uncoupled_h0": ZERO,
        "cas_projection": ZERO,
        "reference_energy": REFERENCE,
        "coupled_residual": COUPLED_RESIDUAL,
    }
    for key, bar in bars.items():
        assert checks[key] < bar, f"{name}: {key} {checks[key]}"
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


def nc_of(ref: dict) -> int:
    return ref["ncore"] - ref["nfrozen"]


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
    parser.add_argument("--only", choices=list(CASES))
    args = parser.parse_args()
    if args.only and args.out.resolve() == DATA.resolve():
        raise SystemExit("one case alone: pass --out, not the reference")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "description": "Closed-shell CASPT2 of one reference by the "
        "determinant-space oracle (tools/emit/caspt2_reference.py): per case "
        "the directory of .npy arrays the README lists, and here its space, "
        "each class's function count and label shape, E_ref, E0, every "
        "energy at each shift (hartree) and the generator's measured gate "
        "misses",
        "provenance": provenance(),
        "geometry_bohr": {
            key: [
                [s, [float(x) for x in xyz]]
                for s, xyz in zip(
                    [s for s, _ in atoms],
                    gto.M(
                        atom=[[s, c] for s, c in atoms], unit=unit, basis="sto-3g"
                    ).atom_coords(),
                    strict=True,
                )
            ]
            for key, (atoms, unit, _) in MOLECULES.items()
        },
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
    (args.out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
