"""The dense check of `docs/eom_ccsd.md`: every equation of that page
evaluated literally in NumPy over the fitted integrals of PySCF's DF-RHF,
and held to a central difference of `ccsd_dense.residuals`, to PySCF's
`EOMEESinglet` and `solve_lambda` over the same fitted integrals, and to
the FCI of a two-electron system. It writes `eom_ccsd_terms.json`.

The page's quantities, in its notation:

- the first-order dress along a singles vector x, `B̃ˣ_Q = [B̃_Q, x]` and
  `F̃ˣ = [F̃, x] + Σ_Q (2 J̃ˣ_Q B̃_Q − B̃_Q x B̃_Q)` ("The first-order
  dress");
- the right sigma `σ = A R`, term by term over the dressed and first-order
  blocks ("The right sigma"), and the left sigma `L A`, the Λ residuals of
  `ccsd_gradient_dense.equations` at L less those at zero ("The left
  sigma");
- the Jacobian A built column by column over the symmetric doubles, its
  right and left eigenvectors, the ground state's λ from `λ A = −η` ("The
  eigenproblem");
- r0 and the one-particle transition densities `D^{0k}` and `D^{k0}`, the
  dipole moments and the oscillator strength ("The transition
  densities").

The cases: the run directory `h2o_ccpvdz`'s water
(`runs/h2o_ccpvdz/h2o_ccpvdz.xyz`, the geometry the device cases load) in
cc-pVDZ over cc-pVDZ-JKFIT from this tree's documents, with every electron
and with its core frozen; and H2 at 1.4 bohr in the same sets, where
EOM-CCSD is FCI. The SCF and the amplitudes are `ccsd_dense`'s (`converge`,
`solve`: 1e-12 Eh and 1e-10 on the SCF, 1e-11 Eh and 1e-10 on the
amplitudes). Each orbital's phase is pinned (`pinned`): its largest
coefficient positive, a tie between symmetry-equivalent atoms going to the
lowest AO index. LAPACK leaves the sign free, and which sign it returns
varies with the thread count, which moved every record below and the
probes' pairing with it (#3700).

Checked, one run a case, before anything is written (the page's "What the
equations were checked against" and "The bars"):

- the right sigma at a fixed R against `[Ω(t + hR) − Ω(t − hR)] / 2h` of
  `ccsd_dense.residuals`, h = 1e-4, within 1e-8 relative in the 2-norm;
- the first-order blocks against `[B̃(t1 + x) − B̃(t1 − x)] / 2`, exact for
  the dressing, quadratic in t1, within 1e-12 relative;
- the left sigma by the adjoint identity `⟨L|A R⟩ = ⟨L A|R⟩` within 1e-11
  of `‖L‖ ‖A R‖ + ‖L A‖ ‖R‖`, the two pairings' Cauchy–Schwarz scale
  (`ADJOINT_BAR` has the analysis);
- the lowest four eigenvalues of A against PySCF's `EOMEESinglet` on the
  same fitted integrals (its Davidson at 1e-10) within 1e-8 Eh;
- λ from `λ A = −η` against PySCF's `solve_lambda`, mapped by
  `docs/ccsd_gradient.md`'s normalisation, within 1e-8;
- `tr D^{0k}` and `tr D^{k0}` of each root under 1e-10;
- on H2, each root's ω against the FCI's within 1e-9 Eh and each group of
  degenerate roots' summed f within 1e-8.

What `eom_ccsd_terms.json` holds, beside each case's checks: for the
frozen-core water (`h2o_ccpvdz_fc`), the inputs and outputs the phases'
device cases compare against (#3484 to #3488): the SCF's orbitals in the
tree's AO normalisation (`c`, each row PySCF's divided by its contraction's
norm, `molecule.py`), so a case forms the script's B from the tree's AO B;
ε; t1, t2; λ1, λ2; the lowest root's R1, R2, L1, L2 (`L·R = 1`); and, at
the probe vectors below, the first-order blocks, F̃ˣ, the right sigma's
terms and the left sigma. An array of more than `FULL` elements is written
as its summary, `{norm, largest, probe}`, `probe` its row-major contraction
with `sin(k + 1)`, k the flat index; a smaller one in full beside it.

The probe vectors, fixed by formula so a test forms them without reading
them: over the active orbitals in the page's layouts,

    R1_ia = sin(1 + k1)            R2 = ½ (g + g swapped), g_ijab = cos(1 + k2)
    L1_ia = sin(2 + 3 k1)          L2 = ½ (h + h swapped), h_ijab = cos(2 + 3 k2)

k1 = a + v i and k2 = b + v (a + v (j + o i)), "swapped" exchanging (i, a)
with (j, b); each pair then scaled to a unit 2-norm over [R1, R2].

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        cc/gpu/tests/data/eom_ccsd_dense.py

The record names the thread count it was made with (`threads`); with the
phases pinned, another count moves it by rounding alone.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
# The CCSD dense scripts, the tree's molecule and the run directory are
# fb-steps' test data.
STEPS = ROOT / "steps" / "tests" / "data"
sys.path.insert(0, str(STEPS))
sys.path.insert(0, str(ROOT / "tools" / "emit"))

import ccsd_dense as cd  # noqa: E402
import ccsd_gradient_dense as cgd  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402
import scipy.linalg  # noqa: E402
from pyscf import fci  # noqa: E402
from pyscf.cc import eom_rccsd, rccsd  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

OUT = HERE / "eom_ccsd_terms.json"
XYZ = STEPS / "runs" / "h2o_ccpvdz" / "h2o_ccpvdz.xyz"
ANGSTROM_PER_BOHR = 0.529177210903  # CODATA 2018, `molecule.py`'s
H2 = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4 * ANGSTROM_PER_BOHR))]
ROOTS = 4
FULL = 1000  # the largest array written in full
STEP = 1e-4  # the central difference's h

# The bars (the page's "The bars").
DIFFERENCE_BAR = 1e-8  # relative: truncation h², rounding ε / h
DRESS_BAR = 1e-12  # relative: the dressing is quadratic, its difference exact
# Of the scale `‖L‖ ‖A R‖ + ‖L A‖ ‖R‖`, not of the pairing: the probes'
# pairing is a cancelling sum (4e-3 against a scale near 10 on the frozen-core
# water), so a bar relative to it sits below the rounding. Each side is one
# nested sum of the pairing's n = o v + o² v² ≤ 9120 products over the
# sigma's own longest chain (the Λ ladder's ij, b, d ≤ 9025 then n_aux):
# n ≤ 2e4 in all. Its rounding is at most γ_n Σ_k ⟨|L|, |T_k|⟩ ≤ γ_n τ ‖L‖ ‖σ‖
# (Higham, "Accuracy and Stability of Numerical Algorithms", 2nd ed., §3.1),
# γ_n = n u / (1 − n u) = 2.2e-12, τ = Σ_k ‖T_k‖ / ‖σ‖ the terms' size over
# the sigma's: 0.9 to 1.5 for the right sigma at the probes, 1.3 for the left
# sigma's difference g(L) − g(0); taking τ ≤ 4 gives 8.9e-12.
ADJOINT_BAR = 1e-11
EIGENVALUE_BAR = 1e-8  # Eh, against PySCF's Davidson at 1e-10
LAMBDA_BAR = 1e-8  # the two solves' stopping points
TRACE_BAR = 1e-10  # the dense eigenvectors' rounding times the trace's 2 n_occ
FCI_OMEGA_BAR = 1e-9  # Eh: both exact; the amplitudes' 1e-11 through ω
FCI_STRENGTH_BAR = 1e-8  # the same through the eigenvectors


# ---------------------------------------------------------------------------
# The case


def water() -> list:
    """The run directory's water, Angstrom."""
    lines = XYZ.read_text().splitlines()[2:]
    return [(s, tuple(float(x) for x in xyz)) for s, *xyz in map(str.split, lines)]


def pinned(c: np.ndarray) -> np.ndarray:
    """`c` with each column's largest coefficient positive, a tie (within
    1e-8 of the largest: symmetry-equivalent atoms' agree to rounding) going
    to the lowest AO index. No coefficient may sit between 1e-8 and 1e-3
    below the largest, where the tie would be rounding's to call."""
    size = np.abs(c)
    largest = size.max(axis=0)
    gap = 1 - size / largest
    assert not np.any((gap > 1e-8) & (gap < 1e-3)), "an ambiguous phase"
    first = np.argmax(gap <= 1e-8, axis=0)
    sign = np.sign(c[first, np.arange(c.shape[1])])
    assert np.all(sign != 0)
    return c * sign


class Case:
    """The SCF's fitted B, ε, h = ε − G in its orbitals, the converged t,
    and the dressed blocks and Fock matrix at t."""

    def __init__(self, atoms, frozen):
        self.mf = cd.converge(atoms)
        self.mf.mo_coeff = pinned(self.mf.mo_coeff)
        self.b, self.eps, self.n_occ = cd.fitted(self.mf)
        self.nf = frozen
        self.n_mo = self.eps.size
        self.o = self.n_occ - frozen
        self.v = self.n_mo - self.n_occ
        self.h = np.diag(self.eps) - cd.coulomb_exchange(self.b, self.n_occ)
        self.bl = cd.blocks(self.b, self.n_occ)
        self.t1, self.t2, self.e_mp2, self.e_ccsd, self.iterations = cd.solve(
            self.b, self.eps, self.n_occ, frozen
        )
        self.bt = cd.full(cd.dress(self.bl, self.t1, frozen))
        self.f = cd.dressed_fock(self.b, self.bt, self.eps, self.t1, self.n_occ, frozen)
        self.act = slice(frozen, self.n_occ)
        self.vir = slice(self.n_occ, None)

    def blocks(self, x):
        """The active blocks of an `n_aux × n_mo × n_mo` tensor."""
        a, v = self.act, self.vir
        return {"oo": x[:, a, a], "ov": x[:, a, v], "vo": x[:, v, a], "vv": x[:, v, v]}

    def omega(self, t1, t2):
        """`ccsd_dense`'s residuals Ω1, Ω2 at (t1, t2)."""
        bt = cd.dress(self.bl, t1, self.nf)
        f = cd.dressed_fock(self.b, cd.full(bt), self.eps, t1, self.n_occ, self.nf)
        r1, r2, _ = cd.residuals(cd.active(bt, self.nf), f, t1, t2, self.n_occ, self.nf)
        return r1, r2

    def singles(self, r1):
        """x: the `n_mo × n_mo` matrix whose one block is `x_ai = R_i^a`."""
        x = np.zeros((self.n_mo, self.n_mo))
        x[self.vir, self.act] = r1.T
        return x


def probes(o: int, v: int, phase: float, stride: float):
    """The page's probe pair: `sin` singles, symmetrized `cos` doubles, at a
    unit 2-norm."""
    k1 = np.arange(o * v, dtype=float).reshape(o, v)
    k2 = np.arange(o * o * v * v, dtype=float).reshape(o, o, v, v)
    p1 = np.sin(phase + stride * k1)
    g = np.cos(phase + stride * k2)
    p2 = 0.5 * (g + g.transpose(1, 0, 3, 2))
    norm = np.sqrt(np.sum(p1 * p1) + np.sum(p2 * p2))
    return p1 / norm, p2 / norm


# ---------------------------------------------------------------------------
# The first-order dress and the right sigma


def first_order_dress(cs: Case, r1):
    """`B̃ˣ_Q = [B̃_Q, x]` over every orbital and
    `F̃ˣ = [F̃, x] + Σ_Q (2 J̃ˣ_Q B̃_Q − B̃_Q x B̃_Q)`, `J̃ˣ_Q = Σ_kc B_Q,kc R_k^c`."""
    x = cs.singles(r1)
    bt = cs.bt
    bx = np.einsum("Qpr,rq->Qpq", bt, x) - np.einsum("pr,Qrq->Qpq", x, bt)
    jx = np.einsum("Qkc,kc->Q", cs.b[:, cs.act, cs.vir], r1)
    fx = (
        cs.f @ x
        - x @ cs.f
        + 2 * np.einsum("Q,Qpq->pq", jx, bt)
        - np.einsum("Qpa,ai,Qiq->pq", bt, x, bt, optimize=True)
    )
    return bx, fx


class RightSigma:
    """The page's right sigma at the case's t: the intermediates that do not
    depend on R formed once, then `σ = A R` term by term."""

    def __init__(self, cs: Case):
        E = np.einsum
        self.cs = cs
        bt = cs.blocks(cs.bt)
        self.oo, self.ov, self.vo, self.vv = bt["oo"], bt["ov"], bt["vo"], bt["vv"]
        a, v = cs.act, cs.vir
        self.f_oo, self.f_ov, self.f_vv = cs.f[a, a], cs.f[a, v], cs.f[v, v]
        t2 = cs.t2
        self.u = 2 * t2 - cd.swap(t2)
        self.k = E("Qkc,Qld->kcld", self.ov, self.ov)
        self.ell = 2 * self.k - self.k.transpose(0, 3, 2, 1)
        self.z = E("kicd,Qkc->Qid", self.u, self.ov)
        self.g_kilc = E("Qki,Qlc->kilc", self.oo, self.ov)
        self.w = E("Qki,Qlj->klij", self.oo, self.oo) + E("ijcd,kcld->klij", t2, self.k)
        self.ki_ac = E("Qki,Qac->kiac", self.oo, self.vv, optimize=True)
        self.x = self.ki_ac - 0.5 * E("liad,kdlc->kiac", t2, self.k, optimize=True)
        ai_kc = E("Qai,Qkc->aikc", self.vo, self.ov, optimize=True)
        self.y = (
            2 * ai_kc
            - self.ki_ac.transpose(2, 1, 0, 3)
            + 0.5 * E("ilad,ldkc->aikc", self.u, self.ell, optimize=True)
        )
        self.fp_vv = self.f_vv - E("klbd,ldkc->bc", self.u, self.k)
        self.fp_oo = self.f_oo + E("ljcd,kdlc->kj", self.u, self.k)
        # The ladder's dressed tile, whole here; the phase forms it by block.
        self.acbd = E("Qac,Qbd->acbd", self.vv, self.vv, optimize=True)

    def __call__(self, r1, r2, terms=False):
        E = lambda s, *xs: np.einsum(s, *xs, optimize=True)  # noqa: E731 -- a shorthand local to these lines
        cs, t2, u, k, ell = self.cs, self.cs.t2, self.u, self.k, self.ell
        oo, ov, vo, vv = self.oo, self.ov, self.vo, self.vv
        ur = 2 * r2 - cd.swap(r2)
        out = {}
        # The first-order dress along R1 (zero blocks at R1 = 0).
        if np.any(r1):
            bx_full, fx = first_order_dress(cs, r1)
            bx = cs.blocks(bx_full)
            xoo, xvo, xvv = bx["oo"], bx["vo"], bx["vv"]
            a, v = cs.act, cs.vir
            gx_oo, gx_ov, gx_vo, gx_vv = fx[a, a], fx[a, v], fx[v, a], fx[v, v]
        else:
            xoo, xvo, xvv = np.zeros_like(oo), np.zeros_like(vo), np.zeros_like(vv)
            gx_oo = np.zeros_like(self.f_oo)
            gx_ov = np.zeros_like(self.f_ov)
            gx_vv = np.zeros_like(self.f_vv)
            gx_vo = np.zeros_like(self.f_ov.T)

        # Singles.
        zr = E("kicd,Qkc->Qid", ur, ov)
        out["A1"] = E("Qad,Qid->ia", xvv, self.z) + E("Qad,Qid->ia", vv, zr)
        x_kilc = E("Qki,Qlc->kilc", xoo, ov)
        out["B1"] = -E("klac,kilc->ia", ur, self.g_kilc) - E("klac,kilc->ia", u, x_kilc)
        out["C1"] = E("ikac,kc->ia", ur, self.f_ov) + E("ikac,kc->ia", u, gx_ov)
        out["D1"] = gx_vo.T.copy()

        # The ladder: R2 over the dressed tile, t2 over the mixed tile.
        out["ladder R2"] = E("ijcd,acbd->ijab", r2, self.acbd)
        mixed = E("Qac,Qbd->acbd", xvv, vv) + E("Qac,Qbd->acbd", vv, xvv)
        out["ladder mixed"] = E("ijcd,acbd->ijab", t2, mixed)
        # Ŝ's terms, by occupied block in the phase.
        aibj_x = E("Qai,Qbj->ijab", xvo, vo) + E("Qai,Qbj->ijab", vo, xvo)
        wx = (
            E("Qki,Qlj->klij", xoo, oo)
            + E("Qki,Qlj->klij", oo, xoo)
            + E("ijcd,kcld->klij", r2, k)
        )
        out["B2"] = E("klab,klij->ijab", r2, self.w) + E("klab,klij->ijab", t2, wx)
        ki_ac_x = E("Qki,Qac->kiac", xoo, vv) + E("Qki,Qac->kiac", oo, xvv)
        xs = ki_ac_x - 0.5 * E("liad,kdlc->kiac", r2, k)
        out["C2"] = (
            -0.5 * E("kjbc,kiac->ijab", r2, self.x)
            - 0.5 * E("kjbc,kiac->ijab", t2, xs)
            - E("kjac,kibc->ijab", r2, self.x)
            - E("kjac,kibc->ijab", t2, xs)
        )
        ys = (
            2 * E("Qai,Qkc->aikc", xvo, ov)
            - ki_ac_x.transpose(2, 1, 0, 3)
            + 0.5 * E("ilad,ldkc->aikc", ur, ell)
        )
        out["D2"] = 0.5 * E("jkbc,aikc->ijab", ur, self.y) + 0.5 * E(
            "jkbc,aikc->ijab", u, ys
        )
        fs_vv = gx_vv - E("klbd,ldkc->bc", ur, k)
        fs_oo = gx_oo + E("ljcd,kdlc->kj", ur, k)
        out["E2"] = (
            E("ijac,bc->ijab", r2, self.fp_vv)
            + E("ijac,bc->ijab", t2, fs_vv)
            - E("ikab,kj->ijab", r2, self.fp_oo)
            - E("ikab,kj->ijab", t2, fs_oo)
        )
        s1 = out["A1"] + out["B1"] + out["C1"] + out["D1"]
        s_hat = 0.5 * (aibj_x + out["B2"]) + out["C2"] + out["D2"] + out["E2"]
        out["(ai|bj)"] = aibj_x
        out["rest"] = cd.symmetrize(s_hat)
        s2 = out["ladder R2"] + out["ladder mixed"] + out["rest"]
        return (s1, s2, out) if terms else (s1, s2)


# ---------------------------------------------------------------------------
# The left sigma


def system(cs: Case) -> SimpleNamespace:
    """The case as `ccsd_gradient_dense.equations` reads it."""
    n, no, nf = cs.n_mo, cs.n_occ, cs.nf
    return SimpleNamespace(
        b=cs.b,
        h=cs.h,
        e=cs.eps,
        n=n,
        nocc=no,
        nf=nf,
        occ=slice(0, no),
        act=slice(nf, no),
        vir=slice(no, n),
    )


def left_sigma(cs: Case, l1, l2):
    """`L A`: Λ's residuals g1, g2 at L in λ's place, less those at zero
    (the inhomogeneous part, ∂E/∂t)."""
    sy = system(cs)
    at = cgd.equations(sy, cs.t1, cs.t2, l1, l2)
    zero = cgd.equations(sy, cs.t1, cs.t2, 0 * l1, 0 * l2)
    return at["g1"] - zero["g1"], at["g2"] - zero["g2"]


def eta(cs: Case):
    """η, `dE·R = ⟨η, R⟩`: `η1 = 2 F̃_ia`, `η2 = L_iajb = 2 (ia|jb) − (ib|ja)`."""
    ov = cs.b[:, cs.act, cs.vir]
    iajb = np.einsum("Qia,Qjb->ijab", ov, ov)
    return 2 * cs.f[cs.act, cs.vir], 2 * iajb - cd.swap(iajb)


def pairing(l1, l2, r1, r2) -> float:
    """`⟨L, R⟩`, the sum over every element of [L1, L2] and [R1, R2]."""
    return float(np.sum(l1 * r1) + np.sum(l2 * r2))


# ---------------------------------------------------------------------------
# The eigenproblem, dense


class Coordinates:
    """The symmetric doubles' coordinates: every (i, a) then the pairs
    (i, a) ≤ (j, b), a vector's coordinate its value at the pair, `w` the
    pairing's weight (2 for a pair of two elements, 1 for i = j, a = b)."""

    def __init__(self, o, v):
        self.o, self.v = o, v
        ov = o * v
        p, q = np.triu_indices(ov)
        self.p, self.q = p, q
        self.n = ov + p.size
        self.w = np.concatenate([np.ones(ov), np.where(p == q, 1.0, 2.0)])

    def coords(self, r1, r2):
        m = r2.transpose(0, 2, 1, 3).reshape(self.o * self.v, -1)
        return np.concatenate([r1.ravel(), m[self.p, self.q]])

    def vector(self, c):
        o, v = self.o, self.v
        ov = o * v
        r1 = c[:ov].reshape(o, v).copy()
        m = np.zeros((ov, ov))
        m[self.p, self.q] = c[ov:]
        m[self.q, self.p] = c[ov:]
        return r1, m.reshape(o, v, o, v).transpose(0, 2, 1, 3).copy()


def jacobian(cs: Case, sigma: RightSigma, co: Coordinates) -> np.ndarray:
    """A in the coordinates, column by column: the right sigma of each basis
    vector."""
    a = np.empty((co.n, co.n))
    for col in range(co.n):
        e = np.zeros(co.n)
        e[col] = 1.0
        r1, r2 = co.vector(e)
        a[:, col] = co.coords(*sigma(r1, r2))
    return a


def roots(a: np.ndarray, co: Coordinates, k: int):
    """The k right and left eigenpairs of smallest real part, each a real
    pair, R's phase pinned as an orbital's (`pinned`); each L scaled to
    `L·R = 1`."""
    w, vl, vr = scipy.linalg.eig(a, left=True, right=True)
    order = np.argsort(w.real)[:k]
    out = []
    for n in order:
        assert abs(w[n].imag) <= 1e-10 * abs(w[n].real), ("complex root", w[n])
        r = co.vector(pinned(vr[:, n : n + 1].real)[:, 0])
        # A left eigenvector of the coordinate matrix is W L in the pairing.
        l_c = vl[:, n].real / co.w
        lv = co.vector(l_c)
        s = pairing(*lv, *r)
        out.append((float(w[n].real), r, (lv[0] / s, lv[1] / s)))
    return out


# ---------------------------------------------------------------------------
# The transition densities


def fbar(cs: Case, l1, l2, t2, singles=True):
    """F̄(λ; t2), the λ-linear dressed density, `n_mo × n_mo`:
    `F̄_ai = λ_ia`, `F̄_kc = Σ_ia λ_ia u_ik^ac`, `F̄_bc = 2 Σ λ_ij^ab t_ij^ac`,
    `F̄_kj = −2 Σ λ_ij^ab t_ik^ab`; `singles = False` leaves out `F̄_ai`."""
    E = np.einsum
    a, v = cs.act, cs.vir
    u = 2 * t2 - cd.swap(t2)
    x = np.zeros((cs.n_mo, cs.n_mo))
    if singles:
        x[v, a] = l1.T
    x[a, v] = E("ia,ikac->kc", l1, u)
    x[v, v] = 2 * E("ijab,ijac->bc", l2, t2)
    x[a, a] = -2 * E("ijab,ikab->kj", l2, t2)
    return x


def undress(cs: Case, x):
    """`(1 − t)ᵀ X (1 + t)ᵀ`."""
    t = cs.singles(cs.t1)
    one = np.eye(cs.n_mo)
    return (one - t).T @ x @ (one + t).T


def reference(cs: Case):
    """2O, the reference's density, over every occupied orbital."""
    d = np.zeros((cs.n_mo, cs.n_mo))
    d[: cs.n_occ, : cs.n_occ] = 2 * np.eye(cs.n_occ)
    return d


def r0(cs: Case, omega, r1, r2) -> float:
    """`r0 = dE·R / ω`, `dE·R = 2 Σ_kc F̃_kc R_k^c + Σ (ia|jb) u(R)_ij^ab`."""
    e1, e2 = eta(cs)
    return pairing(e1, e2, r1, r2) / omega


def transition(cs: Case, lam, omega, r, ell):
    """`D^{0k}` and `D^{k0}`, undressed, with r0."""
    l1, l2 = lam
    r1, r2 = r
    rr0 = r0(cs, omega, r1, r2)
    d_ground = fbar(cs, l1, l2, cs.t2) + reference(cs)
    c = 2 * np.einsum("ijab,jb->ia", l2, r1)
    xt = cs.singles(r1).T
    d0k = (
        rr0 * d_ground
        + fbar(cs, l1, l2, r2, singles=False)
        + (d_ground @ xt - xt @ d_ground)
        + pairing(l1, l2, r1, r2) * reference(cs)
        + fbar(cs, c, 0 * l2, cs.t2)
    )
    dk0 = fbar(cs, ell[0], ell[1], cs.t2)
    return undress(cs, d0k), undress(cs, dk0), rr0


def dipoles(cs: Case):
    """The dipole operator's three MO matrices at the coordinate origin,
    `−r` (the electrons' charge)."""
    r = cs.mf.mol.intor("int1e_r")
    c = cs.mf.mo_coeff
    return [-(c.T @ r[x] @ c) for x in range(3)]


def strength(cs: Case, omega, d0k, dk0):
    """`f = (2/3) ω Σ_x M_0k M_k0`, and the moments."""
    mu = dipoles(cs)
    m0k = [float(np.sum(d0k * m)) for m in mu]
    mk0 = [float(np.sum(dk0 * m)) for m in mu]
    f = 2.0 / 3.0 * omega * sum(a * b for a, b in zip(m0k, mk0, strict=True))
    return f, m0k, mk0


# ---------------------------------------------------------------------------
# PySCF over the same fitted integrals


def pyscf_cc(cs: Case):
    """PySCF's RCCSD holding the script's amplitudes and the fitted
    integrals over the active orbitals."""
    eris = cgd.pyscf_eris(
        SimpleNamespace(b=cs.b, nf=cs.nf, nocc=cs.n_occ, e=cs.eps, mf=cs.mf)
    )
    cc = rccsd.RCCSD(cs.mf, frozen=cs.nf or None)
    cc.verbose = 0
    cc.max_cycle = 200
    cc.t1, cc.t2, cc.e_corr = cs.t1, cs.t2, cs.e_ccsd
    # EOM's diagonal builds its intermediates with no eris: hand it these.
    cc.ao2mo = lambda *_, **__: eris
    return cc, eris


def pyscf_eom(cs: Case):
    """PySCF's `EOMEESinglet`, its Davidson at 1e-10, the lowest roots."""
    cc, eris = pyscf_cc(cs)
    eom = eom_rccsd.EOMEESinglet(cc)
    eom.conv_tol = 1e-10
    eom.max_cycle = 200
    eom.max_space = 40
    eom.verbose = 0
    e, _ = eom.kernel(nroots=ROOTS, eris=eris)
    assert all(eom.converged), "PySCF's EOM-EE did not converge"
    return np.sort(np.asarray(e))


def pyscf_lambda(cs: Case):
    """PySCF's `solve_lambda`, mapped to λ's normalisation:
    `λ1 = 2 l1`, `λ2 = 2 l2 − l2ᵀ`."""
    cc, eris = pyscf_cc(cs)
    cc.conv_tol_normt = 1e-11
    l1, l2 = cc.solve_lambda(cs.t1, cs.t2, eris=eris)
    return 2 * l1, 2 * l2 - cd.swap(l2)


def fci_singlets(cs: Case, n: int):
    """The FCI singlets of a two-electron case over the same h and fitted
    integrals: the excitation energies, and the strengths
    `(2/3) ω Σ_x ⟨0|μ_x|k⟩²`."""
    eri = np.einsum("Qpq,Qrs->pqrs", cs.b, cs.b)
    solver = fci.direct_spin0.FCI()
    solver.conv_tol = 1e-14
    solver.nroots = n + 1
    e, ci = solver.kernel(cs.h, eri, cs.n_mo, (1, 1))
    mu = dipoles(cs)
    out = []
    for k in range(1, n + 1):
        dm = fci.direct_spin0.trans_rdm1(ci[0], ci[k], cs.n_mo, (1, 1))
        w = float(e[k] - e[0])
        out.append((w, 2.0 / 3.0 * w * sum(float(np.sum(dm * m)) ** 2 for m in mu)))
    return out


def groups(values, tolerance=1e-6):
    """Runs of consecutive values within `tolerance`: degenerate roots."""
    out = [[0]]
    for k in range(1, len(values)):
        if values[k] - values[k - 1] < tolerance:
            out[-1].append(k)
        else:
            out.append([k])
    return out


# ---------------------------------------------------------------------------
# The record


def summary(x) -> dict:
    """An array's `{norm, largest, probe}`, `probe` its row-major
    contraction with `sin(k + 1)`; in full where it has at most `FULL`
    elements."""
    x = np.asarray(x, dtype=float)
    flat = x.ravel()
    out = {
        "shape": list(x.shape),
        "norm": float(np.linalg.norm(flat)),
        "largest": float(np.max(np.abs(flat))) if flat.size else 0.0,
        "probe": float(np.sin(1.0 + np.arange(flat.size)) @ flat),
    }
    if flat.size <= FULL:
        out["values"] = x.tolist()
    return out


def relative(a, b) -> float:
    a = np.concatenate([np.ravel(x) for x in a])
    b = np.concatenate([np.ravel(x) for x in b])
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def tree_orbitals(cs: Case, atoms) -> np.ndarray:
    """The SCF's orbitals in the tree's AO normalisation: each row PySCF's
    divided by its contraction's norm (`molecule.py`)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("molecule_ref", STEPS / "molecule.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    basis = pyscf_basis(cd.ORBITAL, {s for s, _ in atoms})
    d = np.array([n for s, _ in atoms for n in module.contraction_norms(basis[s])])
    assert d.size == cs.mf.mol.nao
    return cs.mf.mo_coeff / d[:, None]


def run(name: str, atoms, frozen: int, arrays: bool, log=print) -> dict:
    t0 = time.perf_counter()
    cs = Case(atoms, frozen)
    o, v = cs.o, cs.v
    log(f"{name}: {frozen} frozen, {o} active, {v} virtual, E_corr {cs.e_ccsd:.12f}")
    sigma = RightSigma(cs)
    found = {}

    # The right sigma against the residual's central difference.
    rp = probes(o, v, 1.0, 1.0)
    s1, s2, terms = sigma(*rp, terms=True)
    plus = cs.omega(cs.t1 + STEP * rp[0], cs.t2 + STEP * rp[1])
    minus = cs.omega(cs.t1 - STEP * rp[0], cs.t2 - STEP * rp[1])
    fd = [(p - m) / (2 * STEP) for p, m in zip(plus, minus, strict=True)]
    found["right_against_difference"] = relative((s1, s2), fd)
    # The first-order blocks against the dressing's exact difference.
    bx, fx = first_order_dress(cs, rp[0])
    up = cd.full(cd.dress(cs.bl, cs.t1 + rp[0], frozen))
    down = cd.full(cd.dress(cs.bl, cs.t1 - rp[0], frozen))
    found["dress_against_difference"] = relative([bx], [(up - down) / 2])

    # The left sigma by the adjoint identity.
    lp = probes(o, v, 2.0, 3.0)
    g1, g2 = left_sigma(cs, *lp)
    lar = pairing(*lp, s1, s2)
    lar_ = pairing(g1, g2, *rp)
    norm = lambda *x: float(np.sqrt(pairing(*x, *x)))  # noqa: E731 -- a shorthand local to these lines
    scale = norm(*lp) * norm(s1, s2) + norm(g1, g2) * norm(*rp)
    found["adjoint"] = abs(lar - lar_) / scale

    # The dense eigenproblem.
    co = Coordinates(o, v)
    a = jacobian(cs, sigma, co)
    pairs = roots(a, co, ROOTS)
    omegas = np.array([w for w, _, _ in pairs])
    # λ from λ A = −η, in the coordinates: Aᵀ W λ = −W η.
    e1, e2 = eta(cs)
    lam = co.vector(np.linalg.solve(a.T * 1.0, -co.w * co.coords(e1, e2)) / co.w)

    record = {
        "name": name,
        "frozen": frozen,
        "n_occ": cs.n_occ,
        "n_act": o,
        "n_vir": v,
        "n_aux": int(cs.b.shape[0]),
        "scf_energy": float(cs.mf.e_tot),
        "ccsd_correlation_energy": cs.e_ccsd,
        "ccsd_iterations": cs.iterations,
        "dimension": co.n,
        "omega": omegas.tolist(),
    }
    roots_out = []
    traces = []
    for w, r, ell in pairs:
        d0k, dk0, rr0 = transition(cs, lam, w, r, ell)
        f, m0k, mk0 = strength(cs, w, d0k, dk0)
        traces += [abs(float(np.trace(d0k))), abs(float(np.trace(dk0)))]
        roots_out.append(
            {
                "omega": w,
                "r0": rr0,
                "singles_weight": float(np.sum(r[0] ** 2) / pairing(*r, *r)),
                "m0k": m0k,
                "mk0": mk0,
                "strength": f,
                "trace_d0k": float(np.trace(d0k)),
                "trace_dk0": float(np.trace(dk0)),
            }
        )
    found["trace"] = max(traces)
    record["roots"] = roots_out

    if name == "h2_ccpvdz":
        exact = fci_singlets(cs, co.n)
        fw = [w for w, _ in exact]
        fs = [s for _, s in exact]
        eom_f = [x["strength"] for x in roots_out]
        found["omega_against_fci"] = max(
            abs(w - x) for w, x in zip(omegas, fw[:ROOTS], strict=True)
        )
        gaps = []
        for g in groups(fw[: ROOTS + 4]):
            if g[0] < ROOTS and g[-1] < ROOTS:
                gaps.append(abs(sum(eom_f[k] for k in g) - sum(fs[k] for k in g)))
        found["strength_against_fci"] = max(gaps)
        record["fci"] = {"omega": fw[:ROOTS], "strength": fs[:ROOTS]}
        bars = {
            "omega_against_fci": FCI_OMEGA_BAR,
            "strength_against_fci": FCI_STRENGTH_BAR,
        }
    else:
        p_omega = pyscf_eom(cs)
        found["omega_against_pyscf"] = float(np.max(np.abs(omegas - p_omega)))
        p_l1, p_l2 = pyscf_lambda(cs)
        found["lambda_against_pyscf"] = float(
            max(np.max(np.abs(lam[0] - p_l1)), np.max(np.abs(lam[1] - p_l2)))
        )
        record["pyscf_omega"] = p_omega.tolist()
        bars = {
            "omega_against_pyscf": EIGENVALUE_BAR,
            "lambda_against_pyscf": LAMBDA_BAR,
        }
    bars |= {
        "right_against_difference": DIFFERENCE_BAR,
        "dress_against_difference": DRESS_BAR,
        "adjoint": ADJOINT_BAR,
        "trace": TRACE_BAR,
    }
    record["found"] = found
    record["term_largest"] = {k: float(np.max(np.abs(x))) for k, x in terms.items()}
    log(f"  ω {omegas}")
    log(f"  found {found}")
    for key, bar in bars.items():
        assert found[key] < bar, (name, key, found[key], bar)

    if arrays:
        w, r, ell = pairs[0]
        record["arrays"] = {
            "c": summary(tree_orbitals(cs, atoms)),
            "eps": summary(cs.eps),
            "t1": summary(cs.t1),
            "t2": cs.t2.tolist(),
            "lambda1": summary(lam[0]),
            "lambda2": lam[1].tolist(),
            "root": {
                "omega": w,
                "r1": r[0].tolist(),
                "r2": r[1].tolist(),
                "l1": ell[0].tolist(),
                "l2": ell[1].tolist(),
            },
            "at_probes": {
                "first_order": {k: summary(x) for k, x in cs.blocks(bx).items()},
                "fock_first_order": summary(fx),
                "right": {k: summary(x) for k, x in terms.items()}
                | {
                    "sigma1": summary(s1),
                    "sigma2": summary(s2),
                },
                "left": {"sigma1": summary(g1), "sigma2": summary(g2)},
                "pairing": lar,
            },
        }
        d0k, dk0, _ = transition(cs, lam, w, r, ell)
        record["arrays"]["root"]["d0k"] = summary(d0k)
        record["arrays"]["root"]["dk0"] = summary(dk0)
        # The orbitals' matrix in full: the device case's frame.
        record["arrays"]["c"]["values"] = tree_orbitals(cs, atoms).tolist()
    log(f"  {time.perf_counter() - t0:.1f} s")
    return record


def main():
    cases = [
        ("h2o_ccpvdz", water(), 0, False),
        ("h2o_ccpvdz_fc", water(), 1, True),
        ("h2_ccpvdz", H2, 0, False),
    ]
    record = {
        "generator": "cc/gpu/tests/data/eom_ccsd_dense.py",
        "pyscf": pyscf.__version__,
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "geometry": (
            "steps/tests/data/runs/h2o_ccpvdz/h2o_ccpvdz.xyz, Angstrom; H2 at 1.4 bohr"
        ),
        "basis": "cc-pVDZ / cc-pVDZ-JKFIT, this tree's documents",
        "step": STEP,
        "bars": {
            "right_against_difference": DIFFERENCE_BAR,
            "dress_against_difference": DRESS_BAR,
            "adjoint": ADJOINT_BAR,
            "omega_against_pyscf": EIGENVALUE_BAR,
            "lambda_against_pyscf": LAMBDA_BAR,
            "trace": TRACE_BAR,
            "omega_against_fci": FCI_OMEGA_BAR,
            "strength_against_fci": FCI_STRENGTH_BAR,
        },
        "cases": [run(*case) for case in cases],
    }
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
