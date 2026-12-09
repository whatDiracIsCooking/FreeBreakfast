"""The dense check of `docs/ccsd_gradient.md`: every equation of that page
evaluated literally in NumPy over the fitted integrals of PySCF's DF-RHF,
and its gradient held to a Richardson central difference of its own
energy. It writes `ccsd_gradient_terms.json`.

The page's quantities, in its notation ("The equations"):

- the t1-dressed blocks B̂ = X B Y, ĥ and F̂, X = 1 − T, Y = 1 + T;
- Λ's two residuals (`equations`): Λ2's term by term, Λ1 as the dressed
  generalized Fock matrix's commutator; Λ solved by Jacobi with DIIS
  from λ = t;
- the dressed densities D̂ and Γ̂3, Γ̂3 block by block, then D and Γ3
  undressed, `D = Xᵀ D̂ Yᵀ`, `Γ3_Q = Xᵀ Γ̂3_Q Yᵀ`, symmetrized;
- F̃, the frozen-active block, the Z-vector's ℓ and z by a dense solve of
  `M z = ℓ`, the relaxed D and Γ3, W;
- the store S⁰ = −½ Γ3_rel against B at the scale s = −1, and the six
  terms.

Beside the page's equations, `residual_tape` writes the amplitudes'
residual over the dressed blocks on a tape of einsum statements, and its
reverse mode gives the same Λ residuals, D and Γ3 at any amplitudes and
multipliers: what shows that the page's Λ terms are the residual terms'
transposes and Γ̂3's blocks their adjoints. The tape's residual is
`docs/ccsd.md`'s, term by term in its arrangement (`Ω = Ω^lad + Ŝ + P Ŝ`),
and is held to `ccsd_dense.residuals` and PySCF's `rccsd.update_amps` at
perturbed amplitudes.

The energy side is `ccsd_dense.py`'s (#3165): the amplitudes are its
`solve` over this script's B, and the Richardson difference is of its
energy, `E_scf + E_corr`, over its own `fitted` B at each geometry.

The cases: experimental/ccsd's skewed water in cc-pVDZ / cc-pVDZ-JKFIT,
every electron and the oxygen 1s frozen. The SCF is converged to
`conv_tol` 1e-12 Eh and `conv_tol_grad` 1e-11, one tighter than
`ccsd_dense`'s, since a difference over h = 1e-3 bohr carries each
energy's error times 1e3; the amplitudes stop at `ccsd_dense`'s
1e-11 Eh and 1e-10, Λ at an update of 1e-11.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        steps/tests/data/ccsd_gradient_dense.py

`--time` times one energy and prints the difference's estimate.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "tools" / "emit"))

import ccsd_dense  # noqa: E402
import mp2_gradient_reference as gradient_reference  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from mp2_hessian_dense import Integrals  # noqa: E402
from pyscf import df, gto, scf  # noqa: E402
from pyscf.cc import rccsd  # noqa: E402

OUT = HERE / "ccsd_gradient_terms.json"
ANGSTROM_PER_BOHR = 0.529177210903  # CODATA 2018, `molecule.py`'s
# experimental/ccsd/water_skew.xyz, Angstrom.
SKEW_WATER_ANGSTROM = [
    ("O", (0.000000, 0.000000, 0.117300)),
    ("H", (0.030000, 0.757200, -0.469200)),
    ("H", (-0.050000, -0.700000, -0.520000)),
]
ATOMS = [
    (s, tuple(x / ANGSTROM_PER_BOHR for x in xyz)) for s, xyz in SKEW_WATER_ANGSTROM
]
CASE = gradient_reference.CASES[0]  # cc-pVDZ / cc-pVDZ-JKFIT, neutral
CASES = [("h2o_ccpvdz", 0), ("h2o_ccpvdz_fc", 1)]
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-11
LAMBDA_TOL = 1e-11
MAX_CYCLE = 200
STEPS = (1e-3, 2e-3)  # bohr

# The bars (docs/ccsd_gradient.md, "The bars").
GRADIENT_BAR = 1e-7  # hartree/bohr, the DF-MP2 gradient's
LAMBDA_BAR = 1e-8  # PySCF's stopping point
DENSITY_BAR = 1e-8
IDENTITY_BAR = 1e-10  # Eh
INVARIANCE_BAR = 1e-9  # Λ's convergence
SUM_RULE_BAR = 1e-8
ROUNDING_BAR = 1e-10  # the reverse mode and the residual against PySCF's


# ---------------------------------------------------------------------------
# Reverse mode over einsum statements


class Var:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v


class Tape:
    def __init__(self):
        self.ops = []

    def einsum(self, spec, *xs, c=1.0):
        out = Var(c * np.einsum(spec, *[x.v for x in xs], optimize=True))
        self.ops.append(("einsum", spec, xs, c, out))
        return out

    def add(self, *terms):
        out = Var(sum(c * x.v for c, x in terms))
        self.ops.append(("add", terms, out))
        return out

    def block(self, x, idx):
        out = Var(x.v[idx])
        self.ops.append(("block", x, idx, out))
        return out

    def embed(self, x, shape, idx):
        v = np.zeros(shape)
        v[idx] = x.v
        out = Var(v)
        self.ops.append(("embed", x, idx, out))
        return out

    def grad(self, out, wrt):
        g = {id(out): np.ones_like(out.v)}

        def acc(x, val):
            k = id(x)
            g[k] = g[k] + val if k in g else val

        for op in reversed(self.ops):
            kind = op[0]
            o = op[-1]
            go = g.get(id(o))
            if go is None:
                continue
            if kind == "einsum":
                _, spec, xs, c, _ = op
                ins, osub = spec.split("->")
                ins = ins.split(",")
                for k, x in enumerate(xs):
                    others = [ins[j] for j in range(len(xs)) if j != k] + [osub]
                    arrays = [xs[j].v for j in range(len(xs)) if j != k] + [go]
                    assert set(ins[k]) <= set("".join(others)), spec
                    s = ",".join(others) + "->" + ins[k]
                    acc(x, c * np.einsum(s, *arrays, optimize=True))
            elif kind == "add":
                for c, x in op[1]:
                    acc(x, c * go)
            elif kind == "block":
                x, idx = op[1], op[2]
                full = np.zeros_like(x.v)
                full[idx] = go
                acc(x, full)
            elif kind == "embed":
                x, idx = op[1], op[2]
                acc(x, go[idx])
        return [g.get(id(x), np.zeros_like(x.v)) for x in wrt]


# ---------------------------------------------------------------------------
# The SCF and the fitted integrals


def converge(atoms, dm0=None):
    """The DF-RHF at `atoms` (bohr) over the case's sets."""
    orbital, aux, _ = gradient_reference.bases({**CASE, "atoms": atoms})
    mol = gto.M(atom=atoms, unit="Bohr", basis=orbital, charge=0, cart=False, verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis=aux)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = MAX_CYCLE
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


class EnergyIntegrals:
    """The integrals the energy reads: (P|mn), (P|Q) and h."""

    def __init__(self, mf):
        mol, aux = mf.mol, mf.with_df.auxmol
        t = df.incore.aux_e2(mol, aux, "int3c2e")
        self.t = np.ascontiguousarray(t.transpose(2, 0, 1))
        self.m = aux.intor("int2c2e")
        self.h = scf.hf.get_hcore(mol)


class System:
    """The SCF's orbitals, the fitted B over every orbital, h in the MO
    basis, and the counts; `derivatives` loads the gradient's integrals."""

    def __init__(self, mf, frozen, derivatives=True):
        self.mf = mf
        self.ints = Integrals(mf) if derivatives else EnergyIntegrals(mf)
        c, e = mf.mo_coeff, mf.mo_energy
        self.c, self.e = c, e
        self.n = c.shape[1]
        self.nocc = int(np.count_nonzero(mf.mo_occ > 0))
        self.nf = frozen
        self.L = np.linalg.cholesky(self.ints.m)
        self.K = np.linalg.inv(self.L)
        tmo = np.einsum("Pmn,mp,nq->Ppq", self.ints.t, c, c, optimize=True)
        self.b = np.einsum("QP,Ppq->Qpq", self.K, tmo)
        self.h = c.T @ self.ints.h @ c
        self.enuc = mf.mol.energy_nuc()
        self.occ = slice(0, self.nocc)
        self.act = slice(frozen, self.nocc)
        self.vir = slice(self.nocc, self.n)


# ---------------------------------------------------------------------------
# The residual over the dressed blocks, on the tape


def residual_tape(sy: System, h, b, t1, t2, l1=None, l2=None):
    """L = E + Σ λ1·r1 + Σ λ2·r2 over the dressed blocks, on a tape: the
    tape and its named values. Without multipliers, L is the energy."""
    tp = Tape()
    n, no = sy.n, sy.nocc
    occ, act, vir = sy.occ, sy.act, sy.vir
    H, Bv = Var(h), Var(b)
    T1, T2 = Var(t1), Var(t2)
    eye = Var(np.eye(n))
    eocc = Var(np.eye(no))
    tm = tp.embed(tp.einsum("ia->ai", T1), (n, n), (vir, act))
    x = tp.add((1.0, eye), (-1.0, tm))
    y = tp.add((1.0, eye), (1.0, tm))
    bh = tp.einsum("pr,Qrs,sq->Qpq", x, Bv, y)
    hh = tp.einsum("pr,rs,sq->pq", x, H, y)
    bo = tp.block(bh, (slice(None), occ, occ))
    dh = tp.einsum("Qkl,kl->Q", bo, eocc)
    jj = tp.einsum("Qpq,Q->pq", bh, dh)
    kk = tp.einsum(
        "Qpk,Qkq->pq",
        tp.block(bh, (slice(None), slice(None), occ)),
        tp.block(bh, (slice(None), occ, slice(None))),
    )
    f = tp.add((1.0, hh), (2.0, jj), (-1.0, kk))
    eref = tp.add(
        (2.0, tp.einsum("kl,kl->", tp.block(hh, (occ, occ)), eocc)),
        (2.0, tp.einsum("Q,Q->", dh, dh)),
        (-1.0, tp.einsum("Qkl,Qlk->", bo, bo)),
    )
    a_ = slice(None)
    bov = tp.block(bh, (a_, act, vir))
    bvo = tp.block(bh, (a_, vir, act))
    boo = tp.block(bh, (a_, act, act))
    bvv = tp.block(bh, (a_, vir, vir))
    fov = tp.block(f, (act, vir))
    fvo = tp.block(f, (vir, act))
    foo = tp.block(f, (act, act))
    fvv = tp.block(f, (vir, vir))
    u = tp.add((2.0, T2), (-1.0, tp.einsum("ijab->ijba", T2)))
    ecorr = tp.einsum("Qia,Qjb,ijab->", bov, bov, u)
    # Singles.
    r1 = tp.add(
        (1.0, tp.einsum("ai->ia", fvo)),
        (1.0, tp.einsum("kicd,Qad,Qkc->ia", u, bvv, bov)),
        (-1.0, tp.einsum("klac,Qki,Qlc->ia", u, boo, bov)),
        (1.0, tp.einsum("kc,ikac->ia", fov, u)),
    )
    # Doubles.
    ovov = tp.einsum("Qia,Qjb->iajb", bov, bov)
    first = tp.einsum("Qai,Qbj->ijab", bvo, bvo)
    ladder = tp.einsum("ijcd,Qac,Qbd->ijab", T2, bvv, bvv)
    wkl = tp.add(
        (1.0, tp.einsum("Qki,Qlj->klij", boo, boo)),
        (1.0, tp.einsum("ijcd,kcld->klij", T2, ovov)),
    )
    hh_ladder = tp.einsum("klab,klij->ijab", T2, wkl)
    ki_ac = tp.einsum("Qki,Qac->kiac", boo, bvv)
    xi = tp.add((1.0, ki_ac), (-0.5, tp.einsum("liad,kdlc->kiac", T2, ovov)))
    cterm = tp.add(
        (-0.5, tp.einsum("kjbc,kiac->ijab", T2, xi)),
        (-1.0, tp.einsum("kjac,kibc->ijab", T2, xi)),
    )
    lov = tp.add((2.0, ovov), (-1.0, tp.einsum("ldkc->lckd", ovov)))
    yi = tp.add(
        (2.0, tp.einsum("Qai,Qkc->aikc", bvo, bov)),
        (-1.0, tp.einsum("kiac->aikc", ki_ac)),
        (0.5, tp.einsum("ilad,ldkc->aikc", u, lov)),
    )
    dterm = tp.einsum("jkbc,aikc->ijab", u, yi, c=0.5)
    gvv = tp.add((1.0, fvv), (-1.0, tp.einsum("klbd,ldkc->bc", u, ovov)))
    goo = tp.add((1.0, foo), (1.0, tp.einsum("ljcd,kdlc->kj", u, ovov)))
    eterm = tp.add(
        (1.0, tp.einsum("ijac,bc->ijab", T2, gvv)),
        (-1.0, tp.einsum("ikab,kj->ijab", T2, goo)),
    )
    # Ŝ = ½ ((ai|bj)~ + B2) + C2 + D2 + E2, Ω2 = ladder + Ŝ + P(Ŝ).
    s_hat = tp.add(
        (0.5, first), (0.5, hh_ladder), (1.0, cterm), (1.0, dterm), (1.0, eterm)
    )
    r2 = tp.add((1.0, ladder), (1.0, s_hat), (1.0, tp.einsum("ijab->jiba", s_hat)))
    terms = [(1.0, eref), (1.0, ecorr)]
    if l1 is not None:
        terms.append((1.0, tp.einsum("ia,ia->", Var(l1), r1)))
        terms.append((1.0, tp.einsum("ijab,ijab->", Var(l2), r2)))
    lag = tp.add(*terms)
    return tp, dict(
        H=H, B=Bv, T1=T1, T2=T2, r1=r1, r2=r2, eref=eref, ecorr=ecorr, L=lag, f=f
    )


# ---------------------------------------------------------------------------
# The page's equations


def equations(sy, t1, t2, l1, l2):
    """The page's Λ residuals g1, g2, its D̂ and Γ̂3 block by block, and D
    and Γ3 undressed and symmetrized, literally ("The equations")."""
    E = np.einsum
    n, no, nf = sy.n, sy.nocc, sy.nf
    occ, act, vir = sy.occ, sy.act, sy.vir
    tm = np.zeros((n, n))
    tm[vir, act] = t1.T
    x, y = np.eye(n) - tm, np.eye(n) + tm
    bh = E("pr,Qrs,sq->Qpq", x, sy.b, y, optimize=True)
    hh = x @ sy.h @ y
    dh = E("Qkk->Q", bh[:, occ, occ])
    f = hh + 2 * E("Qpq,Q->pq", bh, dh) - E("Qpk,Qkq->pq", bh[:, :, occ], bh[:, occ, :])
    o_, v_ = slice(nf, no), vir
    bov, bvo, boo, bvv = bh[:, o_, v_], bh[:, v_, o_], bh[:, o_, o_], bh[:, v_, v_]
    fov, foo, fvv = f[o_, v_], f[o_, o_], f[v_, v_]
    ovov = E("Qia,Qjb->iajb", bov, bov)
    lov = 2 * ovov - ovov.transpose(0, 3, 2, 1)
    u = 2 * t2 - t2.transpose(0, 1, 3, 2)
    lb = 2 * l2
    gvv = fvv - E("klbd,ldkc->bc", u, ovov)
    goo = foo + E("ljcd,kdlc->kj", u, ovov)
    inner1 = E("Qki,Qac->kiac", boo, bvv) - 0.5 * E("liad,kdlc->kiac", t2, ovov)
    inner2 = (
        2 * E("Qai,Qkc->aikc", bvo, bov)
        - E("Qac,Qki->aikc", bvv, boo)
        + 0.5 * E("ilad,ldkc->aikc", u, lov)
    )
    wkl = E("Qki,Qlj->klij", boo, boo) + E("ijcd,kcld->klij", t2, ovov)
    # Adjoint weights.
    phi_vv = E("ijab,ijac->bc", lb, t2)
    phi_oo = -E("ijab,ikab->kj", lb, t2)
    i1 = -0.5 * E("ijab,kjbc->kiac", lb, t2) - E("ijba,kjbc->kiac", lb, t2)
    i2 = 0.5 * E("ijab,jkbc->aikc", lb, u)
    wh = E("ijab,klab->klij", l2, t2)
    # Λ2: T (direct) and U (through u).
    tt = (
        E("ijab,Qac,Qbd->ijcd", l2, bvv, bvv, optimize=True)
        + E("ijab,klij->klab", l2, wkl)
        + E("klij,kcld->ijcd", wh, ovov)
        - 0.5 * E("ijab,kiac->kjbc", lb, inner1)
        - E("ijab,kibc->kjac", lb, inner1)
        - 0.5 * E("kiac,kdlc->liad", i1, ovov)
        + E("ijab,bc->ijac", lb, gvv)
        - E("ijab,kj->ikab", lb, goo)
    )
    yp = E("ia,Qad->Qid", l1, bvv)
    vp = E("Qki,ia->Qka", boo, l1)
    uu = (
        ovov.transpose(0, 2, 1, 3)
        + E("Qkc,Qid->kicd", bov, yp)
        - E("Qka,Qlc->klac", vp, bov)
        + E("ia,kc->ikac", l1, fov)
        + 0.5 * E("ijab,aikc->jkbc", lb, inner2)
        + 0.5 * E("aikc,ldkc->ilad", i2, lov)
        - E("bc,ldkc->klbd", phi_vv, ovov)
        + E("kj,kdlc->ljcd", phi_oo, ovov)
    )
    g2 = tt + 2 * uu - uu.transpose(0, 1, 3, 2)
    g2 = 0.5 * (g2 + g2.transpose(1, 0, 3, 2))
    # Ō = ∂L/∂(ia|jb).
    ib = (
        E("ijab->iajb", u)
        + E("klij,ijcd->kcld", wh, t2)
        - 0.5 * E("kiac,liad->kdlc", i1, t2)
        - E("bc,klbd->ldkc", phi_vv, u)
        + E("kj,ljcd->kdlc", phi_oo, u)
    )
    i2b = 0.5 * E("aikc,ilad->ldkc", i2, u)
    ib += 2 * i2b - i2b.transpose(0, 3, 2, 1)
    # Φ = ∂L/∂F̂ and D̂.
    phi = np.zeros((n, n))
    phi[v_, o_] = l1.T
    phi[o_, v_] = E("ia,ikac->kc", l1, u)
    phi[v_, v_] = phi_vv
    phi[o_, o_] = phi_oo
    dhat = phi.copy()
    dhat[occ, occ] += 2 * np.eye(no)
    # Γ̂3 by blocks.
    g = np.zeros_like(bh)
    eo = np.eye(no)
    g[:, occ, occ] += 4 * E("Q,kl->Qkl", dh, eo) - 2 * bh[:, occ, occ].transpose(
        0, 2, 1
    )
    g += 2 * E("pq,Q->Qpq", phi, dh)
    ph = E("pq,Qpq->Q", phi, bh)
    g[:, occ, occ] += 2 * E("Q,kl->Qkl", ph, eo)
    g[:, :, occ] -= E("pq,Qkq->Qpk", phi, bh[:, occ, :])
    g[:, occ, :] -= E("Qpk,pq->Qkq", bh[:, :, occ], phi)
    goo_ = np.zeros_like(boo)
    gov = np.zeros_like(bov)
    gvo = np.zeros_like(bvo)
    gvv_ = np.zeros_like(bvv)
    gov += E("iajb,Qjb->Qia", ib + ib.transpose(2, 3, 0, 1), bov)
    yq = E("kicd,Qkc->Qid", u, bov)
    gvv_ += E("ia,Qid->Qad", l1, yq)
    gov += E("kicd,Qid->Qkc", u, yp)
    vq = E("klac,Qlc->Qka", u, bov)
    goo_ -= E("ia,Qka->Qki", l1, vq)
    gov -= E("klac,Qka->Qlc", u, vp)
    gvo += 2 * E("ijab,Qbj->Qai", l2, bvo)
    gvv_ += 2 * E("ijab,ijcd,Qbd->Qac", l2, t2, bvv, optimize=True)
    goo_ += 2 * E("klij,Qlj->Qki", wh, boo)
    goo_ += E("kiac,Qac->Qki", i1, bvv)
    gvv_ += E("kiac,Qki->Qac", i1, boo)
    gvv_ -= E("aikc,Qki->Qac", i2, boo)
    goo_ -= E("aikc,Qac->Qki", i2, bvv)
    gvo += 2 * E("aikc,Qkc->Qai", i2, bov)
    gov += 2 * E("aikc,Qai->Qkc", i2, bvo)
    g[:, o_, o_] += goo_
    g[:, o_, v_] += gov
    g[:, v_, o_] += gvo
    g[:, v_, v_] += gvv_
    # Λ1: the dressed generalized Fock's commutator.
    comm = hh.T @ dhat - dhat @ hh.T + E("Qrp,Qrq->pq", bh, g) - E("Qpr,Qqr->pq", g, bh)
    g1 = comm[v_, o_].T
    # Undressed.
    dm = x.T @ dhat @ y.T
    g3 = E("rp,Qrs,qs->Qpq", x, g, y, optimize=True)
    return dict(
        g1=g1,
        g2=g2,
        dhat=dhat,
        ghat=g,
        d=0.5 * (dm + dm.T),
        g3=0.5 * (g3 + g3.transpose(0, 2, 1)),
        bh=bh,
        hh=hh,
    )


def solve_lambda(sy, t1, t2):
    """Jacobi with DIIS from λ = t, to an update under LAMBDA_TOL."""
    na = sy.nocc - sy.nf
    e = sy.e[sy.nf :]
    eia = e[:na, None] - e[None, na:]
    eijab = eia[:, None, :, None] + eia[None, :, None, :]
    l1, l2 = t1.copy(), t2.copy()
    hist = []
    for it in range(MAX_CYCLE):
        q = equations(sy, t1, t2, l1, l2)
        n1, n2 = l1 + q["g1"] / eia, l2 + q["g2"] / eijab
        vec = np.concatenate([n1.ravel(), n2.ravel()])
        err = vec - np.concatenate([l1.ravel(), l2.ravel()])
        hist = (hist + [(vec, err)])[-8:]
        m = len(hist)
        a = -np.ones((m + 1, m + 1))
        a[m, m] = 0.0
        for i in range(m):
            for j in range(m):
                a[i, j] = hist[i][1] @ hist[j][1]
        rhs = np.zeros(m + 1)
        rhs[m] = -1.0
        cf = np.linalg.solve(a, rhs)[:m]
        vec = sum(c * h[0] for c, h in zip(cf, hist, strict=True))
        l1 = vec[: l1.size].reshape(l1.shape)
        l2 = vec[l1.size :].reshape(l2.shape)
        if abs(err).max() < LAMBDA_TOL:
            return l1, l2, it + 1
    raise RuntimeError("Λ did not converge")


# ---------------------------------------------------------------------------
# The response


def g_of(sy, x):
    """G(X) = J(X) − ½ K(X) over the fit, in the MO basis."""
    b = sy.b
    d = np.einsum("Qrs,rs->Q", b, x)
    k = np.einsum("Qpr,rs,Qsq->pq", b, x, b, optimize=True)
    return np.einsum("Qpq,Q->pq", b, d) - 0.5 * k


def separable(sy, dz):
    """Γ3 of Γz = Dz ⊗ D_HF + D_HF ⊗ Dz − ½ (Dz_ps D_HF,rq + D_HF,ps Dz_rq)."""
    b = sy.b
    dhf = np.zeros((sy.n, sy.n))
    dhf[sy.occ, sy.occ] = 2.0 * np.eye(sy.nocc)
    d = np.einsum("Qrs,rs->Q", b, dhf)
    dzq = np.einsum("Qrs,rs->Q", b, dz)
    return (
        np.einsum("pq,Q->Qpq", dz, d)
        + np.einsum("pq,Q->Qpq", dhf, dzq)
        - 0.5 * np.einsum("pr,Qrs,sq->Qpq", dz, b, dhf, optimize=True)
        - 0.5 * np.einsum("pr,Qrs,sq->Qpq", dhf, b, dz, optimize=True)
    )


def gfock(sy, d, g3):
    """F̃_pq = Σ_r h_pr D_rq + Σ_Qr B_Q,pr Γ3_Q,qr."""
    return sy.h @ d + np.einsum("Qpr,Qqr->pq", sy.b, g3)


def response(sy, d, g3):
    e = sy.e
    f, a, o, v = slice(0, sy.nf), sy.act, sy.occ, sy.vir
    n, no = sy.n, sy.nocc
    nv = n - no
    ft = gfock(sy, d, g3)
    asym = ft - ft.T
    dz = np.zeros((n, n))
    if sy.nf:
        x = -asym[f, a] / (e[f][:, None] - e[None, a])
        dz[f, a] = x
        dz[a, f] = x.T
    ell = -asym[v, o] - 2.0 * g_of(sy, dz)[v, o]

    def m_of(z):
        dd = np.zeros((n, n))
        dd[v, o] = 2.0 * z
        dd[o, v] = 2.0 * z.T
        return (e[v][:, None] - e[None, o]) * z + g_of(sy, dd)[v, o]

    cols = []
    for k in range(nv * no):
        unit = np.zeros(nv * no)
        unit[k] = 1.0
        cols.append(m_of(unit.reshape(nv, no)).ravel())
    z = np.linalg.solve(np.array(cols).T, ell.ravel()).reshape(nv, no)
    dz[v, o] = z
    dz[o, v] = z.T
    g3z = separable(sy, dz)
    occ = np.zeros(n)
    occ[o] = 1.0
    gz = g_of(sy, dz)
    # W = ½ (F̃ + F̃ᵀ) + ½ (ε_p + ε_q) Dz_pq + (O_p + O_q) G(Dz)_pq.
    w = (
        0.5 * (ft + ft.T)
        + 0.5 * (e[:, None] + e[None, :]) * dz
        + (occ[:, None] + occ[None, :]) * gz
    )
    drel, g3rel = d + dz, g3 + g3z
    fl = gfock(sy, drel, g3rel)
    return dict(
        ft=ft,
        ell=ell,
        z=z,
        dz=dz,
        drel=drel,
        g3rel=g3rel,
        w=w,
        invariance_oo=float(abs(asym[a, a]).max()),
        invariance_vv=float(abs(asym[v, v]).max()),
        invariance_ff=float(abs(asym[f, f]).max()) if sy.nf else 0.0,
        stationarity=float(abs(fl - fl.T).max()),
        w_against_relaxed=float(abs(w - 0.5 * (fl + fl.T)).max()),
    )


# ---------------------------------------------------------------------------
# The gradient


def gradient_terms(sy, rs):
    """The six terms, n_atom × 3 each, the two-electron ones through the
    store S⁰ = −½ Γ3_rel against B at s = −1, and the same total by the
    fitted B's derivative in the half gauge."""
    ints, c = sy.ints, sy.c
    mol = sy.mf.mol
    ipkin = mol.intor("int1e_ipkin", comp=3)
    dao = c @ rs["drel"] @ c.T
    wao = c @ rs["w"] @ c.T
    s0 = -0.5 * rs["g3rel"]
    store = np.einsum("QP,Qpq->Ppq", sy.K, s0)  # S = L⁻ᵀ S⁰
    scale = -1.0
    gam = 2.0 * scale * np.einsum("Ppq,mp,nq->Pmn", store, c, c, optimize=True)
    x0 = np.einsum("Qpq,Rpq->QR", s0, sy.b)
    wk = 0.5 * sy.K.T @ (x0 + x0.T) @ sy.K  # W[S⁰, B]
    nat = mol.natm
    names = ("kinetic", "potential", "overlap", "three_center", "metric")
    out = {k: np.zeros(3 * nat) for k in names}
    half = np.zeros(3 * nat)
    for x in range(3 * nat):
        a, k = divmod(x, 3)
        h1, s1, t1, m1 = ints.first(x)
        kin = -((ints.ao == a)[:, None] * ipkin[k])
        kin = kin + kin.T
        out["kinetic"][x] = np.sum(dao * kin)
        out["potential"][x] = np.sum(dao * (h1 - kin))
        out["overlap"][x] = -np.sum(wao * s1)
        out["three_center"][x] = np.sum(gam * t1)
        out["metric"][x] = np.sum(wk * m1)
        mx = sy.K @ m1 @ sy.K.T
        tx = np.einsum("Pmn,mp,nq->Ppq", t1, c, c, optimize=True)
        bx = np.einsum("QP,Ppq->Qpq", sy.K, tx) - 0.5 * np.einsum(
            "QR,Rpq->Qpq", mx, sy.b
        )
        half[x] = (
            np.sum(rs["drel"] * (c.T @ h1 @ c))
            - np.sum(rs["w"] * (c.T @ s1 @ c))
            + np.sum(rs["g3rel"] * bx)
        )
    out = {k: v.reshape(-1, 3) for k, v in out.items()}
    out["nuclear"] = np.asarray(ints.vnn1)
    total = sum(out.values())
    gauge = float(abs(total - (half.reshape(-1, 3) + ints.vnn1)).max())
    return out, total, gauge


# ---------------------------------------------------------------------------
# PySCF over the same fitted integrals, and the energy


def pyscf_eris(sy: System):
    b = sy.b[:, sy.nf :, sy.nf :]
    na = sy.nocc - sy.nf
    o, v = slice(0, na), slice(na, None)
    eris = rccsd._ChemistsERIs()
    eris.nocc = na
    eris.mo_energy = sy.e[sy.nf :]
    eris.fock = np.diag(eris.mo_energy)
    eris.e_hf = sy.mf.e_tot
    bo, bov, bvv = b[:, o, o], b[:, o, v], b[:, v, v]
    eris.oooo = np.einsum("Qij,Qkl->ijkl", bo, bo)
    eris.ovoo = np.einsum("Qia,Qjk->iajk", bov, bo)
    eris.oovv = np.einsum("Qij,Qab->ijab", bo, bvv)
    eris.ovvo = np.einsum("Qia,Qjb->iabj", bov, bov)
    eris.ovov = np.einsum("Qia,Qjb->iajb", bov, bov)
    eris.ovvv = np.einsum("Qia,Qbc->iabc", bov, bvv)
    eris.vvvv = np.einsum("Qab,Qcd->abcd", bvv, bvv)
    eris.mol = sy.mf.mol
    return eris


def amplitudes(sy):
    """`ccsd_dense.solve` over this script's B, and PySCF's RCCSD on the
    same fitted integrals holding those amplitudes, for its Λ and D."""
    t1, t2, _, e_corr, _ = ccsd_dense.solve(sy.b, sy.e, sy.nocc, sy.nf)
    cc = rccsd.RCCSD(sy.mf, frozen=sy.nf or None)
    cc.max_cycle = MAX_CYCLE
    cc.verbose = 0
    cc.t1, cc.t2, cc.e_corr = t1, t2, e_corr
    return cc, pyscf_eris(sy)


def energy(atoms, frozen, dm0=None) -> float:
    """The DF-RHF + DF-CCSD energy at `atoms`, `ccsd_dense`'s over its own
    fitted integrals."""
    mf = converge(atoms, dm0)
    b, eps, n_occ = ccsd_dense.fitted(mf)
    _, _, _, e_corr, _ = ccsd_dense.solve(b, eps, n_occ, frozen)
    return float(mf.e_tot + e_corr)


def displaced(atom, axis, step):
    out = [(s, list(xyz)) for s, xyz in ATOMS]
    out[atom][1][axis] += step
    return out


def richardson(frozen, dm0):
    plain = []
    for h in STEPS:
        g = np.zeros((len(ATOMS), 3))
        for a in range(len(ATOMS)):
            for k in range(3):
                plus = energy(displaced(a, k, h), frozen, dm0)
                minus = energy(displaced(a, k, -h), frozen, dm0)
                g[a, k] = (plus - minus) / (2.0 * h)
        plain.append(g)
    fine, coarse = plain
    return (4.0 * fine - coarse) / 3.0, fine, coarse


def residual_check(sy, cc, eris):
    """The tape's residual at amplitudes perturbed off the solution against
    `ccsd_dense.residuals` and PySCF's `rccsd.update_amps`: the largest
    gaps."""
    rng = np.random.default_rng(1)
    t1 = cc.t1 + 0.01 * rng.standard_normal(cc.t1.shape)
    t2 = cc.t2 + 0.01 * rng.standard_normal(cc.t2.shape)
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))
    _, v = residual_tape(sy, sy.h, sy.b, t1, t2)
    bt = ccsd_dense.dress(ccsd_dense.blocks(sy.b, sy.nocc), t1, sy.nf)
    f = ccsd_dense.dressed_fock(sy.b, ccsd_dense.full(bt), sy.e, t1, sy.nocc, sy.nf)
    r1, r2, _ = ccsd_dense.residuals(
        ccsd_dense.active(bt, sy.nf), f, t1, t2, sy.nocc, sy.nf
    )
    dense = max(abs(v["r1"].v - r1).max(), abs(v["r2"].v - r2).max())
    t1n, t2n = rccsd.update_amps(cc, t1, t2, eris)
    d1, d2 = ccsd_dense.denominators(sy.e, sy.nocc, sy.nf)
    py = max(
        abs(v["r1"].v - (t1n - t1) * d1).max(), abs(v["r2"].v - (t2n - t2) * d2).max()
    )
    return float(dense), float(py)


def adjoint_check(sy, t1, t2):
    """`equations` against the tape's reverse mode at perturbed amplitudes
    and random multipliers: the largest gap over g1, g2, D and Γ3."""
    rng = np.random.default_rng(2)
    l1 = 0.1 * rng.standard_normal(t1.shape)
    l2 = 0.1 * rng.standard_normal(t2.shape)
    l2 = 0.5 * (l2 + l2.transpose(1, 0, 3, 2))
    t1 = t1 + 0.01 * rng.standard_normal(t1.shape)
    t2 = t2 + 0.01 * rng.standard_normal(t2.shape)
    t2 = 0.5 * (t2 + t2.transpose(1, 0, 3, 2))
    tp, v = residual_tape(sy, sy.h, sy.b, t1, t2, l1, l2)
    g1, g2, gh, gb = tp.grad(v["L"], [v["T1"], v["T2"], v["H"], v["B"]])
    g2 = 0.5 * (g2 + g2.transpose(1, 0, 3, 2))
    q = equations(sy, t1, t2, l1, l2)
    return float(
        max(
            abs(q["g1"] - g1).max(),
            abs(q["g2"] - g2).max(),
            abs(q["d"] - 0.5 * (gh + gh.T)).max(),
            abs(q["g3"] - 0.5 * (gb + gb.transpose(0, 2, 1))).max(),
        )
    )


def norm(x) -> float:
    return float(np.linalg.norm(x))


def case(name: str, frozen: int) -> dict:
    t0 = time.time()
    sy = System(converge(ATOMS), frozen)
    cc, eris = amplitudes(sy)
    gaps = residual_check(sy, cc, eris)
    _, v = residual_tape(sy, sy.h, sy.b, cc.t1, cc.t2)
    e_tot = float(v["eref"].v + v["ecorr"].v + sy.enuc)
    l1, l2, lam_its = solve_lambda(sy, cc.t1, cc.t2)
    q = equations(sy, cc.t1, cc.t2, l1, l2)
    d, g3 = q["d"], q["g3"]
    identity = float(np.sum(sy.h * d) + 0.5 * np.sum(g3 * sy.b) + sy.enuc - e_tot)
    # PySCF's Λ and D at the same amplitudes: λ1 = 2 l1, λ2 = 2 l2 − l2ᵀ.
    cc.conv_tol_normt = 1e-12
    pl1, pl2 = cc.solve_lambda(cc.t1, cc.t2, eris=eris)
    lam_gap = float(
        max(
            abs(l1 - 2.0 * pl1).max(),
            abs(l2 - (2.0 * pl2 - pl2.transpose(0, 1, 3, 2))).max(),
        )
    )
    pdm = cc.make_rdm1(cc.t1, cc.t2, pl1, pl2)
    d_gap = float(abs(pdm - d).max())
    rs = response(sy, d, g3)
    parts, total, gauge = gradient_terms(sy, rs)
    analytic_s = time.time() - t0
    rich, fine, coarse = richardson(frozen, sy.mf.make_rdm1())
    rec = {
        "name": name,
        "frozen": frozen,
        "n_mo": sy.n,
        "n_occ": sy.nocc,
        "n_aux": int(sy.b.shape[0]),
        "energy": e_tot,
        "e_corr": float(v["ecorr"].v + v["eref"].v + sy.enuc - sy.mf.e_tot),
        "residual_against_ccsd_dense": gaps[0],
        "residual_against_pyscf": gaps[1],
        "adjoint_against_tape": adjoint_check(sy, cc.t1, cc.t2),
        "lambda_iterations": lam_its,
        "lambda_norms": {
            "l1": norm(l1),
            "l2": norm(l2),
            "l1_max": float(abs(l1).max()),
            "l2_max": float(abs(l2).max()),
        },
        "lambda_against_pyscf": lam_gap,
        "d": d.tolist(),
        "d_against_pyscf": d_gap,
        "energy_identity": identity,
        "invariance": {
            "oo": rs["invariance_oo"],
            "vv": rs["invariance_vv"],
            "frozen_frozen": rs["invariance_ff"],
        },
        "z": rs["z"].tolist(),
        "stationarity": rs["stationarity"],
        "terms": {k: x.tolist() for k, x in parts.items()},
        "gradient": total.tolist(),
        "half_gauge_against_store": gauge,
        "sum_over_atoms": float(abs(total.sum(axis=0)).max()),
        "richardson": rich.tolist(),
        "against_richardson": float(abs(total - rich).max()),
        "plain_differences_apart": float(abs(fine - coarse).max()),
        "seconds_analytic": round(analytic_s, 1),
    }
    print(
        f"{name}: E {e_tot:.12f}, Λ {lam_its} its, vs PySCF {lam_gap:.1e}, "
        f"D {d_gap:.1e}, identity {identity:.1e}, "
        f"oo/vv {rs['invariance_oo']:.1e}/{rs['invariance_vv']:.1e}, "
        f"residual {gaps[0]:.1e} / {gaps[1]:.1e}, "
        f"adjoint {rec['adjoint_against_tape']:.1e}, gauge {gauge:.1e}, "
        f"sum {rec['sum_over_atoms']:.1e}, vs Richardson "
        f"{rec['against_richardson']:.1e} (plain apart "
        f"{rec['plain_differences_apart']:.1e})"
    )
    assert rec["against_richardson"] < GRADIENT_BAR
    assert lam_gap < LAMBDA_BAR
    assert d_gap < DENSITY_BAR
    assert abs(identity) < IDENTITY_BAR
    assert max(rs["invariance_oo"], rs["invariance_vv"]) < INVARIANCE_BAR
    assert rec["sum_over_atoms"] < SUM_RULE_BAR
    assert max(gaps) < ROUNDING_BAR
    assert rec["adjoint_against_tape"] < ROUNDING_BAR
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--time", action="store_true", help="time one energy")
    args = ap.parse_args()
    if args.time:
        t0 = time.time()
        energy(ATOMS, 0)
        one = time.time() - t0
        count = 2 * len(STEPS) * 3 * len(ATOMS)
        print(f"one energy {one:.2f} s; {count} a case, about {count * one:.0f} s")
        return
    cases = [case(name, frozen) for name, frozen in CASES]
    doc = {
        "generator": "steps/tests/data/ccsd_gradient_dense.py",
        "pyscf": pyscf.__version__,
        "geometry": "experimental/ccsd/water_skew.xyz, bohr by CODATA 2018",
        "atoms": [[s, list(xyz)] for s, xyz in ATOMS],
        "basis": "cc-pVDZ",
        "aux_basis": "cc-pVDZ-JKFIT",
        "steps": list(STEPS),
        "bars": {
            "gradient": GRADIENT_BAR,
            "lambda": LAMBDA_BAR,
            "density": DENSITY_BAR,
            "identity": IDENTITY_BAR,
            "invariance": INVARIANCE_BAR,
            "sum_over_atoms": SUM_RULE_BAR,
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
