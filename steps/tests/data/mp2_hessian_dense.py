"""The dense check of `docs/mp2_hessian.md`: every equation of that page
evaluated literally in NumPy over PySCF's integrals and the SCF's own fit,
and its Hessian and dipole derivative held to a Richardson central
difference of its own analytic gradient and relaxed dipole. It writes
`mp2_hessian_terms.json`.

The page's quantities, in its notation ("The equations"):

- the gradient's state (`docs/mp2_gradient.md`): the amplitudes, Γ, the
  four Y, the frozen-active block, ℓ, z by a dense solve of `M z = ℓ`, the
  relaxed P and the energy-weighted W, each by that page's formula;
- the Lagrangian's two densities, D̄ = 2·1_occ + P on the MO basis and the
  MO two-particle density Γ4 (its separable part and 2 T̃), and
  Λ = Γ4 B, and the stationarity check that `h D̄ + 2 Σ_Q B_Q Λ_Q` is W;
- for each perturbation (3 n_atom nuclear coordinates and three field
  components): the derivative integrals in the MO basis, U^x with its four
  kinds of block, the first-order Fock matrix F̃^x, the first-order B̃^x,
  the non-canonical first-order amplitudes, Γ^(x) and P^(x);
- the Hessian's three parts as the steps split them, and the dipole
  derivative by the same formula at a field and a nuclear coordinate.

`gradient` and `relaxed_dipole` are imported by the next issue's generator
(`mp2_hessian_reference.py`): each takes an atom list, a frozen count, a
starting density and a case of `mp2_gradient_reference.CASES` for its
bases and charge.

The cases: `mp2_gradient_reference.py`'s skew water in cc-pVDZ /
cc-pVDZ-JKFIT, with no, one and two orbitals frozen. The SCF is converged
to `conv_tol` 1e-12 Eh and `conv_tol_grad` 1e-11, one tighter than the
gradient's references, since a difference over h = 1e-3 bohr carries the
gradient's error times 1e3; the Z-vector and the CPHF are dense solves,
off by rounding.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        steps/tests/data/mp2_hessian_dense.py

`--time` times one gradient and one analytic Hessian and prints the run's
estimate. `--tolerance τ` instead reruns the no-frozen case's analytic
Hessian with every CPHF column given a residual of norm τ, and prints how
far it moves (the page's "The bars"). `--slots` instead forms the dipole
derivative's element with the field the second perturbation, as the steps
do, against the first, and prints how far apart they are (with
`--tolerance τ`, at that residual a column; the page's "The dipole
derivative").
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

import mp2_gradient_reference as gradient_reference  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from pyscf import df, gto, scf  # noqa: E402
from pyscf.hessian import rhf as rhf_hessian  # noqa: E402

OUT = HERE / "mp2_hessian_terms.json"
ATOMS = gradient_reference.SKEW_WATER
CASE = gradient_reference.CASES[0]  # the water's bases
FROZEN = (0, 1, 2)
STEPS = (1e-3, 2e-3)  # bohr
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-11
MAX_CYCLE = 200
# The acceptance bars (the page's "The bars").
HESSIAN_BAR = 1e-7  # hartree/bohr^2
DIPOLE_BAR = 1e-7  # e
GRADIENT_BAR = 1e-7  # hartree/bohr, mp2_gradient.json's
ASYMMETRY_BAR = 1e-10  # of max |H|
SUM_RULE_BAR = 1e-8


# ---------------------------------------------------------------------------
# The SCF and its integrals


def converge(atoms: list, dm0=None, case: dict = CASE):
    """The DF-RHF at `atoms` over `case`'s orbital and fitting sets and
    charge (a case of `mp2_gradient_reference.CASES`; the water's here)."""
    orbital, aux, _ = gradient_reference.bases({**case, "atoms": atoms})
    mol = gto.M(
        atom=atoms,
        unit="Bohr",
        basis=orbital,
        charge=case["charge"],
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis=aux)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = MAX_CYCLE
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def masks(mol, auxmol):
    """Each AO's and each aux function's atom."""
    ao = np.concatenate(
        [np.full(e - s, a) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())]
    )
    ax = np.concatenate(
        [np.full(e - s, a) for a, (_, _, s, e) in enumerate(auxmol.aoslice_by_atom())]
    )
    return ao, ax


class Integrals:
    """The AO integrals and their first and second nuclear derivatives,
    each derivative assembled from libcint's per-centre blocks (a centre on
    atom A moved by dA_k gives −∂_k on its function)."""

    def __init__(self, mf):
        mol = mf.mol
        auxmol = mf.with_df.auxmol
        self.mol, self.auxmol = mol, auxmol
        self.natm = mol.natm
        self.ao, self.ax = masks(mol, auxmol)
        e2 = df.incore.aux_e2
        # T_P,mn and M_PQ.
        self.t = np.ascontiguousarray(e2(mol, auxmol, "int3c2e").transpose(2, 0, 1))
        self.m = auxmol.intor("int2c2e")
        with mol.with_common_orig((0.0, 0.0, 0.0)):
            self.r = mol.intor_symmetric("int1e_r", comp=3)
            self.irp = mol.intor("int1e_irp", comp=9).reshape(3, 3, mol.nao, mol.nao)
        self.h = scf.hf.get_hcore(mol)
        self.hcore1 = mf.nuc_grad_method().hcore_generator(mol)
        self.s1 = mol.intor("int1e_ipovlp", comp=3)
        self.t_ip1 = self.three("int3c2e_ip1", 3)
        self.t_ip2 = self.three("int3c2e_ip2", 3)
        self.m_ip1 = auxmol.intor("int2c2e_ip1", comp=3)
        self.loaded = False
        self.vnn1 = mf.nuc_grad_method().grad_nuc()

    def three(self, name, comp):
        nao, naux = self.mol.nao, self.auxmol.nao
        out = df.incore.aux_e2(self.mol, self.auxmol, name, comp=comp)
        out = out.reshape(comp, nao, nao, naux)
        return np.ascontiguousarray(out.transpose(0, 3, 1, 2))  # comp, P, m, n

    def load_second(self):
        """libcint's second-derivative blocks, read once on first use."""
        if self.loaded:
            return
        mol, auxmol = self.mol, self.auxmol
        nao, naux = mol.nao, auxmol.nao
        self.s2aa = mol.intor("int1e_ipipovlp", comp=9).reshape(3, 3, nao, nao)
        self.s2ab = mol.intor("int1e_ipovlpip", comp=9).reshape(3, 3, nao, nao)
        nine = (3, 3, naux, nao, nao)
        self.t_ipip1 = self.three("int3c2e_ipip1", 9).reshape(nine)
        self.t_ipvip1 = self.three("int3c2e_ipvip1", 9).reshape(nine)
        self.t_ip1ip2 = self.three("int3c2e_ip1ip2", 9).reshape(nine)
        self.t_ipip2 = self.three("int3c2e_ipip2", 9).reshape(nine)
        self.m_ipip1 = auxmol.intor("int2c2e_ipip1", comp=9).reshape(3, 3, naux, naux)
        self.m_ip1ip2 = auxmol.intor("int2c2e_ip1ip2", comp=9).reshape(3, 3, naux, naux)
        self.hcore2 = rhf_hessian.Hessian(scf.RHF(mol)).hcore_generator(mol)
        self.vnn2 = rhf_hessian.hess_nuc(mol)
        self.loaded = True

    # -- first derivatives at coordinate x = 3 A + k

    def first(self, x: int):
        a, k = divmod(x, 3)
        om, ox = (self.ao == a), (self.ax == a)
        h = self.hcore1(a)[k]
        s = -(om[:, None] * self.s1[k])
        s = s + s.T
        ip1 = self.t_ip1[k]
        t = -(om[None, :, None] * ip1)
        t = t + t.transpose(0, 2, 1)
        t -= ox[:, None, None] * self.t_ip2[k]
        m = -(ox[:, None] * self.m_ip1[k])
        m = m + m.T
        return h, s, t, m

    def field(self, c: int):
        nao, naux = self.mol.nao, self.auxmol.nao
        zero3 = np.zeros((naux, nao, nao))
        return self.r[c], np.zeros((nao, nao)), zero3, np.zeros((naux, naux))

    # -- second derivatives, the 3 x 3 block of atoms (A, B)

    def second(self, a: int, b: int):
        self.load_second()
        mA, mB = (self.ao == a), (self.ao == b)
        xA, xB = (self.ax == a), (self.ax == b)
        same = a == b
        h = self.hcore2(a, b)
        # Overlap: both on m, both on n, one on each.
        s = np.einsum("m,m,klmn->klmn", mA, mB, self.s2aa)
        s = s + s.transpose(0, 1, 3, 2)
        cross = np.einsum("m,n,klmn->klmn", mA, mB, self.s2ab)
        s = s + cross + cross.transpose(0, 1, 3, 2)
        # Three-center.
        t = np.zeros_like(self.t_ipip1)
        if same:
            both = mA[None, None, None, :, None] * self.t_ipip1
            t += both + both.transpose(0, 1, 2, 4, 3)
            t += xA[None, None, :, None, None] * self.t_ipip2
        mn = (mA[:, None] * mB[None, :])[None, None, None] * self.t_ipvip1
        t += mn + mn.transpose(0, 1, 2, 4, 3)
        mp = (mA[None, :, None] * xB[:, None, None])[None, None] * self.t_ip1ip2
        t += mp + mp.transpose(0, 1, 2, 4, 3)
        pm = (mB[None, :, None] * xA[:, None, None])[None, None] * self.t_ip1ip2
        pm = pm.transpose(1, 0, 2, 3, 4)
        t += pm + pm.transpose(0, 1, 2, 4, 3)
        # Metric.
        m = np.zeros_like(self.m_ipip1)
        if same:
            both = xA[None, None, :, None] * self.m_ipip1
            m += both + both.transpose(0, 1, 3, 2)
        pq = (xA[:, None] * xB[None, :])[None, None] * self.m_ip1ip2
        m += pq + pq.transpose(0, 1, 3, 2)
        return h, s, t, m

    def dipole_first(self, x: int):
        """d r_c / dA_k, the three components c."""
        a, k = divmod(x, 3)
        om = self.ao == a
        out = -(om[None, None, :] * self.irp[:, k])  # <m| r_c ∂_k |n>, n on A
        return out + out.transpose(0, 2, 1)


# ---------------------------------------------------------------------------
# The gradient's state (docs/mp2_gradient.md), in the MO basis


class State:
    def __init__(self, mf, frozen: int, ints: Integrals | None = None):
        self.mf = mf
        self.ints = ints or Integrals(mf)
        ints = self.ints
        c = mf.mo_coeff
        e = mf.mo_energy
        self.c, self.e = c, e
        nmo = c.shape[1]
        nocc = int(np.count_nonzero(mf.mo_occ > 0))
        self.nmo, self.nocc, self.nfrz = nmo, nocc, frozen
        o, v = slice(0, nocc), slice(nocc, nmo)
        a = slice(frozen, nocc)
        self.o, self.v, self.a = o, v, a
        self.L = np.linalg.cholesky(ints.m)
        self.K = np.linalg.inv(self.L)
        self.b = self.fitted(self.mo3(ints.t))
        self.eri = np.einsum("Qpq,Qrs->pqrs", self.b, self.b)
        self.hmo = c.T @ ints.h @ c

        # The amplitudes and the unrelaxed density.
        bov = self.b[:, a, v]
        self.bov = bov
        ea, ev = e[a], e[v]
        self.delta = (
            ea[:, None, None, None]
            + ea[None, None, :, None]
            - ev[None, :, None, None]
            - ev[None, None, None, :]
        )
        vint = np.einsum("Qia,Qjb->iajb", bov, bov)
        self.t = vint / self.delta
        self.tt = self.tilde(self.t)
        self.e_corr = float(np.einsum("iajb,iajb->", self.tt, vint))
        self.pij = -2.0 * np.einsum("iakb,jakb->ij", self.t, self.tt)
        self.pab = 2.0 * np.einsum("iajc,ibjc->ab", self.t, self.tt)
        self.gam = np.einsum("iajb,Qjb->Qia", self.tt, bov)

        # The four Y, the frozen-active block, ℓ.
        b = self.b
        yvo = np.einsum("Qab,Qib->ai", b[:, v, v], self.gam)
        yoo = np.einsum("Qoa,Qia->oi", b[:, o, v], self.gam)
        yov = np.einsum("Qoj,Qja->oa", b[:, o, a], self.gam)
        yvv = np.einsum("Qbj,Qja->ba", b[:, v, a], self.gam)
        self.yvo, self.yoo, self.yov, self.yvv = yvo, yoo, yov, yvv
        p0 = np.zeros((nmo, nmo))
        p0[a, a] = self.pij
        p0[v, v] = self.pab
        ef = e[:frozen]
        pcj = 2.0 * yoo[:frozen] / (ea[None, :] - ef[:, None])
        p0[:frozen, a] = pcj
        p0[a, :frozen] = pcj.T
        self.p0 = p0
        g0 = self.g(p0)
        ell = 2.0 * yov.T - 2.0 * g0[v, o]
        ell[:, a] -= 2.0 * yvo
        self.ell = ell

        # The CPHF's operator, dense, and z.
        self.mmat = self.cphf_matrix()
        self.z = np.linalg.solve(self.mmat, ell.ravel()).reshape(ell.shape)
        p = p0.copy()
        p[v, o] = self.z
        p[o, v] = self.z.T
        self.p = p
        self.dbar = p.copy()
        self.dbar[o, o] += 2.0 * np.eye(nocc)

        # W, the page's formula.
        gp = self.g(p)
        yoo_full = np.zeros((nocc, nocc))
        yoo_full[:, a] = yoo
        eo = e[o]
        x = np.zeros((nmo, nmo))
        x[o, o] = (
            yoo_full
            + yoo_full.T
            + 0.5 * (eo[:, None] + eo[None, :]) * p[o, o]
            + 2.0 * gp[o, o]
        )
        x[v, v] = yvv + yvv.T + 0.5 * (ev[:, None] + ev[None, :]) * self.pab
        xai = 2.0 * yov.T + eo[None, :] * self.z
        x[v, o] = xai
        x[o, v] = xai.T
        self.w = x.copy()
        self.w[o, o] += 2.0 * np.diag(eo)

        # The Lagrangian's two-particle density, symmetrised, and Λ.
        g4 = np.zeros((nmo,) * 4)
        oi = np.arange(nocc)
        g4[oi[:, None], oi[:, None], oi[None, :], oi[None, :]] += 2.0
        g4[oi[:, None], oi[None, :], oi[:, None], oi[None, :]] -= 1.0
        for k in range(nocc):
            g4[:, :, k, k] += 2.0 * p
            g4[:, k, :, k] -= p
        self.g4sep = self.symmetrise(g4)
        g4ns = np.zeros((nmo,) * 4)
        g4ns[a, v, a, v] = 2.0 * self.tt
        self.g4 = self.g4sep + self.symmetrise(g4ns)
        self.lam = np.einsum("pqrs,Qrs->Qpq", self.g4, b)
        self.lam_sep = np.einsum("pqrs,Qrs->Qpq", self.g4sep, b)

    # -- helpers

    @staticmethod
    def tilde(t):
        return 2.0 * t - t.transpose(0, 3, 2, 1)

    @staticmethod
    def symmetrise(g4):
        g4 = 0.5 * (g4 + g4.transpose(1, 0, 2, 3))
        g4 = 0.5 * (g4 + g4.transpose(0, 1, 3, 2))
        return 0.5 * (g4 + g4.transpose(2, 3, 0, 1))

    def mo3(self, t):
        return np.einsum("Pmn,mp,nq->Ppq", t, self.c, self.c, optimize=True)

    def fitted(self, tmo):
        return np.einsum("QP,Ppq->Qpq", self.K, tmo)

    def g(self, xmo):
        """G(X) = J(X) − ½ K(X) over the fit, in the MO basis."""
        return np.einsum("pqrs,rs->pq", self.eri, xmo) - 0.5 * np.einsum(
            "prqs,rs->pq", self.eri, xmo
        )

    def cphf_apply(self, u):
        o, v, e = self.o, self.v, self.e
        d = np.zeros((self.nmo, self.nmo))
        d[v, o] = 2.0 * u
        d[o, v] = 2.0 * u.T
        return (e[v][:, None] - e[o][None, :]) * u + self.g(d)[v, o]

    def cphf_matrix(self):
        nv, no = self.nmo - self.nocc, self.nocc
        cols = []
        for k in range(nv * no):
            unit = np.zeros(nv * no)
            unit[k] = 1.0
            cols.append(self.cphf_apply(unit.reshape(nv, no)).ravel())
        return np.array(cols).T

    def lagrangian(self):
        """L = Σ D̄ h + Σ Γ4 (pq|rs) + V_nn at the solution: the energy."""
        return float(
            np.einsum("pq,pq->", self.dbar, self.hmo)
            + np.einsum("pqrs,pqrs->", self.g4, self.eri)
            + self.mf.mol.energy_nuc()
        )

    def stationarity(self):
        """The gap of `h D̄ + 2 Σ_Q B_Q Λ_Q` from W, the U-stationarity."""
        ws = self.hmo @ self.dbar + 2.0 * np.einsum("Qrq,Qpq->rp", self.b, self.lam)
        return float(np.abs(ws - self.w).max())


# ---------------------------------------------------------------------------
# The gradient and the relaxed dipole


def derivative_b(st: State, t1, m1):
    """B^[x] = K T^[x] − ½ m^x B, the half gauge; and m^x."""
    mx = st.K @ m1 @ st.K.T
    return st.fitted(st.mo3(t1)) - 0.5 * np.einsum("QR,Rpq->Qpq", mx, st.b), mx


def state_gradient(st: State) -> np.ndarray:
    ints = st.ints
    out = np.zeros(3 * ints.natm)
    for x in range(3 * ints.natm):
        h1, s1, t1, m1 = ints.first(x)
        bx, _ = derivative_b(st, t1, m1)
        out[x] = (
            np.einsum("pq,pq->", st.dbar, st.c.T @ h1 @ st.c)
            - np.einsum("pq,pq->", st.w, st.c.T @ s1 @ st.c)
            + 2.0 * np.einsum("Qpq,Qpq->", st.lam, bx)
        )
    return out.reshape(-1, 3) + ints.vnn1


def state_dipole(st: State) -> np.ndarray:
    mol = st.mf.mol
    nuclear = np.einsum("a,ak->k", mol.atom_charges(), mol.atom_coords())
    d_rel = st.c @ st.dbar @ st.c.T
    return nuclear - np.einsum("kmn,mn->k", st.ints.r, d_rel)


def gradient(atoms: list, frozen: int, dm0=None, case: dict = CASE) -> np.ndarray:
    """The dense DF-MP2 gradient at `atoms`, n_atom x 3, hartree/bohr."""
    return state_gradient(State(converge(atoms, dm0, case), frozen))


def relaxed_dipole(atoms: list, frozen: int, dm0=None, case: dict = CASE):
    """The dipole of the relaxed density about the origin, e bohr."""
    return state_dipole(State(converge(atoms, dm0, case), frozen))


# ---------------------------------------------------------------------------
# First order (the page's "The response phase")


class First:
    """One perturbation's first-order quantities."""

    def __init__(self, st: State, ints1, residual=None):
        h1, s1, t1, m1 = ints1
        c, e, o, v, a = st.c, st.e, st.o, st.v, st.a
        nmo, nfrz = st.nmo, st.nfrz
        self.h = c.T @ h1 @ c
        self.s = c.T @ s1 @ c
        self.bx, self.mx = derivative_b(st, t1, m1)
        self.m1 = m1
        # The skeleton Fock derivative at fixed orbitals.
        eri1 = np.einsum("Qpq,Qrs->pqrs", self.bx, st.b)
        eri1 = eri1 + eri1.transpose(2, 3, 0, 1)
        fskel = (
            self.h
            + 2.0 * np.einsum("pqkk->pq", eri1[:, :, o, o])
            - np.einsum("pkqk->pq", eri1[:, o, :, o])
        )
        # The CPHF: B^x_ai = −F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai.
        ds = np.zeros((nmo, nmo))
        ds[o, o] = 2.0 * self.s[o, o]
        rhs = -fskel[v, o] + e[o][None, :] * self.s[v, o] + st.g(ds)[v, o]
        self.rhs = rhs
        uvo = np.linalg.solve(st.mmat, rhs.ravel()).reshape(rhs.shape)
        if residual is not None:  # a solve stopped at a residual r
            uvo = uvo + np.linalg.solve(st.mmat, residual.ravel()).reshape(rhs.shape)
        u = np.zeros((nmo, nmo))
        u[v, o] = uvo
        u[o, v] = -uvo.T - self.s[o, v]
        u[o, o] = -0.5 * self.s[o, o]
        u[v, v] = -0.5 * self.s[v, v]
        dd = np.zeros((nmo, nmo))
        dd[:, o] += 2.0 * u[:, o]
        dd[o, :] += 2.0 * u[:, o].T
        gdd = st.g(dd)
        if nfrz:
            f = slice(0, nfrz)
            gap = e[a][None, :] - e[f][:, None]
            ucj = (fskel[f, a] + gdd[f, a] - e[a][None, :] * self.s[f, a]) / gap
            u[f, a] = ucj
            u[a, f] = -ucj.T - self.s[f, a].T
        self.u = u
        # F̃^x, B̃^x.
        self.f = fskel + gdd + u.T * e[None, :] + e[:, None] * u
        self.bt = (
            self.bx
            + np.einsum("rp,Qrq->Qpq", u, st.b)
            + np.einsum("Qpr,rq->Qpq", st.b, u)
        )
        # The non-canonical first-order amplitudes.
        foo, fvv = self.f[a, a], self.f[v, v]
        btov = self.bt[:, a, v]
        vx = np.einsum("Qia,Qjb->iajb", btov, st.bov)
        vx = vx + vx.transpose(2, 3, 0, 1)
        rp = (
            np.einsum("ik,kajb->iajb", foo, st.t)
            + np.einsum("iakb,kj->iajb", st.t, foo)
            - np.einsum("ac,icjb->iajb", fvv, st.t)
            - np.einsum("iajc,cb->iajb", st.t, fvv)
        )
        self.t = (vx - rp) / st.delta
        self.tt = State.tilde(self.t)
        self.gam = np.einsum("iajb,Qjb->Qia", self.tt, st.bov) + np.einsum(
            "iajb,Qjb->Qia", st.tt, btov
        )
        self.gam_t = np.einsum("iajb,Qjb->Qia", self.tt, st.bov)
        self.pij = -2.0 * (
            np.einsum("iakb,jakb->ij", self.t, st.tt)
            + np.einsum("iakb,jakb->ij", st.t, self.tt)
        )
        self.pab = 2.0 * (
            np.einsum("iajc,ibjc->ab", self.t, st.tt)
            + np.einsum("iajc,ibjc->ab", st.t, self.tt)
        )
        # The r-gauge: r^x = L⁻¹(T^x − M^x c), β^x = r^x + the rotations,
        # Γ^(x)_β = Σ T̃^x B + Σ T̃ β^x = Γ^(x) − ½ m^x Γ, and K T^[x].
        half = 0.5 * np.einsum("QR,Rpq->Qpq", self.mx, st.b)
        self.kt = self.bx + half
        self.r = self.bx - half
        self.beta = self.bt - half
        self.gam_beta = self.gam - 0.5 * np.einsum("QR,Ria->Qia", self.mx, st.gam)


def rotate2(st: State, fx: First, fy: First, ax, ay, a0):
    """X̃^xy − X^[xy] of an MO matrix: U^xᵀ A^[y] + A^[y] U^x + (x↔y) +
    U^xᵀ A U^y + U^yᵀ A U^x."""
    ux, uy = fx.u, fy.u
    return ux.T @ ay + ay @ ux + uy.T @ ax + ax @ uy + ux.T @ a0 @ uy + uy.T @ a0 @ ux


def rotate3(fx: First, fy: First, bx, by, b0):
    def r(u, b):
        return np.einsum("rp,Qrq->Qpq", u, b) + np.einsum("Qpr,rq->Qpq", b, u)

    two = np.einsum("rp,Qrs,sq->Qpq", fx.u, b0, fy.u) + np.einsum(
        "rp,Qrs,sq->Qpq", fy.u, b0, fx.u
    )
    return r(fx.u, by) + r(fy.u, bx) + two


def second_b(st: State, fx: First, fy: First, t2ao, m2):
    """B^[xy] = K T^[xy] − ½ m^x K T^[y] − ½ m^y K T^[x] + k^xy B,
    k^xy = −½ m^xy + ⅜ {m^x, m^y}."""
    kty = fy.bx + 0.5 * np.einsum("QR,Rpq->Qpq", fy.mx, st.b)
    ktx = fx.bx + 0.5 * np.einsum("QR,Rpq->Qpq", fx.mx, st.b)
    mxy = st.K @ m2 @ st.K.T
    kxy = -0.5 * mxy + 0.375 * (fx.mx @ fy.mx + fy.mx @ fx.mx)
    out = st.fitted(st.mo3(t2ao)) if t2ao is not None else 0.0
    return (
        out
        - 0.5 * np.einsum("QR,Rpq->Qpq", fx.mx, kty)
        - 0.5 * np.einsum("QR,Rpq->Qpq", fy.mx, ktx)
        + np.einsum("QR,Rpq->Qpq", kxy, st.b)
    )


def element(st: State, fx: First, fy: First, h2, s2, t2, m2, vnn2) -> dict:
    """The page's three parts of one element (x, y), and the compact sum in
    the half gauge, the independent check of the split's bookkeeping."""
    a, v = st.a, st.v
    dot = np.vdot
    kt2 = st.fitted(st.mo3(t2)) if t2 is not None else np.zeros_like(st.b)
    mxy = st.K @ m2 @ st.K.T
    g_lam = np.einsum("Qpq,Rpq->QR", st.lam, st.b)
    sep_ry = np.einsum("pqrs,Qrs->Qpq", st.g4sep, fy.r)
    explicit = (
        dot(st.dbar, st.c.T @ h2 @ st.c)
        - dot(st.w, st.c.T @ s2 @ st.c)
        + vnn2
        + 2.0 * dot(st.lam, kt2)
        - dot(mxy, g_lam)
        + 2.0 * dot(fx.r, sep_ry)
    )
    # 4 Σ (L⁻ᵀ Γ^(x))·T^[y] + Σ M^y Ω^(x).
    gb = np.einsum("Qia,Ria->QR", fx.gam_beta, st.bov)
    bgt = np.einsum("Qia,Ria->QR", st.bov, fx.gam_t)
    omega = st.K.T @ (-2.0 * (gb + gb.T) + (bgt + bgt.T)) @ st.K
    amplitudes = 4.0 * dot(fx.gam_beta, fy.kt[:, a, v]) + dot(fy.m1, omega)
    hrot = rotate2(st, fx, fy, fx.h, fy.h, st.hmo)
    srot = rotate2(st, fx, fy, fx.s, fy.s, np.eye(st.nmo))
    sep_by = np.einsum("pqrs,Qrs->Qpq", st.g4sep, fy.beta)
    response = (
        4.0 * dot(fx.gam_beta, (fy.beta - fy.r)[:, a, v])
        + dot(fx.pij, fy.f[a, a])
        + dot(fx.pab, fy.f[v, v])
        + dot(st.dbar, hrot)
        - dot(st.w, srot)
        + 2.0 * dot(st.lam, rotate3(fx, fy, fx.kt, fy.kt, st.b))
        + 2.0 * (dot(fx.beta, sep_by) - dot(fx.r, sep_ry))
    )
    # The half gauge's B^[xy], B^[x] and B̃^x, for the compact form.
    bxy = second_b(st, fx, fy, t2, m2)
    brot = rotate3(fx, fy, fx.bx, fy.bx, st.b)
    # The compact form: Σ D̄ h̃^xy − Σ W S̃^xy + 2 Λ·B̃^xy + 2 Γ4·B̃^x B̃^y
    # + 2 Σ T̃^x Ṽ^y + Σ P^(x) F̃^y + V_nn^xy.
    lam_full = np.einsum("pqrs,Qrs->Qpq", st.g4, fy.bt)
    compact = (
        dot(st.dbar, st.c.T @ h2 @ st.c + hrot)
        - dot(st.w, st.c.T @ s2 @ st.c + srot)
        + 2.0 * dot(st.lam, bxy + brot)
        + 2.0 * dot(fx.bt, lam_full)
        + 4.0 * dot(fx.gam_t, fy.bt[:, a, v])
        + dot(fx.pij, fy.f[a, a])
        + dot(fx.pab, fy.f[v, v])
        + vnn2
    )
    return {
        "explicit": explicit,
        "amplitudes": amplitudes,
        "response": response,
        "compact": compact,
    }


def analytic(st: State, residual: float | None = None, seed: int = 7) -> dict:
    """The Hessian's parts, n x n, and the dipole derivative, n x 3."""
    ints = st.ints
    n = 3 * ints.natm
    rng = np.random.default_rng(seed)

    def r_of():
        if residual is None:
            return None
        r = rng.standard_normal((st.nmo - st.nocc, st.nocc))
        return residual * r / np.linalg.norm(r)

    ints.load_second()
    nuclear = [First(st, ints.first(x), r_of()) for x in range(n)]
    fields = [First(st, ints.field(c), r_of()) for c in range(3)]
    parts = {k: np.zeros((n, n)) for k in ("explicit", "amplitudes", "response")}
    compact = np.zeros((n, n))
    for ia in range(ints.natm):
        for ib in range(ints.natm):
            h2, s2, t2, m2 = ints.second(ia, ib)
            for k in range(3):
                for j in range(3):
                    x, y = 3 * ia + k, 3 * ib + j
                    out = element(
                        st,
                        nuclear[x],
                        nuclear[y],
                        h2[k, j],
                        s2[k, j],
                        t2[k, j],
                        m2[k, j],
                        ints.vnn2[ia, ib, k, j],
                    )
                    for key in parts:
                        parts[key][x, y] = out[key]
                    compact[x, y] = out["compact"]
    # The dipole derivative: ∂μ_c/∂x = Z_A δ_kc − ∂²E/∂F_c ∂x, the second
    # derivative by the same element at the field c and the coordinate x.
    nao = st.c.shape[0]
    naux = st.K.shape[0]
    charges = st.mf.mol.atom_charges()
    dipole = np.zeros((n, 3))
    for x in range(n):
        dr = ints.dipole_first(x)
        for c in range(3):
            out = element(
                st,
                fields[c],
                nuclear[x],
                dr[c],
                np.zeros((nao, nao)),
                None,
                np.zeros((naux, naux)),
                0.0,
            )
            total = out["explicit"] + out["amplitudes"] + out["response"]
            dipole[x, c] = (charges[x // 3] if x % 3 == c else 0.0) - total
    return {"parts": parts, "compact": compact, "dipole": dipole}


# ---------------------------------------------------------------------------
# The finite differences


def displaced(atoms: list, x: int, step: float) -> list:
    out = [(s, list(c)) for s, c in atoms]
    out[x // 3][1][x % 3] += step
    return out


def differences(frozen: int, dm0) -> dict:
    """Richardson central differences of the dense gradient and dipole."""
    n = 3 * len(ATOMS)
    plain_h, plain_mu = [], []
    for step in STEPS:
        h = np.zeros((n, n))
        mu = np.zeros((n, 3))
        for x in range(n):
            sp = State(converge(displaced(ATOMS, x, step), dm0), frozen)
            sm = State(converge(displaced(ATOMS, x, -step), dm0), frozen)
            h[x] = (state_gradient(sp) - state_gradient(sm)).ravel() / (2 * step)
            mu[x] = (state_dipole(sp) - state_dipole(sm)) / (2 * step)
        plain_h.append(h)
        plain_mu.append(mu)
    return {
        "hessian": (4 * plain_h[0] - plain_h[1]) / 3,
        "dipole": (4 * plain_mu[0] - plain_mu[1]) / 3,
        "hessian_plain_gap": float(np.abs(plain_h[0] - plain_h[1]).max()),
    }


def gradient_json(frozen: int):
    cases = json.loads((HERE / "mp2_gradient.json").read_text())["cases"]
    for case in cases:
        if case["name"].startswith("h2o_ccpvdz") and case["frozen"] == frozen:
            return np.array(case["gradient"])
    return None


def run(frozen: int) -> dict:
    start = time.monotonic()
    mf = converge(ATOMS)
    st = State(mf, frozen)
    pt = gradient_reference.dfmp2.DFMP2(mf, frozen=frozen or None)
    pt.kernel()
    pyscf_corr = pt.e_corr
    g = state_gradient(st)
    out = analytic(st)
    parts = out["parts"]
    total = parts["explicit"] + parts["amplitudes"] + parts["response"]
    fd = differences(frozen, mf.make_rdm1())
    reference = gradient_json(frozen)
    scale = np.abs(total).max()
    found = {
        "lagrangian_minus_energy": abs(st.lagrangian() - (mf.e_tot + st.e_corr)),
        "e_corr_minus_pyscf": abs(st.e_corr - pyscf_corr),
        "stationarity": st.stationarity(),
        "gradient_minus_json": (
            None if reference is None else float(np.abs(g - reference).max())
        ),
        "hessian_minus_fd": float(np.abs(total - fd["hessian"]).max()),
        "parts_minus_compact": float(np.abs(total - out["compact"]).max()),
        "asymmetry": float(np.abs(total - total.T).max() / scale),
        "asymmetry_by_part": {
            k: float(np.abs(p - p.T).max() / scale) for k, p in parts.items()
        },
        "sum_rule": float(np.abs(total.reshape(-1, 3, total.shape[1]).sum(0)).max()),
        "dipole_minus_fd": float(np.abs(out["dipole"] - fd["dipole"]).max()),
        "dipole_sum_rule": float(
            np.abs(
                out["dipole"].reshape(-1, 3, 3).sum(0) - mf.mol.charge * np.eye(3)
            ).max()
        ),
        "hessian_plain_gap": fd["hessian_plain_gap"],
    }
    print(f"frozen {frozen}: {json.dumps(found)}  {time.monotonic() - start:.0f} s")
    assert found["hessian_minus_fd"] < HESSIAN_BAR, found
    assert found["dipole_minus_fd"] < DIPOLE_BAR, found
    assert found["asymmetry"] < ASYMMETRY_BAR, found
    assert found["sum_rule"] < SUM_RULE_BAR, found
    if reference is not None:
        assert found["gradient_minus_json"] < GRADIENT_BAR, found
    return {
        "frozen": frozen,
        "scf_energy": float(mf.e_tot),
        "e_corr": st.e_corr,
        "gradient": g.tolist(),
        "dipole": state_dipole(st).tolist(),
        "explicit": parts["explicit"].tolist(),
        "amplitudes": parts["amplitudes"].tolist(),
        "response": parts["response"].tolist(),
        "hessian": total.tolist(),
        "dipole_derivative": out["dipole"].tolist(),
        "hessian_fd": fd["hessian"].tolist(),
        "dipole_derivative_fd": fd["dipole"].tolist(),
        "found": found,
    }


def tolerance(tau: float) -> None:
    """How far a CPHF residual of norm τ a column moves the Hessian."""
    st = State(converge(ATOMS), 0)
    exact = analytic(st)
    loose = analytic(st, residual=tau)

    def total(out):
        return sum(out["parts"].values())

    dh = float(np.abs(total(loose) - total(exact)).max())
    dmu = float(np.abs(loose["dipole"] - exact["dipole"]).max())
    print(f"residual {tau:.0e} a column: Hessian moves {dh:.2e}, dipole {dmu:.2e}")


def residual(st: State, rng, tau: float | None):
    """A CPHF residual of norm `tau` for a column, random; none without."""
    if tau is None:
        return None
    r = rng.standard_normal((st.nmo - st.nocc, st.nocc))
    return tau * r / np.linalg.norm(r)


def slots(tau: float | None) -> None:
    """The dipole derivative's element with the field the first
    perturbation, as `analytic` forms it, against the same with the field
    the second, where the amplitudes' part is zero (`mp2_hessian`'s form,
    docs/mp2_hessian.md, "The dipole derivative"), at every frozen count
    and, with `tau`, a CPHF residual of that norm on every column."""
    for frozen in FROZEN:
        st = State(converge(ATOMS), frozen)
        ints = st.ints
        ints.load_second()
        n = 3 * ints.natm
        rng = np.random.default_rng(7)
        nuclear = [First(st, ints.first(x), residual(st, rng, tau)) for x in range(n)]
        fields = [First(st, ints.field(c), residual(st, rng, tau)) for c in range(3)]
        nao, naux = st.c.shape[0], st.K.shape[0]
        first, second = np.zeros((n, 3)), np.zeros((n, 3))
        amplitudes = 0.0
        for x in range(n):
            dr = ints.dipole_first(x)
            for c in range(3):
                args = (dr[c], np.zeros((nao, nao)), None, np.zeros((naux, naux)), 0.0)
                a = element(st, fields[c], nuclear[x], *args)
                b = element(st, nuclear[x], fields[c], *args)
                first[x, c] = a["explicit"] + a["amplitudes"] + a["response"]
                second[x, c] = b["explicit"] + b["amplitudes"] + b["response"]
                amplitudes = max(amplitudes, abs(b["amplitudes"]))
        print(
            f"frozen {frozen}, residual {tau}: the field's slots "
            f"{np.abs(first - second).max():.1e} apart of {np.abs(first).max():.2f}; "
            f"the amplitudes' part with the field second {amplitudes:.1e}"
        )


def time_one() -> None:
    mf = converge(ATOMS)
    start = time.monotonic()
    st = State(converge(displaced(ATOMS, 0, STEPS[0]), mf.make_rdm1()), 0)
    state_gradient(st)
    one = time.monotonic() - start
    start = time.monotonic()
    analytic(State(mf, 0))
    hess = time.monotonic() - start
    count = len(FROZEN) * 2 * 2 * 3 * len(ATOMS)
    print(
        f"one gradient {one:.1f} s, one analytic Hessian {hess:.1f} s; "
        f"the run's {count} gradients and {len(FROZEN)} Hessians "
        f"~{one * count + hess * len(FROZEN):.0f} s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--tolerance", type=float)
    parser.add_argument(
        "--slots",
        action="store_true",
        help="the dipole derivative with the field first against second "
        "(with --tolerance, at that residual a column)",
    )
    args = parser.parse_args()
    if args.slots:
        slots(args.tolerance)
        return
    if args.time:
        time_one()
        return
    if args.tolerance is not None:
        tolerance(args.tolerance)
        return
    start = time.monotonic()
    cases = [run(frozen) for frozen in FROZEN]
    document = {
        "pyscf": pyscf.__version__,
        "units": "hartree, bohr, e; hessian rows x and columns y at 3 A + k",
        "atoms": [{"symbol": s, "coord": list(c)} for s, c in ATOMS],
        "basis": CASE["basis"],
        "aux_basis": gradient_reference.BASES[CASE["basis"]][1],
        "steps": list(STEPS),
        "conv_tol": CONV_TOL,
        "conv_tol_grad": CONV_TOL_GRAD,
        "bars": {
            "hessian": HESSIAN_BAR,
            "dipole_derivative": DIPOLE_BAR,
            "gradient": GRADIENT_BAR,
            "asymmetry": ASYMMETRY_BAR,
            "sum_rule": SUM_RULE_BAR,
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
