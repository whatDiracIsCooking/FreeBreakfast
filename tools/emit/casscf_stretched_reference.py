#!/usr/bin/env python3
"""Write mcscf/gpu/tests/data/casscf_stretched.json and its .npy arrays:
the stretched water's exact state-averaged gradients and multipliers,
where PySCF has no method (unequal weights; the rotations among the roots,
Theta, at three roots), the fixture the Z-vector and SA gradient tests read
(docs/casscf_gradient.md, "The bars").

Cut down from `cpp-final:tools/emit/casscf_hessian_reference.py` to what
writes the gradient's part: nothing of the Hessian is carried. The method,
the cases' geometry and the energy are that generator's.

**The energy.** E(x, lambda) is the CASSCF energy over the fitted integrals
(a Coulomb-metric fit, the metric through its Cholesky factor) at geometry
x along the symmetric (Lowdin) connection, orbitals C(x, kappa) =
C T(x) e^K, T = (C^T S(x) C)^{-1/2}, and the roots (V e^A)[:, :nroots] over
an orthonormal basis V of the singlet CI space, the roots first. The
parameters lambda are the non-redundant orbital rotations (core-active,
core-virtual, active-virtual), the root-complement CI rotations and, at
unequal weights, the rotations among the roots, Theta (at equal weights
E_SA is invariant to them, and they are not parameters). PySCF's DF-SA-
CASSCF over the same set is the start only: the solution is taken to a
minimum of this energy (PySCF's two-root solution at (0.7, 0.3) is a
saddle along an active-virtual rotation; `descent` records the step) and
polished by Newton steps to |dE_SA/dlambda| < 1e-12. Derivatives in lambda
are exact (the exponentials' Frechet derivatives), the parameter Hessian a
fourth-order difference of that exact gradient.

**The gradient.** Root I's relaxed gradient is the Lagrangian
E_I + z . g_SA, A z = -dE_I/dlambda over every parameter (Theta included
at unequal weights), its x-derivative at fixed parameters a closed formula
over PySCF's analytic derivative integrals (int1e_ip*, int3c2e_ip1/ip2,
int2c2e_ip1, its hcore generator, grad_nuc) with the tau^x = -S^x/2
connection. Each root's gradient is checked against a fourth-order central
difference (h = 1e-3 bohr) of its relaxed energy, re-solved at every
displaced geometry, to 1e-8; at unequal weights the same gradient with
Theta projected out of z is recorded beside it (wrong at three roots).

Cases, the design's stretched C1 water (O-H 1.40 and 1.51 A), CAS(4,4),
6-31G / cc-pVDZ-JKFIT, both read from this tree's data/basis and
data/aux_basis: two singlet roots at (0.7, 0.3), three at equal weights
and three at (0.5, 0.3, 0.2).

The orbitals are written in the tree's normalization: a function is
PySCF's times its contraction's norm d (`steps/tests/data/molecule.py`),
so `c`'s rows are PySCF's divided by d. Every MO-basis quantity (the CI
vectors, z) and every gradient is the same in both. Arrays are '<f8'
Fortran-order .npy files beside the manifest.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_stretched_reference.py

Re-run it to regenerate; the files are never hand-edited. A rerun agrees
to threaded rounding, not byte for byte.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
import time

import numpy
import pyscf
from pyscf import df, fci, gto, lib, mcscf, scf
from scipy.linalg import expm, expm_frechet, solve_triangular

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from scf_reference import pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
STEM = "casscf_stretched"

COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_stretched_reference.py"
)

ANGSTROM = 1.0 / lib.param.BOHR
# Both O-H bonds stretched, to 1.40 and 1.51 A, in no symmetry plane, so the
# active space is the two sigma/sigma* pairs. Bohr.
WATER_STRETCHED = [
    ("O", (0.0, 0.0, 0.1 * ANGSTROM)),
    ("H", (0.0, 1.25 * ANGSTROM, -0.75 * ANGSTROM)),
    ("H", (0.1 * ANGSTROM, -1.15 * ANGSTROM, -0.7 * ANGSTROM)),
]
BASIS = ("6-31g", "6-31g.json")
AUX_BASIS = ("cc-pvdz-jkfit", "../aux_basis/cc-pVDZ-JKFIT.json")

CASES = [
    {"name": "h2o_631g_sa2_unequal", "weights": [0.7, 0.3]},
    {"name": "h2o_631g_sa3", "weights": [1 / 3, 1 / 3, 1 / 3]},
    {"name": "h2o_631g_sa3_unequal", "weights": [0.5, 0.3, 0.2]},
]
NCAS, NELECAS = 4, (2, 2)

# The polish and every re-relaxation: Newton until no component of dE_SA /
# dlambda is above these.
POLISH_GRADIENT = 1e-12
RELAX_GRADIENT = 1e-11
# Fourth-order differences of the exact gradient in lambda (unit-norm
# directions).
LAMBDA_STEP = 1e-3
# The descent from a saddle: the largest step, and the step off it.
MAX_STEP = 0.2
SADDLE_STEP = 0.3
# The relaxed energies' fourth-order difference in x (bohr), and its bar on
# the analytic gradient.
X_STEP = 1e-3
TOL_GRADIENT_FD = 1e-8

FOURTH = ((-2, 1 / 12), (-1, -8 / 12), (1, 8 / 12), (2, -1 / 12))


def molecule_reference():
    """`steps/tests/data/molecule.py`, as a module: its contraction_norms."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", ROOT / "steps" / "tests" / "data" / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- integrals ------------------------------------------------------------


def molecules(coords: numpy.ndarray):
    symbols = [symbol for symbol, _ in WATER_STRETCHED]
    mol = gto.M(
        atom=[[s, tuple(r)] for s, r in zip(symbols, coords, strict=True)],
        unit="Bohr",
        basis=pyscf_basis(BASIS[1], set(symbols)),
        cart=False,
        verbose=0,
    )
    aux = pyscf_basis(AUX_BASIS[1], set(symbols))
    return mol, df.addons.make_auxmol(mol, aux)


def lower_solve(lower: numpy.ndarray, rhs: numpy.ndarray) -> numpy.ndarray:
    return solve_triangular(lower, rhs, lower=True)


def slices(mol: gto.Mole) -> list[slice]:
    return [slice(p0, p1) for _, _, p0, p1 in mol.aoslice_by_atom()]


def two_center_first(ip: numpy.ndarray, atoms: list[slice]) -> numpy.ndarray:
    """d/dR (a|b) from ip = (nabla a|b), each nabla = -d/dR of its centre."""
    n = ip.shape[1]
    out = numpy.zeros((3 * len(atoms), n, n))
    for a, sa in enumerate(atoms):
        for k in range(3):
            m = numpy.zeros((n, n))
            m[sa] = -ip[k][sa]
            out[3 * a + k] = m + m.T
    return out


class Geometry:
    """The AO and fitted integrals at one geometry, and with `first` their
    first derivatives. Pair-space arrays are (nao^2, naux) with pair m n at
    m nao + n; the fitted factor B = T L^-T, L the metric's Cholesky factor."""

    def __init__(self, coords: numpy.ndarray, first: bool = False):
        self.coords = coords
        mol, aux = molecules(coords)
        self.mol, self.aux = mol, aux
        nao, naux = mol.nao, aux.nao
        self.nao, self.naux, self.n = nao, naux, 3 * mol.natm
        self.h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        self.s = mol.intor("int1e_ovlp")
        self.t = df.incore.aux_e2(mol, aux, "int3c2e", aosym="s1").reshape(
            nao * nao, naux
        )
        self.metric = aux.intor("int2c2e")
        self.enuc = mol.energy_nuc()
        self.chol = numpy.linalg.cholesky(self.metric)
        self.b = lower_solve(self.chol, self.t.T).T
        if first:
            self.first()

    def first(self):
        mol, aux, nao, naux, n = self.mol, self.aux, self.nao, self.naux, self.n
        ao, ax = slices(mol), slices(aux)
        grad = scf.RHF(mol).nuc_grad_method()
        hcore = grad.hcore_generator(mol)
        self.h1 = numpy.array([hcore(a)[k] for a in range(mol.natm) for k in range(3)])
        self.s1 = two_center_first(mol.intor("int1e_ipovlp"), ao)
        m1 = two_center_first(aux.intor("int2c2e_ip1"), ax)
        ip1 = df.incore.aux_e2(mol, aux, "int3c2e_ip1", aosym="s1", comp=3)
        ip2 = df.incore.aux_e2(mol, aux, "int3c2e_ip2", aosym="s1", comp=3)
        t1 = numpy.zeros((n, nao, nao, naux))
        for a, (sa, pa) in enumerate(zip(ao, ax, strict=True)):
            for k in range(3):
                t1[3 * a + k, sa] -= ip1[k][sa]
                t1[3 * a + k, :, sa] -= ip1[k].transpose(1, 0, 2)[:, sa]
                t1[3 * a + k, :, :, pa] -= ip2[k][:, :, pa]
        t1 = t1.reshape(n, nao * nao, naux)
        self.enuc1 = rhf_grad_nuc(mol)
        # R^x L^-T = (T^x - c M^x) L^-T = Y^x - B Z^x, Y^x = T^x L^-T,
        # Z^x = L^-1 M^x L^-T: the fit's first derivative, never through N.
        self.y1 = numpy.array([lower_solve(self.chol, t.T).T for t in t1])
        self.z1 = numpy.array(
            [lower_solve(self.chol, lower_solve(self.chol, m).T) for m in m1]
        )


def rhf_grad_nuc(mol: gto.Mole) -> numpy.ndarray:
    from pyscf.grad import rhf as rhf_grad

    return rhf_grad.grad_nuc(mol).reshape(-1)


def displaced(coords: numpy.ndarray, *steps) -> numpy.ndarray:
    out = coords.copy()
    for k, s in steps:
        out.flat[k] += s
    return out


# --- the model ------------------------------------------------------------


def inv_sqrt(a: numpy.ndarray) -> numpy.ndarray:
    w, v = numpy.linalg.eigh(a)
    return (v / numpy.sqrt(w)) @ v.T


def symmetrize_rdm2(g: numpy.ndarray) -> numpy.ndarray:
    g = (g + g.transpose(1, 0, 2, 3)) / 2
    g = (g + g.transpose(0, 1, 3, 2)) / 2
    return (g + g.transpose(2, 3, 0, 1)) / 2


def one_index(hm: numpy.ndarray, gm: numpy.ndarray, a: numpy.ndarray):
    """The integrals one-index transformed by a on every index."""
    h1 = a.T @ hm + hm @ a
    g = numpy.einsum("ap,aqrs->pqrs", a, gm)
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(2, 3, 0, 1)
    return h1, g


def singlet_count(norb: int, nelec: tuple[int, int]) -> int:
    """The number of singlet CSFs (Weyl's formula at S = 0)."""
    n = nelec[0] + nelec[1]
    return math.comb(norb + 1, n // 2) * math.comb(norb + 1, n // 2 + 1) // (norb + 1)


class Model:
    """One case's spaces and parameters: ncore, the active space, the CI
    strings, the roots and their weights, and the parameter layout."""

    def __init__(self, case: dict, nmo: int, nelectron: int):
        self.weights = numpy.array(case["weights"])
        self.nroots = len(self.weights)
        self.equal = bool(numpy.ptp(self.weights) < 1e-12)
        if not self.equal:
            gaps = [
                abs(a - b)
                for i, a in enumerate(self.weights)
                for b in self.weights[i + 1 :]
            ]
            assert min(gaps) > 1e-12, "partly equal weights are not handled"
        self.nmo = nmo
        self.ncas, self.nelecas = NCAS, NELECAS
        self.ncore = (nelectron - sum(NELECAS)) // 2
        self.nocc = self.ncore + NCAS
        self.act = slice(self.ncore, self.nocc)
        self.na = fci.cistring.num_strings(NCAS, NELECAS[0])
        self.nb = fci.cistring.num_strings(NCAS, NELECAS[1])
        assert self.na == self.nb
        self.ndet = self.na * self.nb
        spaces = [
            range(self.ncore),
            range(self.ncore, self.nocc),
            range(self.nocc, nmo),
        ]
        self.pairs = [
            (p, q)
            for a in range(3)
            for b in range(a)
            for p in spaces[a]
            for q in spaces[b]
        ]
        self.nk = len(self.pairs)
        self.nv = singlet_count(NCAS, NELECAS)
        self.cirot = [
            (r, q) for r in range(self.nroots) for q in range(self.nroots, self.nv)
        ]
        self.ntheta = self.nk + len(self.cirot)
        self.thetas = [
            (r, s) for r in range(self.nroots) for s in range(r + 1, self.nroots)
        ]
        self.npar = self.ntheta + len(self.thetas)
        # The rotations among the roots are parameters only at unequal
        # weights; at equal weights E_SA is invariant to them.
        self.p = numpy.arange(self.npar if not self.equal else self.ntheta)

    def basis(self, roots) -> numpy.ndarray:
        """An orthonormal basis of the singlet CI space, the roots first."""
        shape = (self.na, self.nb)
        roots = numpy.array([(0.5 * (c + c.T)).ravel() for c in roots]).T
        roots = numpy.linalg.qr(roots)[0]
        dets = numpy.eye(self.ndet)
        s2 = numpy.array(
            [
                fci.spin_op.contract_ss(
                    d.reshape(shape), self.ncas, self.nelecas
                ).ravel()
                for d in dets
            ]
        )
        w, u = numpy.linalg.eigh(0.5 * (s2 + s2.T))
        singlets = u[:, numpy.abs(w) < 1e-8]
        assert singlets.shape[1] == self.nv, (singlets.shape, self.nv)
        assert numpy.abs(roots - singlets @ (singlets.T @ roots)).max() < 1e-4
        rest = singlets - roots @ (roots.T @ singlets)
        u = numpy.linalg.svd(rest, full_matrices=False)[0]
        return numpy.hstack([roots, u[:, : self.nv - self.nroots]])

    def kmat(self, lam: numpy.ndarray) -> numpy.ndarray:
        k = numpy.zeros((self.nmo, self.nmo))
        for (p, q), x in zip(self.pairs, lam[: self.nk], strict=True):
            k[p, q], k[q, p] = x, -x
        return k

    def amat(self, lam: numpy.ndarray) -> numpy.ndarray:
        a = numpy.zeros((self.nv, self.nv))
        for (r, q), x in zip(self.cirot, lam[self.nk : self.ntheta], strict=True):
            a[q, r], a[r, q] = x, -x
        for (r, s), x in zip(self.thetas, lam[self.ntheta :], strict=True):
            a[s, r], a[r, s] = x, -x
        return a

    def full_rdms(self, g1, g2, n0) -> tuple[numpy.ndarray, numpy.ndarray]:
        """D and Gamma over every MO (E = sum h D + 1/2 sum (pq|rs) Gamma)
        from active (transition) RDMs, the core weighted by n0 = <bra|ket>."""
        nmo, act = self.nmo, self.act
        d = numpy.zeros((nmo, nmo))
        g = numpy.zeros((nmo,) * 4)
        for i in range(self.ncore):
            d[i, i] = 2 * n0
            for j in range(self.ncore):
                g[i, i, j, j] += 4 * n0
                g[i, j, j, i] -= 2 * n0
            g[i, i, act, act] += 2 * g1
            g[act, act, i, i] += 2 * g1
            g[act, i, i, act] -= g1
            g[i, act, act, i] -= g1.T
        d[act, act] = g1
        g[act, act, act, act] += g2
        return d, symmetrize_rdm2(g)

    def weighted_rdms(self, cs: numpy.ndarray, w: numpy.ndarray):
        """sum_rs W_rs of the roots' (transition) RDMs, over every MO."""
        g1 = numpy.zeros((self.ncas, self.ncas))
        g2 = numpy.zeros((self.ncas,) * 4)
        n0 = 0.0
        shape = (self.na, self.nb)
        for r in range(cs.shape[1]):
            for s in range(cs.shape[1]):
                if w[r, s] == 0:
                    continue
                t1, t2 = fci.direct_spin1.trans_rdm12(
                    cs[:, r].reshape(shape),
                    cs[:, s].reshape(shape),
                    self.ncas,
                    self.nelecas,
                )
                g1 += w[r, s] * t1
                g2 += w[r, s] * t2
                n0 += w[r, s] * (cs[:, r] @ cs[:, s])
        return self.full_rdms(0.5 * (g1 + g1.T), g2, n0)

    def sigma(self, ho: numpy.ndarray, go: numpy.ndarray, cs: numpy.ndarray):
        """H c for each column of cs, H over occupied-MO integrals, the core
        energy included (no V_nn)."""
        i, a = slice(0, self.ncore), slice(self.ncore, self.nocc)
        ecore = (
            2 * numpy.trace(ho[i, i])
            + 2 * numpy.einsum("iijj->", go[i, i, i, i])
            - numpy.einsum("ijji->", go[i, i, i, i])
        )
        heff = (
            ho[a, a]
            + 2 * numpy.einsum("tuii->tu", go[a, a, i, i])
            - numpy.einsum("tiiu->tu", go[a, i, i, a])
        )
        h2e = fci.direct_spin1.absorb_h1e(
            heff, go[a, a, a, a], self.ncas, self.nelecas, 0.5
        )
        shape = (self.na, self.nb)
        out = numpy.empty_like(cs)
        for r in range(cs.shape[1]):
            out[:, r] = (
                fci.direct_spin1.contract_2e(
                    h2e, cs[:, r].reshape(shape), self.ncas, self.nelecas
                ).ravel()
                + ecore * cs[:, r]
            )
        return out


class Point:
    """A reference (orbitals C, CI basis V, roots its first columns) at one
    geometry: the MO integrals in C's basis, the energy matrix and the exact
    gradient of any weighted sum of it at any lambda."""

    def __init__(self, model: Model, geom: Geometry, c: numpy.ndarray, v):
        self.model, self.geom, self.c, self.v = model, geom, c, v
        nmo, naux = c.shape[1], geom.naux
        self.hm = c.T @ geom.h @ c
        bmo = numpy.einsum(
            "mp,nq,mnP->pqP", c, c, geom.b.reshape(geom.nao, geom.nao, naux)
        ).reshape(nmo * nmo, naux)
        self.bmo = bmo
        self.gm = (bmo @ bmo.T).reshape((nmo,) * 4)
        self.ints = (self.hm, self.gm)
        self.cs = v[:, : model.nroots]

    def rotated(self, lam: numpy.ndarray):
        m = self.model
        return expm(m.kmat(lam)), self.v @ expm(m.amat(lam))

    def hmat(self, lam=None, ints=None) -> numpy.ndarray:
        """<c_r|H|c_s> over the roots at lam, + V_nn unless ints are given."""
        m = self.model
        hm, gm = self.ints if ints is None else ints
        if lam is None:
            u, y = numpy.eye(m.nmo), self.v
        else:
            u, y = self.rotated(lam)
        uo = u[:, : m.nocc]
        ho = uo.T @ hm @ uo
        go = numpy.einsum("pqrs,pa,qb,rc,sd->abcd", gm, uo, uo, uo, uo, optimize=True)
        cs = y[:, : m.nroots]
        h = cs.T @ m.sigma(ho, go, cs)
        h = 0.5 * (h + h.T)
        if ints is None:
            h = h + self.geom.enuc * numpy.eye(m.nroots)
        return h

    def energy(self, w: numpy.ndarray, lam=None) -> float:
        return float(numpy.sum(w * self.hmat(lam)))

    def gradient(self, w: numpy.ndarray, lam=None, ints=None) -> numpy.ndarray:
        """The exact d/dlambda of sum_rs W_rs H_rs at lam, every parameter:
        dE/dU and dE/dY pulled back through the exponentials' Frechet
        derivatives (the adjoint of L(K, .) is L(K^T, .))."""
        m = self.model
        hm, gm = self.ints if ints is None else ints
        lam = numpy.zeros(m.npar) if lam is None else lam
        kk, aa = m.kmat(lam), m.amat(lam)
        u, y = expm(kk), self.v @ expm(aa)
        uo = u[:, : m.nocc]
        g3 = numpy.einsum("pqrs,qb,rc,sd->pbcd", gm, uo, uo, uo, optimize=True)
        go = numpy.einsum("pa,pbcd->abcd", uo, g3)
        ho = uo.T @ hm @ uo
        cs = y[:, : m.nroots]
        d, g = m.weighted_rdms(cs, w)
        do, gocc = d[: m.nocc, : m.nocc], g[: m.nocc, : m.nocc, : m.nocc, : m.nocc]
        gu = numpy.zeros((m.nmo, m.nmo))
        gu[:, : m.nocc] = 2 * (
            hm @ uo @ do + numpy.einsum("pqrs,tqrs->pt", g3, gocc, optimize=True)
        )
        gk = expm_frechet(kk.T, gu, compute_expm=False)
        dy = numpy.zeros((m.ndet, m.nv))
        dy[:, : m.nroots] = 2 * m.sigma(ho, go, cs) @ w
        ga = expm_frechet(aa.T, self.v.T @ dy, compute_expm=False)
        out = numpy.empty(m.npar)
        out[: m.nk] = [gk[p, q] - gk[q, p] for p, q in m.pairs]
        out[m.nk : m.ntheta] = [ga[q, r] - ga[r, q] for r, q in m.cirot]
        out[m.ntheta :] = [ga[s, r] - ga[r, s] for r, s in m.thetas]
        return out

    def hvp(self, w, vec) -> numpy.ndarray:
        """d/de of the exact gradient at e vec, fourth order."""
        norm = numpy.linalg.norm(vec)
        if norm == 0:
            return numpy.zeros(self.model.npar)
        h = LAMBDA_STEP / norm
        return sum(c * self.gradient(w, s * h * vec) for s, c in FOURTH) / h

    def hessian(self, w, idx) -> numpy.ndarray:
        """The exact parameter Hessian over idx, by hvp, symmetrized (its
        asymmetry is round-off, asserted)."""
        out = numpy.zeros((len(idx), len(idx)))
        for j, k in enumerate(idx):
            e = numpy.zeros(self.model.npar)
            e[k] = 1.0
            out[:, j] = self.hvp(w, e)[idx]
        asym = numpy.abs(out - out.T).max()
        assert asym < 1e-8 * max(1.0, numpy.abs(out).max()), ("hessian", asym)
        return 0.5 * (out + out.T)

    def derivatives(self):
        """Per coordinate I^x: h^x and the fitted (pq|rs)^x in the MO
        basis plus the tau^x = -S^x/2 one-index transform (the
        x-derivative, at fixed parameters, of every MO integral the energy
        sees)."""
        geom, c = self.geom, self.c
        nmo, nao = c.shape[1], geom.nao
        self.ix = []
        for x in range(geom.n):
            ymo = numpy.einsum(
                "mp,nq,mnP->pqP",
                c,
                c,
                geom.y1[x].reshape(nao, nao, -1),
                optimize=True,
            ).reshape(nmo * nmo, -1)
            g = ymo @ self.bmo.T
            g = g + g.T - self.bmo @ geom.z1[x] @ self.bmo.T
            g = g.reshape((nmo,) * 4)
            tau = -0.5 * (c.T @ geom.s1[x] @ c)
            ht, gt = one_index(self.hm, self.gm, tau)
            self.ix.append((c.T @ geom.h1[x] @ c + ht, g + gt))

    def root_gradient(self, root: int, w_sa, idx, a_sa):
        """The relaxed energy's nuclear gradient for one root, the Lagrangian
        E_I + z.g_SA with A z = -dE_I/dlambda over idx; and z."""
        m = self.model
        e_root = numpy.zeros((m.nroots, m.nroots))
        e_root[root, root] = 1.0
        b = self.gradient(e_root)[idx]
        z = numpy.zeros(m.npar)
        z[idx] = -numpy.linalg.solve(a_sa, b)
        out = numpy.empty(self.geom.n)
        for x in range(self.geom.n):
            out[x] = self.hmat(ints=self.ix[x])[root, root] + self.geom.enuc1[x]
            out[x] += z @ self.gradient(w_sa, ints=self.ix[x])
        return out, z


# --- the solution, and re-solving it at displaced geometries ----------------


def start(model: Model, geom: Geometry):
    """PySCF's DF-SA-CASSCF over the same fitting set: the starting point,
    and its energy."""
    aux = pyscf_basis(AUX_BASIS[1], {s for s, _ in WATER_STRETCHED})
    mf = scf.RHF(geom.mol).density_fit(auxbasis=aux).run(conv_tol=1e-12)
    mc = mcscf.DFCASSCF(mf, NCAS, NELECAS, auxbasis=aux)
    mc.fix_spin_(ss=0)
    mc = mc.state_average_(list(model.weights))
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-11, 1e-6, 300
    mc.verbose = 0
    mc.kernel()
    assert mc.converged
    for ci in mc.ci:
        assert numpy.abs(ci - ci.T).max() < 1e-4, "roots must be M_s = 0 singlets"
    return mc.mo_coeff, model.basis(mc.ci), float(mc.e_average)


def newton(model: Model, geom, c, v, hessian, tolerance):
    """Newton steps on E_SA over the parameters, `hessian` (over model.p)
    fixed; then the roots diagonalized in their span and each kept in sign.
    The re-centred Point, at lambda = 0 a solution."""
    w = numpy.diag(model.weights)
    c = c @ inv_sqrt(c.T @ geom.s @ c)
    for _ in range(60):
        point = Point(model, geom, c, v)
        g = point.gradient(w)[model.p]
        if numpy.abs(g).max() < tolerance:
            break
        lam = numpy.zeros(model.npar)
        lam[model.p] = -numpy.linalg.solve(hessian, g)
        u, v = point.rotated(lam)
        c = c @ u
    else:
        raise RuntimeError(f"Newton stalled at |g| {numpy.abs(g).max():.1e}")
    _, rot = numpy.linalg.eigh(point.hmat())
    rot = rot * numpy.sign(numpy.diag(rot))
    v = v.copy()
    v[:, : model.nroots] = v[:, : model.nroots] @ rot
    point = Point(model, geom, c, v)
    h = point.hmat()
    off = numpy.abs(h - numpy.diag(numpy.diag(h))).max()
    assert off < 1e-9, ("roots not diagonal", off)
    return point


def minimum(model: Model, geom, c, v) -> tuple[Point, dict]:
    """From PySCF's solution to a minimum of E_SA: saddle-free Newton steps
    (the Hessian's eigenvalues by magnitude, a step at most MAX_STEP), and at
    a saddle a step of SADDLE_STEP down its negative mode."""
    w = numpy.diag(model.weights)
    c = c @ inv_sqrt(c.T @ geom.s @ c)
    info: dict = {}
    for _ in range(200):
        point = Point(model, geom, c, v)
        g = point.gradient(w)[model.p]
        e, u = numpy.linalg.eigh(point.hessian(w, model.p))
        if not info:
            info = {
                "pyscf_least_eigenvalue": float(e[0]),
                "pyscf_e_sa": point.energy(w),
            }
        if e[0] > 0 and numpy.abs(g).max() < 1e-8:
            return point, info
        if e[0] <= 0 and numpy.abs(g).max() < 1e-6:
            step = SADDLE_STEP * u[:, 0]
        else:
            step = -u @ ((u.T @ g) / numpy.abs(e))
            step *= min(1.0, MAX_STEP / numpy.linalg.norm(step))
        lam = numpy.zeros(model.npar)
        lam[model.p] = step
        rot, v = point.rotated(lam)
        c = c @ rot
    raise RuntimeError("no minimum of E_SA")


def relaxed_energies(model: Model, ref: Point, coords, hessian) -> numpy.ndarray:
    """Each root's energy at coords, re-solved from ref's orbitals
    (orthonormalized in the displaced metric) and CI, each root checked to
    be the same root."""
    point = newton(model, Geometry(coords), ref.c, ref.v, hessian, RELAX_GRADIENT)
    overlap = numpy.abs(numpy.diag(point.cs.T @ ref.cs))
    assert overlap.min() > 0.9, ("a root changed", overlap)
    return numpy.diag(point.hmat())


def vector_out(model: Model, point: Point, lam) -> dict:
    """A parameter-space vector (z): K, with C -> C e^K; each root's
    first-order change projected off every root; and at unequal weights
    Theta, root r's change along root s (dc_r = sum_s Theta_sr c_s)."""
    a = model.amat(lam)
    out = {
        "orb": model.kmat(lam),
        "ci": point.v[:, model.nroots :] @ a[model.nroots :, : model.nroots],
    }
    if not model.equal:
        out["theta"] = a[: model.nroots, : model.nroots]
    return out


def worst(a, b) -> float:
    return float(numpy.abs(numpy.asarray(a) - numpy.asarray(b)).max())


# --- one case --------------------------------------------------------------


def case_reference(case: dict, norms: numpy.ndarray) -> tuple[dict, dict]:
    t0 = time.time()
    name = case["name"]
    x0 = numpy.array([coord for _, coord in WATER_STRETCHED])
    geom = Geometry(x0, first=True)
    n = geom.n
    checks: dict = {}
    model = Model(case, geom.nao, geom.mol.nelectron)
    nroots, idx = model.nroots, model.p
    w_sa = numpy.diag(model.weights)

    c, v, e_pyscf = start(model, geom)
    p0 = Point(model, geom, c @ inv_sqrt(c.T @ geom.s @ c), v)
    checks["energy_vs_pyscf"] = abs(p0.energy(w_sa) - e_pyscf)
    assert checks["energy_vs_pyscf"] < 1e-8, (name, checks["energy_vs_pyscf"])
    low, descent = minimum(model, geom, c, v)
    ref = newton(model, geom, low.c, low.v, low.hessian(w_sa, idx), POLISH_GRADIENT)
    a_sa = ref.hessian(w_sa, idx)
    ref = newton(model, geom, ref.c, ref.v, a_sa, POLISH_GRADIENT)
    checks["polish_gradient"] = float(numpy.abs(ref.gradient(w_sa)[idx]).max())
    curvature = float(numpy.linalg.eigvalsh(a_sa)[0])
    assert curvature > 1e-3, (name, "the SA Hessian's least eigenvalue", curvature)
    descent["e_sa_drop"] = descent["pyscf_e_sa"] - ref.energy(w_sa)
    descent["least_eigenvalue"] = curvature
    energies = numpy.diag(ref.hmat())
    ref.derivatives()

    # Each root's energy at x +- h, x +- 2h along every coordinate.
    energies_at = {
        (k, s): relaxed_energies(model, ref, displaced(x0, (k, s * X_STEP)), a_sa)
        for k in range(n)
        for s in (-2, -1, 1, 2)
    }
    roots, arrays = [], {"c": ref.c / norms[:, None], "ci": ref.cs}
    for r in range(nroots):
        gradient, z = ref.root_gradient(r, w_sa, idx, a_sa)
        fd = numpy.array(
            [
                sum(cf * energies_at[k, s][r] for s, cf in FOURTH) / X_STEP
                for k in range(n)
            ]
        )
        info = {
            "root": r,
            "energy": float(energies[r]),
            "gradient": [[float(x) for x in row] for row in gradient.reshape(-1, 3)],
            "gradient_vs_fd": worst(gradient, fd),
        }
        assert info["gradient_vs_fd"] < TOL_GRADIENT_FD, (name, r, info)
        if not model.equal:
            # The rotations among the roots projected out of z, as PySCF's
            # solve does: wrong at three roots.
            proj = numpy.arange(model.ntheta)
            projected, _ = ref.root_gradient(r, w_sa, proj, ref.hessian(w_sa, proj))
            info["gradient_projected_vs_fd"] = worst(projected, fd)
        for k, val in vector_out(model, ref, z).items():
            arrays[f"root{r}_z_{k}"] = val
        roots.append(info)
        print(
            f"  {name} root {r}: E {energies[r]:.10f}, gradient vs FD "
            f"{info['gradient_vs_fd']:.1e}"
            + (
                f", Theta projected out {info['gradient_projected_vs_fd']:.1e}"
                if "gradient_projected_vs_fd" in info
                else ""
            ),
            flush=True,
        )
    print(f"  {name} done in {time.time() - t0:.0f} s", flush=True)
    record = {
        "name": name,
        "basis": BASIS[0],
        "aux_basis": AUX_BASIS[0],
        "atoms": [
            {
                "symbol": s,
                "charge": int(geom.mol.atom_charge(a)),
                "coord": [float(x) for x in x0[a]],
            }
            for a, (s, _) in enumerate(WATER_STRETCHED)
        ],
        "nao": geom.nao,
        "naux": geom.naux,
        "nmo": model.nmo,
        "ncore": model.ncore,
        "ncas": model.ncas,
        "nelecas": list(model.nelecas),
        "na": model.na,
        "nb": model.nb,
        "weights": [float(w) for w in model.weights],
        "equal_weights": model.equal,
        "energies": [float(e) for e in energies],
        "e_sa": float(model.weights @ energies),
        "descent": descent,
        "checks": checks,
        "roots": roots,
    }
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
    cases = [c for c in CASES if not args.case or c["name"] in args.case]
    if args.case and args.out == DATA:
        raise SystemExit("a subset of the cases: pass --out, not the reference")
    symbols = {s for s, _ in WATER_STRETCHED}
    shells = pyscf_basis(BASIS[1], symbols)
    contraction_norms = molecule_reference().contraction_norms
    norms = numpy.array(
        [d for s, _ in WATER_STRETCHED for d in contraction_norms(shells[s])]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for case in cases:
        record, arrays = case_reference(case, norms)
        record["arrays"] = {
            k: save(args.out, f"{STEM}_{case['name']}_{k}", v)
            for k, v in arrays.items()
        }
        written.append(record)
    doc = {
        "description": "The stretched water's exact DF-SA-CASSCF nuclear "
        "gradients and multipliers z (orbital K, CI change projected off the "
        "roots, and Theta among the roots at unequal weights), the energy "
        "and method of cpp-final:tools/emit/casscf_hessian_reference.py cut "
        "down to the gradient. Bohr, hartree; G[A][k] = dE/dR_Ak; arrays "
        "'<f8' Fortran-order .npy beside this file, c in the tree's "
        "normalization",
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
