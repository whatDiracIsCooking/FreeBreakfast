"""The DF-RHF cubic force constants' formula (`docs/cubic.md`, "The equations"),
checked on a model before any code computes it.

A closed-shell fitted RHF whose integrals h, S, (mn|P), (P|Q) and V_nn are
cubic polynomials in three coordinates, so every integral derivative through
third order is exact. The page's four groups E3, E2, E1 and E0 are evaluated
as the page writes them, from the converged orbitals, the first-order
response U^x of the Hessian's CPHF and nothing of second order, and their sum
is compared with a central difference of the model's analytic Hessian, which
is [`hessian.md`](../../docs/hessian.md)'s formula ("The equations") on the
same model. This file is the reference implementation the cubic's steps read:
each function below is one group, named as the page names it.

numpy is in the `numeric` dependency group (and `tools`, which includes it),
not `dev`; CI's `test` job syncs it, so the file runs on every PR. By hand:
`uv run --group numeric pytest tests/pytest/test_cubic_formula.py -rs`.
"""

from __future__ import annotations

import itertools

import pytest

# before ANY third-party import: numpy is in the `numeric` group, not `dev`
np = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")

N_AO, N_AUX, N_OCC, N_X = 7, 11, 3, 3
SEED = 2791
EPS = np.finfo(float).eps
OCC = slice(0, N_OCC)
VIR = slice(N_OCC, None)
# The central difference's step and the third difference's, which estimates
# the difference's truncation term from the Hessian alone (bohr).
H_STEP = 1e-4
H_THIRD = 2e-2
# The SCF's stopping commutator.
SCF_COMMUTATOR = 1e-13


def symmetrize_coordinates(c, order):
    """Average a coefficient over every permutation of its `order` leading axes."""
    if order < 2:
        return c
    perms = list(itertools.permutations(range(order)))
    rest = tuple(range(order, c.ndim))
    return sum(np.transpose(c, p + rest) for p in perms) / len(perms)


class Polynomial:
    """A cubic polynomial in the coordinates λ, its values of shape `shape`.

    `value(λ) = c0 + c1·λ + ½ c2:λλ + ⅙ c3:λλλ`, each `ck` symmetric in its
    k coordinate axes, so its k-th derivative at 0 is `ck` exactly.
    """

    def __init__(self, c0, c1, c2, c3):
        self.c = [
            c0,
            c1,
            symmetrize_coordinates(c2, 2),
            symmetrize_coordinates(c3, 3),
        ]

    def derivative(self, lam, order):
        """The `order`-th derivative tensor at λ, coordinate axes first."""
        out = 0.0
        factorial = 1.0
        for k in range(order, 4):
            term = self.c[k]
            for _ in range(k - order):
                term = np.tensordot(lam, term, axes=([0], [order]))
            out = out + term / factorial
            factorial *= k - order + 1
        return out


def random_symmetric(rng, shape, scale, axes=(-2, -1)):
    a = rng.standard_normal(shape)
    return scale * 0.5 * (a + np.swapaxes(a, *axes))


def make_model():
    """The model's integrals, seeded: a gap of about one hartree at λ = 0."""
    rng = np.random.default_rng(SEED)
    n, naux, nx = N_AO, N_AUX, N_X

    def coefficients(c0, scale, shape, axes=(-2, -1)):
        return Polynomial(
            c0,
            random_symmetric(rng, (nx, *shape), scale, axes),
            random_symmetric(rng, (nx, nx, *shape), scale, axes),
            random_symmetric(rng, (nx, nx, nx, *shape), scale, axes),
        )

    h0 = np.diag(np.linspace(-5.0, 3.0, n)) + random_symmetric(rng, (n, n), 0.1)
    s0 = np.eye(n) + random_symmetric(rng, (n, n), 0.05)
    np.fill_diagonal(s0, 1.0)
    t0 = random_symmetric(rng, (n, n, naux), 0.12, axes=(0, 1))
    a = rng.standard_normal((naux, naux))
    m0 = a @ a.T / naux + np.eye(naux)
    return {
        "h": coefficients(h0, 0.3, (n, n)),
        "s": coefficients(s0, 0.05, (n, n)),
        "t": coefficients(t0, 0.05, (n, n, naux), axes=(-3, -2)),
        "m": coefficients(m0, 0.1, (naux, naux)),
        "vnn": Polynomial(
            rng.standard_normal(),
            0.3 * rng.standard_normal(nx),
            0.3 * rng.standard_normal((nx, nx)),
            0.3 * rng.standard_normal((nx, nx, nx)),
        ),
    }


def fitted_eri(t, minv):
    """(pq|rs) over the fit, `T M⁻¹ Tᵀ`, in whatever basis t is in."""
    return np.einsum("pqP,PQ,rsQ->pqrs", t, minv, t, optimize=True)


def coulomb_exchange(eri, a):
    """G(A) = J(A) − ½ K(A) at a symmetric or not `n²` density."""
    return np.einsum("pqrs,rs->pq", eri, a) - 0.5 * np.einsum("prqs,rs->pq", eri, a)


def scf(model, lam):
    """The model's RHF at λ, converged to a commutator of SCF_COMMUTATOR.

    Returns the canonical orbitals C (columns orthonormal in S) and ε.
    """
    h = model["h"].derivative(lam, 0)
    s = model["s"].derivative(lam, 0)
    eri = fitted_eri(
        model["t"].derivative(lam, 0), np.linalg.inv(model["m"].derivative(lam, 0))
    )
    w, vec = np.linalg.eigh(s)
    x = vec @ np.diag(w**-0.5) @ vec.T
    eps, cp = np.linalg.eigh(x @ h @ x)
    c = x @ cp
    focks, errors = [], []
    for _ in range(300):
        d = 2.0 * c[:, OCC] @ c[:, OCC].T
        f = h + coulomb_exchange(eri, d)
        err = x @ (f @ d @ s - s @ d @ f) @ x
        if np.linalg.norm(err) < SCF_COMMUTATOR:
            break
        focks.append(f)
        errors.append(err)
        focks, errors = focks[-8:], errors[-8:]
        k = len(focks)
        b = -np.ones((k + 1, k + 1))
        b[k, k] = 0.0
        for i in range(k):
            for j in range(k):
                b[i, j] = np.vdot(errors[i], errors[j])
        rhs = np.zeros(k + 1)
        rhs[k] = -1.0
        coef = np.linalg.lstsq(b, rhs, rcond=None)[0][:k]
        f = sum(ci * fi for ci, fi in zip(coef, focks, strict=True))
        eps, cp = np.linalg.eigh(x @ f @ x)
        c = x @ cp
    else:
        raise AssertionError("the model's SCF did not converge")
    f = h + coulomb_exchange(eri, 2.0 * c[:, OCC] @ c[:, OCC].T)
    eps, cp = np.linalg.eigh(c.T @ f @ c)
    return c @ cp, eps


class Point:
    """Everything at one geometry λ, in the MO basis of its converged C."""

    def __init__(self, model, lam):
        self.c, self.eps = scf(model, lam)
        c = self.c

        def mo(kind, order):
            a = model[kind].derivative(lam, order)
            if kind == "t":
                return np.einsum("...mnP,mp,nq->...pqP", a, c, c, optimize=True)
            if kind == "m":
                return a
            return np.einsum("...mn,mp,nq->...pq", a, c, c, optimize=True)

        self.h = [mo("h", k) for k in range(4)]
        self.s = [mo("s", k) for k in range(4)]
        self.t = [mo("t", k) for k in range(4)]
        self.m = [mo("m", k) for k in range(4)]
        self.vnn = [model["vnn"].derivative(lam, k) for k in range(4)]
        self.minv = np.linalg.inv(self.m[0])
        self.eri = fitted_eri(self.t[0], self.minv)
        n = N_AO
        self.p = np.diag([1.0 if i < N_OCC else 0.0 for i in range(n)])
        self.dens = 2.0 * self.p
        # The gradient's fit: u, d = M⁻¹ u, c_ij = M⁻¹ T_ij (c̃_P the n² embedding).
        self.u = np.einsum("pqP,pq->P", self.t[0], self.dens)
        self.d = self.minv @ self.u
        self.ct = np.zeros((n, n, N_AUX))
        self.ct[OCC, OCC] = np.einsum("ijP,PQ->ijQ", self.t[0][OCC, OCC], self.minv)

    def g(self, a):
        return coulomb_exchange(self.eri, a)

    def skeleton_fock(self):
        """F^(x) = h^x + J^(x) − ½ K^(x) at fixed D, every MO block."""
        t, t1, m1 = self.t[0], self.t[1], self.m[1]
        eri1 = (
            np.einsum("xpqP,PQ,rsQ->xpqrs", t1, self.minv, t, optimize=True)
            + np.einsum("pqP,PQ,xrsQ->xpqrs", t, self.minv, t1, optimize=True)
            - np.einsum(
                "pqP,PR,xRS,SQ,rsQ->xpqrs",
                t,
                self.minv,
                m1,
                self.minv,
                t,
                optimize=True,
            )
        )
        jk = np.einsum("xpqrs,rs->xpq", eri1, self.dens) - 0.5 * np.einsum(
            "xprqs,rs->xpq", eri1, self.dens
        )
        return self.h[1] + jk

    def orbital_hessian(self):
        """M, `(M U)_ai = (ε_a − ε_i) U_ai + G(D_U)_ai`, as a dense matrix."""
        nv, no = N_AO - N_OCC, N_OCC
        out = np.zeros((nv * no, nv * no))
        for k in range(nv * no):
            u = np.zeros((nv, no))
            u.flat[k] = 1.0
            du = np.zeros((N_AO, N_AO))
            du[VIR, OCC] = 2.0 * u
            du[OCC, VIR] = 2.0 * u.T
            mu = (self.eps[VIR, None] - self.eps[None, OCC]) * u + self.g(du)[VIR, OCC]
            out[:, k] = mu.ravel()
        return out

    def response(self):
        """The Hessian's CPHF: F^(x), S^x, B^x and U^x's vir-occ block, solved dense."""
        f1 = self.skeleton_fock()
        s1 = self.s[1]
        ds = np.zeros_like(s1)
        ds[:, OCC, OCC] = 2.0 * s1[:, OCC, OCC]
        gds = np.array([self.g(a) for a in ds])
        b = (
            -f1[:, VIR, OCC]
            + self.eps[None, None, OCC] * s1[:, VIR, OCC]
            + gds[:, VIR, OCC]
        )
        mo = self.orbital_hessian()
        u = np.linalg.solve(mo, b.reshape(N_X, -1).T).T.reshape(b.shape)
        return f1, gds, b, u


def analytic_hessian(model, lam):
    """[`hessian.md`](../../docs/hessian.md), "The equations", on the model at λ."""
    pt = Point(model, lam)
    eps, o = pt.eps, OCC
    h2, s2, t1, t2, m1, m2 = pt.h[2], pt.s[2], pt.t[1], pt.t[2], pt.m[1], pt.m[2]
    d, c = pt.d, pt.ct[OCC, OCC]
    one = 2.0 * np.einsum("xyii->xy", h2[:, :, o, o]) - 2.0 * np.einsum(
        "xyii,i->xy", s2[:, :, o, o], eps[o]
    )
    u1 = 2.0 * np.einsum("xiiP->xP", t1[:, o, o])
    u2 = 2.0 * np.einsum("xyiiP->xyP", t2[:, :, o, o])
    gx = u1 - np.einsum("xPQ,Q->xP", m1, d)
    coulomb = u2 @ d - 0.5 * np.einsum("P,xyPQ,Q->xy", d, m2, d) + gx @ pt.minv @ gx.T
    r = t1[:, o, o] - np.einsum("xPQ,ijQ->xijP", m1, c)
    exchange = -(
        2.0 * np.einsum("xyijP,ijP->xy", t2[:, :, o, o], c)
        - np.einsum("ijP,xyPQ,ijQ->xy", c, m2, c)
        + 2.0 * np.einsum("xijP,PQ,yijQ->xy", r, pt.minv, r)
    )
    f1, gds, b, u = pt.response()
    s1 = pt.s[1]
    big_sigma = np.einsum("xij,yij->xy", s1[:, o, o], f1[:, o, o])
    omega = np.einsum(
        "xij,yij,ij->xy", s1[:, o, o], s1[:, o, o], eps[o, None] + eps[None, o]
    )
    theta = 2.0 * np.einsum("xij,yij->xy", s1[:, o, o], gds[:, o, o])
    bu = np.einsum("xai,yai->xy", b, u)
    resp = -2.0 * (bu + bu.T) - 2.0 * (big_sigma + big_sigma.T) + 2.0 * omega + theta
    return one + pt.vnn[2] + coulomb + exchange + resp


class FirstOrder:
    """The first-order quantities (`docs/cubic.md`, "The first-order quantities").

    All in the MO basis of the converged C at λ = 0, every coordinate x:
    U^x (vir-occ the CPHF's, occ-occ and vir-vir `−½ S^x`, occ-vir
    `−S^x_ia − U^x_ai`), κ^x = −U^x − ½ S^x, D^x = 2 (U^x P + P U^xᵀ), the
    fit's first-order d^x and c^x_ij, and F^[x] = F^(x) + G(D^x).
    """

    def __init__(self, pt):
        n = N_AO
        f1, _, _, uvo = pt.response()
        s1 = pt.s[1]
        u = -0.5 * s1.copy()
        u[:, VIR, OCC] = uvo
        u[:, OCC, VIR] = -s1[:, OCC, VIR] - np.swapaxes(uvo, 1, 2)
        self.u = u
        self.kappa = -u - 0.5 * s1
        self.dens = 2.0 * (u @ pt.p + pt.p @ np.swapaxes(u, 1, 2))
        u1 = np.einsum("xpqP,pq->xP", pt.t[1], pt.dens)
        ud = np.einsum("pqP,xpq->xP", pt.t[0], self.dens)
        self.d = (u1 + ud - np.einsum("xPQ,Q->xP", pt.m[1], pt.d)) @ pt.minv
        t0 = pt.t[0]
        tij = (
            pt.t[1][:, OCC, OCC]
            + np.einsum("xpi,pjP->xijP", u[:, :, OCC], t0[:, OCC])
            + np.einsum("xpj,ipP->xijP", u[:, :, OCC], t0[OCC, :])
            - np.einsum("xPQ,ijQ->xijP", pt.m[1], pt.ct[OCC, OCC])
        )
        self.ct = np.zeros((N_X, n, n, N_AUX))
        self.ct[:, OCC, OCC] = tij @ pt.minv
        self.fock = f1 + np.array([pt.g(a) for a in self.dens])


def tr(a, b):
    """⟨A, B⟩ = Σ A_pq B_pq."""
    return np.vdot(a, b)


def pairs(x, y, z):
    """The three ways to split (x, y, z) into a pair and a single, `(a, b), c`."""
    return (((y, z), x), ((x, z), y), ((x, y), z))


def gamma(pt, fo, single=None, pair=None):
    """The weights of the three-centre integral and of the metric along the path.

    With neither index, the gradient's `Γ_P = d_P D − 2 c̃_P` and
    `W_PQ = −½ d dᵀ + Σ_ij c_ij c_ijᵀ` (the gradient's signs, added); with
    `single` = c, their first derivatives Γ^c, W_PQ^c; with `pair` = (a, b),
    the product part of their second derivatives, Γ_2^ab and W_PQ,2^ab (no
    second-order orbital).
    """
    u, ct, dd = fo.u, fo.ct, fo.d
    if single is None and pair is None:
        g = pt.d[None, None, :] * pt.dens[:, :, None] - 2.0 * pt.ct
        w = 0.5 * np.outer(pt.d, pt.d) - np.einsum("ijP,ijQ->PQ", pt.ct, pt.ct)
        return g, -w
    if pair is None:
        c = single
        dc = fo.dens[c]
        g = (
            dd[c][None, None, :] * pt.dens[:, :, None]
            + pt.d[None, None, :] * dc[:, :, None]
            - 2.0
            * (
                np.einsum("pq,qrP->prP", u[c], pt.ct)
                + np.einsum("pqP,rq->prP", pt.ct, u[c])
                + ct[c]
            )
        )
        w = 0.5 * (np.outer(dd[c], pt.d) + np.outer(pt.d, dd[c])) - (
            np.einsum("ijP,ijQ->PQ", ct[c], pt.ct)
            + np.einsum("ijP,ijQ->PQ", pt.ct, ct[c])
        )
        return g, -w
    a, b = pair
    d2 = density_uu(pt, fo, a, b)

    def side(left, right, cc):
        return np.einsum("pq,qrP,sr->psP", u[left], cc, u[right])

    def one_side(left, cc):
        return np.einsum("pq,qrP->prP", u[left], cc) + np.einsum(
            "pqP,rq->prP", cc, u[left]
        )

    g = (
        pt.d[None, None, :] * d2[:, :, None]
        + dd[a][None, None, :] * fo.dens[b][:, :, None]
        + dd[b][None, None, :] * fo.dens[a][:, :, None]
        - 2.0
        * (
            side(a, b, pt.ct)
            + side(b, a, pt.ct)
            + one_side(a, ct[b])
            + one_side(b, ct[a])
        )
    )
    w = 0.5 * (np.outer(dd[a], dd[b]) + np.outer(dd[b], dd[a])) - (
        np.einsum("ijP,ijQ->PQ", ct[a], ct[b]) + np.einsum("ijP,ijQ->PQ", ct[b], ct[a])
    )
    return g, -w


def density_uu(pt, fo, a, b):
    """D_2^ab = 2 (U^a P U^bᵀ + U^b P U^aᵀ), the second-order density's product part."""
    u = fo.u
    return 2.0 * (u[a] @ pt.p @ u[b].T + u[b] @ pt.p @ u[a].T)


def weight_s(pt, fo, c):
    """W^c, the first-order weight of S's second derivative: `B^c P + P B^cᵀ`.

    `B^c_pi = F^[c]_pi + (ε_p + ε_i) U^c_pi − ε_i S^c_pi` on the occupied
    columns i, zero on the others.
    """
    eps = pt.eps
    bc = np.zeros((N_AO, N_AO))
    bc[:, OCC] = (
        fo.fock[c][:, OCC]
        + (eps[:, None] + eps[None, OCC]) * fo.u[c][:, OCC]
        - eps[None, OCC] * pt.s[1][c][:, OCC]
    )
    return bc @ pt.p + pt.p @ bc.T


def group_e3(pt, fo):
    """E3: the third-derivative integrals at the gradient's D, W, Γ and W_PQ."""
    g, w = gamma(pt, fo)
    eps = pt.eps
    out = (
        2.0 * np.einsum("xyzii->xyz", pt.h[3][:, :, :, OCC, OCC])
        - 2.0 * np.einsum("xyzii,i->xyz", pt.s[3][:, :, :, OCC, OCC], eps[OCC])
        + np.einsum("xyzpqP,pqP->xyz", pt.t[3], g)
        + np.einsum("xyzPQ,PQ->xyz", pt.m[3], w)
        + pt.vnn[3]
    )
    return out


def group_e2(pt, fo):
    """E2: the second-derivative integrals at D^c, W^c, Γ^c and W_PQ^c."""
    out = np.zeros((N_X,) * 3)
    first = [gamma(pt, fo, single=c) for c in range(N_X)]
    ws = [weight_s(pt, fo, c) for c in range(N_X)]
    for x, y, z in itertools.product(range(N_X), repeat=3):
        for (a, b), c in pairs(x, y, z):
            g, w = first[c]
            out[x, y, z] += (
                tr(fo.dens[c], pt.h[2][a, b])
                - tr(ws[c], pt.s[2][a, b])
                + tr(g, pt.t[2][a, b])
                + tr(w, pt.m[2][a, b])
            )
    return out


def group_e1(pt, fo):
    """E1: the first-derivative integrals at products of two first-order quantities."""
    out = np.zeros((N_X,) * 3)
    for x, y, z in itertools.product(range(N_X), repeat=3):
        for (a, b), c in pairs(x, y, z):
            g, w = gamma(pt, fo, pair=(a, b))
            out[x, y, z] += (
                tr(density_uu(pt, fo, a, b), pt.h[1][c])
                + tr(g, pt.t[1][c])
                + tr(w, pt.m[1][c])
            )
    return out


def sum_splits(t):
    """`t[c][x][y]` summed over the three splits: element (x, y, z) is
    `t[z, x, y] + t[x, y, z] + t[y, x, z]`, `t` symmetric in its last two."""
    return np.transpose(t, (1, 2, 0)) + t + np.transpose(t, (1, 0, 2))


def e1_fit(pt, fo):
    """E1's fit terms, Coulomb's and exchange's: `group_e1`'s Γ_2 at T^z and
    W_2 at M^z less the products with no first-order fit, `d_P D_2` and the
    `U c̃ U` sides, which are `cubic_response`'s (`docs/cubic.md`, "The
    passes", items 3 and 4)."""
    u, dd, ct = fo.u, fo.d, fo.ct
    out = [np.zeros((N_X,) * 3), np.zeros((N_X,) * 3)]

    def one_side(left, cc):
        return np.einsum("pq,qrP->prP", u[left], cc) + np.einsum(
            "pqP,rq->prP", cc, u[left]
        )

    for x, y, z in itertools.product(range(N_X), repeat=3):
        for (a, b), c in pairs(x, y, z):
            gj = (
                dd[a][None, None, :] * fo.dens[b][:, :, None]
                + dd[b][None, None, :] * fo.dens[a][:, :, None]
            )
            wj = -0.5 * (np.outer(dd[a], dd[b]) + np.outer(dd[b], dd[a]))
            gk = -2.0 * (one_side(a, ct[b]) + one_side(b, ct[a]))
            wk = np.einsum("ijP,ijQ->PQ", ct[a], ct[b]) + np.einsum(
                "ijP,ijQ->PQ", ct[b], ct[a]
            )
            out[0][x, y, z] += tr(gj, pt.t[1][c]) + tr(wj, pt.m[1][c])
            out[1][x, y, z] += tr(gk, pt.t[1][c]) + tr(wk, pt.m[1][c])
    return out


def first_order_fits(pt, fo):
    """Each coordinate's first-order fit, `(d^x, c^x_ij)`, and its integrals'
    part alone, `(M⁻¹ g^x, M⁻¹ R^x_ij)`, the orbitals held: `g^x = u^x(D) −
    M^x d`, `R^x = T^x_ij − M^x c_ij`."""
    o = OCC
    g = 2.0 * np.einsum("xiiP->xP", pt.t[1][:, o, o]) - np.einsum(
        "xPQ,Q->xP", pt.m[1], pt.d
    )
    r = pt.t[1][:, o, o] - np.einsum("xPQ,ijQ->xijP", pt.m[1], pt.ct[o, o])
    return (fo.d, fo.ct[:, o, o]), (g @ pt.minv, r @ pt.minv)


def e1_fit_by_pairs(pt, fo, partner=None, metric=0.5):
    """E1's fit terms a pair (c, y) of first orders at a time, `df_cubic`'s
    route: for every x,

    ```text
    A_J[c][x][y] = Σ_P d^y_P (T^x_P, D^c) − ½ d^yᵀ M^x d^c
    A_K[c][x][y] = −2 Σ_ij c^y_ij · (T^x[U^c]_ij − ½ M^x c^c_ij)
    ```

    `T^x[U^c]_ij = Σ_p (U^c_pi T^x_pj + U^c_pj T^x_ip)`, the three-centre part
    the gradient's pass at the pair `(d^y, D^c)` and the store c^y between
    `C U^c_o` and C_o; slice c is `A[c][x][y] + A[c][y][x]`, then summed over
    the splits. `partner` replaces the paired side's `(d^y, c^y)` and
    `metric` the derivative side's ½, the variants the model holds apart.
    """
    o = OCC
    (dfull, cfull), _ = first_order_fits(pt, fo)
    dp, cp = partner if partner is not None else (dfull, cfull)
    t1, m1, u = pt.t[1], pt.m[1], fo.u
    out = []
    for kind in range(2):
        a = np.zeros((N_X,) * 3)
        for c in range(N_X):
            if kind == 0:
                g = np.einsum("xpqP,pq->xP", t1, fo.dens[c]) - metric * np.einsum(
                    "xPQ,Q->xP", m1, dfull[c]
                )
                a[c] = g @ dp.T
            else:
                tu = np.einsum("pi,xpjP->xijP", u[c][:, o], t1[:, :, o]) + np.einsum(
                    "pj,xipP->xijP", u[c][:, o], t1[:, o, :]
                )
                r = tu - metric * np.einsum("xPQ,ijQ->xijP", m1, cfull[c])
                a[c] = -2.0 * np.einsum("xijP,yijP->xy", r, cp)
        out.append(sum_splits(a + np.swapaxes(a, 1, 2)))
    return out


def group_e0(pt, fo):
    """E0: no derivative integral; the MO-basis products and G at the UU densities."""
    eps, u, s1, k = pt.eps, fo.u, pt.s[1], fo.kappa

    def anti(a, b):
        return a @ b + b @ a

    out = np.zeros((N_X,) * 3)
    for x, y, z in itertools.product(range(N_X), repeat=3):
        idx = (x, y, z)
        total = 0.0
        for (b, c), a in pairs(x, y, z):
            # the fitted Coulomb and exchange at zeroth-order integrals, the
            # first-order fit coefficients d^a and pairs c^a in one slot
            total += np.einsum("pqP,pq,P->", pt.t[0], density_uu(pt, fo, b, c), fo.d[a])
            kx = np.einsum("pq,qrP,sr->psP", u[b], fo.ct[a], u[c]) + np.einsum(
                "pq,qrP,sr->psP", u[c], fo.ct[a], u[b]
            )
            total -= 2.0 * tr(pt.t[0], kx)
        for (a, b), c in pairs(x, y, z):
            q = (
                0.375 * anti(s1[a], s1[b])
                + 0.5 * (s1[a] @ k[b] + s1[b] @ k[a])
                + 0.5 * anti(k[a], k[b])
            )
            lhs = (fo.fock[c] + eps[:, None] * u[c]) @ pt.p
            total += 4.0 * tr(lhs, q)
        xt = np.zeros((N_AO, N_AO))
        for p in itertools.permutations(idx):
            xt -= (5.0 / 16.0) * s1[p[0]] @ s1[p[1]] @ s1[p[2]]
            xt -= (1.0 / 6.0) * k[p[0]] @ k[p[1]] @ k[p[2]]
        for (a, b), c in pairs(x, y, z):
            xt -= 0.375 * anti(s1[a], s1[b]) @ k[c]
            xt -= 0.25 * s1[c] @ anti(k[a], k[b])
        total += 4.0 * np.einsum("ii,i->", xt[OCC, OCC], eps[OCC])
        out[idx] = total
    return out


def cubic(model):
    """The page's E^xyz at λ = 0, the four groups apart."""
    pt = Point(model, np.zeros(N_X))
    fo = FirstOrder(pt)
    return {
        "e3": group_e3(pt, fo),
        "e2": group_e2(pt, fo),
        "e1": group_e1(pt, fo),
        "e0": group_e0(pt, fo),
    }


@pytest.fixture(scope="module")
def model():
    return make_model()


@pytest.fixture(scope="module")
def groups(model):
    return cubic(model)


def test_cubic_matches_the_difference_of_the_hessian(model, groups):
    """The four groups' sum against the central difference of the analytic Hessian.

    The bar is twice the difference's own error bound, from the step and the
    Hessian alone:

    - truncation: `(h² / 6) |∂³_z H_xy|`, the central difference's leading
      term, with `∂³_z H` from the Hessian's third difference at a step of
      H_THIRD, whose own error is `O(H_THIRD²)` relative to it;
    - rounding: each Hessian off by δH, so the difference by `δH / h`. δH is
      the SCF's stopping commutator through the orbitals' rotation, at most
      `τ / λ_min` with λ_min M's smallest eigenvalue, carried at first order
      by the explicit terms of size `max|H|`, and the rounding of the
      O(n_ao⁴) sums, `n_ao⁴ ε max|H|`.
    """
    total = sum(groups.values())
    h = H_STEP
    difference = np.zeros((N_X,) * 3)
    third = np.zeros((N_X,) * 3)
    for z in range(N_X):
        e = np.eye(N_X)[z]
        hp, hm = analytic_hessian(model, h * e), analytic_hessian(model, -h * e)
        difference[:, :, z] = (hp - hm) / (2.0 * h)
        a = H_THIRD
        h2p, h1p = analytic_hessian(model, 2 * a * e), analytic_hessian(model, a * e)
        h1m, h2m = analytic_hessian(model, -a * e), analytic_hessian(model, -2 * a * e)
        third[:, :, z] = (h2p - 2.0 * h1p + 2.0 * h1m - h2m) / (2.0 * a**3)
    pt = Point(model, np.zeros(N_X))
    lambda_min = np.linalg.eigvalsh(pt.orbital_hessian())[0]
    hmax = np.abs(analytic_hessian(model, np.zeros(N_X))).max()
    delta_h = SCF_COMMUTATOR / lambda_min * hmax + N_AO**4 * EPS * hmax
    bound = h**2 / 6.0 * np.abs(third).max() + delta_h / h
    error = np.abs(total - difference).max()
    print(
        f"max|E| {np.abs(total).max():.3e}  error {error:.3e}  bound {bound:.3e}  "
        f"lambda_min {lambda_min:.3e}  groups "
        + "  ".join(f"{k} {np.abs(v).max():.3e}" for k, v in groups.items())
    )
    assert error <= 2.0 * bound


def test_cubic_is_symmetric_under_every_permutation(groups):
    """Each group, and so the sum, symmetric in its three indices at 1e-10 of max|E|.

    Each group is written as a sum over the three ways to split (x, y, z), so
    an asymmetry is a term missing from one of them; what is left is the
    rounding of sums of O(1) terms over a converged SCF at 1e-12.
    """
    total = sum(groups.values())
    scale = np.abs(total).max()
    for perm in itertools.permutations(range(3)):
        assert np.abs(total - np.transpose(total, perm)).max() <= 1e-10 * scale


def test_e1_fit_terms_by_pairs_of_first_orders(model):
    """`df_cubic`'s route to E1's fit terms against the page's, at 1e-10 of
    the largest element, Coulomb's and exchange's apart: the same sums
    regrouped, so rounding of O(1) terms.

    And the two routes that are not it, each off by at least 1e-2 of the
    largest element: the Hessian's cross terms differentiated at fixed
    integrals (the paired side the integrals' part of the fit alone, the
    metric whole), and the full first-order fits with the metric whole,
    which counts each `⟨W_2^{ab}, M^c⟩` twice (#2824).
    """
    pt = Point(model, np.zeros(N_X))
    fo = FirstOrder(pt)
    ref = e1_fit(pt, fo)
    got = e1_fit_by_pairs(pt, fo)
    scale = max(np.abs(r).max() for r in ref)
    for name, a, b in zip(("Coulomb", "exchange"), got, ref, strict=True):
        error = np.abs(a - b).max()
        print(f"{name}: by pairs {error:.3e} of max|E1 fit| {scale:.3e}")
        assert error <= 1e-10 * scale
    full, integrals = first_order_fits(pt, fo)
    for name, partner in (("integrals' part", integrals), ("full", full)):
        got = e1_fit_by_pairs(pt, fo, partner=partner, metric=1.0)
        error = np.abs(sum(got) - sum(ref)).max()
        print(f"{name} partner, metric whole: {error:.3e}")
        assert error >= 1e-2 * scale
