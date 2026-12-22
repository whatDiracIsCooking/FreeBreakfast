"""The CASSCF cubic's formulas (`docs/casscf_cubic.md`, "The equations";
`docs/cubic/casscf_cubic.tex`), checked on models before any code computes
them.

Each case evaluates one formula of the notes literally on a seeded random
model and compares it with a Richardson-extrapolated central third
difference of the model's exact quantity:

- eqs. sa and zx at fixed weights, and eqs. dw and bdw at dynamic weights:
  a state average whose energies are quartic polynomials in three
  coordinates and four parameters, its root's energy at the stationary
  parameters of the weighted gradient F;
- eqs. elim and bphi: an equal-weight block of three roots, the root an
  eigenvalue of the block's matrix along the parameters' path;
- eq. fit3: the fitted integral's third derivative from the fit's first
  order alone;
- eq. wz: the weight of S^xy, W^z, on a two-electron energy over the
  symmetric connection and a rotation.

The bar of each is twice the difference's own error, as in
`test_cubic_formula.py`: the ladder's spread |R(h) − R(2h)|, which is R(2h)'s
truncation error to leading order (R(h)'s is a sixteenth of it, the scheme
being O(h⁴)) and carries R(h)'s rounding to first order, plus the rounding
bound of R(h), `(4·6/2 + 6/16)/3 · δ / h³` for an evaluation off by δ, δ the
double precision's ε at the model's energy scale (its largest energy, plus
one for the O(1) coefficients summed into it). Each case also checks that the
term it is about matters: a check whose bar the formula's absence would meet
proves nothing.

numpy is in the `numeric` dependency group (and `tools`, which includes it),
not `dev`; CI's `test` job syncs it, so the file runs on every PR. By hand:
`uv run --group numeric pytest tests/pytest/test_casscf_cubic_formula.py -rs`.
"""

from __future__ import annotations

import itertools

import pytest

# before ANY third-party import: numpy is in the `numeric` group, not `dev`
np = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")

N, M = 3, 4  # coordinates, parameters
X, L = slice(0, N), slice(N, N + M)
EPS = np.finfo(float).eps
# The third difference's step (and the fit's), and the first difference's.
STEP = 5e-3
FIT_STEP = 1e-2
FIRST_STEP = 1e-3
# The directions each state-average check differentiates along.
DIRECTIONS = 12
# Newton's iterations: quadratic from λ = 0 on curvature ≥ 3, at its floor by 8.
NEWTON = 8


def sym_tensor(rng, order, dim, scale):
    """A random tensor of `order` axes of `dim`, symmetric in all of them."""
    t = rng.normal(size=(dim,) * order) * scale
    perms = list(itertools.permutations(range(order)))
    return sum(t.transpose(p) for p in perms) / len(perms)


class Poly:
    """`c0 + c1 v + ½ C2 vv + ⅙ C3 vvv + 1/24 C4 vvvv`, v = (x, λ)."""

    def __init__(self, rng, c0, curvature, scale=0.3):
        d = N + M
        self.c = [c0] + [sym_tensor(rng, k, d, scale) for k in range(1, 5)]
        self.c[2][L, L] += curvature * np.eye(M)

    def value(self, v):
        c = self.c
        return (
            c[0]
            + c[1] @ v
            + c[2] @ v @ v / 2
            + c[3] @ v @ v @ v / 6
            + c[4] @ v @ v @ v @ v / 24
        )

    def grad(self, v):
        c = self.c
        return (c[1] + c[2] @ v + c[3] @ v @ v / 2 + c[4] @ v @ v @ v / 6)[L]

    def hess(self, v):
        c = self.c
        return (c[2] + c[3] @ v + c[4] @ v @ v / 2)[L, L]

    def path(self, V):
        """The derivatives along v = V δ, eq. d3's D_B: the value's E[k], the
        λ gradient's g[k] and the λ Hessian's H[k], each of order k."""
        c = self.c
        E = [
            c[0],
            c[1] @ V,
            np.einsum("ab,ax,by->xy", c[2], V, V),
            np.einsum("abc,ax,by,cz->xyz", c[3], V, V, V),
        ]
        g = [
            c[1][L],
            c[2][L] @ V,
            np.einsum("pab,ax,by->pxy", c[3][L], V, V),
            np.einsum("pabc,ax,by,cz->pxyz", c[4][L], V, V, V),
        ]
        H = [
            c[2][L, L],
            np.einsum("pqa,ax->pqx", c[3][L, L], V),
            np.einsum("pqab,ax,by->pqxy", c[4][L, L], V, V),
        ]
        return E, g, H


def splits(f):
    """Σ_(xy|z) f[x, y, z, ...], over the three splits into a pair and a single."""
    return f + np.swapaxes(f, 0, 2) + np.swapaxes(f, 1, 2)


def richardson_third(f, h):
    """The third derivative of `f` at 0, Richardson over steps h and 2h, and
    the ladder's spread |R(h) − R(2h)|."""

    def d3(s):
        return (f(2 * s) - 2 * f(s) + 2 * f(-s) - f(-2 * s)) / (2 * s**3)

    def r(s):
        return (4 * d3(s) - d3(2 * s)) / 3

    value = r(h)
    return value, abs(value - r(2 * h))


def rounding(scale, h):
    """R(h)'s rounding bound for evaluations off by ε at `scale`."""
    return (4 * 3 + 3 / 8) / 3 * EPS * scale / h**3


def newton(F, J, lam):
    for _ in range(NEWTON):
        lam = lam - np.linalg.solve(J(lam), F(lam))
    return lam


def model_weights(rng, beta, nroots):
    """w_r = exp(β q_r·E) / n: every weight moves with every energy, and its
    first three derivatives, W', W'' and W''', are closed."""
    q = rng.normal(size=(nroots, nroots))

    def w(E):
        return np.exp(beta * (q @ E)) / nroots

    def w1(E):
        return beta * w(E)[:, None] * q

    def w2(E):
        return beta**2 * np.einsum("r,rs,rt->rst", w(E), q, q)

    def w3(E):
        return beta**3 * np.einsum("r,rs,rt,ru->rstu", w(E), q, q, q)

    return w, w1, w2, w3


def check_state_average(seed, beta, root=0, nroots=3):
    """Eq. sa with eq. zx at fixed weights (`beta` None), eq. dw with eq. bdw
    at dynamic ones: the largest miss over the directions, and its bar."""
    rng = np.random.default_rng(seed)
    polys = [Poly(rng, 0.4 * r, 3.0 + 0.5 * r) for r in range(nroots)]
    if beta is None:
        wconst = np.array([0.5, 0.3, 0.2])

        def w(E):
            return wconst

        def w1(E):
            return np.zeros((nroots,) * 2)

        def w2(E):
            return np.zeros((nroots,) * 3)

        def w3(E):
            return np.zeros((nroots,) * 4)
    else:
        w, w1, w2, w3 = model_weights(rng, beta, nroots)
    # F(0, 0) = 0: the last root's gradient is fixed by the others'.
    E0 = np.array([p.c[0] for p in polys])
    w0 = w(E0)
    polys[-1].c[1][L] = (
        -sum(w0[r] * polys[r].c[1][L] for r in range(nroots - 1)) / w0[-1]
    )

    def energies(v):
        return np.array([p.value(v) for p in polys])

    def F(x, lam):
        v = np.concatenate([x, lam])
        return w(energies(v)) @ np.array([p.grad(v) for p in polys])

    def jacobian(x, lam):
        v = np.concatenate([x, lam])
        E = energies(v)
        G = np.array([p.grad(v) for p in polys])
        A = sum(wr * p.hess(v) for wr, p in zip(w(E), polys, strict=True))
        return A + G.T @ w1(E) @ G

    def exact(x):
        lam = newton(lambda q: F(x, q), lambda q: jacobian(x, q), np.zeros(M))
        return polys[root].value(np.concatenate([x, lam]))

    W1, W2, W3 = w1(E0), w2(E0), w3(E0)
    G0 = np.array([p.c[1][L] for p in polys])
    A = sum(w0[r] * polys[r].c[2][L, L] for r in range(nroots))
    J = A + G0.T @ W1 @ G0
    # The CP columns, J λ^x = −∂_x F.
    dxF = sum(w0[r] * polys[r].c[2][L, X] for r in range(nroots)) + np.einsum(
        "rs,sx,rp->px", W1, np.array([p.c[1][X] for p in polys]), G0
    )
    Lam = -np.linalg.solve(J, dxF)
    V = np.vstack([np.eye(N), Lam])
    P = [p.path(V) for p in polys]
    E = [np.array([P[r][0][k] for r in range(nroots)]) for k in range(4)]
    g = [np.array([P[r][1][k] for r in range(nroots)]) for k in range(4)]
    H = [np.array([P[r][2][k] for r in range(nroots)]) for k in range(3)]
    # The weights along the path.
    wx = W1 @ E[1]
    wxy = np.einsum("rs,sxy->rxy", W1, E[2]) + np.einsum(
        "rst,sx,ty->rxy", W2, E[1], E[1]
    )
    wxyz = (
        np.einsum("rs,sxyz->rxyz", W1, E[3])
        + splits(np.einsum("rst,sxy,tz->xyzr", W2, E[2], E[1])).transpose(3, 0, 1, 2)
        + np.einsum("rstu,sx,ty,uz->rxyz", W3, E[1], E[1], E[1])
    )
    # F along the path (F^x = 0 at converged columns).
    Fxy = (
        np.einsum("r,rpxy->pxy", w0, g[2])
        + np.einsum("rx,rpy->pxy", wx, g[1])
        + np.einsum("ry,rpx->pxy", wx, g[1])
        + np.einsum("rxy,rp->pxy", wxy, g[0])
    )
    Fxyz = (
        np.einsum("r,rpxyz->pxyz", w0, g[3])
        + splits(
            np.einsum("rz,rpxy->xyzp", wx, g[2]) + np.einsum("rxy,rpz->xyzp", wxy, g[1])
        ).transpose(3, 0, 1, 2)
        + np.einsum("rxyz,rp->pxyz", wxyz, g[0])
    )
    # z, and z^x by eq. bdw (eq. zx at W' = W'' = 0).
    z = -np.linalg.solve(J.T, g[0][root])
    a = g[0] @ z
    ax = np.einsum("rpx,p->rx", g[1], z)
    h = np.einsum("rpq,q->rp", H[0], z)
    hx = np.einsum("rpqx,q->rpx", H[1], z)
    u = W1.T @ a
    ux = np.einsum("rx,rs->sx", ax, W1) + np.einsum("r,rst,tx->sx", a, W2, E[1])
    b = (
        g[1][root]
        + np.einsum("r,rpx->px", w0, hx)
        + np.einsum("rx,rp->px", wx, h)
        + np.einsum("s,spx->px", u, g[1])
        + np.einsum("sx,sp->px", ux, g[0])
    )
    Zx = -np.linalg.solve(J.T, b)
    cubic = (
        E[3][root]
        + np.einsum("p,pxyz->xyz", z, Fxyz)
        + splits(np.einsum("pz,pxy->xyz", Zx, Fxy))
    )
    scale = np.abs(E0).max() + 1.0
    return _against_directions(rng, cubic, exact, scale)


def _against_directions(rng, cubic, exact, scale):
    """The largest miss of `cubic` contracted along random unit directions
    against the exact quantity's third difference, and the largest bar."""
    worst = bar = 0.0
    for _ in range(DIRECTIONS):
        d = rng.normal(size=N)
        d /= np.linalg.norm(d)
        ref, spread = richardson_third(lambda s, d=d: exact(s * d), STEP)
        worst = max(worst, abs(np.einsum("xyz,x,y,z", cubic, d, d, d) - ref))
        bar = max(bar, 2 * (spread + rounding(scale, STEP)))
    return worst, bar, cubic


def check_eliminated(seed, source=True, block_terms=True, root=0, block=3):
    """Eq. elim with eq. bphi's source in z^x, an equal-weight block of
    three roots and one root outside it: the largest miss and its bar."""
    rng = np.random.default_rng(seed)
    diag = [Poly(rng, 0.5 * r, 3.0) for r in range(block)]
    off = {}
    for s in range(block):
        for t in range(s):
            off[s, t] = off[t, s] = Poly(rng, 0.0, 0.0, scale=0.25)
    outside = Poly(rng, 2.0, 3.5)
    wb, wo = 0.25, 0.25
    members = [*diag, outside]
    wts = np.array([wb] * block + [wo])
    members[-1].c[1][L] = -sum(wts[r] * members[r].c[1][L] for r in range(block)) / wo

    def F(x, lam):
        v = np.concatenate([x, lam])
        return wts @ np.array([p.grad(v) for p in members])

    def jacobian(x, lam):
        v = np.concatenate([x, lam])
        return sum(wr * p.hess(v) for wr, p in zip(wts, members, strict=True))

    def exact(x):
        lam = newton(lambda q: F(x, q), lambda q: jacobian(x, q), np.zeros(M))
        v = np.concatenate([x, lam])
        Hm = np.array(
            [
                [
                    diag[s].value(v) if s == t else off[s, t].value(v)
                    for t in range(block)
                ]
                for s in range(block)
            ]
        )
        return np.linalg.eigvalsh(Hm)[root]

    A = sum(wts[r] * members[r].c[2][L, L] for r in range(len(members)))
    dxF = sum(wts[r] * members[r].c[2][L, X] for r in range(len(members)))
    Lam = -np.linalg.solve(A, dxF)
    V = np.vstack([np.eye(N), Lam])
    Pm = [p.path(V) for p in members]
    # ℍ^B over the block along the path, orders 1 to 3.
    Hb = [
        [(diag[s] if s == t else off[s, t]).path(V) for t in range(block)]
        for s in range(block)
    ]
    E0 = np.array([diag[s].c[0] for s in range(block)])
    others = [s for s in range(block) if s != root]
    gap = {s: E0[root] - E0[s] for s in others}
    phi = {s: Hb[root][s][0][1] / gap[s] for s in others}  # eq. phi
    z = -np.linalg.solve(A, diag[root].c[1][L])
    Fxy = sum(wts[r] * Pm[r][1][2] for r in range(len(members)))
    Fxyz = sum(wts[r] * Pm[r][1][3] for r in range(len(members)))
    hx = sum(
        wts[r] * np.einsum("pqx,q->px", Pm[r][2][1], z) for r in range(len(members))
    )
    b = Hb[root][root][1][1] + hx
    if source:  # eq. bphi
        for s in others:
            b = b + 2 * np.outer(off[root, s].c[1][L], phi[s])
    Zx = -np.linalg.solve(A, b)
    cubic = (
        Hb[root][root][0][3]
        + np.einsum("p,pxyz->xyz", z, Fxyz)
        + splits(np.einsum("pz,pxy->xyz", Zx, Fxy))
    )
    if block_terms:  # eq. elim
        rot = np.zeros((N,) * 3)
        for s in others:
            rot += splits(
                2
                * np.einsum("xy,z->xyz", Hb[root][s][0][2], Hb[root][s][0][1])
                / gap[s]
            )
        perm = np.zeros((N,) * 3)
        for s in others:
            for t in others:
                perm += np.einsum(
                    "x,y,z->xyz",
                    Hb[root][s][0][1],
                    Hb[s][t][0][1],
                    Hb[t][root][0][1],
                ) / (gap[s] * gap[t])
            perm -= (
                np.einsum(
                    "x,y,z->xyz",
                    Hb[root][root][0][1],
                    Hb[root][s][0][1],
                    Hb[s][root][0][1],
                )
                / gap[s] ** 2
            )
        rot += sum(perm.transpose(p) for p in itertools.permutations(range(3)))
        cubic = cubic + rot
    return _against_directions(rng, cubic, exact, np.abs(E0).max() + 1.0)


def check_fit(seed, naux=6):
    """Eq. fit3 along one coordinate: the miss, the bar and the value."""
    rng = np.random.default_rng(seed)

    def spd():
        a = rng.normal(size=(naux, naux))
        return a @ a.T + naux * np.eye(naux)

    def symmetric(a):
        return a + a.T

    Mk = [spd()] + [0.3 * symmetric(rng.normal(size=(naux, naux))) for _ in range(3)]
    Ta = [rng.normal(size=naux) for _ in range(4)]
    Tb = [rng.normal(size=naux) for _ in range(4)]

    def series(c, t):
        return c[0] + c[1] * t + c[2] * t**2 / 2 + c[3] * t**3 / 6

    def fitted(t):
        return series(Ta, t) @ np.linalg.solve(series(Mk, t), series(Tb, t))

    ref, spread = richardson_third(fitted, FIT_STEP)
    Mi = np.linalg.inv(Mk[0])
    ca, cb = Mi @ Ta[0], Mi @ Tb[0]
    cax, cbx = Mi @ (Ta[1] - Mk[1] @ ca), Mi @ (Tb[1] - Mk[1] @ cb)
    ra, rb = Ta[2] - Mk[2] @ ca, Tb[2] - Mk[2] @ cb
    # One coordinate, so Σ_(xy|z) is three equal terms.
    val = (
        ca @ Tb[3]
        + Ta[3] @ cb
        - ca @ Mk[3] @ cb
        + 3 * (cax @ rb + ra @ cbx - 2 * cax @ Mk[1] @ cbx)
    )
    scale = abs(fitted(0.0)) + 1.0
    return abs(val - ref), 2 * (spread + rounding(scale, FIT_STEP)), abs(ref)


def check_overlap_weight(seed, n=5):
    """Eq. wz: the energy's third derivative's linear part in S^xy, `−3⟨W^z,
    S^xy⟩` along one coordinate. The miss, the bar and the value."""
    rng = np.random.default_rng(seed)

    def symm(a):
        return (a + a.T) / 2

    def eri_like(scale):
        g = rng.normal(size=(n, n, n, n)) * scale
        g = g + g.transpose(1, 0, 2, 3)
        g = g + g.transpose(0, 1, 3, 2)
        return g + g.transpose(2, 3, 0, 1)

    h0, h1 = symm(rng.normal(size=(n, n))), symm(rng.normal(size=(n, n)))
    g0, g1 = eri_like(0.05), eri_like(0.05)
    D = symm(rng.normal(size=(n, n)))
    Gam = eri_like(0.1)
    S1 = 0.3 * symm(rng.normal(size=(n, n)))
    K1 = rng.normal(size=(n, n)) * 0.3
    K1 = K1 - K1.T
    delta = symm(rng.normal(size=(n, n)))

    def expm(a):
        out, term = np.eye(n), np.eye(n)
        for k in range(1, 30):
            term = term @ a / k
            out = out + term
        return out

    def inv_sqrt(s):
        e, v = np.linalg.eigh(s)
        return (v / np.sqrt(e)) @ v.T

    def energy_x(hm, gm, x):
        ht = x.T @ hm @ x
        gt = np.einsum("abcd,ap,bq,cr,ds->pqrs", gm, x, x, x, x)
        return np.sum(ht * D) + 0.5 * np.sum(gt * Gam)

    def grad_x(hm, gm, x):  # ∂E/∂X
        out = 2 * hm @ x @ D
        return out + 2 * np.einsum("abcd,bq,cr,ds,pqrs->ap", gm, x, x, x, Gam)

    def energy(t, s2):
        x = inv_sqrt(np.eye(n) + S1 * t + s2 * t**2 / 2) @ expm(K1 * t)
        return energy_x(h0 + h1 * t, g0 + g1 * t, x)

    with_s2, spread_a = richardson_third(lambda t: energy(t, delta), STEP)
    without, spread_b = richardson_third(lambda t: energy(t, np.zeros((n, n))), STEP)
    lhs = with_s2 - without

    def gpath(t):
        x = inv_sqrt(np.eye(n) + S1 * t) @ expm(K1 * t)
        return grad_x(h0 + h1 * t, g0 + g1 * t, x)

    def first(s):
        return (8 * (gpath(s) - gpath(-s)) - (gpath(2 * s) - gpath(-2 * s))) / (12 * s)

    Gz = first(FIRST_STEP)
    Fg = grad_x(h0, g0, np.eye(n)) / 2
    W = symm(Fg)
    Wz = symm(Gz / 2 - Fg @ K1) - 0.75 * (W @ S1 + S1 @ W)
    # W^z's own difference: its spread over the steps s and 2s, through 3⟨½ sym ·, δ⟩.
    gz_spread = 1.5 * np.sum(np.abs(first(2 * FIRST_STEP) - Gz) * np.abs(delta))
    scale = abs(energy(0.0, delta)) + 1.0
    bar = 2 * (spread_a + spread_b + 2 * rounding(scale, STEP) + gz_spread)
    return abs(lhs + 3 * np.sum(Wz * delta)), bar, abs(lhs)


@pytest.mark.parametrize(("seed", "beta"), [(7, None), (11, 0.5), (13, 1.0)])
def test_state_average_root_matches_the_difference(seed, beta):
    """Eq. sa with z^x by eq. zx (fixed weights), eq. dw with eq. bdw (dynamic):
    each direction's cubic within the third difference's own error."""
    worst, bar, cubic = check_state_average(seed, beta)
    print(
        f"beta {beta}: off the difference {worst:.2e}, bar {bar:.2e}, "
        f"max {np.abs(cubic).max():.2f}"
    )
    assert worst <= bar


def test_state_average_cubic_is_symmetric():
    """Eq. sa's sum, symmetric in its three indices at 1e-12 of its largest
    element: each term is written over the splits, so what is left is rounding."""
    _, _, cubic = check_state_average(17, 0.5)
    scale = np.abs(cubic).max()
    for perm in itertools.permutations(range(3)):
        assert np.abs(cubic - np.transpose(cubic, perm)).max() <= 1e-12 * scale


def test_eliminated_pair_matches_the_difference():
    """Eq. elim and eq. bphi within the difference's error; without eq. elim's
    block terms, or without eq. bphi's source in z^x, a thousand bars off."""
    worst, bar, cubic = check_eliminated(19)
    print(f"eliminated: off {worst:.2e}, bar {bar:.2e}, max {np.abs(cubic).max():.2f}")
    assert worst <= bar
    for name, kwargs in (
        ("block terms", {"block_terms": False}),
        ("source", {"source": False}),
    ):
        off, _, _ = check_eliminated(19, **kwargs)
        print(f"without the {name}: off {off:.2e}")
        assert off >= 1e3 * bar


def test_fit_third_derivative_from_first_order():
    """Eq. fit3: the fitted integral's third derivative from c and c^x alone."""
    worst, bar, value = check_fit(23)
    print(f"fit: off {worst:.2e}, bar {bar:.2e}, value {value:.2f}")
    assert worst <= bar


def test_overlap_second_derivative_weight():
    """Eq. wz: the energy's third derivative's part in S^xy is −Σ_(xy|z)⟨W^z, S^xy⟩."""
    worst, bar, value = check_overlap_weight(29)
    print(f"S^xy's weight: off {worst:.2e}, bar {bar:.2e}, value {value:.2f}")
    assert worst <= bar
