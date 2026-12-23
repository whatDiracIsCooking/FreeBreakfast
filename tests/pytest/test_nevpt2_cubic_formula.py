"""The NEVPT2 cubic's formulas (`docs/nevpt2_cubic.md`, "The equations";
`docs/cubic/nevpt2_cubic.tex`), checked on models before any code computes
them.

Each case evaluates one formula of the notes literally on a seeded random
model and compares it with a Richardson-extrapolated central difference of
the model's exact quantity:

- eq. cubic with eqs. bx and zcx: a Lagrangian linear in its multipliers
  whose constraint Jacobian is block triangular, the parameters' second block
  (κ_oo's stand-in) entering its own constraint (f_oo's) through a diagonal of
  gaps; the energy at the parameters that solve the constraints;
- eq. zcx and eq. bx alone: the multipliers' first-order response against
  the difference of the multipliers solved at displaced coordinates;
- eq. koo3: an energy invariant under a block-diagonal rotation of the
  orbitals and a constraint covariant under it, along the exponential of
  κ_nr + κ_oo against the same along κ_nr alone;
- eq. qd3: an eigenvalue of a symmetric matrix polynomial in three
  coordinates;
- eq. dw3 with its multiplier response: a weighted model whose weights are
  parameters under the constraint ω = w(E), with the multiplier μ.

The bar of each is twice the difference's own error, as in
`test_casscf_cubic_formula.py`: the ladder's spread |R(h) − R(2h)| plus the
rounding bound of R(h) for evaluations off by ε at the model's scale. Each
case also checks that the term it is about matters.

numpy is in the `numeric` dependency group; CI's `test` job syncs it. By
hand: `uv run --group numeric pytest tests/pytest/test_nevpt2_cubic_formula.py -rs`.
"""

from __future__ import annotations

import itertools

import pytest

# before ANY third-party import: numpy is in the `numeric` group, not `dev`
np = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")

EPS = np.finfo(float).eps
N = 3  # coordinates
STEP = 5e-3  # the third difference's step
FIRST_STEP = 1e-3  # a first or second difference's step
DIRECTIONS = 8
NEWTON = 12


def sym_tensor(rng, order, dim, scale):
    """A random tensor of `order` axes of `dim`, symmetric in all of them."""
    t = rng.normal(size=(dim,) * order) * scale
    perms = list(itertools.permutations(range(order)))
    return sum(t.transpose(p) for p in perms) / len(perms)


class Poly:
    """`c0 + c1 u + ½ C2 uu + ⅙ C3 uuu + 1/24 C4 uuuu` over `dim` variables."""

    def __init__(self, rng, dim, c0=0.0, scale=0.3):
        self.c = [np.array(c0)] + [sym_tensor(rng, k, dim, scale) for k in range(1, 5)]

    def value(self, u):
        c = self.c
        return (
            c[0]
            + c[1] @ u
            + c[2] @ u @ u / 2
            + c[3] @ u @ u @ u / 6
            + c[4] @ u @ u @ u @ u / 24
        )

    def grad(self, u):
        c = self.c
        return c[1] + c[2] @ u + c[3] @ u @ u / 2 + c[4] @ u @ u @ u / 6

    def hess(self, u):
        c = self.c
        return c[2] + c[3] @ u + c[4] @ u @ u / 2

    def jet(self, U, k, sub=None):
        """The k-th derivative along u = U δ at δ = 0: of the value
        (`sub` None, axes (N,)*k), or of the gradient over the variables
        `sub` (axes (len(sub),) + (N,)*k)."""
        if sub is None:
            t, axis = self.c[k], 0
        else:
            t, axis = self.c[k + 1][sub], 1
        for _ in range(k):
            t = np.tensordot(t, U, axes=([axis], [0]))
        return t


def splits(f):
    """Σ_(xy|z) f[x, y, z], over the three splits into a pair and a single."""
    return f + np.swapaxes(f, 0, 2) + np.swapaxes(f, 1, 2)


def perms(f):
    """Σ_perm f[x, y, z], over the six orderings."""
    return sum(f.transpose(p) for p in itertools.permutations(range(3)))


def richardson(f, h, order):
    """The `order`-th derivative of `f` at 0 (1, 2 or 3), Richardson over
    steps h and 2h, and the ladder's spread |R(h) − R(2h)|."""

    def d(s):
        if order == 1:
            return (f(s) - f(-s)) / (2 * s)
        if order == 2:
            return (f(s) - 2 * f(0.0) + f(-s)) / s**2
        return (f(2 * s) - 2 * f(s) + 2 * f(-s) - f(-2 * s)) / (2 * s**3)

    def r(s):
        return (4 * d(s) - d(2 * s)) / 3

    value = r(h)
    return value, np.abs(value - r(2 * h))


def rounding(scale, h, order=3):
    """R(h)'s rounding bound for evaluations off by ε at `scale`."""
    weight = {1: (4 * 1 + 0.5) / 3, 2: (4 * 4 + 1) / 3, 3: (4 * 3 + 3 / 8) / 3}[order]
    return weight * EPS * scale / h**order


def against_directions(rng, cubic, exact, scale):
    """The largest miss of `cubic` along random unit directions against the
    exact quantity's third difference, the largest bar, and the largest
    contraction."""
    worst = bar = size = 0.0
    for _ in range(DIRECTIONS):
        d = rng.normal(size=N)
        d /= np.linalg.norm(d)
        ref, spread = richardson(lambda s, d=d: exact(s * d), STEP, 3)
        value = np.einsum("xyz,x,y,z", cubic, d, d, d)
        worst = max(worst, abs(value - ref))
        bar = max(bar, 2 * (spread + rounding(scale, STEP)))
        size = max(size, abs(ref))
    return worst, bar, size


# --------------------------------------------------------------------------
# Eq. cubic, eq. bx, eq. zcx: a Lagrangian linear in its multipliers.


class TriangularModel:
    """E(R, x) and constraints g(R, x), x = (x1, x2): g1 reads no x2 (the
    CASSCF gradient, blind to κ_oo at the point) and g2's x2 block is the
    diagonal `gaps` (f_oo along κ_oo). The energy is E(R, x(R)), g(R, x(R)) = 0."""

    def __init__(self, seed, m1=3, m2=2):
        rng = np.random.default_rng(seed)
        self.m1, self.m2 = m1, m2
        d = N + m1 + m2
        self.X1 = list(range(N, N + m1))
        self.X2 = list(range(N + m1, d))
        self.XS = self.X1 + self.X2
        self.energy = Poly(rng, d, 0.3)
        self.gaps = np.array([0.7, -1.1])[:m2]
        self.g = []
        for k in range(m1 + m2):
            p = Poly(rng, d, 0.0, scale=0.25)
            if k < m1:  # g1: no x2 at any order
                for order in range(1, 5):
                    t = p.c[order]
                    for axis in range(order):
                        idx = [slice(None)] * order
                        idx[axis] = self.X2
                        t[tuple(idx)] = 0.0
                p.c[1][self.X1] += 2.5 * np.eye(m1)[k]
            else:  # g2: a diagonal of gaps along x2, then anything
                j = k - m1
                p.c[1][self.X2] = self.gaps[j] * np.eye(m2)[j]
            self.g.append(p)

    def constraints(self, u):
        return np.array([p.value(u) for p in self.g])

    def jac(self, u):
        return np.array([p.grad(u)[self.XS] for p in self.g])

    def solve(self, r):
        x = np.zeros(self.m1 + self.m2)
        for _ in range(NEWTON):
            u = np.concatenate([r, x])
            x = x - np.linalg.solve(self.jac(u), self.constraints(u))
        return np.concatenate([r, x])

    def exact(self, r):
        return self.energy.value(self.solve(r))

    def multipliers(self, r):
        """g_xᵀ λ = −E_x at the solution for R = r."""
        u = self.solve(r)
        return -np.linalg.solve(self.jac(u).T, self.energy.grad(u)[self.XS])


def check_triangular(seed, multiplier_term=True):
    """Eq. cubic with x^A, λ, b^A (eq. bx) and λ^A, the x2 block by eq. zcx:
    the largest miss over the directions, its bar, and the responses."""
    mdl = TriangularModel(seed)
    rng = np.random.default_rng(seed + 1000)
    zero = np.zeros(N + mdl.m1 + mdl.m2)
    gx = mdl.jac(zero)
    gR = np.array([p.c[1][:N] for p in mdl.g])
    X = -np.linalg.solve(gx, gR)  # x^A, the parameter response
    U = np.vstack([np.eye(N), X])
    lam = mdl.multipliers(np.zeros(N))
    # L at λ: E + λ·g, one polynomial.
    lag = Poly(rng, len(zero))
    lag.c = [
        mdl.energy.c[k] + sum(m * p.c[k] for m, p in zip(lam, mdl.g, strict=True))
        for k in range(5)
    ]
    b = lag.jet(U, 1, mdl.XS)  # eq. bx: D_A L_x at fixed λ, (x, A)
    # Eq. zcx: the x2 rows of g_xᵀ are the gaps alone.
    lam2 = -b[mdl.m1 :] / mdl.gaps[:, None]
    g2x1 = gx[mdl.m1 :, : mdl.m1]
    lam1 = -np.linalg.solve(gx[: mdl.m1, : mdl.m1].T, b[: mdl.m1] + g2x1.T @ lam2)
    lamA = np.vstack([lam1, lam2])  # λ^A, (k, A)
    cubic = lag.jet(U, 3)
    if multiplier_term:
        DAB = np.array([p.jet(U, 2) for p in mdl.g])  # D_AB g, (k, A, B)
        cubic = cubic + splits(np.einsum("kc,kab->abc", lamA, DAB))
    worst, bar, size = against_directions(rng, cubic, mdl.exact, 2.0)
    return worst, bar, size, mdl, lamA


def check_multiplier_response(seed):
    """λ^A of eqs. bx and zcx against the difference of the multipliers
    solved at displaced coordinates: the miss, the bar, the x2 block's size."""
    _, _, _, mdl, lamA = check_triangular(seed)
    worst = bar = 0.0
    for a in range(N):
        e = np.eye(N)[a]
        ref, spread = richardson(lambda s, e=e: mdl.multipliers(s * e), FIRST_STEP, 1)
        worst = max(worst, np.abs(lamA[:, a] - ref).max())
        bar = max(bar, 2 * (spread.max() + rounding(10.0, FIRST_STEP, 1)))
    return worst, bar, np.abs(lamA[mdl.m1 :]).max()


# --------------------------------------------------------------------------
# Eq. koo3: the κ_oo rows at third order.

CORE, ACT, VIRT = [0, 1], [2, 3], [4, 5]
NMO = 6


def block_masks():
    def pair_mask(a, b):
        m = np.zeros((NMO, NMO), dtype=bool)
        for p in a:
            for q in b:
                m[p, q] = m[q, p] = True
        return m

    nr = pair_mask(CORE, ACT) | pair_mask(CORE, VIRT) | pair_mask(ACT, VIRT)
    oo = pair_mask(CORE, CORE) | pair_mask(VIRT, VIRT)
    np.fill_diagonal(oo, False)
    return nr, oo


NR, OO = block_masks()


def antisym(rng, mask, scale):
    a = rng.normal(size=(NMO, NMO)) * scale
    a = (a - a.T) / 2
    return np.where(mask, a, 0.0)


def expm(a):
    out, term = np.eye(len(a)), np.eye(len(a))
    for k in range(1, 40):
        term = term @ a / k
        out = out + term
    return out


def comm(a, b):
    return a @ b - b @ a


class Invariant:
    """A function of orthogonal X through invariants a block-diagonal rotation
    over the core and the virtuals leaves alone: tr(H₁ D_c), tr(H₂ D_v),
    a₂ᵀH₃a₃, a₂ᵀH₄a₂ and tr(H₅ D_c H₆ D_v), D the blocks' projectors and a
    the active columns, each H linear in R; then a cubic in those."""

    def __init__(self, rng, block_diagonal):
        def sym(scale):
            a = rng.normal(size=(NMO, NMO)) * scale
            return (a + a.T) / 2

        def blocked(h):
            if not block_diagonal:
                return h
            out = np.zeros_like(h)
            for blk in (CORE, ACT, VIRT):
                out[np.ix_(blk, blk)] = h[np.ix_(blk, blk)]
            return out

        self.h0 = [blocked(sym(1.0)) for _ in range(6)]
        self.h1 = [[sym(0.4) for _ in range(N)] for _ in range(6)]
        self.c1 = rng.normal(size=5) * 0.5
        self.c2 = sym_tensor(rng, 2, 5, 0.2)
        self.c3 = sym_tensor(rng, 3, 5, 0.05)

    def mats(self, r):
        return [
            h + sum(ra * ha for ra, ha in zip(r, h1, strict=True))
            for h, h1 in zip(self.h0, self.h1, strict=True)
        ]

    def invariants(self, r, x):
        H = self.mats(r)
        xc, xv = x[:, CORE], x[:, VIRT]
        dc, dv = xc @ xc.T, xv @ xv.T
        a2, a3 = x[:, 2], x[:, 3]
        s = np.array(
            [
                np.sum(H[0] * dc),
                np.sum(H[1] * dv),
                a2 @ H[2] @ a3,
                a2 @ H[3] @ a2,
                np.trace(H[4] @ dc @ H[5] @ dv),
            ]
        )
        return s, H, dc, dv

    def value(self, r, x):
        s, _, _, _ = self.invariants(r, x)
        return (
            self.c1 @ s
            + s @ self.c2 @ s / 2
            + np.einsum("ijk,i,j,k", self.c3, s, s, s) / 6
        )

    def grad_k(self, r, x):
        """∇_k F(X e^k) at k = 0: antisym(Xᵀ F_X), the Frobenius gradient."""
        s, H, dc, dv = self.invariants(r, x)
        ds = self.c1 + self.c2 @ s + np.einsum("ijk,j,k->i", self.c3, s, s) / 2
        fx = np.zeros_like(x)
        xc, xv = x[:, CORE], x[:, VIRT]
        fx[:, CORE] += ds[0] * 2 * H[0] @ xc
        fx[:, VIRT] += ds[1] * 2 * H[1] @ xv
        fx[:, 2] += ds[2] * H[2] @ x[:, 3] + ds[3] * 2 * H[3] @ x[:, 2]
        fx[:, 3] += ds[2] * H[2] @ x[:, 2]
        m_c = H[5] @ dv @ H[4]
        m_v = H[4] @ dc @ H[5]
        fx[:, CORE] += ds[4] * (m_c + m_c.T) @ xc
        fx[:, VIRT] += ds[4] * (m_v + m_v.T) @ xv
        g = x.T @ fx
        return (g - g.T) / 2


class KooModel:
    """Ψ(R, K) = E(R, e^K) + ⟨Z, 𝒢(R, e^K)⟩, E invariant and 𝒢 = P_nr ∇F
    covariant, 𝒢 = 0 at R = 0, K = 0; the nr line's κ_nr solves the CP
    condition, d𝒢/ds = 0 along it."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.energy = Invariant(rng, block_diagonal=False)
        self.f = Invariant(rng, block_diagonal=True)
        # Orbital levels, so the CP condition is well posed on every nr pair.
        levels = np.diag([-2.0, -2.0, 0.0, 0.0, 2.0, 2.0])
        self.f.h0[0] = self.f.h0[0] * 0.2 + levels
        self.f.h0[1] = self.f.h0[1] * 0.2 + levels
        self.f.c1[:2] = 1.0
        self.Z = antisym(rng, NR, 0.4)
        self.lam = antisym(rng, NR, 0.4)
        self.q = antisym(rng, OO, 0.6)
        self.rng = rng

    def G(self, r, k):
        return np.where(NR, self.f.grad_k(r, expm(k)), 0.0)

    def psi(self, r, k, z=None):
        z = self.Z if z is None else z
        x = expm(k)
        return self.energy.value(r, x) + np.sum(z * self.G(r, k))

    def nr_direction(self, d):
        """κ_nr with ∂_R 𝒢·d + ∂_K 𝒢·κ_nr = 0 on the nr block."""
        idx = [(p, q) for p in range(NMO) for q in range(p) if NR[p, q]]
        h = FIRST_STEP

        def basis(p, q):
            e = np.zeros((NMO, NMO))
            e[p, q], e[q, p] = 1.0, -1.0
            return e

        def flat(m):
            return np.array([m[p, q] for p, q in idx])

        def d1(f):
            return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)

        zero = np.zeros((NMO, NMO))
        cols = []
        for p, q in idx:
            e = basis(p, q)
            cols.append(d1(lambda t, e=e: flat(self.G(np.zeros(N), t * e))))
        rhs = d1(lambda t: flat(self.G(t * d, zero)))
        sol = np.linalg.solve(np.array(cols).T, -rhs)
        out = np.zeros((NMO, NMO))
        for (p, q), v in zip(idx, sol, strict=True):
            out[p, q], out[q, p] = v, -v
        return out


def check_koo3(seed, rows=True):
    """Eq. koo3 along one line: the third derivative of Ψ plus the multiplier
    term along κ_nr + κ_oo, against the same along κ_nr alone at λ̂ = λ +
    [κ_oo, Z] plus the rows. The miss, the bar and the rows' size."""
    mdl = KooModel(seed)
    d = mdl.rng.normal(size=N)
    d /= np.linalg.norm(d)
    p, q, Z, lam = mdl.nr_direction(d), mdl.q, mdl.Z, mdl.lam
    # The line's whole direction (d, κ_nr, κ_oo) to unit size: the identity is
    # homogeneous of degree three in it, and the difference's error is not.
    size = 1.0 + np.linalg.norm(p) + np.linalg.norm(q)
    d, p, q = d / size, p / size, q / size
    lam_hat = lam + comm(q, Z)
    h = STEP

    def path(s, k):
        return s * d, s * k

    def third(k):
        return richardson(lambda s: mdl.psi(*path(s, k)), h, 3)

    def second(k, z):
        return richardson(lambda s: np.sum(z * mdl.G(*path(s, k))), FIRST_STEP * 10, 2)

    full3, e1 = third(p + q)
    nr3, e2 = third(p)
    full2, e3 = second(p + q, lam)
    nr2, e4 = second(p, lam_hat)
    lhs = full3 + 3 * full2
    rhs = nr3 + 3 * nr2
    zero = np.zeros(N)

    def first(f):
        return richardson(f, FIRST_STEP, 1)

    pq = comm(p, q)
    g1, e5 = first(lambda t: mdl.psi(zero, t * comm(p, pq)))
    g2, e6 = first(lambda t: mdl.psi(zero, t * comm(q, pq)))

    def mixed(t):  # ∂_s ⟨∇_K Ψ(sd, sp), [p, q]⟩ = ∂_s∂_t Ψ(sd, sp + t[p, q])
        return first(lambda s: mdl.psi(s * d, s * p + t * pq))[0]

    psi_dot, e7 = first(mixed)
    gam, e8 = first(lambda t: np.sum(lam_hat * mdl.G(zero, t * pq)))
    koo3 = -0.5 * g1 - g2 - 3 * (psi_dot + gam)
    if rows:
        rhs = rhs + koo3
    scale = abs(mdl.psi(zero, np.zeros((NMO, NMO)))) + 10.0
    spread = e1 + e2 + 3 * (e3 + e4) + 0.5 * e5 + e6 + 3 * (e7 + e8)
    bar = 2 * (
        spread + 2 * rounding(scale, h) + 6 * rounding(scale, FIRST_STEP * 10, 2)
    )
    return abs(lhs - rhs), bar, abs(koo3)


# --------------------------------------------------------------------------
# Eq. qd3: an eigenvalue's third order.


def check_qd3(seed, gap_squared=True, state=1, n=4):
    """Eq. qd3 on H(R) = H0 + H1 R + ½ H2 RR + ⅙ H3 RRR, state P = `state`."""
    rng = np.random.default_rng(seed)

    def symm(t):
        return (t + np.swapaxes(t, 0, 1)) / 2

    H0 = np.diag([0.0, 0.35, 0.8, 1.4]) + symm(rng.normal(size=(n, n))) * 0.05
    H1 = symm(rng.normal(size=(n, n, N)) * 0.3)
    H2 = rng.normal(size=(n, n, N, N)) * 0.3
    H2 = symm(H2 + H2.transpose(0, 1, 3, 2)) / 2
    H3 = rng.normal(size=(n, n, N, N, N)) * 0.3
    H3 = symm(
        sum(
            H3.transpose((0, 1, *(2 + i for i in p)))
            for p in itertools.permutations(range(3))
        )
        / 6
    )

    def H(r):
        return (
            H0
            + H1 @ r
            + np.einsum("pqab,a,b->pq", H2, r, r) / 2
            + np.einsum("pqabc,a,b,c->pq", H3, r, r, r) / 6
        )

    def exact(r):
        return np.linalg.eigvalsh(H(r))[state]

    E, R = np.linalg.eigh(H0)
    h1 = np.einsum("pi,pqa,qj->ija", R, H1, R)  # every pair's h^A_PQ
    h2 = np.einsum("pi,pqab,qj->ijab", R, H2, R)  # h^AB_PQ, eq. hab
    h3 = np.einsum("p,pqabc,q->abc", R[:, state], H3, R[:, state])
    P = state
    others = [Q for Q in range(n) if Q != P]
    gap = {Q: E[P] - E[Q] for Q in others}
    cubic = h3.copy()
    for Q in others:
        cubic += splits(2 * np.einsum("ab,c->abc", h2[P, Q], h1[Q, P]) / gap[Q])
    term = np.zeros((N,) * 3)
    for Q in others:
        for Q2 in others:
            term += np.einsum("a,b,c->abc", h1[P, Q], h1[Q, Q2], h1[Q2, P]) / (
                gap[Q] * gap[Q2]
            )
        term -= np.einsum("a,b,c->abc", h1[P, P], h1[P, Q], h1[Q, P]) / gap[Q] ** 2
    if gap_squared:
        cubic += perms(term)
    return against_directions(rng, cubic, exact, np.abs(E).max() + 1.0)


# --------------------------------------------------------------------------
# Eq. dw3: dynamic weights as parameters under ω = w(E).

M = 4  # CASSCF parameters
NROOTS = 3


def model_weights(rng, beta):
    q = rng.normal(size=(NROOTS, NROOTS))

    def w(E):
        return np.exp(beta * (q @ E)) / NROOTS

    def w1(E):
        return beta * w(E)[:, None] * q

    def w2(E):
        return beta**2 * np.einsum("r,rs,rt->rst", w(E), q, q)

    def w3(E):
        return beta**3 * np.einsum("r,rs,rt,ru->rstu", w(E), q, q, q)

    return w, w1, w2, w3


def check_dw3(seed, beta, third_weights=True):
    """Eq. dw3 with its multiplier response (z^C by Jᵀ, μ^C in closed form) on
    Ẽ(R, x, ω) + z·Σ_r ω_r ∇_x E_r + μ·(ω − w(E)). The miss, the bar, μ^C's
    closed form against the full solve, and the size."""
    rng = np.random.default_rng(seed)
    dv, du = N + M, N + M + NROOTS
    XV = list(range(N, dv))  # x in v = (R, x)
    XU, WU = list(range(N, dv)), list(range(dv, du))  # x and ω in u = (R, x, ω)
    roots = [Poly(rng, dv, 0.4 * r) for r in range(NROOTS)]
    for r, p in enumerate(roots):
        p.c[2][np.ix_(XV, XV)] += (3.0 + 0.5 * r) * np.eye(M)
    w, w1, w2, w3 = model_weights(rng, beta)
    E0 = np.array([p.c[0] for p in roots])
    w0 = w(E0)
    roots[-1].c[1][XV] = (
        -sum(w0[r] * roots[r].c[1][XV] for r in range(NROOTS - 1)) / w0[-1]
    )
    etilde = Poly(rng, du, 0.5)  # in (R, x, ω − w0)

    def solve(r):
        x = np.zeros(M)
        for _ in range(NEWTON):
            v = np.concatenate([r, x])
            E = np.array([p.value(v) for p in roots])
            G = np.array([p.grad(v)[XV] for p in roots]).T
            A = sum(
                wr * p.hess(v)[np.ix_(XV, XV)]
                for wr, p in zip(w(E), roots, strict=True)
            )
            x = x - np.linalg.solve(A + G @ w1(E) @ G.T, G @ w(E))
        v = np.concatenate([r, x])
        return v, w(np.array([p.value(v) for p in roots]))

    def exact(r):
        v, om = solve(r)
        return etilde.value(np.concatenate([v, om - w0]))

    W1, W2, W3 = w1(E0), w2(E0), w3(E0)
    G = np.array([p.c[1][XV] for p in roots]).T  # (M, n)
    A = sum(w0[r] * roots[r].c[2][np.ix_(XV, XV)] for r in range(NROOTS))
    J = A + G @ W1 @ G.T
    eR = np.array([p.c[1][:N] for p in roots])  # partials of E_s, (n, A)
    dRF = (
        sum(w0[r] * roots[r].c[2][np.ix_(XV, list(range(N)))] for r in range(NROOTS))
        + G @ W1 @ eR
    )
    Xc = -np.linalg.solve(J, dRF)  # x^A, the dynamic CP columns
    V = np.vstack([np.eye(N), Xc])
    DE = [np.array([p.jet(V, k) for p in roots]) for k in range(1, 4)]  # D_A E_s ...
    Om = W1 @ DE[0]  # ω^A = ẇ^A
    Uu = np.vstack([np.eye(N), Xc, Om])
    # Multipliers: μ = −(p + a), Jᵀ z = −(Ẽ_x + G W′ᵀ p).
    pvec = etilde.c[1][WU]
    z = -np.linalg.solve(J.T, etilde.c[1][XU] + G @ W1.T @ pvec)
    a = G.T @ z
    bw = pvec + a  # b_r = a_r + p_r = −μ_r
    # Path derivatives of a_r = z·∇_x E_r and of ∇_x E_r.
    Dg = [
        np.array([p.jet(V, k, XV) for p in roots]) for k in range(1, 3)
    ]  # (r, M, ...)
    Da = [
        np.einsum("m,rm...->r...", z, t)
        for t in [Dg[0], Dg[1], np.array([p.jet(V, 3, XV) for p in roots])]
    ]
    # ∇_x a_r = H_r z along the path: D_C (H_r z).
    DHz = np.array(
        [np.einsum("mn...,n->m...", p.c[3][np.ix_(XV, XV)] @ V, z) for p in roots]
    )
    Hz = np.array([p.c[2][np.ix_(XV, XV)] @ z for p in roots])
    # b^C, eq. bx at dynamic weights.
    bx = (
        etilde.jet(Uu, 1, XU)
        + np.einsum("rc,rm->mc", Om, Hz)
        + np.einsum("r,rmc->mc", w0, DHz)
        + np.einsum("r,rst,tc,ms->mc", bw, W2, DE[0], G)
        + np.einsum("r,rs,smc->mc", bw, W1, Dg[0])
    )
    Dp = etilde.jet(Uu, 1, WU)  # D_C p_r, (r, C)
    zC = -np.linalg.solve(J.T, bx + G @ W1.T @ (Dp + Da[0]))
    muC = -(Dp + Da[0] + G.T @ zC)  # closed form
    # The full transposed solve, for μ^C's closed form.
    gy = np.block([[A, G], [-W1 @ G.T, np.eye(NROOTS)]])
    full = -np.linalg.solve(gy.T, np.vstack([bx, Dp + Da[0]]))
    mu_err = np.abs(full[M:] - muC).max() + np.abs(full[:M] - zC).max()
    # Eq. dw3.
    cubic = etilde.jet(Uu, 3)
    cubic = cubic + np.einsum("r,rabc->abc", w0, Da[2])
    cubic = cubic + splits(np.einsum("rc,rab->abc", Om, Da[1]))
    cubic = cubic + np.einsum("r,rs,sabc->abc", bw, W1, DE[2])
    cubic = cubic + splits(np.einsum("r,rst,sab,tc->abc", bw, W2, DE[1], DE[0]))
    if third_weights:
        cubic = cubic + np.einsum("r,rstu,sa,tb,uc->abc", bw, W3, DE[0], DE[0], DE[0])
    DF = np.einsum("r,rmab->mab", w0, Dg[1]) + 2 * sym2(
        np.einsum("ra,rmb->mab", Om, Dg[0])
    )
    Dw = np.einsum("rs,sab->rab", W1, DE[1]) + np.einsum(
        "rst,sa,tb->rab", W2, DE[0], DE[0]
    )
    cubic = cubic + splits(
        np.einsum("mc,mab->abc", zC, DF) - np.einsum("rc,rab->abc", muC, Dw)
    )
    scale = max(np.abs(E0).max(), 1.0) + 1.0
    worst, bar, size = against_directions(rng, cubic, exact, scale)
    return worst, bar, size, mu_err


def sym2(t):
    return (t + np.swapaxes(t, -1, -2)) / 2


# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [3, 5])
def test_cubic_with_the_multiplier_response_matches_the_difference(seed):
    """Eq. cubic with x^A, λ^A by eqs. bx and zcx: each direction within the
    third difference's error; without Σ λ^C·D_AB g a thousand bars off."""
    worst, bar, size, _, _ = check_triangular(seed)
    off, _, _, _, _ = check_triangular(seed, multiplier_term=False)
    print(
        f"cubic: off {worst:.2e}, bar {bar:.2e}, max {size:.2f}; without λ^C {off:.2e}"
    )
    assert worst <= bar
    assert off >= 1e3 * bar


def test_multiplier_response_is_the_multipliers_derivative():
    """Eqs. bx and zcx: λ^A, its x2 block in closed form over the gaps, is
    the derivative of the multipliers solved at displaced coordinates."""
    worst, bar, size = check_multiplier_response(7)
    print(f"λ^A: off {worst:.2e}, bar {bar:.2e}, max |z^c,A| {size:.2f}")
    assert worst <= bar
    assert size >= 1e3 * bar


@pytest.mark.parametrize("seed", [13, 43])
def test_koo_rows_at_third_order(seed):
    """Eq. koo3: Ψ's third derivative and the multiplier term along κ_nr +
    κ_oo are the same along κ_nr alone at λ̂ plus the rows; without the rows
    a thousand bars off."""
    worst, bar, size = check_koo3(seed)
    off, _, _ = check_koo3(seed, rows=False)
    print(f"koo3: off {worst:.2e}, bar {bar:.2e}, rows {size:.2e}; without {off:.2e}")
    assert worst <= bar
    assert off >= 1e3 * bar


def test_qd_eigenvalue_third_order():
    """Eq. qd3 with eq. hab's h^AB_PQ: the eigenvalue's third derivative;
    without the gap-squared sums a thousand bars off."""
    worst, bar, size = check_qd3(17)
    off, _, _ = check_qd3(17, gap_squared=False)
    print(f"qd3: off {worst:.2e}, bar {bar:.2e}, max {size:.2f}; without {off:.2e}")
    assert worst <= bar
    assert off >= 1e3 * bar


@pytest.mark.parametrize(("seed", "beta"), [(19, 0.5), (23, 1.0)])
def test_dynamic_weights_cubic(seed, beta):
    """Eq. dw3 with z^C by Jᵀ and μ^C in closed form: within the difference's
    error; μ^C is the full solve's; without W‴ ten bars off."""
    worst, bar, size, mu_err = check_dw3(seed, beta)
    off, _, _, _ = check_dw3(seed, beta, third_weights=False)
    print(
        f"dw3 β {beta}: off {worst:.2e}, bar {bar:.2e}, max {size:.2f}; "
        f"μ^C {mu_err:.1e}; without W‴ {off:.2e}"
    )
    assert worst <= bar
    assert mu_err <= 1e-10
    assert off >= 10 * bar
