"""A QD state's CASSCF side at dynamic weights (`docs/nevpt2_cubic.md`,
"Dynamic weights"), checked on a small CASSCF against the same
sum in the form its Lagrangian is written in.

The model is a determinant CASSCF of one core, two active and two virtual
orbitals, two electrons a spin, three dynamically weighted roots, its
integrals moving along three coordinates with second and third derivatives,
the CP columns solved with the weights riding, and every multiplier seeded.
Its derivatives are exact: a coordinate is a nilpotent variable, so
D_ABC is one coefficient of a product, and the bar is rounding.

- **The Lagrangian's form**: E_ρ, the constraints and the weights' term along
  C e^{κ_nr + κ_oo}, the orbital rows in the moved orbitals' own frame, z_r
  held and every row, the pairs' too, at the moving weights ω.
- **The body's**: `qd_dynamic::casscf`'s parts along e^{κ_nr} in the global
  form, the κ_oo rows by eqs. koo3 and wsh, the multiplier term and the
  cross terms at the one λ̃^C, D_B g_r from the own-frame rows.

Without the cross terms, the frame and chart rows, or W″ and W‴, they differ.

numpy is in the `numeric` dependency group; CI's `test` job syncs it. By
hand: `uv run --group numeric pytest
tests/pytest/test_nevpt2_cubic_dynamic_formula.py -rs`.
"""

from __future__ import annotations

import itertools
import math

import pytest

# before ANY third-party import: numpy is in the `numeric` group, not `dev`
np = pytest.importorskip("numpy", reason="needs the `numeric` dependency group")

CORE, ACTIVE, VIRTUAL, ROOTS = 1, 2, 2, 3
M = CORE + ACTIVE + VIRTUAL
BETA = 3.0
# The nilpotent variables: the three coordinates, then a multiplier's ε.
VARIABLES, EPSILON = 4, 8
ABC = 7
SPLITS = [(3, 2), (5, 1), (6, 0)]  # the masks of (AB|C), and C
ROOT_PAIRS = list(itertools.combinations(range(ROOTS), 2))


def space(p):
    return 0 if p < CORE else 1 if p < CORE + ACTIVE else 2


PAIRS = [(p, q) for q in range(M) for p in range(q + 1, M) if space(p) != space(q)]
COUNT = len(PAIRS)
SIZE = COUNT + ROOTS + len(ROOT_PAIRS)  # (Z, a ξ_r along the one CI vector left, Θ)


class Jet:
    """A polynomial in the nilpotent variables, a coefficient a mask."""

    def __init__(self, c):
        self.c = c

    def __getitem__(self, mask):
        return self.c.get(mask, 0.0)

    def __add__(self, other):
        c = dict(self.c)
        for k, v in (other if isinstance(other, Jet) else Jet({0: other})).c.items():
            c[k] = c[k] + v if k in c else v
        return Jet(c)

    def __sub__(self, other):
        return self + other * -1.0

    def __mul__(self, other):
        if isinstance(other, Jet):
            return self.times(other, lambda x, y: x * y)
        return Jet({k: v * other for k, v in self.c.items()})

    def __matmul__(self, other):
        return self.times(other, lambda x, y: x @ y)

    def times(self, other, f):
        c = {}
        for s, x in self.c.items():
            for t, y in other.c.items():
                if s & t == 0:
                    v = f(x, y)
                    c[s | t] = c[s | t] + v if s | t in c else v
        return Jet(c)

    def map(self, f):
        return Jet({k: f(v) for k, v in self.c.items()})

    def moved(self):
        return Jet({k: v for k, v in self.c.items() if k})


def compose(derivatives, x):
    """f(x) from f's derivatives at x's value."""
    out, power, dx = Jet({0: derivatives[0]}), Jet({0: 1.0}), x.moved()
    for k in range(1, VARIABLES + 1):
        power = power * dx
        out = out + power * (derivatives[k] / math.factorial(k))
    return out


def weights(energies):
    """w(E), the tree's sech² of β (E_r − E_0), normalized."""
    raw = []
    for e in energies:
        x = e - energies[0]
        t = np.polynomial.Polynomial([0.0, 1.0])
        f = [1 - t**2]
        for _ in range(VARIABLES):
            f.append(f[-1].deriv() * (1 - t**2) * BETA)
        raw.append(compose([p(math.tanh(BETA * x[0])) for p in f], x))
    s = raw[0] + raw[1] + raw[2]
    inverse = [
        (-1) ** k * math.factorial(k) / s[0] ** (k + 1) for k in range(VARIABLES + 1)
    ]
    return [x * compose(inverse, s) for x in raw]


def excitations():
    """E_pq over the determinants of two electrons a spin."""
    strings = list(itertools.combinations(range(M), 2))
    at = {s: i for i, s in enumerate(strings)}
    one = np.zeros((M, M, len(strings), len(strings)))
    for p, q, s in itertools.product(range(M), range(M), strings):
        if q in s:
            to = [p if x == q else x for x in s]
            if to[0] != to[1]:
                sign = 1.0 if to[0] < to[1] else -1.0
                one[p, q, at[tuple(sorted(to))], at[s]] += sign
    eye = np.eye(len(strings))
    e = np.array([[np.kron(x, eye) + np.kron(eye, x) for x in row] for row in one])
    inside = [
        i
        for i, (a, b) in enumerate(itertools.product(strings, strings))
        if all(0 in s and max(s) < CORE + ACTIVE for s in (a, b))
    ]
    return e, inside


E_PQ, ACTIVE_SPACE = excitations()


def operator(k):
    return np.einsum("pq,pqab->ab", k, E_PQ)


def hamiltonian(h, b):
    """H at h and (pq|rs) = Σ_Q B_pq B_rs, the signs folded in b's pair."""
    left, right = b
    out = operator(h)
    for x, y in zip(left, right, strict=True):
        out = out + 0.5 * (operator(x) @ operator(y) - operator(x @ y))
    return out


def comm(a, b):
    return a @ b - b @ a


def unpack(x):
    k = np.zeros((M, M))
    for v, (p, q) in zip(x, PAIRS, strict=False):
        k[p, q], k[q, p] = v, -v
    return k


def pack(k):
    return np.array([k[p, q] for p, q in PAIRS])


def generator(x):
    """The roots' generator over the four CI vectors, the left one last."""
    g = np.zeros((ROOTS + 1, ROOTS + 1))
    for r in range(ROOTS):
        g[ROOTS, r], g[r, ROOTS] = x[COUNT + r], -x[COUNT + r]
    for t, (r, s) in zip(x[COUNT + ROOTS :], ROOT_PAIRS, strict=True):
        g[s, r], g[r, s] = t, -t
    return g


class Model:
    """One seed's CASSCF, its CP columns and its multipliers."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)

        def integrals(scale):
            h = rng.normal(size=(M, M)) * scale
            b = rng.normal(size=(6, M, M)) * 0.4 * math.sqrt(scale)
            b = b + b.transpose(0, 2, 1)
            sign = np.sign(rng.normal(size=6)) if scale < 0.15 else np.ones(6)
            return h + h.T, (b * sign[:, None, None], b)

        h, b = integrals(0.15)
        h = h + np.diag([-4.0, -0.5, -0.3, 1.5, 2.0])
        inside = np.ix_(ACTIVE_SPACE, ACTIVE_SPACE)
        self.e, v = np.linalg.eigh(hamiltonian(h, b)[inside])
        self.e = self.e[:ROOTS]
        self.c = np.zeros((E_PQ.shape[2], ROOTS + 1))
        self.c[ACTIVE_SPACE] = v
        self.w = np.array([w[0] for w in weights([Jet({0: e}) for e in self.e])])

        # h's off-block entries, which no root reads, make Σ w_r G_r zero.
        def slope(at, k, r):
            return 2 * self.c[:, r] @ at @ operator(k) @ self.c[:, r]

        def total(at, k):
            return sum(self.w[r] * slope(at, k, r) for r in range(ROOTS))

        turns = [unpack(x) for x in np.eye(COUNT)]
        jacobian = [[total(operator(abs(d)), k) for d in turns] for k in turns]
        start = hamiltonian(h, b)
        fix = np.linalg.solve(jacobian, [-total(start, k) for k in turns])
        h = h + sum(x * abs(d) for x, d in zip(fix, turns, strict=True))
        self.h = Jet({0: hamiltonian(h, b)})
        for mask in range(1, ABC + 1):
            order = bin(mask).count("1")
            self.h = self.h + Jet(
                {mask: hamiltonian(*integrals(0.12 if order == 1 else 0.05))}
            )
        point = Jet({0: self.h[0]})
        unit = np.eye(SIZE)
        self.g = np.array(
            [
                [self.along(e, Jet({}), Jet({}), x, point)[0] for x in unit]
                for e in np.eye(ROOTS)
            ]
        )
        assert abs(self.w @ self.g).max() < 1e-12, "the model's CASSCF is converged"

        def one_hot(s):
            return [Jet({0: e, 1: float(r == s)}) for r, e in enumerate(self.e)]

        self.w1 = np.array(
            [[w[1] for w in weights(one_hot(s))] for s in range(ROOTS)]
        ).T
        # The CP columns, the weights riding, at a seeded κ_oo.
        still = np.zeros((M, M))
        a = np.array([self.residual(point, x, still) for x in unit]).T
        self.x, self.oo = [], []
        for c in range(3):
            q = np.zeros((M, M))
            q[M - 1, M - 2] = 0.3 * rng.normal()
            q -= q.T
            rhs = self.residual(self.only(c), np.zeros(SIZE), q)
            self.oo.append(q)
            self.x.append(np.linalg.solve(a, -rhs))
        self.nr = [unpack(x) for x in self.x]
        self.z = 0.3 * rng.normal(size=SIZE)
        self.lam = 0.3 * rng.normal(size=(3, SIZE))
        self.rho = rng.normal(size=ROOTS)
        self.b = 0.3 * rng.normal(size=ROOTS)
        self.mu = 0.2 * rng.normal(size=(3, ROOTS))
        self.rate = np.array([self.w1 @ self.first(c) for c in range(3)]).T

    def only(self, c):
        """The Hamiltonian along coordinate c alone, on the first variable."""
        return Jet({0: self.h[0], 1: self.h[1 << c]})

    def states(self, turns, g):
        """e^{κ₁} e^{κ₂} … e^{𝒦} c over the CI vectors."""
        u, power = Jet({0: np.eye(ROOTS + 1)}), Jet({0: np.eye(ROOTS + 1)})
        for k in range(1, VARIABLES + 1):
            power = power @ g
            u = u + power * (1 / math.factorial(k))
        u = Jet({0: self.c}) @ u
        for turn in reversed(turns):
            turn, power = turn.map(operator), u
            for k in range(1, VARIABLES + 1):
                power = turn @ power
                u = u + power * (1 / math.factorial(k))
        return u

    def matrix(self, turns, g, h=None):
        u = self.states(turns, g)
        return u.map(np.transpose) @ (h or self.h) @ u

    def energies(self, turns, g, h=None):
        m = self.matrix(turns, g, h)
        return [m.map(lambda x, r=r: x[r, r]) for r in range(ROOTS)]

    def first(self, c):
        """D_C E."""
        turn, g = Jet({1: self.nr[c]}), Jet({1: generator(self.x[c])})
        return np.array([e[1] for e in self.energies([turn], g, self.only(c))])

    def along(self, omega, turn, g, lam, h=None):
        """The global form: d/dε E_ω(e^{x + ε λ})."""
        turn = turn + Jet({EPSILON: unpack(lam)})
        energies = self.energies([turn], g + Jet({EPSILON: generator(lam)}), h)
        return slope(dot(omega, energies))

    def own(self, omega, turns, g, lam, h=None):
        """The Lagrangian's form: Z in the moved orbitals' frame, z_r held,
        every row at the weights ``omega``."""
        omega = [o if isinstance(o, Jet) else Jet({0: o}) for o in omega]
        out = slope(
            dot(omega, self.energies([*turns, Jet({EPSILON: unpack(lam)})], g, h))
        )
        u, still = self.states(turns, g), self.states(turns, Jet({}))
        hu = (h or self.h) @ u
        m, x = u.map(np.transpose) @ hu, still.map(np.transpose) @ hu
        overlap = still.map(np.transpose) @ u
        for r in range(ROOTS):

            def at(t, i, j):
                return t.map(lambda v: v[i, j])

            row = at(x, ROOTS, r) - at(m, r, r) * at(overlap, ROOTS, r)
            out = out + omega[r] * row * (2 * lam[COUNT + r])
        for t, (r, s) in zip(lam[COUNT + ROOTS :], ROOT_PAIRS, strict=True):
            weight = (omega[r] - omega[s]) * (2 * t)
            out = out + weight * m.map(lambda v, r=r, s=s: v[s, r])
        return out

    def residual(self, h, x, oo):
        turn, g = Jet({1: unpack(x) + oo}), Jet({1: generator(x)})
        omega = weights(self.energies([turn], g, h))
        return np.array([self.own(omega, [turn], g, y, h)[1] for y in np.eye(SIZE)])

    def path(self, whole):
        turn = Jet({1 << c: self.nr[c] + whole * self.oo[c] for c in range(3)})
        return turn, Jet({1 << c: generator(self.x[c]) for c in range(3)})

    def lagrangians(self):
        """The CASSCF side as the Lagrangian writes it, along the whole path."""
        turn, g = self.path(1.0)
        energies = self.energies([turn], g)
        w = weights(energies)
        omega = [Jet({k: x[k] for k in (0, 1, 2, 4)}) for x in w]
        moved = [o - x for o, x in zip(omega, w, strict=True)]
        out = (dot(self.rho, energies) + self.own(omega, [turn], g, self.z))[ABC]
        out -= dot(self.b, moved)[ABC]
        for ab, c in SPLITS:
            out += (
                self.own(omega, [turn], g, self.lam[c])[ab] + dot(self.mu[c], moved)[ab]
            )
        return out

    def frame(self, k):
        """`cas_parts::frame_multipliers` at κ = k."""
        x = comm(k, unpack(self.z))
        act = slice(CORE, CORE + ACTIVE)
        y = self.c.T @ np.einsum("tu,tuab->ab", x[act, act], E_PQ[act, act]) @ self.c
        ci = [y[ROOTS, r] for r in range(ROOTS)]
        return np.concatenate([pack(x), ci, [y[s, r] for r, s in ROOT_PAIRS]])

    def chart(self, x):
        """`cas_parts::chart_multipliers` at the CP column x."""
        th, tc = (generator(v)[:ROOTS, :ROOTS] for v in (self.z, x))
        xi, z, w = x[COUNT : COUNT + ROOTS], self.z[COUNT : COUNT + ROOTS], self.w
        ci = 0.5 * (th.T @ xi - tc.T @ z)
        bracket = comm(tc, th)
        pairs = [
            0.5 * (w[r] + w[s]) / (w[r] - w[s]) * (xi[s] * z[r] + xi[r] * z[s])
            + 0.5 * bracket[s, r]
            for r, s in ROOT_PAIRS
        ]
        return np.concatenate([np.zeros(COUNT), ci, pairs])

    def tangent(self, y, c=None):
        """⟨∇_K Ψ, y⟩ at the point, or its derivative along x^c, in the own
        frame, Ψ the side less the λ^C terms at μ held."""
        h = Jet({0: self.h[0]}) if c is None else self.only(c)
        none = c is None
        turn = Jet({}) if none else Jet({1: self.nr[c] + self.oo[c]})
        g = Jet({}) if none else Jet({1: generator(self.x[c])})
        turns = [turn, Jet({4: y})]
        rate = np.zeros(ROOTS) if none else self.rate[:, c]
        omega = [Jet({0: w, 1: d}) for w, d in zip(self.w, rate, strict=True)]
        energies = self.energies(turns, g, h)
        out = dot(self.rho, energies) + self.own(omega, turns, g, self.z, h)
        return (out + dot(self.b, weights(energies)))[4 if none else 5]

    def koo_rows(self):
        """Eq. koo3's rows with eq. wsh's W^A."""
        still, point = Jet({}), Jet({0: self.h[0]})

        def w(a, y):
            turns = [Jet({4: y})]
            energies = self.energies(turns, still, point)
            operator_rows = self.own(self.w, turns, still, self.lam[a], point)[4]
            operator_rows -= dot(self.mu[a], weights(energies))[4]
            turned = comm(self.oo[a] + 0.5 * self.nr[a], y)
            return self.tangent(y, a) - self.tangent(turned) + operator_rows

        out = 0.0
        for a, b, c in itertools.permutations(range(3)):
            q = comm(self.nr[b], self.oo[c])
            out -= self.tangent(comm(self.nr[a], q)) / 12
            out -= self.tangent(comm(self.oo[a], q)) / 6
            out -= 0.5 * w(a, q)
        return out

    def cross_terms(self, turned):
        """The cross terms, D_B g_r's own-frame rows turned by [M_B, G_r]."""
        turn, g = self.path(1.0)
        out = 0.0
        for a, b, c in itertools.permutations(range(3)):
            for r, e in enumerate(np.eye(ROOTS)):
                lam = turned[c].copy()
                lam[COUNT + ROOTS :] = 0.0
                rows = self.own(e, [turn], g, lam)[1 << b]
                rows += (
                    pack(comm(self.oo[b] + 0.5 * self.nr[b], unpack(self.g[r])))
                    @ lam[:COUNT]
                )
                out += self.rate[r, a] * rows
        return out

    def body(self, cross=True, frame=True, third=True):
        """The CASSCF side as `qd_dynamic::casscf` sums it."""
        turn, g = self.path(0.0)
        energies = self.energies([turn], g)
        w = weights(energies)
        turned = self.lam.copy()
        if frame:
            for c in range(3):
                turned[c] += self.frame(self.oo[c] + 0.5 * self.nr[c]) + self.chart(
                    self.x[c]
                )
        out = dot(self.rho + self.w1.T @ self.b, energies)[ABC]
        out += self.along(self.w, turn, g, self.z)[ABC]
        roots = [self.along(e, turn, g, self.z) for e in np.eye(ROOTS)]
        for ab, c in SPLITS:
            out += self.along(self.w, turn, g, turned[c])[ab]
            out += sum(self.rate[r, c] * roots[r][ab] for r in range(ROOTS))
            out -= dot(self.mu[c], w)[ab]
        # W″ and W‴: b·w(E)'s third derivative less its W′ D_ABC E.
        if third:
            out += dot(self.b, w)[ABC] - dot(self.w1.T @ self.b, energies)[ABC]
        out += self.cross_terms(turned) if cross else 0.0
        return out + self.koo_rows()


def slope(t):
    return Jet({k ^ EPSILON: v for k, v in t.c.items() if k & EPSILON})


def dot(a, b):
    out = b[0] * a[0]
    for x, y in zip(a[1:], b[1:], strict=True):
        out = out + y * x
    return out


@pytest.mark.parametrize("seed", [2, 3, 5])
def test_the_body_is_the_lagrangians_side(seed):
    model = Model(seed)
    exact = model.lagrangians()
    bar = 1e-11 * max(1.0, abs(exact))
    assert abs(model.body() - exact) <= bar
    assert abs(model.body(cross=False) - exact) > 1e3 * bar
    assert abs(model.body(frame=False) - exact) > 1e3 * bar
    assert abs(model.body(third=False) - exact) > 1e3 * bar
