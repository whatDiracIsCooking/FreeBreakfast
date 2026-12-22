"""The dense check of `docs/ccsd_hessian.md`: every equation of that page
evaluated literally in NumPy over PySCF's integrals and the SCF's own fit,
and its Hessian held to a Richardson central difference of the dense
analytic gradient of `ccsd_gradient_dense.py`. It writes
`ccsd_hessian_terms.json`.

The page's quantities, in its notation ("The equations"):

- the gradient's state (`docs/ccsd_gradient.md`): t, λ, D, Γ3, z and the
  frozen-active block, D_rel, Γ3_rel and W, each by
  `ccsd_gradient_dense.py`'s functions, the amplitudes and λ converged to
  an update of 1e-12;
- for each coordinate x: U^x and its blocks, F̃^x, the half-gauge B̃^x
  and the r-gauge r^x and β^x, by `mp2_hessian_dense.First` (the DF-RHF
  Hessian's CPHF, unchanged);
- ξ^x, Ω's tangent in its integrals at fixed t; t^x from `A t^x = −ξ^x`;
  the tangent in t of the unrelaxed densities, 𝒟^(x) = (D^(x), Γ3^(x));
  `L_tt t^x`; Γ3_rel[β^x], the relaxed density phase at β^x in B's slot;
- the Hessian's three parts as the steps split them, the r-gauge, and
  the same sum in the half gauge, `compact`, the independent check of the
  split's bookkeeping; the response part again from the stacks the steps
  trace, `response_by_stacks`.

Ω and L = E + λ·Ω are `ccsd_gradient_dense.residual_tape`'s, the
gradient's page's term by term. Each tangent is taken from it exactly: Ω
and L are polynomials in t and in the integrals, so a complex step,
`Im f(a + i ε b) / ε` at ε = 1e-20, is their directional derivative to
rounding, and the tape's reverse mode at complex t gives `L_tt t^x` and
𝒟^(x) in one sweep. The tape's `embed` is made complex-safe and
`ccsd_gradient_dense`'s einsums free to form intermediates past their
operands' size (numpy's default path refuses them and takes the ladder
naively, 50 times slower); neither changes a value past rounding.

`gradient`, `Point` and `analytic` are for the next issue's generator
(#4901): `gradient` takes an atom list, a frozen count and a starting
density.

The cases: `ccsd_gradient_dense.py`'s skew water in cc-pVDZ /
cc-pVDZ-JKFIT, every electron and the oxygen 1s frozen. The SCF is
converged to `conv_tol` 1e-12 Eh and `conv_tol_grad` 1e-11; the
amplitudes, Λ and the first-order amplitudes to an update of 1e-12; the
Z-vector and the CPHF are dense solves.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        steps/tests/data/ccsd_hessian_dense.py

`--time` times one dense gradient and one analytic Hessian and prints the
run's estimate.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "tools" / "emit"))

import ccsd_gradient_dense as cg  # noqa: E402
import mp2_hessian_dense as mh  # noqa: E402
import numpy as np  # noqa: E402
import pyscf  # noqa: E402

OUT = HERE / "ccsd_hessian_terms.json"
ATOMS = cg.ATOMS
CASES = cg.CASES
STEPS = (1e-3, 2e-3)  # bohr
TOLERANCE = 1e-12  # the amplitudes', Λ's and the first-order amplitudes' update
EPS = 1e-20  # the complex step
AMPLITUDE_STEP = 1e-5  # the first-order amplitudes' central difference
RESIDUAL = 1e-6  # the norm of each solve's residual in the coefficients' run
MAX_CYCLE = 200
# The acceptance bars (the page's "The bars").
HESSIAN_BAR = 1e-7  # hartree/bohr^2
ASYMMETRY_BAR = 1e-10  # of max |H|
SUM_RULE_BAR = 1e-8
AMPLITUDE_BAR = 1e-7
COMPACT_BAR = 1e-9  # the split against the half gauge: the parts' rounding
ROUNDING_BAR = 1e-10  # the complex step against the tape, the stacks' rewrite

cg.LAMBDA_TOL = TOLERANCE


class _Numpy:
    """numpy, its `einsum` free to form intermediates of any size."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def einsum(spec, *ops, optimize=False):
        return np.einsum(spec, *ops, optimize=("greedy", 2**40) if optimize else False)


def _embed(self, x, shape, idx):
    v = np.zeros(shape, dtype=x.v.dtype)
    v[idx] = x.v
    out = cg.Var(v)
    self.ops.append(("embed", x, idx, out))
    return out


cg.np = _Numpy()
cg.Tape.embed = _embed


def dot(a, b) -> float:
    return float(np.sum(a * b))


# ---------------------------------------------------------------------------
# Jacobi with DIIS


def jacobi(step, x, tol: float = TOLERANCE):
    """x ← x + step(x), DIIS over the last eight, until the step's largest
    element is under `tol`: x and the iterations."""
    hist = []
    for it in range(MAX_CYCLE):
        dx = step(x)
        if abs(dx).max() < tol:
            return x + dx, it + 1
        hist = (hist + [(x + dx, dx)])[-8:]
        m = len(hist)
        a = -np.ones((m + 1, m + 1))
        a[m, m] = 0.0
        for i in range(m):
            for j in range(m):
                a[i, j] = hist[i][1] @ hist[j][1]
        rhs = np.zeros(m + 1)
        rhs[m] = -1.0
        cf = np.linalg.solve(a, rhs)[:m]
        x = sum(c * h[0] for c, h in zip(cf, hist, strict=True))
    raise RuntimeError("Jacobi did not converge")


# ---------------------------------------------------------------------------
# The converged point


class Point:
    """The gradient's state at the SCF `mf`, and the RHF response's."""

    def __init__(self, mf, frozen: int):
        sy = cg.System(mf, frozen)
        self.sy = sy
        self.st = mh.State(mf, frozen, ints=sy.ints)
        na, nv = sy.nocc - frozen, sy.n - sy.nocc
        self.shape1, self.shape2 = (na, nv), (na, na, nv, nv)
        e = sy.e[frozen:]
        eia = e[:na, None] - e[None, na:]
        self.denom = np.concatenate(
            [eia.ravel(), (eia[:, None, :, None] + eia[None, :, None, :]).ravel()]
        )
        zero = np.zeros(self.denom.size)
        self.t, self.amplitude_iterations = jacobi(
            lambda t: self.pack(*self.omega(sy.h, sy.b, t)) / self.denom, zero
        )
        self.t1, self.t2 = self.unpack(self.t)
        self.l1, self.l2, self.lambda_iterations = cg.solve_lambda(sy, self.t1, self.t2)
        self.relax()

    def pack(self, a1, a2):
        return np.concatenate([a1.ravel(), a2.ravel()])

    def unpack(self, x):
        n1 = int(np.prod(self.shape1))
        return x[:n1].reshape(self.shape1), x[n1:].reshape(self.shape2)

    def omega(self, h, b, t):
        """Ω at the integrals (h, B) and the amplitudes t, packed."""
        _, v = cg.residual_tape(self.sy, h, b, *self.unpack(t))
        return v["r1"].v, v["r2"].v

    def relax(self, dz_shift=None):
        """D, Γ3 at (t, λ); the Z-vector; D_rel, Γ3_rel and W. With
        `dz_shift` (a z off the solution) the relaxed set at z + dz_shift,
        by `ccsd_gradient_dense.response`'s formulas."""
        sy = self.sy
        q = cg.equations(sy, self.t1, self.t2, self.l1, self.l2)
        self.d, self.g3 = q["d"], q["g3"]
        rs = cg.response(sy, self.d, self.g3)
        if dz_shift is not None:
            e = sy.e
            occ = np.zeros(sy.n)
            occ[sy.occ] = 1.0
            dz = rs["dz"] + dz_shift
            gz = cg.g_of(sy, dz)
            ft = rs["ft"]
            rs["dz"] = dz
            rs["drel"] = self.d + dz
            rs["g3rel"] = self.g3 + cg.separable(sy, dz)
            rs["w"] = (
                0.5 * (ft + ft.T)
                + 0.5 * (e[:, None] + e[None, :]) * dz
                + (occ[:, None] + occ[None, :]) * gz
            )
        self.rs = rs
        self.drel, self.g3rel, self.w, self.dz = (
            rs["drel"],
            rs["g3rel"],
            rs["w"],
            rs["dz"],
        )

    def energy(self) -> float:
        sy = self.sy
        _, v = cg.residual_tape(sy, sy.h, sy.b, self.t1, self.t2)
        return float(v["eref"].v + v["ecorr"].v + sy.enuc)

    def gamma3_at(self, x):
        """Γ3_rel[X]: the relaxed density phase at X in B's slot."""
        sy = self.sy
        tp, v = cg.residual_tape(sy, sy.h, x, self.t1, self.t2, self.l1, self.l2)
        (gb,) = tp.grad(v["L"], [v["B"]])
        shim = types.SimpleNamespace(b=x, n=sy.n, occ=sy.occ, nocc=sy.nocc)
        return 0.5 * (gb + gb.transpose(0, 2, 1)) + cg.separable(shim, self.dz)

    def sigma(self, v):
        """A v, the Jacobian of Ω in t, by the complex step."""
        sy = self.sy
        r1, r2 = self.omega(sy.h, sy.b, self.t + 1j * EPS * v)
        return self.pack(r1.imag, r2.imag) / EPS

    def xi(self, hx, bx):
        """ξ^x, Ω's tangent in its integrals at fixed t."""
        sy = self.sy
        r1, r2 = self.omega(sy.h + 1j * EPS * hx, sy.b + 1j * EPS * bx, self.t)
        return self.pack(r1.imag, r2.imag) / EPS

    def tangents(self, tx):
        """`L_tt t^x` (packed), D^(x) and Γ3^(x) at fixed λ: the reverse
        mode at t + i ε t^x."""
        sy = self.sy
        t1, t2 = self.unpack(self.t + 1j * EPS * tx)
        tp, v = cg.residual_tape(sy, sy.h, sy.b, t1, t2, self.l1, self.l2)
        g1, g2, gh, gb = (
            g.imag / EPS for g in tp.grad(v["L"], [v["T1"], v["T2"], v["H"], v["B"]])
        )
        g2 = 0.5 * (g2 + g2.transpose(1, 0, 3, 2))
        return (
            self.pack(g1, g2),
            0.5 * (gh + gh.T),
            0.5 * (gb + gb.transpose(0, 2, 1)),
        )

    def checks(self) -> dict:
        """The complex step against the tape's own reverse mode and the
        page's densities: Γ3_rel[B] is Γ3_rel, the tape's D and Γ3 at t are
        `equations`', `⟨a, A b⟩` against the reverse mode's `Aᵀ a`."""
        sy = self.sy
        rng = np.random.default_rng(3)
        a = rng.standard_normal(self.t.size)
        b = rng.standard_normal(self.t.size)
        a1, a2 = self.unpack(a)
        a2 = 0.5 * (a2 + a2.transpose(1, 0, 3, 2))
        b1, b2 = self.unpack(b)
        b = self.pack(b1, 0.5 * (b2 + b2.transpose(1, 0, 3, 2)))
        tp, v = cg.residual_tape(sy, sy.h, sy.b, self.t1, self.t2, a1, a2)
        ga1, ga2 = tp.grad(v["L"], [v["T1"], v["T2"]])
        ga2 = 0.5 * (ga2 + ga2.transpose(1, 0, 3, 2))
        # ∂(E + a·Ω)/∂t less ∂E/∂t is Aᵀ a.
        tp0, v0 = cg.residual_tape(sy, sy.h, sy.b, self.t1, self.t2)
        ge1, ge2 = tp0.grad(v0["L"], [v0["T1"], v0["T2"]])
        ge2 = 0.5 * (ge2 + ge2.transpose(1, 0, 3, 2))
        at_a = self.pack(ga1 - ge1, ga2 - ge2)
        sig = self.sigma(b)
        scale = abs(at_a @ b)
        return {
            "gamma3_of_b": float(abs(self.gamma3_at(sy.b) - self.g3rel).max()),
            "sigma_against_reverse": float(
                abs(self.pack(a1, a2) @ sig - at_a @ b) / scale
            ),
        }


# ---------------------------------------------------------------------------
# One coordinate's first order


class First:
    """Coordinate x's first-order quantities beyond `mp2_hessian_dense.First`'s:
    h̃^x, ξ^x, t^x, `L_tt t^x`, 𝒟^(x), Γ3_rel[β^x], the store S^(x) and the
    stacks the response part traces."""

    def __init__(self, pt: Point, fx, tx_residual=None):
        sy = pt.sy
        self.rhf = fx
        u = fx.u
        self.ht = fx.h + u.T @ sy.h + sy.h @ u
        self.xi = pt.xi(self.ht, fx.bt)

        def step(tx):
            return (pt.sigma(tx) + self.xi) / pt.denom

        self.t, self.iterations = jacobi(step, -self.xi / pt.denom)
        if tx_residual is not None:  # a solve stopped at A t^x + ξ^x = r
            self.t = self.t + tx_residual
        self.residual = float(np.linalg.norm(pt.sigma(self.t) + self.xi))
        self.ltt, self.dh, self.dg = pt.tangents(self.t)
        self.gb = pt.gamma3_at(fx.beta)  # Γ3_rel[β^x]
        self.store = self.dg + 0.5 * self.gb  # S^(x)
        # The stacks: Y^(x) = h D^(x) + Σ_Q B_Q S^(x)_Qᵀ; the rotated stack
        # K^x = Σ_Q B_Q U^x Γ3_rel,Q; Z^x = Σ_Q K T^[x]_Q Γ3_rel,Q.
        b = sy.b
        self.y = sy.h @ self.dh + np.einsum("Qrq,Qpq->rp", b, self.store)
        self.k = np.einsum("Qsr,rp,Qpq->sq", b, u, pt.g3rel, optimize=True)
        self.z = np.einsum("Qrq,Qpq->rp", fx.kt, pt.g3rel)


def element(pt: Point, x: First, y: First, h2, s2, t2, m2, vnn2) -> dict:
    """The page's parts of one element (x, y) in the r-gauge, the response
    part again from the stacks, and the compact sum in the half gauge."""
    sy, st = pt.sy, pt.st
    fx, fy = x.rhf, y.rhf
    b = sy.b
    c = sy.c
    h2mo, s2mo = c.T @ h2 @ c, c.T @ s2 @ c
    kt2 = st.fitted(st.mo3(t2))
    mxy = st.K @ m2 @ st.K.T
    gbt = np.einsum("Qpq,Rpq->QR", pt.g3rel, b)
    explicit = (
        dot(pt.drel, h2mo)
        - dot(pt.w, s2mo)
        + vnn2
        + dot(pt.g3rel, kt2)
        - 0.5 * dot(mxy, gbt)
    )

    def k_amp(p: First, q: First):
        """K^a_pq, the store's row against the derivative integrals."""
        sb = np.einsum("Qpq,Rpq->QR", 0.5 * p.dg + 0.5 * p.gb, b)
        return dot(p.dh, q.rhf.h) + dot(p.store, q.rhf.kt) - dot(q.rhf.mx, sb)

    quadratic = float(x.t @ y.ltt)
    amplitudes = k_amp(x, y) + k_amp(y, x)

    def k_rot(p: First, q: First):
        """K^r_pq, the store's row against U^q's rotations."""
        uq = q.rhf.u
        rho = np.einsum("rp,Qrq->Qpq", uq, b) + np.einsum("Qpr,rq->Qpq", b, uq)
        return dot(p.dh, uq.T @ sy.h + sy.h @ uq) + dot(p.store, rho)

    one = np.eye(sy.n)
    response = (
        dot(pt.drel, mh.rotate2(st, fx, fy, fx.h, fy.h, sy.h))
        - dot(pt.w, mh.rotate2(st, fx, fy, fx.s, fy.s, one))
        + dot(pt.g3rel, mh.rotate3(fx, fy, fx.kt, fy.kt, b))
        + k_rot(x, y)
        + k_rot(y, x)
    )
    ux, uy = fx.u, fy.u
    d, w = pt.drel, pt.w
    stacks = 2.0 * (
        dot(ux, fy.h @ d)
        + dot(uy, fx.h @ d)
        + dot(ux, sy.h @ uy @ d)
        - dot(ux, fy.s @ w)
        - dot(uy, fx.s @ w)
        - dot(ux, uy @ w)
        + dot(ux, y.z)
        + dot(uy, x.z)
        + dot(uy, x.k)
        + dot(uy, x.y)
        + dot(ux, y.y)
    )
    # The half gauge: D_rel·h̃^xy − W·S̃^xy + Γ3_rel·B̃^xy + Γ3_rel[B̃^x]·B̃^y
    # + 𝒟^(x)·I^y + 𝒟^(y)·I^x + t^x·L_tt·t^y + V_nn^xy.
    bxy = mh.second_b(st, fx, fy, t2, m2) + mh.rotate3(fx, fy, fx.bx, fy.bx, b)
    hxy = h2mo + mh.rotate2(st, fx, fy, fx.h, fy.h, sy.h)
    sxy = s2mo + mh.rotate2(st, fx, fy, fx.s, fy.s, one)
    compact = (
        dot(d, hxy)
        - dot(w, sxy)
        + vnn2
        + dot(pt.g3rel, bxy)
        + dot(pt.gamma3_at(fx.bt), fy.bt)
        + dot(x.dh, y.ht)
        + dot(x.dg, fy.bt)
        + dot(y.dh, x.ht)
        + dot(y.dg, fx.bt)
        + quadratic
    )
    return {
        "explicit": explicit,
        "amplitudes": amplitudes,
        "quadratic": quadratic,
        "response": response,
        "stacks": stacks,
        "compact": compact,
    }


PARTS = ("explicit", "amplitudes", "quadratic", "response")


def analytic(pt: Point, cphf_residual=None, tx_residual=None, seed: int = 7) -> dict:
    """The Hessian's parts, n × n, and the first-order quantities. With
    `cphf_residual` (`tx_residual`), each CPHF column (each t^x) is given a
    random residual of that norm."""
    st = pt.st
    ints = st.ints
    n = 3 * ints.natm
    rng = np.random.default_rng(seed)
    ints.load_second()
    firsts = []
    for xx in range(n):
        r = None
        if cphf_residual is not None:
            r = rng.standard_normal((st.nmo - st.nocc, st.nocc))
            r = cphf_residual * r / np.linalg.norm(r)
        dt = None
        if tx_residual is not None:
            v = rng.standard_normal(pt.t.size)
            v1, v2 = pt.unpack(v)
            v = pt.pack(v1, 0.5 * (v2 + v2.transpose(1, 0, 3, 2)))
            dt = tx_residual * v / np.linalg.norm(pt.sigma(v))
        firsts.append(First(pt, mh.First(st, ints.first(xx), r), tx_residual=dt))
    keys = (*PARTS, "stacks", "compact")
    out = {k: np.zeros((n, n)) for k in keys}
    for ia in range(ints.natm):
        for ib in range(ints.natm):
            h2, s2, t2, m2 = ints.second(ia, ib)
            for k in range(3):
                for j in range(3):
                    xx, yy = 3 * ia + k, 3 * ib + j
                    el = element(
                        pt,
                        firsts[xx],
                        firsts[yy],
                        h2[k, j],
                        s2[k, j],
                        t2[k, j],
                        m2[k, j],
                        ints.vnn2[ia, ib, k, j],
                    )
                    for key in keys:
                        out[key][xx, yy] = el[key]
    out["total"] = sum(out[k] for k in PARTS)
    out["firsts"] = firsts
    return out


# ---------------------------------------------------------------------------
# The references: the dense gradient's difference, the amplitudes' difference


def gradient(atoms: list, frozen: int, dm0=None) -> np.ndarray:
    """The dense DF-CCSD gradient at `atoms`, n_atom × 3, hartree/bohr, at
    this script's tolerances."""
    pt = Point(cg.converge(atoms, dm0), frozen)
    return cg.gradient_terms(pt.sy, pt.rs)[1]


def displaced(atoms: list, x: int, step: float) -> list:
    out = [(s, list(c)) for s, c in atoms]
    out[x // 3][1][x % 3] += step
    return out


def differences(frozen: int, dm0) -> dict:
    """The Richardson central difference of the dense gradient."""
    n = 3 * len(ATOMS)
    plain = []
    for step in STEPS:
        h = np.zeros((n, n))
        for x in range(n):
            plus = gradient(displaced(ATOMS, x, step), frozen, dm0)
            minus = gradient(displaced(ATOMS, x, -step), frozen, dm0)
            h[x] = (plus - minus).ravel() / (2 * step)
        plain.append(h)
    return {
        "hessian": (4 * plain[0] - plain[1]) / 3,
        "plain_apart": float(np.abs(plain[0] - plain[1]).max()),
    }


def amplitude_difference(pt: Point, first: First) -> float:
    """t^x against the central difference of the amplitudes converged at
    `h ± ε h̃^x`, `B ± ε B̃^x` in the unperturbed orbitals: the largest gap."""
    sy, fx = pt.sy, first.rhf
    out = []
    for sign in (1.0, -1.0):
        h = sy.h + sign * AMPLITUDE_STEP * first.ht
        b = sy.b + sign * AMPLITUDE_STEP * fx.bt

        def step(t, h=h, b=b):
            return pt.pack(*pt.omega(h, b, t)) / pt.denom

        out.append(jacobi(step, pt.t, 1e-14)[0])
    fd = (out[0] - out[1]) / (2 * AMPLITUDE_STEP)
    return float(abs(fd - first.t).max())


# ---------------------------------------------------------------------------
# The run


def coefficients(pt: Point, exact: np.ndarray) -> dict:
    """How far a residual of norm RESIDUAL in each solve moves the Hessian,
    over RESIDUAL: the CPHF's on every column, t^x's on every coordinate,
    Λ's and the Z-vector's."""
    out = {}

    def moved(total):
        return float(abs(total - exact).max() / RESIDUAL)

    out["cphf"] = moved(analytic(pt, cphf_residual=RESIDUAL)["total"])
    out["first_order_amplitudes"] = moved(analytic(pt, tx_residual=RESIDUAL)["total"])
    # Λ: λ off the solution by δλ, scaled so that g(λ + δλ) has norm RESIDUAL.
    sy = pt.sy
    rng = np.random.default_rng(11)
    l1, l2 = pt.l1.copy(), pt.l2.copy()
    d1 = rng.standard_normal(l1.shape)
    d2 = rng.standard_normal(l2.shape)
    d2 = 0.5 * (d2 + d2.transpose(1, 0, 3, 2))
    q = cg.equations(sy, pt.t1, pt.t2, l1 + d1, l2 + d2)
    q0 = cg.equations(sy, pt.t1, pt.t2, l1, l2)
    g = pt.pack(q["g1"] - q0["g1"], q["g2"] - q0["g2"])  # linear in λ
    scale = RESIDUAL / np.linalg.norm(g)
    pt.l1, pt.l2 = l1 + scale * d1, l2 + scale * d2
    pt.relax()
    out["lambda"] = moved(analytic(pt)["total"])
    pt.l1, pt.l2 = l1, l2
    pt.relax()
    # z: off the solution by δz, scaled so that M δz has norm RESIDUAL.
    st = pt.st
    dz = rng.standard_normal((st.nmo - st.nocc, st.nocc))
    dz *= RESIDUAL / np.linalg.norm(st.mmat @ dz.ravel())
    shift = np.zeros((sy.n, sy.n))
    shift[sy.vir, sy.occ] = dz
    shift[sy.occ, sy.vir] = dz.T
    pt.relax(dz_shift=shift)
    out["z_vector"] = moved(analytic(pt)["total"])
    pt.relax()
    return out


def case(name: str, frozen: int, with_coefficients: bool) -> dict:
    start = time.monotonic()
    mf = cg.converge(ATOMS)
    pt = Point(mf, frozen)
    g = cg.gradient_terms(pt.sy, pt.rs)[1]
    out = analytic(pt)
    analytic_s = time.monotonic() - start
    total = out["total"]
    scale = float(abs(total).max())
    firsts = out["firsts"]
    amp_gap = max(amplitude_difference(pt, f) for f in firsts)
    fd = differences(frozen, mf.make_rdm1())
    found = {
        "checks": pt.checks(),
        "amplitude_iterations": pt.amplitude_iterations,
        "lambda_iterations": pt.lambda_iterations,
        "first_order_iterations": max(f.iterations for f in firsts),
        "first_order_residual": max(f.residual for f in firsts),
        "hessian_minus_fd": float(abs(total - fd["hessian"]).max()),
        "plain_differences_apart": fd["plain_apart"],
        "parts_minus_compact": float(abs(total - out["compact"]).max()),
        "response_minus_stacks": float(abs(out["response"] - out["stacks"]).max()),
        "asymmetry": float(abs(total - total.T).max() / scale),
        "asymmetry_by_part": {
            k: float(abs(out[k] - out[k].T).max() / scale) for k in PARTS
        },
        "sum_rule": float(abs(total.reshape(-1, 3, total.shape[1]).sum(0)).max()),
        "amplitudes_minus_fd": amp_gap,
        "largest": {k: float(abs(out[k]).max()) for k in (*PARTS, "total")},
        "first_order_amplitudes_largest": max(float(abs(f.t).max()) for f in firsts),
        "seconds_analytic": round(analytic_s, 1),
    }
    if with_coefficients:
        found["coefficients"] = coefficients(pt, total)
    print(f"{name}: {json.dumps(found)}  {time.monotonic() - start:.0f} s", flush=True)
    assert found["hessian_minus_fd"] < HESSIAN_BAR, found
    assert found["asymmetry"] < ASYMMETRY_BAR, found
    assert found["sum_rule"] < SUM_RULE_BAR, found
    assert found["amplitudes_minus_fd"] < AMPLITUDE_BAR, found
    assert found["parts_minus_compact"] < COMPACT_BAR, found
    assert found["response_minus_stacks"] < ROUNDING_BAR, found
    assert found["checks"]["gamma3_of_b"] < ROUNDING_BAR, found
    assert found["checks"]["sigma_against_reverse"] < ROUNDING_BAR, found
    return {
        "name": name,
        "frozen": frozen,
        "n_mo": pt.sy.n,
        "n_occ": pt.sy.nocc,
        "n_aux": int(pt.sy.b.shape[0]),
        "energy": pt.energy(),
        "gradient": g.tolist(),
        **{k: out[k].tolist() for k in PARTS},
        "hessian": total.tolist(),
        "hessian_fd": fd["hessian"].tolist(),
        "first_order_amplitudes_norm": [float(np.linalg.norm(f.t)) for f in firsts],
        "found": found,
    }


def time_one() -> None:
    mf = cg.converge(ATOMS)
    start = time.monotonic()
    gradient(displaced(ATOMS, 0, STEPS[0]), 0, mf.make_rdm1())
    one = time.monotonic() - start
    start = time.monotonic()
    analytic(Point(mf, 0))
    hess = time.monotonic() - start
    count = len(CASES) * 2 * len(STEPS) * 3 * len(ATOMS)
    print(
        f"one gradient {one:.1f} s, one analytic Hessian {hess:.1f} s; the run's "
        f"{count} gradients and {len(CASES)} Hessians, five more for the "
        f"coefficients, ~{one * count + hess * (len(CASES) + 5):.0f} s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    if args.time:
        time_one()
        return
    start = time.monotonic()
    cases = [case(name, frozen, frozen == 0) for name, frozen in CASES]
    document = {
        "generator": "steps/tests/data/ccsd_hessian_dense.py",
        "pyscf": pyscf.__version__,
        "units": "hartree, bohr; hessian rows x and columns y at 3 A + k",
        "geometry": "experimental/ccsd/water_skew.xyz, bohr by CODATA 2018",
        "atoms": [[s, list(xyz)] for s, xyz in ATOMS],
        "basis": "cc-pVDZ",
        "aux_basis": "cc-pVDZ-JKFIT",
        "steps": list(STEPS),
        "tolerance": TOLERANCE,
        "residual": RESIDUAL,
        "bars": {
            "hessian": HESSIAN_BAR,
            "asymmetry": ASYMMETRY_BAR,
            "sum_rule": SUM_RULE_BAR,
            "first_order_amplitudes": AMPLITUDE_BAR,
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {OUT.name}: {time.monotonic() - start:.0f} s")


if __name__ == "__main__":
    main()
