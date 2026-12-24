#!/usr/bin/env python3
"""Write `docs/casscf_cubic.md`'s physical-point harness: the dense
prototype of the CASSCF cubic on a molecule's integrals, and its per-term
fixtures, mcscf/gpu/tests/data/casscf_cubic.json and dw_casscf_cubic.json
and their arrays.

The energy is `casscf_hessian_prototype.py`'s, the polynomial
E(I(x); N(x) e^K; c_r, c_r) of the page's eq. path: the fitted integrals
I(x) at geometry x in the MO basis of the converged C, the symmetric
connection N(x) = (C^T S(x) C)^-1/2, the rotation e^K and the roots
V e^Omega e_r over the singlet CI space, so that it is a function the
script evaluates at any geometry and any parameters. Its exact parameter
gradient (the exponentials' Frechet derivatives) and the analytic first
and second derivative integrals (PySCF's) are the analytic pieces; every
array written is a Richardson difference of E or of the next-lower
analytic derivative (`ladder`): central differences at h, 2h and 4h, the
value R(h) = (4 D(h) - D(2h)) / 3, its error bar |R(h) - R(2h)| plus R(h)'s
rounding bound, and the ratio check |D(h) - D(2h)| / |D(2h) - D(4h)|
near 1/4 unless rounding is all there is (a polynomial's difference).
A quantity assembled from several arrays (b^x, the groups, E^xyz) carries
the spread of the same assembly at the R(2h) values plus three times its
move under the inputs' rounding.

The page's equations keep their names: master, jets, tau3, fit3, skel3,
exyz, d3, a3, ss, sa, zx, phi, elim, bphi. The cases are
`casscf_hessian.json`'s points (its committed C and roots, the layouts of
mcscf/gpu/tests/common/ and of that file's lambda_orb, lambda_ci,
lambda_theta): the stretched water, 6-31G / cc-pVDZ-JKFIT, CAS(4,4),
state-specific root 0 (`h2o_631g`), the state average at weights
(0.7, 0.3), root 1 (`h2o_631g_sa2_unequal`), at (0.5, 0.5), root 1
(`h2o_631g_sa2`, one eliminated pair) and at (0.4, 0.4, 0.2), root 0
(`h2o_631g_sa3_mixed`, one eliminated pair beside two rotating ones).
`CASES` is the list a later case joins.

Per case, at seeded random parameter vectors a, b, c, zeta (unit norm) and
a seeded random density (gamma, Gamma, omega), no stationarity used (a
vector read back from the committed manifest when it holds the case at
its seed and point, `random_inputs`: its CI part is over a basis LAPACK
picks freely, so the same draw is another direction on another platform):

- eq. exyz term by term at the density: the skeleton <I^(xyz), d> (a
  difference of the analytic skeleton second derivative at fixed C, V_nn's
  included), 2<F[I^(xy)], tau^z>, 2<F[I^(z)], tau^xy>,
  E2[I^(z); tau^x, tau^y], E2[I; tau^xy, tau^z], 2<F, tau^xyz> (S^xyz a
  difference of the analytic S^xy) and E3[I; tau^x, tau^y, tau^z], each
  summed over its splits, and e^xyz itself, the difference of the analytic
  first derivative of <I(x) o N(x), d> along the connection path; the
  terms' sum is held to it.
- per weight set (`root`, and `sa` for a state average): G^xy . a,
  a . A^z b, T(a, b, c), T^z(zeta, a, b), Q(zeta, a, b, c) and
  (A^xy zeta) . a; G^xy . a and (A^xy zeta) . a are held to the
  Hessian's E_xy at the jets' densities (eq. master with the ε index on
  the bra and ket).
- E4[I; K_a, K_b, K_c, K_zeta] at the density.

At the converged point: A and ||A^-1||, lambda^x, and for a state average
z, b^x (eq. zx) and z^x, z and z^x with the spread of their solves under
A's estimate; the groups k = 3, 2, 1, 0 (eq. a3's, k = 3 term
by term at the relaxed density and held to its path difference, k = 2 the
Hessian's E_xy at the first-order densities d^z), and E^xyz, their sum.
At an eliminated pair (I, s), the block's matrix H_ss'(delta) along the
lambda path differenced (H^x over the block, held to the Hessian's analytic
H^x_Is; H^xy_Is), eq. phi's angles, eq. bphi's term in b^x (b^x recorded
with it and without), and eq. elim's three terms, which join the sum;
check (a)'s analytic Hessian then carries that file's eliminated term.

Check (a): E^xyz by eqs. ss and sa against the Richardson difference of
`casscf_hessian_prototype.py`'s dense analytic Hessian (`fixed_weight_hessian`)
at geometries re-solved to POLISH_GRADIENT, within twice the two error
bars plus the residual term S of the page's "The residuals". Nothing is
written past a failed check; the visibility of each separately coded term
(its largest element over its error bar) and the translation sums and
index symmetry are printed and recorded, not gated, but for eq. elim's
terms and eq. bphi's, which must clear VISIBLE error bars.

At dynamic weights (eqs. dw and bdw, written to dw_casscf_cubic.json and
its arrays): `casscf_hessian_prototype.py`'s dynamic cases, the skew H2CO,
STO-3G / cc-pVDZ-JKFIT, SA-2 CAS(4,3), root 0 at sech^2 weights, beta = 3
and 10 (`DW_CASES`), converged by that file's `solve_case` to |F| under
1e-12 and written with the arrays (C in the tree's AO order and
normalization, the roots signed). STO-3G, not dw_casscf_hessian.json's
cc-pVDZ: there one beta's eq. dw alone took 1,300 s. Lambda^x and z by
J = A + G W' G^T, b^x by eq. bdw, z^x_0 = -A^-1 b^x and z^x by the
gradient's Woodbury step (held to the direct solve); per root D_x E_s,
D_xy E_s (the Hessian's E_xy and the jets), D_xyz E_s (eq. a3's groups at
the root's density), a_r, a_{r,x} and a_{r,xy} (eq. a2); W', W'', W'''
(analytic, W''' held to the difference of W''), the weights' jets w^x,
w^xy, w^xyz, u and u^x; eq. dw's four terms apart (`dw_d`, `dw_a`,
`dw_splits`, `dw_w`, the second the groups along z, z^x at the converged
weights), the W'' and W''' terms of their sum (`dw_w2`, `dw_w3`) and
E^xyz. Check (a): E^xyz against the Richardson difference of that file's
dynamically weighted Hessian (its case_run's assembly, `dynamic_hessian`),
re-solved by Newton on F at the roots' own weights, within twice the two
error bars plus S. Eq. exyz's terms are held to the path difference at the
fixed-weight points alone. Gated: W''' against its difference, the
Woodbury step, and the W'' and W''' terms each above VISIBLE error bars at
one beta. The point is re-converged on every run, so the arrays whose bar
is a closed form's (W', W'', W''', D_x E_s, w^x, eq. dw's W''' term) also
carry `solve_bar`, their move with the point inside the solve's stopping
tolerance (`solve_spread`, #6893), which a rerun adds to `error_bar`.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_cubic_prototype.py

Re-run it to regenerate; the files are never hand-edited. A rerun agrees
to its error bars, not byte for byte.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import pathlib
import sys
import time
from collections import namedtuple

import numpy as np
import scipy.linalg
from pyscf import lib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import casscf_hessian_prototype as hp  # noqa: E402
import casscf_stretched_reference as sr  # noqa: E402
from casscf_reference import tree_rows  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
STEM = "casscf_cubic"
POINTS = "casscf_hessian.json"
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_cubic_prototype.py"
)

# The cases: a point of POINTS by name, and the root differentiated.
CASES = [
    {"name": "h2o_631g", "root": 0},
    {"name": "h2o_631g_sa2_unequal", "root": 1},
    {"name": "h2o_631g_sa2", "root": 1},
    {"name": "h2o_631g_sa3_mixed", "root": 0},
]
SEED = 4733
# The dynamically weighted cases (eq. dw), written to DW_STEM's manifest:
# `casscf_hessian_prototype.py`'s dynamic cases, its H2CO at a beta, root 0,
# converged here and written with the arrays.
DW_STEM = "dw_casscf_cubic"
DW_CASES = [
    {"name": "beta3", "beta": 3.0, "root": 0},
    {"name": "beta10", "beta": 10.0, "root": 0},
]

# The ladders' base steps h (the ladder runs h, 2h, 4h): bohr along a
# coordinate, along a unit parameter vector, and along a unit connection
# or rotation generator in a polynomial's difference. GEOMETRY_THIRD is a
# third difference's coordinate step, its rounding (1/h^3) the binding one.
GEOMETRY_STEP = 5e-3
GEOMETRY_THIRD = 1e-2
PARAMETER_STEPS = (2.5e-3, 5e-3, 1e-2)
POLYNOMIAL_STEP = 5e-2
HESSIAN_STEP = 5e-3
# One evaluation's relative rounding, over at least a unit's magnitude.
EVALUATION = 1e-14
# The re-solves of check (a): Newton to this |F|.
POLISH_GRADIENT = 1e-12
# The ratio check's band about 1/4, and how far under the rounding bound
# a difference counts as rounding alone.
RATIO = (0.1, 0.4)
ROUNDING_ONLY = 10.0
# A term is visible above this many error bars.
VISIBLE = 10.0

Est = namedtuple("Est", "fine coarse rounding ratio")


def bar(est: Est) -> float:
    return float(np.abs(est.fine - est.coarse).max() + est.rounding)


def ladder(f, steps, noise=None) -> Est:
    """The mixed derivative d/ds_1 ... d/ds_k of f(s) at s = 0, f an array
    of any shape: central differences at h = steps, 2h and 4h, Richardson's
    R = (4 D(h) - D(2h)) / 3 at h and at 2h. `noise` is one evaluation's
    absolute error (EVALUATION of its largest magnitude, at least 1, by
    default); the rounding bound is R(h)'s."""
    steps = np.asarray(steps, dtype=float)
    k = len(steps)
    d, scale = [], 0.0
    for m in (1, 2, 4):
        acc = 0.0
        for signs in itertools.product((1, -1), repeat=k):
            val = np.asarray(f(m * steps * np.array(signs)), dtype=float)
            scale = max(scale, float(np.abs(val).max()))
            acc = acc + math.prod(signs) * val
        d.append(acc / np.prod(2 * m * steps))
    noise = EVALUATION * max(scale, 1.0) if noise is None else noise
    rounding = 2 * noise / np.prod(steps)
    near = float(np.abs(d[0] - d[1]).max())
    far = float(np.abs(d[1] - d[2]).max())
    if far <= ROUNDING_ONLY * rounding:
        ratio = float("nan")
    else:
        ratio = near / far
        if not RATIO[0] < ratio < RATIO[1]:
            raise RuntimeError(f"ladder ratio {ratio:.3f} at steps {steps}")
    return Est((4 * d[0] - d[1]) / 3, (4 * d[1] - d[2]) / 3, rounding, ratio)


def propagate(fn, *ests: Est, rng=None):
    """fn of the estimates' values: at R(h), at R(2h), and three times its
    move when each input moves by its rounding bound (seeded signs); an
    Est, or a dict of them when fn returns a dict of arrays."""
    rng = np.random.default_rng(SEED) if rng is None else rng
    fine = fn(*(e.fine for e in ests))
    coarse = fn(*(e.coarse for e in ests))
    moved = fn(
        *(e.fine + e.rounding * rng.choice((-1.0, 1.0), np.shape(e.fine)) for e in ests)
    )
    ratios = [e.ratio for e in ests if not math.isnan(e.ratio)]
    ratio = max(ratios) if ratios else float("nan")

    def one(f, c, mv):
        return Est(f, c, 3 * float(np.abs(np.asarray(mv) - f).max()), ratio)

    if isinstance(fine, dict):
        return {k: one(fine[k], coarse[k], moved[k]) for k in fine}
    return one(fine, coarse, moved)


def gather(ests: list[Est]) -> Est:
    """Estimates stacked on a first axis."""
    ratios = [e.ratio for e in ests if not math.isnan(e.ratio)]
    return Est(
        np.array([e.fine for e in ests]),
        np.array([e.coarse for e in ests]),
        max(e.rounding for e in ests),
        max(ratios) if ratios else float("nan"),
    )


def exact(value) -> Est:
    return Est(np.asarray(value, float), np.asarray(value, float), 0.0, float("nan"))


def splits(b: np.ndarray) -> np.ndarray:
    """Sum over (xy|z) of b[..., pair, pair, single]: b[y,z,x] + b[x,z,y] +
    b[x,y,z] on the last three axes."""
    return np.einsum("...yzx->...xyz", b) + np.einsum("...xzy->...xyz", b) + b


def pair_symmetric(n, fn) -> Est:
    """fn(x, y) -> Est over x <= y, filled symmetric in the first two axes."""
    cells = {}
    for x in range(n):
        for y in range(x, n):
            cells[x, y] = fn(x, y)
    return gather(
        [gather([cells[min(x, y), max(x, y)] for y in range(n)]) for x in range(n)]
    )


# --- densities: (d, Gamma, omega) over every MO ------------------------------


def transformed(dens, x):
    """<I o X, d> = <I, X d X^T>: X on every index of d and Gamma."""
    d, g, w = dens
    gx = np.einsum("pa,qb,rc,sd,abcd->pqrs", x, x, x, x, g, optimize=True)
    return (x @ d @ x.T, gx, w)


def transformed_tangent(dens, x, dx):
    """d/dt of transformed(dens, x + t dx)."""
    d, g, _ = dens
    one = dx @ d @ x.T + x @ d @ dx.T
    two = 0.0
    for slot in range(4):
        mats = [dx if i == slot else x for i in range(4)]
        two = two + np.einsum("pa,qb,rc,sd,abcd->pqrs", *mats, g, optimize=True)
    return (one, two, 0.0)


def energy(ints, dens, enuc=0.0) -> float:
    h, gm = ints
    d, g, w = dens
    return float(np.sum(h * d) + 0.5 * np.sum(gm * g) + w * enuc)


def flat(dens) -> np.ndarray:
    d, g, w = dens
    return np.concatenate([d.ravel(), g.ravel(), [w]])


def unflat(v, nmo):
    a, b = nmo * nmo, nmo**4
    return (v[:a].reshape(nmo, nmo), v[a : a + b].reshape((nmo,) * 4), v[a + b])


def inv_sqrt_tangent(a, e):
    """d/dt (a + t e)^-1/2, a symmetric positive: the divided differences of
    s^-1/2, -1 / (sqrt(s_i) sqrt(s_j) (sqrt(s_i) + sqrt(s_j)))."""
    s, v = np.linalg.eigh(a)
    r = np.sqrt(s)
    div = -1.0 / (r[:, None] * r[None, :] * (r[:, None] + r[None, :]))
    return v @ (div * (v.T @ e @ v)) @ v.T


# --- one case ----------------------------------------------------------------


class Case:
    """A point rebuilt: the prototype's Model and Point at POINTS' committed
    C and roots, or at a beta its dynamic case converged (`hp.solve_case`),
    each orbital and root signed by its largest element; the weight sets,
    and the path."""

    def __init__(self, spec, norms):
        self.spec, self.root = spec, spec["root"]
        self.beta = spec.get("beta")
        if self.beta is None:
            doc = json.loads((DATA / POINTS).read_text())
            self.rec = next(c for c in doc["cases"] if c["name"] == spec["name"])
            w = self.rec["weights"]
            self.case = {**hp.WATER, "name": spec["name"], "weights": w}
            self.x0 = np.array([r for _, r in self.case["atoms"]], dtype=float)
            geom = hp.Geometry(self.case, self.x0, 2)
            m = hp.Model(self.case, geom.nao, geom.mol.nelectron, w)
            self.c = np.load(DATA / self.rec["arrays"]["c"]) * norms[:, None]
            self.v = sr.fixture_basis(m, np.load(DATA / self.rec["arrays"]["ci"]))
        else:
            self.rec = None
            self.case = {**hp.H2CO, "name": spec["name"], "beta": self.beta}
            self.x0 = np.array([r for _, r in self.case["atoms"]], dtype=float)
            geom, m, _, point = hp.solve_case(self.case)
            big = np.abs(point.c).argmax(axis=0)
            self.c = point.c * np.sign(point.c[big, np.arange(geom.nao)])
            self.v = point.v.copy()
            roots = self.v[:, : m.nroots]
            roots *= np.sign(roots[np.abs(roots).argmax(axis=0), np.arange(m.nroots)])
        m.equal = not m.thetas  # casscf_stretched_reference's layouts
        self.model, self.n, self.nmo = m, geom.n, geom.nao
        self.solver = hp.Solver(m, self.beta)
        self.ref = hp.Point(m, geom, self.c, self.v)
        self.ref.derivatives()
        self.ix = self.ref.ix[: self.n]
        self.w_root = m.one_hot(self.root)
        self.w_sa = np.diag(m.weights)
        self.sets = {"root": self.w_root}
        if m.nroots > 1:
            self.sets["sa"] = self.w_sa
        self.residual = float(np.abs(self.solver.residual(self.ref)).max())
        assert self.residual < 1e-11, ("the point's |F|", self.residual)
        self.energies = np.diag(self.ref.hmat())
        if self.rec is not None:
            assert np.abs(self.energies - self.rec["energies"]).max() < 1e-9
        # The equal-weight block holding the root, in the roots' order, and
        # its other roots s: the eliminated pairs (I, s).
        self.others = [s for p in m.equal_pairs if self.root in p for s in p]
        self.others = sorted(set(self.others) - {self.root})
        self.block = sorted([self.root, *self.others])

    def at(self, delta, order=0):
        """The geometry x0 + delta (flat, bohr)."""
        return hp.Geometry(self.case, self.x0 + np.reshape(delta, (-1, 3)), order)

    def path(self, delta) -> hp.Point:
        """The Point at x0 + delta along the connection: C N(x)."""
        geom = self.at(delta)
        n = hp.inv_sqrt(self.c.T @ geom.s @ self.c)
        return hp.Point(self.model, geom, self.c @ n, self.v)

    def unit(self, x):
        e = np.zeros(self.n)
        e[x] = 1.0
        return e

    def densities(self, w, lam=None):
        """The weighted densities of E at lam (0 by default): the roots' at
        V e^Omega, then e^K on every index."""
        m = self.model
        lam = np.zeros(m.npar) if lam is None else lam
        u, y = self.ref.rotated(lam)
        g1, g2, n0 = m.active_rdms(y[:, : m.nroots], w)
        return transformed((*m.full_rdms(g1, g2, n0), n0), u)

    def z_density(self, w, z):
        """d/de of the weighted densities at e z (hp.z_densities), omega 0."""
        d, g, _ = hp.z_densities(self.ref, w, z)
        return (d, g, 0.0)

    def density_jet(self, w, vecs) -> Est:
        """d^k / dv_1 ... dv_k of the weighted densities, flat."""
        norms = [np.linalg.norm(v) for v in vecs]
        units = [v / s for v, s in zip(vecs, norms, strict=True)]
        est = ladder(
            lambda s: flat(
                self.densities(w, sum(si * u for si, u in zip(s, units, strict=True)))
            ),
            [PARAMETER_STEPS[len(vecs) - 1]] * len(vecs),
        )
        return scaled(est, math.prod(norms))

    def exy(self, dens) -> np.ndarray:
        """e^xy at a density: the Hessian's E_xy, V_nn's included."""
        d, g, w = dens
        return hp.exy_terms(self.ref, d, g)["exy"] + w * self.ref.geom.enuc2

    def gradient_jet(self, w, vecs, ints=None, against=None):
        """d^k / dv_1 ... dv_k of the exact gradient of E_w at 0 (over each of
        `ints` when a list), dotted with `against` when given."""
        norms = [np.linalg.norm(v) for v in vecs]
        units = [v / s for v, s in zip(vecs, norms, strict=True)]
        ref = self.ref

        def f(s):
            lam = sum(si * u for si, u in zip(s, units, strict=True))
            if ints is None:
                g = ref.gradient(w, lam)
            else:
                g = np.array([ref.gradient(w, lam, ints=i) for i in ints])
            return g if against is None else g @ against

        est = ladder(f, [PARAMETER_STEPS[len(vecs) - 1]] * len(vecs), noise=EVALUATION)
        return scaled(est, math.prod(norms))


def scaled(est: Est, factor: float) -> Est:
    return Est(
        est.fine * factor, est.coarse * factor, est.rounding * abs(factor), est.ratio
    )


# --- eq. exyz ------------------------------------------------------------------


def connection(case: Case):
    """S^x and S^xy in the MO basis, tau^x and tau^xy (eq. tau3's), and
    S^xyz's difference of the analytic S^xy, with the skeleton geometries
    the explicit term reuses."""
    ref, c = case.ref, case.c
    sx = ref.sx
    s2 = np.einsum("mp,xymn,nq->xypq", c, ref.geom.s2, c, optimize=True)
    tau1 = -0.5 * sx
    tau2 = -0.5 * s2 + 3 / 8 * (
        np.einsum("xpr,yrq->xypq", sx, sx) + np.einsum("ypr,xrq->xypq", sx, sx)
    )
    return sx, s2, tau1, tau2


def skeleton_second(geom, c, dens) -> np.ndarray:
    """<I^(xy), d> at fixed C, V_nn's included: `hp.exy_terms`' one- and
    two-electron terms (three-center, metric, cross) alone, [x, y]."""
    d, g, w = dens
    nao, naux, n = geom.nao, geom.naux, geom.n
    if not hasattr(geom, "cfit"):
        geom.cfit = scipy.linalg.cho_solve((geom.chol, True), geom.t.T).T
    gao = np.einsum("pqrs,mp,nq,lr,ts->mnlt", g, c, c, c, c, optimize=True).reshape(
        nao * nao, nao * nao
    )
    gt = gao @ geom.cfit
    out = np.einsum("xymn,mn->xy", geom.h2, c @ d @ c.T)
    out = out + np.einsum("xyaP,aP->xy", geom.t2, gt)
    out = out - 0.5 * np.einsum("xyPQ,PQ->xy", geom.m2, geom.cfit.T @ gt)
    r1 = geom.r1.transpose(1, 0, 2).reshape(nao * nao, n * naux)
    gr = (gao @ r1).reshape(nao * nao, n, naux)
    out = out + np.einsum("xaP,ayP->xy", geom.r1, gr, optimize=True)
    return out + w * geom.enuc2


def skeleton_geometries(case: Case, dens_list) -> dict:
    """At x0 +- m h e_z, m = 1, 2, 4, fixed C (the skeleton's and S^xyz's
    differences): skeleton_second at each density, stacked, and S^xy in the
    MO basis, keyed by the displacement; the geometry is not kept."""
    out = {}
    for z in range(case.n):
        for m in (1, 2, 4):
            for s in (1, -1):
                geom = case.at(s * m * GEOMETRY_STEP * case.unit(z), 2)
                out[z, s * m] = (
                    np.array([skeleton_second(geom, case.c, d) for d in dens_list]),
                    np.einsum(
                        "mp,xymn,nq->xypq", case.c, geom.s2, case.c, optimize=True
                    ),
                )
    return out


def from_points(points, z, fn):
    """fn of the entry at s h e_z, for ladder's s."""

    def f(s):
        return fn(points[z, int(round(s[0] / GEOMETRY_STEP))])

    return ladder(f, [GEOMETRY_STEP])


def unstack(est: Est) -> list[Est]:
    """An estimate over a first axis of densities, one per density."""
    return [Est(f, c, est.rounding, est.ratio) for f, c in zip(*est[:2], strict=True)]


def energies(ints, x, dens_list) -> np.ndarray:
    """energy(ints, transformed(d, x)) at each density, the integrals
    transformed once: <I, X d X^T> = <X^T I X, d>."""
    h, gm = ints
    hx = x.T @ h @ x
    gx = np.einsum("pqrs,pa,qb,rc,sd->abcd", gm, x, x, x, x, optimize=True)
    return np.array([energy((hx, gx), d) for d in dens_list])


def exyz_terms(case: Case, dens_list, points, conn) -> list[dict]:
    """Eq. exyz term by term, each [x, y, z], at each of the densities
    skeleton_geometries was given."""
    ref, n, nmo = case.ref, case.n, case.nmo
    sx, s2, tau1, tau2 = conn
    eye = np.eye(nmo)
    one = (ref.hm, ref.gm)
    skel1 = list(zip(ref.hx, ref.gx, strict=True))
    nd = len(dens_list)

    def unit(t):
        s = np.linalg.norm(t)
        return t / s, s

    def each(fn):
        return np.array([fn(d) for d in dens_list])

    out = {}
    # <I^(xyz), d>: the skeleton second derivative at fixed C, differenced.
    est = gather([from_points(points, z, lambda e: e[0]) for z in range(n)])
    out["skeleton"] = Est(*(np.moveaxis(a, 0, 3) for a in est[:2]), *est[2:])
    # 2 <F[I^(xy)], tau^z> = <I^(xy), d o tau^z>.
    b = []
    for z in range(n):
        t, s = unit(tau1[z])
        b.append(
            scaled(
                ladder(
                    lambda q, t=t: each(
                        lambda d: skeleton_second(
                            ref.geom, case.c, transformed(d, eye + q[0] * t)
                        )
                    ),
                    [POLYNOMIAL_STEP],
                ),
                s,
            )
        )
    b = gather(b)  # [z, k, x, y]
    out["fock_second"] = propagate(lambda a: splits(np.moveaxis(a, 0, 3)), b)

    # 2 <F[I^(z)], tau^xy> = <I^(z), d o tau^xy>.
    def first(dd):
        return np.array([energy(i, dd) for i in skel1])

    def fock_first(x, y):
        t, s = unit(tau2[x, y])
        return scaled(
            ladder(
                lambda q: each(lambda d: first(transformed(d, eye + q[0] * t))),
                [POLYNOMIAL_STEP],
            ),
            s,
        )

    out["fock_first"] = propagate(
        lambda a: splits(np.moveaxis(a, 2, 0)), pair_symmetric(n, fock_first)
    )

    # E2[I^(z); tau^x, tau^y].
    def twice_first(x, y):
        (tx, sx_), (ty, sy_) = unit(tau1[x]), unit(tau1[y])
        return scaled(
            ladder(
                lambda q: each(
                    lambda d: first(transformed(d, eye + q[0] * tx + q[1] * ty))
                ),
                [POLYNOMIAL_STEP] * 2,
            ),
            sx_ * sy_,
        )

    out["twice_first"] = propagate(
        lambda a: splits(np.moveaxis(a, 2, 0)), pair_symmetric(n, twice_first)
    )

    # E2[I; tau^xy, tau^z].
    def twice_second(x, y):
        txy, sxy = unit(tau2[x, y])
        cells = []
        for z in range(n):
            tz, sz = unit(tau1[z])
            cells.append(
                scaled(
                    ladder(
                        lambda q, tz=tz: energies(
                            one, eye + q[0] * txy + q[1] * tz, dens_list
                        ),
                        [POLYNOMIAL_STEP] * 2,
                    ),
                    sxy * sz,
                )
            )
        return gather(cells)  # [z, k]

    out["twice_second"] = propagate(
        lambda a: splits(np.moveaxis(a, 3, 0)), pair_symmetric(n, twice_second)
    )
    # 2 <F, tau^xyz>, S^xyz differenced, the rest of eq. tau3 exact.
    s3 = gather([from_points(points, z, lambda e: e[1]) for z in range(n)])
    focks = np.array([hp.fock(ref.hm, ref.gm, d, g) for d, g, _ in dens_list])

    def tau3(s3z):
        s3_ = np.moveaxis(s3z, 0, 2)  # [x, y, z, p, q]
        pair = np.einsum("xypr,zrq->xyzpq", s2, sx) + np.einsum(
            "zpr,xyrq->xyzpq", sx, s2
        )
        trip = 0.0
        for a, bb, cc in itertools.permutations("xyz"):
            trip = trip + np.einsum(f"{a}pr,{bb}rs,{cc}sq->xyzpq", sx, sx, sx)
        t = (
            -0.5 * s3_
            + 3
            / 8
            * (np.einsum("yzxpq->xyzpq", pair) + np.einsum("xzypq->xyzpq", pair) + pair)
            - 5 / 16 * trip
        )
        return 2 * np.einsum("kpq,xyzpq->kxyz", focks, t)

    out["third"] = propagate(tau3, s3)

    # E3[I; tau^x, tau^y, tau^z].
    cells = {}
    for x, y, z in itertools.combinations_with_replacement(range(n), 3):
        ts = [unit(tau1[i]) for i in (x, y, z)]
        cells[x, y, z] = scaled(
            ladder(
                lambda q, ts=ts: energies(
                    one,
                    eye + sum(qi * t for qi, (t, _) in zip(q, ts, strict=True)),
                    dens_list,
                ),
                [POLYNOMIAL_STEP] * 3,
            ),
            math.prod(s for _, s in ts),
        )
    est = gather(
        [
            gather(
                [
                    gather([cells[tuple(sorted((x, y, z)))] for z in range(n)])
                    for y in range(n)
                ]
            )
            for x in range(n)
        ]
    )
    out["thrice"] = Est(*(np.moveaxis(a, 3, 0) for a in est[:2]), *est[2:])
    per = [dict() for _ in range(nd)]
    for key, est in out.items():
        for k, e in enumerate(unstack(est)):
            per[k][key] = e
    return per


def exyz_path(case: Case, dens_list) -> list[Est]:
    """e^xyz at each density as the difference of the analytic first
    derivative of <I(x) o N(x), d> along the connection path, at fixed C."""
    c, n, m = case.c, case.n, case.model

    def first(delta):
        geom = case.at(delta, 1)
        pt = hp.Point(m, geom, c, case.v)
        pt.derivatives()
        a = c.T @ geom.s @ c
        nn = hp.inv_sqrt(a)
        out = []
        for dens in dens_list:
            dn = transformed(dens, nn)
            row = []
            for x in range(n):
                dnx = transformed_tangent(dens, nn, inv_sqrt_tangent(a, pt.sx[x]))
                row.append(
                    energy((pt.hx[x], pt.gx[x]), dn)
                    + energy((pt.hm, pt.gm), dnx)
                    + dens[2] * geom.enuc1[x]
                )
            out.append(row)
        return np.array(out)

    # At delta = 0 the path's first derivative is e^x[d].
    zero = first(np.zeros(n))
    for row, dens in zip(zero, dens_list, strict=True):
        ex = [
            energy(i, dens) + dens[2] * case.ref.geom.enuc1[x]
            for x, i in enumerate(case.ix)
        ]
        assert np.abs(row - ex).max() < 1e-10, (
            "the path's e^x",
            np.abs(row - ex).max(),
        )

    def pair(y, z):
        return ladder(
            lambda s: first(s[0] * case.unit(y) + s[1] * case.unit(z)),
            [GEOMETRY_STEP] * 2,
        )

    est = pair_symmetric(n, pair)  # [y, z, dens, x]
    return [
        Est(
            np.moveaxis(est.fine[:, :, k], 2, 0),
            np.moveaxis(est.coarse[:, :, k], 2, 0),
            est.rounding,
            est.ratio,
        )
        for k in range(len(dens_list))
    ]


# --- the arrays at random parameters --------------------------------------------


# How far a committed random vector may be from its seed's draw in what does
# not depend on the CI basis: its orbital and Theta parts and each root's CI
# norm, the unit normalization's rounding (6e-17 on aarch64, #6779).
SEED_AGREEMENT = 1e-14
RANDOM = ("a", "b", "c", "zeta")


def committed_random(case: Case, seed: int) -> dict | None:
    """The committed manifest's random vectors of `case` in its layouts
    (`random_<part>`, one column per RANDOM vector), when it was written
    at this seed and at this point's C and roots; None otherwise."""
    manifest = DATA / f"{STEM}.json"
    if not manifest.is_file():
        return None
    doc = json.loads(manifest.read_text())
    rec = next((c for c in doc["cases"] if c["name"] == case.spec["name"]), None)
    if rec is None or rec.get("seed") != seed:
        return None
    point = rec["point"]
    if any(sha256(DATA / point[k]) != d for k, d in point["sha256"].items()):
        return None
    inputs = rec["inputs"]
    return {
        k[len("random_") :]: np.load(DATA / f)
        for k, f in inputs.items()
        if k.startswith("random_")
    }


def random_inputs(case: Case, rng, seed: int):
    """The seeded vectors a, b, c, zeta and density. A vector's CI part is
    over the roots' complement in the singlets, a basis (fixture_basis's
    SVD of singular values all one) that LAPACK picks freely, so the same
    draw is another direction on another platform (#6779). Where the
    committed manifest holds the case at this seed and point, each vector
    is read from it instead, over this run's basis (`vector_in`), and held
    to the draw in its basis-free parts."""
    m = case.model
    vecs = {}
    for k in RANDOM:
        v = rng.standard_normal(m.npar)
        vecs[k] = v / np.linalg.norm(v)
    g1 = rng.standard_normal((m.ncas, m.ncas))
    g1 = 0.5 * (g1 + g1.T)
    g2 = hp.symmetrize_rdm2(rng.standard_normal((m.ncas,) * 4))
    n0 = float(rng.uniform(0.5, 1.5))
    committed = committed_random(case, seed)
    if committed is not None:
        for j, k in enumerate(RANDOM):
            drawn = sr.vector_out(m, case.ref, vecs[k])
            read = {part: v[..., j] for part, v in committed.items()}
            lam = sr.vector_in(m, case.ref, read)
            for part in ("orb", "theta"):
                if part in drawn:
                    off = float(np.abs(read[part] - drawn[part]).max())
                    assert off < SEED_AGREEMENT, (k, part, off)
            off = float(
                np.abs(
                    np.linalg.norm(read["ci"], axis=0)
                    - np.linalg.norm(drawn["ci"], axis=0)
                ).max()
            )
            assert off < SEED_AGREEMENT, (k, "ci norm", off)
            # The read vector lies in this run's complement: it maps back.
            back = sr.vector_out(m, case.ref, lam)["ci"]
            off = float(np.abs(back - read["ci"]).max())
            assert off < SEED_AGREEMENT, (k, "ci span", off)
            vecs[k] = lam
    return vecs, (g1, g2, n0)


def random_arrays(case: Case, vecs, dens) -> tuple[dict, dict]:
    """The parameter-space arrays at the random vectors, per weight set, and
    their checks against the jets' densities."""
    a, b, c, zeta = (vecs[k] for k in ("a", "b", "c", "zeta"))
    n, ref = case.n, case.ref
    out, checks = {}, {}
    for name, w in case.sets.items():
        # G^xy . a: the path's second difference of the exact gradient.
        def gxy(x, y, w=w):
            return ladder(
                lambda s: (
                    case.path(s[0] * case.unit(x) + s[1] * case.unit(y)).gradient(w) @ a
                ),
                [GEOMETRY_STEP] * 2,
                noise=EVALUATION,
            )

        out[f"g_xy_a_{name}"] = pair_symmetric(n, gxy)

        # (A^xy zeta) . a: two coordinates and zeta.
        def axy(x, y, w=w):
            return ladder(
                lambda s: (
                    case.path(s[0] * case.unit(x) + s[1] * case.unit(y)).gradient(
                        w, s[2] * zeta
                    )
                    @ a
                ),
                [GEOMETRY_THIRD] * 3,
                noise=EVALUATION,
            )

        out[f"a_xy_zeta_a_{name}"] = pair_symmetric(n, axy)
        out[f"a_z_b_a_{name}"] = case.gradient_jet(w, [b], ints=case.ix, against=a)
        out[f"t_abc_{name}"] = case.gradient_jet(w, [a, b], against=c)
        out[f"t_z_zeta_a_b_{name}"] = case.gradient_jet(
            w, [a, b], ints=case.ix, against=zeta
        )
        out[f"q_zeta_abc_{name}"] = case.gradient_jet(w, [a, b, c], against=zeta)
        # The jets with the bra and ket's index: e^xy at d/da d and at
        # d^2/dzeta da d (eq. master, none of a or zeta on the integrals).
        one = case.density_jet(w, [a])
        two = case.density_jet(w, [zeta, a])
        for key, jet in ((f"g_xy_a_{name}", one), (f"a_xy_zeta_a_{name}", two)):
            dens_e = propagate(lambda v: case.exy(unflat(v, case.nmo)), jet)
            off = float(np.abs(dens_e.fine - out[key].fine).max())
            checks[f"{key}_vs_jets"] = {
                "off": off,
                "bar": 2 * (bar(dens_e) + bar(out[key])),
            }
    m = case.model
    ks = [m.kmat(v) for v in (a, b, c, zeta)]
    full = dens
    eye = np.eye(case.nmo)
    norms = [np.linalg.norm(k) for k in ks]
    units = [k / s for k, s in zip(ks, norms, strict=True)]
    out["e4_abc_zeta"] = scaled(
        ladder(
            lambda q: energy(
                ref.ints,
                transformed(
                    full, eye + sum(qi * u for qi, u in zip(q, units, strict=True))
                ),
            ),
            [POLYNOMIAL_STEP] * 4,
        ),
        math.prod(norms),
    )
    return out, checks


# --- the converged point ---------------------------------------------------------


def block_path(case: Case, lam) -> dict:
    """The equal-weight block's matrix along the lambda path,
    H_ss'(delta) = E(I(x0 + delta); e^K(lam delta); c_s, c_s'), differenced:
    H^x over the block [s, s', x], H^xy_Is [s, x, y] for each other root s,
    and eq. phi's angles phi^x_Is = H^x_Is / (E_I - E_s) [s, x], with the
    Hessian's analytic H^x_Is = H_Is[I^x] + grad H_Is . lambda^x they are
    held to."""
    ref, n, root, m = case.ref, case.n, case.root, case.model
    block, others = case.block, case.others
    rows = [block.index(s) for s in others]
    at = block.index(root)

    def hmat(delta):
        return case.path(delta).hmat(lam @ delta)[np.ix_(block, block)]

    hx = gather(
        [
            ladder(lambda s, x=x: hmat(s[0] * case.unit(x)), [GEOMETRY_STEP])
            for x in range(n)
        ]
    )
    hx = Est(np.moveaxis(hx.fine, 0, 2), np.moveaxis(hx.coarse, 0, 2), *hx[2:])
    hxy = pair_symmetric(
        n,
        lambda x, y: ladder(
            lambda s: hmat(s[0] * case.unit(x) + s[1] * case.unit(y))[at, rows],
            [GEOMETRY_STEP] * 2,
        ),
    )  # [x, y, s]
    hxy = Est(np.moveaxis(hxy.fine, 2, 0), np.moveaxis(hxy.coarse, 2, 0), *hxy[2:])
    gap = np.array([case.energies[root] - case.energies[s] for s in others])
    phi = propagate(lambda h: h[at, rows] / gap[:, None], hx)
    grad = np.array([ref.gradient(m.one_hot(root, s)) for s in others])  # [s, p]
    analytic = np.array(
        [
            [ref.hmat(ints=i)[root, s] for i in case.ix] + grad[k] @ lam
            for k, s in enumerate(others)
        ]
    )
    off = float(np.abs(hx.fine[at, rows] - analytic).max())
    return {
        "block_h_x": hx,
        "block_h_xy": hxy,
        "phi_x": phi,
        "gap": gap,
        "grad": grad,
        "check": {"off": off, "bar": 2 * bar(hx)},
    }


def operator(case: Case) -> Est:
    """A = sum_r w_r A_r at the converged weights, a column a ladder of the
    exact gradient, [column, row]."""
    m, ref = case.model, case.ref
    return gather(
        [
            ladder(
                lambda s, j=j: ref.gradient(case.w_sa, s[0] * np.eye(m.npar)[j]),
                [PARAMETER_STEPS[0]],
                noise=EVALUATION,
            )
            for j in range(m.npar)
        ]
    )


def symmetric(a):
    return 0.5 * (a + a.T)


def solve(case: Case) -> dict:
    """A, lambda^x and, for a state average, z, b^x (eq. zx, with eq. bphi
    at an eliminated pair) and z^x, z and z^x with their spreads under A's;
    at an eliminated pair, block_path's."""
    m, ref, n = case.model, case.ref, case.n
    a_est = operator(case)
    a = symmetric(a_est.fine)
    a_bar = bar(a_est)
    low = float(np.linalg.eigvalsh(a)[0])
    assert low > 0, ("A is not positive", low)
    gx = np.array([ref.gradient(case.w_sa, ints=i) for i in case.ix])
    lam = -np.linalg.solve(a, gx.T)  # [p, x]
    out = {"a": a, "a_bar": a_bar, "a_inv_norm": 1 / low, "lambda": lam}
    # The solves' residual against the exact operator, |A error| |lambda|.
    rho = a_bar * np.abs(lam).sum(axis=0).max()
    out["z"] = np.zeros(m.npar)
    out["zx"] = np.zeros((m.npar, n))
    out["b"] = None
    if m.nroots > 1:
        g_i = ref.gradient(case.w_root)
        out["z_est"] = propagate(lambda a_: -np.linalg.solve(symmetric(a_), g_i), a_est)
        z = out["z_est"].fine
        g_root = exact([ref.gradient(case.w_root, ints=i) for i in case.ix])
        a_x_z = case.gradient_jet(case.w_sa, [z], ints=case.ix)  # [x, p]
        a_root_lam = gather(
            [case.gradient_jet(case.w_root, [lam[:, x]]) for x in range(n)]
        )
        t_z_lam = gather(
            [case.gradient_jet(case.w_sa, [z, lam[:, x]]) for x in range(n)]
        )
        b = propagate(lambda *t: sum(t), g_root, a_x_z, a_root_lam, t_z_lam)
        if case.others:
            # Eq. bphi: b^x += 2 sum_s phi^x_Is grad H_Is.
            out["block"] = block_path(case, lam)
            grad = out["block"]["grad"]
            out["bphi"] = propagate(
                lambda phi: 2 * np.einsum("sx,sp->xp", phi, grad), out["block"]["phi_x"]
            )
            out["b_without_bphi"] = b
            b = propagate(lambda b_, t: b_ + t, b, out["bphi"])
        out["zx_est"] = propagate(
            lambda a_, b_: -np.linalg.solve(symmetric(a_), b_.T), a_est, b
        )
        zx = out["zx_est"].fine
        rho = max(
            rho, a_bar * np.abs(z).sum(), a_bar * np.abs(zx).sum(axis=0).max() + bar(b)
        )
        out |= {"z": z, "b": b, "zx": zx}
    out["rho"] = rho
    return out


def groups(case: Case, lam, terms: dict, wi=None, sa=None) -> dict:
    """Eq. a3's groups k = 3, 2, 1, 0, each [x, y, z], of D_xyz E at the
    weights wi plus sum_r w_r D_xyz,eps E_r at sa = (ws, z, z^x), either
    left out when None; `terms` eq. exyz's at the matching relaxed density,
    wi's densities plus ws's along z."""
    n, nmo = case.n, case.nmo
    ws, z, zx = sa if sa is not None else (None, None, None)
    # k = 3: eq. exyz at the relaxed density less 2 <F[I^(xy)], tau^z>,
    # which counts in k = 2 (docs/casscf_cubic.md, "The decisions").
    out = {
        "e3": propagate(
            lambda *t: sum(t), *(v for k, v in terms.items() if k != "fock_second")
        )
    }
    # k = 2: e^xy at d^z = dd_I . lam^z + d2d_SA(z, lam^z) + dd_SA . z^z,
    # and the moved term.
    e2 = []
    for k in range(n):
        jets = [case.density_jet(wi, [lam[:, k]])] if wi is not None else []
        if sa is not None:
            jets += [
                case.density_jet(ws, [z, lam[:, k]]),
                case.density_jet(ws, [zx[:, k]]),
            ]
        e2.append(propagate(lambda *v: case.exy(unflat(sum(v), nmo)), *jets))
    out["e2"] = propagate(
        lambda b, moved: splits(np.moveaxis(b, 0, 2)) + moved,
        gather(e2),
        terms["fock_second"],
    )
    # k = 1: lam^x . (A_I^z + T^z(z, ., .)) lam^y + z^x . A^z lam^y + z^y . A^z lam^x.
    pieces = []
    if wi is not None:
        pieces.append(
            gather([case.gradient_jet(wi, [lam[:, y]], ints=case.ix) for y in range(n)])
        )
    if sa is not None:
        pieces.append(
            gather([case.gradient_jet(ws, [lam[:, y]], ints=case.ix) for y in range(n)])
        )
        pieces.append(
            gather(
                [case.gradient_jet(ws, [z, lam[:, y]], ints=case.ix) for y in range(n)]
            )
        )

    def k1(*p):  # each [y, z, p]
        b = 0.0
        if wi is not None:
            b = np.einsum("px,yzp->xyz", lam, p[0])
        if sa is not None:
            asa, tz = p[-2:]
            b = b + np.einsum("px,yzp->xyz", lam, tz)
            zl = np.einsum("px,yzp->xyz", zx, asa)
            b = b + zl + np.einsum("yxz->xyz", zl)
        return splits(b)

    out["e1"] = propagate(k1, *pieces)

    # k = 0: T_I(lam^x, lam^y, lam^z) + Q(z, lam^x, lam^y, lam^z)
    #        + sum (xy|z) T_SA(z^z, lam^x, lam^y).
    def zero(x, y):
        ests = []
        if wi is not None:
            ests.append(case.gradient_jet(wi, [lam[:, x], lam[:, y]], against=lam))
        if sa is not None:
            ests.append(case.gradient_jet(ws, [lam[:, x], lam[:, y]], against=zx))
            ests.append(case.gradient_jet(ws, [z, lam[:, x], lam[:, y]], against=lam))
        return gather(ests)

    cells = pair_symmetric(n, zero)  # [x, y, piece, z]

    def k0(c):
        out_ = c[:, :, 0] if wi is not None else 0.0
        if sa is not None:
            out_ = out_ + c[:, :, -1] + splits(c[:, :, -2])
        return out_

    out["e0"] = propagate(k0, cells)
    return out


def total(parts: dict, keys) -> Est:
    return propagate(lambda *g: sum(g), *(parts[k] for k in keys))


# Eq. elim's three terms, apart.
ELIMINATION = ("elim_second", "elim_block", "elim_diagonal")


def perms(t: np.ndarray) -> np.ndarray:
    return sum(np.transpose(t, p) for p in itertools.permutations(range(3)))


def elimination(case: Case, blk: dict) -> dict:
    """Eq. elim at the block's differences, each [x, y, z]: the second-order
    coupling's splits[2 H^xy_Is H^z_Is / (E_I - E_s)], the block's
    perms[H^x_Is H^y_ss' H^z_s'I / gaps] and the diagonal's
    -perms[H^x_II H^y_Is H^z_sI / gap^2]."""
    at = case.block.index(case.root)
    rows = [case.block.index(s) for s in case.others]
    gap = blk["gap"]

    def second(hxy, hx):
        return splits(2 * np.einsum("sxy,sz,s->xyz", hxy, hx[at, rows], 1 / gap))

    def block(hx):
        side = hx[at, rows] / gap[:, None]  # [s, x]
        inner = hx[np.ix_(rows, rows)]  # [s, s', y]
        return perms(np.einsum("sx,sty,tz->xyz", side, inner, side))

    def diagonal(hx):
        side = hx[at, rows] / gap[:, None]
        return -perms(np.einsum("x,sy,sz->xyz", hx[at, at], side, side))

    hx, hxy = blk["block_h_x"], blk["block_h_xy"]
    return {
        "elim_second": propagate(second, hxy, hx),
        "elim_block": propagate(block, hx),
        "elim_diagonal": propagate(diagonal, hx),
    }


# --- check (a): the difference of the analytic Hessian ----------------------------


def analytic_hessian(case: Case, point: hp.Point) -> np.ndarray:
    """`casscf_hessian_prototype.py`'s fixed-weight Hessian of the root at a
    solution, n x n, with its eliminated pairs' 2 H^x_Is H^y_Is / (E_I - E_s)
    as that file's case_run adds them."""
    m, root = case.model, case.root
    point.derivatives()
    wd = case.w_sa
    a = point.hessian(wd)
    gx = np.array([point.gx_of(m.one_hot(s)) for s in range(m.nroots)])
    e2 = []
    for s in range(m.nroots):
        d, g = m.weighted_rdms(point.cs, m.one_hot(s))
        e2.append(
            hp.widen(
                hp.exy_terms(point, d, g)["exy"] + point.geom.enuc2,
                hp.exf_terms(point, d),
            )
        )
    h = hp.fixed_weight_hessian(point, m, wd, gx, np.array(e2), a, root, case.n + 3)
    h = h[: case.n, : case.n]
    if case.others:
        lam = -np.linalg.solve(
            a, np.einsum("r,rxp->xp", np.diag(wd), gx[:, : case.n]).T
        )
        energies = np.diag(point.hmat())
        for s in case.others:
            hrs = np.array([point.hmat(ints=i)[root, s] for i in point.ix[: case.n]])
            coupling = hrs + point.gradient(m.one_hot(root, s)) @ lam
            h = h + 2 * np.outer(coupling, coupling) / (energies[root] - energies[s])
    return h


def hessian_difference(case: Case, inv_norm: float, jac=None, hessian=None) -> Est:
    """d/dz of the analytic Hessian (`analytic_hessian`, or `hessian`) at
    the solutions at x0 + s e_z: Newton on the case's F from the point with
    the Jacobian `jac` (A by default)."""
    m = case.model
    jac = case.ref.hessian(case.w_sa) if jac is None else jac
    hessian = analytic_hessian if hessian is None else hessian

    def at(delta):
        geom = case.at(delta, 2)
        point = hp.newton(case.solver, geom, case.c, case.v, jac, POLISH_GRADIENT)
        overlap = np.abs(np.diag(point.cs.T @ case.ref.cs))
        assert overlap.min() > 0.9, ("a root changed", overlap)
        for r in range(m.nroots):
            if point.cs[:, r] @ case.ref.cs[:, r] < 0:
                point.v[:, r] *= -1
        return hessian(case, hp.Point(m, geom, point.c, point.v))

    # One solve's error: J^-1 times the tolerance, at the Hessian's scale.
    noise = inv_norm * POLISH_GRADIENT * 10
    ests = [
        ladder(lambda s, z=z: at(s[0] * case.unit(z)), [HESSIAN_STEP], noise=noise)
        for z in range(case.n)
    ]
    est = gather(ests)  # [z, x, y]
    return Est(
        np.moveaxis(est.fine, 0, 2),
        np.moveaxis(est.coarse, 0, 2),
        est.rounding,
        est.ratio,
    )


# --- dynamic weights: eqs. dw and bdw ----------------------------------------------


def sech2_third(e, beta) -> np.ndarray:
    """W'''_rstu = d3 w_r / dE_s dE_t dE_u of the sech^2 weights, analytic:
    Faa di Bruno over w = x / S, x_k = sech^2(beta (E_k - E_0)), as
    `hp.sech2_derivatives` takes W' and W''."""
    e = np.asarray(e)
    n = len(e)
    y = beta * (e - e[0])
    x, t = 1.0 / np.cosh(y) ** 2, np.tanh(y)
    f1, f2 = -2 * x * t, 4 * x * t**2 - 2 * x**2
    f3 = -8 * x * t**3 + 16 * x**2 * t
    p = np.eye(n)
    p[:, 0] -= 1.0  # P_ks = d(E_k - E_0)/dE_s
    s, i = x.sum(), np.eye(n)
    d1 = i / s - x[:, None] / s**2  # dw_r / dx_k
    d2 = -(i[:, :, None] + i[:, None, :]) / s**2 + 2 * x[:, None, None] / s**3
    d3 = (
        2 * (i[:, :, None, None] + i[:, None, :, None] + i[:, None, None, :]) / s**3
        - 6 * x[:, None, None, None] / s**4
    )
    j1 = beta * f1[:, None] * p
    j2 = beta**2 * f2[:, None, None] * p[:, :, None] * p[:, None, :]
    j3 = beta**3 * f3[:, None, None, None] * np.einsum("ks,kt,ku->kstu", p, p, p)
    mixed = np.einsum("rkl,kst,lu->rstu", d2, j2, j1)
    return (
        np.einsum("rklm,ks,lt,mu->rstu", d3, j1, j1, j1)
        + mixed
        + mixed.transpose(0, 1, 3, 2)
        + np.einsum("rtus->rstu", mixed)
        + np.einsum("rk,kstu->rstu", d1, j3)
    )


def dynamic_hessian(case: Case, point: hp.Point) -> np.ndarray:
    """`casscf_hessian_prototype.py`'s dynamically weighted Hessian of the
    root at a solution over the coordinates, its case_run's assembly: the
    mix v = e_I + u, z's densities, the W' and W'' corrections."""
    m, n = case.model, case.n
    point.derivatives()
    ix = point.ix[:n]
    mult = hp.multipliers(case.solver, point, case.root)
    w, g, v, z, w1, w2 = (mult[k] for k in ("w", "g", "v", "z", "w1", "w2"))
    wd = np.diag(w)
    hots = [m.one_hot(s) for s in range(m.nroots)]
    e1 = np.array([point.e1(h)[:n] for h in hots])
    gx = np.array([[point.gradient(h, ints=i) for i in ix] for h in hots])
    fx = np.einsum("r,rxp->xp", w, gx) + np.einsum("rs,pr,sx->xp", w1, g, e1)
    lam = -np.linalg.solve(mult["a"] + g @ w1 @ g.T, fx.T)
    av = g.T @ z
    zgx = np.einsum("rxp,p->rx", gx, z)
    hz = np.array([point.hvp(h, z) for h in hots]).T
    e2 = np.array(
        [
            hp.exy_terms(point, *m.weighted_rdms(point.cs, h))["exy"] + point.geom.enuc2
            for h in hots
        ]
    )
    dz, gz, _ = hp.z_densities(point, wd, z)
    lxy = np.einsum("s,sxy->xy", v, e2) + hp.exy_terms(point, dz, gz)["exy"]
    lxy = lxy + np.einsum("rs,sx,ry->xy", w1, e1, zgx)
    lxy = lxy + np.einsum("rs,sy,rx->xy", w1, e1, zgx)
    lxy = lxy + np.einsum("rst,r,sx,ty->xy", w2, av, e1, e1)
    lxl = np.einsum("s,sxp->xp", v, gx)
    lxl = lxl + np.array([point.hvp(wd, z, ints=i) for i in ix])
    lxl = lxl + np.einsum("rs,sx,pr->xp", w1, e1, hz)
    lxl = lxl + np.einsum("rs,rx,ps->xp", w1, zgx, g)
    lxl = lxl + np.einsum("rst,r,sx,pt->xp", w2, av, e1, g)
    lll = hp.third_action(point, wd, z, lam)
    for s, h in enumerate(hots):
        lll = lll + v[s] * (
            lam.T @ np.array([point.hvp(h, lam[:, k]) for k in range(n)]).T
        )
    lg, lhz = lam.T @ g, lam.T @ hz
    lll = lll + np.einsum("rs,xs,yr->xy", w1, lg, lhz)
    lll = lll + np.einsum("rs,ys,xr->xy", w1, lg, lhz)
    lll = lll + np.einsum("rst,r,xs,yt->xy", w2, av, lg, lg)
    mixed = lxl @ lam
    return lxy + mixed + mixed.T + lll


def dynamic_cubic(case: Case, conn) -> dict:
    """Eq. dw at the point: lambda^x (J), z (J^T), b^x by eq. bdw, z^x_0 and
    z^x by Woodbury, each root's path scalars D_x E_s, D_xy E_s, D_xyz E_s,
    a_r, a_{r,x}, a_{r,xy}, the weights' jets w^x, w^xy, w^xyz, u and u^x,
    eq. dw's four terms apart, the W'' and W''' terms of their sum, and
    E^xyz. D_xyz E_s and sum_r w_r a_{r,xyz} are eq. a3's groups (`groups`)
    at the root's weights, and at the converged ones along z, z^x."""
    m, ref, n, root = case.model, case.ref, case.n, case.root
    hots = [m.one_hot(s) for s in range(m.nroots)]
    w = m.weights
    w1, w2 = hp.sech2_derivatives(case.energies, case.beta)
    w3 = sech2_third(case.energies, case.beta)
    # W''' against the difference of the analytic W''.
    est = gather(
        [
            ladder(
                lambda q, u=u: hp.sech2_derivatives(
                    case.energies + q[0] * np.eye(m.nroots)[u], case.beta
                )[1],
                [1e-3 / case.beta],
            )
            for u in range(m.nroots)
        ]
    )  # [u, r, s, t]
    w3_off = float(np.abs(np.moveaxis(est.fine, 0, 3) - w3).max())
    w3_check = {"off": w3_off, "bar": 2 * bar(est)}
    a_est = operator(case)
    a = symmetric(a_est.fine)
    a_bar = bar(a_est)
    g = np.array([ref.gradient(h) for h in hots]).T  # [p, r]
    e1 = np.array([ref.e1(h)[:n] for h in hots])  # [s, x]
    gx = np.array([[ref.gradient(h, ints=i) for i in case.ix] for h in hots])
    jac = a + g @ w1 @ g.T
    fx = np.einsum("r,rxp->xp", w, gx) + np.einsum("rs,pr,sx->xp", w1, g, e1)
    lam = -np.linalg.solve(jac, fx.T)  # [p, x]
    z_est = propagate(
        lambda a_: -np.linalg.solve((symmetric(a_) + g @ w1 @ g.T).T, g[:, root]),
        a_est,
    )
    z = z_est.fine
    av = g.T @ z  # a_r = z . g_r
    u = w1.T @ av
    v = np.eye(m.nroots)[root] + u

    def woodbury(a_, b_):
        """z^x_0 = -A^-1 b^x and z^x = z^x_0 - Y W'^T (1 + M W'^T)^-1 G^T z^x_0."""
        a_ = symmetric(a_)
        z0 = -np.linalg.solve(a_, b_.T)
        y = np.linalg.solve(a_, g)
        mid = np.linalg.solve(np.eye(m.nroots) + g.T @ y @ w1.T, g.T @ z0)
        return {"zx0": z0, "zx": z0 - y @ (w1.T @ mid)}

    # The jets, each root's: A_s lambda^x, A_s z, A_s^x z, T_s(z, lambda^x, .).
    t1 = time.time()
    asl = gather(
        [gather([case.gradient_jet(h, [lam[:, x]]) for x in range(n)]) for h in hots]
    )
    hz = gather([case.gradient_jet(h, [z]) for h in hots])
    axz = gather([case.gradient_jet(h, [z], ints=case.ix) for h in hots])
    tzl = gather(
        [gather([case.gradient_jet(h, [z, lam[:, x]]) for x in range(n)]) for h in hots]
    )
    # e_s^xy and z . G_s^xy: the Hessian's E_xy at the root's densities and
    # at their derivative along z.
    exy = exact([case.exy(case.densities(h)) for h in hots])
    zexy = exact([case.exy(case.z_density(h, z)) for h in hots])
    print(f"  the jets in {time.time() - t1:.0f} s", flush=True)
    de_x = e1 + g.T @ lam  # D_x E_s
    w_x = w1 @ de_x

    def second(asl_, hz_, axz_, tzl_, exy_, zexy_):
        ghat = gx + asl_  # the gradient's D_x
        gxl = np.einsum("sxp,py->sxy", gx, lam)
        de_xy = (
            exy_ + gxl + gxl.transpose(0, 2, 1) + np.einsum("px,syp->sxy", lam, asl_)
        )
        zg = ghat @ z  # [s, x]
        u_x = np.einsum("rx,rs->sx", zg, w1) + np.einsum("r,rst,tx->sx", av, w2, de_x)
        b = (
            np.einsum("s,sxp->xp", v, ghat)
            + np.einsum("r,rxp->xp", w, axz_ + tzl_)
            + np.einsum("rx,rp->xp", w_x, hz_)
            + np.einsum("sx,ps->xp", u_x, g)
        )
        zx = woodbury(a, b)["zx"]
        azl = axz_ @ lam  # z . A_s^x lambda^y
        zgxy = (
            zexy_ + azl + azl.transpose(0, 2, 1) + np.einsum("sxp,py->sxy", tzl_, lam)
        )
        zxg = np.einsum("px,syp->sxy", zx, ghat)
        w_xy = np.einsum("rs,sxy->rxy", w1, de_xy) + np.einsum(
            "rst,sx,ty->rxy", w2, de_x, de_x
        )
        return {
            "de_xy": de_xy,
            "a_x": zg + g.T @ zx,
            "a_xy": zgxy + zxg + zxg.transpose(0, 2, 1),
            "w_xy": w_xy,
            "u_x": u_x,
            "b": b,
        }

    order2 = propagate(second, asl, hz, axz, tzl, exy, zexy)
    b = order2.pop("b")
    zx_ests = propagate(woodbury, a_est, b)
    zx = zx_ests["zx"].fine
    direct = -np.linalg.solve(jac.T, b.fine.T)
    woodbury_off = float(np.abs(zx - direct).max() / np.abs(direct).max())

    # D_xyz E_s at each root's density, and sum_r w_r a_{r,xyz} at z's.
    t1 = time.time()
    dens = [case.densities(h) for h in hots] + [case.z_density(case.w_sa, z)]
    points = skeleton_geometries(case, dens)
    terms = exyz_terms(case, dens, points, conn)
    del points
    print(
        f"  eq. exyz at {len(dens)} densities in {time.time() - t1:.0f} s", flush=True
    )
    t1 = time.time()
    keys = ("e3", "e2", "e1", "e0")
    d3 = gather(
        [total(groups(case, lam, terms[s], wi=h), keys) for s, h in enumerate(hots)]
    )
    t2 = total(groups(case, lam, terms[-1], sa=(case.w_sa, z, zx)), keys)
    print(f"  the groups in {time.time() - t1:.0f} s", flush=True)

    def third(d3_, t2_, de_xy, a_x, a_xy, w_xy):
        two = splits(np.einsum("rst,sxy,tz->rxyz", w2, de_xy, de_x))
        three = np.einsum("rstu,sx,ty,uz->rxyz", w3, de_x, de_x, de_x)
        w_xyz = np.einsum("rs,sxyz->rxyz", w1, d3_) + two + three
        pair = np.einsum("rst,sx,ty->rxy", w2, de_x, de_x)
        out = {
            "dw_d": d3_[root],
            "dw_a": t2_,
            "dw_splits": splits(
                np.einsum("rz,rxy->xyz", w_x, a_xy)
                + np.einsum("rxy,rz->xyz", w_xy, a_x)
            ),
            "dw_w": np.einsum("r,rxyz->xyz", av, w_xyz),
            "dw_w2": splits(np.einsum("rxy,rz->xyz", pair, a_x))
            + np.einsum("r,rxyz->xyz", av, two),
            "dw_w3": np.einsum("r,rxyz->xyz", av, three),
            "w_xyz": w_xyz,
        }
        out["cubic"] = out["dw_d"] + out["dw_a"] + out["dw_splits"] + out["dw_w"]
        return out

    top = propagate(
        third, d3, t2, *(order2[k] for k in ("de_xy", "a_x", "a_xy", "w_xy"))
    )
    arrays = {
        "w1": exact(w1),
        "w2": exact(w2),
        "w3": exact(w3),
        "de_x": exact(de_x),
        "de_xy": order2["de_xy"],
        "de_xyz": d3,
        "a_r": exact(av),
        "a_x": order2["a_x"],
        "a_xy": order2["a_xy"],
        "w_x": exact(w_x),
        "w_xy": order2["w_xy"],
        "w_xyz": top.pop("w_xyz"),
        "u": exact(u),
        "u_x": order2["u_x"],
    } | top
    rho = a_bar * max(
        np.abs(lam).sum(axis=0).max(),
        np.abs(z).sum(),
        np.abs(zx).sum(axis=0).max() + bar(b),
    )
    spread = solve_spread(case, jac, g, lam, z, w1, w2, w3, de_x, av, asl, b)
    return {
        "arrays": arrays,
        "solve_bars": spread["bars"],
        "adjoint_off": spread["adjoint_off"],
        "lambda": lam,
        "z": z_est,
        "b": b,
        "zx0": zx_ests["zx0"],
        "zx": zx_ests["zx"],
        "jac": jac,
        "a_inv_norm": 1 / float(np.linalg.eigvalsh(a)[0]),
        "j_inv_norm": 1 / float(np.linalg.svd(jac, compute_uv=False)[-1]),
        "rho": rho,
        "checks": {"w3_vs_difference": w3_check},
        "woodbury_off": woodbury_off,
    }


# The re-solve's spread (#6893). The point is re-converged on every run, to
# max |F| < POLISH_GRADIENT, so a run's point sits within
#   d_kappa = ||J^-1||_2 sqrt(npar) POLISH_GRADIENT
# of the solution (F = J d_kappa to first order), and each root's energy,
# not stationary alone at SA weights, within
#   d_E_s = ||g_s||_2 d_kappa + EVALUATION |E_s|,
# the second term its evaluation's rounding (|E| ~ 112 hartree). The arrays
# whose bar is a closed form's (EVALUATION of their size) but which move
# with the point by more carry `solve_bar`, |dv/dE| d_E and |dv/dkappa|
# d_kappa elementwise, its largest element:
# - W', W'', W''' (functions of the energies alone): sum_s |W''_{..s}| d_E_s,
#   sum_s |W'''_{..s}| d_E_s, and sum_s |W''''_{..s}| d_E_s, W'''' the
#   Richardson difference of W''' (its value plus its bar).
# - D_x E_s = e1_s + g_s . lambda^x: d(e1_s + g_s . lambda^x) = ghat_s .
#   d_kappa + g_s . d_lambda^x, ghat_s = G_s^x + H_s lambda^x (the gradient's
#   D_x), and d_lambda^x = -J^-1 (D_x J) d_kappa makes g_s . d_lambda^x =
#   (D_x J^T z_s) . d_kappa with z_s = -J^-T g_s: eq. bdw's right side
#   for z_s without its e_root term (`adjoint_rhs`, held to b^x at the
#   root). So |d D_x E_s| <= (||ghat_s,x||_2 + ||D_x J^T z_s||_2) d_kappa.
# - w^x = W' D_x E: sum_t (sum_s |W''_rts| d_E_s) |D_x E_t| + |W'_rt| d D_x E_t.
# - eq. dw's W''' term sum_r a_r W'''_rstu D_x E_s D_y E_t D_z E_u: the
#   same product rule over W''' and the three D E (a_r's spread is not
#   propagated: it moves with z, held under its closed-form bar).
# The device tests read `error_bar`, at the committed point with no
# re-solve; the generator's rerun adds both runs' `solve_bar`.
SOLVE_SPREAD = ("w1", "w2", "w3", "de_x", "w_x", "dw_w3")


def solve_spread(case: Case, jac, g, lam, z, w1, w2, w3, de_x, av, asl, b) -> dict:
    m, n, root = case.model, case.n, case.root
    hots = [m.one_hot(s) for s in range(m.nroots)]
    w = m.weights
    gx = np.array([[case.ref.gradient(h, ints=i) for i in case.ix] for h in hots])
    ghat = gx + asl.fine  # [s, x, p]
    w_x = w1 @ de_x

    def adjoint_rhs(zs):
        """D_x J^T zs [x, p]: eq. bdw's b^x for zs, its e_root term left out."""
        hz = np.array([case.gradient_jet(h, [zs]).fine for h in hots])
        axz = np.array([case.gradient_jet(h, [zs], ints=case.ix).fine for h in hots])
        tzl = np.array(
            [
                [case.gradient_jet(h, [zs, lam[:, x]]).fine for x in range(n)]
                for h in hots
            ]
        )
        a_s = g.T @ zs
        u_x = np.einsum("rx,rs->sx", ghat @ zs, w1) + np.einsum(
            "r,rst,tx->sx", a_s, w2, de_x
        )
        return (
            np.einsum("s,sxp->xp", w1.T @ a_s, ghat)
            + np.einsum("r,rxp->xp", w, axz + tzl)
            + np.einsum("rx,rp->xp", w_x, hz)
            + np.einsum("sx,ps->xp", u_x, g)
        )

    d_kappa = (
        np.linalg.norm(np.linalg.inv(jac), 2) * math.sqrt(m.npar) * POLISH_GRADIENT
    )
    d_e = np.linalg.norm(g, axis=0) * d_kappa + EVALUATION * np.abs(case.energies)
    adjoint_off = 0.0
    d_dex = np.zeros_like(de_x)
    for s in range(m.nroots):
        zs = -np.linalg.solve(jac.T, g[:, s])
        rhs = adjoint_rhs(zs)
        if s == root:
            adjoint_off = float(np.abs(rhs + ghat[root] - b.fine).max())
        d_dex[s] = (
            np.linalg.norm(ghat[s], axis=1) + np.linalg.norm(rhs, axis=1)
        ) * d_kappa
    w4 = gather(
        [
            ladder(
                lambda q, u=u: sech2_third(
                    case.energies + q[0] * np.eye(m.nroots)[u], case.beta
                ),
                [1e-3 / case.beta],
            )
            for u in range(m.nroots)
        ]
    )  # [u, r, s, t, v]
    w4 = np.moveaxis(np.abs(w4.fine) + bar(w4), 0, 4)
    d_w1 = np.abs(w2) @ d_e
    d_w2 = np.abs(w3) @ d_e
    d_w3 = w4 @ d_e
    d_wx = d_w1 @ np.abs(de_x) + np.abs(w1) @ d_dex
    big, d_big, a3 = np.abs(de_x), d_dex, np.abs(w3)
    d_three = (
        np.einsum("rstu,sx,ty,uz->rxyz", d_w3, big, big, big)
        + np.einsum("rstu,sx,ty,uz->rxyz", a3, d_big, big, big)
        + np.einsum("rstu,sx,ty,uz->rxyz", a3, big, d_big, big)
        + np.einsum("rstu,sx,ty,uz->rxyz", a3, big, big, d_big)
    )
    d_dw_w3 = np.einsum("r,rxyz->xyz", np.abs(av), d_three)
    bars = {
        "w1": d_w1,
        "w2": d_w2,
        "w3": d_w3,
        "de_x": d_dex,
        "w_x": d_wx,
        "dw_w3": d_dw_w3,
    }
    return {
        "bars": {k: float(v.max()) for k, v in bars.items()},
        "adjoint_off": adjoint_off,
        "d_kappa": d_kappa,
        "d_e": d_e,
    }


# --- writing -------------------------------------------------------------------


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(out, name, key, est: Est, stem=STEM) -> dict:
    """An array's entry; no error bar under one evaluation's rounding (a
    closed form's)."""
    value = np.asarray(est.fine)
    size = float(np.abs(value).max())
    entry = {"error_bar": max(bar(est), EVALUATION * max(size, 1.0)), "max_abs": size}
    if not math.isnan(est.ratio):
        entry["ratio"] = est.ratio
    if value.ndim == 0:
        entry["value"] = float(value)
    else:
        entry["file"] = sr.save(out, f"{stem}_{name}_{key}", value)
    return entry


def vectors(out, name, key, model, ref, lam, covector=False, stem=STEM) -> dict:
    """A parameter vector (or covector), one column a coordinate, in
    casscf_hessian.json's layouts."""
    to = sr.covector_out if covector else sr.vector_out
    cols = lam.T if lam.ndim == 2 else [lam]
    parts = sr.stack([to(model, ref, col) for col in cols])
    if lam.ndim == 1:
        parts = {k: v[..., 0] for k, v in parts.items()}
    return {
        f"{key}_{k}": sr.save(out, f"{stem}_{name}_{key}_{k}", v)
        for k, v in parts.items()
    }


def report(what, off, limit, gate=True) -> bool:
    good = off <= limit
    print(f"    {what}: {off:.2e} (bar {limit:.2e}) " + ("ok" if good else "FAIL"))
    return good or not gate


def run_case(spec, norms, out: pathlib.Path) -> tuple[dict, bool]:
    t0 = time.time()
    case = Case(spec, norms)
    m, n, name = case.model, case.n, spec["name"]
    rng = np.random.default_rng(SEED + len(name))
    print(
        f"{name}, root {case.root}: weights {m.weights}, {m.npar} parameters, "
        f"|F| {case.residual:.1e}",
        flush=True,
    )
    ok = True
    vecs, dens_act = random_inputs(case, rng, SEED + len(name))
    dens = (*m.full_rdms(*dens_act), dens_act[2])
    conn = connection(case)

    t1 = time.time()
    sol = solve(case)
    # A point committed without its CP columns (the mixed case) is held to
    # none: its lambda^x is checked through check (a) alone.
    lam_off = max(
        (
            float(np.abs(v - np.load(DATA / case.rec["arrays"][f"lambda_{k}"])).max())
            for k, v in sr.stack(
                [sr.vector_out(m, case.ref, col) for col in sol["lambda"].T]
            ).items()
            if f"lambda_{k}" in case.rec["arrays"]
        ),
        default=0.0,
    )
    print(
        f"  solves in {time.time() - t1:.0f} s: ||A^-1|| {sol['a_inv_norm']:.1f}, "
        f"A's bar {sol['a_bar']:.1e}, residual {sol['rho']:.1e}; lambda^x vs "
        f"{POINTS}'s {lam_off:.1e}",
        flush=True,
    )
    ok &= report("lambda^x against the committed CP columns", lam_off, 1e-8)
    blk = sol.get("block")
    if blk is not None:
        print(f"  block {case.block}, gaps {blk['gap']}", flush=True)
        ok &= report(
            "H^x_Is's difference vs the Hessian's analytic coupling",
            blk["check"]["off"],
            blk["check"]["bar"],
        )

    # The relaxed density, d_I + d_z.
    rel = case.densities(case.w_root)
    if m.nroots > 1:
        dz, gz, _ = case.z_density(case.w_sa, sol["z"])
        rel = (rel[0] + dz, rel[1] + gz, rel[2])

    t1 = time.time()
    points = skeleton_geometries(case, [dens, rel])
    terms_rand, terms_rel = exyz_terms(case, [dens, rel], points, conn)
    del points
    path_rand, path_rel = exyz_path(case, [dens, rel])
    print(f"  eq. exyz at two densities in {time.time() - t1:.0f} s", flush=True)
    checks = {}
    for what, terms, path in (
        ("random", terms_rand, path_rand),
        ("relaxed", terms_rel, path_rel),
    ):
        summed = propagate(lambda *t: sum(t), *terms.values())
        off = float(np.abs(summed.fine - path.fine).max())
        limit = 2 * (bar(summed) + bar(path))
        ok &= report(
            f"eq. exyz's terms vs the path's difference, {what} density", off, limit
        )
        checks[f"exyz_{what}"] = {"off": off, "bar": limit}

    t1 = time.time()
    rand, jet_checks = random_arrays(case, vecs, dens)
    print(f"  the random point's arrays in {time.time() - t1:.0f} s", flush=True)
    for key, c in jet_checks.items():
        ok &= report(f"{key} (eq. master's jets)", c["off"], c["bar"])
    checks |= jet_checks

    t1 = time.time()
    sa = (case.w_sa, sol["z"], sol["zx"]) if m.nroots > 1 else None
    grp = groups(case, sol["lambda"], terms_rel, case.w_root, sa)
    keys = ["e3", "e2", "e1", "e0"]
    if blk is not None:
        grp |= elimination(case, blk)
        keys += list(ELIMINATION)
    grp["cubic"] = total(grp, keys)
    print(f"  the groups in {time.time() - t1:.0f} s", flush=True)

    t1 = time.time()
    fd = hessian_difference(case, sol["a_inv_norm"])
    print(f"  the Hessian's difference in {time.time() - t1:.0f} s", flush=True)
    cubic = grp["cubic"].fine
    hmax = float(
        np.abs(analytic_hessian(case, hp.Point(m, case.ref.geom, case.c, case.v))).max()
    )
    znorm = float(np.linalg.norm(sol["z"]))
    residual_s = (
        3 * (sol["rho"] + case.residual) * sol["a_inv_norm"] * (2 + znorm) * hmax
    )
    off = float(np.abs(cubic - fd.fine).max())
    limit = 2 * (bar(fd) + bar(grp["cubic"])) + residual_s
    print(
        f"  max |E^xyz| {np.abs(cubic).max():.3f}, max |H| {hmax:.3f}, "
        f"S {residual_s:.1e}"
    )
    ok &= report(
        "check (a): E^xyz by eqs. ss and sa vs the Hessian's difference", off, limit
    )
    checks["cubic_vs_hessian_difference"] = {
        "off": off,
        "bar": limit,
        "difference_bar": bar(fd),
        "residual_term": residual_s,
    }
    if blk is not None:
        checks["coupling_vs_analytic"] = blk["check"]
        # Not gated: what eq. elim's terms are worth against check (a).
        less = cubic - sum(grp[k].fine for k in ELIMINATION)
        miss = float(np.abs(less - fd.fine).max())
        print(f"    without eq. elim's terms, check (a) misses by {miss:.1e} (printed)")
        checks["without_elimination_miss"] = miss
    # Not gated: implied by the Hessian's difference.
    asym = max(
        float(np.abs(cubic - np.transpose(cubic, p)).max())
        for p in itertools.permutations(range(3))
    )
    trans = float(np.abs(cubic.reshape(n, n, n // 3, 3).sum(axis=2)).max())
    print(f"    index symmetry {asym:.1e}, translation sum {trans:.1e} (printed)")
    checks["index_symmetry"], checks["translation_sum"] = asym, trans

    # Visibility: every separately coded term above VISIBLE error bars.
    arrays = {f"exyz_{k}": v for k, v in terms_rand.items()}
    arrays["exyz"] = path_rand
    arrays |= {f"relaxed_exyz_{k}": v for k, v in terms_rel.items()}
    arrays["relaxed_exyz"] = path_rel
    arrays |= rand
    arrays |= grp
    arrays["hessian_difference"] = fd
    if sol["b"] is not None:
        arrays["b"] = sol["b"]
    if blk is not None:
        arrays |= {k: blk[k] for k in ("block_h_x", "block_h_xy", "phi_x")}
        arrays["bphi"] = sol["bphi"]
    hidden = []
    for key, est in arrays.items():
        size = float(np.abs(est.fine).max())
        if size < VISIBLE * bar(est):
            hidden.append(key)
    print(f"  under {VISIBLE:.0f} error bars: {hidden or 'none'}")
    # Gated: eq. elim's three terms and eq. bphi each seen.
    for key in (*ELIMINATION, "bphi") if blk is not None else ():
        ok &= report(
            f"{VISIBLE:.0f} error bars of {key} vs its largest element",
            VISIBLE * bar(arrays[key]),
            float(np.abs(arrays[key].fine).max()),
        )

    entries = {
        key: record(out, name, key, est)
        for key, est in arrays.items()
        if key not in ("b", "bphi")
    }
    rec = {
        "name": name,
        "point": {
            "file": POINTS,
            "case": name,
            "c": case.rec["arrays"]["c"],
            "ci": case.rec["arrays"]["ci"],
            "sha256": {k: sha256(DATA / case.rec["arrays"][k]) for k in ("c", "ci")},
        },
        "root": case.root,
        "weights": list(m.weights),
        "energies": case.energies.tolist(),
        "n": n,
        "npar": m.npar,
        "residual": case.residual,
        "a_inv_norm": sol["a_inv_norm"],
        "solve_residual": sol["rho"],
        "residual_term": residual_s,
        "seed": SEED + len(name),
        "inputs": {
            **vectors(
                out,
                name,
                "random",
                m,
                case.ref,
                np.array([vecs[k] for k in ("a", "b", "c", "zeta")]).T,
            ),
            "gamma": sr.save(out, f"{STEM}_{name}_gamma", dens_act[0]),
            "gamma2": sr.save(out, f"{STEM}_{name}_gamma2", dens_act[1]),
            "omega": dens_act[2],
        },
        "vectors": vectors(out, name, "lambda", m, case.ref, sol["lambda"]),
        "arrays": entries,
        "checks": checks,
        "hidden": hidden,
    }
    if sol["b"] is not None:
        rec["vectors"] |= vectors(out, name, "z", m, case.ref, sol["z"])
        rec["vectors"] |= vectors(out, name, "zx", m, case.ref, sol["zx"])
        rec["z_error_bar"] = bar(sol["z_est"])
        rec["zx_error_bar"] = bar(sol["zx_est"])
        rec["vectors"] |= vectors(
            out, name, "b", m, case.ref, sol["b"].fine.T, covector=True
        )
        rec["b_error_bar"] = bar(sol["b"])
    if blk is not None:
        rec["block"] = case.block
        rec["gaps"] = blk["gap"].tolist()
        rec["vectors"] |= vectors(
            out,
            name,
            "b_without_bphi",
            m,
            case.ref,
            sol["b_without_bphi"].fine.T,
            covector=True,
        )
        rec["bphi_error_bar"] = bar(sol["bphi"])
        rec["bphi_max_abs"] = float(np.abs(sol["bphi"].fine).max())
    print(f"  {name} in {time.time() - t0:.0f} s", flush=True)
    return rec, ok


def run_dynamic(spec, out: pathlib.Path) -> tuple[dict, bool]:
    """A dynamically weighted case: dynamic_cubic, and check (a) against
    the difference of `dynamic_hessian`."""
    t0 = time.time()
    case = Case(spec, None)
    m, n, name, ref = case.model, case.n, spec["name"], case.ref
    print(
        f"{name}, root {case.root}: beta {case.beta}, weights {m.weights}, "
        f"{m.npar} parameters, |F| {case.residual:.1e}",
        flush=True,
    )
    ok = True
    t1 = time.time()
    res = dynamic_cubic(case, connection(case))
    arrays, checks = res["arrays"], res["checks"]
    print(f"  eq. dw in {time.time() - t1:.0f} s", flush=True)
    w3 = checks["w3_vs_difference"]
    ok &= report("W''' vs the difference of W''", w3["off"], w3["bar"])
    ok &= report("z^x by Woodbury vs the direct solve", res["woodbury_off"], 1e-10)
    checks["woodbury_vs_direct"] = {"off": res["woodbury_off"], "bar": 1e-10}
    # solve_spread's D_x J^T z at the root plus ghat_root is eq. bdw's b^x,
    # the same sums at the same values: one evaluation's rounding of b.
    adjoint_bar = EVALUATION * max(float(np.abs(res["b"].fine).max()), 1.0)
    ok &= report("D_x J^T z + ghat vs b^x", res["adjoint_off"], adjoint_bar)
    checks["adjoint_vs_b"] = {"off": res["adjoint_off"], "bar": adjoint_bar}
    print(
        "  the re-solve's spread: "
        + ", ".join(f"{k} {v:.1e}" for k, v in res["solve_bars"].items())
    )

    t1 = time.time()
    inv_norm = max(res["a_inv_norm"], res["j_inv_norm"])
    fd = hessian_difference(case, inv_norm, res["jac"], dynamic_hessian)
    print(f"  the Hessian's difference in {time.time() - t1:.0f} s", flush=True)
    cubic = arrays["cubic"].fine
    hmax = float(
        np.abs(dynamic_hessian(case, hp.Point(m, ref.geom, case.c, case.v))).max()
    )
    znorm = float(np.linalg.norm(res["z"].fine))
    residual_s = 3 * (res["rho"] + case.residual) * inv_norm * (2 + znorm) * hmax
    off = float(np.abs(cubic - fd.fine).max())
    limit = 2 * (bar(fd) + bar(arrays["cubic"])) + residual_s
    print(
        f"  max |E^xyz| {np.abs(cubic).max():.3f}, max |H| {hmax:.3f}, "
        f"S {residual_s:.1e}"
    )
    ok &= report("check (a): E^xyz by eq. dw vs the Hessian's difference", off, limit)
    checks["cubic_vs_hessian_difference"] = {
        "off": off,
        "bar": limit,
        "difference_bar": bar(fd),
        "residual_term": residual_s,
    }
    # Not gated: what W''' is worth against check (a).
    miss = float(np.abs(cubic - arrays["dw_w3"].fine - fd.fine).max())
    print(f"    with W''' = 0, check (a) misses by {miss:.1e} (printed)")
    checks["without_w3_miss"] = miss
    asym = max(
        float(np.abs(cubic - np.transpose(cubic, p)).max())
        for p in itertools.permutations(range(3))
    )
    trans = float(np.abs(cubic.reshape(n, n, n // 3, 3).sum(axis=2)).max())
    print(f"    index symmetry {asym:.1e}, translation sum {trans:.1e} (printed)")
    checks["index_symmetry"], checks["translation_sum"] = asym, trans
    arrays["hessian_difference"] = fd
    hidden = [
        key
        for key, est in arrays.items()
        if float(np.abs(est.fine).max()) < VISIBLE * bar(est)
    ]
    print(f"  under {VISIBLE:.0f} error bars: {hidden or 'none'}")

    def vec(key, lam, covector=False):
        return vectors(out, name, key, m, ref, lam, covector, stem=DW_STEM)

    # The point in the tree's AO order and normalization (as
    # casscf_nac_reference.tree_orbitals), and its roots.
    atoms = case.case["atoms"]
    shells = sr.pyscf_basis(case.case["basis"], {s for s, _ in atoms})
    norms = sr.molecule_reference().contraction_norms
    norms = np.array([d for s, _ in atoms for d in norms(shells[s])])
    c_tree = case.c[tree_rows(ref.geom.mol, atoms, shells), :] / norms[:, None]
    files = {
        "c": sr.save(out, f"{DW_STEM}_{name}_c", c_tree),
        "ci": sr.save(out, f"{DW_STEM}_{name}_ci", ref.cs),
    }
    rec = {
        "name": name,
        "beta": case.beta,
        "root": case.root,
        "weights": list(m.weights),
        "energies": case.energies.tolist(),
        "point": files | {"sha256": {k: sha256(out / f) for k, f in files.items()}},
        "nmo": case.nmo,
        "ncore": m.ncore,
        "ncas": m.ncas,
        "nelecas": list(m.nelecas),
        "ndet": m.ndet,
        "n": n,
        "npar": m.npar,
        "residual": case.residual,
        "a_inv_norm": res["a_inv_norm"],
        "j_inv_norm": res["j_inv_norm"],
        "solve_residual": res["rho"],
        "residual_term": residual_s,
        "vectors": vec("lambda", res["lambda"])
        | vec("z", res["z"].fine)
        | vec("zx0", res["zx0"].fine)
        | vec("zx", res["zx"].fine)
        | vec("b", res["b"].fine.T, covector=True),
        "z_error_bar": bar(res["z"]),
        "zx0_error_bar": bar(res["zx0"]),
        "zx_error_bar": bar(res["zx"]),
        "b_error_bar": bar(res["b"]),
        "arrays": {
            key: record(out, name, key, est, stem=DW_STEM)
            | ({"solve_bar": res["solve_bars"][key]} if key in SOLVE_SPREAD else {})
            for key, est in arrays.items()
        },
        "checks": checks,
        "hidden": hidden,
    }
    print(f"  {name} in {time.time() - t0:.0f} s", flush=True)
    return rec, ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DATA, help="directory")
    parser.add_argument("--case", action="append", help="only these cases")
    args = parser.parse_args()
    if args.case and args.out == DATA:
        raise SystemExit("a subset: pass --out, not the reference")
    symbols = {s for s, _ in sr.WATER_STRETCHED}
    shells = sr.pyscf_basis(sr.BASIS[1], symbols)
    contraction_norms = sr.molecule_reference().contraction_norms
    norms = np.array(
        [d for s, _ in sr.WATER_STRETCHED for d in contraction_norms(shells[s])]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    # As the prototype's main: PySCF's OpenMP over the CI's tiny strings is
    # all thread start-up; numpy's BLAS keeps OMP_NUM_THREADS.
    lib.num_threads(1)
    t0 = time.time()
    ok = True
    written = {STEM: [], DW_STEM: []}
    for stem, specs, run in (
        (STEM, CASES, lambda spec: run_case(spec, norms, args.out)),
        (DW_STEM, DW_CASES, lambda spec: run_dynamic(spec, args.out)),
    ):
        for spec in specs:
            if args.case and spec["name"] not in args.case:
                continue
            rec, good = run(spec)
            written[stem].append(rec)
            ok &= good
    if written[DW_STEM]:
        # Eq. dw's W'' and W''' terms each seen at one beta.
        for key in ("dw_w2", "dw_w3"):
            seen = max(
                c["arrays"][key]["max_abs"] / c["arrays"][key]["error_bar"]
                for c in written[DW_STEM]
            )
            ok &= report(
                f"{VISIBLE:.0f} vs {key}'s largest element over its error bar, "
                "the better beta",
                VISIBLE,
                seen,
            )
    if not ok:
        raise SystemExit("a check failed: nothing written")
    steps = {
        "geometry": GEOMETRY_STEP,
        "geometry_third": GEOMETRY_THIRD,
        "parameter": list(PARAMETER_STEPS),
        "polynomial": POLYNOMIAL_STEP,
        "hessian": HESSIAN_STEP,
    }
    descriptions = {
        STEM: "The CASSCF cubic's physical-point harness "
        '(docs/casscf_cubic.md, "The bars"): per case, at casscf_hessian.json\'s '
        "point, the prototype's per-term arrays at seeded random parameters and "
        "densities and at the converged point, each a Richardson difference with "
        "its error bar. Bohr, hartree; [x, y, z] at 3 atom + axis; vectors in "
        "casscf_hessian.json's layouts; '<f8' Fortran-order .npy beside this file",
        DW_STEM: "The CASSCF cubic's harness at dynamic weights "
        '(docs/casscf_cubic.md, "Dynamic weights"): per beta, at '
        "dw_casscf_derivatives.json's point, root 0, eq. dw's pieces (W', W'', "
        "W''', each root's path scalars, the weights' jets, u and u^x, b^x by "
        "eq. bdw, z^x_0 and z^x, the four terms apart and E^xyz) and check "
        "(a)'s Hessian difference along dw_casscf_hessian.json's first "
        "direction, each with its error bar (and, where a closed form's moves "
        "with the re-solved point by more, its solve_bar, which a rerun adds). "
        "Bohr, hartree; [r] or [s] a root, "
        "[x, y, z] at 3 atom + axis; vectors in casscf_hessian.json's layouts "
        "over the point's MO and CI bases; '<f8' Fortran-order .npy beside this "
        "file",
    }
    for stem, cases in written.items():
        if not cases:
            continue
        doc = {
            "description": descriptions[stem],
            "provenance": sr.provenance() | {"command": COMMAND},
            "steps": steps,
            "cases": cases,
        }
        manifest = args.out / f"{stem}.json"
        manifest.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {manifest} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
