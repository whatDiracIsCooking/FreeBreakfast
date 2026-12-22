#!/usr/bin/env python3
"""Write `docs/casscf_cubic.md`'s physical-point harness: the dense
prototype of the CASSCF cubic on a molecule's integrals, and its per-term
fixture, mcscf/gpu/tests/data/casscf_cubic.json and its arrays.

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
a seeded random density (gamma, Gamma, omega), no stationarity used:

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
z, b^x (eq. zx) and z^x; the groups k = 3, 2, 1, 0 (eq. a3's, k = 3 term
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import casscf_hessian_prototype as hp  # noqa: E402
import casscf_stretched_reference as sr  # noqa: E402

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


def propagate(fn, *ests: Est, rng=None) -> Est:
    """fn of the estimates' values: at R(h), at R(2h), and three times its
    move when each input moves by its rounding bound (seeded signs)."""
    rng = np.random.default_rng(SEED) if rng is None else rng
    fine = fn(*(e.fine for e in ests))
    coarse = fn(*(e.coarse for e in ests))
    moved = fn(
        *(e.fine + e.rounding * rng.choice((-1.0, 1.0), np.shape(e.fine)) for e in ests)
    )
    ratios = [e.ratio for e in ests if not math.isnan(e.ratio)]
    return Est(
        fine,
        coarse,
        3 * float(np.abs(moved - fine).max()),
        max(ratios) if ratios else float("nan"),
    )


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
    """Sum over (xy|z) of b[pair, pair, single]: b[y,z,x] + b[x,z,y] + b[x,y,z]."""
    return np.einsum("yzx->xyz", b) + np.einsum("xzy->xyz", b) + b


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
    """A point of POINTS rebuilt: the prototype's Model and Point at the
    committed C and roots, the weight sets, and the path."""

    def __init__(self, spec, norms):
        doc = json.loads((DATA / POINTS).read_text())
        rec = next(c for c in doc["cases"] if c["name"] == spec["name"])
        self.spec, self.rec, self.root = spec, rec, spec["root"]
        self.case = {**hp.WATER, "name": spec["name"], "weights": rec["weights"]}
        self.x0 = np.array([r for _, r in self.case["atoms"]], dtype=float)
        geom = hp.Geometry(self.case, self.x0, 2)
        m = hp.Model(self.case, geom.nao, geom.mol.nelectron, rec["weights"])
        m.equal = not m.thetas  # casscf_stretched_reference's layouts
        self.model, self.n, self.nmo = m, geom.n, geom.nao
        self.c = np.load(DATA / rec["arrays"]["c"]) * norms[:, None]
        self.v = sr.fixture_basis(m, np.load(DATA / rec["arrays"]["ci"]))
        self.ref = hp.Point(m, geom, self.c, self.v)
        self.ref.derivatives()
        self.ix = self.ref.ix[: self.n]
        self.w_root = m.one_hot(self.root)
        self.w_sa = np.diag(m.weights)
        self.sets = {"root": self.w_root}
        if m.nroots > 1:
            self.sets["sa"] = self.w_sa
        self.residual = float(np.abs(self.ref.gradient(self.w_sa)).max())
        assert self.residual < 1e-11, ("the committed point's |F|", self.residual)
        self.energies = np.diag(self.ref.hmat())
        assert np.abs(self.energies - rec["energies"]).max() < 1e-9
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

    def densities(self, w, lam):
        """The weighted densities of E at lam: the roots' at V e^Omega, then
        e^K on every index."""
        m = self.model
        u, y = self.ref.rotated(lam)
        g1, g2, n0 = m.active_rdms(y[:, : m.nroots], w)
        return transformed((*m.full_rdms(g1, g2, n0), n0), u)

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


def skeleton_geometries(case: Case) -> dict:
    """The fixed-C Points at x0 +- m h e_z, m = 1, 2, 4 (the skeleton's and
    S^xyz's differences), keyed by the displacement."""
    out = {}
    for z in range(case.n):
        for m in (1, 2, 4):
            for s in (1, -1):
                key = (z, s * m)
                pt = hp.Point(
                    case.model,
                    case.at(s * m * GEOMETRY_STEP * case.unit(z), 2),
                    case.c,
                    case.v,
                )
                pt.derivatives()
                out[key] = pt
    return out


def from_points(points, z, fn):
    """fn of the fixed-C Point at s h e_z, for ladder's s."""

    def f(s):
        return fn(points[z, int(round(s[0] / GEOMETRY_STEP))])

    return ladder(f, [GEOMETRY_STEP])


def exyz_terms(case: Case, dens, points, conn) -> dict:
    """Eq. exyz at a density, term by term, each [x, y, z]."""
    ref, n, nmo = case.ref, case.n, case.nmo
    sx, s2, tau1, tau2 = conn
    d, g, w = dens
    eye = np.eye(nmo)
    one = (ref.hm, ref.gm)
    skel1 = list(zip(ref.hx, ref.gx, strict=True))

    def skel2(pt, dd):
        t = hp.exy_terms(pt, dd[0], dd[1])
        return t["one_electron"] + t["two_electron"] + dd[2] * pt.geom.enuc2

    def unit(t):
        s = np.linalg.norm(t)
        return t / s, s

    out = {}
    # <I^(xyz), d>: the skeleton second derivative at fixed C, differenced.
    out["skeleton"] = gather(
        [from_points(points, z, lambda pt: skel2(pt, dens)) for z in range(n)]
    )
    out["skeleton"] = Est(
        *(np.moveaxis(a, 0, 2) for a in out["skeleton"][:2]), *out["skeleton"][2:]
    )
    # 2 <F[I^(xy)], tau^z> = <I^(xy), d o tau^z>.
    b = []
    for z in range(n):
        t, s = unit(tau1[z])
        b.append(
            scaled(
                ladder(
                    lambda q, t=t: skel2(ref, transformed(dens, eye + q[0] * t)),
                    [POLYNOMIAL_STEP],
                ),
                s,
            )
        )
    b = gather(b)
    out["fock_second"] = propagate(lambda a: splits(np.moveaxis(a, 0, 2)), b)

    # 2 <F[I^(z)], tau^xy> = <I^(z), d o tau^xy>.
    def first(dd):
        return np.array([energy(i, dd) for i in skel1])

    def fock_first(x, y):
        t, s = unit(tau2[x, y])
        return scaled(
            ladder(
                lambda q: first(transformed(dens, eye + q[0] * t)), [POLYNOMIAL_STEP]
            ),
            s,
        )

    out["fock_first"] = propagate(splits, pair_symmetric(n, fock_first))

    # E2[I^(z); tau^x, tau^y].
    def twice_first(x, y):
        (tx, sx_), (ty, sy_) = unit(tau1[x]), unit(tau1[y])
        return scaled(
            ladder(
                lambda q: first(transformed(dens, eye + q[0] * tx + q[1] * ty)),
                [POLYNOMIAL_STEP] * 2,
            ),
            sx_ * sy_,
        )

    out["twice_first"] = propagate(splits, pair_symmetric(n, twice_first))

    # E2[I; tau^xy, tau^z].
    def twice_second(x, y):
        txy, sxy = unit(tau2[x, y])
        cells = []
        for z in range(n):
            tz, sz = unit(tau1[z])
            cells.append(
                scaled(
                    ladder(
                        lambda q, tz=tz: energy(
                            one, transformed(dens, eye + q[0] * txy + q[1] * tz)
                        ),
                        [POLYNOMIAL_STEP] * 2,
                    ),
                    sxy * sz,
                )
            )
        return gather(cells)

    out["twice_second"] = propagate(splits, pair_symmetric(n, twice_second))
    # 2 <F, tau^xyz>, S^xyz differenced, the rest of eq. tau3 exact.
    s3 = gather(
        [
            from_points(
                points,
                z,
                lambda pt: np.einsum(
                    "mp,xymn,nq->xypq", case.c, pt.geom.s2, case.c, optimize=True
                ),
            )
            for z in range(n)
        ]
    )
    fock = hp.fock(ref.hm, ref.gm, d, g)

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
        return 2 * np.einsum("pq,xyzpq->xyz", fock, t)

    out["third"] = propagate(tau3, s3)

    # E3[I; tau^x, tau^y, tau^z].
    cells = {}
    for x, y, z in itertools.combinations_with_replacement(range(n), 3):
        ts = [unit(tau1[i]) for i in (x, y, z)]
        cells[x, y, z] = scaled(
            ladder(
                lambda q, ts=ts: energy(
                    one,
                    transformed(
                        dens,
                        eye + sum(qi * t for qi, (t, _) in zip(q, ts, strict=True)),
                    ),
                ),
                [POLYNOMIAL_STEP] * 3,
            ),
            math.prod(s for _, s in ts),
        )
    out["thrice"] = gather(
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
    return out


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


def random_inputs(case: Case, rng):
    m = case.model
    vecs = {}
    for k in ("a", "b", "c", "zeta"):
        v = rng.standard_normal(m.npar)
        vecs[k] = v / np.linalg.norm(v)
    g1 = rng.standard_normal((m.ncas, m.ncas))
    g1 = 0.5 * (g1 + g1.T)
    g2 = hp.symmetrize_rdm2(rng.standard_normal((m.ncas,) * 4))
    n0 = float(rng.uniform(0.5, 1.5))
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


def solve(case: Case) -> dict:
    """A, lambda^x and, for a state average, z, b^x (eq. zx, with eq. bphi
    at an eliminated pair) and z^x; at an eliminated pair, block_path's."""
    m, ref, n = case.model, case.ref, case.n
    cols = [
        ladder(
            lambda s, j=j: ref.gradient(case.w_sa, s[0] * np.eye(m.npar)[j]),
            [PARAMETER_STEPS[0]],
            noise=EVALUATION,
        )
        for j in range(m.npar)
    ]
    a_est = gather(cols)  # [column, row]
    a = 0.5 * (a_est.fine + a_est.fine.T)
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
        z = -np.linalg.solve(a, ref.gradient(case.w_root))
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
        zx = -np.linalg.solve(a, b.fine.T)
        rho = max(
            rho, a_bar * np.abs(z).sum(), a_bar * np.abs(zx).sum(axis=0).max() + bar(b)
        )
        out |= {"z": z, "b": b, "zx": zx}
    out["rho"] = rho
    return out


def groups(case: Case, sol: dict, terms_rel: dict) -> dict:
    """Eq. a3's groups k = 3, 2, 1, 0, each [x, y, z]."""
    m, n = case.model, case.n
    lam, z, zx = sol["lambda"], sol["z"], sol["zx"]
    sa = m.nroots > 1
    wi, ws = case.w_root, case.w_sa
    # k = 3: eq. exyz at the relaxed density less 2 <F[I^(xy)], tau^z>,
    # which counts in k = 2 (docs/casscf_cubic.md, "The decisions").
    out = {
        "e3": propagate(
            lambda *t: sum(t), *(v for k, v in terms_rel.items() if k != "fock_second")
        )
    }
    # k = 2: e^xy at d^z = dd_I . lam^z + d2d_SA(z, lam^z) + dd_SA . z^z,
    # and the moved term.
    nmo = case.nmo
    e2 = []
    for k in range(n):
        jets = [case.density_jet(wi, [lam[:, k]])]
        if sa:
            jets += [
                case.density_jet(ws, [z, lam[:, k]]),
                case.density_jet(ws, [zx[:, k]]),
            ]
        e2.append(propagate(lambda *v: case.exy(unflat(sum(v), nmo)), *jets))
    out["e2"] = propagate(
        lambda b, moved: splits(np.moveaxis(b, 0, 2)) + moved,
        gather(e2),
        terms_rel["fock_second"],
    )
    # k = 1: lam^x . (A_I^z + T^z(z, ., .)) lam^y + z^x . A^z lam^y + z^y . A^z lam^x.
    a_root = gather(
        [case.gradient_jet(wi, [lam[:, y]], ints=case.ix) for y in range(n)]
    )
    pieces = [a_root]
    if sa:
        a_sa = gather(
            [case.gradient_jet(ws, [lam[:, y]], ints=case.ix) for y in range(n)]
        )
        t_z = gather(
            [case.gradient_jet(ws, [z, lam[:, y]], ints=case.ix) for y in range(n)]
        )
        pieces += [a_sa, t_z]

    def k1(ar, asa=None, tz=None):  # each [y, z, p]
        b = np.einsum("px,yzp->xyz", lam, ar)
        if asa is not None:
            b = b + np.einsum("px,yzp->xyz", lam, tz)
            zl = np.einsum("px,yzp->xyz", zx, asa)
            b = b + zl + np.einsum("yxz->xyz", zl)
        return splits(b)

    out["e1"] = propagate(k1, *pieces)

    # k = 0: T_I(lam^x, lam^y, lam^z) + Q(z, lam^x, lam^y, lam^z)
    #        + sum (xy|z) T_SA(z^z, lam^x, lam^y).
    def zero(x, y):
        ests = [case.gradient_jet(wi, [lam[:, x], lam[:, y]], against=lam)]
        if sa:
            ests.append(case.gradient_jet(ws, [lam[:, x], lam[:, y]], against=zx))
            ests.append(case.gradient_jet(ws, [z, lam[:, x], lam[:, y]], against=lam))
        return gather(ests)

    cells = pair_symmetric(n, zero)  # [x, y, piece, z]

    def k0(c):
        out_ = c[:, :, 0]
        if sa:
            out_ = out_ + c[:, :, 2] + splits(c[:, :, 1])
        return out_

    out["e0"] = propagate(k0, cells)
    keys = ["e3", "e2", "e1", "e0"]
    if "block" in sol:
        out |= elimination(case, sol["block"])
        keys += list(ELIMINATION)
    out["cubic"] = propagate(lambda *g: sum(g), *(out[k] for k in keys))
    return out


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


def hessian_difference(case: Case, a_inv_norm: float) -> Est:
    """d/dz of the analytic Hessian at the solutions at x0 + s e_z."""
    solver = hp.Solver(case.model)
    a = case.ref.hessian(case.w_sa)
    m = case.model

    def at(delta):
        geom = case.at(delta, 2)
        point = hp.newton(solver, geom, case.c, case.v, a, POLISH_GRADIENT)
        overlap = np.abs(np.diag(point.cs.T @ case.ref.cs))
        assert overlap.min() > 0.9, ("a root changed", overlap)
        for r in range(m.nroots):
            if point.cs[:, r] @ case.ref.cs[:, r] < 0:
                point.v[:, r] *= -1
        point = hp.Point(m, geom, point.c, point.v)
        return analytic_hessian(case, point)

    # One solve's error: A^-1 times the tolerance, at the Hessian's scale.
    noise = a_inv_norm * POLISH_GRADIENT * 10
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


# --- writing -------------------------------------------------------------------


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(out, name, key, est: Est) -> dict:
    value = np.asarray(est.fine)
    entry = {"error_bar": bar(est), "max_abs": float(np.abs(value).max())}
    if not math.isnan(est.ratio):
        entry["ratio"] = est.ratio
    if value.ndim == 0:
        entry["value"] = float(value)
    else:
        entry["file"] = sr.save(out, f"{STEM}_{name}_{key}", value)
    return entry


def vectors(out, name, key, model, ref, lam, covector=False) -> dict:
    """A parameter vector (or covector), one column a coordinate, in
    casscf_hessian.json's layouts."""
    to = sr.covector_out if covector else sr.vector_out
    cols = lam.T if lam.ndim == 2 else [lam]
    parts = sr.stack([to(model, ref, col) for col in cols])
    if lam.ndim == 1:
        parts = {k: v[..., 0] for k, v in parts.items()}
    return {
        f"{key}_{k}": sr.save(out, f"{STEM}_{name}_{key}_{k}", v)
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
    vecs, dens_act = random_inputs(case, rng)
    dens = (*m.full_rdms(*dens_act), dens_act[2])
    conn = connection(case)
    points = skeleton_geometries(case)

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
    rel = case.densities(case.w_root, np.zeros(m.npar))
    if m.nroots > 1:
        dz, gz, _ = hp.z_densities(case.ref, case.w_sa, sol["z"])
        rel = (rel[0] + dz, rel[1] + gz, rel[2])

    t1 = time.time()
    terms_rand = exyz_terms(case, dens, points, conn)
    terms_rel = exyz_terms(case, rel, points, conn)
    path_rand, path_rel = exyz_path(case, [dens, rel])
    print(f"  eq. exyz at two densities in {time.time() - t1:.0f} s", flush=True)
    checks = {}
    for what, terms, path in (
        ("random", terms_rand, path_rand),
        ("relaxed", terms_rel, path_rel),
    ):
        total = propagate(lambda *t: sum(t), *terms.values())
        off = float(np.abs(total.fine - path.fine).max())
        limit = 2 * (bar(total) + bar(path))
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
    grp = groups(case, sol, terms_rel)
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
    t0 = time.time()
    written, ok = [], True
    for spec in CASES:
        if args.case and spec["name"] not in args.case:
            continue
        rec, good = run_case(spec, norms, args.out)
        written.append(rec)
        ok &= good
    if not ok:
        raise SystemExit("a check failed: nothing written")
    doc = {
        "description": "The CASSCF cubic's physical-point harness "
        '(docs/casscf_cubic.md, "The bars"): per case, at casscf_hessian.json\'s '
        "point, the prototype's per-term arrays at seeded random parameters and "
        "densities and at the converged point, each a Richardson difference with "
        "its error bar. Bohr, hartree; [x, y, z] at 3 atom + axis; vectors in "
        "casscf_hessian.json's layouts; '<f8' Fortran-order .npy beside this file",
        "provenance": sr.provenance() | {"command": COMMAND},
        "steps": {
            "geometry": GEOMETRY_STEP,
            "geometry_third": GEOMETRY_THIRD,
            "parameter": list(PARAMETER_STEPS),
            "polynomial": POLYNOMIAL_STEP,
            "hessian": HESSIAN_STEP,
        },
        "cases": written,
    }
    manifest = args.out / f"{STEM}.json"
    manifest.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {manifest} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
