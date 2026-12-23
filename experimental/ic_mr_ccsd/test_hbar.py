"""`hbar.py` against products written out, itself at the terminating orders,
and caspt2_reference's right-hand side, at random amplitudes and CAS
vectors."""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools" / "emit")]
import hbar as hb  # noqa: E402
import operators as op  # noqa: E402
import space as sp  # noqa: E402

SEED = 5809
# (nc, na, nv) and the active electrons; the second is h2o_631g_cas22's.
SMALL = ((2, 3, 3), (2, 2))
WATER = ((3, 2, 7), (1, 1))
ODD = ((1, 3, 3), (2, 1))
BOTH = pytest.mark.parametrize("dims", [SMALL, WATER], ids=["233", "h2o_cas22"])
ALL = pytest.mark.parametrize(
    "dims", [SMALL, WATER, ODD], ids=["233", "h2o_cas22", "133_odd"]
)


def case(dims, seed: int, caps=None) -> tuple:
    """space, amplitudes (|t| <= 0.05), a CAS state of no spin symmetry, h, g."""
    rng = numpy.random.default_rng(SEED + seed)
    space = sp.Space(*dims[0], dims[1], holes=caps, particles=caps)
    amps = op.symmetrize(
        {cls: rng.uniform(-0.05, 0.05, op.shape(space, cls)) for cls in op.CLASSES}
    )
    ci = rng.standard_normal((len(space.alpha.cas), len(space.beta.cas)))
    c = space.embed(ci / numpy.linalg.norm(ci))
    return (space, amps, c, *sp.random_integrals(space.m, rng))


def worst(x: dict, y: dict) -> float:
    assert tuple(x) == tuple(y) == op.CLASSES
    return max(abs(x[cls] - y[cls]).max(initial=0.0) for cls in x)


@BOTH
def test_series_terminates(dims):
    """Order 4 + K is e^-T H e^T|c>: 1e-10. One order less is not."""
    space, amps, c, h, g = case(dims, 0)
    last = hb.LOWERED + op.max_terms(space)
    exact = hb.hbar(space, amps, c, h, g)
    miss = numpy.linalg.norm(hb.hbar(space, amps, c, h, g, last) - exact)
    print(
        f"order {last}: miss {miss:.2e}, the norm {numpy.linalg.norm(exact):.1f}, of "
        f"e^T|c> {numpy.linalg.norm(op.exp_t(space, amps, c)):.2f}"
    )
    assert miss <= 1e-10
    early = numpy.linalg.norm(hb.hbar(space, amps, c, h, g, 4) - exact)
    assert early > 1e-3


@BOTH
def test_low_orders(dims):
    """Order 0 is H|c>, order 1 adds HT|c> - TH|c>: 1e-12."""
    space, amps, c, h, g = case(dims, 1)
    hc = space.apply_h(c, h, g)
    first = space.apply_h(op.apply_t(space, amps, c), h, g) - op.apply_t(
        space, amps, hc
    )
    for order, want in ((0, hc), (1, hc + first)):
        miss = numpy.linalg.norm(hb.hbar(space, amps, c, h, g, order) - want)
        print(f"order {order}: miss {miss:.2e} of {numpy.linalg.norm(want):.1f}")
        assert miss <= 1e-12


def test_nested_commutators():
    """Orders 2 to 4 are the nested commutators, each made from the one
    inside it, on a state that is not a CAS one: 1e-11."""
    space, amps, _, h, g = case(ODD, 2)
    x = numpy.random.default_rng(SEED).standard_normal(space.shape)
    x /= numpy.linalg.norm(x)

    def nested(k: int, y):
        if k == 0:
            return space.apply_h(y, h, g)
        return nested(k - 1, op.apply_t(space, amps, y)) - op.apply_t(
            space, amps, nested(k - 1, y)
        )

    total = numpy.zeros(space.shape)
    for n in range(5):
        term = nested(n, x) / math.factorial(n)
        total += term
        miss = numpy.linalg.norm(hb.hbar(space, amps, x, h, g, n) - total)
        print(f"order {n}: the term {numpy.linalg.norm(term):.1e}, miss {miss:.2e}")
        assert numpy.linalg.norm(term) > 1e-3
        assert miss <= 1e-11


@ALL
def test_projections(dims):
    """The energy and the raw residual, which leave out what they do not
    read, are the projections of `hbar`'s whole vector: 1e-12 at every order."""
    space, amps, c, h, g = case(dims, 3)
    for order in (None, 0, 1, 2, 3, 6, 8, 9):
        x = hb.hbar(space, amps, c, h, g, order)
        e = abs(hb.energy(space, amps, c, h, g, order) - numpy.vdot(c, x))
        raw = hb.raw_residual(space, amps, c, h, g, order)
        r = worst(raw, op.project_t(space, c, x))
        print(f"order {order}: energy {e:.2e}, residual {r:.2e}")
        assert e <= 1e-12
        assert r <= 1e-12


def test_pair_of_orders():
    """A pair is (residual, energy)."""
    space, amps, c, h, g = case(ODD, 4)
    every = (space, amps, c, h, g)
    assert hb.energy(*every, (1, 2)) == hb.energy(*every, 2)
    assert hb.energy(*every, (1, None)) == hb.energy(*every)
    assert abs(hb.energy(*every, 1) - hb.energy(*every, 2)) > 1e-4
    assert worst(hb.raw_residual(*every, (1, 2)), hb.raw_residual(*every, 1)) == 0.0
    ours = hb.heff(space, amps, h, g, (1, 2))
    assert numpy.array_equal(ours, hb.heff(space, amps, h, g, 2))


def test_where_each_projection_ends():
    """The note's bounds, reached: the energy at order 4, class rho's
    residual at 4 + w_rho, on `hbar`'s vector."""
    space, amps, c, h, g = case(SMALL, 5)
    exact = op.project_t(space, c, hb.hbar(space, amps, c, h, g))
    e = hb.energy(space, amps, c, h, g)
    for n in range(3, 9):
        x = hb.hbar(space, amps, c, h, g, n)
        miss = abs(numpy.vdot(c, x) - e)
        assert miss <= 1e-12 if n >= 4 else miss > 1e-9
        raw = op.project_t(space, c, x)
        for cls in op.CLASSES:
            miss = abs(raw[cls] - exact[cls]).max()
            if n >= 4 + op.WEIGHT[cls]:
                assert miss <= 1e-12, (n, cls)
            elif n == 3 + op.WEIGHT[cls]:
                print(f"{cls}: order {n} misses {miss:.1e}")
                assert miss > 1e-12, (n, cls)


@ALL
def test_heff(dims):
    """H_eff on c is P_CAS of `hbar`'s vector: 1e-12; and c^T H_eff c the
    energy."""
    space, amps, c, h, g = case(dims, 6)
    ci = space.extract(c)
    for order in (None, 0, 1, 2, 4):
        ours = hb.heff(space, amps, h, g, order)
        assert ours.shape == (ci.size, ci.size)
        got = (ours @ ci.ravel()).reshape(ci.shape)
        x = hb.hbar(space, amps, c, h, g, order)
        miss = numpy.linalg.norm(got - space.extract(x))
        print(
            f"order {order}: miss {miss:.2e}, asymmetry {abs(ours - ours.T).max():.1e}"
        )
        assert miss <= 1e-12
        assert (
            abs(numpy.vdot(ci, got) - hb.energy(space, amps, c, h, g, order)) <= 1e-12
        )
        assert (abs(ours - ours.T).max() > 1e-4) == (order != 0)


@pytest.mark.parametrize("nc_nv", [(1, 4), (2, 3)], ids=str)
def test_heff_of_cas66(nc_nv):
    """All 400 CAS determinants of a CAS(6, 6): the same bar, and the time."""
    space, amps, c, h, g = case(((nc_nv[0], 6, nc_nv[1]), (3, 3)), 7)
    start = time.perf_counter()
    ours = hb.heff(space, amps, h, g)
    seconds = time.perf_counter() - start
    ci = space.extract(c)
    x = space.extract(hb.hbar(space, amps, c, h, g))
    miss = numpy.linalg.norm(ours @ ci.ravel() - x.ravel())
    print(f"{space.size} determinants: miss {miss:.2e}, {seconds:.1f} s")
    assert ours.shape == (400, 400)
    assert miss <= 1e-12


@BOTH
def test_no_amplitudes(dims):
    """T = 0: the energy is <0|H|0> and the residual <0|tau^+ H|0>, whose
    doubles are, at the cap (2, 2), caspt2_reference's right-hand side less
    the delta term: 1e-11, at every order."""
    import caspt2_reference as theirs  # 40 s: it imports block2

    (nc, na, nv), nelec = dims
    space, _, c, h, g = case(dims, 8, caps=2)
    them = theirs.Space(nc, na, nv, nelec)
    c0 = theirs.embed(them, space.extract(c), nc, na, nelec)
    hprime = h - 0.5 * numpy.einsum("prrq->pq", g)
    singles, hc0 = theirs.apply_h(them, c0, hprime, g)
    e_ref = float(c0.multiply(hc0).sum())
    ranges = {"c": space.c, "a": space.a, "v": space.v}
    want = {}
    for cls in op.DOUBLES:
        v = [
            float(
                them.apply(
                    *[label[k] for k in outer], singles[tuple(label[k] for k in inner)]
                )
                .multiply(hc0)
                .sum()
            )
            for label, (outer, inner) in theirs.functions(cls, ranges)
        ]
        want[cls] = numpy.reshape(v, op.shape(space, cls))
    kinds = {"i": space.c, "t": space.a, "a": space.v}
    for cls, (p, q) in {"ia": "ai", "it": "ti", "at": "at"}.items():
        v = {
            (x, y): float(singles[(x, y)].multiply(hc0).sum())
            for x in kinds[p]
            for y in kinds[q]
        }
        want[cls] = numpy.array([[v[(x, y)] for y in kinds[q]] for x in kinds[p]])
        if cls != "at":
            want[cls] = want[cls].T
    for t in range(na):
        want["Sr"][:, t, t, :] -= want["at"]
    zero = {cls: numpy.zeros(op.shape(space, cls)) for cls in op.CLASSES}
    for amps in ({}, zero):
        for order in (None, 0, 2):
            e = abs(hb.energy(space, amps, c, h, g, order) - e_ref)
            raw = hb.raw_residual(space, amps, c, h, g, order)
            misses = {cls: abs(raw[cls] - want[cls]).max() for cls in op.CLASSES}
            assert e <= 1e-11
            assert max(misses.values()) <= 1e-11
    assert all(abs(v).max() > 0.01 for v in want.values())
    print(f"energy {e:.2e}, residual {max(misses.values()):.2e}")


def test_refusals():
    """A bad order, and a reference with a part outside the CAS."""
    space, amps, c, h, g = case(((1, 2, 1), (1, 1)), 9)
    for order in (-1, 1.0, (1, 2, 3)):
        with pytest.raises(ValueError, match="order"):
            hb.energy(space, amps, c, h, g, order)
    with pytest.raises(ValueError, match="one order"):
        hb.hbar(space, amps, c, h, g, (1, 2))
    off = numpy.ones(space.shape)
    for f in (hb.energy, hb.raw_residual):
        with pytest.raises(ValueError, match="CAS"):
            f(space, amps, off, h, g)
