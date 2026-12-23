"""`terms/heff.py`: the generated effective Hamiltonian against
`hbar.heff`'s, column by column, and against the generated energy."""

from __future__ import annotations

import pathlib
import sys
import time

import numpy
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hbar  # noqa: E402
import operators as op  # noqa: E402
import space as sp  # noqa: E402
from terms import energy, heff, lists  # noqa: E402

SEED = 58150
# CAS(4,4) is the issue's; in CAS(6,4) every rank acts, and in the rest
# some rank does not, a spin differs or a kind of orbital is absent.
SPACES = {
    "cas44": ((2, 4, 3), (2, 2)),
    "cas64": ((2, 4, 3), (3, 3)),
    "cas24": ((2, 4, 2), (1, 1)),
    "cas33": ((2, 3, 2), (2, 1)),
    "cas43_no_core": ((0, 3, 3), (2, 2)),
    "cas43_no_virtual": ((2, 3, 0), (2, 2)),
    "cas00": ((2, 0, 3), (0, 0)),
}
EVERY = pytest.mark.parametrize("dims", SPACES.values(), ids=SPACES.keys())


def case(dims) -> tuple:
    """The space, a CAS vector of no spin symmetry, h, g and amplitudes,
    |t| <= 0.1."""
    rng = numpy.random.default_rng(SEED)
    space = sp.Space(*dims[0], dims[1])
    ci = rng.standard_normal((len(space.alpha.cas), len(space.beta.cas)))
    h, g = sp.random_integrals(space.m, rng)
    amps = {cls: rng.uniform(-0.1, 0.1, op.shape(space, cls)) for cls in op.CLASSES}
    return space, ci / numpy.linalg.norm(ci), h, g, op.symmetrize(amps)


def sizes(space) -> lists.Sizes:
    return lists.Sizes(space.nc, space.na, space.nv, space.nelec)


@EVERY
def test_every_determinant(dims):
    """The operator on every CAS determinant is `hbar.heff`'s column, and on
    a vector the matrix's product: 1e-10 of the matrix's norm."""
    space, ci, h, g, amps = case(dims)
    for order in heff.ORDERS:
        made = heff.operator(sizes(space), h, g, amps, order)
        ours, exact = made.matrix(), hbar.heff(space, amps, h, g, order)
        norm = numpy.linalg.norm(exact)
        miss = numpy.linalg.norm(ours - exact) / norm
        on_ci = numpy.linalg.norm(made.apply(ci).ravel() - exact @ ci.ravel())
        print(f"order {order}: {ours.shape}, norm {norm:.1f}, miss {miss:.1e}")
        assert miss <= 1e-10
        assert on_ci <= 1e-10 * norm
        assert numpy.array_equal(ours, heff.heff(space, h, g, amps, order))


@EVERY
def test_expectation_value(dims):
    """<c|H_eff|c> is the generated energy: 1e-11, order by order."""
    space, ci, h, g, amps = case(dims)
    parts = energy.contributions(sizes(space), ci, h, g, amps)
    for order in heff.ORDERS:
        made = heff.operator(sizes(space), h, g, amps, order).apply(ci)
        miss = abs(numpy.vdot(ci, made) - sum(parts[: order + 1]))
        print(f"order {order}: part {parts[order]:.6f}, miss {miss:.1e}")
        assert miss <= 1e-11


@pytest.mark.parametrize("cls", op.CLASSES)
def test_classes(cls):
    """One class of amplitudes alone, on CAS(6,4), each reaching H_eff."""
    space, _, h, g, amps = case(SPACES["cas64"])
    amps = {cls: 5.0 * amps[cls]}
    ours = heff.heff(sizes(space), h, g, amps, 2)
    exact = hbar.heff(space, amps, h, g, 2)
    assert numpy.linalg.norm(ours - exact) <= 1e-10 * numpy.linalg.norm(exact)
    assert numpy.linalg.norm(exact - hbar.heff(space, {}, h, g, 0)) > 1e-3


def test_rank_past_the_electrons():
    """The rank-4 coefficients act on six electrons and are left out on two."""
    space, _, h, g, amps = case(SPACES["cas64"])
    w = heff.coefficients(space, h, g, amps, 2)
    assert sorted(w) == [0, 1, 2, 3, 4]
    whole = heff.ActiveOperator(w, 4, (3, 3)).matrix()
    del w[4]
    less = heff.ActiveOperator(w, 4, (3, 3)).matrix()
    print(f"rank 4 changes the matrix by {numpy.linalg.norm(whole - less):.2e}")
    assert numpy.linalg.norm(whole - less) > 1e-3
    space, _, h, g, amps = case(SPACES["cas24"])
    assert sorted(heff.coefficients(space, h, g, amps, 2)) == [0, 1, 2]


def test_committed():
    """The committed lists are a fresh generation, and the ranks the note's:
    at most 2 + the order."""
    made = heff.generate()
    assert heff.load() == made
    lists.print_census(made)
    ranks = [lists.census(made[str(n)])["rank"] for n in heff.ORDERS]
    assert ranks == [2, 3, 4]


def test_time():
    """The dense H_eff at `h2o_631g_cas44`'s dimensions, amplitudes and all."""
    space = lists.Sizes(2, 4, 6, (2, 2))
    rng = numpy.random.default_rng(SEED)
    h, g = sp.random_integrals(12, rng)
    amps = {cls: rng.uniform(-0.1, 0.1, op.shape(space, cls)) for cls in op.CLASSES}
    amps = op.symmetrize(amps)
    for order in (1, 2, 2):
        start = time.perf_counter()
        made = heff.operator(space, h, g, amps, order)
        built = time.perf_counter()
        ours = made.matrix()
        dense = time.perf_counter()
        made.apply(ours[0].reshape(6, 6))
        done = time.perf_counter()
        print(
            f"order {order}: coefficients {built - start:.3f} s, matrix "
            f"{dense - built:.4f} s, one vector {done - dense:.4f} s"
        )
    assert ours.shape == (36, 36)


def test_refusals():
    space, ci, h, g, amps = case(SPACES["cas33"])
    with pytest.raises(ValueError, match="order 3"):
        heff.heff(space, h, g, amps, 3)
    with pytest.raises(ValueError, match="shape"):
        heff.operator(space, h, g, amps, 0).apply(ci.T[:2])
    with pytest.raises(ValueError, match="rank 5"):
        heff.to_products({5: numpy.zeros((1,) * 10)}, 1)
