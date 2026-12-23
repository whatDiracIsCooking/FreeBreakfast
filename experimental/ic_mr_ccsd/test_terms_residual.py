"""`terms/residual.py`: the generated raw residual against `hbar.py`'s in
determinants, class by class."""

from __future__ import annotations

import pathlib
import sys

import numpy
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hbar  # noqa: E402
import operators as op  # noqa: E402
import space as sp  # noqa: E402
from terms import lists, residual  # noqa: E402

SEED = 5812
SPACES = [((2, 4, 3), (2, 2)), ((2, 3, 2), (2, 2)), ((2, 0, 3), (0, 0))]


def random_amplitudes(space, rng) -> dict:
    """|t| <= 0.1, swap-symmetric."""
    return op.symmetrize(
        {cls: rng.uniform(-0.1, 0.1, op.shape(space, cls)) for cls in op.CLASSES}
    )


# At a converged CASSCF their order-0 residual is the orbital gradient, zero
# but for what the CASSCF left (`Sr` and `Si` follow the singles at CAS(2,2)).
STATIONARY = ("ia", "it", "at", "Sr", "Si")


def compare(space, ci, h, g, amps, orders=(0, 1), stationary=()) -> None:
    """Each class's residual to 1e-10 of its norm, at each order. A class in
    `stationary` must have a vanishing order-0 one, whose norm is no scale
    for rounding: its is the norm of the part h alone gives, which the rest
    cancels."""
    sizes = lists.Sizes(space.nc, space.na, space.nv, tuple(space.nelec))
    c = space.embed(ci)
    for order in orders:
        made = residual.raw_residual(sizes, ci, h, g, amps, order)
        exact = hbar.raw_residual(space, amps, c, h, g, order=order)
        assert list(made) == list(op.CLASSES)
        for cls in op.CLASSES:
            assert made[cls].shape == op.shape(space, cls)
            norm = numpy.linalg.norm(exact[cls])
            miss = numpy.linalg.norm(made[cls] - exact[cls])
            print(f"order {order} {cls:6} norm {norm:.2e}, miss {miss:.1e}")
            scale = norm
            if order == 0 and cls in stationary:
                part = op.project_t(space, c, space.apply_h(c, h, 0.0 * g))[cls]
                part = numpy.linalg.norm(part)
                print(f"  of the norm {miss / norm:.1e}, of h's part {miss / part:.1e}")
                assert norm <= 1e-6 * part
                scale = max(norm, part)
            assert miss <= 1e-10 * scale
            assert norm > 0 or not exact[cls].size or not space.na


@pytest.mark.parametrize("dims", SPACES, ids=["cas44", "cas43", "cas00"])
def test_random(dims):
    """At a random vector, integrals and amplitudes."""
    rng = numpy.random.default_rng(SEED)
    space = sp.Space(*dims[0], dims[1])
    ci = numpy.ones((1, 1))
    if space.na:
        ci = sp.random_singlet(space.na, space.nelec, rng)
    h, g = sp.random_integrals(space.m, rng)
    compare(space, ci, h, g, random_amplitudes(space, rng))


def test_water():
    """At h2o_631g_cas22's integrals and CASSCF vector."""
    import states

    state = states.load("h2o_631g_cas22")
    space = states.space(state)
    amps = random_amplitudes(space, numpy.random.default_rng(SEED + 1))
    ci, h, g = state["ci"], state["h"], state["g"]
    compare(space, ci, h, g, amps, stationary=STATIONARY)


def test_committed():
    """The committed lists are a fresh generation, whole, and the ranks at
    most the note's 4 + n - w."""
    for order in residual.ORDERS:
        made = residual.generate(order)
        assert residual.load(order) == made
        for name, terms in residual.by_projection(made).items():
            bound = 4 + order - op.WEIGHT[name.rstrip("01")]
            rank = lists.census(terms)["rank"]
            print(f"order {order} {name:6} rank {rank}, the note's {bound}")
            assert rank <= bound


def test_refusal():
    space = lists.Sizes(1, 0, 1, (0, 0))
    with pytest.raises(ValueError, match="order 9"):
        residual.contribution(lists.Inputs(space, numpy.ones((1, 1))), 9)
