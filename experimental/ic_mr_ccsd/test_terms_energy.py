"""`terms/energy.py`: the generated energy against the same commutators
applied in determinants."""

from __future__ import annotations

import pathlib
import sys

import numpy
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import operators as op  # noqa: E402
import space as sp  # noqa: E402
from terms import energy, lists  # noqa: E402

SEED = 58100
SPACES = [((2, 4, 3), (2, 2)), ((2, 3, 2), (2, 2)), ((2, 0, 3), (0, 0))]


def case(dims) -> tuple:
    """The space, ci, h, g and amplitudes, |t| <= 0.1."""
    rng = numpy.random.default_rng(SEED)
    space = sp.Space(*dims[0], dims[1])
    ci = numpy.ones((1, 1))
    if space.na:
        ci = sp.random_singlet(space.na, space.nelec, rng)
    h, g = sp.random_integrals(space.m, rng)
    amps = {cls: rng.uniform(-0.1, 0.1, op.shape(space, cls)) for cls in op.CLASSES}
    return space, ci, h, g, op.symmetrize(amps)


def exact(space, ci, h, g, amps) -> tuple[list, list]:
    """<0|H|0>, <0|[H, T]|0> and <0|[[H, T], T]|0> / 2 by `apply_t` and
    `apply_h`, and the scale of each, its products' norms."""
    c = space.embed(ci)

    def t(x):
        return op.apply_t(space, amps, x)

    def ham(x):
        return space.apply_h(x, h, g)

    ht, th, tc = ham(t(c)), t(ham(c)), t(c)
    first = ht - th
    # [[H, T], T] = H T T - 2 T H T + T T H.
    second = 0.5 * (ham(t(tc)) - 2.0 * t(ht) + t(th))
    values = [float(numpy.vdot(c, x)) for x in (ham(c), first, second)]
    scales = [numpy.linalg.norm(x) for x in (ham(c), ht, 0.5 * ham(t(tc)))]
    return values, scales


@pytest.mark.parametrize("dims", SPACES, ids=["cas44", "cas43", "cas00"])
def test_orders(dims):
    """Each order's part: 1e-11 of its own value."""
    space, ci, h, g, amps = case(dims)
    sizes = lists.Sizes(space.nc, space.na, space.nv, space.nelec)
    made = energy.contributions(sizes, ci, h, g, amps)
    values, scales = exact(space, ci, h, g, amps)
    for n, (a, b, scale) in enumerate(zip(made, values, scales, strict=True)):
        print(f"order {n}: {b:.12f}, vector norm {scale:.1e}, miss {abs(a - b):.1e}")
        assert abs(a - b) <= 1e-11 * abs(b)
    assert energy.energy(sizes, ci, h, g, amps, 1) == made[0] + made[1]


@pytest.mark.parametrize("cls", op.CLASSES)
def test_classes(cls):
    """Orders 1 and 2 with one class of amplitudes, the others left out:
    1e-11 of the largest vector's norm, a part being possibly zero."""
    space, ci, h, g, amps = case(SPACES[0])
    amps = {cls: 10.0 * amps[cls]}
    made = energy.contributions(space, ci, h, g, amps)
    values, scales = exact(space, ci, h, g, amps)
    print(f"{cls}: {values[1]:.6f} {values[2]:.6f}")
    for a, b, scale in zip(made, values, scales, strict=True):
        assert abs(a - b) <= 1e-11 * scale
    # Every class reaches the energy at first order.
    assert abs(values[1]) > 1e-6


def test_committed():
    """The committed lists are a fresh generation, and the ranks the note's:
    at most 2 + the order."""
    made = energy.generate()
    assert energy.load() == made
    ranks = [lists.census(made[str(n)])["rank"] for n in energy.ORDERS]
    lists.print_census(made)
    assert ranks == [2, 3, 4]


def test_refusals():
    space, ci, h, g, amps = case(SPACES[1])
    with pytest.raises(ValueError, match="order 3"):
        energy.energy(space, ci, h, g, amps, 3)
    with pytest.raises(ValueError, match="shape"):
        energy.energy(space, ci, h, g, {"ia": amps["it"]}, 1)
    lopsided = amps["Sij"] + numpy.random.default_rng(SEED).random(amps["Sij"].shape)
    with pytest.raises(ValueError, match="symmetry"):
        energy.energy(space, ci, h, g, {"Sij": lopsided}, 1)
