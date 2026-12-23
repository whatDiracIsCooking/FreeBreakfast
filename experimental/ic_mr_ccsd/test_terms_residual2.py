"""`terms/residual.py` at order 2 against `hbar.py`'s residual in
determinants, class by class, and the census."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import operators as op  # noqa: E402
import space as sp  # noqa: E402
import wick  # noqa: E402
from terms import lists, residual  # noqa: E402
from test_terms_residual import compare, random_amplitudes  # noqa: E402

SEED = 5814
# Gamma_n is zero past the active electron count, so the rank-5 terms are
# seen at six electrons alone.
SPACES = [((2, 4, 3), (2, 2)), ((2, 4, 3), (3, 3)), ((2, 0, 3), (0, 0))]


@pytest.mark.parametrize("dims", SPACES, ids=["cas44", "cas64", "cas00"])
def test_random(dims):
    """At a random vector, integrals and amplitudes: 1e-10 of each class's
    norm."""
    rng = numpy.random.default_rng(SEED)
    space = sp.Space(*dims[0], dims[1])
    ci = numpy.ones((1, 1))
    if space.na:
        ci = sp.random_singlet(space.na, space.nelec, rng)
    h, g = sp.random_integrals(space.m, rng)
    compare(space, ci, h, g, random_amplitudes(space, rng), orders=(2,))


def test_rank_five_counts():
    """At CAS(6,4) the rank-5 terms, in `Sr` and `Si`, do not sum to zero, so
    `test_random` there checks them."""
    rng = numpy.random.default_rng(SEED)
    space = lists.Sizes(2, 4, 3, (3, 3))
    ci = sp.random_singlet(4, (3, 3), rng)
    h, g = sp.random_integrals(9, rng)
    inputs = lists.Inputs(space, ci, h, g, random_amplitudes(space, rng))
    whole = residual.by_projection(residual.load(2))
    for cls in ("Sr", "Si"):
        five = [t for t in whole[cls] if t.rank == 5]
        value = inputs.evaluate(five, wick.labels(cls))
        print(f"{cls}: {len(five)} terms of rank 5, norm {numpy.linalg.norm(value)}")
        assert numpy.linalg.norm(value) > 1e-3


def test_committed():
    """The committed order-2 lists are a fresh generation, whole."""
    made = residual.generate(2)
    assert residual.load(2) == made


def test_census():
    """The committed census is the lists', and its ranks at most the note's
    4 + n - w; the highest at orders 1 and 2, printed."""
    made = residual.census()
    path = residual.CENSUS / "residual.json"
    assert json.loads(path.read_text()) == made
    for n, table in made.items():
        print(f"order {n}: highest rank {table['all']['rank']}")
        for cls in op.CLASSES:
            print(f"  {cls:6}", *table[cls].values())
            assert table[cls]["rank"] <= 4 + int(n) - op.WEIGHT[cls]
