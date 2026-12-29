"""`terms/metric.py` and `terms/lists.py`: the generated metric against
<0|tau^+ tau|0> in determinants, and the committed lists."""

from __future__ import annotations

import pathlib
import sys

import numpy
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import operators as op
import space as sp
import wick
from terms import lists, metric

SEED = 5810
# The issue's space, then more electrons than holes, and no active orbital.
SPACES = [((2, 4, 3), (2, 2)), ((2, 3, 2), (2, 2)), ((2, 0, 3), (0, 0))]


def case(dims) -> tuple:
    rng = numpy.random.default_rng(SEED)
    space = sp.Space(*dims[0], dims[1])
    if not space.na:
        return space, numpy.ones((1, 1))
    return space, sp.random_singlet(space.na, space.nelec, rng)


@pytest.mark.parametrize("dims", SPACES, ids=["cas44", "cas43", "cas00"])
def test_blocks(dims):
    """Every block against the determinants' functions, and every pair of
    classes without a block zero there: 1e-11."""
    space, ci = case(dims)
    c = space.embed(ci)
    functions = {cls: op.functions(space, cls, c) for cls in op.CLASSES}
    # The lists need the counts alone.
    sizes = lists.Sizes(space.nc, space.na, space.nv, space.nelec)
    worst, other, count = 0.0, 0.0, 0
    for a, bra in enumerate(op.CLASSES):
        for ket in op.CLASSES[a:]:
            exact = (functions[bra].T @ functions[ket]).toarray()
            if (bra, ket) not in metric.PAIRS:
                other = max(other, abs(exact).max(initial=0.0))
                continue
            made = metric.block(sizes, ci, bra, ket)
            assert made.shape == op.shape(space, bra) + op.shape(space, ket)
            miss = abs(made.reshape(exact.shape) - exact).max(initial=0.0)
            top = abs(exact).max(initial=0.0)
            print(f"{bra:>6} {ket:6} largest {top:.2f}, miss {miss:.1e}")
            worst, count = max(worst, miss), count + (top > 0.0)
    print(f"{count} blocks not zero, miss {worst:.1e}; the other pairs {other:.1e}")
    assert count == (len(metric.PAIRS) if space.na else 2)
    assert worst <= 1e-11 and other <= 1e-11


def test_committed():
    """The committed list is a fresh generation, with the note's blocks."""
    made = metric.generate()
    assert metric.load() == made
    named = {tuple(x.rstrip("01") for x in name.split(",")) for name in made}
    assert named == set(metric.PAIRS)
    for name, terms in made.items():
        # The note's rank, 4 - w; a single's operator has one body less.
        first, second = (x.rstrip("01") for x in name.split(","))
        bodies = sum(1 if cls in op.SINGLES else 2 for cls in (first, second))
        assert lists.census(terms)["rank"] == bodies - op.WEIGHT[first], name
    lists.print_census(made)


def test_files(tmp_path):
    """A list file gives its blocks back, plain and gzipped, on RDMs and on
    operators, and is the same bytes each time."""
    blocks = metric.generate() | {"none": []}
    path = lists.write("small", blocks, tmp_path)
    assert path.suffix == ".json" and lists.read("small", tmp_path) == blocks
    one = blocks["Sij,Sij"]
    large = {str(k): one for k in range(1000)}
    path = lists.write("small", large, tmp_path)
    assert path.name == "small.json.gz" and len(list(tmp_path.iterdir())) == 1
    data = path.read_bytes()
    assert lists.write("small", large, tmp_path).read_bytes() == data
    assert lists.read("small", tmp_path) == large
    operator = {"x": wick.reduce(wick.E("t", "u") * wick.E("v", "w"), operator=True)}
    lists.write("small", operator, tmp_path)
    assert lists.read("small", tmp_path) == operator
    with pytest.raises(ValueError, match="not both"):
        lists.write("small", operator | blocks, tmp_path)


def test_census():
    """Counted by hand: a delta's two labels are one loop."""
    terms = [
        wick.Term.parse("2 d[i,i2] t_Sir[i,r,0,T1,t] gamma2[T1,u,T2,T2]"),
        wick.Term.parse("-1/2 h[I1,A1] h[I2,A1]"),
    ]
    assert lists.census(terms) == {
        "terms": 2,
        "rank": 2,
        "core": 2,
        "active": 4,
        "virtual": 1,
    }
