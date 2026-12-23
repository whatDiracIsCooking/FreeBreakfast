#!/usr/bin/env python3
"""The raw residual's terms, <0|tau_rho^+ Hbar|0> order by order.

Order n is the n-fold commutator over n!, split by the projection's
operator and by the classes of its n amplitudes: the block "Sir0,Si" is
Sir's k = 0 operator on [H, T_Si], and "Sir0" that operator on H. With
several amplitudes a block has every order of its classes, which are named
once, in the class order. A block with no term is kept, empty.

`raw_residual` sums the blocks into `operators.py`'s dict of classes. Run
as a script it writes `data/residual_<n>`, one file an order, and prints
the census.
"""

from __future__ import annotations

import functools
import itertools
import math
import pathlib
import sys
import time
from fractions import Fraction

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import operators  # noqa: E402
import wick  # noqa: E402

from terms import lists  # noqa: E402

ORDERS = (0, 1)


@functools.cache
def nested(*classes: str) -> wick.Expression:
    """The part of [[H, T], ...]/n! with one amplitude of each of `classes`,
    in every order they can come in."""
    out = wick.Expression()
    for order in dict.fromkeys(itertools.permutations(classes)):
        inner = wick.hamiltonian()
        for cls in order:
            inner = wick.commutator(inner, wick.cluster(cls))
        out += inner
    return Fraction(1, math.factorial(len(classes))) * out


def generate(order: int, projections=lists.OPERATORS) -> dict:
    """The blocks of one order for the projections' (class, k)."""
    blocks = {}
    for bra in projections:
        left = wick.tau(*bra).adjoint()
        for classes in itertools.combinations_with_replacement(
            operators.CLASSES, order
        ):
            name = ",".join((lists.key(*bra), *classes))
            blocks[name] = wick.reduce(left, nested(*classes))
    return blocks


@functools.cache
def load(order: int) -> dict:
    """The committed blocks of one order."""
    if order not in ORDERS:
        raise ValueError(f"order {order}: the lists have {ORDERS}")
    return lists.read(f"residual_{order}")


@functools.cache
def _terms(order: int, projection: str) -> list:
    """Every term of an order on one projection."""
    return [
        t
        for name, terms in load(order).items()
        if name.split(",")[0] == projection
        for t in terms
    ]


def contribution(inputs: lists.Inputs, order: int) -> dict:
    """The part of one order alone, as `amps` with every class."""
    space, out = inputs.space, {}
    for cls, k in lists.OPERATORS:
        if cls not in out:
            out[cls] = numpy.zeros(operators.shape(space, cls))
        at = () if k is None else (slice(None), slice(None), k)
        out[cls][at] = inputs.evaluate(
            _terms(order, lists.key(cls, k)), wick.labels(cls)
        )
    return out


def raw_residual(space, ci, h, g, amps: dict, order: int) -> dict:
    """<0|tau_rho^+ Hbar|0> for every rho, Hbar cut after the `order`-fold
    commutator: `hbar.raw_residual`'s dict. `space` needs only its counts
    (`lists.Sizes`), `ci` is the active vector."""
    inputs = lists.Inputs(space, ci, h, g, amps)
    parts = [contribution(inputs, n) for n in range(order + 1)]
    return {cls: sum(part[cls] for part in parts) for cls in operators.CLASSES}


def by_projection(blocks: dict) -> dict:
    """The blocks joined over the amplitudes' classes."""
    out: dict = {}
    for name, terms in blocks.items():
        out.setdefault(name.split(",")[0], []).extend(terms)
    return out


def main() -> None:
    for n in ORDERS:
        start = time.perf_counter()
        blocks = generate(n)
        print(f"order {n}: {time.perf_counter() - start:.2f} s")
        print(lists.write(f"residual_{n}", blocks))
        lists.print_census({k: v for k, v in blocks.items() if v})
        if n:
            lists.print_census(by_projection(blocks))


if __name__ == "__main__":
    main()
