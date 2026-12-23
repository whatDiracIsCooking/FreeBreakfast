#!/usr/bin/env python3
"""The energy's terms: <0|H|0>, <0|[H, T]|0> and <0|[[H, T], T]|0> / 2.

One block an order, "0", "1" and "2", the 1/2 in its coefficients, T the
whole of the eleven classes. Run as a script it writes `data/energy.json`
and prints the census.
"""

from __future__ import annotations

import functools
import pathlib
import sys
from fractions import Fraction

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import wick  # noqa: E402

from terms import lists  # noqa: E402

ORDERS = (0, 1, 2)


def generate() -> dict:
    """The three blocks."""
    t = lists.cluster()
    nested = wick.hamiltonian()
    blocks = {}
    for n in ORDERS:
        if n:
            nested = Fraction(1, n) * wick.commutator(nested, t)
        blocks[str(n)] = wick.reduce(nested)
    return blocks


@functools.cache
def load() -> dict:
    """The committed blocks."""
    return lists.read("energy")


def contributions(space, ci, h, g, amps: dict) -> list[float]:
    """The energy's part of each order, 0 to 2; no constant is added."""
    inputs = lists.Inputs(space, numpy.asarray(ci), h, g, amps)
    return [float(inputs.evaluate(load()[str(n)])) for n in ORDERS]


def energy(space, ci, h, g, amps: dict, order: int) -> float:
    """<0|Hbar|0> cut after the `order`-fold commutator, order 0 to 2."""
    if order not in ORDERS:
        raise ValueError(f"order {order}: the lists have 0, 1 and 2")
    return sum(contributions(space, ci, h, g, amps)[: order + 1])


def main() -> None:
    blocks = generate()
    print(lists.write("energy", blocks))
    lists.print_census(blocks)


if __name__ == "__main__":
    main()
