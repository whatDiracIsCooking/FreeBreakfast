#!/usr/bin/env python3
"""The raw residual's terms, <0|tau_rho^+ Hbar|0> order by order.

Order n is the n-fold commutator over n!, split by the projection's
operator and by the classes of its n amplitudes: the block "Sir0,Si" is
Sir's k = 0 operator on [H, T_Si], and "Sir0" that operator on H. With
several amplitudes a block has every order of its classes, which are named
once, in the class order. A block with no term is kept, empty.

`raw_residual` sums the blocks into `operators.py`'s dict of classes. Run
as a script it writes the lists, `data/residual_<n>` for orders 0 and 1 and
`data/residual2_<projection>` for order 2, and `results/census/`: per
projection class and order the count, the highest RDM rank and the highest
power of core, active and virtual in a term's naive cost.
"""

from __future__ import annotations

import functools
import itertools
import json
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

ORDERS = (0, 1, 2)
CENSUS = pathlib.Path(__file__).resolve().parents[1] / "results" / "census"


def files(order: int) -> dict:
    """An order's list files: name -> the projections in it."""
    if order < 2:
        return {f"residual_{order}": lists.OPERATORS}
    return {f"residual{order}_{lists.key(*bra)}": (bra,) for bra in lists.OPERATORS}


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
    return {k: v for name in files(order) for k, v in lists.read(name).items()}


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


def census() -> dict:
    """The committed lists' census: order -> projection class ("all" too)
    -> `lists.census`, `Sir`'s two operators together."""
    out = {}
    for n in ORDERS:
        joined: dict = {}
        for name, terms in by_projection(load(n)).items():
            joined.setdefault(name.rstrip("01"), []).extend(terms)
        joined["all"] = [t for terms in joined.values() for t in terms]
        out[str(n)] = {cls: lists.census(terms) for cls, terms in joined.items()}
    return out


def main() -> None:
    for n in ORDERS:
        start = time.perf_counter()
        made = {name: generate(n, bras) for name, bras in files(n).items()}
        print(f"order {n}: {time.perf_counter() - start:.2f} s")
        for name, blocks in made.items():
            print(lists.write(name, blocks).name)
        lists.print_census(
            by_projection({k: v for x in made.values() for k, v in x.items()})
        )
    load.cache_clear()
    CENSUS.mkdir(parents=True, exist_ok=True)
    rows = (
        f'"{n}":{{\n'
        + ",\n".join(f'"{cls}":{json.dumps(row)}' for cls, row in table.items())
        + "}"
        for n, table in census().items()
    )
    (CENSUS / "residual.json").write_text("{" + ",\n".join(rows) + "}\n")


if __name__ == "__main__":
    main()
