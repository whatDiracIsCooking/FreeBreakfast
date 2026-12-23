#!/usr/bin/env python3
"""The raw metric S = <0|tau_rho^+ tau_sigma|0> as generated terms.

The blocks are the ones the external labels leave (`note/ic_mr_ccsd.md`,
"The metric and the orthogonalisation"): each class with itself, and `ia`
with `Sir`, `it` with `Si`, `at` with `Sr`. A block's name is its two
operators', "ia,Sir0", and the ket's labels carry a 2: S["ia,ia"] is over
i, a, i2, a2. Run as a script it writes `data/metric.json`, prints the
census and fails if a pair of classes outside `PAIRS` has a term.
"""

from __future__ import annotations

import functools
import pathlib
import sys

import numpy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import operators  # noqa: E402
import wick  # noqa: E402

from terms import lists  # noqa: E402

COUPLED = (("ia", "Sir"), ("it", "Si"), ("at", "Sr"))
PAIRS = tuple((cls, cls) for cls in operators.CLASSES) + COUPLED


def generate() -> dict:
    """Every block with a term, the bra's class not after the ket's."""
    blocks = {}
    order = operators.CLASSES.index
    for bra in lists.OPERATORS:
        for ket in lists.OPERATORS:
            if order(bra[0]) > order(ket[0]):
                continue
            terms = wick.reduce(wick.tau(*bra).adjoint(), wick.tau(*ket, suffix="2"))
            if terms:
                blocks[f"{lists.key(*bra)},{lists.key(*ket)}"] = terms
    return blocks


@functools.cache
def load() -> dict:
    """The committed blocks."""
    return lists.read("metric")


def _parts(cls: str) -> list:
    """The class's (name in a block's, its k)."""
    return [(lists.key(c, k), k) for c, k in lists.OPERATORS if c == cls]


def active(space, ci: numpy.ndarray, bra: str, ket: str) -> dict:
    """A block by its external deltas, the form that stays small: a tuple
    of (bra label, ket label) pairs -> an array over the active labels, the
    bra's and then the ket's, `Sir`'s k (0, 1) before its t and u. The block
    is the sum of the arrays, each times its deltas. (bra, ket) of `PAIRS`."""
    if (bra, ket) not in PAIRS:
        raise ValueError(f"no block {bra}, {ket}")
    inputs, na = lists.Inputs(space, ci), space.na
    kept = [
        [x for x in labels if wick.space_of(x) == "a"]
        for labels in (wick.labels(bra), wick.labels(ket, "2"))
    ]
    free = (*kept[0], *kept[1])
    shape = [
        n
        for cls, labels in zip((bra, ket), kept, strict=True)
        for n in ([2] if cls == "Sir" else []) + [na] * len(labels)
    ]
    out: dict = {}
    for left, k in _parts(bra):
        for right, l in _parts(ket):  # noqa: E741
            split: dict = {}
            for t in load()[f"{left},{right}"]:
                outer = tuple(d for d in t.deltas if wick.space_of(d[0]) != "a")
                inner = tuple(d for d in t.deltas if d not in outer)
                split.setdefault(outer, []).append(t._replace(deltas=inner))
            at = [slice(None)] * len(shape)
            if k is not None:
                at[0] = k
            if l is not None:
                at[(k is not None) + len(kept[0])] = l
            for outer, terms in split.items():
                into = out.setdefault(outer, numpy.zeros(shape))
                into[tuple(at)] += inputs.evaluate(terms, free)
    return out


def block(space, ci: numpy.ndarray, bra: str, ket: str) -> numpy.ndarray:
    """S over the two classes' whole label shapes, the bra's axes first."""
    labels = [
        [x + suffix for x in operators.LABELS[cls]]
        for cls, suffix in ((bra, ""), (ket, "2"))
    ]
    every = (*labels[0], *labels[1])
    number = {x: n for n, x in enumerate(every)}
    # `active` has the k's in their classes' places among the active labels.
    kept = [x for x in every if x[0] == "k" or wick.space_of(x) == "a"]
    length = {"c": space.nc, "v": space.nv}
    out = numpy.zeros((*operators.shape(space, bra), *operators.shape(space, ket)))
    for outer, value in active(space, ci, bra, ket).items():
        operands = [value, [number[x] for x in kept]]
        for p, q in outer:
            eye = numpy.eye(length[wick.space_of(p)])
            operands += [eye, [number[p], number[q]]]
        out += numpy.einsum(*operands, [number[x] for x in every], optimize=True)
    return out


def main() -> None:
    blocks = generate()
    made = {tuple(x.rstrip("01") for x in name.split(",")) for name in blocks}
    if made != set(PAIRS):
        raise SystemExit(f"blocks beside the note's: {sorted(made ^ set(PAIRS))}")
    print(lists.write("metric", blocks))
    lists.print_census(blocks)


if __name__ == "__main__":
    main()
