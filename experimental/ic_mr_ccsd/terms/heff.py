#!/usr/bin/env python3
"""The effective Hamiltonian's terms: P_CAS Hbar P_CAS as an operator of
the active space, order by order.

One block an order, "0", "1" and "2", the n-fold commutator over n! with T
the whole of the eleven classes, its reference left open: each term is over
active normal-ordered e^{p1..pn}_{q1..qn}, not an RDM. Summed over the core
and virtual labels they are the coefficients W_n of

    P_CAS Hbar P_CAS = W_0 + sum_n sum W_n[p1, q1, ...] e^{p1..pn}_{q1..qn}

and `ActiveOperator` applies that to active CI vectors, by `space.py` at
nc = nv = 0. No determinant outside the CAS is made, and `space` needs only
its counts (`lists.Sizes`). Run as a script it writes `data/heff.*` and
prints the census.
"""

from __future__ import annotations

import functools
import pathlib
import sys
import time
from fractions import Fraction

import numpy
from scipy import sparse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import space as sp  # noqa: E402
import wick  # noqa: E402

from terms import lists  # noqa: E402

ORDERS = (0, 1, 2)
# `ActiveOperator` halves a rank into two generators to the left and the
# rest, at most two, to the right.
MAX_RANK = 4


def generate() -> dict:
    """The three blocks."""
    t = lists.cluster()
    nested = wick.hamiltonian()
    blocks = {}
    for n in ORDERS:
        if n:
            nested = Fraction(1, n) * wick.commutator(nested, t)
        blocks[str(n)] = wick.reduce(nested, operator=True)
    return blocks


@functools.cache
def load() -> dict:
    """The committed blocks."""
    return lists.read("heff")


def coefficients(space, h, g, amps: dict, order: int) -> dict:
    """n -> W_n, (na,) * 2n interleaved, of Hbar cut after the `order`-fold
    commutator, 0 to 2. W_n is not symmetrised, and one with n over the
    active electron count, which acts as zero, is left out."""
    if order not in ORDERS:
        raise ValueError(f"order {order}: the lists have 0, 1 and 2")
    terms = [t for n in range(order + 1) for t in load()[str(n)]]
    return lists.Inputs(space, None, h, g, amps).operator(terms)


def operator(space, h, g, amps: dict, order: int) -> ActiveOperator:
    """P_CAS Hbar P_CAS, to be applied or made dense."""
    w = coefficients(space, h, g, amps, order)
    return ActiveOperator(w, space.na, tuple(space.nelec))


def heff(space, h, g, amps: dict, order: int) -> numpy.ndarray:
    """`hbar.heff`'s matrix, over the CAS determinants in ci.ravel()'s order."""
    return operator(space, h, g, amps, order).matrix()


class ActiveOperator:
    """sum_n W_n e_n on the active CI vectors of `nelec` electrons."""

    def __init__(self, w: dict, na: int, nelec: tuple[int, int]):
        self.x = to_products(w, na)
        self.na = na
        self.column, self.row, self.shape = _generators(na, nelec)

    def apply(self, ci: numpy.ndarray) -> numpy.ndarray:
        """The operator on one vector, (alpha, beta active strings)."""
        if numpy.shape(ci) != self.shape:
            raise ValueError(f"a CI vector of shape {numpy.shape(ci)}")
        return self._apply(numpy.reshape(ci, (-1, 1))).reshape(self.shape)

    def matrix(self) -> numpy.ndarray:
        """The operator dense, (determinants, determinants); not symmetric."""
        return self._apply(numpy.eye(self.row.shape[0]))

    def _apply(self, c: numpy.ndarray) -> numpy.ndarray:
        """On k vectors, (determinants, k)."""
        size, k = c.shape
        pairs = self.na**2
        # kets[r] is E ... E|c>, r generators: (pairs^r, size k).
        kets = [c.reshape(1, -1)]
        for _ in range(max(0, len(self.x) - 3)):
            kets.append(self._raise(kets[-1], size, k))
        out = self.x[0] * c
        if len(self.x) > 1:
            # What stands right of the leftmost generator, then of the two.
            left = numpy.multiply.outer(self.x[1].ravel(), kets[0][0])
            if len(self.x) > 2:
                inner = sum(
                    x.reshape(pairs**2, -1) @ ket
                    for x, ket in zip(self.x[2:], kets, strict=False)
                )
                inner = inner.reshape(pairs, pairs, size, k).transpose(1, 2, 0, 3)
                more = self.row @ inner.reshape(pairs * size, pairs * k)
                left += (
                    more.reshape(size, pairs, k).transpose(1, 0, 2).reshape(pairs, -1)
                )
            out += self.row @ left.reshape(pairs * size, k)
        return out

    def _raise(self, kets, size: int, k: int) -> numpy.ndarray:
        """E_pq on each ket, the new pair the first: (pairs n, size k)."""
        n = len(kets)
        flat = kets.reshape(n, size, k).transpose(1, 0, 2).reshape(size, n * k)
        out = (self.column @ flat).reshape(-1, size, n, k)
        return out.transpose(0, 2, 1, 3).reshape(-1, size * k)


@functools.lru_cache(maxsize=8)
def _generators(na: int, nelec: tuple[int, int]) -> tuple:
    """E_pq over the flat CAS determinants, (p, q) row-major: stacked,
    (pairs size, size), and side by side; and a CI vector's shape."""
    space = sp.Space(0, na, 0, nelec)
    one_a, one_b = (sparse.identity(n, format="csr") for n in space.shape)
    e = [
        sparse.kron(space.alpha.excitation[(p, q)], one_b)
        + sparse.kron(one_a, space.beta.excitation[(p, q)])
        for p in space.a
        for q in space.a
    ]
    if not e:
        empty = sparse.csr_matrix((0, space.size))
        return empty, empty.T.tocsr(), space.shape
    column, row = (join(e, format="csr") for join in (sparse.vstack, sparse.hstack))
    return column, row, space.shape


def to_products(w: dict, na: int) -> list:
    """[X_0, X_1, ...] with sum_n X_n[p1, q1, ...] E_p1q1 ... E_pnqn =
    sum_n W_n e_n: the note's map between the two layouts, on coefficients.
    One generator at a time,

        e^{p p1..}_{q q1..} = E_pq e^{p1..}_{q1..} - sum_j delta_{q p_j}
                              e^{.. p ..}_{q1..}, p in p_j's place."""
    top = max(w, default=0)
    if top > MAX_RANK:
        raise ValueError(f"rank {top}, over {MAX_RANK}")
    x = [numpy.array(w.get(n, numpy.zeros((na,) * (2 * n)))) for n in range(top + 1)]
    # After the pass at k, the last k generators of each x[m] are still
    # normal-ordered; an x[m] gives to x[m - 1] once that has had its pass.
    for k in range(top - 1, 0, -1):
        for m in range(k + 1, top + 1):
            p, q = 2 * (m - k - 1), 2 * (m - k - 1) + 1
            for j in range(m - k, m):
                labels = list(range(2 * m))
                labels[2 * j] = q
                kept = [a for a in range(2 * m) if a not in (p, q)]
                kept[kept.index(2 * j)] = p
                x[m - 1] -= numpy.einsum(x[m], labels, kept)
    return x


def main() -> None:
    start = time.perf_counter()
    blocks = generate()
    print(f"{time.perf_counter() - start:.2f} s")
    print(lists.write("heff", blocks))
    lists.print_census(blocks)


if __name__ == "__main__":
    main()
