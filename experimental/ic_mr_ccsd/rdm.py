#!/usr/bin/env python3
"""The spin-free reduced density matrices of an active CI vector |0>.

Two layouts (`note/ic_mr_ccsd.md`, "Reduced density matrices"), each an array
of 2n axes of length na, the labels interleaved as p1, q1, ..., pn, qn:

- generator products, dmn = <0|E_p1q1 ... E_pnqn|0>;
- normal-ordered, Gamma_n = <0|e^{p1...pn}_{q1...qn}|0>, the sum over spins of
  <p1+ ... pn+ qn ... q1>. It is zero past the electron count.

Each is one matrix product of half-rank vectors: dmn from the generator
products on |0> (`space.py` at nc = nv = 0), Gamma_n from the states with n
electrons taken out. Neither build uses the other; `to_ordered` and
`to_products` are the map between the layouts.
"""

from __future__ import annotations

import functools
import math

import numpy
import space as sp

# The largest array built, in bytes: rank 6 is 2.0 GB at na = 5, 17 GB at 6.
MAX_BYTES = 8_000_000_000


def size(na: int, rank: int) -> int:
    """The bytes of a rank-`rank` RDM over `na` orbitals; nothing is built."""
    return 8 * na ** (2 * rank)


def rdm(
    ci: numpy.ndarray, nelec: tuple[int, int], rank: int, ordered: bool
) -> numpy.ndarray:
    """dm_rank (`ordered` False) or Gamma_rank (True) of `ci`, real and of
    PySCF's shape (alpha, beta active strings), `nelec` its electrons by spin.

    na is read off ci's shape; with no electron it cannot be, and is 0. The
    array is read-only: it is kept, with the other ranks asked for, until
    another vector is. ValueError past MAX_BYTES, before anything is built.
    """
    ci, nelec = numpy.asarray(ci), tuple(int(k) for k in nelec)
    if rank < 1:
        raise ValueError(f"rank {rank}: an RDM's is at least 1")
    if numpy.iscomplexobj(ci):
        raise ValueError("the CI vector must be real")
    na = _orbitals(ci.shape, nelec)
    if size(na, rank) > MAX_BYTES:
        raise ValueError(
            f"the rank-{rank} RDM over {na} active orbitals is "
            f"{size(na, rank) / 1e9:.1f} GB, over {MAX_BYTES / 1e9:.0f} GB"
        )
    ci = ci.astype(float)
    return _vector(ci.tobytes(), ci.shape, na, nelec).get(rank, bool(ordered))


def to_ordered(dms: list) -> numpy.ndarray:
    """Gamma_n from [dm1, ..., dmn]."""
    x = [None, *(numpy.array(dm, dtype=float) for dm in dms)]
    n = len(dms)
    # x[m] is <E ... E e^(k)>, m pairs in all, the last k normal-ordered.
    for k in range(1, n):
        for m in range(n, k, -1):
            _contractions(x[m], x[m - 1], k, -1)
    return x[n]


def to_products(gammas: list) -> numpy.ndarray:
    """dmn from [Gamma1, ..., Gamma_n]: `to_ordered`'s inverse."""
    x = [None, *(numpy.array(gamma, dtype=float) for gamma in gammas)]
    n = len(gammas)
    for k in range(n - 1, 0, -1):
        for m in range(k + 1, n + 1):
            _contractions(x[m], x[m - 1], k, 1)
    return x[n]


def _contractions(x: numpy.ndarray, lower: numpy.ndarray, k: int, sign: int) -> None:
    """x += sign sum_j delta_{q p_j} lower[..., p in p_j's place, ...], (p, q)
    the pair just before the last k and j over those k."""
    m = x.ndim // 2
    head = m - k - 1
    p, q = 2 * head, 2 * head + 1
    for j in range(head + 1, m):
        labels = list(range(2 * m))
        labels[2 * j] = q
        kept = [a for a in range(2 * m) if a not in (p, q)]
        kept[kept.index(2 * j)] = p
        # A writeable view of x's diagonal q = p_j, that label first.
        view = numpy.einsum(x, labels, [q, *kept])
        view += sign * lower


def _orbitals(shape: tuple, nelec: tuple[int, int]) -> int:
    """The na at which `nelec` electrons have `shape` strings."""
    na = max(nelec)
    if na:
        spin = nelec.index(na)
        while math.comb(na, nelec[spin]) < shape[spin]:
            na += 1
    if shape != tuple(math.comb(na, k) for k in nelec):
        raise ValueError(f"a CI vector of shape {shape} for {nelec} electrons")
    return na


@functools.lru_cache(maxsize=1)
def _vector(data: bytes, shape: tuple, na: int, nelec: tuple) -> _Vector:
    return _Vector(numpy.frombuffer(data).reshape(shape), na, nelec)


class _Vector:
    """One CI vector and the RDMs built of it so far."""

    def __init__(self, ci: numpy.ndarray, na: int, nelec: tuple[int, int]):
        self.ci, self.na, self.nelec = ci, na, nelec
        self.built: dict = {}

    def get(self, rank: int, ordered: bool) -> numpy.ndarray:
        key = (rank, ordered)
        if key not in self.built:
            if self.na == 0:
                out = numpy.zeros((0,) * (2 * rank))
            else:
                out = self._ordered(rank) if ordered else self._products(rank)
            out.flags.writeable = False
            self.built[key] = out
        return self.built[key]

    def _products(self, rank: int) -> numpy.ndarray:
        """<E ... E|0> times E ... E|0>, the longer half the ket."""
        halves = [self.ci.reshape(1, *self.ci.shape)]
        space = sp.Space(0, self.na, 0, self.nelec)
        for _ in range(rank - rank // 2):
            done = [space.expand(c, space.a, space.a) for c in halves[-1]]
            # The new generator is the leftmost: its labels go first.
            new = numpy.stack(done, axis=2)
            halves.append(new.reshape(-1, *self.ci.shape))
        short, ket = halves[rank // 2], halves[-1]
        # <0|E_p1q1 E_p2q2 is E_q2p2 E_q1p1|0>: `short` with its labels reversed.
        axes = 2 * (rank // 2)
        bra = short.reshape(*(self.na,) * axes, -1)
        bra = bra.transpose(*reversed(range(axes)), axes).reshape(len(short), -1)
        out = bra @ ket.reshape(len(ket), -1).T
        return out.reshape((self.na,) * (2 * rank))

    def _ordered(self, rank: int) -> numpy.ndarray:
        """The sum over spin strings of <q's|q's>, |q's> = qn ... q1|0>."""
        na, out = self.na, numpy.zeros((self.na,) * (2 * rank))
        rows = self._annihilated(rank)
        if rows is None:
            return out
        whole = rows.reshape(len(rows), -1)
        # out[p1] has the axes q1, p2, q2, ..., of p2 ... pn, q1 ... qn.
        axes = [rank - 1]
        for k in range(1, rank):
            axes += [k - 1, rank - 1 + k]
        for p in range(na):
            block = rows[:, p].reshape(len(rows), -1).T @ whole
            out[p] = block.reshape((na,) * (2 * rank - 1)).transpose(axes)
        return out

    def _annihilated(self, rank: int) -> numpy.ndarray | None:
        """qn ... q1|0>, shape (spin strings and determinants, q1, ..., qn);
        None if there are too few electrons. The sign (-1)^(alpha electrons)
        of a beta q is left out: it is the same in bra and ket."""
        na = self.na
        layer = {self.nelec: [self.ci[None]]}
        for _ in range(rank):
            new: dict = {}
            for (a, b), states in layer.items():
                for c in states:
                    if a:
                        down = numpy.einsum("xAa,qab->qxAb", _lower(na, a), c)
                        new.setdefault((a - 1, b), []).append(
                            down.reshape(-1, *down.shape[2:])
                        )
                    if b:
                        down = numpy.einsum("xBb,qab->qxaB", _lower(na, b), c)
                        new.setdefault((a, b - 1), []).append(
                            down.reshape(-1, *down.shape[2:])
                        )
            layer = new
        if not layer:
            return None
        rows = [c.reshape(na**rank, -1).T for states in layer.values() for c in states]
        return numpy.concatenate(rows).reshape(-1, *(na,) * rank)


@functools.lru_cache(maxsize=32)
def _lower(na: int, n: int) -> numpy.ndarray:
    """q_x from one spin's n-electron strings to its n - 1 ones:
    (na, strings of n - 1, strings of n)."""
    old, new = sp.Strings(0, na, 0, n), sp.Strings(0, na, 0, n - 1)
    out = numpy.zeros((na, new.n, old.n))
    for k, s in enumerate(old.strings):
        for x in range(na):
            if s >> x & 1:
                parity = (s & ((1 << x) - 1)).bit_count() & 1
                out[x, new.index[s ^ (1 << x)], k] = -1.0 if parity else 1.0
    return out
