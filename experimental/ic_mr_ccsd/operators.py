#!/usr/bin/env python3
"""The cluster operator T = sum_rho t_rho tau_rho in determinants: the
three singles and eight doubles classes of `note/ic_mr_ccsd.md`, "The
operators", their functions tau_rho|c>, T, T^+ and e^(+-T) on a state, and
every projection <c|tau_rho^+|x> at once.

`space` is a `space.Space`, a state a dense array of `space.shape`, `amps`
a dict from class name to an array of `shape(space, cls)`; a class not in
it is zero. Labels are the note's, each from 0 within its own orbitals.

**One product per double.** The normal-ordered e^{pr}_{qs} = E_pq E_rs -
delta_qr E_ps is a bare product whenever q and r are of different kinds.
`Sr`'s e^{ru}_{tv} is not one in the order E_rt E_uv, but it is e^{ur}_{vt}
= E_uv E_rt, so `PRODUCTS` writes it that way and no class has a delta
term. Every path so raises the core holes plus virtual electrons: what
must vanish (T's CAS block, the series past `max_terms`) is exactly zero.

**The factorisation.** With u[pq, rs] the doubles' amplitudes over the
generators' pairs (p active or virtual, q core or active) and E = E^a + E^b,

    T = A + B + sum (u[pq, rs] + u[rs, pq]) E^a_pq E^b_rs,

A (B) the singles and the same-spin products, a matrix over the alpha
(beta) strings alone. A and B are linear in the amplitudes through a fixed
sparse map and applied as dense products. The last sum is a contraction
over the pairs, one alpha string of the result at a time. `project_t` is
the transpose of all three, so it costs what one T does.
"""

from __future__ import annotations

import functools
import itertools
import math
import weakref

import numpy
from scipy import sparse

SINGLES = ("ia", "it", "at")
DOUBLES = ("Sijrs", "Sijr", "Srsi", "Srs", "Sij", "Sir", "Sr", "Si")
CLASSES = SINGLES + DOUBLES
# Core electrons removed plus virtual electrons added.
WEIGHT = {
    "ia": 2,
    "it": 1,
    "at": 1,
    "Sijrs": 4,
    "Sijr": 3,
    "Srsi": 3,
    "Srs": 2,
    "Sij": 2,
    "Sir": 2,
    "Sr": 1,
    "Si": 1,
}
# A letter's orbitals: i, j core, t, u, v active, a, r, s virtual; k is
# Sir's two operators.
LABELS = {
    "ia": "ia",
    "it": "it",
    "at": "at",
    "Sijrs": "ijrs",
    "Sijr": "ijrt",
    "Srsi": "rsit",
    "Srs": "rstu",
    "Sij": "ijtu",
    "Sir": "irktu",
    "Sr": "rtuv",
    "Si": "ituv",
}
# "pqrs" is E_pq E_rs, "pq" is E_pq; Sir's in the order of k.
PRODUCTS = {
    "ia": ("ai",),
    "it": ("ti",),
    "at": ("at",),
    "Sijrs": ("risj",),
    "Sijr": ("tirj",),
    "Srsi": ("rist",),
    "Srs": ("rtsu",),
    "Sij": ("tiuj",),
    "Sir": ("ritu", "tiru"),
    "Sr": ("uvrt",),
    "Si": ("tiuv",),
}
# The classes that name each operator twice, at (0, 1, 2, 3) and at this.
SWAP = {name: (1, 0, 3, 2) for name in ("Sijrs", "Srs", "Sij")}


def shape(space, cls: str) -> tuple[int, ...]:
    """A class's label shape."""
    count = dict.fromkeys("ij", space.nc) | dict.fromkeys("tuv", space.na)
    count |= dict.fromkeys("ars", space.nv) | {"k": 2}
    return tuple(count[x] for x in LABELS[cls])


def max_terms(space) -> int:
    """The note's K: T^K may be nonzero, T^(K+1) is exactly zero."""
    n = sum(space.nelec)
    return min(2 * space.nc, 2 * space.nv + 2 * space.na - n) + min(
        2 * space.nv, 2 * space.nc + n
    )


def symmetrize(amps: dict) -> dict:
    """The amplitudes with `Sijrs`, `Srs` and `Sij` the mean of t and its
    swap; T is unchanged."""
    return {
        cls: 0.5 * (t + t.transpose(SWAP[cls])) if cls in SWAP else t
        for cls, t in amps.items()
    }


# ------------------------------------------------- one spin's generators


class _Generators:
    """One spin's E_pq over its n strings, p in active + virtual, q in core
    + active, the P pairs row-major; each a signed partial permutation.
    `target[pq, k]` is the string E_pq takes string k to and `sign` the
    factor, n and 0 where it gives nothing, as they are at k = n."""

    def __init__(self, strings, nc: int, na: int):
        self.n = n = strings.n
        pairs = list(itertools.product(range(nc, strings.m), range(nc + na)))
        self.count = len(pairs)
        self.target = numpy.full((self.count, n + 1), n)
        self.sign = numpy.zeros((self.count, n + 1))
        for x, pair in enumerate(pairs):
            e = strings.excitation[pair].tocoo()
            self.target[x, e.col] = e.row
            self.sign[x, e.col] = e.data
        # The doubles have no pair of two active-active generators.
        self.internal = numpy.array(
            [p < nc + na and q >= nc for p, q in pairs], dtype=bool
        )
        pair, source = numpy.nonzero(self.sign[:, :n])
        made, sign = self.target[pair, source], self.sign[pair, source]
        self.up = self._by_string(pair, made, source, sign)
        self.down = self._by_string(pair, source, made, sign)

    def _by_string(self, pair, to, origin, sign) -> tuple:
        """E_pq (`up`) or its transpose (`down`) by the string it makes: a
        list, per string, of (pairs, strings it comes from, signs); the
        matrix (n, P n) taking w[pq, k] to sum_pq E_pq w[pq]; and that
        matrix's transpose."""
        order = numpy.argsort(to, kind="stable")
        cuts = numpy.searchsorted(to[order], numpy.arange(1, self.n))
        split = [numpy.split(x[order], cuts) for x in (pair, origin, sign)]
        gather = sparse.csr_matrix(
            (sign, (to, pair * self.n + origin)), shape=(self.n, self.count * self.n)
        )
        return list(zip(*split, strict=True)), gather, gather.T.tocsr()

    @functools.cached_property
    def singles(self):
        """(n^2, P): column pq is E_pq, row-major."""
        pair, k = numpy.nonzero(self.sign[:, : self.n])
        rows = self.target[pair, k] * self.n + k
        return sparse.csr_matrix(
            (self.sign[pair, k], (rows, pair)), shape=(self.n**2, self.count)
        )

    @functools.cached_property
    def doubles(self):
        """(n^2, P^2): column (pq, rs) is E_pq E_rs, row-major."""
        rows, cols, data = [], [], []
        k = numpy.arange(self.n)
        for rs in range(self.count):
            outer = numpy.flatnonzero(~(self.internal & self.internal[rs]))
            middle = self.target[rs, k]
            sign = self.sign[outer[:, None], middle] * self.sign[rs, k]
            x, y = numpy.nonzero(sign)
            rows.append(self.target[outer[x], middle[y]] * self.n + y)
            cols.append(outer[x] * self.count + rs)
            data.append(sign[x, y])
        rows, cols, data = (
            numpy.concatenate(x) if x else numpy.zeros(0, dtype=int)
            for x in (rows, cols, data)
        )
        return sparse.csr_matrix((data, (rows, cols)), shape=(self.n**2, self.count**2))


_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _generators(space) -> tuple[_Generators, _Generators]:
    for strings in (space.alpha, space.beta):
        if strings not in _CACHE:
            _CACHE[strings] = _Generators(strings, space.nc, space.na)
    return _CACHE[space.alpha], _CACHE[space.beta]


# ----------------------------------------- amplitudes over the generators


def _block(space, product: str) -> tuple[slice, ...]:
    """A product's place in an array over (p, q[, r, s]), p and r counted
    from the first active orbital, q and s from the first core one."""
    nc, na = space.nc, space.na
    create = {"active": slice(0, na), "virtual": slice(na, na + space.nv)}
    annihilate = {"core": slice(0, nc), "active": slice(nc, nc + na)}
    kind = dict.fromkeys("ij", "core") | dict.fromkeys("tuv", "active")
    kind |= dict.fromkeys("ars", "virtual")
    return tuple(
        (annihilate if x % 2 else create)[kind[letter]]
        for x, letter in enumerate(product)
    )


def _places(space, cls: str):
    """Per product of a class: the slice of its amplitudes, the axes that
    take that to the product's order, and `_block`."""
    labels = LABELS[cls].replace("k", "")
    for k, product in enumerate(PRODUCTS[cls]):
        part = (slice(None), slice(None), k) if cls == "Sir" else ()
        yield part, tuple(labels.index(x) for x in product), _block(space, product)


def _spread(space, amps: dict) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The amplitudes over the generators: singles (P,), doubles (P, P)."""
    pair = (space.na + space.nv, space.nc + space.na)
    one, two = numpy.zeros(pair), numpy.zeros(pair * 2)
    for cls, t in amps.items():
        if cls not in LABELS:
            raise ValueError(f"no class {cls!r}")
        if numpy.shape(t) != shape(space, cls):
            raise ValueError(f"{cls}: {numpy.shape(t)}, not {shape(space, cls)}")
        for part, axes, block in _places(space, cls):
            into = one if cls in SINGLES else two
            into[block] += t[part].transpose(axes)
    return one.ravel(), two.reshape(one.size, one.size)


def _collect(space, one: numpy.ndarray, two: numpy.ndarray) -> dict:
    """`_spread`'s transpose: every class."""
    pair = (space.na + space.nv, space.nc + space.na)
    one, two = one.reshape(pair), two.reshape(pair * 2)
    out = {}
    for cls in CLASSES:
        out[cls] = numpy.zeros(shape(space, cls))
        for part, axes, block in _places(space, cls):
            source = one if cls in SINGLES else two
            out[cls][part] = source[block].transpose(numpy.argsort(axes))
    return out


# ------------------------------------------------------------- T on states


class Cluster:
    """T at fixed amplitudes, for a caller that applies it many times."""

    def __init__(self, space, amps: dict):
        self.alpha, self.beta = _generators(space)
        one, two = _spread(space, amps)
        self.a = self._same_spin(self.alpha, one, two)
        self.b = (
            self.a if self.alpha is self.beta else self._same_spin(self.beta, one, two)
        )
        self.mixed = two + two.T

    @staticmethod
    def _same_spin(spin: _Generators, one, two) -> numpy.ndarray:
        flat = spin.singles @ one + spin.doubles @ two.ravel()
        return flat.reshape(spin.n, spin.n)

    def apply(self, c: numpy.ndarray) -> numpy.ndarray:
        """T|c>, c one state or k of them, (*shape, k)."""
        return self._apply(self.a, self.b, self.alpha.up[0], self.beta.up[1], c)

    def apply_adjoint(self, c: numpy.ndarray) -> numpy.ndarray:
        """T^+|c>, c as `apply`'s."""
        return self._apply(self.a.T, self.b.T, self.alpha.down[0], self.beta.down[1], c)

    def _apply(self, a, b, alpha: list, beta, c):
        n = len(c)
        flat = c.reshape(n, -1)
        out = (a @ flat).reshape(c.shape)
        out += c @ b.T if c.ndim == 2 else b @ c
        live = flat.any(axis=1)
        for k, (pair, origin, sign) in enumerate(alpha):
            keep = live[origin]
            if not keep.any():
                continue
            u = self.mixed[pair[keep]] * sign[keep, None]
            w = u.T @ flat[origin[keep]]
            out[k] += beta @ w.reshape(-1, *c.shape[2:])
        return out


def apply_t(space, amps: dict, c: numpy.ndarray) -> numpy.ndarray:
    """T|c>."""
    return Cluster(space, amps).apply(c)


def apply_t_adjoint(space, amps: dict, c: numpy.ndarray) -> numpy.ndarray:
    """T^+|c>."""
    return Cluster(space, amps).apply_adjoint(c)


def exp_t(space, amps: dict, c: numpy.ndarray, sign: int = 1) -> numpy.ndarray:
    """e^(sign T)|c>, the whole series: it ends at the first term that is
    exactly zero, after at most `max_terms`."""
    cluster = Cluster(space, amps)
    out, term = c.copy(), c
    for k in range(1, max_terms(space) + 1):
        term = cluster.apply(term) * (sign / k)
        if not term.any():
            break
        out += term
    return out


def project_t(space, c: numpy.ndarray, x: numpy.ndarray) -> dict:
    """<c|tau_rho^+|x> for every rho, as `amps` with every class: with c
    the reference and x = Hbar|c>, the raw residual. It is the gradient of
    <x|T|c> in the amplitudes, so sum_rho t_rho of it is <x|T|c>."""
    alpha, beta = _generators(space)
    # <x|A|c> = sum_kl A_kl (x c^T)_kl, and <x|B|c> with x^T c.
    one, two = numpy.zeros(alpha.count), numpy.zeros(alpha.count**2)
    for spin, pairing in ((alpha, x @ c.T), (beta, x.T @ c)):
        one += spin.singles.T @ pairing.ravel()
        two += spin.doubles.T @ pairing.ravel()
    mixed = numpy.zeros((alpha.count, alpha.count))
    live = c.any(axis=1)
    for k, (pair, origin, sign) in enumerate(alpha.up[0]):
        keep = live[origin]
        if not keep.any():
            continue
        y = (beta.up[2] @ x[k]).reshape(alpha.count, -1)
        # A pair makes string k from one string, so no pair repeats here.
        mixed[pair[keep]] += sign[keep, None] * (c[origin[keep]] @ y.T)
    return _collect(space, one, two.reshape(mixed.shape) + mixed + mixed.T)


# ---------------------------------------------------------- the functions


def functions(space, cls: str, c: numpy.ndarray) -> sparse.csc_matrix:
    """tau_rho|c> for every label of a class, (space.size, labels), the rows
    the flat state index and the columns row-major. Memory goes as the
    labels times c's nonzeros: c is meant to be a reference."""
    spins = _generators(space)
    n = [spin.n for spin in spins]
    where = numpy.nonzero(c)
    value = c[where]
    dims = shape(space, cls)
    index = numpy.arange(math.prod(dims)).reshape(dims)
    width = space.nc + space.na
    rows, cols, data = [], [], []
    for part, axes, block in _places(space, cls):
        # The class's flat label at each (p, q[, r, s]) of the product.
        label = index[part].transpose(axes)
        grid = numpy.indices(label.shape).reshape(label.ndim, -1)
        orbital = [g + s.start for g, s in zip(grid, block, strict=True)]
        pairs = [orbital[x] * width + orbital[x + 1] for x in range(0, label.ndim, 2)][
            ::-1
        ]
        for order in itertools.product((0, 1), repeat=len(pairs)):
            at = [numpy.broadcast_to(w, (label.size, w.size)) for w in where]
            factor = numpy.broadcast_to(value, at[0].shape)
            for pair, spin in zip(pairs, order, strict=True):
                factor = factor * spins[spin].sign[pair[:, None], at[spin]]
                at[spin] = spins[spin].target[pair[:, None], at[spin]]
            kept = numpy.nonzero(factor)
            rows.append(at[0][kept] * n[1] + at[1][kept])
            cols.append(label.ravel()[kept[0]])
            data.append(factor[kept])
    out = sparse.csc_matrix(
        (numpy.concatenate(data), (numpy.concatenate(rows), numpy.concatenate(cols))),
        shape=(space.size, index.size),
    )
    out.eliminate_zeros()
    return out
