#!/usr/bin/env python3
"""The determinant space every oracle module of this prototype works in.

The orbitals are the correlated ones, core, active, virtual in that order
(nc + na + nv = m), numbered from 0; frozen orbitals are in no array here. A
string is a bitmask, bit p orbital p, and a spin's strings ascend by it, so
with no cap they are PySCF's in PySCF's order (`fci.cistring.make_strings`)
and an FCI vector of `direct_spin1` is a state as it stands. A determinant's
sign is PySCF's: the alpha creators left of the beta ones, each spin's
E^sigma_pq = p+ q with the parity of the electrons between p and q.

A state is a dense real array of shape (alpha strings, beta strings), and
E_pq C = E^a_pq C + C (E^b_pq)^T. No string is left out unless a cap says so
(`holes`, `particles`: the most core holes and virtual electrons of one
spin), because e^T goes past the two and two of
`tools/emit/caspt2_reference.py`'s `Strings`. Under a cap an excitation out
of the space is dropped, so a product of two generators loses the terms
that pass through what was left out; without one every product is exact.

`note/ic_mr_ccsd.md`, "The oracle's space", fixes the names.
"""

from __future__ import annotations

import functools
import itertools
import math

import numpy
from pyscf.fci import cistring, spin_op
from scipy import sparse

# The most determinants of an oracle case (the note, "The cap").
MAX_DETERMINANTS = 300_000


class Strings:
    """One spin's strings, `n` electrons in nc + na + nv orbitals, ascending;
    `index` a string's position, `cas` the positions of those with the core
    full and the virtuals empty (their active parts ascending)."""

    def __init__(
        self,
        nc: int,
        na: int,
        nv: int,
        n: int,
        holes: int | None = None,
        particles: int | None = None,
    ):
        self.m = nc + na + nv
        core, occupied = (1 << nc) - 1, nc + na
        if not 0 <= n <= self.m:
            raise ValueError(f"{n} electrons of one spin in {self.m} orbitals")
        strings = []
        for orbitals in itertools.combinations(range(self.m), n):
            s = sum(1 << p for p in orbitals)
            if holes is not None and nc - (s & core).bit_count() > holes:
                continue
            if particles is not None and (s >> occupied).bit_count() > particles:
                continue
            strings.append(s)
        self.strings = sorted(strings)
        self.n = len(self.strings)
        self.index = {s: k for k, s in enumerate(self.strings)}
        self.cas = numpy.array(
            [
                k
                for k, s in enumerate(self.strings)
                if s & core == core and s >> occupied == 0
            ],
            dtype=int,
        )
        self.excitation = self._excitations()
        self._cache: dict = {}

    def _excitations(self) -> dict:
        """E^sigma_pq for every (p, q), CSR of shape (n, n), entries +-1."""
        m = self.m
        entries = {(p, q): ([], [], []) for p in range(m) for q in range(m)}
        for k, s in enumerate(self.strings):
            for q in range(m):
                if not s >> q & 1:
                    continue
                removed = s ^ (1 << q)
                below_q = (removed & ((1 << q) - 1)).bit_count()
                for p in range(m):
                    if removed >> p & 1:
                        continue
                    target = self.index.get(removed | (1 << p))
                    if target is None:
                        continue
                    parity = below_q + (removed & ((1 << p) - 1)).bit_count()
                    rows, cols, data = entries[(p, q)]
                    rows.append(target)
                    cols.append(k)
                    data.append(-1.0 if parity & 1 else 1.0)
        return {
            key: sparse.csr_matrix((d, (r, c)), shape=(self.n, self.n))
            for key, (r, c, d) in entries.items()
        }

    def column(self, ps: tuple, qs: tuple):
        """The E^sigma_pq stacked, (p, q) row-major: (len(ps) len(qs) n, n)."""
        return self._joined(sparse.vstack, ps, qs)

    def row(self, ps: tuple, qs: tuple):
        """The same side by side: (n, len(ps) len(qs) n)."""
        return self._joined(sparse.hstack, ps, qs)

    def _joined(self, join, ps: tuple, qs: tuple):
        key = (join is sparse.vstack, ps, qs)
        if key not in self._cache:
            blocks = [self.excitation[(p, q)] for p in ps for q in qs]
            self._cache[key] = join(blocks, format="csr")
        return self._cache[key]

    @functools.cached_property
    def pairs(self):
        """E_pq + E_qp (E_pp at p = q) over the P pairs p >= q, side by side:
        (n, P n). Each is symmetric, so the transpose is them stacked."""
        e = self.excitation
        return sparse.hstack(
            [
                e[(p, q)] + e[(q, p)] if p != q else e[(p, p)]
                for p in range(self.m)
                for q in range(p + 1)
            ],
            format="csr",
        )

    @functools.cached_property
    def pairs_by_string(self) -> list:
        """`pairs` a string at a time: per string made, (the pairs, the
        strings they come from, the signs). No pair is there twice."""
        x = self.pairs
        cuts = x.indptr[1:-1]
        columns = numpy.split(x.indices, cuts)
        return [
            (*numpy.divmod(column, self.n), sign)
            for column, sign in zip(columns, numpy.split(x.data, cuts), strict=True)
        ]

    @functools.cached_property
    def pair_products(self):
        """(n^2, P^2): column (x, y) is the pair x times the pair y, row-major."""
        count = self.m * (self.m + 1) // 2
        made, sources = self.pairs.tocoo(), self.pairs_by_string
        size = numpy.array([len(pair) for pair, _, _ in sources], dtype=int)
        x, middle = numpy.divmod(made.col, self.n)
        # Every (x, middle) that makes a string, by every (y, k) making middle.
        inner = [sources[k] for k in middle]
        y, k, sign = (
            numpy.concatenate([part[z] for part in inner]) if inner else numpy.zeros(0)
            for z in range(3)
        )
        repeat = size[middle]
        rows = numpy.repeat(made.row.astype(int), repeat) * self.n + k
        cols = numpy.repeat(x.astype(int), repeat) * count + y
        return sparse.csr_matrix(
            (numpy.repeat(made.data, repeat) * sign, (rows, cols)),
            shape=(self.n**2, count**2),
        )

    def same_spin(self, one: numpy.ndarray, two: numpy.ndarray) -> numpy.ndarray:
        """sum_x one[x] pair_x + 1/2 sum_xy two[x, y] pair_x pair_y, (n, n)."""
        n = self.n
        out = 0.5 * (self.pair_products @ two.ravel()).reshape(n, n)
        x = self.pairs.tocoo()
        pair, source = numpy.divmod(x.col, n)
        numpy.add.at(out, (x.row, source), one[pair] * x.data)
        return out


class Space:
    """The determinants of `nelec` = (alpha, beta) active electrons over a
    doubly occupied core of nc. `shape` is a state's, `size` its length;
    `c`, `a`, `v` the core, active and virtual orbitals' ranges."""

    def __init__(
        self,
        nc: int,
        na: int,
        nv: int,
        nelec: tuple[int, int],
        holes: int | None = None,
        particles: int | None = None,
    ):
        self.nc, self.na, self.nv, self.m = nc, na, nv, nc + na + nv
        self.nelec = tuple(int(k) for k in nelec)
        if not all(0 <= k <= na for k in self.nelec):
            raise ValueError(f"{self.nelec} active electrons in {na} orbitals")
        self.holes, self.particles = holes, particles
        self.c = range(nc)
        self.a = range(nc, nc + na)
        self.v = range(nc + na, self.m)
        count = math.prod(self._count(k) for k in self.nelec)
        if count > MAX_DETERMINANTS:
            raise ValueError(f"{count} determinants, over {MAX_DETERMINANTS}")
        self.alpha = Strings(nc, na, nv, nc + self.nelec[0], holes, particles)
        self.beta = (
            self.alpha
            if self.nelec[0] == self.nelec[1]
            else Strings(nc, na, nv, nc + self.nelec[1], holes, particles)
        )
        self.shape = (self.alpha.n, self.beta.n)
        self.size = self.alpha.n * self.beta.n

    def _count(self, active: int) -> int:
        """One spin's strings, without making them."""
        holes = self.nc if self.holes is None else min(self.holes, self.nc)
        particles = self.nv if self.particles is None else min(self.particles, self.nv)
        return sum(
            math.comb(self.nc, h)
            * math.comb(self.nv, p)
            * math.comb(self.na, active + h - p)
            for h in range(holes + 1)
            for p in range(particles + 1)
            if active + h - p >= 0
        )

    def apply(self, p: int, q: int, c: numpy.ndarray) -> numpy.ndarray:
        """E_pq|c>."""
        # (E^b_pq)^T = E^b_qp, and C S = (S^T C^T)^T for a sparse S.
        return (
            self.alpha.excitation[(p, q)] @ c + (self.beta.excitation[(p, q)] @ c.T).T
        )

    def expand(self, c: numpy.ndarray, ps, qs) -> numpy.ndarray:
        """E_pq|c> for p in `ps`, q in `qs`: (len(ps), len(qs), *shape)."""
        ps, qs = tuple(ps), tuple(qs)
        if not ps or not qs:
            return numpy.zeros((len(ps), len(qs), *self.shape))
        out = self._column(self.alpha.column(ps, qs), self.beta.column(ps, qs), c)
        return out.reshape(len(ps), len(qs), *self.shape)

    def gather(self, w: numpy.ndarray, ps, qs) -> numpy.ndarray:
        """sum_pq E_pq|w_pq> over p in `ps`, q in `qs`, w as `expand`'s."""
        ps, qs = tuple(ps), tuple(qs)
        if not ps or not qs:
            return numpy.zeros(self.shape)
        return self._row(self.alpha.row(ps, qs), self.beta.row(ps, qs), w)

    def _column(self, alpha, beta, c):
        """Stacked operators on a state: (operators, *shape)."""
        na, nb = self.shape
        out = (alpha @ c).reshape(-1, na, nb)
        out += (beta @ c.T).reshape(-1, nb, na).transpose(0, 2, 1)
        return out

    def _row(self, alpha, beta, w):
        """The sum over side-by-side operators, each on its own w[k]."""
        na, nb = self.shape
        w = w.reshape(-1, na, nb)
        flat_b = w.transpose(0, 2, 1).reshape(-1, na)
        return alpha @ w.reshape(-1, nb) + (beta @ flat_b).T

    def apply_h(
        self, c: numpy.ndarray, h: numpy.ndarray, g: numpy.ndarray
    ) -> numpy.ndarray:
        """H|c>, H = sum h_pq E_pq + 1/2 sum (pq|rs) (E_pq E_rs - delta_qr
        E_ps), g[p, q, r, s] = (pq|rs). h must be symmetric and g eightfold
        symmetric (ValueError if not); no constant is added."""
        return self._h_rows(c[..., None], h, g, range(self.alpha.n))[..., 0]

    def apply_h_cas(
        self, c: numpy.ndarray, h: numpy.ndarray, g: numpy.ndarray
    ) -> numpy.ndarray:
        """P_CAS H on k states at once, c of shape (*shape, k): the active CI
        vectors, (alpha, beta active strings, k). It makes the CAS alpha
        strings' rows alone."""
        return self._h_rows(c, h, g, self.alpha.cas)[:, self.beta.cas]

    def _h_rows(self, c, h, g, rows) -> numpy.ndarray:
        """The alpha strings `rows` of H on the k states (*shape, k).

        H = H^a + H^b + sum_xy (x|y) pair^a_x pair^b_y over the pairs x, y
        of `Strings.pairs`: a matrix over one spin's strings each, and a
        contraction, one alpha string of the result at a time."""
        _check_symmetry(h, g)
        hprime = h - 0.5 * numpy.einsum("prrq->pq", g)
        p, q = numpy.tril_indices(self.m)
        one, two = hprime[p, q], g[p, q][:, p, q]
        a = self.alpha.same_spin(one, two)
        b = a if self.alpha is self.beta else self.beta.same_spin(one, two)
        (na, nb), k = self.shape, c.shape[2]
        rows = numpy.asarray(rows)
        out = (a[rows] @ c.reshape(na, -1)).reshape(len(rows), nb, k)
        if k == 1:
            out[..., 0] += c[rows, :, 0] @ b.T
        else:
            out += b @ c[rows]
        live = c.any(axis=(1, 2))
        for x, row in enumerate(rows):
            pair, source, sign = self.alpha.pairs_by_string[row]
            keep = live[source]
            if not keep.any():
                continue
            u = two[:, pair[keep]] * sign[keep]
            w = u @ c[source[keep]].reshape(-1, nb * k)
            out[x] += self.beta.pairs @ w.reshape(-1, k)
        return out

    def embed(self, ci: numpy.ndarray) -> numpy.ndarray:
        """An active CI vector (PySCF's, shape (alpha, beta) active strings;
        [[1.0]] at na = 0) as a state, the core doubly occupied."""
        out = numpy.zeros(self.shape)
        out[numpy.ix_(self.alpha.cas, self.beta.cas)] = ci
        return out

    def extract(self, c: numpy.ndarray) -> numpy.ndarray:
        """The CAS block of a state as an active CI vector: `embed`'s
        adjoint, and its inverse on a CAS state."""
        return c[numpy.ix_(self.alpha.cas, self.beta.cas)]

    def project_cas(self, c: numpy.ndarray) -> numpy.ndarray:
        """P_CAS|c>."""
        return self.embed(self.extract(c))


def _check_symmetry(h: numpy.ndarray, g: numpy.ndarray) -> None:
    scale = 1e-12 * max(1.0, abs(g).max(initial=0.0), abs(h).max(initial=0.0))
    for a, b in ((h, h.T), (g, g.transpose(1, 0, 2, 3)), (g, g.transpose(2, 3, 0, 1))):
        if abs(a - b).max(initial=0.0) > scale:
            raise ValueError("h must be symmetric and g eightfold symmetric")


def random_integrals(m: int, rng: numpy.random.Generator) -> tuple:
    """A seeded h (m, m) and g (m, m, m, m) with the symmetries of real
    orbitals, the entries of order one."""
    h = rng.uniform(-1.0, 1.0, (m, m))
    g = rng.uniform(-1.0, 1.0, (m, m, m, m))
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    return 0.5 * (h + h.T), 0.125 * (g + g.transpose(2, 3, 0, 1))


def random_singlet(
    na: int, nelec: tuple[int, int], rng: numpy.random.Generator
) -> numpy.ndarray:
    """A seeded normalised active CI vector of S = 0 (nelec's two equal): a
    random one projected onto the null space of S^2."""
    shape = tuple(cistring.num_strings(na, k) for k in nelec)
    size = math.prod(shape)
    s2 = numpy.array(
        [
            spin_op.contract_ss(e.reshape(shape), na, tuple(nelec)).ravel()
            for e in numpy.eye(size)
        ]
    )
    values, vectors = numpy.linalg.eigh(0.5 * (s2 + s2.T))
    null = vectors[:, abs(values) < 1e-8]
    c = null @ (null.T @ rng.standard_normal(size))
    return (c / numpy.linalg.norm(c)).reshape(shape)
