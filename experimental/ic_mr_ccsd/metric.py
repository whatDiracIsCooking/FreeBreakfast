#!/usr/bin/env python3
"""The metric S = <0|tau_rho^+ tau_sigma|0> and the orthogonal operators:
`note/ic_mr_ccsd.md`, "The metric and the orthogonalisation".

`basis(space, c, eta)` is two steps with an interface between them.

**`raw_metric`** gives S over the representatives: the first two core and
the first two virtual orbitals (`representatives`; fewer where there are
fewer) and every active one. By the external labels S has no element
between different sets of them, and what it has depends on them only
through i = j and r = s, so this is all of S. It is a dict from (bra, ket)
over `PAIRS` to a matrix, rows and columns the classes' labels, row-major.
Another source of the same dict will do.

**`orthogonalise`** runs the sequential scheme over it. A partner single
and its double share their external labels, so they are one family; a
family's labels whose externals are equal as sets are an orbit, and the
orbits with the same coincidences (i = j, r = s) one `Block`, with one S
and one X.

**With `gno`** the doubles are first replaced by their form normal-ordered
to the reference (`gno_shift`), a double plus singles of its own family,
tau_d + sum_s tau_s G_sd: G^T S G in the scheme and G X after it, so that X
and every raw amplitude stay over the plain operators.

Flat vectors: raw ones are the classes in order, each row-major
(`flatten`, `unflatten`); orthogonal ones the classes in order, each
class's kept functions contiguous.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import types

import numpy
import operators as op
import rdm
from scipy import sparse
from space import Space

# The operators a kept function is made of: a partner single and its
# double, or a double alone.
FAMILIES = (
    ("ia", "Sir"),
    ("it", "Si"),
    ("at", "Sr"),
    ("Sijrs",),
    ("Sijr",),
    ("Srsi",),
    ("Srs",),
    ("Sij",),
)
# Every (bra, ket) of `raw_metric`; the rest of S is zero or a transpose.
PAIRS = tuple((x, x) for x in op.CLASSES) + tuple(f for f in FAMILIES if len(f) == 2)
CORE, VIRTUAL = "ij", "ars"
# A class whose raw metric is under this keeps nothing.
FLOOR = 1e-12


def sizes(space) -> dict:
    """Class to its label count, in order."""
    return {cls: math.prod(op.shape(space, cls)) for cls in op.CLASSES}


def _offsets(counts: dict) -> dict:
    """Class to its first position in a flat vector."""
    starts = itertools.accumulate(counts.values(), initial=0)
    return dict(zip(counts, starts, strict=False))


def flatten(space, amps: dict) -> numpy.ndarray:
    """`amps` as one raw vector; an absent class is zero."""
    parts = []
    for cls in op.CLASSES:
        t = numpy.asarray(amps.get(cls, numpy.zeros(op.shape(space, cls))))
        if t.shape != op.shape(space, cls):
            raise ValueError(f"{cls}: {t.shape}, not {op.shape(space, cls)}")
        parts.append(t.ravel())
    return numpy.concatenate(parts)


def unflatten(space, flat: numpy.ndarray) -> dict:
    """`flatten`'s inverse, every class present."""
    start = _offsets(sizes(space))
    return {
        cls: flat[start[cls] : start[cls] + n].reshape(op.shape(space, cls))
        for cls, n in sizes(space).items()
    }


# --------------------------------------------------------- the raw metric


def representatives(space) -> tuple[int, int, int]:
    """The (nc, na, nv) `raw_metric`'s labels run over."""
    return min(space.nc, 2), space.na, min(space.nv, 2)


@functools.lru_cache(maxsize=8)
def _small_space(dims: tuple, nelec: tuple) -> Space:
    return Space(*dims, nelec)


def raw_metric(space, c: numpy.ndarray) -> dict:
    """S over the representatives, by `operators.functions` in their own,
    smaller, determinant space; c a reference (a CAS state)."""
    small = _small_space(representatives(space), space.nelec)
    c = small.embed(space.extract(c))
    phi = {cls: op.functions(small, cls, c) for cls in op.CLASSES}
    return {(x, y): (phi[x].T @ phi[y]).toarray() for x, y in PAIRS}


def gno_shift(double: str, gamma: numpy.ndarray) -> numpy.ndarray:
    """G of a double with a partner single, over their active labels (Sir's
    k first): its form normal-ordered to |0> is tau_d + sum_s tau_s G_sd, at
    the same external labels, gamma the active <0|E_tu|0>.

    For a spin singlet (Kutzelnigg and Mukherjee), with E~ = E - gamma,

        e~^{pr}_{qs} = e^{pr}_{qs} - gamma_pq E~_rs - gamma_rs E~_pq
                       + 1/2 gamma_ps E~_rq + 1/2 gamma_rq E~_ps - Gamma2.

    A gamma with one external label is zero, and so is Gamma2 here, <0|tau|0>.
    What is left is

        Sir0  e^{rt}_{iu} - gamma_tu E_ri
        Sir1  e^{tr}_{iu} + 1/2 gamma_tu E_ri
        Si    e^{tu}_{iv} - gamma_uv E_ti + 1/2 gamma_tv E_ui
        Sr    e^{ru}_{tv} - gamma_uv E_rt + 1/2 gamma_ut E_rv

    and nothing for the other five classes: no constant and no single with
    two active labels."""
    na, one = len(gamma), numpy.eye(len(gamma))
    if double == "Sir":
        return numpy.concatenate([-gamma.ravel(), 0.5 * gamma.ravel()])[None]
    if double == "Si":
        g = -numpy.einsum("wt,uv->wtuv", one, gamma)
        g += 0.5 * numpy.einsum("wu,tv->wtuv", one, gamma)
    elif double == "Sr":
        g = -numpy.einsum("wt,uv->wtuv", one, gamma)
        g += 0.5 * numpy.einsum("wv,ut->wtuv", one, gamma)
    else:
        raise ValueError(f"{double} has no partner single")
    return g.reshape(na, na**3)


# ------------------------------------------------------------ the blocks


@dataclasses.dataclass(frozen=True)
class Block:
    """The orbits of one family and one coincidence pattern. Kept function
    kept[o, k] is sum_n x[n, k] tau at raw position raw[o, n], for every
    orbit o. The partner single's n and k come first, and a double's x has
    a singles part.

    `core` and `virtual` are the orbit's external orbitals (each from 0),
    the same for all its operators. So with a Fock operator F without
    core-active-virtual mixing, <k|[F, k]> of orbit o is the sum of
    f_rr over its virtuals less f_ii over its cores (off-diagonal ones
    leave the orbit) plus the active labels' part, which is one number per
    k for the whole block: with [F, tau_n]'s active part sum_m tau_m a_mn,
    the diagonal of x^T s a x."""

    classes: tuple[str, ...]
    raw: numpy.ndarray  # (orbits, n)
    kept: numpy.ndarray  # (orbits, k)
    core: numpy.ndarray  # (orbits, 0 to 2)
    virtual: numpy.ndarray  # (orbits, 0 to 2)
    s: numpy.ndarray  # (n, n)
    x: numpy.ndarray  # (n, k)
    spectra: dict  # class to its eigenvalues here, before the cut


@dataclasses.dataclass(frozen=True)
class Basis:
    """The orthogonal operators at one c. `kept`, `spectra` and `largest`
    are by class: the count, the eigenvalues before the cut over every
    label (a double's of the Schur complement), ascending, and the raw
    metric's largest, which the cut eta is relative to; with `gno` a
    double's are of the shifted operators."""

    space: Space
    eta: float
    blocks: tuple[Block, ...]
    kept: dict
    spectra: dict
    largest: dict

    @property
    def size(self) -> int:
        """The length of an orthogonal vector."""
        return sum(self.kept.values())

    @property
    def slices(self) -> dict:
        """Class to its part of an orthogonal vector."""
        return {
            cls: slice(start, start + self.kept[cls])
            for cls, start in _offsets(self.kept).items()
        }

    def to_raw(self, t: numpy.ndarray) -> dict:
        """Raw amplitudes X t, symmetric under `operators.SWAP`."""
        out = numpy.zeros(sum(sizes(self.space).values()))
        for b in self.blocks:
            out[b.raw] += t[b.kept] @ b.x.T
        return unflatten(self.space, out)

    def to_orthogonal(self, raw: dict) -> numpy.ndarray:
        """X^T R of a raw residual."""
        flat = flatten(self.space, raw)
        out = numpy.zeros(self.size)
        for b in self.blocks:
            out[b.kept] = flat[b.raw] @ b.x
        return out

    def project(self, amps: dict) -> numpy.ndarray:
        """X^T S t: the kept part of T|0> for raw amplitudes t."""
        flat = flatten(self.space, amps)
        out = numpy.zeros(self.size)
        for b in self.blocks:
            out[b.kept] = flat[b.raw] @ (b.s @ b.x)
        return out

    def matrix(self) -> sparse.csc_matrix:
        """X whole: raw positions by kept functions."""
        rows, cols, data = [], [], []
        for b in self.blocks:
            shape = (*b.kept.shape[:1], *b.x.shape)
            rows.append(numpy.broadcast_to(b.raw[:, :, None], shape).ravel())
            cols.append(numpy.broadcast_to(b.kept[:, None, :], shape).ravel())
            data.append(numpy.broadcast_to(b.x, shape).ravel())
        rows, cols, data = (
            numpy.concatenate(x) if x else numpy.zeros(0, dtype=int)
            for x in (rows, cols, data)
        )
        shape = (sum(sizes(self.space).values()), self.size)
        out = sparse.csc_matrix((data.astype(float), (rows, cols)), shape=shape)
        out.eliminate_zeros()
        return out


def _patterns(letters: int, n: int) -> list:
    """The external labels of one kind, by coincidence: (orbits, members,
    letters) arrays of n orbitals' tuples, an orbit's members the
    orderings of one set. Two letters: i < j, then i = j."""
    if letters == 0:
        return [numpy.zeros((1, 1, 0), dtype=int)]
    if letters == 1:
        return [numpy.arange(n).reshape(-1, 1, 1)]
    apart = [((i, j), (j, i)) for i in range(n) for j in range(i + 1, n)]
    equal = [((i, i),) for i in range(n)]
    return [
        numpy.array(apart, dtype=int).reshape(-1, 2, 2),
        numpy.array(equal, dtype=int).reshape(-1, 1, 2),
    ]


def _orbits(space, cls: str):
    """Per coincidence pattern of a class: its positions within the class,
    (orbits, members x inner labels), and the orbits' core and virtual
    orbitals. The external labels lead every class's shape."""
    labels, shape = op.LABELS[cls], op.shape(space, cls)
    core = [x for x, letter in enumerate(labels) if letter in CORE]
    virtual = [x for x, letter in enumerate(labels) if letter in VIRTUAL]
    lead = len(core) + len(virtual)
    inner = math.prod(shape[lead:])
    stride = numpy.array([math.prod(shape[x + 1 : lead]) for x in range(lead)])
    for ij, rs in itertools.product(
        _patterns(len(core), space.nc), _patterns(len(virtual), space.nv)
    ):
        first = ij @ stride[core].astype(int)
        second = rs @ stride[virtual].astype(int)
        # (orbits of ij, of rs, members of ij, of rs), then the inner.
        external = first[:, None, :, None] + second[None, :, None, :]
        count = external.shape[0] * external.shape[1]
        members = external.shape[2] * external.shape[3]
        at = external.reshape(count, members, 1) * inner + numpy.arange(inner)
        yield (
            at.reshape(count, members * inner),
            numpy.repeat(ij[:, 0], rs.shape[0], axis=0),
            numpy.tile(rs[:, 0], (ij.shape[0], 1)),
        )


def _swapped(space, cls: str, at: numpy.ndarray) -> numpy.ndarray:
    """Where in the orbit `at` the label that names the same operator is."""
    shape = op.shape(space, cls)
    index = numpy.arange(math.prod(shape)).reshape(shape)
    where = {x: n for n, x in enumerate(at)}
    swapped = index.transpose(op.SWAP[cls]).flat[at]
    return numpy.array([where[x] for x in swapped], dtype=int)


def _kept_range(s: numpy.ndarray, cut: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """A metric's eigenvalues, and V s^(-1/2) over those above the cut."""
    values, vectors = numpy.linalg.eigh(0.5 * (s + s.T))
    keep = values > cut
    return values, vectors[:, keep] / numpy.sqrt(values[keep])


def orthogonalise(
    space,
    metric: dict,
    eta: float = 1e-6,
    gamma: numpy.ndarray | None = None,
    scale: float | None = None,
) -> Basis:
    """The sequential scheme over a `raw_metric`: a single's s > eta
    s_max(S11), then a double's Schur complement off the kept singles,
    s > eta s_max(S22), s_max the raw metric's over the whole class. With
    `gamma`, the active one-body density, over the `gno_shift`ed doubles.
    With `scale` the cut is absolute, eta times it in every class."""
    nc, na, nv = representatives(space)
    small = types.SimpleNamespace(nc=nc, na=na, nv=nv)
    count, start = sizes(small), _offsets(sizes(space))
    metric = {
        (x, y): numpy.reshape(metric[x, y], (count[x], count[y])) for x, y in PAIRS
    }
    # The patterns of a family that have an orbit, each class's positions
    # there and at the representative orbit.
    patterns = []
    for family in FAMILIES:
        here = zip(*(_orbits(space, cls) for cls in family), strict=True)
        there = zip(*(_orbits(small, cls) for cls in family), strict=True)
        for ours, theirs in zip(here, there, strict=True):
            if ours[0][0].shape[0]:
                patterns.append((family, ours, [x[0][0] for x in theirs]))

    # The scheme's own metric: the raw one, or the shifted doubles'.
    raw_s = metric
    shift = {}
    if gamma is not None:
        shift = {f[1]: gno_shift(f[1], gamma) for f in FAMILIES if len(f) == 2}
        metric = dict(metric)
        for family, _, at in patterns:
            if len(family) == 2:
                (single, double), g = family, shift[family[1]]
                s11 = raw_s[single, single][numpy.ix_(at[0], at[0])]
                s12 = raw_s[single, double][numpy.ix_(at[0], at[1])]
                for cls in family:
                    metric[cls, double] = metric[cls, double].copy()
                metric[single, double][numpy.ix_(at[0], at[1])] += s11 @ g
                metric[double, double][numpy.ix_(at[1], at[1])] += (
                    g.T @ s12 + s12.T @ g + g.T @ s11 @ g
                )

    largest = dict.fromkeys(op.CLASSES, 0.0)
    for family, _, at in patterns:
        for cls, a in zip(family, at, strict=True):
            s = metric[cls, cls][numpy.ix_(a, a)]
            top = numpy.linalg.eigvalsh(s).max(initial=0.0)
            largest[cls] = max(largest[cls], float(top))
    cut = {
        c: eta * (top if scale is None else scale) if top >= FLOOR else math.inf
        for c, top in largest.items()
    }

    made = []
    kept = dict.fromkeys(op.CLASSES, 0)
    spectra = {cls: [] for cls in op.CLASSES}
    for family, ours, at in patterns:
        orbits = ours[0][0].shape[0]
        double = family[-1]
        s = s22 = metric[double, double][numpy.ix_(at[-1], at[-1])]
        x1 = numpy.zeros((0, 0))
        mixing = numpy.zeros((0, len(s22)))
        values = {}
        if len(family) == 2:
            single = family[0]
            s11 = metric[single, single][numpy.ix_(at[0], at[0])]
            s12 = metric[single, double][numpy.ix_(at[0], at[1])]
            values[single], x1 = _kept_range(s11, cut[single])
            half = x1.T @ s12
            mixing = x1 @ half
            s = numpy.block([[s11, s12], [s12.T, s22]])
            s22 = s22 - half.T @ half
        values[double], x2 = _kept_range(s22, cut[double])
        if double in op.SWAP:
            # The antisymmetric part is a zero operator.
            x2 = 0.5 * (x2 + x2[_swapped(space, double, ours[-1][0][0])])
        x = numpy.block([[x1, -mixing @ x2], [numpy.zeros((len(x2), x1.shape[1])), x2]])
        if double in shift:
            # Back over the plain operators, and s with it.
            x[: len(x1)] += shift[double] @ x[len(x1) :]
            s12 = raw_s[single, double][numpy.ix_(at[0], at[1])]
            s22 = raw_s[double, double][numpy.ix_(at[1], at[1])]
            s = numpy.block([[s11, s12], [s12.T, s22]])
        columns = []
        for cls, k in zip(
            family, (x1.shape[1], x2.shape[1])[-len(family) :], strict=True
        ):
            columns.append(kept[cls] + numpy.arange(orbits * k).reshape(orbits, k))
            kept[cls] += orbits * k
            spectra[cls].append(numpy.tile(values[cls], orbits))
        raw = [start[cls] + part[0] for cls, part in zip(family, ours, strict=True)]
        core, virtual = ours[0][1:]
        made.append((family, raw, columns, core, virtual, s, x, values))

    first = _offsets(kept)
    blocks = tuple(
        Block(
            family,
            numpy.hstack(raw),
            numpy.hstack([first[c] + k for c, k in zip(family, columns, strict=True)]),
            *rest,
        )
        for family, raw, columns, *rest in made
    )
    spectra = {
        cls: numpy.sort(numpy.concatenate(v)) if v else numpy.zeros(0)
        for cls, v in spectra.items()
    }
    return Basis(space, eta, blocks, kept, spectra, largest)


def basis(
    space,
    c: numpy.ndarray,
    eta: float = 1e-6,
    gno: bool = False,
    scale: float | None = None,
) -> Basis:
    """The orthogonal operators on the reference c; with `gno`, a singlet,
    from the doubles normal-ordered to it. `scale` is `orthogonalise`'s."""
    gamma = None
    if gno:
        gamma = numpy.zeros((space.na, space.na))
        if sum(space.nelec):
            gamma = rdm.rdm(space.extract(c), space.nelec, 1, ordered=False)
    return orthogonalise(space, raw_metric(space, c), eta, gamma, scale)
