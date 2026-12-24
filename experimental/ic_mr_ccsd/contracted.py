#!/usr/bin/env python3
"""The contracted solver: icMRCCSD at commutator order 0, 1 or 2 from the
generated terms over the active RDMs, no determinant outside the CAS made.

`icmrccsd(state, order, eta)` is `solve.icmrccsd`, its loop, preconditioner
and stopping rules, on `Contracted` in place of `solve.Determinants`: the
metric from `terms/metric.py`, the residual from `terms/residual.py`, the
energy from `terms/energy.py` and H_eff from `terms/heff.py`, all at the
current active vector and at one `order`. The space is `lists.Sizes`, its
counts alone.

**The residual is evaluated factored.** `Residual` takes the committed
lists as they are and only regroups them: terms that share a tensor on the
same labels are summed over the rest of their factors first, and multiplied
by it once, level by level (`_factor`). A sum with no amplitude in it, of h,
g and Gamma alone, is made once per active vector. The value is
`residual.raw_residual`'s, which evaluates term by term.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import heapq
import itertools
import math

import metric
import numpy
import operators as op
import solve
import wick
from terms import energy, heff, lists, residual
from terms import metric as terms_metric

ORDERS = residual.ORDERS
# The most elements of a sum of partial products, unless a term has no
# smaller way: the tensors it is multiplied with are of this size.
INTERMEDIATE = 30_000


class Contracted:
    """The equations of `state` over its active RDMs, as `solve.converge`
    takes them; `order` 0 to 2, the residual's, the energy's and H_eff's."""

    def __init__(self, state: dict, order: int):
        if order not in ORDERS:
            raise ValueError(f"order {order}: the lists have {ORDERS}")
        counts = (int(state[k]) for k in ("nc", "na", "nv"))
        self.space = lists.Sizes(*counts, tuple(state["nelec"]))
        self.h, self.g, self.order = state["h"], state["g"], order
        self.factored = Residual(self.space, self.h, self.g, order)

    def basis(self, ci, eta: float) -> metric.Basis:
        return metric.orthogonalise(self.space, raw_metric(self.space, ci), eta)

    def residual(self, amps: dict, ci) -> dict:
        return self.factored(ci, amps)

    def energy(self, amps: dict, ci) -> float:
        return energy.energy(self.space, ci, self.h, self.g, amps, self.order)

    def heff(self, amps: dict) -> numpy.ndarray:
        return heff.heff(self.space, self.h, self.g, amps, self.order)


def icmrccsd(state: dict, order: int, eta: float = 1e-6, **options) -> dict:
    """`solve.icmrccsd`'s result and `options`, by the contracted equations."""
    equations = Contracted(state, order)
    return solve.icmrccsd(state, order, eta, equations=equations, **options)


def raw_metric(space, ci: numpy.ndarray) -> dict:
    """`metric.raw_metric`'s dict from the generated terms."""
    small = lists.Sizes(*metric.representatives(space), space.nelec)
    return {pair: terms_metric.block(small, ci, *pair) for pair in metric.PAIRS}


# ------------------------------------------------------- the factored residual


@dataclasses.dataclass(frozen=True)
class _Sum:
    """sum c X + sum P Y over the labels `out`: `leaves` the (c, X), X a
    (tensor, labels) or None for 1, `parts` the (P, Y), P a (tensor, labels)
    and Y another `_Sum`. `fixed`: no amplitude is anywhere in it."""

    out: tuple
    leaves: list
    parts: list
    fixed: bool


@functools.cache
def _permutations(name: str) -> tuple:
    """The axis permutations that leave a tensor unchanged; () for none."""
    if not name.startswith("gamma"):
        return wick.SYMMETRY.get(name, ())
    pairs = itertools.permutations(range(int(name[5:])))
    # The pairs in any order, and each one's p and q exchanged in all.
    return tuple(
        tuple(2 * k + (x ^ flip) for k in pair for x in (0, 1))
        for pair in pairs
        for flip in (0, 1)
    )


def _canonical(factor: tuple, out: set, depth: int) -> tuple[tuple, dict]:
    """A (tensor, labels) with the labels not in `out` renamed by where they
    stand, by the symmetry that gives the least; and the renaming."""
    name, labels = factor
    best = None
    for perm in _permutations(name) or (range(len(labels)),):
        new: dict = {}
        for x in (labels[k] for k in perm):
            if x not in new:
                free = x in out or x[0].isdigit()
                summed = f"{wick._SUMMED.get(wick.space_of(x))}{depth}_{len(new)}"
                new[x] = x if free else summed
        renamed = tuple(new[labels[k]] for k in perm)
        if best is None or renamed < best[0]:
            best = renamed, new
    return (name, best[0]), best[1]


def _factor(terms: list, out: tuple, lengths: dict, depth: int = 0) -> _Sum:
    """The sum of `terms`, (coefficient, factors) each and a factor a
    (tensor, labels), over the labels `out`, which each term has all of.

    Every term may give up any one factor whose remainder is not too large;
    the factor that the most terms can share is taken out of those first."""
    leaves, shared = [], collections.defaultdict(list)
    for n, (c, factors) in enumerate(terms):
        if len(factors) < 2:
            leaves.append((c, factors[0] if factors else None))
            continue
        ways = []
        for k, factor in enumerate(factors):
            taken, new = _canonical(factor, set(out), depth)
            rest = [(name, ls) for j, (name, ls) in enumerate(factors) if j != k]
            here = {x for _, ls in rest for x in ls if not x[0].isdigit()}
            # Not summed inside the remainder: `out`'s and the factor's.
            inner = tuple(sorted(new.get(x, x) for x in here if x in new or x in out))
            rest = tuple((name, tuple(new.get(x, x) for x in ls)) for name, ls in rest)
            size = math.prod(lengths[wick.space_of(x)] for x in inner)
            ways.append((size, (taken, inner), (c, rest)))
        most = max(INTERMEDIATE, min(size for size, *_ in ways))
        for size, key, rest in ways:
            if size <= most:
                shared[key].append((n, rest))
    parts, done = [], set()
    # An amplitude before h, g or Gamma, so that what is left is fixed.
    queue = [(-len(v), k[0][0][:2] != "t_", k) for k, v in shared.items()]
    heapq.heapify(queue)
    while queue:
        count, other, key = heapq.heappop(queue)
        # One term can be here twice, by two like factors.
        left = {n: rest for n, rest in shared[key] if n not in done}
        if len(left) < -count:
            if left:
                shared[key] = list(left.items())
                heapq.heappush(queue, (-len(left), other, key))
            continue
        done |= left.keys()
        inner = _factor(list(left.values()), key[1], lengths, depth + 1)
        parts.append((key[0], inner))
    names = [x[0] for _, x in leaves if x] + [p[0] for p, _ in parts]
    fixed = all(name[:2] != "t_" for name in names) and all(y.fixed for _, y in parts)
    return _Sum(out, leaves, parts, fixed)


@functools.lru_cache(maxsize=4)
def _plan(space: lists.Sizes, order: int) -> list:
    """(class, Sir's k, the deltas, `_Sum`) for the residual through `order`,
    without the terms that are zero at these counts."""
    lengths = {"c": space.nc, "a": space.na, "v": space.nv}
    out = []
    for cls, k in lists.OPERATORS:
        free, groups = wick.labels(cls), collections.defaultdict(list)
        blocks = [residual.by_projection(residual.load(n)) for n in range(order + 1)]
        for t in (t for block in blocks for t in block[lists.key(cls, k)]):
            factors = t.tensors
            if t.pairs:
                gamma = (f"gamma{t.rank}", tuple(itertools.chain(*t.pairs)))
                factors = (*factors, gamma)
            used = {x for _, ls in factors for x in ls if not x[0].isdigit()}
            here = [wick.space_of(x) for x in used.union(free)]
            if t.rank > sum(space.nelec) or not all(lengths[s] for s in here):
                continue
            c, deltas = float(t.coefficient), []
            for p, q in t.deltas:
                if p == q:
                    c *= lengths[wick.space_of(p)]
                else:
                    deltas.append((p, q))
            present = tuple(x for x in free if x in used)
            groups[tuple(deltas), present].append((c, factors))
        for (deltas, present), terms in groups.items():
            out.append((cls, k, deltas, _factor(terms, present, lengths)))
    return out


class Residual:
    """The raw residual through `order` at one h and g: called with an active
    vector and raw amplitudes, `residual.raw_residual`'s dict. What is
    without amplitudes is kept until another vector is given."""

    def __init__(self, space: lists.Sizes, h, g, order: int):
        self.space, self.h, self.g = space, h, g
        self.plan = _plan(space, order)
        self.lengths = {"c": space.nc, "a": space.na, "v": space.nv}
        self.ci, self.kept, self.blocks = None, {}, None

    def __call__(self, ci: numpy.ndarray, amps: dict) -> dict:
        if self.ci is None or not numpy.array_equal(ci, self.ci):
            self.ci, self.kept = numpy.array(ci), {}
        every = {c: numpy.zeros(op.shape(self.space, c)) for c in op.CLASSES} | amps
        inputs = lists.Inputs(self.space, self.ci, self.h, self.g, every)
        self.rdms = inputs.rdms
        checked = self.blocks.checked & {"h", "g"} if self.blocks else set()
        self.blocks = wick._Evaluator(inputs.tensors, self.space)
        # h and g are the object's own: their symmetry is checked once.
        self.blocks.checked |= checked
        self.seen: dict = {}
        out = {c: numpy.zeros(op.shape(self.space, c)) for c in op.CLASSES}
        for cls, k, deltas, terms in self.plan:
            into = out[cls] if k is None else out[cls][:, :, k]
            stands = {q: p for p, q in deltas}
            axes = [stands.get(x, x) for x in wick.labels(cls)]
            labels = list(dict.fromkeys(axes))
            shape = [self._length(x) if x in terms.out else 1 for x in labels]
            # A label twice among the axes is a diagonal.
            view = numpy.einsum(into, *wick._letters(axes, labels))
            view += self._value(terms).reshape(shape)
        return out

    def _length(self, label: str) -> int:
        return self.lengths[wick.space_of(label)]

    def _factor(self, factor: tuple, keep: set) -> tuple:
        """The array of a (tensor, labels), and its labels, those not in
        `keep` summed."""
        if factor not in self.seen:
            name, labels = factor
            if name.startswith("gamma"):
                self.seen[factor] = self.rdms[int(name[5:])], labels
            else:
                self.seen[factor] = self.blocks.tensor(name, labels)
        return wick._single(*self.seen[factor], keep)

    def _value(self, terms: _Sum) -> numpy.ndarray:
        if id(terms) in self.kept:
            return self.kept[id(terms)]
        out = numpy.zeros([self._length(x) for x in terms.out])
        keep = set(terms.out)
        for c, factor in terms.leaves:
            if factor is None:
                out += c
                continue
            a, labels = self._factor(factor, keep)
            out += c * a.transpose([labels.index(x) for x in terms.out])
        for factor, inner in terms.parts:
            a, labels = self._factor(factor, keep.union(inner.out))
            b = self._value(inner)
            a, labels = wick._contract(a, labels, b, list(inner.out), keep)
            out += a.transpose([labels.index(x) for x in terms.out])
        if terms.fixed:
            self.kept[id(terms)] = out
        return out
