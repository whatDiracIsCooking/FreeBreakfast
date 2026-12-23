#!/usr/bin/env python3
"""The spin-free generator algebra, and its reduction to terms over RDMs.

An `Expression` is a sum of terms, each a rational coefficient times deltas,
named tensors and one normal-ordered generator e^{p1..pn}_{q1..qn}, kept as
its pairs (p_k, q_k). `E`, `e`, `tensor`, `hamiltonian`, `tau` and `cluster`
make them; +, -, * and `commutator` combine them; `reduce` takes

    <0|A B ...|0>

over a reference with the core doubly occupied and the virtuals empty, and
`evaluate` computes the result. With `operator=True` the active remainder
stays an operator: P_CAS A B ... P_CAS.

Labels are strings, and one says all there is to know about itself. Its first
letter is its space: i j k l core, t u v w x y active, a b r s virtual, p q
the whole range. Digits may follow. **A lower-case label is free, an
upper-case one is summed**, over its space. A label that is a number is a
fixed index (`Sir`'s k). Only summed labels may be general, and `reduce`
leaves one only where it joins two tensors.

The algebra is three rules, all exact:

- e^P_Q e^R_S = the sum over every way to join some annihilators q_k of the
  left with creators r_l of the right, each joint delta(q_k, r_l) with the
  pairs (p_k, q_k), (r_l, s_l) becoming (p_k, s_l). Every sign is +. In a
  commutator the terms with no joint cancel and are never made.
- In a CAS state each core creator p_k meets a core annihilator q_l,
  delta(p_k, q_l): within one pair a factor 2, between two pairs a factor
  -1 and the pair (p_l, q_k). A virtual label left over is zero.
- What is left has active labels only: Gamma_n, normal-ordered, not the
  generator-product dm_n (`note/ic_mr_ccsd.md`, "Reduced density matrices").

Like terms are merged on a canonical form: the least one over the tensors'
declared symmetries, the order of equal tensors, the names of the summed
labels, the order of the pairs and, for Gamma of a real state, all p_k with
all q_k swapped. The search is exhaustive among the candidates that an
invariant of the labels does not already order, so it is exact.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
import re
from fractions import Fraction
from typing import NamedTuple

import numpy

_LETTERS = {"c": "ijkl", "a": "tuvwxy", "v": "abrs", "g": "pq", "k": "0123456789"}
_SPACE = {x: s for s, xs in _LETTERS.items() for x in xs + xs.upper()}
# The canonical summed label's letter.
_SUMMED = {"c": "I", "a": "T", "v": "A", "g": "P"}


def space_of(label: str) -> str:
    """ "c", "a", "v", "g" (general) or "k" (a fixed index)."""
    return _SPACE[label[0]]


# Tensor -> the axis permutations that leave it unchanged; none by default.
_SWAP = ((0, 1, 2, 3), (1, 0, 3, 2))
SYMMETRY = {
    "h": ((0, 1), (1, 0)),
    "g": tuple(
        a + b if first else b + a
        for a in ((0, 1), (1, 0))
        for b in ((2, 3), (3, 2))
        for first in (True, False)
    ),
    "t_Sijrs": _SWAP,
    "t_Srs": _SWAP,
    "t_Sij": _SWAP,
}

# Class -> its label order, and tau's creators and annihilators in it.
_TAU = {
    "ia": ("ia", "a", "i"),
    "it": ("it", "t", "i"),
    "at": ("at", "a", "t"),
    "Sijrs": ("ijrs", "rs", "ij"),
    "Sijr": ("ijrt", "tr", "ij"),
    "Srsi": ("rsit", "rs", "it"),
    "Srs": ("rstu", "rs", "tu"),
    "Sij": ("ijtu", "tu", "ij"),
    "Sir": ("irktu", None, None),
    "Sr": ("rtuv", "ru", "tv"),
    "Si": ("ituv", "tu", "iv"),
}
_SIR = (("rt", "iu"), ("tr", "iu"))
CLASSES = tuple(_TAU)


class Term(NamedTuple):
    """coefficient * deltas * tensors * (Gamma_n or e_n), n = len(pairs).

    `deltas` pairs of free labels (the first of each stands for both in the
    rest of the term), or one summed label twice: the length of its range.
    `tensors` (name, labels) each, `kind` "gamma" or "e"."""

    coefficient: Fraction
    deltas: tuple
    tensors: tuple
    kind: str
    pairs: tuple

    @property
    def rank(self) -> int:
        """The body rank of the RDM or the active operator; 0 without one."""
        return len(self.pairs)

    def __str__(self) -> str:
        parts = [("d", d) for d in self.deltas] + list(self.tensors)
        if self.pairs:
            parts.append((f"{self.kind}{self.rank}", itertools.chain(*self.pairs)))
        return " ".join(
            [str(self.coefficient)] + [f"{n}[{','.join(x)}]" for n, x in parts]
        )

    @staticmethod
    def parse(text: str, operator: bool = False) -> Term:
        """`str(term)` back; `operator` names the kind of a rank-0 term."""
        head, *parts = text.split()
        deltas, tensors, kind, pairs = [], [], "e" if operator else "gamma", ()
        for part in parts:
            name, labels = part[:-1].split("[")
            labels = tuple(labels.split(","))
            if name == "d":
                deltas.append(labels)
            elif found := re.fullmatch(r"(gamma|e)\d+", name):
                kind, pairs = (
                    found[1],
                    tuple(zip(labels[::2], labels[1::2], strict=True)),
                )
            else:
                tensors.append((name, labels))
        return Term(Fraction(head), tuple(deltas), tuple(tensors), kind, pairs)


def dumps(terms: list[Term]) -> str:
    """The list as JSON, one term a line."""
    kinds = {t.kind for t in terms}
    if len(kinds) > 1:
        raise ValueError("a term list is over RDMs or over operators, not both")
    body = ",\n".join(json.dumps(str(t)) for t in terms)
    kind = kinds.pop() if kinds else "gamma"
    return f'{{"kind":"{kind}","terms":[\n{body}\n]}}\n'


def loads(text: str) -> list[Term]:
    """`dumps`' list again."""
    data = json.loads(text)
    return [Term.parse(t, data["kind"] == "e") for t in data["terms"]]


# The canonical form.


def _signature(label: str) -> str:
    """What no renaming changes: a summed label's space, a free one itself."""
    return _SUMMED[_SPACE[label[0]]] if label[0].isupper() else label


def _unite_free(deltas: list) -> tuple[dict, tuple]:
    """Free labels joined by deltas: label -> the least of its set, and the
    deltas from that one to each other."""
    sets: list[set] = []
    for p, q in deltas:
        joined = {p, q}
        for s in [s for s in sets if s & joined]:
            joined |= s
            sets.remove(s)
        sets.append(joined)
    to, out = {}, []
    for s in sets:
        least = min(s)
        for x in sorted(s - {least}):
            to[x] = least
            out.append((least, x))
    return to, tuple(sorted(out))


def _canonical(deltas, tensors, pairs, real: bool) -> tuple:
    """The key (deltas, tensors, pairs) of a term; `real` lets the pairs be
    transposed all at once."""
    loops = [p for p, q in deltas if p == q and p[0].isupper()]
    if joined := [d for d in deltas if d[0] != d[1]]:
        to, deltas = _unite_free(joined)
        tensors = [(n, tuple(to.get(x, x) for x in ls)) for n, ls in tensors]
        pairs = [(to.get(p, p), to.get(q, q)) for p, q in pairs]
    else:
        deltas = ()

    # Each tensor's orientations of least signature, and the tensors in the
    # order of it; what stays tied is searched.
    entries = []
    for name, labels in tensors:
        sig = tuple([_signature(x) for x in labels])
        perms = SYMMETRY.get(name)
        if perms is None:
            entries.append((name, sig, (labels,)))
            continue
        least, chosen = None, []
        for perm in perms:
            s = tuple([sig[k] for k in perm])
            if least is None or s < least:
                least, chosen = s, []
            if s == least:
                chosen.append(tuple([labels[k] for k in perm]))
        entries.append((name, least, tuple(dict.fromkeys(chosen))))
    entries.sort(key=lambda e: e[:2])
    groups = [
        itertools.permutations(tuple(g))
        for _, g in itertools.groupby(entries, key=lambda e: e[:2])
    ]
    inside = {x for _, ls in tensors for x in ls}
    alone = {x for p in pairs for x in p if x[0].isupper()} - inside
    ranges = [x for x in dict.fromkeys(loops) if x not in inside | alone]
    if ranges:
        # A range's length stands on its own; its label takes a name last.
        counts = sorted(_SUMMED[_SPACE[x[0]]] for x in ranges)
        deltas += tuple((f"{s}0{k}",) * 2 for k, s in enumerate(counts))

    names = [e[0] for e in entries]
    best = None
    for order in itertools.product(*groups):
        for choice in itertools.product(*[e[2] for g in order for e in g]):
            to, count, out = {}, {}, []
            for labels in choice:
                new = []
                for x in labels:
                    if x[0].isupper():
                        if x not in to:
                            to[x] = _name(x, count)
                        x = to[x]
                    new.append(x)
                out.append(tuple(new))
            if best is not None and out > best[0]:
                continue
            for some in itertools.permutations(sorted(alone)) if alone else ((),):
                more, seen = dict(to), dict(count)
                for x in some:
                    more[x] = _name(x, seen)
                body = [(more.get(p, p), more.get(q, q)) for p, q in pairs]
                turned = sorted([(q, p) for p, q in body]) if real else None
                body.sort()
                if real and turned < body:
                    body = turned
                if best is None or (out, body) < best:
                    best = (out, body)
    return deltas, tuple(zip(names, best[0], strict=True)), tuple(best[1])


def _name(label: str, count: dict) -> str:
    letter = _SUMMED[_SPACE[label[0]]]
    count[letter] = count.get(letter, 0) + 1
    return f"{letter}{count[letter]}"


# Joining labels.


class _Join:
    """Deltas between labels, taken as they come: `to` a summed label's
    replacement, `deltas` the free-free ones and the closed loops."""

    __slots__ = ("deltas", "to")

    def __init__(self, to=None, deltas=()):
        self.to = {} if to is None else to
        self.deltas = deltas

    def find(self, x: str) -> str:
        while x in self.to:
            x = self.to[x]
        return x

    def add(self, x: str, y: str) -> _Join | None:
        """With delta(x, y) too, or None where that is zero."""
        x, y = self.find(x), self.find(y)
        if x == y:
            if x[0].isupper():
                return _Join(self.to, (*self.deltas, (x, x)))
            return self
        a, b = _SPACE[x[0]], _SPACE[y[0]]
        if a != b and a != "g" and b != "g":
            return None
        # The one replaced is summed, and general if either is.
        if a == "g" or (b != "g" and x[0].isupper()):
            return _Join({**self.to, x: y}, self.deltas)
        if y[0].isupper():
            return _Join({**self.to, y: x}, self.deltas)
        return _Join(self.to, (*self.deltas, (x, y)))

    def term(self, deltas, tensors, pairs) -> tuple:
        """The three parts of a term with every replacement made."""
        if self.to:
            f = self.find
            tensors = [(n, tuple([f(x) for x in ls])) for n, ls in tensors]
            pairs = [(f(p), f(q)) for p, q in pairs]
            return [(f(p), f(q)) for p, q in (*deltas, *self.deltas)], tensors, pairs
        return (*deltas, *self.deltas), tensors, pairs


# Expressions.


class Expression:
    """A sum of terms: `terms` maps (deltas, tensors, pairs), canonical, to a
    nonzero Fraction."""

    def __init__(self, terms: dict | None = None):
        self.terms = {} if terms is None else terms

    def _add(self, parts: tuple, c: Fraction, real: bool = False) -> None:
        _accumulate(self.terms, _canonical(*parts, real), c)

    def __add__(self, other: Expression) -> Expression:
        out = dict(self.terms)
        for key, c in other.terms.items():
            _accumulate(out, key, c)
        return Expression(out)

    def __sub__(self, other: Expression) -> Expression:
        return self + (-1) * other

    def __neg__(self) -> Expression:
        return (-1) * self

    def __rmul__(self, c: int | Fraction) -> Expression:
        c = _rational(c)
        return Expression({k: c * v for k, v in self.terms.items()} if c else {})

    def __mul__(self, other: Expression) -> Expression:
        out = Expression()
        _multiply(out, self, other, 1, 0)
        return out

    def __len__(self) -> int:
        return len(self.terms)

    def adjoint(self) -> Expression:
        """The adjoint; every tensor is real."""
        out = Expression()
        for (deltas, tensors, pairs), c in self.terms.items():
            out._add((deltas, tensors, [(q, p) for p, q in pairs]), c)
        return out


def _rational(c) -> Fraction:
    if isinstance(c, float):
        raise TypeError("a coefficient is an int or a Fraction")
    return Fraction(c)


def _accumulate(terms: dict, key: tuple, c: Fraction) -> None:
    c += terms.get(key, 0)
    if c:
        terms[key] = c
    else:
        terms.pop(key, None)


def _joints(qs: list, rs: list, least: int, join: _Join, must: bool = False):
    """Every way to join annihilators `qs` with creators `rs`, at least
    `least` of them: ((k, l), ...) and the `_Join`. With `must`, every
    virtual label of either side is joined."""
    needed = {
        n for n, r in enumerate(rs) if must and r is not None and _SPACE[r[0]] == "v"
    }

    def walk(k, used, chosen, join):
        if len(chosen) + len(qs) - k < least:
            return
        if k == len(qs):
            if needed <= used:
                yield chosen, join
            return
        if not (must and _SPACE[qs[k][0]] == "v"):
            yield from walk(k + 1, used, chosen, join)
        for n, r in enumerate(rs):
            if n not in used and (new := join.add(qs[k], r)) is not None:
                yield from walk(k + 1, used | {n}, (*chosen, (k, n)), new)

    yield from walk(0, frozenset(), (), join)


def _multiply(out, left, right, sign, least, cas: bool = False) -> None:
    """out += sign * left * right, the terms with at least `least` joints;
    with `cas`, only what a CAS state on each side leaves."""
    rights = []
    for (deltas, tensors, pairs), c in right.terms.items():
        if cas and any(_SPACE[q[0]] == "v" for _, q in pairs):
            continue
        # Its summed labels apart from the left's.
        away = functools.cache(lambda x: f"{x[0]}_{x[1:]}" if x[0].isupper() else x)
        rights.append(
            (
                tuple((away(p), away(q)) for p, q in deltas),
                tuple((n, tuple(map(away, ls))) for n, ls in tensors),
                tuple((away(p), away(q)) for p, q in pairs),
                c,
            )
        )
    for (da, ta, pa), ca in left.terms.items():
        if cas and any(_SPACE[p[0]] == "v" for p, _ in pa):
            continue
        for db, tb, pb, cb in rights:
            c = sign * ca * cb
            qs, rs = [q for _, q in pa], [r for r, _ in pb]
            for joints, join in _joints(qs, rs, least, _Join(), cas):
                a, b = list(pa), list(pb)
                for k, n in joints:
                    a[k] = (pa[k][0], pb[n][1])
                    b[n] = None
                pairs = a + [x for x in b if x is not None]
                out._add(join.term((*da, *db), (*ta, *tb), pairs), c)


def commutator(a: Expression, b: Expression) -> Expression:
    """[a, b]; the terms in which nothing of one meets the other cancel and
    are never made."""
    out = Expression()
    _multiply(out, a, b, 1, 1)
    _multiply(out, b, a, -1, 1)
    return out


def _checked(labels) -> tuple:
    for x in labels:
        if not re.fullmatch(r"[a-zA-Z]\d*|\d+", x) or x[0] not in _SPACE:
            raise ValueError(f"no such label: {x!r}")
        if x[0] in "pq":
            raise ValueError(f"a free label needs a space: {x!r}")
    return tuple(labels)


def e(upper, lower, *tensors, coefficient=1) -> Expression:
    """coefficient * the tensors, (name, labels) each, * e^{upper}_{lower}."""
    upper, lower = _checked(upper), _checked(lower)
    if len(upper) != len(lower) or any(x[0].isdigit() for x in upper + lower):
        raise ValueError(f"no generator e^{upper}_{lower}")
    out = Expression()
    tensors = [(name, _checked(labels)) for name, labels in tensors]
    if c := _rational(coefficient):
        out._add(((), tensors, list(zip(upper, lower, strict=True))), c)
    return out


def E(p: str, q: str) -> Expression:
    """E_pq."""
    return e((p,), (q,))


def one_body(name: str = "h") -> Expression:
    """sum_pq h_pq E_pq over every orbital."""
    return e(("P1",), ("P2",), (name, ("P1", "P2")))


def hamiltonian() -> Expression:
    """H of the note: h and 1/2 g[p,q,r,s] e^{pr}_{qs}."""
    g = ("g", ("P1", "P2", "P3", "P4"))
    return one_body() + e(("P1", "P3"), ("P2", "P4"), g, coefficient=Fraction(1, 2))


def labels(cls: str, suffix: str = "") -> tuple:
    """A class's free labels in its amplitudes' order, `Sir` without its k:
    the axes of a projection's result. `suffix`, digits, tells two apart."""
    return tuple(x + suffix for x in _TAU[cls][0] if x != "k")


def tau(cls: str, k: int | None = None, suffix: str = "") -> Expression:
    """The class's operator at free labels, `labels(cls, suffix)`; `k` is
    `Sir`'s."""
    if (cls == "Sir") != (k is not None):
        raise ValueError("k is Sir's 0 or 1, and no other class's")
    upper, lower = _TAU[cls][1:] if k is None else _SIR[k]
    return e([x + suffix for x in upper], [x + suffix for x in lower])


def cluster(cls: str) -> Expression:
    """T's part in the class: sum t_<cls>[labels] tau over every label.
    Where the note keeps t symmetric under a swap, `SYMMETRY` uses it."""
    order = _TAU[cls][0].upper()
    if cls != "Sir":
        return e(_TAU[cls][1].upper(), _TAU[cls][2].upper(), (f"t_{cls}", order))
    out = Expression()
    for k, (upper, lower) in enumerate(_SIR):
        labels = tuple(order.replace("K", str(k)))
        out += e(upper.upper(), lower.upper(), ("t_Sir", labels))
    return out


# The reduction.


def _core(pairs: list, join: _Join, c: Fraction):
    """The core contracted: (the active pairs, the `_Join`, the factor)."""
    k = next((k for k, x in enumerate(pairs) if _SPACE[x[0][0]] == "c"), None)
    if k is None:
        yield pairs, join, c
        return
    p, q = pairs[k]
    for n, (r, s) in enumerate(pairs):
        if _SPACE[s[0]] != "c" or (new := join.add(p, s)) is None:
            continue
        rest = [x for m, x in enumerate(pairs) if m not in (k, n)]
        if n == k:
            yield from _core(rest, new, 2 * c)
        else:
            yield from _core([*rest, (r, q)], new, -c)


def reduce(*factors: Expression, operator: bool = False) -> list[Term]:
    """<0|A B ...|0> of the factors in order, as merged terms over Gamma_n,
    or with `operator` P_CAS A B ... P_CAS over active e_n. Only the last
    product is pruned by what the CAS states annihilate, so give a nested
    commutator as one factor: `reduce(tau(cls).adjoint(), comm)`."""
    *first, last = factors
    out = Expression()
    if first:
        left = functools.reduce(lambda a, b: a * b, first)
        _multiply(out, left, last, 1, 0, cas=True)
    else:
        out = last
    done = Expression()
    for (deltas, tensors, pairs), c in out.terms.items():
        ends = list(dict.fromkeys(x for p in pairs for x in p))
        if any(_SPACE[x[0]] == "v" for x in ends):
            continue
        general = [x for x in ends if _SPACE[x[0]] == "g"]
        for spaces in itertools.product("IT", repeat=len(general)):
            # A name no canonical label has.
            to = {x: f"{s}_{x[1:]}" for x, s in zip(general, spaces, strict=True)}
            split = [(to.get(p, p), to.get(q, q)) for p, q in pairs]
            if sum(_SPACE[p[0]] == "c" for p, _ in split) != sum(
                _SPACE[q[0]] == "c" for _, q in split
            ):
                continue
            named = [(n, tuple(to.get(x, x) for x in ls)) for n, ls in tensors]
            for rest, join, factor in _core(split, _Join(), c):
                done._add(join.term(deltas, named, rest), factor, real=not operator)
    kind = "e" if operator else "gamma"
    keys = sorted(done.terms, key=lambda k: (len(k[2]), k[1], k[0], k[2]))
    return [Term(done.terms[k], k[0], k[1], kind, k[2]) for k in keys]


# The evaluation.


def _count(labels, lengths: dict) -> int:
    return math.prod(lengths[x] for x in labels)


@functools.cache
def _order(operands: tuple, output: frozenset, sizes: tuple) -> tuple:
    """The best pairwise order over all of them: positions (i, j), the
    result appended last. Fewest multiplications among the orders whose
    intermediates stay within the largest operand or the output; if there
    is none, the smallest excess."""
    lengths = dict(sizes)
    bound = max(_count(x, lengths) for x in (*operands, output))

    def walk(left):
        if len(left) == 1:
            return 0, 0, ()
        best = None
        for i, j in itertools.combinations(range(len(left)), 2):
            rest = [x for k, x in enumerate(left) if k not in (i, j)]
            both = left[i] | left[j]
            new = both & output.union(*rest)
            over, cost, steps = walk((*rest, new))
            over = max(over, _count(new, lengths) - bound)
            found = (over, cost + _count(both, lengths), ((i, j), *steps))
            if best is None or found < best:
                best = found
        return best

    return walk(tuple(frozenset(x) for x in operands))[2]


def _contract(a, la, b, lb, keep: set) -> tuple:
    """Two arrays into one over the labels in `keep`, by one matmul."""
    sizes = dict(zip((*la, *lb), (*a.shape, *b.shape), strict=True))
    batch = [x for x in la if x in lb and x in keep]
    inner = [x for x in la if x in lb and x not in keep]
    only_a = [x for x in la if x not in lb]
    only_b = [x for x in lb if x not in la]
    n = [_count(x, sizes) for x in (batch, only_a, inner, only_b)]
    left = a.transpose([la.index(x) for x in batch + only_a + inner])
    right = b.transpose([lb.index(x) for x in batch + inner + only_b])
    out = left.reshape(n[0], n[1], n[2]) @ right.reshape(n[0], n[2], n[3])
    order = batch + only_a + only_b
    return out.reshape([sizes[x] for x in order]), order


def _letters(*lists) -> list:
    """Each list as einsum's integer labels, in one numbering."""
    number: dict = {}
    return [[number.setdefault(x, len(number)) for x in ls] for ls in lists]


def _single(a, la: tuple, keep: set) -> tuple:
    """Repeated labels to their diagonal, labels used nowhere else summed."""
    new = [x for x in dict.fromkeys(la) if x in keep]
    if new == list(la):
        return a, new
    old, out = _letters(la, new)
    return numpy.einsum(a, old, out), new


class _Evaluator:
    """The arrays behind a term's labels, for one set of tensors."""

    def __init__(self, tensors: dict, space):
        nc, na, nv = space.nc, space.na, space.nv
        self.length = {"c": nc, "a": na, "v": nv, "g": nc + na + nv}
        self.slices = {
            "c": slice(0, nc),
            "a": slice(nc, nc + na),
            "v": slice(nc + na, None),
            "g": slice(None),
        }
        self.tensors, self.checked = tensors, set()

    def tensor(self, name: str, labels: tuple) -> tuple:
        """The block of a tensor, without its fixed axes, and its labels."""
        a = self.tensors[name]
        if name not in self.checked:
            for perm in SYMMETRY.get(name, ()):
                miss = abs(a - a.transpose(perm)).max(initial=0.0)
                if miss > 1e-12 * max(1.0, abs(a).max(initial=0.0)):
                    raise ValueError(f"{name} has not the symmetry of SYMMETRY")
            self.checked.add(name)
        own = name.startswith("t_")
        at = []
        for x, length in zip(labels, a.shape, strict=True):
            s = _SPACE[x[0]]
            if s == "k":
                at.append(int(x))
                continue
            if length != self.length[s if own else "g"]:
                raise ValueError(f"{name}: an axis of {length} for label {x}")
            at.append(slice(None) if own else self.slices[s])
        return a[tuple(at)], tuple(x for x in labels if not x[0].isdigit())

    def add(self, term: Term, rdms, out, free: tuple) -> None:
        """out += the term, out's axes `free` and then an operator's labels;
        a label on two of them is a diagonal, and a delta makes it one."""
        parts = (*term.deltas, *(ls for _, ls in term.tensors), *term.pairs)
        named = {x for ls in parts for x in ls if x[0].islower()}
        if missing := named - set(free):
            raise ValueError(f"free labels not in the result: {sorted(missing)}")
        axes = (*free, *itertools.chain(*term.pairs)) if term.kind == "e" else free
        stands = {q: p for p, q in term.deltas if p != q}
        axes = [stands.get(x, x) for x in axes]
        kept = list(dict.fromkeys(axes))
        operands = [self.tensor(*t) for t in term.tensors]
        if term.kind == "gamma" and term.pairs:
            operands.append((rdms[term.rank], tuple(itertools.chain(*term.pairs))))
        factor = float(term.coefficient)
        for p, q in term.deltas:
            if p == q:
                factor *= self.length[_SPACE[p[0]]]
        reduced = []
        for k, (a, ls) in enumerate(operands):
            others = {x for n, (_, o) in enumerate(operands) if n != k for x in o}
            reduced.append(_single(a, ls, others.union(kept)))
        value, order = numpy.float64(1.0), []
        if reduced:
            sizes = {
                x: n for a, ls in reduced for x, n in zip(ls, a.shape, strict=True)
            }
            sizes |= {x: self.length[_SPACE[x[0]]] for x in kept}
            steps = _order(
                tuple(tuple(ls) for _, ls in reduced),
                frozenset(kept),
                tuple(sorted(sizes.items())),
            )
            for i, j in steps:
                (a, la), (b, lb) = reduced[i], reduced[j]
                reduced = [x for k, x in enumerate(reduced) if k not in (i, j)]
                keep = {x for _, ls in reduced for x in ls}.union(kept)
                reduced.append(_contract(a, la, b, lb, keep))
            value, order = reduced[0]
        # The value's axes in `kept`'s order, a length of 1 where it has none.
        present = [x for x in kept if x in order]
        value = numpy.asarray(value).transpose([order.index(x) for x in present])
        lengths = iter(value.shape)
        value = value.reshape([next(lengths) if x in order else 1 for x in kept])
        # Of no axes, einsum returns a scalar and not a view.
        view = numpy.einsum(out, *_letters(axes, kept)) if axes else out
        view += factor * value


def evaluate(terms: list[Term], tensors: dict, rdms, space, free=()) -> numpy.ndarray:
    """The sum of `terms`, an array over the labels `free` (0-d without).

    `tensors` name -> array: a `t_<class>` counts each label from 0 within
    its space, any other runs over all m on every axis. `rdms` rank ->
    Gamma_n, interleaved. `space` has nc, na and nv (a `space.Space`)."""
    run = _Evaluator(tensors, space)
    free = tuple(free)
    out = numpy.zeros([run.length[_SPACE[x[0]]] for x in free])
    for term in terms:
        if term.kind != "gamma":
            raise ValueError("an operator term: evaluate_operator's")
        run.add(term, rdms, out, free)
    return out


def evaluate_operator(terms: list[Term], tensors: dict, space, free=()) -> dict:
    """The coefficients of an `operator=True` list: rank n -> W_n, the free
    axes and then p1, q1, ..., pn, qn, so that the list is

        W_0 + sum_n sum W_n[..., p1, q1, ...] e^{p1..pn}_{q1..qn}

    over the active orbitals, counted from 0. W_n is not symmetrised."""
    run = _Evaluator(tensors, space)
    free = tuple(free)
    shape = [run.length[_SPACE[x[0]]] for x in free]
    out: dict = {}
    for term in terms:
        if term.kind != "e":
            raise ValueError("a term over an RDM: evaluate's")
        if term.rank not in out:
            out[term.rank] = numpy.zeros(shape + [space.na] * (2 * term.rank))
        run.add(term, None, out[term.rank], free)
    return out
