#!/usr/bin/env python3
"""What the contracted residual costs: the committed lists' contraction
orders, their powers, the intermediates they share, the RDMs they need, and
the measured time of `contracted.py` against the count.

**The model.** Each term is one product with g written as B B^T (`split`):
g[p,q,r,s] is B[X,p,q] B[X,r,s], X the auxiliary label. A contraction order
is a sequence of pairwise products; a product costs one multiplication per
value of every label on its two factors, so its *power* is the count of
core, active, virtual and auxiliary labels, "c2 v4". `best_order` tries
every order. It takes the one whose dearest product grows the slowest with
the molecule (core, virtual and auxiliary labels together; then the active
ones), and of those the fewest multiplications at `SIZES`. A term's
*leading* power is that dearest product's. Terms with the same labels up to
names (`shape`) share the search.

**`evaluate`** runs a term by its order, which is how the orders are
checked, and gives every partial product's `fingerprint`: sums of powers of
its elements on random tensors, equal for two products that are one array
up to the order of the axes and the sign.

Run as a script, `lists` writes `results/cost/model.json` and `time`
`results/cost/time.json` (alone on the machine):

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/ic_mr_ccsd/cost.py lists
"""

from __future__ import annotations

import argparse
import collections
import functools
import itertools
import json
import math
import pathlib
import time

import contracted
import numpy
import operators as op
import solve
import space as sp
import states  # noqa: F401, puts tools/emit on the path
import wick
from terms import lists, residual

RESULTS = pathlib.Path(__file__).resolve().parent / "results" / "cost"
ORDERS = (1, 2)
# Where multiplications are counted: a molecule of some 40 correlated
# electrons in a triple-zeta basis with a CAS(8,8).
SIZES = {"c": 16, "a": 8, "v": 200, "x": 600}
# A partial product in this many terms or more is a common intermediate.
COMMON = 5
SEED = 5823
# The counts the lists are evaluated at, all different; Gamma is random with
# the symmetry of one, so that no rank vanishes.
SMALL = lists.Sizes(3, 2, 4, (1, 1))
AUXILIARY = 5
WATER = ("6-31g", "6-31gstar", "cc-pVDZ")
# Random integrals at water's nc and na, further out than water goes. Odd, as
# at a multiple of 32 the strides of a transposed nv^4 array share cache sets
# and the leading products take two to three times their neighbours' time.
VIRTUALS = (19, 37, 73)
# For the leading products alone, past the L2 cache at every point.
FAR = (45, 65, 95)


def space_of(label: str) -> str:
    return "x" if label[0] == "X" else wick.space_of(label)


def power(labels) -> str:
    """The labels' count by space, "c2 a1 v3"; "1" for none."""
    return spelled(space_of(x) for x in labels)


def spelled(spaces) -> str:
    """`power` of labels given as their spaces."""
    count = collections.Counter(spaces)
    return " ".join(f"{s}{count[s]}" for s in "cavx" if count[s]) or "1"


def value_of(text: str, sizes: dict) -> int:
    """The multiplications of a `power`."""
    parts = [] if text == "1" else text.split()
    return math.prod(sizes[p[0]] ** int(p[1:]) for p in parts)


def growth(text: str) -> tuple[int, int]:
    """A power's (core + virtual + auxiliary, active)."""
    count = {p[0]: int(p[1:]) for p in text.split() if p != "1"}
    return sum(count.get(s, 0) for s in "cvx"), count.get("a", 0)


# ------------------------------------------------------------ the best order


def split(term: wick.Term) -> list:
    """The term's factors, (tensor, labels) each, g as two B and the RDM as
    gamma<n>."""
    out = []
    for name, ls in term.tensors:
        if name == "g":
            out += [("B", ("X", *ls[:2])), ("B", ("X", *ls[2:]))]
        else:
            out.append((name, ls))
    if term.pairs:
        out.append((f"gamma{term.rank}", tuple(itertools.chain(*term.pairs))))
    return out


def shape(factors: list, free) -> tuple:
    """What the search depends on: each factor's label set, without those it
    alone has and sums, and the result's labels, renamed by first use."""
    count = collections.Counter(x for _, ls in factors for x in set(ls))
    names: dict = {}
    sets = []
    for _, ls in factors:
        kept = [
            x
            for x in dict.fromkeys(ls)
            if not x[0].isdigit() and (count[x] > 1 or x in free)
        ]
        sets.append(tuple(names.setdefault(x, (space_of(x), len(names))) for x in kept))
    return tuple(sets), frozenset(names[x] for x in free if x in names)


@functools.cache
def best_order(sets: tuple, out: frozenset) -> tuple:
    """((i, j), ...), positions among the factors with each product appended
    last, and each product's power. Every order is tried."""
    best = None

    def walk(left, steps, powers):
        nonlocal best
        if len(left) == 1:
            worst = max(map(growth, powers), default=(0, 0))
            found = worst, sum(value_of(p, SIZES) for p in powers), steps, powers
            if best is None or found[:2] < best[:2]:
                best = found
            return
        for i, j in itertools.combinations(range(len(left)), 2):
            rest = [x for k, x in enumerate(left) if k not in (i, j)]
            both = left[i] | left[j]
            made = both & out.union(*rest)
            cost = spelled(s for s, _ in both)
            walk([*rest, made], (*steps, (i, j)), (*powers, cost))

    walk([frozenset(x) for x in sets], (), ())
    return best[2], best[3]


def leading(powers) -> str:
    """The dearest of a term's products, "1" where it has none."""
    return max(powers, key=_dearness, default="1")


def _dearness(text: str) -> tuple:
    return growth(text), value_of(text, SIZES)


# ------------------------------------------------------------ the evaluation


class Arrays:
    """Random tensors at `SMALL` with the symmetries of the real ones."""

    def __init__(self):
        rng = numpy.random.default_rng(SEED)
        m = SMALL.nc + SMALL.na + SMALL.nv
        b = rng.normal(size=(AUXILIARY, m, m))
        self.b = b + b.transpose(0, 2, 1)
        h = rng.normal(size=(m, m))
        amps = {c: rng.normal(size=op.shape(SMALL, c)) for c in op.CLASSES}
        self.tensors = {
            "h": h + h.T,
            "g": numpy.tensordot(self.b, self.b, axes=(0, 0)),
            **{f"t_{c}": t for c, t in op.symmetrize(amps).items()},
        }
        self.rdms = {}
        for n in range(1, 6):
            x = rng.normal(size=(SMALL.na,) * (2 * n))
            axes = contracted._permutations(f"gamma{n}")
            self.rdms[n] = sum(x.transpose(p) for p in axes) / len(axes)
        self.run = wick._Evaluator(self.tensors, SMALL)

    def factor(self, name: str, labels: tuple) -> tuple:
        if name.startswith("gamma"):
            return self.rdms[int(name[5:])], labels
        if name != "B":
            return self.run.tensor(name, labels)
        at = [self.run.slices[wick.space_of(x)] for x in labels[1:]]
        return self.b[:, at[0], at[1]], labels


def fingerprint(a: numpy.ndarray) -> tuple:
    """Sums over |a|, a^2 and a^4 to six digits."""
    x = numpy.abs(a.ravel())
    y = x * x
    return tuple(f"{v:.5e}" for v in (x.sum(), y.sum(), y @ y))


def evaluate(term: wick.Term, arrays: Arrays, free: tuple) -> tuple:
    """The term over the axes `free` by its best order, and its partial
    products: (fingerprint, what, power of its labels, power of its product,
    whether an amplitude is in it), the last product not among them."""
    factors = split(term)
    steps, powers = best_order(*shape(factors, free))
    parts = []
    for k, (name, ls) in enumerate(factors):
        others = {x for n, (_, o) in enumerate(factors) if n != k for x in o}
        a, new = wick._single(*arrays.factor(name, ls), others.union(free))
        parts.append((a, new, f"{name}[{','.join(ls)}]"))
    partial = []
    for (i, j), cost in zip(steps, powers, strict=True):
        (a, la, wa), (b, lb, wb) = parts[i], parts[j]
        parts = [x for k, x in enumerate(parts) if k not in (i, j)]
        keep = {x for _, ls, _ in parts for x in ls}.union(free)
        made, labels = wick._contract(a, la, b, lb, keep)
        what = f"{wa} {wb}"
        if parts:
            row = (fingerprint(made), what, power(labels), cost, "t_" in what)
            partial.append(row)
        parts.append((made, labels, what))
    factor = float(term.coefficient)
    stands = {}
    for p, q in term.deltas:
        if p == q:
            factor *= arrays.run.length[wick.space_of(p)]
        else:
            stands[q] = p
    axes = [stands.get(x, x) for x in free]
    kept = list(dict.fromkeys(axes))
    out = numpy.zeros([arrays.run.length[wick.space_of(x)] for x in free])
    a, labels, _ = parts[0] if parts else (numpy.float64(1.0), [], "")
    a = numpy.transpose(a, [labels.index(x) for x in kept if x in labels])
    lengths = iter(a.shape)
    view = numpy.einsum(out, *wick._letters(axes, kept))
    view += factor * a.reshape([next(lengths) if x in labels else 1 for x in kept])
    return out, partial


# ------------------------------------------------------------- the lists' model


def by_class(order: int) -> dict:
    """Projection class -> [(term, its free labels)], one order's."""
    out = {cls: [] for cls in op.CLASSES}
    for name, terms in residual.by_projection(residual.load(order)).items():
        cls = name.rstrip("01")
        out[cls] += [(t, wick.labels(cls)) for t in terms]
    return out


def powers(order: int) -> dict:
    """Class ("all" too) -> leading power -> terms, the dearest first."""
    out = {}
    whole: collections.Counter = collections.Counter()
    for cls, terms in by_class(order).items():
        count = collections.Counter(
            leading(best_order(*shape(split(t), free))[1]) for t, free in terms
        )
        whole += count
        out[cls] = count
    out["all"] = whole
    return {
        c: {p: n[p] for p in sorted(sorted(n), key=_dearness, reverse=True)}
        for c, n in out.items()
    }


def intermediates(order: int, arrays: Arrays, check=None) -> dict:
    """The partial products of one order's terms at their best orders. With
    `check`, that is called with each (term, free, value)."""
    found: dict = {}
    products = 0
    for terms in by_class(order).values():
        for term, free in terms:
            value, partial = evaluate(term, arrays, free)
            if check:
                check(term, free, value)
            products += len(split(term)) - 1
            for print_, what, size, cost, has_t in partial:
                row = found.setdefault(
                    (size, print_), {"terms": 0, "what": what, "cost": cost, "t": has_t}
                )
                row["terms"] += 1
    common = {k: r for k, r in found.items() if r["terms"] >= COMMON}
    ranked = sorted(common.items(), key=lambda kr: (-kr[1]["terms"], kr[1]["what"]))
    repeats = sum(r["terms"] - 1 for r in found.values())
    sizes = collections.Counter()
    for (size, _), row in common.items():
        sizes[f"{size}{'' if row['t'] else ', fixed'}"] += 1
    return {
        "products": products,
        "distinct_products": products - repeats,
        "partial": len(found),
        "common": len(common),
        "common_uses": sum(r["terms"] for r in common.values()),
        "common_by_size": dict(sorted(sizes.items(), key=lambda x: (-x[1], x[0]))),
        "most_used": [
            {"terms": r["terms"], "what": r["what"], "size": size, "cost": r["cost"]}
            for (size, _), r in ranked[:12]
        ],
    }


def regrouped(space: lists.Sizes, order: int) -> dict:
    """`contracted.py`'s plan at these counts, orders 0 to `order` together:
    its products with an amplitude in them, made at every residual, and
    those without, once a vector; each one's `power` counted."""
    out = {"terms": 0, "every": collections.Counter(), "once": collections.Counter()}

    def walk(node):
        out["terms"] += len(node.leaves)
        for (_, ls), inner in node.parts:
            labels = {x for x in ls if not x[0].isdigit()}.union(inner.out)
            kind = "once" if node.fixed else "every"
            out[kind][power(labels)] += 1
            walk(inner)

    for *_, node in contracted._plan(space, order):
        walk(node)
    return out


# --------------------------------------------------------------- the RDMs


def degrees(counts: dict) -> dict:
    """`powers`' "all" by the core, virtual and auxiliary labels together."""
    out: collections.Counter = collections.Counter()
    for p, n in counts.items():
        out[growth(p)[0]] += n
    return {str(k): out[k] for k in sorted(out, reverse=True)}


def ranks(order: int) -> dict:
    """Class ("all" too) -> RDM rank -> terms."""
    out = {
        cls: collections.Counter(t.rank for t, _ in terms)
        for cls, terms in by_class(order).items()
    }
    out["all"] = sum(out.values(), collections.Counter())
    return {c: {str(r): n[r] for r in sorted(n)} for c, n in out.items()}


def contracted_rdms(order: int, rank: int) -> dict:
    """What is left of Gamma_rank in the terms that have it.

    `fixed`: contracted first with the term's h or g alone, which stand while
    c does. A row is "how the tensor meets the RDM's pairs -> the powers
    left", "21" a whole pair and one label of another (f3ca's and f3ac's
    pattern; "2" is dm4f's), "-" no common label. `dressed`: contracted first
    with whichever product of the term's tensors leaves the least: the most
    active labels of either, that product or what is left."""
    fixed: collections.Counter = collections.Counter()
    dressed: collections.Counter = collections.Counter()
    terms = [t for ts in by_class(order).values() for t, _ in ts if t.rank == rank]
    for t in terms:
        rdm = set(itertools.chain(*t.pairs))
        name, ls = next(x for x in t.tensors if x[0] in ("h", "g"))
        meets = sorted((len(set(p) & set(ls)) for p in t.pairs), reverse=True)
        pattern = "".join(str(n) for n in meets if n) or "-"
        fixed[f"{name} {pattern} -> {power(_left(t, [ls]))}"] += 1
        best = None
        for k in range(1, len(t.tensors) + 1):
            for some in itertools.combinations(t.tensors, k):
                some = [ls for _, ls in some]
                left = growth(power(_left(t, some)))[1]
                if not rdm.intersection(*[set(itertools.chain(*some))]):
                    continue
                inside = growth(power(_open(t, some)))[1]
                found = max(left, inside), left, inside
                best = found if best is None else min(best, found)
        dressed[f"a{best[1]} by a{best[2]}"] += 1
    return {
        "terms": len(terms),
        "fixed": dict(sorted(fixed.items(), key=lambda x: (-x[1], x[0]))),
        "dressed": dict(sorted(dressed.items(), key=lambda x: (-x[1], x[0]))),
    }


def _named(labels) -> set:
    return {x for x in labels if not x[0].isdigit()}


def _open(t: wick.Term, some: list) -> set:
    """The labels a product of the tensors `some` keeps: those also on the
    term's other factors, or free."""
    rest = [ls for _, ls in t.tensors]
    for ls in some:
        rest.remove(ls)
    others = _named(itertools.chain(*rest, *t.pairs))
    return {x for x in _named(itertools.chain(*some)) if x in others or x.islower()}


def _left(t: wick.Term, some: list) -> set:
    """The labels of the RDM contracted with the tensors `some`."""
    rest = [ls for _, ls in t.tensors]
    for ls in some:
        rest.remove(ls)
    others = _named(itertools.chain(*rest))
    here = _named(itertools.chain(*some, *t.pairs))
    return {x for x in here if x in others or x.islower()}


def model() -> dict:
    """`model.json`."""
    arrays = Arrays()
    out = {"sizes": SIZES}
    for n in ORDERS:
        found = powers(n)
        plan = regrouped(lists.Sizes(3, 6, 20, (3, 3)), n)
        out[str(n)] = {
            "powers": found,
            "degrees": degrees(found["all"]),
            "intermediates": intermediates(n, arrays),
            "regrouped": {
                "every": sum(plan["every"].values()),
                "once": sum(plan["once"].values()),
            },
            "ranks": ranks(n),
            "contracted": {
                str(r): contracted_rdms(n, r)
                for r in (4, 5)
                if any(t.rank == r for ts in by_class(n).values() for t, _ in ts)
            },
        }
    return out


# ------------------------------------------------------------ the measured time


def frozen(ref: dict, nfrozen: int) -> dict:
    """`states.fold` without its FCI: the state of an all-orbital reference
    dict, for a case past the determinant cap."""
    f, rest = slice(0, nfrozen), slice(nfrozen, None)
    b, h = ref["b"], ref["h"]
    j = numpy.einsum("Qpq,Qff->pq", b, b[:, f, f])
    k = numpy.einsum("Qpf,Qqf->pq", b[:, :, f], b[:, :, f])
    folded, kept = h + 2 * j - k, b[:, rest, rest]
    nc, na = ref["ncore"] - nfrozen, ref["nact"]
    e_const = ref["e_nuc"] + numpy.trace(h[f, f]) + numpy.trace(folded[f, f])
    return {
        "nc": nc,
        "na": na,
        "nv": kept.shape[1] - nc - na,
        "nelec": tuple(int(n) for n in ref["nelecas"]),
        "h": folded[rest, rest],
        "g": numpy.tensordot(kept, kept, axes=(0, 0)),
        "naux": len(kept),
        "ci": numpy.asarray(ref["ci"]),
        "e_const": float(e_const),
    }


def water(basis: str) -> dict:
    """The generator's water at its DF-CASSCF(2,2), O 1s frozen, nothing of
    a determinant outside the CAS made."""
    import caspt2_reference as caspt2

    name = f"cost/{basis}"
    caspt2.CASES[name] = ("water", f"{basis}.json", (2, 2), "casscf", 0)
    return frozen(caspt2.reference(name)[0], 1)


def random_state(nv: int) -> dict:
    """Random integrals at water's core and CAS."""
    rng = numpy.random.default_rng(SEED)
    m = 5 + nv
    b = rng.normal(size=(20, m, m)) / m
    b += b.transpose(0, 2, 1)
    ci = sp.random_singlet(2, (1, 1), rng)
    h = b[0]
    g = numpy.tensordot(b, b, axes=(0, 0))
    return {"nc": 3, "na": 2, "nv": nv, "nelec": (1, 1), "h": h, "g": g, "ci": ci}


def virtuals(text: str) -> int:
    return {p[0]: int(p[1:]) for p in text.split() if p != "1"}.get("v", 0)


def timed(state: dict, amps: dict, repeats: int = 7) -> dict:
    """One order-1 residual's seconds, the least of some, its products' and
    multiplications by the power of virtuals in each, and theirs in turn."""
    equations = contracted.Contracted(state, 1)
    counts = {"c": state["nc"], "a": state["na"], "v": state["nv"]}
    plan = regrouped(equations.space, 1)["every"]
    by_power = {
        v: {"products": 0, "multiplications": 0, "seconds": 0.0} for v in range(5)
    }
    for p, n in plan.items():
        by_power[virtuals(p)]["products"] += n
        by_power[virtuals(p)]["multiplications"] += n * value_of(p, counts)
    equations.residual(amps, state["ci"])
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        equations.residual(amps, state["ci"])
        seconds.append(time.perf_counter() - start)
    plain, spent = wick._contract, {v: [] for v in by_power}
    run: dict = {}

    def clocked(a, la, b, lb, keep):
        start = time.perf_counter()
        out = plain(a, la, b, lb, keep)
        used = time.perf_counter() - start
        run[virtuals(power({*la, *lb}))] += used
        return out

    try:
        wick._contract = clocked
        for _ in range(repeats):
            run = dict.fromkeys(by_power, 0.0)
            equations.residual(amps, state["ci"])
            for v, s in run.items():
                spent[v].append(s)
    finally:
        wick._contract = plain
    for v, s in spent.items():
        by_power[v]["seconds"] = float(f"{min(s):.3g}")
    return {
        "nv": state["nv"],
        "seconds": float(f"{min(seconds):.3g}"),
        "by_virtual_power": {str(v): r for v, r in by_power.items() if r["products"]},
    }


def leading_alone(nv: int, repeats: int = 5) -> float:
    """The seconds of the products of the most virtual labels, of random
    arrays, as `contracted.py` makes them at water's nc and na."""
    space = lists.Sizes(3, 2, nv, (1, 1))
    sizes = {"c": space.nc, "a": space.na, "v": space.nv}
    found: dict = {}

    def walk(node):
        for (_, ls), inner in node.parts:
            row = tuple(ls), inner.out, frozenset(node.out)
            found.setdefault(virtuals(power({*ls, *inner.out})), []).append(row)
            walk(inner)

    for *_, node in contracted._plan(space, 1):
        walk(node)
    rng, total = numpy.random.default_rng(SEED), 0.0
    for la, lb, keep in found[max(found)]:
        a, b = (rng.random([sizes[wick.space_of(x)] for x in ls]) for ls in (la, lb))
        spent = []
        for _ in range(repeats):
            start = time.perf_counter()
            wick._contract(a, la, b, lb, set(keep))
            spent.append(time.perf_counter() - start)
        total += min(spent)
    return float(f"{total:.3g}")


def slope(rows: list, value) -> float:
    """d log(value) / d log(nv), by least squares over the rows."""
    x = numpy.log([r["nv"] for r in rows])
    return round(float(numpy.polyfit(x, numpy.log([value(r) for r in rows]), 1)[0]), 2)


def slopes(rows: list) -> dict:
    """The whole residual's, its multiplications', and those of the products
    of the highest virtual power."""
    top = max(rows[0]["by_virtual_power"])
    return {
        "seconds": slope(rows, lambda r: r["seconds"]),
        "multiplications": slope(
            rows,
            lambda r: sum(p["multiplications"] for p in r["by_virtual_power"].values()),
        ),
        "leading_power": int(top),
        "leading_seconds": slope(rows, lambda r: r["by_virtual_power"][top]["seconds"]),
    }


def by_virtuals(space: lists.Sizes, order: int) -> dict:
    """k -> the multiplications of `contracted.py`'s products with k virtual
    labels, one evaluation at these counts; no array is made."""
    sizes = {"c": space.nc, "a": space.na, "v": space.nv}
    out: collections.Counter = collections.Counter()
    for p, n in regrouped(space, order)["every"].items():
        out[virtuals(p)] += n * value_of(p, sizes)
    return dict(out)


def exponent(counts: dict) -> float:
    """d log / d log(nv) of the sum of `by_virtuals`' counts."""
    return sum(k * n for k, n in counts.items()) / sum(counts.values())


def summary(data: dict) -> dict:
    """The slopes of the raw times, and the issue's acceptance by them."""
    found = {k: slopes(data[k]) for k in ("water", "random")}
    found["leading_alone"] = slope(data["leading_alone"], lambda r: r["seconds"])
    water = found["water"]
    met = abs(water["seconds"] - water["leading_power"]) <= 0.5
    line = (
        f"water's residual time goes as nv^{water['seconds']}, to be within 0.5 "
        f"of {water['leading_power']}: {'met' if met else 'NOT MET'}"
    )
    return {"acceptance": line, "slopes": found}


def measure() -> dict:
    """`time.json`: water's three bases at the converged amplitudes, then
    random integrals and amplitudes."""
    out: dict = {"water": [], "random": []}
    for basis in WATER:
        state = water(basis)
        solved = solve.converge(state, contracted.Contracted(state, 1), state["ci"])
        assert solved["converged"]
        row = timed(state, solved["amps"])
        extra = {
            "basis": basis,
            "naux": state["naux"],
            "energy": round(solved["energy"], 8),
        }
        out["water"].append(extra | row)
        print(out["water"][-1], flush=True)
    rng = numpy.random.default_rng(SEED)
    for nv in VIRTUALS:
        state = random_state(nv)
        dims = lists.Sizes(3, 2, nv, (1, 1))
        amps = {c: rng.normal(size=op.shape(dims, c)) / nv for c in op.CLASSES}
        out["random"].append(timed(state, op.symmetrize(amps)))
        print(out["random"][-1], flush=True)
    out["leading_alone"] = [{"nv": nv, "seconds": leading_alone(nv)} for nv in FAR]
    return summary(out) | out


def write(name: str, data: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(text(data))


def text(data) -> str:
    """JSON, one line to a value that holds no other object two deep."""

    def show(x, depth):
        flat = json.dumps(x)
        if not isinstance(x, (dict, list)) or len(flat) <= 100:
            return flat
        if isinstance(x, dict):
            rows = [f"{json.dumps(k)}: {show(v, depth + 1)}" for k, v in x.items()]
            return "{\n" + ",\n".join(rows) + "}"
        return "[\n" + ",\n".join(show(v, depth + 1) for v in x) + "]"

    return show(data, 0) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("lists", "time"))
    if parser.parse_args().what == "lists":
        write("model.json", model())
    else:
        write("time.json", measure())


if __name__ == "__main__":
    main()
