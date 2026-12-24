#!/usr/bin/env python3
"""The generated equations of `experimental/ic_mr_ccsd` as one file (#6313).

Reads that package's committed term lists (`terms/residual.py`, orders 0 to 2,
`terms/heff.py`, `terms/metric.py`), splits them into the blocks of
`notes/plan.md`, regroups each by `contracted._factor` at the fixed nominal
sizes `NOMINAL`, and writes `data/plan.json.gz`, which `src/plan.rs` reads.
The format and what each block means are `notes/plan.md`'s. It also writes
`data/execute/<nc>_<na>_<nv>_<electrons>.npy.gz`, every block's arrays at the
made-up tensors of `hashed_inputs`, which `tests/execute.rs` makes again and
holds the executor to.

From the worktree root:

    uv run --group tools --python 3.13 python \\
        experimental/dlpno/ic_mr_ccsd/reference/plan.py [--check]

`--check` writes nothing. It makes the file again and compares, and evaluates
the written one at seeded random integrals, vectors and amplitudes against
`contracted.Residual`, `terms/heff.py` and `terms/metric.py`. The executor's
arrays are made again and compared too.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import pathlib
import sys

import numpy

HERE = pathlib.Path(__file__).resolve().parent
FILE = HERE / "data" / "plan.json.gz"
sys.path.insert(0, str(HERE.parents[2] / "ic_mr_ccsd"))

import contracted  # noqa: E402
import operators  # noqa: E402
import space as sp  # noqa: E402
import wick  # noqa: E402
from terms import heff, lists, metric, residual  # noqa: E402

ORDERS = (0, 1, 2)
# (core, active, virtual) orbitals the grouping is chosen for.
NOMINAL = (9, 4, 69)
BAR = 1e-11
SEED = 6313
# (nc, na, nv), (alpha, beta) active electrons. Three electrons a spin are
# what reach Gamma_5; the last three have an empty space.
CASES = (
    ((3, 2, 4), (1, 1)),
    ((2, 4, 3), (2, 2)),
    ((2, 4, 3), (3, 3)),
    ((0, 2, 4), (1, 1)),
    ((3, 2, 0), (1, 1)),
    ((3, 0, 4), (0, 0)),
)

# (nc, na, nv), active electrons of the executor's arrays: an electron count
# under five and one over it, and each space empty.
EXECUTE_CASES = (
    ((3, 2, 4), 2),
    ((2, 4, 3), 4),
    ((2, 4, 3), 6),
    ((0, 2, 4), 2),
    ((3, 2, 0), 2),
    ((3, 0, 4), 0),
)

# `contracted._factor` groups by a tensor's symmetry: the field has h's.
wick.SYMMETRY["f_active"] = wick.SYMMETRY["h"]


# ---------------------------------------------------------------- the blocks


def has_active_label(term: wick.Term) -> bool:
    parts = (*term.deltas, *(ls for _, ls in term.tensors), *term.pairs)
    return any(wick.space_of(x) == "a" for ls in parts for x in ls)


def split(terms: list) -> list:
    """The terms with an active label, and minus the others that are linear
    in h, with `f_active` for h."""
    out = [t for t in terms if has_active_label(t)]
    for t in terms:
        if not has_active_label(t) and any(name == "h" for name, _ in t.tensors):
            tensors = tuple(("f_active" if n == "h" else n, ls) for n, ls in t.tensors)
            out.append(t._replace(coefficient=-t.coefficient, tensors=tensors))
    return out


def projection(cls: str, k: int | None, orders=ORDERS) -> list:
    """Every term of the orders on one projection operator."""
    key = lists.key(cls, k)
    return [t for n in orders for t in residual.by_projection(residual.load(n))[key]]


def axes(cls: str, k: int | None, suffix: str = "") -> list:
    """A class's labels, `Sir`'s fixed k in its place."""
    names = operators.LABELS[cls]
    return [str(k) if x == "k" else x + suffix for x in names]


def blocks() -> dict:
    """Block -> [(output, its axes, its terms)]."""
    every = [(cls, axes(cls, k), projection(cls, k)) for cls, k in lists.OPERATORS]
    first = [
        (cls, axes(cls, k), projection(cls, k, (0,))) for cls, k in lists.OPERATORS
    ]
    singles = [t for t in projection("ia", None) if not has_active_label(t)]
    return {
        "active": [(cls, free, split(terms)) for cls, free, terms in every],
        "region_singles": [("ia", axes("ia", None), singles)],
        "first_order": first,
        "heff": effective(),
        "metric": overlap(),
    }


def effective() -> list:
    """W_0 to W_4, over a term's p1, q1, p2, q2, ... in its own order."""
    ranks: dict = {}
    for t in split([t for n in ORDERS for t in heff.load()[str(n)]]):
        flat = [x for pair in t.pairs for x in pair]
        inside = {x for _, ls in t.tensors for x in ls}
        if t.deltas or len(set(flat)) < len(flat) or not inside.issuperset(flat):
            raise ValueError(f"an operator label that is not one tensor's: {t}")
        to = {x: f"t{k}" for k, x in enumerate(flat)}
        tensors = tuple((n, tuple(to.get(x, x) for x in ls)) for n, ls in t.tensors)
        ranks.setdefault(t.rank, []).append(t._replace(tensors=tensors, pairs=()))
    return [(f"W{n}", [f"t{k}" for k in range(2 * n)], ranks[n]) for n in sorted(ranks)]


def overlap() -> list:
    """S of `metric.PAIRS`, the bra's axes and then the ket's."""
    out = []
    for name, terms in metric.load().items():
        bra, ket = (
            next((c, k) for c, k in lists.OPERATORS if lists.key(c, k) == x)
            for x in name.split(",")
        )
        out.append((f"{bra[0]},{ket[0]}", [*axes(*bra), *axes(*ket, "2")], terms))
    return out


# ------------------------------------------------------------------ the file


def oriented(name: str, labels: list) -> list:
    """h, `f_active` and g with the spaces in the order core, active, virtual
    as far as their symmetry allows, so that few blocks are asked for."""
    if name not in ("h", "f_active", "g"):
        return labels
    ways = [[labels[k] for k in perm] for perm in wick.SYMMETRY[name]]
    return min(ways, key=lambda ls: (["cav".index(x[0]) for x in ls], ls))


class Nodes:
    """One block's node list, a node after the ones it is made of, two equal
    ones once."""

    def __init__(self):
        self.nodes: list = []
        self.places: dict = {}

    def add(self, terms: contracted._Sum, names: dict) -> int:
        """The place of a `_Sum`, `names` the written name of each of its
        labels; those it sums take the lowest numbers left."""
        leaves, products = [], []
        for c, factor in terms.leaves:
            name, labels = factor or ("1", ())
            here = self._extended(names, labels)
            leaves.append([_number(c), name, self._written(name, labels, here)])
        for (name, labels), inner in terms.parts:
            here = self._extended(names, (*labels, *inner.out))
            child = self.add(inner, {x: here[x] for x in inner.out})
            products.append([name, self._written(name, labels, here), child])
        out = "".join(names[x] for x in terms.out)
        node = [out, int(terms.fixed), leaves, products]
        place = self.places.setdefault(repr(node), len(self.nodes))
        if place == len(self.nodes):
            self.nodes.append(node)
        return place

    @staticmethod
    def _extended(names: dict, labels) -> dict:
        here = dict(names)
        for x in labels:
            if x not in here:
                here[x] = _name(x, here)
        return here

    @staticmethod
    def _written(name: str, labels, here: dict) -> str:
        return "".join(oriented(name, [here[x] for x in labels]))


def _name(label: str, taken: dict) -> str:
    """Two characters: the space and the lowest hex digit not `taken`; a
    fixed index is `k` and its value."""
    if label.isdigit():
        return f"k{label}"
    space = wick.space_of(label)
    return next(x for n in range(16) if (x := f"{space}{n:x}") not in taken.values())


def _number(c: float) -> float | int:
    return int(c) if c == int(c) else c


def grouped(outputs: list) -> dict:
    """A block as the file has it."""
    lengths = dict(zip("cav", NOMINAL, strict=True))
    nodes, out = Nodes(), []
    for name, free, terms in outputs:
        groups: dict = {}
        for t in terms:
            if any(p == q for p, q in t.deltas):
                raise ValueError(f"a closed loop, whose value is a size: {t}")
            factors = t.tensors
            if t.pairs:
                gamma = (f"gamma{t.rank}", tuple(x for pair in t.pairs for x in pair))
                factors = (*factors, gamma)
            used = {x for _, ls in factors for x in ls}
            present = tuple(x for x in free if x in used and not x.isdigit())
            groups.setdefault((t.deltas, present), []).append(
                (float(t.coefficient), factors)
            )
        for (deltas, present), some in groups.items():
            stands = {q: p for p, q in deltas}
            names: dict = {}
            for x in free:
                if x not in stands:
                    names[x] = _name(x, names)
            node = nodes.add(
                contracted._factor(some, present, lengths),
                {x: names[x] for x in present},
            )
            out.append([name, "".join(names[stands.get(x, x)] for x in free), node])
    return {"outputs": out, "nodes": nodes.nodes}


def generate() -> bytes:
    """The file's content, not packed."""
    out = {"format": 1, "nominal": NOMINAL}
    out["blocks"] = {name: grouped(outputs) for name, outputs in blocks().items()}
    return (json.dumps(out, separators=(",", ":")) + "\n").encode()


def census() -> None:
    """Terms by block and order, counted in the lists and not in the file."""
    for name, outputs in blocks().items():
        count = [0, 0, 0]
        for _, _, terms in outputs:
            for t in terms:
                count[sum(n.startswith("t_") for n, _ in t.tensors)] += 1
        print(f"{name}: {count} terms of order 0, 1, 2")


# ----------------------------------------------------------------- the check


class Evaluator:
    """The file's blocks at one set of tensors, as `notes/plan.md` reads them:
    `h`, `f_active` and `g` over every orbital, the amplitudes `t_<class>`
    over their own labels, `rdms` rank -> Gamma, `electrons` N."""

    def __init__(self, plan: dict, sizes: tuple, tensors: dict, rdms, electrons: int):
        self.plan, self.tensors = plan, tensors
        self.rdms, self.electrons = rdms, electrons
        nc, na, nv = sizes
        self.length = {"c": nc, "a": na, "v": nv, "k": 2}
        self.offset = {"c": 0, "a": nc, "v": nc + na}

    def block(self, name: str) -> dict:
        """Output -> array."""
        block, values, out = self.plan["blocks"][name], [], {}
        for labels, _, leaves, products in block["nodes"]:
            labels = _pairs(labels)
            values.append((labels, self._node(labels, leaves, products, values)))
        for name, axes, node in block["outputs"]:
            axes = _pairs(axes)
            into = out.setdefault(name, numpy.zeros([self.length[x[0]] for x in axes]))
            at = [int(x[1]) if x[0] == "k" else slice(None) for x in axes]
            # The dots keep a view where there is no axis.
            into = into[(*at, ...)]
            axes = [x for x in axes if x[0] != "k"]
            has, value = values[node]
            kept = list(dict.fromkeys(axes))
            value = value.transpose([has.index(x) for x in kept if x in has])
            value = value.reshape([self.length[x[0]] if x in has else 1 for x in kept])
            # A label on two axes is a diagonal, one the node has not a ones.
            view = numpy.einsum(into, *wick._letters(axes, kept)) if axes else into
            view += value
        return out

    def _node(self, out: tuple, leaves: list, products: list, values: list):
        total = numpy.zeros([self.length[x[0]] for x in out])
        for c, name, labels in leaves:
            if name == "1":
                total += c
            elif (factor := self._tensor(name, _pairs(labels), set(out))) is not None:
                a, has = factor
                total += c * a.transpose([has.index(x) for x in out])
        for name, labels, child in products:
            inner, value = values[child]
            factor = self._tensor(name, _pairs(labels), {*out, *inner})
            if factor is not None:
                a, has = wick._contract(*factor, value, inner, set(out))
                total += a.transpose([has.index(x) for x in out])
        return total

    def _tensor(self, name: str, labels: tuple, keep: set):
        """The factor over the labels in `keep`, the others summed; None for
        a rank past the electron count."""
        if name.startswith("gamma"):
            rank = int(name[5:])
            if rank > self.electrons:
                return None
            a = self.rdms[rank]
        else:
            at = []
            for x in labels:
                start = 0 if name.startswith("t_") else self.offset[x[0]]
                fixed = x[0] == "k"
                at.append(
                    int(x[1]) if fixed else slice(start, start + self.length[x[0]])
                )
            a = self.tensors[name][tuple(at)]
            labels = tuple(x for x in labels if x[0] != "k")
        return wick._single(a, labels, keep)


def _pairs(labels: str) -> tuple:
    return tuple(labels[k : k + 2] for k in range(0, len(labels), 2))


def random_inputs(sizes: tuple, nelec: tuple, rng) -> tuple:
    """h, g, the field, c and the amplitudes, with their symmetries."""
    space = lists.Sizes(*sizes, nelec)
    h, g = sp.random_integrals(sum(sizes), rng)
    field = rng.uniform(-1, 1, h.shape)
    ci = sp.random_singlet(sizes[1], nelec, rng) if sizes[1] else numpy.ones((1, 1))
    amps = operators.symmetrize(
        {
            c: rng.uniform(-0.1, 0.1, operators.shape(space, c))
            for c in operators.CLASSES
        }
    )
    return space, h, g, field + field.T, ci, amps


def closed_shell(space, h, g, amps: dict) -> dict:
    """The committed terms with no active label: the residual's two classes
    and the energy's scalar `W0`."""
    inputs = lists.Inputs(space, None, h, g, amps)
    out = {}
    for cls in ("ia", "Sijrs"):
        terms = [t for t in projection(cls, None) if not has_active_label(t)]
        out[cls] = inputs.evaluate(terms, axes(cls, None))
    terms = [t for n in ORDERS for t in heff.load()[str(n)] if not has_active_label(t)]
    out["W0"] = inputs.operator(terms).get(0, 0.0)
    return out


def misses(plan: dict, sizes: tuple, nelec: tuple, rng) -> dict:
    """Block -> its worst miss over the norm of what it should be."""
    space, h, g, field, ci, amps = random_inputs(sizes, nelec, rng)
    tensors = {"h": h, "f_active": field, "g": g}
    tensors |= {f"t_{c}": t for c, t in amps.items()}
    rdms, electrons = lists.Inputs(space, ci).rdms, sum(nelec)
    run = Evaluator(plan, sizes, tensors, rdms, electrons)
    at_field = closed_shell(space, h + field, g, amps)
    worst: dict = {}

    def compare(block: str, made, exact) -> None:
        exact = numpy.asarray(exact)
        if made.shape != exact.shape:
            raise AssertionError(f"{block}: shapes {made.shape} and {exact.shape}")
        miss = numpy.linalg.norm(made - exact)
        miss = miss / numpy.linalg.norm(exact) if miss else 0.0
        worst[block] = max(worst.get(block, 0.0), float(miss))

    exact = contracted.Residual(space, h, g, 2)(ci, amps)
    made = run.block("active")
    if list(made) != list(operators.CLASSES):
        raise AssertionError(f"active: the outputs {list(made)}")
    for cls, a in made.items():
        compare("active", a + at_field.get(cls, 0.0), exact[cls])
    # Whole again from the plan alone: the singles' closed-shell terms are
    # taken at h + f_active.
    shifted = Evaluator(plan, sizes, tensors | {"h": h + field}, rdms, electrons)
    single = shifted.block("region_singles")["ia"]
    compare("region_singles", made["ia"] + single, exact["ia"])

    exact = contracted.Residual(space, h, g, 0)(ci, amps)
    for cls, a in run.block("first_order").items():
        compare("first_order", a, exact[cls])

    exact = heff.coefficients(space, h, g, amps, 2)
    for name, a in run.block("heff").items():
        if (rank := int(name[1:])) <= electrons:
            want = exact.get(rank, numpy.zeros(a.shape))
            compare("heff", a + (at_field["W0"] if rank == 0 else 0.0), want)

    made = run.block("metric")
    for bra, ket in metric.PAIRS:
        compare("metric", made[f"{bra},{ket}"], metric.block(space, ci, bra, ket))
    return worst


# ------------------------------------------------------ the executor's arrays


def hashed(key: int, shape: tuple, symmetry=(), scale: float = 1.0):
    """An array of numbers in [-scale, scale), each splitmix64's of the
    tensor's `key` and the least column-major index among the element's images
    under `symmetry`: another program can make the same without a file."""
    index = numpy.arange(math.prod(shape), dtype=numpy.uint64)
    index = index.reshape(shape, order="F")
    least = index
    for perm in symmetry:
        least = numpy.minimum(least, index.transpose(perm))
    z = (least + numpy.uint64(key << 32)) * numpy.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> numpy.uint64(30))) * numpy.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> numpy.uint64(27))) * numpy.uint64(0x94D049BB133111EB)
    z = (z ^ (z >> numpy.uint64(31))) >> numpy.uint64(11)
    return scale * (z.astype(float) * 2.0**-52 - 1.0)


def hashed_inputs(sizes: tuple, electrons: int) -> tuple:
    """The tensors and the density matrices, of the symmetries the plan needs
    and of no state: they show whether two evaluations are one."""
    n, na = sum(sizes), sizes[1]
    tensors = {
        "h": hashed(1, (n, n), wick.SYMMETRY["h"]),
        "f_active": hashed(2, (n, n), wick.SYMMETRY["h"]),
        "g": hashed(3, (n,) * 4, wick.SYMMETRY["g"]),
    }
    for k, cls in enumerate(operators.CLASSES):
        shape = operators.shape(lists.Sizes(*sizes, (0, 0)), cls)
        symmetry = wick.SYMMETRY.get(f"t_{cls}", ())
        tensors[f"t_{cls}"] = hashed(20 + k, shape, symmetry, 0.1)
    rdms = {
        rank: hashed(
            10 + rank,
            (na,) * (2 * rank),
            contracted._permutations(f"gamma{rank}"),
            0.2 ** (rank - 1),
        )
        for rank in range(1, min(electrons, 5) + 1)
    }
    return tensors, rdms


def execute_arrays(plan: dict, sizes: tuple, electrons: int) -> numpy.ndarray:
    """Every block's arrays, a block's by name, column-major, end to end."""
    run = Evaluator(plan, sizes, *hashed_inputs(sizes, electrons), electrons)
    parts = [
        array.ravel(order="F")
        for block in plan["blocks"]
        for _, array in sorted(run.block(block).items())
    ]
    return numpy.concatenate(parts)


def execute_file(sizes: tuple, electrons: int) -> pathlib.Path:
    name = "_".join(map(str, (*sizes, electrons)))
    return FILE.parent / "execute" / f"{name}.npy.gz"


def write_execute(plan: dict) -> None:
    for sizes, electrons in EXECUTE_CASES:
        out = io.BytesIO()
        numpy.save(out, execute_arrays(plan, sizes, electrons))
        path = execute_file(sizes, electrons)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(out.getvalue(), mtime=0))
        print(f"{path.name}: {path.stat().st_size} bytes")


def check_execute(plan: dict) -> None:
    for sizes, electrons in EXECUTE_CASES:
        packed = execute_file(sizes, electrons).read_bytes()
        written = numpy.load(io.BytesIO(gzip.decompress(packed)))
        made = execute_arrays(plan, sizes, electrons)
        if made.shape != written.shape or abs(made - written).max() > BAR:
            raise SystemExit(f"the executor's arrays at {sizes} are not these")
    print("the executor's arrays: the same")


def check() -> None:
    written = gzip.decompress(FILE.read_bytes())
    if written != generate():
        raise SystemExit(f"{FILE.name} is not what the lists give")
    print("made again: the same bytes")
    plan, rng = json.loads(written), numpy.random.default_rng(SEED)
    worst = 0.0
    for sizes, nelec in CASES:
        found = misses(plan, sizes, nelec, rng)
        worst = max(worst, *found.values())
        print(sizes, nelec, *(f"{k} {x:.1e}" for k, x in found.items()))
    if not worst <= BAR:
        raise SystemExit(f"a miss of {worst:.1e}, the bar is {BAR:.0e}")
    check_execute(plan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
        return
    data = generate()
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_bytes(gzip.compress(data, mtime=0))
    census()
    for name, block in json.loads(data)["blocks"].items():
        fixed = sum(node[1] for node in block["nodes"])
        products = sum(len(node[3]) for node in block["nodes"])
        print(
            f"{name}: {len(block['nodes'])} nodes, {fixed} fixed, {products} products"
        )
    print(f"{len(data)} bytes, {FILE.stat().st_size} packed")
    write_execute(json.loads(data))


if __name__ == "__main__":
    main()
