"""`wick.py` against the same products applied in determinants."""

from __future__ import annotations

import functools
import itertools
import pathlib
import sys
from fractions import Fraction

import numpy
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import space as sp
import wick
from wick import E, cluster, commutator, hamiltonian, one_body, tau

SEED = 5807
SPACE = (2, 4, 3)
NELEC = (2, 2)
SINGLES = ("ia", "it", "at")
FREE = {"c": "ikj", "a": "tuvwxy", "v": "abr"}


def normal_ordered(ci: numpy.ndarray, na: int, top: int) -> dict:
    """Gamma_1 to Gamma_top of an active vector: e^{P}_{Q}|ci> one generator
    at a time by the note's map, the last one taken in the bra."""
    active = sp.Space(0, na, 0, NELEC)
    one = numpy.eye(na)
    bra = active.expand(ci, range(na), range(na)).transpose(1, 0, 2, 3)
    bra = bra.reshape(na * na, -1)
    kets, out = ci.reshape(1, -1), {0: numpy.array(1.0)}
    for n in range(top):
        axes = (na,) * (2 * n)

        def drop(of, tail=(), n=n, axes=axes):
            """sum_k delta(q, p_k) of[.. p in p_k's place ..], axes p, q first."""
            total = numpy.zeros((na, na, *axes, *tail))
            of = of.reshape((*axes, *tail))
            for k in range(n):
                part = numpy.multiply.outer(one, of)  # q, p_k, p1 .. p ..
                total += part.swapaxes(1, 2 + 2 * k).swapaxes(0, 1)
            return total

        product = (bra @ kets.T).reshape(na, na, *axes)
        out[n + 1] = product - drop(out[n])
        if n + 1 < top:
            up = numpy.array(
                [active.expand(k.reshape(ci.shape), range(na), range(na)) for k in kets]
            )
            up = numpy.moveaxis(up, 0, 2).reshape(na, na, *axes, ci.size)
            kets = (up - drop(kets, (ci.size,))).reshape(-1, ci.size)
    return out


@functools.cache
def case() -> dict:
    """The seeded space, state, integrals, amplitudes and RDMs."""
    rng = numpy.random.default_rng(SEED)
    space = sp.Space(*SPACE, NELEC)
    ci = sp.random_singlet(space.na, NELEC, rng)
    h, g = sp.random_integrals(space.m, rng)
    n = {"c": space.nc, "a": space.na, "v": space.nv}
    tensors = {"h": h, "g": g}
    for cls in wick.CLASSES:
        shape = [n[wick._SPACE[x]] for x in wick.labels(cls)]
        if cls == "Sir":
            shape.insert(2, 2)
        t = rng.uniform(-0.1, 0.1, shape)
        if cls in ("Sijrs", "Srs", "Sij"):
            t = 0.5 * (t + t.transpose(1, 0, 3, 2))
        tensors[f"t_{cls}"] = t
    rdms = normal_ordered(ci, space.na, 5)
    return {
        "space": space,
        "ci": ci,
        "c": space.embed(ci),
        "tensors": tensors,
        "rdms": rdms,
    }


def ranges(space) -> dict:
    return {"c": space.c, "a": space.a, "v": space.v}


def apply_tau_sum(space, cls: str, t: numpy.ndarray, c: numpy.ndarray):
    """sum t tau|c>, each tau^{pq}_{rs} = E_pr E_qs - delta_qr E_ps."""
    of = {x: list(ranges(space)[wick._SPACE[x]]) for x in wick.labels(cls)}
    if len(of) == 2:
        _, p, q = wick._TAU[cls]
        w = t if wick.labels(cls) == (p, q) else t.T
        return space.gather(w[..., None, None] * c, of[p], of[q])
    out = numpy.zeros(space.shape)
    forms = [(t, *wick._TAU[cls][1:])]
    if cls == "Sir":
        forms = [(t[:, :, k], *wick._SIR[k]) for k in (0, 1)]
    for x, upper, lower in forms:
        (p, q), (r, s) = upper, lower
        order = [wick.labels(cls).index(y) for y in (p, r, q, s)]
        w = x.transpose(order)
        inner = space.expand(c, of[q], of[s])
        out += space.gather(numpy.tensordot(w, inner, 2), of[p], of[r])
        if of[q] == of[r]:
            single = numpy.einsum("pqqs->ps", w)[..., None, None] * c
            out -= space.gather(single, of[p], of[s])
    return out


def bra_projection(space, cls: str, k, c, vector) -> numpy.ndarray:
    """<c|tau^+|vector> for every label of the class."""
    names = wick.labels(cls)
    upper, lower = wick._TAU[cls][1:] if k is None else wick._SIR[k]
    of = {x: list(ranges(space)[wick._SPACE[x]]) for x in names}
    if len(upper) == 1:
        both = space.expand(c, of[upper], of[lower])
        out = numpy.tensordot(both, vector, 2)
        return out if names == (upper, lower) else out.T
    (p, q), (r, s) = upper, lower
    # <E_qs c| E_rp vector>, less the delta's <E_ps c|vector>.
    out = numpy.einsum(
        "qsAB,rpAB->pqrs",
        space.expand(c, of[q], of[s]),
        space.expand(vector, of[r], of[p]),
        optimize=True,
    )
    if of[q] == of[r]:
        single = numpy.tensordot(space.expand(c, of[p], of[s]), vector, 2)
        out -= numpy.einsum("qr,ps->pqrs", numpy.eye(len(of[q])), single)
    return numpy.einsum(out, [0, 1, 2, 3], [(p + q + r + s).index(x) for x in names])


def assignment(spaces: str) -> tuple:
    """Distinct free labels of the spaces asked for."""
    count: dict = {}
    names = []
    for s in spaces:
        count[s] = count.get(s, 0) + 1
        names.append(f"{FREE[s][0]}{count[s]}")
    return tuple(names)


@pytest.mark.parametrize("n", [2, 3])
def test_generator_products(n):
    """<0|E E|0> and <0|E E E|0> at every space assignment of the labels
    against the determinants', every orbital of each: 1e-11."""
    x = case()
    space, c = x["space"], x["c"]
    m = space.m
    ket = space.expand(c, range(m), range(m)).reshape(m * m, -1)
    bra = ket.reshape(m, m, -1).transpose(1, 0, 2).reshape(m * m, -1)
    if n == 2:
        exact = bra @ ket.T
    else:
        exact = numpy.empty((m * m,) * 3)
        for r, s in itertools.product(range(m), repeat=2):
            # <E_qp c|E_rs E_tu c> = <E_sr E_qp c|E_tu c>
            left = [space.apply(s, r, v.reshape(space.shape)).ravel() for v in bra]
            exact[:, r * m + s] = numpy.array(left) @ ket.T
    exact = exact.reshape((m,) * (2 * n))
    scale, worst, terms, nonzero = abs(exact).max(), 0.0, 0, 0
    for spaces in itertools.product("cav", repeat=2 * n):
        free = assignment(spaces)
        product = [E(p, q) for p, q in zip(free[::2], free[1::2], strict=True)]
        made = wick.reduce(*product)
        value = wick.evaluate(made, {}, x["rdms"], space, free)
        block = exact[numpy.ix_(*[ranges(space)[s] for s in spaces])]
        worst = max(worst, abs(value - block).max())
        terms += len(made)
        nonzero += bool(made)
    print(f"{n} generators: {nonzero} of {9**n} blocks not empty, {terms} terms")
    print(f"scale {scale:.2f}, miss {worst:.2e}")
    assert nonzero > 0 and worst <= 1e-11 * scale


def test_energy():
    """<0|H|0> for a random h and g: 1e-11."""
    x = case()
    c, h, g = x["c"], x["tensors"]["h"], x["tensors"]["g"]
    terms = wick.reduce(hamiltonian())
    value = float(wick.evaluate(terms, x["tensors"], x["rdms"], x["space"]))
    exact = numpy.vdot(c, x["space"].apply_h(c, h, g))
    print(f"{len(terms)} terms, {value:.10f}, miss {abs(value - exact):.2e}")
    assert abs(value - exact) <= 1e-11 * abs(exact)


@pytest.mark.parametrize("cls", SINGLES)
def test_one_body_commutator(cls):
    """<0|[h, t1]|0>, each singles class: 1e-11."""
    x = case()
    space, c, h = x["space"], x["c"], x["tensors"]["h"]
    terms = wick.reduce(commutator(one_body(), cluster(cls)))
    value = float(wick.evaluate(terms, x["tensors"], x["rdms"], space))
    zero = numpy.zeros((space.m,) * 4)
    t = x["tensors"][f"t_{cls}"]
    exact = numpy.vdot(c, space.apply_h(apply_tau_sum(space, cls, t, c), h, zero))
    exact -= numpy.vdot(c, apply_tau_sum(space, cls, t, space.apply_h(c, h, zero)))
    print(f"{cls}: {len(terms)} terms, {value:.10f}, miss {abs(value - exact):.2e}")
    assert abs(value - exact) <= 1e-11 * abs(exact)


# Every projection of weight 1 to 4, Sir's both types and Sr's delta term.
NESTED = [
    ("Sr", None, "Sr", "Sir"),
    ("Si", None, "Sij", "Si"),
    ("Sir", 0, "Sir", "Sr"),
    ("Sir", 1, "Si", "Srs"),
    ("at", None, "it", "Srsi"),
    ("Sijr", None, "Sijr", "Sir"),
    ("Sijrs", None, "Sijrs", "Si"),
]


@functools.cache
def nested(a: str, b: str) -> wick.Expression:
    return commutator(commutator(hamiltonian(), cluster(a)), cluster(b))


@pytest.mark.parametrize("cls, k, a, b", NESTED)
def test_nested_commutator(cls, k, a, b):
    """<0|tau^+ [[H, T_a], T_b]|0> against the determinants': 1e-11."""
    x = case()
    space, c, tensors = x["space"], x["c"], x["tensors"]
    terms = wick.reduce(tau(cls, k).adjoint(), nested(a, b))
    free = wick.labels(cls)
    value = wick.evaluate(terms, tensors, x["rdms"], space, free)

    def h(v):
        return space.apply_h(v, tensors["h"], tensors["g"])

    def ta(v):
        return apply_tau_sum(space, a, tensors[f"t_{a}"], v)

    def tb(v):
        return apply_tau_sum(space, b, tensors[f"t_{b}"], v)

    vector = h(ta(tb(c))) - ta(h(tb(c))) - tb(h(ta(c))) + tb(ta(h(c)))
    exact = bra_projection(space, cls, k, c, vector)
    miss, scale = numpy.linalg.norm(value - exact), numpy.linalg.norm(exact)
    rank = max(t.rank for t in terms)
    print(f"{len(terms)} terms, rank {rank}, norm {scale:.2e}, miss {miss / scale:.2e}")
    assert miss <= 1e-11 * scale


def test_operator_form():
    """P_CAS [H, T_a] P_CAS and tau^+ [H, T_a] left as operators: applied to
    the reference against the determinants', and their coefficients on Gamma
    against the reduction to RDMs: 1e-11."""
    x = case()
    space, tensors, c = x["space"], x["tensors"], x["c"]
    for bra, cls in ((None, "Srsi"), (None, "ia"), ("at", "Sr"), ("Si", "Sij")):
        factors = [commutator(hamiltonian(), cluster(cls))]
        free = ()
        if bra:
            factors, free = [tau(bra).adjoint(), *factors], wick.labels(bra)
        terms = wick.reduce(*factors, operator=True)
        w = wick.evaluate_operator(terms, tensors, space, free)
        value = sum(
            numpy.tensordot(w[n], x["rdms"][n], 2 * n) if n else w[0] for n in w
        )
        exact = wick.evaluate(wick.reduce(*factors), tensors, x["rdms"], space, free)
        miss = abs(value - exact).max() / abs(exact).max()
        print(f"{bra} [H, {cls}]: {len(terms)} terms, ranks {sorted(w)}, {miss:.2e}")
        assert miss <= 1e-11
        assert wick.loads(wick.dumps(terms)) == terms
        if bra:
            continue
        active = sp.Space(0, space.na, 0, NELEC)
        made = w.get(0, 0.0) * x["ci"]
        for n in range(1, max(w) + 1):
            made = made + apply_active(active, w.get(n), n, x["ci"])
        t = tensors[f"t_{cls}"]
        h = functools.partial(space.apply_h, h=tensors["h"], g=tensors["g"])
        full = h(apply_tau_sum(space, cls, t, c)) - apply_tau_sum(space, cls, t, h(c))
        full = space.extract(full)
        miss = numpy.linalg.norm(made - full) / numpy.linalg.norm(full)
        print(f"  on the reference: {miss:.2e}")
        assert miss <= 1e-11


def apply_active(active, w, n: int, ci: numpy.ndarray):
    """sum W e^{p1..pn}_{q1..qn}|ci>, unrolled from the left by the map
    e_n = E e_(n-1) - its deltas."""
    if w is None:
        return 0.0
    if n == 0:
        return w * ci
    na = active.na
    out = numpy.zeros_like(ci)
    for p, q in itertools.product(range(na), repeat=2):
        out += active.apply(p, q, apply_active(active, w[p, q], n - 1, ci))
    for k in range(n - 1):
        # delta(q, p_k) with p in p_k's place: W[p, q, .., (q, q_k), ..].
        folded = numpy.einsum("pqq...->p...", numpy.moveaxis(w, 2 + 2 * k, 2))
        out -= apply_active(active, numpy.moveaxis(folded, 0, 2 * k), n - 1, ci)
    return out


def test_commutator_is_antisymmetric():
    """reduce([A, B]) + reduce([B, A]) is the empty list, exactly; and the
    commutator is the products' difference."""
    a, b = cluster("Sr"), hamiltonian()
    ab, ba = commutator(a, b), commutator(b, a)
    assert len(ab) > 0 and len(ab + ba) == 0
    assert len(ab - (a * b - b * a)) == 0
    bra = tau("Sr").adjoint()
    assert wick.reduce(bra, ab + ba) == []
    one, other = wick.reduce(bra, ab), wick.reduce(bra, ba)
    assert one and one == [t._replace(coefficient=-t.coefficient) for t in other]
    # Jacobi's identity needs like terms of different origin to merge.
    c = cluster("it")
    cycle = (
        commutator(commutator(a, b), c)
        + commutator(commutator(b, c), a)
        + commutator(commutator(c, a), b)
    )
    assert len(commutator(commutator(a, b), c)) > 0 and len(cycle) == 0


def test_merging():
    """A renaming, a declared symmetry and a pair permutation give one term;
    a loop is a range's length."""
    one = wick.e(("T1", "u"), ("T2", "v"), ("g", ("T1", "I1", "T2", "I2")))
    two = wick.e(("u", "T9"), ("v", "T4"), ("g", ("I7", "T9", "I3", "T4")))
    assert len(one - two) == 0
    assert len(one - wick.e(("T1", "u"), ("T2", "v"), ("h", ("T1", "T2")))) == 2
    x = case()
    twice = wick.reduce(E("I1", "I1"))
    assert [str(t) for t in twice] == ["2 d[I00,I00]"]
    assert float(wick.evaluate(twice, {}, {}, x["space"])) == 2 * x["space"].nc
    assert [str(t) for t in wick.reduce(E("i", "a"), E("a", "j"))] == ["2 d[i,j]"]


@pytest.mark.parametrize("a, b", [("Sir", "Sir"), ("Sij", "Sij"), ("Srs", "Si")])
def test_canonical_form(a, b):
    """Every term of [[H, T_a], T_b], scrambled by random names, symmetries
    and orders, comes back to its own form."""
    rng = numpy.random.default_rng(SEED + 1)
    keys = list(nested(a, b).terms)
    assert keys
    for _, tensors, pairs in keys:
        used = sorted({x for ls in [*(t[1] for t in tensors), *pairs] for x in ls})
        used = [x for x in used if x[0].isupper()]
        names = dict(zip(used, rng.permutation(len(used)), strict=True))
        to = {x: f"{x[0]}{n + 20}" for x, n in names.items()}
        mixed = []
        for k in rng.permutation(len(tensors)):
            name, labels = tensors[k]
            perms = wick.SYMMETRY.get(name, (tuple(range(len(labels))),))
            perm = perms[rng.integers(len(perms))]
            mixed.append((name, tuple(to.get(labels[n], labels[n]) for n in perm)))
        turned = [tuple(to[x] for x in pairs[k]) for k in rng.permutation(len(pairs))]
        assert wick._canonical((), mixed, turned, False) == ((), tensors, pairs)
        # A real state's Gamma has its transpose too.
        back = [(q, p) for p, q in turned]
        assert wick._canonical((), mixed, back, True) == wick._canonical(
            (), tensors, pairs, True
        )


def test_json():
    """The round trip gives the same list, coefficients exact."""
    terms = wick.reduce(tau("Sir", 1).adjoint(), commutator(hamiltonian(), tau("ia")))
    terms += wick.reduce(Fraction(1, 3) * tau("Sir", 0).adjoint(), cluster("Sir"))
    assert len(terms) > 10
    assert wick.loads(wick.dumps(terms)) == terms
    assert wick.loads(wick.dumps([])) == []


def test_refusals():
    """What would give a wrong number is an error."""
    x = case()
    with pytest.raises(ValueError, match="space"):
        E("p", "t")
    with pytest.raises(TypeError):
        0.5 * E("t", "u")
    with pytest.raises(ValueError, match="not in the result"):
        wick.evaluate(wick.reduce(E("t", "u")), {}, x["rdms"], x["space"], ("t",))
    bad = dict(x["tensors"], h=numpy.triu(x["tensors"]["h"]))
    with pytest.raises(ValueError, match="symmetry"):
        wick.evaluate(wick.reduce(one_body()), bad, x["rdms"], x["space"])
