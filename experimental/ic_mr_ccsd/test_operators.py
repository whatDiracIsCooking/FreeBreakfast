"""`operators.py` against caspt2_reference's functions, `space.py`'s
one-generator products and itself, at random amplitudes and CAS vectors."""

from __future__ import annotations

import pathlib
import sys

import numpy
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools" / "emit")]
import operators as op  # noqa: E402
import space as sp  # noqa: E402

SEED = 5805
# (nc, na, nv) and the active electrons; the second is h2o_631g_cas22's.
SMALL = ((2, 3, 3), (2, 2))
WATER = ((3, 2, 7), (1, 1))
BOTH = pytest.mark.parametrize("dims", [SMALL, WATER], ids=["233", "h2o_cas22"])
# Every kind of orbital absent in turn, and unequal spins.
EDGES = [
    ((2, 0, 3), (0, 0)),
    ((0, 3, 2), (1, 1)),
    ((2, 2, 0), (1, 1)),
    ((0, 3, 0), (2, 1)),
    ((1, 3, 2), (2, 1)),
    ((2, 2, 1), (0, 2)),
]


def random_amplitudes(space: sp.Space, rng) -> dict:
    """|t| <= 0.1, every class, swap-symmetric."""
    return op.symmetrize(
        {cls: rng.uniform(-0.1, 0.1, op.shape(space, cls)) for cls in op.CLASSES}
    )


def random_state(space: sp.Space, rng) -> numpy.ndarray:
    c = rng.standard_normal(space.shape)
    return c / numpy.linalg.norm(c)


def case(dims, seed: int):
    rng = numpy.random.default_rng(SEED + seed)
    space = sp.Space(*dims[0], dims[1])
    ci = sp.random_singlet(space.na, space.nelec, rng)
    return space, random_amplitudes(space, rng), space.embed(ci), rng


@BOTH
def test_adjoint(dims):
    """<y|T x> = <T^+ y|x>: 1e-13 of the norms' product."""
    space, amps, _, rng = case(dims, 0)
    x, y = random_state(space, rng), random_state(space, rng)
    miss = abs(
        numpy.vdot(y, op.apply_t(space, amps, x))
        - numpy.vdot(op.apply_t_adjoint(space, amps, y), x)
    )
    print(f"{space.size} determinants: miss {miss:.2e}")
    assert miss <= 1e-13


@BOTH
def test_inverse(dims):
    """e^-T e^T|c> = |c>: 1e-11."""
    space, amps, c, _ = case(dims, 1)
    psi = op.exp_t(space, amps, c)
    miss = numpy.linalg.norm(op.exp_t(space, amps, psi, sign=-1) - c)
    print(f"miss {miss:.2e}, the norm of e^T|c> {numpy.linalg.norm(psi):.2f}")
    assert numpy.linalg.norm(psi) > 1.1
    assert miss <= 1e-11


@BOTH
def test_series_terminates(dims):
    """T^K|c> is not zero and T^(K+1)|c> is, exactly; e^T is their sum."""
    space, amps, c, _ = case(dims, 2)
    total, term = c.copy(), c
    for k in range(1, op.max_terms(space) + 1):
        term = op.apply_t(space, amps, term) / k
        total += term
    last = numpy.linalg.norm(term)
    past = numpy.linalg.norm(op.apply_t(space, amps, term))
    print(f"K = {op.max_terms(space)}: term K {last:.2e}, past it {past}")
    assert last > 0.0
    assert past == 0.0
    assert numpy.linalg.norm(op.exp_t(space, amps, c) - total) <= 1e-13


@BOTH
def test_no_cas_component(dims):
    """P_CAS T is zero, exactly, on the reference and on any state."""
    space, amps, c, rng = case(dims, 3)
    for state in (c, random_state(space, rng)):
        out = op.apply_t(space, amps, state)
        assert numpy.linalg.norm(out) > 0.0
        assert not space.extract(out).any()


@BOTH
def test_functions_against_caspt2_reference(dims):
    """At the cap (2, 2), each doubles class's functions are
    caspt2_reference's less the delta term, label for label: 1e-13."""
    import caspt2_reference as theirs  # 40 s: it imports block2

    (nc, na, nv), nelec = dims
    rng = numpy.random.default_rng(SEED + 4)
    space = sp.Space(nc, na, nv, nelec, holes=2, particles=2)
    ci = sp.random_singlet(na, nelec, rng)
    c = space.embed(ci)
    them = theirs.Space(nc, na, nv, nelec)
    c0 = theirs.embed(them, ci, nc, na, nelec)
    # Theirs are ordered by holes and particles, ours ascending.
    rows, cols = (
        numpy.array([other.index[s] for s in ours.strings])
        for ours, other in ((space.alpha, them.alpha), (space.beta, them.beta))
    )
    ranges = {"c": space.c, "a": space.a, "v": space.v}
    counts = {"c": nc, "a": na, "v": nv}
    singles = {
        (p, q): them.apply(p, q, c0) for p in range(space.m) for q in range(space.m)
    }
    assert set(op.DOUBLES) == set(theirs.CLASSES)
    at = op.functions(space, "at", c).toarray()
    for cls in op.DOUBLES:
        assert op.shape(space, cls) == theirs.label_shape(cls, counts)
        ours = op.functions(space, cls, c)
        assert ours.nnz > 0
        worst = 0.0
        for x, (label, (outer, inner)) in enumerate(theirs.functions(cls, ranges)):
            (p, q), (r, s) = [tuple(label[k] for k in pair) for pair in (outer, inner)]
            bare = them.apply(p, q, singles[(r, s)]).toarray()[numpy.ix_(rows, cols)]
            if cls == "Sr" and q == r:
                column = (p - nc - na) * na + s - nc
                bare = bare - at[:, column].reshape(space.shape)
            mine = ours[:, [x]].toarray().reshape(space.shape)
            worst = max(worst, abs(mine - bare).max())
        assert x + 1 == ours.shape[1]
        print(f"{cls}: {x + 1} functions, miss {worst:.2e}")
        assert worst <= 1e-13


@pytest.mark.parametrize("dims", [SMALL, *EDGES], ids=str)
def test_one_generator_at_a_time(dims):
    """On any state, T is the sum of t_rho times the note's own table,
    E_pr E_qs less delta_qr E_ps by `Space.apply`, and `functions` and
    `project_t` are its columns and its transpose: 1e-13."""
    (nc, na, nv), nelec = dims
    space = sp.Space(nc, na, nv, nelec)
    rng = numpy.random.default_rng(SEED + 5)
    amps, x = random_amplitudes(space, rng), random_state(space, rng)
    y = random_state(space, rng)
    core, act, virt = 0, nc, nc + na
    start = dict.fromkeys("ij", core) | dict.fromkeys("tuv", act)
    start |= dict.fromkeys("ars", virt)
    # The note's (upper, lower) labels of e^{..}_{..}, the operators' in k.
    table = {
        "ia": ["a,i"],
        "it": ["t,i"],
        "at": ["a,t"],
        "Sijrs": ["rs,ij"],
        "Sijr": ["tr,ij"],
        "Srsi": ["rs,it"],
        "Srs": ["rs,tu"],
        "Sij": ["tu,ij"],
        "Sir": ["rt,iu", "tr,iu"],
        "Sr": ["ru,tv"],
        "Si": ["tu,iv"],
    }
    total = numpy.zeros(space.shape)
    raw = op.project_t(space, x, y)
    assert tuple(raw) == op.CLASSES
    for cls in op.CLASSES:
        columns = op.functions(space, cls, x).toarray()
        assert columns.shape == (space.size, amps[cls].size)
        for k, label in enumerate(numpy.ndindex(op.shape(space, cls))):
            named = dict(zip(op.LABELS[cls], label, strict=True))
            upper, lower = table[cls][named.pop("k", 0)].split(",")
            up, low = [[start[z] + named[z] for z in w] for w in (upper, lower)]
            if len(up) == 1:
                tau = space.apply(up[0], low[0], x)
            else:
                tau = space.apply(up[0], low[0], space.apply(up[1], low[1], x))
                if low[0] == up[1]:
                    tau = tau - space.apply(up[0], low[1], x)
            total += amps[cls][label] * tau
            assert abs(columns[:, k].reshape(space.shape) - tau).max() <= 1e-13
            assert abs(raw[cls][label] - numpy.vdot(tau, y)) <= 1e-13
    miss = numpy.linalg.norm(op.apply_t(space, amps, x) - total)
    print(f"{space.size} determinants: miss {miss:.2e}")
    assert miss <= 1e-13


@BOTH
def test_projection(dims):
    """`project_t` from a reference is the functions' transpose on x:
    1e-13."""
    space, _, c, rng = case(dims, 6)
    x = random_state(space, rng)
    raw = op.project_t(space, c, x)
    for cls in op.CLASSES:
        one_by_one = op.functions(space, cls, c).T @ x.ravel()
        assert abs(raw[cls].ravel() - one_by_one).max() <= 1e-13


def test_symmetrize():
    """The swap's mean leaves T alone; it names the paired classes only."""
    rng = numpy.random.default_rng(SEED + 7)
    space = sp.Space(*SMALL[0], SMALL[1])
    amps = {c: rng.uniform(-0.1, 0.1, op.shape(space, c)) for c in op.CLASSES}
    even = op.symmetrize(amps)
    for cls in op.CLASSES:
        swapped = even[cls]
        if cls in ("Sijrs", "Srs", "Sij"):
            assert abs(even[cls] - amps[cls]).max() > 0.01
            swapped = swapped.transpose(1, 0, 3, 2)
        else:
            assert numpy.array_equal(even[cls], amps[cls])
        assert numpy.array_equal(even[cls], swapped)
    x = random_state(space, rng)
    miss = op.apply_t(space, amps, x) - op.apply_t(space, even, x)
    assert numpy.linalg.norm(miss) <= 1e-13


def test_refusals():
    """An unknown class and a wrong shape are errors; none is T = 0."""
    space = sp.Space(1, 2, 1, (1, 1))
    x = numpy.ones(space.shape)
    with pytest.raises(ValueError, match="no class"):
        op.apply_t(space, {"tu": numpy.zeros((2, 2))}, x)
    with pytest.raises(ValueError, match="ia"):
        op.apply_t(space, {"ia": numpy.zeros((2, 1))}, x)
    assert not op.apply_t(space, {}, x).any()
    assert numpy.array_equal(op.exp_t(space, {}, x), x)
