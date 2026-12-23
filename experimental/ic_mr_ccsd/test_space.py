"""`space.py` against caspt2_reference's strings, PySCF's FCI and itself."""

from __future__ import annotations

import pathlib
import sys

import numpy
import pytest
from pyscf.fci import cistring, direct_spin1

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools" / "emit")]
import space as sp  # noqa: E402

SEED = 5802
SPACE = (2, 3, 3)


def random_state(space: sp.Space, rng) -> numpy.ndarray:
    c = rng.standard_normal(space.shape)
    return c / numpy.linalg.norm(c)


@pytest.mark.parametrize("active", [0, 1, 2, 3])
def test_excitations_at_the_cap(active):
    """Every E^sigma_pq is caspt2_reference.Strings', entry for entry."""
    import caspt2_reference  # 40 s: it imports block2

    nc, na, nv = SPACE
    theirs = caspt2_reference.Strings(nc, na, nv, nc + active)
    ours = sp.Strings(nc, na, nv, nc + active, holes=2, particles=2)
    assert sorted(theirs.strings) == ours.strings
    # Theirs are ordered by holes and particles, ours ascending.
    order = numpy.array([theirs.index[s] for s in ours.strings])
    assert ours.excitation.keys() == theirs.excitation.keys()
    assert sum(e.nnz for e in ours.excitation.values()) > 0
    for key, e in ours.excitation.items():
        them = theirs.excitation[key].toarray()[numpy.ix_(order, order)]
        assert numpy.array_equal(e.toarray(), them), key
    assert [ours.strings[k] for k in ours.cas] == sorted(
        theirs.strings[k] for k in theirs.cas
    )


@pytest.mark.parametrize("nelec", [(1, 1), (2, 2), (2, 1)])
def test_apply_h_against_pyscf(nelec):
    """Uncapped, H|c> is PySCF's over the same h and g: 1e-11."""
    rng = numpy.random.default_rng(SEED)
    space = sp.Space(*SPACE, nelec)
    h, g = sp.random_integrals(space.m, rng)
    c = random_state(space, rng)
    total = tuple(space.nc + k for k in nelec)
    assert space.alpha.strings == list(cistring.make_strings(range(space.m), total[0]))
    # contract_2e of h folded into g (absorb_h1e takes the 1/2).
    folded = direct_spin1.absorb_h1e(h, g, space.m, total, 0.5)
    theirs = direct_spin1.contract_2e(folded, c, space.m, total)
    miss = numpy.linalg.norm(space.apply_h(c, h, g) - theirs)
    print(f"{nelec}: {space.size} determinants, miss {miss:.2e}")
    assert miss <= 1e-11


@pytest.mark.parametrize(
    "dims",
    [
        ((2, 3, 3), (2, 1), None, None),
        ((2, 3, 3), (2, 2), 1, 1),
        ((2, 2, 3), (1, 0), 2, 1),
        ((2, 0, 3), (0, 0), None, None),
        ((0, 3, 2), (1, 0), None, None),
        ((1, 2, 0), (2, 2), None, None),
    ],
    ids=str,
)
def test_apply_h_one_generator_at_a_time(dims):
    """H|c> is the sum of `apply`'s products, under a cap too and with a kind
    of orbital or a spin's electrons absent, and `apply_h_cas` is its CAS
    block on each state of a stack: 1e-12."""
    (nc, na, nv), nelec, holes, particles = dims
    rng = numpy.random.default_rng(SEED + 3)
    space = sp.Space(nc, na, nv, nelec, holes, particles)
    h, g = sp.random_integrals(space.m, rng)
    states = [random_state(space, rng) for _ in range(3)]
    every = range(space.m)
    for c in states:
        inner = space.expand(c, every, every)
        w = 0.5 * numpy.einsum("pqrs,rs...->pq...", g, inner)
        w += (h - 0.5 * numpy.einsum("prrq->pq", g))[..., None, None] * c
        miss = numpy.linalg.norm(space.apply_h(c, h, g) - space.gather(w, every, every))
        assert miss <= 1e-12
    block = space.apply_h_cas(numpy.stack(states, axis=-1), h, g)
    for x, c in enumerate(states):
        assert abs(block[..., x] - space.extract(space.apply_h(c, h, g))).max() <= 1e-12


@pytest.mark.parametrize("cap", [None, 2])
def test_adjoint(cap):
    """<x|E_pq y> = <E_qp x|y> at every (p, q): 1e-13."""
    rng = numpy.random.default_rng(SEED + 1)
    space = sp.Space(*SPACE, (2, 1), holes=cap, particles=cap and cap - 1)
    x, y = random_state(space, rng), random_state(space, rng)
    worst = max(
        abs(numpy.vdot(x, space.apply(p, q, y)) - numpy.vdot(space.apply(q, p, x), y))
        for p in range(space.m)
        for q in range(space.m)
    )
    print(f"cap {cap}: miss {worst:.2e}")
    assert worst <= 1e-13


def test_expand_and_gather():
    """The stacked forms are `apply`'s, one (p, q) at a time: 1e-13."""
    rng = numpy.random.default_rng(SEED + 2)
    space = sp.Space(*SPACE, (2, 1))
    c = random_state(space, rng)
    every = space.expand(c, space.v, space.a)
    assert every.shape == (3, 3, *space.shape)
    total = numpy.zeros(space.shape)
    for x, p in enumerate(space.v):
        for y, q in enumerate(space.a):
            assert abs(every[x, y] - space.apply(p, q, c)).max() <= 1e-13
            total += space.apply(q, p, every[x, y])
    back = space.gather(every.transpose(1, 0, 2, 3), space.a, space.v)
    assert abs(back - total).max() <= 1e-13


def test_refusals():
    """An over-cap space and unsymmetric integrals are errors."""
    with pytest.raises(ValueError, match="determinants"):
        sp.Space(4, 2, 8, (1, 1))
    space = sp.Space(1, 2, 1, (1, 1))
    h, g = sp.random_integrals(space.m, numpy.random.default_rng(SEED))
    g[0, 1, 2, 3] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        space.apply_h(numpy.zeros(space.shape), h, g)
