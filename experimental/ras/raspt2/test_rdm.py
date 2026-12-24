"""The checks of `rdm.py` (#5477): each RDM in the block layout, its
intermediates confined to the space at limits + `reach`, against the same
explicit operator products over the whole CAS sector, and against PySCF's
`make_dm123`; the planted misses; f = 1's identity; and the counts
against a brute-force filter of every determinant.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/raspt2/test_rdm.py

from the repository root. A cold cache builds every state first.
"""

from __future__ import annotations

import functools
import json

import numpy
import pytest

from raspt2 import rdm, states

# The same sums in another order, relative to the largest element.
EXACT = 1e-12
# A planted miss must be above this, relative.
PLANTED = 1e-6
LOWER = ("dm1", "dm2", "dm3", "dm2f", "dm3f")
# (case, bra, ket) over `rdm.vectors`: the state-specific root, the SA
# pair (both roots and both transitions), the doublet, the RASCI's root
# and its seeded random vector, and the seeded random vector.
PAIRS = [
    ("nh3_str2_631g_ras121", 0, 0),
    ("nh3_str2_631g_ras121_sa2", 0, 0),
    ("nh3_str2_631g_ras121_sa2", 1, 1),
    ("nh3_str2_631g_ras121_sa2", 0, 1),
    ("nh3_str2_631g_ras121_sa2", 1, 0),
    ("nh3_cation_631g_ras112", 0, 0),
    ("h2o_631g_ras222", 0, 0),
    ("h2o_631g_ras222", 1, 1),
    ("nh3_str2_631g_ras121_random", 0, 0),
]
FOCKS = ("state", "random")


@functools.cache
def setup(name: str):
    state = states.load(name)
    n, nc = state["nact"], state["ncore"]
    focks = {
        "state": state["fock"][nc : nc + n, nc : nc + n],
        "random": rdm.random_fock(n),
    }
    return state, rdm.Space.of(state), rdm.vectors(state), focks


@functools.cache
def evaluated(name, i, j, fock, block, reach):
    """(the reach's RDMs, the full sector's) at one f."""
    state, space, cs, focks = setup(name)
    f = focks[fock]
    if block:
        f = rdm._block_diagonal(f, state["ras"])
    b, c = cs[i], cs[j]
    return space.trans_rdms(b, c, reach, f), space.reference(b, c, f)


def report(label, m):
    print(f"{label}: " + ", ".join(f"{k} {v:.1e}" for k, v in m.items()))


@pytest.mark.parametrize("fock", FOCKS)
@pytest.mark.parametrize(("name", "i", "j"), PAIRS)
def test_reach_one(name, i, j, fock):
    """At reach 1, dm1, dm2, dm3, dm2f, dm3f (the transition ones for
    i != j) equal the full sector's, with the whole f."""
    got, want = evaluated(name, i, j, fock, False, 1)
    m = rdm.miss({k: got[k] for k in LOWER}, want)
    report(f"{name} {i}{j} {fock} reach 1", m)
    assert max(m.values()) < EXACT


@pytest.mark.parametrize(("name", "i", "j"), PAIRS)
def test_pyscf(name, i, j):
    """The full sector's dm1 to dm3 against PySCF's `make_dm123`."""
    _, space, cs, _ = setup(name)
    m = rdm.miss(space.pyscf_dm123(cs[i], cs[j]), space.reference(cs[i], cs[j]))
    report(f"{name} {i}{j} make_dm123", m)
    assert max(m.values()) < EXACT


@pytest.mark.parametrize("fock", FOCKS)
@pytest.mark.parametrize(("name", "i", "j"), PAIRS)
def test_reach_two_whole(name, i, j, fock):
    """At reach 2, dm4f with the whole f equals the full sector's."""
    got, want = evaluated(name, i, j, fock, False, 2)
    m = rdm.miss(got, want)
    report(f"{name} {i}{j} {fock} reach 2", m)
    assert max(m.values()) < EXACT


@pytest.mark.parametrize("fock", FOCKS)
@pytest.mark.parametrize(("name", "i", "j"), PAIRS)
def test_reach_one_block(name, i, j, fock):
    """At reach 1, dm4f with the block-diagonal f' equals the full
    sector's with f'."""
    got, want = evaluated(name, i, j, fock, True, 1)
    m = rdm.miss(got, want)
    report(f"{name} {i}{j} {fock}' reach 1", m)
    assert max(m.values()) < EXACT


@pytest.mark.parametrize(("name", "i", "j"), PAIRS)
def test_f_one(name, i, j):
    """dm4f at f = 1 is N dm3."""
    state, space, cs, _ = setup(name)
    got = space.trans_rdms(cs[i], cs[j], 1, numpy.eye(state["nact"]))
    m = rdm.miss({"dm4f": got["dm4f"]}, {"dm4f": sum(state["nelecas"]) * got["dm3"]})
    report(f"{name} {i}{j} f = 1", m)
    assert m["dm4f"] < EXACT


def plus_one_is_cas(name) -> bool:
    state, space, _, _ = setup(name)
    return space.reached(1)[0].dimension == int(numpy.prod(state["shape"]))


# The planted cases: the seeded random f has inter-subspace elements of
# order 1. Over [1, 2, 1] at 1/1 the +1 space is the whole CAS, so the
# random vector there cannot lose at reach 1; the RASCI's random vector
# and the doublet, whose +1 spaces are not, carry the planted dm4f miss.
@pytest.mark.parametrize(
    ("name", "i"), [("h2o_631g_ras222", 1), ("nh3_cation_631g_ras112", 0)]
)
def test_planted_dm4f(name, i):
    """At reach 1 with the whole random f, dm4f misses."""
    assert not plus_one_is_cas(name)
    got, want = evaluated(name, i, i, "random", False, 1)
    m = rdm.miss(got, want)
    report(f"{name} {i}{i} random reach 1 (planted)", m)
    assert m["dm4f"] > PLANTED


def test_random_vector_plus_one_is_cas():
    """The [1, 2, 1] random vector's +1 space is the CAS: dm4f is exact
    there at reach 1 with the whole f, by construction."""
    assert plus_one_is_cas("nh3_str2_631g_ras121_random")
    got, want = evaluated("nh3_str2_631g_ras121_random", 0, 0, "random", False, 1)
    m = rdm.miss(got, want)
    report("nh3_str2_631g_ras121_random 00 random reach 1", m)
    assert m["dm4f"] < EXACT


@pytest.mark.parametrize(
    ("name", "i"), [("nh3_str2_631g_ras121_random", 0), ("h2o_631g_ras222", 1)]
)
def test_planted_dm2(name, i):
    """At reach 0, dm2 misses."""
    got, want = evaluated(name, i, i, "random", False, 0)
    m = rdm.miss(got, want)
    report(f"{name} {i}{i} reach 0 (planted)", m)
    assert m["dm2"] > PLANTED


SMALLEST = [s for s in rdm.ladder() if s[0][0] in rdm.LADDER[:3]]


@pytest.mark.parametrize(("spec", "nelec"), SMALLEST)
def test_dimensions_brute_force(spec, nelec):
    """`dimensions` against a filter of every determinant: exact."""
    d, b = rdm.dimensions(spec, nelec), rdm.brute_force(spec, nelec)
    for k in ("space", "plus1", "plus2", "cas"):
        assert d[k] == b[k], k


@pytest.mark.parametrize("name", list(rdm.PAIRS))
def test_dimensions_cases(name):
    """The prototype's cases: `dimensions` against the brute force and
    against `RasSpace`'s own determinant lists at each reach."""
    state, space, _, _ = setup(name)
    spec = (state["ras"], state["max_holes"], state["max_electrons"])
    d = rdm.dimensions(spec, state["nelecas"])
    b = rdm.brute_force(spec, state["nelecas"])
    for k in ("space", "plus1", "plus2", "cas"):
        assert d[k] == b[k], k
    for k, r in (("space", 0), ("plus1", 1), ("plus2", 2)):
        assert d[k]["dimension"] == space.reached(r)[0].dimension
    assert d["cas"]["dimension"] == int(numpy.prod(state["shape"]))


def test_results_current():
    """`results/rdm/dimensions.json` is what `dimensions` counts now."""
    written = json.loads((rdm.RESULTS / "dimensions.json").read_text())
    counted = [rdm.dimensions(spec, nelec) for spec, nelec in rdm.ladder()]
    assert written["ladder"] == json.loads(json.dumps(counted))
