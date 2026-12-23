"""`rdm.py` against PySCF, `space.apply` and the RDMs' own identities.

The normal-ordered RDMs of ranks 5 and 6 are zero with four electrons, so
CAS(6,4) is added to the issue's three spaces to test them on numbers.
"""

from __future__ import annotations

import itertools
import pathlib
import sys

import numpy
import pytest
from pyscf import fci

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rdm  # noqa: E402
import space as sp  # noqa: E402

SEED = 5806
# (active orbitals, electrons by spin).
CASES = [(2, (1, 1)), (4, (2, 2)), (3, (2, 2)), (4, (3, 3))]
IDS = ["cas22", "cas44", "cas43", "cas64"]
every_case = pytest.mark.parametrize("na, nelec", CASES, ids=IDS)


def vector(na: int, nelec: tuple[int, int]) -> numpy.ndarray:
    return sp.random_singlet(na, nelec, numpy.random.default_rng(SEED))


def miss(a, b) -> float:
    return float(abs(a - b).max(initial=0.0))


@every_case
def test_against_pyscf(na, nelec):
    """Ranks 1 to 4, both layouts: 1e-12."""
    ci = vector(na, nelec)
    raw = fci.rdm.make_dm1234("FCI4pdm_kern_sf", ci, ci, na, nelec)
    # reorder_dm1234 writes into what it is given.
    theirs = {
        False: raw,
        True: fci.rdm.reorder_dm1234(*(dm.copy() for dm in raw)),
    }
    for ordered, dms in theirs.items():
        misses = [
            miss(rdm.rdm(ci, nelec, n, ordered), dm) for n, dm in enumerate(dms, 1)
        ]
        print(f"ordered {ordered}: " + " ".join(f"{x:.1e}" for x in misses))
        assert max(misses) <= 1e-12


@every_case
def test_traces(na, nelec):
    """Every pair's trace, ranks 2 to 6: N dm(n-1) and (N-n+1) Gamma(n-1),
    1e-11."""
    ci, n_elec = vector(na, nelec), sum(nelec)
    for ordered, n in itertools.product((False, True), range(2, 7)):
        factor = n_elec - n + 1 if ordered else n_elec
        lower = factor * rdm.rdm(ci, nelec, n - 1, ordered)
        dm = rdm.rdm(ci, nelec, n, ordered)
        worst = max(
            miss(numpy.trace(dm, axis1=2 * k, axis2=2 * k + 1), lower) for k in range(n)
        )
        print(f"ordered {ordered} rank {n}: {worst:.1e} (largest {abs(dm).max():.1e})")
        assert worst <= 1e-11
        assert (abs(dm).max() > 1e-3) == (not ordered or n <= n_elec)


@every_case
def test_symmetry_and_map(na, nelec):
    """Gamma_n under a swap of two neighbouring pairs and under p <-> q, dmn
    under its reversal, ranks 2 to 6: 1e-11. The Gamma of dm by the map is
    the one built directly and the reverse: 1e-11, so dm5 and dm6 have the
    pair symmetry up to their commutators."""
    ci = vector(na, nelec)
    dms = [rdm.rdm(ci, nelec, n, False) for n in range(1, 7)]
    gammas = [rdm.rdm(ci, nelec, n, True) for n in range(1, 7)]
    for n in range(2, 7):
        dm, gamma = dms[n - 1], gammas[n - 1]
        mapped = rdm.to_ordered(dms[:n])
        swaps = [k for a in range(n) for k in (2 * a + 1, 2 * a)]
        worst = miss(gamma, gamma.transpose(swaps))
        for k in range(n - 1):
            order = list(range(2 * n))
            order[2 * k : 2 * k + 4] = 2 * k + 2, 2 * k + 3, 2 * k, 2 * k + 1
            worst = max(
                worst,
                miss(gamma, gamma.transpose(order)),
                miss(mapped, mapped.transpose(order)),
            )
        reverse = miss(dm, dm.transpose())
        there = miss(mapped, gamma)
        back = miss(rdm.to_products(gammas[:n]), dm)
        print(
            f"rank {n}: pairs {worst:.1e} reversal {reverse:.1e} "
            f"map {there:.1e} back {back:.1e}"
        )
        assert max(worst, reverse, there, back) <= 1e-11


@every_case
def test_rank_six_against_apply(na, nelec):
    """<0|E E E E E E|0>, one generator at a time, at 50 seeded labels:
    1e-12."""
    ci = vector(na, nelec)
    space = sp.Space(0, na, 0, nelec)
    dm = rdm.rdm(ci, nelec, 6, False)
    rng = numpy.random.default_rng(SEED + 1)
    worst, nonzero = 0.0, 0
    for labels in rng.integers(na, size=(50, 12)):
        c = ci
        for k in range(10, -1, -2):
            c = space.apply(int(labels[k]), int(labels[k + 1]), c)
        value = numpy.vdot(ci, c)
        worst = max(worst, abs(value - dm[tuple(labels)]))
        nonzero += abs(value) > 1e-6
    print(f"miss {worst:.1e}, {nonzero} of 50 elements nonzero")
    assert nonzero > 10
    assert worst <= 1e-12


def test_open_shell():
    """Unequal spins, one of them empty too: the map and PySCF, 1e-12."""
    rng = numpy.random.default_rng(SEED + 2)
    for na, nelec in ((3, (2, 1)), (3, (0, 2)), (4, (3, 1))):
        shape = tuple(fci.cistring.num_strings(na, k) for k in nelec)
        ci = rng.standard_normal(shape)
        ci /= numpy.linalg.norm(ci)
        raw = fci.rdm.make_dm1234("FCI4pdm_kern_sf", ci, ci, na, nelec)
        dms = [rdm.rdm(ci, nelec, n, False) for n in range(1, 5)]
        assert max(map(miss, dms, raw)) <= 1e-12
        assert miss(rdm.to_ordered(dms), rdm.rdm(ci, nelec, 4, True)) <= 1e-12


def test_cache_and_edges():
    """One array per vector and rank, read-only; no active orbital; the size
    and the refusals."""
    ci = vector(4, (2, 2))
    first = rdm.rdm(ci, (2, 2), 3, True)
    assert rdm.rdm(ci.copy(), (2, 2), 3, True) is first
    assert not first.flags.writeable
    changed = ci.copy()
    changed[0, 0] += 0.1
    assert miss(rdm.rdm(changed, (2, 2), 3, True), first) > 1e-3
    for ordered in (False, True):
        empty = rdm.rdm(numpy.ones((1, 1)), (0, 0), 2, ordered)
        assert empty.shape == (0, 0, 0, 0)
    assert rdm.size(4, 6) == 8 * 4**12
    with pytest.raises(ValueError, match=r"rank-6 RDM over 6 active .* 17\.4 GB"):
        rdm.rdm(numpy.zeros((20, 20)), (3, 3), 6, True)
    with pytest.raises(ValueError, match="shape"):
        rdm.rdm(ci, (2, 1), 1, True)
    with pytest.raises(ValueError, match="rank 0"):
        rdm.rdm(ci, (2, 2), 0, True)
