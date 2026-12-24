"""The checks of `rdm.py` (#5777), with no molecule: each density at its
tabulated reach against the same operator products over the whole CAS
sector, the misses one step under it, `raspt2.rdm` at no lower limit, and
the counts against a filter of every determinant.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_rdm.py

from the repository root.
"""

from __future__ import annotations

import functools
import json

import numpy
import pytest
from raspt2 import rdm as ras_rdm

from hexs import rdm

BRAS = ("same", "ground_bra")
FOCKS = ("f", "f_block")
evaluated = functools.cache(rdm.evaluate)


@pytest.mark.parametrize("fock", FOCKS)
@pytest.mark.parametrize("bra", BRAS)
@pytest.mark.parametrize("name", rdm.SPECS)
def test_least_reach(name, bra, fock):
    """Every density is exact at the reach `least` gives and at every reach
    above it, and misses at every other reach: one step less in each
    direction among them. Where a direction's least reach is 0 it has no
    step less."""
    space, _ = rdm.spaces(name)
    for k, entry in evaluated(name)[f"{bra}/{fock}"].items():
        up, down = rdm.least(k, space, bra == "ground_bra", fock == "f_block")
        misses = {
            tuple(int(x) for x in r.split(",")): m for r, m in entry["miss"].items()
        }
        less = [r for r in ((up - 1, down), (up, down - 1)) if min(r) >= 0]
        steps = ", ".join(f"{r} {misses[r]:.1e}" for r in less) or "no step less"
        print(f"{name} {bra} {fock} {k} {up, down}: {misses[up, down]:.1e}; {steps}")
        assert entry["least"] == (up, down)
        for r, m in misses.items():
            if r[0] >= up and r[1] >= down:
                assert m < rdm.EXACT, (k, r)
            else:
                assert m > rdm.PLANTED, (k, r)
        assert all(r in misses for r in less)


@pytest.mark.parametrize("name", rdm.SPECS)
def test_ground_ket(name):
    """The other order, a bra in the space and a ket in the ground space:
    the reach is counted from the ket's limits, which have no lower one, so
    it is the upward reach alone. dm1 is the transpose of the first order's."""
    space, ground = rdm.spaces(name)
    b, c = rdm.random_vector(space), rdm.random_vector(ground, rdm.SEED + 1)
    f = ras_rdm.random_fock(space.norb, rdm.SEED)
    want = ground.reference(b, c, f, space)
    for k in rdm.NAMES:
        reach = rdm.least(k, ground)
        assert reach[1] == 0
        got = ground.trans_rdms(b, c, reach, f, space)
        m = rdm.miss({k: got[k]}, want)[k]
        print(f"{name} ground ket {k} {reach}: {m:.1e}")
        assert m < rdm.EXACT
    first = space.trans_rdms(c, b, (0, 0), bra=ground)["dm1"]
    assert numpy.abs(first - want["dm1"].T).max() < rdm.EXACT


@pytest.mark.parametrize("name", rdm.SPECS)
def test_no_lower_limit_is_raspt2(name):
    """At `min_holes = 0` every density is `raspt2.rdm`'s at the same upward
    reach, bit for bit, whatever the downward one."""
    _, ours = rdm.spaces(name)
    theirs = ras_rdm.Space(ours.norb, ours.nelec, ours.ras, *ours.limits)
    c, b = rdm.random_vector(ours), rdm.random_vector(ours, rdm.SEED + 1)
    f = ras_rdm.random_fock(ours.norb, rdm.SEED)
    for up in range(3):
        for down in range(2):
            got = ours.rdms(c, f, (up, down)), ours.trans_rdms(b, c, (up, down), f)
            want = theirs.rdms(c, f, up), theirs.trans_rdms(b, c, up, f)
            for x, y in zip(got, want, strict=True):
                assert set(x) == set(y) == set(rdm.NAMES)
                assert all(numpy.array_equal(x[k], y[k]) for k in y)


@pytest.mark.parametrize(("spec", "nelec"), rdm.ladder(ras_rdm.LADDER[:2]))
def test_dimensions_brute_force(spec, nelec):
    """The ladder's first two rows against a filter of every determinant,
    and the projected space's full downward reach against the unprojected
    space's."""
    d, b = rdm.dimensions(spec, nelec), rdm.brute_force(spec, nelec)
    assert {k: v for k, v in d.items() if isinstance(v, dict)} == b
    for up in range(3):
        assert d[f"{up},{spec[3]}"] == d[f"ras+{up}"]


@pytest.mark.parametrize("name", rdm.SPECS)
def test_dimensions_are_the_spaces(name):
    """`dimensions` against the extended spaces the densities use."""
    space, _ = rdm.spaces(name)
    d = rdm.dimensions(rdm.SPECS[name], rdm.NELEC)
    for up in range(3):
        for down in range(space.min_holes + 1):
            built = space.reached((up, down))[0]
            assert built.dimension == d[f"{up},{down}"]["dimension"]


def test_results_current():
    """The written reach table and ladder are what the code gives now."""
    written = json.loads((rdm.RESULTS / "reach.json").read_text())
    assert list(written) == list(rdm.SPECS)
    for name in rdm.SPECS:
        for label, densities in evaluated(name).items():
            for k, entry in densities.items():
                assert written[name][label][k]["least"] == list(entry["least"])
    counted = [rdm.dimensions(spec, nelec) for spec, nelec in rdm.ladder()]
    assert json.loads((rdm.RESULTS / "dimensions.json").read_text()) == counted
