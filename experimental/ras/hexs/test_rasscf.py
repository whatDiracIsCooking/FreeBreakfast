"""The checks of `rasscf.py` (#5778): the orbital gradient against the
energy's difference, the redundant pairs, and the recorded routes.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_rasscf.py

from the repository root. The minima's own checks are `test_states.py`'s.
"""

from __future__ import annotations

import functools
import json

import pytest

from hexs import rasscf, states

DIFFERENCE = states.rasscf.DIFFERENCE
REDUNDANT = 1e-10
# A pair whose gradient is this far from zero at a CI root is not redundant.
NOT_REDUNDANT = 1e-3
POINTS = [(m, w) for m in states.MOLECULES for w in rasscf.WEIGHTINGS]
ground = functools.cache(states.case_of)


@pytest.fixture(scope="module", params=POINTS, ids="-".join)
def seeded(request):
    """The gradient's miss and its blocks at the case's seeded point."""
    molecule, weighting = request.param
    return rasscf.seeded_point(ground(molecule), molecule, weighting)


def test_gradient(seeded):
    """Over every pair, the 1s's among them, at no stationary point."""
    print(f"miss {seeded['gradient_miss']:.1e}, ||g|| {seeded['gradient_norm']:.2f}")
    assert seeded["gradient_norm"] > 1e-2
    assert seeded["gradient_miss"] < DIFFERENCE


def test_redundant_pairs(seeded):
    """Pairs inside one space are redundant, and none of the 1s's is."""
    for block, (most, least) in seeded["blocks"].items():
        print(f"{block}: |g| {least:.1e} to {most:.1e}")
        a, b = block.split("-")
        if a == b:
            assert most < REDUNDANT
        else:
            assert most > NOT_REDUNDANT


def test_an_empty_1s_is_a_virtual():
    """At two holes the 1s is empty in every determinant, so its pairs
    against the virtuals are redundant and its others still are not."""
    molecule = "h2o_631g_hexs114"
    case = ground(molecule).at(2, 2, 1)
    start = states.load(f"{molecule}_ground")["mo"]
    got = rasscf.blocks(case, rasscf.seeded(case, start, 1, rasscf.ROTATION))
    print(got)
    assert got["1s-virtual"][0] < REDUNDANT
    assert min(got["core-1s"][0], got["1s-ras2"][0]) > NOT_REDUNDANT


@pytest.mark.parametrize("molecule", states.MOLECULES)
@pytest.mark.parametrize("weighting", rasscf.WEIGHTINGS)
def test_routes(molecule, weighting):
    """The recorded decision: held is a minimum with the 1s intact, relaxed
    is not."""
    rows = {}
    for route in rasscf.ROUTES:
        name = rasscf.cell(molecule, route, weighting)
        rows[route] = json.loads((rasscf.RESULTS / f"{name}.json").read_text())
        print(rasscf.brief(name, rows[route]))
    assert rows["held"]["minimum"] and rows["held"]["one_s_intact"]
    assert not (rows["relaxed"]["minimum"] and rows["relaxed"]["one_s_intact"])
    state = states.load(f"{molecule}_{weighting}")
    e = sum(w * e for w, e in zip(state["weights"], state["energies"], strict=True))
    assert abs(e - rows["held"]["energy"]) < 1e-9
