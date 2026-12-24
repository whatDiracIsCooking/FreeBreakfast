"""The checks of `cvs.py` (#5779): the projector identity both ways and the
completeness of the unprojected roots.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_cvs.py

from the repository root.
"""

from __future__ import annotations

import functools
import json

import numpy
import pytest

from hexs import cvs, states

IDENTITY = 1e-10


@functools.cache
def result(name: str) -> dict:
    return cvs.case(name)


@pytest.mark.parametrize("name", cvs.CASES)
def test_projector_identity(name):
    """<c|H|c> over the unprojected H is each root's energy, and P H P's
    lowest roots there are #5776's."""
    out, state = result(name), states.load(name)
    miss = max(abs(r["expectation"] - r["energy"]) for r in out["roots"])
    roots = numpy.abs(numpy.subtract(out["projected_roots"], state["energies"])).max()
    print(f"{name}: <c|H|c> {miss:.1e}, P H P's roots {roots:.1e}")
    assert miss < IDENTITY
    assert roots < IDENTITY


@pytest.mark.parametrize("name", cvs.CASES)
def test_completeness(name):
    """The overlaps squared sum to 1, and weight H's roots to the
    projected root's energy."""
    for r in result(name)["roots"]:
        for label in ("ras", "cas"):
            assert abs(r[label]["completeness"]) < IDENTITY
            assert abs(r[label]["mean"]) < IDENTITY


@pytest.mark.parametrize("name", cvs.CASES)
def test_control_roots_are_the_cached_sector(name):
    """The CAS root matched is one of the control's cached energies."""
    sector = states.load(f"{states.CASES[name][0]}_cas")["sector_energies"]
    for r in result(name)["roots"]:
        assert numpy.abs(sector - r["cas"]["root_energy"]).min() < IDENTITY


@pytest.mark.parametrize("name", cvs.CASES)
def test_results_are_this_run(name):
    """The committed file holds this tree's numbers."""
    kept = json.loads((cvs.RESULTS / f"{name}.json").read_text())
    for a, b in zip(kept["roots"], result(name)["roots"], strict=True):
        for label in ("ras", "cas"):
            for key in ("difference", "second_order", "spread"):
                assert abs(a[label][key] - b[label][key]) < IDENTITY
