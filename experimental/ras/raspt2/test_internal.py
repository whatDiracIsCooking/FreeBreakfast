"""The checks of `internal.py` (#5478): the control's empty internal space,
the contracted span inside the uncontracted one, H|0>'s internal part two
ways, the zeroed coupling's sum and the extended H0's symmetry, each on
every state of `states.py` and both active Focks.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/raspt2/test_internal.py

from the repository root. Each case runs once (`internal.case`: two oracle
passes and the internal space, one to three minutes), and the run writes
`results/internal/<case>.json`: the committed numbers are this run's.
"""

from __future__ import annotations

import functools

import pytest

from raspt2 import internal, states

# ||(1 - P_RAS) P_sector H|0>||^2 against sum_D <0|H|D>^2, relative.
RHS = 1e-10
# The coupled total with the coupling block zeroed against the omitted
# total plus the internal space's uncoupled energy (hartree).
ZEROED = 1e-10
# The extended H0's asymmetry relative to its largest element.
SYMMETRY = 1e-12
# The eight classes' coupled total here against the oracle's own: the same
# arithmetic on the same matrices.
OMITTED = 1e-12
CASES = list(states.CASES)
CONTROL = next(n for n, (_, k) in states.CASES.items() if k == "control")
FOCKS = ["whole", "block"]


@functools.cache
def result(name: str) -> dict:
    """One case through `internal.case`, written to results/internal/."""
    out = internal.case(name)
    internal.write(out)
    return out


def entries(name: str):
    """Each (Fock, span, entry) of a case."""
    for fock, x in result(name)["fock"].items():
        for span, entry in x["spans"].items():
            yield fock, span, entry


def test_control_is_empty():
    """At limits that do not bind the internal space has dimension 0 in
    both spans, and every number is exactly the omitted one."""
    out = result(CONTROL)
    assert out["checks"]["dimension"]["uncontracted"] == 0
    assert out["checks"]["dimension"]["contracted"] == 0
    assert out["rhs_norm"] == 0.0
    for fock, span, entry in entries(CONTROL):
        omitted = out["fock"][fock]["omitted"]
        assert entry["dimension"] == 0, (fock, span)
        assert entry["e2_internal"] == 0.0, (fock, span)
        assert entry["included"] == omitted, (fock, span)
        assert entry["zeroed"] == omitted, (fock, span)
        assert entry["difference"] == 0.0, (fock, span)
        assert entry["coupling_max"] == 0.0, (fock, span)


@pytest.mark.parametrize("name", CASES)
def test_contracted_in_uncontracted(name):
    """Each contracted function's projection on the RAS space and on
    anything outside the CAS sector is exactly zero."""
    checks = result(name)["checks"]
    assert checks["contracted_ras_projection"] == 0.0
    assert checks["contracted_outside_sector"] == 0.0
    dims = checks["dimension"]
    assert dims["contracted"] <= dims["uncontracted"]
    assert dims["uncontracted"] == dims["cas_sector"] - dims["ras"]


@pytest.mark.parametrize("name", CASES)
def test_rhs_two_orders(name):
    """||(1 - P_RAS) P_sector H|0>||^2, H applied to |0>, against the sum
    of <0|H|D>^2 over the internal determinants, H applied to each."""
    checks = result(name)["checks"]
    a, b = checks["rhs_norm_squared"], checks["rhs_norm_squared_other_order"]
    assert abs(a - b) <= RHS * max(a, b), (a, b)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("fock", FOCKS)
def test_zeroed_coupling(name, fock):
    """The internal space included, its coupling block zeroed: the omitted
    total plus the internal space's uncoupled energy; and the omitted total
    the oracle's."""
    x = result(name)["fock"][fock]
    assert abs(x["omitted"] - x["omitted_oracle"]) <= OMITTED
    for span, entry in x["spans"].items():
        assert abs(entry["zeroed_miss"]) <= ZEROED, (span, entry["zeroed_miss"])


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("fock", FOCKS)
def test_extended_h0_symmetric(name, fock):
    """The extended H0 (the eight classes plus the internal space) is
    symmetric, relative to its largest element."""
    x = result(name)["fock"][fock]
    assert x["h0_asymmetry_relative"] <= SYMMETRY, x["h0_asymmetry_relative"]
