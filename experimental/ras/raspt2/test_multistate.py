"""The checks of `multistate.py` (#5480): XMS, XDW and RMS over the
two-root state-averaged RASSCF, both active Focks, against the bars of
docs/caspt2.md ("The bars") and the control against the CASPT2 oracle's
multistate.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/raspt2/test_multistate.py

from the repository root. The state average and the control each run once
(42 oracle passes in all, about a minute each, cached per piece so no test
passes pytest's 1200 s timeout), and the last test writes
`results/multistate/`: the committed numbers are this run's.
"""

from __future__ import annotations

import functools

import numpy
import pytest

from raspt2 import multistate, oracle

caspt2 = multistate.caspt2
FOCKS = oracle.ACTIVE_FOCKS
# docs/caspt2.md, "The bars", and the issue's.
OUTSIDE = 0.0
REFERENCE = 1e-10
XMS_E0 = 1e-10
XMS_ROTATION = 1e-8
XDW_XMS = 1e-10
ONE_STATE = 1e-10
CONTROL = 1e-12
# The oracle's own gates over every pass.
GATES = {
    "e0_determinants": 1e-10,
    "h0_symmetry": caspt2.SYMMETRY,
    "cross_class_metric": caspt2.ZERO,
    "uncoupled_h0": caspt2.ZERO,
    "cas_projection": caspt2.ZERO,
    "reference_energy": caspt2.REFERENCE,
    "coupled_residual": caspt2.COUPLED_RESIDUAL,
}


@functools.cache
def average() -> dict:
    return multistate.states.load(multistate.AVERAGE)


@functools.cache
def forms(active_fock: str) -> dict:
    """`multistate.forms_at` once per Fock (8 passes)."""
    return multistate.forms_at(average(), active_fock)


@functools.cache
def control_state() -> dict:
    return multistate.two_singlets(multistate.states.load(multistate.CONTROL))


@functools.cache
def control_direct() -> dict:
    return multistate.control_direct(control_state())


@functools.cache
def control_head() -> dict:
    """The control's record; its misses are added by `test_control`."""
    return multistate.control_head(control_state()) | {"miss": {}}


@functools.cache
def checks(active_fock: str) -> dict:
    """Every check's number at one Fock; the seeded rotation and the one
    state are added by their tests."""
    return forms(active_fock)["checks"]


def test_miss():
    """The nested comparison sees a change anywhere, and None only
    against None."""
    x = {"a": [1.0, {"b": None, "c": [[2.0, 3.0]]}]}
    y = {"a": [1.0, {"b": None, "c": [[2.0, 3.5]]}]}
    assert multistate.miss(x, x) == 0.0
    assert multistate.miss(x, y) == 0.5
    with pytest.raises(AssertionError):
        multistate.miss({"b": None}, {"b": 1.0})


@pytest.mark.parametrize("active_fock", FOCKS)
def test_outside(active_fock):
    """Every rotated state is exactly zero outside the RAS space."""
    assert checks(active_fock)["outside"] == OUTSIDE


@pytest.mark.parametrize("active_fock", FOCKS)
def test_reference_block_and_e0(active_fock):
    """H_eff's reference block is U^T diag(E) U; each XMS E0 is F's
    eigenvalue."""
    c = checks(active_fock)
    assert c["reference_block"] < REFERENCE, c
    assert c["xms_e0"] < XMS_E0, c


@pytest.mark.parametrize("active_fock", FOCKS)
def test_xms_rotation(active_fock):
    """XMS's eigenvalues under a seeded rotation of the two input roots."""
    c = checks(active_fock)
    xms = forms(active_fock)["forms"]["xms"]
    c["xms_rotation"] = multistate.rotation_miss(average(), active_fock, xms)
    assert c["xms_rotation"] < XMS_ROTATION, c


@pytest.mark.parametrize("active_fock", FOCKS)
def test_xdw_zeta0(active_fock):
    """XDW at zeta = 0 is XMS at equal weights, the same Fock; RMS's omega
    is XDW's at zeta -> infinity exactly."""
    c = checks(active_fock)
    assert c["xdw_zeta0"] < XDW_XMS, c
    assert c["rms_limit"] == 0.0, c


@pytest.mark.parametrize("active_fock", FOCKS)
def test_one_state(active_fock):
    """One root through the multistate path is oracle.py's single-state
    total, at every shift."""
    c = checks(active_fock)
    single = multistate.states.load(multistate.SINGLE)
    c["one_state"] = multistate.one_state_miss(single, active_fock)
    assert c["one_state"] < ONE_STATE, c


@pytest.mark.parametrize("active_fock", FOCKS)
def test_gates(active_fock):
    """The oracle's own gates over every pass of every form."""
    c = checks(active_fock)
    assert c["zero_shift_bitwise"], c
    for key, bar in GATES.items():
        assert c[key] < bar, (key, c[key])


def test_control_state():
    """The control's two lowest singlets: singlets, over one subspace;
    the CASPT2 oracle's multistate on them (6 passes, apart from
    `test_control`'s so no test passes the timeout)."""
    cas = control_head()
    assert cas["subspaces"] == [4]
    assert cas["s2"] < caspt2.SPIN, cas
    assert control_direct().keys() == multistate.FORMS.keys()


@pytest.mark.parametrize("active_fock", FOCKS)
def test_control(active_fock):
    """At limits that do not bind, the control's two lowest singlets: every
    number of every form is the CASPT2 oracle's multistate, both Focks
    (one subspace, so "block" is "whole")."""
    cas = control_head()
    cas["miss"][active_fock] = multistate.control_miss(
        control_state(), control_direct(), active_fock
    )
    assert cas["miss"][active_fock] < CONTROL, cas


def test_forms_differ():
    """The three forms and the two Focks are distinct calculations: the
    written records are not one number copied (XDW at zeta = 50 has a
    non-diagonal omega, RMS the identity)."""
    for f in FOCKS:
        records = forms(f)["forms"]
        omega = numpy.array(records["xdw50"]["omega"])
        assert numpy.abs(omega - numpy.diag(numpy.diag(omega))).max() > 0.0
        assert records["rms"]["omega"] == numpy.eye(2).tolist()
    xms = [forms(f)["forms"]["xms"]["shifts"]["none"]["energies"] for f in FOCKS]
    assert numpy.abs(numpy.subtract(*xms)).max() > 1e-6


def test_write():
    """Every number above, written to results/multistate/ (after every
    other test: the committed numbers are this run's)."""
    out = multistate.head(average())
    for f in FOCKS:
        out["fock"][f] = forms(f)
    for f in FOCKS:
        assert {"xms_rotation", "one_state"} <= checks(f).keys(), "run the whole file"
    assert control_head()["miss"].keys() == set(FOCKS), "run the whole file"
    multistate.write(out, control_head())
