"""The checks of `states.py` (#5474): the embedding and its maps, each
root's energy two ways, the RASSCF minima against the committed fixture,
and the control against PySCF's DF-CASCI.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/raspt2/test_states.py

from the repository root. A cold cache builds every state first.
"""

from __future__ import annotations

import json

import numpy
import pytest
from pyscf.fci import spin_op

from raspt2 import states

# Two evaluations of one contraction (<c|H|c> over the embedded vector).
CONTRACTION = 1e-10
# The fixture's own bar for a RASSCF root (docs/rasscf.md, "The bars").
FIXTURE = 1e-8
# The guard's ||g|| over every pair.
GRADIENT = 1e-8
# The control against PySCF's DF-CASCI: two diagonalizations.
CONTROL = 1e-10
# Each vector's <S^2> against S(S+1).
SPIN = 1e-8
FIXTURE_FILE = states.ROOT / "mcscf" / "gpu" / "tests" / "data" / "rasscf_df.json"
RASSCF = [n for n, (_, k) in states.CASES.items() if k == "rasscf"]


@pytest.fixture(scope="module")
def fixture() -> dict:
    cases = json.loads(FIXTURE_FILE.read_text())["cases"]
    return {c["name"]: c for c in cases}


@pytest.mark.parametrize("name", list(states.CASES))
def test_embedding(name):
    """Zero weight outside the space, and block order -> embedded -> block
    order exact both ways."""
    state = states.load(name)
    space = states.space(state)
    assert numpy.array_equal(space.elements, state["elements"])
    outside = numpy.ones(int(numpy.prod(state["shape"])), dtype=bool)
    outside[state["elements"]] = False
    for c, x in zip(state["cis"], state["cis_ras"], strict=True):
        assert numpy.count_nonzero(c.reshape(-1)[outside]) == 0
        assert numpy.array_equal(states.extract(state, c), x)
        assert numpy.array_equal(states.embed(state, x), c)
        assert numpy.array_equal(states.extract(state, states.embed(state, x)), x)
        assert abs(numpy.linalg.norm(x) - 1) < 1e-12


@pytest.mark.parametrize("name", list(states.CASES))
def test_energy(name):
    """<c|H|c> over the embedded vector by `direct_spin1` from the
    reference's own h and B (`caspt2_reference.pyscf_energy`) against the
    generator's root energy, and each root's spin."""
    state = states.load(name)
    na, nelec = state["nact"], state["nelecas"]
    s = (nelec[0] - nelec[1]) / 2
    worst = 0.0
    for c, e in zip(state["cis"], state["energies"], strict=True):
        got = states.caspt2.pyscf_energy(dict(state, ci=c))
        worst = max(worst, abs(got - e))
        s2, _ = spin_op.spin_square(c, na, nelec)
        assert abs(s2 - s * (s + 1)) < SPIN, f"{name}: <S^2> {s2}"
    print(f"{name}: <c|H|c> against the generator's energy {worst:.1e}")
    assert worst < CONTRACTION


@pytest.mark.parametrize("name", RASSCF)
def test_rasscf_minimum(name, fixture):
    """Each root against the fixture's minimum, and ||g|| at the returned
    orbitals."""
    state = states.load(name)
    want = [r["energy"] for r in fixture[name]["minimum"]["roots"]]
    miss = numpy.abs(numpy.subtract(state["energies"], want)).max()
    g = state["checks"]["gradient_norm"]
    print(f"{name}: roots off the fixture's by {miss:.1e}, ||g|| {g:.1e}")
    assert miss < FIXTURE
    assert g < GRADIENT


def test_rasci_against_fixture(fixture):
    """The non-stationary RASCI's root against the fixture's at the SCF's
    orbitals (the RASCI bar), and f_ia non-zero there."""
    state = states.load("h2o_631g_ras222")
    want = [r["energy"] for r in fixture["h2o_631g_ras222"]["rasci"]["roots"]]
    miss = numpy.abs(numpy.subtract(state["energies"], want)).max()
    nocc = state["ncore"] + state["nact"]
    f_ia = numpy.abs(state["fock"][: state["ncore"], nocc:]).max()
    print(f"h2o_631g_ras222: root off the fixture's by {miss:.1e}, |f_ia| {f_ia:.2e}")
    assert miss < FIXTURE
    assert f_ia > 1e-6


def test_control():
    """The non-binding limits: every CAS determinant is in the space, and the
    root is PySCF's DF-CASCI over the same orbitals."""
    state = states.load("nh3_str2_631g_cas44")
    assert state["elements"].size == numpy.prod(state["shape"])
    miss = abs(state["energies"][0] - state["checks"]["pyscf_casci"])
    print(f"nh3_str2_631g_cas44: against PySCF's DF-CASCI {miss:.1e}")
    assert miss < CONTROL
    restricted = states.load("nh3_str2_631g_ras121")
    a = slice(state["ncore"], state["ncore"] + state["nact"])
    assert numpy.array_equal(state["mo"][:, a], restricted["mo"][:, a])
    assert state["energies"][0] < restricted["energies"][0]


def test_random():
    """The random vector: on the RASSCF's orbitals, in the space, normalised,
    not the root, and its energy by direct_spin1 from the RASSCF's
    integrals."""
    state = states.load("nh3_str2_631g_ras121_random")
    root = states.load("nh3_str2_631g_ras121")
    assert numpy.array_equal(state["elements"], root["elements"])
    overlap = abs(numpy.vdot(state["ci"], root["ci"]))
    assert 0.9 < overlap < 1 - 1e-6
    e = states.caspt2.pyscf_energy(dict(root, ci=state["ci"]))
    print(f"nh3_str2_631g_ras121_random: |<c|root>| {overlap:.6f}")
    assert abs(e - state["energies"][0]) < CONTRACTION
