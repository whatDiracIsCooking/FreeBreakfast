"""The checks of `states.py` (#5776): the embedding, each root's energy two
ways, the held ground minimum, the core holes and the 1s, and the control
against PySCF and its own sector.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_states.py

from the repository root. A cold cache builds every state first.
"""

from __future__ import annotations

import numpy
import pytest
from pyscf.fci import direct_spin1, spin_op

from hexs import states

# Two evaluations of one contraction over the fitted integrals.
CONTRACTION = 1e-10
SPIN = 1e-8
GRADIENT = 1e-8
CONTROL = 1e-10
OCCUPATION = 1e-10
# A 1s hole lies above its ground partner by more than this, hartree. #5776
# asks for 15 of both atoms, which nitrogen cannot meet: ammonia's first
# N 1s resonance is measured at 400.66 eV, 14.72 hartree.
CORE_HOLE = {"h2o_631g_hexs114": 15.0, "nh3_str2_631g_hexs114": 14.5}
ONE_S = 0.99
MOLECULES = list(states.MOLECULES)


@pytest.mark.parametrize("name", states.CASES)
def test_embedding(name):
    """Exactly zero outside the space, and block order -> embedded -> block
    order exact both ways."""
    state = states.load(name)
    assert numpy.array_equal(states.space(state).elements, state["elements"])
    outside = numpy.ones(int(numpy.prod(state["shape"])), dtype=bool)
    outside[state["elements"]] = False
    for c, x in zip(state["cis"], state["cis_ras"], strict=True):
        assert numpy.count_nonzero(c.reshape(-1)[outside]) == 0
        assert numpy.array_equal(states.extract(state, c), x)
        assert numpy.array_equal(states.embed(state, x), c)
        assert abs(numpy.linalg.norm(x) - 1) < 1e-12


@pytest.mark.parametrize("name", states.CASES)
def test_energy_and_spin(name):
    """<c|H|c> by `direct_spin1` from the state's own h and B against the
    solver's root energy; each root a singlet."""
    state = states.load(name)
    assert len(state["cis"]) == states.VARIANTS[states.CASES[name][1]][3]
    worst = 0.0
    for c, e in zip(state["cis"], state["energies"], strict=True):
        got = states.caspt2.pyscf_energy(dict(state, ci=c))
        worst = max(worst, abs(got - e))
        s2, _ = spin_op.spin_square(c, state["nact"], state["nelecas"])
        assert abs(s2) < SPIN, f"{name}: <S^2> {s2}"
    print(f"{name}: <c|H|c> against the solver's energy {worst:.1e}")
    assert worst < CONTRACTION


@pytest.mark.parametrize("molecule", MOLECULES)
def test_ground_is_the_held_minimum(molecule):
    """Over the pairs optimized: a stationary point and a minimum. Over
    every pair it is neither, which is why the 1s is held."""
    checks = states.load(f"{molecule}_ground")["checks"]
    print(f"{molecule}: {checks}")
    assert checks["gradient_norm"] < GRADIENT
    assert checks["least_eigenvalue"] > states.rasscf.LEAST_EIGENVALUE
    assert checks["all_pairs_least_eigenvalue"] < 0


@pytest.mark.parametrize(
    "name", [n for n, (_, suffix) in states.CASES.items() if suffix in states.EXCITED]
)
def test_excited_is_the_held_minimum(name):
    """The HEXS RASSCF's end over the pairs optimized (#5778)."""
    checks = states.load(name)["checks"]
    print(f"{name}: {checks}")
    assert checks["gradient_norm"] < GRADIENT
    assert checks["least_eigenvalue"] > states.rasscf.LEAST_EIGENVALUE


@pytest.mark.parametrize("name", states.CASES)
def test_core_holes(name):
    """The 1s's occupation, 2 less the holes, and each core-excited root's
    energy above its partner's."""
    state = states.load(name)
    if state["min_holes"] == 0:
        pytest.skip("no lower limit")
    ground = states.load(f"{states.CASES[name][0]}_ground")
    for c, e in zip(state["cis"], state["energies"], strict=True):
        dm1 = direct_spin1.make_rdm1(c, state["nact"], state["nelecas"])
        above = e - ground["energies"][0]
        print(f"{name}: n(1s) {dm1[0, 0]:.12f}, {above:.6f} Eh above")
        assert abs(dm1[0, 0] - (2 - state["min_holes"])) < OCCUPATION
        assert above > CORE_HOLE[states.CASES[name][0]]


@pytest.mark.parametrize("name", states.CASES)
def test_active_zero_is_the_1s(name):
    state = states.load(name)
    checks = state["checks"]
    print(f"{name}: |C(1s)| {checks['one_s_coefficient']:.6f}")
    assert checks["one_s_is_first_s"]
    assert checks["one_s_coefficient"] > ONE_S
    column = numpy.abs(state["mo"][:, state["ncore"]])
    assert column.max() == checks["one_s_coefficient"]


@pytest.mark.parametrize("molecule", MOLECULES)
def test_one_set_of_orbitals(molecule):
    """Every state of a molecule has the partner's active orbitals, and its
    core spans the partner's (each is canonical over its own Fock)."""
    ground = states.load(f"{molecule}_ground")
    nc, na = ground["ncore"], ground["nact"]
    for name, (m, _) in states.CASES.items():
        if m != molecule:
            continue
        mo = states.load(name)["mo"]
        if states.CASES[name][1] in states.EXCITED:
            # A minimum of its own; the 1s alone stays the partner's.
            assert numpy.abs(mo[:, nc] - ground["mo"][:, nc]).max() < 1e-12
            continue
        assert numpy.array_equal(mo[:, nc : nc + na], ground["mo"][:, nc : nc + na])
        d, d0 = (x[:, :nc] @ x[:, :nc].T for x in (mo, ground["mo"]))
        assert numpy.abs(d - d0).max() < 1e-12


@pytest.mark.parametrize("molecule", MOLECULES)
def test_control(molecule):
    """The limits do not bind: the root is PySCF's DF-CASCI, and the lowest
    singlet of the sector's own diagonalization."""
    state = states.load(f"{molecule}_cas")
    assert state["elements"].size == numpy.prod(state["shape"])
    root = state["energies"][0]
    miss = abs(root - state["checks"]["pyscf_casci"])
    singlets = state["sector_energies"][numpy.abs(state["sector_s2"]) < 1e-6]
    print(
        f"{molecule}_cas: PySCF {miss:.1e}, {len(state['sector_energies'])} roots, "
        f"{len(singlets)} singlets"
    )
    assert miss < CONTROL
    assert abs(root - singlets[0]) < CONTRACTION
