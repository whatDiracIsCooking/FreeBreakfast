"""The checks of `oracle.py` (#5476): the CAS limit, the invariance under a
rotation within the RAS subspaces, the block Fock keeping the space, the
oracle's own gates and the classes' zero projection on the active sector,
each on every state of `states.py` and both active Focks.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/raspt2/test_oracle.py

from the repository root. Each case runs once (`oracle.case`, about a
minute a pass), and the run writes `results/oracle/<case>.json`: the
committed numbers are this run's.
"""

from __future__ import annotations

import functools
import json

import numpy
import pytest

from raspt2 import oracle, states

caspt2 = oracle.caspt2
# The control against the CASPT2 oracle on the same vector: the same
# arithmetic, so round-off at most.
CAS_LIMIT = 1e-12
# The coupled total at IPEA 0 under a rotation within each subspace: the
# oracle's own invariance gate's bar order (the cut's kept range under a
# rotated metric).
INVARIANCE = 1e-9
# E0 in determinants against sum f' gamma.
E0 = 1e-10
# The oracle's own gates: H0's asymmetry, the zeros between classes, the
# reference energy against PySCF's, the coupled solve's residual.
GATES = {
    "h0_symmetry": caspt2.SYMMETRY,
    "cross_class_metric": caspt2.ZERO,
    "uncoupled_h0": caspt2.ZERO,
    "reference_energy": caspt2.REFERENCE,
    "coupled_residual": caspt2.COUPLED_RESIDUAL,
}
CASES = list(states.CASES)
CONTROL = next(n for n, (_, k) in states.CASES.items() if k == "control")


@functools.cache
def result(name: str) -> dict:
    """One case through `oracle.case`, written to results/oracle/."""
    out = oracle.case(name)
    oracle.RESULTS.mkdir(parents=True, exist_ok=True)
    path = oracle.RESULTS / f"{name}.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


def test_block_diagonal():
    """f_tu zeroed exactly between subspaces, every other element kept
    bitwise; one subspace leaves f as it is; the control has one."""
    rng = numpy.random.default_rng(oracle.ROTATION_SEED)
    f = rng.standard_normal((9, 9))
    g = oracle.block_diagonal(f, 2, [1, 2, 1])
    label = numpy.full(9, -1)
    label[2:6] = [0, 1, 1, 2]
    cross = (label[:, None] != label[None, :]) & (label[:, None] >= 0)
    cross &= label[None, :] >= 0
    assert numpy.all(g[cross] == 0.0)
    assert numpy.array_equal(g[~cross], f[~cross])
    assert numpy.array_equal(oracle.block_diagonal(f, 2, [4]), f)
    control = states.load(CONTROL)
    assert oracle.subspaces(control) == [control["nact"]]


@pytest.mark.parametrize("active_fock", oracle.ACTIVE_FOCKS)
def test_cas_limit(active_fock):
    """On the control every energy (each class, the total, each shift)
    is `caspt2_reference.oracle`'s on that vector."""
    miss = result(CONTROL)["fock"][active_fock]["cas_limit_miss"]
    print(f"{CONTROL} ({active_fock}): CAS-limit miss {miss:.3e}")
    assert miss <= CAS_LIMIT


@pytest.mark.parametrize("active_fock", oracle.ACTIVE_FOCKS)
@pytest.mark.parametrize("name", oracle.WITHIN)
def test_within_subspace_invariance(name, active_fock):
    """A seeded rotation within each subspace, the CI carried (it stays
    in the space): the coupled total at IPEA 0 is unchanged."""
    turn = result(name)["fock"][active_fock]["rotations"]["within"]
    print(f"{name} ({active_fock}): within {turn}")
    assert turn["weight_outside"] < 1e-24
    assert abs(turn["change"]) < INVARIANCE


@pytest.mark.parametrize("name", CASES)
def test_block_fock_keeps_the_space(name):
    """(1 - P_RAS) F'|0> is exactly zero, and E0 in determinants is
    sum f' gamma."""
    entry = result(name)["fock"]["block"]
    print(f"{name}: (1 - P) F'|0> {entry['fock_outside_max']}, E0 {entry['checks']}")
    assert entry["fock_outside_max"] == 0.0
    assert entry["checks"]["e0_determinants"] < E0


@pytest.mark.parametrize("active_fock", oracle.ACTIVE_FOCKS)
@pytest.mark.parametrize("name", CASES)
def test_oracle_gates(name, active_fock):
    """H0 symmetric, the metric and H0 zero between classes no Fock block
    couples, a zero shift the unshifted energies bitwise, the reference
    energy and the coupled residual; every class function's projection on
    the active sector exactly zero."""
    found = result(name)["fock"][active_fock]["checks"]
    assert found["zero_shift_bitwise"]
    assert found["cas_projection"] == 0.0
    for key, bar in GATES.items():
        assert found[key] < bar, f"{key} {found[key]}"
