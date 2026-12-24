"""The checks of `open_shell.py` (#5481) on the ammonia cation's doublet:
the embedding at N_alpha != N_beta, the oracle's own gates, the
invariance under a rotation within each RAS subspace, and the limits that
do not bind against the CASPT2 oracle on that vector, each for both
active Focks.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/raspt2/test_open_shell.py

from the repository root. The case runs once (`open_shell.case`, seven
oracle passes), and the run writes `results/open_shell/<case>.json`: the
committed numbers are this run's.
"""

from __future__ import annotations

import functools

import pytest

from raspt2 import open_shell, oracle

caspt2 = open_shell.caspt2
# The embedded doublet's <S^2> against S(S+1) = 3/4.
SPIN = 1e-8
# The control against the CASPT2 oracle on the same vector: the same
# arithmetic, so round-off at most.
CAS_LIMIT = 1e-12
# The coupled total at IPEA 0 under a rotation within each subspace.
INVARIANCE = 1e-9
# E0 in determinants against sum f gamma.
E0 = 1e-10
# The control's root against PySCF's DF-CASCI: two diagonalizations.
CASCI = 1e-10
# The oracle's own gates (test_oracle.py's).
GATES = {
    "h0_symmetry": caspt2.SYMMETRY,
    "cross_class_metric": caspt2.ZERO,
    "uncoupled_h0": caspt2.ZERO,
    "reference_energy": caspt2.REFERENCE,
    "coupled_residual": caspt2.COUPLED_RESIDUAL,
}


@functools.cache
def result() -> dict:
    out = open_shell.case()
    open_shell.write(out)
    return out


def test_layout():
    """The alpha and beta string classes differ (2 and 1 electrons), and
    the control's space is the whole sector."""
    found = result()
    lay = found["layout"]
    print(f"layout {lay}")
    assert lay["nelecas"] == [2, 1]
    assert lay["alpha_classes"] != lay["beta_classes"]
    assert lay["dimension"] < lay["sector"]
    free = found["control"]["layout"]
    assert free["dimension"] == free["sector"]


@pytest.mark.parametrize("which", ["doublet", "control"])
def test_embedding(which):
    """The embedded vector is a doublet, exactly zero outside the space,
    and the maps are exact."""
    found = result()
    emb = found["embedding"] if which == "doublet" else found["control"]["embedding"]
    print(f"{which}: {emb}")
    assert emb["s2_exact"] == 0.75
    assert abs(emb["s2"] - emb["s2_exact"]) < SPIN
    assert emb["weight_outside"] == 0.0
    assert emb["round_trip"] == 0.0
    assert emb["cached_root"] == 0.0


def test_control_root():
    """The control's root is PySCF's DF-CASCI doublet over the same
    orbitals."""
    free = result()["control"]
    print(f"control {free['energy']} against {free['pyscf_casci']}")
    assert abs(free["energy"] - free["pyscf_casci"]) < CASCI


@pytest.mark.parametrize("which", ["doublet", "control"])
@pytest.mark.parametrize("active_fock", oracle.ACTIVE_FOCKS)
def test_oracle_gates(active_fock, which):
    """H0 symmetric, the zeros between classes, a zero shift bitwise, E0
    in determinants against sum f gamma, the reference energy and the
    coupled residual; the active-sector projection exactly zero."""
    entry = result()["fock"][active_fock]
    found = (entry if which == "doublet" else entry["control"])["checks"]
    print(f"{which} ({active_fock}): {found}")
    assert found["zero_shift_bitwise"]
    assert found["cas_projection"] == 0.0
    assert found["e0_determinants"] < E0
    for key, bar in GATES.items():
        assert found[key] < bar, f"{key} {found[key]}"


@pytest.mark.parametrize("active_fock", oracle.ACTIVE_FOCKS)
def test_within_subspace_invariance(active_fock):
    """A seeded rotation within each subspace, the CI carried (it stays
    in the space): the coupled total at IPEA 0 is unchanged."""
    turn = result()["fock"][active_fock]["within"]
    print(f"{active_fock}: within {turn}")
    assert turn["weight_outside"] < 1e-24
    assert abs(turn["change"]) < INVARIANCE


@pytest.mark.parametrize("active_fock", oracle.ACTIVE_FOCKS)
def test_cas_limit(active_fock):
    """At limits that do not bind over the same orbitals every energy is
    `caspt2_reference.oracle`'s open-shell result on that vector."""
    miss = result()["fock"][active_fock]["control"]["cas_limit_miss"]
    print(f"control ({active_fock}): CAS-limit miss {miss:.3e}")
    assert miss <= CAS_LIMIT
