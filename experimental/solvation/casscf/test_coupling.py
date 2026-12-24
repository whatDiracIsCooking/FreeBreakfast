"""`coupling.py`: the coupling of formaldehyde's two roots against the
difference of the states' overlaps (#5904)."""

from __future__ import annotations

import dataclasses
import functools

import common
import coupling
import field
import gradient
import numpy as np
import pytest
import solve

nac = common.nac
# 1/bohr: casscf_nac_reference's bar at equal weights, and its step.
BAR = nac.FD_TOL
STEP = nac.FD_STEP
NAME = "formaldehyde"

methods = pytest.mark.parametrize("key,method", common.METHODS)


@functools.cache
def pair(key: str, bra: int, ket: int) -> coupling.Coupling:
    return coupling.coupling(*solve.harness(NAME, key), bra, ket)


@functools.cache
def difference(key: str) -> np.ndarray:
    """`d<I(R0)|J(R0 + h along)>/dh` for every pair, five-point, each
    displaced root phased to its own at R0, as `nac.finite_difference`'s, the
    displaced states `solve`'s."""
    functional, point = solve.harness(NAME, key)
    along = nac.direction(functional.case)
    mc = functional.casscf(point.mo)
    s = {}
    for k in (-2, -1, 1, 2):
        there, moved = gradient.follow(functional, point, k * STEP * along)
        overlaps = nac.ci_overlap(
            functional.mol,
            point.mo,
            point.ci,
            there.mol,
            moved.mo,
            moved.ci,
            mc.ncore,
            mc.ncas,
            mc.nelecas,
        )
        diagonal = np.diag(overlaps)
        assert np.abs(diagonal).min() > 0.99, "a root swapped"
        s[k] = overlaps * np.sign(diagonal)
    five = (s[-2] - 8 * s[-1] + 8 * s[1] - s[2]) / (12 * STEP)
    three = (s[1] - s[-1]) / (2 * STEP)
    print(f"{key}: five-point less three-point {np.abs(five - three).max():.1e}")
    return five


@methods
def test_the_coupling_is_the_overlaps_difference(key, method):
    want = difference(key)
    along = nac.direction(common.CASES[NAME])
    for bra, ket in ((0, 1), (1, 0)):
        got = pair(key, bra, ket)
        error = abs(np.vdot(got.total, along) - want[bra, ket])
        parts = {
            "state": got.state,
            "explicit": got.explicit,
            "multipliers, vacuum": got.multipliers.vacuum,
            "multipliers, explicit": got.multipliers.explicit.sum(axis=0),
            "overlap": got.multipliers.overlap,
        }
        print(f"{key} <{bra}|d{ket}>: {want[bra, ket]:.8f}, {error:.1e}")
        for part, value in parts.items():
            print(f"  {part}: {np.vdot(value, along) / got.gap:.2e}")
        print(f"  CSF: {np.vdot(got.csf, along):.2e}")
        assert error < BAR


@methods
def test_the_coupling_is_antisymmetric(key, method):
    total = pair(key, 0, 1).total + pair(key, 1, 0).total
    print(f"{key}: {np.abs(total).max():.1e}")
    assert np.abs(total).max() < BAR


@methods
def test_the_pairs_kernel_is_needed(key, method):
    """Without `K(D_IJ)` on the Z-vector's right-hand side."""
    want = difference(key)[0, 1]
    along = nac.direction(common.CASES[NAME])
    got = coupling.coupling(*solve.harness(NAME, key), 0, 1, pair_kernel=False)
    miss = abs(np.vdot(got.total, along) - want)
    print(f"{key} without K(D_IJ): {miss:.1e}")
    assert miss > BAR


def test_without_a_solvent_it_is_pyscfs():
    """At the vacuum CASSCF's point, `Q` and its derivative put to zero:
    everything but `explicit` against `casscf_nac_reference`'s."""
    vacuum = common.vacuum(NAME)
    functional = field.Functional.of(vacuum.case, "C-PCM")
    solvent = functional.solvent
    solvent = dataclasses.replace(solvent, response=0 * solvent.response)
    functional = dataclasses.replace(functional, solvent=solvent)
    got = coupling.coupling(functional, functional.at(*solve.vacuum_state(NAME)), 0, 1)
    want = nac.couplings(vacuum.mc, vacuum.state)[(0, 1)]
    for part, value in [
        ("hellmann_feynman", got.state),
        ("lagrange", got.multipliers.vacuum),
        ("csf", got.csf),
    ]:
        error = np.abs(value - want[part]).max()
        print(f"{part}: {error:.1e}")
        assert error < 1e-9
    assert not got.multipliers.overlap.any()


@methods
def test_the_gap_is_the_roots(key, method):
    """`H + Fbar`'s eigenvalues differ by what `E_I + g_I` does."""
    _, point = solve.harness(NAME, key)
    totals = point.energies + point.field_energies
    assert abs(pair(key, 0, 1).gap - (totals[1] - totals[0])) < 1e-10
