"""`dynamic_coupling.py`: every pair's coupling under dynamic weights against
the difference of the re-converged states' overlaps (#6412)."""

from __future__ import annotations

import functools
import itertools

import common
import coupling
import dynamic
import dynamic_coupling
import numpy as np
import pytest
import solve
import unequal
from dynamic_gradient import Response
from pyscf import lib

nac = common.nac
# 1/bohr.
BAR = 1e-6
AGREEMENT = 1e-9
# Bohr, five-point.
STEP = 5e-4
ESTIMATE = 1e-6
# The gradient's norm at which the displaced points' Newton stops, hartree: at
# `dynamic.GRADIENT`, 1e-10, what is left of an orbital step over `STEP` is up
# to 6e-8 of a difference.
CONVERGED = 1e-12
PAIRS = list(itertools.combinations(range(3), 2))

methods = pytest.mark.parametrize("key,method", common.METHODS)
betas = pytest.mark.parametrize("beta", dynamic.BETAS)


@functools.cache
def response(key: str, beta: float) -> Response:
    return Response(dynamic.harness(key, beta))


@functools.cache
def pair(key: str, beta: float, bra: int, ket: int) -> dynamic_coupling.Coupling:
    return dynamic_coupling.coupling(response(key, beta), bra, ket)


@functools.cache
def difference(key: str, beta: float) -> np.ndarray:
    """`d<I(R0)|J(R0 + h along)>/dh` of every pair along `nac.direction`, each
    displaced root phased to its own at R0."""
    state = dynamic.harness(key, beta)
    functional, point = state.functional, state.point
    along = nac.direction(functional.case)
    mc = functional.casscf(point.mo)
    s = {}
    for k in (-2, -1, 1, 2):
        with lib.temporary_env(dynamic, GRADIENT=CONVERGED):
            there = dynamic.follow(state, k * STEP * along)
        overlaps = nac.ci_overlap(
            functional.mol,
            point.mo,
            point.ci,
            there.functional.mol,
            there.point.mo,
            there.point.ci,
            mc.ncore,
            mc.ncas,
            mc.nelecas,
        )
        diagonal = np.diag(overlaps)
        assert np.abs(diagonal).min() > 0.99, "a root swapped"
        s[k] = overlaps * np.sign(diagonal)
    five = (s[-2] - 8 * s[-1] + 8 * s[1] - s[2]) / (12 * STEP)
    estimate = np.abs(five - (s[1] - s[-1]) / (2 * STEP)).max()
    print(f"{key} {beta}: the difference's estimate {estimate:.1e}")
    assert estimate < ESTIMATE
    return five


@betas
@methods
def test_the_coupling_is_the_overlaps_difference(key, method, beta):
    along = nac.direction(common.case(dynamic.CASE))
    want = difference(key, beta)
    for bra, ket in PAIRS:
        got = pair(key, beta, bra, ket)
        value = np.vdot(got.total, along)
        error = max(abs(value - want[bra, ket]), abs(-value - want[ket, bra]))
        share = np.vdot(got.weights, along) / got.fixed.gap
        print(f"{key} {beta} <{bra}|d{ket}>: {want[bra, ket]:.8f}, {error:.1e}")
        print(f"  sum u_r dE_r/dR over the gap {share:.1e}")
        assert error < BAR


@betas
def test_the_coupling_is_antisymmetric(beta):
    """The other order solved for itself, by elimination: so the two solves
    agree too."""
    for bra, ket in PAIRS:
        found = response("iefpcm", beta)
        other = dynamic_coupling.coupling(found, ket, bra, "eliminated").total
        error = np.abs(other + pair("iefpcm", beta, bra, ket).total).max()
        print(f"{beta} <{bra}|d{ket}>: {error:.1e}")
        assert error < AGREEMENT


@betas
def test_the_weights_response_is_needed(beta):
    """Without it, `unequal.coupling` at the converged weights, and without
    the field's motion with the weights. Of the pairs the largest miss is
    held, as `test_unequal.py`'s."""
    state = dynamic.harness("iefpcm", beta)
    along = nac.direction(state.functional.case)
    held = Response(state, moves=False)
    misses = {"fixed weights": [], "K(sum dw_r D_r)": []}
    for bra, ket in PAIRS:
        for name, found in [
            (
                "fixed weights",
                unequal.coupling(state.functional, state.point, bra, ket),
            ),
            ("K(sum dw_r D_r)", dynamic_coupling.coupling(held, bra, ket)),
        ]:
            want = difference("iefpcm", beta)[bra, ket]
            misses[name].append(abs(np.vdot(found.total, along) - want))
            moved = np.abs(found.total - pair("iefpcm", beta, bra, ket).total).max()
            print(
                f"{beta} <{bra}|d{ket}>, {name}: {misses[name][-1]:.1e} ({moved:.1e})"
            )
    assert all(max(m) > 10 * BAR for m in misses.values())


@methods
def test_no_beta_is_the_equal_weights_coupling(key, method):
    _, written = solve.harness(dynamic.CASE, key)
    functional = dynamic.functional_of(common.case(dynamic.CASE), method)
    point = functional.at(written.mo, written.ci)
    at = Response(dynamic.State(functional, point, 0.0))
    for bra, ket in PAIRS:
        got = dynamic_coupling.coupling(at, bra, ket).total
        want = coupling.coupling(functional, point, bra, ket).total
        error = np.abs(got - want).max()
        print(f"{key} <{bra}|d{ket}>: {error:.1e}")
        assert error < AGREEMENT
