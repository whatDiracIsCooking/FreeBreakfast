"""`unequal.py`: each root's gradient and each coupling at unequal fixed
weights against the differences of the re-converged states (#6401)."""

from __future__ import annotations

import functools
import itertools

import common
import coupling
import gradient
import numpy as np
import pytest
import solve
import source
import unequal

nac = common.nac
# Hartree/bohr and 1/bohr.
BAR = 1e-6
EQUAL = 1e-9
# Bohr. Two displaced points, not `test_gradient.py`'s four: at this step the
# three-point value is within 6.3e-8 of the five-point one (README).
STEP = 5e-4
SA2, SA3 = "skewed_sa2_unequal", "skewed_sa3_unequal"

methods = pytest.mark.parametrize("key,method", common.METHODS)
cases = pytest.mark.parametrize("name", [SA2, SA3])


def pairs(name: str) -> list[tuple[int, int]]:
    """Every pair of two roots, I < J."""
    return list(itertools.combinations(range(len(common.case(name)["weights"])), 2))


@functools.cache
def root(name: str, key: str, index: int) -> gradient.RootGradient:
    return gradient.root_gradient(*solve.harness(name, key), index)


@functools.cache
def element(name: str, key: str, bra: int, ket: int) -> coupling.Coupling:
    return unequal.coupling(*solve.harness(name, key), bra, ket)


@functools.cache
def difference(name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    """`d(E_I + g_I)/dh` of every root and `d<I(R0)|J(R0 + h along)>/dh` of
    every pair, along `nac.direction`, three-point over the same
    re-converged states, each phased to its own at R0."""
    functional, point = solve.harness(name, key)
    along = nac.direction(functional.case)
    mc = functional.casscf(point.mo)
    e, s = {}, {}
    for k in (-1, 1):
        there, moved = gradient.follow(functional, point, k * STEP * along)
        e[k] = moved.energies + moved.field_energies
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
    return (e[1] - e[-1]) / (2 * STEP), (s[1] - s[-1]) / (2 * STEP)


@cases
@methods
def test_the_gradient_is_the_energys_difference(name, key, method):
    _, point = solve.harness(name, key)
    along = nac.direction(common.case(name))
    want, _ = difference(name, key)
    for index in range(len(point.ci)):
        got = root(name, key, index).total
        error = abs(np.vdot(got, along) - want[index])
        print(f"{name} {key} root {index}: {want[index]:.8f}, {error:.1e}")
        assert error < BAR


@cases
@methods
def test_the_coupling_is_the_overlaps_difference(name, key, method):
    along = nac.direction(common.case(name))
    _, want = difference(name, key)
    for bra, ket in pairs(name):
        got = np.vdot(element(name, key, bra, ket).total, along)
        error = max(abs(got - want[bra, ket]), abs(-got - want[ket, bra]))
        print(f"{name} {key} <{bra}|d{ket}>: {want[bra, ket]:.8f}, {error:.1e}")
        assert error < BAR


def without_turns(name: str, key: str, of: np.ndarray) -> np.ndarray:
    """The Z-vector of a source less its components along the averaged roots,
    the operator's left in."""
    functional, point = solve.harness(name, key)
    of = coupling.off_the_roots(functional, point, of)
    return unequal.multipliers(functional, point, of)


@cases
def test_the_turns_are_needed(name):
    """Of SA-3's couplings one hardly reads them, so the bar is on the
    largest miss."""
    key = "iefpcm"
    functional, point = solve.harness(name, key)
    along = nac.direction(functional.case)
    _, want = difference(name, key)
    misses = []
    for bra, ket in pairs(name):
        of = unequal.pair_source(functional, point, bra, ket)
        z = without_turns(name, key, of)
        got = coupling.coupling(functional, point, bra, ket, z=z).total
        misses.append(abs(np.vdot(got, along) - want[bra, ket]))
        moved = np.abs(got - element(name, key, bra, ket).total).max()
        print(f"{name} <{bra}|d{ket}> without the turns: {misses[-1]:.1e}")
        print(f"  the largest element moves {moved:.1e}")
    assert max(misses) > 10 * BAR


def test_a_gradient_needs_the_turns():
    name, key, index = SA3, "iefpcm", 0
    functional, point = solve.harness(name, key)
    got = root(name, key, index)
    delta = point.densities[index] - point.average
    z = without_turns(name, key, source.root_source(functional, point, index))
    respond = gradient.respond(functional, point, z, delta)
    total = got.state + got.explicit + respond.total
    want = difference(name, key)[0][index]
    miss = abs(np.vdot(total, nac.direction(functional.case)) - want)
    print(f"{name} root {index} without the turns: {miss:.1e}")
    assert miss > 10 * BAR


def test_the_coupling_is_antisymmetric():
    total = element(SA2, "iefpcm", 0, 1).total + element(SA2, "iefpcm", 1, 0).total
    print(f"{np.abs(total).max():.1e}")
    assert np.abs(total).max() < EQUAL


@pytest.mark.parametrize(
    "name,key,bra,ket",
    [
        ("skewed_sa2", "cpcm", 0, 1),
        ("skewed_sa2", "iefpcm", 0, 1),
        ("skewed_sa3", "iefpcm", 1, 2),
    ],
)
def test_at_equal_weights_it_is_the_second_rounds(name, key, bra, ket):
    functional, point = solve.harness(name, key)
    want = coupling.coupling(functional, point, bra, ket)
    error = np.abs(element(name, key, bra, ket).total - want.total).max()
    print(f"{name} {key} <{bra}|d{ket}>: {error:.1e}")
    assert error < EQUAL


def test_multipliers_are_the_gradients():
    """`gradient.root_gradient`'s Z-vector is `multipliers`', so a caller may
    take its pieces apart."""
    name, key, index = "skewed_sa2", "iefpcm", 1
    functional, point = solve.harness(name, key)
    z = unequal.multipliers(
        functional, point, source.root_source(functional, point, index)
    )
    delta = point.densities[index] - point.average
    got = gradient.respond(functional, point, z, delta).total
    error = np.abs(got - root(name, key, index).multipliers.total).max()
    print(f"{name} {key} root {index}: {error:.1e}")
    assert error < EQUAL


def test_coupling_refuses_unequal_weights_without_a_z_vector():
    with pytest.raises(AssertionError, match="weights differ"):
        coupling.coupling(*solve.harness(SA2, "cpcm"), 0, 1)
