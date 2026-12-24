"""`solve.py`: the written points are stationary and what `solve` finds from
either start, and one determinant is the solvated RHF (#5900)."""

from __future__ import annotations

import functools
import json

import common
import field
import numpy as np
import pytest
import solve

# Hartree.
GRADIENT = 1e-8
RHF = 1e-8
STARTS = 1e-9
# Relative.
SHARES = 1e-10
SEED = 5900

methods = pytest.mark.parametrize("key,method", common.METHODS)
cases = pytest.mark.parametrize("name", list(common.CASES))
points = pytest.mark.parametrize("name", [*common.CASES, *common.SKEWED])


@functools.cache
def written(name: str, key: str) -> dict:
    return json.loads((common.DATA / f"{name}_{key}.json").read_text())


@points
@methods
def test_the_written_points_are_stationary(name, key, method):
    functional, point = solve.harness(name, key)
    gradient = np.abs(functional.gradient(point)).max()
    print(f"{name} {key}: |g| {gradient:.1e}")
    assert gradient < GRADIENT


@points
@methods
def test_the_written_values_are_the_points(name, key, method):
    functional, point = solve.harness(name, key)
    want = written(name, key)
    for part, value in solve.record(functional, point).items():
        assert np.abs(np.subtract(value, want[part])).max() < 1e-10, part
    stem = common.DATA / f"{name}_{key}"
    densities = np.moveaxis(np.load(f"{stem}_d.npy"), -1, 0)
    assert np.abs(densities - point.densities).max() < 1e-12
    assert np.abs(np.load(f"{stem}_dbar.npy") - point.average).max() < 1e-12
    share = functional.weights @ want["field_energies"]
    error = abs(share - want["solvation"]) / abs(want["solvation"])
    print(f"{name} {key}: sum of the shares {error:.1e} from G")
    assert error < SHARES
    # -1/2 (v_I - vbar) . Q (v_I - vbar), Q negative; none at one state.
    assert min(want["penalties"]) > -1e-12


@points
@methods
def test_the_roots_are_the_fields_eigenvectors(name, key, method):
    """Orthogonal, of one spin, and the lowest roots of `H + Fbar`."""
    functional, point = solve.harness(name, key)
    count = len(point.ci)
    mc = functional.casscf(point.mo, functional.hcore + point.fock)
    _, vectors, _ = common.emit.spin_roots(mc, point.mo, count)
    overlaps = [[abs(np.vdot(a, b)) for b in point.ci] for a in vectors]
    assert np.abs(np.array(overlaps) - np.eye(count)).max() < 1e-8


@points
@methods
def test_the_point_does_not_depend_on_the_start(name, key, method):
    """From the vacuum CASSCF's orbitals, and from those turned by a seeded
    `kappa` of norm 0.05, `solve` finds the written energies."""
    functional, _ = solve.harness(name, key)
    vacuum = common.vacuum(name)
    mo = vacuum.state["mo"]
    kappa = common.random_kappa(vacuum.mc, mo, 0.05, np.random.default_rng(SEED))
    found = [
        solve.solve(functional, start)
        for start in (mo, common.rotated(vacuum.mc, mo, kappa))
    ]
    totals = np.array([p.energies + p.field_energies for p in found])
    between = np.abs(totals[0] - totals[1]).max()
    from_written = np.abs(totals - written(name, key)["totals"]).max()
    print(f"{name} {key}: {between:.1e} apart, {from_written:.1e} from the written")
    assert between < STARTS
    assert from_written < STARTS


@cases
@methods
def test_one_determinant_converges_to_the_solvated_rhf(name, key, method):
    path = common.reference.DATA / "scf" / f"{name}.json"
    want = json.loads(path.read_text())[f"{key}_water"]["energy"]
    functional = field.Functional.of(common.frontier_pair(name), method)
    start = common.start_orbitals(functional.case, functional.mol)
    point = solve.solve(functional, start)
    error = abs(point.energy - want)
    gradient = np.abs(functional.gradient(point)).max()
    print(f"{name} {key} CAS(2,1): {error:.1e} hartree, |g| {gradient:.1e}")
    assert error < RHF
    assert gradient < GRADIENT


@cases
def test_the_kernel_in_the_step_reaches_the_same_point(name):
    """From the vacuum CASSCF's point, in fewer steps."""
    functional, _ = solve.harness(name, "iefpcm")
    start = functional.at(*solve.vacuum_state(name))
    found = [solve.newton(functional, start, kernel) for kernel in (False, True)]
    (without, slow), (with_kernel, fast) = found
    print(f"{name}: {len(slow) - 1} steps, {len(fast) - 1} with the kernel")
    assert abs(without.energy - with_kernel.energy) < STARTS
    assert len(fast) < len(slow)


def test_the_turn_of_two_roots_is_solved_to_its_bar():
    """A source that is the turn alone, where one run of MINRES stops at 3e-10
    of it, and one with an orbital part a tenth its size (#6414)."""
    functional, point = solve.harness("skewed_sa3", "iefpcm")
    c, _, d = point.ci
    none = np.zeros_like(functional.hcore)
    turn = functional.pack(none, [d, 0 * c, -c]) / np.sqrt(2)
    hessian = solve.HessianVector(functional, point)
    kappa, ci = functional.split(field.random_direction(functional, point, SEED))
    rest = functional.pack(kappa, [0 * v for v in ci])
    for rhs in (turn, turn + 0.1 * rest):
        z = solve.linear_solve(hessian, hessian, rhs)
        left = np.linalg.norm(hessian(z) - rhs) / np.linalg.norm(rhs)
        print(f"{left:.1e}")
        assert left < 1.01 * solve.STEP_RTOL
