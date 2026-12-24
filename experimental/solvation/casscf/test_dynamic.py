"""`dynamic.py`: the written points are stationary at the weights of their own
energies and minima, and what both solvers find from either start (#6402)."""

from __future__ import annotations

import json

import common
import dynamic
import field
import numpy as np
import pytest
import solve
import source

# Hartree.
GRADIENT = 1e-8
GAPS = 1e-10
AGREEMENT = 1e-9
VACUUM = 1e-8
WEIGHTS = 1e-10
# Relative, a five-point difference along a seeded direction and its step.
DIFFERENCE = 1e-7
STEP = 1e-4
SEED = 6402

methods = pytest.mark.parametrize("key,method", common.METHODS)
betas = pytest.mark.parametrize("beta", dynamic.BETAS)


@betas
@methods
def test_the_written_points_are_stationary_minima(key, method, beta):
    state = dynamic.harness(key, beta)
    gradient = np.abs(state.functional.gradient(state.point)).max()
    miss = np.abs(state.weights - state.wanted).max()
    least = dynamic.curvature(state)
    print(f"{key} {beta}: |g| {gradient:.1e}, w {miss:.1e}, curvature {least:.1e}")
    assert gradient < GRADIENT
    assert miss < WEIGHTS
    assert least > 1e-2


@betas
@methods
def test_the_gaps_are_the_fields_eigenvalue_gaps(key, method, beta):
    """And the roots the lowest of `H + Fbar`, orthogonal, in order."""
    state = dynamic.harness(key, beta)
    functional, point = state.functional, state.point
    mc = functional.casscf(point.mo, functional.hcore + point.fock)
    values, vectors, _ = common.emit.spin_roots(mc, point.mo, len(point.ci))
    apart = np.abs(np.diff(values) - np.diff(state.totals)).max()
    print(f"{key} {beta}: gaps {apart:.1e}")
    assert apart < GAPS
    overlaps = [[abs(np.vdot(a, b)) for b in point.ci] for a in vectors]
    assert np.abs(np.array(overlaps) - np.eye(len(values))).max() < 1e-8


@betas
@methods
def test_the_written_values_are_the_points(key, method, beta):
    state = dynamic.harness(key, beta)
    stem = common.DATA / f"dynamic_{dynamic.CASE}_beta{beta:g}_{key}"
    want = json.loads(stem.with_suffix(".json").read_text())
    assert want["beta"] == beta
    for part, value in solve.record(state.functional, state.point).items():
        assert np.abs(np.subtract(value, want[part])).max() < 1e-10, part
    densities = np.moveaxis(np.load(f"{stem}_d.npy"), -1, 0)
    assert np.abs(densities - state.point.densities).max() < 1e-12
    assert np.abs(np.load(f"{stem}_dbar.npy") - state.point.average).max() < 1e-12


def five_point(at_step, h: float) -> np.ndarray:
    """The derivative at zero of `at_step(h)`."""
    v = {k: at_step(k * h) for k in (-2, -1, 1, 2)}
    return (v[-2] - 8 * v[-1] + 8 * v[1] - v[2]) / (12 * h)


@pytest.mark.parametrize("start", ["the vacuum's point", "equal weights' point"])
@betas
@methods
def test_the_coupled_newton_finds_the_point(key, method, beta, start):
    functional = dynamic.functional_of(common.case(dynamic.CASE), method)
    mo, ci = dynamic.starts(dynamic.CASE, key)[start]
    state, steps = dynamic.solve(functional, beta, mo, ci)
    error = np.abs(state.totals - dynamic.harness(key, beta).totals).max()
    print(f"{key} {beta} from {start}: {steps} steps, {error:.1e}")
    assert error < AGREEMENT


@betas
def test_resetting_the_weights_finds_the_point(beta):
    """IEF-PCM from one start; the script holds both methods and starts to
    the same bar."""
    functional = dynamic.functional_of(common.case(dynamic.CASE), "IEF-PCM")
    mo, ci = dynamic.starts(dynamic.CASE, "iefpcm")["equal weights' point"]
    state, counts = dynamic.reset_weights(functional, beta, mo, ci)
    error = np.abs(state.totals - dynamic.harness("iefpcm", beta).totals).max()
    print(f"{beta}: {len(counts)} settings of the weights, {counts}, {error:.1e}")
    assert error < AGREEMENT


def test_without_the_descent_newton_reaches_a_saddle():
    functional = dynamic.functional_of(common.case(dynamic.CASE), "IEF-PCM")
    mo, ci = dynamic.starts(dynamic.CASE, "iefpcm")["equal weights' point"]
    state, norms = dynamic.newton(dynamic.at(functional, 3.0, mo, ci))
    above = state.totals - dynamic.harness("iefpcm", 3.0).totals
    least = dynamic.curvature(state)
    print(f"{len(norms) - 1} steps, {above} above, curvature {least:.1e}")
    assert norms[-1] < GRADIENT
    assert above[0] > 1e-2
    assert least < -1e-3


@methods
def test_no_beta_is_the_equal_weights_point(key, method):
    functional = dynamic.functional_of(common.case(dynamic.CASE), method)
    state, steps = dynamic.solve(functional, 0.0, *solve.vacuum_state(dynamic.CASE))
    _, equal = solve.harness(dynamic.CASE, key)
    error = np.abs(state.totals - dynamic.totals(equal)).max()
    print(f"{key}: {steps} steps, {error:.1e}")
    assert error < AGREEMENT
    assert np.abs(state.weights - 1 / 3).max() < 1e-15


@betas
@methods
def test_no_solvent_is_the_vacuums_dynamic_point(key, method, beta):
    """`tools/emit/dw_qd_nevpt2_derivative_reference.py`'s CASSCF."""
    path = common.ROOT / "mcscf/gpu/tests/data/dw_qd_nevpt2/dw_qd_nevpt2.json"
    cases = json.loads(path.read_text())["cases"]
    (want,) = [c for c in cases if c["beta"] == beta]
    functional = dynamic.functional_of(common.case(dynamic.CASE), method, 1.0)
    state, _ = dynamic.solve(functional, beta, *solve.vacuum_state(dynamic.CASE))
    error = np.abs(state.totals - want["casscf_energies"]).max()
    off = np.abs(state.weights - want["weights"]).max()
    print(f"{key} {beta}: {error:.1e} hartree, weights {off:.1e}")
    assert error < VACUUM
    assert off < VACUUM


def test_the_weights_derivative():
    """Three unequal gaps, the lowest root not the first; five-point."""
    energies, beta = np.array([-0.93, -1.1, -1.07]), 10.0
    j = dynamic.weights_derivative(beta, energies)
    for s, unit in enumerate(np.eye(3)):
        want = five_point(
            lambda h, e=unit: dynamic.weights(beta, energies + h * e), 1e-4
        )
        assert np.abs(j[:, s] - want).max() < 1e-10 * np.abs(j).max()
    assert np.abs(j.sum(axis=0)).max() < 1e-13
    assert np.abs(j.sum(axis=1)).max() < 1e-13


@betas
@methods
def test_the_coupled_hessian_is_the_gradients_difference(key, method, beta):
    """And `dw` the weights', along points whose weights are their own."""
    state = dynamic.harness(key, beta)
    functional, point = state.functional, state.point
    x = field.random_direction(functional, point, SEED)

    def along(h):
        moved = functional.move(point, h * x)
        there = dynamic.at(functional, beta, moved.mo, moved.ci)
        gradient = there.functional.gradient_from(point, h * x)
        return np.concatenate([gradient, there.weights])

    want, want_w = np.split(five_point(along, STEP), [functional.size])
    hessian = dynamic.CoupledHessian(state)
    error = np.linalg.norm(hessian(x) - want) / np.linalg.norm(want)
    held = np.linalg.norm(hessian.hessian(x) - want) / np.linalg.norm(want)
    error_w = np.abs(hessian.weight_changes(x) - want_w).max() / np.abs(want_w).max()
    print(f"{key} {beta}: {error:.1e}, {held:.1e} held, dw {error_w:.1e}")
    assert error < DIFFERENCE
    assert error_w < DIFFERENCE
    assert held > 100 * DIFFERENCE


def test_the_rows_are_the_energies_derivative():
    """Root by root less the first's, `source.root_source`'s."""
    state = dynamic.harness("iefpcm", 3.0)
    functional, point = state.functional, state.point
    rows = dynamic.weight_rows(functional, point)
    want = np.array([source.root_source(functional, point, r) for r in range(3)])
    assert np.abs((rows - rows[0]) - (want - want[0])).max() < 1e-11


@betas
def test_follow_is_the_displaced_point(beta):
    """What `solve` finds there from the equal weights' orbitals, the roots
    in the order and of the signs they are given in."""
    state = dynamic.harness("iefpcm", beta)
    shift = 5e-3 * common.nac.direction(state.functional.case)
    there = dynamic.follow(state, shift)
    _, equal = solve.harness(dynamic.CASE, "iefpcm")
    mo = dynamic.orthonormalized(there.functional, equal.mo)
    fresh, _ = dynamic.solve(there.functional, beta, mo, equal.ci)
    error = np.abs(there.totals - fresh.totals).max()
    functional = dynamic.reweighted(state.functional, state.weights[::-1])
    point = functional.at(state.point.mo, [-c for c in state.point.ci[::-1]])
    reversed_ = dynamic.follow(dynamic.State(functional, point, beta), shift)
    order = np.abs(reversed_.totals[::-1] - there.totals).max()
    print(f"{beta}: {error:.1e}, reversed {order:.1e}")
    assert error < AGREEMENT
    assert order < AGREEMENT
    assert all(
        np.vdot(a, b) < -0.99
        for a, b in zip(reversed_.point.ci[::-1], there.point.ci, strict=True)
    )
