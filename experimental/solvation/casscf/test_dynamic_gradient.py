"""`dynamic_gradient.py`: each root's gradient under dynamic weights against
the difference of the re-converged energies, and its two solves (#6408)."""

from __future__ import annotations

import functools

import common
import dynamic
import dynamic_gradient
import field
import gradient
import numpy as np
import pytest
import solve

# Hartree/bohr.
BAR = 1e-6
AGREEMENT = 1e-9
# Relative.
ADJOINT = 1e-10
# Bohr, five-point.
STEP = 5e-4
ESTIMATE = 1e-6
SEED = 6408

methods = pytest.mark.parametrize("key,method", common.METHODS)
betas = pytest.mark.parametrize("beta", dynamic.BETAS)
ROOTS = range(3)


@functools.cache
def response(key: str, beta: float) -> dynamic_gradient.Response:
    return dynamic_gradient.Response(dynamic.harness(key, beta))


@functools.cache
def root(key: str, beta: float, index: int) -> dynamic_gradient.RootGradient:
    return dynamic_gradient.root_gradient(response(key, beta), index)


@functools.cache
def difference(key: str, beta: float) -> np.ndarray:
    """`d(E_I + g_I)/dh` along `nac.direction` of the re-converged states."""
    state = dynamic.harness(key, beta)
    along = common.nac.direction(state.functional.case)
    e = {k: dynamic.follow(state, k * STEP * along).totals for k in (-2, -1, 1, 2)}
    five = (e[-2] - 8 * e[-1] + 8 * e[1] - e[2]) / (12 * STEP)
    estimate = np.abs(five - (e[1] - e[-1]) / (2 * STEP)).max()
    print(f"{key} {beta}: the difference's estimate {estimate:.1e}")
    assert estimate < ESTIMATE
    return five


@betas
@methods
def test_the_gradient_is_the_energys_difference(key, method, beta):
    along = common.nac.direction(common.case(dynamic.CASE))
    want = difference(key, beta)
    for index in ROOTS:
        got = root(key, beta, index)
        error = abs(np.vdot(got.total, along) - want[index])
        share = np.vdot(got.weights, along)
        print(f"{key} {beta} root {index}: {want[index]:.8f}, {error:.1e}")
        print(f"  sum u_r dE_r/dR {share:.1e}, atoms' sum", end=" ")
        translation = np.abs(got.total.sum(axis=0)).max()
        print(f"{translation:.1e}")
        assert error < BAR
        assert translation < 1e-10


@betas
@methods
def test_the_two_solves_agree(key, method, beta):
    for index in ROOTS:
        found = dynamic_gradient.root_gradient(response(key, beta), index, "eliminated")
        error = np.abs(found.total - root(key, beta, index).total).max()
        print(f"{key} {beta} root {index}: {error:.1e}")
        assert error < AGREEMENT


@betas
def test_the_weights_motion_of_the_field_is_needed(beta):
    """Without `K(sum_r dw_r D_r)`, in `b z`, `M` and `p`."""
    along = common.nac.direction(common.case(dynamic.CASE))
    without = dynamic_gradient.Response(dynamic.harness("iefpcm", beta), moves=False)
    for index in ROOTS:
        got = dynamic_gradient.root_gradient(without, index).total
        miss = abs(np.vdot(got, along) - difference("iefpcm", beta)[index])
        moved = np.abs(got - root("iefpcm", beta, index).total).max()
        print(f"{beta} root {index}: {miss:.1e}, the largest element {moved:.1e}")
        assert miss > 10 * BAR


@betas
@methods
def test_the_adjoint_is_the_tangents_transpose(key, method, beta):
    """The weights' block, `dx -> dw`, and the whole operator with it."""
    state, adjoint = dynamic.harness(key, beta), response(key, beta)
    functional, point = state.functional, state.point
    x, y = (field.random_direction(functional, point, SEED + k) for k in (0, 1))
    q = np.random.default_rng(SEED).standard_normal(len(ROOTS))
    tangent = dynamic.CoupledHessian(state)

    def relative(a, b):
        return abs(np.vdot(*a) - np.vdot(*b)) / abs(np.vdot(*a))

    block = relative(
        (q, tangent.weight_changes(x)), (adjoint.adjoint(q) @ adjoint.rows, x)
    )
    u = adjoint.adjoint(adjoint.rows @ y)
    whole = relative((y, tangent(x)), (tangent.hessian(y) + u @ adjoint.rows, x))
    print(f"{key} {beta}: dw {block:.1e}, the operator {whole:.1e}")
    assert block < ADJOINT
    assert whole < ADJOINT


@pytest.mark.parametrize("how", ["bordered", "eliminated"])
def test_no_beta_is_the_fixed_weights_gradient(how):
    functional, point = solve.harness(dynamic.CASE, "iefpcm")
    at = dynamic_gradient.Response(dynamic.State(functional, point, 0.0))
    for index in ROOTS:
        got = dynamic_gradient.root_gradient(at, index, how)
        want = gradient.root_gradient(functional, point, index).total
        error = np.abs(got.total - want).max()
        print(f"{how} root {index}: {error:.1e}")
        assert error < AGREEMENT
        assert np.abs(got.weights).max() < 1e-14
