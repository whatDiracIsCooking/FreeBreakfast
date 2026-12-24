"""`dw_qd_nevpt2.py`: each QD state's gradient under dynamic weights against
the difference of re-converged energies, and the energies' derivative by the
weights (#6417)."""

from __future__ import annotations

import functools
import itertools

import common
import dw_qd_nevpt2 as dw
import dynamic
import nevpt2
import nevpt2_response as correlated
import numpy as np
import pytest
import qd_nevpt2 as qd
import qd_nevpt2_gradient as qd_gradient
import solve
import source
from dynamic_gradient import Response
from pyscf import lib

# Hartree/bohr.
DIFFERENCE = 1e-6
BITE = 10 * DIFFERENCE
SAME = 1e-8
TRANSLATION = 1e-6
# Relative.
WEIGHTS = 1e-7
SEED = 6417
# Bohr, `test_qd_nevpt2_gradient`'s; and the gradient's norm at which the
# displaced points stop, hartree.
STEP = 3e-5
CONVERGED = 1e-12
# Of a weight. At beta = 10 the third is 1.3e-4 and 1e-3 leaves `H2`'s fifth
# derivative, 1e-9 hartree; at 1e-4 the rounding of a hundred hartree shows.
WEIGHT_STEP = 4e-4

betas = pytest.mark.parametrize("beta", dynamic.BETAS)
contractions = pytest.mark.parametrize("contraction", nevpt2.CONTRACTIONS)


@functools.cache
def along() -> np.ndarray:
    """A seeded unit displacement, atoms x 3, orthogonal to every translation
    and rotation."""
    at = np.array([r for _, r in common.case(dynamic.CASE)["atoms"]])
    axes = np.eye(3)
    rigid = [np.tile(e, (len(at), 1)) for e in axes] + [np.cross(e, at) for e in axes]
    basis, _ = np.linalg.qr(np.reshape(rigid, (6, -1)).T)
    drawn = np.random.default_rng(SEED).standard_normal(at.size)
    drawn -= basis @ (basis.T @ drawn)
    return (drawn / np.linalg.norm(drawn)).reshape(at.shape)


@functools.cache
def at(beta: float) -> dynamic.State:
    """`dynamic`'s point; the equal weights' at `beta` = 0."""
    if beta:
        return dynamic.harness(dw.KEY, beta)
    _, written = solve.harness(dynamic.CASE, dw.KEY)
    case, method = common.case(dynamic.CASE), dict(common.METHODS)[dw.KEY]
    functional = dynamic.functional_of(case, method)
    return dynamic.State(functional, functional.at(written.mo, written.ci), beta)


@functools.cache
def here(beta: float, contraction: str) -> qd.Effective:
    state = at(beta)
    way = correlated.WAYS[contraction]
    return qd.effective(state.functional, state.point, *way)


@functools.cache
def displaced(beta: float) -> dict:
    """The re-converged states along `along`, by `h / STEP`."""
    state = at(beta)
    with lib.temporary_env(dynamic, GRADIENT=CONVERGED):
        return {k: dynamic.follow(state, k * STEP * along()) for k in (-2, -1, 1, 2)}


def matched(there: qd.Effective, vectors: np.ndarray) -> np.ndarray:
    """`there`'s energies in the order of `vectors`' states."""
    order = np.abs(vectors.T @ there.vectors).argmax(axis=1)
    assert sorted(order) == [0, 1, 2]
    return there.energies[order]


@functools.cache
def difference(beta: float, contraction: str) -> np.ndarray:
    """`dW_P/dh` of every state."""

    def energies(h):
        there = displaced(beta)[round(h / STEP)]
        way = correlated.WAYS[contraction]
        found = qd.effective(there.functional, there.point, *way)
        return matched(found, here(beta, contraction).vectors)

    return nevpt2.five_point(energies, STEP)


@functools.cache
def response(beta: float, moves: bool = True) -> Response:
    return Response(at(beta), moves)


@functools.cache
def derivatives(beta: float) -> dict:
    state = at(beta)
    return qd_gradient.h2_derivatives(state.functional, state.point)


def gradient(beta: float, contraction: str, state: int, moves: bool = True):
    return dw.gradient(
        response(beta, moves),
        contraction,
        here(beta, contraction).mixing(state),
        dw.read(beta, contraction),
        derivatives(beta)[contraction],
    )


@betas
@contractions
def test_the_gradients_are_the_energies_differences(contraction, beta):
    """And not without the field's motion with the weights, of the states the
    largest miss."""
    want = difference(beta, contraction)
    misses = []
    for state in range(3):
        got = gradient(beta, contraction, state)
        error = abs(np.vdot(along(), got.total) - want[state])
        shift = np.abs(got.total.sum(axis=0)).max()
        without = gradient(beta, contraction, state, moves=False).total
        misses.append(abs(np.vdot(along(), without) - want[state]))
        moved = np.abs(without - got.total).max()
        print(f"{contraction} {beta} state {state}: {want[state]:.8f}, {error:.1e}")
        print(f"  u {got.u}, translation {shift:.1e}")
        print(f"  without the field's share {misses[-1]:.1e} ({moved:.1e})")
        assert error < DIFFERENCE
        assert shift < TRANSLATION
    assert max(misses) > BITE


@betas
@contractions
def test_the_energies_derivatives_by_the_weights(contraction, beta):
    """At fixed orbitals, CI and `rho`, `Fbar` and the canonicalizing Fock
    matrix both moving; along `e_r - 1/n`, a common part being in no gradient.
    `rho_IJ <I|H + Fbar|J>`, zero at the point, moves with `Fbar`."""
    state = at(beta)
    n = len(state.weights)
    units = np.eye(n) - 1 / n

    def matrix(t, unit):
        there = dynamic.reweighted(state.functional, state.weights + t * unit)
        point = there.at(state.point.mo, state.point.ci)
        found = qd.effective(there, point, *correlated.WAYS[contraction]).matrix
        for i, j in itertools.combinations(range(n), 2):
            element = source.pair_element(there, point, i, j)
            found[[i, j], [j, i]] += element
        return found

    want = np.array(
        [
            nevpt2.five_point(lambda t, unit=unit: matrix(t, unit), WEIGHT_STEP)
            for unit in units
        ]
    )
    second = dw.read(beta, contraction)
    for index in range(n):
        rho = here(beta, contraction).mixing(index)
        value = np.tensordot(want, rho, 2)
        roots, pairs = qd_gradient.mixture(state.functional, state.point, rho)
        reader = roots.delta + pairs.delta + second.of(rho).density
        got = units @ dw.by_weights(response(beta), contraction, rho, reader)
        fock = dw.fock_share(state, contraction, rho)
        error = np.abs(got - value).max() / np.abs(value).max()
        print(f"{contraction} {beta} state {index}: {value}, {error:.1e}")
        print(f"  the canonicalizing Fock matrix's {fock}")
        assert error < WEIGHTS


@contractions
def test_no_beta_is_the_fixed_weights_gradient(contraction):
    """At the equal weights' point, over `qd_nevpt2`'s written differences."""
    functional, point = at(0.0).functional, at(0.0).point
    second = qd.read(dynamic.CASE, dw.KEY, contraction)
    derivative = derivatives(0.0)[contraction]
    for state in range(3):
        rho = here(0.0, contraction).mixing(state)
        want = qd_gradient.assemble(functional, point, rho, second, derivative).total
        got = dw.gradient(response(0.0), contraction, rho, second, derivative).total
        error = np.abs(got - want).max()
        print(f"{contraction} state {state}: {error:.1e}")
        assert error < SAME
