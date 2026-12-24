"""`nevpt2_gradient.py`: each root's gradient against the difference of
re-converged energies, and what it takes to get there (#6413)."""

from __future__ import annotations

import functools

import gradient
import nevpt2
import nevpt2_gradient
import nevpt2_response as response
import numpy as np
import pytest
import solve

# Hartree/bohr.
DIFFERENCE = 1e-6
BITE = 10 * DIFFERENCE
TRANSLATION = 1e-6
# The differenced part made again at another step.
STEPS_AGREE = 1e-7
SEED = 6413
# Bohr. SC's canonical orbitals turn over a larger one (water is 1.2e-5 off at
# 3e-4, 3.4e-7 at 1e-4); E_I + g_I's rounding over a smaller one is 1e-8.
STEP = 3e-5

cases = pytest.mark.parametrize("name,key", nevpt2_gradient.CASES)

roots = functools.cache(nevpt2_gradient.root_gradients)


@functools.cache
def directions(name: str, key: str) -> np.ndarray:
    """Two seeded unit displacements, 2 x atoms x 3, orthogonal to every
    translation and rotation."""
    functional, _ = solve.harness(name, key)
    at = np.array([r for _, r in functional.case["atoms"]])
    axes = np.eye(3)
    rigid = [np.tile(e, (len(at), 1)) for e in axes] + [np.cross(e, at) for e in axes]
    basis, _ = np.linalg.qr(np.reshape(rigid, (6, -1)).T)
    drawn = np.random.default_rng(SEED).standard_normal((2, at.size))
    drawn -= drawn @ basis @ basis.T
    drawn /= np.linalg.norm(drawn, axis=1, keepdims=True)
    return drawn.reshape(2, *at.shape)


@functools.cache
def differences(name: str, key: str) -> dict:
    """`dW_I/dh` along each of `directions`, by root and contraction."""
    functional, point = solve.harness(name, key)
    keys = [(r, how) for r in range(len(point.ci)) for how in response.WAYS]

    def slopes(along):
        def energies(h):
            there, moved = nevpt2_gradient.follow(functional, point, h * along)
            return np.array(
                [nevpt2.total(there, moved, r, *response.WAYS[k]) for r, k in keys]
            )

        return nevpt2.five_point(energies, STEP)

    values = np.array([slopes(along) for along in directions(name, key)])
    return {k: values[:, i] for i, k in enumerate(keys)}


@cases
def test_the_gradient_is_the_energys_difference(name, key):
    along = directions(name, key)
    for (root, how), got in roots(name, key).items():
        want = differences(name, key)[root, how]
        error = np.abs(np.tensordot(along, got.total, 2) - want).max()
        print(f"{name} {key} root {root} {how}: {want}, {error:.1e}")
        assert error < DIFFERENCE


# skewed_sa3's, a minute more, are in the README.
@pytest.mark.parametrize("name,key", nevpt2_gradient.CASES[:2])
def test_each_term_of_the_correlation_density_is_needed(name, key):
    """`D2` in the source, in the explicit derivative and in the overlap's
    term: without any one the difference is missed, by ten times the bar but
    on water's PC, whose source is 8.3e-6 and overlap's term 2.4e-6."""
    along = directions(name, key)
    for (root, how), got in roots(name, key).items():
        want = differences(name, key)[root, how]
        bar = DIFFERENCE if (name, how) == ("water", "pc") else BITE
        without = {
            "source": roots(name, key, kernel=False)[root, how].total,
            "explicit": got.total - got.explicit_second,
            "overlap": got.total - got.overlap_second,
        }
        for left_out, total in without.items():
            miss = np.abs(np.tensordot(along, total, 2) - want).max()
            print(f"{name} {key} root {root} {how} without {left_out}: {miss:.1e}")
            assert miss > bar


@cases
def test_translation(name, key):
    for (root, how), got in roots(name, key).items():
        shift = np.abs(got.total.sum(axis=0)).max()
        print(f"{name} {key} root {root} {how}: {shift:.1e}")
        assert shift < TRANSLATION


def test_e2s_derivative_does_not_turn_on_its_step():
    functional, point = solve.harness("water", "iefpcm")
    values = [
        nevpt2_gradient.e2_derivatives(functional, point, h) for h in (1e-5, 3e-5)
    ]
    for key in values[0]:
        error = np.abs(values[0][key] - values[1][key]).max()
        print(key, f"{error:.1e}")
        assert error < STEPS_AGREE


def test_without_the_correlation_it_is_the_casscfs():
    """`gradient.root_gradient`'s, whose multipliers are of the same source."""
    functional, point = solve.harness("formaldehyde", "iefpcm")
    none = response.Correlation(0 * point.average, np.zeros(functional.size))
    reference = nevpt2_gradient.Reference.of(functional, point, 1)
    got = nevpt2_gradient.assemble(functional, point, reference, none, np.zeros((4, 3)))
    want = gradient.root_gradient(functional, point, 1)
    error = np.abs(got.total - want.total).max()
    print(f"{error:.1e}")
    assert error < 1e-10
