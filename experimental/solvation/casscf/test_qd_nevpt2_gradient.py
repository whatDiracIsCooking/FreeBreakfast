"""`qd_nevpt2_gradient.py`: each QD state's gradient against the difference of
re-converged energies, and one root's against `nevpt2_gradient` (#6415)."""

from __future__ import annotations

import functools

import nevpt2
import nevpt2_gradient
import nevpt2_response as response
import numpy as np
import pytest
import qd_nevpt2 as qd
import qd_nevpt2_gradient as qd_gradient
import solve

# Hartree/bohr.
DIFFERENCE = 1e-6
BITE = 10 * DIFFERENCE
TRANSLATION = 1e-6
SAME = 1e-8
SEED = 6415
# Bohr, `test_nevpt2_gradient`'s.
STEP = 3e-5

NAME, KEY = "skewed_sa3", "iefpcm"
contractions = pytest.mark.parametrize("contraction", nevpt2.CONTRACTIONS)


@functools.cache
def directions() -> np.ndarray:
    """Two seeded unit displacements, 2 x atoms x 3, orthogonal to every
    translation and rotation."""
    functional, _ = solve.harness(NAME, KEY)
    at = np.array([r for _, r in functional.case["atoms"]])
    axes = np.eye(3)
    rigid = [np.tile(e, (len(at), 1)) for e in axes] + [np.cross(e, at) for e in axes]
    basis, _ = np.linalg.qr(np.reshape(rigid, (6, -1)).T)
    drawn = np.random.default_rng(SEED).standard_normal((2, at.size))
    drawn -= drawn @ basis @ basis.T
    drawn /= np.linalg.norm(drawn, axis=1, keepdims=True)
    return drawn.reshape(2, *at.shape)


@functools.cache
def displaced() -> dict:
    """`qd.effective` at the re-converged points, by direction, `h / STEP` and
    contraction."""
    functional, point = solve.harness(NAME, KEY)
    out = {}
    for d, along in enumerate(directions()):
        for k in (-2, -1, 1, 2):
            there, moved = nevpt2_gradient.follow(functional, point, k * STEP * along)
            for how, way in response.WAYS.items():
                out[d, k, how] = qd.effective(there, moved, *way)
    return out


def difference(contraction: str, value) -> np.ndarray:
    """The five-point difference along both directions of `value` of an
    `Effective`."""
    return np.array(
        [
            nevpt2.five_point(
                lambda h, d=d: value(displaced()[d, round(h / STEP), contraction]),
                STEP,
            )
            for d in range(2)
        ]
    )


@functools.cache
def derivatives() -> dict:
    return qd_gradient.h2_derivatives(*solve.harness(NAME, KEY))


@functools.cache
def here(contraction: str) -> qd.Effective:
    return qd.effective(*solve.harness(NAME, KEY), *response.WAYS[contraction])


@functools.cache
def of_state(contraction: str, state: int) -> np.ndarray:
    return gradient(contraction, here(contraction).mixing(state)).total


def gradient(contraction: str, rho: np.ndarray, **options) -> nevpt2_gradient.Gradient:
    return qd_gradient.assemble(
        *solve.harness(NAME, KEY),
        rho,
        qd.read(NAME, KEY, contraction),
        derivatives()[contraction],
        **options,
    )


@contractions
def test_the_gradients_are_the_energies_differences(contraction):
    """The states matched by overlap, and not without `K(D2)`."""
    vectors = here(contraction).vectors

    def matched(there: qd.Effective) -> np.ndarray:
        order = np.abs(vectors.T @ there.vectors).argmax(axis=1)
        assert sorted(order) == [0, 1, 2]
        return there.energies[order]

    want = difference(contraction, matched)
    for state in range(3):
        got = np.tensordot(directions(), of_state(contraction, state), 2)
        error = np.abs(got - want[:, state]).max()
        print(f"{contraction} state {state}: {want[:, state]}, {error:.1e}")
        assert error < DIFFERENCE
    without = gradient(contraction, here(contraction).mixing(0), kernel=False).total
    miss = np.abs(np.tensordot(directions(), without, 2) - want[:, 0]).max()
    print(f"{contraction} state 0 without K(D2): {miss:.1e}")
    assert miss > BITE


@contractions
def test_a_mix_of_trace_zero_is_its_elements_difference(contraction):
    """`tr rho H_eff` at the held `rho` of two states, what a coupling's
    numerator is."""
    rho = here(contraction).mixing(0, 2)
    want = difference(contraction, lambda there: np.vdot(rho, there.matrix))
    got = np.tensordot(directions(), gradient(contraction, rho).total, 2)
    error = np.abs(got - want).max()
    print(f"{contraction}: {want}, {error:.1e}")
    assert error < DIFFERENCE


def test_the_pairs_are_a_choice_of_split():
    """`rho_IJ <I|H + Fbar|J>` left out of every term, the gradient stays."""
    rho = here("pc").mixing(0)
    full, without = (gradient("pc", rho, pairs=pairs) for pairs in (True, False))
    moved = np.abs(full.total - without.total).max()
    state = np.abs(full.state - without.state).max()
    print(f"{moved:.1e}; the reference state's vacuum term {state:.1e}")
    assert moved < SAME
    assert state > BITE


@contractions
def test_translation(contraction):
    for state in range(3):
        shift = np.abs(of_state(contraction, state).sum(axis=0)).max()
        print(f"{contraction} state {state}: {shift:.1e}")
        assert shift < TRANSLATION


def test_one_root_is_nevpt2s_gradient():
    """Water's: PC from this module's and `qd`'s own differences of a 1 x 1
    `H2`, SC from `nevpt2_response`'s written ones."""
    functional, point = solve.harness("water", KEY)
    want = nevpt2_gradient.root_gradients("water", KEY)
    own = qd_gradient.h2_derivatives(functional, point)
    written = response.read("water", KEY, 0, "sc")
    seconds = {
        "sc": qd.Derivatives(
            written.density[..., None, None], written.gradient[..., None, None]
        ),
        "pc": qd.derivatives(functional, point, "pc"),
    }
    for contraction, second in seconds.items():
        got = qd_gradient.assemble(
            functional, point, np.eye(1), second, own[contraction]
        )
        error = np.abs(got.total - want[0, contraction].total).max()
        print(f"{contraction}: {error:.1e}")
        assert error < SAME
