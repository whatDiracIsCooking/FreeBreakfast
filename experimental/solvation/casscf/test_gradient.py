"""`gradient.py`: each root's gradient against the difference of re-converged
energies, and what it takes to get there (#5903)."""

from __future__ import annotations

import functools
import json

import common
import gradient
import numpy as np
import pytest
import solve

# Hartree/bohr.
DIFFERENCE = 1e-6
ESTIMATE = 2e-7
TRANSLATION = 1e-8
# Bohr. At casscf_nac_reference's 5e-3 the three-point value is 2e-6 to 5e-6
# off (h^2 f'''/6), over ESTIMATE; here it is a hundred times nearer, and the
# energies' rounding over h is 1e-10.
STEP = 5e-4

methods = pytest.mark.parametrize("key,method", common.METHODS)
cases = pytest.mark.parametrize("name", list(common.CASES))


@functools.cache
def roots(name: str, key: str) -> list[gradient.RootGradient]:
    functional, point = solve.harness(name, key)
    return [gradient.root_gradient(functional, point, r) for r in range(len(point.ci))]


@functools.cache
def difference(name: str, key: str) -> np.ndarray:
    """`d(E_I + g_I)/dh` along `nac.direction`, the committed seeded unit
    displacement, every root's."""
    functional, point = solve.harness(name, key)
    along = common.nac.direction(functional.case)

    def totals(k: int) -> np.ndarray:
        _, moved = gradient.follow(functional, point, k * STEP * along)
        return moved.energies + moved.field_energies

    e = {k: totals(k) for k in (-2, -1, 1, 2)}
    five = (e[-2] - 8 * e[-1] + 8 * e[1] - e[2]) / (12 * STEP)
    three = (e[1] - e[-1]) / (2 * STEP)
    estimate = np.abs(five - three).max()
    print(f"{name} {key}: the difference's estimate {estimate:.1e}")
    assert estimate < ESTIMATE
    return five


@cases
@methods
def test_the_gradient_is_the_energys_difference(name, key, method):
    functional, _ = solve.harness(name, key)
    along = common.nac.direction(functional.case)
    want = difference(name, key)
    for root, got in enumerate(roots(name, key)):
        error = abs(np.vdot(got.total, along) - want[root])
        overlap = abs(np.vdot(got.multipliers.overlap, along))
        print(f"{name} {key} root {root}: {want[root]:.8f}, {error:.1e}")
        assert error < DIFFERENCE
        if len(want) > 1:
            print(f"  the overlap's term {overlap:.1e}")
            assert overlap > DIFFERENCE


@methods
def test_the_solvents_response_terms_are_needed(key, method):
    """Formaldehyde's difference, missed without `K` in the Z-vector's
    operator and without the CI rows of `K(D_I - Dbar)`."""
    functional, point = solve.harness("formaldehyde", key)
    along = common.nac.direction(functional.case)
    want = difference("formaldehyde", key)
    for root in range(len(point.ci)):
        for left_out in ("kernel", "ci_source"):
            got = gradient.root_gradient(functional, point, root, **{left_out: False})
            miss = abs(np.vdot(got.total, along) - want[root])
            print(f"{key} root {root} without {left_out}: {miss:.1e}")
            assert miss > DIFFERENCE


@cases
@methods
def test_translation(name, key, method):
    for root, got in enumerate(roots(name, key)):
        shift = np.abs(got.total.sum(axis=0)).max()
        print(f"{name} {key} root {root}: {shift:.1e}")
        assert shift < TRANSLATION


@cases
@methods
def test_the_written_values_are_these(name, key, method):
    path = common.DATA / "gradient" / f"{name}_{key}.json"
    want = json.loads(path.read_text())["roots"]
    for root, got in zip(want, roots(name, key), strict=True):
        assert np.abs(got.total - root["gradient"]).max() < 1e-9
        values = np.array([got.explicit, *got.multipliers.explicit])
        assert np.abs(values - root["explicit"]).max() < 1e-9
