"""`hessian_vector.py`: the product against the gradient's central
difference, its symmetry, and what the solvent's kernel adds (#5901)."""

from __future__ import annotations

import common
import field
import numpy as np
import pytest
from hessian_vector import HessianVector, density_changes
from test_field import SEED, at_random, richardson

SYMMETRY = 1e-10
DIFFERENCE = 1e-6
# What the product without its kernel must miss by.
BITE = 1e-5

methods = pytest.mark.parametrize("key,method", common.METHODS)
cases = pytest.mark.parametrize("name", list(common.CASES))


def relative(got: np.ndarray, want: np.ndarray) -> float:
    return np.linalg.norm(got - want) / np.linalg.norm(want)


@cases
@methods
def test_the_product_is_symmetric(name, key, method):
    functional, point, a = at_random(name, method)
    b = field.random_direction(functional, point, SEED + 2)
    hessian = HessianVector(functional, point)
    for part, product in [
        ("whole", hessian),
        ("vacuum", hessian.vacuum),
        ("solvent", hessian.solvent),
    ]:
        left, right = a @ product(b), b @ product(a)
        error = abs(left - right) / abs(left)
        print(f"{name} {key} {part}: {left:.6f}, {error:.1e}")
        assert error < SYMMETRY


@cases
@methods
def test_the_product_is_the_gradients_difference(name, key, method):
    """The whole vector `H b`; and the fixed-`Fbar` product misses it."""
    functional, point, b = at_random(name, method)
    want = richardson(lambda h: functional.gradient_from(point, h * b))
    hessian = HessianVector(functional, point)
    error = relative(hessian(b), want)
    miss = relative(hessian.vacuum(b), want)
    print(f"{name} {key}: {error:.1e}; without the kernel {miss:.1e}")
    assert error < DIFFERENCE
    assert miss > BITE


@cases
def test_the_density_changes_are_the_differences(name):
    functional, point, b = at_random(name, "IEF-PCM")
    want = richardson(lambda h: functional.move(point, h * b).densities)
    assert relative(density_changes(functional, point, b), want) < DIFFERENCE


@methods
def test_the_kernel_alone_couples_two_roots(key, method):
    """`dc_1` alone against root 2's row, and back."""
    functional, point, x = at_random("formaldehyde", method)
    hessian = HessianVector(functional, point)
    kappa, ci = functional.split(x)
    for moved, other in [(0, 1), (1, 0)]:
        alone = functional.pack(0 * kappa, [c * (r == moved) for r, c in enumerate(ci)])
        rows = [
            np.abs(functional.split(product(alone))[1][other]).max()
            for product in (hessian.vacuum, hessian)
        ]
        print(f"{key} {moved}->{other}: vacuum {rows[0]:.1e}, whole {rows[1]:.1e}")
        assert rows[0] < 1e-12
        assert rows[1] > 1e-6
