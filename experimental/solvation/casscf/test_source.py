"""`source.py`: each root's derivative, and the pair's, against central
differences, and the terms that make them (#5902)."""

from __future__ import annotations

import common
import numpy as np
import pytest
import source
from test_field import at_random, richardson

DIFFERENCE = 1e-7
# What a source without its CI rows from the kernel must miss by.
BITE = 1e-6

methods = pytest.mark.parametrize("key,method", common.METHODS)
cases = pytest.mark.parametrize("name", list(common.CASES))


def without_ci(functional, x: np.ndarray) -> np.ndarray:
    kappa, ci = functional.split(x)
    return functional.pack(kappa, [0 * c for c in ci])


@cases
@methods
def test_a_roots_source_is_its_energys_difference(name, key, method):
    functional, point, x = at_random(name, method)
    for root in range(len(point.ci)):

        def energy(h, root=root):
            moved = functional.move(point, h * x)
            return moved.energies[root] + moved.field_energies[root]

        want = richardson(energy)
        error = abs(source.root_source(functional, point, root) @ x - want)
        delta = point.densities[root] - point.average
        extra = source.field_source(functional, point, delta)
        rows = (extra - without_ci(functional, extra)) @ x
        error, miss = error / abs(want), abs(rows / want)
        print(f"{name} {key} root {root}: {want:.6f}, {error:.1e}; no CI {miss:.1e}")
        assert error < DIFFERENCE
        if len(point.ci) > 1:
            assert miss > BITE


@methods
def test_the_pairs_source_is_its_elements_difference(key, method):
    """Of `<I|H + Fbar - e|J>`, `e` the roots' mean energy: the vectors are
    not orthogonal, and the whole energy times `d<I|J>/dx`, a hundred times
    the rest, would hide an error in it."""
    functional, point, x = at_random("formaldehyde", method)
    mean = point.energies.mean()

    def element(h):
        moved = functional.move(point, h * x)
        overlap = np.vdot(moved.ci[0], moved.ci[1])
        return source.pair_element(functional, moved, 0, 1) - mean * overlap

    want = richardson(element)
    _, (dc, dd) = functional.split(x)
    overlap = np.vdot(dc, point.ci[1]) + np.vdot(point.ci[0], dd)
    got = source.pair_source(functional, point, 0, 1)
    fixed = source.pair_gradient(functional, point, 0, 1)
    error, miss = (abs(g @ x - mean * overlap - want) / abs(want) for g in (got, fixed))
    print(f"{key}: {want:.6f}, {error:.1e}; without K(D_IJ) {miss:.1e}")
    assert error < DIFFERENCE
    assert miss > BITE
    swapped = source.pair_source(functional, point, 1, 0)
    assert np.abs(got - swapped).max() < 1e-12


@cases
@methods
def test_the_weighted_sources_are_the_gradient(name, key, method):
    functional, point, _ = at_random(name, method)
    roots = [
        source.root_source(functional, point, r) for r in range(len(functional.weights))
    ]
    difference = functional.weights @ np.array(roots) - functional.gradient(point)
    assert np.abs(difference).max() < 1e-10


@methods
def test_one_states_field_source_vanishes(key, method):
    functional, point, _ = at_random("water", method)
    delta = point.densities[0] - point.average
    assert np.abs(source.field_source(functional, point, delta)).max() < 1e-12


@cases
def test_a_pair_of_one_root_is_the_root(name):
    """At I = J the pair form is the root's, over `D_I` whole."""
    functional, point, _ = at_random(name, "IEF-PCM")
    for r, density in enumerate(point.densities):
        assert np.allclose(source.pair_density(functional, point, r, r), density)
        difference = source.pair_gradient(
            functional, point, r, r
        ) - functional.root_gradient(point, r)
        assert np.abs(difference).max() < 1e-10
        element = source.pair_element(functional, point, r, r)
        want = point.energies[r] + np.vdot(point.fock, density)
        assert abs(element - want) < 1e-10
