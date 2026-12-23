"""`field.py`: the functional's derivatives against its central differences,
and its value against the solvated RHF (#5897)."""

from __future__ import annotations

import dataclasses
import functools
import json

import common
import field
import numpy as np
import pytest
from pyscf import scf

SEED = 5897
STEPS = (1e-3, 5e-4)
# Relative: Richardson's h^4 truncation and the energy's rounding over h.
DIFFERENCE = 1e-7
# What the unsymmetrized charges must miss by.
BITE = 1e-6
# Hartree.
ENERGY = 1e-8

methods = pytest.mark.parametrize("key,method", common.METHODS)
cases = pytest.mark.parametrize("name", list(common.CASES))


@functools.cache
def at_random(name: str, method: str):
    """The functional of a case, `random_point` and a direction there."""
    functional = field.Functional.of(common.CASES[name], method)
    point = field.random_point(functional, common.vacuum(name).state["mo"], SEED)
    return functional, point, field.random_direction(functional, point, SEED + 1)


def richardson(f):
    """`df/dh` at 0: central differences at `STEPS`, combined to O(h^4)."""
    wide, narrow = ((f(h) - f(-h)) / (2 * h) for h in STEPS)
    return (4 * narrow - wide) / 3


@cases
@methods
def test_the_gradient_is_the_energys_difference(name, key, method):
    functional, point, x = at_random(name, method)
    want = richardson(lambda h: functional.move(point, h * x).energy)
    got = functional.gradient(point) @ x
    error = abs(got - want) / abs(want)
    # The same with K^-1 R v for the charges: G, a quadratic form, is the
    # same number, and Fbar is no longer its derivative.
    terms = functional.solvent.model._intermediates
    unsymmetrized = dataclasses.replace(
        functional.solvent, response=np.linalg.solve(terms["K"], terms["R"])
    )
    other = dataclasses.replace(functional, solvent=unsymmetrized)
    wrong = other.at(point.mo, point.ci)
    assert abs(wrong.energy - point.energy) < 1e-10
    miss = abs(other.gradient(wrong) @ x - want) / abs(want)
    print(f"{name} {key}: {want:.6f}, {error:.1e}; unsymmetrized {miss:.1e}")
    assert error < DIFFERENCE
    if key == "iefpcm":
        assert miss > BITE


@cases
@methods
def test_each_block_of_the_gradient_is_its_difference(name, key, method):
    """The orbitals and each root alone, so no block hides in another."""
    functional, point, x = at_random(name, method)
    gradient = functional.gradient(point)
    kappa, ci = functional.split(x)
    blocks = [functional.pack(kappa, [0 * c for c in ci])]
    for r in range(len(ci)):
        rows = [c * (r == s) for s, c in enumerate(ci)]
        blocks.append(functional.pack(0 * kappa, rows))
    for i, b in enumerate(blocks):
        want = richardson(lambda h, b=b: functional.move(point, h * b).energy)
        error = abs(gradient @ b - want) / abs(want)
        print(f"{name} {key} block {i}: {want:.6f}, {error:.1e}")
        assert error < DIFFERENCE


@cases
def test_the_gradient_from_a_point_is_the_energys_difference(name):
    """`gradient_from` at a finite displacement, against the energy along a
    second direction."""
    functional, point, x = at_random(name, "IEF-PCM")
    x = 0.2 * x
    y = field.random_direction(functional, point, SEED + 2)
    want = richardson(lambda h: functional.move(point, x + h * y).energy)
    error = abs(functional.gradient_from(point, x) @ y - want) / abs(want)
    own = abs(functional.gradient(functional.move(point, x)) @ y - want) / abs(want)
    print(f"{name}: {error:.1e}; the displaced point's own gradient {own:.1e}")
    assert error < DIFFERENCE
    assert own > BITE


@cases
def test_an_ao_matrix_contracts_as_its_trace_differentiates(name):
    functional, point, x = at_random(name, "IEF-PCM")
    matrix = functional.solvent.kernel(point.densities[0] - functional.scf.get_ovlp())
    want = richardson(lambda h: np.vdot(matrix, functional.move(point, h * x).average))
    got = functional.average_gradient(point, matrix) @ x
    print(f"{name}: {want:.6f}, {abs(got - want) / abs(want):.1e}")
    assert abs(got - want) < DIFFERENCE * abs(want)


@cases
@methods
def test_the_field_is_pyscfs_and_its_shares_sum(name, key, method):
    """`G`, `Fbar` and `K` against `_get_vind` and `_B_dot_x`; the roots'
    energies and gradients against the averages."""
    functional, point, _ = at_random(name, method)
    solvent, weights = functional.solvent, functional.weights
    energy, fock = solvent.model._get_vind(point.average)
    assert abs(energy - point.solvation) < 1e-12
    assert np.abs(fock - point.fock).max() < 1e-12
    change = point.densities[0] - functional.scf.get_ovlp()
    kernel = solvent.model._B_dot_x(change)
    assert np.abs(kernel - solvent.kernel(change)).max() < 1e-12
    share = weights @ point.field_energies
    assert abs(share - point.solvation) < 1e-10 * abs(point.solvation)
    roots = [functional.root_gradient(point, r) for r in range(len(weights))]
    difference = weights @ np.array(roots) - functional.gradient(point)
    assert np.abs(difference).max() < 1e-12


@cases
def test_the_vacuum_energies_are_the_casscfs(name):
    """At the vacuum CASSCF's orbitals and vectors `E_I` is its energy."""
    functional, _, _ = at_random(name, "C-PCM")
    state = common.vacuum(name).state
    point = functional.at(state["mo"], state["ci"])
    assert np.abs(point.energies - state["energies"]).max() < 1e-10


@cases
@methods
def test_one_determinant_is_the_solvated_rhf(name, key, method):
    path = common.reference.DATA / "scf" / f"{name}.json"
    want = json.loads(path.read_text())[f"{key}_water"]
    functional = field.Functional.of(common.frontier_pair(name), method)
    mol = functional.mol
    mf = scf.RHF(mol).density_fit(auxbasis=functional.scf.with_df.auxbasis)
    mf = mf.PCM(common.pcm(mol, method))
    # `../reference/scf.py`'s.
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 200
    mf.kernel()
    assert mf.converged
    point = functional.at(mf.mo_coeff, [np.ones((1, 1))])
    error = abs(point.energy - want["energy"])
    gradient = np.abs(functional.gradient(point)).max()
    print(f"{name} {key}: {error:.1e} hartree; |g| {gradient:.1e}")
    assert error < ENERGY
    assert abs(point.solvation - want["solvation"]) < ENERGY
    assert gradient < 1e-8
