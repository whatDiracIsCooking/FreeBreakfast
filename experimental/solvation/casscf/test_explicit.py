"""`explicit.py`: against central differences at fixed AO densities, PySCF's
own gradient at one density, and translation (#5898)."""

from __future__ import annotations

import common
import numpy as np
import pytest
from explicit import explicit
from field import Solvent
from pyscf.solvent.grad import pcm as pcm_grad

SEED = 5898
# Bohr: `tests/surface_gradient.rs`' five-point stencil and step, for its
# reasons (the switching function's third derivative jumps).
STEP = 1e-4
# Of the largest element.
DIFFERENCE = 1e-7
# Hartree/bohr.
PYSCF = 1e-9
TRANSLATION = 1e-10

methods = pytest.mark.parametrize("key,method", common.METHODS)
cases = pytest.mark.parametrize("name", list(common.CASES))


def solvent(case: dict, method: str) -> Solvent:
    return Solvent.of(common.pcm(common.emit.molecule(case), method))


def densities(at: Solvent) -> np.ndarray:
    """`D_a` and `Dbar`, symmetric, elements uniform in (-1, 1)."""
    nao = at.model.mol.nao
    x = np.random.default_rng(SEED).uniform(-1, 1, (2, nao, nao))
    return np.tril(x) + np.tril(x, -1).transpose(0, 2, 1)


def values(at: Solvent, pair: np.ndarray) -> np.ndarray:
    """`qbar . v_a - 1/2 qbar . vbar` with the nuclei in `v_a`, and
    `qbar . v_a` without."""
    v, mean = at.potentials(pair)
    charges = at.response @ mean
    alone = v - at.model.v_grids_n
    return np.array([charges @ v - charges @ mean / 2, charges @ alone])


@cases
@methods
def test_both_forms_are_their_values_differences(name, key, method):
    case = common.CASES[name]
    here = solvent(case, method)
    pair = densities(here)
    atoms = len(case["atoms"])
    want = np.empty((2, atoms, 3))
    for a in range(atoms):
        for x in range(3):

            def at(step, a=a, x=x):
                shift = np.zeros((atoms, 3))
                shift[a, x] = step * STEP
                there = solvent(common.displaced(case, shift), method)
                size = len(there.response)
                assert size == len(here.response), "the kept set moved"
                return values(there, pair)

            wide, narrow = at(2) - at(-2), at(1) - at(-1)
            want[:, a, x] = (8 * narrow - wide) / (12 * STEP)
    for i, nuclei in enumerate((True, False)):
        got = explicit(here, *pair, nuclei)
        scale = np.abs(got).max()
        error = np.abs(got - want[i]).max() / scale
        print(f"{name} {key} nuclei {nuclei}: {error:.1e} of {scale:.3f}")
        assert error < DIFFERENCE


@cases
@methods
def test_at_one_density_it_is_pyscfs_gradient(name, key, method):
    """At the vacuum CASSCF's density."""
    here = solvent(common.CASES[name], method)
    density = common.vacuum(name).mc.make_rdm1()
    model = here.model
    want = pcm_grad.grad_qv(model, density) + pcm_grad.grad_nuc(model, density)
    want += pcm_grad.grad_solver(model, density)
    error = np.abs(explicit(here, density, density, True) - want).max()
    print(f"{name} {key}: {error:.1e} hartree/bohr of {np.abs(want).max():.4f}")
    assert error < PYSCF


@cases
@methods
def test_translation(name, key, method):
    here = solvent(common.CASES[name], method)
    for nuclei in (True, False):
        got = explicit(here, *densities(here), nuclei)
        shift = np.abs(got.sum(axis=0)).max()
        print(f"{name} {key} nuclei {nuclei}: {shift:.1e} of {np.abs(got).max():.3f}")
        assert shift < TRANSLATION
