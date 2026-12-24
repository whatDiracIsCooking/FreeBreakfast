"""The checks of `dipoles.py` (#5780): each transition dipole against the
operator applied in determinants, its symmetry and its origin, the ground
state's dipole against PySCF's, and the refusal of other orbitals.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_dipoles.py

from the repository root.
"""

from __future__ import annotations

import numpy
import pytest
from pyscf import scf
from pyscf.fci import direct_spin1

from hexs import dipoles, rdm, states

SEED = 5780
# The same products at full reach.
PRODUCTS = 1e-10
SYMMETRY = 1e-12
ORIGIN = 1e-10
PYSCF = 1e-8
MOLECULES = list(states.MOLECULES)


def pairs(molecule: str) -> list:
    """(ground, roots, j) over the HEXS roots."""
    ground, roots = states.load(f"{molecule}_ground"), states.load(molecule)
    return [(ground, roots, j) for j in range(len(roots["cis"]))]


def in_determinants(bra: dict, ket: dict, j: int) -> numpy.ndarray:
    """<I|mu|J> with mu applied to the embedded ket over the whole CAS
    sector by `raspt2.rdm`'s generators, the core and nuclei a number."""
    mol = dipoles.molecule_of(ket)
    r = dipoles.integrals(mol, dipoles.charge_centre(mol))
    nc, na = ket["ncore"], ket["nact"]
    r = numpy.einsum("xmn,mp,nq->xpq", r, ket["mo"], ket["mo"], optimize=True)
    generators = rdm.Space.of(ket).full
    c, b = ket["cis"][j].ravel(), bra["cis"][0].ravel()
    nuclear = mol.atom_charges() @ (mol.atom_coords() - dipoles.charge_centre(mol))
    out = []
    for x in range(3):
        core = nuclear[x] - 2 * numpy.trace(r[x, :nc, :nc])
        act = r[x, nc : nc + na, nc : nc + na].ravel()
        sigma = core * c - sum(
            m * (g @ c) for m, g in zip(act, generators, strict=True)
        )
        out.append(float(b @ sigma))
    return numpy.array(out)


@pytest.mark.parametrize("molecule", MOLECULES)
def test_transition_is_the_determinant_one(molecule):
    worst = 0.0
    for ground, roots, j in pairs(molecule):
        got = dipoles.transition(ground, roots, 0, j)
        worst = max(worst, numpy.abs(got - in_determinants(ground, roots, j)).max())
        assert numpy.linalg.norm(got) > 1e-4, "a dipole that is zero tests nothing"
    print(f"{molecule}: against the operator in determinants {worst:.1e}")
    assert worst < PRODUCTS


@pytest.mark.parametrize("molecule", MOLECULES)
def test_symmetry_and_origin(molecule):
    """<I|mu|J> = <J|mu|I>, and neither moves with the origin."""
    shift = 5 * numpy.random.default_rng(SEED).standard_normal(3)
    swap = moved = 0.0
    for ground, roots, j in pairs(molecule):
        mu = dipoles.transition(ground, roots, 0, j)
        back = dipoles.transition(roots, ground, j, 0)
        swap = max(swap, numpy.abs(mu - back).max())
        origin = dipoles.charge_centre(dipoles.molecule_of(roots)) + shift
        there = dipoles.transition(ground, roots, 0, j, origin)
        moved = max(moved, numpy.abs(mu - there).max())
    print(f"{molecule}: swapped {swap:.1e}, origin moved by {shift}: {moved:.1e}")
    assert swap < SYMMETRY
    assert moved < ORIGIN


@pytest.mark.parametrize("molecule", MOLECULES)
def test_ground_dipole_is_pyscfs(molecule):
    ground = states.load(f"{molecule}_ground")
    mol = dipoles.molecule_of(ground)
    nc, na = ground["ncore"], ground["nact"]
    core, active = ground["mo"][:, :nc], ground["mo"][:, nc : nc + na]
    dm1 = direct_spin1.make_rdm1(ground["ci"], na, ground["nelecas"])
    d = 2 * core @ core.T + active @ dm1 @ active.T
    want = scf.hf.dip_moment(mol, d, unit="AU", verbose=0)
    miss = numpy.abs(dipoles.transition(ground, ground) - want).max()
    print(f"{molecule}: ground dipole {want}, miss {miss:.1e}")
    assert miss < PYSCF


def test_other_orbitals_are_refused():
    """An active rotation and a core that is another space are each refused
    by the states' names."""
    ground, roots = (states.load(n) for n in (f"{MOLECULES[0]}_ground", MOLECULES[0]))
    nc = ground["ncore"]
    for p, q in ((nc, nc + 1), (0, nc + ground["nact"])):
        mo = ground["mo"].copy()
        c, s = numpy.cos(1e-3), numpy.sin(1e-3)
        mo[:, [p, q]] = mo[:, [p, q]] @ numpy.array([[c, -s], [s, c]])
        with pytest.raises(ValueError, match=f"{ground['name']} and {roots['name']}"):
            dipoles.spectrum(ground | {"mo": mo}, roots)
