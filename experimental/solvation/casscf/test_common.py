"""`common.py`'s cases (#5896): each vacuum CASSCF against the tree's
committed reference and from other start orbitals, and the pieces the later
modules read."""

from __future__ import annotations

import json

import common
import numpy as np
import pytest
from pyscf import scf

# mcscf/gpu/tests/data/casscf_gradient.json, which carries both cases.
RECORDED = common.emit.OUT
# casscf_nac.json, which carries the skewed cases at three roots.
NAC = RECORDED.parent / "casscf_nac.json"
# Hartree: the generator's own agreement of its runs.
ENERGY = 1e-8


@pytest.fixture(scope="module", params=list(common.CASES))
def name(request) -> str:
    return request.param


def test_the_vacuum_energy_is_the_recorded_one(name):
    case = common.CASES[name]
    recorded = {c["name"]: c for c in json.loads(RECORDED.read_text())["cases"]}
    want = recorded[case["name"]]
    assert want["weights"] == case["weights"]
    assert [a["coord"] for a in want["atoms"]] == [list(r) for _, r in case["atoms"]]
    got = common.vacuum(name)
    error = np.abs(np.subtract(got.state["energies"], want["energies"])).max()
    print(f"{name}: {got.state['energies']}, {error:.1e} from the recorded")
    assert error < ENERGY


def test_the_vacuum_energy_does_not_depend_on_the_start(name):
    got = common.vacuum(name)
    mc, mo = got.mc, got.state["mo"]
    kappa = common.random_kappa(mc, mo, 0.05, np.random.default_rng(5896))
    again = common.solve_vacuum(got.case, common.rotated(mc, mo, kappa))
    error = np.abs(np.subtract(got.state["energies"], again.state["energies"])).max()
    print(f"{name}: {error:.1e} between the two starts")
    assert error < ENERGY


@pytest.mark.parametrize("name", list(common.SKEWED))
def test_the_skewed_vacuum_energy_is_the_recorded_one(name):
    """Of the three `casscf_nac.json` has; SA-2's are not recorded anywhere."""
    case = common.SKEWED[name]
    recorded = {c["name"]: c for c in json.loads(NAC.read_text())["cases"]}
    got = common.vacuum(name)
    print(f"{name}: {got.state['energies']}")
    if case["name"] not in recorded:
        assert case["name"].startswith("h2co_skew_ccpvdz_sa2")
        return
    want = recorded[case["name"]]
    assert np.abs(np.subtract(want["weights"], case["weights"])).max() < 1e-15
    assert [a["coord"] for a in want["atoms"]] == [list(r) for _, r in case["atoms"]]
    error = np.abs(np.subtract(got.state["energies"], want["energies"])).max()
    print(f"{name}: {error:.1e} from the recorded")
    assert error < ENERGY


@pytest.mark.parametrize("name", list(common.SKEWED))
def test_the_skewed_vacuum_energy_does_not_depend_on_the_start(name):
    test_the_vacuum_energy_does_not_depend_on_the_start(name)


def test_one_determinant_is_the_vacuum_rhf(name):
    """`frontier_pair`'s molecule, bases and fit are the RHF goldens'."""
    path = common.reference.DATA / "scf" / f"{name}.json"
    want = json.loads(path.read_text())["vacuum"]["energy"]
    case = common.frontier_pair(name)
    mol = common.emit.molecule(case)
    auxbasis, _ = common.emit.aux_basis(case, mol)
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-10
    mf.kernel()
    mc = common.emit.build(case, mol, auxbasis, mf.mo_coeff)
    (energy,), _, _ = common.emit.spin_roots(mc, mf.mo_coeff, 1)
    error = abs(energy - want)
    print(f"{name} CAS(2,1): {error:.1e} from the RHF")
    assert error < ENERGY


def test_the_trees_molecule_is_the_casscfs(name):
    case = common.CASES[name]
    tree, mol = common.tree(case), common.emit.molecule(case)
    difference = tree.mol.intor("int1e_ovlp") - mol.intor("int1e_ovlp")
    assert np.abs(difference).max() < 1e-14
    assert np.array_equal(tree.mol.atom_coords(), mol.atom_coords())


def test_a_displaced_case_moves_its_atoms(name):
    case = common.CASES[name]
    along = common.nac.direction(case)
    moved = common.emit.molecule(common.displaced(case, 1e-2 * along))
    shift = moved.atom_coords() - common.emit.molecule(case).atom_coords()
    assert np.abs(shift - 1e-2 * along).max() < 1e-14


@pytest.mark.parametrize("key,method", common.METHODS)
def test_the_solvent_is_built_over_a_case(name, key, method):
    """The model takes the CASSCF's molecule, and its Fock term its density:
    `-(mn|P) q_sym` traces to minus twice the electrons' share of `G`."""
    got = common.vacuum(name)
    model = common.pcm(got.mol, method)
    assert (model.method, model.eps) == (method, 78.3553)
    dm = got.mc.make_rdm1()
    energy, fock = model._get_vind(dm)
    terms = model._intermediates
    want = terms["q_sym"] @ (terms["v_grids"] - model.v_grids_n)
    print(f"{name} {key}: G at the vacuum density {1e3 * float(energy):.4f} mEh")
    assert energy < 0
    assert np.isclose(np.sum(np.asarray(fock) * dm), want, rtol=1e-10)
