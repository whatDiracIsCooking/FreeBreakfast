"""The checks of `multistate.py` (#5782): the multistate path on a small
system, and the recorded numbers of both averages and of the comparison
against OpenMolcas.

    OMP_NUM_THREADS=2 PYTHONPATH=experimental/ras \\
        uv run --frozen --group tools pytest -rs -s \\
        experimental/ras/hexs/test_multistate.py

from the repository root. `results/multistate/` is what `python -m
hexs.multistate` wrote, an hour of passes; the cases here read it, and
`test_recorded_pass` makes water's XMS of each variant again.
"""

from __future__ import annotations

import functools

import numpy
import pytest
from pyscf.fci import addons
from raspt2 import multistate as ras_multistate
from raspt2 import oracle

from hexs import multistate, pt2, states

caspt2 = pt2.caspt2
VARIANTS = multistate.VARIANTS
# The issue's bars.
SYMMETRY = 1e-10
ORTHONORMAL = 1e-10
REFERENCE = 1e-7
XMS = 1e-6
# `raspt2/test_multistate.py`'s.
XMS_E0 = 1e-10
XMS_ROTATION = 1e-8
GATES = {
    "e0_determinants": 1e-10,
    "h0_symmetry": caspt2.SYMMETRY,
    "cross_class_metric": caspt2.ZERO,
    "uncoupled_h0": caspt2.ZERO,
    "cas_projection": caspt2.ZERO,
    "reference_energy": caspt2.REFERENCE,
    "coupled_residual": caspt2.COUPLED_RESIDUAL,
}
# C is not symmetric (docs/caspt2.md): a coupled average's asymmetry is far
# above any rounding.
COUPLED = 1e-6


@functools.cache
def small() -> dict:
    """The stretched ammonia's core, active and first two virtual orbitals
    with its four HEXS roots: a molecule with no symmetry, so every pair
    of roots couples."""
    state = states.load("nh3_str2_631g_hexs114")
    n = state["ncore"] + state["nact"] + 2
    state = state | {
        "h": state["h"][:n, :n],
        "b": state["b"][:, :n, :n],
        "mo": state["mo"][:, :n],
    }
    return caspt2.canonical(state, oracle.average_density(state))


@functools.cache
def small_xms(variant: str) -> dict:
    return multistate.multistate(small(), variant)


@pytest.mark.parametrize("variant", VARIANTS)
def test_identity(variant):
    """With U the identity H_eff's diagonal is `pt2.pt2` of each root over
    the average's Fock, and over one root it is that root's, exactly."""
    assert multistate.identity_miss(small(), variant) == 0.0
    assert multistate.one_root_miss(small(), variant, 1) == 0.0


def test_no_rotation_ends():
    """The forced F_IJ is gone after the context."""
    original = caspt2.model_fock
    with multistate.no_rotation():
        assert caspt2.model_fock is not original
    assert caspt2.model_fock is original


def test_rotation_stays_in_the_space():
    """Any rotation of the roots among themselves keeps each in the HEXS
    space: exactly zero on every other determinant."""
    for name in multistate.CASES:
        state = states.load(name)
        for c in ras_multistate.rotated_roots(state["cis"]):
            assert numpy.abs(oracle.outside(state, c)).max() == 0.0, name


@pytest.mark.parametrize("variant", VARIANTS)
def test_small(variant):
    """XMS where every pair couples: the reference block symmetric, C not,
    and the eigenvalues the same from roots under a seeded rotation."""
    state, result = small(), small_xms(variant)
    got = multistate.checks(state, result)
    print(variant, got)
    assert got["outside"] == 0.0
    assert got["orthonormality"] < ORTHONORMAL
    assert got["reference_asymmetry"] < SYMMETRY
    assert got["coupling_asymmetry"]["none"] > COUPLED
    xms = result["forms"]["xms"] | {"model_fock_eigenvalues": result["phi"].tolist()}
    with pt2.projected(state, variant):
        assert ras_multistate.rotation_miss(state, "block", xms) < XMS_ROTATION


def test_variants_differ():
    energies = [
        small_xms(v)["forms"]["xms"]["shifts"]["none"]["energies"] for v in VARIANTS
    ]
    assert numpy.abs(numpy.subtract(*energies)).max() > 1e-6


def test_water_symmetry():
    """Water's averaged minimum is symmetric under x -> -x and y -> -y: each
    maps the active space onto itself and each root onto plus or minus
    itself, the four roots with four different pairs of signs."""
    state = states.load("h2o_631g_hexs114_sa4")
    mol = states.case_of("h2o_631g_hexs114").mol
    labels, xyz = mol.ao_labels(fmt=False), mol.atom_coords()
    act = state["mo"][:, state["ncore"] : state["ncore"] + state["nact"]]
    signs = []
    for axis in (0, 1):
        moved = xyz * numpy.where(numpy.arange(3) == axis, -1.0, 1.0)
        image = [int(numpy.abs(xyz - x).sum(axis=1).argmin()) for x in moved]
        r = numpy.zeros((mol.nao, mol.nao))
        for i, (atom, symbol, shell, m) in enumerate(labels):
            j = labels.index((image[atom], symbol, shell, m))
            r[j, i] = -1.0 if m == "xyz"[axis] else 1.0
        u = act.T @ mol.intor("int1e_ovlp") @ r @ act
        assert numpy.abs(u @ u.T - numpy.eye(len(u))).max() < 1e-12
        turned = [addons.transform_ci(c, state["nelecas"], u) for c in state["cis"]]
        signs.append(
            [numpy.vdot(c, t) for c, t in zip(state["cis"], turned, strict=True)]
        )
    print(numpy.array(signs))
    assert numpy.abs(numpy.abs(signs) - 1.0).max() < 1e-10
    assert len(set(zip(*numpy.sign(signs).tolist(), strict=True))) == 4


def test_model_fock_whole_or_block():
    """F_IJ over the whole Fock is the block-diagonal one's: no f_tu
    between RAS1 and RAS2 joins two vectors of one hole count."""
    for name in multistate.CASES:
        state = states.load(name)
        base = caspt2.canonical(state, oracle.average_density(state))
        whole = caspt2.model_fock(base, state["cis"])
        f = oracle.block_diagonal(base["fock"], base["ncore"], [1, 4, 0])
        assert numpy.abs(f - base["fock"]).max() > 1e-3
        block = caspt2.model_fock(base | {"fock": f}, state["cis"])
        assert numpy.abs(whole - block).max() == 0.0, name


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize(
    "name", (*multistate.CASES, *(f"{r}_outside" for r in multistate.REFERENCES))
)
def test_recorded(name, variant):
    """The bars over every recorded average: the rotated states in the
    HEXS space and orthonormal, H_eff's reference block symmetric and
    U^T E U, E0 F's eigenvalues, the oracle's gates over every pass, and
    H_eff its own recorded parts."""
    row = multistate.stored(name)["variants"][variant]
    got = row["checks"]
    print(name, variant, got)
    assert got["outside"] == 0.0
    assert got["orthonormality"] < ORTHONORMAL
    assert got["reference_asymmetry"] < SYMMETRY
    assert got["reference_block"] < SYMMETRY
    assert got["xms_e0"] < XMS_E0
    assert got["zero_shift_bitwise"]
    for key, bar in GATES.items():
        assert got[key] < bar, (key, got[key])
    if not name.endswith("_outside"):
        assert got["identity"] == 0.0
        assert got["one_root"] == 0.0
        assert row["forms"].keys() == multistate.FORMS.keys()
    for form in row["forms"].values():
        for shift in form["shifts"].values():
            c, h_eff = (numpy.array(shift[k]) for k in ("coupling", "heff"))
            want = numpy.array(form["h_ref"]) + 0.5 * (c + c.T)
            e2 = [x["e2"] for x in shift["states"]]
            numpy.fill_diagonal(want, numpy.diag(form["h_ref"]) + e2)
            assert numpy.abs(h_eff - want).max() < 1e-12
            energies = numpy.linalg.eigvalsh(h_eff)
            assert numpy.abs(energies - shift["energies"]).max() < 1e-12


@pytest.mark.parametrize("ref", multistate.REFERENCES)
def test_openmolcas(ref):
    """Where the references agree within REFERENCE, each XMS eigenvalue at
    "keep" is OpenMolcas's, and "project"'s is not."""
    out = multistate.stored(f"{ref}_outside")
    agree = max(abs(x) for x in out["root_miss"]) < REFERENCE
    assert out["references_agree"] == agree
    misses = {v: max(map(abs, out["variants"][v]["miss"])) for v in VARIANTS}
    print(ref, out["root_miss"], misses)
    if not agree:
        pytest.skip(f"{ref}: another reference by {out['root_miss']}")
    assert misses["keep"] < XMS
    assert misses["project"] > XMS


@pytest.mark.parametrize("ref", multistate.REFERENCES)
def test_core_virtual_fock(ref):
    """f_ia of the average's Fock is zero at its RASSCF's stationary point,
    and a root's own is not: what #5783 finds OpenMolcas to scale couples
    through f_ia, so it is absent from XMS and not from the single states."""
    state = multistate.load(ref)
    nc, nocc = state["ncore"], state["ncore"] + state["nact"]

    def core_virtual(d):
        f = caspt2.fock(state["h"], state["b"], d)
        return float(numpy.abs(f[:nc, nocc:]).max())

    average = core_virtual(oracle.average_density(state))
    shape = nc, state["nact"], state["h"].shape[0], state["nelecas"]
    own = [core_virtual(caspt2.density(c, *shape)) for c in state["cis"]]
    print(f"{ref}: |f_ia| the average's {average:.1e}, the roots' own {own}")
    assert average < 1e-8
    assert min(own) > 1e-4


@pytest.mark.parametrize("variant", VARIANTS)
def test_recorded_pass(variant):
    """Water's XMS again, against the file."""
    name = "h2o_631g_hexs114_sa4"
    form = multistate.multistate(states.load(name), variant)["forms"]["xms"]
    want = multistate.stored(name)["variants"][variant]["forms"]["xms"]["shifts"]
    for s, shift in want.items():
        got = form["shifts"][s]["energies"]
        assert numpy.abs(numpy.subtract(got, shift["energies"])).max() < 1e-10
