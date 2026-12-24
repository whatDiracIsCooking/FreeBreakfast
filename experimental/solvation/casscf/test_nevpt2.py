"""`nevpt2.py`: the energies against PySCF's, block2's and the committed
references, and what makes them safe to difference (#6403)."""

from __future__ import annotations

import functools
import json

import common
import field
import nevpt2
import numpy as np
import pytest
import solve
from pyscf import fci, mcscf

# Hartree.
VACUUM = 1e-8
SC = 1e-10
PC = 1e-7
ROTATION = 1e-9
# The Dyall matrices' asymmetry off a stationary point.
SYMMETRIC = 1e-12
SEED = 6403

methods = pytest.mark.parametrize("key,method", common.METHODS)
points = pytest.mark.parametrize("name", [*common.CASES, *common.SKEWED])
block2 = pytest.mark.skipif(not nevpt2.HAS_BLOCK2, reason="block2 is not installed")
# Each as `e2`'s last arguments.
WAYS = [("sc",), ("pc",), ("pc", nevpt2.SMOOTH_CUT)]


def casci(functional: field.Functional, mo, ci, fock):
    """PySCF's CASCI over `h + fock` at `mo` and `ci`, and its state in
    canonical orbitals, the active ones as given."""
    electrons, orbitals = functional.case["cas"]
    mc = mcscf.CASCI(functional.scf, orbitals, electrons)
    mc.verbose = 0
    mc.get_hcore = lambda *_: functional.hcore + fock
    ci = np.array(ci, order="C", copy=True)
    # block2 adds its correlation to e_tot.
    mc.mo_coeff, mc.ci, mc.e_tot = mo, ci, 0.0
    return mc, nevpt2.one_state.canonical(mc, ci, natorb=False)


def sc_miss(functional, mo, ci, fock) -> float:
    """How far `e2`'s classes are from `mrpt.NEVPT`'s, and their sum."""
    mc, state = casci(functional, mo, ci, fock)
    total, want = nevpt2.one_state.nevpt(mc, state[1], 0, state)
    got = nevpt2.Integrals.of(functional, mo).classes(ci, fock, "sc")
    assert got.keys() == want.keys()
    classes = max(abs(got[k] - energy) for k, (_, energy) in want.items())
    return max(classes, abs(nevpt2.e2(functional, mo, ci, fock, "sc") - total))


@functools.cache
def unsolvated(name: str) -> field.Functional:
    """The functional of a case; at `Fbar = 0` `e2` does not see its solvent."""
    return field.Functional.of(common.case(name), "C-PCM")


@functools.cache
def off_the_point(name: str) -> tuple[field.Functional, field.Point]:
    """`field.random_point`: no CI vector there is an eigenvector, nor of
    one spin."""
    functional, point = solve.harness(name, "iefpcm")
    return functional, field.random_point(functional, point.mo, SEED)


@pytest.mark.parametrize("name", list(common.CASES))
def test_with_no_field_it_is_the_recorded_energy(name):
    """`nevpt2_df_frozen_core.json`'s all-electron classes, SC by PySCF and
    PC by block2, each root canonicalized over its own Fock matrix."""
    path = nevpt2.one_state.DATA / nevpt2.one_state.FROZEN_FILE
    recorded = {c["name"]: c for c in json.loads(path.read_text())["cases"]}
    (variant,) = [
        v
        for v in recorded[common.case(name)["name"]]["variants"]
        if v["frozen_core"] == 0
    ]
    functional, state = unsolvated(name), common.vacuum(name).state
    here = nevpt2.Integrals.of(functional, state["mo"])
    fock = np.zeros_like(functional.hcore)
    for root, (c, want) in enumerate(zip(state["ci"], variant["roots"], strict=True)):
        miss = sc_miss(functional, state["mo"], c, fock)
        off = []
        for way, field_of in zip(
            WAYS, ("classes", "pc_class_energies", "pc_class_energies"), strict=True
        ):
            got = here.classes(c, fock, *way)
            wanted = {k["name"]: k["energy"] for k in want[field_of]}
            assert got.keys() == wanted.keys()
            errors = [abs(got[k] - wanted[k]) for k in got]
            off.append(max(*errors, abs(sum(got.values()) - sum(wanted.values()))))
        print(f"{name} root {root}: {off} from the recorded, {miss:.1e} from NEVPT")
        assert max(*off, miss) < VACUUM


@points
@methods
def test_sc_in_the_field_is_pyscfs_over_its_hamiltonian(name, key, method):
    functional, point = solve.harness(name, key)
    for root, c in enumerate(point.ci):
        miss = sc_miss(functional, point.mo, c, point.fock)
        print(f"{name} {key} root {root}: {miss:.1e}")
        assert miss < SC


@block2
@points
@methods
def test_pc_in_the_field_is_block2s_over_its_hamiltonian(name, key, method):
    functional, point = solve.harness(name, key)
    here = nevpt2.Integrals.of(functional, point.mo)
    for root, c in enumerate(point.ci):
        mc, state = casci(functional, point.mo, c, point.fock)
        eris = nevpt2.one_state.df_eris(mc, state)
        want = nevpt2.one_state.block2(mc, state, eris, "pc")
        got = here.classes(c, point.fock, "pc")
        assert got.keys() == want.keys()
        miss = max(abs(got[k] - want[k]) for k in got)
        canonical, vector = here.state(c, point.fock)
        assert canonical.pc_refusals(vector) == []
        print(f"{name} {key} root {root}: {miss:.1e}")
        assert miss < PC


@points
@methods
def test_the_active_orbitals_may_be_turned(name, key, method):
    """At the field's point and off it, the CI vector turned with them."""
    functional, point = solve.harness(name, key)
    electrons, ncas = functional.case["cas"]
    ncore = (functional.mol.nelectron - electrons) // 2
    rng = np.random.default_rng(SEED)
    turn, _ = np.linalg.qr(rng.standard_normal((ncas, ncas)))
    worst = {}
    for at in (point, off_the_point(name)[1]):
        mo = at.mo.copy()
        mo[:, ncore : ncore + ncas] = mo[:, ncore : ncore + ncas] @ turn
        for c in at.ci:
            turned = fci.addons.transform_ci(c, electrons, turn)
            for way in WAYS:
                got = nevpt2.e2(functional, mo, turned, at.fock, *way)
                want = nevpt2.e2(functional, at.mo, c, at.fock, *way)
                worst[way] = max(worst.get(way, 0), abs(got - want))
    print(f"{name} {key}: {worst}")
    assert max(worst.values()) < ROTATION


def test_a_displaced_geometry_off_the_stationary_point():
    """SC is PySCF's at a displaced geometry, any orbitals and vector."""
    case = common.case("formaldehyde")
    shift = 1e-2 * np.random.default_rng(SEED).standard_normal((4, 3))
    functional = field.Functional.of(common.displaced(case, shift), "IEF-PCM")
    _, point = off_the_point("formaldehyde")
    # The orbitals follow the overlap.
    overlap = point.mo.T @ functional.scf.get_ovlp() @ point.mo
    values, vectors = np.linalg.eigh(overlap)
    mo = point.mo @ (vectors / np.sqrt(values)) @ vectors.T
    there = functional.at(mo, point.ci)
    for root, c in enumerate(there.ci):
        miss = sc_miss(functional, mo, c, there.fock)
        print(f"root {root}: {miss:.1e}")
        assert miss < SC
        assert np.isfinite(nevpt2.e2(functional, mo, c, there.fock, "pc"))


@pytest.mark.parametrize("name", list(common.CASES))
def test_a_vector_of_any_layout_is_read_the_same(name):
    functional, point = off_the_point(name)
    for way in WAYS:
        want = nevpt2.e2(functional, point.mo, point.ci[-1], point.fock, *way)
        for c in (np.asfortranarray(point.ci[-1]), np.stack([point.ci[-1]] * 2, -1)):
            c = c if c.ndim == 2 else c[..., 0]
            assert not c.flags.c_contiguous
            got = nevpt2.e2(functional, point.mo, c, point.fock, *way)
            assert abs(got - want) < 1e-13


@pytest.mark.parametrize("name", list(common.CASES))
def test_a_constant_in_the_field_changes_nothing(name):
    """`Fbar + eps S` moves every level alike: `tr S dE2/dFbar = 0`, no
    electron is added, at the point and off it."""
    functional, point = solve.harness(name, "iefpcm")
    constant = 0.1 * functional.scf.get_ovlp()
    for at in (point, off_the_point(name)[1]):
        for c, way in ((c, way) for c in at.ci for way in WAYS):
            got = nevpt2.e2(functional, at.mo, c, at.fock + constant, *way)
            want = nevpt2.e2(functional, at.mo, c, at.fock, *way)
            assert abs(got - want) < 1e-11


@pytest.mark.parametrize("name", list(common.CASES))
def test_the_dyall_matrices_are_symmetric_off_the_point(name):
    """With the residual's transition metric they are; the generator's alone
    are not, and at an eigenvector the metric is nothing."""
    generator = nevpt2.quasi_degenerate
    functional, stationary = solve.harness(name, "iefpcm")
    for at in (stationary, off_the_point(name)[1]):
        here = nevpt2.Integrals.of(functional, at.mo)
        for c in at.ci:
            canonical, vector = here.state(c, at.fock)
            rdms, shift = canonical.rdms(vector)
            dyall = generator.pc_dyall(canonical.blocks, rdms)
            shifts = generator.pc_metrics(canonical.blocks, shift, 0.0)
            sums = {k: dyall[k] + shifts[k][0] for k in dyall}
            asymmetry = max(np.abs(k - k.T).max() for k in sums.values())
            alone = max(np.abs(k - k.T).max() for k in dyall.values())
            largest = max(np.abs(s).max() for s, _ in shifts.values())
            print(f"{name}: {asymmetry:.1e}; without {alone:.1e}; {largest:.1e}")
            assert asymmetry < SYMMETRIC
            if at is stationary:
                assert largest < 1e-9
            else:
                assert alone > 1e-2


@pytest.mark.parametrize("name", list(common.CASES))
def test_pc_can_be_differenced_at_the_smooth_cut(name):
    """Two steps a factor of thirty apart agree, along the orbitals, the CI
    vector and `Fbar`: without the residual's metric, or on formaldehyde's
    second root at the generator's cut, along the CI vector they do not."""
    functional, point = solve.harness(name, "iefpcm")
    for root in range(len(point.ci)):
        along = nevpt2.displacements(functional, point, root, SEED)
        for kind, f in along.items():
            wide, narrow = (
                nevpt2.five_point(lambda h, f=f: f(h, "pc", nevpt2.SMOOTH_CUT), step)
                for step in (3e-4, 1e-5)
            )
            print(f"{name} root {root} {kind}: {wide:.7f}, {wide - narrow:.1e}")
            assert abs(wide - narrow) < 1e-8


@methods
def test_the_blocks_are_the_generators(key, method):
    functional, point = solve.harness("skewed_sa3", key)
    here = nevpt2.Integrals.of(functional, point.mo)
    # The averaged density, as QD-NEVPT2 canonicalizes.
    electrons, ncas = functional.case["cas"]
    densities = [fci.direct_spin1.make_rdm1(c, ncas, electrons) for c in point.ci]
    gamma = np.tensordot(functional.weights, densities, 1)
    canonical = here.canonical(point.fock, gamma)
    mc, _ = casci(functional, point.mo, point.ci[0], point.fock)
    mo, _, energies = mc.canonicalize(point.mo, ci=mc.ci, casdm1=gamma, verbose=0)
    assert np.abs(energies - canonical.energies).max() < 1e-11
    want = nevpt2.quasi_degenerate.integral_blocks(
        "skewed_sa3", mc, canonical.mo, canonical.energies
    )
    worst = max(np.abs(b - want[k]).max() for k, b in canonical.blocks.items())
    print(f"{key}: {worst:.1e}")
    assert worst < 1e-12
    assert np.abs(np.abs(mo) - np.abs(canonical.mo)).max() < 1e-8


@points
def test_the_total_is_the_roots_energy_and_its_correlation(name):
    functional, point = solve.harness(name, "iefpcm")
    want = solve.record(functional, point)["totals"]
    for root, c in enumerate(point.ci):
        for way in WAYS:
            got = nevpt2.total(functional, point, root, *way) - want[root]
            e2 = nevpt2.e2(functional, point.mo, c, point.fock, *way)
            assert abs(got - e2) < 1e-10
            assert -1 < e2 < 0
