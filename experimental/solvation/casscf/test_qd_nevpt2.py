"""`qd_nevpt2.py`: the generator's numbers with and without the field, and
each state's relaxed dipole against re-converged energies (#6414)."""

from __future__ import annotations

import dataclasses
import functools

import common
import field
import nevpt2
import nevpt2_response as response
import numpy as np
import pytest
import qd_nevpt2 as qd
import solve
import source
from pyscf import scf

# Hartree.
GOLDEN = 1e-8
BRUTE_FORCE = 1e-8
SPLIT = 1e-9
# Hartree: the written differences against others along random directions.
WRITTEN = 1e-7
# A.u. of a dipole.
DIFFERENCE = 1e-6
BITE = 10 * DIFFERENCE
# Electrons.
TRACE = 1e-7
SEED = 6414
# A.u. of field.
STEP = 1e-5

NAME, KEY = "skewed_sa3", "iefpcm"
contractions = pytest.mark.parametrize("contraction", nevpt2.CONTRACTIONS)
generator = qd.generator


@functools.cache
def vacuum() -> tuple[field.Functional, field.Point]:
    """The vacuum's stationary point, by Newton steps from the field's."""
    functional, point = solve.harness(NAME, KEY)
    solvent = functional.solvent
    solvent = dataclasses.replace(solvent, response=0 * solvent.response)
    functional = dataclasses.replace(functional, solvent=solvent)
    found, _ = solve.newton(functional, functional.at(point.mo, point.ci))
    return functional, found


@contractions
def test_the_vacuum_is_the_committed_golden(contraction):
    """At `Fbar` = 0, to the roots' signs."""
    golden = common.ROOT / "mcscf/gpu/tests/data/qd_nevpt2/h2co_skew_ccpvdz_sa3"
    stem = "" if contraction == "sc" else "pc_"
    want, values = (
        np.load(golden / f"{stem}{part}.npy") for part in ("heff_sym", "eigenvalues")
    )
    functional, point = vacuum()
    assert not point.fock.any()
    roots = qd.Roots.of(functional, point.mo, point.ci)
    _, found, refusals = roots.solved(point.fock, point.energies, contraction)
    elements = np.abs(np.abs(found["heff_sym"]) - np.abs(want)).max()
    states = np.abs(found["eigenvalues"] - values).max()
    print(f"{contraction}: elements {elements:.1e}, states {states:.1e}")
    assert not refusals
    assert max(elements, states) < GOLDEN


@functools.cache
def hexahydrogen() -> tuple[field.Functional, field.Point]:
    """The generator's small case, converged in the averaged field."""
    case = {"name": "h6_631g_sa2", **generator.CASES["h6_631g_sa2"]}
    functional = field.Functional.of(case, dict(common.METHODS)[KEY])
    orbitals = scf.RHF(functional.mol).run().mo_coeff
    return functional, solve.solve(functional, orbitals)


@contractions
def test_the_field_is_the_brute_forces_hamiltonian(contraction, monkeypatch):
    """Every class's coupling against the explicit perturbers of `h + Fbar`
    over all 48400 determinants."""
    functional, point = hexahydrogen()
    monkeypatch.setattr(generator, "BRUTE_FORCE", BRUTE_FORCE)
    # What its full space's <J|H|J> is: E_J with the field's one-electron part.
    energies = [source.pair_element(functional, point, r, r) for r in range(2)]
    roots = qd.Roots.of(functional, point.mo, point.ci)
    state, found, refusals = roots.solved(point.fock, np.array(energies), contraction)
    assert not refusals
    state.blocks["_b"] = nevpt2.Integrals.of(functional, state.mo).b
    space = generator.full_space(state)
    if contraction == "sc":
        worst = generator.brute_force(state, found, space)
    else:
        named = {f"pc_{key}": value for key, value in found.items()}
        worst, _ = generator.pc_brute_force(state, named, space)
    vacuum = roots.second(np.zeros_like(point.fock), contraction)
    here = roots.second(point.fock, contraction)
    print(f"{contraction}: {worst:.1e}; the field {np.abs(here - vacuum).max():.1e}")
    assert worst < BRUTE_FORCE


def test_one_root_is_nevpt2():
    functional, point = solve.harness("water", KEY)
    for contraction, how in response.WAYS.items():
        found = qd.effective(functional, point, *how)
        want = nevpt2.total(functional, point, 0, *how)
        print(f"{contraction}: {abs(found.energies[0] - want):.1e}")
        assert abs(found.energies[0] - want) < SPLIT


def along(functional: field.Functional) -> np.ndarray:
    """The AO matrix of `u . r`, `u` a seeded unit vector."""
    u = np.random.default_rng(SEED).standard_normal(3)
    return response.dipole(functional, u / np.linalg.norm(u))


@functools.cache
def followed() -> dict:
    """The re-converged points of the five-point difference, by `h / STEP`."""
    functional, point = solve.harness(NAME, KEY)
    at = response.path(functional, point, along(functional))
    return {k: at(k * STEP) for k in (-2, -1, 1, 2)}


@contractions
def test_the_relaxed_dipoles_are_the_energies_differences(contraction):
    """And not without `K(D2)` in the source, nor with the transition
    densities in the source alone; left out of both, the same."""
    functional, point = solve.harness(NAME, KEY)
    operator, how = along(functional), response.WAYS[contraction]
    here = qd.effective(functional, point, *how)
    second = qd.read(NAME, KEY, contraction)
    points = {
        k: qd.effective(there, moved, *how) for k, (there, moved) in followed().items()
    }
    # The states are 0.15 hartree or more apart and keep their order.
    want = nevpt2.five_point(lambda h: points[round(h / STEP)].energies, STEP)
    for state in range(3):
        rho = here.mixing(state)
        full, without = (
            qd.relaxed(functional, point, rho, second, kernel=kernel)
            for kernel in (True, False)
        )
        got = np.vdot(operator, full.total)
        error = abs(got - want[state])
        miss = abs(np.vdot(operator, without.total) - want[state])
        parts = [full.roots, full.pairs, full.correlation.density]
        parts = [*parts, *full.multipliers.densities]
        parts = " ".join(f"{np.vdot(operator, d):.6f}" for d in parts)
        print(
            f"{contraction} state {state}: {want[state]:.9f}, {error:.1e}; "
            f"without K(D2) {miss:.1e}; "
            f"D_II, D_IJ, D2, D_z's {parts}"
        )
        assert error < DIFFERENCE
        assert miss > BITE

    # The first state's, whose pair is far over the bar.
    rho = here.mixing(0)
    full, split = (
        qd.relaxed(functional, point, rho, second, pairs=pairs)
        for pairs in (True, False)
    )
    moved = np.vdot(operator, split.total - full.total)
    print(f"{contraction}: the pairs left out {abs(moved):.1e}")
    assert abs(moved) < DIFFERENCE / 10
    assert abs(np.vdot(operator, full.pairs)) > BITE


@contractions
def test_no_electron_is_added(contraction):
    functional, _ = solve.harness(NAME, KEY)
    second = qd.read(NAME, KEY, contraction)
    traces = np.einsum("mn,mnrs->rs", functional.scf.get_ovlp(), second.density)
    print(f"{contraction}: {np.abs(traces).max():.1e}")
    assert np.abs(traces).max() < TRACE


@contractions
def test_the_written_differences_are_these_couplings(contraction):
    """Every element of `H2` along a random symmetric `dFbar`, orbital
    rotation and change of every CI vector, each alone."""
    functional, point = solve.harness(NAME, KEY)
    here = qd.Roots.of(functional, point.mo, point.ci)
    how, fock = response.WAYS[contraction], point.fock
    left = functional.scf.get_ovlp() @ point.mo
    nmo = left.shape[1]
    change = np.random.default_rng(SEED).standard_normal((nmo, nmo))
    change = left @ (change + change.T) @ left.T / (2 * nmo)
    kappa, dc = functional.split(field.random_direction(functional, point, SEED))

    def orbitals(t):
        return here.turned(point.mo @ field.expm(t * kappa)).second(fock, *how)

    def vectors(t):
        ci = [c + t * d for c, d in zip(point.ci, dc, strict=True)]
        return here.moved([c / np.linalg.norm(c) for c in ci]).second(fock, *how)

    second = qd.read(NAME, KEY, contraction)
    slopes = second.gradient.reshape(-1, 9)
    for part, f, got in [
        (
            "Fbar",
            lambda t: here.second(fock + t * change, *how),
            np.tensordot(change, second.density, 2),
        ),
        (
            "orbitals",
            orbitals,
            functional.pack(kappa, [0 * d for d in dc]) @ slopes,
        ),
        (
            "CI",
            vectors,
            functional.pack(0 * kappa, dc) @ slopes,
        ),
    ]:
        error = np.abs(nevpt2.five_point(f, STEP) - got.reshape(3, 3)).max()
        print(f"{contraction} {part}: {error:.1e}")
        assert error < WRITTEN


@contractions
def test_a_turn_of_the_roots_moves_the_states(contraction):
    """The averaged density stays, and `H2` does not only turn with the
    roots; by how much is recorded, with no bar."""
    functional, point = solve.harness(NAME, KEY)
    how = response.WAYS[contraction]
    here = qd.effective(functional, point, *how)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        for angle in (0.01, 0.1, np.pi / 4):
            turn = np.eye(3)
            turn[[i, j], [i, j]] = np.cos(angle)
            turn[i, j], turn[j, i] = -np.sin(angle), np.sin(angle)
            ci = np.tensordot(turn, np.array(point.ci), (0, 0))
            moved = functional.at(point.mo, list(ci))
            assert np.abs(moved.average - point.average).max() < SPLIT
            second = qd.Roots.of(functional, moved.mo, moved.ci).second(
                moved.fock, *how
            )
            matrix = turn.T @ np.diag(here.zeroth) @ turn + second
            change = np.linalg.eigvalsh(matrix) - here.energies
            shown = " ".join(f"{e:.1e}" for e in change)
            print(f"{contraction} roots {i}, {j} by {angle:.2f}: {shown}")
