"""`nevpt2_response.py`: each root's relaxed dipole against the difference of
re-converged energies, and what it takes to get there (#6409)."""

from __future__ import annotations

import functools

import common
import field
import nevpt2
import nevpt2_response as response
import numpy as np
import pytest
import solve
import source
from hessian_vector import HessianVector

# A.u. of a dipole.
DIFFERENCE = 1e-6
BITE = 10 * DIFFERENCE
# Electrons.
TRACE = 1e-7
# Hartree: the written differences against others along random directions.
WRITTEN = 1e-7
SEED = 6409
# A.u. of field.
STEP = 1e-5

ROOTS = {"water": 1, "formaldehyde": 2, "skewed_sa2": 2, "skewed_sa3": 3}
cases = pytest.mark.parametrize("name,key", response.CASES)
contractions = pytest.mark.parametrize("contraction", list(response.WAYS))


def along(functional: field.Functional) -> np.ndarray:
    """The AO matrix of `u . r`, `u` a seeded unit vector."""
    u = np.random.default_rng(SEED).standard_normal(3)
    return response.dipole(functional, u / np.linalg.norm(u))


@functools.cache
def followed(name: str, key: str) -> dict:
    """The re-converged points of the five-point difference, by `h / STEP`."""
    functional, point = solve.harness(name, key)
    at = response.path(functional, point, along(functional))
    return {k: at(k * STEP) for k in (-2, -1, 1, 2)}


def difference(name: str, key: str, root: int, contraction: str) -> float:
    """`dW_I/dh` along `along`."""
    points = followed(name, key)

    def energy(h: float) -> float:
        there, point = points[round(h / STEP)]
        return nevpt2.total(there, point, root, *response.WAYS[contraction])

    return nevpt2.five_point(energy, STEP)


@cases
@contractions
def test_the_relaxed_dipole_is_the_energys_difference(name, key, contraction):
    """And not without `K(D2)` in the source."""
    functional, point = solve.harness(name, key)
    operator = along(functional)
    for root in range(ROOTS[name]):
        second = response.read(name, key, root, contraction)
        full, without = (
            response.relaxed(functional, point, root, second, kernel=kernel)
            for kernel in (True, False)
        )
        want = difference(name, key, root, contraction)
        error = abs(np.vdot(operator, full.total) - want)
        miss = abs(np.vdot(operator, without.total) - want)
        parts = [full.density, second.density, *full.multipliers.densities]
        parts = " ".join(f"{np.vdot(operator, d):.6f}" for d in parts)
        print(
            f"{name} {key} root {root} {contraction}: {want:.9f}, {error:.1e}; "
            f"without K(D2) {miss:.1e}; D_I, D2, D_z's {parts}"
        )
        assert error < DIFFERENCE
        assert miss > BITE


@cases
@contractions
def test_no_electron_is_added(name, key, contraction):
    functional, _ = solve.harness(name, key)
    overlap = functional.scf.get_ovlp()
    for root in range(ROOTS[name]):
        second = response.read(name, key, root, contraction)
        trace = np.vdot(overlap, second.density)
        print(f"{name} {key} root {root} {contraction}: {trace:.1e}")
        assert abs(trace) < TRACE
        assert np.abs(second.density - second.density.T).max() < 1e-14


@cases
@contractions
def test_the_written_differences_are_these_energies(name, key, contraction):
    """Along a random symmetric `dFbar`, orbital rotation and CI vector, each
    alone."""
    functional, point = solve.harness(name, key)
    rng = np.random.default_rng(SEED)
    here = nevpt2.Integrals.of(functional, point.mo)
    how = response.WAYS[contraction]
    left = functional.scf.get_ovlp() @ point.mo
    nmo = left.shape[1]
    change = rng.standard_normal((nmo, nmo))
    change = left @ (change + change.T) @ left.T / (2 * nmo)
    x = field.random_direction(functional, point, SEED)
    kappa, dc = functional.split(x)
    for root in range(ROOTS[name]):
        c = point.ci[root]
        h = response.step(functional, point, root, contraction)

        def fields(t, c=c):
            return here.e2(c, point.fock + t * change, *how)

        def orbitals(t, c=c):
            mo = point.mo @ field.expm(t * kappa)
            return nevpt2.e2(functional, mo, c, point.fock, *how)

        def vector(t, c=c, d=dc[root]):
            moved = c + t * d
            return here.e2(moved / np.linalg.norm(moved), point.fock, *how)

        second = response.read(name, key, root, contraction)
        rows = [d if r == root else 0 * d for r, d in enumerate(dc)]
        for part, f, got in [
            ("Fbar", fields, np.vdot(second.density, change)),
            (
                "orbitals",
                orbitals,
                second.gradient @ functional.pack(kappa, [0 * d for d in dc]),
            ),
            ("CI", vector, second.gradient @ functional.pack(0 * kappa, rows)),
        ]:
            error = abs(nevpt2.five_point(f, h) - got)
            print(f"{name} {key} root {root} {contraction} {part}: {error:.1e}")
            assert error < WRITTEN


def test_the_differences_are_written_as_made():
    """`correlation` against its own file, on the smallest."""
    functional, point = solve.harness("water", "iefpcm")
    made = response.correlation(functional, point, 0, "pc")
    kept = response.read("water", "iefpcm", 0, "pc")
    errors = [
        np.abs(made.density - kept.density).max(),
        np.abs(made.gradient - kept.gradient).max(),
    ]
    print(errors)
    assert max(errors) < WRITTEN


def test_the_turn_of_two_roots_is_solved_with_the_rest():
    """The operator takes the turn of two roots to its symmetric partner times
    the gap. `E2` has a component along it, between the first and third roots
    of the skewed molecule; dropped, the dipole is missed."""
    functional, point = solve.harness("skewed_sa3", "iefpcm")
    c, _, d = point.ci
    turn, partner = (
        functional.pack(np.zeros_like(functional.hcore), [d, 0 * c, sign * c])
        / np.sqrt(2)
        for sign in (-1, 1)
    )
    # At the averages' weight, 2 w <r|H + Fbar|r>.
    levels = [source.pair_element(functional, point, r, r) for r in (0, 2)]
    pushed = 2 * functional.weights[0] * (levels[1] - levels[0]) * partner
    hessian = HessianVector(functional, point)
    assert np.linalg.norm(hessian(turn) - pushed) < 1e-9

    # What the turn contributes is linear in the source's component: from one
    # root's solves, with and without it.
    second = response.read("skewed_sa3", "iefpcm", 0, "sc")
    full = response.relaxed(functional, point, 0, second)
    component = full.source @ turn
    rest = response.multipliers(functional, point, full.source - component * turn)
    change = (full.multipliers.densities - rest.densities).sum(axis=0)
    slope = np.vdot(along(functional), change) / component
    for contraction in response.WAYS:
        for root in (0, 2):
            second = response.read("skewed_sa3", "iefpcm", root, contraction)
            component = second.gradient @ turn
            miss = abs(component * slope)
            print(f"root {root} {contraction}: {component:.1e}, dropped {miss:.1e}")
            assert miss > BITE


def test_the_written_arrays_stay_small():
    files = list((common.DATA / "nevpt2").glob("*.npy"))
    assert len(files) == 2 * len(response.CASES) * len(response.WAYS)
    assert sum(f.stat().st_size for f in files) < 1 << 20
