"""`qd_nevpt2_coupling.py`: the two terms of the coupling, and the response to
a given one-particle source, against re-converged differences (#6416)."""

from __future__ import annotations

import functools

import common
import nevpt2
import nevpt2_gradient
import nevpt2_response as response
import numpy as np
import pytest
import qd_nevpt2 as qd
import qd_nevpt2_coupling as qd_coupling
import qd_nevpt2_gradient as qd_gradient
import solve
from pyscf import gto

# Hartree/bohr, and 1/bohr.
DIFFERENCE = 1e-6
# Hartree/bohr.
SYMMETRIC = 1e-9
# Of the value.
RESPONSE = 1e-6
SEED = 6416
# Bohr. The largest of `nevpt2_gradient`'s table: the skewed molecule's SC
# allows it, and what the points' convergence leaves is divided by it.
STEP = 3e-4

NAME, KEY = "skewed_sa3", "iefpcm"
PAIRS = [(0, 1), (0, 2), (1, 2)]
contractions = pytest.mark.parametrize("contraction", nevpt2.CONTRACTIONS)


@functools.cache
def direction() -> np.ndarray:
    """A seeded unit displacement, atoms x 3."""
    functional, _ = solve.harness(NAME, KEY)
    drawn = np.random.default_rng(SEED).standard_normal(
        (len(functional.case["atoms"]), 3)
    )
    return drawn / np.linalg.norm(drawn)


@functools.cache
def displaced() -> dict:
    """The re-converged functional and point by `h / STEP`: Newton steps from
    the point, so the roots keep their order and signs."""
    functional, point = solve.harness(NAME, KEY)
    found = {
        k: nevpt2_gradient.follow(functional, point, k * STEP * direction())
        for k in (-2, -1, 1, 2)
    }
    for _, moved in found.values():
        kept = [np.vdot(c, d) for c, d in zip(point.ci, moved.ci, strict=True)]
        assert min(kept) > 0.999, "a root swapped or turned over"
    return found


def difference(value) -> np.ndarray:
    """The five-point difference of `value(functional, point)`."""
    return nevpt2.five_point(lambda h: value(*displaced()[round(h / STEP)]), STEP)


@functools.cache
def derivatives() -> dict:
    return qd_gradient.h2_derivatives(*solve.harness(NAME, KEY))


@functools.cache
def roots() -> dict:
    return qd_coupling.root_couplings(*solve.harness(NAME, KEY))


@functools.cache
def states(contraction: str) -> qd.Effective:
    return qd.effective(*solve.harness(NAME, KEY), *response.WAYS[contraction])


@functools.cache
def pair(contraction: str, bra: int, ket: int) -> qd_coupling.Coupling:
    return qd_coupling.coupling(
        *solve.harness(NAME, KEY),
        states(contraction),
        bra,
        ket,
        qd.read(NAME, KEY, contraction),
        derivatives()[contraction],
        roots(),
    )


@contractions
def test_the_numerator_is_the_matrixs_difference(contraction):
    """`c_P^T H_eff c_Q` of the displaced `H_eff`, `c` held."""
    c = states(contraction).vectors
    moved = difference(
        lambda *at: qd.effective(*at, *response.WAYS[contraction]).matrix
    )
    want = c.T @ moved @ c
    for bra, ket in PAIRS:
        got = pair(contraction, bra, ket)
        value = np.vdot(got.numerator.total, direction())
        error = abs(value - want[bra, ket])
        print(f"{contraction} {bra}{ket}: {want[bra, ket]:.8f}, {error:.1e}")
        for left_out in ("explicit_second", "overlap_second", "overlap_response"):
            size = np.vdot(getattr(got.numerator, left_out), direction())
            print(f"  {left_out} {abs(size):.1e}")
        assert error < DIFFERENCE


@functools.cache
def overlaps() -> np.ndarray:
    """`d<I(R0)|J(R0 + h along)>/dh`."""
    functional, point = solve.harness(NAME, KEY)
    mc = functional.casscf(point.mo)
    space = mc.ncore, mc.ncas, mc.nelecas

    def overlap(there, moved):
        here = functional.mol, point.mo, point.ci
        return common.nac.ci_overlap(*here, there.mol, moved.mo, moved.ci, *space)

    return difference(overlap)


@contractions
def test_the_casscf_term_is_the_mixed_overlaps_difference(contraction):
    c = states(contraction).vectors
    want = c.T @ overlaps() @ c
    for bra, ket in PAIRS:
        got = np.vdot(pair(contraction, bra, ket).casscf, direction())
        error = abs(got - want[bra, ket])
        print(f"{contraction} {bra}{ket}: {want[bra, ket]:.8f}, {error:.1e}")
        assert error < DIFFERENCE


@contractions
def test_the_numerator_is_symmetric(contraction):
    """Of Q and P, and what two states' gradients at the held `(c_P +- c_Q)
    / sqrt(2)` differ by, their nuclei and all."""
    functional, point = solve.harness(NAME, KEY)
    bra, ket = 0, 2
    got = pair(contraction, bra, ket)
    other = pair(contraction, ket, bra)
    p, q = states(contraction).vectors[:, [bra, ket]].T
    halves = [
        qd_gradient.assemble(
            functional,
            point,
            np.outer(v, v) / 2,
            qd.read(NAME, KEY, contraction),
            derivatives()[contraction],
        ).total
        for v in (p + q, p - q)
    ]
    want = (halves[0] - halves[1]) / 2
    swapped = np.abs(got.numerator.total - other.numerator.total).max()
    polarized = np.abs(got.numerator.total - want).max()
    turned = np.abs(got.total + other.total).max()
    print(f"{contraction}: {swapped:.1e}, {polarized:.1e}; <P|dQ> {turned:.1e}")
    assert max(swapped, polarized) < SYMMETRIC
    assert turned < DIFFERENCE


def symmetric() -> np.ndarray:
    """A seeded symmetric AO matrix, its elements of order one."""
    nao = solve.harness(NAME, KEY)[1].mo.shape[0]
    x = np.random.default_rng(SEED).standard_normal((nao, nao))
    return (x + x.T) / 2


def test_the_response_is_the_densitys_difference():
    """`tr X dDbar` of a seeded symmetric `X`, and not without `K` in the
    operator."""
    functional, point = solve.harness(NAME, KEY)
    x = symmetric()
    want = difference(lambda _, moved: np.vdot(x, moved.average))
    full, without = (
        qd_coupling.density_motion(functional, point, x, kernel)
        for kernel in (True, False)
    )
    check(want, full, without)


def test_the_response_is_the_orbitals_difference():
    """`d_PT2`'s form, `sum X_pq <p|dq>` of a seeded `X` on (active, core),
    (virtual, active) and (virtual, core)."""
    functional, point = solve.harness(NAME, KEY)
    pairs = functional._pairs
    x = np.random.default_rng(SEED).standard_normal(pairs.shape) * pairs

    def moved_overlap(there, moved):
        s = gto.intor_cross("int1e_ovlp", functional.mol, there.mol)
        return np.vdot(x, point.mo.T @ s @ moved.mo)

    want = difference(moved_overlap)
    full, without = (
        qd_coupling.orbital_motion(functional, point, x, kernel)
        for kernel in (True, False)
    )
    check(want, full, without)


def check(want: float, full: qd_coupling.Motion, without: qd_coupling.Motion):
    error, miss = (
        abs(np.vdot(m.total, direction()) / want - 1) for m in (full, without)
    )
    parts = {
        "basis": full.basis,
        "vacuum": full.answer.vacuum,
        "explicit": full.answer.explicit.sum(axis=0),
        "overlap": full.answer.overlap,
    }
    sizes = ", ".join(f"{k} {np.vdot(v, direction()):.2e}" for k, v in parts.items())
    print(f"{want:.8f}, relative {error:.1e}; without K {miss:.1e}; {sizes}")
    assert error < RESPONSE
    assert miss > 10 * RESPONSE
