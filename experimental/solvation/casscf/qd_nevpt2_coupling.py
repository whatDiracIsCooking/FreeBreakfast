#!/usr/bin/env python3
"""The nonadiabatic coupling of two QD-NEVPT2 states in the averaged field
(#6416; `../README.md`, "`nonequilibrium`"), `docs/nevpt2_gradient.md`'s ("The
coupling") with the solvent's terms:

    <P|dQ/dR> = h_PQ / (W_Q - W_P) + d_CAS + d_PT2
    h_PQ  = c_P^T (dH_eff/dR) c_Q
    d_CAS = sum_IJ T_IJ <I|dJ/dR>,    T = (c_P c_Q^T - c_Q c_P^T) / 2
    d_PT2 = sum_xy X_xy <x|dy/dR>

- `h_PQ` is `qd_nevpt2_gradient.assemble` at `Effective.mixing(P, Q)`, whose
  trace is zero, so the nuclei leave it.
- `d_CAS`'s `<I|dJ/dR>` are `coupling`'s, their own derivative, gap and
  CSF term each.
- `d_PT2` is the overlap derivative of the first-order wavefunctions, which
  reaches the reference only through its orbitals: `X_xy = sum_IJ T_IJ
  <Psi1_I|E_xy|J>`, on (active, core), (virtual, active) and (virtual, core).
  No Python of the tree computes `X`, so `coupling` returns the first two
  terms, and `orbital_motion` the third of any `X` given.

**A response with a given source.** `answer` is the nuclear derivative of any
function `f(x)` of the orbitals and CI vectors that the averaged field's
stationary point sets, `df/dx = s`: `H z = -s` with the solvent's kernel in
`H`, and then `z`'s own terms, `K(D_z)` in the explicit derivative and the
overlap's (`gradient.respond`). The function reads no `Fbar`, so no `K` of it
joins the source. `density_motion` is `tr X Dbar`'s and `orbital_motion`
`d_PT2`'s, each with its own basis motion.

Run as a script this prints the README's tables. From the repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        uv run --frozen --group tools python \\
        experimental/solvation/casscf/qd_nevpt2_coupling.py
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass

import coupling as casscf_coupling
import field
import gradient
import nevpt2_gradient
import nevpt2_response as response
import numpy as np
import qd_nevpt2 as qd
import qd_nevpt2_gradient as qd_gradient
import solve
from hessian_vector import HessianVector


def antisymmetric(vectors: np.ndarray, bra: int, ket: int) -> np.ndarray:
    """`T` of states `bra` and `ket`, `vectors` one a column."""
    mixed = np.outer(vectors[:, bra], vectors[:, ket])
    return (mixed - mixed.T) / 2


def root_couplings(
    functional: field.Functional, point: field.Point
) -> dict[tuple[int, int], casscf_coupling.Coupling]:
    """`<I|dJ/dR>` of every pair I < J, at equal weights."""
    pairs = itertools.combinations(range(len(point.ci)), 2)
    return {pair: casscf_coupling.coupling(functional, point, *pair) for pair in pairs}


@dataclass(frozen=True)
class Coupling:
    """`<P|dQ/dR>` but for `d_PT2`, atoms x 3."""

    # h_PQ by its terms, hartree/bohr.
    numerator: nevpt2_gradient.Gradient
    # W_Q - W_P, hartree.
    gap: float
    # d_CAS, 1/bohr.
    casscf: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """1/bohr."""
        return self.numerator.total / self.gap + self.casscf


def coupling(
    functional: field.Functional,
    point: field.Point,
    states: qd.Effective,
    bra: int,
    ket: int,
    second: qd.Derivatives,
    derivative: np.ndarray,
    roots: dict[tuple[int, int], casscf_coupling.Coupling],
) -> Coupling:
    """P = `bra`, Q = `ket` of `states`; `second` and `derivative` as
    `qd_nevpt2_gradient.assemble`'s, `roots` `root_couplings`'."""
    rho = states.mixing(bra, ket)
    mixed = antisymmetric(states.vectors, bra, ket)
    return Coupling(
        numerator=qd_gradient.assemble(functional, point, rho, second, derivative),
        gap=states.energies[ket] - states.energies[bra],
        casscf=sum(2 * mixed[pair] * d.total for pair, d in roots.items()),
    )


@dataclass(frozen=True)
class Motion:
    """A function's nuclear derivative, atoms x 3."""

    # At fixed coefficients but for the overlap's, S^-1/2.
    basis: np.ndarray
    # Of the orbitals and the CI vectors, with the solvent's terms apart.
    answer: gradient.Response

    @property
    def total(self) -> np.ndarray:
        return self.basis + self.answer.total


def answer(
    functional: field.Functional,
    point: field.Point,
    source: np.ndarray,
    kernel: bool = True,
) -> gradient.Response:
    """The orbitals' and CI vectors' share, `source` the function's gradient
    in `field`'s layout. `kernel` leaves `K` out of the operator: wrong, and
    for showing it."""
    hessian = HessianVector(functional, point)
    product = hessian if kernel else hessian.vacuum
    z = solve.linear_solve(hessian, product, -source, response.MULTIPLIER_RTOL)
    return gradient.respond(functional, point, z, 0 * point.average)


def _by_atom(functional: field.Functional, rows: np.ndarray) -> np.ndarray:
    """The sums of `rows`, 3 x AO, over each atom's functions."""
    slices = functional.mol.aoslice_by_atom()
    return np.array([rows[:, a:b].sum(axis=1) for *_, a, b in slices])


def density_motion(
    functional: field.Functional,
    point: field.Point,
    x: np.ndarray,
    kernel: bool = True,
) -> Motion:
    """`d(tr X Dbar)/dR` of a fixed symmetric AO matrix `x`."""
    # dDbar = -1/2 (P S' Dbar + Dbar S' P), as `gradient.overlap_term`'s.
    half = point.average @ x @ point.mo @ point.mo.T
    s1 = -functional.mol.intor("int1e_ipovlp", comp=3)
    basis = -np.einsum("xij,ij->xi", s1, half + half.T)
    source = functional.average_gradient(point, x)
    return Motion(
        _by_atom(functional, basis), answer(functional, point, source, kernel)
    )


def orbital_motion(
    functional: field.Functional,
    point: field.Point,
    x: np.ndarray,
    kernel: bool = True,
) -> Motion:
    """`sum_pq x_pq <p|dq/dR>` of an MO matrix `x`, not symmetric, zero within
    the core, the active space and the virtuals: there the orbitals'
    derivative is a choice."""
    turned = x - x.T
    assert not (turned * ~(functional._pairs | functional._pairs.T)).any()
    # <p|dq> of the basis functions, less half the overlap's derivative.
    s1 = functional.mol.intor("int1e_ipovlp", comp=3)
    ao = point.mo @ turned @ point.mo.T
    basis = np.einsum("xij,ij->xi", s1, ao) / 2
    source = functional.pack(turned, [0 * c for c in point.ci])
    return Motion(
        _by_atom(functional, basis), answer(functional, point, source, kernel)
    )


def main() -> int:
    """The largest element of each term: h_PQ's in hartree/bohr, the rest
    1/bohr."""
    for name, key in qd.CASES:
        functional, point = solve.harness(name, key)
        roots = root_couplings(functional, point)
        for how, derivative in qd_gradient.h2_derivatives(functional, point).items():
            states = qd.effective(functional, point, *response.WAYS[how])
            second = qd.read(name, key, how)
            for pair in itertools.combinations(range(len(point.ci)), 2):
                got = coupling(
                    functional, point, states, *pair, second, derivative, roots
                )
                shown = {
                    **vars(got.numerator),
                    "h_PQ": got.numerator.total,
                    "h_PQ / gap": got.numerator.total / got.gap,
                    "d_CAS": got.casscf,
                }
                shown["explicit_response"] = got.numerator.explicit_response.sum(axis=0)
                print(f"{name} {key} {how} {pair}, gap {got.gap:.4f}")
                for term, value in shown.items():
                    print(f"  {term}: {np.abs(value).max():.1e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
