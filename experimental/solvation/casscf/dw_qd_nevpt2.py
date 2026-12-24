#!/usr/bin/env python3
"""QD-NEVPT2's nuclear gradient under dynamic weights, in the averaged field
(#6417; `../README.md`, "`nonequilibrium`").

A state's energy `W_P = tr rho H_eff`, `rho = c_P c_P^T` held, reads the
weights three times (`docs/nevpt2_gradient.md`, "Dynamic weights", has the
first two):

- through the CASSCF's condition, `dynamic_gradient`'s `u`;
- through the averaged density whose Fock matrix makes the core and virtuals
  canonical, at a fixed `Fbar`: the vacuum's `q`, here `fock_share`;
- through `Dbar` in `Fbar`, wherever `Fbar` is read.

So it is `dynamic_gradient`'s Lagrangian with `qd_nevpt2_gradient`'s source,
and the derivative by the weights at fixed orbitals and CI

    p_r = tr K(d) D_r + fock_share_r,
    d = sum_I rho_II Delta_I + sum_(I != J) rho_IJ D_IJ + D2

The gradient is `qd_nevpt2_gradient`'s expression at the converged weights and
that system's `z`, and `sum_r u_r dE_r/dR`.

Run as a script this differences `H2` (`qd_nevpt2.derivatives`) at `dynamic`'s
points in IEF-PCM into `data/dw_qd_nevpt2/beta<beta>_<contraction>`: `_d2.npy`,
AO pair x root pair, and `_gradient.npy`, `field`'s layout x root pair, the
pairs i >= j row by row. The contractions may be named as arguments. From the
repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        uv run --frozen --group tools python \\
        experimental/solvation/casscf/dw_qd_nevpt2.py [sc|pc]
"""

from __future__ import annotations

import dataclasses
import sys
import time
from dataclasses import dataclass

import common
import dynamic
import gradient as fixed
import nevpt2
import nevpt2_response as correlated
import numpy as np
import qd_nevpt2 as qd
import qd_nevpt2_gradient as qd_gradient
import source
from dynamic_gradient import Response
from explicit import explicit
from nevpt2_gradient import Gradient as Terms

# The method of the written differences.
KEY = "iefpcm"
# `fock_share`'s step, in a weight: its values at 1e-3 and 1e-4 are the same
# to 1e-10 hartree, and at 1e-5 rounding shows.
STEP = 1e-3


def _stem(beta: float, contraction: str) -> str:
    return f"dw_qd_nevpt2/beta{beta:g}_{contraction}"


def write(beta: float, contraction: str, second: qd.Derivatives) -> None:
    i, j = np.tril_indices(second.density.shape[-1])
    m, n = np.tril_indices(len(second.density))
    stem = _stem(beta, contraction)
    common.save(f"{stem}_d2", second.density[m, n][:, i, j])
    common.save(f"{stem}_gradient", second.gradient[:, i, j])


def read(beta: float, contraction: str) -> qd.Derivatives:
    """The written `qd_nevpt2.derivatives` at `dynamic.harness(KEY, beta)`."""
    d2, gradient = (
        np.load(common.DATA / f"{_stem(beta, contraction)}_{part}.npy")
        for part in ("d2", "gradient")
    )

    def full(packed: np.ndarray) -> np.ndarray:
        """The last axis, a symmetric matrix's lower triangle, as two."""
        size = round((np.sqrt(8 * packed.shape[-1] + 1) - 1) / 2)
        i, j = np.tril_indices(size)
        out = np.empty((*packed.shape[:-1], size, size))
        out[..., i, j] = out[..., j, i] = packed
        return out

    density = np.moveaxis(full(d2.T), 0, -1)
    return qd.Derivatives(full(density), full(gradient))


def fock_share(state: dynamic.State, contraction: str, rho: np.ndarray) -> np.ndarray:
    """`d(tr rho H2)/dw_r` through the canonicalizing Fock matrix alone, the
    point and `Fbar` held: a five-point difference, the generator having no
    closed form, less the mean over the roots, which no use of a `p` reads."""
    functional, point = state.functional, state.point
    here = qd.Roots.of(functional, point.mo, point.ci)
    n = len(point.ci)

    def energy(t: float, along: np.ndarray) -> float:
        moved = dataclasses.replace(here, fock_weights=state.weights + t * along)
        second = moved.second(point.fock, *correlated.WAYS[contraction])
        return float(np.vdot(rho, second))

    return np.array(
        [
            nevpt2.five_point(lambda t, a=along: energy(t, a), STEP)
            for along in np.eye(n) - 1 / n
        ]
    )


def by_weights(
    response: Response, contraction: str, rho: np.ndarray, reader: np.ndarray
) -> np.ndarray:
    """`dW_P/dw_r` at fixed orbitals and CI, but for a part common to every r:
    `reader` is what of `rho` reads `Fbar`, the module's `d`."""
    return response.by_weights(reader) + fock_share(response.state, contraction, rho)


@dataclass(frozen=True)
class Gradient:
    """`dW_P/dR` of a held `rho`, hartree/bohr."""

    # `qd_nevpt2_gradient`'s terms, at the whole system's `z`.
    terms: Terms
    # `sum_r u_r dE_r/dR`, atoms x 3.
    weights: np.ndarray
    u: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """Atoms x 3."""
        return self.terms.total + self.weights


def gradient(
    response: Response,
    contraction: str,
    rho: np.ndarray,
    second: qd.Derivatives,
    derivative: np.ndarray,
) -> Gradient:
    """`d(tr rho H_eff)/dR` at `response`'s state and a held symmetric `rho` of
    trace one, `second` this contraction's `qd_nevpt2.derivatives` there and
    `derivative` its part of `qd_nevpt2_gradient.h2_derivatives`. A `response`
    whose field does not move with the weights leaves the third reading out,
    `tr K(d) D_r` with it: wrong, and for showing it."""
    state = response.state
    functional, point = state.functional, state.point
    correlation = second.of(rho)
    roots, pairs = qd_gradient.mixture(functional, point, rho)
    of = roots.source + pairs.source + correlation.gradient
    of = of + source.field_source(functional, point, correlation.density)
    reader = roots.delta + pairs.delta + correlation.density
    found = response.bordered(of, by_weights(response, contraction, rho, reader))
    # At no other density, so its overlap term is D_z's alone.
    answer = fixed.respond(functional, point, found.z, 0 * point.average)
    solvent, average = functional.solvent, point.average
    reference = qd_gradient._sum([(1.0, roots), (1.0, pairs)])
    terms = Terms(
        state=reference.vacuum,
        second=np.tensordot(derivative, rho, 2),
        lagrange=answer.vacuum,
        explicit_state=explicit(solvent, reference.density, average, True),
        explicit_second=explicit(solvent, correlation.density, average, False),
        explicit_response=answer.explicit,
        overlap_state=fixed.overlap_term(functional, point, reference.delta),
        overlap_second=fixed.overlap_term(functional, point, correlation.density),
        overlap_response=answer.overlap,
    )
    return Gradient(terms, response.energies_derivative(found.u), found.u)


def main() -> int:
    for contraction in sys.argv[1:] or nevpt2.CONTRACTIONS:
        for beta in dynamic.BETAS:
            start = time.perf_counter()
            state = dynamic.harness(KEY, beta)
            found = qd.derivatives(state.functional, state.point, contraction)
            write(beta, contraction, found)
            seconds = time.perf_counter() - start
            print(f"{_stem(beta, contraction)}: {seconds:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
