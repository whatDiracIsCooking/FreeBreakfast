#!/usr/bin/env python3
"""QD-NEVPT2's nuclear gradient in the averaged field (#6415; `../README.md`,
"`nonequilibrium`").

`nevpt2_gradient`'s assembly at `qd_nevpt2`'s mixed densities. With `rho`
symmetric over the averaged roots and `E[rho] = tr rho H_eff`, `rho` held,

- the reference state is the mixture `sum_IJ rho_IJ <I|H + Fbar|J>` and the
  field's shares: its vacuum derivative, density `sum rho_IJ D_IJ`, what of it
  reads `Fbar`, `sum rho_II Delta_I + sum_(I != J) rho_IJ D_IJ`, and source are
  the roots' and the pairs' summed (`mixture`);
- `H2`'s own derivative, at a fixed AO matrix `Fbar` and fixed vectors, is a
  five-point difference over displaced integrals (`h2_derivatives`);
- the rest is `nevpt2_gradient.assemble`'s: the solvent's closed forms and one
  Z-vector.

`rho = c_P c_P^T` is state P's gradient, since `c_P` is an eigenvector. A
`rho` of trace zero, `Effective.mixing(P, Q)`, is the numerator of a coupling:
the nuclei enter with the trace.

**The turn of two averaged roots** changes `H2` and not `Dbar`, so its
multiplier comes from the gap, and there are two transition densities, kept
apart. `rho_IJ D_IJ` is `H_eff`'s, in `mixture`. The multiplier's is in `D_z`:
the solve is over directions that let two vectors lose their orthogonality,
where the turn, `c_J` in I's row and `-c_I` in J's, has no density in `Dbar`
at equal weights, so no `K` answers it, and `H` takes it to the gap times its
symmetric partner, whose share of `z` is the multiplier and whose density is
`D_IJ`. That share is in `explicit_response[1]` and `overlap_response`, as any
CI response is. Neither the gap nor the pair is written out, and
`coupling`'s projection off the roots is not taken.

Run as a script this prints the README's table of the terms. From the
repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        uv run --frozen --group tools python \\
        experimental/solvation/casscf/qd_nevpt2_gradient.py
"""

from __future__ import annotations

import dataclasses
import itertools
import sys

import coupling
import field
import nevpt2
import nevpt2_gradient
import nevpt2_response as response
import numpy as np
import qd_nevpt2 as qd
import solve
import source
from explicit import explicit
from nevpt2_gradient import Gradient, Reference


def h2_derivatives(
    functional: field.Functional, point: field.Point, h: float | None = None
) -> dict[str, np.ndarray]:
    """`H2`'s nuclear derivative by contraction, atoms x 3 x root x root, at a
    fixed AO `Fbar` and fixed vectors; `h` the least of `qd_nevpt2.step`'s if
    not given."""
    here = qd.Roots.of(functional, point.mo, point.ci)
    h = h or min(qd.step(here, point.fock, how) for how in response.WAYS)

    def seconds(there: nevpt2.Integrals) -> np.ndarray:
        roots = dataclasses.replace(here, integrals=there)
        return np.array(
            [roots.second(point.fock, *way) for way in response.WAYS.values()]
        )

    values = nevpt2_gradient.displaced_derivative(functional, point, seconds, h)
    return {how: values[:, :, i] for i, how in enumerate(response.WAYS)}


def pair_reference(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> Reference:
    """`Reference` of `<I|H + Fbar|J>`, I != J: no nuclei."""
    density = source.pair_density(functional, point, bra, ket)
    return Reference(
        vacuum=coupling._state_term(functional, point, bra, ket),
        density=density,
        delta=density,
        source=source.pair_source(functional, point, bra, ket),
    )


def _sum(parts: list[tuple[float, Reference]]) -> Reference:
    names = [f.name for f in dataclasses.fields(Reference)]
    return Reference(**{n: sum(w * getattr(r, n) for w, r in parts) for n in names})


def mixture(
    functional: field.Functional, point: field.Point, rho: np.ndarray
) -> tuple[Reference, Reference]:
    """The reference state of a symmetric `rho`, the roots' share and the
    pairs'."""
    n = len(point.ci)
    assert np.array_equal(rho, rho.T) and rho.shape == (n, n)
    roots = [(rho[r, r], Reference.of(functional, point, r)) for r in range(n)]
    nothing = (0.0, roots[0][1])
    pairs = [
        (2 * rho[i, j], pair_reference(functional, point, i, j))
        for i, j in itertools.combinations(range(n), 2)
    ]
    return _sum(roots), _sum([nothing, *pairs])


def assemble(
    functional: field.Functional,
    point: field.Point,
    rho: np.ndarray,
    second: qd.Derivatives,
    derivative: np.ndarray,
    kernel: bool = True,
    pairs: bool = True,
) -> Gradient:
    """`dE[rho]/dR` at a stationary `point` and a held `rho`, `derivative` one
    contraction's of `h2_derivatives`. `kernel` leaves `K(D2)` out of the
    source: wrong, and for showing it. `pairs` leaves `rho_IJ <I|H + Fbar|J>`
    out throughout, which changes the split alone."""
    roots, between = mixture(functional, point, rho)
    found = nevpt2_gradient.assemble(
        functional,
        point,
        _sum([(1.0, roots), (float(pairs), between)]),
        second.of(rho),
        np.tensordot(derivative, rho, 2),
        kernel,
    )
    # `nevpt2_gradient`'s has one molecule's nuclei, and here are tr rho.
    missing = np.trace(rho) - 1
    if abs(missing) < field.NORMALIZED:
        return found
    average = point.average
    nuclei = explicit(functional.solvent, 0 * average, average, True)
    return dataclasses.replace(
        found, explicit_state=found.explicit_state + missing * nuclei
    )


def main() -> int:
    """The largest element of each term, hartree/bohr."""
    for name, key in qd.CASES:
        functional, point = solve.harness(name, key)
        for how, derivative in h2_derivatives(functional, point).items():
            here = qd.effective(functional, point, *response.WAYS[how])
            second = qd.read(name, key, how)
            for state in range(len(point.ci)):
                rho = here.mixing(state)
                got = assemble(functional, point, rho, second, derivative)
                _, between = mixture(functional, point, rho)
                solvent = explicit(
                    functional.solvent, between.density, point.average, False
                )
                shown = {
                    "total": got.total,
                    **vars(got),
                    "the pairs' vacuum": between.vacuum,
                    "their explicit": solvent,
                    "their overlap": nevpt2_gradient.gradient.overlap_term(
                        functional, point, between.delta
                    ),
                }
                for term, value in shown.items():
                    size = np.abs(np.atleast_3d(value)).max()
                    print(f"{name} {key} {how} {state} | {term} | {size:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
