"""A root's gradient and a coupling where the averaged roots' weights are fixed
and differ (#6401; `../README.md`, "`nonequilibrium`").

A turn of two averaged roots by a small angle t, `c_I + t c_J` and
`c_J - t c_I`, changes `Dbar` by `2 t (w_I - w_J) D_IJ`, zero at equal weights
alone. So `Fbar` moves with it and the turns stay in the Z-vector's space: a CI
row is projected off its own root and no other.

- **Gradient.** `gradient.root_gradient` is that already, at any weights;
  its Z-vector is `multipliers` of `source.root_source`.
- **Coupling.** `coupling` is `coupling.coupling` at `multipliers` of
  `pair_source`. Of `d<I|H + Fbar|J>/dx` the CI rows at a fixed `Fbar`,
  `e_J c_J` in I's and `e_I c_I` in J's, are the element's own derivative by the
  turn, what the gap divides: they stay out. Those of `K(D_IJ)` are `Fbar`'s
  motion with the turns: they stay in.

The operator is not singular along the turns at any positive weights. Over the
two rows' components `(<J|dc_I>, <I|dc_J>)` it is, without the kernel,
`diag(2 w_I (e_J - e_I), 2 w_J (e_I - e_J))`. At equal weights the source there
is the same in both, the solution a turn, and a turn's part in the derivative
zero, so the result is `coupling.py`'s.
"""

from __future__ import annotations

import coupling as equal
import field
import gradient
import numpy as np
import solve
import source
from hessian_vector import HessianVector


def pair_source(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> np.ndarray:
    """`d<I|H + Fbar|J>/dx`, `Fbar` moving with `Dbar`, less the element's own
    derivative by the turns of the averaged roots."""
    fixed = source.pair_gradient(functional, point, bra, ket)
    density = source.pair_density(functional, point, bra, ket)
    return equal.off_the_roots(functional, point, fixed) + source.field_source(
        functional, point, density
    )


def multipliers(
    functional: field.Functional, point: field.Point, of: np.ndarray
) -> np.ndarray:
    """`z` of `H z = -of`, the turns of the averaged roots in its space. `of`
    is a source at `point`: `source.root_source`, `pair_source` or any other
    laid out as a gradient."""
    hessian = HessianVector(functional, point)
    return solve.linear_solve(hessian, hessian, -of, gradient.MULTIPLIER_RTOL)


def coupling(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> equal.Coupling:
    """`<I|dJ/dR>` at a converged `point` of any fixed weights, I = `bra`,
    J = `ket`."""
    z = multipliers(functional, point, pair_source(functional, point, bra, ket))
    return equal.coupling(functional, point, bra, ket, z=z)
