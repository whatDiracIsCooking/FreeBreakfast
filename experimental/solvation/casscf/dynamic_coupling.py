"""The nonadiabatic coupling between two roots under dynamic weights, in the
averaged field (#6412; `../README.md`, "`nonequilibrium`").

The roots are eigenvectors of one `H + Fbar` whatever the weights are, so the
numerator is still `F = <I|H + Fbar|J>`, over the gap, and `dynamic_gradient`'s
Lagrangian is `F`'s:

- the source is `unequal.pair_source`: `Fbar` moves with the orbitals, the CI
  out of the averaged roots' space and the turns at their weight differences,
  and the element's own derivative by the turns, which the gap divides, is out;
- `p_r = tr K(D_IJ) D_r`: `Fbar` moves with the weights;
- `sum_r u_r dE_r/dR` joins the numerator.
"""

from __future__ import annotations

from dataclasses import dataclass

import coupling as equal
import numpy as np
import source
import unequal
from dynamic_gradient import Response


@dataclass(frozen=True)
class Coupling:
    """`<I|dJ/dR>`, atoms x 3."""

    # `coupling.Coupling` at this Z-vector: its `gap`, its `csf` and the
    # fixed-weight part of the numerator.
    fixed: equal.Coupling
    # `sum_r u_r dE_r/dR`, hartree/bohr.
    weights: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """1/bohr."""
        return self.fixed.total + self.weights / self.fixed.gap


def coupling(response: Response, bra: int, ket: int, how: str = "bordered") -> Coupling:
    """`<I|dJ/dR>` at `response`'s state, I = `bra`, J = `ket`, by
    `Response.bordered` or `Response.eliminated`."""
    functional, point = response.state.functional, response.state.point
    of = unequal.pair_source(functional, point, bra, ket)
    p = response.by_weights(source.pair_density(functional, point, bra, ket))
    found = getattr(response, how)(of, p)
    return Coupling(
        fixed=equal.coupling(functional, point, bra, ket, z=found.z),
        weights=response.energies_derivative(found.u),
    )
