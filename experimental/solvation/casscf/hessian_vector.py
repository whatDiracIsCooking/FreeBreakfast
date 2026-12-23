"""The second derivative of `field`'s functional on a vector, with the
solvent's kernel (#5901; `../README.md`, "`nonequilibrium`").

    H x = H_vac[h + Fbar] x + C[K(dDbar)],  dDbar = sum_r w_r dD_r[x]

`H_vac` is PySCF's coupled orbital-CI product, `gen_g_hop`'s `h_op`, at
`h + Fbar`: the derivative of the gradient at a fixed `Fbar`. `C` is the
contraction of an AO matrix back onto the orbitals and every root's CI row,
`Functional.average_gradient`. `H_vac` has no block between the CI rows of two
roots; `C[K(.)]` does, because each root's vector moves the one `Dbar`.

`x` and `H x` are laid out as `field`'s directions and gradients. `H` is the
second derivative of `E_SA(move(point, x))` at x = 0 on the directions, those
with every `dc_r` orthogonal to `c_r`, and zero on the rest: off a stationary
point it is the difference of `Functional.gradient_from`, not of `gradient`.
"""

from __future__ import annotations

import field
import numpy as np
from pyscf import fci
from pyscf.mcscf import newton_casscf


def density_changes(
    functional: field.Functional, point: field.Point, x: np.ndarray
) -> np.ndarray:
    """`dD_r[x]`, each root's AO density's first-order change, one after
    another: every root's from `kappa`, and root r's from `dc_r`."""
    mc = functional.casscf(point.mo)
    ncas, nelec = mc.ncas, mc.nelecas
    occupied = slice(mc.ncore, mc.ncore + ncas)
    kappa, ci = functional.split(functional.project(point, x))
    changes = []
    for c, dc in zip(point.ci, ci, strict=True):
        d = np.zeros_like(kappa)
        d[np.diag_indices(mc.ncore)] = 2
        d[occupied, occupied] = fci.direct_spin1.make_rdm1(c, ncas, nelec)
        change = kappa @ d - d @ kappa
        transition = fci.direct_spin1.trans_rdm1(dc, c, ncas, nelec)
        change[occupied, occupied] += transition + transition.T
        changes.append(point.mo @ change @ point.mo.T)
    return np.array(changes)


class HessianVector:
    """`H` at one point; calling it is the product."""

    def __init__(self, functional: field.Functional, point: field.Point):
        self.functional, self.point = functional, point
        mc = functional.casscf(point.mo, functional.hcore + point.fock)
        ci = list(point.ci) if len(point.ci) > 1 else point.ci[0]
        # `diagonal` is `H_vac`'s, what a Krylov solve preconditions with.
        _, _, self._h_op, self.diagonal = newton_casscf.gen_g_hop(
            mc, point.mo, ci, mc.ao2mo(point.mo)
        )

    def vacuum(self, x: np.ndarray) -> np.ndarray:
        """`H_vac x`: the product at a fixed `Fbar`."""
        project = self.functional.project
        return project(self.point, self._h_op(project(self.point, x)))

    def solvent(self, x: np.ndarray) -> np.ndarray:
        """`C[K(dDbar[x])]`."""
        changes = density_changes(self.functional, self.point, x)
        change = np.einsum("r,rmn->mn", self.functional.weights, changes)
        kernel = self.functional.solvent.kernel(change)
        return self.functional.average_gradient(self.point, kernel)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.vacuum(x) + self.solvent(x)
