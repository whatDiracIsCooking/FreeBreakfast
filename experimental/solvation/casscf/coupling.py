"""The nonadiabatic coupling between two roots of the state-averaged field
(#5904; `../README.md`, "`nonequilibrium`").

The roots are eigenvectors of one `H + Fbar`, eigenvalues `e_I`, so

    <I|dJ/dR> = <I|d(H + Fbar)|J> / (e_J - e_I) + the CSF term

The numerator is a Lagrangian's derivative, as `gradient`'s, with the
symmetrized transition density `D_IJ` for the root's and no nuclei:

- `state`: PySCF's active-space gradient (`nac.sacasscf.grad_elec_active`) at
  the symmetrized transition RDMs, `h + Fbar` in its Fock matrix;
- `explicit`: `explicit.explicit` at `D_IJ` without the nuclei;
- `multipliers`: `gradient.respond` at `H z = -s_IJ`, `s_IJ` the
  `source.pair_source`, and `K(D_IJ)` with it in the overlap's term.

The Z-vector solved here has no component along any averaged root. The turn of
two roots into each other is what the gap divides, not a rotation `E_SA`
determines: at equal weights it leaves `Dbar` and `E_SA` as they are. So `s_IJ`
and the operator are projected off all the roots, and unequal weights are
refused; at those a caller gives the Z-vector, `unequal`'s.

The CSF term, `<I|J>`'s derivative by the basis functions' centres, is PySCF's
own: the field is no function of them beyond what the numerator carries.
"""

from __future__ import annotations

import types
from dataclasses import dataclass

import field
import gradient
import numpy as np
import solve
import source
from explicit import explicit
from hessian_vector import HessianVector
from pyscf import fci
from pyscf.df.grad import casscf as casscf_grad
from pyscf.df.grad import rhf as rhf_grad
from pyscf.nac import sacasscf as nac_sacasscf


@dataclass(frozen=True)
class Coupling:
    """`<I|dJ/dR>`, atoms x 3; the numerator's parts in hartree/bohr."""

    state: np.ndarray
    explicit: np.ndarray
    multipliers: gradient.Response
    # e_J - e_I, hartree.
    gap: float
    # 1/bohr.
    csf: np.ndarray

    @property
    def numerator(self) -> np.ndarray:
        return self.state + self.explicit + self.multipliers.total

    @property
    def total(self) -> np.ndarray:
        """1/bohr."""
        return self.numerator / self.gap + self.csf


def off_the_roots(
    functional: field.Functional, point: field.Point, x: np.ndarray
) -> np.ndarray:
    """`x` with every CI row orthogonal to every root."""
    kappa, ci = functional.split(x)
    rows = [d - sum(c * np.vdot(c, d) for c in point.ci) for d in ci]
    return functional.pack(kappa, rows)


def _state_term(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> np.ndarray:
    """PySCF's active-space gradient at the symmetrized transition RDMs."""
    mo = point.mo
    mc = functional.casscf(mo, functional.hcore + point.fock, [1.0])
    d1, d2 = fci.direct_spin1.trans_rdm12(
        point.ci[bra], point.ci[ket], mc.ncas, mc.nelecas
    )
    d1, d2 = (d1 + d1.T) / 2, (d2 + d2.transpose(1, 0, 3, 2)) / 2
    mc.fcisolver.make_rdm12 = lambda *_, **__: (d1, d2)
    mc.ci = point.ci[ket]
    # Its Fock matrix has an occupied-virtual block.
    mc._tag_gfock_ov_nonzero = True
    return nac_sacasscf.grad_elec_active(
        casscf_grad.Gradients(mc),
        mo_coeff=mo,
        ci=mc.ci,
        eris=mc.ao2mo(mo),
        mf_grad=rhf_grad.Gradients(functional.scf),
        verbose=0,
    )


def _csf_term(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> np.ndarray:
    holder = types.SimpleNamespace(base=functional.casscf(point.mo))
    return nac_sacasscf.nac_csf(
        holder,
        mo_coeff=point.mo,
        ci=list(point.ci),
        # PySCF's order: this is <I|dJ>, as casscf_nac_reference checked it.
        state=(bra, ket),
        mf_grad=rhf_grad.Gradients(functional.scf),
        atmlst=list(range(functional.mol.natm)),
    )


def _multipliers(
    functional: field.Functional, point: field.Point, bra: int, ket: int, source_of
) -> np.ndarray:
    """The Z-vector at equal weights, off every averaged root."""
    assert np.ptp(functional.weights) < 1e-12, "the roots' weights differ"
    rhs = -off_the_roots(functional, point, source_of(functional, point, bra, ket))
    hessian = HessianVector(functional, point)

    def product(x):
        projected = off_the_roots(functional, point, x)
        return off_the_roots(functional, point, hessian(projected))

    # The preconditioner may put a component along the roots back.
    return off_the_roots(
        functional,
        point,
        solve.linear_solve(hessian, product, rhs, gradient.MULTIPLIER_RTOL),
    )


def coupling(
    functional: field.Functional,
    point: field.Point,
    bra: int,
    ket: int,
    pair_kernel: bool = True,
    z: np.ndarray | None = None,
) -> Coupling:
    """`<I|dJ/dR>` at a converged `point`, I = `bra`, J = `ket`.
    `pair_kernel` leaves `K(D_IJ)` out of the right-hand side: wrong, and for
    showing it. `z` is a Z-vector to take instead of solving for the one of
    equal weights; the weights are then any."""
    if z is None:
        source_of = source.pair_source if pair_kernel else source.pair_gradient
        z = _multipliers(functional, point, bra, ket, source_of)
    density = source.pair_density(functional, point, bra, ket)
    e_bra, e_ket = (source.pair_element(functional, point, r, r) for r in (bra, ket))
    return Coupling(
        state=_state_term(functional, point, bra, ket),
        explicit=explicit(functional.solvent, density, point.average, False),
        multipliers=gradient.respond(functional, point, z, density),
        gap=e_ket - e_bra,
        csf=_csf_term(functional, point, bra, ket),
    )
