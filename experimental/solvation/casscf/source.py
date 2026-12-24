"""The derivative of one root's energy in the averaged field, and of the
matrix element between two (#5902; `../README.md`, "`nonequilibrium`").

    root I:     d(E_I + g_I)/dx        = d<I|H + Fbar|I> + C[K(Delta_I)]
    pair I, J:  d<I|H + Fbar|J>/dx     = d<I|H + Fbar|J> + C[K(D_IJ)]

each first term at a fixed `Fbar`, `Delta_I = D_I - Dbar`, `D_IJ` the
symmetrized transition density, and `C` `Functional.average_gradient`: the
orbital gradient of `tr K Dbar` and, for **every** root r, the CI source
`2 w_r P_r K c_r`. Neither energy is stationary in `Dbar`, which `Fbar` is a
function of; their weighted sum over the roots, `E_SA`, is. All are laid out
as `field`'s gradients.
"""

from __future__ import annotations

import field
import numpy as np
from pyscf import fci
from pyscf.mcscf import newton_casscf


def field_source(
    functional: field.Functional, point: field.Point, density: np.ndarray
) -> np.ndarray:
    """`C[K(density)]`: what a density that reads `Fbar` adds to a
    right-hand side because `Fbar` moves with `Dbar`."""
    return functional.average_gradient(point, functional.solvent.kernel(density))


def root_source(
    functional: field.Functional, point: field.Point, root: int
) -> np.ndarray:
    """`d(E_I + g_I)/dx` of root I."""
    delta = point.densities[root] - point.average
    return functional.root_gradient(point, root) + field_source(
        functional, point, delta
    )


def pair_density(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> np.ndarray:
    """`D_IJ = (D^IJ + D^JI) / 2`, an AO matrix. The core's share is
    `<I|J>`'s, zero for two orthogonal roots."""
    mc = functional.casscf(point.mo)
    ncas, ncore = mc.ncas, mc.ncore
    core, active = point.mo[:, :ncore], point.mo[:, ncore : ncore + ncas]
    c, d = point.ci[bra], point.ci[ket]
    t = fci.direct_spin1.trans_rdm1(c, d, ncas, mc.nelecas)
    t = active @ ((t + t.T) / 2) @ active.T
    return t + 2 * np.vdot(c, d) * core @ core.T


def _sigma(mc, mo: np.ndarray, c: np.ndarray) -> np.ndarray:
    """`H c` of `mc`'s Hamiltonian, its core and nuclei included."""
    h1, e_core = mc.get_h1eff(mo)
    ncas, nelec = mc.ncas, mc.nelecas
    h2 = fci.direct_spin1.absorb_h1e(h1, mc.get_h2eff(mo), ncas, nelec, 0.5)
    return fci.direct_spin1.contract_2e(h2, c, ncas, nelec) + e_core * c


def pair_element(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> float:
    """`<I|H + Fbar|J>`, hartree, `H` with the nuclear repulsion. At I = J it
    is `E_I + tr Fbar D_I`, not `E_I + g_I`."""
    mc = functional.casscf(point.mo, functional.hcore + point.fock)
    return float(np.vdot(point.ci[bra], _sigma(mc, point.mo, point.ci[ket])))


def pair_gradient(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> np.ndarray:
    """`d<I|H + Fbar|J>/dx` at a fixed `Fbar`. The orbitals' is polarized,
    a quarter of the difference of `c_I + c_J`'s and `c_I - c_J`'s."""
    mo = point.mo
    c, d = point.ci[bra], point.ci[ket]
    mc = functional.casscf(mo, functional.hcore + point.fock, [1.0])
    eris = mc.ao2mo(mo)
    rotations = functional.size - len(point.ci) * c.size
    orbital = np.zeros(rotations)
    for vector, sign in [(c + d, 1), (c - d, -1)]:
        square = np.vdot(vector, vector)
        # I = J has no difference.
        if square > 0:
            unit = vector / np.sqrt(square)
            g, *_ = newton_casscf.gen_g_hop(mc, mo, unit, eris)
            orbital += sign / 4 * square * g[:rotations]
    rows = [np.zeros_like(v) for v in point.ci]
    rows[bra] = rows[bra] + _sigma(mc, mo, d)
    rows[ket] = rows[ket] + _sigma(mc, mo, c)
    flat = np.concatenate([orbital, *(np.ravel(r) for r in rows)])
    return functional.project(point, flat)


def pair_source(
    functional: field.Functional, point: field.Point, bra: int, ket: int
) -> np.ndarray:
    """`d<I|H + Fbar|J>/dx`, `Fbar` moving with `Dbar`."""
    density = pair_density(functional, point, bra, ket)
    return pair_gradient(functional, point, bra, ket) + field_source(
        functional, point, density
    )
