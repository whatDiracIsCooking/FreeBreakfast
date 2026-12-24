#!/usr/bin/env python3
"""A root's nuclear gradient under dynamic weights, in the averaged field
(#6408; `../README.md`, "`nonequilibrium`").

At a `dynamic.State` the point answers a displacement through two conditions,
`g(x, w) = dE_SA/dx = 0` and `w = W(E(x, w))`, `E_r` root r's whole `E_r +
g_r`. A function `F(x, w)` has the Lagrangian

    F + z . g + y . (W(E) - w)

With `s = dF/dx` and `p_r = dF/dw_r`, each at the other fixed, and `u = J^T y`,
stationarity in `x` and in `w` is

    H z + sum_r u_r b_r = -s
    u = J^T (p + b z + M u)

`b_r`, `J` and `M` `dynamic`'s: `b_r` is both `dg/dw_r` and `dE_r/dx`, `M` is
`dE_r/dw_s`, each but for a part common to every root, which `J^T` drops on
the one side and `sum u = 0` on the other. Then

    dF/dR = the explicit derivative of F + z . g + sum_r u_r E_r

the fixed-weight Lagrangian at the converged weights and one more mix of the
roots' energies. The kernel `K(sum_r dw_r D_r)` of the weights' motion of the
field is in three places: `b z`, `M` and `p`.

`Response(state)` solves it for any `s` and `p`: `bordered` as one dense system
of `nroots` unknowns beside `H`'s, `eliminated` from fixed-weight Z-vectors, one
a root. `energies_derivative(u)` is the added mix. `root_gradient` takes
`F = E_I + g_I`, whose `p_r = tr K(D_I - Dbar) D_r`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import dynamic
import field
import gradient
import numpy as np
import source
import unequal
from explicit import explicit
from hessian_vector import HessianVector
from pyscf.df.grad import casscf as casscf_grad

# The bordered matrix's singular values taken as zero, relative to the largest:
# the turns of roots of equal weights.
REDUNDANT = 1e-13


@dataclass(frozen=True)
class Multipliers:
    """`z`, laid out as a direction, and `u`, one a root and of sum zero."""

    z: np.ndarray
    u: np.ndarray


class Response:
    """The response of `state`'s point and weights. `moves` leaves `K(sum_r
    dw_r D_r)` out if false: wrong, and for showing it."""

    def __init__(self, state: dynamic.State, moves: bool = True):
        self.state, self.moves = state, moves
        functional, point = state.functional, state.point
        self.j = dynamic.weights_derivative(state.beta, state.totals)
        # dE_r/dx, and dg/dw_r.
        self.rows = dynamic.weight_rows(functional, point)
        self.m = dynamic.field_response(functional, point)
        self.by_weight = self.rows
        if not moves:
            self.m = 0 * self.m
            self.by_weight = np.array(
                [functional.root_gradient(point, r) for r in range(len(self.j))]
            )

    def by_weights(self, density: np.ndarray) -> np.ndarray:
        """`tr K(density) D_r`: the `p` of an `F` that reads `Fbar` through
        `tr density Fbar`, `density` a symmetric AO matrix. The nuclei's part,
        common to every r, is absent."""
        functional, point = self.state.functional, self.state.point
        kernel = functional.solvent.kernel(density)
        return self.moves * np.einsum("rmn,mn->r", point.densities, kernel)

    def adjoint(self, p: np.ndarray) -> np.ndarray:
        """`(1 - J^T M)^-1 J^T p`, `u` at `z = 0`: the transpose of
        `dynamic.weight_response`."""
        j = self.j.T
        return np.linalg.solve(np.eye(len(j)) - j @ self.m, j @ p)

    @functools.cached_property
    def _inverse(self) -> np.ndarray:
        """Of the bordered matrix, over the directions."""
        functional, point = self.state.functional, self.state.point
        hessian = HessianVector(functional, point)
        h = np.array([hessian(e) for e in np.eye(functional.size)])
        matrix = np.block(
            [
                [(h + h.T) / 2, self.rows.T],
                [-self.j.T @ self.by_weight, np.eye(len(self.j)) - self.j.T @ self.m],
            ]
        )
        return np.linalg.pinv(matrix, REDUNDANT)

    def bordered(self, of: np.ndarray, p: np.ndarray) -> Multipliers:
        """The multipliers of an `F` with `of = dF/dx` and `p = dF/dw`, as
        one system."""
        right = np.concatenate([-of, self.j.T @ p])
        z, u = np.split(self._inverse @ right, [of.size])
        return Multipliers(z, u)

    @functools.cached_property
    def _z_rows(self) -> np.ndarray:
        """`-H^-1 b_r`, each root's."""
        functional, point = self.state.functional, self.state.point
        return np.array([unequal.multipliers(functional, point, b) for b in self.rows])

    def eliminated(self, of: np.ndarray, p: np.ndarray) -> Multipliers:
        """The same from fixed-weight Z-vectors: `z = z_0 + sum_r u_r z_r`, `z_0`
        `of`'s and `z_r` `b_r`'s, and `nroots` equations for `u`."""
        functional, point = self.state.functional, self.state.point
        first = unequal.multipliers(functional, point, of)
        small = self.m + self.by_weight @ self._z_rows.T
        u = np.linalg.solve(
            np.eye(len(small)) - self.j.T @ small,
            self.j.T @ (p + self.by_weight @ first),
        )
        return Multipliers(first + u @ self._z_rows, u)

    @functools.cached_property
    def partials(self) -> np.ndarray:
        """`E_r + g_r`'s derivative at fixed `x` and `w`, roots x atoms x 3."""
        functional, point = self.state.functional, self.state.point
        return np.array([_partial(functional, point, r) for r in range(len(point.ci))])

    def energies_derivative(self, u: np.ndarray) -> np.ndarray:
        """`sum_r u_r dE_r/dR`: what the weights add to the fixed-weight
        Lagrangian's derivative at `z`, atoms x 3."""
        return np.einsum("r,rax->ax", u, self.partials)


def _partial(functional: field.Functional, point: field.Point, root: int):
    """`gradient.root_gradient`'s parts without a Z-vector."""
    mc = functional.casscf(point.mo, functional.hcore + point.fock, [1.0])
    mc.ci = point.ci[root]
    mc._tag_gfock_ov_nonzero = True
    vacuum = casscf_grad.Gradients(mc)
    density = point.densities[root]
    return (
        vacuum.grad_elec(point.mo, point.ci[root])
        + vacuum.grad_nuc()
        + explicit(functional.solvent, density, point.average, True)
        + gradient.overlap_term(functional, point, density - point.average)
    )


@dataclass(frozen=True)
class RootGradient:
    """`d(E_I + g_I)/dR`, atoms x 3, hartree/bohr."""

    # At fixed orbitals, CI and weights.
    partial: np.ndarray
    # `z`'s, `gradient.respond`.
    multipliers: np.ndarray
    # `sum_r u_r dE_r/dR`.
    weights: np.ndarray

    @property
    def total(self) -> np.ndarray:
        return self.partial + self.multipliers + self.weights


def root_gradient(response: Response, root: int, how: str = "bordered") -> RootGradient:
    """Root I's gradient, by `Response.bordered` or `Response.eliminated`."""
    functional, point = response.state.functional, response.state.point
    of = source.root_source(functional, point, root)
    p = response.by_weights(point.densities[root] - point.average)
    found = getattr(response, how)(of, p)
    zero = np.zeros_like(point.average)
    return RootGradient(
        partial=response.partials[root],
        multipliers=gradient.respond(functional, point, found.z, zero).total,
        weights=response.energies_derivative(found.u),
    )
