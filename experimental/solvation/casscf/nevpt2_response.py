#!/usr/bin/env python3
"""NEVPT2's correlation density in the averaged field's source, on relaxed
dipoles (#6409; `../README.md`, "`nonequilibrium`").

Root I's energy is `W_I = E_I + g_I + E2_I` (`nevpt2.total`), and `E2_I` reads
its orbitals, its CI vector and, through `h + Fbar` alone, `Dbar`. With
`D2 = dE2/dFbar`, `Delta_I = D_I - Dbar`, `C[K(.)]` `source.field_source` and
`H` `hessian_vector`'s second derivative,

    s = [d<I|H + Fbar|I>/dx + C[K(Delta_I)]] + dE2/dx + C[K(D2)]
    H z = -s,    D_z = sum_r w_r dD_r[z]
    dW_I/dh = D_I + D2 + D_z

`dE2/dx` at a fixed `Fbar`. A static field `eps u . r` added to `h` has no
nuclear derivative in the way, so its relaxed dipole `tr (u . r)(D_I + D2 +
D_z)` checks the source alone. Only the electrons' part, a positive `r`.

`correlation` makes `D2` and `dE2/dx` by one five-point difference a parameter
of `nevpt2.e2`; run as a script this writes them for `CASES`, and `read` reads
them back: `data/nevpt2/<case>_<method>_<contraction>_d2.npy`, AO x AO x root
in PySCF's order, and `_gradient.npy`, `field`'s layout x root, hartree. From
the repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        uv run --frozen --group tools python \\
        experimental/solvation/casscf/nevpt2_response.py

PC is at `nevpt2.SMOOTH_CUT` throughout: `D2` and `dE2/dx` are that energy's,
and their split, not the relaxed density, is that module's form of it off the
stationary point.

**The turn of two averaged roots.** `E2_I` changes when root I takes in root J,
where `E_SA` at equal weights does not, and `H z = -s` still has a solution.
The coordinates let the vectors lose their orthogonality: `H` takes the turn,
`c_J` in I's row and `-c_I` in J's, to the gap times its symmetric partner,
`+c_I` in J's, and so the partner's share of `z` answers the source along the
turn. Its density is the pair's transition density.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import common
import field
import nevpt2
import numpy as np
import solve
import source
from hessian_vector import HessianVector, density_changes
from pyscf import lib

# (case, method key) of the written differences, every root and contraction.
CASES = [
    ("water", "iefpcm"),
    ("formaldehyde", "cpcm"),
    ("formaldehyde", "iefpcm"),
    ("skewed_sa2", "iefpcm"),
    ("skewed_sa3", "iefpcm"),
]
# The last arguments of `nevpt2.e2`.
WAYS = {"sc": ("sc",), "pc": ("pc", nevpt2.SMOOTH_CUT)}
# The differences' step, hartree or radians, and SC's largest part of the
# root's least orbital spacing (`casscf/README.md`, "`nevpt2`"). PC's is no
# larger: along one CI element a mode of `skewed_sa2`'s second root passes
# SMOOTH_CUT at 6e-5, nearer than along the random direction of that table.
STEP = 1e-5
GAP_SHARE = 1 / 40
# Of the Z-vector solve, relative to its right-hand side.
MULTIPLIER_RTOL = 1e-10
# `path`'s gradient norm, hartree: E2 is first order in what is left of it, and
# a difference divides that by a step of 1e-5.
FOLLOWED = 1e-11


@dataclass(frozen=True)
class Correlation:
    """What the response reads of one `E2`: of a root, or of any combination
    of roots' and pairs' whose parts are summed."""

    # dE2/dFbar, a symmetric AO matrix.
    density: np.ndarray
    # dE2/dx at a fixed Fbar, laid out as `field`'s gradients.
    gradient: np.ndarray


def step(
    functional: field.Functional, point: field.Point, root: int, contraction: str
) -> float:
    """The step `correlation` differences `root` at."""
    if contraction == "pc":
        return STEP
    integrals = nevpt2.Integrals.of(functional, point.mo)
    canonical, _ = integrals.state(point.ci[root], point.fock)
    return min(STEP, canonical.gap * GAP_SHARE)


def correlation(
    functional: field.Functional, point: field.Point, root: int, contraction: str
) -> Correlation:
    """`D2` and `dE2/dx` of `root`, one five-point difference an MO pair, a
    rotation and a CI element."""
    how, h = WAYS[contraction], step(functional, point, root, contraction)
    here = nevpt2.Integrals.of(functional, point.mo)
    c, fock = point.ci[root], point.fock
    nmo = point.mo.shape[1]

    left = functional.scf.get_ovlp() @ point.mo
    density = np.zeros((nmo, nmo))
    for i, j in zip(*np.tril_indices(nmo), strict=True):
        pair = np.outer(left[:, i], left[:, j])
        pair = (pair + pair.T) / 2
        density[i, j] = density[j, i] = nevpt2.five_point(
            lambda t, pair=pair: here.e2(c, fock + t * pair, *how), h
        )

    kappa = np.zeros((nmo, nmo))
    for p, q in np.argwhere(functional._pairs):

        def turned(t, p=p, q=q):
            # C exp(kappa) of one element, kappa_pq = t.
            mo = point.mo.copy()
            mo[:, q] = np.cos(t) * point.mo[:, q] + np.sin(t) * point.mo[:, p]
            mo[:, p] = np.cos(t) * point.mo[:, p] - np.sin(t) * point.mo[:, q]
            return nevpt2.e2(functional, mo, c, fock, *how)

        kappa[p, q] = nevpt2.five_point(turned, h)

    row = np.zeros_like(c)
    for at in np.ndindex(c.shape):

        def moved(t, at=at):
            vector = c.copy()
            vector[at] += t
            return here.e2(vector / np.linalg.norm(vector), fock, *how)

        row[at] = nevpt2.five_point(moved, h)
    rows = [row if r == root else 0 * row for r in range(len(point.ci))]
    return Correlation(
        density=point.mo @ density @ point.mo.T,
        gradient=functional.project(point, functional.pack(kappa, rows)),
    )


def read(name: str, key: str, root: int, contraction: str) -> Correlation:
    """The written `correlation` at `solve.harness(name, key)`."""
    stem = common.DATA / "nevpt2" / f"{name}_{key}_{contraction}"
    d2, gradient = (np.load(f"{stem}_{part}.npy") for part in ("d2", "gradient"))
    return Correlation(density=d2[..., root], gradient=gradient[:, root])


@dataclass(frozen=True)
class Multipliers:
    """`z` of `H z = -s`, and the two shares of its density `D_z`, the
    orbitals' and the CI's: AO matrices, `gradient.Response.densities`."""

    z: np.ndarray
    densities: np.ndarray


def multipliers(
    functional: field.Functional, point: field.Point, rhs: np.ndarray
) -> Multipliers:
    """The multipliers of the source `rhs`, a gradient, at a stationary
    `point`."""
    hessian = HessianVector(functional, point)
    z = solve.linear_solve(hessian, hessian, -rhs, MULTIPLIER_RTOL)
    kappa, ci = functional.split(z)
    alone = [
        functional.pack(kappa, [0 * c for c in ci]),
        functional.pack(0 * kappa, ci),
    ]
    shares = [
        np.tensordot(functional.weights, density_changes(functional, point, x), 1)
        for x in alone
    ]
    return Multipliers(z, np.array(shares))


@dataclass(frozen=True)
class Relaxed:
    """`dW_I/dh` and its pieces."""

    correlation: Correlation
    # The source's: the CASSCF root's own (`source.root_source`) and
    # C[K(D2)]; the third is `correlation.gradient`.
    root: np.ndarray
    field: np.ndarray
    # D_I.
    density: np.ndarray
    multipliers: Multipliers

    @property
    def source(self) -> np.ndarray:
        return self.root + self.correlation.gradient + self.field

    @property
    def total(self) -> np.ndarray:
        """The relaxed AO density."""
        relaxed = self.multipliers.densities.sum(axis=0)
        return self.density + self.correlation.density + relaxed


def relaxed(
    functional: field.Functional,
    point: field.Point,
    root: int,
    second: Correlation,
    kernel: bool = True,
) -> Relaxed:
    """Root I's relaxed density at a stationary `point`. `kernel` leaves
    `K(D2)` out of the source: wrong, and for showing it."""
    own = source.root_source(functional, point, root)
    field_part = source.field_source(functional, point, second.density)
    field_part = field_part if kernel else 0 * field_part
    found = multipliers(functional, point, own + second.gradient + field_part)
    return Relaxed(second, own, field_part, point.densities[root], found)


def dipole(functional: field.Functional, along: np.ndarray) -> np.ndarray:
    """The AO matrix of `along . r`, bohr, about the coordinates' origin."""
    return np.tensordot(along, functional.mol.intor("int1e_r"), 1)


def in_field(functional: field.Functional, operator: np.ndarray) -> field.Functional:
    """`functional` with the AO `operator` added to the vacuum's `h`; the
    nuclei's energy in it is left out."""
    there = field.Functional(
        functional.case, functional.mol, functional.scf, functional.solvent
    )
    # Its cached property's slot.
    there.__dict__["hcore"] = functional.hcore + operator
    return there


def path(
    functional: field.Functional, point: field.Point, operator: np.ndarray
) -> Callable[[float], tuple[field.Functional, field.Point]]:
    """The converged point with `h` times the AO `operator` in the field, as a
    function of `h`: Newton steps, their kernel in, from `point` moved by its
    first-order response. Its orbitals are not canonical."""
    slope = functional.average_gradient(point, operator)
    tangent = multipliers(functional, point, slope).z

    def at(h: float) -> tuple[field.Functional, field.Point]:
        there = in_field(functional, h * operator)
        start = there.move(there.at(point.mo, point.ci), h * tangent)
        with lib.temporary_env(solve, GRADIENT=FOLLOWED):
            found, _ = solve.newton(there, start, kernel=True)
        return there, found

    return at


def main() -> int:
    for name, key in CASES:
        functional, point = solve.harness(name, key)
        for contraction in WAYS:
            start = time.perf_counter()
            found = [
                correlation(functional, point, root, contraction)
                for root in range(len(point.ci))
            ]
            stem = f"nevpt2/{name}_{key}_{contraction}"
            common.save(f"{stem}_d2", np.stack([f.density for f in found], -1))
            common.save(f"{stem}_gradient", np.stack([f.gradient for f in found], -1))
            print(f"{stem}: {time.perf_counter() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
