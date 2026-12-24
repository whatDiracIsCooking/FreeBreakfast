#!/usr/bin/env python3
"""The CASSCF converged in the averaged field, and the points it writes
(#5900; `../README.md`, "`nonequilibrium`").

`solve` finds the stationary point of `field`'s functional: PySCF's CASSCF
over `h + Fbar`, `Fbar` reset from each new `Dbar` until it stops moving;
then Newton steps over the coupled orbital-CI system to a gradient of norm
`GRADIENT`; then `emit.canonical`'s orbitals and a dense CI re-solve, both
over `h + Fbar`. The step's operator is the vacuum Hessian at `h + Fbar`,
without the solvent's kernel, unless `newton` is asked for it: the gradient
is exact either way, so the point is the same.

**The points.** Run as a script this writes, for each of `common.CASES`
and `common.SKEWED` (or the cases named as arguments) under each method in
water, `data/<case>_<method>.json`: each root's `E_I`
(`energies`), `g_I` (`field_energies`), their sum (`totals`) and the penalty
`g_I - G(D_I)` (`penalties`), `G(Dbar)` (`solvation`) and `E_SA` (`energy`),
hartree; and beside it `_mo.npy` (AO x MO), `_ci.npy` (alpha x beta x root,
signed by `nac.signed`), `_d.npy` (`D_I`, AO x AO x root) and `_dbar.npy`.
Every array is in PySCF's AO order and normalization; `common.tree` maps one
to the crate's. `harness(name, key)` reads a point back.
Nothing run-dependent is written. From the repository root:

    OMP_NUM_THREADS=2 uv run --frozen --group tools python \\
        experimental/solvation/casscf/solve.py
"""

from __future__ import annotations

import functools
import sys
import time
from collections.abc import Callable, Sequence

import common
import field
import numpy as np
from hessian_vector import HessianVector
from pyscf import lib
from scipy.sparse.linalg import LinearOperator, minres

# The largest change of an element of Fbar, hartree, at which the resets stop.
FIELD_CHANGE = 1e-6
FIELD_RESETS = 20
# The norm of the gradient at which the Newton steps stop: a tenth of what
# emit.canonical refuses.
GRADIENT = 1e-10
NEWTON_STEPS = 30
# The step's linear solve, relative to its right-hand side.
STEP_RTOL = 1e-10
# The rounding of a gradient's norm, hartree (an element's is about 1e-14 of
# a hundred hartree): what of it may lie along a direction the operator is
# singular in, which no step removes. A hundredth of GRADIENT.
ROUNDING = 1e-12
# How much tighter MINRES' own test is than the residual asked for, and how
# often it is run on what it leaves: its test is in another norm, and a source
# that is mostly a turn of two roots stops at up to four times that residual.
MARGIN = 100
REFINEMENTS = 5
# The least curvature the preconditioner divides by, hartree.
CURVATURE = 1e-2


def linear_solve(
    hessian: HessianVector, product: Callable, rhs: np.ndarray, rtol: float = STEP_RTOL
) -> np.ndarray:
    """`product^-1 rhs` over the directions at `hessian`'s point, by MINRES
    preconditioned with `H_vac`'s diagonal. The operator may be indefinite (a
    root that takes in a lower one descends) and singular where `rhs` has no
    component: two roots of equal weight turned into each other, and a
    redundant rotation."""
    functional, point = hessian.functional, hessian.point
    inverse = 1 / np.maximum(np.abs(hessian.diagonal), CURVATURE)

    def precondition(x):
        return functional.project(point, inverse * functional.project(point, x))

    rhs = functional.project(point, rhs)
    norm = np.linalg.norm(rhs)
    # Iterating past the rounding would only amplify it along the singular
    # directions.
    bar = max(rtol * norm, ROUNDING)
    shape = (rhs.size, rhs.size)
    operator = LinearOperator(shape, matvec=product, dtype=float)
    preconditioner = LinearOperator(shape, matvec=precondition, dtype=float)
    x, left, residual = np.zeros_like(rhs), rhs, norm
    for _ in range(REFINEMENTS):
        # Its own estimate is over |A| |x|, in the preconditioner's norm.
        own = bar / residual / MARGIN
        step, _ = minres(operator, left, M=preconditioner, rtol=own, maxiter=2000)
        x = x + step
        left = rhs - product(x)
        residual = np.linalg.norm(left)
        if residual <= bar:
            break
    assert residual <= bar, f"MINRES: residual {residual:.1e} over {bar:.1e}"
    return x


def newton(
    functional: field.Functional, point: field.Point, kernel: bool = False
) -> tuple[field.Point, list[float]]:
    """The stationary point by Newton steps from `point`, with the solvent's
    `kernel` in the step's operator or without; and the gradient's norm at
    each point on the way, one more than the steps."""
    norms = []
    while True:
        gradient = functional.gradient(point)
        norms.append(float(np.linalg.norm(gradient)))
        if norms[-1] < GRADIENT:
            return point, norms
        assert len(norms) <= NEWTON_STEPS, f"Newton did not converge: {norms}"
        hessian = HessianVector(functional, point)
        product = hessian if kernel else hessian.vacuum
        point = functional.move(point, -linear_solve(hessian, product, gradient))


def _casscf(functional: field.Functional, fock: np.ndarray):
    """`emit`'s CASSCF, spin penalty included, over `h + fock`."""
    electrons, orbitals = functional.case["cas"]
    mf, weights = functional.scf, functional.case["weights"]
    auxbasis = mf.with_df.auxbasis
    mc = common.emit.casscf(mf, orbitals, electrons, weights, auxbasis)
    mc.get_hcore = lambda *_: functional.hcore + fock
    return mc


def reset_field(functional: field.Functional, mo: np.ndarray) -> field.Point:
    """PySCF's CASSCF from `mo`, first in the vacuum, then in the field of
    the last one's `Dbar` until `Fbar` stops moving."""
    name, count = functional.case["name"], len(functional.weights)
    fock = np.zeros_like(functional.hcore)
    for _ in range(FIELD_RESETS):
        mc = _casscf(functional, fock)
        common.emit.optimize(mc, mc.kernel, mo)
        assert mc.converged, f"{name}: mc1step did not converge"
        mo = mc.mo_coeff
        _, ci, _ = common.emit.spin_roots(mc, mo, count)
        point = functional.at(mo, ci)
        change = np.abs(point.fock - fock).max()
        if change < FIELD_CHANGE:
            return point
        fock = point.fock
    raise AssertionError(f"{name}: Fbar still moves by {change:.1e}")


def solve(
    functional: field.Functional, start: np.ndarray, ci: Sequence | None = None
) -> field.Point:
    """The stationary point from the orbitals `start`, in canonical
    orbitals; the CI vectors' signs are the diagonalizer's. With `ci` too the
    start is a point near the one sought, a neighbouring geometry's say, and
    the Newton steps, their kernel in, are taken from it at once.

    `emit.canonical` refuses two orbital energies or natural occupations
    within `CANONICAL_GAP`, which would leave its orbitals ill-defined.
    Water's two correlating orbitals in the solvent are 2.5e-6 apart, so the
    refusal is lifted here: the point is what `mo` and `ci` say it is, and a
    turn within such a pair changes no energy, density or gradient. Two runs'
    orbitals are therefore not to be compared element by element."""
    if ci is None:
        point, _ = newton(functional, reset_field(functional, start))
    else:
        point, _ = newton(functional, functional.at(start, ci), kernel=True)
    with lib.temporary_env(common.emit, CANONICAL_GAP=0):
        state = common.emit.canonical(
            functional.case["name"],
            _casscf(functional, point.fock),
            point.mo,
            functional.case["weights"],
        )
    return functional.at(state["mo"], state["ci"])


def record(functional: field.Functional, point: field.Point) -> dict:
    """What the harness's `.json` holds of `point`."""
    response = functional.solvent.response
    alone = [v @ response @ v / 2 for v in point.potentials]
    return {
        "energies": [float(e) for e in point.energies],
        "field_energies": [float(g) for g in point.field_energies],
        "totals": [float(e) for e in point.energies + point.field_energies],
        "penalties": [float(p) for p in point.field_energies - alone],
        "solvation": point.solvation,
        "energy": point.energy,
    }


@functools.cache
def harness(name: str, key: str) -> tuple[field.Functional, field.Point]:
    """The written point of `common.case(name)` under method `key`."""
    functional = field.Functional.of(common.case(name), dict(common.METHODS)[key])
    stem = common.DATA / f"{name}_{key}"
    mo, ci = (np.load(f"{stem}_{part}.npy") for part in ("mo", "ci"))
    return functional, functional.at(mo, list(np.moveaxis(ci, -1, 0)))


def main() -> int:
    start = time.perf_counter()
    for name in sys.argv[1:] or [*common.CASES, *common.SKEWED]:
        case = common.case(name)
        for key, method in common.METHODS:
            functional = field.Functional.of(case, method)
            point = solve(functional, common.vacuum(name).state["mo"])
            ci = common.nac.signed(name, list(point.ci))
            point = functional.at(point.mo, ci)
            gradient = np.abs(functional.gradient(point)).max()
            values = record(functional, point)
            stem = f"{name}_{key}"
            common.write_json(f"{stem}.json", values)
            common.save(f"{stem}_mo", point.mo)
            common.save(f"{stem}_ci", np.stack(point.ci, axis=-1))
            common.save(f"{stem}_d", np.moveaxis(point.densities, 0, -1))
            common.save(f"{stem}_dbar", point.average)
            print(f"{stem}: {values['totals']}, |g| {gradient:.1e}", flush=True)
            for from_name, at in [
                ("vacuum", functional.at(*vacuum_state(name))),
                ("reset field", reset_field(functional, point.mo)),
            ]:
                for kernel in (False, True):
                    _, norms = newton(functional, at, kernel)
                    steps = " ".join(f"{n:.1e}" for n in norms)
                    print(f"  from the {from_name}, kernel {kernel}: {steps}")
    print(f"solve.py: {time.perf_counter() - start:.1f} s")
    return 0


def vacuum_state(name: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """The vacuum CASSCF's orbitals and vectors."""
    state = common.vacuum(name).state
    return state["mo"], state["ci"]


if __name__ == "__main__":
    sys.exit(main())
