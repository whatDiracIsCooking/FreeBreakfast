#!/usr/bin/env python3
"""The dynamically weighted CASSCF converged in its own averaged field, and
the points it writes (#6402; `../README.md`, "`nonequilibrium`").

    w_r = W_r(E) = sech^2(beta (E_r - E_0)) / sum_s sech^2(beta (E_s - E_0))

the tree's weights (`docs/casscf.md`, "Dynamic weights") of the energies
`E_r + g_r`, `E_0` the lowest. `g_r - g_s = tr Fbar (D_r - D_s)`, so the gaps
are `H + Fbar`'s eigenvalue gaps. A converged point is a `State`: stationary
at its weights, in the field of `Dbar(w)`, and its weights the ones its own
energies give.

**Two solvers.** `solve` is one coupled Newton: `w` is a function of the
orbitals and the CI (`at` solves `w = W(E(w))` at each point, where the field
moves with `w`), and the step's operator is the gradient's whole derivative,

    H x + sum_r dw_r b_r,    dw = (1 - J M)^-1 J b x

`H` `hessian_vector`'s, `b_r` (`weight_rows`) the gradient's derivative by
`w_r`, `J` `weights_derivative` and `M_rs = v_r . Q v_s` the energies'
derivative by the weights. `b_r` and `M` are also `E_r + g_r`'s derivatives
by the point and the weights, but for what is common to every root, which `J`
drops: it has rows and columns of sum zero. `reset_weights` leaves `dw` out of
the step and resets `w` from the energies once each fixed-weight point is
converged. Both drop `solve.py`'s two linear approximations: the CI is
diagonalized again after each step, and the kernel is in the operator.

Plain Newton from another weighting's point goes to a saddle tens of
millihartree up. So both solvers first `descend`: trust-region steps at held
weights over the orbital Hessian with the CI's response eliminated, the
weights reset after each accepted one, as the tree's loop does. `curvature` is
that Hessian's least eigenvalue, positive at a minimum.

**The points.** Run as a script this writes, for `skewed_sa3` at each of
`BETAS` under each method in water, `data/dynamic_<case>_beta<beta>_<method>`:
`.json`, `solve.record`'s values with `beta` and `weights`, and `solve.py`'s
arrays, `_mo.npy`, `_ci.npy`, `_d.npy` and `_dbar.npy`. `harness` reads one
back; `follow` is the converged point at a displaced geometry. From the
repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen --group tools \\
        python experimental/solvation/casscf/dynamic.py
"""

from __future__ import annotations

import dataclasses
import functools
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass

import common
import field
import numpy as np
import solve as fixed
from hessian_vector import HessianVector
from pyscf import df, gto, lib
from scipy.optimize import brentq, linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh, gmres

CASE = "skewed_sa3"
# Eh^-1, dw_casscf_reference.py's.
BETAS = (3.0, 10.0)
# The norm of the gradient at which Newton stops, and its steps.
GRADIENT = 1e-10
NEWTON_STEPS = 12
# The step's linear solve, relative to the gradient, and its rounding.
STEP_RTOL = 1e-6
ROUNDING = 1e-12
# How far w may be from W(E): at a point's own solution, and at which the
# resets stop.
CONSISTENT = 1e-14
WEIGHTS_MOVE = 1e-11
WEIGHT_RESETS = 60
# The descent: the first and the largest step's norm, the interior step that
# ends it, its vectors a step and their residual relative to the gradient.
RADIUS, LARGEST_RADIUS = 0.3, 0.8
NEAR = 0.1
DESCENT_STEPS = 60
DESCENT_VECTORS = 40
DESCENT_RTOL = 0.1
# How close the script's four runs of a point must be, hartree.
AGREEMENT = 1e-9
# The CI block's eigenvalues taken as zero, relative to the largest.
REDUNDANT = 1e-10


def weights(beta: float, energies: Sequence[float]) -> np.ndarray:
    """`W(E)`, energies in hartree and `beta` in Eh^-1."""
    e = np.asarray(energies)
    s = 1.0 / np.cosh(beta * (e - e.min())) ** 2
    return s / s.sum()


def weights_derivative(beta: float, energies: Sequence[float]) -> np.ndarray:
    """`J_rs = dW_r/dE_s`. Its rows sum to zero, a shift of every energy, and
    its columns, `sum W = 1`. Not symmetric at more than two roots."""
    e = np.asarray(energies)
    slope = -2 * beta * np.tanh(beta * (e - e.min()))
    logarithms = np.diag(slope)
    logarithms[:, np.argmin(e)] -= slope
    w = weights(beta, e)
    return w[:, None] * (logarithms - w @ logarithms)


@dataclass(frozen=True)
class HeldSolvent(field.Solvent):
    """`Solvent` with `(mn|P)` held, AO pairs x surface points: 8 MB here,
    and a product of the Hessian eight times faster."""

    integrals: np.ndarray

    @classmethod
    def of(cls, model) -> HeldSolvent:
        base = field.Solvent.of(model)
        mol, surface = model.mol, model.surface
        exponents = surface["charge_exp"] ** 2
        points = gto.fakemol_for_charges(surface["grid_coords"], expnt=exponents)
        points.cart = mol.cart
        intor = mol._add_suffix("int3c2e")
        held = df.incore.aux_e2(mol, points, intor=intor, aosym="s1")
        return cls(base.model, base.response, held.reshape(mol.nao**2, -1))

    def _electrons(self, densities: np.ndarray) -> np.ndarray:
        return densities.reshape(len(densities), -1) @ self.integrals

    def potentials(self, densities: np.ndarray) -> np.ndarray:
        return self.model.v_grids_n - self._electrons(densities)

    def fock(self, charges: np.ndarray) -> np.ndarray:
        nao = self.model.mol.nao
        return -(self.integrals @ charges).reshape(nao, nao)

    def kernel(self, density: np.ndarray) -> np.ndarray:
        return self.fock(self.response @ -self._electrons(density[None])[0])


def functional_of(
    case: dict, method: str, epsilon: float = common.EPSILON
) -> field.Functional:
    """`Functional.of` with the solvent held, `epsilon` any."""
    vacuum = field.Functional.of(case, method)
    model = common.reference.pcm(vacuum.mol, method, epsilon)
    return dataclasses.replace(vacuum, solvent=HeldSolvent.of(model))


def reweighted(functional: field.Functional, new: Sequence[float]) -> field.Functional:
    """The same functional at the weights `new`."""
    case = {**functional.case, "weights": [float(w) for w in new]}
    return dataclasses.replace(functional, case=case)


def totals(point: field.Point) -> np.ndarray:
    """`E_r + g_r`, hartree."""
    return point.energies + point.field_energies


@dataclass(frozen=True)
class State:
    """A point, and the functional at its weights."""

    functional: field.Functional
    point: field.Point
    # Eh^-1.
    beta: float

    @property
    def weights(self) -> np.ndarray:
        return self.functional.weights

    @property
    def totals(self) -> np.ndarray:
        return totals(self.point)

    @property
    def wanted(self) -> np.ndarray:
        """`W(E)` of the point's energies."""
        return weights(self.beta, self.totals)


def field_response(functional: field.Functional, point: field.Point) -> np.ndarray:
    """`M_rs = v_r . Q v_s`: `d(E_r + g_r)/dw_s` at fixed orbitals and CI but
    for a part common to every r."""
    return point.potentials @ functional.solvent.response @ point.potentials.T


def weight_rows(functional: field.Functional, point: field.Point) -> np.ndarray:
    """`b_r = d<r|H + Fbar|r>/dx + C[K(D_r)]`, one a row: the gradient's
    derivative by `w_r`, and `d(E_r + g_r)/dx` but for a part common to every
    r. The nuclei's share is absent, so it is for `dw` of sum zero."""
    kernel = functional.solvent.kernel
    return np.array(
        [
            functional.root_gradient(point, r)
            + functional.average_gradient(point, kernel(d))
            for r, d in enumerate(point.densities)
        ]
    )


def weight_response(state: State) -> np.ndarray:
    """`(1 - J M)^-1 J`: `dw` of a change of the energies at fixed weights."""
    j = weights_derivative(state.beta, state.totals)
    m = field_response(state.functional, state.point)
    return np.linalg.solve(np.eye(len(j)) - j @ m, j)


def at(
    functional: field.Functional, beta: float, mo: np.ndarray, ci: Sequence
) -> State:
    """The point at `mo` and `ci` whose weights are its own energies', the
    field moving with them: Newton in the weights alone, `functional`'s the
    start."""
    point = functional.at(mo, ci)
    m = field_response(functional, point)
    w = functional.weights
    for _ in range(20):
        energies = point.energies + m @ w
        miss = weights(beta, energies) - w
        if np.abs(miss).max() < CONSISTENT:
            break
        j = weights_derivative(beta, energies)
        w = w + np.linalg.solve(np.eye(len(w)) - j @ m, miss)
    else:
        raise AssertionError(f"the weights at a point did not settle: {miss}")
    functional = reweighted(functional, w)
    return State(functional, functional.at(mo, ci), beta)


def _held(state: State, mo: np.ndarray, ci: Sequence) -> State:
    """`state` moved to `mo` and `ci` at its own weights."""
    return dataclasses.replace(state, point=state.functional.at(mo, ci))


def _moved(state: State, mo: np.ndarray, ci: Sequence, held: bool) -> State:
    """The state at `mo`, the CI diagonalized again in the field of `ci`'s
    `Dbar`, each root the eigenvector nearest `ci`'s and of its sign."""
    functional = state.functional
    fock = functional.at(mo, ci).fock
    mc = functional.casscf(mo, functional.hcore + fock)
    _, found, _ = common.emit.spin_roots(mc, mo, len(ci))
    overlaps = np.array([[np.vdot(c, v) for v in found] for c in ci])
    _, order = linear_sum_assignment(-np.abs(overlaps))
    signs = [1 if row[k] >= 0 else -1 for row, k in zip(overlaps, order, strict=True)]
    ci = [sign * found[k] for sign, k in zip(signs, order, strict=True)]
    return _held(state, mo, ci) if held else at(functional, state.beta, mo, ci)


class CoupledHessian:
    """The gradient's derivative along the points whose weights are their
    own, `H x + sum_r dw_r b_r`: not symmetric."""

    def __init__(self, state: State):
        functional, point = state.functional, state.point
        self.hessian = HessianVector(functional, point)
        self._rows = weight_rows(functional, point)
        self._response = weight_response(state)

    def weight_changes(self, x: np.ndarray) -> np.ndarray:
        """`dw` along a direction `x`, `c_r . dc_r = 0`."""
        return self._response @ (self._rows @ x)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.hessian(x) + self.weight_changes(x) @ self._rows


def _step(state: State, gradient: np.ndarray, held: bool) -> np.ndarray:
    """Newton's step by GMRES, whose operator is not symmetric once the
    weights move. The CI rows are of the size of their root's weight, and so
    is the least curvature the preconditioner divides them by."""
    functional, point = state.functional, state.point
    if held:
        hessian = operator = HessianVector(functional, point)
    else:
        operator = CoupledHessian(state)
        hessian = operator.hessian

    def product(x):
        return functional.project(point, operator(functional.project(point, x)))

    kappa, ci = functional.split(np.ones(functional.size))
    blocks = [w * c for w, c in zip(state.weights, ci, strict=True)]
    scale = functional.pack(np.ones_like(kappa), blocks)
    inverse = 1 / np.maximum(np.abs(hessian.diagonal), fixed.CURVATURE * scale)

    def precondition(x):
        return functional.project(point, inverse * functional.project(point, x))

    shape = (functional.size,) * 2
    bar = max(STEP_RTOL * np.linalg.norm(gradient), ROUNDING)
    x, residual = np.zeros(functional.size), -gradient
    for _ in range(3):
        more, _ = gmres(
            LinearOperator(shape, matvec=product, dtype=float),
            residual,
            M=LinearOperator(shape, matvec=precondition, dtype=float),
            rtol=STEP_RTOL,
            restart=100,
            maxiter=3,
        )
        x = x + functional.project(point, more)
        residual = -gradient - product(x)
        if np.linalg.norm(residual) < bar:
            return x
    raise AssertionError(f"GMRES: residual {np.linalg.norm(residual):.1e}")


def newton(state: State, held: bool = False) -> tuple[State, list[float]]:
    """The stationary point by Newton steps from `state`, the weights `held`
    or each point's own; and the gradient's norm at each point on the way,
    one more than the steps."""
    norms = []
    while True:
        gradient = state.functional.gradient(state.point)
        norms.append(float(np.linalg.norm(gradient)))
        if norms[-1] < GRADIENT:
            return state, norms
        assert len(norms) <= NEWTON_STEPS, f"Newton did not converge: {norms}"
        x = _step(state, gradient, held)
        moved = state.functional.move(state.point, x)
        state = _moved(state, moved.mo, moved.ci, held)


class Reduced:
    """The orbital Hessian at fixed weights with the CI's response
    eliminated, `H_oo - H_oc H_cc^+ H_co`; calling it is the product."""

    def __init__(self, state: State):
        functional, point = state.functional, state.point
        self.hessian = HessianVector(functional, point)
        ci = len(point.ci) * point.ci[0].size
        self.size = functional.size - ci
        self.diagonal = self.hessian.diagonal[: self.size]
        units = np.eye(functional.size)[self.size :]
        columns = np.array([self.hessian(e) for e in units])
        self._co, cc = columns[:, : self.size], columns[:, self.size :]
        self._inverse = np.linalg.pinv((cc + cc.T) / 2, REDUNDANT, hermitian=True)
        g = functional.gradient(point)
        self.gradient = g[: self.size] - g[self.size :] @ self._inverse @ self._co

    def __call__(self, x: np.ndarray) -> np.ndarray:
        full = np.concatenate([x, np.zeros(len(self._co))])
        return self.hessian(full)[: self.size] - self._co.T @ (
            self._inverse @ (self._co @ x)
        )


def curvature(state: State) -> float:
    """`Reduced`'s least eigenvalue, hartree: positive at a minimum of the
    state average at the state's weights."""
    reduced = Reduced(state)
    operator = LinearOperator((reduced.size,) * 2, matvec=reduced, dtype=float)
    start = np.random.default_rng(6402).standard_normal(reduced.size)
    return float(eigsh(operator, 1, which="SA", tol=1e-4, v0=start)[0][0])


def _within(values: np.ndarray, g: np.ndarray, radius: float) -> tuple:
    """The minimum of `g x + x values x / 2` over `|x| <= radius`, and its
    shift: `x = -g / (values + shift)`."""

    def excess(shift):
        return np.linalg.norm(g / (values + shift)) - radius

    least = max(0.0, -values[0])
    if values[0] > 0 and excess(0.0) <= 0:
        return -g / values, 0.0
    low = least + 1e-12
    if excess(low) <= 0:
        # The gradient has nothing along the lowest mode.
        x = -g / (values + low)
        x[0] += np.sqrt(max(radius**2 - x @ x, 0.0))
        return x, low
    high = least + np.linalg.norm(g) / radius + 1.0
    shift = brentq(excess, low, high)
    return -g / (values + shift), shift


def _descent_step(reduced: Reduced, radius: float) -> tuple[np.ndarray, float]:
    """The trust-region step in a subspace grown by the preconditioned
    residual, and its shift, zero inside the radius."""
    g = reduced.gradient
    seeded = np.random.default_rng(6402).standard_normal(g.size)
    basis, products = np.zeros((0, g.size)), np.zeros((0, g.size))
    floor = fixed.CURVATURE
    grow = [g, np.eye(g.size)[np.argmin(reduced.diagonal)], seeded]
    grow = [v / np.maximum(np.abs(reduced.diagonal), floor) for v in grow]
    while True:
        for v in grow:
            for _ in range(2):
                v = v - basis.T @ (basis @ v)
                v = v / np.linalg.norm(v)
            basis = np.vstack([basis, v])
            products = np.vstack([products, reduced(v)])
        small = basis @ products.T
        values, vectors = np.linalg.eigh((small + small.T) / 2)
        y, shift = _within(values, vectors.T @ basis @ g, radius)
        y = vectors @ y
        x = y @ basis
        residual = y @ products + shift * x + g
        done = np.linalg.norm(residual) < DESCENT_RTOL * np.linalg.norm(g)
        if done or len(basis) >= DESCENT_VECTORS:
            return x, shift
        grow = [residual / np.maximum(np.abs(reduced.diagonal + shift), floor)]


def descend(state: State, held: bool = False) -> tuple[State, int]:
    """`state` taken to where Newton's step is short and its Hessian
    positive, and the steps. Each lowers the average at the weights it was
    taken at; unless `held` the weights are then reset."""
    radius = RADIUS
    for count in range(DESCENT_STEPS):
        reduced = Reduced(state)
        while True:
            x, shift = _descent_step(reduced, radius)
            length = np.linalg.norm(x)
            if shift == 0 and length < NEAR:
                return state, count
            functional, point = state.functional, state.point
            full = np.concatenate([x, np.zeros(functional.size - x.size)])
            mo = functional.move(point, full).mo
            trial = _moved(state, mo, point.ci, held=True)
            if trial.point.energy < point.energy:
                break
            radius = length / 3
            assert radius > 1e-6, "the descent stalled"
        if length > 0.9 * radius:
            radius = min(1.5 * radius, LARGEST_RADIUS)
        if held:
            state = trial
        else:
            state = at(functional, state.beta, trial.point.mo, trial.point.ci)
    raise AssertionError("the descent did not reach a minimum's neighbourhood")


def solve(
    functional: field.Functional, beta: float, mo: np.ndarray, ci: Sequence
) -> tuple[State, tuple[int, int]]:
    """The converged point from `mo` and `ci`, any other weighting's, by the
    descent and the coupled Newton; and the steps of each."""
    state, down = descend(at(functional, beta, mo, ci))
    state, norms = newton(state)
    return state, (down, len(norms) - 1)


def reset_weights(
    functional: field.Functional, beta: float, mo: np.ndarray, ci: Sequence
) -> tuple[State, list[tuple[int, int]]]:
    """The same by fixed-weight points, the weights reset from the energies
    of each until none moves by `WEIGHTS_MOVE`; and the descent's and
    Newton's steps at each setting of the weights."""
    state, counts = State(functional, functional.at(mo, ci), beta), []
    for _ in range(WEIGHT_RESETS):
        functional = reweighted(functional, state.wanted)
        point = functional.at(state.point.mo, state.point.ci)
        state, down = descend(State(functional, point, beta), held=True)
        state, norms = newton(state, held=True)
        counts.append((down, len(norms) - 1))
        if np.abs(state.wanted - state.weights).max() < WEIGHTS_MOVE:
            return state, counts
    raise AssertionError(f"the weights did not settle in {WEIGHT_RESETS} resets")


def canonical(state: State) -> State:
    """`state` in `emit.canonical`'s orbitals, the roots in ascending order
    and of `nac.signed`'s signs. As `solve.py`'s, it takes near-degenerate
    orbitals."""
    functional = state.functional
    name = functional.case["name"]
    with lib.temporary_env(common.emit, CANONICAL_GAP=0):
        found = common.emit.canonical(
            name,
            fixed._casscf(functional, state.point.fock),
            state.point.mo,
            functional.case["weights"],
        )
    ci = common.nac.signed(name, found["ci"])
    return at(functional, state.beta, found["mo"], ci)


def orthonormalized(functional: field.Functional, mo: np.ndarray) -> np.ndarray:
    """`mo (mo^T S mo)^-1/2`, `S` the overlap of `functional`'s geometry."""
    values, vectors = np.linalg.eigh(mo.T @ functional.scf.get_ovlp() @ mo)
    return mo @ (vectors / np.sqrt(values)) @ vectors.T


def follow(state: State, shift: np.ndarray) -> State:
    """The converged point with the atoms moved by `shift` (atoms x 3, bohr),
    from `state`'s orbitals, orthonormalized there, and CI vectors: the
    coupled Newton alone, no descent. Its orbitals are not canonical, and its
    roots are `state`'s, by overlap and in sign, whatever their energies'
    order."""
    functional, point = state.functional, state.point
    model = functional.solvent.model
    case = common.displaced(functional.case, shift)
    there = functional_of(case, model.method, model.eps)
    mo = orthonormalized(there, point.mo)
    found, _ = newton(at(there, state.beta, mo, point.ci))
    kept = [np.vdot(a, b) for a, b in zip(point.ci, found.point.ci, strict=True)]
    assert min(kept) > 0.9, f"a root was lost over the displacement: {kept}"
    return found


def _stem(name: str, key: str, beta: float) -> str:
    return f"dynamic_{name}_beta{beta:g}_{key}"


@functools.cache
def harness(key: str, beta: float, name: str = CASE) -> State:
    """The written point of `name` under method `key` at `beta`."""
    stem = _stem(name, key, beta)
    written = json.loads((common.DATA / f"{stem}.json").read_text())
    case = {**common.case(name), "weights": written["weights"]}
    functional = functional_of(case, dict(common.METHODS)[key])
    mo, ci = (np.load(common.DATA / f"{stem}_{part}.npy") for part in ("mo", "ci"))
    point = functional.at(mo, [np.array(c) for c in np.moveaxis(ci, -1, 0)])
    return State(functional, point, beta)


def starts(name: str, key: str) -> dict[str, tuple]:
    """The orbitals and CI vectors both solvers are started from."""
    _, equal = fixed.harness(name, key)
    return {
        "the vacuum's point": fixed.vacuum_state(name),
        "equal weights' point": (equal.mo, equal.ci),
    }


def write(name: str, key: str, state: State) -> None:
    """`state`'s files."""
    stem, point = _stem(name, key, state.beta), state.point
    values = fixed.record(state.functional, point)
    values |= {"beta": state.beta, "weights": state.functional.case["weights"]}
    common.write_json(f"{stem}.json", values)
    common.save(f"{stem}_mo", point.mo)
    common.save(f"{stem}_ci", np.stack(point.ci, axis=-1))
    common.save(f"{stem}_d", np.moveaxis(point.densities, 0, -1))
    common.save(f"{stem}_dbar", point.average)


def main() -> int:
    begun = time.perf_counter()
    for key, method in common.METHODS:
        functional = functional_of(common.case(CASE), method)
        for beta in BETAS:
            found = {}
            for start, (mo, ci) in starts(CASE, key).items():
                for solver in (solve, reset_weights):
                    clock = time.perf_counter()
                    state, counts = solver(functional, beta, mo, ci)
                    found[solver.__name__, start] = state
                    seconds = time.perf_counter() - clock
                    print(f"  {solver.__name__}, {start}: {counts}, {seconds:.0f} s")
            state = canonical(next(iter(found.values())))
            apart = max(np.abs(s.totals - state.totals).max() for s in found.values())
            least = curvature(state)
            assert apart < AGREEMENT, f"{key} beta {beta}: {apart:.1e} apart"
            assert least > 0, f"{key} beta {beta}: a saddle, {least:.1e}"
            gradient = np.abs(state.functional.gradient(state.point)).max()
            write(CASE, key, state)
            print(
                f"{_stem(CASE, key, beta)}: {state.totals}, w {state.weights}, "
                f"|g| {gradient:.1e}, {apart:.1e} apart, "
                f"least curvature {least:.1e}",
                flush=True,
            )
    print(f"dynamic.py: {time.perf_counter() - begun:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
