#!/usr/bin/env python3
"""The solve of `note/ic_mr_ccsd.md`, "The solve": the amplitude equations
R~_k = <0|tau~_k^+ Hbar|0> = 0 at a fixed reference c.

`amplitudes(state, order, eta)` solves them in determinants, `state` a
`states.load` dict. `converge` is the loop alone. It is told what to solve
by an object of four functions, `Determinants` the first, all of an active
CI vector `ci` and raw amplitudes `amps`:

- `basis(ci, eta)`: a `metric.Basis`;
- `residual(amps, ci)`: the raw residual, a dict as `amps`;
- `energy(amps, ci)`: <0|Hbar|0>, electronic;
- `heff(amps)`: H_eff over the CAS determinants, `ci.ravel()`'s order.

`basis` is called at c and at two more active vectors (`denominators`). The
rest of the preconditioner is made from the state's integrals and c's
one-body density: no determinant outside the CAS is in the loop.

**A result** is a dict: `converged`, a field and never an exception;
`energy`, the total one, e_const in it; `iterations`, the updates made;
`history`, the residual's norm |R~| at the start and after each; `amps`,
raw, and `t`, orthogonal, those of the last norm; `basis` and its `kept`.
"""

from __future__ import annotations

import collections
import functools

import hbar
import metric
import numpy
import operators as op
import rdm
import states
from pyscf.fci import direct_spin1
from scipy import linalg

RESIDUAL = 1e-10
ITERATIONS = 200
DIIS_VECTORS = 8
# The least the preconditioner divides by, hartree.
FLOOR = 0.1


class Determinants:
    """The equations of `state` by `metric.py` and `hbar.py`, `order` as
    the note's "Truncation" has it."""

    def __init__(self, state: dict, order=None):
        self.space = states.space(state)
        self.h, self.g, self.order = state["h"], state["g"], order

    def basis(self, ci, eta: float) -> metric.Basis:
        return metric.basis(self.space, self.space.embed(ci), eta)

    def residual(self, amps: dict, ci) -> dict:
        c = self.space.embed(ci)
        return hbar.raw_residual(self.space, amps, c, self.h, self.g, self.order)

    def energy(self, amps: dict, ci) -> float:
        c = self.space.embed(ci)
        return hbar.energy(self.space, amps, c, self.h, self.g, self.order)

    def heff(self, amps: dict) -> numpy.ndarray:
        return hbar.heff(self.space, amps, self.h, self.g, self.order)


# ------------------------------------------------------ the preconditioner


def fock(state: dict, ci: numpy.ndarray) -> numpy.ndarray:
    """The generalised Fock f_pq = h_pq + sum_rs gamma_rs [(pq|rs) - (ps|rq)
    / 2] of the reference `ci`, (m, m)."""
    h, g, nc, na = (state[k] for k in ("h", "g", "nc", "na"))
    gamma = numpy.zeros_like(h)
    gamma[range(nc), range(nc)] = 2.0
    if sum(state["nelec"]):
        active = slice(nc, nc + na)
        gamma[active, active] = rdm.rdm(ci, state["nelec"], 1, ordered=False)
    return (
        h
        + numpy.einsum("pqrs,rs->pq", g, gamma)
        - 0.5 * numpy.einsum("psrq,rs->pq", g, gamma)
    )


def _active_part(space, cls: str, f: numpy.ndarray) -> numpy.ndarray:
    """a, with [F, tau_n] = sum_m tau_m a_mn, F the active-active `f`, over
    a class's labels after the external ones: + f on a label a product
    creates, - f on one it annihilates."""
    labels, shape = op.LABELS[cls], op.shape(space, cls)
    inner = [x for x, letter in enumerate(labels) if letter in "ktuv"]
    # Both of Sir's products create t and annihilate u.
    product = op.PRODUCTS[cls][0]
    size = numpy.prod([shape[x] for x in inner], dtype=int)
    out = numpy.zeros((size, size))
    for x in inner:
        if labels[x] == "k":
            continue
        sign = -1.0 if product.index(labels[x]) % 2 else 1.0
        factors = [sign * f if y == x else numpy.eye(shape[y]) for y in inner]
        out += functools.reduce(numpy.kron, factors)
    return out


def commutator_diagonal(basis: metric.Basis, f: numpy.ndarray) -> numpy.ndarray:
    """<0|tau~_k^+ [F, tau~_k]|0>, F's core-core, active-active and
    virtual-virtual blocks (the others do not reach it): `metric.Block`'s
    external and active parts."""
    space = basis.space
    first = space.nc + space.na
    active = f[space.nc : first, space.nc : first]
    diagonal = numpy.diag(f)
    out = numpy.zeros(basis.size)
    for b in basis.blocks:
        if not b.kept.size:
            continue
        # A double's orderings of its external labels each have the same a.
        *single, double = (_active_part(space, cls, active) for cls in b.classes)
        rest = b.raw.shape[1] - sum(map(len, single))
        parts = [*single, *[double] * (rest // max(len(double), 1))]
        ax = linalg.block_diag(*parts) @ b.x
        external = diagonal[first + b.virtual].sum(axis=1)
        external = external - diagonal[b.core].sum(axis=1)
        out[b.kept] = external[:, None] + _diagonal(b.x, b.s @ ax)
    return out


def _diagonal(x: numpy.ndarray, y: numpy.ndarray) -> numpy.ndarray:
    """The diagonal of x^T y."""
    return numpy.einsum("nk,nk->k", x, y)


def denominators(state: dict, equations, ci, basis: metric.Basis) -> numpy.ndarray:
    """d_k = <0|tau~_k^+ F tau~_k|0> - <0|F|0>, the diagonal of CASPT2's
    zeroth-order equations.

    It is the commutator's diagonal plus <0|tau~_k^+ tau~_k|x>, |x> = (F -
    <0|F|0>)|0> in the CAS. As S is quadratic in c, the symmetric part of
    <0|tau^+ tau|x> is (S at c + x less S at c - x) / 4, from two more
    metrics; x is zero where the CAS is one CSF."""
    f = fock(state, ci)
    out = commutator_diagonal(basis, f)
    if ci.size == 1:
        return out
    active = slice(state["nc"], state["nc"] + state["na"])
    x = direct_spin1.contract_1e(f[active, active], ci, state["na"], state["nelec"])
    x = x - numpy.vdot(ci, x) * ci
    for sign in (1.0, -1.0):
        moved = ci + sign * x
        norm = numpy.linalg.norm(moved)
        other = equations.basis(moved / norm, basis.eta)
        for b, o in zip(basis.blocks, other.blocks, strict=True):
            out[b.kept] += 0.25 * sign * norm**2 * _diagonal(b.x, o.s @ b.x)
    return out


# ----------------------------------------------------------------- the loop


class Diis:
    """The combination, its coefficients adding up to one, of the last
    `DIIS_VECTORS` vectors that has the least error."""

    def __init__(self):
        self.vectors = collections.deque(maxlen=DIIS_VECTORS)
        self.errors = collections.deque(maxlen=DIIS_VECTORS)

    def __call__(self, vector, error) -> numpy.ndarray:
        self.vectors.append(vector)
        self.errors.append(error)
        n = len(self.errors)
        if n == 1:
            return vector
        # Eliminating the newest's coefficient leaves a least-squares problem.
        errors = numpy.array(self.errors)
        x = numpy.linalg.lstsq((errors[:-1] - error).T, -error, rcond=None)[0]
        return numpy.append(x, 1.0 - x.sum()) @ numpy.array(self.vectors)


def converge(state: dict, equations, ci, eta: float = 1e-6, start=None) -> dict:
    """The amplitudes at the fixed active vector `ci`, from `start` (raw,
    projected into the basis) or zero."""
    basis = equations.basis(ci, eta)
    d = numpy.maximum(denominators(state, equations, ci, basis), FLOOR)
    t = numpy.zeros(basis.size) if start is None else basis.project(start)
    diis, history = Diis(), []
    while True:
        amps = basis.to_raw(t)
        r = basis.to_orthogonal(equations.residual(amps, ci))
        history.append(float(numpy.linalg.norm(r)))
        done = history[-1] < RESIDUAL
        # A diverging solve ends where its numbers do.
        if done or len(history) > ITERATIONS or not numpy.isfinite(history[-1]):
            break
        t = diis(t - r / d, r / d)
    return {
        "converged": done,
        "energy": equations.energy(amps, ci) + state["e_const"],
        "iterations": len(history) - 1,
        "history": history,
        "amps": amps,
        "t": t,
        "basis": basis,
        "kept": basis.kept,
    }


def amplitudes(state: dict, order=None, eta: float = 1e-6) -> dict:
    """The amplitudes at the state's own reference, from T = 0."""
    return converge(state, Determinants(state, order), state["ci"], eta)
