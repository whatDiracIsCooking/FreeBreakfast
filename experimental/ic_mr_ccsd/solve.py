#!/usr/bin/env python3
"""The solve of `note/ic_mr_ccsd.md`, "The solve": the amplitude equations
R~_k = <0|tau~_k^+ Hbar|0> = 0 at a fixed reference c, and the macro-loop
that relaxes c with them.

`amplitudes(state, order, eta)` and `icmrccsd(state, order, eta)` do so in
determinants, `state` a `states.load` dict. `converge` is the amplitude loop
alone. Both loops are told what to solve by an object of four functions,
`Determinants` the first, all of an active CI vector `ci` and raw amplitudes
`amps`:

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
`icmrccsd` documents what it adds.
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
# The macro-loop's: its stopping rules on the two energies and on c, and the
# most macro-iterations.
ENERGY = 1e-10
STEP = 1e-8
MACRO = 50
# While c still moves by some step, its amplitudes need |R~| under LOOSE and
# under CLOSER times that step, in at most INNER updates.
LOOSE = 1e-3
CLOSER = 1e-2
INNER = 30
# c has few parameters: with more vectors the extrapolation fits their noise.
DIIS_REFERENCES = 3


class Determinants:
    """The equations of `state` by `metric.py` and `hbar.py`, `order` as
    the note's "Truncation" has it, `gno` and `scale` as `metric.basis`."""

    def __init__(self, state: dict, order=None, *, gno: bool = False, scale=None):
        self.cut = {"gno": gno, "scale": scale}
        self.space = states.space(state)
        self.h, self.g, self.order = state["h"], state["g"], order

    def basis(self, ci, eta: float) -> metric.Basis:
        return metric.basis(self.space, self.space.embed(ci), eta, **self.cut)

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
    `most` vectors that has the least error."""

    def __init__(self, most: int):
        self.vectors = collections.deque(maxlen=most)
        self.errors = collections.deque(maxlen=most)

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


def converge(
    state: dict,
    equations,
    ci,
    eta: float = 1e-6,
    start=None,
    tolerance: float = RESIDUAL,
    most: int | None = None,
) -> dict:
    """The amplitudes at the fixed active vector `ci`, from `start` (raw,
    projected into the basis) or zero, until |R~| < `tolerance` or after
    `most` updates (ITERATIONS)."""
    most = ITERATIONS if most is None else most
    basis = equations.basis(ci, eta)
    d = numpy.maximum(denominators(state, equations, ci, basis), FLOOR)
    t = numpy.zeros(basis.size) if start is None else basis.project(start)
    diis, history = Diis(DIIS_VECTORS), []
    while True:
        amps = basis.to_raw(t)
        r = basis.to_orthogonal(equations.residual(amps, ci))
        history.append(float(numpy.linalg.norm(r)))
        done = history[-1] < tolerance
        # A diverging solve ends where its numbers do.
        if done or len(history) > most or not numpy.isfinite(history[-1]):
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


# ----------------------------------------------------------- the relaxation


def root(matrix: numpy.ndarray, ci: numpy.ndarray) -> tuple[complex, numpy.ndarray]:
    """H_eff's eigenvalue whose right eigenvector overlaps the most with
    `ci`, and that vector, normalised, the overlap positive (its real part
    where the eigenvalue is complex)."""
    values, vectors = numpy.linalg.eig(matrix)
    k = numpy.argmax(abs(ci.ravel() @ vectors) / numpy.linalg.norm(vectors, axis=0))
    c = vectors[:, k].real
    c = c / numpy.linalg.norm(c)
    return complex(values[k]), numpy.copysign(1.0, ci.ravel() @ c) * c.reshape(ci.shape)


def icmrccsd(
    state: dict,
    order=None,
    eta: float = 1e-6,
    relax: bool = True,
    *,
    cas_root: bool = True,
    start: dict | None = None,
    equations=None,
) -> dict:
    """The relaxed energy: the amplitudes at c, c the root of H_eff at those
    amplitudes, until both stand still. `relax` False is `amplitudes`.

    The first c is H_eff's root at T = 0, the CAS root of the largest overlap
    with the state's (the state's own where that is a root); with `cas_root`
    False it is the state's. `start`, an earlier result in the same or
    nearly the same orbitals, gives c and the amplitudes instead.
    `equations` replaces `Determinants(state, order)`.

    The result is `amplitudes`' at the last c, with `converged` the whole
    loop's and `iterations` every update made, and

    - `ci`: that c, which `energy` = <0|Hbar|0> and `amps` belong to;
    - `eigenvalue`: H_eff's root, total as `energy` is, None if not relaxed;
    - `complex`: the root had |Im| over 1e-10, which ends the loop;
    - `macro`: a dict per macro-iteration, `energy`, `eigenvalue`, `step` (the
      norm of c's change), `iterations`, `residual`."""
    equations = Determinants(state, order) if equations is None else equations
    ci, amps = state["ci"], None
    if start is not None:
        ci, amps = start["ci"], start["amps"]
    elif relax and cas_root and ci.size > 1:
        ci = root(equations.heff({}), ci)[1]
    if not relax:
        out = converge(state, equations, ci, eta, amps)
        extra = {"ci": ci, "eigenvalue": None, "complex": False, "macro": []}
        return out | extra
    # One determinant has nothing to relax.
    tolerance, most = (LOOSE, INNER) if ci.size > 1 else (RESIDUAL, ITERATIONS)
    macro, diis = [], Diis(DIIS_REFERENCES)
    done = is_complex = False
    while True:
        out = converge(state, equations, ci, eta, amps, tolerance, most)
        amps, residual = out["amps"], out["history"][-1]
        row = {
            "energy": out["energy"],
            "eigenvalue": numpy.nan,
            "step": numpy.nan,
            "iterations": out["iterations"],
            "residual": residual,
        }
        macro.append(row)
        if not (numpy.isfinite(residual) and numpy.isfinite(out["energy"])):
            break
        value, new = root(equations.heff(amps), ci)
        change = new - ci
        row["eigenvalue"] = value.real + state["e_const"]
        row["step"] = float(numpy.linalg.norm(change))
        is_complex = abs(value.imag) > ENERGY
        done = (
            not is_complex
            and abs(row["eigenvalue"] - row["energy"]) < ENERGY
            and row["step"] < STEP
            and residual < RESIDUAL
        )
        if done or is_complex or len(macro) == MACRO:
            break
        tolerance = max(RESIDUAL, min(LOOSE, CLOSER * row["step"]))
        ci = diis(new.ravel(), change.ravel()).reshape(ci.shape)
        ci = ci / numpy.linalg.norm(ci)
    return out | {
        "converged": done,
        "iterations": sum(m["iterations"] for m in macro),
        "ci": ci,
        "eigenvalue": macro[-1]["eigenvalue"],
        "complex": is_complex,
        "macro": macro,
    }
