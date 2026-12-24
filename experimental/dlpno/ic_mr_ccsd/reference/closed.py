#!/usr/bin/env python3
"""The closed-shell CCSD residual, complete, at any Fock matrix (#6317).

`residual(f, b, nc, t1, t2)` is `../../ccsd/notes/equations.md` as written:
T1-dressed, density-fitted, the occupied-virtual block of `f` not assumed
zero. The orbitals are the nc core ones and then the virtual ones, `f[p, q]`
over them, `b[Q, p, q]` the fitted integrals `(pq|rs) = sum_Q b b`, the
amplitudes `t1[i, a]` and `t2[i, j, a, b]`, the closed-shell `t_ij^ab`.

`raw` carries the residual to the raw projections of
`experimental/ic_mr_ccsd`, `<0|tau_rho^+ Hbar|0>`, and `amplitudes` that
package's raw amplitudes to these: its `t_ijrs` is half of `t_ij^rs`.

`raw_residual`, `energy` and `solve` are what `dense.py` uses.

From the worktree root, the check against determinants:

    uv run --group tools --python 3.13 python \\
        experimental/dlpno/ic_mr_ccsd/reference/closed.py
"""

from __future__ import annotations

import functools
import pathlib
import sys

import numpy

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "ic_mr_ccsd"))

import hbar  # noqa: E402
import solve as prototype  # noqa: E402
import space as sp  # noqa: E402

RESIDUAL = 1e-10  # the residual's largest element where `solve` stops
ITERATIONS = 100
BAR = 1e-11
SEED = 6317

# `optimize=True` would keep every intermediate within the output's size, and
# so evaluate the ladder in one step of nc^2 nv^4 naux.
einsum = functools.partial(numpy.einsum, optimize=("greedy", 10**10))


def residual(f, b, nc: int, t1, t2) -> tuple:
    """`R_i^a` and `R_ij^ab`, axes as the amplitudes'."""
    o, v = slice(0, nc), slice(nc, None)
    u = 2 * t2 - t2.transpose(0, 1, 3, 2)

    # The dressing, whole: the first index of a pair is the creator's.
    x, y = numpy.eye(len(f)), numpy.eye(len(f))
    x[v, o], y[o, v] = -t1.T, t1
    field = 2 * einsum("Qpq,Qkc,kc->pq", b, b[:, o, v], t1)
    field -= einsum("Qpc,Qkq,kc->pq", b[:, :, v], b[:, o], t1)
    f = x @ (f + field) @ y.T
    d = x @ b @ y.T
    ov = d[:, o, v]
    exchange = einsum("Qkc,Qld->kcld", ov, ov)

    one = f[v, v] - einsum("klbd,kcld->bc", u, exchange)
    two = f[o, o] + einsum("ljcd,kdlc->kj", u, exchange)
    four = einsum("Qki,Qlj->klij", d[:, o, o], d[:, o, o])
    four += einsum("ijcd,kcld->klij", t2, exchange)
    r2 = einsum("Qai,Qbj->ijab", d[:, v, o], d[:, v, o])
    r2 += einsum("klab,klij->ijab", t2, four)
    r2 += einsum("ijcd,Qac,Qbd->ijab", t2, d[:, v, v], d[:, v, v])

    mixed = einsum("Qki,Qac->aikc", d[:, o, o], d[:, v, v])
    c = mixed - 0.5 * einsum("liad,kdlc->aikc", t2, exchange)
    coulomb = 2 * exchange - exchange.transpose(0, 3, 2, 1)
    e = 2 * einsum("Qai,Qkc->aikc", d[:, v, o], ov) - mixed
    e += 0.5 * einsum("ilad,ldkc->aikc", u, coulomb)
    half = einsum("ijac,bc->ijab", t2, one) - einsum("ikab,kj->ijab", t2, two)
    half -= 0.5 * einsum("kjbc,aikc->ijab", t2, c)
    half -= einsum("kibc,ajkc->ijab", t2, c)
    half += 0.5 * einsum("jkbc,aikc->ijab", u, e)
    r2 += half + half.transpose(1, 0, 3, 2)

    m = einsum("Qkc,kicd->Qdi", ov, u)
    r1 = f[v, o].T + einsum("ikac,kc->ia", u, f[o, v])
    r1 += einsum("Qad,Qdi->ia", d[:, v, v], m)
    r1 -= einsum("Qak,Qki->ia", m, d[:, o, o])
    return r1, r2


def correlation(f, b, nc: int, t1, t2) -> float:
    """The correlation energy, `2 sum f_ia t_i^a` in it: Hbar's expectation
    value less H's."""
    ov = b[:, :nc, nc:]
    tau = t2 + einsum("ia,jb->ijab", t1, t1)
    tau = 2 * tau - tau.transpose(0, 1, 3, 2)
    pairs = einsum("ijab,Qia,Qjb->", tau, ov, ov)
    return float(pairs + 2 * numpy.vdot(f[:nc, nc:], t1))


# ------------------------------------------------------- the prototype's forms


def amplitudes(amps: dict) -> tuple:
    """`t1` and `t2` from raw amplitudes."""
    return amps["ia"], 2 * amps["Sijrs"]


def raw(r1, r2) -> dict:
    """The raw projections `ia` and `Sijrs` of a residual."""
    return {"ia": 2 * r1, "Sijrs": 4 * r2 - 2 * r2.transpose(0, 1, 3, 2)}


def raw_residual(f, b, nc: int, amps: dict) -> dict:
    return raw(*residual(f, b, nc, *amplitudes(amps)))


def energy(f, b, nc: int, amps: dict) -> float:
    return correlation(f, b, nc, *amplitudes(amps))


# ------------------------------------------------------------------ the solve


def solve(f, b, nc: int) -> dict:
    """The CCSD at the Fock matrix `f`, from zero: `energy`, the correlation
    energy, `iterations`, the updates made, `t1` and `t2`."""
    diagonal = numpy.diag(f)
    d1 = diagonal[nc:] - diagonal[:nc, None]
    d2 = d1[:, None, :, None] + d1[None, :, None, :]
    t1, t2 = numpy.zeros(d1.shape), numpy.zeros(d2.shape)
    diis = prototype.Diis(prototype.DIIS_VECTORS)
    for iteration in range(ITERATIONS):
        r1, r2 = residual(f, b, nc, t1, t2)
        if max(abs(r1).max(), abs(r2).max()) < RESIDUAL:
            e = correlation(f, b, nc, t1, t2)
            return {"energy": e, "iterations": iteration, "t1": t1, "t2": t2}
        error = numpy.concatenate([(r1 / d1).ravel(), (r2 / d2).ravel()])
        t = diis(numpy.concatenate([t1.ravel(), t2.ravel()]) - error, error)
        t1, t2 = t[: t1.size].reshape(t1.shape), t[t1.size :].reshape(t2.shape)
    raise AssertionError("the closed-shell CCSD did not converge")


# ------------------------------------------------------------------ the check


def random_case(nc: int, nv: int, rng) -> tuple:
    """Fitted integrals, a Fock matrix with every block, h and g with it, and
    raw amplitudes."""
    n = nc + nv
    b = rng.uniform(-1, 1, (2 * n, n, n)) / n
    b = b + b.transpose(0, 2, 1)
    f = rng.uniform(-1, 1, (n, n))
    f = f + f.T
    g = einsum("Qpq,Qrs->pqrs", b, b)
    core = slice(0, nc)
    field = 2 * einsum("pqkk->pq", g[:, :, core, core])
    field -= einsum("pkqk->pq", g[:, core, :, core])
    t = rng.uniform(-0.1, 0.1, (nc, nc, nv, nv))
    amps = {
        "ia": rng.uniform(-0.1, 0.1, (nc, nv)),
        "Sijrs": 0.5 * (t + t.transpose(1, 0, 3, 2)),
    }
    return f, b, f - field, g, amps


def check(nc: int = 2, nv: int = 6) -> float:
    """The largest miss, over the norm, of the residual's two classes and of
    the energy against `hbar` at the exact order, in determinants."""
    f, b, h, g, amps = random_case(nc, nv, numpy.random.default_rng(SEED))
    space = sp.Space(nc, 0, nv, (0, 0))
    c = space.embed(numpy.ones((1, 1)))
    exact = hbar.raw_residual(space, amps, c, h, g)
    worst = 0.0
    for cls, r in raw_residual(f, b, nc, amps).items():
        miss = numpy.linalg.norm(r - exact[cls]) / numpy.linalg.norm(exact[cls])
        print(f"closed.py, ({nc}, 0, {nv}), {cls}: {miss:.1e} of the norm")
        worst = max(worst, float(miss))
    exact = hbar.energy(space, amps, c, h, g) - hbar.energy(space, {}, c, h, g)
    miss = abs(energy(f, b, nc, amps) / exact - 1)
    print(f"closed.py, ({nc}, 0, {nv}), the energy: {miss:.1e}")
    return max(worst, miss)


if __name__ == "__main__":
    if not (worst := check()) <= BAR:
        raise SystemExit(f"a miss of {worst:.1e}, the bar is {BAR:.0e}")
