#!/usr/bin/env python3
"""Hbar = e^-T H e^T in determinants, exact or as the commutator series cut
after the n-fold commutator: Hbar|c>, the energy <0|Hbar|0>, the raw
residual <0|tau_rho^+ Hbar|0> and H_eff = P_CAS Hbar P_CAS.

The arguments are `note/ic_mr_ccsd.md`'s: `space` a `space.Space`, `amps` a
dict from class name to amplitudes, `c` a state (for the energy and the
residual a CAS one), `h` and `g` the integrals over the correlated
orbitals. No constant is added.

**Orders.** `order` is None (exact), n, or for `energy`, `raw_residual` and
`heff` also a pair (residual, energy), of which each takes its own; `heff`
takes the energy's.

**The series, multiplied out.** The n-fold commutator over n! is the sum
over j + k = n of (-T)^j/j! H T^k/k!, so order n is

    sum_(j <= n) (-T)^j/j! H s_(n-j),    s_k = sum_(l <= k) T^l/l! |c>,

n + 1 products with H and, by Horner's rule from the largest j, 2 n with T.

**What a projection reads.** T raises the core holes plus virtual electrons
by at least 1, H lowers them by at most 4, and tau_rho|0> has at most 4. A
term with k > 4 so never reaches the CAS, where every j > 0 is zero, and one
with j + k > 8 or j > 4 meets no tau_rho|0>. So the energy and H_eff take
k <= 4 and j = 0 and one H at any order, and the residual k <= 8 and j <= 4,
with one H when exact. Nothing is lost by it.
"""

from __future__ import annotations

import math
import weakref

import numpy
from operators import Cluster, exp_t, max_terms, project_t
from space import Space

# The most H lowers the core holes plus virtual electrons by, and the most
# that a tau_rho|0> has.
LOWERED = 4
# The CAS vectors `heff` takes at a time.
STACK = 16


def orders(order) -> tuple[int | None, int | None]:
    """`order` as the pair (residual, energy)."""
    pair = order if isinstance(order, tuple) else (order, order)
    if len(pair) != 2:
        raise ValueError(f"an order is None, n or a pair, not {order!r}")
    for n in pair:
        if n is not None and (not isinstance(n, int) or n < 0):
            raise ValueError(f"an order is None or n >= 0, not {n!r}")
    return pair


def _sums(cluster: Cluster, c: numpy.ndarray, most: int) -> list:
    """s_0, s_1, ... of the module's docstring up to s_most, or to the last
    that differs from the one before."""
    sums, term = [c], c
    for k in range(1, most + 1):
        term = cluster.apply(term) / k
        if not term.any():
            break
        sums.append(sums[-1] + term)
    return sums


def _series(cluster: Cluster, sums: list, h_on, order: int, most: int):
    """sum_(j <= most) (-T)^j/j! H s_(order-j), `h_on(s)` H|s>."""
    products: dict = {}
    out = None
    for j in range(min(order, most), -1, -1):
        k = min(order - j, len(sums) - 1)
        if k not in products:
            products[k] = h_on(sums[k])
        out = products[k] if out is None else products[k] - cluster.apply(out) / (j + 1)
    return out


def hbar(space, amps: dict, c, h, g, order: int | None = None) -> numpy.ndarray:
    """Hbar|c> on the whole space, `c` any state. The series is Hbar itself
    from order 4 + `max_terms` on."""
    n, _ = orders(order)
    if isinstance(order, tuple):
        raise ValueError("hbar takes one order")
    if n is None:
        return exp_t(space, amps, space.apply_h(exp_t(space, amps, c), h, g), sign=-1)
    most = max_terms(space)
    cluster = Cluster(space, amps)
    sums = _sums(cluster, c, min(n, most))
    return _series(cluster, sums, lambda x: space.apply_h(x, h, g), n, most)


def _reference(space, c) -> None:
    if not numpy.array_equal(space.project_cas(c), c):
        raise ValueError("the reference has a component outside the CAS")


def energy(space, amps: dict, c, h, g, order=None) -> float:
    """<c|Hbar|c>, c a CAS state."""
    _reference(space, c)
    _, n = orders(order)
    most = LOWERED if n is None else min(n, LOWERED)
    psi = _sums(Cluster(space, amps), c, most)[-1]
    out = space.apply_h_cas(psi[..., None], h, g)[..., 0]
    return float(numpy.vdot(space.extract(c), out))


def raw_residual(space, amps: dict, c, h, g, order=None) -> dict:
    """<c|tau_rho^+ Hbar|c> for every rho, as `amps` with every class, c a
    CAS state. From order 8 on it is the exact one."""
    _reference(space, c)
    n, _ = orders(order)
    top = 2 * LOWERED
    exact = n is None or n >= top
    cluster = Cluster(space, amps)
    sums = _sums(cluster, c, top if exact else n)
    # The exact form has every s_k at the last: a term with j + k > 8 is
    # there too, and the projection does not see it.
    x = _series(
        cluster,
        sums[-1:] if exact else sums,
        lambda s: space.apply_h(s, h, g),
        top if exact else n,
        LOWERED,
    )
    return project_t(space, c, x)


_LOW: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _low(space) -> Space:
    """`space` with at most two core holes and two virtual electrons of one
    spin. H reaches the CAS from no others and T never lowers either count,
    so P_CAS H e^T P_CAS is the same there."""
    if space not in _LOW:
        holes, particles = (
            2 if cap is None else min(cap, 2) for cap in (space.holes, space.particles)
        )
        low = Space(space.nc, space.na, space.nv, space.nelec, holes, particles)
        # The space itself would be a key that its own value keeps alive.
        _LOW[space] = low if low.size < space.size else None
    return _LOW[space] or space


def heff(space, amps: dict, h, g, order=None) -> numpy.ndarray:
    """P_CAS Hbar P_CAS = P_CAS H e^T P_CAS, dense over the CAS determinants
    in the order of an active CI vector's ravel(). Not symmetric."""
    _, n = orders(order)
    most = LOWERED if n is None else min(n, LOWERED)
    low = _low(space)
    cluster = Cluster(low, amps)
    na, nb = len(low.alpha.cas), len(low.beta.cas)
    out = numpy.zeros((na, nb, na, nb))
    # With as many alpha as beta electrons Hbar commutes with their swap, so
    # the column (b, a) is the column (a, b) transposed.
    even = low.nelec[0] == low.nelec[1]
    labels = [(a, b) for a in range(na) for b in range(a if even else 0, nb)]
    for start in range(0, len(labels), STACK):
        some = labels[start : start + STACK]
        c = numpy.zeros((*low.shape, len(some)))
        for x, (a, b) in enumerate(some):
            c[low.alpha.cas[a], low.beta.cas[b], x] = 1.0
        columns = low.apply_h_cas(_sums(cluster, c, most)[-1], h, g)
        for x, (a, b) in enumerate(some):
            out[:, :, a, b] = columns[..., x]
            if even:
                out[:, :, b, a] = columns[..., x].T
    return out.reshape(math.prod((na, nb)), -1)
