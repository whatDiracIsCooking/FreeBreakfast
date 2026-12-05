"""The check of `docs/mp2_hessian.md`'s response part in the form
`mp2_hessian_response` computes it: every element of the dense script's
`response` (`mp2_hessian_dense.py`'s `element`) rebuilt from the step's
quantities, the first-order Y, P^(x) and F̃^y, U against D̄, W, P and E,
the skeleton F^[x], the derivative J/K at P `G^[x](P)`, the store of Γ
alone against the derivative integrals `Zns`, the rotated stack K, G of
the first-order HF density and `G(P)`, and the largest difference printed.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        steps/tests/data/mp2_hessian_response_check.py [frozen]

It writes nothing: the page's "What the equations were checked against"
records what it printed.
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "tools" / "emit"))

import mp2_hessian_dense as dn  # noqa: E402
import numpy as np  # noqa: E402


def delta(u, x):
    """`δ^x X = U^x X + X U^xᵀ`."""
    return u @ x + x @ u.T


def delta2(ux, uy, x):
    """`δ^xy X = U^x X U^yᵀ + U^y X U^xᵀ`."""
    return ux @ x @ uy.T + uy @ x @ ux.T


def main() -> None:
    frozen = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    st = dn.State(dn.converge(dn.ATOMS), frozen)
    ints = st.ints
    ints.load_second()
    n = 3 * ints.natm
    first = [dn.First(st, ints.first(x)) for x in range(n)]
    o, v, a = st.o, st.v, st.a
    nmo, nocc = st.nmo, st.nocc
    d = np.zeros((nmo, nmo))
    d[o, o] = 2.0 * np.eye(nocc)
    p, dbar, w, e = st.p, st.dbar, st.w, st.e
    lam_ns = np.zeros_like(st.b)
    lam_ns[:, a, v] = st.gam
    lam_ns[:, v, a] = st.gam.transpose(0, 2, 1)
    gp0 = st.g(p)
    fskel, gpx, gdd, zns, kmat = [], [], [], [], []
    for f in first:
        eri1 = np.einsum("Qpq,Qrs->pqrs", f.bx, st.b)
        eri1 = eri1 + eri1.transpose(2, 3, 0, 1)

        def g1(x, eri1=eri1):
            return np.einsum("pqrs,rs->pq", eri1, x) - 0.5 * np.einsum(
                "prqs,rs->pq", eri1, x
            )

        fskel.append(f.h + g1(d))
        gpx.append(g1(p))
        gdd.append(st.g(delta(f.u, d)))
        zns.append(np.einsum("Qrq,Qpq->rp", f.kt, lam_ns))
        utb = np.einsum("ri,Qrs->Qis", f.u[:, a], st.b)
        kmat.append(np.einsum("Qia,Qis->sa", st.gam, utb))
    worst = largest = 0.0
    for x in range(n):
        for y in range(n):
            fx, fy = first[x], first[y]
            h2, s2, t2, m2 = ints.second(x // 3, y // 3)
            k, j = x % 3, y % 3
            ref = dn.element(st, fx, fy, h2[k, j], s2[k, j], t2[k, j], m2[k, j], 0.0)
            ux, uy = fx.u, fy.u
            got = (
                4.0 * np.vdot(fx.gam_beta, (fy.beta - fy.r)[:, a, v])
                + np.vdot(fx.pij, fy.f[a, a])
                + np.vdot(fx.pab, fy.f[v, v])
                + np.vdot(delta2(ux, uy, dbar), np.diag(e))
                - np.vdot(delta(ux, w), fy.s)
                - np.vdot(delta(uy, w), fx.s)
                - np.vdot(delta2(ux, uy, w), np.eye(nmo))
                + np.vdot(delta(uy, dbar), fskel[x])
                + np.vdot(delta(ux, dbar), fskel[y])
                + np.vdot(delta(uy, d), gpx[x])
                + np.vdot(delta(ux, d), gpx[y])
                + 4.0 * (np.vdot(ux, zns[y]) + np.vdot(uy, zns[x]))
                + 4.0 * (np.vdot(kmat[x], uy[:, v]) + np.vdot(kmat[y], ux[:, v]))
                + np.vdot(delta(ux, dbar), gdd[y])
                + np.vdot(delta(uy, p), gdd[x])
                + np.vdot(delta2(ux, uy, d), gp0)
            )
            worst = max(worst, abs(got - ref["response"]))
            largest = max(largest, abs(ref["response"]))
    print(
        f"frozen {frozen}: the step's form {worst:.1e} off the response part, "
        f"of {largest:.3f}"
    )


if __name__ == "__main__":
    main()
