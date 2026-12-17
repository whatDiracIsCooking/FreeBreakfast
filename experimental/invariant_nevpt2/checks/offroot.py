import itertools

import numpy as np
from pyscf.fci import addons, direct_spin1, spin_op

np.random.seed(7)
n = 4
ne = (2, 2)
h1 = np.random.randn(n, n)
h1 = h1 + h1.T
L = np.random.randn(6, n, n) * 0.4
L = L + L.transpose(0, 2, 1)
eri = np.einsum("xpq,xrs->pqrs", L, L)
h2e = eri.transpose(0, 2, 1, 3)  # pyscf nevpt2's h2e
e, cs = direct_spin1.kernel(h1, eri, n, ne, nroots=4, tol=1e-13, max_cycle=400)
cs = [c for c in cs]


def H(ci, nel):
    return direct_spin1.contract_2e(
        direct_spin1.absorb_h1e(h1, eri, n, nel, 0.5), ci, n, nel
    )


cre = [
    lambda c, p, nel: (addons.cre_a(c, n, nel, p), (nel[0] + 1, nel[1])),
    lambda c, p, nel: (addons.cre_b(c, n, nel, p), (nel[0], nel[1] + 1)),
]
des = [
    lambda c, p, nel: (addons.des_a(c, n, nel, p), (nel[0] - 1, nel[1])),
    lambda c, p, nel: (addons.des_b(c, n, nel, p), (nel[0], nel[1] - 1)),
]


def E(c, p, q):  # E_pq |c>
    out = 0
    for s in (0, 1):
        d, nel = des[s](c, q, ne)
        x, _ = cre[s](d, p, nel)
        out = out + x
    return out


def dot(a, b):
    return float(np.vdot(a, b))


def rdms(M, Mp):  # <M|E_pq|M'>, <M|E_pq E_rs|M'>
    Eket = {(r, s): E(cs[Mp], r, s) for r in range(n) for s in range(n)}
    Ebra = {
        (q, p): E(cs[M], q, p) for q in range(n) for p in range(n)
    }  # E_qp|M> = (<M|E_pq)^dag
    d1 = np.array([[dot(cs[M], Eket[p, q]) for q in range(n)] for p in range(n)])
    d2 = np.zeros((n,) * 4)
    for p, q, r, s in itertools.product(range(n), repeat=4):
        d2[p, q, r, s] = dot(Ebra[q, p], Eket[r, s])
    return d1, d2


def oracle(M, Mp):
    # Sijr: nu_a = a^+_{a s}|M'>;  Si: nu_a = a_{a s}|M'>
    out = {}
    for name, op in (("cre", cre), ("des", des)):
        S = np.zeros((n, n))
        G = np.zeros((n, n))
        for s in (0, 1):
            kets = [op[s](cs[Mp], a, ne) for a in range(n)]
            bras = [op[s](cs[M], p, ne) for p in range(n)]
            for p in range(n):
                for a in range(n):
                    S[p, a] += dot(bras[p][0], kets[a][0])
                    G[p, a] += dot(bras[p][0], H(kets[a][0], kets[a][1]))
        out[name] = (S, G - e[Mp] * S)  # K = <mu^+ [H,nu]>
    return out


d = np.eye(n)


def hdm1(dm1, ov):
    return 2 * d * ov - dm1.T


def a3(dm1, dm2, ov, fix):
    h = hdm1(dm1, ov)
    r1 = np.einsum("ia,pi->pa", h1, h) if fix else np.einsum("ia,ip->pa", h1, h)
    return (
        r1
        + 2 * np.einsum("ijka,pj,ik->pa", h2e, d, dm1)
        - np.einsum("ijka,jpik->pa", h2e, dm2)
    )


def a25(dm1, dm2, ov):
    return (
        -np.einsum("pi,ai->ap", h1, dm1)
        - np.einsum("pijk,jaik->ap", h2e, dm2)
        + 2 * ov * h1.T
        + 2 * np.einsum("piaj,ij->ap", h2e, dm1)
    )


def conv(d1, d2, pairswap):
    return (d1, d2.transpose(2, 3, 0, 1) if pairswap else d2)


print("2S+1:", [round(spin_op.spin_square(c, n, ne)[1], 3) for c in cs])


def a25rows(dm1, dm2, ov, alt):
    if not alt:
        return (
            -np.einsum("pi,ai->ap", h1, dm1)
            - np.einsum("pijk,jaik->ap", h2e, dm2)
            + 2 * ov * h1.T
            + 2 * np.einsum("piaj,ij->ap", h2e, dm1)
        )
    # A3's own rows with row 1 fixed, i.e. the commutator form
    return a3(dm1, dm2, ov, 1)


for M, Mp in ((0, 0), (2, 2), (0, 2), (2, 0)):
    ov = float(M == Mp)
    o = oracle(M, Mp)["cre"][1]
    d1, d2 = rdms(M, Mp)
    d1s, d2s = rdms(Mp, M)
    print("pair", (M, Mp))
    for name, f in (
        ("A3 as coded", lambda a, b, v: a3(a, b, v, 0)),
        ("A3 row1 fixed", lambda a, b, v: a3(a, b, v, 1)),
        ("A25 as coded, const dropped", lambda a, b, v: a25rows(a, b, v, 0)),
        ("A25 as coded, const kept", lambda a, b, v: a25rows(a, b, 1.0, 0)),
    ):
        errs = []
        for _lab, (x1, x2) in (("MM'", (d1, d2)), ("M'M", (d1s, d2s))):
            g = f(x1, x2, ov)
            errs += [abs(g - o).max(), abs(g - o.T).max()]
        print(
            f"  {name:30s} best over orientation/transposes: {min(errs):.1e}   all: "
            + " ".join(f"{x:.1e}" for x in errs)
        )
