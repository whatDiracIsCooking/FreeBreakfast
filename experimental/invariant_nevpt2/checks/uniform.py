# Determinant-space prototype of the uniform (union-space) QD-NEVPT2 at operator level.
import numpy as np
import scipy.linalg as sla
from pyscf import ao2mo, gto, scf
from pyscf.fci import cistring, direct_spin1, spin_op

np.set_printoptions(precision=10, linewidth=160)


class Sys:
    def __init__(s, h1, eri, e0, ncore, ncas, nelec):
        s.h1, s.eri, s.e0, s.n, s.nc, s.na = h1, eri, e0, h1.shape[0], ncore, ncas
        n = s.n
        s.ne = (nelec // 2,) * 2
        s.nea = (nelec // 2 - ncore,) * 2
        c = slice(0, ncore)
        s.act = a = slice(ncore, ncore + ncas)
        s.hc = (
            h1
            + 2 * np.einsum("pqii->pq", eri[:, :, c, c])
            - np.einsum("piiq->pq", eri[:, c, c, :])
        )
        s.ecore = e0 + sum(h1[i, i] + s.hc[i, i] for i in range(ncore))
        s.heff, s.eria = s.hc[a, a], eri[a, a, a, a]
        astr = cistring.make_strings(range(ncas), s.nea[0])
        s.addr = np.array(
            [
                cistring.str2addr(
                    n, s.ne[0], int(((1 << ncore) - 1) | (int(x) << ncore))
                )
                for x in astr
            ]
        )
        s.shape = (cistring.num_strings(n, s.ne[0]),) * 2
        # CASCI: full diagonalisation in the active space, singlets only
        na = len(astr)
        Ha = direct_spin1.absorb_h1e(s.heff, s.eria, ncas, s.nea, 0.5)
        Hm = np.array(
            [
                direct_spin1.contract_2e(
                    Ha, np.eye(na * na)[k].reshape(na, na), ncas, s.nea
                ).ravel()
                for k in range(na * na)
            ]
        )
        w, v = np.linalg.eigh((Hm + Hm.T) / 2)
        keep = [
            k
            for k in range(len(w))
            if abs(spin_op.spin_square(v[:, k].reshape(na, na), ncas, s.nea)[0]) < 1e-8
        ]
        s.Ea = w[keep] + s.ecore
        s.ca = [v[:, k].reshape(na, na) for k in keep]

    def embed(s, ca):
        f = np.zeros(s.shape)
        f[np.ix_(s.addr, s.addr)] = ca
        return f

    def setup(s, roots):
        n, nc, na = s.n, s.nc, s.na
        s.roots = roots
        g = sum(direct_spin1.make_rdm1(s.ca[r], na, s.nea) for r in roots) / len(roots)
        t = s.act
        f = (
            s.hc
            + np.einsum("pqtu,tu->pq", s.eri[:, :, t, t], g)
            - 0.5 * np.einsum("ptuq,tu->pq", s.eri[:, t, t, :], g)
        )
        s.fock = f
        s.eps = np.diag(f).copy()
        h1D = np.zeros((n, n))
        eD = np.zeros((n,) * 4)
        for p in list(range(nc)) + list(range(nc + na, n)):
            h1D[p, p] = s.eps[p]
        h1D[t, t] = s.heff
        eD[t, t, t, t] = s.eria
        cD = s.ecore - 2 * s.eps[:nc].sum()
        H = direct_spin1.absorb_h1e(s.h1, s.eri, n, s.ne, 0.5)
        HD = direct_spin1.absorb_h1e(h1D, eD, n, s.ne, 0.5)
        N = s.shape[0] ** 2
        eye = np.eye(N)
        s.Hm = (
            np.array(
                [
                    direct_spin1.contract_2e(
                        H, eye[k].reshape(s.shape), n, s.ne
                    ).ravel()
                    for k in range(N)
                ]
            )
            + s.e0 * eye
        )
        s.HDm = (
            np.array(
                [
                    direct_spin1.contract_2e(
                        HD, eye[k].reshape(s.shape), n, s.ne
                    ).ravel()
                    for k in range(N)
                ]
            )
            + cD * eye
        )
        s.Phi = np.array([s.embed(s.ca[r]).ravel() for r in roots]).T
        s.E = s.Ea[roots]
        s.cas = np.zeros(s.shape, bool)
        s.cas[np.ix_(s.addr, s.addr)] = True
        s.cas = s.cas.ravel()
        return abs(s.HDm @ s.Phi - s.Phi * s.E).max(), abs(
            s.Hm @ s.Phi - s.HDm @ s.Phi
        ).max()

    def gens(s, vecs):  # all E_pq|v>, E_pq E_rs|v>, CAS determinants projected out
        V = np.atleast_2d(vecs.T).T
        n = s.n
        us = []
        for p in range(n):
            for q in range(n):
                u = np.zeros((n, n))
                u[p, q] = 1
                us.append(u)

        def ap(u, x):
            return direct_spin1.contract_1e(u, x.reshape(s.shape), n, s.ne).ravel()

        one = np.array([ap(u, V[:, k]) for k in range(V.shape[1]) for u in us]).T
        two = np.array([ap(u, one[:, k]) for k in range(one.shape[1]) for u in us]).T
        G = np.concatenate([one, two], axis=1)
        G[s.cas] = 0
        return G

    def basis(s, G, tol=1e-10):
        w, v = np.linalg.eigh(G @ G.T)
        k = w > tol * w[-1]
        return v[:, k], w[::-1]

    def qd(s, B, Phi):  # Bloch equation in span(B), any frame Phi of P
        h = Phi.T @ s.HDm @ Phi
        b = B.T @ ((s.Hm - s.HDm) @ Phi)
        X = sla.solve_sylvester(B.T @ s.HDm @ B, -h, -b)
        C = b.T @ X
        return h + (C + C.T) / 2, C


def canon(h1, eri, f, nc, na):
    n = h1.shape[0]
    U = np.eye(n)
    for sl in (slice(0, nc), slice(nc + na, n)):
        U[sl, sl] = np.linalg.eigh(f[sl, sl])[1]
    return U.T @ h1 @ U, np.einsum("pqrs,pa,qb,rc,sd->abcd", eri, U, U, U, U)


def mol_ints(atom, basis="sto-3g"):
    m = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(m).run(conv_tol=1e-12)
    C = mf.mo_coeff
    return (
        C.T @ mf.get_hcore() @ C,
        ao2mo.restore(1, ao2mo.kernel(m, C), C.shape[1]),
        m.energy_nuc(),
    )


print("=== A. BH3 (distorted), STO-3G, 2 core / CAS(4,4) / 2 virtual, 3 singlet roots")
h1, eri, e0 = mol_ints("B 0 0 0.1; H 0 1.25 0.05; H 1.0 -0.62 -0.1; H -1.1 -0.55 0")
S = Sys(h1, eri, e0, 2, 4, 8)
roots = [0, 1, 2]
S.setup(roots)
h1, eri = canon(h1, eri, S.fock, 2, 4)
S = Sys(h1, eri, e0, 2, 4, 8)
print(
    "  |H^D M - E_M M|, |V M| in P :",
    S.setup(roots)[0],
    abs(S.Phi.T @ (S.Hm - S.HDm) @ S.Phi).max(),
)
print("  CASCI E:", S.E, " eps:", np.round(S.eps, 3))
Gs = [S.gens(S.Phi[:, k]) for k in range(3)]
Bs, sv = zip(*[S.basis(G) for G in Gs], strict=True)
BU, svU = S.basis(np.concatenate(Gs, axis=1))
print(
    "  dim S^M:",
    [b.shape[1] for b in Bs],
    " dim union:",
    BU.shape[1],
    " dim uncontracted Q:",
    (~S.cas).sum(),
)
HU, CU = S.qd(BU, S.Phi)
Css = np.zeros((3, 3))
for N in range(3):
    Css[:, N] = S.qd(Bs[N], S.Phi[:, [N]])[1][0, 0] if False else 0
    B = Bs[N]
    b = B.T @ ((S.Hm - S.HDm) @ S.Phi)
    Css[:, N] = b.T @ np.linalg.solve(
        B.T @ S.HDm @ B - S.E[N] * np.eye(B.shape[1]), -b[:, N]
    )
Q = np.eye(len(S.cas))[:, ~S.cas]
Hun, Cun = S.qd(Q, S.Phi)
Hss = np.diag(S.E) + (Css + Css.T) / 2
print("  QD energies  state-specific:", np.linalg.eigvalsh(Hss))
print("               uniform       :", np.linalg.eigvalsh(HU))
print("               uncontracted  :", np.linalg.eigvalsh(Hun))
print("  C_NN  ss / uniform / uncontracted (Eq. order wants ss >= uni >= unc):")
print(np.array([np.diag(Css), np.diag(CU), np.diag(Cun)]))
print(
    "  |C_ss - C_ss^T|max =",
    abs(Css - Css.T).max(),
    "  |C_uni - C_uni^T|max =",
    abs(CU - CU.T).max(),
)
W = np.linalg.qr(np.random.default_rng(1).standard_normal((3, 3)))[0]
PhiW = S.Phi @ W
BW, _ = S.basis(S.gens(PhiW))
HW, _ = S.qd(BW, PhiW)
print(
    "  frame rotation: dim",
    BW.shape[1],
    " |P_S - P_S(rotated frame)| =",
    abs(BU @ BU.T - BW @ BW.T).max(),
    " |Heff_W - W^T Heff W| =",
    abs(HW - W.T @ HU @ W).max(),
    " eig shift =",
    abs(np.linalg.eigvalsh(HW) - np.linalg.eigvalsh(HU)).max(),
)
# the state-specific recipe applied in the rotated frame (each rotated state its own
# space), eigenvalue shift
Cr = np.zeros((3, 3))
hW = PhiW.T @ S.HDm @ PhiW
for N in range(3):
    B, _ = S.basis(S.gens(PhiW[:, N]))
    b = B.T @ ((S.Hm - S.HDm) @ PhiW)
    Cr[:, N] = b.T @ np.linalg.solve(
        B.T @ S.HDm @ B - hW[N, N] * np.eye(B.shape[1]), -b[:, N]
    )
print(
    "  state-specific recipe in the rotated frame, eig shift =",
    abs(np.linalg.eigvalsh(hW + (Cr + Cr.T) / 2) - np.linalg.eigvalsh(Hss)).max(),
    "(not a valid QD-NEVPT2 off a degeneracy; "
    "shows the perturber-space dependence only)",
)
k = min(len(x) for x in sv)
mx = np.max([x[:k] for x in sv], axis=0)
print(
    "  Weyl: min_j [sigma_j(union) - max_M sigma_j(S_M)] / sigma_1 =",
    ((svU[:k] - mx) / svU[0]).min(),
    " sigma_1(union)/sum sigma_1 =",
    svU[0] / sum(x[0] for x in sv),
)
D = np.linalg.eigvalsh(BU.T @ S.HDm @ BU)
print(
    "  smallest denominator per root (uniform):",
    [float((D - e).min()) for e in S.E],
    " (state-specific):",
    [
        float((np.linalg.eigvalsh(Bs[N].T @ S.HDm @ Bs[N]) - S.E[N]).min())
        for N in range(3)
    ],
)

print(
    "=== B. Separability: two non-interacting H4 (1 core / CAS(2,2) / 1 virtual each);"
    " P = {0_A,1_A} x 0_B"
)
fa = mol_ints("H 0 0 0; H 0 0 0.9; H 0 0 2.1; H 0 0 3.0")
fb = mol_ints("H 0 0 0; H 0 0 0.8; H 0.3 0 2.0; H 0.3 0 2.85")
A = Sys(*fa, 1, 2, 4)
A.setup([0, 1])
HA, _ = A.qd(A.basis(A.gens(A.Phi))[0], A.Phi)
B_ = Sys(*fb, 1, 2, 4)
B_.setup([0])
HB, _ = B_.qd(B_.basis(B_.gens(B_.Phi))[0], B_.Phi)
h1 = np.zeros((8, 8))
eri = np.zeros((8,) * 4)
h1[:4, :4] = fa[0]
h1[4:, 4:] = fb[0]
eri[:4, :4, :4, :4] = fa[1]
eri[4:, 4:, 4:, 4:] = fb[1]
perm = [0, 4, 1, 2, 5, 6, 3, 7]
h1 = h1[np.ix_(perm, perm)]
eri = eri[np.ix_(perm, perm, perm, perm)]
AB = Sys(h1, eri, fa[2] + fb[2], 2, 4, 8)
tgt = [A.Ea[0] + B_.Ea[0] - 0, A.Ea[1] + B_.Ea[0]]
sel = []
for t in tgt:
    c = [k for k in range(len(AB.Ea)) if abs(AB.Ea[k] - t) < 1e-9]
    assert len(c) == 1, (t, AB.Ea)
    sel.append(c[0])
print(
    "  supersystem roots",
    sel,
    " checks:",
    AB.setup(sel),
    " core/virt Fock off-diagonals:",
    abs(AB.fock[0, 1]),
    abs(AB.fock[6, 7]),
)
BAB, _ = AB.basis(AB.gens(AB.Phi))
HAB, _ = AB.qd(BAB, AB.Phi)
ref = np.linalg.eigvalsh(HA) + HB[0, 0]
print("  uniform supersystem:", np.linalg.eigvalsh(HAB))
print("  fragments A + B    :", ref)
print("  difference         :", np.linalg.eigvalsh(HAB) - ref)
print(
    "  correlation energies A:", np.linalg.eigvalsh(HA) - A.E, " B:", HB[0, 0] - B_.E[0]
)
