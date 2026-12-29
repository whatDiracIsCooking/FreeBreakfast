# SC-NEVPT2 under a rotation inside a degenerate inactive pair (NH3 1e) and a
# degenerate virtual pair
import numpy as np
from pyscf import gto, mcscf, mrpt, scf

hs = [
    (0.9377 * np.cos(t), 0.9377 * np.sin(t), -0.2737)
    for t in (np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3)
]
m = gto.M(
    atom=[("N", (0, 0, 0.1173))] + [("H", x) for x in hs], basis="6-31g", verbose=0
)
mf = scf.RHF(m).run(conv_tol=1e-13, conv_tol_grad=1e-9)
e = mf.mo_energy
nocc = m.nelectron // 2
print("RHF eps:", np.round(e[: nocc + 6], 5))


def deg(k):
    return any(abs(e[k] - e[j]) < 1e-6 for j in range(len(e)) if j != k)


occ = [k for k in range(nocc) if not deg(k)][-1]
vir = next(k for k in range(nocc, len(e)) if not deg(k))
mc = mcscf.CASCI(mf, 4, 2)
mc.fcisolver.conv_tol = 1e-13
mc.mo_coeff = mc.sort_mo([occ + 1, vir + 1, vir + 2, vir + 3])
mc.kernel(mc.mo_coeff)
mo, ci, eps = mc.canonicalize(mc.mo_coeff, mc.ci)
mc.mo_coeff, mc.ci, mc.mo_energy = mo, ci, eps
print(
    "inactive eps:",
    np.round(eps[: mc.ncore], 8),
    " virtual eps:",
    np.round(eps[mc.ncore + 4 : mc.ncore + 8], 6),
)


def sc(mo_):
    mc.mo_coeff = mo_
    pt = mrpt.NEVPT(mc)
    pt.canonicalized = True
    pt.verbose = 0
    return pt.kernel()


def rot(mo_, i, j, th):
    r = mo_.copy()
    c, s = np.cos(th), np.sin(th)
    r[:, i], r[:, j] = c * mo_[:, i] + s * mo_[:, j], -s * mo_[:, i] + c * mo_[:, j]
    return r


e0 = sc(mo)
ci_ = next(k for k in range(mc.ncore - 1) if abs(eps[k] - eps[k + 1]) < 1e-7)
v = next(
    k for k in range(mc.ncore + 4, len(eps) - 1) if abs(eps[k] - eps[k + 1]) < 1e-7
)
print("SC-NEVPT2 E2, canonical:", e0)
for th in (0.3, 0.7):
    print(
        f"  rotate degenerate inactive pair ({ci_},{ci_ + 1}) by {th}: "
        f"dE = {sc(rot(mo, ci_, ci_ + 1, th)) - e0:.3e}"
    )
    print(
        f"  rotate degenerate virtual pair  ({v},{v + 1}) by {th}: "
        f"dE = {sc(rot(mo, v, v + 1, th)) - e0:.3e}"
    )
print("  control, rerun unrotated: dE =", sc(mo) - e0)
