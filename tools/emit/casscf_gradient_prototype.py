#!/usr/bin/env python3
"""Check `docs/casscf_gradient.md`'s store form before it is built.

Writes nothing. Every two-electron term of the DF-CASSCF gradient is
assembled as the page gives it, one store, its partner and a list of
Coulomb pairs in `EriManager::gradient_stores`' form, and contracted with
PySCF's derivative integrals (`int3c2e_ip1`, `int3c2e_ip2`,
`int2c2e_ip1`) on the host; the one-electron terms at the page's D and W.

1. **State-specific**: H2O and the skew H2O, CAS(4,4), cc-pVDZ /
   cc-pVDZ-JKFIT, against PySCF's `df.grad.casscf`.
2. **State-averaged**: both roots of H2CO SA-2 CAS(4,3) at [0.5, 0.5],
   the Lagrangian at PySCF's own multipliers (`Lvec`), against
   `df.grad.sacasscf`. The page's closed form of the orbital response's
   Fock, F_L, is held against a complex-step derivative of F along
   C -> C (1 + i e kappa).
3. **Dynamic weights**: H2CO SA-2 at beta = 10 / Eh, the outer loop
   (fixed-weight solves, the weights reset from the energies until they
   move by under 1e-10). Root 0's gradient along one seeded unit
   displacement by the page's formula, v = e_0 + u, u = W'^T a,
   (1 + M W'^T) a = -M e_0, M_rs = g_r . H~^-1 g_s from PySCF's own
   per-root multipliers at the converged weights, the Lagrangian of the
   mix through the same store, against the five-point central difference
   of the loop's root-0 energy at h = 5e-3 bohr, the difference's error
   estimate its distance from the three-point value at the same h.

Every case is the DF-CASSCF over PySCF's DF-RHF sharing its `with_df`
(the C++ tree's generator's rule), so energy and derivative are fitted
alike, over this tree's own basis JSON.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_gradient_prototype.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from pyscf import df, fci, gto, lib, mcscf, scf
from pyscf.grad import rhf as rhf_grad
from pyscf.mcscf import mc1step
from scipy.linalg import solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scf_reference import BASES, WATER, pyscf_basis  # noqa: E402

AUX_FILE = "../aux_basis/cc-pVDZ-JKFIT.json"
WATER_SKEW = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
FORMALDEHYDE = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 2.273)),
    ("H", (0.0, 1.770, -1.095)),
    ("H", (0.0, -1.770, -1.095)),
]
# cpp-final:tools/emit/casscf_nac_reference.py's skew formaldehyde (C1, so
# nothing vanishes or is degenerate by symmetry), the dynamic weights' case.
FORMALDEHYDE_SKEW = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.12, -0.08, 2.29)),
    ("H", (0.45, 1.74, -1.13)),
    ("H", (-0.31, -1.81, -1.02)),
]
# The acceptance bar: cpp-final:test/gtest/mcscf_gradient_gpu.cpp's.
BAR = 1e-8
BETA = 10.0
STEP = 5e-3


def molecule(atoms):
    symbols = {s for s, _ in atoms}
    mol = gto.M(
        atom=[[s, c] for s, c in atoms],
        unit="Bohr",
        basis=pyscf_basis(BASES["cc-pvdz"], symbols),
        cart=False,
        verbose=0,
    )
    auxmol = df.addons.make_auxmol(mol, pyscf_basis(AUX_FILE, symbols))
    return mol, auxmol


def df_rhf(mol, auxmol, dm0=None):
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.kernel(dm0)
    assert mf.converged
    return mf


def tighten(mc):
    """cpp-final:tools/emit/casscf_reference.py's tolerances, the orbital
    gradient's a hundred times tighter: at PySCF's defaults mc1step stalls
    on its CI's residual."""
    mc.conv_tol = 1e-13
    mc.conv_tol_grad = 1e-9
    mc.max_cycle_macro = 30
    mc.fcisolver.conv_tol = 1e-14
    mc.fcisolver.conv_tol_residual = 1e-10
    mc.ah_start_tol = 1e-10
    mc.ah_conv_tol = 1e-14
    return mc


def converge(mc, mo=None, ci=None):
    """mc1step from (mo, ci), then Newton steps over the orbital Hessian at
    fixed CI, the CI re-solved each step, to |g| < 1e-10 (gen_g_hop's): at
    any tolerance mc1step stalls near |g| 1e-8 on this tree's cases, and
    cpp-final's generator polished the same way."""
    mc.kernel(mo, ci)
    mo, ci = mc.mo_coeff, mc.ci
    for _ in range(10):
        eris = mc.ao2mo(mo)
        e_tot, _, ci = mc.casci(mo, ci, eris)[:3]
        dm1, dm2 = mc.fcisolver.make_rdm12(ci, mc.ncas, mc.nelecas)
        g, _, hop, _ = mc.gen_g_hop(mo, 1, dm1, dm2, eris)
        norm = np.linalg.norm(g)
        if norm < 1e-10:
            break
        h = np.array([hop(e) for e in np.eye(g.size)]).T
        x = -np.linalg.solve(0.5 * (h + h.T), g)
        mo = mo @ mc1step.expmat(mc.unpack_uniq_var(x))
    assert norm < 1e-10, f"|g| {norm}"
    mc.mo_coeff, mc.ci, mc.e_tot = mo, ci, e_tot
    return norm


# ---------------------------------------------------------------- integrals


class Ints:
    """The fit, as the page writes it: M = L L^T, B = L^-1 (P|mn)."""

    def __init__(self, mol, auxmol):
        self.mol, self.aux = mol, auxmol
        raw = df.incore.aux_e2(mol, auxmol, "int3c2e", aosym="s1")  # m n P
        m = auxmol.intor("int2c2e")
        self.l = np.linalg.cholesky(m)
        nao = mol.nao
        self.b = solve_triangular(self.l, raw.reshape(nao * nao, -1).T, lower=True)
        self.b = self.b.reshape(-1, nao, nao)
        self.h = scf.hf.get_hcore(mol)

    def fit(self, a):
        """L^-T a over the leading (aux) index."""
        shape = a.shape
        out = solve_triangular(self.l.T, a.reshape(shape[0], -1), lower=False)
        return out.reshape(shape)

    def jk(self, x):
        """G[X] = J[X] - 1/2 K[X] for an AO matrix X (complex allowed)."""
        b = self.b
        j = np.einsum("Pmn,P->mn", b, np.einsum("Pls,ls->P", b, x))
        k = np.einsum("Pml,ls,Psn->mn", b, x, b, optimize=True)
        return j - 0.5 * k

    def vec(self, x):
        """d_X = L^-T B vec X, the fitted Coulomb vector of X."""
        return self.fit(np.einsum("Pmn,mn->P", self.b, x))


class Derivs:
    """PySCF's derivative integrals, contracted as the host and the pass do."""

    def __init__(self, mol, auxmol):
        self.mol, self.aux = mol, auxmol
        self.ip1 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip1", aosym="s1", comp=3)
        self.ip2 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip2", aosym="s1", comp=3)
        self.m1 = auxmol.intor("int2c2e_ip1")
        self.s1 = -mol.intor("int1e_ipovlp")
        mf_grad = rhf_grad.Gradients(scf.RHF(mol))
        self.hcore = rhf_grad.hcore_generator(mf_grad, mol)
        self.ao = mol.aoslice_by_atom()
        self.aux_slices = auxmol.aoslice_by_atom()
        self.nuc = rhf_grad.grad_nuc(mol)

    def three_center(self, gamma):
        """sum Gamma_P,mn d(mn|P)/dR, Gamma n_aux x nao x nao."""
        out = np.zeros((self.mol.natm, 3))
        sym = gamma + gamma.transpose(0, 2, 1)
        for a in range(self.mol.natm):
            p0, p1 = self.ao[a][2:]
            out[a] -= np.einsum("xmnP,Pmn->x", self.ip1[:, p0:p1], sym[:, p0:p1])
            q0, q1 = self.aux_slices[a][2:]
            out[a] -= np.einsum("xmnP,Pmn->x", self.ip2[..., q0:q1], gamma[q0:q1])
        return out

    def metric(self, w):
        """sum W_PQ d(P|Q)/dR."""
        out = np.zeros((self.mol.natm, 3))
        for a in range(self.mol.natm):
            q0, q1 = self.aux_slices[a][2:]
            out[a] -= 2.0 * np.einsum("xPQ,PQ->x", self.m1[:, q0:q1], w[q0:q1])
        return out

    def one_electron(self, d, w, omega):
        """sum D dh - sum W dS + omega dV_nn."""
        out = np.zeros((self.mol.natm, 3))
        for a in range(self.mol.natm):
            p0, p1 = self.ao[a][2:]
            out[a] += np.einsum("xmn,mn->x", self.hcore(a), d)
            out[a] -= 2.0 * np.einsum("xmn,mn->x", self.s1[:, p0:p1], w[p0:p1])
        return out + omega * self.nuc


# ---------------------------------------------------------------- the page


def fock(ints, c, ncore, ncas, gamma, gamma2, omega=1.0):
    """The generalized Fock of docs/casscf.md, "The energy at fixed
    orbitals", of the functional omega E_cc + E_act(gamma, Gamma)."""
    nocc = ncore + ncas
    cc, ca = c[:, :ncore], c[:, ncore:nocc]
    dc, da = 2.0 * cc @ cc.T, ca @ gamma @ ca.T
    fi = c.T @ (ints.h + ints.jk(dc)) @ c
    fa = c.T @ ints.jk(da) @ c
    bmo = np.einsum("mp,Pmn,nq->Ppq", c, ints.b, c, optimize=True)
    q = np.einsum(
        "Ppu,Pvw,tuvw->pt",
        bmo[:, :, ncore:nocc],
        bmo[:, ncore:nocc, ncore:nocc],
        gamma2,
        optimize=True,
    )
    f = np.zeros_like(fi)
    f[:, :ncore] = 2.0 * (omega * fi + fa)[:, :ncore]
    f[:, ncore:nocc] = fi[:, ncore:nocc] @ gamma + q
    return f, fi, fa, bmo


def fock_response(ints, c, kappa, ncore, ncas, gamma, gamma2):
    """The page's F_L: W's response is C sym(F_L) C^T."""
    nocc = ncore + ncas
    f, fi, fa, bmo = fock(ints, c, ncore, ncas, gamma, gamma2)
    ct = c @ kappa
    cc, ca, tc, ta = c[:, :ncore], c[:, ncore:nocc], ct[:, :ncore], ct[:, ncore:nocc]
    dcl = 2.0 * (tc @ cc.T + cc @ tc.T)
    dal = ta @ gamma @ ca.T + ca @ gamma @ ta.T
    vcl, val = c.T @ ints.jk(dcl) @ c, c.T @ ints.jk(dal) @ c
    act = slice(ncore, nocc)
    ka = kappa[:, act]  # kappa_xu, x any, u active
    ppaa = np.einsum("Ppq,Puv->pquv", bmo, bmo[:, act, act])
    papa = np.einsum("Ppu,Pqv->pquv", bmo[:, :, act], bmo[:, :, act])
    # R_pt = sum_uvw [sum_x k_xu (px|vw) + k_xv (pu|xw) + k_xw (pu|vx)] G_tuvw
    r = np.einsum("xu,pxvw,tuvw->pt", ka, ppaa, gamma2, optimize=True)
    r += np.einsum("xv,pxuw,tuvw->pt", ka, papa, gamma2, optimize=True)
    r += np.einsum("xw,pxuv,tuvw->pt", ka, papa, gamma2, optimize=True)
    fl = f @ kappa.T
    fl[:, :ncore] += 2.0 * ((fi + fa) @ kappa + vcl + val)[:, :ncore]
    fl[:, act] += (fi @ kappa + vcl)[:, act] @ gamma + r
    return fl, dcl, dal


def store_slab(t, ncore, gamma, gamma2, omega):
    """S0 over the occupied pairs, scale -1 (the HF gradient's): core rows
    S0_P,iq = sum_p T_P,ip G_pq, G = diag(omega 1_core, gamma); active rows
    S0_P,tu = -1/2 sum_vw Gamma_tuvw T_P,vw; active-by-core zero."""
    nocc = t.shape[1]
    g = np.zeros((nocc, nocc))
    g[:ncore, :ncore] = omega * np.eye(ncore)
    g[ncore:, ncore:] = gamma
    s = np.zeros_like(t)
    s[:, :ncore, :] = t[:, :ncore, :] @ g
    s[:, ncore:, ncore:] = -0.5 * np.einsum(
        "tuvw,Pvw->Ptu", gamma2, t[:, ncore:, ncore:]
    )
    return s


def gradient(ints, der, c, ncore, ncas, lag, sa=None, kappa=None):
    """The page's gradient of the functional `lag` = (gamma, Gamma, omega),
    plus, with `sa` = (gamma_SA, Gamma_SA) and kappa, the orbital response
    along kappa at the state average. Returns (gradient, energy check)."""
    gamma, gamma2, omega = lag
    nocc = ncore + ncas
    cc, ca = c[:, :ncore], c[:, ncore:nocc]
    dc, da = 2.0 * cc @ cc.T, ca @ gamma @ ca.T
    f = fock(ints, c, ncore, ncas, gamma, gamma2, omega)[0]
    d1 = omega * dc + da
    w1 = c @ (0.5 * (f + f.T)) @ c.T
    tw = np.einsum("xm,Pmn,np->Pxp", c[:, :nocc].T, ints.b, c, optimize=True)  # T^w
    t = tw[:, :, :nocc]
    nmo = c.shape[1]
    s0 = np.zeros((t.shape[0], nocc, nmo))
    s0[:, :, :nocc] = store_slab(t, ncore, gamma, gamma2, omega)
    d_c, d_a = ints.vec(dc), ints.vec(da)
    pairs = [(omega * d_c + d_a, dc), (d_c, da)]
    if sa is not None:
        gsa, g2sa = sa
        fl, dcl, dal = fock_response(ints, c, kappa, ncore, ncas, gsa, g2sa)
        d1 = d1 + dcl + dal
        w1 = w1 + c @ (0.5 * (fl + fl.T)) @ c.T
        # T_L,xy = sum_p (k_px T^w_yp + k_py T^w_xp), the occupied block
        ko = kappa[:, :nocc]
        tl = np.einsum("px,Pyp->Pxy", ko, tw) + np.einsum("py,Pxp->Pxy", ko, tw)
        ssa = store_slab(t, ncore, gsa, g2sa, 1.0)
        s0[:, :, :nocc] += store_slab(tl, ncore, gsa, g2sa, 1.0)
        # kappa folded: S0^w_P,xp += sum_y (S_P,xy + S_P,yx) k_py
        s0 += np.einsum("Pxy,py->Pxp", ssa + ssa.transpose(0, 2, 1), ko)
        dasa = ca @ gsa @ ca.T
        d_cl, d_al, d_asa = ints.vec(dcl), ints.vec(dal), ints.vec(dasa)
        # (D_c | D_cL + D_aL) + (D_a^SA | D_cL), merged by density
        pairs = [
            (omega * d_c + d_a + d_cl + d_al, dc),
            (d_c, da + dal),
            (d_c + d_asa, dcl),
            (d_cl, dasa),
        ]
    # gradient_stores: the store fitted in place, scale s = -1, partner T^w.
    s = ints.fit(s0)
    tf = ints.fit(tw)
    gam = -2.0 * np.einsum("Pxp,mx,np->Pmn", s, c[:, :nocc], c, optimize=True)
    w = np.einsum("Pxp,Qxp->PQ", s, tf)
    w = 0.5 * (w + w.T)
    for v, x in pairs:
        e = ints.vec(x)
        gam += np.einsum("P,mn->Pmn", v, x)
        w -= 0.25 * (np.outer(v, e) + np.outer(e, v))
    g = der.one_electron(d1, w1, omega) + der.three_center(gam) + der.metric(w)
    # The functional's own energy from the same pieces, kappa off.
    energy = None
    if sa is None:
        # The store and pairs' own energy, s <T, S0> + 1/2 sum (v_i | X_i)
        # + the one-electron part, against the functional's.
        two = -np.einsum("Pxp,Pxp->", s0, tw) + 0.5 * sum(
            v @ (ints.l @ np.einsum("Pmn,mn->P", ints.b, x)) for v, x in pairs
        )
        energy = (
            omega * ints.mol.energy_nuc() + np.sum(ints.h * d1) + two,
            _energy(ints, c, ncore, ncas, gamma, gamma2, omega),
        )
    return g, energy


def _energy(ints, c, ncore, ncas, gamma, gamma2, omega):
    nocc = ncore + ncas
    cc, ca = c[:, :ncore], c[:, ncore:nocc]
    dc, da = 2.0 * cc @ cc.T, ca @ gamma @ ca.T
    bmo = np.einsum("mp,Pmn,nq->Ppq", ca, ints.b, ca)
    return (
        omega * (ints.mol.energy_nuc() + np.sum((ints.h + 0.5 * ints.jk(dc)) * dc))
        + np.sum((ints.h + ints.jk(dc)) * da)
        + 0.5 * np.einsum("Ptu,Pvw,tuvw->", bmo, bmo, gamma2)
    )


def complex_step_check(ints, c, kappa, ncore, ncas, gamma, gamma2):
    """|C sym(F_L) C^T - d/de [C' sym(F(C')) C'^T]|, the second by a complex
    step along C' = C (1 + i e kappa)."""
    eps = 1e-20
    cz = c + 1j * eps * (c @ kappa)
    fz = fock(ints, cz, ncore, ncas, gamma, gamma2)[0]
    wz = cz @ (0.5 * (fz + fz.T)) @ cz.T
    fl = fock_response(ints, c, kappa, ncore, ncas, gamma, gamma2)[0]
    wl = c @ (0.5 * (fl + fl.T)) @ c.T
    return np.abs(wz.imag / eps - wl).max(), np.abs(wl).max()


# ---------------------------------------------------------------- the cases


def report(what, mine, ref, bar=BAR):
    off = np.abs(mine - ref).max()
    flag = "ok" if off <= bar else "FAIL"
    print(
        f"  {what}: max |g| {np.abs(ref).max():.3e}, off {off:.2e} "
        f"(bar {bar:.0e}) {flag}"
    )
    return off <= bar


def state_specific(name, atoms, active):
    mol, aux = molecule(atoms)
    mf = df_rhf(mol, aux)
    mc = tighten(mcscf.CASSCF(mf, 4, 4))
    norm = converge(mc, mc.sort_mo([a + 1 for a in active]))
    ints, der = Ints(mol, mf.with_df.auxmol), Derivs(mol, mf.with_df.auxmol)
    gamma, gamma2 = fci.direct_spin1.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    mine, e = gradient(ints, der, mc.mo_coeff, mc.ncore, mc.ncas, (gamma, gamma2, 1.0))
    ref = mc.nuc_grad_method().kernel()
    print(
        f"{name} CAS(4,4): E {mc.e_tot:.10f}, |g| {norm:.1e}; "
        f"the store and pairs' energy off "
        f"{abs(e[0] - mc.e_tot):.1e}, the functional's {abs(e[1] - mc.e_tot):.1e}"
    )
    ok = report("state-specific gradient vs df.grad.casscf", mine, ref)
    print(f"  sum over atoms {np.abs(mine.sum(0)).max():.1e}")
    return ok


def sa_solve(mol, mf, weights, mo=None, ci=None):
    mc = tighten(mcscf.CASSCF(mf, 3, 4).state_average_(list(weights)))
    if mo is not None:
        # Another geometry's orbitals: Lowdin-orthonormal in this one's
        # overlap, since exp(kappa) keeps whatever C^T S C it starts from.
        e, v = np.linalg.eigh(mo.T @ mol.intor("int1e_ovlp") @ mo)
        mo = mo @ (v * e**-0.5) @ v.T
    mc.norm = converge(mc, mo, ci)
    return mc


def lagrangian(ints, der, mc, weights, v, z_o, z_c):
    """The mix v's Lagrangian at multipliers (z_o, z_c), z_c unweighted in
    PySCF's gen_g_hop coordinates."""
    ncas, nel = mc.ncas, mc.nelecas
    rdms = [fci.direct_spin1.make_rdm12(c, ncas, nel) for c in mc.ci]
    gsa = sum(w * r[0] for w, r in zip(weights, rdms, strict=True))
    g2sa = sum(w * r[1] for w, r in zip(weights, rdms, strict=True))
    gv = sum(x * r[0] for x, r in zip(v, rdms, strict=True))
    g2v = sum(x * r[1] for x, r in zip(v, rdms, strict=True))
    for w, c, z in zip(weights, mc.ci, z_c, strict=True):
        a1, a2 = fci.direct_spin1.trans_rdm12(z, c, ncas, nel)
        b1, b2 = fci.direct_spin1.trans_rdm12(c, z, ncas, nel)
        gv, g2v = gv + w * (a1 + b1), g2v + w * (a2 + b2)
    kappa = mc.unpack_uniq_var(z_o)
    return gradient(
        ints,
        der,
        mc.mo_coeff,
        mc.ncore,
        ncas,
        (gv, g2v, float(sum(v))),
        sa=(gsa, g2sa),
        kappa=kappa,
    )[0]


def multipliers(mc, state):
    """PySCF's SA gradient of `state` and its multipliers; unequal weights
    pass PySCF's refusal by constructing at equal ones (two roots: no
    rotation among the roots is carried, which the C++ tree measured as
    5e-13 at two roots)."""
    from pyscf.df.grad import sacasscf as dfsa

    w = list(mc.weights)
    mc.weights = [1.0 / len(w)] * len(w)
    g = dfsa.Gradients(mc)
    mc.weights = w
    g.weights = np.asarray(w)
    g.verbose = 0
    g.conv_rtol = 1e-12
    g.conv_atol = 1e-14
    de = g.kernel(state=state)
    z_o, z_c = g.Lvec[: g.ngorb], g.unpack_uniq_var(g.Lvec)[1]
    g_orb = g.get_wfn_response(state=state)[: g.ngorb]
    return de, z_o, z_c, g_orb


def state_averaged():
    mol, aux = molecule(FORMALDEHYDE)
    mf = df_rhf(mol, aux)
    mc = sa_solve(mol, mf, [0.5, 0.5])
    ints, der = Ints(mol, mf.with_df.auxmol), Derivs(mol, mf.with_df.auxmol)
    print(f"H2CO SA-2 CAS(4,3) [0.5, 0.5]: E {mc.e_states}, |g| {mc.norm:.1e}")
    ok = True
    for state in (0, 1):
        ref, z_o, z_c, _ = multipliers(mc, state)
        v = np.eye(2)[state]
        mine = lagrangian(ints, der, mc, mc.weights, v, z_o, z_c)
        ok &= report(f"root {state} vs df.grad.sacasscf", mine, ref)
        if state == 0:
            rdms = [fci.direct_spin1.make_rdm12(c, 3, mc.nelecas) for c in mc.ci]
            gsa = 0.5 * (rdms[0][0] + rdms[1][0])
            g2sa = 0.5 * (rdms[0][1] + rdms[1][1])
            off, scale = complex_step_check(
                ints, mc.mo_coeff, mc.unpack_uniq_var(z_o), mc.ncore, 3, gsa, g2sa
            )
            print(
                f"  F_L closed form vs complex step: max |W_L| {scale:.3e}, "
                f"off {off:.1e}"
            )
            ok &= off <= 1e-12 * max(scale, 1.0)
    return ok


def weights_of(e, beta=BETA):
    x = 1.0 / np.cosh(beta * (np.asarray(e) - e[0])) ** 2
    return x / x.sum()


def weights_jacobian(e, beta=BETA):
    """W'_rs = d w_r / d E_s of the sech^2 weights, analytic."""
    e = np.asarray(e)
    x = 1.0 / np.cosh(beta * (e - e[0])) ** 2
    dx = -2.0 * beta * x * np.tanh(beta * (e - e[0]))  # d x_r / d (E_r - E_0)
    n = len(e)
    jx = np.zeros((n, n))  # d x_r / d E_s
    for r in range(n):
        jx[r, r] += dx[r]
        jx[r, 0] -= dx[r]
    s = x.sum()
    return jx / s - np.outer(x, jx.sum(0)) / s**2


def dw_loop(mol, mf, mo=None, ci=None, w=None):
    w = weights_of([0.0, 0.1]) if w is None else w
    for _ in range(200):
        mc = sa_solve(mol, mf, w, mo, ci)
        new = weights_of(mc.e_states)
        if np.abs(new - w).max() < 1e-10:
            return sa_solve(mol, mf, new, mc.mo_coeff, mc.ci)
        w, mo, ci = new, mc.mo_coeff, mc.ci
    raise RuntimeError("the weights did not settle")


def dynamic_weights():
    mol0, aux0 = molecule(FORMALDEHYDE_SKEW)
    mf0 = df_rhf(mol0, aux0)
    t0 = time.time()
    mc = dw_loop(mol0, mf0)
    print(
        f"skew H2CO SA-2 CAS(4,3), beta {BETA}: weights {np.round(mc.weights, 10)}, "
        f"one loop {time.time() - t0:.1f} s"
    )
    w = np.asarray(mc.weights)
    ints, der = Ints(mol0, mf0.with_df.auxmol), Derivs(mol0, mf0.with_df.auxmol)
    zs, gs = [], []
    for state in (0, 1):
        _, z_o, z_c, g_orb = multipliers(mc, state)
        zs.append((z_o, z_c))
        gs.append(g_orb)  # newton_casscf's gen_g_hop: dE_r/dx, the tree's g
    # Y_r = H~^-1 g_r = -z_o,r; M_rs = g_r . Y_s
    m = np.array([[-gs[r] @ zs[s][0] for s in (0, 1)] for r in (0, 1)])
    wp = weights_jacobian(mc.e_states)
    a = np.linalg.solve(np.eye(2) + m @ wp.T, -m[:, 0])
    u = wp.T @ a
    v = np.array([1.0, 0.0]) + u
    print(f"  W' row sums {np.abs(wp.sum(1)).max():.1e}, u {u}, sum {u.sum():.1e}")
    z_o = sum(x * z[0] for x, z in zip(v, zs, strict=True))
    z_c = [sum(x * z[1][r] for x, z in zip(v, zs, strict=True)) for r in (0, 1)]
    g_dw = lagrangian(ints, der, mc, w, v, z_o, z_c)
    g_fw = lagrangian(ints, der, mc, w, np.array([1.0, 0.0]), *zs[0])
    rng = np.random.default_rng(3077)
    d = rng.standard_normal(g_dw.shape)
    d /= np.linalg.norm(d)
    coords = mol0.atom_coords()
    e, ef = {}, {}
    for k in (-2, -1, 1, 2):
        mol = mol0.set_geom_(coords + k * STEP * d, unit="Bohr", inplace=False)
        mol.build()
        mol_aux = df.addons.make_auxmol(mol, aux0._basis)
        mf = df_rhf(mol, mol_aux, mf0.make_rdm1())
        e[k] = dw_loop(mol, mf, mc.mo_coeff, mc.ci, w).e_states[0]
        ef[k] = sa_solve(mol, mf, w, mc.mo_coeff, mc.ci).e_states[0]

    def difference(e):
        five = (e[-2] - 8 * e[-1] + 8 * e[1] - e[2]) / (12 * STEP)
        return five, abs(five - (e[1] - e[-1]) / (2 * STEP))

    ok = True
    for what, g, energies in (
        ("fixed weights w*", g_fw, ef),
        ("dynamic weights", g_dw, e),
    ):
        ana, (five, est) = np.sum(g * d), difference(energies)
        good = abs(ana - five) <= 2 * est
        ok &= good
        print(
            f"  {what}, d.grad E_0: page {ana:.10f}, five-point {five:.10f}, off "
            f"{abs(ana - five):.2e}, error estimate {est:.2e}, bar 2x {2 * est:.2e} "
            + ("ok" if good else "FAIL")
        )
    five = difference(e)[0]
    print(
        "  the dynamic loop against the page at u = 0: off "
        f"{abs(np.sum(g_fw * d) - five):.2e}"
    )
    return ok


def main():
    lib.num_threads(lib.num_threads())
    ok = state_specific("H2O", WATER, [2, 3, 5, 6])
    ok &= state_specific("skew H2O", WATER_SKEW, [2, 3, 5, 6])
    ok &= state_averaged()
    ok &= dynamic_weights()
    print("all within their bars" if ok else "A CHECK MISSED ITS BAR")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
