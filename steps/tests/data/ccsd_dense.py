"""The dense check of `docs/ccsd.md`: every equation of that page evaluated
literally in NumPy over the fitted integrals of PySCF's DF-RHF, and held to
PySCF's own RCCSD handed the same fitted integrals. It writes
`ccsd_terms.json`.

The page's quantities, in its notation ("The equations"):

- B in the SCF's orbitals, `B_Q,pq = (Cᵀ B_Q C)_pq`, B PySCF's `cderi`
  of the SCF's own fit: the MO store's three blocks unpacked;
- the dressing `𝒯(X) = (1 − t) X (1 + t)` of B's four blocks by `t1`, and
  the dressed Fock matrix `F̃ = 𝒯(ε − G) + G̃`;
- the `t1` and `t2` residuals term by term, A1 to D1 and A2 to E2, each as
  the contraction the phases perform; the Jacobi update; the energy;
- the start, the MP2 amplitudes, and its energy.

`fitted`, `dress`, `dressed_fock`, `residuals`, `energy` and `solve` are
imported by the gradient's script (`ccsd_gradient_dense.py`, #3171): each
takes arrays, never a case.

The case: the skew water of `experimental/ccsd/water_skew.xyz`, copied here
(Angstrom), in cc-pVDZ over cc-pVDZ-JKFIT from this tree's basis documents
(`tools/emit/scf_reference.py`'s `pyscf_basis`), with every electron and
with its core frozen. The SCF is converged to `conv_tol` 1e-12 Eh and
`conv_tol_grad` 1e-10, `mp2_reference.py`'s.

Checked, one run a case, before anything is written (the page's "What the
equations were checked against"):

- the residuals at PySCF's converged `t1`, `t2` (`cc.rccsd.RCCSD` over the
  same fitted integrals, `conv_tol` 1e-11 and `conv_tol_normt` 1e-10):
  each update `Ω / D` under 1e-9 in its largest element;
- this script's own converged correlation energy against PySCF's within
  1e-9 Eh, the two stopping points';
- the start's energy against PySCF's `DFMP2` over the same fit within
  1e-12 Eh, the pair sum's rounding.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        steps/tests/data/ccsd_dense.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools" / "emit"))

import numpy as np  # noqa: E402
import pyscf  # noqa: E402
from pyscf import gto, lib, scf  # noqa: E402
from pyscf.cc import rccsd  # noqa: E402
from pyscf.mp import dfmp2  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

OUT = HERE / "ccsd_terms.json"

# experimental/ccsd/water_skew.xyz: no symmetry, Angstrom.
SKEW_WATER = [
    ("O", (0.000000, 0.000000, 0.117300)),
    ("H", (0.030000, 0.757200, -0.469200)),
    ("H", (-0.050000, -0.700000, -0.520000)),
]
ORBITAL = "cc-pVDZ.json"
AUX = "../aux_basis/cc-pVDZ-JKFIT.json"
CASES = [
    {"name": "h2o_ccpvdz", "frozen": 0},
    {"name": "h2o_ccpvdz_fc", "frozen": 1},
]
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
# PySCF's RCCSD stopping point: the energy's change and the amplitudes'
# update norm.
PYSCF_CONV_TOL = 1e-11
PYSCF_CONV_TOL_NORMT = 1e-10
# This script's own stopping point, the same.
ENERGY_TOLERANCE = 1e-11
AMPLITUDE_TOLERANCE = 1e-10
DIIS_SPACE = 8
MAX_ITERATIONS = 200
# The bars (the page's "The bars").
RESIDUAL_BAR = 1e-9  # the largest element of Ω / D at PySCF's amplitudes
CCSD_BAR = 1e-9  # Eh, the two stopping points'
MP2_BAR = 1e-12  # Eh, o² v² ε |E_corr|, about 4e-13 on water


# ---------------------------------------------------------------------------
# The SCF and its fitted integrals


def converge(atoms: list = SKEW_WATER):
    """The DF-RHF over this tree's cc-pVDZ and cc-pVDZ-JKFIT documents."""
    symbols = {symbol for symbol, _ in atoms}
    mol = gto.M(
        atom=atoms,
        unit="Angstrom",
        basis=pyscf_basis(ORBITAL, symbols),
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis=pyscf_basis(AUX, symbols))
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged, "the DF-RHF did not converge"
    return mf


def fitted(mf) -> tuple[np.ndarray, np.ndarray, int]:
    """B in the SCF's orbitals, `n_aux × n_mo × n_mo`, its orbital energies
    and its occupied count (frozen and active together)."""
    cderi = mf.with_df._cderi  # n_aux × the AO pairs' lower triangle
    n_ao = mf.mol.nao
    b_ao = lib.unpack_tril(np.asarray(cderi))
    assert b_ao.shape == (cderi.shape[0], n_ao, n_ao)
    c = mf.mo_coeff
    b = np.einsum("mp,Qmn,nq->Qpq", c, b_ao, c, optimize=True)
    return b, mf.mo_energy, int(np.count_nonzero(mf.mo_occ > 0))


# ---------------------------------------------------------------------------
# The page's equations


def blocks(b: np.ndarray, n_occ: int) -> dict:
    """B's four blocks over every occupied orbital, frozen and active, and
    the virtuals: `oo` `n_aux × n_occ × n_occ`, `ov`, `vo`, `vv`."""
    o, v = slice(0, n_occ), slice(n_occ, None)
    return {"oo": b[:, o, o], "ov": b[:, o, v], "vo": b[:, v, o], "vv": b[:, v, v]}


def padded(t1: np.ndarray, n_frz: int) -> np.ndarray:
    """`t1` over every occupied orbital, zero on the frozen ones."""
    return np.vstack([np.zeros((n_frz, t1.shape[1])), t1])


def dress(bl: dict, t1: np.ndarray, n_frz: int) -> dict:
    """The page's dressing, block by block, over every occupied orbital:

    B̃_kj = B_kj + Σ_b B_kb t_jb
    B̃_kb = B_kb
    B̃_aj = B_aj − Σ_k t_ka B_kj + Σ_b B_ab t_jb − Σ_kb t_ka B_kb t_jb
    B̃_ab = B_ab − Σ_k t_ka B_kb
    """
    t = padded(t1, n_frz)
    oo = bl["oo"] + np.einsum("Qkb,jb->Qkj", bl["ov"], t)
    vv = bl["vv"] - np.einsum("ka,Qkb->Qab", t, bl["ov"])
    vo = (
        bl["vo"]
        - np.einsum("ka,Qkj->Qaj", t, bl["oo"])
        + np.einsum("Qab,jb->Qaj", bl["vv"], t)
        - np.einsum("ka,Qkb,jb->Qaj", t, bl["ov"], t, optimize=True)
    )
    return {"oo": oo, "ov": bl["ov"], "vo": vo, "vv": vv}


def full(bl: dict) -> np.ndarray:
    """The four blocks as one `n_aux × n_mo × n_mo`."""
    top = np.concatenate([bl["oo"], bl["ov"]], axis=2)
    bottom = np.concatenate([bl["vo"], bl["vv"]], axis=2)
    return np.concatenate([top, bottom], axis=1)


def coulomb_exchange(b: np.ndarray, n_occ: int) -> np.ndarray:
    """`G_pq = Σ_Q [2 B_Q,pq J_Q − Σ_k B_Q,pk B_Q,kq]`, J_Q = Σ_k B_Q,kk,
    k over every occupied orbital."""
    j = np.einsum("Qkk->Q", b[:, :n_occ, :n_occ])
    return 2 * np.einsum("Qpq,Q->pq", b, j) - np.einsum(
        "Qpk,Qkq->pq", b[:, :, :n_occ], b[:, :n_occ, :]
    )


def dressed_fock(b: np.ndarray, bt: np.ndarray, eps, t1, n_occ: int, n_frz: int):
    """`F̃ = 𝒯(ε − G) + G̃`, `n_mo × n_mo`: the SCF's core Hamiltonian in
    its orbitals, `h = ε − G` (the fitted Fock matrix is `h + G`), dressed,
    beside the two-electron part over the dressed B."""
    n_mo = eps.size
    t = np.zeros((n_mo, n_mo))
    t[n_occ:, n_frz:n_occ] = t1.T
    one = np.eye(n_mo)
    h = np.diag(eps) - coulomb_exchange(b, n_occ)
    return (one - t) @ h @ (one + t) + coulomb_exchange(bt, n_occ)


def active(bt: dict, n_frz: int) -> dict:
    """The dressed blocks over the active occupied orbitals alone."""
    a = slice(n_frz, None)
    return {
        "oo": bt["oo"][:, a, a],
        "ov": bt["ov"][:, a, :],
        "vo": bt["vo"][:, :, a],
        "vv": bt["vv"],
    }


def swap(t2: np.ndarray) -> np.ndarray:
    """t_ij^ba, the virtual pair exchanged."""
    return t2.transpose(0, 1, 3, 2)


def symmetrize(x: np.ndarray) -> np.ndarray:
    """P: X_ij^ab + X_ji^ba."""
    return x + x.transpose(1, 0, 3, 2)


def residuals(bt: dict, f: np.ndarray, t1, t2, n_occ: int, n_frz: int):
    """The page's residuals Ω1 (`n_act × n_vir`) and Ω2
    (`n_act × n_act × n_vir × n_vir`) over the active dressed blocks `bt`
    and the dressed Fock matrix `f`, each term as its contraction, and
    `Ω2 = ladder + P Ŝ`; and the terms by name, before P."""
    oo, ov, vo, vv = bt["oo"], bt["ov"], bt["vo"], bt["vv"]
    a = slice(n_frz, n_occ)
    v = slice(n_occ, None)
    f_oo, f_ov, f_vo, f_vv = f[a, a], f[a, v], f[v, a], f[v, v]
    u = 2 * t2 - swap(t2)
    # (kc|ld) and L_kcld: the undressed occupied-virtual block, held.
    k = np.einsum("Qkc,Qld->kcld", ov, ov)
    ell = 2 * k - k.transpose(0, 3, 2, 1)
    terms = {}

    # Singles.
    z = np.einsum("kicd,Qkc->Qid", u, ov)
    terms["A1"] = np.einsum("Qad,Qid->ia", vv, z)
    g_kilc = np.einsum("Qki,Qlc->kilc", oo, ov)
    terms["B1"] = -np.einsum("klac,kilc->ia", u, g_kilc)
    terms["C1"] = np.einsum("ikac,kc->ia", u, f_ov)
    terms["D1"] = f_vo.T.copy()

    # Doubles: A2, the bare integrals and the particle-particle ladder.
    g_aibj = np.einsum("Qai,Qbj->ijab", vo, vo)
    ladder = np.einsum("ijcd,Qac,Qbd->ijab", t2, vv, vv, optimize=True)
    terms["A2"] = g_aibj + ladder
    terms["A2 ladder"] = ladder
    # B2, the hole-hole ladder.
    w = np.einsum("Qki,Qlj->klij", oo, oo) + np.einsum("ijcd,kcld->klij", t2, k)
    terms["B2"] = np.einsum("klab,klij->ijab", t2, w)
    # C2, its second term the mirror P makes the same sum, X's column i.
    ki_ac = np.einsum("Qki,Qac->kiac", oo, vv)
    x = ki_ac - 0.5 * np.einsum("liad,kdlc->kiac", t2, k)
    terms["C2"] = -0.5 * np.einsum("kjbc,kiac->ijab", t2, x) - np.einsum(
        "kjac,kibc->ijab", t2, x
    )
    # D2.
    ai_kc = np.einsum("Qai,Qkc->aikc", vo, ov)
    y = 2 * ai_kc - ki_ac.transpose(2, 1, 0, 3)
    y = y + 0.5 * np.einsum("ilad,ldkc->aikc", u, ell)
    terms["D2"] = 0.5 * np.einsum("jkbc,aikc->ijab", u, y)
    # E2, over F′ = F̃ ∓ Φ.
    phi_vv = np.einsum("klbd,ldkc->bc", u, k)
    phi_oo = np.einsum("ljcd,kdlc->kj", u, k)
    terms["E2"] = np.einsum("ijac,bc->ijab", t2, f_vv - phi_vv) - np.einsum(
        "ikab,kj->ijab", t2, f_oo + phi_oo
    )

    r1 = terms["A1"] + terms["B1"] + terms["C1"] + terms["D1"]
    s_hat = 0.5 * (g_aibj + terms["B2"]) + terms["C2"] + terms["D2"] + terms["E2"]
    r2 = ladder + symmetrize(s_hat)
    return r1, r2, terms


def denominators(eps, n_occ: int, n_frz: int):
    """`D_i^a = ε_i − ε_a` and `D_ij^ab = ε_i + ε_j − ε_a − ε_b` over the
    active occupied orbitals."""
    e_o, e_v = eps[n_frz:n_occ], eps[n_occ:]
    d1 = e_o[:, None] - e_v[None, :]
    d2 = d1[:, None, :, None] + d1[None, :, None, :]
    return d1, d2


def energy(ov: np.ndarray, t1, t2) -> float:
    """`E_corr = Σ_ijab (2 τ_ij^ab − τ_ij^ba) (ia|jb)`, `τ = t2 + t1 t1`,
    over the active occupied block of B (undressed: `B̃_ia = B_ia`)."""
    tau = t2 + np.einsum("ia,jb->ijab", t1, t1)
    iajb = np.einsum("Qia,Qjb->ijab", ov, ov)
    return float(np.einsum("ijab,ijab->", 2 * tau - swap(tau), iajb))


def start(bl: dict, eps, n_occ: int, n_frz: int):
    """The MP2 amplitudes, `t1 = 0` and `t2 = (ia|jb) / D_ij^ab`."""
    ov = bl["ov"][:, n_frz:, :]
    _, d2 = denominators(eps, n_occ, n_frz)
    t2 = np.einsum("Qia,Qjb->ijab", ov, ov) / d2
    return np.zeros(d2.shape[::2]), t2


def update(b, bl, eps, t1, t2, n_occ, n_frz):
    """One Jacobi step: the residuals at (t1, t2), divided by the
    denominators, added to the amplitudes."""
    bt = dress(bl, t1, n_frz)
    f = dressed_fock(b, full(bt), eps, t1, n_occ, n_frz)
    r1, r2, _ = residuals(active(bt, n_frz), f, t1, t2, n_occ, n_frz)
    d1, d2 = denominators(eps, n_occ, n_frz)
    return r1 / d1, r2 / d2


def solve(b, eps, n_occ: int, n_frz: int, log=None):
    """The CCSD from the MP2 start: Jacobi with DIIS over [t1, t2], the
    error the update, until `|ΔE| < ENERGY_TOLERANCE` and the update's
    norm under `AMPLITUDE_TOLERANCE`. Returns t1, t2, E_mp2, E_ccsd, the
    iterations."""
    bl = blocks(b, n_occ)
    t1, t2 = start(bl, eps, n_occ, n_frz)
    ov = bl["ov"][:, n_frz:, :]
    e_mp2 = energy(ov, t1, t2)
    e_old = e_mp2
    vectors, errors = [], []
    for it in range(1, MAX_ITERATIONS + 1):
        dt1, dt2 = update(b, bl, eps, t1, t2, n_occ, n_frz)
        new = np.concatenate([(t1 + dt1).ravel(), (t2 + dt2).ravel()])
        err = np.concatenate([dt1.ravel(), dt2.ravel()])
        vectors.append(new)
        errors.append(err)
        del vectors[:-DIIS_SPACE], errors[:-DIIS_SPACE]
        m = len(errors)
        a = np.zeros((m + 1, m + 1))
        a[:m, :m] = [[x @ y for y in errors] for x in errors]
        a[m, :m] = a[:m, m] = -1
        rhs = np.zeros(m + 1)
        rhs[m] = -1
        c = np.linalg.solve(a, rhs)[:m]
        vec = sum(ci * vi for ci, vi in zip(c, vectors, strict=True))
        t1 = vec[: t1.size].reshape(t1.shape)
        t2 = vec[t1.size :].reshape(t2.shape)
        e = energy(ov, t1, t2)
        norm = float(np.linalg.norm(err))
        if log:
            change = abs(e - e_old)
            log(f"  {it:3d}  E_corr {e:+.12f}  |ΔE| {change:.1e}  |Δt| {norm:.1e}")
        if abs(e - e_old) < ENERGY_TOLERANCE and norm < AMPLITUDE_TOLERANCE:
            return t1, t2, e_mp2, e, it
        e_old = e
    raise RuntimeError("the dense CCSD did not converge")


# ---------------------------------------------------------------------------
# The references


def pyscf_ccsd(b, eps, n_occ: int, n_frz: int, e_scf: float):
    """PySCF's RCCSD handed the fitted integrals over the active orbitals,
    `(pq|rs) = Σ_Q B_Q,pq B_Q,rs`, and `diag(ε)`: its MP2 and CCSD
    correlation energies and converged t1, t2."""
    act = slice(n_frz, None)
    ba = b[:, act, act]
    eps_a = eps[act]
    o = n_occ - n_frz
    oo, ov, vv = ba[:, :o, :o], ba[:, :o, o:], ba[:, o:, o:]
    eris = rccsd._ChemistsERIs()
    eris.nocc = o
    eris.mo_energy = eps_a
    eris.fock = np.diag(eps_a)
    eris.e_hf = e_scf
    eris.oooo = np.einsum("Qij,Qkl->ijkl", oo, oo)
    eris.ovoo = np.einsum("Qia,Qjk->iajk", ov, oo)
    eris.oovv = np.einsum("Qij,Qab->ijab", oo, vv)
    eris.ovvo = np.einsum("Qia,Qbj->iabj", ov, ov.transpose(0, 2, 1))
    eris.ovov = np.einsum("Qia,Qjb->iajb", ov, ov)
    eris.ovvv = np.einsum("Qia,Qbc->iabc", ov, vv)
    eris.vvvv = np.einsum("Qab,Qcd->abcd", vv, vv)
    # A molecule for the solver's bookkeeping alone: the electron count and
    # the orbitals' number. No integral of it is computed.
    mol = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0)
    mol.nelectron = 2 * o
    mol.spin = 0
    mf = scf.RHF(mol)
    mf.mo_coeff = np.eye(eps_a.size)
    mf.mo_occ = np.array([2.0] * o + [0.0] * (eps_a.size - o))
    mf.mo_energy = eps_a
    eris.mol = mol
    mycc = rccsd.RCCSD(mf)
    mycc.get_e_hf = lambda *a, **k: e_scf
    mycc.conv_tol = PYSCF_CONV_TOL
    mycc.conv_tol_normt = PYSCF_CONV_TOL_NORMT
    mycc.max_cycle = MAX_ITERATIONS
    mycc.verbose = 0
    mycc.kernel(eris=eris)
    assert mycc.converged, "PySCF's RCCSD did not converge"
    return mycc.emp2, mycc.e_corr, mycc.t1, mycc.t2


def run(case: dict, log=print) -> dict:
    t0 = time.perf_counter()
    n_frz = case["frozen"]
    mf = converge()
    b, eps, n_occ = fitted(mf)
    e_scf = float(mf.e_tot)
    pt = dfmp2.DFMP2(mf, frozen=n_frz or None)
    assert pt.with_df is mf.with_df, "the MP2 fits with the SCF's own set"
    pt.kernel()
    log(f"{case['name']}: E_scf {e_scf:.12f}, {n_frz} frozen")

    # The residuals at PySCF's converged amplitudes.
    p_mp2, p_ccsd, p_t1, p_t2 = pyscf_ccsd(b, eps, n_occ, n_frz, e_scf)
    bl = blocks(b, n_occ)
    bt = dress(bl, p_t1, n_frz)
    # The dressing block by block against 𝒯(B) whole.
    n_mo = eps.size
    t = np.zeros((n_mo, n_mo))
    t[n_occ:, n_frz:n_occ] = p_t1.T
    whole = np.einsum("pr,Qrs,sq->Qpq", np.eye(n_mo) - t, b, np.eye(n_mo) + t)
    dressing_gap = float(np.max(np.abs(full(bt) - whole)))
    f = dressed_fock(b, full(bt), eps, p_t1, n_occ, n_frz)
    r1, r2, terms = residuals(active(bt, n_frz), f, p_t1, p_t2, n_occ, n_frz)
    d1, d2 = denominators(eps, n_occ, n_frz)
    at_pyscf = {
        "r1": float(np.max(np.abs(r1))),
        "r2": float(np.max(np.abs(r2))),
        "r1_over_d": float(np.max(np.abs(r1 / d1))),
        "r2_over_d": float(np.max(np.abs(r2 / d2))),
    }
    log(f"  at PySCF's amplitudes: {at_pyscf}, dressing {dressing_gap:.1e}")

    t1, t2, e_mp2, e_ccsd, iterations = solve(b, eps, n_occ, n_frz)
    dt1, dt2 = update(b, bl, eps, t1, t2, n_occ, n_frz)
    converged = {
        "update_norm": float(
            np.linalg.norm(np.concatenate([dt1.ravel(), dt2.ravel()]))
        ),
        "r1_over_d": float(np.max(np.abs(dt1))),
        "r2_over_d": float(np.max(np.abs(dt2))),
        "t1_norm": float(np.linalg.norm(t1)),
        "t2_norm": float(np.linalg.norm(t2)),
        "t1_diagnostic": float(np.linalg.norm(t1) / np.sqrt(2 * t1.shape[0])),
    }
    found = {
        "residual_at_pyscf": max(at_pyscf["r1_over_d"], at_pyscf["r2_over_d"]),
        "ccsd_against_pyscf": float(abs(e_ccsd - p_ccsd)),
        "mp2_against_dfmp2": float(abs(e_mp2 - pt.e_corr)),
        "mp2_against_pyscf_rccsd": float(abs(e_mp2 - p_mp2)),
        "dressing_block_against_whole": dressing_gap,
    }
    log(f"  E_corr(MP2) {e_mp2:.15f}  DFMP2 {pt.e_corr:.15f}")
    log(f"  E_corr(CCSD) {e_ccsd:.15f}  PySCF {p_ccsd:.15f}  in {iterations}")
    log(f"  found {found}")
    assert found["residual_at_pyscf"] < RESIDUAL_BAR, found
    assert found["ccsd_against_pyscf"] < CCSD_BAR, found
    assert found["mp2_against_dfmp2"] < MP2_BAR, found
    log(f"  {time.perf_counter() - t0:.1f} s")
    return {
        "name": case["name"],
        "frozen": n_frz,
        "n_occ": n_occ,
        "n_act": n_occ - n_frz,
        "n_vir": int(n_mo - n_occ),
        "n_aux": int(b.shape[0]),
        "scf_energy": e_scf,
        "mp2_correlation_energy": e_mp2,
        "ccsd_correlation_energy": e_ccsd,
        "pyscf_dfmp2_correlation_energy": float(pt.e_corr),
        "pyscf_mp2_correlation_energy": float(p_mp2),
        "pyscf_ccsd_correlation_energy": float(p_ccsd),
        "iterations": iterations,
        "at_pyscf_amplitudes": at_pyscf,
        "term_largest": {k: float(np.max(np.abs(x))) for k, x in terms.items()},
        "converged": converged,
        "found": found,
    }


def main():
    record = {
        "generator": "steps/tests/data/ccsd_dense.py",
        "pyscf": pyscf.__version__,
        "geometry": "experimental/ccsd/water_skew.xyz, Angstrom",
        "basis": "cc-pVDZ / cc-pVDZ-JKFIT, this tree's documents",
        "bars": {"residual": RESIDUAL_BAR, "ccsd": CCSD_BAR, "mp2": MP2_BAR},
        "cases": [run(case) for case in CASES],
    }
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
