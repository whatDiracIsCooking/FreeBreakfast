#!/usr/bin/env python3
"""Check `docs/casscf_hessian.md`'s equations before they are built.

Writes nothing but with `--fixture` (below). The DF-CASSCF nuclear
Hessian of one root, assembled term by term as the page gives it, against
a Richardson central difference (h = 1e-3 and 2e-3 bohr, fourth order) of
this script's own analytic relaxed gradient, re-solved at every displaced
geometry.

The energy, the parameters and the integrals are
`cpp-final:tools/emit/casscf_hessian_reference.py`'s (the C++ tree's
Hessian generator, whose cut-down half is `casscf_stretched_reference.py`):
E(x, lambda) over a Coulomb-metric fit at geometry x along the symmetric
(Lowdin) connection, C(x, kappa) = C T(x) e^K, T = (C^T S(x) C)^{-1/2}, the
roots (V e^A)[:, :nroots] over an orthonormal basis V of the singlet CI
space. The parameters lambda are the non-redundant orbital rotations, the
root-complement CI rotations and Theta, the rotations among the roots, for
each pair whose weights differ past 1e-8 of the larger (#3083's
`rotating_pairs` rule); a pair whose weights agree is no parameter and gets
the page's eliminated term. Every fixed-parameter quantity (E_xy and its
pieces, I^x, the CP right-hand sides) is a closed formula over PySCF's
analytic first and second derivative integrals; the parameter Hessians
(H z) are the exact gradient (the exponentials' Frechet derivatives)
differenced to sixth order, and the third-derivative action T(z, ., .) is
the closed form of cpp-final:src/mcscf/third_derivative (`ThirdDerivative`),
held against a mixed sixth-order difference of the exact gradient to that
difference's own error estimate. The difference alone left one root's
asymmetry at 1.12e-10 of max |H|, past the bar (#3143).

The store forms: the explicit two-electron pass at the Lagrangian's
densities is the gradient's store and Coulomb pairs
(`casscf_gradient_prototype.py`'s, widened by z_o) contracted with the
second-derivative integrals, held against the dense Gamma^AO form; the
cross term is the J pairs, the core-exchange sides and the active Gram
matrix, held against the dense r^x Gamma^AO r^y.

The dipole derivative: a perturbation is generic, a nuclear coordinate or
a field component F_c, H -> H - mu_c F_c (mu = -r an electron's dipole about
the frame's origin). A field's I^F is (h^F, 0), h^F = C^T r_c C: no
two-electron part, no connection. Every per-perturbation quantity (e^F,
G^F, lambda^F, I^F z, the eliminated pairs' coupling) is the coordinates'
code at I^F, and E_xF is the dipole's gradient integrals at D plus
2 <h^F D, tau^x>; the Hessian's own sum over the 3 n_atom + 3 columns gives
d2E/dx dF_c in its field block, and d mu_c / dx = Z_A delta_kc - d2E/dx dF_c.
It is held against a Richardson central difference (F = 2.5e-4 and 5e-4 a.u.)
of the same analytic relaxed gradient at H - mu . F, re-solved at every
field point. F = 2.5e-4 and 5e-4, not 1e-3 and 2e-3: see FIELD_STEP.

Cases:

1. The stretched C1 water, CAS(4,4), 6-31G / cc-pVDZ-JKFIT: state-specific;
   (0.5, 0.5); (0.7, 0.3); three equal weights; (0.5, 0.3, 0.2); and
   (0.4, 0.4, 0.2), the mixed case (one equal pair, two rotating pairs).
   Every root.
2. The skew H2CO, SA-2 CAS(4,3), STO-3G / cc-pVDZ-JKFIT, at dynamic sech^2
   weights, beta = 3 and 10 / Eh: root 0, the fixed-weight machinery at the
   mix v = e_0 + u plus the W' and W'' corrections, the CP solve
   (A + G W' G^T) lambda^x = -d_x F by Woodbury from Y = A^-1 G.

STO-3G, not the gradient prototype's cc-pVDZ, for H2CO: the smallest basis
that tests every term. At 6-31G one dynamic case took 528 s, its 48
re-solves each a dense A over 144 parameters (2.5e-10 against the bar, the
same terms); STO-3G keeps the whole run near ten minutes.

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_hessian_prototype.py

With `--fixture` it checks nothing past the analytic assembly and writes
`mcscf/gpu/tests/data/dw_casscf_hessian_corrections.json` (FIXTURE): the
dynamic cases' per-root scalars and the W' and W'' terms they assemble to,
which fb-mcscf's `dynamic_hessian` is held to (the same arithmetic), in
about ten seconds:

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_hessian_prototype.py --fixture

With `--z-terms` it writes `mcscf/gpu/tests/data/sa_terms_one_root.json`
(Z_TERMS, #3347; `--z-terms <path>` elsewhere), in about ten seconds: at
casscf_hessian.json's one-root water, a seeded Z and three columns Lambda,
and the three places Z meets the CASSCF gradient as mixed differences of
Z . g along the displaced Lowdin path, which fb-mcscf's
`sa_terms_one_root_device.rs` is held to:

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        tools/emit/casscf_hessian_prototype.py --z-terms

With `--zeta` it writes `mcscf/gpu/tests/data/zeta_terms.json` (ZETA,
#4067; `--zeta <path>` elsewhere), in about ten seconds: at
casscf_hessian.json's h2o_631g_sa2 and h2o_631g_sa3, every pair's Theta a
parameter (`Model(every=True)`, `ThirdDerivative::with_rotations` at
`Every`), a seeded zeta and three columns Lambda, and the mixed differences
of the zeta term T = sum_{r<s} zeta_sr <c_s|H|c_r> along the displaced
Lowdin path and the columns (H without E_core and V_nn), which
fb-mcscf's `zeta_terms_device.rs` and `zeta_terms_xx_device.rs` are held
to; nothing is written past an estimate of 1e-8 or under a block of 1e-6:

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_hessian_prototype.py --zeta
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from pyscf import df, fci, gto, lib, mcscf, scf
from pyscf.grad import rhf as rhf_grad
from pyscf.hessian import rhf as rhf_hessian
from scipy.linalg import expm, expm_frechet, solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casscf_gradient_prototype import Ints, fock_response, store_slab  # noqa: E402
from scf_reference import pyscf_basis  # noqa: E402

ANGSTROM = 1.0 / lib.param.BOHR
# cpp-final's stretched C1 water (O-H 1.40 and 1.51 A), bohr.
WATER_STRETCHED = [
    ("O", (0.0, 0.0, 0.1 * ANGSTROM)),
    ("H", (0.0, 1.25 * ANGSTROM, -0.75 * ANGSTROM)),
    ("H", (0.1 * ANGSTROM, -1.15 * ANGSTROM, -0.7 * ANGSTROM)),
]
# The gradient prototype's skew formaldehyde (C1), bohr.
FORMALDEHYDE_SKEW = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.12, -0.08, 2.29)),
    ("H", (0.45, 1.74, -1.13)),
    ("H", (-0.31, -1.81, -1.02)),
]
AUX = "../aux_basis/cc-pVDZ-JKFIT.json"
ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "mcscf/gpu/tests/data/dw_casscf_hessian_corrections.json"
FIXTURE_COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_hessian_prototype.py --fixture"
)
# The z terms at one root (#3347): casscf_hessian.json's one-root case, a
# seeded Z and Z_COLUMNS columns Lambda, elements up to Z_SCALE, and the
# mixed differences of Z . g at Z_STEP (bohr, and along the columns), each
# error estimate under a tenth of the device's 1e-7 bar.
Z_TERMS = ROOT / "mcscf/gpu/tests/data/sa_terms_one_root.json"
Z_TERMS_COMMAND = (
    "OMP_NUM_THREADS=12 uv run --frozen --group tools python "
    "tools/emit/casscf_hessian_prototype.py --z-terms"
)
Z_CASE = "h2o_631g"
Z_SEED = 3347
Z_COLUMNS = 3
Z_SCALE = 0.1
Z_STEP = 4e-3
Z_ESTIMATE = 1e-8
# The zeta term's references (#4067): casscf_hessian.json's SA2 and SA3
# equal-weight water, every pair a zeta pair, a seeded zeta and
# ZETA_COLUMNS columns at Z_SCALE, the mixed differences of T at ZETA_STEP,
# each estimate under a tenth of the device's 1e-7 bar and each block's
# largest element past ten bars, so a missing piece shows.
ZETA = ROOT / "mcscf/gpu/tests/data/zeta_terms.json"
ZETA_COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_hessian_prototype.py --zeta"
)
ZETA_CASES = ("h2o_631g_sa2", "h2o_631g_sa3")
ZETA_SEED = 3352
ZETA_COLUMNS = 3
# 6e-3, not --z-terms' 4e-3: there an lxy sum over the atoms stood 1.09
# times its estimates (3.1e-11), the rounding the gap R(h) - R(2h) does not
# always carry; at 6e-3 the truncation, which the gap bounds, leads (worst
# estimate 2.8e-9, the sums within 0.27 of theirs); 8e-3 put one at 8.9e-9.
ZETA_STEP = 6e-3
ZETA_ESTIMATE = 1e-8
ZETA_BLOCK = 1e-6

WATER = {"atoms": WATER_STRETCHED, "basis": "6-31g.json", "ncas": 4, "nelecas": (2, 2)}
H2CO = {
    "atoms": FORMALDEHYDE_SKEW,
    "basis": "sto-3g.json",
    "ncas": 3,
    "nelecas": (2, 2),
}
CASES = [
    {"name": "state-specific", **WATER, "weights": [1.0]},
    {"name": "(0.5, 0.5)", **WATER, "weights": [0.5, 0.5]},
    {"name": "(0.7, 0.3)", **WATER, "weights": [0.7, 0.3]},
    {"name": "three equal", **WATER, "weights": [1 / 3, 1 / 3, 1 / 3]},
    {"name": "(0.5, 0.3, 0.2)", **WATER, "weights": [0.5, 0.3, 0.2]},
    {"name": "(0.4, 0.4, 0.2)", **WATER, "weights": [0.4, 0.4, 0.2]},
    {"name": "dynamic beta 3", **H2CO, "beta": 3.0, "roots": [0]},
    {"name": "dynamic beta 10", **H2CO, "beta": 10.0, "roots": [0]},
]

# #3083's rotating_pairs rule: a pair rotates when its weights differ past
# this fraction of the larger.
PAIR_EQUAL = 1e-8
POLISH_GRADIENT = 1e-12
RELAX_GRADIENT = 1e-11
# The parameters' derivatives: sixth-order central differences of the exact
# gradient, so rounding (1/h) and truncation (h^6) both stay near 1e-12.
# THIRD_STEP is the closed-form third derivative's cross-check's.
LAMBDA_STEP = 1e-2
THIRD_STEP = 2e-2
MAX_STEP = 0.2
SADDLE_STEP = 0.3
X_STEP = 1e-3
# The field's step, a.u.: the Richardson difference over 2.5e-4 and 5e-4.
# At 1e-3 and 2e-3 the three-equal water's roots 1 and 2 stood 3.7e-6 off
# and the (0.5, 0.5) water's root 1 2.0e-7, the difference's h^4
# truncation (16 times smaller a halving, down to 8.6e-10 at 1.25e-4): the
# roots' transition dipoles over gaps of 0.07 and 0.12 Eh turn them into
# each other within a few 1e-3 a.u. The rounding, the re-solves' 1e-11
# over the step, stays near 1e-9.
FIELD_STEP = 2.5e-4
# The acceptance bars (docs/casscf_hessian.md, "The bars").
BAR = 1e-7
EQUAL_PAIR_MISS = 1e-2
DYNAMIC_MISS = 10 * BAR
DIPOLE_MISS = 10 * BAR
ASYMMETRY = 1e-10
SUM_RULE = 1e-8
EXACT = 1e-11

# Richardson's central difference over h and 2h.
FOURTH = ((-2, 1 / 12), (-1, -8 / 12), (1, 8 / 12), (2, -1 / 12))
# The sixth-order central difference (the parameter Hessians, and the
# third derivative's cross-check, where its rounding (1/h^2) and
# truncation (h^6) meet near 1e-11 at THIRD_STEP).
SIXTH = (
    (-3, -1 / 60),
    (-2, 3 / 20),
    (-1, -3 / 4),
    (1, 3 / 4),
    (2, -3 / 20),
    (3, 1 / 60),
)


# --- integrals ------------------------------------------------------------


def molecules(case, coords):
    symbols = [s for s, _ in case["atoms"]]
    mol = gto.M(
        atom=[[s, tuple(r)] for s, r in zip(symbols, coords, strict=True)],
        unit="Bohr",
        basis=pyscf_basis(case["basis"], set(symbols)),
        cart=False,
        verbose=0,
    )
    return mol, df.addons.make_auxmol(mol, pyscf_basis(AUX, set(symbols)))


def lower_solve(lower, rhs):
    return solve_triangular(lower, rhs, lower=True)


def slices(mol):
    return [slice(p0, p1) for _, _, p0, p1 in mol.aoslice_by_atom()]


def two_center_first(ip, atoms):
    n = ip.shape[1]
    out = np.zeros((3 * len(atoms), n, n))
    for a, sa in enumerate(atoms):
        for k in range(3):
            m = np.zeros((n, n))
            m[sa] = -ip[k][sa]
            out[3 * a + k] = m + m.T
    return out


def two_center_second(ipip, ipip_mixed, atoms):
    n = ipip.shape[1]
    na = len(atoms)
    out = np.zeros((3 * na, 3 * na, n, n))
    for a, sa in enumerate(atoms):
        for b, sb in enumerate(atoms):
            for k in range(3):
                for j in range(3):
                    m = out[3 * a + k, 3 * b + j]
                    if a == b:
                        m[sa] += ipip[3 * k + j][sa]
                        m[:, sa] += ipip[3 * k + j][sa].T
                    m[sa, sb] += ipip_mixed[3 * k + j][sa, sb]
                    m[sb, sa] += ipip_mixed[3 * j + k][sb, sa]
    return out


def dipole_first(mol, atoms):
    """d r_c / dx in the AO basis, (3 n_atom, 3, nao, nao): int1e_irp is
    <m| r_c nabla_k |n> at 3 c + k, nabla minus the derivative by n's centre."""
    irp = mol.intor("int1e_irp", comp=9).reshape(3, 3, mol.nao, mol.nao)
    out = np.zeros((3 * len(atoms), 3, mol.nao, mol.nao))
    for a, sa in enumerate(atoms):
        for k in range(3):
            m = np.zeros((3, mol.nao, mol.nao))
            m[:, :, sa] = -irp[:, k][:, :, sa]
            out[3 * a + k] = m + m.transpose(0, 2, 1)
    return out


def dipole_first_difference(case, coords, step=1e-4):
    """dipole_first's guard: the fourth-order central difference of
    int1e_r along every coordinate."""
    out = []
    for k in range(coords.size):
        acc = 0.0
        for s, cf in FOURTH:
            mol, _ = molecules(case, displaced(coords, k, s * step))
            acc = acc + cf * mol.intor("int1e_r", comp=3)
        out.append(acc / step)
    return np.array(out)


class Geometry:
    """The AO and fitted integrals at one geometry and their derivatives to
    `order`; pair space (nao^2, naux), B = T L^-T."""

    def __init__(self, case, coords, order=0, field=None):
        self.case, self.coords = case, coords
        mol, aux = molecules(case, coords)
        self.mol, self.aux = mol, aux
        nao, naux = mol.nao, aux.nao
        self.nao, self.naux, self.n = nao, naux, 3 * mol.natm
        # A uniform field F couples to the electrons alone, H - mu . F with
        # mu = -r an electron's dipole about the xyz frame's origin: h gains
        # F . r, and the nuclei's energy does not change.
        self.field = np.zeros(3) if field is None else np.asarray(field, float)
        self.dip = mol.intor("int1e_r", comp=3)
        self.h = (
            mol.intor("int1e_kin")
            + mol.intor("int1e_nuc")
            + np.einsum("c,cmn->mn", self.field, self.dip)
        )
        self.s = mol.intor("int1e_ovlp")
        self.t = df.incore.aux_e2(mol, aux, "int3c2e", aosym="s1").reshape(
            nao * nao, naux
        )
        self.metric = aux.intor("int2c2e")
        self.enuc = mol.energy_nuc()
        self.chol = np.linalg.cholesky(self.metric)
        self.b = lower_solve(self.chol, self.t.T).T
        if order >= 1:
            self.first()
        if order >= 2:
            self.second()

    def first(self):
        mol, aux, nao, naux, n = self.mol, self.aux, self.nao, self.naux, self.n
        ao, ax = slices(mol), slices(aux)
        hcore = scf.RHF(mol).nuc_grad_method().hcore_generator(mol)
        self.dip1 = dipole_first(mol, ao)
        self.h1 = np.array(
            [hcore(a)[k] for a in range(mol.natm) for k in range(3)]
        ) + np.einsum("c,xcmn->xmn", self.field, self.dip1)
        self.s1 = two_center_first(mol.intor("int1e_ipovlp"), ao)
        self.m1 = two_center_first(aux.intor("int2c2e_ip1"), ax)
        ip1 = df.incore.aux_e2(mol, aux, "int3c2e_ip1", aosym="s1", comp=3)
        ip2 = df.incore.aux_e2(mol, aux, "int3c2e_ip2", aosym="s1", comp=3)
        t1 = np.zeros((n, nao, nao, naux))
        for a, (sa, pa) in enumerate(zip(ao, ax, strict=True)):
            for k in range(3):
                t1[3 * a + k, sa] -= ip1[k][sa]
                t1[3 * a + k, :, sa] -= ip1[k].transpose(1, 0, 2)[:, sa]
                t1[3 * a + k, :, :, pa] -= ip2[k][:, :, pa]
        self.t1 = t1.reshape(n, nao * nao, naux)
        self.enuc1 = rhf_grad.grad_nuc(mol).reshape(-1)
        self.y1 = np.array([lower_solve(self.chol, t.T).T for t in self.t1])
        self.z1 = np.array(
            [lower_solve(self.chol, lower_solve(self.chol, m).T) for m in self.m1]
        )
        # r^x = (T^x - c M^x) L^-T: the fit's whole response, the gauge the
        # cross term is written in.
        self.r1 = np.array(
            [y - self.b @ z for y, z in zip(self.y1, self.z1, strict=True)]
        )

    def second(self):
        mol, aux, nao, naux, n = self.mol, self.aux, self.nao, self.naux, self.n
        ao, ax = slices(mol), slices(aux)
        hcore = scf.RHF(mol).Hessian().hcore_generator(mol)
        h2 = np.zeros((n, n, nao, nao))
        for a in range(mol.natm):
            for b in range(mol.natm):
                h2[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] = hcore(a, b)
        self.h2 = h2
        self.s2 = two_center_second(
            mol.intor("int1e_ipipovlp"), mol.intor("int1e_ipovlpip"), ao
        )
        self.m2 = two_center_second(
            aux.intor("int2c2e_ipip1"), aux.intor("int2c2e_ip1ip2"), ax
        )

        def three(name):
            return df.incore.aux_e2(mol, aux, name, aosym="s1", comp=9)

        ipip1, ipvip1 = three("int3c2e_ipip1"), three("int3c2e_ipvip1")
        ip1ip2, ipip2 = three("int3c2e_ip1ip2"), three("int3c2e_ipip2")
        t2 = np.zeros((n, n, nao, nao, naux))
        for a, (sa, pa) in enumerate(zip(ao, ax, strict=True)):
            for b, (sb, pb) in enumerate(zip(ao, ax, strict=True)):
                for k in range(3):
                    for j in range(3):
                        kl, lk = 3 * k + j, 3 * j + k
                        m = t2[3 * a + k, 3 * b + j]
                        if a == b:
                            m[sa] += ipip1[kl][sa]
                            m[:, sa] += ipip1[kl].transpose(1, 0, 2)[:, sa]
                            m[:, :, pa] += ipip2[kl][:, :, pa]
                        m[sa, sb] += ipvip1[kl][sa, sb]
                        m[sb, sa] += ipvip1[lk][sb, sa]
                        m[sa, :, pb] += ip1ip2[kl][sa, :, pb]
                        m[sb, :, pa] += ip1ip2[lk][sb, :, pa]
                        m[:, sa, pb] += ip1ip2[kl].transpose(1, 0, 2)[:, sa, pb]
                        m[:, sb, pa] += ip1ip2[lk].transpose(1, 0, 2)[:, sb, pa]
        self.t2 = t2.reshape(n, n, nao * nao, naux)
        self.enuc2 = rhf_hessian.hess_nuc(mol).transpose(0, 2, 1, 3).reshape(n, n)


def displaced(coords, k, s):
    out = coords.copy()
    out.flat[k] += s
    return out


# --- the CASSCF energy and its exact parameter gradient ---------------------


def inv_sqrt(a):
    w, v = np.linalg.eigh(a)
    return (v / np.sqrt(w)) @ v.T


def symmetrize_rdm2(g):
    g = (g + g.transpose(1, 0, 2, 3)) / 2
    g = (g + g.transpose(0, 1, 3, 2)) / 2
    return (g + g.transpose(2, 3, 0, 1)) / 2


def one_index(hm, gm, a):
    h1 = a.T @ hm + hm @ a
    g = np.einsum("ap,aqrs->pqrs", a, gm)
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(2, 3, 0, 1)
    return h1, g


def singlet_count(norb, nelec):
    n = nelec[0] + nelec[1]
    return math.comb(norb + 1, n // 2) * math.comb(norb + 1, n // 2 + 1) // (norb + 1)


def rotating(weights):
    """#3083's rule: the pairs r < s whose weights differ past PAIR_EQUAL of
    the larger rotate (Theta is a parameter); the rest are eliminated."""
    n = len(weights)
    out, equal = [], []
    for r in range(n):
        for s in range(r + 1, n):
            big = max(abs(weights[r]), abs(weights[s]))
            (out if abs(weights[r] - weights[s]) > PAIR_EQUAL * big else equal).append(
                (r, s)
            )
    return out, equal


class Model:
    def __init__(self, case, nmo, nelectron, weights, every=False):
        self.weights = np.asarray(weights, dtype=float)
        self.nroots = len(self.weights)
        self.thetas, self.equal_pairs = rotating(self.weights)
        if every:
            # Every pair's Theta a parameter, the equal pairs' too, in
            # (r, s) order (`ThirdDerivative::with_rotations` at `Every`,
            # #4001; casscf_stretched_reference.py's `Model(every=True)`).
            self.thetas, self.equal_pairs = sorted(self.thetas + self.equal_pairs), []
        self.nmo = nmo
        self.ncas, self.nelecas = case["ncas"], tuple(case["nelecas"])
        self.ncore = (nelectron - sum(self.nelecas)) // 2
        self.nocc = self.ncore + self.ncas
        self.core = slice(0, self.ncore)
        self.act = slice(self.ncore, self.nocc)
        self.na = fci.cistring.num_strings(self.ncas, self.nelecas[0])
        self.nb = fci.cistring.num_strings(self.ncas, self.nelecas[1])
        self.ndet = self.na * self.nb
        spaces = [
            range(self.ncore),
            range(self.ncore, self.nocc),
            range(self.nocc, nmo),
        ]
        self.pairs = [
            (p, q)
            for a in range(3)
            for b in range(a)
            for p in spaces[a]
            for q in spaces[b]
        ]
        self.nk = len(self.pairs)
        self.nv = singlet_count(self.ncas, self.nelecas)
        self.cirot = [
            (r, q) for r in range(self.nroots) for q in range(self.nroots, self.nv)
        ]
        self.ntheta = self.nk + len(self.cirot)
        self.npar = self.ntheta + len(self.thetas)
        self.p = np.arange(self.npar)

    def basis(self, roots):
        shape = (self.na, self.nb)
        roots = np.array([(0.5 * (c + c.T)).ravel() for c in roots]).T
        roots = np.linalg.qr(roots)[0]
        s2 = np.array(
            [
                fci.spin_op.contract_ss(
                    d.reshape(shape), self.ncas, self.nelecas
                ).ravel()
                for d in np.eye(self.ndet)
            ]
        )
        w, u = np.linalg.eigh(0.5 * (s2 + s2.T))
        singlets = u[:, np.abs(w) < 1e-8]
        assert singlets.shape[1] == self.nv, (singlets.shape, self.nv)
        rest = singlets - roots @ (roots.T @ singlets)
        u = np.linalg.svd(rest, full_matrices=False)[0]
        return np.hstack([roots, u[:, : self.nv - self.nroots]])

    def kmat(self, lam):
        k = np.zeros((self.nmo, self.nmo))
        for (p, q), x in zip(self.pairs, lam[: self.nk], strict=True):
            k[p, q], k[q, p] = x, -x
        return k

    def amat(self, lam):
        a = np.zeros((self.nv, self.nv))
        for (r, q), x in zip(self.cirot, lam[self.nk : self.ntheta], strict=True):
            a[q, r], a[r, q] = x, -x
        for (r, s), x in zip(self.thetas, lam[self.ntheta :], strict=True):
            a[s, r], a[r, s] = x, -x
        return a

    def full_rdms(self, g1, g2, n0):
        nmo, act = self.nmo, self.act
        d = np.zeros((nmo, nmo))
        g = np.zeros((nmo,) * 4)
        for i in range(self.ncore):
            d[i, i] = 2 * n0
            for j in range(self.ncore):
                g[i, i, j, j] += 4 * n0
                g[i, j, j, i] -= 2 * n0
            g[i, i, act, act] += 2 * g1
            g[act, act, i, i] += 2 * g1
            g[act, i, i, act] -= g1
            g[i, act, act, i] -= g1.T
        d[act, act] = g1
        g[act, act, act, act] += g2
        return d, symmetrize_rdm2(g)

    def active_rdms(self, cs, w):
        """sum_rs W_rs of the roots' (transition) active RDMs, and the core
        weight sum W_rs <r|s>."""
        g1 = np.zeros((self.ncas, self.ncas))
        g2 = np.zeros((self.ncas,) * 4)
        n0 = 0.0
        shape = (self.na, self.nb)
        for r in range(cs.shape[1]):
            for s in range(cs.shape[1]):
                if w[r, s] == 0:
                    continue
                t1, t2 = fci.direct_spin1.trans_rdm12(
                    cs[:, r].reshape(shape),
                    cs[:, s].reshape(shape),
                    self.ncas,
                    self.nelecas,
                )
                g1 += w[r, s] * t1
                g2 += w[r, s] * t2
                n0 += w[r, s] * (cs[:, r] @ cs[:, s])
        return 0.5 * (g1 + g1.T), g2, n0

    def weighted_rdms(self, cs, w):
        return self.full_rdms(*self.active_rdms(cs, w))

    def sigma(self, ho, go, cs, core=True):
        """H c for each root c; with `core` False the active part alone,
        the core energy's E_core c left out."""
        i, a = slice(0, self.ncore), slice(self.ncore, self.nocc)
        ecore = (
            2 * np.trace(ho[i, i])
            + 2 * np.einsum("iijj->", go[i, i, i, i])
            - np.einsum("ijji->", go[i, i, i, i])
        )
        heff = (
            ho[a, a]
            + 2 * np.einsum("tuii->tu", go[a, a, i, i])
            - np.einsum("tiiu->tu", go[a, i, i, a])
        )
        h2e = fci.direct_spin1.absorb_h1e(
            heff, go[a, a, a, a], self.ncas, self.nelecas, 0.5
        )
        shape = (self.na, self.nb)
        out = np.empty_like(cs)
        for r in range(cs.shape[1]):
            out[:, r] = fci.direct_spin1.contract_2e(
                h2e, cs[:, r].reshape(shape), self.ncas, self.nelecas
            ).ravel() + (ecore * cs[:, r] if core else 0.0)
        return out

    def one_hot(self, r, s=None):
        w = np.zeros((self.nroots, self.nroots))
        if s is None:
            w[r, r] = 1.0
        else:
            w[r, s] = w[s, r] = 0.5
        return w


class Point:
    """A reference (C, the CI basis V, the roots its first columns) at one
    geometry: the energy matrix and the exact gradient of any weighted sum
    of it at any lambda."""

    def __init__(self, model, geom, c, v):
        self.model, self.geom, self.c, self.v = model, geom, c, v
        nmo, naux = c.shape[1], geom.naux
        self.hm = c.T @ geom.h @ c
        bmo = np.einsum(
            "mp,nq,mnP->pqP", c, c, geom.b.reshape(geom.nao, geom.nao, naux)
        )
        self.bmo = bmo.reshape(nmo * nmo, naux)
        self.gm = (self.bmo @ self.bmo.T).reshape((nmo,) * 4)
        self.ints = (self.hm, self.gm)
        self.cs = v[:, : model.nroots]

    def rotated(self, lam):
        m = self.model
        return expm(m.kmat(lam)), self.v @ expm(m.amat(lam))

    def hmat(self, lam=None, ints=None):
        m = self.model
        hm, gm = self.ints if ints is None else ints
        u, y = (np.eye(m.nmo), self.v) if lam is None else self.rotated(lam)
        uo = u[:, : m.nocc]
        ho = uo.T @ hm @ uo
        go = np.einsum("pqrs,pa,qb,rc,sd->abcd", gm, uo, uo, uo, uo, optimize=True)
        cs = y[:, : m.nroots]
        h = cs.T @ m.sigma(ho, go, cs)
        h = 0.5 * (h + h.T)
        if ints is None:
            h = h + self.geom.enuc * np.eye(m.nroots)
        return h

    def gradient(self, w, lam=None, ints=None):
        m = self.model
        hm, gm = self.ints if ints is None else ints
        lam = np.zeros(m.npar) if lam is None else lam
        kk, aa = m.kmat(lam), m.amat(lam)
        u, y = expm(kk), self.v @ expm(aa)
        uo = u[:, : m.nocc]
        g3 = np.einsum("pqrs,qb,rc,sd->pbcd", gm, uo, uo, uo, optimize=True)
        go = np.einsum("pa,pbcd->abcd", uo, g3)
        ho = uo.T @ hm @ uo
        cs = y[:, : m.nroots]
        d, g = m.weighted_rdms(cs, w)
        do, gocc = d[: m.nocc, : m.nocc], g[: m.nocc, : m.nocc, : m.nocc, : m.nocc]
        gu = np.zeros((m.nmo, m.nmo))
        gu[:, : m.nocc] = 2 * (
            hm @ uo @ do + np.einsum("pqrs,tqrs->pt", g3, gocc, optimize=True)
        )
        gk = expm_frechet(kk.T, gu, compute_expm=False)
        dy = np.zeros((m.ndet, m.nv))
        dy[:, : m.nroots] = 2 * m.sigma(ho, go, cs) @ w
        ga = expm_frechet(aa.T, self.v.T @ dy, compute_expm=False)
        out = np.empty(m.npar)
        out[: m.nk] = [gk[p, q] - gk[q, p] for p, q in m.pairs]
        out[m.nk : m.ntheta] = [ga[q, r] - ga[r, q] for r, q in m.cirot]
        out[m.ntheta :] = [ga[s, r] - ga[r, s] for r, s in m.thetas]
        return out

    def hvp(self, w, vec, ints=None, at=None, step=LAMBDA_STEP):
        norm = np.linalg.norm(vec)
        if norm == 0:
            return np.zeros(self.model.npar)
        at = np.zeros(self.model.npar) if at is None else at
        h = step / norm
        return sum(c * self.gradient(w, at + s * h * vec, ints) for s, c in SIXTH) / h

    def hessian(self, w):
        m = self.model
        out = np.array([self.hvp(w, e) for e in np.eye(m.npar)]).T
        asym = np.abs(out - out.T).max()
        assert asym < 1e-8 * max(1.0, np.abs(out).max()), ("hessian", asym)
        return 0.5 * (out + out.T)

    def derivatives(self):
        """I^x: h^x and the fitted (pq|rs)^x in the MO basis plus the
        tau^x = -S^x/2 one-index transform; then the three field
        components' I^F = (h^F, 0), h^F = C^T r_c C = -C^T mu_c C, no
        two-electron part and no connection: a perturbation is generic, the
        n coordinates and the three fields its 3 n_atom + 3 columns."""
        geom, c = self.geom, self.c
        nmo, nao = c.shape[1], geom.nao

        def pair_mo(a):
            return np.einsum(
                "mp,nq,mnP->pqP", c, c, a.reshape(nao, nao, -1), optimize=True
            ).reshape(nmo * nmo, -1)

        self.sx = np.array([c.T @ s @ c for s in geom.s1])
        self.hx = np.array([c.T @ h @ c for h in geom.h1])
        self.tau = -0.5 * self.sx
        self.gx, self.ix = [], []
        for x in range(geom.n):
            g = pair_mo(geom.y1[x]) @ self.bmo.T
            g = g + g.T - self.bmo @ geom.z1[x] @ self.bmo.T
            g = g.reshape((nmo,) * 4)
            self.gx.append(g)
            ht, gt = one_index(self.hm, self.gm, self.tau[x])
            self.ix.append((self.hx[x] + ht, g + gt))
        self.hf = np.array([c.T @ d @ c for d in geom.dip])
        zero = np.zeros((nmo,) * 4)
        self.ix += [(h, zero) for h in self.hf]
        # V_nn does not see the field: the nuclei's dipole is added apart.
        self.enuc1 = np.concatenate([geom.enuc1, np.zeros(3)])

    # Per-root, one-hot quantities: e^x, g, G^x, over every perturbation.
    def e1(self, w):
        return (
            np.array([np.sum(w * self.hmat(ints=ix)) for ix in self.ix])
            + np.trace(w) * self.enuc1
        )

    def gx_of(self, w):
        return np.array([self.gradient(w, ints=ix) for ix in self.ix])


# --- the weights ------------------------------------------------------------


def sech2_weights(e, beta):
    e = np.asarray(e)
    x = 1.0 / np.cosh(beta * (e - e[0])) ** 2
    return x / x.sum()


def sech2_derivatives(e, beta):
    """W'_rs = dw_r/dE_s and W''_rst = d2w_r/dE_s dE_t of the sech^2
    weights, analytic: w = x / S, x_k = sech^2(beta (E_k - E_0))."""
    e = np.asarray(e)
    n = len(e)
    y = beta * (e - e[0])
    x = 1.0 / np.cosh(y) ** 2
    t = np.tanh(y)
    dx = -2 * beta * x * t
    ddx = beta**2 * (4 * x * t**2 - 2 * x**2)
    p = np.eye(n)
    p[:, 0] -= 1.0  # P_ks = d(E_k - E_0)/dE_s
    s = x.sum()
    dw_dx = np.eye(n) / s - x[:, None] / s**2  # [r, k]
    d2w_dx2 = (
        -(np.eye(n)[:, :, None] + np.eye(n)[:, None, :]) / s**2
        + 2 * x[:, None, None] / s**3
    )  # [r, k, l]
    jx = dx[:, None] * p  # dx_k / dE_s
    w1 = dw_dx @ jx
    w2 = np.einsum("rkl,ks,lt->rst", d2w_dx2, jx, jx) + np.einsum(
        "rk,k,ks,kt->rst", dw_dx, ddx, p, p
    )
    return w1, w2


# --- the solution and re-solving it ------------------------------------------


def start(case, geom, weights):
    mol = geom.mol
    aux = pyscf_basis(AUX, {s for s, _ in case["atoms"]})
    mf = scf.RHF(mol).density_fit(auxbasis=aux).run(conv_tol=1e-12)
    mc = mcscf.DFCASSCF(mf, case["ncas"], case["nelecas"], auxbasis=aux)
    if len(weights) > 1:
        mc.fix_spin_(ss=0)
        mc = mc.state_average_(list(weights))
    mc.conv_tol, mc.conv_tol_grad, mc.max_cycle_macro = 1e-11, 1e-6, 300
    mc.verbose = 0
    mc.kernel()
    assert mc.converged, case["name"]
    return mc.mo_coeff, mc.ci if len(weights) > 1 else [mc.ci]


class Solver:
    """The stationarity condition F(lambda) = 0 of a case: sum_r w_r
    grad E_r at fixed weights, sum_r w_r(E) grad E_r at dynamic ones."""

    def __init__(self, model, beta=None):
        self.model, self.beta = model, beta

    def weights(self, point):
        if self.beta is None:
            return self.model.weights
        return sech2_weights(np.diag(point.hmat()), self.beta)

    def residual(self, point):
        return point.gradient(np.diag(self.weights(point)))

    def jacobian(self, point):
        """dF/dlambda: A + G W' G^T (W' = 0 at fixed weights)."""
        m = self.model
        w = self.weights(point)
        a = point.hessian(np.diag(w))
        if self.beta is None:
            return a
        g = np.array([point.gradient(m.one_hot(r)) for r in range(m.nroots)]).T
        w1, _ = sech2_derivatives(np.diag(point.hmat()), self.beta)
        return a + g @ w1 @ g.T


def newton(solver, geom, c, v, jac, tolerance, refresh=False):
    m = solver.model
    c = c @ inv_sqrt(c.T @ geom.s @ c)
    for _ in range(80):
        point = Point(m, geom, c, v)
        f = solver.residual(point)
        if np.abs(f).max() < tolerance:
            break
        if refresh:
            jac = solver.jacobian(point)
        u, v = point.rotated(-np.linalg.solve(jac, f))
        c = c @ u
    else:
        raise RuntimeError(f"Newton stalled at |F| {np.abs(f).max():.1e}")
    h = point.hmat()
    if m.nroots > 1:
        _, rot = np.linalg.eigh(h)
        rot = rot * np.sign(np.diag(rot))
        v = v.copy()
        v[:, : m.nroots] = v[:, : m.nroots] @ rot
        point = Point(m, geom, c, v)
        h = point.hmat()
    off = np.abs(h - np.diag(np.diag(h))).max()
    assert off < 1e-9, ("roots not diagonal", off)
    return point


def minimum(solver, geom, c, v):
    """From PySCF's solution to a minimum of E_SA at the model's weights:
    saddle-free Newton (cpp-final's descent)."""
    m = solver.model
    w = np.diag(m.weights)
    c = c @ inv_sqrt(c.T @ geom.s @ c)
    for _ in range(200):
        point = Point(m, geom, c, v)
        g = point.gradient(w)
        e, u = np.linalg.eigh(point.hessian(w))
        if e[0] > 0 and np.abs(g).max() < 1e-8:
            return point
        if e[0] <= 0 and np.abs(g).max() < 1e-6:
            step = SADDLE_STEP * u[:, 0]
        else:
            step = -u @ ((u.T @ g) / np.abs(e))
            step *= min(1.0, MAX_STEP / np.linalg.norm(step))
        rot, v = point.rotated(step)
        c = c @ rot
    raise RuntimeError("no minimum of E_SA")


def relaxed(solver, ref, coords, jac, field=None):
    geom = Geometry(ref.geom.case, coords, 1, field)
    point = newton(solver, geom, ref.c, ref.v, jac, RELAX_GRADIENT)
    m = solver.model
    overlap = np.abs(np.diag(point.cs.T @ ref.cs))
    assert overlap.min() > 0.9, ("a root changed", overlap)
    for r in range(m.nroots):
        if point.cs[:, r] @ ref.cs[:, r] < 0:
            point.v[:, r] *= -1
    point.cs = point.v[:, : m.nroots]
    return point


# --- the relaxed gradient (the page's, docs/casscf_gradient.md's) -------------


def multipliers(solver, point, root, a=None):
    """z, v and the per-root pieces at a solution: Y = A^-1 G, M = G^T Y,
    (1 + M W'^T) a = -M e_I, u = W'^T a, z = -Y (e_I + u)."""
    m = solver.model
    w = solver.weights(point)
    if a is None:
        a = point.hessian(np.diag(w))
    g = np.array([point.gradient(m.one_hot(r)) for r in range(m.nroots)]).T
    y = np.linalg.solve(a, g)
    mm = g.T @ y
    eye = np.eye(m.nroots)
    if solver.beta is None:
        w1 = w2 = None
        u = np.zeros(m.nroots)
    else:
        w1, w2 = sech2_derivatives(np.diag(point.hmat()), solver.beta)
        av = np.linalg.solve(eye + mm @ w1.T, -mm[:, root])
        u = w1.T @ av
    v = eye[root] + u
    z = -y @ v
    return {
        "w": w,
        "a": a,
        "g": g,
        "y": y,
        "m": mm,
        "w1": w1,
        "w2": w2,
        "u": u,
        "v": v,
        "z": z,
    }


def relaxed_gradient(solver, point, root, a=None):
    """dE_I/dx = sum_s v_s e_s^x + z . sum_r w_r G_r^x (the mix's
    Lagrangian at the converged weights)."""
    m = solver.model
    mult = multipliers(solver, point, root, a)
    out = sum(mult["v"][s] * point.e1(m.one_hot(s)) for s in range(m.nroots))
    if m.nroots > 1:
        out = out + point.gx_of(np.diag(mult["w"])) @ mult["z"]
    return out, mult


# --- E_xy at any densities ------------------------------------------------------


def fock(hm, gm, d, g):
    return hm @ d + np.einsum("prst,qrst->pq", gm, g, optimize=True)


def e2_matrix(point, d, g):
    hm, gm, tau = point.hm, point.gm, point.tau
    n = len(tau)
    ga = [np.einsum("ap,pqrs->aqrs", t, g, optimize=True) for t in tau]
    gb = [np.einsum("bq,abrs->aqrs", t, gm, optimize=True) for t in tau]
    gc = [np.einsum("cr,aqcs->aqrs", t, gm, optimize=True) for t in tau]
    out = np.empty((n, n))
    for x in range(n):
        for y in range(n):
            out[x, y] = 2 * np.sum(d * (tau[x].T @ hm @ tau[y])) + 0.5 * (
                4 * np.sum(ga[x] * gb[y]) + 8 * np.sum(ga[x] * gc[y])
            )
    return out


def exy_terms(point, d, g, split=False):
    """E_xy at MO densities (d, g), no V_nn: the one-electron term, the
    explicit two-electron pass (three-center, metric), the cross term (at a
    root's densities by its J, core-exchange and active pieces), and the
    connection's three terms (the 3/8 one among them)."""
    geom, c, m = point.geom, point.c, point.model
    n, nao = geom.n, geom.nao
    out = {}
    dao = c @ d @ c.T
    gao = np.einsum("pqrs,mp,nq,lr,ts->mnlt", g, c, c, c, c, optimize=True).reshape(
        nao * nao, nao * nao
    )
    out["one_electron"] = np.einsum("xymn,mn->xy", geom.h2, dao)
    cfit = scipy.linalg.cho_solve((geom.chol, True), geom.t.T).T
    gt = gao @ cfit
    what = cfit.T @ gt
    out["gt"], out["what"] = gt, what
    out["three_center"] = np.einsum("xyaP,aP->xy", geom.t2, gt)
    out["metric"] = -0.5 * np.einsum("xyPQ,PQ->xy", geom.m2, what)
    cross = np.einsum("xaP,yaP->xy", geom.r1, np.array([gao @ r for r in geom.r1]))
    out["cross"] = cross
    if split:
        core, act = m.core, m.act
        co, cc, ca = c[:, : m.nocc], c[:, core], c[:, act]
        g1, g2 = d[act, act], g[act, act, act, act]
        dao_a = ca @ g1 @ ca.T
        dao_c = dao - dao_a
        # the core-exchange sides' weights: diag(1_core, gamma)
        gk = d[: m.nocc, : m.nocc].copy()
        gk[core, core] = np.eye(m.ncore)
        gk[act, core] = gk[core, act] = 0.0
        r3 = [r.reshape(nao, nao, -1) for r in geom.r1]
        uc = np.array([dao_c.ravel() @ r for r in geom.r1])
        ua = np.array([dao_a.ravel() @ r for r in geom.r1])
        rk = [np.einsum("mi,np,mnP->ipP", cc, co, r, optimize=True) for r in r3]
        ra = [np.einsum("mt,nu,mnP->tuP", ca, ca, r, optimize=True) for r in r3]
        # J: the pairs (D_c + D_a, D_c) and (D_c, D_a) through r^x and r^y.
        out["cross_j"] = uc @ uc.T + uc @ ua.T + ua @ uc.T
        out["cross_k"] = np.array(
            [
                [-2 * np.einsum("pq,ipP,iqP->", gk, rk[x], rk[y]) for y in range(n)]
                for x in range(n)
            ]
        )
        out["cross_active"] = np.array(
            [
                [
                    np.einsum("tuvw,tuP,vwP->", g2, ra[x], ra[y], optimize=True)
                    for y in range(n)
                ]
                for x in range(n)
            ]
        )
        out["split_off"] = float(
            np.abs(out["cross_j"] + out["cross_k"] + out["cross_active"] - cross).max()
        )
    out["two_electron"] = out["three_center"] + out["metric"] + cross
    sx = point.sx
    s2 = np.einsum("mp,xymn,nq->xypq", c, geom.s2, c, optimize=True)
    f0 = fock(point.hm, point.gm, d, g)
    fx = [fock(point.hx[x], point.gx[x], d, g) for x in range(n)]
    out["connection_second"] = np.array(
        [
            [
                2
                * np.sum(
                    f0 * (-0.5 * s2[x, y] + 3 / 8 * (sx[x] @ sx[y] + sx[y] @ sx[x]))
                )
                for y in range(n)
            ]
            for x in range(n)
        ]
    )
    ft = np.array([[np.sum(fx[x] * point.tau[y]) for y in range(n)] for x in range(n)])
    out["connection_fock"] = 2 * (ft + ft.T)
    out["connection_twice"] = e2_matrix(point, d, g)
    out["exy"] = (
        out["one_electron"]
        + out["two_electron"]
        + out["connection_second"]
        + out["connection_fock"]
        + out["connection_twice"]
    )
    return out


def exf_terms(point, d):
    """E_xF at the MO density d, (3 n_atom, 3): the field's second slot of
    E_xy. h^[xF] = d r_c / dx (the dipole's gradient integrals, against
    D^AO) and the connection against F^[F] = h^F D, 2 sum F^[F] tau^x;
    every other term of E_xy is zero at a field (no two-electron part, no
    S^F, so no tau^F, tau^xF or E^(2)[tau^x, tau^F])."""
    geom, c = point.geom, point.c
    one = np.einsum("xcmn,mn->xc", geom.dip1, c @ d @ c.T)
    fock_f = point.hf @ d
    return one + 2 * np.einsum("cpq,xpq->xc", fock_f, point.tau)


def widen(exy, exf):
    """The perturbations' explicit block, (3 n_atom + 3)^2: E_xy, E_xF and
    its transpose; the fields' own block (the polarizability's) is zero,
    E being linear in h at fixed parameters."""
    n = exy.shape[0]
    out = np.zeros((n + 3, n + 3))
    out[:n, :n], out[:n, n:], out[n:, :n] = exy, exf, exf.T
    return out


def z_densities(point, w, z):
    """d/de of sum_r w_r's densities at e z: K D - D K (K on every index of
    Gamma), and the roots' first-order change (Theta's part included) with
    the roots; and the active pieces, for the store."""
    m = point.model
    k = m.kmat(z)
    d0, g0 = m.weighted_rdms(point.cs, w)
    d = k @ d0 - d0 @ k
    g = np.einsum("ap,pqrs->aqrs", k, g0)
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(2, 3, 0, 1)
    dc = point.v @ m.amat(z)
    shape = (m.na, m.nb)
    g1 = np.zeros((m.ncas, m.ncas))
    g2 = np.zeros((m.ncas,) * 4)
    for r in range(m.nroots):
        for bra, ket in ((dc[:, r], point.cs[:, r]), (point.cs[:, r], dc[:, r])):
            t1, t2 = fci.direct_spin1.trans_rdm12(
                bra.reshape(shape), ket.reshape(shape), m.ncas, m.nelecas
            )
            g1 += w[r, r] * t1
            g2 += w[r, r] * t2
    g1 = 0.5 * (g1 + g1.T)
    dci, gci = m.full_rdms(g1, g2, 0.0)
    return d + dci, symmetrize_rdm2(g) + gci, (g1, g2, k)


def transform(gm, mats):
    return np.einsum("pqrs,pa,qb,rc,sd->abcd", gm, *mats, optimize=True)


def placements(fixed, k, io):
    """Every placement of the distinct directions `fixed` into k slots, I_o
    in the others."""
    out = []
    for slots in itertools.permutations(range(k), len(fixed)):
        mats = [io] * k
        for s, f in zip(slots, fixed, strict=True):
            mats[s] = f
        out.append(mats)
    return out


class ThirdDerivative:
    """The closed-form third derivative of E(lambda) = sum_r w_r E_r along
    z, cpp-final:src/mcscf/third_derivative's: by Faa di Bruno over
    phi(lambda) = (e^K, V e^A E), E(U, Y) a polynomial in a general U
    (quartic, the occupied columns) and in the roots Y (quadratic),

        T(a, v, z) = E'''[phi_a, phi_v, phi_z] + E''[phi_av, phi_z]
                   + E''[phi_az, phi_v] + E''[phi_a, phi_vz] + E'[phi_avz],

    phi_a = (K_a, V A_a E), phi_av the symmetrized products over 2 and
    phi_avz over 6. Each E-derivative is a covector (G_U, G_Y) in (U, Y)
    space at the others (the README's G1, G2, G3), pulled back through the
    map linear in a. The CI part keeps E's own convention: its covector is
    2 w_r H y_r and the pairing the plain dot product."""

    def __init__(self, point, w, z):
        m = self.model = point.model
        self.point = point
        self.w = np.diag(w).copy()
        nocc = m.nocc
        o = slice(0, nocc)
        self.o = o
        self.io = np.eye(m.nmo)[:, o]
        self.e = np.eye(m.nv)[:, : m.nroots]
        self.v = point.v
        self.c = point.cs
        self.hm, self.gm = point.hm, point.gm
        self.h0, self.g0 = self.hm[o, o], self.gm[o, o, o, o]
        self.j0 = self.gm[:, o, o, o]
        self.d, self.gam = self.rdms(self.c, self.c)
        self.hc = m.sigma(self.h0, self.g0, self.c)
        self.phz = self.direction(z)
        self.g1 = self.cov1()
        self.g2z = self.cov2(self.phz)

    def direction(self, lam):
        """phi_lam: (K, A, B = K, Delta = V A E)."""
        m = self.model
        k, a = m.kmat(lam), m.amat(lam)
        return k, a, k, self.v @ a @ self.e

    def rdms(self, x, y):
        """The occupied (D, Gamma) of sum_r w_r's symmetric transition
        densities between x_r and y_r, core weight sum_r w_r x_r.y_r."""
        m = self.model
        shape = (m.na, m.nb)
        g1 = np.zeros((m.ncas, m.ncas))
        g2 = np.zeros((m.ncas,) * 4)
        n0 = 0.0
        for r in range(m.nroots):
            for bra, ket in ((x[:, r], y[:, r]), (y[:, r], x[:, r])):
                t1, t2 = fci.direct_spin1.trans_rdm12(
                    bra.reshape(shape), ket.reshape(shape), m.ncas, m.nelecas
                )
                g1 += 0.5 * self.w[r] * t1
                g2 += 0.5 * self.w[r] * t2
            n0 += self.w[r] * (x[:, r] @ y[:, r])
        d, g = m.full_rdms(0.5 * (g1 + g1.T), g2, n0)
        o = self.o
        return d[o, o], g[o, o, o, o]

    def fold(self, mats, gam):
        """2 sum gm(., X1, X2, X3) Gamma: the U covector's two-electron part
        with the directions in the three other slots."""
        j = np.einsum("pqrs,qb,rc,sd->pbcd", self.gm, *mats, optimize=True)
        return 2 * np.einsum("pbcd,abcd->pa", j, gam, optimize=True)

    def ints1(self, b):
        h, g = one_index(self.hm, self.gm, b)
        o = self.o
        return h[o, o], g[o, o, o, o]

    def ints2(self, b, bp):
        o = self.o
        h = (b.T @ self.hm @ bp + bp.T @ self.hm @ b)[o, o]
        bo, bpo = b[:, o], bp[:, o]
        g = sum(transform(self.gm, mats) for mats in placements((bo, bpo), 4, self.io))
        return h, g

    def covector(self, gu_occ, gy):
        gu = np.zeros((self.model.nmo, self.model.nmo))
        gu[:, self.o] = gu_occ
        return gu, gy * self.w

    def cov1(self):
        gu = 2 * self.hm[:, self.o] @ self.d + 2 * np.einsum(
            "pbcd,abcd->pa", self.j0, self.gam, optimize=True
        )
        return self.covector(gu, 2 * self.hc)

    def cov2(self, ph):
        """G2[phi] = E''[., phi]."""
        _, _, b, dl = ph
        bo = b[:, self.o]
        d1, g1 = (2 * x for x in self.rdms(self.c, dl))
        gu = 2 * (self.hm @ bo @ self.d + self.hm[:, self.o] @ d1)
        gu += sum(self.fold(mats, self.gam) for mats in placements((bo,), 3, self.io))
        gu += self.fold([self.io] * 3, g1)
        sig = self.model.sigma
        gy = 2 * (sig(*self.ints1(b), self.c) + sig(self.h0, self.g0, dl))
        return self.covector(gu, gy)

    def cov3(self, ph, php):
        """G3[phi, phi'] = E'''[., phi, phi']."""
        _, _, b, dl = ph
        _, _, bp, dlp = php
        o, io = self.o, self.io
        bo, bpo = b[:, o], bp[:, o]
        da, ga = (2 * x for x in self.rdms(self.c, dl))
        db, gb = (2 * x for x in self.rdms(self.c, dlp))
        dab, gab = (2 * x for x in self.rdms(dl, dlp))
        gu = 2 * (
            self.hm @ bo @ db + self.hm @ bpo @ da + self.hm[:, o] @ dab
        ) + self.fold([io] * 3, gab)
        gu += sum(self.fold(mats, self.gam) for mats in placements((bo, bpo), 3, io))
        gu += sum(self.fold(mats, gb) for mats in placements((bo,), 3, io))
        gu += sum(self.fold(mats, ga) for mats in placements((bpo,), 3, io))
        sig = self.model.sigma
        gy = 2 * (
            sig(*self.ints2(b, bp), self.c)
            + sig(*self.ints1(b), dlp)
            + sig(*self.ints1(bp), dl)
        )
        return self.covector(gu, gy)

    def pull(self, cov, left, right):
        """The coefficients of K_a and A_a in cov . (L K_a R, V L' A_a R' E)."""
        gu, gy = cov
        (lk, la), (rk, ra) = left, right
        return lk.T @ gu @ rk.T, la.T @ (self.v.T @ gy) @ (ra @ self.e).T

    def apply(self, lam):
        """T(., lam, z) as a covector over the parameters."""
        m = self.model
        kv, av, _, _ = phv = self.direction(lam)
        kz, az, _, _ = self.phz
        kvz, avz = 0.5 * (kv @ kz + kz @ kv), 0.5 * (av @ az + az @ av)
        phvz = (kvz, avz, kvz, self.v @ avz @ self.e)
        g3, g2 = self.cov3(phv, self.phz), self.cov2(phvz)
        n = (g3[0] + g2[0], g3[1] + g2[1])
        one = (np.eye(m.nmo), np.eye(m.nv))
        vv, zz = (kv, av), (kz, az)
        vz, zv = (kv @ kz, av @ az), (kz @ kv, az @ av)
        g2v = self.cov2(phv)
        terms = [(1.0, n, one, one)]
        for cf, cov, x in ((0.5, self.g2z, vv), (0.5, g2v, zz)):
            terms += [(cf, cov, one, x), (cf, cov, x, one)]
        for left, right in (
            (one, vz),
            (one, zv),
            (vv, zz),
            (zz, vv),
            (vz, one),
            (zv, one),
        ):
            terms.append((1 / 6, self.g1, left, right))
        mk = np.zeros((m.nmo, m.nmo))
        ma = np.zeros((m.nv, m.nv))
        for cf, cov, left, right in terms:
            k, a = self.pull(cov, left, right)
            mk += cf * k
            ma += cf * a
        out = np.empty(m.npar)
        out[: m.nk] = [mk[p, q] - mk[q, p] for p, q in m.pairs]
        out[m.nk : m.ntheta] = [ma[q, r] - ma[r, q] for r, q in m.cirot]
        out[m.ntheta :] = [ma[s, r] - ma[r, s] for r, s in m.thetas]
        return out


def third_action(point, w, z, cols):
    """cols^T T(z, ., .) cols, closed form."""
    op = ThirdDerivative(point, w, z)
    return cols.T @ np.array([op.apply(cols[:, y]) for y in range(cols.shape[1])]).T


def third_difference(point, w, z, cols, step=THIRD_STEP):
    """cols^T T(z, ., .) cols: the mixed sixth-order difference of the
    exact gradient along (col_y, z), the closed form's cross-check."""
    n = cols.shape[1]
    out = np.zeros((n, n))
    hz = step / np.linalg.norm(z)
    for y in range(n):
        hv = step / np.linalg.norm(cols[:, y])
        acc = np.zeros(point.model.npar)
        for s1, c1 in SIXTH:
            for s2, c2 in SIXTH:
                acc += c1 * c2 * point.gradient(w, s1 * hv * cols[:, y] + s2 * hz * z)
        out[:, y] = cols.T @ acc / (hv * hz)
    return out


def third_check(point, w, z, cols, third):
    """The closed form against the sixth-order difference at THIRD_STEP,
    to that difference's own error estimate: its distance from the same
    difference at twice the step, whose truncation (h^6) is 64 times its
    own and whose rounding (1/h^2) a quarter."""
    t0 = time.time()
    fd = third_difference(point, w, z, cols)
    fd2 = third_difference(point, w, z, cols, 2 * THIRD_STEP)
    off = np.abs(third - fd).max()
    est = np.abs(fd - fd2).max()
    good = off <= est
    print(
        f"    T(., ., z): closed form vs its sixth-order difference: {off:.2e} "
        f"(the difference's error estimate {est:.2e}; max |T| "
        f"{np.abs(third).max():.2e}, closed-form asymmetry "
        f"{np.abs(third - third.T).max():.1e}; {time.time() - t0:.0f} s) "
        + ("ok" if good else "FAIL")
    )
    return good


# --- the store form of the explicit pass -------------------------------------------


def store_form(point, lag, sa, kappa):
    """The gradient's store and Coulomb pairs (casscf_gradient_prototype's,
    widened by z_o), as the explicit pass reads them: Gamma_P,mn and W_PQ,
    in the raw (mn|P) and (P|Q) gauge. lag = (gamma, Gamma, omega) the
    functional, sa = (gamma_SA, Gamma_SA)."""
    geom, c, m = point.geom, point.c, point.model
    nao, naux = geom.nao, geom.naux
    ints = Ints.__new__(Ints)
    ints.l, ints.h = geom.chol, geom.h
    ints.b = geom.b.T.reshape(naux, nao, nao)
    gamma, gamma2, omega = lag
    ncore, ncas, nocc = m.ncore, m.ncas, m.nocc
    cc, ca = c[:, :ncore], c[:, ncore:nocc]
    dc, da = 2.0 * cc @ cc.T, ca @ gamma @ ca.T
    tw = np.einsum("xm,Pmn,np->Pxp", c[:, :nocc].T, ints.b, c, optimize=True)
    t = tw[:, :, :nocc]
    s0 = np.zeros((naux, nocc, c.shape[1]))
    s0[:, :, :nocc] = store_slab(t, ncore, gamma, gamma2, omega)
    d_c, d_a = ints.vec(dc), ints.vec(da)
    pairs = [(omega * d_c + d_a, dc), (d_c, da)]
    if kappa is not None:
        gsa, g2sa = sa
        _, dcl, dal = fock_response(ints, c, kappa, ncore, ncas, gsa, g2sa)
        ko = kappa[:, :nocc]
        tl = np.einsum("px,Pyp->Pxy", ko, tw) + np.einsum("py,Pxp->Pxy", ko, tw)
        ssa = store_slab(t, ncore, gsa, g2sa, 1.0)
        s0[:, :, :nocc] += store_slab(tl, ncore, gsa, g2sa, 1.0)
        s0 += np.einsum("Pxy,py->Pxp", ssa + ssa.transpose(0, 2, 1), ko)
        dasa = ca @ gsa @ ca.T
        d_cl, d_al, d_asa = ints.vec(dcl), ints.vec(dal), ints.vec(dasa)
        pairs = [
            (omega * d_c + d_a + d_cl + d_al, dc),
            (d_c, da + dal),
            (d_c + d_asa, dcl),
            (d_cl, dasa),
        ]
    s = ints.fit(s0)
    tf = ints.fit(tw)
    gam = -2.0 * np.einsum("Pxp,mx,np->Pmn", s, c[:, :nocc], c, optimize=True)
    w = np.einsum("Pxp,Qxp->PQ", s, tf)
    w = 0.5 * (w + w.T)
    for v, x in pairs:
        e = ints.vec(x)
        gam += np.einsum("P,mn->Pmn", v, x)
        w -= 0.25 * (np.outer(v, e) + np.outer(e, v))
    # Already the raw gauge: Gamma against (mn|P)^x, W_PQ against (P|Q)^x,
    # as the gradient prototype's Derivs contracts them.
    return gam, w


# --- one case ----------------------------------------------------------------------


def report(what, off, bar, above=False):
    good = off > bar if above else off <= bar
    rel = ">" if above else "<="
    print(
        f"    {what}: {off:.2e} ({'needs' if above else 'bar'} {rel} {bar:.0e}) "
        + ("ok" if good else "FAIL")
    )
    return good


def solve_case(case):
    x0 = np.array([r for _, r in case["atoms"]], dtype=float)
    geom = Geometry(case, x0, 2)
    beta = case.get("beta")
    if beta is None:
        weights = case["weights"]
        c, cis = start(case, geom, weights)
        model = Model(case, geom.nao, geom.mol.nelectron, weights)
        solver = Solver(model)
        v = model.basis(cis)
        low = minimum(solver, geom, c, v)
        ref = newton(
            solver,
            geom,
            low.c,
            low.v,
            low.hessian(np.diag(model.weights)),
            POLISH_GRADIENT,
        )
        ref = newton(solver, geom, ref.c, ref.v, solver.jacobian(ref), POLISH_GRADIENT)
    else:
        # A fixed-weight start, then Newton on F at the dynamic weights.
        guess = [0.8, 0.2]
        c, cis = start(case, geom, guess)
        model = Model(case, geom.nao, geom.mol.nelectron, guess)
        low = minimum(Solver(model), geom, c, model.basis(cis))
        solver = Solver(model, beta)
        ref = newton(solver, geom, low.c, low.v, None, POLISH_GRADIENT, refresh=True)
        model.weights = solver.weights(ref)
        assert rotating(model.weights)[0] == model.thetas, "a pair's weights met"
    return geom, model, solver, ref


def case_run(case, fixture=None):
    """Assemble and check `case`; with a `fixture` list, a dynamic case's
    per-root scalars and correction terms are appended to it and nothing
    past the assembly is checked."""
    t0 = time.time()
    geom, model, solver, ref = solve_case(case)
    n, nroots = geom.n, model.nroots
    ref.derivatives()
    energies = np.diag(ref.hmat())
    w = solver.weights(ref)
    wd = np.diag(w)
    print(
        f"{case['name']}: E {np.round(energies, 8)}, weights {np.round(w, 6)}, "
        f"rotating pairs {model.thetas}, eliminated {model.equal_pairs}, "
        f"|F| {np.abs(solver.residual(ref)).max():.1e}"
    )
    ok = report(
        "d r_c / dx (int1e_irp) vs the difference of int1e_r",
        np.abs(geom.dip1 - dipole_first_difference(case, geom.coords)).max(),
        EXACT * 100,
    )
    a = ref.hessian(wd)
    lo = np.linalg.eigvalsh(a)[0]
    assert lo > 1e-3, ("A is not positive", lo)

    # Per-root, one-hot pieces.
    e1 = np.array([ref.e1(model.one_hot(s)) for s in range(nroots)])  # [s, x]
    gx = np.array([ref.gx_of(model.one_hot(s)) for s in range(nroots)])  # [s, x, p]
    rdms = [model.weighted_rdms(ref.cs, model.one_hot(s)) for s in range(nroots)]
    terms = [exy_terms(ref, *rdm, split=True) for rdm in rdms]
    # The perturbations: n coordinates, then the three field components.
    npert = n + 3
    split = max(t["split_off"] for t in terms)
    ok &= report(
        "cross term: J pairs + core-exchange sides + active Gram vs dense", split, EXACT
    )
    e2 = np.array(
        [
            widen(t["exy"] + geom.enuc2, exf_terms(ref, rdm[0]))
            for t, rdm in zip(terms, rdms, strict=True)
        ]
    )  # [s, x, y] over every perturbation

    roots = case.get("roots", range(nroots))
    results = {}
    for root in roots:
        t1 = time.time()
        mult = multipliers(solver, ref, root, a)
        g, y, mm, z, v, u = (
            mult["g"],
            mult["y"],
            mult["m"],
            mult["z"],
            mult["v"],
            mult["u"],
        )
        w1 = mult["w1"] if mult["w1"] is not None else np.zeros((nroots, nroots))
        w2 = mult["w2"] if mult["w2"] is not None else np.zeros((nroots,) * 3)
        av = g.T @ z  # a_r = z . g_r
        # The CP right-hand side d_x F and lambda^x by Woodbury.
        fx = np.einsum("r,rxp->xp", w, gx) + np.einsum("rs,pr,sx->xp", w1, g, e1)
        lam0 = -np.linalg.solve(a, fx.T)
        b = np.linalg.solve(np.eye(nroots) + mm @ w1, g.T @ lam0)
        lam = lam0 - y @ (w1 @ b)
        if nroots > 1 and solver.beta is not None:
            direct = -np.linalg.solve(a + g @ w1 @ g.T, fx.T)
            ok &= report(
                "lambda^x by Woodbury vs the direct solve",
                np.abs(lam - direct).max(),
                EXACT,
            )
        # The CP residual (z . g_r^x, H_r z) per root.
        zgx = np.einsum("rxp,p->rx", gx, z)
        hz = np.array([ref.hvp(model.one_hot(r), z) for r in range(nroots)]).T  # [p, r]

        # L_xy: the mix's E_xy, z's densities' E_xy, the W' and W'' terms.
        lxy = np.einsum("s,sxy->xy", v, e2)
        lxl = np.einsum("s,sxp->xp", v, gx)
        lll = sum(
            v[s]
            * (
                lam.T
                @ np.array(
                    [ref.hvp(model.one_hot(s), lam[:, k]) for k in range(npert)]
                ).T
            )
            for s in range(nroots)
            if abs(v[s]) > 0
        )
        if nroots > 1:
            dz, gz, (zg1, zg2, kz) = z_densities(ref, wd, z)
            zt = exy_terms(ref, dz, gz)
            lxy = lxy + widen(zt["exy"], exf_terms(ref, dz))
            # I^x z, and at a field I^F z: the averaged product at h^F alone.
            lxl = lxl + np.array([ref.hvp(wd, z, ints=ix) for ix in ref.ix])
            third = third_action(ref, wd, z, lam)
            lll = lll + third
            ok &= third_check(ref, wd, z, lam, third)
            # The explicit pass in the store form: the gradient's store and
            # pairs at the Lagrangian's functional, widened by z_o.
            g1v, g2v, n0v = model.active_rdms(ref.cs, np.diag(v))
            gsa1, gsa2, _ = model.active_rdms(ref.cs, wd)
            gam, wpq = store_form(ref, (g1v + zg1, g2v + zg2, n0v), (gsa1, gsa2), kz)
            dv, gv = model.weighted_rdms(ref.cs, np.diag(v))
            dense = exy_terms(ref, dv + dz, gv + gz)
            nao = geom.nao
            gam_sym = 0.5 * (gam + gam.transpose(0, 2, 1))
            store3 = np.einsum("xyaP,Pa->xy", geom.t2, gam_sym.reshape(-1, nao * nao))
            storem = np.einsum("xyPQ,PQ->xy", geom.m2, wpq)
            off = np.abs(
                store3 + storem - dense["three_center"] - dense["metric"]
            ).max()
            ok &= report(
                "explicit pass: the gradient's store and pairs vs dense Gamma^AO",
                off,
                EXACT * 10,
            )
        # The W' and W'' corrections.
        lxy = (
            lxy
            + np.einsum("rs,sx,ry->xy", w1, e1, zgx)
            + np.einsum("rs,sy,rx->xy", w1, e1, zgx)
        )
        lxy = lxy + np.einsum("rst,r,sx,ty->xy", w2, av, e1, e1)
        lxl = (
            lxl
            + np.einsum("rs,sx,pr->xp", w1, e1, hz)
            + np.einsum("rs,rx,ps->xp", w1, zgx, g)
        )
        lxl = lxl + np.einsum("rst,r,sx,pt->xp", w2, av, e1, g)
        lg = lam.T @ g  # [x, s]
        lhz = lam.T @ hz  # [x, r]
        lll = (
            lll
            + np.einsum("rs,xs,yr->xy", w1, lg, lhz)
            + np.einsum("rs,ys,xr->xy", w1, lg, lhz)
        )
        lll = lll + np.einsum("rst,r,xs,yt->xy", w2, av, lg, lg)
        mixed = lxl @ lam
        hess = lxy + mixed + mixed.T + lll
        # The eliminated pairs: 2 H^x_Is H^y_Is / (E_I - E_s).
        elim = np.zeros((npert, npert))
        for r, s in model.equal_pairs:
            if root not in (r, s):
                continue
            other = s if root == r else r
            hrs = np.array([ref.hmat(ints=ix)[root, other] for ix in ref.ix])
            coupling = hrs + ref.gradient(model.one_hot(root, other)) @ lam
            elim += (
                2 * np.outer(coupling, coupling) / (energies[root] - energies[other])
            )
        hess = hess + elim
        # The same assembled with W' = W'' = 0 (the dynamic case's check).
        if solver.beta is not None:
            fixed = fixed_weight_hessian(ref, model, wd, gx, e2, a, root, npert)
        print(
            f"  root {root}: analytic in {time.time() - t1:.0f} s, u {np.round(u, 6)}"
        )
        results[root] = (hess, elim, fixed if solver.beta else None)
        if fixture is not None and solver.beta is not None:
            fixture.append(
                fixture_record(
                    case,
                    (energies, w, root, u),
                    (w1, w2, av, e1, zgx, lg, lhz),
                    (lxy_fixed_free(w1, w2, av, e1, zgx), fixed),
                )
            )
    if fixture is not None:
        print(f"  {case['name']} assembled in {time.time() - t0:.0f} s", flush=True)
        return ok
    ok &= check_roots(solver, ref, a, results)
    print(f"  {case['name']} done in {time.time() - t0:.0f} s", flush=True)
    return ok


def lxy_fixed_free(w1, w2, av, e1, zgx):
    """L_xy's W' and W'' terms alone, as case_run adds them."""
    wp = np.einsum("rs,sx,ry->xy", w1, e1, zgx) + np.einsum("rs,sy,rx->xy", w1, e1, zgx)
    return wp, np.einsum("rst,r,sx,ty->xy", w2, av, e1, e1)


def fixture_record(case, point, per_root, assembled):
    """One root's fixture: the per-root scalars the corrections take, the
    right-hand side's coefficients and the W' and W'' terms of the Hessian,
    each L_xy's, (L_xl lambda) + its transpose's and lambda^T L_ll lambda's
    as case_run adds them, summed."""
    energies, w, root, u = point
    w1, w2, av, e1, zgx, lg, lhz = per_root
    (lxy_wp, lxy_wpp), fixed = assembled
    # (L_xl lambda) from L_xl's W' and W'' parts, as case_run's einsums.
    mixed_wp = np.einsum("rs,sx,yr->xy", w1, e1, lhz) + np.einsum(
        "rs,rx,ys->xy", w1, zgx, lg
    )
    mixed_wpp = np.einsum("rst,r,sx,yt->xy", w2, av, e1, lg)
    lll_wp = np.einsum("rs,xs,yr->xy", w1, lg, lhz) + np.einsum(
        "rs,ys,xr->xy", w1, lg, lhz
    )
    lll_wpp = np.einsum("rst,r,xs,yt->xy", w2, av, lg, lg)
    w_prime = lxy_wp + mixed_wp + mixed_wp.T + lll_wp
    w_double_prime = lxy_wpp + mixed_wpp + mixed_wpp.T + lll_wpp

    def rows(a):
        return np.asarray(a).tolist()

    return {
        "name": case["name"],
        "beta": case["beta"],
        "root": int(root),
        "energies": rows(energies),
        "weights": rows(w),
        "jacobian": rows(w1),
        "second_derivative": rows(w2),
        "u": rows(u),
        "energy_x": rows(e1),
        "z_g": rows(av),
        "z_g_x": rows(zgx),
        "g_lambda": rows(lg.T),
        "z_h_lambda": rows(lhz.T),
        "rhs": rows(w1 @ e1),
        "w_prime": rows(w_prime),
        "w_double_prime": rows(w_double_prime),
        "fixed": rows(fixed),
    }


def write_fixture():
    """The dynamic cases' fixture (FIXTURE), assembled and not checked."""
    records = []
    for case in CASES:
        if "beta" in case:
            case_run(case, records)
    doc = {
        "description": "Per-root inputs of the dynamically weighted Hessian's "
        "W' and W'' corrections and the terms the dense prototype assembles "
        "from them: the skew H2CO SA-2 CAS(4,3), STO-3G over cc-pVDZ-JKFIT, "
        "root 0 at sech^2 weights, beta 3 and 10 per hartree. Perturbations "
        "x are the 3 n_atom coordinates then the three field components. "
        "Arrays [r][x] per root, [x][y] per pair of perturbations, "
        "jacobian [r][s] = dw_r/dE_s, second_derivative [r][s][t]. Hartree, "
        "bohr, atomic units of field.",
        "provenance": {
            "pyscf": __import__("pyscf").__version__,
            "numpy": np.__version__,
            "command": FIXTURE_COMMAND,
        },
        "cases": records,
    }
    FIXTURE.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {FIXTURE.relative_to(ROOT)}")


def fixed_weight_hessian(ref, model, wd, gx, e2, a, root, n):
    """Root I's Hessian at the converged weights held fixed: the
    fixed-weight machinery alone, W' = W'' = 0."""
    nroots = model.nroots
    lam = -np.linalg.solve(a, np.einsum("r,rxp->xp", np.diag(wd), gx).T)
    z = -np.linalg.solve(a, ref.gradient(model.one_hot(root)))
    dz, gz, _ = z_densities(ref, wd, z)
    hess = e2[root] + widen(exy_terms(ref, dz, gz)["exy"], exf_terms(ref, dz))
    lxl = gx[root] + np.array([ref.hvp(wd, z, ints=ix) for ix in ref.ix])
    hl = np.array([ref.hvp(model.one_hot(root), lam[:, k]) for k in range(n)]).T
    mixed = lxl @ lam
    del nroots
    return hess + mixed + mixed.T + lam.T @ hl + third_action(ref, wd, z, lam)


def check_roots(solver, ref, a, results):
    """Each root's Hessian against the Richardson difference of its
    analytic gradient, one re-solve a displacement for every root; then its
    dipole derivative against the Richardson difference of the same
    gradient in the field, one re-solve a field point."""
    geom = ref.geom
    n = geom.n
    x0 = geom.coords
    m = solver.model
    ok = True

    def gradients(fd, coords, field, k, cf, step):
        pt = relaxed(solver, ref, coords, a, field)
        pt.derivatives()
        a_pt = (
            pt.hessian(np.diag(solver.weights(pt))) if m.nroots > 1 else np.eye(m.npar)
        )
        for root in results:
            g, _ = relaxed_gradient(solver, pt, root, a_pt)
            fd[root][:, k] += cf * g[:n] / step

    t1 = time.time()
    fd = {root: np.zeros((n, n)) for root in results}
    for k in range(n):
        for s, cf in FOURTH:
            gradients(fd, displaced(x0, k, s * X_STEP), None, k, cf, X_STEP)
    print(f"    {4 * n} re-solves and gradients in {time.time() - t1:.0f} s")
    t1 = time.time()
    # The difference at FIELD_STEP and at twice it: their gap over 15 is
    # the first's error estimate, its truncation being h^4.
    fdf, fdf2 = ({root: np.zeros((n, 3)) for root in results} for _ in range(2))
    for c in range(3):
        for s, cf in FOURTH:
            for out, h in ((fdf, FIELD_STEP), (fdf2, 2 * FIELD_STEP)):
                gradients(out, x0, s * h * np.eye(3)[c], c, cf, h)
    print(f"    24 field re-solves and gradients in {time.time() - t1:.0f} s")
    # The nuclei's part of d mu_c / dx: Z_A delta_kc; the molecule's charge.
    nuclei = np.repeat(geom.mol.atom_charges(), 3)[:, None] * np.tile(
        np.eye(3), (geom.mol.natm, 1)
    )
    charge = geom.mol.charge
    for root, (hess, elim, fixed) in results.items():
        diff = fd[root]
        hxx = hess[:n, :n]
        print(f"  root {root}: max |H| {np.abs(diff).max():.3f}")
        ok &= report(
            "Hessian vs Richardson difference of the analytic gradient",
            np.abs(hxx - diff).max(),
            BAR,
        )
        ok &= report(
            "asymmetry / max |H|",
            np.abs(hxx - hxx.T).max() / np.abs(hxx).max(),
            ASYMMETRY,
        )
        ok &= report(
            "sum over atoms per axis",
            np.abs(hxx.reshape(n, n // 3, 3).sum(axis=1)).max(),
            SUM_RULE,
        )
        if np.abs(elim[:n, :n]).max() > 0:
            ok &= report(
                "without the eliminated pair term, miss",
                np.abs(hxx - elim[:n, :n] - diff).max(),
                EQUAL_PAIR_MISS,
                above=True,
            )
        if fixed is not None:
            ok &= report(
                "with W' = W'' = 0, miss",
                np.abs(fixed[:n, :n] - diff).max(),
                DYNAMIC_MISS,
                above=True,
            )
        # d mu_c / dx = Z_A delta_kc - d2E / dx dF_c, the field the second slot.
        dmu = nuclei - hess[:n, n:]
        dmu_fd = nuclei - fdf[root]
        print(
            f"  root {root}: max |d mu / dx| {np.abs(dmu).max():.3f} e, "
            f"the slots' asymmetry {np.abs(hess[:n, n:] - hess[n:, :n].T).max():.1e}, "
            f"the field difference's error estimate "
            f"{np.abs(fdf[root] - fdf2[root]).max() / 15:.1e}"
        )
        ok &= report(
            "dipole derivative vs Richardson difference in the field (e)",
            np.abs(dmu - dmu_fd).max(),
            BAR,
        )
        ok &= report(
            "dipole derivative's sum over atoms less the charge (e)",
            np.abs(dmu.reshape(n // 3, 3, 3).sum(axis=0) - charge * np.eye(3)).max(),
            SUM_RULE,
        )
        if np.abs(elim[:n, n:]).max() > 0:
            ok &= report(
                "dipole derivative without the eliminated pair term, miss",
                np.abs(hess[:n, n:] - elim[:n, n:] - fdf[root]).max(),
                DIPOLE_MISS,
                above=True,
            )
        if fixed is not None:
            ok &= report(
                "dipole derivative with W' = W'' = 0, miss",
                np.abs(fixed[:n, n:] - fdf[root]).max(),
                DIPOLE_MISS,
                above=True,
            )
    return ok


# --- the z terms at one root: Z.g's differences (#3347) ---------------------


def z_basis(model, roots):
    """A singlet CI basis whose first columns are the committed roots
    themselves, (ndet, n) (no symmetrization or QR, which may turn a
    root's sign), then the roots' complement in the singlet space."""
    n = roots.shape[1]
    shape = (model.na, model.nb)
    s2 = np.array(
        [
            fci.spin_op.contract_ss(d.reshape(shape), model.ncas, model.nelecas).ravel()
            for d in np.eye(model.ndet)
        ]
    )
    w, u = np.linalg.eigh(0.5 * (s2 + s2.T))
    singlets = u[:, np.abs(w) < 1e-8]
    rest = singlets - roots @ (roots.T @ singlets)
    u = np.linalg.svd(rest, full_matrices=False)[0]
    return np.hstack([roots, u[:, : model.nv - n]])


def device_pairs(model):
    """fb-mcscf's packed pairs (`orbital_pairs::Pairs`): for each occupied
    q, every p of a later space, K[p, q] at that slot."""
    nc, o = model.ncore, model.nocc
    return [(p, q) for q in range(o) for p in range(nc if q < nc else o, model.nmo)]


def mixed(f, h):
    """The mixed second derivative of f(a, b) at 0: the central difference
    D(h) = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / 4h^2 taken to
    fourth order by Richardson, R(h) = (4 D(h) - D(2h)) / 3, and its error
    estimate |R(h) - R(2h)|, which bounds R(h)'s truncation (15 times its
    own) and carries its rounding."""

    def d(s):
        return (f(s, s) - f(s, -s) - f(-s, s) + f(-s, -s)) / (4 * s * s)

    d1, d2, d4 = d(h), d(2 * h), d(4 * h)
    r1, r2 = (4 * d1 - d2) / 3, (4 * d2 - d4) / 3
    return r1, abs(r1 - r2)


def write_z_terms(path=Z_TERMS):
    """Z_TERMS: at casscf_hessian.json's one-root water (h2o_631g, its
    orbitals and root), a seeded random Z = (z_o, z_c) and Lambda of three
    columns in fb-mcscf's operator layout, and the three places Z meets the
    gradient as mixed differences of F(R, lambda) = Z . g(R, lambda):
    L_AB = d2F/dR_x dR_y at lambda = 0, L_Ax = d2F/dR_x dt at t Lambda_j,
    and Lambda^T (Z . d2g/dlambda2) Lambda = d2F/ds dt at s Lambda_i +
    t Lambda_j. g is the exact gradient over the orbitals C(R) e^K, C(R) =
    C (C^T S(R) C)^-1/2, and the root e^A c; every entry's error estimate
    is under Z_ESTIMATE or nothing is written. `path` is where, Z_TERMS
    unless a regeneration's check writes elsewhere."""
    doc = json.loads((FIXTURE.parent / "casscf_hessian.json").read_text())
    entry = next(c for c in doc["cases"] if c["name"] == Z_CASE)
    arrays = {k: np.load(FIXTURE.parent / v) for k, v in entry["arrays"].items()}
    c0, root = arrays["c"], arrays["ci"][:, :1]
    atoms = [(a["symbol"], tuple(a["coord"])) for a in entry["atoms"]]
    case = {
        "atoms": atoms,
        "basis": f"{entry['basis']}.json",
        "ncas": entry["ncas"],
        "nelecas": tuple(entry["nelecas"]),
    }
    x0 = np.array([r for _, r in atoms], dtype=float)
    nelectron = 2 * entry["ncore"] + sum(entry["nelecas"])
    model = Model(case, c0.shape[1], nelectron, [1.0])
    v = z_basis(model, root)
    pairs = device_pairs(model)
    rng = np.random.default_rng(Z_SEED)

    def column():
        """One column, the device's (packed pairs, then d in the
        determinants) and the prototype's lambda."""
        packed = Z_SCALE * rng.uniform(-1, 1, len(pairs))
        # d: random determinants projected on the singlets off the root, a
        # projector whatever basis spans them.
        rest = v[:, 1:]
        d = rest @ (rest.T @ (Z_SCALE * rng.uniform(-1, 1, model.ndet)))
        k = np.zeros((model.nmo, model.nmo))
        for (p, q), val in zip(pairs, packed, strict=True):
            k[p, q], k[q, p] = val, -val
        lam = np.concatenate([[k[p, q] for p, q in model.pairs], rest.T @ d])
        return np.concatenate([packed, d]), lam

    z_dev, z_lam = column()
    columns = [column() for _ in range(Z_COLUMNS)]
    w = np.ones((1, 1))
    points = {}

    def point(coords):
        key = coords.tobytes()
        if key not in points:
            geom = Geometry(case, coords)
            points[key] = Point(model, geom, c0 @ inv_sqrt(c0.T @ geom.s @ c0), v)
        return points[key]

    def f(coords, lam=None):
        return float(z_lam @ point(coords).gradient(w, lam))

    at0 = point(x0)
    residual = at0.hmat()[0, 0] - entry["energies"][0]
    n = x0.size
    ok, worst = True, 0.0
    terms = {}

    def record(name, rows):
        nonlocal ok, worst
        value = [[r[0] for r in row] for row in rows]
        estimate = [[r[1] for r in row] for row in rows]
        top = max(max(row) for row in estimate)
        worst = max(worst, top)
        ok &= top <= Z_ESTIMATE
        report(f"{name}'s error estimate", top, Z_ESTIMATE)
        terms[name] = {"value": value, "estimate": estimate}

    record(
        "l_ab",
        [
            [
                mixed(
                    lambda a, b, x=x, y=y: f(displaced(displaced(x0, x, a), y, b)),
                    Z_STEP,
                )
                for y in range(n)
            ]
            for x in range(n)
        ],
    )
    record(
        "l_ax",
        [
            [
                mixed(
                    lambda a, b, x=x, lam=lam: f(displaced(x0, x, a), b * lam),
                    Z_STEP,
                )
                for _, lam in columns
            ]
            for x in range(n)
        ],
    )
    record(
        "third",
        [
            [
                mixed(lambda a, b, li=li, lj=lj: f(x0, a * li + b * lj), Z_STEP)
                for _, lj in columns
            ]
            for _, li in columns
        ],
    )
    if not ok:
        print(f"an error estimate past {Z_ESTIMATE:.0e}: {path.name} not written")
        return False
    out = {
        "description": "The z terms at one root (sa_terms_one_root_device.rs, "
        "#3347): at casscf_hessian.json's h2o_631g (the stretched water, "
        "CAS(4,4), 6-31G / cc-pVDZ-JKFIT, its committed orbitals and root), a "
        "seeded random Z and three columns Lambda in fb-mcscf's operator "
        "layout (the packed pairs, then d in the determinants, off the root, "
        "singlet), and the mixed differences of F(R, lambda) = Z . g(R, "
        "lambda), g the exact gradient over C(R) e^K, C(R) = C (C^T S(R) "
        "C)^-1/2, and e^A c: l_ab [x][y] = d2F/dR_x dR_y, l_ax [x][j] = "
        "d2F/dR_x dt at t Lambda_j, third [i][j] = d2F/ds dt at s Lambda_i + "
        "t Lambda_j. Each value is the Richardson mixed central difference "
        "over h and 2h, its estimate the gap to the same over 2h and 4h. "
        "Bohr, hartree.",
        "provenance": {
            "pyscf": __import__("pyscf").__version__,
            "numpy": np.__version__,
            "command": Z_TERMS_COMMAND,
        },
        "case": Z_CASE,
        "seed": Z_SEED,
        "step": Z_STEP,
        "estimate_bar": Z_ESTIMATE,
        "energy_off_fixture": float(residual),
        "z_g": f(x0),
        "z": z_dev.tolist(),
        "lambda": [d.tolist() for d, _ in columns],
        **terms,
    }
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"wrote {path}: worst estimate {worst:.2e}, "
        f"energy off the fixture's {residual:.2e}"
    )
    return True


# --- the zeta term: T = sum zeta_sr <c_s|H|c_r>'s differences (#4067) ------


def zeta_case(name, rng):
    """One case of ZETA: casscf_hessian.json's `name`, its committed
    orbitals and roots, every pair's Theta a parameter, a seeded zeta and
    ZETA_COLUMNS columns, and the mixed differences of T (see write_zeta)."""
    doc = json.loads((FIXTURE.parent / "casscf_hessian.json").read_text())
    entry = next(c for c in doc["cases"] if c["name"] == name)
    arrays = {k: np.load(FIXTURE.parent / v) for k, v in entry["arrays"].items()}
    c0, roots = arrays["c"], arrays["ci"]
    atoms = [(a["symbol"], tuple(a["coord"])) for a in entry["atoms"]]
    case = {
        "atoms": atoms,
        "basis": f"{entry['basis']}.json",
        "ncas": entry["ncas"],
        "nelecas": tuple(entry["nelecas"]),
    }
    x0 = np.array([r for _, r in atoms], dtype=float)
    nelectron = 2 * entry["ncore"] + sum(entry["nelecas"])
    model = Model(case, c0.shape[1], nelectron, entry["weights"], every=True)
    nr = model.nroots
    assert roots.shape[1] == nr, (name, roots.shape)
    v = z_basis(model, roots)
    pairs = device_pairs(model)
    rest = v[:, nr:]
    zeta = rng.uniform(-0.5, 0.5, len(model.thetas))
    # 𝒵, symmetric with a zero diagonal: T = sum_{r<s} zeta_sr H_sr.
    zmat = np.zeros((nr, nr))
    for (r, s), x in zip(model.thetas, zeta, strict=True):
        zmat[r, s] = zmat[s, r] = x

    def column():
        """One column, the device's (packed pairs, each root's d over the
        determinants, Theta_sr for every r < s) and the prototype's lambda."""
        packed = Z_SCALE * rng.uniform(-1, 1, len(pairs))
        # d_r: random determinants projected on the singlets off every
        # root, a projector whatever basis spans them.
        ds = [
            rest @ (rest.T @ (Z_SCALE * rng.uniform(-1, 1, model.ndet)))
            for _ in range(nr)
        ]
        theta = Z_SCALE * rng.uniform(-1, 1, len(model.thetas))
        k = np.zeros((model.nmo, model.nmo))
        for (p, q), val in zip(pairs, packed, strict=True):
            k[p, q], k[q, p] = val, -val
        lam = np.concatenate(
            [[k[p, q] for p, q in model.pairs], *(rest.T @ d for d in ds), theta]
        )
        return np.concatenate([packed, *ds, theta]), lam

    columns = [column() for _ in range(ZETA_COLUMNS)]
    orbital = np.zeros(model.npar)
    orbital[: model.nk] = 1.0
    ci = np.zeros(model.npar)
    ci[model.nk : model.ntheta] = 1.0
    theta = 1.0 - orbital - ci
    points = {}

    def point(coords):
        key = coords.tobytes()
        if key not in points:
            geom = Geometry(case, coords)
            points[key] = Point(model, geom, c0 @ inv_sqrt(c0.T @ geom.s @ c0), v)
        return points[key]

    def f(coords, lam=None):
        """T at coords and lam: the active sigma alone (no E_core, no
        V_nn), the off-diagonal <c_s|H|c_r> weighted by zeta."""
        at = point(coords)
        u, y = (np.eye(model.nmo), v) if lam is None else at.rotated(lam)
        uo = u[:, : model.nocc]
        ho = uo.T @ at.hm @ uo
        go = np.einsum("pqrs,pa,qb,rc,sd->abcd", at.gm, uo, uo, uo, uo, optimize=True)
        cs = y[:, :nr]
        h = cs.T @ model.sigma(ho, go, cs, core=False)
        return 0.25 * float(np.sum(zmat * (h + h.T)))

    t1 = time.time()
    t = f(x0)
    f(displaced(x0, 0, ZETA_STEP))
    print(f"{name}: T = {t:.6e}, one geometry and T {time.time() - t1:.2f} s")
    n = x0.size
    terms = {}

    def table(rows):
        return {
            "value": [[r[0] for r in row] for row in rows],
            "estimate": [[r[1] for r in row] for row in rows],
        }

    terms["lxy"] = table(
        [
            [
                mixed(
                    lambda a, b, x=x, y=y: f(displaced(displaced(x0, x, a), y, b)),
                    ZETA_STEP,
                )
                for y in range(n)
            ]
            for x in range(n)
        ]
    )
    for key, mask in (
        ("lxl", 1.0),
        ("lxl_orbital", orbital),
        ("lxl_ci", ci),
        ("lxl_theta", theta),
    ):
        terms[key] = table(
            [
                [
                    mixed(
                        lambda a, b, x=x, lam=mask * lam: f(
                            displaced(x0, x, a), b * lam
                        ),
                        ZETA_STEP,
                    )
                    for _, lam in columns
                ]
                for x in range(n)
            ]
        )
    for key, mask in (("lxx", 1.0), ("lxx_orbital", orbital), ("lxx_ci", ci + theta)):
        terms[key] = table(
            [
                [
                    mixed(
                        lambda a, b, li=mask * li, lj=mask * lj: f(x0, a * li + b * lj),
                        ZETA_STEP,
                    )
                    for _, lj in columns
                ]
                for _, li in columns
            ]
        )
    return {
        "zeta": zeta.tolist(),
        "t": t,
        "columns": [d.tolist() for d, _ in columns],
        **terms,
    }


def zeta_checks(name, out):
    """ZETA's refusals: every entry's estimate under ZETA_ESTIMATE, every
    block's largest element past ZETA_BLOCK (lxy, each lxl_*, lxx_orbital,
    lxx_ci and the cross term lxx - lxx_orbital - lxx_ci). True if all
    hold; each miss is printed, naming the entry."""
    ok = True
    for key, entry in out.items():
        if not isinstance(entry, dict):
            continue
        top = np.abs(entry["estimate"]).max()
        ok &= report(f"{name} {key}'s error estimate", top, ZETA_ESTIMATE)
    blocks = {
        k: np.asarray(out[k]["value"])
        for k in ("lxy", "lxl_orbital", "lxl_ci", "lxl_theta", "lxx_orbital", "lxx_ci")
    }
    blocks["lxx cross"] = (
        np.asarray(out["lxx"]["value"]) - blocks["lxx_orbital"] - blocks["lxx_ci"]
    )
    for key, value in blocks.items():
        ok &= report(
            f"{name} {key}'s largest element", np.abs(value).max(), ZETA_BLOCK, True
        )
    return ok


def write_zeta(path=ZETA):
    """ZETA: at casscf_hessian.json's ZETA_CASES (the SA2 and SA3 equal-
    weight water, their committed orbitals and roots), every pair's Theta a
    parameter, a seeded zeta (ZETA_SEED, each case its own generator) and
    three columns Lambda in fb-mcscf's operator layout at `Every`, and the
    mixed differences of T(R, lambda) = sum_{r<s} zeta_sr <c_s|H|c_r> over
    C(R) e^K, C(R) = C (C^T S(R) C)^-1/2, and the roots (V e^A)_r: lxy,
    lxl and its three restrictions, lxx and its two. H is the active sigma
    alone, no E_core and no V_nn: they multiply <c_s|c_r>, which stays
    zero along e^A, and their rounding, lifted by 1/h^2, would sit in the
    differences. Nothing is written past an estimate of ZETA_ESTIMATE or
    under a block of ZETA_BLOCK. `path` is where, ZETA unless a
    regeneration's check writes elsewhere."""
    cases = {}
    ok = True
    for name in ZETA_CASES:
        cases[name] = zeta_case(name, np.random.default_rng(ZETA_SEED))
        ok &= zeta_checks(name, cases[name])
    if not ok:
        print(f"a check missed its bar: {path.name} not written")
        return False
    worst = max(
        np.abs(e["estimate"]).max()
        for case in cases.values()
        for e in case.values()
        if isinstance(e, dict)
    )
    out = {
        "description": "The zeta term's references (zeta_terms_device.rs, "
        "zeta_terms_xx_device.rs; #4067): at casscf_hessian.json's "
        "h2o_631g_sa2 and h2o_631g_sa3 (the stretched water, CAS(4,4), "
        "6-31G / cc-pVDZ-JKFIT, its committed orbitals and roots, every "
        "pair's Theta a parameter), a seeded zeta (zeta_sr, r < s in (r, s) "
        "order, uniform in [-0.5, 0.5]) and three columns Lambda in "
        "fb-mcscf's operator layout at Every (the packed pairs, each root's "
        "d over the determinants, singlet and off every root, Theta_sr for "
        "every r < s, c_r gaining Theta_sr c_s), and the mixed differences "
        "of T(R, lambda) = sum_{r<s} zeta_sr <c_s|H|c_r>, H without E_core "
        "and V_nn, over C(R) e^K, C(R) = C (C^T S(R) C)^-1/2, and the roots "
        "(V e^A)_r: lxy [x][y] = d2T/dR_x dR_y; lxl [x][j] = d2T/dR_x dt at "
        "t Lambda_j, and lxl_orbital, lxl_ci, lxl_theta at Lambda_j's packed "
        "pairs, CI rows, Theta slots alone; lxx [i][j] = d2T/ds dt at s "
        "Lambda_i + t Lambda_j, and lxx_orbital, lxx_ci at the columns' "
        "orbital parts alone and their CI rows and Theta slots alone; t at "
        "R0, lambda = 0. Each value is the Richardson mixed central "
        "difference over h and 2h, its estimate the gap to the same over 2h "
        "and 4h. Bohr, hartree.",
        "provenance": {
            "pyscf": __import__("pyscf").__version__,
            "numpy": np.__version__,
            "command": ZETA_COMMAND,
        },
        "seed": ZETA_SEED,
        "step": ZETA_STEP,
        "estimate_bar": ZETA_ESTIMATE,
        "bar": BAR,
        "cases": cases,
    }
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}: worst estimate {worst:.2e}")
    return True


def main():
    # PySCF's own OpenMP over the CI's tiny strings costs ~30 ms a call in
    # thread start-up at 8 threads; numpy's BLAS keeps OMP_NUM_THREADS.
    lib.num_threads(1)
    t0 = time.time()
    names = sys.argv[1:]
    if names == ["--fixture"]:
        write_fixture()
        print(f"wall {time.time() - t0:.0f} s")
        return
    if names[:1] == ["--zeta"]:
        ok = write_zeta(*(Path(p) for p in names[1:2]))
        print(f"wall {time.time() - t0:.0f} s")
        sys.exit(0 if ok else 1)
    if names[:1] == ["--z-terms"]:
        ok = write_z_terms(*(Path(p) for p in names[1:2]))
        print(f"wall {time.time() - t0:.0f} s")
        sys.exit(0 if ok else 1)
    ok = True
    for case in CASES:
        if names and case["name"] not in names:
            continue
        ok &= case_run(case)
    print(f"wall {time.time() - t0:.0f} s")
    print("all within their bars" if ok else "A CHECK MISSED ITS BAR")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
