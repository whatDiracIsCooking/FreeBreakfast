#!/usr/bin/env python3
"""The shared-orbital harness: SA-CASSCF points over two spins (#6162).

The physical points every stationarity-dependent check of the
shared-orbital spin-orbit track (`sa_response`, `soc_sa_tangent`,
`soc_sa_adjoint`) runs at, as `soc_harness.py`'s are for CASCI in RHF
orbitals. Formaldehyde and thioformaldehyde, contracted cc-pVDZ,
SA-CASSCF(4,3) over `singlet0, singlet1, triplet0, triplet1` with equal
weights in one set of orbitals, under two Hamiltonians (`HAMILTONIANS`):

- `nr`: the core `T + V`; the operators `pnucxp` and `amfi`;
- `dlu`: `dlu.py`'s core Hamiltonian; the operator `x2c_amfi`.

- **The point**: PySCF's `mcscf.state_average_mix_`, then Newton steps on
  the coupled orbital-CI equations (`Equations`), which PySCF's optimizer
  alone does not converge to the bar. The core and external orbitals
  diagonalize the averaged Fock matrix, the active ones are the averaged
  natural orbitals (π, n, π*).
- **Totals** along `soc_harness`' three seeded directions, by central
  differences (its steps, one Richardson level) of re-converged points:
  each state's energy, `s_IJ` of (S₀, T₁) and (S₁, T₂), the spin-orbit
  levels (a degenerate set by its trace), the orbitals and the CI vectors.
  A displaced point starts from the reference's orbitals and follows them
  by overlap, each CI vector by its sign.

`Integrals`, `Equations`, `point`, `committed_point` and `core_hamiltonian` are what
`sa_response.py` imports: the core Hamiltonian is a matrix argument.
`notes/sa_harness.md` documents every file, convention and bar.

From the worktree root:

    OMP_NUM_THREADS=2 uv run --group tools \\
        experimental/relativistic/reference/sa_harness.py [--check]

Without `--check` it runs the checks and writes `data/sa_harness/`, leaving
a committed file the recomputation matches to `BAR_STALE` as it is; with
it, it writes nothing, runs the same checks, holds every committed file to
the recomputation and exits nonzero on any failure.
"""

from __future__ import annotations

import argparse
import re
import sys
import time

import amfi
import common
import dlu
import numpy as np
import soc_harness
import spin_states
import x2c_amfi

OUT = "sa_harness"
CASES = spin_states.CASES
NCAS = spin_states.NCAS
KINDS = spin_states.STATES["carbonyl"]
PAIRS = soc_harness.PAIRS
STEPS = soc_harness.STEPS
CHECK_STEP = soc_harness.CHECK_STEP
NDIRECTIONS = soc_harness.NDIRECTIONS
HAMILTONIANS = {"nr": ("pnucxp", "amfi"), "dlu": ("x2c_amfi",)}
NSTATES = sum(sum(groups) for _, _, _, groups in KINDS)
WEIGHTS = np.full(NSTATES, 1.0 / NSTATES)

NEWTON_TARGET = 1e-12  # the orbital gradient's norm the polish aims at
NEWTON_MAX = 30
NEWTON_STEP = 0.3  # the longest κ (2-norm) one step takes

BAR_STATIONARY = 1e-10  # the orbital gradient's norm; each CI residual's
BAR_SPIN = 1e-12  # <S²> − S(S+1)
BAR_GRADIENT = 1e-6  # the differenced dE_I/dt vs PySCF's, of the largest
BAR_STEPS = 1e-6  # R(4h, 2h) vs R(2h, h), of the largest
BAR_BRUTE = 1e-10  # s_IJ and the levels vs so_matrix' brute force
BAR_SYMMETRY = 1e-10  # the coupled matrix at the point vs its transpose
BAR_LINEAR = 1e-9  # fock_response vs a difference (exact but for rounding)
BAR_STALE = 1e-9
ZERO_FLOOR = soc_harness.ZERO_FLOOR
OVERLAP_FLOOR = soc_harness.OVERLAP_FLOOR
DIFFERENCED = ("denergies", "dmo", "dci", "dsoc", "dlevels")
DEGENERATE = 1e-10  # hartree: levels closer than this at the point are a set


# ---------------------------------------------------------------------------
# The Hamiltonians: the core matrix and the spin-orbit operators.


def core_hamiltonian(tree, ham: str) -> np.ndarray:
    """The core Hamiltonian of `tree`'s molecule in PySCF's AO basis."""
    mol = tree.mol
    if ham == "nr":
        return mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    return dlu.dlu_hcore(mol)


def repulsion(mol) -> np.ndarray:
    """`(μν|λσ)`, the full `n⁴` array."""
    from pyscf import ao2mo

    return ao2mo.restore(1, mol.intor("int2e", aosym="s8"), mol.nao)


def fixed_blocks(tree, ham: str) -> np.ndarray:
    """The atoms' two-electron mean-field blocks (tree basis, `(3, n, n)`),
    which do not move with the atoms."""
    if ham == "nr":
        return amfi.atomic_blocks(tree)
    one = x2c_amfi.one_electron(tree, x2c_amfi.decontracted(tree.mol))
    return x2c_amfi.operator(tree) - one


def operators(tree, ham: str, blocks: np.ndarray) -> dict:
    """Each spin-orbit operator of `ham` at `tree`'s geometry, `(3, n, n)`
    in the tree's basis."""
    if ham == "nr":
        one = np.array(spin_states.operator_pnucxp(tree))
        return {"pnucxp": one, "amfi": one + blocks}
    one = x2c_amfi.one_electron(tree, x2c_amfi.decontracted(tree.mol))
    return {"x2c_amfi": one + blocks}


# ---------------------------------------------------------------------------
# The coupled orbital-CI equations.


def occupied_densities(s: float, d1: np.ndarray, d2: np.ndarray, ncore: int):
    """The one- and two-electron densities over the core and active
    orbitals, `E = Σ h D + ½ Σ (pq|rs) Γ`, of a doubly occupied core around
    the active pair density (`d1`, `d2`, eightfold) of two CI vectors of
    overlap `s`. Linear in (`s`, `d1`, `d2`)."""
    n = ncore + NCAS
    core, act = slice(0, ncore), slice(ncore, n)
    one = np.eye(ncore)
    d = np.zeros((n, n))
    d[core, core] = 2 * s * one
    d[act, act] = d1
    g = np.zeros((n,) * 4)
    g[core, core, core, core] = s * (
        4 * np.einsum("ij,kl->ijkl", one, one)
        - np.einsum("il,jk->ijkl", one, one)
        - np.einsum("ik,jl->ijkl", one, one)
    )
    g[core, core, act, act] = 2 * np.einsum("ij,uv->ijuv", one, d1)
    g[act, act, core, core] = 2 * np.einsum("ij,uv->uvij", one, d1)
    g[core, act, core, act] = -0.5 * np.einsum("ij,uv->iujv", one, d1)
    g[core, act, act, core] = -0.5 * np.einsum("ij,uv->iuvj", one, d1)
    g[act, core, core, act] = -0.5 * np.einsum("ij,uv->uijv", one, d1)
    g[act, core, act, core] = -0.5 * np.einsum("ij,uv->uivj", one, d1)
    g[act, act, act, act] = d2
    return d, g


def pair_indices(nmo: int, ncore: int) -> tuple[np.ndarray, np.ndarray]:
    """The non-redundant rotations (p, q), p in the higher block:
    active-core, external-core, external-active, each block's q fastest."""
    nocc = ncore + NCAS
    core, act, ext = np.arange(ncore), np.arange(ncore, nocc), np.arange(nocc, nmo)
    grids = [
        np.meshgrid(hi, lo, indexing="ij") for hi, lo in ((act, core), (ext, core))
    ]
    grids.append(np.meshgrid(ext, act, indexing="ij"))
    p = np.concatenate([g[0].ravel() for g in grids])
    q = np.concatenate([g[1].ravel() for g in grids])
    return p, q


class Integrals:
    """A set of integrals over the orbitals `c`: the core matrix `hcore`,
    `eri` (`(μν|λσ)`, `n⁴`) and the constant `e_nuc`, plain arrays in one AO
    basis, with the frozen core folded in. Linear in the three, so the same
    class at derivative integrals gives a derivative's explicit part.

    `h` is `hcore` over the orbitals; `coulomb[p, m, s, t]` is `(pm|st)` and
    `exchange[p, s, m, t]` is `(ps|mt)`, p, m every orbital, s, t core or
    active; `fc` the core Fock matrix; `e_core`, `h1` and `eri_act` the
    active Hamiltonian."""

    def __init__(self, hcore, eri, e_nuc, c, ncore):
        self.c, self.ncore = c, ncore
        self.nmo = c.shape[1]
        self.nocc = nocc = ncore + NCAS
        occ = c[:, :nocc]
        self.h = c.T @ hcore @ c
        n = c.shape[0]
        half = np.einsum(
            "mnlt,ls->mnst",
            (eri.reshape(-1, n) @ occ).reshape(n, n, n, nocc),
            occ,
            optimize=True,
        )
        self.coulomb = np.einsum("mnst,mp,nq->pqst", half, c, c, optimize=True)
        half = np.einsum(
            "mnlt,ns->mslt",
            (eri.reshape(-1, n) @ occ).reshape(n, n, n, nocc),
            occ,
            optimize=True,
        )
        self.exchange = np.einsum("mslt,mp,lq->psqt", half, c, c, optimize=True)

        core, act = slice(0, ncore), slice(ncore, nocc)
        fc = (
            self.h
            + 2 * np.einsum("pqii->pq", self.coulomb[:, :, core, core])
            - np.einsum("piqi->pq", self.exchange[:, core, :, core])
        )
        self.fc = fc
        self.e_core = float(
            e_nuc + np.trace(self.h[core, core]) + np.trace(fc[core, core])
        )
        self.h1 = fc[act, act]
        self.eri_act = self.coulomb[act, act, act, act]

    def fock(self, d, g) -> np.ndarray:
        """`F_pq = Σ_r h_pr D_rq + Σ (pr|st) Γ_qrst`, `nmo × nmo`, zero in
        an external q: `dE = 2 Σ F_pq κ_pq` under C → C (1 + κ), any κ."""
        nocc = self.nocc
        f = np.zeros((self.nmo, self.nmo))
        f[:, :nocc] = self.h[:, :nocc] @ d + np.einsum(
            "prst,qrst->pq", self.coulomb[:, :nocc], g, optimize=True
        )
        return f


class Equations(Integrals):
    """The SA-CASSCF's coupled orbital-CI equations at orbitals `c`.

    `hcore`, `eri`, `e_nuc` and `c` are `Integrals`'. The CI vectors are
    `spin_states`' `KINDS`, by dense diagonalization of each sector at these
    orbitals (so their equations hold to rounding), signed by `signs`
    (label: vector) or `fix_phase`.

    The unknowns, in `matrix`'s order: `κ_pq` for `pairs` (C → C exp κ,
    κ_qp = −κ_pq), then each state's `dc_I` over its whole sector, row major
    (`ci_slices`). The rows are the derivative of `gradient()`, `g_pq =
    2 (F_pq − F_qp)` of the averaged energy, and `2 w_I` times the
    derivative of `(H − E_I) c_I = 0`; the row and column of `c_I` itself
    carry `c_I c_Iᵀ`, so `⟨c_I, dc_I⟩ = 0`, and the rotation among the
    states of one spin is fixed at the state energies. The matrix is
    symmetric at a stationary point."""

    def __init__(self, hcore, eri, e_nuc, c, ncore, weights=WEIGHTS, signs=None):
        from pyscf import fci

        super().__init__(hcore, eri, e_nuc, c, ncore)
        self.weights = np.asarray(weights)
        self.pairs = pair_indices(self.nmo, ncore)
        solver = fci.direct_spin1.FCI()
        self.sectors, self.states = {}, []
        for prefix, s, nelec, groups in KINDS:
            self.sectors[nelec] = soc_harness.sector_matrix(
                self.h1, self.eri_act, nelec
            )
            roots = spin_states.lowest(
                solver, self.h1, self.eri_act, nelec, s * (s + 1), sum(groups)
            )
            for i, (e, ci) in enumerate(roots):
                label = f"{prefix}{i}"
                if signs is not None:
                    overlap = np.sum(ci * signs[label])
                    ci = ci * np.sign(overlap)
                self.states.append((label, s, nelec, e + self.e_core, ci))
        self.energies = np.array([st[3] for st in self.states])
        # Each state's place in the CI part, which follows `pairs`.
        self.ci_slices, start = {}, 0
        for label, _, _, _, ci in self.states:
            self.ci_slices[label] = slice(start, start + ci.size)
            start += ci.size
        self.nci = start
        self.averaged = self.average_densities()

    def pair_density(self, bra, ket, nelec):
        """`occupied_densities` of two CI vectors, symmetrized over bra and
        ket and over the integrals' permutations."""
        from pyscf.fci import direct_spin1

        d1, d2 = direct_spin1.trans_rdm12(bra, ket, NCAS, nelec)
        return occupied_densities(
            float(np.sum(bra * ket)),
            soc_harness.symmetric(d1),
            soc_harness.eightfold(d2),
            self.ncore,
        )

    def average_densities(self):
        d = np.zeros((self.nocc,) * 2)
        g = np.zeros((self.nocc,) * 4)
        for w, (_, _, nelec, _, ci) in zip(self.weights, self.states, strict=True):
            di, gi = self.pair_density(ci, ci, nelec)
            d += w * di
            g += w * gi
        return d, g

    def fock_response(self, d, g) -> np.ndarray:
        """`A[p, q, m, r]` (q, r occupied), with `F'_pq = (κᵀ F)_pq +
        Σ_mr κ_mr A[p, q, m, r]` the change of `fock(d, g)` in the moving
        orbitals under C → C (1 + κ), any κ, at fixed densities."""
        n, o = self.nmo, self.nocc
        out = np.einsum("pm,qr->pqmr", self.h, d)
        j = self.coulomb.reshape(n * n, o * o) @ g.transpose(2, 3, 0, 1).reshape(
            o * o, o * o
        )
        out += j.reshape(n, n, o, o).transpose(0, 2, 1, 3)
        k = self.exchange.transpose(0, 2, 1, 3).reshape(n * n, o * o)
        # Σ_st (ps|mt) Γ_qsrt
        k = k @ g.transpose(1, 3, 0, 2).reshape(o * o, o * o)
        out += 2 * k.reshape(n, n, o, o).transpose(0, 2, 1, 3)
        return out

    def rotation(self, f: np.ndarray) -> np.ndarray:
        """`2 (F_pq − F_qp)` over `pairs`."""
        p, q = self.pairs
        return 2 * (f[p, q] - f[q, p])

    def gradient(self) -> np.ndarray:
        """The averaged energy's derivative by `pairs`' rotations."""
        return self.rotation(self.fock(*self.averaged))

    def kappa(self, x: np.ndarray) -> np.ndarray:
        """`pairs`' amplitudes as the antisymmetric `nmo × nmo` matrix."""
        p, q = self.pairs
        out = np.zeros((self.nmo, self.nmo))
        out[p, q], out[q, p] = x, -x
        return out

    def ci_residuals(self) -> dict:
        """Each state's `‖(H − E_I) c_I‖`."""
        out = {}
        for label, _, nelec, energy, ci in self.states:
            v = ci.ravel()
            r = self.sectors[nelec] @ v - (energy - self.e_core) * v
            out[label] = float(np.linalg.norm(r))
        return out

    def ci_coupling(self) -> dict:
        """`B_I[x, pair] = ⟨x| ∂H/∂κ_pair |c_I⟩`, x every determinant of the
        state's sector (row major), H the whole energy operator."""
        out = {}
        for label, _, nelec, _, ci in self.states:
            rows = []
            for k in range(ci.size):
                unit = np.zeros(ci.size)
                unit[k] = 1.0
                pair = self.pair_density(unit.reshape(ci.shape), ci, nelec)
                rows.append(self.rotation(self.fock(*pair)))
            out[label] = np.array(rows)
        return out

    def orbital_matrix(self) -> np.ndarray:
        """The derivative of `gradient()` by `pairs` at fixed CI vectors."""
        p, q = self.pairs
        n, o = self.nmo, self.nocc
        f = self.fock(*self.averaged)
        a = np.zeros((n, n, n, n))
        a[:, :o, :, :o] = self.fock_response(*self.averaged)
        # (κᵀ F)_pq = Σ_m κ_mp F_mq as an A[p, q, m, r] = δ_rp F_mq.
        index = np.arange(n)
        a[index, :, :, index] += f.T[None, :, :]
        columns = a[:, :, p, q] - a[:, :, q, p]
        return 2 * (columns[p, q] - columns[q, p])

    def matrix(self) -> np.ndarray:
        """The coupled matrix, dense (the class docstring's layout)."""
        npair = self.pairs[0].size
        out = np.zeros((npair + self.nci,) * 2)
        out[:npair, :npair] = self.orbital_matrix()
        coupling = self.ci_coupling()
        for w, (label, _, nelec, energy, ci) in zip(
            self.weights, self.states, strict=True
        ):
            v = ci.ravel()
            at = self.ci_slices[label]
            at = slice(npair + at.start, npair + at.stop)
            b = coupling[label] - np.outer(v, v @ coupling[label])
            h = self.sectors[nelec] - (energy - self.e_core) * np.eye(v.size)
            out[at, at] = 2 * w * (h + np.outer(v, v))
            out[at, :npair] = 2 * w * b
            out[:npair, at] = 2 * w * b.T
        return out

    def newton_step(self) -> np.ndarray:
        """The rotation κ of one Newton step on the coupled equations (the
        CI rows' residual is zero: the vectors are exact here)."""
        g = self.gradient()
        rhs = np.concatenate([-g, np.zeros(self.nci)])
        x = np.linalg.solve(self.matrix(), rhs)[: g.size]
        norm = np.linalg.norm(x)
        return self.kappa(x * min(1.0, NEWTON_STEP / norm))

    def lowest_curvature(self) -> float:
        """The smallest eigenvalue of the orbital Hessian with the CI
        vectors eliminated: positive at a minimum of the averaged energy."""
        m = soc_harness.symmetric(self.matrix())
        npair = self.pairs[0].size
        schur = m[:npair, :npair] - m[:npair, npair:] @ np.linalg.solve(
            m[npair:, npair:], m[npair:, :npair]
        )
        return float(np.linalg.eigvalsh(schur)[0])


def polish(hcore, eri, e_nuc, c, ncore, signs=None) -> tuple[Equations, list]:
    """Newton from `c` until the orbital gradient's norm is under
    `NEWTON_TARGET`, or stops falling once under `BAR_STATIONARY`. Returns
    the last point and the norms along the way."""
    from scipy.linalg import expm

    norms, best = [], None
    for _ in range(NEWTON_MAX):
        eq = Equations(hcore, eri, e_nuc, c, ncore, signs=signs)
        norms.append(float(np.linalg.norm(eq.gradient())))
        if best is not None and best[1] < BAR_STATIONARY and norms[-1] >= best[1]:
            return best[0], norms
        best = eq, norms[-1]
        if norms[-1] < NEWTON_TARGET:
            return eq, norms
        c = c @ expm(eq.newton_step())
    raise RuntimeError(f"the polish did not converge: {norms}")


# ---------------------------------------------------------------------------
# One point.


def orthonormalized(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """`C (Cᵀ S C)^(−1/2)`."""
    e, v = np.linalg.eigh(c.T @ s @ c)
    return c @ (v / np.sqrt(e)) @ v.T


def pyscf_orbitals(mol, hcore) -> tuple[np.ndarray, int, bool]:
    """PySCF's state-averaged optimization from RHF: the orbitals, the core
    count and whether it called itself converged."""
    from pyscf import fci, mcscf, scf

    mf = scf.RHF(mol)
    mf.get_hcore = lambda *_: hcore
    mf.run(conv_tol=1e-12, max_cycle=200)
    assert mf.converged
    mc = mcscf.CASSCF(mf, NCAS, 4)
    solvers = []
    for _, s, nelec, groups in KINDS:
        solver = fci.direct_spin1.FCI(mol)
        solver.spin = nelec[0] - nelec[1]
        solver.nroots = sum(groups)
        if s == 0:
            # M_S = 0 holds the triplets' components too.
            solver = fci.addons.fix_spin_(solver, ss=0)
        solvers.append(solver)
    mcscf.state_average_mix_(mc, solvers, list(WEIGHTS))
    mc.conv_tol, mc.conv_tol_grad = 1e-10, 1e-6
    mc.max_cycle_macro = 100
    mc.kernel()
    return mc.mo_coeff, mc.ncore, bool(mc.converged)


def canonical_orbitals(tree, eq: Equations) -> tuple[np.ndarray, np.ndarray]:
    """`eq`'s orbitals in the reference's convention, and the averaged
    active occupations: the core and external blocks diagonalize the
    averaged Fock matrix `F_c + G[D_active]`, ascending; the active ones the
    averaged active density, descending; every sign `fix_phase`'s. Asserts
    π, n, π* by the p coefficients' out-of-plane share."""
    ncore, nocc = eq.ncore, eq.nocc
    act = slice(ncore, nocc)
    gamma = eq.averaged[0][act, act]
    fock = (
        eq.fc
        + np.einsum("pquv,uv->pq", eq.coulomb[:, :, act, act], gamma)
        - 0.5 * np.einsum("puqv,uv->pq", eq.exchange[:, act, :, act], gamma)
    )
    c = eq.c.copy()
    for block in (slice(0, ncore), slice(nocc, eq.nmo)):
        c[:, block] = c[:, block] @ np.linalg.eigh(fock[block, block])[1]
    occupation, v = np.linalg.eigh(gamma)
    occupation, v = occupation[::-1], v[:, ::-1]
    assert np.diff(occupation).max() < -0.05, occupation
    c[:, act] = c[:, act] @ v
    xyz = tree.mol.atom_coords()
    normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
    normal /= np.linalg.norm(normal)
    shares = [spin_states.p_share(tree.mol, x, normal) for x in c[:, act].T]
    assert np.abs(np.array(shares) - [1.0, 0.0, 1.0]).max() < 1e-6, shares
    return np.array([spin_states.fix_phase(x) for x in c.T]).T, occupation


def followed(eq: Equations, s: np.ndarray, c_ref: np.ndarray) -> np.ndarray:
    """`eq`'s orbitals with each of the core, active and external blocks
    rotated to the maximum overlap with `c_ref`'s (`C_refᵀ S C` symmetric
    positive in the block): along a direction, the derivative inside a
    block is `−½ Cᵀ S^t C`."""
    c = eq.c.copy()
    for block in soc_harness.blocks_of(eq.nmo, eq.ncore):
        left, sigma, right = np.linalg.svd(c[:, block].T @ s @ c_ref[:, block])
        assert sigma.min() > OVERLAP_FLOOR, sigma.min()
        c[:, block] = c[:, block] @ (left @ right)
    return c


def coupling_norms(states, h_act) -> np.ndarray:
    """`s_IJ` of `PAIRS` by Wigner-Eckart from PySCF's operators on the CI
    vectors: `|V| / √2`, `V_k = Σ_pq h^k_pq ⟨T, M = 1| a†_pα a_qβ |S⟩`."""
    from pyscf.fci import addons

    by = {label: (nelec, ci) for label, _, nelec, _, ci in states}
    out = []
    for low, high in PAIRS:
        nk, ket = by[low]
        _, bra = by[high]
        flip = np.zeros((NCAS, NCAS))
        for q in range(NCAS):
            hole = addons.des_b(ket, NCAS, nk, q)
            for p in range(NCAS):
                made = addons.cre_a(hole, NCAS, (nk[0], nk[1] - 1), p)
                flip[p, q] = np.sum(bra * made)
        v = [np.sum(hk * flip) for hk in h_act]
        out.append(np.linalg.norm(v) / np.sqrt(2))
    return np.array(out)


def spin_orbit(eq: Equations, c_tree, tree, ham, blocks, checks) -> dict:
    """`s_IJ` and the levels of each operator: `coupling_norms`, and the
    eigenvalues of the state energies plus `H^SO` over the sublevels. Both,
    and each state's spin, are checked against `spin_states`' brute force."""
    fock = spin_states.Fock(NCAS)
    sublevels = spin_states.sublevel_vectors(fock, eq.states)
    vectors = [v for _, _, _, v in sublevels]
    for _, s, _, v in sublevels:
        checks.bar("<S²> = S(S+1)", abs(v @ fock.s2(v) - s * (s + 1)), BAR_SPIN)
    gammas = [[fock.gamma(a, b) for b in vectors] for a in vectors]
    energy = dict(zip([st[0] for st in eq.states], eq.energies, strict=True))
    diagonal = np.diag([energy[sub[0]] - eq.e_core for sub in sublevels])
    owner = np.array([sub[0] for sub in sublevels])
    act = c_tree[:, eq.ncore : eq.nocc]
    out = {"soc": {}, "levels": {}}
    for op, h_ao in operators(tree, ham, blocks).items():
        h_act = tuple(act.T @ hk @ act for hk in h_ao)
        soc = coupling_norms(eq.states, h_act)
        hso = spin_states.hso_matrix(gammas, h_act)
        levels = np.linalg.eigvalsh(diagonal + hso) + eq.e_core
        brute = spin_states.so_matrix(
            fock, vectors, eq.h1, eq.eri_act, eq.e_core, h_act, gammas=gammas
        )
        brute_soc = [
            np.linalg.norm(brute[np.ix_(owner == a, owner == b)]) for a, b in PAIRS
        ]
        checks.bar(
            "s_IJ vs so_matrix, of the largest",
            np.abs(soc - brute_soc).max() / np.abs(soc).max(),
            BAR_BRUTE,
        )
        checks.bar(
            "levels vs so_matrix, hartree",
            np.abs(levels - spin_states.so_levels(brute, eq.e_core)).max(),
            BAR_BRUTE,
        )
        out["soc"][op], out["levels"][op] = soc, levels
    return out


def point(tree, ham: str, blocks, checks, ref: dict | None = None) -> dict:
    """The converged point at `tree`'s geometry: from PySCF's optimizer in
    the reference's convention (`ref` None), else from `ref`'s orbitals,
    orthonormalized here, followed by overlap. `c` is in PySCF's AO basis,
    `c_tree` in the tree's; `eq` holds the equations at these orbitals."""
    mol = tree.mol
    s = mol.intor("int1e_ovlp")
    ints = core_hamiltonian(tree, ham), repulsion(mol), mol.energy_nuc()
    extra = {}
    if ref is None:
        start, ncore, converged = pyscf_orbitals(mol, ints[0])
        eq, norms = polish(*ints, start, ncore)
        c, occupation = canonical_orbitals(tree, eq)
        extra = {"occupation": occupation, "pyscf_converged": converged}
    else:
        ncore = ref["eq"].ncore
        eq, norms = polish(*ints, orthonormalized(ref["c"], s), ncore, ref["ci"])
        c = followed(eq, s, ref["c"])
    eq = Equations(*ints, c, ncore, signs=None if ref is None else ref["ci"])
    ci = {st[0]: st[4] for st in eq.states}
    if ref is not None:
        for label, v in ci.items():
            assert np.sum(v * ref["ci"][label]) > OVERLAP_FLOOR, label
    checks.bar("orbital gradient's norm", np.linalg.norm(eq.gradient()), BAR_STATIONARY)
    checks.bar("CI residual's norm", max(eq.ci_residuals().values()), BAR_STATIONARY)
    c_tree = spin_states.coefficients_to_tree(tree, c)
    return {
        "tree": tree,
        "c": c,
        "c_tree": c_tree,
        "eq": eq,
        "ci": ci,
        "energies": eq.energies,
        "newton": norms,
        **extra,
        **spin_orbit(eq, c_tree, tree, ham, blocks, checks),
    }


def committed_point(name: str, ham: str) -> dict:
    """The reference point from its committed orbitals, with no optimizer:
    `tree`, `c` (PySCF's AO basis), `eq`, `ci`. For `sa_response.py`."""
    tree = common.mole(name, "contracted")
    meta = common.load_json(f"{OUT}/{name}_{ham}.json")
    stem = common.DATA / OUT / f"{name}_{ham}"
    c_tree = np.load(f"{stem}_mo_coeff.npy")
    c = np.zeros_like(c_tree)
    c[tree.order] = c_tree * tree.norms[:, None]
    labels = [st["label"] for st in meta["states"]]
    signs = {label: np.load(f"{stem}_ci_{label}.npy") for label in labels}
    eq = Equations(
        core_hamiltonian(tree, ham),
        repulsion(tree.mol),
        tree.mol.energy_nuc(),
        c,
        meta["ncore"],
        signs=signs,
    )
    return {"tree": tree, "c": c, "eq": eq, "ci": {st[0]: st[4] for st in eq.states}}


def linearization(ref: dict, ham: str) -> float:
    """`Equations.fock_response` at a seeded general κ (symmetric part
    included, which the overlap's response needs) against the Richardson
    difference of `fock` under C → C (1 + tκ), relative. `F` is quartic in
    t, so the difference is exact but for rounding."""
    eq, tree = ref["eq"], ref["tree"]
    d, g = eq.averaged
    kappa = np.random.default_rng(soc_harness.SEED).standard_normal((eq.nmo,) * 2)
    kappa /= np.linalg.norm(kappa)
    want = kappa.T @ eq.fock(d, g)
    want[:, : eq.nocc] += np.einsum(
        "mr,pqmr->pq", kappa[:, : eq.nocc], eq.fock_response(d, g), optimize=True
    )
    ints = core_hamiltonian(tree, ham), repulsion(tree.mol), 0.0
    at = {}
    for h in STEPS:
        for t in (10 * h, -10 * h):
            moved = eq.c @ (np.eye(eq.nmo) + t * kappa)
            at[t / 10] = Integrals(*ints, moved, eq.ncore).fock(d, g)
    got = soc_harness.richardson(at)[0] / 10
    return float(np.abs(got - want).max() / np.abs(want).max())


# ---------------------------------------------------------------------------
# PySCF's state gradients, and the totals.


def state_gradients(ref: dict) -> np.ndarray:
    """PySCF's `state_average_mix` nuclear gradient of every state at the
    nonrelativistic point `ref`, `(nstates, 3 natm)`."""
    from pyscf import fci, mcscf, scf

    eq, mol = ref["eq"], ref["tree"].mol
    out = []
    mf = scf.RHF(mol).run()
    mc = mcscf.CASSCF(mf, NCAS, 4)
    solvers = []
    for _, _, nelec, groups in KINDS:
        solver = fci.direct_spin1.FCI(mol)
        solver.spin = nelec[0] - nelec[1]
        solver.nroots = sum(groups)
        solvers.append(solver)
    mcscf.state_average_mix_(mc, solvers, list(WEIGHTS))
    mc.mo_coeff = ref["c"]
    mc.ci = [st[4] for st in eq.states]
    mc.fcisolver.e_states = eq.energies
    mc.e_tot = float(WEIGHTS @ eq.energies)
    mc.converged = True
    for k in range(NSTATES):
        grad = mc.nuc_grad_method()
        grad.conv_rtol, grad.conv_atol, grad.max_cycle = 1e-11, 1e-13, 500
        out.append(np.asarray(grad.kernel(state=k)).ravel())
        assert grad.converged, k
    return np.array(out)


def level_sets(levels: np.ndarray) -> list[list[int]]:
    """The levels' indices cut into degenerate sets."""
    out = [[0]]
    for k in range(1, len(levels)):
        if levels[k] - levels[k - 1] < DEGENERATE:
            out[-1].append(k)
        else:
            out.append([k])
    return out


def totals(p: dict, sets: dict) -> dict:
    """Every differenced quantity of a point, by its file's suffix."""
    out = {"denergies": p["energies"], "dmo": p["c_tree"]}
    out.update({f"dci_{label}": ci for label, ci in p["ci"].items()})
    for op, soc in p["soc"].items():
        out[f"{op}_dsoc"] = soc
        out[f"{op}_dlevels"] = np.array([p["levels"][op][s].sum() for s in sets[op]])
    return out


def build(name: str, ham: str, checks) -> tuple[dict, dict]:
    """Every array (path: value) and the JSON of `name` under `ham`."""
    t0 = time.perf_counter()
    tree = common.mole(name, "contracted")
    blocks = fixed_blocks(tree, ham)
    ref = point(tree, ham, blocks, checks)
    eq = ref["eq"]
    m = eq.matrix()
    checks.bar(
        "coupled matrix vs its transpose, of the largest",
        np.abs(m - m.T).max() / np.abs(m).max(),
        BAR_SYMMETRY,
    )
    checks.bar(
        "fock_response at a random κ, of the largest",
        linearization(ref, ham),
        BAR_LINEAR,
    )
    curvature = eq.lowest_curvature()
    assert curvature > 0, "the point is not a minimum of the averaged energy"
    print(
        f"{name} {ham}: nao {tree.nao}, PySCF converged {ref['pyscf_converged']}, "
        f"Newton {' '.join(f'{x:.1e}' for x in ref['newton'])}, lowest curvature "
        f"{curvature:.3f}, occupations {np.round(ref['occupation'], 4)}, "
        f"{time.perf_counter() - t0:.1f} s",
        flush=True,
    )
    for op in HAMILTONIANS[ham]:
        gaps = np.diff(ref["levels"][op])
        cm = ref["soc"][op] * x2c_amfi.HARTREE_TO_CM
        print(f"  {op}: s_IJ {np.round(cm, 4)} cm^-1, level gaps {gaps}")
    pre = f"{OUT}/{name}_{ham}"
    coords = tree.mol.atom_coords()
    dirs = soc_harness.directions(coords)
    arrays = {
        f"{OUT}/{name}_directions": dirs,
        f"{pre}_mo_coeff": ref["c_tree"],
        f"{pre}_energies": ref["energies"],
    }
    for label, ci in ref["ci"].items():
        arrays[f"{pre}_ci_{label}"] = ci
    for op in HAMILTONIANS[ham]:
        arrays[f"{pre}_{op}_soc"] = ref["soc"][op]
        arrays[f"{pre}_{op}_levels"] = ref["levels"][op]
    sets = {op: level_sets(ref["levels"][op]) for op in HAMILTONIANS[ham]}

    found = []
    for k in range(NDIRECTIONS):
        at = {}
        for h in (CHECK_STEP, *STEPS):
            for t in (h, -h):
                step = t * dirs[:, k].reshape(-1, 3)
                moved = soc_harness.displaced(tree, coords + step)
                at[t] = totals(point(moved, ham, blocks, checks, ref), sets)
        for key in at[STEPS[0]]:
            values = {t: v[key] for t, v in at.items()}
            total, _ = soc_harness.richardson(values)
            coarse, _ = soc_harness.richardson(values, scale=2)
            # Zero by symmetry, up to the difference's rounding: written as 0.
            vanishes = np.abs(total).max() < ZERO_FLOOR
            arrays[f"{pre}_d{k}_{key}"] = np.zeros_like(total) if vanishes else total
            kind = next(x for x in DIFFERENCED if x in key)
            checks.bar(
                f"two Richardson steps, {ham}: {kind}",
                soc_harness.response_error(coarse, total),
                BAR_STEPS,
            )
        found.append(arrays[f"{pre}_d{k}_denergies"])
    if ham == "nr":
        want = state_gradients(ref) @ dirs
        got = np.array(found).T
        checks.bar(
            "dE_I/dt vs PySCF's gradient, of the largest",
            np.abs(got - want).max() / np.abs(want).max(),
            BAR_GRADIENT,
        )
    print(f"{name} {ham}: total {time.perf_counter() - t0:.1f} s", flush=True)
    meta = {
        "molecule": name,
        "hamiltonian": ham,
        "basis": common.BASIS_NAME,
        "contraction": "contracted",
        "method": "SA-CASSCF(4,3), equal weights over two singlets and two triplets",
        "nao": tree.nao,
        "nmo": eq.nmo,
        "ncore": eq.ncore,
        "ncas": NCAS,
        "active": spin_states.ACTIVE["carbonyl"],
        "occupations": [float(x) for x in ref["occupation"]],
        "weights": [float(w) for w in WEIGHTS],
        "e_core": eq.e_core,
        "e_nuc": float(tree.mol.energy_nuc()),
        "states": [
            {
                "label": label,
                "S": s,
                "nelec": list(nelec),
                "energy": float(energy),
                "shape": list(ci.shape),
            }
            for label, s, nelec, energy, ci in eq.states
        ],
        "sublevels": [
            {"state": label, "S": s, "M": s - k}
            for label, s, _, _, _ in eq.states
            for k in range(2 * s + 1)
        ],
        "pairs": [list(p) for p in PAIRS],
        "operators": list(HAMILTONIANS[ham]),
        "level_sets": sets,
        "directions": NDIRECTIONS,
        "seed": soc_harness.SEED,
        "steps": list(STEPS),
        "check_step": CHECK_STEP,
    }
    return arrays, meta


def staleness(path: str, value: np.ndarray) -> float:
    """The committed `path`'s largest difference from `value`, of the
    larger of the array's largest element and `ZERO_FLOOR`; infinite when
    it is missing or misshapen."""
    file = common.DATA / f"{path}.npy"
    if not file.exists():
        return np.inf
    committed = np.load(file)
    if committed.shape != np.shape(value):
        return np.inf
    scale = max(float(np.abs(value).max()), ZERO_FLOOR)
    return float(np.abs(committed - value).max()) / scale


def main() -> int:
    from pyscf import lib
    from pyscf.lib import param

    assert float(param.LIGHT_SPEED) == common.light_speed()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; assert the bars and that the committed files are current",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    checks = soc_harness.Checks()
    arrays, metas = {}, {}
    # One thread in PySCF's own loops, as `spin_states` (repeatable, and
    # faster on these small sectors); BLAS keeps its own.
    with lib.with_omp_threads(1):
        for name in CASES:
            for ham in HAMILTONIANS:
                a, m = build(name, ham, checks)
                arrays.update(a)
                metas[f"{OUT}/{name}_{ham}.json"] = m
    written = 0
    for path, value in arrays.items():
        stale = staleness(path, value)
        if args.check:
            what = "totals" if re.search(r"_d\d_", path) else "point"
            checks.bar(f"committed {what} vs recomputation", stale, BAR_STALE)
        elif stale > BAR_STALE:
            common.save(path, value)
            written += 1
    for path, value in metas.items():
        current = (common.DATA / path).exists() and spin_states.json_close(
            common.load_json(path), value
        )
        if args.check and not current:
            checks.failures.append(f"stale: {path}")
        elif not args.check and not current:
            common.write_json(path, value)
            written += 1
    if not args.check:
        print(f"wrote {written} of {len(arrays) + len(metas)} files")
    checks.report()
    print(f"total: {time.perf_counter() - start:.2f} s")
    if checks.failures:
        for failure in checks.failures:
            print(f"FAIL {failure}", file=sys.stderr)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
