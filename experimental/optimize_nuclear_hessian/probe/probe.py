#!/usr/bin/env python3
"""How many exact fp64 products a coordinate the DF-RHF Hessian's CPHF needs
when its sweeps run on a cheap inner operator (#3188).

A host probe, no card. PySCF's DF-RHF over this tree's cc-pVDZ and
cc-pVDZ-JKFIT JSON (`data/basis`, `data/aux_basis`), on benzene and gly5
(`tests/data/*.xyz`). The system is the tree's (`docs/hessian.md`, "The
equations" and "The CPHF's product from the MO store"):

    (M U)_ai = (ε_a − ε_i) U_ai + (A U)_ai,
    A_ai,bj  = 4 (ai|bj) − (ab|ij) − (aj|bi),
    B^x_ai   = −F^(x)_ai + ε_i S^x_ai + G(D_S^x)_ai,

the MO blocks `(ij|Q)`, `(ai|Q)`, `(ab|Q)` from PySCF's fitted tensor, one
right-hand side a nuclear coordinate, every column stopped at 1e-6 on its
recurrence residual's norm and dropping out of the sweeps once stopped.

The rows:

- **baseline**: the tree's lockstep PCG from U = 0, preconditioner
  `(ε_a − ε_i)⁻¹`, Fletcher-Reeves β (`recipes/gpu/src/pcg.rs`).
- **outer**: flexible PCG on the exact operator, Polak-Ribière β, its
  preconditioner an approximate solve with an inner operator (an `Inner`):
  1, diagonal + exact Coulomb by Woodbury; 2, the exact operator in fp32;
  3, the exchange kept for the Pipek-Mezey pairs at or past τ, in fp64 and
  fp32 (#3339); 4, operator 1 preconditioning operator 2's and operator
  3's inner solves (#3339), the latter at operator 3's leading row on gly5.

An exact fp64 product is counted for every active column of every outer
sweep and for the closing true residual's product over every column. An
`Inner` counts its own work in the `Count` it is handed; neither the outer
loop nor the counting changes with the operator.

How the products are computed is not what is counted. The probe forms the
explicit `A` once (`(n_vir n_occ)²` doubles, 4.6 GB at gly5) and its fp32
cast, so a product is one gemm; the flops reported are the page's counts
for the tree's products: a store product's `n_aux (n_vir² n_occ + 3 n_vir
n_occ²)` multiply-adds a column, fp64 or fp32 by the product's precision.

    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 uv run --group tools \\
        python experimental/optimize_nuclear_hessian/probe/probe.py

It prints each row and writes `probe.json` beside itself. `--cache DIR`
keeps PySCF's DF Fock derivative (`make_h1`, most of gly5's run) a molecule
there, read on the next run.
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "8")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402
from pyscf import gto, lib, lo, scf  # noqa: E402
from pyscf.df.hessian import rhf as df_rhf_hessian  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "emit"))
from scf_reference import pyscf_basis  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
MOLECULES = {"benzene": "benzene.xyz", "gly5": "gly5.xyz"}
# The tree's `[scf.response]` defaults: tolerance 1e-6 (#2484), 100 sweeps.
TOLERANCE = 1e-6
MAX_SWEEPS = 100
# Operator 2's inner stopping rule, a column: 1e-2 of the outer residual's norm.
INNER_RELATIVE = 1e-2
# The fp32-to-fp64 rate ratios the fp64-equivalent flops are read at:
# A100, H100 and GH200; the RTX 3080.
RATIOS = (2, 64)
# Operator 3's pair thresholds: 1e-4, 1e-5 and `docs/hessian.md`'s measured
# point for `cross_pair_threshold`, 3.2e-6.
TAUS = (1e-4, 1e-5, 3.2e-6)


@dataclass
class Count:
    """What a solve spent: product-columns and multiply-adds by precision."""

    exact: int = 0  # the outer's fp64 product-columns, the closing one's in
    inner: dict = field(default_factory=lambda: {"fp64": 0, "fp32": 0})
    flops: dict = field(default_factory=lambda: {"fp64": 0.0, "fp32": 0.0})


class System:
    """The CPHF of one molecule: the exact operator, the right-hand sides and
    the page's counts at its sizes."""

    def __init__(self, name: str, xyz: pathlib.Path, cache: pathlib.Path | None):
        t0 = time.perf_counter()
        self.cache = cache
        lines = xyz.read_text().splitlines()
        symbols = {line.split()[0] for line in lines[2 : 2 + int(lines[0])]}
        mol = gto.M(
            atom=str(xyz),
            basis=pyscf_basis("cc-pVDZ.json", symbols),
            cart=False,
            verbose=0,
        )
        auxbasis = pyscf_basis("../aux_basis/cc-pVDZ-JKFIT.json", symbols)
        mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
        mf.conv_tol = 1e-11
        mf.conv_tol_grad = 1e-8
        mf.max_cycle = 200
        mf.kernel()
        assert mf.converged, f"{name}: the DF-RHF did not converge"
        self.name, self.mol, self.mf = name, mol, mf
        t_scf = time.perf_counter() - t0

        c, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
        co, cv = c[:, occ > 0], c[:, occ == 0]
        self.no, self.nv = co.shape[1], cv.shape[1]
        self.n = self.no * self.nv
        self.eo, self.ev = e[occ > 0], e[occ == 0]
        # Index a * n_occ + i throughout.
        self.gaps = (self.ev[:, None] - self.eo[None, :]).ravel()

        t0 = time.perf_counter()
        cderi = np.asarray(mf.with_df._cderi)
        self.naux = cderi.shape[0]
        nao = mol.nao
        vv = np.empty((self.naux, self.nv, self.nv))
        oo = np.empty((self.naux, self.no, self.no))
        ov = np.empty((self.naux, self.nv, self.no))
        for q0 in range(0, self.naux, 128):
            q1 = min(q0 + 128, self.naux)
            block = lib.unpack_tril(cderi[q0:q1]).reshape(q1 - q0, nao, nao)
            vv[q0:q1] = np.einsum("pa,Qpq,qb->Qab", cv, block, cv, optimize=True)
            oo[q0:q1] = np.einsum("pi,Qpq,qj->Qij", co, block, co, optimize=True)
            ov[q0:q1] = np.einsum("pa,Qpq,qi->Qai", cv, block, co, optimize=True)
        del cderi
        self.b_ov = ov.reshape(self.naux, self.n)
        self.co = co
        t_blocks = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.a64 = self._explicit(vv, oo)
        del vv, oo
        self.a32 = self.a64.astype(np.float32)
        t_explicit = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.rhs = self._rhs(co, cv)
        # The dipole's three right-hand sides, `−μ_c,vo`, which the tree's
        # gly5 run at 1e-6 solved beside the coordinates (#2484).
        r = mol.intor("int1e_r", comp=3)
        self.dipole = np.stack([-(cv.T @ r[c] @ co).ravel() for c in range(3)], -1)
        t_rhs = time.perf_counter() - t0

        nv, no, naux = self.nv, self.no, self.naux
        # The page's counts (`docs/hessian.md`, "The CPHF's product from the
        # MO store"), multiply-adds a column.
        self.store_product = naux * (nv * nv * no + 3 * nv * no * no)
        self.triangle_product = self.n * self.n
        self.woodbury_apply = 2 * naux * self.n
        self.timing = {
            "scf": t_scf,
            "mo_blocks": t_blocks,
            "explicit_A": t_explicit,
            "rhs": t_rhs,
        }

    def _explicit(self, vv: np.ndarray, oo: np.ndarray) -> np.ndarray:
        """`A_ai,bj = 4 (ai|bj) − (ab|ij) − (aj|bi)`, `n × n`, fp64."""
        nv, no, n = self.nv, self.no, self.n
        coulomb = (self.b_ov.T @ self.b_ov).reshape(nv, no, nv, no)
        a = 4.0 * coulomb - coulomb.transpose(0, 3, 2, 1)
        del coulomb
        oo_flat = oo.reshape(self.naux, no * no)
        step = max(1, 2**27 // (nv * no * no))
        for a0 in range(0, nv, step):
            a1 = min(a0 + step, nv)
            # (ab|ij) at [a, b, i, j], laid as [a, i, b, j].
            abij = (vv[:, a0:a1, :].reshape(self.naux, -1).T @ oo_flat).reshape(
                a1 - a0, nv, no, no
            )
            a[a0:a1] -= abij.transpose(0, 2, 1, 3)
        return a.reshape(n, n)

    def _rhs(self, co: np.ndarray, cv: np.ndarray) -> np.ndarray:
        """`B^x`, `n × 3 n_atom`, from PySCF's DF Fock derivative `h1ao`."""
        mol, mf = self.mol, self.mf
        # PySCF's DF Fock derivative in the AO basis, which no MO phase
        # reaches: read from `--cache` when an earlier run wrote it there.
        path = self.cache / f"{self.name}_h1ao.npy" if self.cache else None
        if path is not None and path.exists():
            h1ao = np.load(path)
        else:
            hessian = df_rhf_hessian.Hessian(mf)
            h1ao = np.asarray(hessian.make_h1(mf.mo_coeff, mf.mo_occ))
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, h1ao)
        s1a = -mol.intor("int1e_ipovlp", comp=3)
        slices = mol.aoslice_by_atom()
        columns, dms = [], []
        for atom in range(mol.natm):
            p0, p1 = slices[atom][2:]
            s1 = np.zeros((3, mol.nao, mol.nao))
            s1[:, p0:p1] += s1a[:, p0:p1]
            s1[:, :, p0:p1] += s1a[:, p0:p1].transpose(0, 2, 1)
            for k in range(3):
                f_vo = cv.T @ h1ao[atom][k] @ co
                s_vo = cv.T @ s1[k] @ co
                s_oo = co.T @ s1[k] @ co
                columns.append(-f_vo + s_vo * self.eo[None, :])
                dms.append(2.0 * co @ s_oo @ co.T)
        vj, vk = mf.get_jk(mol, np.asarray(dms), hermi=1)
        g = vj - 0.5 * vk
        b = np.stack([col + cv.T @ g[x] @ co for x, col in enumerate(columns)], axis=-1)
        return b.reshape(self.n, -1)

    def exact(self, u: np.ndarray, count: Count) -> np.ndarray:
        """`M U` in fp64, counted as the outer's exact product-columns."""
        count.exact += u.shape[1]
        count.flops["fp64"] += u.shape[1] * self.store_product
        return self.gaps[:, None] * u + self.a64 @ u


def pcg(apply, precondition, b, tolerance, flexible, dtype=np.float64):
    """The lockstep PCG from x = 0 over b's columns: each column stops once
    its recurrence residual's norm is at or under its `tolerance`, and is
    never read again. `flexible` takes the Polak-Ribière β, for a
    preconditioner that varies a sweep; else Fletcher-Reeves, the tree's.
    Returns x, the sweeps run (the products) and the recurrence's norms."""
    b = b.astype(dtype)
    k = b.shape[1]
    tolerance = np.broadcast_to(np.asarray(tolerance, dtype=np.float64), (k,))
    x = np.zeros_like(b)
    r = b.copy()
    norm = np.linalg.norm(r, axis=0).astype(np.float64)
    active = np.flatnonzero(norm > tolerance)
    s = np.zeros_like(b)
    p = np.zeros_like(b)
    if active.size:
        s[:, active] = precondition(r[:, active], active)
        p[:, active] = s[:, active]
    rs = np.einsum("ij,ij->j", r, s)
    sweeps = 0
    while active.size:
        if sweeps == MAX_SWEEPS:
            raise RuntimeError(
                f"{active.size} columns above the tolerance after {sweeps} sweeps,"
                f" the largest |r| {norm[active].max():.3e}"
            )
        sweeps += 1
        ap = apply(p[:, active])
        curvature = np.einsum("ij,ij->j", p[:, active], ap)
        if np.any(curvature <= 0):
            raise RuntimeError(f"p·Ap <= 0 at sweep {sweeps}: an unstable reference")
        alpha = (rs[active] / curvature).astype(dtype)
        x[:, active] += alpha * p[:, active]
        r_old = r[:, active].copy()
        r[:, active] -= alpha * ap
        norm[active] = np.linalg.norm(r[:, active], axis=0)
        going = active[norm[active] > tolerance[active]]
        if going.size:
            s[:, going] = precondition(r[:, going], going)
            rs_new = np.einsum("ij,ij->j", r[:, going], s[:, going])
            if flexible:
                where = np.searchsorted(active, going)
                change = r[:, going] - r_old[:, where]
                beta = np.einsum("ij,ij->j", change, s[:, going]) / rs[going]
            else:
                beta = rs_new / rs[going]
            p[:, going] = s[:, going] + beta.astype(dtype) * p[:, going]
            rs[going] = rs_new
        active = going
    return x, sweeps, norm


class Inner:
    """An inner operator: an approximate solve of `M z = r` a column, the
    outer's preconditioner. `build` is called once a system and counts its
    one-off work; `solve` counts its own in the `Count` handed to it."""

    name = ""

    def build(self, system: System, count: Count) -> None:
        self.system = system

    def solve(self, r: np.ndarray, columns: np.ndarray, count: Count) -> np.ndarray:
        raise NotImplementedError


class Diagonal(Inner):
    """`(ε_a − ε_i)⁻¹`: the baseline's preconditioner, no product."""

    name = "diagonal"

    def solve(self, r, columns, count):
        return r / self.system.gaps[:, None].astype(r.dtype)


class Woodbury(Inner):
    """Operator 1: `P = D + 4 Bᵀ B`, B the `(ai|Q)` block, inverted exactly:
    `P⁻¹ = D⁻¹ − D⁻¹ Bᵀ (¼ I + B D⁻¹ Bᵀ)⁻¹ B D⁻¹`, one `n_aux` Cholesky a run."""

    name = "1: diagonal + exact Coulomb (Woodbury)"

    def build(self, system, count):
        super().build(system, count)
        b, d = system.b_ov, system.gaps
        core = (b / d[None, :]) @ b.T
        core[np.diag_indices_from(core)] += 0.25
        self.factor = scipy.linalg.cho_factor(core, lower=True)
        naux = system.naux
        count.flops["fp64"] += naux * naux * system.n + naux**3 / 3

    def solve(self, r, columns, count):
        system = self.system
        k = r.shape[1]
        count.inner["fp64"] += k
        count.flops["fp64"] += k * system.woodbury_apply
        dr = r / system.gaps[:, None]
        t = scipy.linalg.cho_solve(self.factor, system.b_ov @ dr)
        return dr - (system.b_ov.T @ t) / system.gaps[:, None]


class Fp32Exact(Inner):
    """Operator 2: the exact operator in fp32, solved by the baseline's PCG
    in fp32 to `INNER_RELATIVE` of the outer residual's norm, a column."""

    name = "2: exact operator in fp32"

    def build(self, system, count):
        super().build(system, count)
        self.gaps32 = system.gaps.astype(np.float32)

    def solve(self, r, columns, count):
        system = self.system

        def apply(u):
            count.inner["fp32"] += u.shape[1]
            count.flops["fp32"] += u.shape[1] * system.store_product
            return self.gaps32[:, None] * u + system.a32 @ u

        def diagonal(u, _):
            return u / self.gaps32[:, None]

        tolerance = INNER_RELATIVE * np.linalg.norm(r, axis=0)
        z, _, _ = pcg(apply, diagonal, r, tolerance, False, np.float32)
        return z.astype(np.float64)


class Localized:
    """The occupied orbitals by Pipek-Mezey (Mulliken populations, as
    `df_hessian`'s), once a system: the rotation `U` (`C_o U`), the fitted
    pair norms `‖L⁻¹ (ij|P)‖` and the exchange `K_ai,bj = (ab|ij) + (aj|bi)`
    in those orbitals, laid `[a, i, b, j]`, `n × n`, fp64. The exchange is
    `4 (ai|bj) − A` turned by `U` on both occupied indices; Coulomb's term
    is invariant under it."""

    def __init__(self, system: System):
        t0 = time.perf_counter()
        nv, no = system.nv, system.no
        pm = lo.PM(system.mol, system.co)
        pm.pop_method = "mulliken"
        co_loc = pm.kernel()
        # C_o U = C_o_loc, U orthogonal.
        self.u = system.co.T @ system.mf.get_ovlp() @ co_loc
        cderi = np.asarray(system.mf.with_df._cderi)
        nao = system.mol.nao
        norms = np.zeros((no, no))
        for q0 in range(0, system.naux, 128):
            q1 = min(q0 + 128, system.naux)
            block = lib.unpack_tril(cderi[q0:q1]).reshape(q1 - q0, nao, nao)
            oo = np.einsum("pi,Qpq,qj->Qij", co_loc, block, co_loc, optimize=True)
            norms += np.einsum("Qij,Qij->ij", oo, oo)
        del cderi
        self.norms = np.sqrt(norms)
        exchange = system.b_ov.T @ system.b_ov
        exchange *= 4.0
        exchange -= system.a64
        self.exchange = turn(exchange, self.u.T, nv, no)
        del exchange
        self.seconds = time.perf_counter() - t0
        print(
            f"  localized: Pipek-Mezey and the exchange turned {self.seconds:.1f} s",
            flush=True,
        )


def turn(x: np.ndarray, u: np.ndarray, nv: int, no: int) -> np.ndarray:
    """`Σ_kl u_ik x_ak,bl u_jl`: an `n × n` matrix indexed `a * n_occ + i`
    turned by `u` on both occupied indices."""
    n = nv * no
    y = (x.reshape(n * nv, no) @ u.T).reshape(nv, no, n)
    return np.matmul(u, y).reshape(n, n)


def localized(system: System) -> Localized:
    if not hasattr(system, "localized"):
        system.localized = Localized(system)
    return system.localized


class InnerPcg(Inner):
    """An inner operator `D + Ã` solved as operator 2: the baseline's PCG in
    the operator's precision, a column stopped at `INNER_RELATIVE` of the
    outer residual's norm. Its preconditioner is the diagonal, or under
    operator 4 operator 1's Woodbury inverse in the same precision. A
    subclass sets `matrix` (Ã, in `dtype`) and `product` (its multiply-adds
    a column) in `build`. A Woodbury application counts its multiply-adds
    by precision, not as an inner product-column."""

    dtype = np.float32
    woodbury = False

    def build(self, system, count):
        super().build(system, count)
        self.gaps = system.gaps.astype(self.dtype)
        if self.woodbury:
            b, d = system.b_ov, system.gaps
            core = (b / d[None, :]) @ b.T
            core[np.diag_indices_from(core)] += 0.25
            naux = system.naux
            count.flops["fp64"] += naux * naux * system.n + naux**3 / 3
            self.factor = scipy.linalg.cho_factor(core.astype(self.dtype), lower=True)
            self.b = b.astype(self.dtype)

    def precondition(self, u, count):
        dr = u / self.gaps[:, None]
        if not self.woodbury:
            return dr
        count.flops[precision(self.dtype)] += u.shape[1] * self.system.woodbury_apply
        t = scipy.linalg.cho_solve(self.factor, self.b @ dr)
        return (dr - (self.b.T @ t) / self.gaps[:, None]).astype(self.dtype)

    def solve(self, r, columns, count):
        key = precision(self.dtype)

        def apply(u):
            count.inner[key] += u.shape[1]
            count.flops[key] += u.shape[1] * self.product
            return self.gaps[:, None] * u + self.matrix @ u

        tolerance = INNER_RELATIVE * np.linalg.norm(r, axis=0)
        z, _, _ = pcg(
            apply,
            lambda u, _: self.precondition(u, count),
            r,
            tolerance,
            False,
            self.dtype,
        )
        return z.astype(np.float64)


def precision(dtype) -> str:
    return "fp64" if np.dtype(dtype) == np.float64 else "fp32"


class Screened(InnerPcg):
    """Operator 3: in Pipek-Mezey occupied orbitals, the exchange
    `(ab|ij) + (aj|bi)` kept only for the pairs ij whose fitted pair norm
    `‖L⁻¹ (ij|P)‖` is at or past τ, Coulomb's term whole, turned back to the
    canonical orbitals: `Ã = A + U [(1 − kept) ∘ K_loc] Uᵀ`.

    Its product a column is what the kept blocks cost: Coulomb from the
    store, `2 n_aux n_vir n_occ`; the exchange from the kept pairs' explicit
    `n_vir × n_vir` blocks, `n_vir²` an ordered pair; and the turn of the
    column into the localized orbitals and back, `2 n_vir n_occ²`. The
    blocks' build, `2 n_aux n_vir²` an unordered kept pair from the fp64
    store, is counted once in fp64; the localization is not counted."""

    def __init__(self, tau: float, dtype, woodbury: bool = False):
        self.tau, self.dtype, self.woodbury = tau, dtype, woodbury
        label = f"τ {tau:.1e}, {precision(dtype)}"
        self.name = (
            f"4: operator 1 preconditioning operator 3's inner ({label})"
            if woodbury
            else f"3: exchange kept for nearby pairs ({label})"
        )

    def build(self, system, count):
        super().build(system, count)
        loc = localized(system)
        nv, no, n, naux = system.nv, system.no, system.n, system.naux
        kept = loc.norms >= self.tau
        dropped = (~kept).astype(np.float64)
        delta = loc.exchange.reshape(nv, no, nv, no) * dropped[None, :, None, :]
        matrix = turn(delta.reshape(n, n), loc.u, nv, no)
        del delta
        matrix += system.a64
        self.matrix = matrix.astype(self.dtype, copy=False)
        del matrix
        ordered = int(kept.sum())
        unordered = int(np.triu(kept).sum())
        diagonal = int(np.diag(kept).sum())
        self.product = 2 * naux * n + nv * nv * ordered + 2 * nv * no * no
        count.flops["fp64"] += 2 * naux * nv * nv * unordered
        size = np.dtype(self.dtype).itemsize
        self.pairs = {
            "pairs_kept": unordered,
            "pairs": no * (no + 1) // 2,
            "kept_bytes": size
            * ((unordered - diagonal) * nv * nv + diagonal * nv * (nv + 1) // 2),
            "triangle_bytes": size * n * (n + 1) // 2,
        }


class Fp32ExactNested(InnerPcg):
    """Operator 4 over operator 2: the exact operator in fp32, its inner
    solve preconditioned by operator 1's Woodbury inverse in fp32."""

    name = "4: operator 1 preconditioning operator 2's inner"
    woodbury = True

    def build(self, system, count):
        super().build(system, count)
        self.matrix = system.a32
        self.product = system.store_product


def solve(system: System, inner: Inner, baseline: bool, b, tolerance):
    """One row: the outer solve over b's columns, then the closing true
    residual by one exact product over every column."""
    count = Count()
    inner.build(system, count)
    t0 = time.perf_counter()
    x, sweeps, _ = pcg(
        lambda u: system.exact(u, count),
        lambda r, cols: inner.solve(r, cols, count),
        b,
        tolerance,
        flexible=not baseline,
    )
    true = np.linalg.norm(b - system.exact(x, count), axis=0)
    wall = time.perf_counter() - t0
    k = b.shape[1]
    per = {
        "coordinates": k,
        "outer_sweeps": sweeps,
        "exact_fp64_per_coordinate": count.exact / k,
        "inner_fp64_per_coordinate": count.inner["fp64"] / k,
        "inner_fp32_per_coordinate": count.inner["fp32"] / k,
        "gflop_fp64_per_coordinate": count.flops["fp64"] / k / 1e9,
        "gflop_fp32_per_coordinate": count.flops["fp32"] / k / 1e9,
        "largest_true_residual": float(true.max()),
        "wall_s": wall,
    }
    for ratio in RATIOS:
        per[f"gflop_fp64_equivalent_at_{ratio}"] = (
            per["gflop_fp64_per_coordinate"] + per["gflop_fp32_per_coordinate"] / ratio
        )
    return per


TRIANGLE_ROWS = {
    "2: exact operator in fp32": "2 on the fp32 triangle",
    "4: operator 1 preconditioning operator 2's inner": (
        "4 over 2 on the fp32 triangle"
    ),
}


def on_the_triangle(molecule: dict) -> None:
    """Operator 2's rows recounted with their inner product on the explicit
    fp32 triangle (#3027's product, `(n_vir n_occ)²` a column), as operator
    3's is on its kept blocks: the same solves, so the same sweeps, product
    counts and residuals; only the fp32 inner product's multiply-adds
    change, and the triangle's build is counted as operator 3's blocks' is,
    in fp64 once a run, `2 n_aux n_vir²` a pair over every unordered pair
    plus Coulomb's `n_aux n (n + 1) / 2`. Post-processing of a written
    `probe.json` (`--recount`); no solve is run."""
    nv, no, naux = molecule["nvir"], molecule["nocc"], molecule["naux"]
    n, k = nv * no, molecule["coordinates"]
    store = naux * (nv * nv * no + 3 * nv * no * no)
    pairs = no * (no + 1) // 2
    build = (2 * naux * nv * nv * pairs + naux * n * (n + 1) // 2) / k / 1e9
    rows = molecule["rows"]
    for key, name in TRIANGLE_ROWS.items():
        row = dict(rows[key])
        inner = row["inner_fp32_per_coordinate"]
        row["gflop_fp32_per_coordinate"] += inner * (n * n - store) / 1e9
        row["gflop_fp64_per_coordinate"] += build
        row["wall_s"] = None
        for ratio in RATIOS:
            row[f"gflop_fp64_equivalent_at_{ratio}"] = (
                row["gflop_fp64_per_coordinate"]
                + row["gflop_fp32_per_coordinate"] / ratio
            )
        row.update(
            {
                "pairs_kept": pairs,
                "pairs": pairs,
                "kept_bytes": 4 * n * (n + 1) // 2,
                "triangle_bytes": 4 * n * (n + 1) // 2,
            }
        )
        rows[name] = row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--molecules", nargs="+", default=list(MOLECULES))
    parser.add_argument("--out", default=str(HERE / "probe.json"))
    parser.add_argument(
        "--recount",
        action="store_true",
        help="add the triangle's recount to `--out`'s rows and run nothing",
    )
    parser.add_argument(
        "--cache",
        help="a directory for PySCF's DF Fock derivative `h1ao` a molecule,"
        " read when present, else computed and written there",
    )
    args = parser.parse_args()
    if args.recount:
        out = json.loads(pathlib.Path(args.out).read_text())
        for molecule in out.values():
            on_the_triangle(molecule)
        pathlib.Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
        return

    cache = pathlib.Path(args.cache) if args.cache else None
    out = {}
    leading = None
    # gly5 first: operator 4's operator-3 row is read off gly5's.
    for name in sorted(args.molecules, key=lambda m: m != "gly5"):
        system = System(name, ROOT / "tests" / "data" / MOLECULES[name], cache)
        ncoord = system.rhs.shape[1]
        sums = system.rhs.reshape(system.n, -1, 3).sum(axis=1)
        print(
            f"{name}: nao {system.mol.nao} naux {system.naux} nocc {system.no}"
            f" nvir {system.nv}, {ncoord} coordinates; set-up"
            f" {', '.join(f'{k} {v:.1f} s' for k, v in system.timing.items())};"
            f" |Σ_A B| {np.abs(sums).max():.1e} of |B| {np.abs(system.rhs).max():.1e}",
            flush=True,
        )
        rows = {}
        # The page's counts ("What a run measured") reproduced first: at the
        # pre-#2484 1e-10 over the coordinates (benzene 18, gly5 21), and at
        # 1e-6 with the dipole's three columns beside them (gly5 16).
        with_dipole = np.hstack([system.rhs, system.dipole])
        for key, b, tol in (
            ("baseline at 1e-10", system.rhs, 1e-10),
            ("baseline at 1e-6, the dipole's columns too", with_dipole, TOLERANCE),
            ("baseline", system.rhs, TOLERANCE),
        ):
            rows[key] = solve(system, Diagonal(), True, b, tol)
            print(f"  {key}: {rows[key]}", flush=True)
        inners = [Woodbury(), Fp32Exact()]
        inners += [Screened(t, d) for t in TAUS for d in (np.float64, np.float32)]
        inners.append(Fp32ExactNested())
        # Popped, so a row's operator (its matrix) is freed before the next.
        while inners:
            inner = inners.pop(0)
            rows[inner.name] = solve(system, inner, False, system.rhs, TOLERANCE)
            rows[inner.name].update(getattr(inner, "pairs", {}))
            print(f"  {inner.name}: {rows[inner.name]}", flush=True)
            del inner
        # Operator 3 under operator 4 at operator 3's leading row by
        # fp64-equivalent flops at ratio 2 on gly5 (the first molecule when
        # it is run; else this molecule's own).
        if leading is None:
            leading = min(
                ((t, d) for t in TAUS for d in (np.float64, np.float32)),
                key=lambda td: rows[Screened(*td).name]["gflop_fp64_equivalent_at_2"],
            )
        inner = Screened(*leading, woodbury=True)
        rows[inner.name] = solve(system, inner, False, system.rhs, TOLERANCE)
        rows[inner.name].update(inner.pairs)
        print(f"  {inner.name}: {rows[inner.name]}", flush=True)
        del inner
        out[name] = {
            "nao": system.mol.nao,
            "naux": system.naux,
            "nocc": system.no,
            "nvir": system.nv,
            "coordinates": ncoord,
            "setup_s": system.timing,
            "localization_s": system.localized.seconds,
            "operator_4_screened_at": {
                "tau": leading[0],
                "precision": precision(leading[1]),
            },
            "rows": rows,
        }
        on_the_triangle(out[name])
        del system
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
