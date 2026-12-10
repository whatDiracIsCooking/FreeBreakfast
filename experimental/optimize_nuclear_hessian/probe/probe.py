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
  preconditioner an approximate solve with an inner operator (an `Inner`).

An exact fp64 product is counted for every active column of every outer
sweep and for the closing true residual's product over every column. An
`Inner` counts its own work in the `Count` it is handed; #3339 adds its
operators as more `Inner`s, and neither the outer loop nor the counting
changes.

How the products are computed is not what is counted. The probe forms the
explicit `A` once (`(n_vir n_occ)²` doubles, 4.6 GB at gly5) and its fp32
cast, so a product is one gemm; the flops reported are the page's counts
for the tree's products: a store product's `n_aux (n_vir² n_occ + 3 n_vir
n_occ²)` multiply-adds a column, fp64 or fp32 by the product's precision.

    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 uv run --group tools \\
        python experimental/optimize_nuclear_hessian/probe/probe.py

It prints each row and writes `probe.json` beside itself.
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
from pyscf import gto, lib, scf  # noqa: E402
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


@dataclass
class Count:
    """What a solve spent: product-columns and multiply-adds by precision."""

    exact: int = 0  # the outer's fp64 product-columns, the closing one's in
    inner: dict = field(default_factory=lambda: {"fp64": 0, "fp32": 0})
    flops: dict = field(default_factory=lambda: {"fp64": 0.0, "fp32": 0.0})


class System:
    """The CPHF of one molecule: the exact operator, the right-hand sides and
    the page's counts at its sizes."""

    def __init__(self, name: str, xyz: pathlib.Path):
        t0 = time.perf_counter()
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
        hessian = df_rhf_hessian.Hessian(mf)
        h1ao = hessian.make_h1(mf.mo_coeff, mf.mo_occ)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--molecules", nargs="+", default=list(MOLECULES))
    parser.add_argument("--out", default=str(HERE / "probe.json"))
    args = parser.parse_args()

    out = {}
    for name in args.molecules:
        system = System(name, ROOT / "tests" / "data" / MOLECULES[name])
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
        for inner in (Woodbury(), Fp32Exact()):
            rows[inner.name] = solve(system, inner, False, system.rhs, TOLERANCE)
            print(f"  {inner.name}: {rows[inner.name]}", flush=True)
        out[name] = {
            "nao": system.mol.nao,
            "naux": system.naux,
            "nocc": system.no,
            "nvir": system.nv,
            "coordinates": ncoord,
            "setup_s": system.timing,
            "rows": rows,
        }
        del system
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
