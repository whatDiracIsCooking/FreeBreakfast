#!/usr/bin/env python3
"""The DF-RHF cubic force constants' E0 group on water, for fb-steps'
`cubic_response_device` test (`docs/cubic.md`, "The four groups"): the
page's reference implementation, `tests/pytest/test_cubic_formula.py`'s
`group_e0` and `FirstOrder`, evaluated literally on PySCF's converged
quantities instead of the model's:

- C and ε, PySCF's DF-RHF over the tree's cc-pVDZ / cc-pVDZ-JKFIT
  documents (`steps/tests/data/molecule.py`), `conv_tol` 1e-12 and
  `conv_tol_grad` 1e-10;
- S^x, the skeleton F^(x) of the DF Hessian's `make_h1` (auxbasis response
  2) and U^x's vir-occ block from a dense solve of the CPHF, `M U^x = B^x`,
  `B^x = −F^(x)_vo + ε_i S^x_vo + G(D_S^x)_vo`, M over PySCF's DF MO
  integrals (`hessian_response_reference.py`'s `dense_m`);
- the fitted tensor: (mn|P) and (P|Q) and their nuclear derivatives,
  `int3c2e_ip1`, `int3c2e_ip2` and `int2c2e_ip1` over the same sets, all
  carried to the MO basis of C, G(A) = J − ½ K through PySCF's DF `get_jk`.

`FirstOrder` then forms U^x, κ^x, D^x, d^x, c^x and F^[x] by "The first-order
quantities", and `group_e0` the group, `(3 n_atom)³` at
`(x 3 n_atom + y) 3 n_atom + z`. Every quantity is in the MO basis or a
contraction over the aux set, so the group does not depend on either set's
normalization, nor on an orbital's sign.

The skew water is `steps/tests/data/runs/h2o_skew_ccpvdz`'s, the SCF the
test loads. It writes `steps/tests/data/cubic_response_h2o_e0.npy`
('<f8', the tensor flat) and `steps/tests/data/cubic_response.json`: the
case, the CPHF's dense residual and the group's largest element. Before it
writes, it checks the group symmetric under every permutation of its
indices within 1e-10 of its largest element (the reference
implementation's own bar). BLAS and OpenMP are pinned to one thread, so a
rerun writes the same bytes.

    OMP_NUM_THREADS=4 uv run --frozen --group tools python \\
        tools/emit/cubic_response_reference.py
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import df, gto, lib, scf
from pyscf.df.hessian import rhf as df_hessian

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "steps" / "tests" / "data"
FORMULA = ROOT / "tests" / "pytest" / "test_cubic_formula.py"
MANIFEST = DATA / "cubic_response.json"
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
# Bohr: hessian_reference.py's WATER, the fixture h2o_skew_ccpvdz's.
WATER = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
# The group's permutation symmetry, of its largest element.
SYMMETRY_BAR = 1e-10


def module(name: str, path: Path):
    """The file at `path` as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    out = importlib.util.module_from_spec(spec)
    sys.modules[name] = out
    spec.loader.exec_module(out)
    return out


def overlap_derivatives(mol) -> np.ndarray:
    """S^x, (3 n_atom, nao, nao), AO."""
    s1 = -mol.intor("int1e_ipovlp", comp=3)
    out = np.zeros((3 * mol.natm, mol.nao, mol.nao))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        for k in range(3):
            m = np.zeros((mol.nao, mol.nao))
            m[p0:p1] = s1[k, p0:p1]
            out[3 * atom + k] = m + m.T
    return out


def three_center_derivatives(mol, auxmol) -> np.ndarray:
    """∂(mn|P)/∂R_x, (3 n_atom, nao, nao, naux), AO."""
    ip1 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip1", comp=3)
    ip2 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip2", comp=3)
    nao, naux = mol.nao, auxmol.nao
    aux_slices = auxmol.aoslice_by_atom()
    out = np.zeros((3 * mol.natm, nao, nao, naux))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        q0, q1 = aux_slices[atom][2:]
        for k in range(3):
            t = np.zeros((nao, nao, naux))
            t[p0:p1] -= ip1[k, p0:p1]
            t[:, p0:p1] -= ip1[k, p0:p1].transpose(1, 0, 2)
            t[:, :, q0:q1] -= ip2[k, :, :, q0:q1]
            out[3 * atom + k] = t
    return out


def metric_derivatives(mol, auxmol) -> np.ndarray:
    """∂(P|Q)/∂R_x, (3 n_atom, naux, naux)."""
    ip1 = auxmol.intor("int2c2e_ip1", comp=3)
    out = np.zeros((3 * mol.natm, auxmol.nao, auxmol.nao))
    for atom, (_, _, q0, q1) in enumerate(auxmol.aoslice_by_atom()):
        for k in range(3):
            m = np.zeros((auxmol.nao, auxmol.nao))
            m[q0:q1] = -ip1[k, q0:q1]
            out[3 * atom + k] = m + m.T
    return out


def dense_m(mf, nocc: int) -> np.ndarray:
    """M over PySCF's DF MO integrals, (n_vir, n_occ, n_vir, n_occ)."""
    c = mf.mo_coeff
    o, v = c[:, :nocc], c[:, nocc:]
    nv = v.shape[1]
    vovo = mf.with_df.ao2mo((v, o, v, o), compact=False).reshape(nv, nocc, nv, nocc)
    vvoo = mf.with_df.ao2mo((v, v, o, o), compact=False).reshape(nv, nv, nocc, nocc)
    a = 4 * vovo - vvoo.transpose(0, 2, 1, 3) - vovo.transpose(0, 3, 2, 1)
    eps = mf.mo_energy
    a += np.einsum("ab,ij->aibj", np.diag(eps[nocc:]), np.eye(nocc)) - np.einsum(
        "ab,ij->aibj", np.eye(nv), np.diag(eps[:nocc])
    )
    return a


class Point:
    """`test_cubic_formula.Point`'s attributes `FirstOrder` and `group_e0`
    read, at PySCF's converged DF-RHF."""

    def __init__(self, mf, auxmol):
        mol = mf.mol
        c, eps = mf.mo_coeff, mf.mo_energy
        n = mol.nao
        nocc = int((mf.mo_occ > 0).sum())
        o, v = slice(0, nocc), slice(nocc, None)
        self.c, self.eps, self.mf = c, eps, mf
        nx = 3 * mol.natm

        def mo(a):
            return np.einsum("...mn,mp,nq->...pq", a, c, c, optimize=True)

        def mo3(a):
            return np.einsum("...mnP,mp,nq->...pqP", a, c, c, optimize=True)

        t0 = df.incore.aux_e2(mol, auxmol, "int3c2e")
        m0 = auxmol.intor("int2c2e")
        self.t = [mo3(t0), mo3(three_center_derivatives(mol, auxmol))]
        self.m = [m0, metric_derivatives(mol, auxmol)]
        self.s = [np.eye(n), mo(overlap_derivatives(mol))]
        self.minv = np.linalg.inv(m0)
        self.p = np.diag([1.0 if i < nocc else 0.0 for i in range(n)])
        self.dens = 2.0 * self.p
        self.u = np.einsum("pqP,pq->P", self.t[0], self.dens)
        self.d = self.minv @ self.u
        self.ct = np.zeros((n, n, auxmol.nao))
        self.ct[o, o] = np.einsum("ijP,PQ->ijQ", self.t[0][o, o], self.minv)

        hobj = mf.Hessian()
        assert isinstance(hobj, df_hessian.Hessian)
        assert hobj.auxbasis_response == 2
        h1ao = hobj.make_h1(c, mf.mo_occ)
        self.f1 = mo(np.array([h1ao[x // 3][x % 3] for x in range(nx)]))
        s1 = self.s[1]
        d_s = np.zeros_like(s1)
        d_s[:, o, o] = 2.0 * s1[:, o, o]
        gds = np.array([self.g(a) for a in d_s])
        b = -self.f1[:, v, o] + eps[None, None, o] * s1[:, v, o] + gds[:, v, o]
        nv = n - nocc
        m = dense_m(mf, nocc).reshape(nv * nocc, nv * nocc)
        self.uvo = np.linalg.solve(m, b.reshape(nx, -1).T).T.reshape(b.shape)
        residual = b.reshape(nx, -1).T - m @ self.uvo.reshape(nx, -1).T
        self.residual = float(np.abs(residual).max())

    def g(self, a):
        """G(A) = J − ½ K in the MO basis, A an MO matrix."""
        c = self.c
        vj, vk = self.mf.get_jk(self.mf.mol, c @ a @ c.T, hermi=0)
        return c.T @ (vj - 0.5 * vk) @ c

    def response(self):
        """`Point.response`'s F^(x) and U^x's vir-occ block (the rest unread)."""
        return self.f1, None, None, self.uvo


def main() -> None:
    lib.num_threads(1)
    ref = module("molecule_reference", DATA / "molecule.py")
    formula = module("test_cubic_formula", FORMULA)
    symbols = sorted({symbol for symbol, _ in WATER})
    mols = []
    for spec, directory in [(BASIS, "basis"), (AUX_BASIS, "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(gto.M(atom=WATER, basis=basis, unit="Bohr", cart=False, verbose=0))
    mol, auxmol = mols
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    nocc = int((mf.mo_occ > 0).sum())
    nx = 3 * mol.natm
    # The reference implementation's dimensions, its model's replaced.
    formula.N_AO, formula.N_AUX, formula.N_OCC, formula.N_X = (
        mol.nao,
        auxmol.nao,
        nocc,
        nx,
    )
    formula.OCC, formula.VIR = slice(0, nocc), slice(nocc, None)
    start = time.perf_counter()
    pt = Point(mf, auxmol)
    fo = formula.FirstOrder(pt)
    e0 = formula.group_e0(pt, fo)
    largest = float(np.abs(e0).max())
    asymmetry = max(
        float(np.abs(e0 - np.transpose(e0, p)).max())
        for p in itertools.permutations(range(3))
    )
    print(
        f"h2o: nao {mol.nao}, naux {auxmol.nao}, nocc {nocc}, CPHF residual "
        f"{pt.residual:.1e}, max |E0| {largest:.6e}, asymmetry {asymmetry:.1e} "
        f"({time.perf_counter() - start:.0f} s)"
    )
    assert asymmetry <= SYMMETRY_BAR * largest, asymmetry
    name = "cubic_response_h2o_e0.npy"
    np.save(DATA / name, np.ascontiguousarray(e0, dtype="<f8").reshape(-1))
    doc = {
        "name": "h2o",
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in WATER],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "nao": int(mol.nao),
        "naux": int(auxmol.nao),
        "nocc": nocc,
        "energy": float(mf.e_tot),
        "cphf_residual": pt.residual,
        "largest": largest,
        "asymmetry": asymmetry,
        "e0": name,
    }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
