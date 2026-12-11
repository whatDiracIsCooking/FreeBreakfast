#!/usr/bin/env python3
"""The DF-RHF Hessian's shared pieces, which the C++ tree's PySCF reference
scripts imported: the cases' geometries (`FORMALDEHYDE_SKEW`, `CASES`), the CPHF's
tolerance and PySCF's Krylov `lindep` lowered so the tolerance decides
(`CPHF_TOLERANCE`, `KRYLOV_LINDEP`), PySCF's Hessian flattened (`flat`),
and `solve_mo1`'s mo1 and mo_e1 with each column solved alone
(`column_mo1`): PySCF's `solve_mo1` gives a block of right-hand sides to
one Krylov solve, whose Gram-Schmidt stalls near 1e-7 in the residual, so
each column is solved alone here through the same `scf.cphf.solve` and
response function, to 1e-12.

It writes nothing, and nothing on main imports it: the scripts that did
are at `cpp-final:tools/emit/` (`dipole_derivative_reference.py` the last).
It is kept as the home of `FORMALDEHYDE_SKEW`, which the workspace's
Hessian generators, `steps/tests/data/`'s `hessian_reference.py`,
`scf/gpu/tests/data/`'s `hessian_response_reference.py` and
`integrals/gpu/tests/data/`'s `df_hessian_reference.py` and
`jk_derivative_reference.py`, cite as the skew formaldehyde they carry.
The Hessian's reference, PySCF's `df.hessian.rhf` whole and by term, is
`steps/tests/data/hessian_reference.py`'s (`hessian.json`); its response
part and CPHF solutions are `scf/gpu/tests/data/hessian_response_reference.py`'s;
water's frequencies at its DF-RHF minimum are
`steps/tests/data/frequencies_reference.py`'s.
"""

from __future__ import annotations

import numpy
from df_reference import WATER_SKEW
from pyscf.hessian import rhf as rhf_hessian
from pyscf.scf import cphf

# Formaldehyde bent out of its plane and stretched unevenly, in no symmetry
# plane, so no Hessian element is zero by symmetry. Bohr.
FORMALDEHYDE_SKEW = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.12, 0.08, 2.31)),
    ("H", (1.78, 0.25, -1.02)),
    ("H", (-1.69, -0.37, -1.18)),
]

CASES = [
    {
        "name": "h2o_ccpvdz",
        "atoms": WATER_SKEW,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    {
        "name": "h2co_ccpvdz",
        "atoms": FORMALDEHYDE_SKEW,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    {
        "name": "h2o_ccpvtz",
        "atoms": WATER_SKEW,
        "basis": "cc-pvtz",
        "aux_basis": "cc-pvtz-jkfit",
    },
    {
        "name": "h2o_ccpvdz_opt",
        "atoms": WATER_SKEW,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "optimize": True,
    },
]

CPHF_TOLERANCE = 1e-12
# PySCF's Krylov solver stops once a new direction's squared norm is under
# `lindep`, 1e-13 by default, whatever `tol` asks: on the water that leaves
# mo1 with a residual of 7e-7. Lowered so `tol` decides, for every CPHF run
# with `lib.krylov` patched to it (as scf/gpu/tests/data/hessian_response_reference.py
# patches its own copy).
KRYLOV_LINDEP = 1e-30


def flat(hessian: numpy.ndarray) -> numpy.ndarray:
    """PySCF's (A, B, k, l) to (3 A + k, 3 B + l)."""
    n = 3 * hessian.shape[0]
    return hessian.transpose(0, 2, 1, 3).reshape(n, n)


def overlap_derivatives(mol) -> numpy.ndarray:
    """S^x, (3 n_atom, nao, nao), as solve_mo1 builds them."""
    s1 = -mol.intor("int1e_ipovlp", comp=3)
    out = numpy.zeros((3 * mol.natm, mol.nao, mol.nao))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        for k in range(3):
            m = numpy.zeros((mol.nao, mol.nao))
            m[p0:p1] = s1[k, p0:p1]
            out[3 * atom + k] = m + m.T
    return out


def column_mo1(mf, h1ao):
    """solve_mo1's mo1 and mo_e1, one column per scf.cphf.solve, to
    CPHF_TOLERANCE: per atom, mo1 (3, nao, nocc) in the AO basis and mo_e1
    (3, nocc, nocc)."""
    mol = mf.mol
    c, eps, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    nocc = int((occ > 0).sum())
    fx = rhf_hessian.gen_vind(mf, c, occ)
    sx = overlap_derivatives(mol)
    mo1s, e1s = [], []
    for atom in range(mol.natm):
        mo1_atom, e1_atom = [], []
        for k in range(3):
            h1 = c.T @ h1ao[atom][k] @ c[:, :nocc]
            s1 = c.T @ sx[3 * atom + k] @ c[:, :nocc]
            mo1, e1 = cphf.solve(
                fx,
                eps,
                occ,
                h1[None],
                s1[None],
                max_cycle=200,
                tol=CPHF_TOLERANCE,
            )
            mo1_atom.append(c @ mo1[0])
            e1_atom.append(e1[0])
        mo1s.append(numpy.array(mo1_atom))
        e1s.append(numpy.array(e1_atom))
    return mo1s, e1s
