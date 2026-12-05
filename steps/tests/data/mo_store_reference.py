"""PySCF's transformed `cderi`, for fb-steps' MO store case in
`explicit_orbital_hessian_device`: at PySCF's converged DF-RHF orbitals C,
every aux row Q of

    (pq|Q) = sum_mn C_mp B_Q,mn C_nq,    B = L^-1 (P|mn),  (P|Q) = L L^T

in the blocks the `mo_store` step writes (`steps/src/steps/mo_store.rs`,
"Its files"): `(ij|Q)` over the occupied triangle, `(ai|Q)` over every
virtual against every occupied orbital and `(ab|Q)` over the virtual
triangle, each triangle packed by rows of its lower triangle (PySCF's
`lib.pack_tril`, pair i (i + 1) / 2 + j for j <= i), the vir-occ block at
pair a + n_vir i. B is `df.incore.cholesky_eri`'s.

The case: `tools/emit/df_reference.py`'s skew water in cc-pVDZ /
cc-pVDZ-JKFIT, the geometry of the committed run `runs/h2o_skew_ccpvdz`
whose SCF the test loads, over the BSE documents the binary compiles in
(`molecule.py`); the SCF at `conv_tol` 1e-12 and `conv_tol_grad` 1e-10.

The blocks are in the MO basis, so they do not depend on the functions'
normalization (B is unchanged by any positive scaling of the aux
functions, and C absorbs the orbital functions'), but each is odd in each
of its two orbitals' signs, which are arbitrary: the test aligns its
orbitals' signs to `c` before it compares. In free_breakfast's
normalization a function is PySCF's times its contraction's norm d
(`molecule.py`), so the tree's orbitals are PySCF's with each row divided
by d, and `c` is written so.

What the test's bar reads, recorded beside the arrays:

- `f_vo`: ||F_vo||_F of PySCF's converged orbitals, the part of the
  orbital gradient (2 F_ai, PySCF's `get_grad`) its stop left;
- `m_lowest`: the lowest eigenvalue of the real RHF orbital Hessian over
  the same fit, M = diag(eps_a - eps_i) + 4 (ai|bj) - (ab|ij) - (aj|ib),
  so an SCF's orbitals are a rotation kappa = M^-1 F_vo off the converged
  ones, ||kappa||_F <= ||F_vo||_F / m_lowest;
- `b_norm`: the largest over Q of ||B~_Q||_2, the spectral norm of row Q
  carried to every orbital, n_ao x n_ao: a rotation kappa moves
  (pq|Q) by at most 2 ||kappa||_F b_norm to first order;
- `s_max`: the largest sum_mn |C_mp| |B_Q,mn| |C_nq| over the blocks'
  elements, in which the transforms' rounding is counted.

Before it writes, it checks, within 1e-12 of the largest element:

- the `cderi` against L^-1 (P|mn) from `int3c2e` and a Cholesky factor of
  `int2c2e`;
- the blocks' sum over Q against `mf.with_df.ao2mo`'s (ai|bj), (ij|kl) and
  (ab|cd) at the same orbitals.

It writes four '<f8' Fortran-order .npy files: `mo_store_h2o_c` (nao x
nao, the orbitals, ascending in energy, the first nocc occupied) and
`mo_store_h2o_{oo,vo,vv}`, each n_pair x naux, the step's file's shape
and bytes. `mo_store.json` names them and carries the atoms (bohr), the
sets, nao, naux, nocc, the energy and the bar's quantities. BLAS and
OpenMP are pinned to one thread, so a rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        steps/tests/data/mo_store_reference.py
"""

from __future__ import annotations

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402
from pyscf import df, gto, lib, scf  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "mo_store.json"
COMMAND = (
    "OMP_NUM_THREADS=1 uv run --frozen --group tools python "
    "steps/tests/data/mo_store_reference.py"
)

# Bohr: df_reference.py's WATER_SKEW, runs/h2o_skew_ccpvdz.xyz's.
NAME = "h2o"
ATOMS = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
CONV_TOL = 1e-12
CONV_TOL_GRAD = 1e-10
# The checks: exact up to round-off, relative to the largest element.
SAME_TOLERANCE = 1e-12


def molecule_reference():
    """`molecule.py`, beside this script, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", HERE / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(name: str, array: np.ndarray) -> str:
    """One '<f8' Fortran-order .npy beside this script; its file name."""
    path = HERE / f"{name}.npy"
    np.save(path, np.asfortranarray(array, dtype="<f8"), allow_pickle=False)
    return path.name


def close(got: np.ndarray, want: np.ndarray, what: str) -> None:
    """`got` is `want` within SAME_TOLERANCE of want's largest element."""
    off = np.abs(got - want).max()
    assert off <= SAME_TOLERANCE * np.abs(want).max(), (what, off)


def main() -> None:
    lib.num_threads(1)
    ref = molecule_reference()
    symbols = sorted({symbol for symbol, _ in ATOMS})
    mols, norms = [], []
    for spec, directory in [(BASIS, "basis"), (AUX_BASIS, "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(gto.M(atom=ATOMS, basis=basis, unit="Bohr", cart=False, verbose=0))
        norms.append(
            np.array([n for s, _ in ATOMS for n in ref.contraction_norms(basis[s])])
        )
    mol, auxmol = mols
    d = norms[0]
    nao, naux = mol.nao, auxmol.nao

    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    c, eps = mf.mo_coeff, mf.mo_energy
    o = int((mf.mo_occ > 0).sum())
    v = nao - o

    # PySCF's cderi, (naux, nao (nao + 1) / 2), against L^-1 (P|mn).
    cderi = df.incore.cholesky_eri(mol, auxmol=auxmol, verbose=0)
    b = lib.unpack_tril(cderi)
    t = df.incore.aux_e2(mol, auxmol, "int3c2e").transpose(2, 0, 1)
    chol = scipy.linalg.cholesky(auxmol.intor("int2c2e"), lower=True)
    own = scipy.linalg.solve_triangular(chol, t.reshape(naux, -1), lower=True)
    close(b.reshape(naux, -1), own, "cderi")

    # Every row carried to every orbital, and its bound.
    full = np.einsum("Qmn,mp,nq->Qpq", b, c, c, optimize=True)
    bound = np.einsum("Qmn,mp,nq->Qpq", np.abs(b), np.abs(c), np.abs(c), optimize=True)
    rows, cols = np.tril_indices(o)
    oo = full[:, rows, cols]
    s_oo = bound[:, rows, cols]
    # (Q, i, a) -> pair a + v i.
    vo = full[:, o:, :o].transpose(0, 2, 1).reshape(naux, -1)
    s_vo = bound[:, o:, :o]
    rows, cols = np.tril_indices(v)
    vv = full[:, o + rows, o + cols]
    s_vv = bound[:, o + rows, o + cols]

    # The blocks' contractions over Q against PySCF's own transform.
    co, cv = c[:, :o], c[:, o:]
    full_vo = full[:, o:, :o]
    close(
        np.einsum("Qai,Qbj->aibj", full_vo, full_vo).reshape(v * o, v * o),
        mf.with_df.ao2mo((cv, co, cv, co), compact=False),
        "(ai|bj)",
    )
    close(oo.T @ oo, mf.with_df.ao2mo((co, co, co, co), compact=True), "(ij|kl)")
    close(vv.T @ vv, mf.with_df.ao2mo((cv, cv, cv, cv), compact=True), "(ab|cd)")

    # The bar's quantities.
    fock = c.T @ mf.get_fock() @ c
    f_vo = float(np.linalg.norm(fock[o:, :o]))
    vvoo = np.einsum("Qab,Qij->aibj", full[:, o:, o:], full[:, :o, :o])
    vovo = np.einsum("Qai,Qbj->aibj", full_vo, full_vo)
    m = 4 * vovo - vvoo - vovo.transpose(0, 3, 2, 1)
    m += np.einsum("a,ab,ij->aibj", eps[o:], np.eye(v), np.eye(o))
    m -= np.einsum("i,ab,ij->aibj", eps[:o], np.eye(v), np.eye(o))
    m = m.reshape(v * o, v * o)
    close(m, m.T, "M is symmetric")
    m_lowest = float(np.linalg.eigvalsh(m)[0])
    assert m_lowest > 0, m_lowest
    b_norm = float(max(np.linalg.norm(row, 2) for row in full))
    s_max = float(max(s.max() for s in (s_oo, s_vo, s_vv)))
    largest = float(max(np.abs(x).max() for x in (oo, vo, vv)))
    print(
        f"{NAME}: nao {nao}, naux {naux}, nocc {o}, E {mf.e_tot:.12f}, "
        f"max |(pq|Q)| {largest:.3e}, max S {s_max:.3e}, ||F_vo|| {f_vo:.2e}, "
        f"lowest M {m_lowest:.4f}, max ||B~_Q|| {b_norm:.3f}"
    )

    doc = {
        "name": NAME,
        "command": COMMAND,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in ATOMS],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "conv_tol": CONV_TOL,
        "conv_tol_grad": CONV_TOL_GRAD,
        "nao": int(nao),
        "naux": int(naux),
        "nocc": o,
        "energy": float(mf.e_tot),
        "largest": largest,
        "f_vo": f_vo,
        "m_lowest": m_lowest,
        "b_norm": b_norm,
        "s_max": s_max,
        "c": save(f"mo_store_{NAME}_c", c / d[:, None]),
        # (Q, pair) -> the file's (pair, Q).
        "oo": save(f"mo_store_{NAME}_oo", oo.T),
        "vo": save(f"mo_store_{NAME}_vo", vo.T),
        "vv": save(f"mo_store_{NAME}_vv", vv.T),
    }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
