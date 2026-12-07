"""PySCF's fitted derivative of B's orbital block, for fb-integrals'
`transform_derivative_device` test: at fixed seeded factors L (n_ao x
n_left) and R (n_ao x n_right), every nuclear coordinate x = 3 A + k's

    B^[x] = L_M^-1 (T^[x] - 1/2 M^x c),    c = M^-1 T

in the half gauge of `docs/mp2_hessian.md`, "The equations", with
T_P,pq = sum_mn (mn|P) L_mp R_nq, T^[x] its derivative at fixed factors,
M = (P|Q) = L_M L_M^T and M^x its derivative, over libcint's `int3c2e`,
`int3c2e_ip1`, `int3c2e_ip2`, `int2c2e` and `int2c2e_ip1` (a centre on atom
A moved by dA_k gives -d/dr on its function, as the dense check's
`Integrals.first` assembles them).

Before it writes, it checks, each within 1e-11 of the largest element:

- the gauge: sum_Q (B^[x]_Q,pq B_Q,rs + B_Q,pq B^[x]_Q,rs) is the
  derivative of the fitted (pq|rs) = T_pq^T M^-1 T_rs at fixed factors,
  T^[x]_pq^T c_rs + c_pq^T T^[x]_rs - c_pq^T M^x c_rs;
- the sum over the atoms per axis is zero (translational invariance).

The case: `tools/emit/df_reference.py`'s skew water in cc-pVDZ /
cc-pVDZ-JKFIT, over the BSE documents the binary compiles in
(`molecule.py`), with factors of 3 and 5 columns uniform in [-1, 1) from
numpy's PCG64 at seed 2627, in free_breakfast's normalization. A tree
function is PySCF's times its contraction's norm d, so PySCF's factors are
the tree's with each row times d; B is unchanged by any positive scaling of
the aux functions, so the aux norms drop out of B^[x], but the tree's metric
is diag(d_aux) M diag(d_aux), whose Cholesky factor's condition number
kappa(L) the test's bar reads.

It writes three '<f8' Fortran-order .npy files: `<name>_left`,
`<name>_right` (the tree's factors) and `<name>_bx`, shape (naux, n_right,
n_left, 3 n_atom), element (Q, q, p, x) at Q + naux (q + n_right (p +
n_left x)): each coordinate's block as the call lays it.
`transform_derivative.json` names them and carries the atoms (bohr), the
sets, nao, naux, the factors' widths and kappa(L). BLAS and OpenMP are
pinned to one thread, so a rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        integrals/gpu/tests/data/transform_derivative_reference.py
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
from pyscf import df, gto, lib  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "transform_derivative.json"

# Bohr: df_reference.py's WATER_SKEW.
NAME = "h2o"
ATOMS = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
N_LEFT, N_RIGHT = 3, 5
SEED = 2627
# The checks: exact up to round-off, relative to the largest element.
SAME_TOLERANCE = 1e-11


def molecule_reference():
    """`steps/tests/data/molecule.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference",
        HERE.parents[3] / "steps" / "tests" / "data" / "molecule.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(name: str, array: np.ndarray) -> str:
    """One '<f8' Fortran-order .npy beside this script; its file name."""
    path = HERE / f"{name}.npy"
    np.save(path, np.asfortranarray(array, dtype="<f8"), allow_pickle=False)
    return path.name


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
    d, d_aux = norms
    nao, naux, natm = mol.nao, auxmol.nao, mol.natm

    rng = np.random.Generator(np.random.PCG64(SEED))
    left = rng.uniform(-1.0, 1.0, (nao, N_LEFT))
    right = rng.uniform(-1.0, 1.0, (nao, N_RIGHT))
    lp, rp = d[:, None] * left, d[:, None] * right

    def carried(t):  # (P, m, n) -> (P, q, p)
        return np.einsum("Pmn,mp,nq->Pqp", t, lp, rp, optimize=True)

    e2 = df.incore.aux_e2
    t = np.ascontiguousarray(e2(mol, auxmol, "int3c2e").transpose(2, 0, 1))
    ip1 = e2(mol, auxmol, "int3c2e_ip1", comp=3).reshape(3, nao, nao, naux)
    ip1 = ip1.transpose(0, 3, 1, 2)
    ip2 = e2(mol, auxmol, "int3c2e_ip2", comp=3).reshape(3, nao, nao, naux)
    ip2 = ip2.transpose(0, 3, 1, 2)
    metric = auxmol.intor("int2c2e")
    metric_ip1 = auxmol.intor("int2c2e_ip1", comp=3)
    chol = scipy.linalg.cholesky(metric, lower=True)
    ao = np.concatenate(
        [np.full(e - s, a) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())]
    )
    ax = np.concatenate(
        [np.full(e - s, a) for a, (_, _, s, e) in enumerate(auxmol.aoslice_by_atom())]
    )

    tlr = carried(t)
    b = scipy.linalg.solve_triangular(chol, tlr.reshape(naux, -1), lower=True)
    c = np.linalg.solve(metric, tlr.reshape(naux, -1))
    bx = np.zeros((3 * natm, naux, N_RIGHT * N_LEFT))
    for x in range(3 * natm):
        a, k = divmod(x, 3)
        om, ox = (ao == a), (ax == a)
        t_x = -(om[None, :, None] * ip1[k])
        t_x = t_x + t_x.transpose(0, 2, 1)
        t_x -= ox[:, None, None] * ip2[k]
        m_x = -(ox[:, None] * metric_ip1[k])
        m_x = m_x + m_x.T
        tx = carried(t_x).reshape(naux, -1)
        bx[x] = scipy.linalg.solve_triangular(chol, tx - 0.5 * m_x @ c, lower=True)
        # The gauge: the fitted integrals' derivative at fixed factors.
        got = bx[x].T @ b + b.T @ bx[x]
        want = tx.T @ c + c.T @ tx - c.T @ m_x @ c
        scale = max(1.0, np.abs(want).max())
        assert np.abs(got - want).max() < SAME_TOLERANCE * scale, x

    largest = np.abs(bx).max()
    for k in range(3):
        drift = np.abs(bx[k::3].sum(axis=0)).max()
        assert drift < SAME_TOLERANCE * largest, (k, drift)
    tree_metric = d_aux[:, None] * metric * d_aux[None, :]
    kappa = float(np.sqrt(np.linalg.cond(tree_metric)))
    print(
        f"{NAME}: nao {nao}, naux {naux}, blocks {N_LEFT} x {N_RIGHT}, "
        f"max |B^[x]| {largest:.3e}, kappa(L) {kappa:.3e}"
    )
    # (x, Q, q n_left + p) to (Q, q, p, x).
    out = bx.reshape(3 * natm, naux, N_RIGHT, N_LEFT).transpose(1, 2, 3, 0)
    doc = {
        "name": NAME,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in ATOMS],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "nao": int(nao),
        "naux": int(naux),
        "n_left": N_LEFT,
        "n_right": N_RIGHT,
        "seed": SEED,
        "kappa_l": kappa,
        "left": save(f"transform_derivative_{NAME}_left", left),
        "right": save(f"transform_derivative_{NAME}_right", right),
        "bx": save(f"transform_derivative_{NAME}_bx", out),
    }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
