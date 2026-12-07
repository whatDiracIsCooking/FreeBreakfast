"""PySCF's store against the derivative three-index integrals with one orbital
index open, for fb-integrals' `lambda_derivative_device` test: for every nuclear
coordinate x = 3 A + k,

    Z^x_mm' = sum_P,n d(mn|P)/dx G_P,m'n
    G_P,mn  = -sum_ip S_P,ip (L_mi R_np + L_ni R_mp) + sum_pairs v_P (D + D^T)_mn / 2

the gradient's three-index weight of a store S (n_aux x n_occ x k) against
its two factors L (n_ao x n_occ) and R (n_ao x k) and Coulomb pairs (v, D),
symmetrised, contracted with the derivative integrals alone: no fit
response (`docs/mp2_hessian.md`, "The Hessian", the store against the
derivative integrals with one orbital index open). The derivative integrals
are libcint's `int3c2e_ip1` and `int3c2e_ip2` (a centre on atom A moved by
dA_k gives -d/dr on its function, as `transform_derivative_reference.py`
assembles them).

Two cases:

- **seeded**: n_occ = 5 and k = n_ao, the store, the factors, two pairs'
  vectors and (unsymmetric) densities uniform in [-1, 1) from numpy's PCG64
  at seed 2630;
- **hf**: PySCF's DF-RHF over the same aux set, its occupied orbitals C on
  both sides (k = n_occ), the store c = M^-1 T, T_P,ij = sum_mn (mn|P) C_mi
  C_nj, and one pair (d, D), D = 2 C C^T, d = M^-1 sum_mn (mn|P) D_mn. Its Z
  is also formed as (J_a - 1/2 K_a) D, J_a = sum_P X_P d_P and K_a =
  2 sum_i T^x_i c_i^T ((T^x_i)_mP = sum_l d(ml|P)/dx C_li, c_i = T_i M^-1),
  and the two must agree.

Before it writes, it checks, each within 1e-11 of the largest element: the
HF case's two forms agree, and each case's sum over the atoms per axis is
zero (translational invariance).

The molecule is `tools/emit/df_reference.py`'s skew water in cc-pVDZ /
cc-pVDZ-JKFIT, over the BSE documents the binary compiles in
(`molecule.py`). Everything written is in free_breakfast's normalization:
a tree function is PySCF's times its contraction's norm, so the tree's
integrals are PySCF's times the three functions' norms and its orbitals are
PySCF's with each row divided by its norm.

It writes '<f8' Fortran-order .npy files named in `lambda_derivative.json`,
which carries the atoms (bohr), the sets, nao, naux and each case's widths:
`<case>_left` (n_ao, n_occ), `<case>_right` (n_ao, k), `<case>_store`
(naux, n_occ, k), `<case>_v` (naux, pairs), `<case>_dm` (n_ao, n_ao,
pairs) and `<case>_z` (n_ao, n_ao, 3 n_atom), element (m, m', x) at
m + n_ao (m' + n_ao x), as the call lays its slab. BLAS and OpenMP are
pinned to one thread, so a rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        integrals/gpu/tests/data/lambda_derivative_reference.py
"""

from __future__ import annotations

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pyscf import df, gto, lib, scf  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "lambda_derivative.json"

# Bohr: df_reference.py's WATER_SKEW.
NAME = "h2o"
ATOMS = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
N_OCC = 5
N_PAIRS = 2
SEED = 2630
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
    path = HERE / f"lambda_derivative_{NAME}_{name}.npy"
    np.save(path, np.asfortranarray(array, dtype="<f8"), allow_pickle=False)
    return path.name


def weight(store, left, right, v, dm):
    """G_P,mn: the store's and the pairs' weight, symmetrised."""
    g = -np.einsum("Pip,mi,np->Pmn", store, left, right, optimize=True)
    g = g + g.transpose(0, 2, 1)
    sym = 0.5 * (dm + dm.transpose(1, 0, 2))
    return g + np.einsum("Pr,mnr->Pmn", v, sym)


def main() -> None:
    lib.num_threads(1)
    ref = molecule_reference()
    symbols = sorted({symbol for symbol, _ in ATOMS})
    mols, norms, docs = [], [], []
    for spec, directory in [(BASIS, "basis"), (AUX_BASIS, "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        docs.append(basis)
        mols.append(gto.M(atom=ATOMS, basis=basis, unit="Bohr", cart=False, verbose=0))
        norms.append(
            np.array([n for s, _ in ATOMS for n in ref.contraction_norms(basis[s])])
        )
    mol, auxmol = mols
    d, d_aux = norms
    nao, naux, natm = mol.nao, auxmol.nao, mol.natm

    # The tree's integrals: PySCF's times the functions' norms.
    scale = d_aux[:, None, None] * d[None, :, None] * d[None, None, :]
    e2 = df.incore.aux_e2
    t = np.ascontiguousarray(e2(mol, auxmol, "int3c2e").transpose(2, 0, 1)) * scale
    ip1 = e2(mol, auxmol, "int3c2e_ip1", comp=3).reshape(3, nao, nao, naux)
    ip1 = ip1.transpose(0, 3, 1, 2) * scale[None]
    ip2 = e2(mol, auxmol, "int3c2e_ip2", comp=3).reshape(3, nao, nao, naux)
    ip2 = ip2.transpose(0, 3, 1, 2) * scale[None]
    metric = d_aux[:, None] * auxmol.intor("int2c2e") * d_aux[None, :]
    ao = np.concatenate(
        [np.full(e - s, a) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())]
    )
    ax = np.concatenate(
        [np.full(e - s, a) for a, (_, _, s, e) in enumerate(auxmol.aoslice_by_atom())]
    )
    derivatives = []
    for x in range(3 * natm):
        a, k = divmod(x, 3)
        om, ox = (ao == a), (ax == a)
        t_x = -(om[None, :, None] * ip1[k])
        t_x = t_x + t_x.transpose(0, 2, 1)
        t_x -= ox[:, None, None] * ip2[k]
        derivatives.append(t_x)

    def contracted(g):
        z = np.stack(
            [np.einsum("Pmn,Pkn->mk", t_x, g, optimize=True) for t_x in derivatives]
        )
        return z.transpose(1, 2, 0)  # (m, m', x)

    def check_sums(name, z):
        largest = np.abs(z).max()
        for k in range(3):
            drift = np.abs(z[:, :, k::3].sum(axis=2)).max()
            assert drift < SAME_TOLERANCE * largest, (name, k, drift)
        return largest

    cases = {}
    # Seeded: k = n_ao, two pairs.
    rng = np.random.Generator(np.random.PCG64(SEED))
    left = rng.uniform(-1.0, 1.0, (nao, N_OCC))
    right = rng.uniform(-1.0, 1.0, (nao, nao))
    store = rng.uniform(-1.0, 1.0, (naux, N_OCC, nao))
    v = rng.uniform(-1.0, 1.0, (naux, N_PAIRS))
    dm = rng.uniform(-1.0, 1.0, (nao, nao, N_PAIRS))
    z = contracted(weight(store, left, right, v, dm))
    largest = check_sums("seeded", z)
    print(f"seeded: n_occ {N_OCC}, k {nao}, {N_PAIRS} pairs, max |Z| {largest:.3e}")
    cases["seeded"] = (left, right, store, v, dm, z)

    # HF: PySCF's DF-RHF over the same aux set.
    mf = scf.RHF(mol).density_fit(auxbasis=docs[1])
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    n_occ = mol.nelectron // 2
    c_occ = mf.mo_coeff[:, :n_occ] / d[:, None]
    dens = 2.0 * c_occ @ c_occ.T
    t_mo = np.einsum("Pmn,mi,nj->Pij", t, c_occ, c_occ, optimize=True)
    c_fit = np.linalg.solve(metric, t_mo.reshape(naux, -1)).reshape(t_mo.shape)
    d_fit = np.linalg.solve(metric, np.einsum("Pmn,mn->P", t, dens))
    v_hf, dm_hf = d_fit[:, None], dens[:, :, None]
    z_hf = contracted(weight(c_fit, c_occ, c_occ, v_hf, dm_hf))
    # (J_a - 1/2 K_a) D, with K_a D = 2 sum_i T^x_i c_i^T D = 4 sum_ij T^x_i
    # c_ij C_j^T: the store's c, so no second solve.
    want = np.zeros_like(z_hf)
    for x, t_x in enumerate(derivatives):
        j_a = np.einsum("Pmn,P->mn", t_x, d_fit)
        k_a_d = 4.0 * np.einsum(
            "Pml,li,Pij,kj->mk", t_x, c_occ, c_fit, c_occ, optimize=True
        )
        want[:, :, x] = j_a @ dens - 0.5 * k_a_d
    largest = check_sums("hf", z_hf)
    off = np.abs(z_hf - want).max()
    assert off < SAME_TOLERANCE * largest, ("hf", off)
    print(
        f"hf: E {mf.e_tot:.10f}, n_occ {n_occ}, max |Z| {largest:.3e}, "
        f"against (J_a - K_a/2) D {off:.2e}"
    )
    cases["hf"] = (c_occ, c_occ, c_fit, v_hf, dm_hf, want)

    doc = {
        "name": NAME,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in ATOMS],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "nao": int(nao),
        "naux": int(naux),
        "seed": SEED,
    }
    for case, (left, right, store, v, dm, z) in cases.items():
        doc[case] = {
            "n_occ": int(left.shape[1]),
            "k": int(right.shape[1]),
            "pairs": int(v.shape[1]),
            "left": save(f"{case}_left", left),
            "right": save(f"{case}_right", right),
            "store": save(f"{case}_store", store),
            "v": save(f"{case}_v", v),
            "dm": save(f"{case}_dm", dm),
            "z": save(f"{case}_z", z),
        }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
