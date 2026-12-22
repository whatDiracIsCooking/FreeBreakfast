"""The fit's whole response in the whole MO basis, by central differences,
for fb-integrals' `transform_derivative_device` test: at a fixed seeded
orthonormal C (n_ao x n_mo, n_mo = n_ao) and two seeded nuclear
coordinates x,

    r^x = L_M^-1 (dT - dM c),    c = M^-1 T

with T_P,pq = sum_mn (mn|P) C_mp C_nq and M = (P|Q) = L_M L_M^T, dT and dM
the Richardson central differences (h = 1e-3, 2e-3 bohr) of T at fixed C
and of M over the displaced geometries, libcint's `int3c2e` and `int2c2e`
at each (`docs/ccsd_hessian.md`, "Conventions"; `docs/mp2_hessian.md`,
"The equations"). The differences are of the unfitted integrals, never of
the fitted B = L_M^-1 T, which is in the Cholesky factor's gauge.

Before it writes, it checks each block against the same r^x from libcint's
analytic `int3c2e_ip1`, `int3c2e_ip2` and `int2c2e_ip1`, within 1e-9 of
the largest element: the difference's truncation and rounding.

The case: `tools/emit/df_reference.py`'s skew water in cc-pVDZ /
cc-pVDZ-JKFIT, over the BSE documents the binary compiles in
(`molecule.py`), C the Q of the QR factorization of an n_ao x n_ao matrix
uniform in [-1, 1) from numpy's PCG64 at seed 4902, the two coordinates
drawn without replacement after it, in free_breakfast's normalization. A
tree function is PySCF's times its contraction's norm d, so PySCF's C is
the tree's with each row times d; r^x is unchanged by any positive scaling
of the aux functions, but the tree's metric is diag(d_aux) M diag(d_aux),
whose Cholesky factor's condition number kappa(L) the manifest carries.

It writes two '<f8' Fortran-order .npy files: `<name>_c` (the tree's C)
and `<name>_rx`, shape (naux, n_mo, n_mo, 2), element (Q, q, p, j) at
Q + naux (q + n_mo (p + n_mo j)): the j-th coordinate's block as the call
lays it. `transform_derivative_response.json` names them and carries the
atoms (bohr), the sets, nao, naux, n_mo, the coordinates and kappa(L).
BLAS and OpenMP are pinned to one thread, so a rerun writes the same
bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=1 uv run --frozen --group tools python \\
        integrals/gpu/tests/data/transform_derivative_response_reference.py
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
MANIFEST = HERE / "transform_derivative_response.json"

# Bohr: df_reference.py's WATER_SKEW.
NAME = "h2o"
ATOMS = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
SEED = 4902
STEP = 1e-3
# The difference against the analytic integrals, of the largest element.
SAME_TOLERANCE = 1e-9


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
    bases, norms = [], []
    for spec, directory in [(BASIS, "basis"), (AUX_BASIS, "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        bases.append(basis)
        norms.append(
            np.array([n for s, _ in ATOMS for n in ref.contraction_norms(basis[s])])
        )
    d, d_aux = norms

    def molecules(atoms):
        return [
            gto.M(atom=atoms, basis=b, unit="Bohr", cart=False, verbose=0)
            for b in bases
        ]

    mol, auxmol = molecules(ATOMS)
    nao, naux, natm = mol.nao, auxmol.nao, mol.natm
    n_mo = nao

    rng = np.random.Generator(np.random.PCG64(SEED))
    c_tree, _ = np.linalg.qr(rng.uniform(-1.0, 1.0, (nao, n_mo)))
    coords = sorted(int(x) for x in rng.choice(3 * natm, 2, replace=False))
    cp = d[:, None] * c_tree
    e2 = df.incore.aux_e2

    def integrals(atoms):  # T (P, q, p) at fixed C, and M
        m, a = molecules(atoms)
        t = e2(m, a, "int3c2e").transpose(2, 0, 1)
        t = np.einsum("Pmn,mp,nq->Pqp", t, cp, cp, optimize=True)
        return t.reshape(naux, -1), a.intor("int2c2e")

    def displaced(x, by):
        a, k = divmod(x, 3)
        atoms = [(s, list(xyz)) for s, xyz in ATOMS]
        atoms[a][1][k] += by
        return atoms

    t, metric = integrals(ATOMS)
    chol = scipy.linalg.cholesky(metric, lower=True)
    c = np.linalg.solve(metric, t)

    # The analytic blocks, the generator's check.
    ip1 = e2(mol, auxmol, "int3c2e_ip1", comp=3).reshape(3, nao, nao, naux)
    ip1 = ip1.transpose(0, 3, 1, 2)
    ip2 = e2(mol, auxmol, "int3c2e_ip2", comp=3).reshape(3, nao, nao, naux)
    ip2 = ip2.transpose(0, 3, 1, 2)
    metric_ip1 = auxmol.intor("int2c2e_ip1", comp=3)
    ao = np.concatenate(
        [np.full(e - s, a) for a, (_, _, s, e) in enumerate(mol.aoslice_by_atom())]
    )
    ax = np.concatenate(
        [np.full(e - s, a) for a, (_, _, s, e) in enumerate(auxmol.aoslice_by_atom())]
    )

    rx = np.zeros((len(coords), naux, n_mo * n_mo))
    for j, x in enumerate(coords):
        # 4/3 of the h difference less 1/3 of the 2h one.
        diffs = []
        for h in (STEP, 2 * STEP):
            (tp, mp), (tm, mm) = integrals(displaced(x, h)), integrals(displaced(x, -h))
            diffs.append(((tp - tm) / (2 * h), (mp - mm) / (2 * h)))
        dt = (4 * diffs[0][0] - diffs[1][0]) / 3
        dm = (4 * diffs[0][1] - diffs[1][1]) / 3
        rx[j] = scipy.linalg.solve_triangular(chol, dt - dm @ c, lower=True)

        a, k = divmod(x, 3)
        om, ox = (ao == a), (ax == a)
        t_x = -(om[None, :, None] * ip1[k])
        t_x = t_x + t_x.transpose(0, 2, 1)
        t_x -= ox[:, None, None] * ip2[k]
        m_x = -(ox[:, None] * metric_ip1[k])
        m_x = m_x + m_x.T
        tx = np.einsum("Pmn,mp,nq->Pqp", t_x, cp, cp, optimize=True)
        analytic = scipy.linalg.solve_triangular(
            chol, tx.reshape(naux, -1) - m_x @ c, lower=True
        )
        off = np.abs(rx[j] - analytic).max()
        largest = np.abs(analytic).max()
        print(
            f"x = {x}: max |r^x| {largest:.3e}, difference against analytic {off:.2e}"
        )
        assert off < SAME_TOLERANCE * largest, (x, off)

    tree_metric = d_aux[:, None] * metric * d_aux[None, :]
    kappa = float(np.sqrt(np.linalg.cond(tree_metric)))
    print(
        f"{NAME}: nao {nao}, naux {naux}, n_mo {n_mo}, coordinates {coords}, "
        f"kappa(L) {kappa:.3e}"
    )
    # (j, Q, q n_mo + p) to (Q, q, p, j).
    out = rx.reshape(len(coords), naux, n_mo, n_mo).transpose(1, 2, 3, 0)
    doc = {
        "name": NAME,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in ATOMS],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "nao": int(nao),
        "naux": int(naux),
        "n_mo": int(n_mo),
        "seed": SEED,
        "step": STEP,
        "coordinates": coords,
        "kappa_l": kappa,
        "c": save(f"transform_derivative_response_{NAME}_c", c_tree),
        "rx": save(f"transform_derivative_response_{NAME}_rx", out),
    }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
