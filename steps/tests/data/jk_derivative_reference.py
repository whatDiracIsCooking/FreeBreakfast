"""PySCF's DF J^(x) and K^(x), for fb-steps' `jk_derivative_device` test:
the two-electron half of the DF-RHF skeleton Fock derivatives at fixed
D = 2 C_occ C_occ^T, per nuclear coordinate x = 3 A + k, the integrals and
the Coulomb metric both differentiated (PySCF's auxbasis response at its
default, 2), from `pyscf.df.hessian.rhf._gen_jk`, the generator `make_h1`
sums. Before it writes, it checks the generator's sum against `make_h1`
less the core Hamiltonian's derivative, each slab's symmetry, and
J^(x) = T^x d + T M^-1 (u^x - M^x d) (u = (P|mn) D_mn, d = M^-1 u,
M = (P|Q)) over libcint's `int3c2e_ip1`, `int3c2e_ip2` and `int2c2e_ip1`,
each within 1e-11 of max(1, max |J^(x)|).

Cases, at PySCF's converged DF-RHF orbitals (`conv_tol` 1e-12,
`conv_tol_grad` 1e-10), over the BSE documents the binary compiles in
(`molecule.py`):

- `h2o`: `tools/emit/df_reference.py`'s skew water in cc-pVDZ /
  cc-pVDZ-JKFIT;
- `h2co`: `tools/emit/rhf_hessian_reference.py`'s skew formaldehyde in the
  same sets.

In free_breakfast's normalization a function is PySCF's times its
contraction's norm d (`molecule.py`), so the tree's occupied orbitals are
PySCF's with each row divided by d, and its J^(x)_mn and K^(x)_mn PySCF's
times d_m d_n; the aux set's norms cancel. Each case writes three '<f8'
Fortran-order .npy files: `<name>_c` (nao x nocc, the occupied orbitals),
`<name>_jx` and `<name>_kx` (nao x nao x 3 n_atom, the coordinate's matrix
a slab). `jk_derivative.json` names them and carries the atoms (bohr), the
sets, nao, naux and nocc. BLAS and OpenMP are pinned to one thread, so a
rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=1 uv run --group tools python \\
        steps/tests/data/jk_derivative_reference.py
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
from pyscf.df.hessian import rhf as df_hessian  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "jk_derivative.json"

# Bohr: df_reference.py's WATER_SKEW and rhf_hessian_reference.py's
# FORMALDEHYDE_SKEW.
CASES = [
    {
        "name": "h2o",
        "atoms": [
            ("O", (0.0, 0.0, 0.0)),
            ("H", (1.43, 0.21, -1.07)),
            ("H", (-1.38, 0.35, -1.12)),
        ],
    },
    {
        "name": "h2co",
        "atoms": [
            ("C", (0.0, 0.0, 0.0)),
            ("O", (0.12, 0.08, 2.31)),
            ("H", (1.78, 0.25, -1.02)),
            ("H", (-1.69, -0.37, -1.18)),
        ],
    },
]
# The checks: exact up to round-off, relative to max(1, max |J^(x)|).
SAME_TOLERANCE = 1e-11
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"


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


def check(mf, auxmol, hessian, jx: np.ndarray, kx: np.ndarray) -> None:
    """make_h1's two-electron half, each slab's symmetry, and the fit
    identity for J^(x), each over PySCF's own normalization."""
    mol = mf.mol
    h1 = hessian.make_h1(mf.mo_coeff, mf.mo_occ)
    hcore = mf.nuc_grad_method().hcore_generator(mol)
    scale = max(1.0, np.abs(jx).max())
    for atom in range(mol.natm):
        x = slice(3 * atom, 3 * atom + 3)
        two = np.asarray(h1[atom]) - hcore(atom)
        assert np.abs(two - (jx[x] - 0.5 * kx[x])).max() < SAME_TOLERANCE * scale
    for a in (jx, kx):
        assert np.abs(a - a.transpose(0, 2, 1)).max() < SAME_TOLERANCE * scale
    density = mf.make_rdm1()
    t = df.incore.aux_e2(mol, auxmol, "int3c2e")
    ip1 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip1", comp=3)
    ip2 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip2", comp=3)
    metric = auxmol.intor("int2c2e")
    metric_ip1 = auxmol.intor("int2c2e_ip1")
    d = np.linalg.solve(metric, np.einsum("mnP,mn->P", t, density))
    aos = mol.aoslice_by_atom()[:, 2:]
    aux = auxmol.aoslice_by_atom()[:, 2:]
    for atom in range(mol.natm):
        m0, m1 = aos[atom]
        p0, p1 = aux[atom]
        for k in range(3):
            # d/dR_Ak of (mn|P): libcint's ip1 and ip2 are -d/d of their centre.
            t_x = np.zeros_like(t)
            t_x[m0:m1] -= ip1[k, m0:m1]
            t_x[:, m0:m1] -= ip1[k, m0:m1].transpose(1, 0, 2)
            t_x[:, :, p0:p1] -= ip2[k, :, :, p0:p1]
            m_x = np.zeros_like(metric)
            m_x[p0:p1] -= metric_ip1[k, p0:p1]
            m_x[:, p0:p1] -= metric_ip1[k, p0:p1].T
            g = np.einsum("mnP,mn->P", t_x, density) - m_x @ d
            rebuilt = t_x @ d + t @ np.linalg.solve(metric, g)
            assert np.abs(rebuilt - jx[3 * atom + k]).max() < SAME_TOLERANCE * scale


def case(ref, atoms: list, name: str) -> dict:
    symbols = sorted({symbol for symbol, _ in atoms})
    mols, norms = [], []
    for spec, directory in [(BASIS, "basis"), (AUX_BASIS, "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(gto.M(atom=atoms, basis=basis, unit="Bohr", cart=False, verbose=0))
        norms.append(
            np.array([n for s, _ in atoms for n in ref.contraction_norms(basis[s])])
        )
    mol, auxmol = mols
    d = norms[0]
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    # PySCF's default conv_tol_grad, 1e-6, leaves the orbitals off by about
    # 3e-8 (#2153).
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    nocc = int((mf.mo_occ > 0).sum())
    hessian = df_hessian.Hessian(mf)
    assert hessian.auxbasis_response == 2
    jx = np.zeros((3 * mol.natm, mol.nao, mol.nao))
    kx = np.zeros_like(jx)
    for atom, _, vj1, vk1 in df_hessian._gen_jk(hessian, mf.mo_coeff, mf.mo_occ):
        jx[3 * atom : 3 * atom + 3] = vj1
        kx[3 * atom : 3 * atom + 3] = vk1
    check(mf, auxmol, hessian, jx, kx)
    scale = d[None, :, None] * d[None, None, :]
    jx, kx = jx * scale, kx * scale
    c = mf.mo_coeff[:, :nocc] / d[:, None]
    print(
        f"{name}: nao {mol.nao}, naux {auxmol.nao}, nocc {nocc}, max |jx| "
        f"{np.abs(jx).max():.3e}, max |kx| {np.abs(kx).max():.3e}"
    )
    return {
        "name": name,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in atoms],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "nao": int(mol.nao),
        "naux": int(auxmol.nao),
        "nocc": nocc,
        "c": save(f"jk_derivative_{name}_c", c),
        "jx": save(f"jk_derivative_{name}_jx", jx.transpose(1, 2, 0)),
        "kx": save(f"jk_derivative_{name}_kx", kx.transpose(1, 2, 0)),
    }


def main() -> None:
    lib.num_threads(1)
    ref = molecule_reference()
    doc = {"cases": [case(ref, c["atoms"], c["name"]) for c in CASES]}
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
