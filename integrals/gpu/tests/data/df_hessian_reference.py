"""PySCF's DF-RHF explicit two-electron Hessian terms, for fb-integrals'
`df_hessian_device` test: `pyscf.df.hessian.rhf._partial_hess_ejk`'s
Coulomb `ej` and exchange `-ek` (auxbasis response 2) at PySCF's converged
DF-RHF orbitals, and their cross terms on their own, per pair of nuclear
coordinates x = 3 A + k, y = 3 B + l (`docs/hessian.md`, "The equations"):

    E_J^xy contains g^x^T M^-1 g^y,                 g^x = u^x - M^x d
    E_x^xy contains -2 Sum_ij R^x_ij^T M^-1 R^y_ij,  R^x_ij = T^x_ij - M^x c_ij

with T = (mn|P), M = (P|Q), u = T^T vec D, d = M^-1 u and the fitted pairs
c_ij = M^-1 C_i^T T C_j, the derivatives of T and M from libcint's
`int3c2e_ip1`, `int3c2e_ip2` and `int2c2e_ip1`. Before it writes, it
checks that `ej - ek` plus the one-electron `e1` is `partial_hess_elec`,
and that each term, the cross terms among them, is symmetric within 1e-11
of its largest element and sums to zero over the first atom
(translational invariance) within 1e-9 of it, the fit's conditioning.

Cases, at PySCF's converged DF-RHF orbitals (`conv_tol` 1e-12,
`conv_tol_grad` 1e-10), over the BSE documents the binary compiles in
(`molecule.py`):

- `h2o`: `tools/emit/df_reference.py`'s skew water in cc-pVDZ /
  cc-pVDZ-JKFIT;
- `h2co`: `tools/emit/rhf_hessian_reference.py`'s skew formaldehyde in the
  same sets.

A Hessian element is an energy's derivative, so it does not depend on the
functions' normalization; in free_breakfast's a function is PySCF's times
its contraction's norm d (`molecule.py`), so the tree's occupied orbitals
are PySCF's with each row divided by d. Each case writes '<f8'
Fortran-order .npy files: `<name>_c` (nao x nocc, the occupied orbitals),
and `<name>_coulomb`, `<name>_exchange`, `<name>_cross_coulomb` and
`<name>_cross_exchange`, each 3 n_atom x 3 n_atom with element (x, y) at
`x 3 n_atom + y` of the flat data. `df_hessian.json` names them and carries
the atoms (bohr), the sets, nao, naux and nocc. BLAS and OpenMP are pinned
to one thread, so a rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=1 uv run --group tools python \\
        integrals/gpu/tests/data/df_hessian_reference.py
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
MANIFEST = HERE / "df_hessian.json"

# Bohr: df_reference.py's WATER_SKEW and rhf_hessian_reference.py's
# FORMALDEHYDE_SKEW, as jk_derivative_reference.py's.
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
# The checks, relative to each term's largest element: symmetry is exact up to
# round-off; the sum rule holds to the fit's solves at the JKFIT metric's
# conditioning (about 1e5 to 1e6 here), which carry epsilon to about 1e-10.
SAME_TOLERANCE = 1e-11
SUM_RULE_TOLERANCE = 1e-9
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"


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


def flat(hessian: np.ndarray) -> np.ndarray:
    """PySCF's (A, B, k, l) to (3 A + k, 3 B + l)."""
    n = 3 * hessian.shape[0]
    return hessian.transpose(0, 2, 1, 3).reshape(n, n)


def cross_terms(mf, auxmol) -> tuple[np.ndarray, np.ndarray]:
    """The Coulomb and exchange cross terms, each 3 n_atom x 3 n_atom."""
    mol = mf.mol
    nocc = int((mf.mo_occ > 0).sum())
    c = mf.mo_coeff[:, :nocc]
    t = df.incore.aux_e2(mol, auxmol, "int3c2e")
    ip1 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip1", comp=3)
    ip2 = df.incore.aux_e2(mol, auxmol, "int3c2e_ip2", comp=3)
    metric = auxmol.intor("int2c2e")
    metric_ip1 = auxmol.intor("int2c2e_ip1")
    density = 2 * c @ c.T
    d = np.linalg.solve(metric, np.einsum("mnP,mn->P", t, density))
    pairs = np.linalg.solve(
        metric, np.einsum("mi,mnP,nj->Pij", c, t, c).reshape(-1, nocc * nocc)
    )
    aos = mol.aoslice_by_atom()[:, 2:]
    aux = auxmol.aoslice_by_atom()[:, 2:]
    g, r = [], []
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
            g.append(np.einsum("mnP,mn->P", t_x, density) - m_x @ d)
            t_ij = np.einsum("mi,mnP,nj->Pij", c, t_x, c).reshape(-1, nocc * nocc)
            r.append(t_ij - m_x @ pairs)
    g = np.array(g)
    r = np.array(r)
    # Gram matrices of L^-1 g^x and L^-1 R^x, M = L L^T, as the GPU forms
    # them.
    lower = np.linalg.cholesky(metric)
    s = np.linalg.solve(lower, g.T)
    coulomb = s.T @ s
    rho = np.linalg.solve(lower, r.transpose(1, 0, 2).reshape(len(metric), -1))
    rho = rho.reshape(len(metric), len(g), -1).transpose(1, 0, 2).reshape(len(g), -1)
    exchange = -2 * rho @ rho.T
    return coulomb, exchange


def check(name: str, term: np.ndarray, n_atom: int) -> None:
    """The term is symmetric and translationally invariant."""
    scale = np.abs(term).max()
    assert np.abs(term - term.T).max() < SAME_TOLERANCE * scale, name
    drift = np.abs(term.reshape(n_atom, 3, -1).sum(axis=0)).max()
    assert drift < SUM_RULE_TOLERANCE * scale, (name, drift)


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
    eps, coeff, occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
    e1, ej, ek = df_hessian._partial_hess_ejk(hessian, eps, coeff, occ)
    explicit = hessian.partial_hess_elec(eps, coeff, occ)
    assert (
        np.abs(e1 + ej - ek - explicit).max() < SAME_TOLERANCE * np.abs(explicit).max()
    ), name
    coulomb, exchange = flat(ej), flat(-ek)
    cross_coulomb, cross_exchange = cross_terms(mf, auxmol)
    for what, term in [
        ("coulomb", coulomb),
        ("exchange", exchange),
        ("cross coulomb", cross_coulomb),
        ("cross exchange", cross_exchange),
    ]:
        check(f"{name} {what}", term, mol.natm)
    c = coeff[:, :nocc] / d[:, None]
    print(
        f"{name}: nao {mol.nao}, naux {auxmol.nao}, nocc {nocc}, max |coulomb| "
        f"{np.abs(coulomb).max():.3e}, max |exchange| {np.abs(exchange).max():.3e}, "
        f"max |cross coulomb| {np.abs(cross_coulomb).max():.3e}, max |cross "
        f"exchange| {np.abs(cross_exchange).max():.3e}"
    )
    # Element (x, y) at x 3 n_atom + y of the Fortran-order data.
    return {
        "name": name,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in atoms],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "nao": int(mol.nao),
        "naux": int(auxmol.nao),
        "nocc": nocc,
        "c": save(f"df_hessian_{name}_c", c),
        "coulomb": save(f"df_hessian_{name}_coulomb", coulomb.T),
        "exchange": save(f"df_hessian_{name}_exchange", exchange.T),
        "cross_coulomb": save(f"df_hessian_{name}_cross_coulomb", cross_coulomb.T),
        "cross_exchange": save(f"df_hessian_{name}_cross_exchange", cross_exchange.T),
    }


def main() -> None:
    lib.num_threads(1)
    ref = molecule_reference()
    doc = {"cases": [case(ref, c["atoms"], c["name"]) for c in CASES]}
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
