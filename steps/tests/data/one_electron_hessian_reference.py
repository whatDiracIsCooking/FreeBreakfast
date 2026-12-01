"""PySCF's DF-RHF one-electron and nuclear Hessian terms, for fb-steps'
`one_electron_hessian_device` test: `pyscf.df.hessian.rhf._partial_hess_ejk`'s
`e1`, `Sum D d2h - Sum W d2S` with h = T + V the nuclei's own motion
included, and `hess_nuc`, the nuclear repulsion's second derivative, each
3 n_atom x 3 n_atom, element (x, y) at x = 3 A + k, y = 3 B + l
(`docs/hessian.md`, "The equations"), at PySCF's converged DF-RHF orbitals
(`conv_tol` 1e-12, and `conv_tol_grad` 1e-10, the tree's commutator
tolerance, since PySCF's default of its square root leaves the orbitals
1e-6 from stationary, which `e1` feels at first order). Before it writes,
it checks that `e1` plus `_partial_hess_ejk`'s `ej - ek` is
`partial_hess_elec`, and that each term is
symmetric within 1e-11 of its largest element and sums to zero over the
first atom (translational invariance) within 1e-10 of it.

The case, over the BSE documents the binary compiles in (`molecule.py`):
`h2o`, `df_hessian_reference.py`'s skew water in cc-pVDZ / cc-pVDZ-JKFIT
(bohr). A Hessian element is an energy's derivative, so it does not depend
on the functions' normalization, and the converged energy is the same in
the tree's unrenormalized contractions: the terms carry over as they are.

`one_electron_hessian.json` holds the atoms (bohr), the charge and
multiplicity, the sets, the energy, and the two terms as rows of
`3 n_atom` numbers each. BLAS is pinned to one thread, so a rerun writes
the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=8 uv run --group tools python \\
        steps/tests/data/one_electron_hessian_reference.py
"""

from __future__ import annotations

import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "8")

import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from pyscf.df.hessian import rhf as df_hessian  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "one_electron_hessian.json"

# Bohr: df_hessian_reference.py's skew water.
ATOMS = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
# Relative to each term's largest element.
SAME_TOLERANCE = 1e-11
SUM_RULE_TOLERANCE = 1e-10


def molecule_reference():
    """`molecule.py`, beside this script, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", HERE / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flat(hessian: np.ndarray) -> np.ndarray:
    """PySCF's (A, B, k, l) to (3 A + k, 3 B + l)."""
    n = 3 * hessian.shape[0]
    return hessian.transpose(0, 2, 1, 3).reshape(n, n)


def check(name: str, term: np.ndarray, n_atom: int) -> None:
    """The term is symmetric and translationally invariant."""
    scale = np.abs(term).max()
    assert np.abs(term - term.T).max() < SAME_TOLERANCE * scale, name
    drift = np.abs(term.reshape(n_atom, 3, -1).sum(axis=0)).max()
    assert drift < SUM_RULE_TOLERANCE * scale, (name, drift)


def main() -> None:
    ref = molecule_reference()
    symbols = sorted({symbol for symbol, _ in ATOMS})
    mols = []
    for spec, directory in [(BASIS, "basis"), (AUX_BASIS, "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(gto.M(atom=ATOMS, basis=basis, unit="Bohr", cart=False, verbose=0))
    mol, auxmol = mols
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.kernel()
    assert mf.converged
    hessian = df_hessian.Hessian(mf)
    eps, coeff, occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ
    e1, ej, ek = df_hessian._partial_hess_ejk(hessian, eps, coeff, occ)
    explicit = hessian.partial_hess_elec(eps, coeff, occ)
    assert (
        np.abs(e1 + ej - ek - explicit).max() < SAME_TOLERANCE * np.abs(explicit).max()
    )
    one_electron = flat(e1)
    nuclear = flat(hessian.hess_nuc(mol))
    for what, term in [("one_electron", one_electron), ("nuclear", nuclear)]:
        check(what, term, mol.natm)
    print(
        f"h2o: E {mf.e_tot:.12f}, max |one_electron| {np.abs(one_electron).max():.3e}, "
        f"max |nuclear_repulsion| {np.abs(nuclear).max():.3e}"
    )
    doc = {
        "name": "h2o",
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in ATOMS],
        "charge": 0,
        "multiplicity": 1,
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "energy": float(mf.e_tot),
        "one_electron": one_electron.tolist(),
        "nuclear_repulsion": nuclear.tolist(),
    }
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
