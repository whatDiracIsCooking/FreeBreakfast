"""The lowest eigenvalues of the RHF orbital Hessian of
`tests/stability_device.rs`: PySCF's DF-RHF of water (`tests/data/h2o.xyz`)
in cc-pVDZ over cc-pVDZ-JKFIT, the real singlet Hessian
`M = A + B`, `M_ai,bj = δ_ab δ_ij (ε_a − ε_i) + 4 (ai|bj) − (ab|ij) −
(aj|bi)` over PySCF's DF MO integrals at its converged orbitals, dense and
diagonalized, its lowest `ROOTS` eigenvalues into `orbital_hessian.json`
(hartree). M is `fb_scf::OrbitalHessian`'s, the CPHF's operator; PySCF's
`newton_ah.gen_g_hop_rhf` Hessian, which `stability.rhf_internal`
diagonalizes, is checked here to be `2 M` on random vectors to 1e-10 of
their norm, so the eigenvalues are PySCF's stability eigenvalues over 2.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=16 uv run --frozen --group tools python \\
        steps/tests/data/orbital_hessian_reference.py

Both sets are the BSE JSON documents the binary compiles in, read through
`molecule.py`; M's eigenvalues are invariant under its contraction
normalization, an AO-basis change. The SCF is at `conv_tol` 1e-12 and
`conv_tol_grad` 1e-10, so the orbitals the eigenvalues are taken at are
converged past the test's bar.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import lib, scf
from pyscf.soscf import newton_ah

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MOLECULE = HERE / "molecule.py"
OUT = HERE / "orbital_hessian.json"
COMMAND = (
    "OMP_NUM_THREADS=16 uv run --frozen --group tools python "
    "steps/tests/data/orbital_hessian_reference.py"
)
ROOTS = 3


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def dense_m(mf, nocc: int) -> np.ndarray:
    """M over PySCF's DF MO integrals, row and column a + n_vir i."""
    c = mf.mo_coeff
    o, v = c[:, :nocc], c[:, nocc:]
    nv = v.shape[1]
    vovo = mf.with_df.ao2mo((v, o, v, o), compact=False).reshape(nv, nocc, nv, nocc)
    vvoo = mf.with_df.ao2mo((v, v, o, o), compact=False).reshape(nv, nv, nocc, nocc)
    # (a, i, b, j) <- 4 (ai|bj) - (ab|ij) - (aj|ib)
    m = 4 * vovo - vvoo.transpose(0, 2, 1, 3) - vovo.transpose(0, 3, 2, 1)
    eps = mf.mo_energy
    m += np.einsum("ab,ij->aibj", np.diag(eps[nocc:]), np.eye(nocc)) - np.einsum(
        "ab,ij->aibj", np.eye(nv), np.diag(eps[:nocc])
    )
    # Fortran order: index a + nv i.
    return m.transpose(1, 0, 3, 2).reshape(nv * nocc, nv * nocc)


def main() -> None:
    ref = module("molecule_reference", MOLECULE)
    case = {
        "name": "h2o_ccpvdz",
        "xyz": "h2o.xyz",
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    }
    mol, auxmol, _, _ = ref.named(
        ROOT / "tests" / "data" / case["xyz"], case["basis"], case["aux_basis"]
    )
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    nocc = int((mf.mo_occ > 0).sum())
    nv = mol.nao - nocc
    m = dense_m(mf, nocc)
    assert np.abs(m - m.T).max() < 1e-12, "M is symmetric"
    values = np.linalg.eigvalsh(m)

    # PySCF's stability Hessian is 2 M: its x is (n_vir, n_occ) in C order,
    # index a n_occ + i, ours a + n_vir i.
    _, hop, _ = newton_ah.gen_g_hop_rhf(mf, mf.mo_coeff, mf.mo_occ)
    rng = np.random.default_rng(2422)
    for _ in range(3):
        x = rng.standard_normal((nv, nocc))
        ours = (m @ x.T.reshape(-1)).reshape(nocc, nv).T
        theirs = hop(x.reshape(-1)).reshape(nv, nocc)
        off = np.abs(theirs - 2 * ours).max() / np.abs(theirs).max()
        assert off < 1e-10, f"PySCF's Hessian is 2 M: {off:.1e}"

    lowest = [float(e) for e in values[:ROOTS]]
    # Each root's distance to the rest of the spectrum.
    gaps = [
        float(
            min(values[j + 1] - values[j], values[j] - values[j - 1] if j else np.inf)
        )
        for j in range(ROOTS)
    ]
    print(
        f"{case['name']}: E {mf.e_tot:.12f}, nao {mol.nao}, naux {auxmol.nao}, "
        f"lowest {lowest}, next {values[ROOTS]:.8f}"
    )
    out = {
        "description": "PySCF DF-RHF (spherical, conv_tol 1e-12, conv_tol_grad 1e-10) "
        "over this tree's data/basis and data/aux_basis files: the lowest eigenvalues "
        "of the real singlet orbital Hessian M = A + B (PySCF's stability Hessian over "
        "2), dense, each one's distance to the rest of the spectrum, and the largest "
        "eigenvalue (hartree)",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "case": {
            **case,
            "nao": int(mol.nao),
            "naux": int(auxmol.nao),
            "n_occ": nocc,
            "energy": float(mf.e_tot),
            "eigenvalues": lowest,
            "gaps": gaps,
            "largest": float(values[-1]),
        },
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
