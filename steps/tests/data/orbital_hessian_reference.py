"""The lowest eigenvalues of the RHF orbital Hessians of
`tests/stability/stability_device.rs`: PySCF's DF-RHF in cc-pVDZ over cc-pVDZ-JKFIT
of water (`tests/data/h2o.xyz`) and of F2 at 3.0 Å
(`tests/data/f2_stretched.xyz`), and at its converged orbitals the real
singlet Hessian `M = A + B` and the real triplet one `M_T`,

    M_ai,bj   = δ_ab δ_ij (ε_a − ε_i) + 4 (ai|bj) − (ab|ij) − (aj|bi)
    M_T,ai,bj = δ_ab δ_ij (ε_a − ε_i)            − (ab|ij) − (aj|bi)

over PySCF's DF MO integrals, dense and diagonalized, each one's lowest
`ROOTS` eigenvalues into `orbital_hessian.json` (hartree). M is
`fb_scf::OrbitalHessian`'s singlet product, the CPHF's operator, and M_T
its triplet one. PySCF's `newton_ah.gen_g_hop_rhf` Hessian, which
`stability.rhf_internal` diagonalizes, is checked here to be `2 M`, and
`stability._gen_hop_rhf_external`'s RHF → UHF product, which
`stability(external=True)` diagonalizes, to be `M_T`, each on random
vectors to 1e-10 of their norm: M's eigenvalues are PySCF's internal
stability eigenvalues over 2, M_T's its external ones.

F2 at 3.0 Å has two RHF solutions (`chain_device.rs`); the reference is
the lower, internally stable one: PySCF's SCF is followed down its
internal instability (`stability.rhf_internal`, then the SCF again
from the rotated orbitals) until M has no eigenvalue under −1e-5, and the
energy is recorded, so a test can tell it reached the same solution.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=16 uv run --frozen --group tools python \\
        steps/tests/data/orbital_hessian_reference.py

Both sets are the BSE JSON documents the binary compiles in, read through
`molecule.py`; the eigenvalues are invariant under the contraction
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
from pyscf.scf import stability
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


def dense_m(mf, nocc: int, triplet: bool) -> np.ndarray:
    """M, or with `triplet` M_T, over PySCF's DF MO integrals, row and
    column a + n_vir i."""
    c = mf.mo_coeff
    o, v = c[:, :nocc], c[:, nocc:]
    nv = v.shape[1]
    vovo = mf.with_df.ao2mo((v, o, v, o), compact=False).reshape(nv, nocc, nv, nocc)
    vvoo = mf.with_df.ao2mo((v, v, o, o), compact=False).reshape(nv, nv, nocc, nocc)
    # (a, i, b, j) <- 4 (ai|bj) - (ab|ij) - (aj|ib), M_T without the 4 (ai|bj)
    m = (0 if triplet else 4) * vovo - vvoo.transpose(0, 2, 1, 3)
    m = m - vovo.transpose(0, 3, 2, 1)
    eps = mf.mo_energy
    m += np.einsum("ab,ij->aibj", np.diag(eps[nocc:]), np.eye(nocc)) - np.einsum(
        "ab,ij->aibj", np.eye(nv), np.diag(eps[:nocc])
    )
    # Fortran order: index a + nv i.
    return m.transpose(1, 0, 3, 2).reshape(nv * nocc, nv * nocc)


def scf_at(mol, auxmol, follow: bool):
    """PySCF's DF-RHF, followed down its internal instability with
    `follow` until M has no eigenvalue under -1e-5."""
    mf = scf.RHF(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    for _ in range(10 if follow else 0):
        mo, stable = stability.rhf_internal(mf, return_status=True)
        if stable:
            break
        dm = mf.make_rdm1(mo, mf.mo_occ)
        mf.kernel(dm)
    assert mf.converged
    return mf


def lowest(values: np.ndarray) -> dict:
    """The lowest ROOTS of `values`, ascending, each one's distance to
    the rest of the spectrum, and the largest."""
    return {
        "eigenvalues": [float(e) for e in values[:ROOTS]],
        "gaps": [
            float(
                min(
                    values[j + 1] - values[j],
                    values[j] - values[j - 1] if j else np.inf,
                )
            )
            for j in range(ROOTS)
        ],
        "largest": float(values[-1]),
    }


def case_of(name: str, xyz: str, follow: bool) -> dict:
    """One molecule's record."""
    ref = module("molecule_reference", MOLECULE)
    basis, aux = "cc-pvdz", "cc-pvdz-jkfit"
    mol, auxmol, _, _ = ref.named(ROOT / "tests" / "data" / xyz, basis, aux)
    mf = scf_at(mol, auxmol, follow)
    nocc = int((mf.mo_occ > 0).sum())
    nv = mol.nao - nocc
    m, mt = dense_m(mf, nocc, False), dense_m(mf, nocc, True)
    for a in (m, mt):
        assert np.abs(a - a.T).max() < 1e-12, "symmetric"

    # PySCF's internal stability Hessian is 2 M and its RHF -> UHF product
    # M_T: its x is (n_vir, n_occ) in C order, index a n_occ + i, ours
    # a + n_vir i.
    _, hop, _ = newton_ah.gen_g_hop_rhf(mf, mf.mo_coeff, mf.mo_occ)
    _, _, hop_t, _ = stability._gen_hop_rhf_external(mf, with_symmetry=False)
    rng = np.random.default_rng(2422)
    for ours_m, theirs_hop, scale in ((m, hop, 2.0), (mt, hop_t, 1.0)):
        for _ in range(3):
            x = rng.standard_normal((nv, nocc))
            ours = (ours_m @ x.T.reshape(-1)).reshape(nocc, nv).T
            theirs = theirs_hop(x.reshape(-1)).reshape(nv, nocc)
            off = np.abs(theirs - scale * ours).max() / np.abs(theirs).max()
            assert off < 1e-10, f"PySCF's product is {scale} M: {off:.1e}"

    singlet = lowest(np.linalg.eigvalsh(m))
    triplet = lowest(np.linalg.eigvalsh(mt))
    print(
        f"{name}: E {mf.e_tot:.12f}, nao {mol.nao}, naux {auxmol.nao}, "
        f"singlet {singlet['eigenvalues']}, triplet {triplet['eigenvalues']}"
    )
    return {
        "name": name,
        "xyz": xyz,
        "basis": basis,
        "aux_basis": aux,
        "nao": int(mol.nao),
        "naux": int(auxmol.nao),
        "n_occ": nocc,
        "energy": float(mf.e_tot),
        "singlet": singlet,
        "triplet": triplet,
    }


def main() -> None:
    cases = [
        case_of("h2o_ccpvdz", "h2o.xyz", False),
        case_of("f2_stretched_ccpvdz", "f2_stretched.xyz", True),
    ]
    out = {
        "description": "PySCF DF-RHF (spherical, conv_tol 1e-12, conv_tol_grad 1e-10) "
        "over this tree's data/basis and data/aux_basis files, F2's the internally "
        "stable solution: the lowest eigenvalues of the real singlet orbital Hessian "
        "M = A + B (PySCF's internal stability Hessian over 2) and of the real triplet "
        "one M_T (its RHF -> UHF product), dense, each one's distance to the rest of "
        "the spectrum, and the largest eigenvalue (hartree)",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "cases": {c["name"]: c for c in cases},
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
