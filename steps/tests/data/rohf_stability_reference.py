"""The lowest eigenvalues of the ROHF orbital Hessian of
`tests/stability/stability_device.rs`'s open shells: PySCF's DF-ROHF in cc-pVDZ over
cc-pVDZ-JKFIT of the water cation (a doublet) and triplet methylene, at the
geometries of the committed runs the device case loads
(`tests/data/runs/{h2o_cation,ch2}_ccpvdz.xyz`), and at its converged
orbitals PySCF's ROHF orbital Hessian `M_RO`, `newton_ah.gen_g_hop_rohf`'s
product: the UHF one (`gen_g_hop_uhf`) restricted to the rotations both
spins share, closed -> open (beta's alone), closed -> virtual (both
spins', summed) and open -> virtual (alpha's alone). `stability.rohf_internal`,
which `stability(internal=True)` calls, diagonalizes `2 M_RO`. The matrix is
built dense from the product on the unit vectors and diagonalized; its lowest
`ROOTS` eigenvalues, each one's distance to the rest of the spectrum and the
largest go into `rohf_stability.json` (hartree), under `rohf`. The ROHF -> UHF
(external) check's operator is PySCF's UHF orbital Hessian at the same
orbitals, `gen_g_hop_uhf`'s product on the solution converted to UHF
(`scf.addons.convert_to_uhf`), whose double `stability.uhf_internal`
diagonalizes (PySCF's own `rohf_external` is not implemented); its lowest go
under `uhf`, its order under `uhf_rotations`.

Before writing, each case checks `fb_scf::OrbitalHessian`'s open mode in
numpy against PySCF's product on random vectors, to 1e-10 of their norm:
its layout (beta's rotations `(n - n_beta) x n_beta`, then the open ->
virtual ones `n_vir x n_open`, each column-major), its spin Fock matrices
formed from PySCF's Roothaan matrix and `delta = (Fa - Fb)/2 = -K(C_s C_sᵀ)/2`
(`C_s` the singly occupied orbitals) block by block, and its two J/K
densities a rotation, each a left factor against the alpha orbitals; and
its external mode the same way against `gen_g_hop_uhf`'s, its layout alpha's
rotations `n_vir x n_alpha`, then beta's `(n - n_beta) x n_beta`.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=6 uv run --frozen --group tools python \\
        steps/tests/data/rohf_stability_reference.py

Both sets are the BSE JSON documents the binary compiles in, read through
`molecule.py`; the eigenvalues are invariant under the contraction
normalization, an AO-basis change. The SCF is at `conv_tol` 1e-12 and
`conv_tol_grad` 1e-10, the fixtures' commutator tolerance, and each solution
is checked internally stable by PySCF's own `stability(internal=True)`.
`tests/pytest/test_rohf_stability_reference.py` guards the file.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.soscf import newton_ah

HERE = Path(__file__).resolve().parent
MOLECULE = HERE / "molecule.py"
RUNS = HERE / "runs"
OUT = HERE / "rohf_stability.json"
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools python "
    "steps/tests/data/rohf_stability_reference.py"
)
ROOTS = 3
CONV_TOL, CONV_TOL_GRAD = 1e-12, 1e-10
CASES = [("h2o_cation_ccpvdz", 1, 1), ("ch2_ccpvdz", 0, 2)]


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ours(mf, c_occ: int, a_occ: int):
    """`fb_scf::OrbitalHessian`'s open product, as the GPU forms it, on
    vectors in its layout."""
    c = mf.mo_coeff
    n = c.shape[1]
    m, v, u = a_occ - c_occ, n - a_occ, n - c_occ
    c_a, c_v, c_ov, c_s = c[:, :a_occ], c[:, a_occ:], c[:, c_occ:], c[:, c_occ:a_occ]
    fe = c.T @ mf.get_fock() @ c
    _, k = mf.get_jk(dm=c_s @ c_s.T, hermi=1)
    delta = -0.5 * (c.T @ k @ c)
    fa, fb = fe + delta, fe - delta
    cl, op, vi = slice(0, c_occ), slice(c_occ, a_occ), slice(a_occ, n)
    fa[cl, op] += delta[cl, op]
    fa[op, cl] += delta[op, cl]
    fb[op, vi] -= delta[op, vi]
    fb[vi, op] -= delta[vi, op]

    def product(z):
        xb = z[: u * c_occ].reshape(c_occ, u).T
        xvo = z[u * c_occ :].reshape(m, v).T
        xa = np.hstack((xb[m:], xvo))
        la = c_v @ xa
        lb = np.hstack((c_ov @ xb, np.zeros((n, m))))
        da, db = la @ c_a.T + c_a @ la.T, lb @ c_a.T + c_a @ lb.T
        vj, vk = mf.get_jk(dm=np.array([da, db]), hermi=1)
        ga, gb = vj[0] + vj[1] - vk[0], vj[0] + vj[1] - vk[1]
        ya = c_v.T @ ga @ c_a + fa[vi, vi] @ xa - xa @ fa[:a_occ, :a_occ]
        yb = c_ov.T @ gb @ c[:, :c_occ] + fb[c_occ:, c_occ:] @ xb
        yb -= xb @ fb[cl, cl]
        yb[m:] += ya[:, :c_occ]
        return np.concatenate((yb.T.ravel(), ya[:, c_occ:].T.ravel()))

    def external(z):
        """The ROHF -> UHF product, the UHF Hessian at C: alpha's `n_vir x
        n_alpha` rotations, then beta's `(n - n_beta) x n_beta`, each
        column-major; its two densities a rotation those of `product`."""
        xa = z[: v * a_occ].reshape(a_occ, v).T
        xb = z[v * a_occ :].reshape(c_occ, u).T
        la = c_v @ xa
        lb = np.hstack((c_ov @ xb, np.zeros((n, m))))
        da, db = la @ c_a.T + c_a @ la.T, lb @ c_a.T + c_a @ lb.T
        vj, vk = mf.get_jk(dm=np.array([da, db]), hermi=1)
        ga, gb = vj[0] + vj[1] - vk[0], vj[0] + vj[1] - vk[1]
        ya = c_v.T @ ga @ c_a + fa[vi, vi] @ xa - xa @ fa[:a_occ, :a_occ]
        yb = c_ov.T @ gb @ c[:, :c_occ] + fb[c_occ:, c_occ:] @ xb
        yb -= xb @ fb[cl, cl]
        return np.concatenate((ya.T.ravel(), yb.T.ravel()))

    def to_pyscf(z):
        """`z` as PySCF's ROHF variables, its mask's C order."""
        kappa = np.zeros((n, n))
        kappa[c_occ:, :c_occ] = z[: u * c_occ].reshape(c_occ, u).T
        kappa[a_occ:, c_occ:a_occ] = z[u * c_occ :].reshape(m, v).T
        occ = mf.mo_occ
        mask = ((occ == 0)[:, None] & (occ > 0)) | ((occ < 2)[:, None] & (occ == 2))
        return kappa[mask], mask, kappa

    return product, to_pyscf, u * c_occ + v * m, external


def lowest_of(hop, size: int) -> dict:
    """The lowest `ROOTS` eigenvalues of the symmetric operator `hop` of
    order `size`, dense, each one's distance to the rest of the spectrum,
    and the largest."""
    dense = np.array([hop(e) for e in np.eye(size)]).T
    assert np.abs(dense - dense.T).max() < 1e-10 * np.abs(dense).max(), "symmetric"
    values = np.linalg.eigvalsh((dense + dense.T) / 2)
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


def case_of(ref, name: str, charge: int, spin: int) -> dict:
    """One open shell's record."""
    atoms = ref.read_xyz(RUNS / f"{name}.xyz")
    symbols = sorted({s for s, _ in atoms})
    orb_doc = ref.bse_document("cc-pvdz", "basis")
    aux_doc = ref.bse_document("cc-pvdz-jkfit", "aux_basis")
    mol = gto.M(
        atom=atoms,
        basis={s: ref.basis_from_bse(orb_doc, s) for s in symbols},
        unit="Bohr",
        charge=charge,
        spin=spin,
        cart=False,
        verbose=0,
    )
    mf = scf.ROHF(mol).density_fit(
        auxbasis={s: ref.basis_from_bse(aux_doc, s) for s in symbols}
    )
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = CONV_TOL, CONV_TOL_GRAD, 200
    mf.kernel()
    if not mf.converged:
        raise SystemExit(f"{name}: not converged, nothing written")
    _, _, stable, _ = mf.stability(return_status=True)
    assert stable, f"{name} is not internally stable"
    a_occ, c_occ = mol.nelec

    _, hop, _ = newton_ah.gen_g_hop_rohf(
        mf, mf.mo_coeff, mf.mo_occ, with_symmetry=False
    )
    product, to_pyscf, size, external = ours(mf, c_occ, a_occ)
    rng = np.random.default_rng(2513)
    for _ in range(3):
        z = rng.standard_normal(size)
        x, mask, kappa = to_pyscf(z)
        theirs = np.zeros_like(kappa)
        theirs[mask] = hop(x)
        back = np.zeros_like(kappa)
        back[mask] = to_pyscf(product(z))[0]
        off = np.abs(theirs - back).max() / np.abs(theirs).max()
        assert off < 1e-10, f"{name}: the open product is PySCF's: {off:.1e}"

    lowest = lowest_of(hop, size)

    # ROHF -> UHF: PySCF's UHF Hessian at the ROHF orbitals, the operator
    # `uhf_internal` diagonalizes (twice it) at the solution taken as UHF's.
    uhf = scf.addons.convert_to_uhf(mf)
    _, hop_u, _ = newton_ah.gen_g_hop_uhf(
        uhf, uhf.mo_coeff, uhf.mo_occ, with_symmetry=False
    )
    va, vb = mol.nao - a_occ, mol.nao - c_occ
    size_u = va * a_occ + vb * c_occ

    def to_uhf(z):
        """`z` in PySCF's UHF order, each spin's `(n_vir, n_occ)` C order."""
        za = z[: va * a_occ].reshape(a_occ, va).T.ravel()
        zb = z[va * a_occ :].reshape(c_occ, vb).T.ravel()
        return np.concatenate((za, zb))

    for _ in range(3):
        z = rng.standard_normal(size_u)
        theirs, back = hop_u(to_uhf(z)), to_uhf(external(z))
        off = np.abs(theirs - back).max() / np.abs(theirs).max()
        assert off < 1e-10, f"{name}: the external product is PySCF's: {off:.1e}"
    uhf_lowest = lowest_of(hop_u, size_u)
    print(
        f"{name}: E {mf.e_tot:.12f}, nao {mol.nao}, n_alpha {a_occ}, n_beta {c_occ}, "
        f"rotations {size}, lowest {lowest['eigenvalues']}, "
        f"UHF rotations {size_u}, lowest {uhf_lowest['eigenvalues']}"
    )
    return {
        "name": name,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "charge": charge,
        "multiplicity": spin + 1,
        "nao": int(mol.nao),
        "n_alpha": int(a_occ),
        "n_beta": int(c_occ),
        "rotations": int(size),
        "energy": float(mf.e_tot),
        "rohf": lowest,
        "uhf_rotations": int(size_u),
        "uhf": uhf_lowest,
    }


def main() -> None:
    ref = module("molecule_reference", MOLECULE)
    out = {
        "description": "PySCF DF-ROHF (spherical, conv_tol 1e-12, conv_tol_grad "
        "1e-10, internally stable) over this tree's data/basis and data/aux_basis "
        "files, at the committed runs' geometries: the lowest eigenvalues of the "
        "ROHF orbital Hessian M_RO (newton_ah.gen_g_hop_rohf's product; "
        "stability.rohf_internal's Hessian over 2), and of the UHF one at the same "
        "orbitals, the ROHF -> UHF check's (newton_ah.gen_g_hop_uhf's product; "
        "stability.uhf_internal's Hessian over 2), dense, each one's distance to "
        "the rest of the spectrum, and the largest eigenvalue (hartree)",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "conv_tol": CONV_TOL,
        "conv_tol_grad": CONV_TOL_GRAD,
        "cases": {c["name"]: c for c in (case_of(ref, *case) for case in CASES)},
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
