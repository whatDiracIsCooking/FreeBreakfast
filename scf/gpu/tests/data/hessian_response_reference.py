"""PySCF's DF-RHF CPHF solutions and Hessian response part, for fb-scf's
CPHF cases in `tests/cphf_device.rs` and fb-steps' `hessian_response_device`
test (`docs/hessian.md`, "The equations"): at PySCF's converged DF-RHF
orbitals, for every nuclear coordinate x = 3 A + k,

    B^x_ai = -F^(x)_ai + eps_i S^x_ai + [C_v^T G(D_S^x) C_o]_ai
    M U^x  = B^x
    H_resp = PySCF's df.hessian.rhf total - partial_hess_elec - hess_nuc

with F^(x) the skeleton Fock derivative of `make_h1` (auxbasis response 2),
D_S^x = 2 C_o S^x_oo C_o^T and G = J - K/2 over the same fitting set.

U is `solve_mo1`'s vo block, solved one column at a time through
`scf.cphf.solve` and the same response function to 1e-12 (PySCF's block
Krylov solve stalls near 1e-7 in the residual; its `lindep` is lowered so
the tolerance decides), and the response part is `hess_elec` at those
solutions less `partial_hess_elec`. Before it writes, it checks:

- U against a dense solve of M = diag(eps_a - eps_i) + 4 (ai|bj) - (ab|ij)
  - (aj|ib) over PySCF's DF MO integrals, at the B above, within 1e-9 of
  its largest element;
- the response part against the design's symmetric form
  -4 B.U - 2 (Sigma + Sigma^T) + 2 Omega + Theta over those pieces, within
  1e-9 of its largest element.

And B again at the tree's own orbitals, `orbitals_reference.py`'s case
`<name>_skew_ccpvdz` (`orbitals.json`; the same geometry, its run
directory's), the right-hand side fb-scf's case hands its CPHF: before it
writes, the dense solve at those orbitals, each orbital's sign aligned to
`c`, is held to U within 1e-8, the bar the case holds the tree's solve to
(the orbitals' commutator of 1e-10 moves B, and so U, at first order by
about as much). Run `orbitals_reference.py` first.

Cases, over the BSE documents the binary compiles in (`molecule.py`), the
SCF at `conv_tol` 1e-12 and `conv_tol_grad` 1e-10:

- `h2o`: `tools/emit/df_reference.py`'s skew water in cc-pVDZ /
  cc-pVDZ-JKFIT;
- `h2co`: `tools/emit/rhf_hessian_reference.py`'s skew formaldehyde in the
  same sets.

U and the Hessian are in the MO basis and energies' derivatives, so they do
not depend on the functions' normalization; an orbital's sign is arbitrary,
so a test aligns its orbitals' signs to `c` before it compares U. In
free_breakfast's normalization a function is PySCF's times its
contraction's norm d (`molecule.py`), so the tree's orbitals are PySCF's
with each row divided by d. Each case writes '<f8' Fortran-order .npy
files: `<name>_c` (nao x nao, the orbitals, ascending in energy),
`<name>_u` ((n_vir n_occ) x 3 n_atom, U^x_ai at a + n_vir i of column x)
and `<name>_response` (3 n_atom x 3 n_atom, element (x, y) at
x 3 n_atom + y of the flat data). `hessian_response.json` names them and
carries the atoms (bohr), the sets, nao, naux, nocc, the energy and the
orbital energies; `<name>_b` (the shape of `<name>_u`) is B at the tree's
orbitals, and `orbitals` names their case. BLAS and OpenMP are pinned to
one thread, so a rerun writes the same bytes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=6 uv run --frozen --group tools \\
        python scf/gpu/tests/data/hessian_response_reference.py
"""

from __future__ import annotations

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import functools  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pyscf import gto, lib, scf  # noqa: E402
from pyscf.df.hessian import rhf as df_hessian  # noqa: E402
from pyscf.hessian import rhf as rhf_hessian  # noqa: E402
from pyscf.scf import cphf  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "hessian_response.json"

# Bohr: df_reference.py's WATER_SKEW and rhf_hessian_reference.py's
# FORMALDEHYDE_SKEW, as df_hessian_reference.py's.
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
BASIS = "cc-pvdz"
AUX_BASIS = "cc-pvdz-jkfit"
CPHF_TOLERANCE = 1e-12
# PySCF's Krylov solver stops once a new direction's squared norm is under
# `lindep`, 1e-13 by default, whatever `tol` asks; lowered so `tol` decides.
KRYLOV_LINDEP = 1e-30
# The dense solve and the symmetric form against PySCF's, of the largest
# element: both sides' solves at the DF MO integrals' conditioning.
DENSE_TOLERANCE = 1e-9
# The dense solve at the tree's orbitals against U, fb-scf's case's bar.
TREE_TOLERANCE = 1e-8


def molecule_reference():
    """fb-steps' `molecule.py`, the tree's molecule in PySCF, as a module."""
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


def overlap_derivatives(mol) -> np.ndarray:
    """S^x, (3 n_atom, nao, nao), as solve_mo1 builds them."""
    s1 = -mol.intor("int1e_ipovlp", comp=3)
    out = np.zeros((3 * mol.natm, mol.nao, mol.nao))
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        for k in range(3):
            m = np.zeros((mol.nao, mol.nao))
            m[p0:p1] = s1[k, p0:p1]
            out[3 * atom + k] = m + m.T
    return out


def dense_m(mf, nocc: int) -> np.ndarray:
    """M over PySCF's DF MO integrals, row and column a + n_vir i."""
    c = mf.mo_coeff
    o, v = c[:, :nocc], c[:, nocc:]
    nv = v.shape[1]
    vovo = mf.with_df.ao2mo((v, o, v, o), compact=False).reshape(nv, nocc, nv, nocc)
    vvoo = mf.with_df.ao2mo((v, v, o, o), compact=False).reshape(nv, nv, nocc, nocc)
    # (a, i, b, j) <- 4 (ai|bj) - (ab|ij) - (aj|ib)
    a = 4 * vovo - vvoo.transpose(0, 2, 1, 3) - vovo.transpose(0, 3, 2, 1)
    eps = mf.mo_energy
    a += np.einsum("ab,ij->aibj", np.diag(eps[nocc:]), np.eye(nocc)) - np.einsum(
        "ab,ij->aibj", np.eye(nv), np.diag(eps[:nocc])
    )
    # Fortran order: index a + nv i.
    return a.transpose(1, 0, 3, 2).reshape(nv * nocc, nv * nocc)


def column_mo1(mf, h1ao, sx):
    """solve_mo1's mo1 and mo_e1, one column per scf.cphf.solve: per atom,
    mo1 (3, nao, nocc) in the AO basis and mo_e1 (3, nocc, nocc); and the vo
    blocks as (n_vir n_occ) x 3 n_atom."""
    mol = mf.mol
    c, eps, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    nocc = int((occ > 0).sum())
    fx = rhf_hessian.gen_vind(mf, c, occ)
    mo1s, e1s, columns = [], [], []
    for atom in range(mol.natm):
        mo1_atom, e1_atom = [], []
        for k in range(3):
            h1 = c.T @ h1ao[atom][k] @ c[:, :nocc]
            s1 = c.T @ sx[3 * atom + k] @ c[:, :nocc]
            mo1, e1 = cphf.solve(
                fx, eps, occ, h1[None], s1[None], max_cycle=200, tol=CPHF_TOLERANCE
            )
            mo1_atom.append(c @ mo1[0])
            e1_atom.append(e1[0])
            columns.append(mo1[0][nocc:].reshape(-1, order="F"))
        mo1s.append(np.array(mo1_atom))
        e1s.append(np.array(e1_atom))
    return mo1s, e1s, np.stack(columns, axis=1)


def symmetric_form(mf, h1ao, sx) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The design's symmetric form over PySCF's pieces, U from a dense
    solve; that U and B, each (n_vir n_occ) x 3 n_atom."""
    mol = mf.mol
    c, eps = mf.mo_coeff, mf.mo_energy
    nocc = int((mf.mo_occ > 0).sum())
    o, v = slice(0, nocc), slice(nocc, None)
    n = 3 * mol.natm
    fx_ao = np.array([h1ao[x // 3][x % 3] for x in range(n)])
    f_mo = np.einsum("mp,xmn,nq->xpq", c, fx_ao, c)
    s_mo = np.einsum("mp,xmn,nq->xpq", c, sx, c)

    def g(density):
        vj, vk = mf.get_jk(mol, density, hermi=1)
        return vj - 0.5 * vk

    d_s = np.array([2 * c[:, o] @ s_mo[x][o, o] @ c[:, o].T for x in range(n)])
    g_s = np.array([g(d_s[x]) for x in range(n)])
    b = (
        -f_mo[:, v, o]
        + s_mo[:, v, o] * eps[None, None, :nocc]
        + np.einsum("ma,xmn,ni->xai", c[:, v], g_s, c[:, o])
    )
    b_cols = np.stack([x.reshape(-1, order="F") for x in b], axis=1)
    u_cols = np.linalg.solve(dense_m(mf, nocc), b_cols)
    h = -4 * b_cols.T @ u_cols
    soo, foo = s_mo[:, o, o], f_mo[:, o, o]
    sigma = np.einsum("xij,yij->xy", soo, foo)
    h -= 2 * (sigma + sigma.T)
    h += 2 * np.einsum("xij,yij,ij->xy", soo, soo, eps[o, None] + eps[None, o])
    h += np.einsum("xmn,ymn->xy", d_s, g_s)
    return h, u_cols, b_cols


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
    # 3e-8, past the 1e-8 the test holds U to.
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.conv_tol_cpscf = CPHF_TOLERANCE
    mf.kernel()
    assert mf.converged
    nocc = int((mf.mo_occ > 0).sum())
    hobj = mf.Hessian()
    assert isinstance(hobj, df_hessian.Hessian)
    assert hobj.auxbasis_response == 2
    eps, coeff, occ = mf.mo_energy, mf.mo_coeff, mf.mo_occ

    h1ao = hobj.make_h1(coeff, occ)
    sx = overlap_derivatives(mol)
    mo1, mo_e1, u = column_mo1(mf, h1ao, sx)
    explicit = hobj.partial_hess_elec(eps, coeff, occ)
    total = hobj.hess_elec(eps, coeff, occ, mo1=mo1, mo_e1=mo_e1, h1ao=h1ao)
    response = flat(total - explicit)
    scale = np.abs(response).max()
    dense, u_dense, _ = symmetric_form(mf, h1ao, sx)
    err_u = np.abs(u_dense - u).max()
    assert err_u < DENSE_TOLERANCE * np.abs(u).max(), (name, "u", err_u)
    err_h = np.abs(dense - response).max()
    assert err_h < DENSE_TOLERANCE * scale, (name, "response", err_h, scale)
    print(
        f"{name}: nao {mol.nao}, naux {auxmol.nao}, nocc {nocc}, max |U| "
        f"{np.abs(u).max():.3e} (dense {err_u:.1e}), max |H_resp| {scale:.4f} "
        f"(symmetric form {err_h:.1e}, asymmetry "
        f"{np.abs(response - response.T).max():.1e})"
    )
    b, orbitals = at_the_trees_orbitals(mf, hobj, (sx, d), name, u)
    return {
        "name": name,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in atoms],
        "basis": BASIS,
        "aux_basis": AUX_BASIS,
        "charge": 0,
        "multiplicity": 1,
        "nao": int(mol.nao),
        "naux": int(auxmol.nao),
        "nocc": nocc,
        "energy": float(mf.e_tot),
        "mo_energies": [float(e) for e in eps],
        "c": save(f"hessian_response_{name}_c", coeff / d[:, None]),
        "u": save(f"hessian_response_{name}_u", u),
        "response": save(f"hessian_response_{name}_response", response.T),
        "orbitals": orbitals,
        "b": save(f"hessian_response_{name}_b", b),
    }


def at_the_trees_orbitals(mf, hobj, sx_and_d, name: str, u: np.ndarray):
    """B at `orbitals_reference.py`'s case `<name>_skew_ccpvdz`, the tree's
    orbitals, and the case's name; the dense solve there held to `u`, each
    orbital's sign aligned to PySCF's. Leaves `mf` at those orbitals."""
    sx, d = sx_and_d
    case = f"{name}_skew_ccpvdz"
    entries = json.loads((HERE / "orbitals.json").read_text())["cases"]
    entry = next(e for e in entries if e["name"] == case)
    c_ref = mf.mo_coeff
    nocc = int((mf.mo_occ > 0).sum())
    mf.mo_coeff = np.load(HERE / entry["c"]) * d[:, None]
    mf.mo_energy = np.load(HERE / entry["epsilon"])
    h1ao = hobj.make_h1(mf.mo_coeff, mf.mo_occ)
    _, u_tree, b = symmetric_form(mf, h1ao, sx)
    sign = np.sign(np.einsum("mp,mn,np->p", mf.mo_coeff, mf.get_ovlp(), c_ref))
    nv = sign.size - nocc
    flip = np.outer(sign[:nocc], sign[nocc:]).reshape(-1)[:, None]
    assert flip.size == nv * nocc
    err = np.abs(flip * u_tree - u).max()
    assert err < TREE_TOLERANCE, (case, "u at the tree's orbitals", err)
    print(f"{name}: at the tree's {case}, |U - U_pyscf| {err:.1e}")
    return b, case


def main() -> None:
    lib.num_threads(1)
    lib.krylov = functools.partial(lib.krylov, lindep=KRYLOV_LINDEP)
    ref = molecule_reference()
    doc = {"cases": [case(ref, c["atoms"], c["name"]) for c in CASES]}
    MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
