"""The committed start of a carried NEVPT2 Hessian golden's reference point,
for fb-mcscf's `common::reference_point` (#4031): the one-root DF-CASSCF's
orbitals at the golden's geometry, which the test converges again from
with this tree's own solver and canonicalizes.

The route is the golden's (`cpp-final:tools/nevpt2_hessian/nevpt2_hessian.py`):
PySCF's RHF over the tree's basis document (`conv_tol` 1e-14,
`conv_tol_grad` 1e-11), `sort_mo` of the golden's `active` (base 0), then
`mcscf.CASSCF(...).density_fit` over the tree's cc-pVDZ-JKFIT document,
`mc1step` at `conv_tol` 1e-12 and `conv_tol_grad` 1e-7 with the CI at
1e-14, and Newton steps over the fixed-CI orbital Hessian with the CI
re-solved, until |g| < 1e-10. The energy is checked against the golden's
`energies.casscf` within 1e-9 hartree.

Only the orbitals are written: the test's CI is its own solver's lowest
root at them, so no determinant order is carried across. In
free_breakfast's normalization a function is PySCF's times its
contraction's norm d (`steps/tests/data/molecule.py`), so the orbitals
written are PySCF's with each row divided by d, in PySCF's AO order
(the test maps the rows by `common::pyscf_rows`), as one '<f8'
Fortran-order `nao x nmo` .npy, `nevpt2_point_<case>_c.npy`.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/nevpt2_reference_point.py nh3_cs_sto3g
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, mcscf, scf
from pyscf.mcscf import mc1step

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
GOLDENS = DATA / "nevpt2_hessian"
AUX_BASIS = "cc-pvdz-jkfit"
AGREEMENT = 1e-9
POLISH_GRAD = 1e-10
POLISH_STEPS = 50


def molecule_reference():
    """`steps/tests/data/molecule.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", ROOT / "steps" / "tests" / "data" / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def casscf(mf, ncas, nelecas, auxmol):
    """The density-fitted CASSCF at the golden tool's tolerances."""
    mc = mcscf.CASSCF(mf, ncas, nelecas).density_fit(auxbasis=auxmol._basis)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-7
    mc.max_cycle_macro = 100
    mc.fcisolver.conv_tol = 1e-14
    mc.fcisolver.conv_tol_residual = 1e-9
    mc.ah_start_tol = 1e-10
    mc.ah_conv_tol = 1e-14
    mc.verbose = 0
    return mc


def point(mc, mo):
    """The CASCI over `mo`: its energy, g and the fixed-CI H."""
    ncas, nelec = mc.ncas, mc.nelecas
    h1, e_core = mc.get_h1eff(mo)
    eri = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-14
    energy, ci = solver.kernel(h1, eri, ncas, nelec, ecore=e_core)
    dm1, dm2 = fci.direct_spin1.make_rdm12(ci, ncas, nelec)
    mc.mo_coeff = mo
    half_g, _, h_op, _ = mc1step.gen_g_hop(mc, mo, 1, dm1, dm2, mc.ao2mo(mo))
    g = 2 * half_g
    hessian = 2 * np.column_stack([h_op(e) for e in np.eye(g.size)])
    return float(energy), g, hessian


def main(name: str) -> None:
    ref = molecule_reference()
    case = json.loads((GOLDENS / f"{name}.json").read_text())
    assert case["weights"] == [1.0], f"{name}: one root"
    atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
    symbols = sorted({symbol for symbol, _ in atoms})
    mols, norms = [], []
    for spec, directory in [
        (case["basis"]["name"], "basis"),
        (AUX_BASIS, "aux_basis"),
    ]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(
            ref.gto.M(atom=atoms, basis=basis, unit="Bohr", cart=False, verbose=0)
        )
        norms.append(
            np.array([n for s, _ in atoms for n in ref.contraction_norms(basis[s])])
        )
    mol, auxmol = mols
    d = norms[0]
    assert mol.nao == case["nao"], f"{name}: {mol.nao} AOs"
    assert auxmol.nao == case["aux_basis"]["naux"], f"{name}: {auxmol.nao} aux"

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    mc = casscf(mf, case["ncas"], case["nelecas"], auxmol)
    assert mc.ncore == case["ncore"], f"{name}: {mc.ncore} core"
    start = mc.sort_mo(case["active"], base=0)
    mc.kernel(start)
    assert mc.converged
    polished = mc.mo_coeff
    for _ in range(POLISH_STEPS):
        energy, g, hessian = point(mc, polished)
        if np.linalg.norm(g) < POLISH_GRAD:
            break
        x = -np.linalg.solve(hessian, g)
        polished = polished @ mc1step.expmat(mc.unpack_uniq_var(x))
    else:
        raise AssertionError(f"the polish did not reach |g| {POLISH_GRAD}")
    want = case["energies"]["casscf"]
    off = abs(energy - want)
    norm = np.linalg.norm(g)
    print(f"{name}: E {energy:.12f} against {want:.12f}, off {off:.1e}; |g| {norm:.1e}")
    assert off <= AGREEMENT, f"{name}: the energy is off by {off:e}"
    path = DATA / f"nevpt2_point_{name}_c.npy"
    np.save(
        path, np.asfortranarray(polished / d[:, None], dtype="<f8"), allow_pickle=False
    )
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1])
