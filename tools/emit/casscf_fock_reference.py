"""The orbitals and the weighted RDMs of `casscf_df.json`'s water case at
its two recorded points, for fb-mcscf's `fock_device` test: the start
(the CASCI over the exact RHF's orbitals, sorted by the case's `active`)
and the converged, polished DF-CASSCF minimum. `casscf_df.json` (carried
from `cpp-final:test/gtest/data/casscf/`, written by
`cpp-final:tools/emit/casscf_reference.py`) records each point's energy
and gradient but not the orbitals or the RDMs, which this script
regenerates by the same route and checks against it: the CASCI energy and
the converged energy each within 1e-9 hartree of the recorded one (the
file's own stated drift), and the CASCI's |g| within 1e-9 of its
`gradient_norm`.

The route is that tool's: PySCF's RHF over the tree's cc-pVDZ document
(`conv_tol` 1e-14, `conv_tol_grad` 1e-11), `sort_mo` of `active`, then
`mcscf.CASSCF(...).density_fit` over the tree's cc-pVDZ-JKFIT document,
`mc1step` at `conv_tol` 1e-12 and `conv_tol_grad` 1e-7 with the CI at
1e-14, and Newton steps over the fixed-CI orbital Hessian with the CI
re-solved, until |g| < 1e-10. g is twice `gen_g_hop`'s, the derivative of
E itself.

In free_breakfast's normalization a function is PySCF's times its
contraction's norm d (`steps/tests/data/molecule.py`): the orbitals
written are PySCF's with each row divided by d, and the core Hamiltonian
PySCF's times d_m d_n. The files are '<f8' Fortran-order .npy:
`casscf_fock_h` (nao x nao), and per point `casscf_fock_<point>_c`
(nao x nmo), `_gamma` (ncas x ncas, gamma_tu at t + ncas u) and `_gamma2`
(ncas^4, make_rdm12's Gamma_tuvw at t + ncas (u + ncas (v + ncas w)),
E = E_core + sum h_eff gamma + 1/2 sum (tu|vw) Gamma);
`casscf_fock.json` names them and carries the sizes and E_nuc.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_fock_reference.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, mcscf, scf
from pyscf.mcscf import mc1step

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
FIXTURE = DATA / "casscf_df.json"
MANIFEST = DATA / "casscf_fock.json"
CASE = "h2o_ccpvdz"
AUX_BASIS = "cc-pvdz-jkfit"
# The fixture's stated drift between regenerations (its README).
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


def save(name: str, array: np.ndarray) -> str:
    """One '<f8' Fortran-order .npy in the test's data; its file name."""
    path = DATA / f"{name}.npy"
    np.save(path, np.asfortranarray(array, dtype="<f8"), allow_pickle=False)
    return path.name


def casscf(mf, ncas, nelecas, auxmol):
    """The density-fitted CASSCF at the fixture tool's tolerances."""
    mc = mcscf.CASSCF(mf, ncas, nelecas).density_fit(auxbasis=auxmol._basis)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-7
    mc.max_cycle_macro = 50
    mc.fcisolver.conv_tol = 1e-14
    mc.fcisolver.conv_tol_residual = 1e-9
    mc.ah_start_tol = 1e-10
    mc.ah_conv_tol = 1e-14
    mc.verbose = 0
    return mc


def point(mc, mo):
    """The CASCI over `mo`: its energy, gamma, Gamma, g and the fixed-CI H."""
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
    return float(energy), dm1, dm2, g, hessian


def close(what: str, got: float, want: float) -> None:
    off = abs(got - want)
    print(f"{what}: {got:.12f} against {want:.12f}, off {off:.1e}")
    assert off <= AGREEMENT, what


def main() -> None:
    ref = molecule_reference()
    case = next(
        c for c in json.loads(FIXTURE.read_text())["cases"] if c["name"] == CASE
    )
    atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
    symbols = sorted({symbol for symbol, _ in atoms})
    mols, norms = [], []
    for spec, directory in [(case["basis"], "basis"), (AUX_BASIS, "aux_basis")]:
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
    assert auxmol.nao == case["aux_basis"]["naux"]

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    ncas, nelecas = case["ncas"], case["nelecas"]
    mc = casscf(mf, ncas, nelecas, auxmol)
    assert mc.ncore == case["ncore"]
    start = mc.sort_mo(case["active"], base=0)

    e_start, dm1_start, dm2_start, g_start, _ = point(mc, start)
    close("the CASCI energy", e_start, case["casci"]["energy"])
    close(
        "the CASCI's |g|",
        float(np.linalg.norm(g_start)),
        case["casci"]["gradient_norm"],
    )

    mc.kernel(start)
    assert mc.converged
    polished = mc.mo_coeff
    for _ in range(POLISH_STEPS):
        energy, dm1, dm2, g, hessian = point(mc, polished)
        if np.linalg.norm(g) < POLISH_GRAD:
            break
        x = -np.linalg.solve(hessian, g)
        polished = polished @ mc1step.expmat(mc.unpack_uniq_var(x))
    else:
        raise AssertionError(f"the polish did not reach |g| {POLISH_GRAD}")
    close("the converged energy", energy, case["casscf"]["energy"])
    print(f"converged |g| {np.linalg.norm(g):.2e}")

    manifest = {
        "case": CASE,
        "fixture": FIXTURE.name,
        "atoms": [{"symbol": s, "coord": list(xyz)} for s, xyz in atoms],
        "basis": case["basis"],
        "aux_basis": AUX_BASIS,
        "nao": mol.nao,
        "naux": auxmol.nao,
        "nmo": mf.mo_coeff.shape[1],
        "ncore": case["ncore"],
        "ncas": ncas,
        "e_nuc": float(mol.energy_nuc()),
        "h": save("casscf_fock_h", mf.get_hcore() * d[:, None] * d[None, :]),
        "points": {},
        "provenance": "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
        "tools/emit/casscf_fock_reference.py",
    }
    for name, mo, one, two in [
        ("start", start, dm1_start, dm2_start),
        ("converged", polished, dm1, dm2),
    ]:
        manifest["points"][name] = {
            "c": save(f"casscf_fock_{name}_c", mo / d[:, None]),
            "gamma": save(f"casscf_fock_{name}_gamma", one),
            "gamma2": save(f"casscf_fock_{name}_gamma2", two),
        }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
