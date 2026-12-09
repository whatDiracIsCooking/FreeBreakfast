"""The start orbitals of `casscf_df.json`'s closed-shell cases, for
fb-mcscf's `solve_device` test: each case's DF-CASSCF is solved from
them and its weighted energy held to the file's.

`casscf_df.json` (carried from `cpp-final:test/gtest/data/casscf/`,
written by `cpp-final:tools/emit/casscf_reference.py --only df`) records
each case's start, the CASCI over it, but not its orbitals: the C++ test
made them in process, from its own exact RHF and its pick by index or by
AVAS. fb-mcscf's tests have no SCF, and AVAS is out of the tree's scope,
so this script makes them by that tool's route and commits them: PySCF's
exact RHF over the tree's orbital basis document (`conv_tol` 1e-14,
`conv_tol_grad` 1e-11), then `sort_mo` of the case's `active`, the
frontier orbitals, or `mcscf.avas.AVAS` over the tree's `minao.json` at
the case's labels and threshold. Its check is the fixture's: the
density-fitted CASCI over the start, over the tree's cc-pVDZ-JKFIT
document, each root of the molecule's spin within 1e-9 hartree of the
recorded `casci` energies (the file's own stated drift).

The orbitals are written in the tree's AO order and normalization: PySCF
sorts an atom's shells by angular momentum where the tree keeps the BSE
document's order (6-31G's O is `1s 2s 2p 3s 3p` in the tree, `1s 2s 3s 2p
3p` in PySCF), so the rows are permuted, then divided by each function's
contraction norm d (`steps/tests/data/molecule.py`). Each is a '<f8'
Fortran-order .npy, nao x nmo, `casscf_start_<case>_c.npy`, and
`casscf_start.json` names them with the space each was picked for.

Beside them, cases of no fixture (`FAMILY`): HF in cc-pVDZ with CAS(4,3),
3sigma, one orbital of the 1pi pair and sigma* active, the other 1pi core
(`cpp-final:test/gtest/df_sacasscf_hessian_gpu.cpp`'s
`ContinuousFamilyIsRefused`, #1188), whose two-root average fb-mcscf's
`zvectors_device` test solves and refuses as singular. Its check is its
own: the exact RHF converged, and the DF-CASCI over the start below it.
`--only <case>` writes that case alone into the existing manifest.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=8 uv run --frozen --group tools python \\
        tools/emit/casscf_reference.py [--only <case>]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from pyscf import fci, mcscf, scf
from pyscf.mcscf import avas

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mcscf" / "gpu" / "tests" / "data"
FIXTURE = DATA / "casscf_df.json"
MANIFEST = DATA / "casscf_start.json"
AUX_BASIS = "cc-pvdz-jkfit"
# The fixture's stated drift between regenerations (its README).
AGREEMENT = 1e-9
# The closed-shell cases the loop is held to.
CASES = [
    "h2o_631g",
    "h2o_ccpvdz",
    "n2_ccpvdz",
    "h2co_ccpvdz_sa2",
    "h2co_ccpvdz_sa2_weighted",
    "n2_ccpvdz_triplet",
    "h2o_ccpvdz_avas",
]
# Cases of no fixture: the geometry (bohr), spaces and weights in the
# fixture's keys.
FAMILY = {
    "hf_ccpvdz_sa2": {
        "name": "hf_ccpvdz_sa2",
        "basis": "cc-pvdz",
        "aux_basis": {"naux": None},
        "atoms": [
            {"symbol": "H", "coord": [0.0, 0.0, 0.0]},
            {"symbol": "F", "coord": [0.0, 0.0, 0.917 / 0.529177210903]},
        ],
        "ncas": 3,
        "nelecas": 4,
        "ncore": 3,
        "active": [2, 3, 5],
        "avas": None,
        "weights": [0.5, 0.5],
        "casci": None,
    }
}
COMMAND = (
    "OMP_NUM_THREADS=8 uv run --frozen --group tools python "
    "tools/emit/casscf_reference.py"
)


def molecule_reference():
    """`steps/tests/data/molecule.py`, as a module."""
    spec = importlib.util.spec_from_file_location(
        "molecule_reference", ROOT / "steps" / "tests" / "data" / "molecule.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tree_rows(mol, atoms, basis) -> np.ndarray:
    """For each of the tree's AOs, its row in PySCF's: per atom the
    document's shells (a column of a general contraction a shell), stably
    sorted by angular momentum in PySCF, as `mol._bas` confirms."""
    blocks, at = [], 0
    for index, (symbol, _) in enumerate(atoms):
        shells = [
            (entry[0], 2 * entry[0] + 1)
            for entry in basis[symbol]
            for _ in range(len(entry[1]) - 1)
        ]
        pyscf_l = [
            int(mol.bas_angular(b))
            for b in range(mol.nbas)
            if mol.bas_atom(b) == index
            for _ in range(mol.bas_nctr(b))
        ]
        assert pyscf_l == sorted(ell for ell, _ in shells), symbol
        tree_at = []
        for ell, width in shells:
            tree_at.append((ell, width, at))
            at += width
        row = tree_at[0][2]
        for _, width, start in sorted(tree_at, key=lambda s: s[0]):
            blocks.append((start, row, width))
            row += width
    rows = np.empty(at, dtype=int)
    for start, row, width in blocks:
        rows[start : start + width] = np.arange(row, row + width)
    assert sorted(rows) == list(range(at))
    return rows


def start_orbitals(case, mf, ref, atoms):
    """The case's start, PySCF's AO order, and (ncas, nelecas)."""
    if case["avas"] is not None:
        symbols = sorted({s for s, _ in atoms})
        minao = {
            s: ref.basis_from_bse(ref.bse_document("minao", "basis"), s)
            for s in symbols
        }
        selection = avas.AVAS(
            mf,
            case["avas"]["labels"],
            threshold=case["avas"]["threshold"],
            minao=minao,
            verbose=0,
        )
        ncas, nelecas, mo = selection.kernel()
        return mo, int(ncas), int(nelecas)
    ncas, nelecas = case["ncas"], case["nelecas"]
    mo = mf.mo_coeff
    if case["active"] is not None:
        mo = mcscf.CASSCF(mf, ncas, nelecas).sort_mo(case["active"], base=0)
    return mo, ncas, nelecas


def casci_energies(mf, mo, ncas, nelec, nroots, auxmol, two_s):
    """The lowest `nroots` roots of spin S of the density-fitted CASCI."""
    mc = mcscf.CASCI(mf, ncas, nelec).density_fit(auxbasis=auxmol._basis)
    mc.fcisolver = fci.direct_spin1.FCI()
    mc.fcisolver.conv_tol = 1e-14
    mc.fcisolver.nroots = nroots
    fci.addons.fix_spin_(mc.fcisolver, ss=two_s * (two_s + 2) / 4)
    mc.verbose = 0
    return np.atleast_1d(mc.kernel(mo)[0]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="write this case alone into the manifest")
    only = parser.parse_args().only
    ref = molecule_reference()
    fixture = {c["name"]: c for c in json.loads(FIXTURE.read_text())["cases"]}
    fixture.update(FAMILY)
    manifest = {
        "fixture": FIXTURE.name,
        "aux_basis": AUX_BASIS,
        "provenance": COMMAND,
        "cases": {},
    }
    names = CASES + list(FAMILY)
    if only is not None:
        assert only in names, only
        manifest = json.loads(MANIFEST.read_text())
        names = [only]
    for name in names:
        case = fixture[name]
        atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
        symbols = sorted({s for s, _ in atoms})
        mols, norms, bases = [], [], []
        for spec, directory in [(case["basis"], "basis"), (AUX_BASIS, "aux_basis")]:
            doc = ref.bse_document(spec, directory)
            basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
            mols.append(
                ref.gto.M(atom=atoms, basis=basis, unit="Bohr", cart=False, verbose=0)
            )
            norms.append(
                np.array([n for s, _ in atoms for n in ref.contraction_norms(basis[s])])
            )
            bases.append(basis)
        mol, auxmol = mols
        assert case["aux_basis"]["naux"] in (None, auxmol.nao), name

        mf = scf.RHF(mol)
        mf.conv_tol = 1e-14
        mf.conv_tol_grad = 1e-11
        mf.max_cycle = 200
        mf.verbose = 0
        mf.kernel()
        assert mf.converged, name
        mo, ncas, nelecas = start_orbitals(case, mf, ref, atoms)
        assert (ncas, nelecas) == (case["ncas"], case["nelecas"]), name
        ncore = (mol.nelectron - nelecas) // 2
        assert ncore == case["ncore"], name
        two_s = case.get("multiplicity", 1) - 1
        nelec = ((nelecas + two_s) // 2, (nelecas - two_s) // 2)

        nroots = len(case["weights"])
        got = casci_energies(mf, mo, ncas, nelec, nroots, auxmol, two_s)
        if case["casci"] is None:
            print(f"{name}: RHF {mf.e_tot:.12f}, DF-CASCI {got}")
            assert max(got[:1]) < mf.e_tot, name
        for root, (e, want) in enumerate(
            zip(got, (case["casci"] or {"energies": got})["energies"], strict=True)
        ):
            off = abs(e - want)
            print(
                f"{name} root {root}: CASCI {e:.12f} against {want:.12f}, off {off:.1e}"
            )
            assert off <= AGREEMENT, (name, root)

        rows = tree_rows(mol, atoms, bases[0])
        c = mo[rows, :] / norms[0][:, None]
        path = DATA / f"casscf_start_{name}_c.npy"
        np.save(path, np.asfortranarray(c, dtype="<f8"), allow_pickle=False)
        manifest["cases"][name] = {
            "c": path.name,
            "nao": mol.nao,
            "nmo": c.shape[1],
            "ncore": ncore,
            "ncas": ncas,
            "nelec": list(nelec),
        }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
