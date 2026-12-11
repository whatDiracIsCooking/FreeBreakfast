"""The conventional mode's SCF references of `tests/device/conventional_device.rs`:
PySCF's exact (non-DF) RHF of water and ROHF of the water cation's doublet,
cc-pVDZ, in `conventional_scf.json`, keyed as `df_rohf.json` (with no
`aux_basis`: the mode has no fitting set). Water is the workspace's
`tests/data/h2o.xyz`, the DF-RHF chain's; the cation is `df_rohf.json`'s
`h2o_cation_ccpvdz`, the case `scf_open`'s DF test runs. `conv_tol` 1e-12,
`conv_tol_grad` 1e-10, internally stable, total energy, nuclear repulsion
and orbital energies (hartree; the ROHF's the eigenvalues of PySCF's
default Roothaan effective Fock matrix). Coordinates in bohr.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=16 uv run --frozen --group tools python \\
        steps/tests/data/conventional_scf_reference.py

The basis is the BSE JSON document the binary compiles in, read through
`molecule.py` (whose doc has the contraction normalization; the energies
are invariant under it).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, scf

HERE = Path(__file__).resolve().parent
MOLECULE = HERE / "molecule.py"
WATER = HERE.parents[2] / "tests" / "data" / "h2o.xyz"
CATION = HERE / "df_rohf.json"
OUT = HERE / "conventional_scf.json"
COMMAND = (
    "OMP_NUM_THREADS=16 uv run --frozen --group tools python "
    "steps/tests/data/conventional_scf_reference.py"
)


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cases(ref) -> list[dict]:
    """Water, closed, and the cation, open, each its atoms in bohr."""
    water = [
        {"symbol": s, "z": int(gto.charge(s)), "coord": list(r)}
        for s, r in ref.read_xyz(WATER)
    ]
    cation = next(
        c
        for c in json.loads(CATION.read_text())["df_rohf"]
        if c["name"] == "h2o_cation_ccpvdz"
    )
    return [
        {
            "name": "h2o_ccpvdz",
            "basis": "cc-pvdz",
            "charge": 0,
            "spin": 0,
            "atoms": water,
        },
        {
            "name": "h2o_cation_ccpvdz",
            "basis": "cc-pvdz",
            "charge": 1,
            "spin": 1,
            "atoms": cation["atoms"],
        },
    ]


def scf_case(ref, case: dict) -> dict:
    """One exact RHF or ROHF reference, internally stable."""
    atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
    symbols = sorted({s for s, _ in atoms})
    doc = ref.bse_document(case["basis"], "basis")
    mol = gto.M(
        atom=atoms,
        basis={s: ref.basis_from_bse(doc, s) for s in symbols},
        unit="Bohr",
        charge=case["charge"],
        spin=case["spin"],
        cart=False,
        verbose=0,
    )
    mf = scf.RHF(mol) if case["spin"] == 0 else scf.ROHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise SystemExit(f"{case['name']}: not converged, nothing written")
    _, _, stable, _ = mf.stability(return_status=True)
    assert stable, f"{case['name']} is not internally stable"
    n_alpha, n_beta = mol.nelec
    print(
        f"{case['name']}: E {mf.e_tot:.12f}, n_alpha {n_alpha}, n_beta {n_beta}, "
        f"nao {mol.nao}"
    )
    return {
        **{k: case[k] for k in ("name", "basis", "charge", "spin")},
        "multiplicity": case["spin"] + 1,
        "atoms": case["atoms"],
        "nao": int(mol.nao),
        "electrons": int(mol.nelectron),
        "n_alpha": int(n_alpha),
        "n_beta": int(n_beta),
        "energy": float(mf.e_tot),
        "nuclear_repulsion": float(mol.energy_nuc()),
        "mo_energies": [float(e) for e in mf.mo_energy],
    }


def main() -> None:
    ref = module("molecule_reference", MOLECULE)
    out = {
        "description": "PySCF exact (non-DF) RHF and ROHF (spherical, conv_tol "
        "1e-12, conv_tol_grad 1e-10, internally stable) over this tree's "
        "data/basis files, keyed as df_rohf.json with no aux_basis: total "
        "energy, nuclear repulsion and orbital energies (hartree; the ROHF's "
        "the eigenvalues of PySCF's default Roothaan effective Fock); "
        "coordinates in bohr",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "scf": [scf_case(ref, case) for case in cases(ref)],
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
