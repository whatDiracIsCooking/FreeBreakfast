"""The core-valence DF-RHF energy of `tests/device/chain_device.rs`: PySCF's
DF-RHF of water (the workspace's `tests/data/h2o.xyz`, the chain's) in
cc-pCVDZ over cc-pCVDZ-acCD-6-6, both the BSE JSON documents the binary
compiles in (`data/basis/cc-pCVDZ.json`, whose H is cc-pVDZ's, and
`data/aux_basis/cc-pCVDZ-acCD-6-6.json`), never PySCF's own tables.

`conv_tol` 1e-12, `conv_tol_grad` 1e-10, internally stable, as
`conventional_scf_reference.py`'s; the total energy and nuclear repulsion,
hartree, in `core_valence.json`, keyed as `znh2_g.json`'s case. Coordinates
in bohr, at CODATA 2018's Bohr radius (`molecule.py`); the energy is
invariant under the contraction normalization `molecule.py` describes.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --frozen \\
        --group tools python steps/tests/data/core_valence_reference.py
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
OUT = HERE / "core_valence.json"
COMMAND = (
    "OMP_NUM_THREADS=12 UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --frozen "
    "--group tools python steps/tests/data/core_valence_reference.py"
)


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> None:
    ref = module("molecule_reference", MOLECULE)
    case = {
        "name": "h2o_ccpcvdz",
        "xyz": WATER.name,
        "basis": "cc-pCVDZ",
        "aux_basis": "cc-pCVDZ-acCD-6-6",
        "charge": 0,
        "spin": 0,
        "multiplicity": 1,
        "atoms": [
            {"symbol": s, "z": int(gto.charge(s)), "coord": list(r)}
            for s, r in ref.read_xyz(WATER)
        ],
    }
    atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
    symbols = sorted({s for s, _ in atoms})
    orb_doc = ref.bse_document(case["basis"], "basis")
    aux_doc = ref.bse_document(case["aux_basis"], "aux_basis")
    mol = gto.M(
        atom=atoms,
        basis={s: ref.basis_from_bse(orb_doc, s) for s in symbols},
        unit="Bohr",
        cart=False,
        verbose=0,
    )
    auxbasis = {s: ref.basis_from_bse(aux_doc, s) for s in symbols}
    mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise SystemExit("not converged, nothing written")
    _, stable = mf.stability(return_status=True)[0:3:2]
    assert stable, "not internally stable"
    auxmol = mf.with_df.auxmol
    print(f"{case['name']}: E {mf.e_tot:.12f}, nao {mol.nao}, naux {auxmol.nao}")
    out = {
        "description": "PySCF DF-RHF (spherical, conv_tol 1e-12, conv_tol_grad "
        "1e-10, internally stable) of water in this tree's cc-pCVDZ over its "
        "cc-pCVDZ-acCD-6-6: total energy and nuclear repulsion (hartree); "
        "coordinates in bohr",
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
            "electrons": int(mol.nelectron),
            "energy": float(mf.e_tot),
            "nuclear_repulsion": float(mol.energy_nuc()),
        },
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
