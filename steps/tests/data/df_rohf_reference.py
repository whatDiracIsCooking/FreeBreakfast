"""The open shell with no beta electron of `tests/device/rohf_device.rs`: PySCF's
DF-ROHF of triplet H2 (both electrons alpha, 1.4 bohr apart, off every
axis), cc-pVDZ over cc-pVDZ-JKFIT, in
`df_rohf_no_beta.json`, as the C++ tree's `cpp-final:tools/emit/df_reference.py`
wrote `df_rohf.json`'s cases: the same keys, `conv_tol` 1e-12,
`conv_tol_grad` 1e-9, internally stable, total energy, nuclear repulsion and
orbital energies (the eigenvalues of PySCF's default Roothaan effective
Fock matrix, hartree). Coordinates in bohr.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=12 uv run --frozen --group tools python \\
        steps/tests/data/df_rohf_reference.py

Both sets are the BSE JSON documents the binary compiles in, read through
`molecule.py` (whose doc has the contraction normalization; the energies
are invariant under it). No beta electron: the loop's every pass after
the guess's is `Pass::Alpha`, J and K of the alpha density alone. Two
electrons, not one: PySCF answers a one-electron molecule's `scf.ROHF` with
`rohf.HF1e`, the core Hamiltonian's eigenproblem, which has no Roothaan
matrix to give orbital energies of (`pyscf/scf/__init__.py`).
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
OUT = HERE / "df_rohf_no_beta.json"
COMMAND = (
    "OMP_NUM_THREADS=12 uv run --frozen --group tools python "
    "steps/tests/data/df_rohf_reference.py"
)
CASES = [
    {
        "name": "h2_triplet_ccpvdz",
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "charge": 0,
        "spin": 2,
        "atoms": [
            {"symbol": "H", "z": 1, "coord": [0.13, -0.21, 0.17]},
            {"symbol": "H", "z": 1, "coord": [0.97, 0.462, -0.726]},
        ],
    },
]


def module(name: str, path: Path):
    """The script at `path`, as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rohf_case(ref, case: dict) -> dict:
    """One DF-ROHF reference, internally stable."""
    atoms = [(a["symbol"], tuple(a["coord"])) for a in case["atoms"]]
    symbols = sorted({s for s, _ in atoms})
    orb_doc = ref.bse_document(case["basis"], "basis")
    aux_doc = ref.bse_document(case["aux_basis"], "aux_basis")
    mol = gto.M(
        atom=atoms,
        basis={s: ref.basis_from_bse(orb_doc, s) for s in symbols},
        unit="Bohr",
        charge=case["charge"],
        spin=case["spin"],
        cart=False,
        verbose=0,
    )
    mf = scf.ROHF(mol).density_fit(
        auxbasis={s: ref.basis_from_bse(aux_doc, s) for s in symbols}
    )
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise SystemExit(f"{case['name']}: not converged, nothing written")
    _, _, stable, _ = mf.stability(return_status=True)
    assert stable, f"{case['name']} is not internally stable"
    n_alpha, n_beta = mol.nelec
    assert (n_alpha - n_beta, n_beta) == (case["spin"], 0)
    assert not isinstance(mf, scf.rohf.HF1e), "a Roothaan SCF, not HF1e"
    print(
        f"{case['name']}: E {mf.e_tot:.12f}, n_alpha {n_alpha}, n_beta {n_beta}, "
        f"nao {mol.nao}, naux {mf.with_df.auxmol.nao}"
    )
    return {
        **{k: case[k] for k in ("name", "basis", "aux_basis", "charge", "spin")},
        "multiplicity": case["spin"] + 1,
        "atoms": case["atoms"],
        "nao": int(mol.nao),
        "naux": int(mf.with_df.auxmol.nao),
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
        "description": "PySCF DF-ROHF (spherical, conv_tol 1e-12, conv_tol_grad "
        "1e-9, internally stable) over this tree's data/basis and data/aux_basis "
        "files, of open shells with no beta electron, keyed as df_rohf.json: "
        "total energy, nuclear repulsion and orbital energies, the eigenvalues "
        "of PySCF's default Roothaan effective Fock (hartree); coordinates in "
        "bohr",
        "provenance": {
            "pyscf": pyscf.__version__,
            "numpy": np.__version__,
            "threads": lib.num_threads(),
            "command": COMMAND,
        },
        "df_rohf": [rohf_case(ref, case) for case in CASES],
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
