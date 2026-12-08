#!/usr/bin/env python3
"""Write fb-steps' DF-ROHF reference, and hold the density-fitting cases the
other emitters import.

PySCF's DF-ROHF (`conv_tol` 1e-12, internally stable) over this tree's own
basis files, `data/basis/*.json` for the orbitals and `data/aux_basis/*.json`
for the fitting sets, handed to PySCF as explicit shells (not its library's
copies), spherical throughout: total energy, orbital energies (PySCF's
default Roothaan effective Fock), spin and n_alpha / n_beta for every
`scf_reference.py` open-shell case whose orbital basis has a JKFIT pairing
here (all but STO-3G), at its geometry. It goes into
`steps/tests/data/df_rohf.json`, which fb-steps' `tests/rohf_device.rs`,
`rohf_ediis_device.rs`, `rohf_unwritten_device.rs` and `examples.rs` read.

The other emitters import from here: `WATER_SKEW`, the skew water the
derivative references are taken on, `libcint_version`, `molecules`,
`df_scf` and `ROHF_SCF_CASES`. BLAS and OpenMP are pinned to one thread,
and nothing run-dependent (date, host) is written, so a rerun on one machine
regenerates the file byte for byte; another CPU's BLAS can move the last
digits (2e-12 hartree between the committed file and an EPYC rerun).

    UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools \\
        tools/emit/df_reference.py

Re-run it to regenerate; the file is never hand-edited.
"""

from __future__ import annotations

import os

# Before numpy loads its BLAS: one thread, so every reduction runs in one
# order and the output is reproducible bit for bit.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import json  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402

import numpy  # noqa: E402
import pyscf  # noqa: E402
from pyscf import df, gto, lib, scf  # noqa: E402
from scf_reference import BASES, ROHF_CASES, pyscf_basis  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
# fb-steps reads the DF-ROHF cases (tests/rohf_device.rs).
ROHF_MANIFEST = ROOT / "steps" / "tests" / "data" / "df_rohf.json"

# Each fitting set's file under data/aux_basis (pyscf_basis reads from
# data/basis, hence the relative path), and the one each builtin orbital
# basis pairs with.
AUX_FILES = {
    "cc-pvdz-jkfit": "../aux_basis/cc-pVDZ-JKFIT.json",
    "cc-pvtz-jkfit": "../aux_basis/cc-pVTZ-JKFIT.json",
}
AUX_BASES = {"cc-pvdz": "cc-pvdz-jkfit", "cc-pvtz": "cc-pvtz-jkfit"}

# The integrals' water: FelizJueves's h2o_ccpvdz_j molecule (and its
# cc-pVTZ-JKFIT metric fixtures'), no atom on an axis past O and the molecule
# in no symmetry plane, so every component of every shell is reached. Bohr.
WATER_SKEW = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (1.43, 0.21, -1.07)),
    ("H", (-1.38, 0.35, -1.12)),
]

# scf_reference's open-shell cases, wherever their basis has a fitting set.
ROHF_SCF_CASES = [case for case in ROHF_CASES if case["basis"] in AUX_BASES]

COMMAND = (
    "UV_PROJECT_ENVIRONMENT=$PWD/.venv uv run --group tools tools/emit/df_reference.py"
)


def libcint_version() -> str:
    """The libcint PySCF ships, read from its cint.h as FelizJueves does."""
    header = pathlib.Path(pyscf.__file__).parent / "lib" / "deps" / "include"
    match = re.search(
        r'#define\s+CINT_VERSION\s+"([^"]+)"', (header / "cint.h").read_text()
    )
    assert match, "no CINT_VERSION in PySCF's cint.h"
    return match.group(1)


def molecules(case: dict) -> tuple[gto.Mole, gto.Mole, str]:
    """The orbital molecule, its fitting molecule and the fitting set's name."""
    symbols = {symbol for symbol, _ in case["atoms"]}
    aux_name = AUX_BASES[case["basis"]]
    mol = gto.M(
        atom=[[symbol, coord] for symbol, coord in case["atoms"]],
        unit="Bohr",
        basis=pyscf_basis(BASES[case["basis"]], symbols),
        charge=case.get("charge", 0),
        spin=case.get("spin", 0),
        cart=False,
        verbose=0,
    )
    auxmol = df.addons.make_auxmol(mol, pyscf_basis(AUX_FILES[aux_name], symbols))
    # Unit-normalised functions on both sides, which the README promises.
    for m in (mol, auxmol):
        assert numpy.abs(numpy.diag(m.intor("int1e_ovlp_sph")) - 1).max() < 1e-11
    return mol, auxmol, aux_name


def df_scf(mol: gto.Mole, auxmol: gto.Mole, method: type = scf.RHF) -> scf.hf.SCF:
    """PySCF's converged DF-RHF (or method's, scf.ROHF) over exactly auxmol's
    fitting functions."""
    mf = method(mol).density_fit(auxbasis=auxmol._basis)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    used = mf.with_df.auxmol
    assert used.nao == auxmol.nao
    assert numpy.array_equal(used._bas, auxmol._bas)
    assert numpy.array_equal(used._env, auxmol._env)
    return mf


def atoms(case: dict) -> list[dict]:
    return [
        {"symbol": symbol, "z": gto.charge(symbol), "coord": list(coord)}
        for symbol, coord in case["atoms"]
    ]


def rohf_case(case: dict) -> dict:
    """One DF-ROHF reference, internally stable: total energy, orbital
    energies and the spin."""
    mol, auxmol, aux_name = molecules(case)
    mf = df_scf(mol, auxmol, scf.ROHF)
    _, _, stable, _ = mf.stability(return_status=True)
    assert stable, f"{case['name']} is not internally stable"
    n_alpha, n_beta = mol.nelec
    assert n_alpha - n_beta == case["spin"]
    return {
        "name": case["name"],
        "basis": case["basis"],
        "aux_basis": aux_name,
        "charge": case["charge"],
        "spin": case["spin"],
        "multiplicity": case["spin"] + 1,
        "atoms": atoms(case),
        "nao": int(mol.nao),
        "naux": int(auxmol.nao),
        "electrons": int(mol.nelectron),
        "n_alpha": int(n_alpha),
        "n_beta": int(n_beta),
        "energy": float(mf.e_tot),
        "nuclear_repulsion": float(mol.energy_nuc()),
        "mo_energies": [float(e) for e in mf.mo_energy],
    }


def main() -> None:
    lib.num_threads(1)
    provenance = {
        "pyscf": pyscf.__version__,
        "libcint": libcint_version(),
        "numpy": numpy.__version__,
        "threads": 1,
        "command": COMMAND,
    }
    rohf_doc = {
        "description": "PySCF DF-ROHF (spherical, conv_tol 1e-12, conv_tol_grad "
        "1e-9, internally stable) over this tree's data/basis and "
        "data/aux_basis files: total energy, nuclear repulsion and orbital "
        "energies, the eigenvalues of PySCF's default Roothaan effective Fock "
        "(hartree); spin is 2S = n_alpha - n_beta; coordinates in bohr",
        "provenance": provenance,
        "df_rohf": [rohf_case(case) for case in ROHF_SCF_CASES],
    }
    ROHF_MANIFEST.write_text(json.dumps(rohf_doc, indent=1) + "\n")
    print(f"wrote {ROHF_MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
