"""The tree's own converged DF-RHF orbitals and orbital energies that
fb-integrals-host's and fb-integrals' tests read, so no test of either
crate runs an SCF of its own (`docs/testing.md`, "The steps' tests"): one
row of `CASES` a case, fb-integrals-host's one generator of committed SCF
arrays. fb-integrals depends on fb-integrals-host, so its tests read them
here; never the reverse.

A row names its case and the arrays' stem. Its source is a committed run
directory of fb-steps, `steps/tests/data/runs/<name>/`, written by the
tree's binary at 1e-12 Eh (ZnH2's 1e-10, its config says why) and a
commutator of 1e-10 and guarded against the tree by fb-steps'
`runs_device` (`steps/tests/data/runs/provenance.json`). Its SCF files are
copied, and its geometry to `<stem>.xyz` here, the crate's own copy.

The arrays are the SCF step's two files (`docs/step_files.md`, "What each
step writes") under the names the tests read:

- `<stem>_c.npy`: C, `orbitals.npy`, nao x nao, '<f8' Fortran order, the
  columns ascending in energy, the first `nocc` occupied, in the tree's AO
  order and normalization;
- `<stem>_epsilon.npy`: ε, `orbital_energies.npy`, nao, ascending.

`orbitals.json` beside them records each case: its source, the sets, the
run's `scf.json` and provenance, and the checks' measured values.

Checked before anything of a case is written, PySCF over the same BSE
documents (`steps/tests/data/molecule.py`, which converts PySCF's
renormalized functions to the tree's: a tree function is PySCF's times its
contraction's norm d, so a tree coefficient is PySCF's divided by d and
PySCF's is the tree's times d):

- the run converged, closed shell, and ε ascending;
- C^T S C = 1, S the tree's overlap (d S_PySCF d), within 1e-10 of the
  largest element: the orbitals are orthonormal in the tree's metric, so
  they are in the tree's normalization and AO order and no other;
- the Roothaan residual max |F C - S C ε|, F PySCF's DF Fock matrix over
  the same fitting set at the density of the run's occupied orbitals,
  within 1e-8: the arrays are the converged DF-RHF of this system. The
  run stopped at a commutator ||F D S - S D F|| of 1e-10; the residual is
  that stop times about ||C^-1|| ~ sqrt(||S^-1||) on each side, which
  these molecules keep under 1e2, so 1e-8 holds and a different system or
  orbitals from a different step miss it by orders.

fb-integrals' `tests/device/gradient_device.rs` holds the same residual in the
tree's own integrals, the staleness guard, naming the command below.

Usage (from the checkout root; PySCF is in the `tools` dependency group):

    OMP_NUM_THREADS=6 uv run --frozen --group tools \\
        python integrals/host/tests/data/orbitals_reference.py [--case NAME ...]

`--case` writes those rows alone and keeps the others' entries.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
from pyscf import gto, scf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUNS = ROOT / "steps" / "tests" / "data" / "runs"
MANIFEST = HERE / "orbitals.json"
ENERGY_TOLERANCE, COMMUTATOR_TOLERANCE = 1e-12, 1e-10
ORTHONORMAL_BAR = 1e-10
ROOTHAAN_BAR = 1e-8
# The provenance keys every run shares; a run added later has its own.
RUN_KEYS = ("writer", "card", "backend", "rev", "profile", "date")
COMMAND = (
    "OMP_NUM_THREADS=6 uv run --frozen --group tools "
    "python integrals/host/tests/data/orbitals_reference.py"
)

# One row a case: its run directory `steps/tests/data/runs/<name>/` and
# config, and `stem`, which names the arrays.
CASES = [
    {"name": "h2o_ccpvdz", "stem": "h2o_ccpvdz"},
    {"name": "nh4_ccpvdz", "stem": "nh4_ccpvdz"},
    {"name": "h2o_distorted_ccpvdz", "stem": "h2o_distorted_ccpvdz"},
    {"name": "h2o_ccpvtz", "stem": "h2o_ccpvtz"},
    {"name": "h2o_ccpvdz_accd", "stem": "h2o_ccpvdz_accd"},
    {"name": "znh2_ccpvtz_accd", "stem": "znh2_ccpvtz_accd"},
]


def molecule_reference():
    """fb-steps' `molecule.py`, the tree's molecule in PySCF, as a module."""
    path = ROOT / "steps" / "tests" / "data" / "molecule.py"
    spec = importlib.util.spec_from_file_location("molecule_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def named(xyz: Path, sets: tuple, charge: int) -> tuple:
    """`molecule.py`'s `named` at a charge: the molecule in the orbital
    set and the fitting set, and the orbital set's contraction norms d."""
    molecule = molecule_reference()
    atoms = molecule.read_xyz(xyz)
    symbols = sorted({symbol for symbol, _ in atoms})
    mols, bases = [], []
    for spec, directory in zip(sets, ["basis", "aux_basis"], strict=True):
        doc = molecule.bse_document(spec, directory)
        basis = {s: molecule.basis_from_bse(doc, s) for s in symbols}
        bases.append(basis)
        mols.append(
            gto.M(
                atom=atoms,
                basis=basis,
                charge=charge,
                unit="Bohr",
                cart=False,
                verbose=0,
            )
        )
    d = np.array(
        [n for symbol, _ in atoms for n in molecule.contraction_norms(bases[0][symbol])]
    )
    assert d.size == mols[0].nao, f"{d.size} contraction norms for {mols[0].nao}"
    return mols[0], mols[1], d


def checks(
    xyz: Path, sets: tuple, charge: int, nocc: int, c: np.ndarray, eps: np.ndarray
):
    """The measured values of the checks the docstring lists, asserted."""
    mol, aux, d = named(xyz, sets, charge)
    s_tree = d[:, None] * mol.intor("int1e_ovlp") * d[None, :]
    orthonormal = float(np.abs(c.T @ s_tree @ c - np.eye(c.shape[1])).max())
    assert orthonormal < ORTHONORMAL_BAR, f"C^T S C - 1: {orthonormal:e}"

    mf = scf.RHF(mol).density_fit(auxbasis=aux.basis)
    c_pyscf = c * d[:, None]
    dm = 2.0 * c_pyscf[:, :nocc] @ c_pyscf[:, :nocc].T
    fock = mf.get_fock(dm=dm)
    s = mf.get_ovlp()
    roothaan = float(np.abs(fock @ c_pyscf - s @ c_pyscf * eps[None, :]).max())
    assert roothaan < ROOTHAAN_BAR, f"F C - S C eps: {roothaan:e}"
    return {"orthonormal": orthonormal, "roothaan": roothaan}


def written(row: dict, out: Path, xyz: Path, sets: tuple, charge: int) -> dict:
    """The run directory `out`'s arrays checked and copied under the row's
    stem; the case's measured values and shape."""
    record = json.loads((out / "scf.json").read_text())
    c = np.load(out / "orbitals.npy")
    eps = np.load(out / "orbital_energies.npy")
    nocc = record["n_alpha"]
    assert record["converged"], record
    assert record["n_beta"] == nocc, record
    assert c.shape == (eps.size, eps.size), c.shape
    assert np.all(np.diff(eps) >= 0.0), "epsilon ascends"
    measured = checks(xyz, sets, charge, nocc, c, eps)
    stem = row["stem"]
    for name, key in [("orbitals", "c"), ("orbital_energies", "epsilon")]:
        shutil.copyfile(out / f"{name}.npy", HERE / f"{stem}_{key}.npy")
    print(
        f"{row['name']}: nao {eps.size}, nocc {nocc}, C^T S C - 1 "
        f"{measured['orthonormal']:.1e}, F C - S C eps {measured['roothaan']:.1e}"
    )
    return {
        "scf": record,
        "nao": int(eps.size),
        "nocc": nocc,
        "c": f"{stem}_c.npy",
        "epsilon": f"{stem}_epsilon.npy",
        "checks": measured,
    }


def case(row: dict) -> dict:
    """The row's arrays written, and its entry."""
    run = RUNS / row["name"]
    text = (RUNS / f"{row['name']}.toml").read_text()
    toml = tomllib.loads(text)
    sets = (toml["basis"]["name"], toml["eri"]["aux_basis"])
    xyz = RUNS / toml["molecule"]["xyz"]
    provenance = json.loads((RUNS / "provenance.json").read_text())
    charge = toml["molecule"].get("charge", 0)
    entry = written(row, run, xyz, sets, charge)
    shutil.copyfile(xyz, HERE / f"{row['stem']}.xyz")
    return {
        "name": row["name"],
        "source": f"steps/tests/data/runs/{row['name']}/",
        "config": text,
        "xyz": f"{row['stem']}.xyz",
        "basis": sets[0],
        "aux_basis": sets[1],
        "charge": charge,
        "run": {k: v for k, v in provenance.items() if k in (row["name"], *RUN_KEYS)},
        **entry,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", help="write this row alone")
    args = parser.parse_args()
    names = [row["name"] for row in CASES]
    for name in args.case or []:
        assert name in names, f"{name} is no row of CASES: {names}"
    kept = {}
    if MANIFEST.exists():
        kept = {c["name"]: c for c in json.loads(MANIFEST.read_text())["cases"]}
    entries = []
    for row in CASES:
        if args.case and row["name"] not in args.case:
            entries.append(kept[row["name"]])
        else:
            entries.append(case(row))
    manifest = {
        "command": COMMAND,
        "bars": {"orthonormal": ORTHONORMAL_BAR, "roothaan": ROOTHAAN_BAR},
        "cases": entries,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST}")


if __name__ == "__main__":
    main()
