"""The tree's own converged DF-SCF orbitals and orbital energies that
fb-mcscf's tests start from, one row of `ROWS` a system, so a test that
needs another adds a row, not code (#3627).

A row names its geometry, the crate's own `.xyz` copy under this
directory or a case of `casscf_df.json` (its atoms in bohr, written out in
angstrom at the tree's CODATA 2018 Bohr radius), its charge,
multiplicity, orbital basis and aux set. For each, this script writes a
config into a scratch directory: the geometry, the sets, `[eri]` at its
defaults (the Schwarz screen at 1e-12) and `[scf]` at its defaults but its
stop, tightened to 1e-12 Eh and a commutator of 1e-10 as the committed run
directories' (`docs/testing.md`, "The steps' tests"); runs the tree's own
binary on it

    cargo run --locked -p fb-steps --bin free-breakfast -- <config>

and copies the SCF step's two files (`docs/step_files.md`, "What each step
writes") into this directory:

- `scf_<row>_c.npy`: C, `orbitals.npy`, nao x nao, '<f8' Fortran order, in
  the tree's AO order and normalization; the doubly occupied columns
  first, then an open shell's singly occupied ones, then the virtuals;
- `scf_<row>_epsilon.npy`: ε, `orbital_energies.npy`, nao.

`scf.json` beside them records each row, its run's `scf.json` and the
checks' measured values, with the command, the card, the revision and the
date.

Checked before anything is written, PySCF over the same BSE documents
(`steps/tests/data/molecule.py`, a tree coefficient PySCF's divided by its
function's contraction norm d):

- the run converged at the row's electron counts;
- C^T S C = 1, S the tree's overlap (d S_PySCF d), within 1e-10 of the
  largest element: the tree's normalization and AO order and no other;
- the stationarity of the SCF, with F^α and F^β PySCF's DF Fock matrices
  over the same fitting set at the run's spin densities: a closed shell's
  Roothaan residual max |F C - S C ε|, and an open shell's
  convention-free Brillouin blocks of C^T F C, max over the core-virtual
  (F^α + F^β)/2, the core-open F^β and the open-virtual F^α, each within
  1e-8. The run stopped at a commutator of 1e-10, which these residuals
  carry times about ||C|| on each side, under 1e2 in cc-pVDZ, plus the
  Schwarz screen's 1e-12 per quartet; orbitals of a different system miss
  it by orders. fb-mcscf's `casci_device` test holds the committed arrays
  to the same bar in the tree's own integrals.

Usage (from the checkout root, with the CMake project built; PySCF is in
the `tools` dependency group):

    CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools \\
        python mcscf/gpu/tests/data/scf_reference.py [--only <row>]
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from pyscf import scf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MANIFEST = HERE / "scf.json"
ENERGY_TOLERANCE, COMMUTATOR_TOLERANCE = 1e-12, 1e-10
ORTHONORMAL_BAR = 1e-10
STATIONARY_BAR = 1e-8
# One row a system: `xyz` a file of this directory, or `case` a case of
# `casscf_df.json`, whose atoms are in bohr.
ROWS = {
    "water_ccpvdz": {
        "xyz": "water.xyz",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    "water_cation_ccpvdz": {
        "xyz": "water_cation.xyz",
        "charge": 1,
        "multiplicity": 2,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    "nh2_ccpvdz": {
        "case": "nh2_ccpvdz_rohf",
        "charge": 0,
        "multiplicity": 2,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    "ch2_ccpvdz": {
        "case": "ch2_ccpvdz_rohf",
        "charge": 0,
        "multiplicity": 3,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    # The NEVPT2 energies' systems (#3606): `nevpt2/`'s N2 at 1.1 Å and
    # `qd_nevpt2/`'s H8 ring and skew H2CO, the copies their geometries.
    "n2_ccpvdz": {
        "xyz": "n2.xyz",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    "h8_ring_sto3g": {
        "xyz": "h8_ring.xyz",
        "charge": 0,
        "multiplicity": 1,
        "basis": "sto-3g",
        "aux_basis": "cc-pvdz-jkfit",
    },
    "h2co_skew_ccpvdz": {
        "xyz": "h2co_skew.xyz",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    # The NEVPT2 gradient's skewed water (#3663): `nevpt2_gradient/`'s
    # `h2o_skew_ccpvdz`, the copy its geometry.
    "h2o_skew_ccpvdz": {
        "xyz": "h2o_skew.xyz",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    # The QD-NEVPT2 gradient's fixed-weight systems (#3684):
    # `qd_nevpt2_gradient/`'s H6 in 6-31G and H2CO in cc-pVDZ, the copies
    # their geometries.
    "h6_631g": {
        "xyz": "h6_631g_sa2.xyz",
        "charge": 0,
        "multiplicity": 1,
        "basis": "6-31g",
        "aux_basis": "cc-pvdz-jkfit",
    },
    "h2co_ccpvdz": {
        "xyz": "h2co_ccpvdz.xyz",
        "charge": 0,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    # The open-shell QD-NEVPT2's systems (#3710): `qd_nevpt2/`'s skew
    # water cation and methylene triplet in STO-3G, the copy the former's
    # geometry, the latter `ch2_ccpvdz`'s.
    "water_cation_skew_sto3g": {
        "xyz": "water_cation_skew.xyz",
        "charge": 1,
        "multiplicity": 2,
        "basis": "sto-3g",
        "aux_basis": "cc-pvdz-jkfit",
    },
    "ch2_sto3g": {
        "case": "ch2_ccpvdz_rohf",
        "charge": 0,
        "multiplicity": 3,
        "basis": "sto-3g",
        "aux_basis": "cc-pvdz-jkfit",
    },
    # The uniform PC-QD-NEVPT2 gradient's PSB3 (#5160): its CASSCF S1/S0
    # intersection, `qd_nevpt2_uniform_gradient/`'s `psb3_meci_ccpvdz_sa3`,
    # the copy its geometry.
    "psb3_meci_ccpvdz": {
        "xyz": "psb3_meci.xyz",
        "charge": 1,
        "multiplicity": 1,
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
}
COMMAND = (
    "CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools "
    "python mcscf/gpu/tests/data/scf_reference.py"
)
BINARY = ["cargo", "run", "--locked", "-p", "fb-steps", "--bin", "free-breakfast", "--"]


def molecule_reference():
    """fb-steps' `molecule.py`, the tree's molecule in PySCF, as a module."""
    path = ROOT / "steps" / "tests" / "data" / "molecule.py"
    spec = importlib.util.spec_from_file_location("molecule_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def geometry(row: dict, scratch: Path, ref) -> Path:
    """The row's `.xyz`: the crate's copy, or the fixture case's written."""
    if "xyz" in row:
        return HERE / row["xyz"]
    cases = json.loads((HERE / "casscf_df.json").read_text())["cases"]
    case = next(c for c in cases if c["name"] == row["case"])
    lines = [str(len(case["atoms"])), f"{row['case']}, Angstrom"]
    for atom in case["atoms"]:
        r = [x * ref.ANGSTROM_PER_BOHR for x in atom["coord"]]
        lines.append(f"{atom['symbol']} {r[0]:.17e} {r[1]:.17e} {r[2]:.17e}")
    path = scratch / f"{row['case']}.xyz"
    path.write_text("\n".join(lines) + "\n")
    return path


def config(row: dict, xyz: Path | str, output: Path | str) -> str:
    """The row's config, reading `xyz` and writing into `output`."""
    return (
        f'output = "{output}"\n'
        "[molecule]\n"
        f'xyz = "{xyz}"\n'
        f"charge = {row['charge']}\n"
        f"multiplicity = {row['multiplicity']}\n"
        "[basis]\n"
        f'name = "{row["basis"]}"\n'
        "[eri]\n"
        f'aux_basis = "{row["aux_basis"]}"\n'
        "[scf]\n"
        f"energy_tolerance = {ENERGY_TOLERANCE:g}\n"
        f"commutator_tolerance = {COMMUTATOR_TOLERANCE:g}\n"
    )


def backend(card: str) -> str:
    """The backend that ran on `card`, the runtime's name of it (the run's
    `timing.json` `cards[0]`): CUDA's runtime names an NVIDIA card, and the
    tree's HIP build (ROCm) an AMD one (#4363)."""
    for vendor, name in (("NVIDIA", "CUDA"), ("AMD", "HIP")):
        if vendor in card:
            return name
    raise SystemExit(f"no backend of the tree runs on {card!r}")


def checks(row: dict, xyz: Path, c: np.ndarray, eps: np.ndarray, ref) -> dict:
    """The measured values of the checks the docstring lists, asserted."""
    atoms = ref.read_xyz(xyz)
    symbols = sorted({symbol for symbol, _ in atoms})
    mols = []
    for spec, directory in [(row["basis"], "basis"), (row["aux_basis"], "aux_basis")]:
        doc = ref.bse_document(spec, directory)
        basis = {s: ref.basis_from_bse(doc, s) for s in symbols}
        mols.append(
            (
                ref.gto.M(
                    atom=atoms,
                    basis=basis,
                    unit="Bohr",
                    cart=False,
                    charge=row["charge"],
                    spin=row["multiplicity"] - 1,
                    verbose=0,
                ),
                basis,
            )
        )
    (mol, basis), (aux, _) = mols
    d = np.array([n for s, _ in atoms for n in ref.contraction_norms(basis[s])])
    assert d.size == mol.nao, (d.size, mol.nao)
    s_tree = d[:, None] * mol.intor("int1e_ovlp") * d[None, :]
    orthonormal = float(np.abs(c.T @ s_tree @ c - np.eye(c.shape[1])).max())
    assert orthonormal < ORTHONORMAL_BAR, f"C^T S C - 1: {orthonormal:e}"

    na, nb = mol.nelec
    cp = c * d[:, None]
    dms = np.array([cp[:, :na] @ cp[:, :na].T, cp[:, :nb] @ cp[:, :nb].T])
    mf = scf.UHF(mol).density_fit(auxbasis=aux._basis)
    fa, fb = mf.get_fock(dm=dms)
    measured = {}
    if na == nb:
        s = mf.get_ovlp()
        measured["roothaan"] = float(np.abs(fa @ cp - s @ cp * eps[None, :]).max())
    else:
        fa_mo, fb_mo = cp.T @ fa @ cp, cp.T @ fb @ cp
        blocks = [
            0.5 * (fa_mo + fb_mo)[:nb, na:],
            fb_mo[:nb, nb:na],
            fa_mo[nb:na, na:],
        ]
        measured["brillouin"] = float(max(np.abs(b).max() for b in blocks))
    for key, value in measured.items():
        assert value < STATIONARY_BAR, f"{key}: {value:e}"
    measured["orthonormal"] = orthonormal
    return measured


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="write this row alone into the manifest")
    only = parser.parse_args().only
    ref = molecule_reference()
    names = list(ROWS)
    rows = {}
    if only is not None:
        assert only in ROWS, only
        names = [only]
        rows = json.loads(MANIFEST.read_text())["rows"]
    for name in names:
        row = ROWS[name]
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            xyz = geometry(row, scratch, ref)
            out = scratch / "run"
            path = scratch / "config.toml"
            path.write_text(config(row, xyz, out))
            subprocess.run([*BINARY, str(path)], cwd=ROOT, check=True)
            record = json.loads((out / "scf.json").read_text())
            # The runtime's name of the card the run used.
            card = json.loads((out / "timing.json").read_text())["cards"][0]
            c = np.load(out / "orbitals.npy")
            eps = np.load(out / "orbital_energies.npy")
            assert record["converged"], (name, record)
            assert c.shape == (eps.size, eps.size), (name, c.shape)
            measured = checks(row, xyz, c, eps, ref)
            for file, key in [("orbitals", "c"), ("orbital_energies", "epsilon")]:
                shutil.copyfile(out / f"{file}.npy", HERE / f"scf_{name}_{key}.npy")
        print(f"{name}: E {record['energy']:.12f}, {measured}")
        rows[name] = {
            **row,
            "c": f"scf_{name}_c.npy",
            "epsilon": f"scf_{name}_epsilon.npy",
            "nao": int(eps.size),
            "n_alpha": record["n_alpha"],
            "n_beta": record["n_beta"],
            "scf": record,
            "checks": measured,
        }
    rev = subprocess.run(
        ["git", "rev-parse", "--short=8", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    manifest = {
        "command": COMMAND,
        "binary": " ".join(BINARY) + " <config>",
        "config": config(
            {k: f"<{k}>" for k in ("charge", "multiplicity", "basis", "aux_basis")},
            "<xyz>",
            "<scratch>/run",
        ),
        "card": card,
        "backend": backend(card),
        "rev": rev,
        "profile": "dev",
        "date": datetime.date.today().isoformat(),
        "bars": {"orthonormal": ORTHONORMAL_BAR, "stationary": STATIONARY_BAR},
        "rows": rows,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
