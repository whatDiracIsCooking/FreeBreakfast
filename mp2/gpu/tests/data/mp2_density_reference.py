"""The tree's own converged DF-RHF orbitals, orbital energies and DF-MP2
Z-vectors of `mp2_gradient.json`'s four cases, for fb-mp2's
`tests/mp2_density_device.rs` (#2884), which runs the gradient's density
phase, Lagrangian and relaxation at them with no SCF and no solve of its
own; and the orbitals and orbital energies of `mp2.json`'s five cases, for
fb-mp2's `tests/mp2_device.rs` (#3650), which runs the energy's transform
and pair phase at them.

The cases: `mp2_gradient.json`'s geometries (bohr, the skew water and
ammonium, carbon monoxide off every axis), bases, charges and frozen
counts, `[eri]` unscreened (`schwarz_threshold = 0`, as the fb-steps run
directories these cases loaded) and `[scf]` stopped at 1e-12 Eh and a
commutator of 1e-10 (`docs/testing.md`, "The steps' tests", "Loaded
upstream").

The arrays are not PySCF's: this script writes a config for each case
into a scratch directory, `[mp2]` with `[gradient]` and
`[mp2_response] write = true`, runs the tree's own binary on it

    cargo run --locked -p fb-steps --release --bin free-breakfast -- <config>

and copies the SCF step's two files and the response step's z
(`docs/step_files.md`, "What each step writes") into this directory under
the names the cases read:

- `mp2_density_<system>_c.npy`: C, `orbitals.npy`, nao x nao, '<f8'
  Fortran order, the columns ascending in energy, the first `nocc`
  occupied, in the tree's AO order and normalization; `<system>` is `h2o`,
  `nh4` or `co`;
- `mp2_density_<system>_epsilon.npy`: ε, `orbital_energies.npy`, nao;
- `mp2_density_<case>_z.npy`: z, `mp2_z_vector.npy`, n_vir x n_occ
  column-major, solved to `[mp2_response] tolerance`'s default, 1e-10, at
  that C; `<case>` is `mp2_gradient.json`'s name.

Water's two frozen counts share one SCF: the frozen-core run loads the
all-electron run's SCF files (`input`, `[scf] load = true`), so both z
are at the committed C.

`mp2.json`'s cases are `ENERGY_CASES`, one row a case, each naming its
source:

- `run`: a committed run directory of fb-steps,
  `steps/tests/data/runs/<run>/`, written by the tree's binary at 1e-12 Eh
  and a commutator of 1e-10 and guarded by fb-steps' `runs_device`; its
  `orbitals.npy` and `orbital_energies.npy` are copied here as
  `mp2_<run>_{c,epsilon}.npy`, its geometry (the run's xyz) held to the
  case's within 1e-10 bohr and its sets to the case's;
- `system`: one of the binary's systems above at the case's geometry,
  sets and charge, whose `mp2_density_<system>_{c,epsilon}.npy` the case
  reads as they are.

No z is written for them. `mp2_density.json`'s `energy_cases` names each
case's two arrays, which the test reads, and `runs` each run directory's
`scf.json` and checks.

`mp2_density.json` beside them records the command, the card, the
backend, the revision and the date, each run's `scf.json` and
`mp2_response.json`, and the checks' measured values.

Checked before anything is written, PySCF over the same BSE documents
(`steps/tests/data/molecule.py`, which converts PySCF's renormalized
functions to the tree's: a tree function is PySCF's times its
contraction's norm d):

- each run converged, closed shell, at `mp2_gradient.json`'s `nocc`, and
  ε ascending;
- C^T S C = 1, S the tree's overlap (d S_PySCF d), within 1e-10 of the
  largest element: the tree's normalization and AO order and no other;
- the Roothaan residual max |F C - S C ε|, F PySCF's DF Fock matrix over
  the same fitting set at the run's occupied orbitals, within 1e-8: the
  commutator's stop of 1e-10 times about ||C^-1|| on each side, under
  1e2 for these sets (`scf/gpu/tests/data/orbitals_reference.py`'s bar);
- the Z-vector's recorded true residual within 1e-9, the device cases'
  bar on it.

Usage (from the checkout root, with the CMake project built; PySCF is in
the `tools` dependency group):

    CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools \\
        python mp2/gpu/tests/data/mp2_density_reference.py

`--runs` writes the `run` rows alone, with no binary and no card, keeping
the binary systems' arrays and records as `mp2_density.json` has them.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

import numpy as np
from pyscf import gto, scf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REFERENCE = HERE / "mp2_gradient.json"
ENERGY_REFERENCE = HERE / "mp2.json"
RUNS = ROOT / "steps" / "tests" / "data" / "runs"
MANIFEST = HERE / "mp2_density.json"
GEOMETRY_BAR = 1e-10
ENERGY_TOLERANCE, COMMUTATOR_TOLERANCE = 1e-12, 1e-10
ORTHONORMAL_BAR = 1e-10
ROOTHAAN_BAR = 1e-8
RESIDUAL_BAR = 1e-9
# Each system's cases, the first the one whose SCF the rest load.
SYSTEMS = {
    "h2o": ["h2o_ccpvdz", "h2o_ccpvdz_fc"],
    "nh4": ["nh4_ccpvdz"],
    "co": ["co_ccpvtz"],
}
# `mp2.json`'s cases, one row a case: a committed run directory's or a
# binary system's orbitals (the docstring).
ENERGY_CASES = [
    {"name": "h2o_ccpvdz", "run": "h2o_ccpvdz"},
    {"name": "h2o_ccpvdz_fc", "run": "h2o_ccpvdz"},
    {"name": "nh4_ccpvdz", "run": "nh4_ccpvdz"},
    {"name": "co_ccpvtz", "system": "co"},
    {"name": "h2o_ccpcvdz_ae", "run": "h2o_ccpcvdz_accd"},
]
COMMAND = (
    "CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools "
    "python mp2/gpu/tests/data/mp2_density_reference.py"
)
BINARY = [
    "cargo",
    "run",
    "--locked",
    "-p",
    "fb-steps",
    "--release",
    "--bin",
    "free-breakfast",
    "--",
]


def molecule_reference():
    """fb-steps' `molecule.py`, the tree's molecule in PySCF, as a module."""
    path = ROOT / "steps" / "tests" / "data" / "molecule.py"
    spec = importlib.util.spec_from_file_location("molecule_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_xyz(case: dict, path: Path, angstrom_per_bohr: float) -> None:
    """The case's atoms, bohr in the reference, as an xyz file in Angstrom."""
    lines = [str(len(case["atoms"])), f"{case['name']}, Angstrom"]
    for atom in case["atoms"]:
        x, y, z = (c * angstrom_per_bohr for c in atom["coord"])
        lines.append(f"{atom['symbol']} {x:.17e} {y:.17e} {z:.17e}")
    path.write_text("\n".join(lines) + "\n")


def config(case: dict, output: Path | str, xyz: Path | str, input_: Path | None) -> str:
    """The case's config, reading `xyz` (and the SCF from `input_`, if any)
    and writing into `output`."""
    head = f'output = "{output}"\n'
    if input_ is not None:
        head += f'input = "{input_}"\n'
    scf_table = "[scf]\n" + (
        "load = true\n"
        if input_ is not None
        else f"energy_tolerance = {ENERGY_TOLERANCE:g}\n"
        f"commutator_tolerance = {COMMUTATOR_TOLERANCE:g}\n"
        "max_iterations = 200\n"
    )
    return (
        head + "[molecule]\n"
        f'xyz = "{xyz}"\n'
        f"charge = {case['charge']}\n"
        "multiplicity = 1\n"
        "[basis]\n"
        f'name = "{case["basis"]}"\n'
        "[eri]\n"
        f'aux_basis = "{case["aux_basis"]}"\n'
        "schwarz_threshold = 0.0\n" + scf_table + "[mp2]\n"
        f"frozen_core = {case['frozen']}\n"
        "[mp2_response]\n"
        "write = true\n"
        "[gradient]\n"
    )


def run(case: dict, scratch: Path, xyz: Path, input_: Path | None) -> Path:
    """The binary's run directory for the case."""
    out = scratch / case["name"]
    path = scratch / f"{case['name']}.toml"
    path.write_text(config(case, out, xyz, input_))
    subprocess.run([*BINARY, str(path)], cwd=ROOT, check=True)
    return out


def backend(card: str) -> str:
    """The backend that ran on `card`, the runtime's name of it (the run's
    `timing.json` `cards[0]`): CUDA's runtime names an NVIDIA card, and the
    tree's HIP build (ROCm) an AMD one (#4363)."""
    for vendor, name in (("NVIDIA", "CUDA"), ("AMD", "HIP")):
        if vendor in card:
            return name
    raise SystemExit(f"no backend of the tree runs on {card!r}")


def tree_rows():
    """`tools/emit/casscf_reference.py`'s `tree_rows`: each of the tree's
    AOs' row in PySCF's order, which sorts an atom's shells by angular
    momentum where the tree keeps the document's (cc-pCVDZ's core-valence
    shells follow the valence ones)."""
    path = ROOT / "tools" / "emit" / "casscf_reference.py"
    spec = importlib.util.spec_from_file_location("casscf_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.tree_rows


def charged(xyz: Path, case: dict) -> tuple:
    """`molecule.py`'s `named` at the case's charge: the molecule in both
    carried sets, the orbital set's D in the document's order of an atom's
    shells, and each tree AO's row in PySCF's order."""
    molecule = molecule_reference()
    atoms = molecule.read_xyz(xyz)
    symbols = sorted({symbol for symbol, _ in atoms})
    mols, ds = [], []
    for spec, directory in [(case["basis"], "basis"), (case["aux_basis"], "aux_basis")]:
        doc = molecule.bse_document(spec, directory)
        basis = {s: molecule.basis_from_bse(doc, s) for s in symbols}
        mol = gto.M(
            atom=atoms,
            basis=basis,
            unit="Bohr",
            cart=False,
            charge=case["charge"],
            verbose=0,
        )
        d = np.array(
            [
                n
                for symbol, _ in atoms
                for n in molecule.contraction_norms(basis[symbol])
            ]
        )
        assert d.size == mol.nao, f"{d.size} contraction norms for {mol.nao} functions"
        mols.append(mol)
        ds.append(d)
        if directory == "basis":
            orbital_basis = basis
    rows = tree_rows()(mols[0], atoms, orbital_basis)
    return mols[0], mols[1], ds[0], rows


def checks(case: dict, xyz: Path, c: np.ndarray, eps: np.ndarray) -> dict:
    """The measured values of the SCF's checks the docstring lists, asserted."""
    mol, aux, d, rows = charged(xyz, case)
    nocc = case["nocc"]
    # C and D, each in the document's order of an atom's shells, in
    # PySCF's AO order; C still in the tree's normalization.
    c_tree, c = c, np.empty_like(c)
    c[rows] = c_tree
    d_tree, d = d, np.empty_like(d)
    d[rows] = d_tree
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


def binary_systems(molecule, cases: dict) -> tuple[dict, str, str]:
    """The binary's systems run, checked and their arrays written; their
    records, the config of the frozen-core water and the card the runs
    used (a run's `timing.json` `cards[0]`, the runtime's name), for the
    manifest."""
    records: dict = {}
    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        for system, names in SYSTEMS.items():
            first = cases[names[0]]
            xyz = scratch / f"{system}.xyz"
            write_xyz(first, xyz, molecule.ANGSTROM_PER_BOHR)
            scf_dir = None
            for name in names:
                case = cases[name]
                out = run(case, scratch, xyz, scf_dir)
                response = json.loads((out / "mp2_response.json").read_text())
                assert response["residual"] < RESIDUAL_BAR, (name, response)
                z = np.load(out / "mp2_z_vector.npy")
                nao, nocc = case["nao"], case["nocc"]
                assert z.shape == (nao - nocc, nocc), z.shape
                records[name] = {"mp2_response": response}
                if scf_dir is None:
                    scf_dir = out
                    record = json.loads((out / "scf.json").read_text())
                    c = np.load(out / "orbitals.npy")
                    eps = np.load(out / "orbital_energies.npy")
                    assert record["converged"], record
                    assert record["n_alpha"] == record["n_beta"] == nocc, record
                    assert c.shape == (nao, nao), c.shape
                    assert np.all(np.diff(eps) >= 0.0), "epsilon ascends"
                    records[system] = {
                        "scf": record,
                        "checks": checks(case, xyz, c, eps),
                        "c": f"mp2_density_{system}_c.npy",
                        "epsilon": f"mp2_density_{system}_epsilon.npy",
                    }
                records[name]["z"] = f"mp2_density_{name}_z.npy"
                card = json.loads((out / "timing.json").read_text())["cards"][0]
        # Every check passed: the arrays are written together.
        for system, names in SYSTEMS.items():
            first = scratch / names[0]
            for source, key in [("orbitals", "c"), ("orbital_energies", "epsilon")]:
                shutil.copyfile(
                    first / f"{source}.npy", HERE / f"mp2_density_{system}_{key}.npy"
                )
            for name in names:
                shutil.copyfile(
                    scratch / name / "mp2_z_vector.npy",
                    HERE / f"mp2_density_{name}_z.npy",
                )
    frozen_core = config(
        cases["h2o_ccpvdz_fc"], "<scratch>/<case>", "<scratch>/<system>.xyz", None
    )
    return records, frozen_core, card


def run_directories(molecule, cases: dict, energy: dict) -> tuple[list, dict]:
    """`ENERGY_CASES` checked and the `run` rows' arrays written; each
    case's arrays and each run directory's record, for the manifest."""
    rows, runs, copies = [], {}, {}
    for row in ENERGY_CASES:
        case = energy[row["name"]]
        if "system" in row:
            system = row["system"]
            theirs = cases[SYSTEMS[system][0]]
            for key in ["atoms", "basis", "aux_basis", "charge"]:
                assert case[key] == theirs[key], (row["name"], key)
            stem = f"mp2_density_{system}"
        else:
            directory = RUNS / row["run"]
            xyz = directory / f"{row['run']}.xyz"
            atoms = molecule.read_xyz(xyz)
            assert [a for a, _ in atoms] == [a["symbol"] for a in case["atoms"]]
            off = max(
                abs(x - y)
                for (_, at), theirs in zip(atoms, case["atoms"], strict=True)
                for x, y in zip(at, theirs["coord"], strict=True)
            )
            assert off < GEOMETRY_BAR, (row["name"], off)
            tables = tomllib.loads((directory / "config.toml").read_text())
            assert tables["basis"]["name"] == case["basis"], row
            assert tables["eri"]["aux_basis"] == case["aux_basis"], row
            assert tables["eri"]["schwarz_threshold"] == 0.0, row
            assert tables["molecule"]["charge"] == case["charge"], row
            assert tables["scf"]["energy_tolerance"] == ENERGY_TOLERANCE, row
            assert tables["scf"]["commutator_tolerance"] == COMMUTATOR_TOLERANCE, row
            stem = f"mp2_{row['run']}"
            if row["run"] not in runs:
                record = json.loads((directory / "scf.json").read_text())
                c = np.load(directory / "orbitals.npy")
                eps = np.load(directory / "orbital_energies.npy")
                nocc = record["n_alpha"]
                assert record["converged"], record
                assert record["n_beta"] == nocc, record
                assert c.shape == (eps.size, eps.size), c.shape
                assert np.all(np.diff(eps) >= 0.0), "epsilon ascends"
                runs[row["run"]] = {
                    "run": str(directory.relative_to(ROOT)),
                    "scf": record,
                    "checks": checks({**case, "nocc": nocc}, xyz, c, eps),
                }
                for source, key in [
                    ("orbitals", "c"),
                    ("orbital_energies", "epsilon"),
                ]:
                    copies[HERE / f"{stem}_{key}.npy"] = directory / f"{source}.npy"
        rows.append(
            {
                **row,
                "c": f"{stem}_c.npy",
                "epsilon": f"{stem}_epsilon.npy",
            }
        )
    # Every check passed: the arrays are written together.
    for to, source in copies.items():
        shutil.copyfile(source, to)
    return rows, runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs",
        action="store_true",
        help="write the run directories' rows alone, with no binary",
    )
    only_runs = parser.parse_args().runs
    molecule = molecule_reference()
    reference = json.loads(REFERENCE.read_text())
    cases = {c["name"]: c for c in reference["cases"]}
    energy = {c["name"]: c for c in json.loads(ENERGY_REFERENCE.read_text())["cases"]}
    if only_runs:
        manifest = json.loads(MANIFEST.read_text())
    else:
        records, frozen_core, card = binary_systems(molecule, cases)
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
            "config": frozen_core,
            "reference": REFERENCE.name,
            "card": card,
            "backend": backend(card),
            "rev": rev,
            "profile": "release",
            "date": datetime.date.today().isoformat(),
            "systems": {system: names for system, names in SYSTEMS.items()},
            "records": records,
        }
    rows, runs = run_directories(molecule, cases, energy)
    manifest["energy_reference"] = ENERGY_REFERENCE.name
    manifest["energy_cases"] = rows
    manifest["runs"] = runs
    manifest["bars"] = {
        "orthonormal": ORTHONORMAL_BAR,
        "roothaan": ROOTHAAN_BAR,
        "residual": RESIDUAL_BAR,
        "geometry": GEOMETRY_BAR,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
