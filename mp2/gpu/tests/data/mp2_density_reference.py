"""The tree's own converged DF-RHF orbitals, orbital energies and DF-MP2
Z-vectors of `mp2_gradient.json`'s four cases, for fb-mp2's
`tests/mp2_density_device.rs` (#2884), which runs the gradient's density
phase, Lagrangian and relaxation at them with no SCF and no solve of its
own.

The cases: `mp2_gradient.json`'s geometries (bohr, the skew water and
ammonium, carbon monoxide off every axis), bases, charges and frozen
counts, `[eri]` unscreened (`schwarz_threshold = 0`, as the fb-steps run
directories these cases loaded) and `[scf]` stopped at 1e-12 Eh and a
commutator of 1e-10 (`docs/testing.md`, "The steps' tests", "Loaded
upstream").

The arrays are not PySCF's: this script writes a config for each case
into a scratch directory, `calculation = "mp2_gradient"` with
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
  column-major, solved to `[mp2] response_tolerance`'s default, 1e-10, at
  that C; `<case>` is `mp2_gradient.json`'s name.

Water's two frozen counts share one SCF: the frozen-core run loads the
all-electron run's SCF files (`input`, `[scf] load = true`), so both z
are at the committed C.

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
  1e2 for these sets (`scf/gpu/tests/data/cphf_reference.py`'s bar);
- the Z-vector's recorded true residual within 1e-9, the device cases'
  bar on it.

Usage (from the checkout root, with the CMake project built; PySCF is in
the `tools` dependency group):

    CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools \\
        python mp2/gpu/tests/data/mp2_density_reference.py
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from pyscf import gto, scf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REFERENCE = HERE / "mp2_gradient.json"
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
    head = f'calculation = "mp2_gradient"\noutput = "{output}"\n'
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
    )


def run(case: dict, scratch: Path, xyz: Path, input_: Path | None) -> Path:
    """The binary's run directory for the case."""
    out = scratch / case["name"]
    path = scratch / f"{case['name']}.toml"
    path.write_text(config(case, out, xyz, input_))
    subprocess.run([*BINARY, str(path)], cwd=ROOT, check=True)
    return out


def card() -> str:
    """The name of the first card the run saw."""
    names = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return names.splitlines()[0].strip()


def charged(xyz: Path, case: dict) -> tuple:
    """`molecule.py`'s `named` at the case's charge: the molecule in both
    carried sets, and the orbital set's D."""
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
    return mols[0], mols[1], ds[0]


def checks(case: dict, xyz: Path, c: np.ndarray, eps: np.ndarray) -> dict:
    """The measured values of the SCF's checks the docstring lists, asserted."""
    mol, aux, d = charged(xyz, case)
    nocc = case["nocc"]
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


def main() -> None:
    molecule = molecule_reference()
    reference = json.loads(REFERENCE.read_text())
    cases = {c["name"]: c for c in reference["cases"]}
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
            cases["h2o_ccpvdz_fc"], "<scratch>/<case>", "<scratch>/<system>.xyz", None
        ),
        "reference": REFERENCE.name,
        "card": card(),
        "backend": "CUDA",
        "rev": rev,
        "profile": "release",
        "date": datetime.date.today().isoformat(),
        "systems": {system: names for system, names in SYSTEMS.items()},
        "records": records,
        "bars": {
            "orthonormal": ORTHONORMAL_BAR,
            "roothaan": ROOTHAAN_BAR,
            "residual": RESIDUAL_BAR,
        },
    }
    (HERE / "mp2_density.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
