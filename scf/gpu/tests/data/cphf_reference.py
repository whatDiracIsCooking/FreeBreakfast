"""The tree's own converged DF-RHF orbitals and orbital energies of water,
for fb-scf's CPHF case `one_right_hand_side_on_water_solves_with_no_hessian_response`
(#2882), which solves the orbital-Hessian system at them with no SCF of
its own.

The case: `tests/data/h2o.xyz` (the checkout root's), cc-pVDZ against
cc-pVDZ-JKFIT, the closed shell, `[eri]` at its defaults (the Schwarz
screen at 1e-12) and `[scf]` at its defaults but its stop, tightened to
1e-12 Eh and a commutator of 1e-10 as the committed run directories'
(`docs/testing.md`, "The steps' tests", "Loaded upstream"): the system
the case ran through the SCF step, converged further.

The arrays are not PySCF's: this script writes a config for that case
into a scratch directory, runs the tree's own binary on it

    cargo run --locked -p fb-steps --release --bin free-breakfast -- <config>

and copies the SCF step's two files (`docs/step_files.md`, "What each
step writes") into this directory under the names the case reads:

- `cphf_h2o_c.npy`: C, `orbitals.npy`, nao x nao, '<f8' Fortran order,
  the columns ascending in energy, the first `nocc` occupied, in the
  tree's AO order and normalization;
- `cphf_h2o_epsilon.npy`: ε, `orbital_energies.npy`, nao, ascending.

`cphf.json` beside them records the case, the command, the card, the
backend, the revision and the date, the run's `scf.json`, and the
checks' measured values.

Checked before anything is written, PySCF over the same BSE documents
(`steps/tests/data/molecule.py`, which converts PySCF's renormalized
functions to the tree's: a tree function is PySCF's times its
contraction's norm d, so a tree coefficient is PySCF's divided by d and
PySCF's is the tree's times d):

- the run converged, closed shell, `nocc` = 5, and ε ascending;
- C^T S C = 1, S the tree's overlap (d S_PySCF d), within 1e-10 of the
  largest element: the orbitals are orthonormal in the tree's metric, so
  they are in the tree's normalization and AO order and no other;
- the Roothaan residual max |F C - S C ε|, F PySCF's DF Fock matrix over
  the same fitting set at the density of the run's occupied orbitals,
  within 1e-8: the arrays are the converged DF-RHF of this system. The
  run stopped at a commutator ||F D S - S D F|| of 1e-10; the residual
  is that stop times about ||C^-1|| ~ sqrt(||S^-1||) on each side, which
  cc-pVDZ water keeps under 1e2, plus the Schwarz screen's 1e-12 per
  quartet summed into F, so 1e-8 holds and a different system or
  orbitals from a different step miss it by orders.

Usage (from the checkout root, with the CMake project built; PySCF is in
the `tools` dependency group):

    CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools \\
        python scf/gpu/tests/data/cphf_reference.py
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
from pyscf import scf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
XYZ = ROOT / "tests" / "data" / "h2o.xyz"
BASIS, AUX = "cc-pvdz", "cc-pvdz-jkfit"
ENERGY_TOLERANCE, COMMUTATOR_TOLERANCE = 1e-12, 1e-10
NOCC = 5
ORTHONORMAL_BAR = 1e-10
ROOTHAAN_BAR = 1e-8
COMMAND = (
    "CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools "
    "python scf/gpu/tests/data/cphf_reference.py"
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


def config(output: Path | str, xyz: Path | str = XYZ) -> str:
    """The case's config, reading `xyz` and writing into `output`."""
    return (
        f'output = "{output}"\n'
        "[molecule]\n"
        f'xyz = "{xyz}"\n'
        "[basis]\n"
        f'name = "{BASIS}"\n'
        "[eri]\n"
        f'aux_basis = "{AUX}"\n'
        "[scf]\n"
        f"energy_tolerance = {ENERGY_TOLERANCE:g}\n"
        f"commutator_tolerance = {COMMUTATOR_TOLERANCE:g}\n"
    )


def run(scratch: Path) -> Path:
    """The binary's run directory for the case."""
    out = scratch / "run"
    path = scratch / "config.toml"
    path.write_text(config(out))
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


def checks(c: np.ndarray, eps: np.ndarray) -> dict:
    """The measured values of the checks the docstring lists, asserted."""
    molecule = molecule_reference()
    mol, aux, d, _ = molecule.named(XYZ, BASIS, AUX)
    s_tree = d[:, None] * mol.intor("int1e_ovlp") * d[None, :]
    orthonormal = float(np.abs(c.T @ s_tree @ c - np.eye(c.shape[1])).max())
    assert orthonormal < ORTHONORMAL_BAR, f"C^T S C - 1: {orthonormal:e}"

    mf = scf.RHF(mol).density_fit(auxbasis=aux.basis)
    c_pyscf = c * d[:, None]
    dm = 2.0 * c_pyscf[:, :NOCC] @ c_pyscf[:, :NOCC].T
    fock = mf.get_fock(dm=dm)
    s = mf.get_ovlp()
    roothaan = float(np.abs(fock @ c_pyscf - s @ c_pyscf * eps[None, :]).max())
    assert roothaan < ROOTHAAN_BAR, f"F C - S C eps: {roothaan:e}"
    return {"orthonormal": orthonormal, "roothaan": roothaan}


def main() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        out = run(Path(scratch))
        record = json.loads((out / "scf.json").read_text())
        c = np.load(out / "orbitals.npy")
        eps = np.load(out / "orbital_energies.npy")
        assert record["converged"], record
        assert record["n_alpha"] == record["n_beta"] == NOCC, record
        assert c.shape == (eps.size, eps.size), c.shape
        assert np.all(np.diff(eps) >= 0.0), "epsilon ascends"
        measured = checks(c, eps)
        for name, key in [("orbitals", "c"), ("orbital_energies", "epsilon")]:
            shutil.copyfile(out / f"{name}.npy", HERE / f"cphf_h2o_{key}.npy")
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
        "config": config("<scratch>/run", "<root>/tests/data/h2o.xyz"),
        "xyz": "tests/data/h2o.xyz",
        "basis": BASIS,
        "aux_basis": AUX,
        "card": card(),
        "backend": "CUDA",
        "rev": rev,
        "profile": "release",
        "date": datetime.date.today().isoformat(),
        "scf": record,
        "nao": int(eps.size),
        "nocc": NOCC,
        "c": "cphf_h2o_c.npy",
        "epsilon": "cphf_h2o_epsilon.npy",
        "checks": measured,
        "bars": {"orthonormal": ORTHONORMAL_BAR, "roothaan": ROOTHAAN_BAR},
    }
    (HERE / "cphf.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
