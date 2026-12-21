"""The tree's own converged DF-RHF orbitals and orbital energies that
fb-scf's tests read, so no test of the crate runs an SCF of its own
(`docs/testing.md`, "The steps' tests"): one row of `CASES` a case, the
crate's one generator of committed SCF arrays.

A row names its case, the arrays' stem and its source:

- `run`: a committed run directory of fb-steps,
  `steps/tests/data/runs/<run>/`, written by the tree's binary at 1e-12 Eh
  and a commutator of 1e-10 and guarded against the tree by fb-steps'
  `runs_device` (`steps/tests/data/runs/provenance.json`). Its SCF files
  are copied, and its geometry to `<stem>.xyz` here, the crate's own copy;
- `binary`: the tree's own binary run here on a config for the row's
  `xyz`, `basis` and `aux_basis`, `[eri]` at its defaults (the Schwarz
  screen at 1e-12) and `[scf]` at its defaults but its stop, 1e-12 Eh and
  a commutator of 1e-10:

      cargo run --locked -p fb-steps --release --bin free-breakfast -- <config>

The arrays are the SCF step's two files (`docs/step_files.md`, "What each
step writes") under the names the tests read:

- `<stem>_c.npy`: C, `orbitals.npy`, nao x nao, '<f8' Fortran order, the
  columns ascending in energy, the first `nocc` occupied, in the tree's AO
  order and normalization;
- `<stem>_epsilon.npy`: ε, `orbital_energies.npy`, nao, ascending.

A `binary` row with `localization` also runs the localization step in
the same run, `[scf.localization]` at its defaults (Pipek-Mezey over
Mulliken populations, exponent 2), and copies its `localized_orbitals.npy`
(`docs/step_files.md`):

- `<stem>_c_local.npy`: C_local, nao x nocc, '<f8' Fortran order, the
  localized occupied orbitals, each block's columns ascending in their
  `<i|F|i>`; a test forms the rotation `U = C_o^T S C_local` from it.

Checked before it is written: C_local^T S C_local = 1 within 1e-10 of
the largest element, and C_local in C_o's span, `|C_o C_o^T S C_local -
C_local|` within 1e-10: it is a rotation of the run's occupied orbitals.

A row with `ccsd_density` also runs the tree's binary over its run
directory, the SCF loaded, through `ccsd_density` with `frozen` orbitals
frozen (`[ccsd]` at `energy_tolerance` 1e-11 and `amplitude_tolerance`
1e-9, `[ccsd_lambda]` and `[ccsd_density]` at their defaults, as fb-steps'
`ccsd_response_device` chain runs), and copies that step's
`ccsd_density_rhs.npy` and `ccsd_density_x.npy` (`docs/step_files.md`):

- `<stem>_fc<frozen>_ccsd_rhs.npy`: ℓ³ = `−(F^g − F^gᵀ)_ai`, n_vir x
  n_occ, Fortran order, every occupied orbital, the frozen ones first;
- `<stem>_fc<frozen>_ccsd_x.npy`: the frozen-active block x, n_frz x
  n_act, Fortran order.

`orbitals.json` beside them records each case: its source, the sets, the
run's `scf.json`, the card, backend and revision of the run, and the
checks' measured values.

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
  these double-zeta molecules keep under 1e2, plus a Schwarz screen's
  1e-12 per quartet summed into F, so 1e-8 holds and a different system
  or orbitals from a different step miss it by orders.

The tests hold the same residual in the tree's own integrals, the
staleness guard (`tests/cphf_device.rs`), naming the command below.

Usage (from the checkout root; PySCF is in the `tools` dependency group;
a `binary` row needs the CMake project built and a card):

    CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools \\
        python scf/gpu/tests/data/orbitals_reference.py [--case NAME ...]

`--case` writes those rows alone and keeps the others' entries.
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
from pyscf import scf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUNS = ROOT / "steps" / "tests" / "data" / "runs"
MANIFEST = HERE / "orbitals.json"
ENERGY_TOLERANCE, COMMUTATOR_TOLERANCE = 1e-12, 1e-10
ORTHONORMAL_BAR = 1e-10
ROOTHAAN_BAR = 1e-8
ROTATION_BAR = 1e-10
LOCALIZATION_KEYS = ("functional_before", "functional_after", "sweeps")
COMMAND = (
    "CUDA_VISIBLE_DEVICES=<k> OMP_NUM_THREADS=6 uv run --frozen --group tools "
    "python scf/gpu/tests/data/orbitals_reference.py"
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

# One row a case. `stem` names the arrays; a `run` row reads the run
# directory `steps/tests/data/runs/<run>/` and its config, a `binary` row
# runs the tree on its `xyz` (from the checkout root) in its sets.
CASES = [
    {
        "name": "h2o",
        "stem": "cphf_h2o",
        "source": "binary",
        "xyz": "tests/data/h2o.xyz",
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
    },
    {"name": "h2o_skew_ccpvdz", "stem": "h2o_skew_ccpvdz", "source": "run"},
    {"name": "h2co_skew_ccpvdz", "stem": "h2co_skew_ccpvdz", "source": "run"},
    # The CCSD response's water (#3783): its orbitals, and the frozen-core
    # chain's right-hand side ℓ³ and frozen-active block x.
    {
        "name": "h2o_ccpvdz",
        "stem": "h2o_ccpvdz",
        "source": "run",
        "ccsd_density": {"frozen": 1},
    },
    # The kept exchange's screening on gly5 (#4501): its orbitals and their
    # Pipek-Mezey localization, the harness's sets (#3190).
    {
        "name": "gly5",
        "stem": "gly5",
        "source": "binary",
        "xyz": "tests/data/gly5.xyz",
        "basis": "cc-pvdz",
        "aux_basis": "cc-pvdz-jkfit",
        "localization": True,
    },
]


def molecule_reference():
    """fb-steps' `molecule.py`, the tree's molecule in PySCF, as a module."""
    path = ROOT / "steps" / "tests" / "data" / "molecule.py"
    spec = importlib.util.spec_from_file_location("molecule_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(row: dict, output: Path | str, xyz: Path | str) -> str:
    """A `binary` row's config, reading `xyz` and writing into `output`."""
    return (
        f'output = "{output}"\n'
        "[molecule]\n"
        f'xyz = "{xyz}"\n'
        "[basis]\n"
        f'name = "{row["basis"]}"\n'
        "[eri]\n"
        f'aux_basis = "{row["aux_basis"]}"\n'
        "[scf]\n"
        f"energy_tolerance = {ENERGY_TOLERANCE:g}\n"
        f"commutator_tolerance = {COMMUTATOR_TOLERANCE:g}\n"
        + ("[scf.localization]\n" if row.get("localization") else "")
    )


def backend(card: str) -> str:
    """The backend that ran on `card`, the runtime's name of it (the run's
    `timing.json` `cards[0]`): CUDA's runtime names an NVIDIA card, and the
    tree's HIP build (ROCm) an AMD one (#4363)."""
    for vendor, name in (("NVIDIA", "CUDA"), ("AMD", "HIP")):
        if vendor in card:
            return name
    raise SystemExit(f"no backend of the tree runs on {card!r}")


def revision() -> str:
    """The checkout's revision."""
    return subprocess.run(
        ["git", "rev-parse", "--short=8", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def checks(xyz: Path, sets: tuple, nocc: int, c: np.ndarray, eps: np.ndarray):
    """The measured values of the checks the docstring lists, asserted."""
    molecule = molecule_reference()
    mol, aux, d, _ = molecule.named(xyz, *sets)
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


def written(row: dict, out: Path, xyz: Path, sets: tuple) -> dict:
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
    measured = checks(xyz, sets, nocc, c, eps)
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


def localized(row: dict, out: Path, xyz: Path, sets: tuple, nocc: int) -> dict:
    """A `binary` row's `localization` array, checked and copied; its
    entry."""
    molecule = molecule_reference()
    mol, _, d, _ = molecule.named(xyz, *sets)
    s_tree = d[:, None] * mol.intor("int1e_ovlp") * d[None, :]
    c = np.load(out / "orbitals.npy")[:, :nocc]
    local = np.load(out / "localized_orbitals.npy")
    assert local.shape == c.shape, local.shape
    orthonormal = float(np.abs(local.T @ s_tree @ local - np.eye(nocc)).max())
    assert orthonormal < ROTATION_BAR, f"C_local^T S C_local - 1: {orthonormal:e}"
    span = float(np.abs(c @ (c.T @ s_tree @ local) - local).max())
    assert span < ROTATION_BAR, f"C_local outside C_o's span: {span:e}"
    stem = row["stem"]
    shutil.copyfile(out / "localized_orbitals.npy", HERE / f"{stem}_c_local.npy")
    record = json.loads((out / "localization.json").read_text())
    print(f"{row['name']}: C_local orthonormal {orthonormal:.1e}, span {span:.1e}")
    return {
        "c_local": f"{stem}_c_local.npy",
        "record": {k: record[k] for k in LOCALIZATION_KEYS},
        "checks": {"orthonormal": orthonormal, "span": span},
    }


def ccsd_density(row: dict, run: Path, text: str) -> dict:
    """A `run` row's `ccsd_density` arrays, from the binary over its run
    directory, the SCF loaded; their entry."""
    frozen = row["ccsd_density"]["frozen"]
    lines = []
    for line in text.splitlines():
        if line.startswith("output") or line.startswith("#"):
            continue
        if line.startswith("xyz"):
            line = f'xyz = "{RUNS / row["name"]}.xyz"'
        lines.append(line)
        if line == "[scf]":
            lines.append("load = true")
    body = "\n".join(lines) + (
        f"\n[ccsd]\nfrozen_core = {frozen}\nenergy_tolerance = 1e-11\n"
        "amplitude_tolerance = 1e-9\n[gradient]\n[ccsd_density]\nwrite = true\n"
    )
    stem = f"{row['stem']}_fc{frozen}_ccsd"
    with tempfile.TemporaryDirectory() as scratch:
        source, out = Path(scratch) / "in", Path(scratch) / "out"
        shutil.copytree(run, source)
        path = Path(scratch) / "config.toml"
        path.write_text(f'input = "{source}"\noutput = "{out}"\n' + body)
        subprocess.run([*BINARY, str(path)], cwd=ROOT, check=True)
        record = json.loads((out / "ccsd_density.json").read_text())
        assert record["frozen_orbitals"] == frozen, record
        # The runtime's name of the card the run used.
        card = json.loads((out / "timing.json").read_text())["cards"][0]
        for key in ("rhs", "x"):
            shutil.copyfile(out / f"ccsd_density_{key}.npy", HERE / f"{stem}_{key}.npy")
    return {
        "frozen": frozen,
        "binary": " ".join(BINARY) + " <config>",
        "config": 'input = "<scratch>/in"\noutput = "<scratch>/out"\n'
        + body.replace(f"{ROOT}/", ""),
        "record": record,
        "rhs": f"{stem}_rhs.npy",
        "x": f"{stem}_x.npy",
        "card": card,
        "backend": backend(card),
        "rev": revision(),
        "profile": "release",
        "date": datetime.date.today().isoformat(),
    }


def case(row: dict) -> dict:
    """The row's arrays written, and its entry."""
    if row["source"] == "run":
        run = RUNS / row["name"]
        text = (RUNS / f"{row['name']}.toml").read_text()
        toml = tomllib.loads(text)
        sets = (toml["basis"]["name"], toml["eri"]["aux_basis"])
        xyz = RUNS / toml["molecule"]["xyz"]
        provenance = json.loads((RUNS / "provenance.json").read_text())
        entry = written(row, run, xyz, sets)
        shutil.copyfile(xyz, HERE / f"{row['stem']}.xyz")
        if "ccsd_density" in row:
            entry["ccsd_density"] = ccsd_density(row, run, text)
        return {
            "name": row["name"],
            "source": f"steps/tests/data/runs/{row['name']}/",
            "config": text,
            "xyz": f"{row['stem']}.xyz",
            "basis": sets[0],
            "aux_basis": sets[1],
            "run": {k: v for k, v in provenance.items() if k != "description"},
            **entry,
        }
    xyz = ROOT / row["xyz"]
    sets = (row["basis"], row["aux_basis"])
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "run"
        path = Path(scratch) / "config.toml"
        path.write_text(config(row, out, xyz))
        subprocess.run([*BINARY, str(path)], cwd=ROOT, check=True)
        entry = written(row, out, xyz, sets)
        if row.get("localization"):
            entry["localization"] = localized(row, out, xyz, sets, entry["nocc"])
        card = json.loads((out / "timing.json").read_text())["cards"][0]
    return {
        "name": row["name"],
        "source": "binary",
        "binary": " ".join(BINARY) + " <config>",
        "config": config(row, "<scratch>/run", f"<root>/{row['xyz']}"),
        "xyz": row["xyz"],
        "basis": sets[0],
        "aux_basis": sets[1],
        "card": card,
        "backend": backend(card),
        "rev": revision(),
        "profile": "release",
        "date": datetime.date.today().isoformat(),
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
