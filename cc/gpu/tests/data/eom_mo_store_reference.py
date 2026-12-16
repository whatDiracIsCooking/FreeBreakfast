"""The MO stores fb-cc's tests read, one row each: the tree's own fitted
tensor in a committed SCF's orbitals, so a phase or the iteration runs
over it with no SCF or manager in the test.

- `eom_h2o_ccpvdz_fc` (#3607): in the orbitals of `eom_ccsd_terms.json`'s
  frozen-core water, which the EOM-CCSD phase tests read; the rest of
  this docstring is that row's.
- `ccsd_h2o_ccpvdz` and `ccsd_nh4_ccpvdz` (#3645): in the committed run
  directory's own orbitals, unreplaced, for `tests/ccsd_device.rs`, the
  iteration against `ccsd.json`'s water (both of its frozen counts: the
  store holds every occupied orbital) and ammonium. Each writes
  `<row>_mo_store_{oo,vo,vv}.npy`, `<row>_orbital_energies.npy` and
  `<row>_orbitals.npy`, the run directory's `orbital_energies.npy` and
  `orbitals.npy` copied, and `<row>_core_hamiltonian.npy`, H as the
  binary writes it (`[core_hamiltonian] write = true`; the Λ iteration's
  h in the orbitals is `Cᵀ H C`, #3677), and `<row>.xyz`, the run's
  geometry copied, whose nuclear repulsion the densities' energy
  identity adds (#3678), and records in
  `ccsd_mo_store.json` its run, its shapes and the run directory's
  `scf.json` energy, the E_scf the `ccsd` step adds to its correlation
  energy. Carbon monoxide's cc-pVTZ store, some 1.9 MB, is not carried:
  its case stays `fb-steps`' (`docs/testing.md`, "The steps' tests").
- `ccsd_h2co_skew_ccpvdz` (#3676): the same, over the committed run
  directory `h2co_skew_ccpvdz`, for `tests/eom_device.rs`, the EOM-CCSD
  solve against `eom_ccsd.json`'s formaldehyde with its cores frozen at
  the CCSD iteration's amplitudes, some 1.1 MB.

The tree's binary runs over a copy of `fb-steps`' committed run directory
`steps/tests/data/runs/h2o_ccpvdz` (the water's DF-RHF over cc-pVDZ /
cc-pVDZ-JKFIT, `[eri] schwarz_threshold = 0`), its `orbitals.npy` and
`orbital_energies.npy` replaced by the JSON's `c` (the tree's AO
normalisation) and `eps`, with the SCF loaded, `[ccsd]` planning the MO
store and `[mo_store] write = true`:

    cargo run --locked -p fb-steps --bin free-breakfast -- <config>

and this script copies its three blocks, as written (`docs/step_files.md`,
"What each step writes"), into this directory:

- `eom_h2o_ccpvdz_fc_mo_store_oo.npy`: (ij|Q), `n_occ (n_occ + 1) / 2 x
  n_aux`, Fortran order;
- `eom_h2o_ccpvdz_fc_mo_store_vo.npy`: (ai|Q), `n_vir n_occ x n_aux`;
- `eom_h2o_ccpvdz_fc_mo_store_vv.npy`: (ab|Q), `n_vir (n_vir + 1) / 2 x
  n_aux`.

`eom_mo_store.json` records the command, the card, the revision and the
shapes. Checked before writing: each block has the case's shape. Its
staleness guard is `fb-steps`' `tests/eom_mo_store_device.rs`, which
builds the same store through the chain and holds the committed blocks
to it.

Usage (from the checkout root, with the CMake project built):

    CUDA_VISIBLE_DEVICES=<k> uv run --frozen \\
        python cc/gpu/tests/data/eom_mo_store_reference.py [--row NAME ...]

On the HIP card, `FB_RUST_BUILD_DIR=build-hip HIP_VISIBLE_DEVICES=<k>` in
the place of `CUDA_VISIBLE_DEVICES=<k>`; the manifest records the backend.

`--row` writes only the rows named (every row without it).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RUNS = ROOT / "steps" / "tests" / "data" / "runs"
TERMS = HERE / "eom_ccsd_terms.json"
CASE = "h2o_ccpvdz_fc"
PREFIX = "eom_h2o_ccpvdz_fc_mo_store"
MANIFEST = HERE / "eom_mo_store.json"
# The CCSD rows: each a committed run directory in its own orbitals.
CCSD_ROWS = {
    "ccsd_h2co_skew_ccpvdz": "h2co_skew_ccpvdz",
    "ccsd_h2o_ccpvdz": "h2o_ccpvdz",
    "ccsd_nh4_ccpvdz": "nh4_ccpvdz",
}
CCSD_MANIFEST = HERE / "ccsd_mo_store.json"
CASE_ROW = "eom_h2o_ccpvdz_fc"
COMMAND = (
    "CUDA_VISIBLE_DEVICES=<k> uv run --frozen "
    "python cc/gpu/tests/data/eom_mo_store_reference.py"
)
BINARY = ["cargo", "run", "--locked", "-p", "fb-steps", "--bin", "free-breakfast", "--"]


def config(
    source: Path, output: Path, run: str = "h2o_ccpvdz", core: bool = False
) -> str:
    """The run directory `run`'s config, reading `source` and writing
    `output`: its own `input` and `output` lines dropped, and its tables from
    its own `[ccsd]` on, the geometry absolute, the SCF loaded, `[ccsd]` and
    the store's files, and with `core` the core Hamiltonian's file too."""
    text = (RUNS / f"{run}.toml").read_text().split("\n[ccsd]")[0]
    lines = []
    for line in text.splitlines():
        if line.startswith(("input", "output", "#", "load")):
            continue
        if line.startswith("xyz"):
            line = f'xyz = "{RUNS / f"{run}.xyz"}"'
        lines.append(line)
        if line == "[scf]":
            lines.append("load = true")
    head = f'input = "{source}"\noutput = "{output}"\n'
    tail = "\n[ccsd]\n[mo_store]\nwrite = true\n"
    if core:
        tail += "[core_hamiltonian]\nwrite = true\n"
    return head + "\n".join(lines) + tail


def card_and_rev() -> tuple[str, str, str]:
    """The card the binary ran on, its backend and the checkout's revision:
    HIP when `FB_RUST_BUILD_DIR` names the HIP build (`build-hip`), the card
    then `rocm-smi`'s, else CUDA and `nvidia-smi`'s."""
    rev = subprocess.run(
        ["git", "rev-parse", "--short=8", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if "hip" in Path(os.environ.get("FB_RUST_BUILD_DIR", "")).name:
        listing = subprocess.run(
            ["rocm-smi", "--showproductname"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        (card, *_) = [
            line.split(":")[-1].strip()
            for line in listing.splitlines()
            if "Card Series" in line
        ]
        return card, "HIP", rev
    card = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()[0]
    return card, "CUDA", rev


def ccsd_row(row: str) -> dict:
    """The CCSD row `row`: the binary over its run directory, unreplaced,
    and the three blocks and the orbital energies copied here; its
    manifest entry."""
    run = CCSD_ROWS[row]
    scf = json.loads((RUNS / run / "scf.json").read_text())
    eps = np.load(RUNS / run / "orbital_energies.npy")
    n, n_occ = eps.size, scf["n_beta"]
    v = n - n_occ
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        source, output = scratch / "in", scratch / "out"
        shutil.copytree(RUNS / run, source)
        path = scratch / "config.toml"
        path.write_text(config(source, output, run, core=True))
        subprocess.run([*BINARY, str(path)], cwd=ROOT, check=True)
        shapes = {}
        for block in ("oo", "vo", "vv"):
            got = np.load(output / f"mo_store_{block}.npy")
            pairs = {"oo": n_occ * (n_occ + 1) // 2, "vo": v * n_occ}
            assert got.shape[0] == pairs.get(block, v * (v + 1) // 2), (
                block,
                got.shape,
            )
            shapes[block] = list(got.shape)
            shutil.copyfile(
                output / f"mo_store_{block}.npy", HERE / f"{row}_mo_store_{block}.npy"
            )
        core = np.load(output / "core_hamiltonian.npy")
        assert core.shape == (n, n), core.shape
        shutil.copyfile(
            output / "core_hamiltonian.npy", HERE / f"{row}_core_hamiltonian.npy"
        )
    for name in ("orbital_energies", "orbitals"):
        shutil.copyfile(RUNS / run / f"{name}.npy", HERE / f"{row}_{name}.npy")
    shutil.copyfile(RUNS / f"{run}.xyz", HERE / f"{row}.xyz")
    charge = next(
        int(line.split("=")[1])
        for line in (RUNS / f"{run}.toml").read_text().splitlines()
        if line.startswith("charge")
    )
    return {
        "run": run,
        "source": f"steps/tests/data/runs/{run}, its own orbitals",
        "config": config(
            Path("<scratch>/in"), Path("<scratch>/out"), run, core=True
        ).replace(f"{ROOT}/", ""),
        "scf_energy": scf["energy"],
        "blocks": {
            k: {"file": f"{row}_mo_store_{k}.npy", "shape": s}
            for k, s in shapes.items()
        },
        "orbital_energies": f"{row}_orbital_energies.npy",
        "orbitals": f"{row}_orbitals.npy",
        "core_hamiltonian": f"{row}_core_hamiltonian.npy",
        "xyz": f"{row}.xyz",
        "charge": charge,
    }


def ccsd_rows(rows: list[str]) -> None:
    """The CCSD rows named, into `ccsd_mo_store.json` beside the others."""
    manifest = json.loads(CCSD_MANIFEST.read_text()) if CCSD_MANIFEST.exists() else {}
    manifest.setdefault("rows", {})
    for row in rows:
        manifest["rows"][row] = ccsd_row(row)
    card, backend, rev = card_and_rev()
    manifest.update(
        {
            "command": COMMAND,
            "binary": " ".join(BINARY) + " <config>",
            "card": card,
            "backend": backend,
            "rev": rev,
            "profile": "dev",
            "date": datetime.date.today().isoformat(),
        }
    )
    manifest["rows"] = dict(sorted(manifest["rows"].items()))
    CCSD_MANIFEST.write_text(
        json.dumps(dict(sorted(manifest.items())), indent=2) + "\n"
    )
    print(f"wrote {CCSD_MANIFEST.relative_to(ROOT)} and {', '.join(rows)}")


def main() -> None:
    every = [CASE_ROW, *CCSD_ROWS]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--row", action="append", choices=every)
    rows = parser.parse_args().row or every
    if CASE_ROW in rows:
        eom_row()
    ccsd = [r for r in rows if r in CCSD_ROWS]
    if ccsd:
        ccsd_rows(ccsd)


def eom_row() -> None:
    """The EOM row, `eom_h2o_ccpvdz_fc`: the JSON's orbitals in place of
    the run directory's."""
    case = next(c for c in json.loads(TERMS.read_text())["cases"] if c["name"] == CASE)
    c = np.array(case["arrays"]["c"]["values"], dtype=np.float64)
    eps = np.array(case["arrays"]["eps"]["values"], dtype=np.float64)
    n = eps.size
    assert c.shape == (n, n), c.shape
    f, o, v, q = (case[k] for k in ("frozen", "n_act", "n_vir", "n_aux"))
    n_occ = f + o
    assert n_occ + v == n, (n_occ, v, n)
    shapes = {
        "oo": (n_occ * (n_occ + 1) // 2, q),
        "vo": (v * n_occ, q),
        "vv": (v * (v + 1) // 2, q),
    }
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        source, output = scratch / "in", scratch / "out"
        shutil.copytree(RUNS / "h2o_ccpvdz", source)
        np.save(source / "orbitals.npy", c)
        np.save(source / "orbital_energies.npy", eps)
        path = scratch / "config.toml"
        path.write_text(config(source, output))
        subprocess.run([*BINARY, str(path)], cwd=ROOT, check=True)
        for block, shape in shapes.items():
            got = np.load(output / f"mo_store_{block}.npy")
            assert got.shape == shape, (block, got.shape, shape)
            written = output / f"mo_store_{block}.npy"
            shutil.copyfile(written, HERE / f"{PREFIX}_{block}.npy")
    card, backend, rev = card_and_rev()
    manifest = {
        "command": COMMAND,
        "binary": " ".join(BINARY) + " <config>",
        "config": config(Path("<scratch>/in"), Path("<scratch>/out")).replace(
            f"{ROOT}/", ""
        ),
        "source": f"steps/tests/data/runs/h2o_ccpvdz at {TERMS.name}'s {CASE} orbitals",
        "card": card,
        "backend": backend,
        "rev": rev,
        "profile": "dev",
        "date": datetime.date.today().isoformat(),
        "blocks": {
            k: {"file": f"{PREFIX}_{k}.npy", "shape": list(shape)}
            for k, shape in shapes.items()
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(ROOT)} and the three blocks")


if __name__ == "__main__":
    main()
